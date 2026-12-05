"""Publish the rebuilt tier-4 table as a child of the fill report's child on an unsealed copy.

``python3 -m experiments.dist_tier4_publish --store-root DIR --fill-report DIR2``
``--out NEW [--scope shadow]``
Exit 0 published, 2 refused. stdout carries only the receipt; refusals go to stderr.
The out dir also holds forecast_rows.parquet; the receipt's forecast_years has per-year counts.
A failure after the commit leaves the scope at the new child; rerun with a new --out.
"""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from resource import RUSAGE_SELF, getrusage

from engine.data.features import tier4
from engine.v2.data import errors
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore
from engine.v2.ops.bootstrap import require_compatible_catalog
from engine.v2.ops.errors import OpsError
from engine.v2.research.progress import decision
from experiments import dist_tier4_child as child
from experiments import dist_tier4_inputs as inputs
from tools import v2_dist_fill_store as fill_store

SCHEMA = "dist_tier4_publish.v1"
HEAD = "SELECT snapshot_id FROM data_snapshot_heads WHERE scope = ?"
FILL_KEYS = (
    "source_scope",
    "source_snapshot_id",
    "publish_scope",
    "child_snapshot_id",
    "child_feature_panel_manifest_hash",
    "import_receipt_id",
)
KEYS = ["ticker", "event_date"]


def forecast_counts(stored, built):
    """``(rows, years)``: one raw row per key in either table, and the per-year counts."""
    sides = []
    for frame, flag, suffix in ((stored, "in_parent", "before"), (built, "in_child", "after")):
        part = frame[KEYS].assign(**{flag: True})
        sides.append(part.assign(**{f"{p}_{suffix}": frame[p].notna() for p in tier4.PRODUCES}))
    rows = sides[0].merge(sides[1], on=KEYS, how="outer", validate="one_to_one")
    flags = [c for c in rows.columns if c not in KEYS]
    rows[flags] = rows[flags].eq(True)
    rows = rows.sort_values(KEYS).reset_index(drop=True)
    years = {}
    for year, group in rows.groupby(rows["event_date"].dt.year):
        entry = {
            "rows_before": int(group["in_parent"].sum()),
            "rows_after": int(group["in_child"].sum()),
        }
        for p in tier4.PRODUCES:
            before, after = group[f"{p}_before"], group[f"{p}_after"]
            entry[p] = {
                "before": int(before.sum()),
                "after": int(after.sum()),
                "new": int((after & ~before).sum()),
                "lost": int((before & ~after).sum()),
            }
        years[str(int(year))] = entry
    return rows, years


def run(store_root, fill_report, out, scope):
    """Publish ``out`` and return the receipt text; a refusal never creates ``out``."""
    if os.path.lexists(out):
        raise inputs._refuse("out_exists", f"{out} already exists")
    if not out.parent.is_dir():
        raise inputs._refuse("out_parent_missing", f"{out.parent} is missing")
    catalog = store_root / "catalog.sqlite"
    if not catalog.is_file():
        raise inputs._refuse("catalog_missing", f"{catalog} is missing")
    raw = inputs._read_outside(fill_report / "receipt.json", "fill_receipt")
    try:
        fill = json.loads(raw)
    except ValueError, RecursionError:
        fill = None
    if not (
        isinstance(fill, dict)
        and fill.get("schema_version") == fill_store.PUBLISH_SCHEMA
        and all(isinstance(fill.get(k), str) for k in FILL_KEYS)
        and fill["source_scope"] == scope
        and fill["publish_scope"] != scope
    ):
        raise inputs._refuse("fill_receipt_invalid", "the fill report is not a publish receipt")
    uri = catalog.resolve().as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        require_compatible_catalog(conn)
        repository = Repository(conn, ArtifactStore(store_root), pin_snapshots=True)
        found = child.lineage(conn, repository, store_root, scope, fill)
        stored = inputs.read_stored(repository, found.parent.snapshot)
        # The legacy training modules print to stdout, which carries only the receipt.
        with contextlib.redirect_stdout(sys.stderr):
            built, binding = inputs.build(
                repository, found.child.snapshot, log=lambda m: decision("tier4", m)
            )
        staging = Path(tempfile.mkdtemp(prefix=out.name + ".partial-", dir=out.parent))
        try:
            rows, years = forecast_counts(stored, built)
            path = staging / "forecast_rows.parquet"
            rows.to_parquet(path, index=False)
            with path.open("rb") as handle:
                rows_sha = hashlib.file_digest(handle, "sha256").hexdigest()
            new = sum(e[p]["new"] for e in years.values() for p in tier4.PRODUCES)
            lost = sum(e[p]["lost"] for e in years.values() for p in tier4.PRODUCES)
            decision(
                "tier4",
                f"forecast rows: {len(rows)} keys, {new} new and {lost} lost forecasts",
            )
            published = child.commit(store_root, scope, found, built, staging)
            head = conn.execute(HEAD, (scope,)).fetchone()
            if head is None or head["snapshot_id"] != published["child_snapshot_id"]:
                raise errors.fail(
                    "SNAPSHOT_CONFLICT",
                    f"{scope} is no longer at the child",
                    details={"reason": "head_moved"},
                )
            receipt = {
                **binding,
                **published,
                "schema_version": SCHEMA,
                "scope": scope,
                "publish_scope": fill["publish_scope"],
                "source_snapshot_id": fill["source_snapshot_id"],
                "fill_receipt_sha256": hashlib.sha256(raw).hexdigest(),
                "forecast_rows_sha256": rows_sha,
                "forecast_years": years,
            }
            text = json.dumps(receipt, sort_keys=True) + "\n"
            (staging / "receipt.json").write_text(text)
            os.rename(staging, out)
            decision(
                "tier4",
                f"re-run the W0b check (experiments.tier4_oos_check) on "
                f"{published['child_snapshot_id']}; peak RSS "
                f"{getrusage(RUSAGE_SELF).ru_maxrss} kB",
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store-root", required=True, type=Path)
    parser.add_argument("--fill-report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scope", default="shadow")
    args = parser.parse_args(argv)
    try:
        text = run(args.store_root, args.fill_report, args.out, args.scope)
    except (errors.DataError, OpsError) as exc:
        refusal = {
            "refused": exc.code,
            "message": exc.problem.message,
            "details": exc.problem.details,
        }
    except tier4.Tier4Error as exc:
        refusal = {"refused": "tier4_build", "message": str(exc), "details": {}}
    else:
        sys.stdout.write(text)
        return 0
    print(json.dumps(refusal, sort_keys=True), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
