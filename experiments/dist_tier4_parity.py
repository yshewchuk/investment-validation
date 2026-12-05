"""Rebuild tier4_forecasts from a v2 snapshot and compare it with the snapshot's stored table.

``python3 -m experiments.dist_tier4_parity --store-root DIR --out NEW [--scope shadow]``
Exit 0 pass, 1 fail, 2 refused. Only a published receipt is a verdict: a crash also exits 1.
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

import numpy as np
import pandas as pd

from engine.data.features import tier4
from engine.v2.data import errors
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore
from engine.v2.ops.bootstrap import require_compatible_catalog
from engine.v2.ops.errors import OpsError
from engine.v2.research.progress import decision
from experiments import dist_tier4_inputs as inputs
from experiments.tier4_oos_refit import TOLERANCE

SCHEMA, KEYS = "dist_tier4_parity.v1", ["ticker", "event_date"]


def compare(built, stored):
    """Raw rows: one per mismatching cell, and one per key on one side only (``__key__``)."""
    merged = built.merge(stored, on=KEYS, how="outer", suffixes=("_new", "_old"), indicator=True)
    both, one = merged[merged["_merge"] == "both"], merged[merged["_merge"] != "both"]
    new = one["_merge"] == "left_only"
    sides = {k: np.where(new == (k == "built"), "present", "missing") for k in ("built", "stored")}
    parts = [one[KEYS].assign(column="__key__", **sides)]
    for column in [c for c in tier4.COLUMNS if c not in (*KEYS, "tier3_snapshot")]:
        ours, theirs = both[f"{column}_new"], both[f"{column}_old"]
        same = (ours.isna() & theirs.isna()) | (ours == theirs).fillna(False).astype(bool)
        if column in tier4.FORECAST_COLUMNS:
            same |= (ours - theirs).abs() <= TOLERANCE
        cells = {"built": ours[~same].astype("string"), "stored": theirs[~same].astype("string")}
        parts.append(both.loc[~same, KEYS].assign(column=column, **cells))
    text = dict.fromkeys(("ticker", "column", "built", "stored"), "string")
    return pd.concat(parts, ignore_index=True).astype({**text, "event_date": "datetime64[us]"})


def _publish(out, built, diffs, receipt):
    """Write the three artifacts beside ``out``, then rename once; returns the receipt text."""
    staging = Path(tempfile.mkdtemp(prefix=out.name + ".partial-", dir=out.parent))
    try:
        for key, name, frame in (("built", "tier4_forecasts", built), ("diffs", "diffs", diffs)):
            path = staging / f"{name}.parquet"
            frame.to_parquet(path, index=False)
            with path.open("rb") as handle:
                receipt[f"{key}_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
        text = json.dumps(receipt, sort_keys=True) + "\n"
        (staging / "receipt.json").write_text(text)
        os.rename(staging, out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return text


def run(store_root, out, scope):
    """``(receipt text, verdict)``; publishes ``out``. The stored table is read before the build."""
    if os.path.lexists(out):
        raise inputs._refuse("out_exists", f"{out} already exists")
    if not out.parent.is_dir():
        raise inputs._refuse("out_parent_missing", f"{out.parent} is not a directory")
    catalog = store_root / "catalog.sqlite"
    if not catalog.is_file():
        raise inputs._refuse("catalog_missing", f"{catalog} is not a file")
    uri = catalog.resolve().as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        require_compatible_catalog(conn)
        repository = Repository(conn, ArtifactStore(store_root), pin_snapshots=True)
        snapshot = repository.resolve_pinned(scope)
        stored = inputs.read_stored(repository, snapshot)
        # The legacy training modules print to stdout, which carries only the receipt.
        with contextlib.redirect_stdout(sys.stderr):
            built, binding = inputs.build(repository, snapshot, log=lambda m: decision("tier4", m))
    diffs = compare(built, stored)
    verdict = "pass" if diffs.empty and len(built) else "fail"
    decision("tier4", f"verdict {verdict}: {len(diffs)} diff rows")
    tier3 = stored["tier3_snapshot"].fillna("null").value_counts()
    hashes = dict(binding["table_manifest_hashes"])
    hashes[inputs.STORED] = snapshot.table_versions[inputs.STORED].manifest_hash
    receipt = {
        **binding,
        "table_manifest_hashes": hashes,
        "schema_version": SCHEMA,
        "scope": scope,
        "tolerance": TOLERANCE,
        "rows": {"built": len(built), "stored": len(stored)},
        "built_forecasts": {p: int(built[p].notna().sum()) for p in tier4.PRODUCES},
        "diff_rows": {k: int(v) for k, v in diffs["column"].value_counts().items()},
        "stored_tier3_snapshot_rows": {str(k): int(v) for k, v in tier3.items()},
        "verdict": verdict,
    }
    return _publish(out, built, diffs, receipt), verdict


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scope", default="shadow")
    args = parser.parse_args(argv)
    try:
        text, verdict = run(args.store_root, args.out, args.scope)
    except (errors.DataError, OpsError) as exc:
        problem = exc.problem
        refusal = {"refused": exc.code, "message": problem.message, "details": problem.details}
    except tier4.Tier4Error as exc:
        refusal = {"refused": "tier4_build", "message": str(exc), "details": {}}
    else:
        sys.stdout.write(text)
        return 0 if verdict == "pass" else 1
    print(json.dumps(refusal, sort_keys=True), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
