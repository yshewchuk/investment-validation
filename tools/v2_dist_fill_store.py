"""Report a filled feature_panel (dist_fill_report.v1) into a new --out directory; no store writes.

    python3 tools/v2_dist_fill_store.py --store-root DIR --out NEW [--scope S]
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.v2.data import errors, objects
from engine.v2.data.repository import Repository
from engine.v2.features import dist_fill, dist_fill_inputs
from engine.v2.foundation import ArtifactError, ArtifactStore, safe_relative_path
from engine.v2.ops.bootstrap import require_compatible_catalog
from engine.v2.ops.errors import OpsError
from engine.v2.research.progress import decision, stage

SCHEMA = "dist_fill_report.v1"
PANEL, PRICES = "feature_panel", "price_history"
SEAL_TABLE = "SELECT 1 FROM sqlite_master WHERE name = 'magnitude_search_records'"
SEAL_REFS = ("SELECT CASE WHEN length(CAST(ref_json AS BLOB)) <= 4096 THEN ref_json END "
             "FROM magnitude_search_records WHERE slot IN ('seal', 'driver-seal')")
MAX_OBJECT_BYTES = 512 << 20


def _refuse(code: str, message: str, reason: str):
    return errors.fail(code, message, details={"reason": reason})


def _sealed_check(conn, root: Path) -> None:
    ignored = 0
    if conn.execute(SEAL_TABLE).fetchone():
        for (ref_json,) in conn.execute(SEAL_REFS):
            try:
                key = json.loads(ref_json)["storage_key"]
                safe_relative_path(key)
                present = (root / key).exists()
            except (ArtifactError, KeyError, TypeError, ValueError):
                present = True
            if present:
                raise _refuse("SNAPSHOT_CONFLICT", "store holds a sealed search artifact", "store_sealed")
            ignored += 1
    if ignored:
        decision("dist_fill_store", f"ignored {ignored} seal record(s) whose artifact is absent")


def _load(repository, store, parent):
    if any(name not in parent.table_manifests for name in (PANEL, PRICES)):
        raise _refuse("CONTRACT_MISMATCH", "snapshot lacks feature_panel or price_history", "table_missing")
    ref = parent.table_manifests[PANEL].dataset_version_ref.table_contract_ref
    found = [r for r in parent.records if r.table_contract_ref == ref]
    if len(found) != 1:
        raise _refuse("CONTRACT_MISMATCH", "feature_panel must be exactly one fragment", "panel_fragments")
    record = found[0]
    if record.object_ref.byte_size > MAX_OBJECT_BYTES:
        raise _refuse("RESULT_LIMIT_EXCEEDED", "feature_panel exceeds the byte cap", "panel_too_large")
    path = objects.verify_object_path(store, record.object_ref)
    meta = pq.ParquetFile(path).metadata
    if sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups)) > MAX_OBJECT_BYTES:
        raise _refuse("RESULT_LIMIT_EXCEEDED", "feature_panel exceeds the byte cap", "panel_too_large")
    table = pq.read_table(path)
    needed = ["ticker", "date", *dist_fill_inputs.LEGACY_PRICE_COLUMNS]
    if not set(needed) <= set(table.column_names):
        raise _refuse("CONTRACT_MISMATCH", "feature_panel lacks required columns", "panel_columns")
    panel = table.select(needed).to_pandas(ignore_metadata=True)
    loader = dist_fill_inputs.price_history_loader(repository, parent.snapshot,
                                                   max_object_bytes=MAX_OBJECT_BYTES)
    filled, rows = dist_fill.fill_missing_dist(panel, loader)
    cells = {}
    for column in dist_fill.FILL_COLUMNS:
        mask = np.isfinite(filled[column].to_numpy(float)) & panel[column].isna().to_numpy()
        index = table.schema.get_field_index(column)
        field = table.schema.field(index)
        new = pa.array(filled[column].to_numpy(float), type=field.type, from_pandas=True)
        table = table.set_column(index, field, pc.if_else(pa.array(mask), new, table.column(index)))
        cells[column] = int(mask.sum())
    if not any(cells.values()):
        raise _refuse("CONTRACT_MISMATCH", "dist_fill filled no cell", "empty_fill")
    return record, table, rows, cells, meta.row_group(0).num_rows


def _report(out: Path, scope: str, parent, loaded) -> str:
    record, table, rows, cells, group = loaded
    staging = Path(tempfile.mkdtemp(prefix=out.name + ".partial-", dir=out.parent))
    try:
        panel = staging / "feature_panel.parquet"
        pq.write_table(table, panel, row_group_size=group)
        if panel.stat().st_size > MAX_OBJECT_BYTES:
            raise _refuse("RESULT_LIMIT_EXCEEDED", "filled feature_panel exceeds the byte cap", "output_too_large")
        rows.to_parquet(staging / "rows.parquet", index=False)
        panel_years = pd.to_datetime(table.column("date").to_pandas()).dt.year.to_numpy()
        seen, statuses = pd.to_datetime(rows["date"]).dt.year.to_numpy(), rows["status"].to_numpy()
        years = {str(y): {"panel_rows": int((panel_years == y).sum()),
                          **{s: int(((seen == y) & (statuses == s)).sum()) for s in dist_fill.STATUSES}}
                 for y in sorted({int(y) for y in panel_years})}
        with panel.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        receipt = {"schema_version": SCHEMA, "source_scope": scope, "filled_cells": cells,
                   "source_snapshot_id": parent.snapshot.snapshot_id, "years": years,
                   "source_feature_panel_content_hash": record.object_ref.content_hash,
                   "price_history_manifest_hash": parent.snapshot.table_versions[PRICES].manifest_hash,
                   "feature_panel_sha256": digest}
        text = json.dumps(receipt, sort_keys=True) + "\n"
        (staging / "receipt.json").write_text(text)
        os.rename(staging, out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scope", default="shadow")
    args = parser.parse_args(argv)
    try:
        if os.path.lexists(args.out):
            raise _refuse("CONTRACT_MISMATCH", "--out already exists", "out_exists")
        if not args.out.parent.is_dir():
            raise _refuse("CONTRACT_MISMATCH", "--out parent directory is missing", "out_parent_missing")
        if not (args.store_root / "catalog.sqlite").is_file():
            raise _refuse("CONTRACT_MISMATCH", "store has no catalog.sqlite", "catalog_missing")
        store = ArtifactStore(args.store_root)
        with closing(sqlite3.connect((args.store_root / "catalog.sqlite").resolve().as_uri() + "?mode=ro",
                                     uri=True, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            _sealed_check(conn, args.store_root)
            require_compatible_catalog(conn)
            repository = Repository(conn, store)
            parent = repository.resolve_full_pinned(args.scope)
            with stage("panel read+fill"):
                loaded = _load(repository, store, parent)
        with stage("report"):
            text = _report(args.out, args.scope, parent, loaded)
    except (errors.DataError, OpsError) as exc:
        refusal = {"refused": exc.code, "message": exc.problem.message, "details": exc.problem.details}
        print(json.dumps(refusal, sort_keys=True), file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
