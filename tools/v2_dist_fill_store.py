"""Report a filled feature_panel into --out; --publish-scope also publishes it as a child snapshot.

    python3 tools/v2_dist_fill_store.py --store-root DIR --out NEW [--scope S] [--publish-scope NAME]
"""
import argparse
import dataclasses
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

from engine.v2.contracts import ObjectRef
from engine.v2.data import catalog, errors, manifests, objects, reference_catalog
from engine.v2.data.repository import Repository
from engine.v2.features import dist_fill, dist_fill_inputs
from engine.v2.foundation import (
    ArtifactError,
    ArtifactStore,
    SystemClock,
    content_hash,
    safe_relative_path,
)
from engine.v2.ops import catalog as ops_catalog
from engine.v2.ops.bootstrap import require_compatible_catalog
from engine.v2.ops.errors import OpsError
from engine.v2.research.progress import decision, stage

SCHEMA = "dist_fill_report.v1"
PANEL, PRICES = "feature_panel", "price_history"
OMITTED, PUBLISH_SCHEMA = "tier4_forecasts", "dist_fill_publish.v1"
SEAL_TABLE = "SELECT 1 FROM sqlite_master WHERE name = 'magnitude_search_records'"
SEAL_REFS = ("SELECT CASE WHEN length(CAST(ref_json AS BLOB)) <= 4096 THEN ref_json END "
             "FROM magnitude_search_records")
SEAL_SLOTS = " WHERE slot IN ('seal', 'driver-seal')"
MAX_OBJECT_BYTES = 512 << 20


def _refuse(code: str, message: str, reason: str):
    return errors.fail(code, message, details={"reason": reason})


def _sealed_check(conn, root: Path, *, every_slot: bool = False) -> None:
    ignored = 0
    if conn.execute(SEAL_TABLE).fetchone():
        for (ref_json,) in conn.execute(SEAL_REFS if every_slot else SEAL_REFS + SEAL_SLOTS):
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


def _publish(store, root: Path, parent, record, panel: Path, publish_scope: str, base_receipt_id: str) -> dict:
    ref = store.publish_bytes(panel.read_bytes(), schema_ref=objects.PARQUET_FRAGMENT_SCHEMA_REF)
    object_ref = ObjectRef(kind="parquet_fragment", object_id=ref.artifact_id,
                           content_hash=ref.content_hash, byte_size=ref.byte_size)
    contract = next(c for c in parent.contracts if c.contract_id == record.table_contract_ref.contract_id)
    inspection = objects.inspect_fragment(store, object_ref, contract, record.table_contract_ref, record.partition_key)
    base, table_ref = parent.snapshot.snapshot_id, record.table_contract_ref
    key = {"kind": "dist_fill_fragment", "base_snapshot_id": base, "object_content_hash": ref.content_hash}
    new = manifests.fragment_record(inspection, table_ref, input_receipt_refs=(), import_request_hash=content_hash(key))
    parent_panel = parent.table_manifests[PANEL].dataset_version_ref.dataset_version_id
    panel_version = manifests.dataset_manifest(
        table_ref, (new,), knowledge_mode="reconstructed", coverage_receipt_refs=(),
        availability_evidence_refs=(), parent_dataset_version_id=parent_panel)
    tables = {name: m for name, m in parent.table_manifests.items() if name != OMITTED}
    tables[PANEL] = panel_version
    carried = {m.dataset_version_ref.table_contract_ref.contract_id for name, m in tables.items() if name != PANEL}
    records = tuple(r for r in parent.records if r.table_contract_ref.contract_id in carried) + (new,)
    used = {r.table_contract_ref.contract_id for r in records}
    contracts = tuple(c for c in parent.contracts if c.contract_id in used)
    object_refs = tuple({r.object_ref.object_id: r.object_ref for r in records}.values())
    snapshot = manifests.snapshot_ref(
        tables, calendar_version=parent.snapshot.calendar_version,
        source_priority_version=parent.snapshot.source_priority_version,
        finality_receipt_refs=parent.snapshot.finality_receipt_refs, parent_snapshot_id=base)
    with closing(ops_catalog.connect(root / "catalog.sqlite", must_exist=True)) as conn:
        pins = reference_catalog.reference_inputs_for_receipt(conn, receipt_id=base_receipt_id)
        request_hash = content_hash({
            "kind": "dist_fill_panel", "publish_scope": publish_scope, "base_snapshot_id": base,
            "result_manifest_hash": snapshot.manifest_hash,
            "reference_inputs": [dataclasses.asdict(p) for p in pins]})
        receipt_id = "receipt_df_" + request_hash.removeprefix("sha256:")[:32]
        attempt = content_hash({"kind": "dist_fill_panel_attempt", "receipt_id": receipt_id})
        attempt_id = "attempt_df_" + attempt.removeprefix("sha256:")[:32]
        receipt = catalog.commit_snapshot(
            conn, scope=publish_scope, request_hash=request_hash, contracts=contracts,
            objects=object_refs, records=records, manifests=tuple(tables.values()),
            snapshot=snapshot, expected_head_snapshot_id=None, expected_head_generation=0,
            receipt_id=receipt_id, attempt_id=attempt_id, fence=1,
            fence_check=lambda c: _sealed_check(c, root, every_slot=True),
            clock=SystemClock(), store=store,
            record_references=lambda c, rid: reference_catalog.insert_reference_inputs(
                c, rid, pins),
            audit_partitions=False)
        committed = Repository(conn, store).resolve_full(receipt.snapshot_ref.snapshot_id)
    return {"publish_scope": publish_scope, "child_snapshot_id": receipt.snapshot_ref.snapshot_id,
            "child_feature_panel_manifest_hash":
                committed.snapshot.table_versions[PANEL].manifest_hash,
            "import_receipt_id": receipt.receipt_id,
            "omitted_tables": [OMITTED] if OMITTED in parent.table_manifests else []}


def _report(out: Path, scope: str, parent, loaded, publish=None) -> str:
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
        if publish is not None:
            store, root, publish_scope, base_receipt_id = publish
            with stage("publish"):
                child = _publish(store, root, parent, record, panel, publish_scope, base_receipt_id)
            decision("dist_fill_store", f"published {publish_scope} as child snapshot {child['child_snapshot_id']}; "
                                        f"omitted tables {child['omitted_tables']}")
            receipt = {**receipt, **child, "schema_version": PUBLISH_SCHEMA}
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
    parser.add_argument("--publish-scope", default=None)
    args = parser.parse_args(argv)
    publishing = args.publish_scope is not None
    try:
        if os.path.lexists(args.out):
            raise _refuse("CONTRACT_MISMATCH", "--out already exists", "out_exists")
        if not args.out.parent.is_dir():
            raise _refuse("CONTRACT_MISMATCH", "--out parent directory is missing", "out_parent_missing")
        if not (args.store_root / "catalog.sqlite").is_file():
            raise _refuse("CONTRACT_MISMATCH", "store has no catalog.sqlite", "catalog_missing")
        if publishing and args.publish_scope in ("", args.scope):
            raise _refuse("CONTRACT_MISMATCH", "publish scope must be new and non-empty", "publish_scope_invalid")
        store = ArtifactStore(args.store_root)
        with closing(sqlite3.connect((args.store_root / "catalog.sqlite").resolve().as_uri() + "?mode=ro",
                                     uri=True, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            _sealed_check(conn, args.store_root, every_slot=publishing)
            require_compatible_catalog(conn)
            repository = Repository(conn, store)
            parent = repository.resolve_full_pinned(args.scope)
            base_receipt = None
            if publishing:
                base_receipt = reference_catalog.committed_receipt_for_snapshot(
                    conn, scope=args.scope, snapshot_id=parent.snapshot.snapshot_id)
                if base_receipt is None:
                    raise _refuse("SNAPSHOT_NOT_READY", "source snapshot has no import receipt", "parent_receipt_missing")
            with stage("panel read+fill"):
                loaded = _load(repository, store, parent)
        publish = (store, args.store_root, args.publish_scope, base_receipt) if publishing else None
        with stage("report"):
            text = _report(args.out, args.scope, parent, loaded, publish)
    except (errors.DataError, OpsError) as exc:
        refusal = {"refused": exc.code, "message": exc.problem.message, "details": exc.problem.details}
        print(json.dumps(refusal, sort_keys=True), file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
