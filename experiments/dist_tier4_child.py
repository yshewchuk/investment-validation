"""Publish a rebuilt tier-4 table as a child of the fill report's child on an unsealed copy.
``lineage`` checks the chain; ``commit`` publishes and moves the scope. Refusals are DataError.
A failed commit transaction leaves the head; after it, calling both again returns the result.
"""

import contextlib
import dataclasses
import hashlib
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from engine.data.features import tier4
from engine.v2.contracts import ObjectRef
from engine.v2.data import catalog, errors, manifests, objects, reference_catalog
from engine.v2.data.query import ARROW_TYPES
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore, SystemClock, content_hash
from engine.v2.ops import catalog as ops_catalog
from engine.v2.research.progress import decision, stage
from tools import v2_dist_fill_store as fill_store

OMITTED = "tier4_forecasts"


def _refuse(reason, message, code="CONTRACT_MISMATCH"):
    return errors.fail(code, message, details={"reason": reason})


@dataclasses.dataclass(frozen=True)
class Lineage:
    child: Any
    parent: Any
    record: Any
    contract: Any
    expected_generation: int
    pins: Any


def lineage(conn, repository, store_root, scope, fill) -> Lineage:
    """Seal check (every slot) first, then steps 3a-3e.

    ``fill`` is the parsed fill receipt, shape-checked by the caller.
    """
    fill_store.sealed_check(conn, store_root, every_slot=True)
    c1, p, publish = fill["child_snapshot_id"], fill["source_snapshot_id"], fill["publish_scope"]
    child = repository.resolve_full_pinned(publish)
    panel = getattr(child.snapshot.table_versions.get("feature_panel"), "manifest_hash", None)
    got = reference_catalog.committed_receipt_for_snapshot(conn, scope=publish, snapshot_id=c1)
    want = (c1, fill["child_feature_panel_manifest_hash"], fill["import_receipt_id"])
    if (child.snapshot.snapshot_id, panel, got) != want or OMITTED in child.table_manifests:
        raise _refuse("fill_child_mismatch", f"{publish} is not the fill report's child")
    if child.snapshot.parent_snapshot_id != p:
        raise _refuse("fill_parent_mismatch", f"the child's parent is not {p}")
    sql = "SELECT snapshot_id, generation FROM data_snapshot_heads WHERE scope = ?"
    head = conn.execute(sql, (scope,)).fetchone()
    if head is None:
        raise _refuse("scope_missing", f"{scope} has no head", "SNAPSHOT_NOT_READY")
    replay = head["snapshot_id"] != p
    if replay and repository.resolve(head["snapshot_id"]).parent_snapshot_id != c1:
        raise _refuse("head_moved", f"{scope} is not at {p}", "SNAPSHOT_CONFLICT")
    if replay:
        decision("tier4", f"replay: {scope} already holds the child of {c1}")
    expected = head["generation"] - int(replay)
    parent = repository.resolve_full(p)
    if OMITTED not in parent.table_manifests:
        raise _refuse("table_missing", f"{p} has no {OMITTED}")
    ref = parent.table_manifests[OMITTED].dataset_version_ref.table_contract_ref
    found = [r for r in parent.records if r.table_contract_ref == ref]
    if len(found) != 1:
        raise _refuse("tier4_fragments", f"{OMITTED} must be exactly one fragment")
    pins = reference_catalog.reference_inputs_for_receipt(
        conn, receipt_id=fill["import_receipt_id"])
    contract = next(c for c in parent.contracts if c.contract_id == ref.contract_id)
    return Lineage(child, parent, found[0], contract, expected, pins)


def _fragment(store, staging, frame, record, contract, c1):
    """Step 5's parquet, published as one fragment; returns ``(sha256, fragment record)``."""
    names = [c.name for c in contract.columns]
    types = [(c.name, ARROW_TYPES.get(c.physical_type, pa.string())) for c in contract.columns]
    path = staging / f"{OMITTED}.parquet"
    table = pa.Table.from_pandas(frame[names], schema=pa.schema(types), preserve_index=False)
    pq.write_table(table, path)
    if path.stat().st_size > fill_store.MAX_OBJECT_BYTES:
        raise _refuse(
            "output_too_large", "rebuilt tier-4 exceeds the byte cap", "RESULT_LIMIT_EXCEEDED")
    data = path.read_bytes()
    pub = store.publish_bytes(data, schema_ref=objects.PARQUET_FRAGMENT_SCHEMA_REF)
    ref = ObjectRef(kind="parquet_fragment", object_id=pub.artifact_id,
                    content_hash=pub.content_hash, byte_size=pub.byte_size)
    inspection = objects.inspect_fragment(store, ref, contract, record.table_contract_ref,
                                          record.partition_key)
    key = {"kind": "dist_tier4_fragment", "base_snapshot_id": c1,
           "object_content_hash": pub.content_hash}
    new = manifests.fragment_record(inspection, record.table_contract_ref, input_receipt_refs=(),
                                    import_request_hash=content_hash(key))
    return hashlib.sha256(data).hexdigest(), new


def commit(store_root, scope, found, frame, staging) -> dict:
    """Publish ``frame`` after ``found``'s child, moving ``scope``; returns the receipt fields."""
    if [q for q in tier4.PRODUCES if not frame[q].notna().any()]:
        raise _refuse("empty_build", "a producer has no non-null value")
    catalog_path, store = store_root / "catalog.sqlite", ArtifactStore(store_root)
    child, parent, record, contract = found.child, found.parent, found.record, found.contract
    c1, p, pins = child.snapshot.snapshot_id, parent.snapshot.snapshot_id, found.pins
    with stage("publish"):
        sha, new = _fragment(store, staging, frame, record, contract, c1)
        base = parent.table_manifests[OMITTED].dataset_version_ref.dataset_version_id
        version = manifests.dataset_manifest(
            record.table_contract_ref, (new,), knowledge_mode="reconstructed",
            coverage_receipt_refs=(), availability_evidence_refs=(), parent_dataset_version_id=base)
        tables = {**child.table_manifests, OMITTED: version}
        snapshot = manifests.snapshot_ref(
            tables, calendar_version=child.snapshot.calendar_version,
            source_priority_version=child.snapshot.source_priority_version,
            finality_receipt_refs=child.snapshot.finality_receipt_refs, parent_snapshot_id=c1)
        records = (*child.records, new)
        objs = tuple({r.object_ref.object_id: r.object_ref for r in records}.values())
        request = content_hash({
            "kind": "dist_tier4_publish", "scope": scope, "base_snapshot_id": c1,
            "result_manifest_hash": snapshot.manifest_hash,
            "reference_inputs": [dataclasses.asdict(pin) for pin in found.pins]})
        rid = "receipt_dt_" + request.removeprefix("sha256:")[:32]
        attempt = content_hash({"kind": "dist_tier4_publish_attempt", "receipt_id": rid})
        refs = lambda c, r: reference_catalog.insert_reference_inputs(c, r, pins)  # noqa: E731
        with contextlib.closing(ops_catalog.connect(catalog_path, must_exist=True)) as rw:
            done = catalog.commit_snapshot(
                rw, scope=scope, request_hash=request, contracts=(*child.contracts, contract),
                objects=objs, records=records, manifests=tuple(tables.values()),
                snapshot=snapshot, expected_head_snapshot_id=p,
                expected_head_generation=found.expected_generation, receipt_id=rid,
                attempt_id="attempt_dt_" + attempt.removeprefix("sha256:")[:32], fence=1,
                fence_check=lambda c: fill_store.sealed_check(c, store_root, every_slot=True),
                record_references=refs, clock=SystemClock(), store=store,
                audit_partitions=False)
            committed = Repository(
                rw, store, pin_snapshots=True).resolve_full(done.snapshot_ref.snapshot_id).snapshot
            production = committed.table_versions[OMITTED].manifest_hash
    decision("tier4", f"published {scope} as {committed.snapshot_id}; production_hash {production}")
    return {"child_snapshot_id": committed.snapshot_id, "production_hash": production,
            "parent_tier4_manifest_hash": parent.snapshot.table_versions[OMITTED].manifest_hash,
            "tier4_parquet_sha256": sha}
