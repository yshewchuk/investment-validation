"""experiments/dist_tier4_child.py: the lineage check and the child commit on the real fill chain.

The chain runs the real fill tool; the tier-4 frame is hand-written, so no build runs here.
"""

import dataclasses
import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from engine.data.features import tier4
from engine.v2.data import catalog, errors, manifests, reference_catalog
from engine.v2.data.repository import Repository
from engine.v2.foundation import content_hash
from experiments import dist_tier4_child as tool
from experiments import dist_tier4_inputs as inputs
from tests.data_scan_support import contract_for
from tests.ops_support import FakeClock
from tests.v2.integration.test_dist_fill_store import (
    ORIGINAL_PIN,
    _checkpoint,
    _heads_by_scope,
    _insert_seal,
    _row,
    _write_seal_file,
)
from tests.v2.integration.test_dist_fill_store import _run as fill_run
from tests.v2.integration.test_dist_fill_store import _setup as fill_setup

OMITTED = "tier4_forecasts"
DAY = pd.Timestamp("2020-06-01")
TABLES = ("securities", "feature_panel", OMITTED)


def _frame():
    """Two valid tier4 rows over every contract column, with each producer non-null."""
    contract = contract_for(OMITTED)
    over = {p: 1.5 for p in tier4.PRODUCES}
    rows = [_row(contract, ticker, DAY, **over) for ticker in ("ZZUNC", "ZZCOV")]
    return tier4.normalize(pd.DataFrame(rows)[list(tier4.COLUMNS)])


def _make_chain(tmp_path, tables=TABLES):
    """A fill-published chain: the shadow head holds ``tables``; the fill report is tmp/fill."""
    conn, store, root = fill_setup(tmp_path, tables=tables)
    report = tmp_path / "fill"
    assert fill_run(root, report, "--publish-scope", "distfill") == 0
    return SimpleNamespace(conn=conn, store=store, root=root, report=report, tmp=tmp_path,
                           heads=_heads_by_scope(root))


@pytest.fixture
def chain(tmp_path):
    return _make_chain(tmp_path)


def _fill(chain):
    return json.loads((chain.report / "receipt.json").read_text())


def _lineage(chain, fill=None, scope="shadow"):
    repo = Repository(chain.conn, chain.store)
    fill = _fill(chain) if fill is None else fill
    return tool.lineage(chain.conn, repo, chain.root, scope, fill)


def _staging(chain, name):
    path = chain.tmp / name
    path.mkdir()
    return path


def _commit(chain, found, name="staging"):
    return tool.commit(chain.root, "shadow", found, _frame(), _staging(chain, name))


def _refusal(exc):
    return exc.value.code, exc.value.problem.details["reason"]


def _object_files(root):
    return sorted(str(p.relative_to(root)) for p in (root / "objects").rglob("*") if p.is_file())


def _child(conn, store, parent_scope, publish, receipt_id, expected=(None, 0)):
    """Commit ``parent_scope``'s snapshot minus tier4_forecasts on ``publish``, pinned."""
    parent = Repository(conn, store).resolve_full_pinned(parent_scope)
    drop = parent.table_manifests[OMITTED].dataset_version_ref.table_contract_ref.contract_id
    tables = {n: m for n, m in parent.table_manifests.items() if n != OMITTED}
    records = tuple(r for r in parent.records if r.table_contract_ref.contract_id != drop)
    contracts = tuple(c for c in parent.contracts if c.contract_id != drop)
    snap = parent.snapshot
    snapshot = manifests.snapshot_ref(
        tables, calendar_version=snap.calendar_version,
        source_priority_version=snap.source_priority_version,
        finality_receipt_refs=snap.finality_receipt_refs, parent_snapshot_id=snap.snapshot_id)
    objs = tuple({r.object_ref.object_id: r.object_ref for r in records}.values())
    catalog.commit_snapshot(
        conn, scope=publish, request_hash=content_hash({"kind": "test_child", "id": receipt_id}),
        contracts=contracts, objects=objs, records=records, manifests=tuple(tables.values()),
        snapshot=snapshot, expected_head_snapshot_id=expected[0],
        expected_head_generation=expected[1], receipt_id=receipt_id, attempt_id="att-" + receipt_id,
        fence=1, fence_check=lambda _c: None, clock=FakeClock(), store=store,
        record_references=lambda c, rid: reference_catalog.insert_reference_inputs(
            c, rid, [ORIGINAL_PIN]),
        audit_partitions=False)
    _checkpoint(conn)


def test_the_fill_chain_publishes_a_child_on_the_shadow_head(chain):
    fill = _fill(chain)
    p, c1 = fill["source_snapshot_id"], fill["child_snapshot_id"]
    staging = _staging(chain, "one")
    result = tool.commit(chain.root, "shadow", _lineage(chain), _frame(), staging)
    c2, generation = _heads_by_scope(chain.root)["shadow"]
    assert result["child_snapshot_id"] == c2
    assert c2 != p
    assert generation == chain.heads["shadow"][1] + 1
    assert _heads_by_scope(chain.root)["distfill"] == chain.heads["distfill"]
    repo = Repository(chain.conn, chain.store)
    child, parent = repo.resolve_full(c2), repo.resolve_full(p)
    assert child.snapshot.parent_snapshot_id == c1
    c1_tables = repo.resolve_full(c1).snapshot.table_versions
    assert set(child.snapshot.table_versions) == set(c1_tables) | {OMITTED}
    for name, version in c1_tables.items():
        assert child.snapshot.table_versions[name].manifest_hash == version.manifest_hash, name
    pd.testing.assert_frame_equal(inputs.read_stored(repo, child.snapshot),
                                  tier4.normalize(_frame()))
    production = child.snapshot.table_versions[OMITTED].manifest_hash
    assert result["production_hash"] == production
    assert production != parent.snapshot.table_versions[OMITTED].manifest_hash
    assert reference_catalog.reference_inputs_for_snapshot(
        chain.conn, scope="shadow", snapshot_id=c2) == (ORIGINAL_PIN,)
    parquet = (staging / f"{OMITTED}.parquet").read_bytes()
    assert result["tier4_parquet_sha256"] == hashlib.sha256(parquet).hexdigest()


def test_a_replay_gives_the_identical_result_and_leaves_the_head(chain):
    first = _commit(chain, _lineage(chain), "first")
    heads = _heads_by_scope(chain.root)
    again = _lineage(chain)
    assert again.expected_generation == chain.heads["shadow"][1]
    assert _commit(chain, again, "second") == first
    assert _heads_by_scope(chain.root) == heads


def test_a_seal_added_after_lineage_refuses_the_commit(chain):
    found = _lineage(chain)
    _write_seal_file(chain.root, "seal/sealed.json")
    _insert_seal(chain.conn, "seal", json.dumps({"storage_key": "seal/sealed.json"}))
    _checkpoint(chain.conn)
    with pytest.raises(errors.DataError) as exc:
        _commit(chain, found)
    assert _refusal(exc) == ("SNAPSHOT_CONFLICT", "store_sealed")
    assert _heads_by_scope(chain.root) == chain.heads
    with pytest.raises(errors.DataError) as exc:
        _lineage(chain)
    assert _refusal(exc) == ("SNAPSHOT_CONFLICT", "store_sealed")


def test_a_seal_present_before_lineage_refuses_it(chain):
    objects_before = _object_files(chain.root)
    _write_seal_file(chain.root, "seal/sealed.json")
    _insert_seal(chain.conn, "seal", json.dumps({"storage_key": "seal/sealed.json"}))
    _checkpoint(chain.conn)
    with pytest.raises(errors.DataError) as exc:
        _lineage(chain)
    assert _refusal(exc) == ("SNAPSHOT_CONFLICT", "store_sealed")
    assert _heads_by_scope(chain.root) == chain.heads
    assert _object_files(chain.root) == objects_before


def test_a_duplicated_tier4_fragment_in_the_parent_is_refused(chain, monkeypatch):
    parent_id = _fill(chain)["source_snapshot_id"]
    real = Repository.resolve_full

    def with_duplicate(self, snapshot_id):
        resolved = real(self, snapshot_id)
        if snapshot_id != parent_id:
            return resolved
        ref = resolved.table_manifests[OMITTED].dataset_version_ref.table_contract_ref
        (record,) = [r for r in resolved.records if r.table_contract_ref == ref]
        return dataclasses.replace(resolved, records=(*resolved.records, record))

    monkeypatch.setattr(Repository, "resolve_full", with_duplicate)
    with pytest.raises(errors.DataError) as exc:
        _lineage(chain)
    assert _refusal(exc) == ("CONTRACT_MISMATCH", "tier4_fragments")
    assert _heads_by_scope(chain.root) == chain.heads


def test_a_fault_inside_the_commit_leaves_the_head_and_a_retry_succeeds(chain, monkeypatch):
    real = reference_catalog.insert_reference_inputs

    def boom(*_args, **_kwargs):
        raise RuntimeError("injected after the receipt row")

    monkeypatch.setattr(reference_catalog, "insert_reference_inputs", boom)
    found = _lineage(chain)
    with pytest.raises(RuntimeError, match="injected"):
        _commit(chain, found, "faulted")
    assert _heads_by_scope(chain.root) == chain.heads
    monkeypatch.setattr(reference_catalog, "insert_reference_inputs", real)
    result = _commit(chain, _lineage(chain), "clean")
    generation = chain.heads["shadow"][1] + 1
    assert _heads_by_scope(chain.root)["shadow"] == (result["child_snapshot_id"], generation)


def test_an_oversized_rebuild_is_refused_before_anything_is_published(chain, monkeypatch):
    found = _lineage(chain)
    objects_before = _object_files(chain.root)
    monkeypatch.setattr(tool.fill_store, "MAX_OBJECT_BYTES", 16)
    with pytest.raises(errors.DataError) as exc:
        _commit(chain, found, "oversized")
    assert _refusal(exc) == ("RESULT_LIMIT_EXCEEDED", "output_too_large")
    assert _heads_by_scope(chain.root) == chain.heads
    assert _object_files(chain.root) == objects_before


def test_an_empty_producer_is_refused_before_anything_is_published(chain):
    found = _lineage(chain)
    objects_before = _object_files(chain.root)
    frame = _frame()
    frame[tier4.PRODUCES[0]] = None
    with pytest.raises(errors.DataError) as exc:
        tool.commit(chain.root, "shadow", found, frame, _staging(chain, "empty"))
    assert _refusal(exc) == ("CONTRACT_MISMATCH", "empty_build")
    assert _heads_by_scope(chain.root) == chain.heads
    assert _object_files(chain.root) == objects_before


@pytest.mark.parametrize(("changes", "reason"), [
    ({"child_snapshot_id": "snap-other"}, "fill_child_mismatch"),
    ({"child_feature_panel_manifest_hash": "sha256:" + "00" * 32}, "fill_child_mismatch"),
    ({"import_receipt_id": "other-receipt"}, "fill_child_mismatch"),
    ({"source_snapshot_id": "snap-other"}, "fill_parent_mismatch"),
])
def test_a_fill_report_that_does_not_match_the_chain_is_refused(chain, changes, reason):
    with pytest.raises(errors.DataError) as exc:
        _lineage(chain, {**_fill(chain), **changes})
    assert _refusal(exc) == ("CONTRACT_MISMATCH", reason)
    assert _heads_by_scope(chain.root) == chain.heads


def test_a_scope_without_a_head_is_refused(chain):
    with pytest.raises(errors.DataError) as exc:
        _lineage(chain, scope="elsewhere")
    assert _refusal(exc) == ("SNAPSHOT_NOT_READY", "scope_missing")


def test_a_head_that_moved_off_the_parent_is_refused(chain):
    parent_id, generation = chain.heads["shadow"]
    _child(chain.conn, chain.store, "shadow", "shadow", "moved-r1",
           expected=(parent_id, generation))
    moved = _heads_by_scope(chain.root)
    with pytest.raises(errors.DataError) as exc:
        _lineage(chain)
    assert _refusal(exc) == ("SNAPSHOT_CONFLICT", "head_moved")
    assert _heads_by_scope(chain.root) == moved


def test_a_parent_without_tier4_is_refused(tmp_path):
    chain = _make_chain(tmp_path, tables=("securities", "feature_panel"))
    with pytest.raises(errors.DataError) as exc:
        _lineage(chain)
    assert _refusal(exc) == ("CONTRACT_MISMATCH", "table_missing")
    assert _heads_by_scope(chain.root) == chain.heads


def test_missing_reference_inputs_are_refused(chain, monkeypatch):
    def no_pins(*_args, **_kwargs):
        raise errors.fail("SNAPSHOT_NOT_READY", "no reference inputs",
                          details={"reason": "reference_inputs_missing"})

    monkeypatch.setattr(reference_catalog, "reference_inputs_for_receipt", no_pins)
    with pytest.raises(errors.DataError) as exc:
        _lineage(chain)
    assert _refusal(exc) == ("SNAPSHOT_NOT_READY", "reference_inputs_missing")
    assert _heads_by_scope(chain.root) == chain.heads
