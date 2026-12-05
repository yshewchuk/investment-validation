"""tools/v2_dist_fill_store.py end to end on a real catalog, store and price_history capture.
# packages: engine.v2.data, engine.v2.features, engine.v2.foundation, engine.v2.ops
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine.data.features import panel as legacy
from engine.v2.data import catalog, objects, reference_catalog
from engine.v2.data.query import ARROW_TYPES
from engine.v2.data.reference_catalog import ReferenceInput
from engine.v2.data.repository import Repository
from engine.v2.features.dist_fill import FILL_COLUMNS
from engine.v2.foundation import ArtifactStore
from engine.v2.ops.bootstrap import open_catalog
from engine.v2.ops.catalog import transaction
from engine.v2.ops.price_history_store import capture
from tests.data_scan_support import (
    commit_tables,
    contract_for,
    contract_ref_for,
    publish_and_inspect,
)
from tests.ops_support import FakeClock
from tests.v2.features.test_dist_fill import _events, _prices, _write_px
from tools import v2_dist_fill_store as tool

PX = _prices()
SECURITIES = dict(ticker="AAPL", year=2024, first_date=None, last_date=None, mcap_usd=1.5e9,
                  mcap_log=21.1, mcap_raw=1.5, mcap_unit_era="billions", mcap_quantized=False,
                  n_obs=250, src="orats")
COVERED = {"dist_high": 1.5, "dist_ema": 2.5, "ret5": 0.01, "ret10": 0.02, "ret20": 0.03}
# (ticker, price index of the event date, legacy overrides). ZZUNC has history, ZZNOH none, ZZCOV covered.
PANEL_EVENTS = [("ZZCOV", 301, COVERED), ("ZZCOV", 370, COVERED), ("ZZNOH", 301, {}), ("ZZNOH", 330, {}),
                ("ZZUNC", 100, {}), ("ZZUNC", 301, {}), ("ZZUNC", 370, {})]
ORIGINAL_PIN = ReferenceInput(kind="calendar", legacy_path="calendar.csv", object_id="art_cal",
                              content_hash="sha256:" + "cd" * 32, byte_size=5)


def _row(contract, ticker: str, day, **overrides) -> dict:
    """One row over every declared column: overrides, the ticker, then typed defaults.

    Floats default to finite 0.0 unless the column is nullable (then NaN); strings and timestamps
    are never NaN, so the row passes the contract wherever a non-nullable column is involved."""
    row = {}
    for column in contract.columns:
        name, kind = column.name, ARROW_TYPES.get(column.physical_type, pa.string())
        if name in overrides:
            row[name] = overrides[name]
        elif name == "ticker":
            row[name] = ticker
        elif pa.types.is_timestamp(kind):
            row[name] = day
        elif name == "date":
            row[name] = day.strftime("%Y-%m-%d")
        elif pa.types.is_floating(kind):
            row[name] = np.nan if column.nullable else 0.0
        elif pa.types.is_integer(kind):
            row[name] = 1
        elif pa.types.is_boolean(kind):
            row[name] = False
        else:
            row[name] = None if column.nullable else ticker
    return row


def _record(store, name: str, contract, panel_events=PANEL_EVENTS):
    if name == "securities":
        rows, key = [SECURITIES], "2024"
    elif name == "feature_panel":
        rows = [_row(contract, t, PX.date.iloc[i], **o) for t, i, o in panel_events]
        key = "all"
    else:
        rows, key = [_row(contract, "ZZUNC", PX.date.iloc[301])], "all"
    return publish_and_inspect(store, contract, contract_ref_for(contract), rows, key)


def _setup(tmp_path: Path, *, tables=("securities", "feature_panel", "tier4_forecasts"), captured=("ZZUNC",),
           panel_events=PANEL_EVENTS):
    """A catalog under tmp_path/store: a shadow head holding ``tables`` plus a real capture of ``captured``."""
    root = tmp_path / "store"
    root.mkdir()
    clock = FakeClock()
    conn = open_catalog(root / "catalog.sqlite", clock=clock)
    store = ArtifactStore(root)
    contracts = {name: contract_for(name) for name in tables}
    records = {name: [_record(store, name, contracts[name], panel_events)] for name in tables}
    commit_tables(conn, clock, records, contracts, scope="shadow", receipt_id="base-r1")
    with transaction(conn):
        reference_catalog.insert_reference_inputs(conn, "base-r1", [ORIGINAL_PIN])
    if captured:
        source = tmp_path / "legacy"
        px_dir = source / "earnings_predictions" / "data" / "raw" / "yfinance"
        for ticker in captured:
            _write_px(px_dir, ticker, PX)
        report = capture(conn, store, source, root=tmp_path, scope="shadow", clock=clock)
        assert report["by_outcome"] == {"added": len(captured)}
    return conn, store, root


def _oracle(tmp_path: Path):
    """The legacy builder's features for ZZUNC's three event dates over the same price series."""
    _write_px(tmp_path / "oracle", "ZZUNC", PX)
    dates = PX.date.iloc[[100, 301, 370]]
    return legacy.add_runup_features(_events("ZZUNC", dates), px_dir=tmp_path / "oracle", as_of_column="date")


def _run(root: Path, out: Path, *extra: str) -> int:
    return tool.main(["--store-root", str(root), "--out", str(out), *extra])


def _heads(root: Path):
    conn = sqlite3.connect(root / "catalog.sqlite")
    try:
        heads = conn.execute("SELECT scope, snapshot_id, generation FROM data_snapshot_heads ORDER BY scope")
        count = conn.execute("SELECT COUNT(*) FROM data_snapshots").fetchone()[0]
        return heads.fetchall(), count
    finally:
        conn.close()


def _state(root: Path):
    files = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                   if p.is_file() and not p.name.startswith("catalog.sqlite"))
    return _heads(root), files


def _object_files(root: Path):
    return sorted(str(p.relative_to(root)) for p in (root / "objects").rglob("*") if p.is_file())


def _checkpoint(conn) -> None:
    """Fold the writer's WAL into catalog.sqlite so its bytes are the whole catalog state."""
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _catalog_bytes(root: Path) -> bytes:
    return (root / "catalog.sqlite").read_bytes()


def _heads_by_scope(root: Path) -> dict:
    return {scope: (snapshot_id, generation) for scope, snapshot_id, generation in _heads(root)[0]}


def _panel_record(resolved):
    ref = resolved.table_manifests["feature_panel"].dataset_version_ref.table_contract_ref
    (record,) = [r for r in resolved.records if r.table_contract_ref == ref]
    return record


PUBLISH_KEYS = {"schema_version", "source_scope", "source_snapshot_id", "source_feature_panel_content_hash",
                "price_history_manifest_hash", "feature_panel_sha256", "filled_cells", "years", "publish_scope",
                "child_snapshot_id", "child_feature_panel_manifest_hash", "import_receipt_id", "omitted_tables"}


def _journal_mode(root: Path) -> str:
    conn = sqlite3.connect(root / "catalog.sqlite")
    try:
        return conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()


def _partials(tmp_path: Path):
    return [p.name for p in tmp_path.iterdir() if ".partial-" in p.name]


def _insert_seal(conn, slot: str, ref_json: str) -> None:
    conn.execute("CREATE TABLE magnitude_search_records (run_id TEXT, slot TEXT, ref_json TEXT)")
    conn.execute("INSERT INTO magnitude_search_records VALUES ('run-1', ?, ?)", (slot, ref_json))


def _write_seal_file(root: Path, key: str) -> None:
    (root / key).parent.mkdir(parents=True, exist_ok=True)
    (root / key).write_text("{}")


def test_end_to_end_writes_the_filled_panel_and_a_receipt(tmp_path, capsys):
    conn, store, root = _setup(tmp_path)
    repository = Repository(conn, store)
    source = repository.resolve_pinned("shadow")
    (src_record,) = repository.fragment_records(source, "feature_panel")
    src_table = pq.read_table(objects.verify_object_path(store, src_record.object_ref))
    heads_before, count_before = _heads(root)
    objects_before = _object_files(root)
    assert objects_before
    _checkpoint(conn)
    catalog_before = _catalog_bytes(root)
    out = tmp_path / "out"

    assert _run(root, out) == 0

    text = capsys.readouterr().out
    assert text == (out / "receipt.json").read_text()
    receipt = json.loads(text)
    assert text == json.dumps(receipt, sort_keys=True) + "\n"
    assert set(receipt) == {"schema_version", "source_scope", "source_snapshot_id",
                            "source_feature_panel_content_hash", "price_history_manifest_hash",
                            "feature_panel_sha256", "filled_cells", "years"}
    assert receipt["schema_version"] == "dist_fill_report.v1"
    assert receipt["source_scope"] == "shadow"
    assert receipt["source_snapshot_id"] == source.snapshot_id
    assert receipt["filled_cells"] == {"dist_high": 2, "dist_ema": 2}
    assert receipt["years"] == {
        "2020": {"panel_rows": 5, "filled": 1, "insufficient_bars": 1, "short_history": 0,
                 "no_price_history": 2, "invalid_price": 0},
        "2021": {"panel_rows": 2, "filled": 1, "insufficient_bars": 0, "short_history": 0,
                 "no_price_history": 0, "invalid_price": 0}}

    panel_file = out / "feature_panel.parquet"
    assert receipt["source_feature_panel_content_hash"] == src_record.object_ref.content_hash
    assert receipt["price_history_manifest_hash"] == source.table_versions["price_history"].manifest_hash
    assert receipt["feature_panel_sha256"] == hashlib.sha256(panel_file.read_bytes()).hexdigest()

    new_table = pq.read_table(panel_file)
    assert new_table.schema == src_table.schema
    assert new_table.column_names == src_table.column_names
    for name in set(src_table.column_names) - set(FILL_COLUMNS):
        assert new_table.column(name).to_pandas().equals(src_table.column(name).to_pandas()), name
    uncovered = np.array([t == "ZZUNC" for t in src_table.column("ticker").to_pylist()])
    oracle = _oracle(tmp_path)
    for column in FILL_COLUMNS:
        expected = src_table.column(column).to_pandas().to_numpy(dtype=float, copy=True)
        expected[uncovered] = oracle[column].to_numpy()
        np.testing.assert_array_equal(new_table.column(column).to_pandas().to_numpy(dtype=float), expected)

    rows = pd.read_parquet(out / "rows.parquet")
    assert list(rows.columns) == ["ticker", "date", "status", "price_asof"]
    assert len(rows) == 5
    assert rows["status"].value_counts().to_dict() == {"no_price_history": 2, "filled": 2, "insufficient_bars": 1}

    assert _heads(root) == (heads_before, count_before)
    assert _object_files(root) == objects_before
    assert _catalog_bytes(root) == catalog_before
    assert _partials(tmp_path) == []


def test_a_delete_mode_catalog_stays_in_delete_mode_after_a_run(tmp_path):
    conn, _store, root = _setup(tmp_path)
    assert conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
    catalog_before = _catalog_bytes(root)
    out = tmp_path / "out"

    assert _run(root, out) == 0

    assert (out / "receipt.json").is_file()
    assert _journal_mode(root) == "delete"
    assert _catalog_bytes(root) == catalog_before


def test_rerun_into_a_second_out_writes_an_identical_receipt(tmp_path):
    _setup(tmp_path)
    root = tmp_path / "store"
    assert _run(root, tmp_path / "first") == 0
    assert _run(root, tmp_path / "second") == 0
    first = (tmp_path / "first" / "receipt.json").read_bytes()
    assert (tmp_path / "second" / "receipt.json").read_bytes() == first


@pytest.mark.parametrize("slot", ["seal", "driver-seal"])
def test_a_seal_whose_artifact_exists_refuses_without_writing(tmp_path, capsys, slot):
    conn, _store, root = _setup(tmp_path)
    _write_seal_file(root, "seal/sealed.json")
    _insert_seal(conn, slot, json.dumps({"storage_key": "seal/sealed.json"}))
    _checkpoint(conn)
    before = _state(root)
    catalog_before = _catalog_bytes(root)
    out = tmp_path / "out"
    assert _run(root, out) == 2
    captured = capsys.readouterr()
    assert "SNAPSHOT_CONFLICT" in captured.err and "store_sealed" in captured.err
    assert captured.out == ""
    assert not out.exists()
    assert _state(root) == before
    assert _catalog_bytes(root) == catalog_before


def test_an_unreadable_seal_reference_refuses(tmp_path, capsys):
    conn, _store, root = _setup(tmp_path)
    _insert_seal(conn, "seal", "not json")
    out = tmp_path / "out"
    assert _run(root, out) == 2
    assert "store_sealed" in capsys.readouterr().err
    assert not out.exists()


def test_an_oversized_seal_reference_refuses_even_when_its_artifact_is_absent(tmp_path, capsys):
    conn, _store, root = _setup(tmp_path)
    _insert_seal(conn, "seal", json.dumps({"storage_key": "seal/huge.json", "pad": "x" * 5000}))
    out = tmp_path / "out"
    assert _run(root, out) == 2
    captured = capsys.readouterr()
    assert "SNAPSHOT_CONFLICT" in captured.err and "store_sealed" in captured.err
    assert not out.exists()


def test_a_seal_whose_artifact_is_absent_is_ignored_and_counted(tmp_path, capsys):
    conn, _store, root = _setup(tmp_path)
    _insert_seal(conn, "seal", json.dumps({"storage_key": "seal/gone.json"}))
    out = tmp_path / "out"
    assert _run(root, out) == 0
    assert "ignored 1 seal record(s)" in capsys.readouterr().err
    assert (out / "receipt.json").is_file()


def test_an_unrelated_slot_with_an_existing_file_is_not_a_seal(tmp_path):
    conn, _store, root = _setup(tmp_path)
    _write_seal_file(root, "seal/other.json")
    _insert_seal(conn, "other", json.dumps({"storage_key": "seal/other.json"}))
    assert _run(root, tmp_path / "out") == 0


def test_an_existing_out_is_refused_and_left_untouched(tmp_path, capsys):
    _conn, _store, root = _setup(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    before = _state(root)
    assert _run(root, out) == 2
    err = capsys.readouterr().err
    assert "CONTRACT_MISMATCH" in err and "out_exists" in err
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]
    assert (out / "keep.txt").read_text() == "mine"
    assert _state(root) == before


def test_a_missing_out_parent_is_refused(tmp_path, capsys):
    _conn, _store, root = _setup(tmp_path)
    before = _state(root)
    out = tmp_path / "missing" / "out"
    assert _run(root, out) == 2
    assert "out_parent_missing" in capsys.readouterr().err
    assert not (tmp_path / "missing").exists()
    assert _state(root) == before


def test_missing_catalog_is_refused_and_not_created(tmp_path, capsys):
    root = tmp_path / "store"
    root.mkdir()
    out = tmp_path / "out"
    assert _run(root, out) == 2
    assert "catalog_missing" in capsys.readouterr().err
    assert not (root / "catalog.sqlite").exists()
    assert not out.exists()


def test_missing_feature_panel_is_refused(tmp_path, capsys):
    _conn, _store, root = _setup(tmp_path, tables=("securities", "tier4_forecasts"), captured=())
    before = _state(root)
    out = tmp_path / "out"
    assert _run(root, out) == 2
    assert "table_missing" in capsys.readouterr().err
    assert not out.exists()
    assert _state(root) == before


def test_missing_price_history_is_refused(tmp_path, capsys):
    _conn, _store, root = _setup(tmp_path, captured=())
    before = _state(root)
    out = tmp_path / "out"
    assert _run(root, out) == 2
    assert "table_missing" in capsys.readouterr().err
    assert not out.exists()
    assert _state(root) == before


def test_an_empty_fill_is_refused_when_no_uncovered_ticker_has_history(tmp_path, capsys):
    _conn, _store, root = _setup(tmp_path, captured=("ZZOTHER",))
    before = _state(root)
    out = tmp_path / "out"
    assert _run(root, out) == 2
    assert "empty_fill" in capsys.readouterr().err
    assert not out.exists()
    assert _state(root) == before


def test_a_panel_larger_than_the_byte_cap_is_refused(tmp_path, monkeypatch, capsys):
    _conn, _store, root = _setup(tmp_path)
    before = _state(root)
    out = tmp_path / "out"
    monkeypatch.setattr(tool, "MAX_OBJECT_BYTES", 1)
    assert _run(root, out) == 2
    assert "panel_too_large" in capsys.readouterr().err
    assert not out.exists()
    assert _state(root) == before


def test_a_panel_small_on_disk_but_large_when_expanded_is_refused_before_decode(tmp_path, monkeypatch, capsys):
    # 20000 distinct (ticker, date) rows with constant values compress far below their expanded size.
    events = [(f"ZZU{j:03d}", 100 + i, {}) for j in range(100) for i in range(200)]
    conn, store, root = _setup(tmp_path, panel_events=events)
    repository = Repository(conn, store)
    source = repository.resolve_pinned("shadow")
    (record,) = repository.fragment_records(source, "feature_panel")
    meta = pq.ParquetFile(objects.verify_object_path(store, record.object_ref)).metadata
    on_disk = record.object_ref.byte_size
    expanded = sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))
    assert on_disk < expanded
    cap = (on_disk + expanded) // 2
    assert on_disk < cap < expanded
    before = _state(root)
    out = tmp_path / "out"
    monkeypatch.setattr(tool, "MAX_OBJECT_BYTES", cap)

    def no_decode(*_args, **_kwargs):
        raise AssertionError("feature_panel was decoded")

    monkeypatch.setattr(tool.pq, "read_table", no_decode)
    assert _run(root, out) == 2
    captured = capsys.readouterr()
    assert "RESULT_LIMIT_EXCEEDED" in captured.err and "panel_too_large" in captured.err
    assert captured.out == ""
    assert not out.exists()
    assert _state(root) == before


def test_a_generated_panel_larger_than_the_byte_cap_is_refused_before_hashing(tmp_path, monkeypatch, capsys):
    _conn, _store, root = _setup(tmp_path)
    before = _state(root)
    out = tmp_path / "out"
    cap = 1 << 20
    monkeypatch.setattr(tool, "MAX_OBJECT_BYTES", cap)
    real_write_table = tool.pq.write_table

    def write_then_pad(table, where, *args, **kwargs):
        real_write_table(table, where, *args, **kwargs)
        if Path(where).name == "feature_panel.parquet":
            # Only the generated panel exceeds the cap; the source panel (checked in _load) is small.
            with open(where, "ab") as handle:
                handle.write(b"\0" * (cap + 1 - Path(where).stat().st_size))

    monkeypatch.setattr(tool.pq, "write_table", write_then_pad)
    assert _run(root, out) == 2
    captured = capsys.readouterr()
    assert "RESULT_LIMIT_EXCEEDED" in captured.err and "output_too_large" in captured.err
    assert "panel_too_large" not in captured.err
    assert captured.out == ""
    assert not out.exists()
    assert _partials(tmp_path) == []
    assert _state(root) == before


def test_a_failure_while_reporting_propagates_and_leaves_nothing(tmp_path, monkeypatch, capsys):
    _conn, _store, root = _setup(tmp_path)
    before = _state(root)
    out = tmp_path / "out"

    def fail(*_args, **_kwargs):
        raise OSError("rename failed")

    monkeypatch.setattr(tool.os, "rename", fail)
    with pytest.raises(OSError, match="rename failed"):
        _run(root, out)
    assert capsys.readouterr().out == ""
    assert not out.exists()
    assert _partials(tmp_path) == []
    assert _state(root) == before


def _refusal(err: str) -> dict:
    """The refusal JSON the tool prints last on stderr."""
    return json.loads(err.strip().splitlines()[-1])


def test_publish_writes_a_child_snapshot_with_the_filled_panel(tmp_path, capsys):
    conn, store, root = _setup(tmp_path)
    repository = Repository(conn, store)
    parent = repository.resolve_full_pinned("shadow")
    src_record = _panel_record(parent)
    src_table = pq.read_table(objects.verify_object_path(store, src_record.object_ref))
    heads_before = _heads_by_scope(root)
    count_before = _heads(root)[1]
    out = tmp_path / "out"

    assert _run(root, out, "--publish-scope", "dist-fill") == 0

    text = capsys.readouterr().out
    assert text == (out / "receipt.json").read_text()
    receipt = json.loads(text)
    assert set(receipt) == PUBLISH_KEYS
    assert receipt["schema_version"] == "dist_fill_publish.v1"
    assert receipt["publish_scope"] == "dist-fill"
    assert receipt["omitted_tables"] == ["tier4_forecasts"]
    assert receipt["filled_cells"] == {"dist_high": 2, "dist_ema": 2}
    assert receipt["source_snapshot_id"] == parent.snapshot.snapshot_id
    assert receipt["feature_panel_sha256"] == hashlib.sha256((out / "feature_panel.parquet").read_bytes()).hexdigest()

    heads_after = _heads_by_scope(root)
    assert heads_after["shadow"] == heads_before["shadow"]
    assert heads_after["dist-fill"] == (receipt["child_snapshot_id"], 1)
    assert _heads(root)[1] == count_before + 1

    child = Repository(conn, store).resolve_full_pinned("dist-fill")
    assert child.snapshot.snapshot_id == receipt["child_snapshot_id"]
    assert receipt["child_feature_panel_manifest_hash"] == child.snapshot.table_versions["feature_panel"].manifest_hash
    assert set(child.table_manifests) == set(parent.table_manifests) - {"tier4_forecasts"}
    for name in set(child.table_manifests) - {"feature_panel"}:
        assert child.table_manifests[name].dataset_version_ref.dataset_version_id == \
            parent.table_manifests[name].dataset_version_ref.dataset_version_id, name
    assert child.table_manifests["feature_panel"].dataset_version_ref.dataset_version_id != \
        parent.table_manifests["feature_panel"].dataset_version_ref.dataset_version_id
    source_panel = parent.table_manifests["feature_panel"].dataset_version_ref.dataset_version_id
    assert child.snapshot.parent_snapshot_id == parent.snapshot.snapshot_id
    assert child.table_manifests["feature_panel"].parent_dataset_version_id == source_panel
    assert child.table_manifests["feature_panel"].knowledge_mode == "reconstructed"

    new_record = _panel_record(child)
    assert new_record.object_ref.content_hash == "sha256:" + receipt["feature_panel_sha256"]
    new_table = pq.read_table(objects.verify_object_path(store, new_record.object_ref))
    assert new_table.schema == src_table.schema
    for name in set(src_table.column_names) - set(FILL_COLUMNS):
        assert new_table.column(name).to_pandas().equals(src_table.column(name).to_pandas()), name
    uncovered = np.array([t == "ZZUNC" for t in src_table.column("ticker").to_pylist()])
    oracle = _oracle(tmp_path)
    for column in FILL_COLUMNS:
        expected = src_table.column(column).to_pandas().to_numpy(dtype=float, copy=True)
        expected[uncovered] = oracle[column].to_numpy()
        np.testing.assert_array_equal(new_table.column(column).to_pandas().to_numpy(dtype=float), expected)

    child_receipt = receipt["import_receipt_id"]
    assert child_receipt.startswith("receipt_df_")
    parent_receipt = reference_catalog.committed_receipt_for_snapshot(
        conn, scope="shadow", snapshot_id=parent.snapshot.snapshot_id)
    inputs = reference_catalog.reference_inputs_for_receipt(conn, receipt_id=child_receipt)
    assert [i.kind for i in inputs] == ["calendar"]
    assert inputs == reference_catalog.reference_inputs_for_receipt(conn, receipt_id=parent_receipt)
    lineage = conn.execute("SELECT COUNT(*) FROM data_receipt_lineage WHERE receipt_id = ?",
                           (child_receipt,)).fetchone()[0]
    assert lineage == 0
    assert _partials(tmp_path) == []


def test_a_replayed_publish_writes_an_identical_receipt(tmp_path):
    conn, _store, root = _setup(tmp_path)
    assert _run(root, tmp_path / "first", "--publish-scope", "dist-fill") == 0
    heads, count = _heads(root)
    assert _run(root, tmp_path / "second", "--publish-scope", "dist-fill") == 0
    first = (tmp_path / "first" / "receipt.json").read_bytes()
    assert (tmp_path / "second" / "receipt.json").read_bytes() == first
    assert _heads(root) == (heads, count)
    assert _heads_by_scope(root)["dist-fill"][1] == 1
    child_id = _heads_by_scope(root)["dist-fill"][0]
    assert reference_catalog.reference_inputs_for_snapshot(conn, scope="dist-fill", snapshot_id=child_id) == (
        ORIGINAL_PIN,)


def _commit_newer_shadow_receipt(conn, store, root, pin) -> str:
    """Commit a second receipt on the shadow head's snapshot carrying ``pin``; returns that snapshot's id."""
    source_id, source_generation = _heads_by_scope(root)["shadow"]
    source = Repository(conn, store).resolve_full(source_id)
    object_refs = tuple({r.object_ref.object_id: r.object_ref for r in source.records}.values())
    catalog.commit_snapshot(
        conn, scope="shadow", request_hash="sha256:" + "ab" * 32, contracts=source.contracts,
        objects=object_refs, records=source.records, manifests=tuple(source.table_manifests.values()),
        snapshot=source.snapshot, expected_head_snapshot_id=source_id,
        expected_head_generation=source_generation, receipt_id="shadow-r2", attempt_id="shadow-att-2",
        fence=1, fence_check=lambda _c: None, clock=FakeClock(), store=store,
        record_references=lambda c, rid: reference_catalog.insert_reference_inputs(
            c, rid, [pin]),
        audit_partitions=False)
    return source_id


def test_a_publish_carries_the_pins_of_the_newest_source_receipt(tmp_path):
    conn, store, root = _setup(tmp_path)
    newer_pin = ReferenceInput(kind="calendar", legacy_path="calendar.csv", object_id="art_cal_v2",
                               content_hash="sha256:" + "ef" * 32, byte_size=6)
    _commit_newer_shadow_receipt(conn, store, root, newer_pin)

    assert _run(root, tmp_path / "out", "--publish-scope", "dist-fill") == 0

    child_id = _heads_by_scope(root)["dist-fill"][0]
    assert reference_catalog.reference_inputs_for_snapshot(conn, scope="dist-fill", snapshot_id=child_id) == (
        newer_pin,)


def test_a_publish_refuses_when_the_source_gets_a_newer_receipt_with_other_pins(tmp_path, capsys):
    conn, store, root = _setup(tmp_path)
    assert _run(root, tmp_path / "first", "--publish-scope", "dist-fill") == 0
    child_head = _heads_by_scope(root)["dist-fill"]
    newer_pin = ReferenceInput(kind="calendar", legacy_path="calendar.csv", object_id="art_cal_v2",
                               content_hash="sha256:" + "ef" * 32, byte_size=6)
    source_id = _commit_newer_shadow_receipt(conn, store, root, newer_pin)
    assert _heads_by_scope(root)["shadow"][0] == source_id
    assert reference_catalog.reference_inputs_for_snapshot(conn, scope="shadow", snapshot_id=source_id) == (
        newer_pin,)

    out = tmp_path / "second"
    assert _run(root, out, "--publish-scope", "dist-fill") == 2
    err = capsys.readouterr().err
    assert _refusal(err)["refused"] == "SNAPSHOT_CONFLICT"
    assert _refusal(err)["message"] == "expected head does not match the current catalog state"
    assert not out.exists()
    assert _partials(tmp_path) == []
    assert _heads_by_scope(root)["dist-fill"] == child_head
    assert reference_catalog.reference_inputs_for_snapshot(conn, scope="dist-fill",
                                                           snapshot_id=child_head[0]) == (ORIGINAL_PIN,)


def test_a_failed_commit_leaves_no_out_and_a_rerun_succeeds(tmp_path, monkeypatch, capsys):
    _conn, _store, root = _setup(tmp_path)
    before = _heads(root)
    out = tmp_path / "out"
    real_commit = tool.catalog.commit_snapshot

    def boom(*_args, **_kwargs):
        raise RuntimeError("commit exploded")

    monkeypatch.setattr(tool.catalog, "commit_snapshot", boom)
    with pytest.raises(RuntimeError, match="commit exploded"):
        _run(root, out, "--publish-scope", "dist-fill")
    assert capsys.readouterr().out == ""
    assert not out.exists()
    assert _partials(tmp_path) == []
    assert _heads(root) == before

    monkeypatch.setattr(tool.catalog, "commit_snapshot", real_commit)
    assert _run(root, out, "--publish-scope", "dist-fill") == 0
    assert (out / "receipt.json").is_file()
    assert _heads_by_scope(root)["dist-fill"][1] == 1


def test_a_failed_receipt_write_after_the_commit_keeps_the_child_and_a_rerun_succeeds(tmp_path, monkeypatch):
    _conn, _store, root = _setup(tmp_path)
    out = tmp_path / "out"
    real_rename = tool.os.rename
    failed = []

    def flaky(src, dst, *args, **kwargs):
        if not failed and Path(dst) == out:
            failed.append(dst)
            raise OSError("rename failed")
        return real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(tool.os, "rename", flaky)
    with pytest.raises(OSError, match="rename failed"):
        _run(root, out, "--publish-scope", "dist-fill")
    assert not out.exists()
    assert _partials(tmp_path) == []
    committed = _heads_by_scope(root)["dist-fill"]
    assert committed[1] == 1

    assert _run(root, out, "--publish-scope", "dist-fill") == 0
    assert _heads_by_scope(root)["dist-fill"] == committed


def test_a_publish_scope_holding_another_head_is_refused(tmp_path, capsys):
    conn, store, root = _setup(tmp_path)
    contract = contract_for("securities")
    commit_tables(conn, FakeClock(), {"securities": [_record(store, "securities", contract)]},
                  {"securities": contract}, scope="dist-fill", receipt_id="squat-r1", attempt_id="squat-att",
                  store=store)
    squatted = _heads_by_scope(root)
    out = tmp_path / "out"
    assert _run(root, out, "--publish-scope", "dist-fill") == 2
    err = capsys.readouterr().err
    assert _refusal(err)["refused"] == "SNAPSHOT_CONFLICT"
    assert _refusal(err)["message"] == "expected head does not match the current catalog state"
    assert not out.exists()
    assert _heads_by_scope(root) == squatted
    assert _partials(tmp_path) == []


@pytest.mark.parametrize("slot", ["selection", "seal"])
def test_a_publish_refuses_when_any_slot_holds_an_existing_artifact(tmp_path, capsys, slot):
    conn, _store, root = _setup(tmp_path)
    _write_seal_file(root, "seal/sealed.json")
    _insert_seal(conn, slot, json.dumps({"storage_key": "seal/sealed.json"}))
    _checkpoint(conn)
    before = _state(root)
    catalog_before = _catalog_bytes(root)
    out = tmp_path / "out"
    assert _run(root, out, "--publish-scope", "dist-fill") == 2
    captured = capsys.readouterr()
    refused = _refusal(captured.err)
    assert refused["refused"] == "SNAPSHOT_CONFLICT"
    assert refused["message"] == "store holds a sealed search artifact"
    assert refused["details"]["reason"] == "store_sealed"
    assert captured.out == ""
    assert not out.exists()
    assert _state(root) == before
    assert _catalog_bytes(root) == catalog_before


@pytest.mark.parametrize("name", ["shadow", ""])
def test_a_publish_scope_equal_to_the_source_or_empty_is_refused(tmp_path, capsys, name):
    _conn, _store, root = _setup(tmp_path)
    before = _state(root)
    out = tmp_path / "out"
    assert _run(root, out, "--publish-scope", name) == 2
    err = capsys.readouterr().err
    refused = _refusal(err)
    assert refused["refused"] == "CONTRACT_MISMATCH"
    assert refused["message"] == "publish scope must be new and non-empty"
    assert refused["details"]["reason"] == "publish_scope_invalid"
    assert not out.exists()
    assert _state(root) == before


def test_a_seal_appearing_before_the_commit_refuses_the_publish(tmp_path, monkeypatch, capsys):
    conn, _store, root = _setup(tmp_path)
    real_publish = tool._publish

    def seal_then_publish(*args, **kwargs):
        _write_seal_file(root, "seal/late.json")
        _insert_seal(conn, "seal", json.dumps({"storage_key": "seal/late.json"}))
        return real_publish(*args, **kwargs)

    monkeypatch.setattr(tool, "_publish", seal_then_publish)
    heads_before = _heads(root)
    out = tmp_path / "out"
    assert _run(root, out, "--publish-scope", "dist-fill") == 2
    captured = capsys.readouterr()
    refused = _refusal(captured.err)
    assert refused["refused"] == "SNAPSHOT_CONFLICT"
    assert refused["message"] == "store holds a sealed search artifact"
    assert refused["details"]["reason"] == "store_sealed"
    assert captured.out == ""
    assert not out.exists()
    assert _partials(tmp_path) == []
    assert "dist-fill" not in _heads_by_scope(root)
    assert _heads(root) == heads_before


def test_a_publish_whose_source_has_no_import_receipt_is_refused(tmp_path, monkeypatch, capsys):
    _conn, _store, root = _setup(tmp_path)
    heads_before = _heads(root)
    objects_before = _object_files(root)
    out = tmp_path / "out"
    monkeypatch.setattr(tool.reference_catalog, "committed_receipt_for_snapshot", lambda *_args, **_kwargs: None)

    def never_read(*_args, **_kwargs):
        raise AssertionError("feature_panel was read")

    monkeypatch.setattr(tool, "_load", never_read)
    assert _run(root, out, "--publish-scope", "dist-fill") == 2
    captured = capsys.readouterr()
    refused = _refusal(captured.err)
    assert refused["refused"] == "SNAPSHOT_NOT_READY"
    assert refused["message"] == "source snapshot has no import receipt"
    assert refused["details"]["reason"] == "parent_receipt_missing"
    assert captured.out == ""
    assert not out.exists()
    assert _partials(tmp_path) == []
    assert _heads(root) == heads_before
    assert _object_files(root) == objects_before
