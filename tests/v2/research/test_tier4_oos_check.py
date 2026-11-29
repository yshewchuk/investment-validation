"""W0b tier-4 out-of-sample check, part 1: end-to-end on a tiny real snapshot through Repository, with a synthetic registry.

Expected values are hand-written literals (or derived from the fixture rows), never computed by the module under test.
"""
import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from engine.v2.data.repository import Repository
from experiments import tier4_oos_check as tier4
from tests.data_scan_support import catalog_and_store, commit_tables, contract_for, contract_ref_for, publish_and_inspect

TABLE = "tier4_forecasts"
PRODUCERS = ("pred_abs_move", "pred_iv_crush_30")
PROV = [f"{p}_{s}" for p in PRODUCERS for s in ("model_id", "fold_start")]
YEARS = range(2015, 2026)
STUB_IDS = {"pred_abs_move": "stub_size", "pred_iv_crush_30": "stub_crush"}
GARBAGE_IDS = {"pred_abs_move": "garbage_v0", "pred_iv_crush_30": "garbage_v0"}
STUB_REGISTRY = [
    {"id": "stub_size", "role": "size", "champion": True, "strategy": "*"},
    {"id": "decoy_size", "role": "size", "champion": False, "strategy": "*"},
    {"id": "stub_crush", "role": "iv_crush", "champion": True, "strategy": "*"},
    {"id": "decoy_crush", "role": "iv_crush", "champion": False, "strategy": "*"},
]
CLEAN_CHECKS = {
    "pred_abs_move": {"rows": 11, "bad_fold_start": 0, "bad_model_id": 0, "cutoff_not_before_event": 0, "failed_years": []},
    "pred_iv_crush_30": {"rows": 11, "bad_fold_start": 0, "bad_model_id": 0, "cutoff_not_before_event": 0, "failed_years": []},
}


def _counts(bad_start, bad_model, cutoff, years):
    return {"rows": 11, "bad_fold_start": bad_start, "bad_model_id": bad_model, "cutoff_not_before_event": cutoff,
            "failed_years": years}


@pytest.fixture(autouse=True)
def stub_registry(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"models": STUB_REGISTRY}))
    monkeypatch.setattr(tier4.registry, "REGISTRY_PATH", str(path))
    return path


def _event(year):
    return ("LATE", "2016-03-01") if year == 2016 else (f"EVT{year}", f"{year}-03-01")


def _forecast(ticker, day, pred, fold_start, model_ids=STUB_IDS):
    row = {"ticker": ticker, "event_date": pd.Timestamp(day)}
    for p in PRODUCERS:
        row[p] = pred
        row[f"{p}_model_id"] = model_ids[p]
        row[f"{p}_fold_start"] = fold_start
    return row


def _clean_rows(over=None):
    """One stored forecast per year 2015..2025 on that year's March 1 event; `over` maps year to field overrides."""
    rows = []
    for year in YEARS:
        ticker, day = _event(year)
        row = _forecast(ticker, day, 5.0, pd.Timestamp(f"{year}-03-01"))
        row.update((over or {}).get(year, {}))
        rows.append(row)
    return rows


def _snapshot(tmp_path, rows):
    conn, clock, store = catalog_and_store(tmp_path)
    contract = contract_for(TABLE)
    # One logical partition with no partition column: a single fragment under partition key "all".
    assert not contract.partition_columns
    names = {c.name for c in contract.columns}
    ordered = sorted(rows, key=lambda r: tuple(r[c] for c in contract.primary_key))
    records = [{k: v for k, v in row.items() if k in names} for row in ordered]
    fragment = publish_and_inspect(store, contract, contract_ref_for(contract), records, "all")
    snap = commit_tables(conn, clock, {TABLE: [fragment]}, {TABLE: contract}, receipt_id="w0b", store=store)
    conn.close()
    return snap


def _argv(tmp_path, snap):
    return ["--catalog", str(tmp_path / "catalog.sqlite"), "--store-root", str(tmp_path / "store"),
            "--snapshot-id", snap.snapshot_id, "--out", str(tmp_path / "tier4_oos.json")]


def _receipt(tmp_path):
    return json.loads((tmp_path / "tier4_oos.json").read_text())


def test_clean_run_is_incomplete_never_pass(tmp_path, capsys, stub_registry):
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 3
    captured = capsys.readouterr()
    assert captured.out.strip() == f"incomplete {tmp_path / 'tier4_oos.json'}"
    for stage in ("inputs", "fold_rows"):
        assert f"[tier4_oos] stage {stage} start" in captured.err
        assert f"[tier4_oos] stage {stage} end" in captured.err
    assert "producers done 2/2" in captured.err
    assert "not implemented" in captured.err
    doc = _receipt(tmp_path)
    assert doc["status"] == "incomplete" and doc["failure"] is None
    assert doc["stages_not_run"] == ["v2_equality", "refit"]
    assert doc["years"] == [2015, 2025]
    assert doc["row_checks"] == CLEAN_CHECKS
    assert doc["inputs"]["snapshot_id"] == snap.snapshot_id
    assert doc["inputs"]["table_manifest_hashes"] == {TABLE: snap.table_versions[TABLE].manifest_hash}
    assert doc["inputs"]["registry_sha256"] == hashlib.sha256(stub_registry.read_bytes()).hexdigest()
    assert doc["inputs"]["champions"] == STUB_IDS
    assert doc["inputs"]["table_rows"] == 11


def test_dropped_row_is_incomplete_read(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    real = tier4._scan_interval

    def drop_last(*args, **kwargs):
        frame = pd.concat(real(*args, **kwargs), ignore_index=True)
        return [frame.iloc[:-1]]

    monkeypatch.setattr(tier4, "_scan_interval", drop_last)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "incomplete_read")
    assert doc["failure"]["detail"] == "read 10 of 11 manifest rows"
    assert doc["inputs"]["table_rows"] is None
    assert doc["row_checks"] is None


@pytest.mark.parametrize("over, expected", [
    ({2017: {"pred_abs_move_fold_start": pd.Timestamp("2017-01-01")}},
     {"pred_abs_move": _counts(1, 0, 0, [2017]), "pred_iv_crush_30": _counts(0, 0, 0, [])}),
    ({2017: {"pred_abs_move_fold_start": None}},
     {"pred_abs_move": _counts(1, 0, 1, [2017]), "pred_iv_crush_30": _counts(0, 0, 0, [])}),
    ({2017: {"pred_abs_move_model_id": "other_v9"}},
     {"pred_abs_move": _counts(0, 1, 0, [2017]), "pred_iv_crush_30": _counts(0, 0, 0, [])}),
    ({2015: {"pred_iv_crush_30_fold_start": pd.Timestamp("2015-04-01")}},
     {"pred_abs_move": _counts(0, 0, 0, []), "pred_iv_crush_30": _counts(1, 0, 1, [2015])}),
    ({2018: {"pred_abs_move_fold_start": pd.Timestamp("2018-04-01")},
      2022: {"pred_abs_move_fold_start": pd.Timestamp("2023-01-01")}},
     {"pred_abs_move": _counts(2, 0, 2, [2018, 2022]), "pred_iv_crush_30": _counts(0, 0, 0, [])}),
], ids=["wrong_fold_start", "null_fold_start", "wrong_model_id", "bad_2015_row", "lookahead_two_years"])
def test_provenance_mismatch_stops_at_fold_rows(tmp_path, over, expected):
    snap = _snapshot(tmp_path, _clean_rows(over))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("fold_rows", "fold_row_mismatch")
    assert doc["row_checks"] == expected
    assert json.loads(doc["failure"]["detail"]) == expected


def test_cutoff_equal_to_event_on_first_day_is_clean(tmp_path):
    rows = _clean_rows() + [_forecast("EDGE", "2019-06-01", 5.0, pd.Timestamp("2019-06-01"))]
    snap = _snapshot(tmp_path, rows)
    assert tier4.main(_argv(tmp_path, snap)) == 3
    clean = {"rows": 12, "bad_fold_start": 0, "bad_model_id": 0, "cutoff_not_before_event": 0, "failed_years": []}
    assert _receipt(tmp_path)["row_checks"] == {"pred_abs_move": clean, "pred_iv_crush_30": clean}


def test_rows_outside_the_check_are_not_counted(tmp_path):
    rows = _clean_rows() + [
        _forecast("FUT", "2026-03-01", 5.0, pd.Timestamp("2001-01-01"), GARBAGE_IDS),
        _forecast("NUL", "2020-06-01", np.nan, pd.Timestamp("2001-01-01"), GARBAGE_IDS),
    ]
    snap = _snapshot(tmp_path, rows)
    assert tier4.main(_argv(tmp_path, snap)) == 3
    assert _receipt(tmp_path)["row_checks"] == CLEAN_CHECKS


def test_contract_without_provenance_columns_refuses_at_inputs(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    real = Repository.table_contract

    def narrowed(self, snapshot, table):
        contract = real(self, snapshot, table)
        return dataclasses.replace(contract, columns=tuple(c for c in contract.columns if c.name not in PROV))

    monkeypatch.setattr(Repository, "table_contract", narrowed)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "column_missing")
    assert json.loads(doc["failure"]["detail"]) == PROV
    assert doc["row_checks"] is None


def test_empty_year_is_refused_at_inputs(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows({2020: {"pred_abs_move": np.nan}}))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "empty_year")
    assert doc["row_checks"] is None


def test_two_champions_for_one_role_refused_at_inputs(tmp_path, stub_registry):
    snap = _snapshot(tmp_path, _clean_rows())
    extra = {"id": "extra_size", "role": "size", "champion": True, "strategy": "*"}
    stub_registry.write_text(json.dumps({"models": STUB_REGISTRY + [extra]}))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "champion_missing")


def test_stage_exception_writes_fail_receipt_and_no_temp_file(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())

    def boom(t4, champions, rec):
        raise RuntimeError("boom")

    monkeypatch.setattr(tier4, "_fold_rows", boom)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"], doc["failure"]["detail"]) == ("fold_rows", "RuntimeError", "boom")
    assert not any(p.suffix == ".tmp" for p in tmp_path.iterdir())


def test_existing_out_is_refused_and_untouched(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows())
    out = tmp_path / "tier4_oos.json"
    out.write_bytes(b"sentinel")
    assert tier4.main(_argv(tmp_path, snap)) == 2
    assert out.read_bytes() == b"sentinel"


def test_missing_out_directory_is_refused(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows())
    argv = _argv(tmp_path, snap)
    argv[argv.index("--out") + 1] = str(tmp_path / "missing" / "tier4_oos.json")
    assert tier4.main(argv) == 2
    assert not (tmp_path / "missing").exists()


def test_publish_failure_leaves_nothing(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())

    def boom(src, dst):
        raise OSError("link refused")

    monkeypatch.setattr(tier4.os, "link", boom)
    with pytest.raises(OSError):
        tier4.main(_argv(tmp_path, snap))
    assert not (tmp_path / "tier4_oos.json").exists()
    assert not any(p.suffix == ".tmp" for p in tmp_path.iterdir())


def test_registry_over_cap_refused_at_inputs(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setattr(tier4, "MAX_REGISTRY_BYTES", 10)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "SIZE_LIMIT")
    assert doc["inputs"]["registry_sha256"] is None
    assert doc["row_checks"] is None


def test_row_budget_refused_before_scan(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())

    def must_not_scan(*args, **kwargs):
        raise AssertionError("scan must not run")

    monkeypatch.setattr(tier4, "MAX_TABLE_ROWS", 10)
    monkeypatch.setattr(tier4, "_scan_interval", must_not_scan)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "table_too_large")
    assert doc["failure"]["detail"] == "11 manifest rows exceed 10"
    assert doc["inputs"]["table_rows"] is None
    assert doc["row_checks"] is None


def test_row_budget_at_cap_is_clean(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setattr(tier4, "MAX_TABLE_ROWS", 11)
    assert tier4.main(_argv(tmp_path, snap)) == 3


def test_object_cap_refused_through_repository(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setattr(tier4, "MAX_OBJECT_BYTES", 10)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "RESULT_LIMIT_EXCEEDED")
    assert doc["row_checks"] is None
