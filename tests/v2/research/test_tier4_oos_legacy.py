"""W0b part 3b: the legacy tier-4 fallback and v2_equality, end to end through tier4.main.

Expected values are hand-written literals or hashlib of the file bytes, never computed by the module under test.
The legacy file is written from the same fixture rows as the v2 table, through the tier4 contract's physical types.
"""
import dataclasses
import hashlib
import types
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine.v2.data.query import ARROW_TYPES
from engine.v2.data.repository import Repository
from experiments import tier4_oos_check as tier4
from experiments import tier4_oos_legacy as legacy
from tests.data_scan_support import contract_for
from tests.v2.research.test_tier4_oos_check import (  # noqa: F401  (models and stub_registry are autouse fixtures)
    CLEAN_CHECKS, PROV, TABLE, _argv, _clean_rows, _complete, _forecast, _pred, _receipt, _snapshot, models, stub_registry,
)

# Real matching values for both sides: an int, a float, a string and a timestamp, with every other column null.
FOLD_2016 = {"pred_abs_move_resid_n": 40, "pred_abs_move_p10": 2.5, "pred_im_t1_d14_model_id": "im_v1",
             "pred_im_t1_d14_fold_start": pd.Timestamp("2016-03-01")}


def _legacy_rows(rows):
    contract = contract_for(TABLE)
    return [_complete(contract, row) for row in rows]


def _write_legacy(path, rows, drop=(), **write_kwargs):
    contract = contract_for(TABLE)
    schema = pa.schema([pa.field(c.name, ARROW_TYPES.get(c.physical_type, pa.string()), nullable=c.nullable)
                        for c in contract.columns if c.name not in drop])
    table = pa.Table.from_pylist([{k: row[k] for k in schema.names} for row in _legacy_rows(rows)], schema=schema)
    pq.write_table(table, path, **write_kwargs)
    return path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _legacy_argv(tmp_path, snap, path, sha):
    return _argv(tmp_path, snap) + ["--legacy-tier4", str(path), "--legacy-tier4-sha256", sha]


def _narrow(monkeypatch, drop):
    """The v2 contract as read by Repository.table_contract lacks the `drop` columns; the stored table keeps them."""
    real = Repository.table_contract

    def narrowed(self, snapshot, table):
        contract = real(self, snapshot, table)
        if table != TABLE:
            return contract
        return dataclasses.replace(contract, columns=tuple(c for c in contract.columns if c.name not in drop))

    monkeypatch.setattr(Repository, "table_contract", narrowed)


def _fallback(tmp_path, monkeypatch, legacy_rows, narrow=PROV, v2_rows=None):
    """v2 table is `v2_rows` (default the clean fixture) with `narrow` columns hidden from its contract; the legacy file holds `legacy_rows`."""
    _narrow(monkeypatch, narrow)
    snap = _snapshot(tmp_path, _clean_rows() if v2_rows is None else v2_rows)
    path = _write_legacy(tmp_path / "legacy.parquet", legacy_rows)
    return tier4.main(_legacy_argv(tmp_path, snap, path, _sha(path))), path


def _refused_at_inputs(doc, reason):
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", reason)
    assert doc["row_checks"] is None and doc["v2_equality"] is None and doc["refit"] is None


class NoRead(pq.ParquetFile):
    """Stands in for legacy.pq: any decode call records its name and arguments, then fails. Tests reset `calls` with monkeypatch."""
    calls = []

    def read(self, *args, **kwargs):
        type(self).calls.append(("read", args))
        raise AssertionError("legacy file decoded before the check")

    def iter_batches(self, *args, **kwargs):
        type(self).calls.append(("iter_batches", args))
        raise AssertionError("legacy file decoded before the check")


def _big_legacy(tmp_path, monkeypatch, **write_kwargs):
    """The v2 snapshot is the clean fixture; the legacy file has 11 rows each carrying a 100_000-byte tier3_snapshot, under a 500_000-byte decode cap."""
    _narrow(monkeypatch, PROV)
    monkeypatch.setattr(legacy, "MAX_LEGACY_DECODED_BYTES", 500_000)
    snap = _snapshot(tmp_path, _clean_rows())
    big = [{**row, "tier3_snapshot": "s" * 100_000} for row in _clean_rows()]
    path = _write_legacy(tmp_path / "legacy.parquet", big, **write_kwargs)
    return snap, path


def test_complete_v2_with_flags_passes_and_never_opens_the_legacy_file(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows())
    missing = tmp_path / "absent.parquet"
    assert tier4.main(_legacy_argv(tmp_path, snap, missing, "0" * 64)) == 0
    assert not missing.exists()
    doc = _receipt(tmp_path)
    assert doc["status"] == "pass" and doc["failure"] is None
    assert doc["v2_equality"] == {"status": "not_needed"}
    assert doc["inputs"]["legacy_tier4"] is None
    assert doc["row_checks"] == CLEAN_CHECKS


@pytest.mark.parametrize("flag", ["--legacy-tier4", "--legacy-tier4-sha256"])
def test_one_legacy_flag_alone_is_refused(tmp_path, flag, capsys):
    snap = _snapshot(tmp_path, _clean_rows())
    value = str(tmp_path / "legacy.parquet") if flag == "--legacy-tier4" else "0" * 64
    assert tier4.main(_argv(tmp_path, snap) + [flag, value]) == 2
    assert "must be given both or neither" in capsys.readouterr().err
    assert not (tmp_path / "tier4_oos.json").exists()


def test_fallback_with_every_provenance_column_absent_passes(tmp_path, monkeypatch):
    # Matching real values on both sides cover int, float, string and timestamp matches, and null==null on every other column.
    rows = _clean_rows({2016: FOLD_2016})
    code, path = _fallback(tmp_path, monkeypatch, rows, v2_rows=rows)
    assert code == 0
    doc = _receipt(tmp_path)
    assert doc["status"] == "pass" and doc["failure"] is None
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": _sha(path), "rows": 11}
    assert doc["v2_equality"] == {"status": "equal", "keys_compared": 11, "keys_only_v2": 0, "keys_only_legacy": 0,
                                  "columns_compared": 25, "mismatches": {}}
    assert doc["row_checks"] == CLEAN_CHECKS
    for p in ("pred_abs_move", "pred_iv_crush_30"):
        assert (doc["refit"][p]["rows"], doc["refit"][p]["mismatches"], len(doc["refit"][p]["folds"])) == (11, 0, 11)


def test_fallback_with_uppercase_pin_passes_and_records_the_lowercase_hash(tmp_path, monkeypatch):
    _narrow(monkeypatch, PROV)
    snap = _snapshot(tmp_path, _clean_rows({2016: FOLD_2016}))
    path = _write_legacy(tmp_path / "legacy.parquet", _clean_rows({2016: FOLD_2016}))
    assert tier4.main(_legacy_argv(tmp_path, snap, path, _sha(path).upper())) == 0
    doc = _receipt(tmp_path)
    assert doc["status"] == "pass" and doc["failure"] is None
    assert doc["inputs"]["legacy_tier4"]["sha256"] == _sha(path)


@pytest.mark.parametrize("column, legacy_value", [
    ("pred_abs_move_resid_n", 41),
    ("pred_im_t1_d14_model_id", "im_v2"),
    ("pred_im_t1_d14_fold_start", pd.Timestamp("2016-04-01")),
    ("pred_abs_move_p10", None),
])
def test_one_differing_value_on_the_legacy_side_is_a_v2_mismatch(tmp_path, monkeypatch, column, legacy_value):
    rows = _clean_rows({2016: FOLD_2016})
    legacy_rows = _clean_rows({2016: {**FOLD_2016, column: legacy_value}})
    code, _ = _fallback(tmp_path, monkeypatch, legacy_rows, v2_rows=rows)
    assert code == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("v2_equality", "v2_mismatch")
    assert doc["v2_equality"]["mismatches"] == {column: 1}


def test_partial_absence_passes_and_compares_the_present_provenance_columns(tmp_path, monkeypatch):
    code, path = _fallback(tmp_path, monkeypatch, _clean_rows(), narrow=["pred_abs_move_fold_start"])
    assert code == 0
    doc = _receipt(tmp_path)
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": ["pred_abs_move_fold_start"], "sha256": _sha(path), "rows": 11}
    assert doc["v2_equality"] == {"status": "equal", "keys_compared": 11, "keys_only_v2": 0, "keys_only_legacy": 0,
                                  "columns_compared": 28, "mismatches": {}}


def test_value_differences_fail_at_v2_equality_before_any_fit(tmp_path, monkeypatch, models):
    over = {2018: {"pred_abs_move": _pred(3)["pred_abs_move"] + 1e-9},
            2019: {"pred_abs_move_p10": 1.5},
            2020: {"pred_abs_move_p10": 1.5},
            2021: {"pred_iv_crush_30": _pred(6)["pred_iv_crush_30"] + 1e-9}}
    code, _ = _fallback(tmp_path, monkeypatch, _clean_rows(over))
    assert code == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("v2_equality", "v2_mismatch")
    assert doc["v2_equality"] == {"status": "mismatch", "keys_compared": 11, "keys_only_v2": 0, "keys_only_legacy": 0,
                                  "columns_compared": 25,
                                  "mismatches": {"pred_abs_move": 1, "pred_abs_move_p10": 2, "pred_iv_crush_30": 1}}
    assert doc["row_checks"] == CLEAN_CHECKS
    assert doc["refit"] is None
    assert models["size"] == [] and models["crush"] == []


def test_key_sets_that_differ_fail_at_v2_equality(tmp_path, monkeypatch):
    # EVT2017 is dropped from the legacy table and EXTRA (2017-06, valid provenance) added: every year 2015-2025 still has a row.
    rows = [r for r in _clean_rows() if r["ticker"] != "EVT2017"]
    rows.append(_forecast("EXTRA", "2017-06-01", _pred(2), pd.Timestamp("2017-06-01")))
    code, _ = _fallback(tmp_path, monkeypatch, rows)
    assert code == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("v2_equality", "v2_mismatch")
    assert doc["v2_equality"] == {"status": "mismatch", "keys_compared": 10, "keys_only_v2": 1, "keys_only_legacy": 1,
                                  "columns_compared": 25, "mismatches": {}}
    assert doc["row_checks"] == CLEAN_CHECKS


@pytest.mark.parametrize("drift, compared, only_v2, only_legacy", [
    ("extra_in_legacy", 11, 0, 2),
    ("missing_from_legacy", 9, 2, 0),
], ids=["extra_in_legacy", "missing_from_legacy"])
def test_one_sided_key_drift_fails_at_v2_equality(tmp_path, monkeypatch, drift, compared, only_v2, only_legacy):
    if drift == "extra_in_legacy":
        rows = _clean_rows() + [_forecast("EXTRA", "2017-06-01", _pred(2), pd.Timestamp("2017-06-01")),
                                _forecast("EXTRA2", "2018-06-01", _pred(3), pd.Timestamp("2018-06-01"))]
    else:
        rows = [r for r in _clean_rows() if r["ticker"] not in ("EVT2017", "EVT2018")]
    code, _ = _fallback(tmp_path, monkeypatch, rows)
    assert code == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("v2_equality", "v2_mismatch")
    assert doc["v2_equality"] == {"status": "mismatch", "keys_compared": compared, "keys_only_v2": only_v2,
                                  "keys_only_legacy": only_legacy, "columns_compared": 25, "mismatches": {}}
    assert doc["refit"] is None


def test_bad_legacy_provenance_fails_at_fold_rows_on_the_legacy_table(tmp_path, monkeypatch):
    code, _ = _fallback(tmp_path, monkeypatch, _clean_rows({2017: {"pred_abs_move_model_id": "other_v9"}}))
    assert code == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("fold_rows", "fold_row_mismatch")
    assert doc["v2_equality"] is None and doc["refit"] is None
    assert doc["row_checks"] == {
        "pred_abs_move": {"rows": 11, "bad_fold_start": 0, "bad_model_id": 1, "cutoff_not_before_event": 0, "failed_years": [2017]},
        "pred_iv_crush_30": CLEAN_CHECKS["pred_iv_crush_30"]}


def test_missing_legacy_file_is_refused_at_inputs(tmp_path, monkeypatch):
    _narrow(monkeypatch, PROV)
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_legacy_argv(tmp_path, snap, tmp_path / "missing.parquet", "0" * 64)) == 1
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_unreadable")
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": None, "rows": None}


def test_non_parquet_legacy_with_matching_pin_is_unreadable(tmp_path, monkeypatch):
    _narrow(monkeypatch, PROV)
    snap = _snapshot(tmp_path, _clean_rows())
    path = tmp_path / "legacy.parquet"
    path.write_bytes(b"not a parquet file")
    sha = _sha(path)
    assert tier4.main(_legacy_argv(tmp_path, snap, path, sha)) == 1
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_unreadable")
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": sha, "rows": None}


def test_wrong_pin_is_a_hash_mismatch_before_any_parse(tmp_path, monkeypatch):
    _narrow(monkeypatch, PROV)
    snap = _snapshot(tmp_path, _clean_rows())
    path = tmp_path / "legacy.parquet"
    path.write_bytes(b"not a parquet file")
    sha = _sha(path)
    assert tier4.main(_legacy_argv(tmp_path, snap, path, "f" * 64)) == 1
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_hash_mismatch")
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": sha, "rows": None}


def test_legacy_lacking_a_required_column_is_refused(tmp_path, monkeypatch):
    _narrow(monkeypatch, PROV)
    snap = _snapshot(tmp_path, _clean_rows())
    path = _write_legacy(tmp_path / "legacy.parquet", _clean_rows(), drop=("pred_abs_move",))
    assert tier4.main(_legacy_argv(tmp_path, snap, path, _sha(path))) == 1
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_column_missing")
    assert doc["failure"]["detail"] == '["pred_abs_move"]'
    assert doc["inputs"]["legacy_tier4"]["rows"] is None


def test_legacy_over_the_row_cap_is_refused_before_decode(tmp_path, monkeypatch):
    monkeypatch.setattr(NoRead, "calls", [])
    monkeypatch.setattr(tier4, "MAX_TABLE_ROWS", 11)
    monkeypatch.setattr(legacy, "pq", types.SimpleNamespace(ParquetFile=NoRead))
    extra = _forecast("EXTRA", "2016-06-01", _pred(2), pd.Timestamp("2016-06-01"))
    code, path = _fallback(tmp_path, monkeypatch, _clean_rows() + [extra])
    assert code == 1
    assert NoRead.calls == []
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_too_large")
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": _sha(path), "rows": None}


def test_legacy_whose_footer_expands_past_the_cap_is_refused_before_decode(tmp_path, monkeypatch):
    snap, path = _big_legacy(tmp_path, monkeypatch, use_dictionary=False, compression="zstd")
    assert path.stat().st_size < 500_000
    monkeypatch.setattr(NoRead, "calls", [])
    monkeypatch.setattr(legacy, "pq", types.SimpleNamespace(ParquetFile=NoRead))
    assert tier4.main(_legacy_argv(tmp_path, snap, path, _sha(path))) == 1
    assert NoRead.calls == []
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_too_large")
    assert "footer says" in doc["failure"]["detail"]
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": _sha(path), "rows": None}


def test_legacy_whose_decoded_bytes_pass_the_cap_is_refused_by_the_running_budget(tmp_path, monkeypatch):
    snap, path = _big_legacy(tmp_path, monkeypatch)
    meta = pq.ParquetFile(path).metadata
    assert sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups)) <= 500_000
    monkeypatch.setattr(legacy, "BATCH_ROWS", 2)
    assert tier4.main(_legacy_argv(tmp_path, snap, path, _sha(path))) == 1
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_too_large")
    assert doc["failure"]["detail"] == "decoded bytes exceed 500000"
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": _sha(path), "rows": None}


def test_legacy_at_the_row_cap_is_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(tier4, "MAX_TABLE_ROWS", 11)
    code, _ = _fallback(tmp_path, monkeypatch, _clean_rows())
    assert code == 0
    doc = _receipt(tmp_path)
    assert doc["status"] == "pass" and doc["inputs"]["legacy_tier4"]["rows"] == 11


def test_legacy_over_the_byte_cap_is_refused_before_hashing(tmp_path, monkeypatch):
    monkeypatch.setattr(legacy, "MAX_LEGACY_BYTES", 10)
    code, _ = _fallback(tmp_path, monkeypatch, _clean_rows())
    assert code == 1
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_too_large")
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": None, "rows": None}


def test_duplicate_legacy_key_is_refused(tmp_path, monkeypatch):
    code, path = _fallback(tmp_path, monkeypatch, _clean_rows() + [_clean_rows()[0]])
    assert code == 1
    doc = _receipt(tmp_path)
    _refused_at_inputs(doc, "legacy_duplicate_keys")
    assert doc["inputs"]["legacy_tier4"] == {"absent_columns": PROV, "sha256": _sha(path), "rows": 12}


def test_forecast_column_absent_from_v2_contract_is_refused_even_with_both_flags(tmp_path, monkeypatch):
    code, _ = _fallback(tmp_path, monkeypatch, _clean_rows(), narrow=["pred_abs_move"])
    assert code == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"], doc["failure"]["detail"]) == ("inputs", "column_missing", '["pred_abs_move"]')
    assert doc["inputs"]["legacy_tier4"] is None and doc["v2_equality"] is None
