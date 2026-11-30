"""EXP-191 S2b Q_raw tests: the real fit-file loader on real files in tmp_path (hand-sorted medians, file order, every Load refusal),
the forecast coverage, the prepare driver (happy run and refusals, order), the inner and outer stages with Q_raw, and
split_sources_config with the run.py main end to end.

Expected values are hand-written here: the medians are sorted by hand, and the stage tests use the stand-in forecasts and pins of
test_size_mw_prepare. The fit files are written with engine.v2.foundation.content_hash (the receipt format). Nothing calls the code
under test to make an oracle."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from experiments import size_mw_prepare as prepare, size_mw_qraw as qraw, size_pnl_sources as sources_mod, size_pnl_driver as base
from experiments import size_mw_arms as arms
from experiments import size_pnl_receipts as receipts
from experiments import size_quantile_walk as walk
from tests.v2.research.test_size_mw_inner import _inner, _prepare, _refused, _world
from tests.v2.research.test_size_mw_outer import _inner_done, _outer, pools  # noqa: F401
from tests.v2.research import test_size_mw_prepare as mp
from tests.v2.research.test_size_mw_prepare import (QPINS, QRAW, RECEIPT, RUN_MODULE, _argv, _expected_file, _no_load, _set_table, _table,  # noqa: F401
                                                    factory, isolated, passed_guard, sources)
from tests.v2.research.test_size_width_f_run import m0, stubbed  # noqa: F401

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
LEVELS = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]  # the seven EXP-190 levels, 0.5 at index 3
# file -> (event ids in file order, the 1x2 rows, unsorted); the 2x2 key holds the same rows times ten
BODIES = {"fit_2023.json": (["E1", "X9"], [[9.0, 1.0, 7.0, 2.0, 8.0, 3.0, 6.0], [1.0] * 7]),
          "fit_2024.json": (["E2"], [[5.0, 4.0, 3.0, 8.0, 1.0, 0.0, -1.0]]),
          "fit_2025.json": (["E4", "E3", "X7"], [[4.0, 9.0, 2.0, 6.0, 5.0, 1.0, 3.0], [-4.0, -3.0, -2.0, -1.0, 5.0, 6.0, 7.0], [1.0] * 7])}
# hand-sorted medians (sorted row, position 3): E1 6.0 (the raw column says 2.0), E2 3.0 (raw 8.0), E4 4.0 (raw 6.0),
# E3's median -1.0 floors to 0.0. In file order (fit_2023, fit_2024, fit_2025; row order) the extra ids X9 and X7 are included.
VALUES = [("E1", 6.0), ("X9", 1.0), ("E2", 3.0), ("E4", 4.0), ("E3", 0.0), ("X7", 1.0)]
EXPECTED = {"E1": 6.0, "E2": 3.0, "E3": 0.0, "E4": 4.0}
KEYS = {"catalog": "c", "store_root": "s", "spec": "sp", "plan_ref": "p", "snapshot_id": "snap", "crush_snapshot_id": "cs", "production_hash": "ph"}
REAL_PINS, REAL_LOAD = qraw.pins, qraw.load_fits  # captured before any test runs: the isolated fixture stubs the older tests' copies


@pytest.fixture
def real_qraw(monkeypatch):
    """The real pins and loader, in place of the older tests' stand-ins."""
    monkeypatch.setattr(qraw, "pins", REAL_PINS)
    monkeypatch.setattr(qraw, "load_fits", REAL_LOAD)


def _body(ids, rows, *, configuration=(1, 2), status="ok", failure=None, raw=None):
    """A synthetic size_quantile_fit.v1 document (before its content_hash)."""
    return {"schema_version": "size_quantile_fit.v1", "inputs": {"fixture": "synthetic"}, "levels": LEVELS, "configuration": list(configuration),
            "selection_losses": {}, "arm_id": "fixture", "event_ids": list(ids), "status": status, "failure": failure,
            "raw": raw if raw is not None else {"1x2": rows, "2x2": [[10.0 * v for v in row] for row in rows]}}


def _write(path, body):
    """The file's text: the body with its content_hash; returns that hash."""
    stored = content_hash(body)
    path.write_text(json.dumps({**body, "content_hash": stored}, sort_keys=True), encoding="utf-8")
    return stored


def _fits(directory, bodies=None):
    """The three fit files under ``directory`` (BODIES, with ``bodies`` replacing some by name); returns each file's hash by name."""
    directory.mkdir(parents=True, exist_ok=True)
    chosen = {name: _body(*BODIES[name]) for name in BODIES} | (bodies or {})
    return {name: _write(directory / name, body) for name, body in chosen.items()}


def _receipt(pins):
    return {**RECEIPT, "q_raw": {"fit_content_hashes": pins}}


def _refusal(call, reason, name):
    with pytest.raises(OpsError) as caught:
        call()
    exc = caught.value
    assert exc.code == CONFLICT and exc.problem.details["reason"] == reason
    assert "Q_raw" in exc.problem.message and name in exc.problem.message
    return exc


def _driver_refused(tmp_path, pins, fits_dir, src=None):
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        prepare.run(sources() if src is None else src, out, prereg=lambda: _receipt(pins), fits_dir=fits_dir)
    assert not out.exists()  # a refusal writes nothing, not even the out dir
    return caught.value


def _reason(exc):
    return exc.problem.details["reason"]


# ---- pins, binding, model id and the table -------------------------------------------------

@pytest.mark.parametrize("block", [{}, {"fit_content_hashes": {"fit_2023.json": "sha256:" + "a" * 64}}, {"fit_content_hashes": {**QPINS, "fit_2026.json": "x"}}, "not a dict"],
                         ids=["absent", "two_files", "extra_file", "not_a_dict"])
def test_pins_must_map_exactly_the_three_fit_files(block, real_qraw):
    with pytest.raises(OpsError) as caught:
        qraw.pins({"q_raw": block})
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC" and _reason(caught.value) == "q_raw_pins_invalid"


def test_the_pins_are_the_receipts_three_hashes(real_qraw):
    assert qraw.pins({"q_raw": {"fit_content_hashes": QPINS}}) == QPINS


def test_the_binding_and_model_id_follow_the_pins(real_qraw):
    assert qraw.binding(QPINS) == {"model": "Q_raw", "fit_content_hashes": QPINS}
    assert qraw.model_id(QPINS) == content_hash({"arm": "Q_raw", "rule": "EXP-191 design 2.2", "fit_content_hashes": QPINS})


def test_table_takes_the_stored_forecasts_by_event_id():
    m0_table = pd.DataFrame({"event_date": pd.to_datetime(["2023-06-10", "2024-08-07"]), "pred_move": [5.0, 6.0], "pred_crush": [-12.0, -11.0]},
                            index=pd.Index(["E2", "E1"], name="event_id"))
    stored = pd.DataFrame({"event_id": ["E1", "E2"], "f_Q_raw": [4.0, 4.5]})
    out = qraw.table(m0_table, stored)
    assert out["pred_move"].tolist() == [4.5, 4.0]  # E2 then E1, as the M0 table's rows, with the stored forecast of each
    assert out["pred_crush"].tolist() == [-12.0, -11.0]  # unchanged: pred_crush is M0's own column, in M0's row order (E2 -12, E1 -11)


# ---- the loader: hand-sorted medians, file order, configuration ----------------------------

def test_the_loader_takes_hand_sorted_medians_in_file_order(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    hashes, values = qraw.load_fits(str(directory), pins)
    assert hashes == pins and values == VALUES


def test_the_configuration_selects_its_raw_key(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory, {"fit_2023.json": _body(["E1", "X9"], BODIES["fit_2023.json"][1], configuration=(2, 2))})
    _, values = qraw.load_fits(str(directory), pins)
    assert values[0] == ("E1", 60.0)  # the 2x2 key: [90, 10, 70, 20, 80, 30, 60] sorts to a median of 60, not the 1x2 key's 6.0


def test_a_bad_fit_2023_refuses_before_an_absent_fit_2024_is_looked_at(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    (directory / "fit_2023.json").write_text("{not json", encoding="utf-8")
    (directory / "fit_2024.json").unlink()
    exc = _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")
    assert "fit_2024.json" not in str(exc)


# ---- the loader's refusals: each names Q_raw and the file, and never the directory --------

def test_no_fits_directory_refuses_model_inputs_missing_and_names_the_first_file(tmp_path, real_qraw):
    _refusal(lambda: qraw.load_fits(None, _fits(tmp_path / "fits")), "model_inputs_missing", "fit_2023.json")


def test_an_absent_file_refuses_model_inputs_missing(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    (directory / "fit_2024.json").unlink()
    exc = _refusal(lambda: qraw.load_fits(str(directory), pins), "model_inputs_missing", "fit_2024.json")
    assert str(directory) not in str(exc)


def test_a_symlink_to_a_valid_file_refuses_fit_receipt_unreadable(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    target = tmp_path / "elsewhere.json"
    target.write_bytes((directory / "fit_2023.json").read_bytes())
    (directory / "fit_2023.json").unlink()
    (directory / "fit_2023.json").symlink_to(target)
    exc = _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")
    assert str(tmp_path) not in str(exc)


def test_a_fifo_in_place_of_the_file_refuses_fit_receipt_unreadable_without_hanging(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    (directory / "fit_2023.json").unlink()
    os.mkfifo(directory / "fit_2023.json")
    _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")


def test_a_directory_in_place_of_the_file_refuses_fit_receipt_unreadable(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    (directory / "fit_2023.json").unlink()
    (directory / "fit_2023.json").mkdir()
    _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")


def test_an_oversize_file_refuses_fit_receipt_unreadable(tmp_path, monkeypatch, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    monkeypatch.setattr(walk, "MAX_RECEIPT_BYTES", 10)  # read at call time: every fixture file is larger
    _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")


def test_an_unparsable_file_refuses_fit_receipt_unreadable(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    (directory / "fit_2023.json").write_text("{not json", encoding="utf-8")
    _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")


def test_a_non_dict_json_file_refuses_fit_receipt_unreadable(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    (directory / "fit_2023.json").write_text("[1, 2]", encoding="utf-8")
    _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")


def test_a_wrong_schema_refuses_fit_receipt_unreadable(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    wrong = {**_body(*BODIES["fit_2023.json"]), "schema_version": "size_quantile_fit.v0"}
    pins = _fits(directory, {"fit_2023.json": wrong})  # self-consistent and pinned: only the schema is wrong
    _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")


def test_a_genuine_fit_failed_receipt_refuses_fit_receipt_unreadable_and_names_the_status(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    failed = _body([], [], status="fit_failed", failure="no fit", raw={})
    pins = _fits(directory, {"fit_2023.json": failed})  # self-consistent, and its hash is the pin
    exc = _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")
    assert "fit_failed" in exc.problem.message


def test_a_tampered_body_refuses_fit_receipt_unreadable(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    original = _body(*BODIES["fit_2023.json"])
    changed = {**original, "raw": {"1x2": [[9.0, 1.0, 7.0, 2.0, 8.0, 3.0, 60.0], [1.0] * 7], "2x2": original["raw"]["2x2"]}}
    (directory / "fit_2023.json").write_text(json.dumps({**changed, "content_hash": content_hash(original)}, sort_keys=True), encoding="utf-8")
    _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_unreadable", "fit_2023.json")


def test_a_self_consistent_file_that_is_not_the_pin_refuses_fit_receipt_changed(tmp_path, real_qraw):
    directory = tmp_path / "fits"
    pins = _fits(directory)
    _fits(directory, {"fit_2025.json": _body(["E4", "E3", "X7"], [[4.0, 9.0, 2.0, 6.0, 5.0, 1.0, 60.0], BODIES["fit_2025.json"][1][1], [1.0] * 7])})
    _refusal(lambda: qraw.load_fits(str(directory), pins), "fit_receipt_changed", "fit_2025.json")


# ---- forecast coverage -------------------------------------------------------------------------

def test_forecasts_are_aligned_with_the_event_ids_and_ignore_the_extra_ids():
    assert qraw.forecasts(VALUES, ["E1", "E2", "E3", "E4"], [2023, 2024, 2025, 2025]).tolist() == [6.0, 3.0, 0.0, 4.0]


@pytest.mark.parametrize("values, years_of_bad", [
    (VALUES + [("E1", 2.0)], "{2023: 1}"),  # E1 in two files
    ([v for v in VALUES if v[0] != "E4"], "{2025: 1}"),  # E4 in no file
    ([(e, float("nan") if e == "E3" else f) for e, f in VALUES], "{2025: 1}")],  # E3's only value is not finite
    ids=["duplicate", "missing", "non_finite"])
def test_a_bad_coverage_refuses_with_the_year_counts(values, years_of_bad):
    with pytest.raises(OpsError) as caught:
        qraw.forecasts(values, ["E1", "E2", "E3", "E4"], [2023, 2024, 2025, 2025])
    assert caught.value.code == CONFLICT and _reason(caught.value) == "model_inputs_missing"
    assert caught.value.problem.message == f"Q_raw lacks exactly one finite forecast for 1 common-set events by year: {years_of_bad}"


# ---- the prepare driver: happy run, refusals that write nothing, and their order -------------

def test_the_happy_run_publishes_the_loaded_forecasts_and_binds_the_file_hashes(tmp_path, monkeypatch, real_qraw):
    _set_table(monkeypatch, _table())
    directory = tmp_path / "fits"
    pins = _fits(directory)
    out = tmp_path / "out"
    prepare.run(sources(), out, prereg=lambda: _receipt(pins), fits_dir=str(directory))
    frame = pd.read_parquet(out / "population.parquet")
    assert list(frame.columns) == ["event_id", "event_date", "f_M0", "f_BC", "f_M3", "f_E-log", "f_N-log", "f_Q_raw", "pred_crush"]
    assert frame["event_id"].tolist() == ["E1", "E2", "E3", "E4"]
    assert frame["f_Q_raw"].tolist() == [6.0, 3.0, 0.0, 4.0]
    body = json.loads((out / "receipts" / "population.json").read_text(encoding="utf-8"))
    binding = {"model": "Q_raw", "fit_content_hashes": pins}
    assert body["arms"]["Q_raw"] == {"model_id": content_hash({"arm": "Q_raw", "rule": "EXP-191 design 2.2", "fit_content_hashes": pins}),
                                     "run_as": "Q_raw", "names": ["Q_raw"], "bindings": {"inner": binding, "outer": binding}}


def test_a_q_raw_load_refusal_writes_nothing(tmp_path, monkeypatch, real_qraw):
    _set_table(monkeypatch, _table())
    directory = tmp_path / "fits"
    pins = _fits(directory)
    (directory / "fit_2024.json").unlink()
    exc = _driver_refused(tmp_path, pins, str(directory))
    assert _reason(exc) == "model_inputs_missing" and "fit_2024.json" in exc.problem.message and "Q_raw" in exc.problem.message


def test_a_changed_pin_refuses_fit_receipt_changed_and_writes_nothing(tmp_path, monkeypatch, real_qraw):
    _set_table(monkeypatch, _table())
    directory = tmp_path / "fits"
    pins = _fits(directory)
    _fits(directory, {"fit_2025.json": _body(["E4", "E3", "X7"], [[4.0, 9.0, 2.0, 6.0, 5.0, 1.0, 60.0], BODIES["fit_2025.json"][1][1], [1.0] * 7])})
    assert _reason(_driver_refused(tmp_path, pins, str(directory))) == "fit_receipt_changed"


def test_a_missing_fits_directory_refuses_model_inputs_missing_and_writes_nothing(tmp_path, monkeypatch, real_qraw):
    _set_table(monkeypatch, _table())
    assert _reason(_driver_refused(tmp_path, QPINS, None)) == "model_inputs_missing"


def test_a_missing_coverage_event_refuses_with_its_year_count(tmp_path, monkeypatch, real_qraw):
    _set_table(monkeypatch, _table())
    directory = tmp_path / "fits"
    pins = _fits(directory, {"fit_2025.json": _body(["E4", "X7"], [[4.0, 9.0, 2.0, 6.0, 5.0, 1.0, 3.0], [1.0] * 7])})  # E3 is in no file
    exc = _driver_refused(tmp_path, pins, str(directory))
    assert _reason(exc) == "model_inputs_missing"
    assert exc.problem.message == "Q_raw lacks exactly one finite forecast for 1 common-set events by year: {2025: 1}"


def test_a_duplicate_event_across_two_files_refuses_and_writes_nothing(tmp_path, monkeypatch, real_qraw):
    _set_table(monkeypatch, _table())
    directory = tmp_path / "fits"
    pins = _fits(directory, {"fit_2024.json": _body(["E2", "E1"], [[5.0, 4.0, 3.0, 8.0, 1.0, 0.0, -1.0], [9.0, 1.0, 7.0, 2.0, 8.0, 3.0, 6.0]])})
    exc = _driver_refused(tmp_path, pins, str(directory))
    assert _reason(exc) == "model_inputs_missing" and exc.problem.message.endswith("by year: {2023: 1}")  # E1 is 2023 in two files


def test_a_non_finite_output_refuses_model_inputs_missing_and_writes_nothing(tmp_path, monkeypatch, real_qraw):
    _set_table(monkeypatch, _table())
    directory = tmp_path / "fits"
    pins = _fits(directory, {"fit_2025.json": _body(["E4", "E3", "X7"], [[4.0, float("nan"), 2.0, 6.0, 5.0, 1.0, 3.0], BODIES["fit_2025.json"][1][1], [1.0] * 7])})
    exc = _driver_refused(tmp_path, pins, str(directory))
    assert _reason(exc) == "model_inputs_missing" and exc.problem.message.endswith("by year: {2025: 1}")  # E4's only value is NaN


def test_an_empty_common_set_refuses_empty_population_before_the_q_raw_coverage(tmp_path, monkeypatch, real_qraw):
    _set_table(monkeypatch, _table())
    # M3's events are disjoint from M0's (renamed ids, 2025 rows kept so arms.bind passes): the common set E is empty. The driver's
    # own loads all pass, so prepare's empty_population check is the one that fires.
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.set_axis(pd.Index(["Z" + e for e in t.index], name="event_id")))
    directory = tmp_path / "fits"
    pins = _fits(directory, {"fit_2025.json": _body(["X7"], [[1.0] * 7])})  # E3 and E4 lack forecasts too: the coverage refusal, were it reached
    exc = _driver_refused(tmp_path, pins, str(directory))  # asserts that out does not exist
    assert _reason(exc) == "empty_population" and "the planned population is empty" in exc.problem.message
    assert exc.code == CONFLICT


def test_a_q_raw_load_refusal_comes_before_the_readers(tmp_path, monkeypatch, real_qraw):
    monkeypatch.setattr(prepare.driver, "_load", _no_load)  # the readers must not run before the Q_raw files are loaded
    exc = _driver_refused(tmp_path, QPINS, None)
    assert _reason(exc) == "model_inputs_missing"


def test_an_arm_refused_at_bind_comes_before_the_fit_files_are_opened(tmp_path, monkeypatch):
    real = base._prepare  # the isolated fixture's roster, with E-log's inner inputs not ready

    def excluded(src_, stage, ids=None, *admission):
        roster, bound, production = real(src_, stage, ids, *admission)
        return roster, {**bound, "tables": {**bound["tables"], "id-E-log": {"status": "excluded", "reason": "partial"}}}, production
    monkeypatch.setattr(base, "_prepare", excluded)
    monkeypatch.setattr(qraw, "load_fits", _no_load)  # any open of a fit file would fail the test
    exc = _driver_refused(tmp_path, QPINS, None)
    assert _reason(exc) == "model_inputs_missing" and "E-log" in exc.problem.message


# ---- the inner and outer stages with Q_raw ---------------------------------------------------

def test_the_inner_stage_of_q_raw_scores_its_own_forecasts(tmp_path, monkeypatch, capsys, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    calls = []
    exc = _refused("reference_missing", lambda: _inner(src, out, frames, pins, receipt, model="Q_raw", calls=calls))  # no M0 inner yet: Q_raw's reference is missing
    assert exc.code == CONFLICT and calls == [] and not (out / "models" / "Q_raw").exists()
    _inner(src, out, frames, pins, receipt)  # M0's inner first: the reference Q_raw is checked against
    capsys.readouterr()
    summary = _inner(src, out, frames, pins, receipt, model="Q_raw")
    assert summary == {"stage": "inner", "model": "Q_raw", "months": 1, "output_months": 1}
    mdir = out / "models" / "Q_raw"
    scored = pd.read_parquet(mdir / "scored" / "2024-02.parquet")
    assert "f_Q_raw" in scored.columns and "f_M0" not in scored.columns and not scored.empty
    assert set(scored["event_id"].astype(str)) == {"E1", "E2"}  # the hand-written set of the 2024-02 events
    assert [QRAW[str(e)] for e in scored["event_id"]] == list(scored["f_Q_raw"])  # the stand-in forecasts, E1 4.0 and E2 4.5
    assert (scored["f_Q_raw"] != 6.0).all()  # M0 forecasts 6.0 for both: Q_raw is not M0
    body = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")
    assert body["model"] == "Q_raw" and body["arms"] == ["Q_raw"]
    assert body["model_id"] == content_hash({"arm": "Q_raw", "rule": "EXP-191 design 2.2", "fit_content_hashes": QPINS})
    assert body["arm_binding"] == {"model": "Q_raw", "fit_content_hashes": QPINS}


def test_the_outer_stage_of_q_raw_pools_its_own_forecasts(tmp_path, monkeypatch, m0, stubbed, pools):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)  # every arm's inner, Q_raw's included
    _outer(src, out, frames, pins, receipt, model="M0")
    before = len(pools)
    assert _outer(src, out, frames, pins, receipt, model="Q_raw") == {"stage": "outer", "model": "Q_raw", "months": 1, "output_months": 1}
    rows, _printed = pools[before]
    assert {str(e): float(v) for e, v in rows["pred_move"].items()} == {"E1": 4.0, "E2": 4.5}  # the 2025-02 pool: E1 and E2, Q_raw's forecasts
    scored = pd.read_parquet(out / "models" / "Q_raw" / "scored" / "2025-02.parquet")
    assert set(scored["event_id"].astype(str)) == {"E3", "E4"}  # the hand-written set of the 2025-02 events (the simulated and labelled ids)
    assert [QRAW[str(e)] for e in scored["event_id"]] == list(scored["f_Q_raw"])  # the stand-in forecasts, E3 5.0 and E4 6.25


def test_a_q_raw_binding_that_differs_from_the_receipt_pins_refuses_population_changed(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    monkeypatch.setattr(qraw, "pins", lambda receipt_: {name: "sha256:" + "9" * 64 for name in QPINS})  # the receipt's pins now differ
    exc = _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, model="Q_raw"))
    assert exc.code == CONFLICT and "Q_raw inputs differ" in str(exc)
    assert not (out / "models" / "Q_raw").exists()


# ---- the binding comparison alone, in stage_table (the model id is checked separately) ----------

BINDING = {"model": "Q_raw", "fit_content_hashes": QPINS}
OTHER_BINDING = {"model": "Q_raw", "fit_content_hashes": {name: "sha256:" + "9" * 64 for name in QPINS}}
MODEL_ID = content_hash({"arm": "Q_raw", "rule": "EXP-191 design 2.2", "fit_content_hashes": QPINS})


@pytest.mark.parametrize("stage", ["inner", "outer"])
def test_a_q_raw_binding_alone_that_differs_refuses_population_changed(stage, real_qraw):
    pop = {"arms": {"Q_raw": {"model_id": MODEL_ID, "bindings": {stage: OTHER_BINDING}}}}  # the model id matches the receipt's pins
    exc = _refused("population_changed", lambda: arms.stage_table(None, stage, pop, "Q_raw", None, None, _receipt(QPINS)))
    assert exc.code == CONFLICT


@pytest.mark.parametrize("stage", ["inner", "outer"])
def test_a_q_raw_model_id_alone_that_differs_refuses_population_changed(stage, real_qraw):
    pop = {"arms": {"Q_raw": {"model_id": "sha256:" + "0" * 64, "bindings": {stage: BINDING}}}}  # the binding matches the receipt's pins
    exc = _refused("population_changed", lambda: arms.stage_table(None, stage, pop, "Q_raw", None, None, _receipt(QPINS)))
    assert exc.code == CONFLICT


def test_an_outer_stage_needs_the_q_raw_inner_too(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    for arm in ("M0", "BC", "M3", "E-log", "N-log"): _inner(src, out, frames, pins, receipt, model=arm)  # Q_raw's inner is missing
    calls = []
    exc = _refused("inner_incomplete", lambda: _outer(src, out, frames, pins, receipt, model="M0", calls=calls))
    assert exc.code == CONFLICT and calls == []


# ---- split_sources_config and the run.py gates -------------------------------------------------

def test_the_factory_sees_the_config_without_the_key_and_args_are_restored(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**KEYS, "exp190_fits_dir": "/fits"}), encoding="utf-8")
    args = SimpleNamespace(sources_config=str(config))
    seen = {}
    with qraw.split_sources_config(args) as fits_dir:
        seen["path"] = args.sources_config
        seen["doc"] = sources_mod._config(args.sources_config)  # the real config reader accepts the stripped file
    assert fits_dir == "/fits" and seen["doc"] == KEYS
    assert args.sources_config == str(config) and not Path(seen["path"]).exists()  # restored; the temporary file is removed


@pytest.mark.parametrize("case", ["no_path", "missing_file", "unparsable", "not_a_dict", "blank_dir"])
def test_a_config_without_a_usable_fits_key_leaves_args_untouched(tmp_path, case):
    path = tmp_path / "config.json"
    if case == "unparsable": path.write_text("not json", encoding="utf-8")
    if case == "not_a_dict": path.write_text("[1]", encoding="utf-8")
    if case == "blank_dir": path.write_text(json.dumps({**KEYS, "exp190_fits_dir": "  "}), encoding="utf-8")
    original = {"no_path": None, "missing_file": str(tmp_path / "absent.json")}.get(case, str(path))
    args = SimpleNamespace(sources_config=original)
    with qraw.split_sources_config(args) as fits_dir:
        assert fits_dir is None
        if case == "blank_dir": assert args.sources_config != original  # the key is present: the factory gets the stripped copy
        else: assert args.sources_config == original
    assert args.sources_config == original


def test_run_main_prepare_passes_the_config_fits_dir_and_hides_the_key_from_the_factory(tmp_path, monkeypatch, capsys, passed_guard, factory):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**KEYS, "exp190_fits_dir": "/the/fits"}), encoding="utf-8")
    seen, calls = {}, {}

    def make(args):
        seen["doc"] = json.loads(Path(args.sources_config).read_text(encoding="utf-8"))
        return sources()
    factory["make"] = make

    def fake_run(src, out_dir, *, prereg, fits_dir=None):
        calls["fits_dir"] = fits_dir
        return {"stage": "prepare", "events": 0, "coverage": {}}
    monkeypatch.setattr(prepare, "run", fake_run)
    code = RUN_MODULE.main(_argv(tmp_path, _expected_file(tmp_path)) + ["--sources-config", str(config)])
    assert code == 0 and calls == {"fits_dir": "/the/fits"}
    assert seen["doc"] == KEYS
    assert json.loads(capsys.readouterr().out) == {"stage": "prepare", "events": 0, "coverage": {}}
