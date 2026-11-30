"""EXP-191 windowed stages: the spec's ``windows`` block shifted to data_start 2022-01-01 (synthetic only, tmp_path, no ledger, no data/).

The shifted block and every expected value are written out by hand here; nothing calls the code under test to make an oracle."""
import json
from datetime import date

import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from experiments import experiment_windows, size_mw_arms as arms, size_mw_inner as inner, size_mw_outer as outer, size_mw_prepare as prepare
from experiments import size_mw_prereg as guard, size_pnl_driver as base, size_pnl_readers as readers, size_pnl_receipts as receipts, size_width_f_store as fstore
from tests.v2.research import test_size_mw_prepare as mp
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as f_run
from tests.v2.research.test_size_mw_inner import _inner, _prepare, _refused, _world  # noqa: F401
from tests.v2.research.test_size_mw_outer import _outer
from tests.v2.research.test_size_mw_prepare import RECEIPT, RUN_MODULE, _argv, _set_table, _table, isolated  # noqa: F401
from tests.v2.research.test_size_pnl_driver import sources
from tests.v2.research.test_size_width_f_run import m0, stubbed  # noqa: F401

SHIFTED = {"data_start": "2022-01-01", "emit_from": "2022-07-01", "inner_end": "2025-01-01", "outer_year": 2025,
           "periods": [{"name": "2022H2", "start": "2022-07-01", "end": "2023-01-01"}, {"name": "2023", "start": "2023-01-01", "end": "2024-01-01"},
                       {"name": "2024", "start": "2024-01-01", "end": "2025-01-01"}, {"name": "2025", "start": "2025-01-01", "end": "2026-01-01"}]}
NAMES = ["2022H2", "2023", "2024", "2025"]
SHIFTED_RECEIPT = {**RECEIPT, "periods": NAMES, "windows": SHIFTED}
# a valid block whose outer year is 2024: it is not the shared loader's 2025 window, so windows_of refuses it
OUTER_2024 = {"data_start": "2022-01-01", "emit_from": "2022-07-01", "inner_end": "2024-01-01", "outer_year": 2024,
              "periods": [{"name": "2022H2", "start": "2022-07-01", "end": "2023-01-01"}, {"name": "2023", "start": "2023-01-01", "end": "2024-01-01"},
                          {"name": "2024", "start": "2024-01-01", "end": "2025-01-01"}]}
CASES = {"missing": {k: v for k, v in SHIFTED_RECEIPT.items() if k != "windows"},
         "none": {**SHIFTED_RECEIPT, "windows": None},
         "periods_differ": {**SHIFTED_RECEIPT, "periods": ["2023H2", "2024", "2025"]},
         "outer_2024": {**SHIFTED_RECEIPT, "periods": ["2022H2", "2023", "2024"], "windows": OUTER_2024}}
# the hand-written message fragment each refusal carries
MESSAGES = {"missing": "windows invalid: rule 1: the spec has no windows object",
            "none": "windows invalid: rule 1: the spec has no windows object",
            "periods_differ": "periods must be the names of the windows block's periods",
            "outer_2024": "outer year must have the shared loader's outer window"}


# ---- A: the windows refusal comes before the bounded check, and writes nothing ----------

@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("stage", ["prepare", "inner", "outer"])
def test_a_windows_refusal_precedes_the_bounded_check_and_writes_nothing(tmp_path, monkeypatch, stage, case):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    receipt, out = CASES[case], tmp_path / "out"
    run = {"prepare": lambda: prepare.run(sources(), out, prereg=lambda: receipt),
           "inner": lambda: inner.run(sources(), out, model="M0", f_inputs=None, prereg=lambda: receipt),
           "outer": lambda: outer.run(sources(), out, model="M0", f_inputs=None, prereg=lambda: receipt)}[stage]
    exc = _refused("windows_invalid", run)
    assert exc.code == "INVALID_EXPERIMENT_SPEC" and MESSAGES[case] in exc.problem.message
    assert not out.exists()


# ---- B: run.py refuses a guard receipt without windows before the bounded check -------

def test_a_guard_receipt_without_windows_is_refused_windows_invalid_by_main(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    monkeypatch.setattr(guard, "require_preregistration", lambda *a, **k: {key: value for key, value in RECEIPT.items() if key != "windows"})
    code = RUN_MODULE.main(_argv(tmp_path, tmp_path / "missing.json", sources_spec="no_such_module_exp191_windows:make"))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "windows_invalid"
    assert "windows invalid: rule 1: the spec has no windows object" in refusal["message"]


def test_a_guard_receipt_with_date_objects_in_windows_is_refused_windows_invalid_by_main(tmp_path, monkeypatch, capsys):
    # what yaml.safe_load yields for unquoted dates: datetime.date objects, which json.dumps cannot write
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    dated = {"data_start": date(2022, 1, 1), "emit_from": date(2022, 7, 1), "inner_end": date(2025, 1, 1), "outer_year": 2025,
             "periods": [{"name": "2022H2", "start": date(2022, 7, 1), "end": date(2023, 1, 1)},
                         {"name": "2023", "start": date(2023, 1, 1), "end": date(2024, 1, 1)},
                         {"name": "2024", "start": date(2024, 1, 1), "end": date(2025, 1, 1)},
                         {"name": "2025", "start": date(2025, 1, 1), "end": date(2026, 1, 1)}]}
    receipt = {**SHIFTED_RECEIPT, "windows": dated}
    monkeypatch.setattr(guard, "require_preregistration", lambda *a, **k: receipt)
    code = RUN_MODULE.main(_argv(tmp_path, tmp_path / "missing.json", sources_spec="no_such_module_exp191_windows:make"))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "windows_invalid"
    assert "windows invalid: rule 2: dates must be YYYY-MM-DD strings on the first of a month" in refusal["message"]


# ---- D: arms.bind and stage_table carry the shifted windows -------------------------------

def test_bind_refuses_an_arm_with_no_outer_year_forecast_and_passes_the_windows_object(monkeypatch):
    _set_table(monkeypatch, _table())
    mp.OTHERS["M3"] = lambda t: t.loc[["E1", "E2"]]  # M3 has 2023 and 2024 rows only
    windows = experiment_windows.parse_windows({"windows": SHIFTED})
    seen = []
    real = base._prepare

    def spy(src, stage, ids=None, *admission):
        seen.append(admission[0])
        return real(src, stage, ids, *admission)
    monkeypatch.setattr(base, "_prepare", spy)
    exc = _refused("model_inputs_missing", lambda: arms.bind(sources(), windows))
    assert exc.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert "M3 has no 2025 forecast" in str(exc)
    assert len(seen) == 2 and all(w is windows for w in seen)  # the outer and the inner _prepare both got the shifted object


def test_stage_table_passes_the_shifted_windows_to_prepare(monkeypatch):
    _set_table(monkeypatch, _table())
    windows = experiment_windows.parse_windows({"windows": SHIFTED})
    src = sources()
    bound = arms.bind(src, windows)
    seen = []
    real = base._prepare

    def spy(src_, stage, ids=None, *admission):
        seen.append(admission[0])
        return real(src_, stage, ids, *admission)
    monkeypatch.setattr(base, "_prepare", spy)
    _, binding = arms.stage_table(src, "inner", {"arms": bound}, "M0", None, None, SHIFTED_RECEIPT)
    assert binding == bound["M0"]["bindings"]["inner"]
    assert len(seen) == 1 and seen[0] == windows  # windows_of rebuilds an equal Windows from the receipt


# ---- prepare under the shifted block: the receipt binds the block, the log names it -------

def test_the_shifted_prepare_binds_its_block_covers_its_years_and_logs_the_window(tmp_path, monkeypatch, capsys):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    summary = prepare.run(sources(), out, prereg=lambda: SHIFTED_RECEIPT)
    err = capsys.readouterr().err
    assert "[size_mw] window data_start=2022-01-01 emit_from=2022-07-01 inner_end=2025-01-01 outer_year=2025 " \
           "periods=2022H2,2023,2024,2025 arms=M0,BC,M3,E-log,N-log,Q_raw" in err
    body = receipts.load_receipt(out / "receipts" / "population.json")
    assert body["inputs"]["windows"] == SHIFTED
    assert list(summary["coverage"]) == ["2022", "2023", "2024", "2025"] and list(body["coverage"]) == ["2022", "2023", "2024", "2025"]
    assert sorted(receipts.load_receipt(out / "receipts" / "bias_ratio.json")["months"]) == ["2023-06", "2024-08", "2025-01"]  # hand-written: the plan's months from 2022-01 through January 2025


# ---- prepare under a period spanning several years: the coverage still names every year --------

SPANNING = {**SHIFTED, "periods": [{"name": "2022H2", "start": "2022-07-01", "end": "2023-01-01"},
                                   {"name": "2023-2024", "start": "2023-01-01", "end": "2025-01-01"},
                                   {"name": "2025", "start": "2025-01-01", "end": "2026-01-01"}]}
SPANNING_RECEIPT = {**RECEIPT, "periods": ["2022H2", "2023-2024", "2025"], "windows": SPANNING}


def test_a_period_spanning_several_years_covers_every_year_of_the_window(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    summary = prepare.run(sources(), out, prereg=lambda: SPANNING_RECEIPT)
    body = receipts.load_receipt(out / "receipts" / "population.json")
    assert body["inputs"]["windows"] == SPANNING
    assert list(summary["coverage"]) == ["2022", "2023", "2024", "2025"] and list(body["coverage"]) == ["2022", "2023", "2024", "2025"]
    assert summary["coverage"]["2024"]["admitted"] == 1 and body["coverage"]["2024"]["admitted"] == 1  # hand-counted: E2 (2024-08-07) is the fixture's only 2024 admission


# ---- prepare with data_start before emit_from: coverage starts at data_start, burn-in years included --------

EARLY = {**SHIFTED, "data_start": "2021-01-01"}
EARLY_RECEIPT = {**RECEIPT, "periods": NAMES, "windows": EARLY}


def test_coverage_starts_at_data_start_when_it_precedes_emit_from(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    summary = prepare.run(sources(), out, prereg=lambda: EARLY_RECEIPT)
    body = receipts.load_receipt(out / "receipts" / "population.json")
    assert list(summary["coverage"]) == ["2021", "2022", "2023", "2024", "2025"] and list(body["coverage"]) == ["2021", "2022", "2023", "2024", "2025"]
    assert summary["coverage"]["2021"]["admitted"] == 0 and body["coverage"]["2021"]["admitted"] == 0  # hand-counted: the fixture has no 2021 event


# ---- E: a late failure under the shifted window leaves no inner summary -------------------

def test_a_late_failure_under_the_shifted_window_leaves_no_inner_summary(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    receipt = {**receipt, "periods": NAMES, "windows": SHIFTED}
    _prepare(src, out, receipt)

    def boom(*args, **kwargs):
        raise RuntimeError("late failure")
    monkeypatch.setattr(fstore.Store, "close", boom)
    with pytest.raises(RuntimeError) as caught:
        _inner(src, out, frames, pins, receipt)
    assert caught.traceback[-1].name == "boom"  # raised from the store's close, the late point after the month loop
    assert (out / "models" / "M0" / "scored" / "2024-02.parquet").is_file()  # the output month was written before the failure
    assert not (out / "models" / "M0" / "receipts" / "inner_summary.json").exists()


# ---- F: the shifted window end to end: prepare, inner (M0) and outer (M0) with two 2022 events -------------------------
# The mw world's own plan has 2024 and 2025 events only, so this test extends it: Y22A in 2022-H1 (burn-in; event 2022-03-08) and
# Y22B in 2022-H2 (emitted; event 2022-09-13). Every expected value below is a literal, written by hand from these rows.
SHIFT_PLAN = (("Y22A", "AAA", "2022-03-07", "2022-03-10"), ("Y22B", "BBB", "2022-09-12", "2022-09-15"))  # (id, ticker, entry, exit)
SHIFT_EXPIRY = {"2022-03": "2022-04-15", "2022-09": "2022-10-21"}  # 39 days after each entry, as the 2024 and 2025 chains
WINDOW_LINE = "[size_mw] window data_start=2022-01-01 emit_from=2022-07-01 inner_end=2025-01-01 outer_year=2025 periods=2022H2,2023,2024,2025 arms="
POOL_LINE = "[pnl_pool] pool rows="


def _shift_plan():
    """The shifted plan: the two 2022 rows, then the mw world's 2024 and 2025 rows."""
    return pd.concat([qt._plan(*SHIFT_PLAN), f_run.PLAN], ignore_index=True)


def _shift_frames():
    """Listed chains for AAA and BBB on the 2022 events' entry and exit dates, each under its event's expiry."""
    return {(t, pd.Timestamp(d)): qt._listing(t, d, expiry=SHIFT_EXPIRY[d[:7]], quotes=f_run.TIGHT)
            for t, d in (("AAA", "2022-03-07"), ("AAA", "2022-03-10"), ("BBB", "2022-09-12"), ("BBB", "2022-09-15"))}


def _recorder(real, calls):
    """A build_pool spy: records each call's floor and the ids of its table rows and printed labels, then calls through."""
    def spy(table, labels, **kw):
        calls.append({"floor": kw.get("floor"), "rows": sorted(table.index.astype(str)), "printed": sorted(labels.index.astype(str))})
        return real(table, labels, **kw)
    return spy


def _pool_lines(err):
    return [line for line in err.splitlines() if line.startswith(POOL_LINE)]


def test_a_shifted_window_runs_end_to_end_through_prepare_inner_and_outer(tmp_path, monkeypatch, request, capsys, stubbed):
    plan, real_frames = _shift_plan(), f_run._frames
    ids = list(plan["event_id"])
    monkeypatch.setattr(f_run, "PLAN", plan)
    monkeypatch.setattr(f_run, "IDS", ids)
    monkeypatch.setattr(f_run, "ADMITTED", readers.Admitted({"events": pd.DataFrame({"event_id": ids, "event_date": plan["event_date"].to_numpy()}), "excluded": {}}))
    monkeypatch.setattr(f_run, "LABELS", pd.DataFrame({"event_id": ids, "pred_abs_move": 6.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1,
                                                       "abs_move": 4.0, "crush_pct_iv30": -10.0,
                                                       "available_as_of_date": (plan["event_date"] + pd.Timedelta(days=1)).dt.date.astype(str).to_numpy()}))
    monkeypatch.setattr(f_run, "FACTS", pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(ids, name="event_id")))
    monkeypatch.setattr(f_run, "_frames", lambda: {**real_frames(), **_shift_frames()})
    monkeypatch.setitem(mp.QRAW, "Y22A", 4.5)  # Q_raw's stand-in forecasts for the 2022 ids: the loader matches by event id
    monkeypatch.setitem(mp.QRAW, "Y22B", 5.5)
    m0_table = request.getfixturevalue("m0")  # the M0 table of the shifted plan: requested after the patches above
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0_table)
    receipt = {**receipt, "periods": NAMES, "windows": SHIFTED}

    # prepare: the population holds the 2022 ids, its coverage counts them, and the log names the window and the arms
    summary = _prepare(src, out, receipt)
    prepared_err = capsys.readouterr().err
    assert WINDOW_LINE + "M0,BC,M3,E-log,N-log,Q_raw" in prepared_err.splitlines()
    assert pd.read_parquet(out / "population.parquet")["event_id"].tolist() == ["E1", "E2", "E3", "E4", "Y22A", "Y22B"]
    assert summary["coverage"]["2022"]["admitted"] == 2 and summary["coverage"]["2022"]["common"] == 2
    body = receipts.load_receipt(out / "receipts" / "population.json")
    assert body["coverage"]["2022"]["admitted"] == 2 and body["coverage"]["2022"]["common"] == 2

    # inner (M0) and outer (M0), with a spy on each stage's build_pool: the floor and the pool's rows and labels are recorded
    calls = []
    monkeypatch.setattr(inner, "build_pool", _recorder(inner.build_pool, calls))
    monkeypatch.setattr(outer, "build_pool", _recorder(outer.build_pool, calls))
    _inner(src, out, frames, pins, receipt, model="M0")
    inner_err = capsys.readouterr().err
    m0_calls = list(calls)
    calls.clear()
    for arm in ("BC", "M3", "E-log", "N-log", "Q_raw"):  # every arm's inner stage is committed before the outer stage; BC after M0's (its reference)
        _inner(src, out, frames, pins, receipt, model=arm)
    calls.clear()
    capsys.readouterr()
    outer_summary = _outer(src, out, frames, pins, receipt, model="M0")
    outer_err = capsys.readouterr().err
    outer_calls = list(calls)

    assert WINDOW_LINE + "M0" in inner_err.splitlines() and WINDOW_LINE + "M0" in outer_err.splitlines()
    assert len(m0_calls) == 3 and len(outer_calls) == 1
    assert all(c["floor"] == pd.Timestamp("2022-01-01") for c in m0_calls + outer_calls)  # the residual pool floor is data_start, never the default 2023
    assert [(c["rows"], c["printed"]) for c in m0_calls] == [([], []), (["Y22A"], ["Y22A"]), (["Y22A", "Y22B"], ["Y22A", "Y22B"])]
    assert [(c["rows"], c["printed"]) for c in outer_calls] == [(["E1", "E2", "Y22A", "Y22B"], ["E1", "E2", "Y22A", "Y22B"])]
    assert _pool_lines(inner_err) == [POOL_LINE + "0 floor=2022-01-01", POOL_LINE + "1 floor=2022-01-01", POOL_LINE + "2 floor=2022-01-01"]
    assert _pool_lines(outer_err) == [POOL_LINE + "4 floor=2022-01-01"]
    assert outer_summary == {"stage": "outer", "model": "M0", "months": 1, "output_months": 1}

    # the inner stage: the H1 burn-in month writes nothing, the H2 and 2024-02 months are output; no 2025 month
    mdir = out / "models" / "M0"
    inner_body = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")
    months = inner_body["months"]
    assert set(months) == {"2022-03", "2022-09", "2024-02"} and not any(period.startswith("2025-") for period in months)
    assert [months[p]["output"] for p in ("2022-03", "2022-09", "2024-02")] == [False, True, True]
    assert [months[p]["pool_rows"] for p in ("2022-03", "2022-09", "2024-02")] == [0, 1, 2]
    assert months["2022-09"]["pool_ids"] == content_hash(["Y22A"]) and months["2024-02"]["pool_ids"] == content_hash(["Y22A", "Y22B"])
    for period in ("2022-09", "2024-02"):
        assert (mdir / "scored" / f"{period}.parquet").is_file() and (mdir / "labels" / f"{period}.parquet").is_file()
    assert not (mdir / "scored" / "2022-03.parquet").exists()
    assert receipts.load_receipt(mdir / "receipts" / "inputs_inner.json")["windows"] == SHIFTED
    labels = ("P", "A", "B", "D", "E")
    assert {label: set(inner_body["results"][label]) for label in labels} == {label: {"2022H2", "2023", "2024"} for label in labels}
    assert receipts.load_receipt(mdir / "receipts" / "tuning_A.json")["window"] == "2022H2-2024"

    # the outer stage: exactly the 2025 month, under the 2025 outer period
    outer_body = receipts.load_receipt(mdir / "receipts" / "outer_summary.json")
    assert set(outer_body["months"]) == {"2025-02"} and outer_body["outer_period"] == "2025"
    assert outer_body["months"]["2025-02"]["pool_rows"] == 4 and outer_body["months"]["2025-02"]["pool_ids"] == content_hash(["E1", "E2", "Y22A", "Y22B"])
    assert (mdir / "scored" / "2025-02.parquet").is_file()
    assert receipts.load_receipt(mdir / "receipts" / "inputs_outer.json")["windows"] == SHIFTED
    assert {label: set(outer_body["results"][label]) for label in labels} == {label: {"2025"} for label in labels}


# ---- G: a windows block that moved after prepare refuses population_changed at inner --------

def test_windows_changed_after_prepare_refuse_population_changed(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    receipt = {**receipt, "periods": NAMES, "windows": SHIFTED}
    _prepare(src, out, receipt)
    changed = {**receipt, "windows": {**SHIFTED, "data_start": "2021-01-01"}}  # differs only in data_start, still valid
    exc = _refused("population_changed", lambda: _inner(src, out, frames, pins, changed))
    assert exc.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert "the M0 inputs differ from the prepared population's" in str(exc)
    assert not (out / "models" / "M0").exists()
