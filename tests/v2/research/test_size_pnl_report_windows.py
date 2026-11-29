"""EXP-188 W4: the widened report path. Full years from the windows, period coverage, the widened-run caveats, the logging,
the synthetic arm's bounds and the T9 pool label. Every expected value is a hand-written literal; the receipts are tmp_path fixtures
built by test_size_pnl_assemble.build (its default windows) or test_size_pnl_assemble_inner.build_inner (the registered windows)."""
import pytest

from engine.v2.ops.errors import OpsError
from experiments import experiment_windows
from experiments import size_pnl_assemble as assemble_mod
from experiments import size_pnl_receipts as tuning
from experiments import size_pnl_report as report
from experiments import size_pnl_synthetic as synthetic
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research.test_size_pnl_assemble import (  # noqa: F401 (the autouse check_plan no-op applies here)
    DEFAULT_WINDOWS, EVENT_DATES, IDENTITY, TICKERS, _cells, _no_plan_admission, _rewrite, _section_lines, build, plan_frame)
from tests.v2.research.test_size_pnl_assemble_inner import INNER_2024, OUTER_2025, build_inner, inner_events  # noqa: F401

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
SHIFTED_SPEC = {"windows": {"data_start": "2019-01-01", "emit_from": "2019-07-01", "inner_end": "2021-01-01", "outer_year": 2021,
                            "periods": [{"name": "2019H2", "start": "2019-07-01", "end": "2020-01-01"},
                                        {"name": "2020", "start": "2020-01-01", "end": "2021-01-01"},
                                        {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}]}}
SHIFTED = experiment_windows.parse_windows(SHIFTED_SPEC)
# 2019H2 (E01), 2020 (E02 in 2020Q1, E03 in 2020Q2), 2021 (E04); the plan's tickers are AAA, BBB, CCC, AAA.
SHIFTED_DATES = {"E01": "2019-08-15", "E02": "2020-02-15", "E03": "2020-05-15", "E04": "2021-02-15"}
MEDIANS = {"m-habs", "m-elog", "m-nlog"}  # the median-type models (H-abs, E-log, N-log)
JSON_SHIFTED = ('{"data_start": "2019-01-01", "emit_from": "2019-07-01", "inner_end": "2021-01-01", "outer_year": 2021, '
                '"periods": [{"end": "2020-01-01", "name": "2019H2", "start": "2019-07-01"}, '
                '{"end": "2021-01-01", "name": "2020", "start": "2020-01-01"}, {"end": "2022-01-01", "name": "2021", "start": "2021-01-01"}]}')
WIDENED_LINES = [
    "- post-hoc: the 2023-2025 results had been seen before this widening was chosen.",
    f"- store change: the research store was fully re-captured for the widened run; windows {JSON_SHIFTED}; snapshot snap-1; "
    "plan_id plan-1; panel_id panel-1.",
    "- M0 look-ahead: the champion's features and hyperparameters were chosen with later data.",
    "- M0 look-ahead: a month's model may train on a label printed after an early-month event's entry close; pre-2023 M0 counts only if "
    "the tier-4 check (design section 3, W0b) shows it was trained on data before each event.",
    "- fill-date caveat: model A's fills postdate every scored period.",
    "- M1-M3 are chosen on all inner years, so inner results are in-sample for selection.",
    "- G_PROD was fitted through 2024 and the straddle book is 2021 only, so H2 and H3 rest on 2021.",
]


def _spec(data_start, emit_from, outer_year, periods):
    return {"windows": {"data_start": data_start, "emit_from": emit_from, "inner_end": f"{outer_year}-01-01", "outer_year": outer_year,
                        "periods": periods}}


def _yearly(first, last):
    return [{"name": str(y), "start": f"{y}-01-01", "end": f"{y + 1}-01-01"} for y in range(first, last + 1)]


def _named(exc):
    """The period names a report_period_missing message lists, in order."""
    return str(exc).split("period(s) ", 1)[1].split(";", 1)[0].split(", ")


def _without(rows, events, book=None):
    return [row for row in rows if not (row["event_id"] in events and (book is None or row["book"] == book))]


def _undetermined_short_vol(events):
    """The short-vol rows of ``events`` are undetermined under every model with a non-exempt reason, so the events leave short-vol E."""
    def make(rows):
        return [{**row, "status": "undetermined", "reason": "thin_pool", "pnl_dollars": float("nan")}
                if row["book"] == "short_vol" and row["event_id"] in events else row for row in rows]
    return make


# ---- 1. full_years ----


def test_full_years_of_the_registered_windows_are_2024_and_2025():
    assert experiment_windows.REGISTERED.full_years == (2024, 2025)


def test_full_years_of_a_wide_window_that_starts_mid_year_skip_the_partial_first_year():
    h2 = [{"name": "2016H2", "start": "2016-07-01", "end": "2017-01-01"}]
    win = experiment_windows.parse_windows(_spec("2016-01-01", "2016-07-01", 2025, h2 + _yearly(2017, 2025)))
    assert win.full_years == (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)


def test_full_years_include_the_emit_year_when_emit_from_is_january_first():
    win = experiment_windows.parse_windows(_spec("2015-01-01", "2016-01-01", 2025, _yearly(2016, 2025)))
    assert win.full_years == (2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)


# ---- 2. end-to-end on shifted windows ----


def test_shifted_windows_report_under_their_own_years_and_widened_caveats(tmp_path):
    out = build(tmp_path, dates=SHIFTED_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]})
    assemble_mod.assemble(out, plan_frame(), admitted=None, windows=SHIFTED)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    # Pair H's median-minus-mean P&L is +1 in every event, so every quarter and both full years (2020, 2021) hold +1: clear.
    assert "| H1 | +1 | clear |" in text
    assert "The 2021 gate rows alone cannot supply the 2020 full-year sign, so an H2 verdict that requires 2020 reads not_testable." in text
    assert "### Widened run (post-hoc)" in text
    for line in WIDENED_LINES:
        assert line in text
    assert "per-model pool from 2019" in text


# ---- 3. a missing period refuses and names exactly that period ----

MISSING = {"2019H2": ("E01",), "2020": ("E02", "E03"), "2021": ("E04",)}


@pytest.mark.parametrize("period", list(MISSING), ids=list(MISSING))
def test_a_period_without_a_short_vol_event_refuses_and_names_only_that_period(tmp_path, period):
    out = build(tmp_path, dates=SHIFTED_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]},
                rows_fn=lambda rows: _without(rows, MISSING[period]))
    with pytest.raises(Refusal) as caught:
        assemble_mod.assemble(out, plan_frame(), admitted=None, windows=SHIFTED)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_period_missing"
    assert _named(caught.value) == [period]
    assert not (out / "REPORT.md").exists()
    assert not list(out.glob("*.tmp"))


def test_two_missing_periods_are_both_named(tmp_path):
    out = build(tmp_path, dates=SHIFTED_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]},
                rows_fn=lambda rows: _without(rows, ("E01", "E04")))
    with pytest.raises(Refusal) as caught:
        assemble_mod.assemble(out, plan_frame(), admitted=None, windows=SHIFTED)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_period_missing"
    assert _named(caught.value) == ["2019H2", "2021"]
    assert not (out / "REPORT.md").exists()


# ---- 4. a period covered only by population-excluded or straddle rows refuses ----


def test_a_period_whose_only_short_vol_events_are_excluded_by_the_population_refuses(tmp_path):
    # 2020's short-vol rows (E02, E03) are undetermined with a non-exempt reason under every model, so both leave short-vol E.
    out = build(tmp_path, dates=SHIFTED_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]},
                rows_fn=_undetermined_short_vol(("E02", "E03")))
    with pytest.raises(Refusal) as caught:
        assemble_mod.assemble(out, plan_frame(), admitted=None, windows=SHIFTED)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_period_missing"
    assert _named(caught.value) == ["2020"]
    assert not (out / "REPORT.md").exists()


def test_a_period_covered_only_by_straddle_rows_refuses(tmp_path):
    # 2020 keeps its straddle (G_PROD) rows but has no short-vol row: the straddle book does not cover a period.
    out = build(tmp_path, dates=SHIFTED_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]},
                rows_fn=lambda rows: _without(rows, ("E02", "E03"), book="short_vol"))
    with pytest.raises(Refusal) as caught:
        assemble_mod.assemble(out, plan_frame(), admitted=None, windows=SHIFTED)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_period_missing"
    assert _named(caught.value) == ["2020"]
    assert not (out / "REPORT.md").exists()


# ---- 5. a contrast that flips on a shifted full year ----


def _median_pays_less_in_2020(rows):
    """The median-type models pay one dollar LESS than their mean partners on the 2020 short-vol events (E02, E03): d = -1 there, +1 elsewhere."""
    return [{**row, "pnl_dollars": row["pnl_dollars"] - 2.0}
            if row["book"] == "short_vol" and row["model_id"] in MEDIANS and row["event_id"] in ("E02", "E03") else row for row in rows]


def test_a_negative_shifted_full_year_keeps_h1_out_of_clear(tmp_path):
    # Pair H's quarters read +, -, -, + (2019Q3, 2020Q1, 2020Q2, 2021Q1): the positive share is 2/4 = 0.5, below the 0.75 clear share
    # and the -1 share is also 0.5. The directional share (0.6) is not met by any pair, so H1 is no_difference, not clear.
    out = build(tmp_path, dates=SHIFTED_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]}, rows_fn=_median_pays_less_in_2020)
    assemble_mod.assemble(out, plan_frame(), admitted=None, windows=SHIFTED)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "| H1 | +1 | no_difference |" in text
    assert "| H1 | +1 | clear |" not in text


# The straddle note's full-year sentence exists only when a full year precedes the outer year.
PRE_SPEC = _spec("2020-01-01", "2020-07-01", 2021, [{"name": "2020H2", "start": "2020-07-01", "end": "2021-01-01"},
                                                     {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}])
PRE_DATES = {"E01": "2020-08-15", "E02": "2020-11-15", "E03": "2021-02-15", "E04": "2021-05-15"}


def test_a_window_with_no_full_year_before_the_outer_year_omits_the_full_year_sentence(tmp_path):
    # emit_from is mid-year, so 2020 is partial and 2021 is the only full year: the straddle note has no full-year sentence.
    out = build(tmp_path, dates=PRE_DATES, inputs_extra={"windows": PRE_SPEC["windows"]})
    assemble_mod.assemble(out, plan_frame(), admitted=None, windows=experiment_windows.parse_windows(PRE_SPEC))
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "H2 is evaluated on G_PROD over E_str." in text
    assert "full-year sign" not in text


# Seven quarters: 2019Q3 and 2019Q4 (2019H2), 2020Q1 (the one 2020 event), 2021Q1-Q4.
DENSE_DATES = {"E21": "2019-08-15", "E22": "2019-11-15", "E23": "2020-02-15", "E24": "2021-02-15",
               "E25": "2021-05-15", "E26": "2021-08-15", "E27": "2021-11-15"}
DENSE_TICKERS = {"E21": "AAA", "E22": "BBB", "E23": "CCC", "E24": "AAA", "E25": "BBB", "E26": "CCC", "E27": "AAA"}


@pytest.fixture
def dense_events(monkeypatch):
    for event, day in DENSE_DATES.items():
        monkeypatch.setitem(EVENT_DATES, event, day)
    for event, ticker in DENSE_TICKERS.items():
        monkeypatch.setitem(TICKERS, event, ticker)


def _median_pays_d(rows):
    """Each median-type model pays d = +10 more than its mean partner on every short-vol event, and d = -1 on E23 (the 2020 event)."""
    return [{**row, "pnl_dollars": row["pnl_dollars"] - 1.0 + (-1.0 if row["event_id"] == "E23" else 10.0)}
            if row["book"] == "short_vol" and row["model_id"] in MEDIANS else row for row in rows]


def test_a_negative_full_year_alone_keeps_h1_out_of_clear(tmp_path, dense_events):
    # Isolates the full-year rule (shifted windows, full years 2020 and 2021). For pairs H, E and N alike, as_is:
    #   quarters: 2019Q3 +10, 2019Q4 +10, 2020Q1 -1, 2021Q1-Q4 +10 each: 6 of 7 positive, share 0.857 >= 0.75.
    #   quarter interval: one event per group, so a resample's mean is (10 * (7 - k) - k) / 7 for k draws of 2020Q1; that is <= 0 only
    #   when k = 7 (probability 7**-7, about 1e-6), so the 5% lower bound is above 0.
    #   ticker interval: AAA sums 30, BBB 20, CCC 9 (-1 + 10); every group sum is positive, so every resample mean is positive.
    #   year signs: 2019 +20, 2020 -1, 2021 +40. 2020 is negative, so years_ok fails for the predicted +1: H1 is no_difference.
    out = build(tmp_path, dates=DENSE_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]}, rows_fn=_median_pays_d)
    assemble_mod.assemble(out, plan_frame(), admitted=None, windows=SHIFTED)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "| H1 | +1 | no_difference |" in text
    assert "| H1 | +1 | clear |" not in text
    t7 = _section_lines(text, "### T7 Contrasts")
    for pair in ("H", "E", "N"):
        cells = next(_cells(line) for line in t7 if line.startswith(f"| H1 | {pair} | as_is |"))
        assert float(cells[7]) >= 0.75  # share_positive
        assert float(cells[9][1:-1].split(", ")[0]) > 0  # quarter_90% lower bound
        assert float(cells[10][1:-1].split(", ")[0]) > 0  # ticker_90% lower bound
        assert "2020:-" in cells[8] and "2021:+" in cells[8]  # year_signs


# ---- 6. windows binding and malformed receipt blocks ----


def test_a_spec_whose_windows_differ_from_the_receipt_refuses_report_windows_mismatch(tmp_path):
    out = build(tmp_path, dates=SHIFTED_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]})
    with pytest.raises(Refusal) as caught:
        assemble_mod.assemble(out, plan_frame(), admitted=None, windows=experiment_windows.REGISTERED)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_windows_mismatch"
    assert not (out / "REPORT.md").exists()


def test_a_malformed_receipt_windows_block_refuses_as_windows_invalid(tmp_path):
    out = build(tmp_path, inputs_extra={"windows": None})
    rdir = out / "receipts"
    _rewrite(rdir / "inputs_outer.json", lambda body: {**body, "windows": {"data_start": "2023-01-01"}})
    new_hash = tuning.load_receipt(rdir / "inputs_outer.json")["content_hash"]  # re-chain outer.json, so only the windows block can refuse
    _rewrite(rdir / "outer.json", lambda body: {**body, "inputs": new_hash})
    with pytest.raises(OpsError) as caught:
        assemble_mod.assemble(out, plan_frame(), admitted=None)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"
    assert not (out / "REPORT.md").exists()


def test_a_windows_mismatch_refuses_before_an_identity_mismatch(tmp_path):
    out = build(tmp_path, dates=SHIFTED_DATES, inputs_extra={"windows": SHIFTED_SPEC["windows"]})
    with pytest.raises(Refusal) as caught:
        assemble_mod.assemble(out, plan_frame(), admitted=None, windows=experiment_windows.REGISTERED,
                              expected={**IDENTITY, "plan_id": "other"})
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_windows_mismatch"
    assert not (out / "REPORT.md").exists()


# ---- 7. the inner inputs bind other windows ----


def _inner_on_other_windows(out):
    """Re-chains inputs_inner.json to the default windows block (a valid, different binding), so only the windows comparison can refuse."""
    rdir = out / "receipts"
    _rewrite(rdir / "inputs_inner.json", lambda body: {**body, "windows": DEFAULT_WINDOWS})
    chain = tuning.load_receipt(rdir / "inputs_inner.json")["content_hash"]
    _rewrite(rdir / "inner.json", lambda body: {**body, "inputs": chain})
    _rewrite(rdir / "inner_decisions.json", lambda body: {**body, "inputs": chain})


def test_inner_inputs_bound_to_other_windows_refuse_report_inputs_mismatch(tmp_path, inner_events):
    out = build_inner(tmp_path, INNER_2024, outer_dates=OUTER_2025, mutate=_inner_on_other_windows)
    with pytest.raises(Refusal) as caught:
        assemble_mod.assemble(out, plan_frame(TICKERS), admitted=None)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_inputs_mismatch"
    assert not (out / "REPORT.md").exists()


# ---- 8. logging ----


def test_the_report_logs_its_periods_not_testable_cells_and_section_titles(tmp_path, capsys):
    out = build(tmp_path, pairs={"H": "not_testable", "E": "testable", "N": "testable"})
    assemble_mod.assemble(out, plan_frame(), admitted=None)
    err = capsys.readouterr().err
    assert "periods=2024,2025 missing=none" in err
    assert "not_testable section=T3 Forecast calibration reason=labels_not_in_decisions" in err
    assert "not_testable cells pair_member_excluded=3" in err  # pair H is not testable in H1, H2 and H3: three cells
    assert "section titles " in err and "T1 Roster" in err and "T10 Verdicts" in err


# ---- 9. the registered report keeps its literals and has no widened section ----


def test_the_registered_report_has_no_widened_section_and_keeps_its_literals(tmp_path, inner_events):
    out = build_inner(tmp_path, INNER_2024, outer_dates=OUTER_2025)
    assemble_mod.assemble(out, plan_frame(TICKERS), admitted=None)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "### Widened run" not in text
    assert "### Inner window (2023H2-2024), not the headline:" in text
    assert "(2024, 2025; 2023 partial)" in text
    assert ("The 2025 gate rows alone cannot supply the 2024 full-year sign, so an H2 verdict that requires 2024 reads not_testable."
            in text)
    assert _section_lines(text, "### Inner window (2023H2-2024)")  # the inner window's sections follow the headline


# ---- 10. synthetic bounds and the T9 pool label ----

ARM = {"seed_tag": "sy2-test", "inner_years": [2023, 2024], "families": ["oracle", "median_noise", "shrinkage"],
       "spread_ladder": [0.6], "shrinkage_L": [1.0], "level_gap_min_s": 0.4}


def test_the_synthetic_arm_accepts_the_registered_inner_years():
    assert synthetic.arm_from_spec({"synthetic_arm": ARM}) == ARM


@pytest.mark.parametrize("years", [[2022, 2024], [2023, 2025]], ids=["first_year_early", "last_year_late"])
def test_the_synthetic_arm_refuses_years_outside_the_registered_inner_window(years):
    with pytest.raises(OpsError) as caught:
        synthetic.arm_from_spec({"synthetic_arm": {**ARM, "inner_years": years}})
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "synthetic_arm_invalid"


def test_t9_pool_label_follows_the_data_start():
    rows = [{"model_id": "m1", "pool": "common_2016", "pnl_per_event": 2.0},
            {"model_id": "m1", "pool": "native_full_history", "pnl_per_event": 3.5}]
    out = report.t9_pool_sensitivity(rows, data_start="2016-01-01")
    assert "| model_id | common_2016 | native_full_history | native_minus_common |" in out
    assert "| m1 | 2 | 3.5 | 1.5 |" in out
    with pytest.raises(ValueError, match="unknown pool"):
        report.t9_pool_sensitivity([{**rows[0], "pool": "common_2023"}], data_start="2016-01-01")
