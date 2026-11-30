"""EXP-190 Stage B slice K4a (experiments.size_quantile_stage_b_decide), driven through run_module.run with the REAL
enter_twin_p and decide_twin_p, on synthetic chains, donors and M0 rows written here (tmp_path only, never data/). The
frame the real decide_twin_p returns is captured by a wrapper on run_module.decide_twin_p. Expected values are literals
or the hand oracle below, never computed by the code under test."""
import math
import types

import pandas as pd
import pytest

from engine.pnl_sim import MIN_POOL
from engine.v2.ops.errors import fail
from experiments import size_pnl_readers as readers
from experiments import size_quantile_stage_b_decide as decide_mod
from experiments import size_quantile_stage_b_fills as fills
from experiments import size_quantile_stage_b_run as run_module
from tests.v2.research import test_size_quantile_stage_b_entry as sbe
from tests.v2.research import test_size_quantile_stage_b_fills as sbf
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research.test_size_quantile_stage_b_run import _reason, _refusal

JAN, FEB = ("2024-01-08", "2024-01-11"), ("2024-02-05", "2024-02-08")
EXIT_DAYS = {JAN[1], FEB[1]}
SEVEN = [84.0, 92.0, 96.0, 100.0, 104.0, 108.0, 116.0]
HALF = {"AAA": 0.005, "BBB": 0.02, "CCC": 0.0005}
# Hand oracle: TWIN-P debit at model A is 3.52 + 0.21 * half * 8; every draw lands at 94 or 106, where the TWIN-P is
# worth 8.0, so the score is 8 / debit - 1.
DEBIT = {"AAA": 3.5284, "BBB": 3.5536, "CCC": 3.52084}
S_A, S_B, S_C = (8 / DEBIT[t] - 1 for t in ("AAA", "BBB", "CCC"))
DONOR_DAY = "2023-12-15"
DEFAULT_DONORS = [(DONOR_DAY, 6.0)] * 300
# T_NOM0 has no M0 row; T_W05 has M0 pred 0.5, which the entry declines as too narrow (width_declined).
TARGETS = [("T_AAA", "AAA", *FEB), ("T_BBB", "BBB", *FEB), ("T_CCC", "CCC", *FEB), ("T_NOM0", "AAA", *FEB),
           ("T_W05", "AAA", *FEB)]


def _history(drop=()):
    """January history: 79 BBB and 21 AAA universe events, then 30 CCC events (mcap 1e9, outside the universe)."""
    names = [(f"B{i:02d}", "BBB") for i in range(79)] + [(f"A{i:02d}", "AAA") for i in range(21)]
    names += [(f"C{i:02d}", "CCC") for i in range(30)]
    return [(e, t, *JAN) for e, t in names if e not in drop]


def _frames(events):
    """Listed SEVEN chains of each event's ticker on its entry and exit dates; exit-date chains carry dte 0."""
    frames = {}
    for _, ticker, entry, exit_ in events:
        quotes = {(r, k): (qt._mid(k) - HALF[ticker], qt._mid(k) + HALF[ticker]) for k in SEVEN for r in ("P", "C")}
        for day in (entry, exit_):
            frame = qt._listing(ticker, day, expiry=qt.EXPIRY, strikes=SEVEN, quotes=quotes)
            frames[(ticker, pd.Timestamp(day))] = frame.assign(dte=0) if day in EXIT_DAYS else frame
    return frames


def _donor_frames(spec, event_day="2023-03-01", crush=-12.0):
    """Donor events outside the plan, as (event frame, label rows) with predictions 6.0 / -12.0; ``spec`` is
    (available, abs_move) per donor and ``crush`` the realised crush of every donor. Each label's available date must be
    strictly after ``event_day`` (read_labels)."""
    ids = [f"D{i:03d}" for i in range(len(spec))]
    events = pd.DataFrame({"event_id": ids, "event_date": pd.Timestamp(event_day)})
    labels = pd.DataFrame({"event_id": ids, "abs_move": [m for _, m in spec], "crush_pct_iv30": crush,
                           readers.AVAILABLE: [d for d, _ in spec]})
    return events, labels


def _world(tmp_path, monkeypatch, events, *, donors=DEFAULT_DONORS, donor_day="2023-03-01", bad_lead=(), facts=None,
           facts_error=None, frames=None, crush=-12.0):
    """The real driver over the fills fixtures. M0 pred is 6.0 for every plan event except T_NOM0 (no row) and T_W05
    (0.5). Facts: pre_iv30 30.0 and mcap 5e10, the CCC history and T_CCC mcap 1e9, then ``facts`` (event -> column
    overrides). Labels are donor labels only, with realised crush ``crush``. ``bad_lead`` events have a horizon-2
    forecast instead of lead 1."""
    ids = [e for e, *_ in events]
    plan = qt._plan(*events)
    pred = {e: (0.5 if e == "T_W05" else 6.0) for e in ids if e != "T_NOM0"}
    w = sbe._world_for(tmp_path, monkeypatch, _frames(events) if frames is None else frames, plan, pred)
    w.frames = []
    real = decide_mod.decide_twin_p

    def capture(fill):
        frame = real(fill)
        w.frames.append(frame)
        return frame

    monkeypatch.setattr(run_module, "decide_twin_p", capture)
    donor_events, w.labels = _donor_frames(donors, donor_day, crush)
    plan_rows = pd.DataFrame({"event_id": list(pred), "pred_abs_move": list(pred.values()),
                              "pred_iv_crush_30": -12.0, "horizon_sessions": 1})
    donor_rows = pd.DataFrame({"event_id": donor_events["event_id"], "pred_abs_move": 6.0, "pred_iv_crush_30": -12.0,
                               "horizon_sessions": 1})
    w.prod, w.label_reads = pd.concat([donor_rows, plan_rows], ignore_index=True), []
    overrides = {e: {"mcap_usd": 1e9} for e in ids if e.startswith("C") or e == "T_CCC"}
    for e, row in (facts or {}).items():
        overrides.setdefault(e, {}).update(row)

    def fetch(columns, asked):
        if columns == readers.LABEL_FETCH:
            w.label_reads.append(list(asked))
        table = w.labels if columns == readers.LABEL_FETCH else w.prod
        return table[table["event_id"].isin(list(asked))].copy()

    def facts_of(asked):
        if facts_error is not None:
            raise facts_error
        return pd.DataFrame.from_dict({e: {"pre_iv30": 30.0, "mcap_usd": 5e10, **overrides.get(e, {})} for e in asked},
                                      orient="index")

    targets = [{"event_id": e, "event_date": (pd.Timestamp(en) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "forecasts": [{"horizon_sessions": 2 if e in bad_lead else 1, "source_session_ceiling": en}]}
               for e, _, en, _ in events]
    admitted = readers.Admitted({"events": pd.concat([donor_events, plan[["event_id", "event_date"]]], ignore_index=True),
                                 "excluded": {}})
    base = fills.load_sources

    def load_sources(config):
        src = base(config)
        src.admitted, src.fetch, src.facts, src.target_events = admitted, fetch, facts_of, targets
        src.production_hash = src.production_table_hash = "m0-hash"
        return src

    monkeypatch.setattr(fills, "load_sources", load_sources)
    return w


def _only(w):
    """The one frame the real decide_twin_p returned, indexed by event id."""
    (frame,) = w.frames
    return frame.set_index("event_id")


def _pick(rows, eid):
    row = rows.loc[eid]
    return row["status"], row["reason"], row["take"]


# ---------------------------------------------------------------------------
# a. walking skeleton: every event of the entry, one frame, both files absent
# ---------------------------------------------------------------------------


def test_the_walking_skeleton_decides_every_event_in_one_frame_and_publishes_only_the_fill_inputs(tmp_path, monkeypatch):
    events = _history() + TARGETS
    w = _world(tmp_path, monkeypatch, events)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    assert len(w.frames) == 1
    assert list(w.frames[0].columns) == decide_mod.DECISION_COLS
    assert list(w.frames[0]["event_id"]) == sorted(e for e, *_ in events)
    rows = _only(w)
    aaa = rows.loc["T_AAA"]
    assert _pick(rows, "T_AAA") == ("taken", None, True)
    assert aaa["structure"] == "TWIN-P" and aaa["month"] == "2024-02"
    assert aaa["score"] == pytest.approx(S_A, abs=1e-9) and aaa["cutoff"] == pytest.approx(S_A, abs=1e-9)
    assert aaa["debit"] == pytest.approx(DEBIT["AAA"], abs=1e-9)
    assert _pick(rows, "T_BBB") == ("non_trade", "below_cutoff", False)
    assert rows.loc["T_BBB", "score"] == pytest.approx(S_B, abs=1e-9)
    assert rows.loc["T_BBB", "debit"] == pytest.approx(DEBIT["BBB"], abs=1e-9)
    assert _pick(rows, "T_CCC") == ("non_trade", "universe_filter", False)
    assert rows.loc["T_CCC", "score"] == pytest.approx(S_C, abs=1e-9)
    jan = rows.loc["A00"]
    assert (jan["status"], jan["reason"], jan["take"]) == ("undetermined", "thin_history", None)
    assert jan["cutoff"] is None and jan["score"] == pytest.approx(S_A, abs=1e-9)
    nom = rows.loc["T_NOM0"]
    assert (nom["status"], nom["reason"]) == ("undetermined", "forecast_missing")
    assert nom["score"] is None and nom["cutoff"] is None and nom["take"] is None and nom["debit"] is None
    w05 = rows.loc["T_W05"]
    assert (w05["status"], w05["reason"], w05["take"]) == ("non_trade", "width_declined", False)
    assert w05["score"] is None


# ---------------------------------------------------------------------------
# b. the cutoff needs 100 universe scores
# ---------------------------------------------------------------------------


def test_a_99_event_universe_history_is_thin_for_the_target(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, _history(drop={"B00"}) + TARGETS)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert _pick(_only(w), "T_AAA") == ("undetermined", "thin_history", None)


# ---------------------------------------------------------------------------
# c. P0 facts missing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("column, reason, score", [
    pytest.param("pre_iv30", "missing_pre_iv30", None, id="pre_iv30_missing"),
    pytest.param("mcap_usd", "missing_mcap", S_A, id="mcap_missing"),
])
def test_a_missing_p0_fact_is_undetermined_and_only_a_missing_pre_iv30_empties_the_score(
        tmp_path, monkeypatch, column, reason, score):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, facts={"T_AAA": {column: float("nan")}})
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    row = _only(w).loc["T_AAA"]
    assert (row["status"], row["reason"], row["take"]) == ("undetermined", reason, None)
    if score is None:
        assert row["score"] is None
    else:
        assert row["score"] == pytest.approx(score, abs=1e-9)


# ---------------------------------------------------------------------------
# d. donor eligibility: available on or before the decision date, never after
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("last_day, status, reason, score", [
    pytest.param("2024-02-05", "undetermined", "thin_history", S_A, id="available_on_the_decision_date"),
    pytest.param("2024-02-06", "undetermined", "thin_pool", None, id="available_the_day_after"),
])
def test_the_250th_donor_counts_only_when_available_on_the_decision_date(tmp_path, monkeypatch, last_day, status,
                                                                         reason, score):
    donors = [(DONOR_DAY, 6.0)] * 249 + [(last_day, 6.0)]
    w = _world(tmp_path, monkeypatch, TARGETS[:1], donors=donors)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    row = _only(w).loc["T_AAA"]
    assert (row["status"], row["reason"]) == (status, reason)
    if score is None:
        assert row["score"] is None
    else:
        assert row["score"] == pytest.approx(score, abs=1e-9)


def test_donors_available_after_the_decision_date_leave_the_score_at_s_a(tmp_path, monkeypatch):
    donors = DEFAULT_DONORS + [("2024-03-01", 60.0)] * 2
    w = _world(tmp_path, monkeypatch, TARGETS[:1], donors=donors)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert _only(w).loc["T_AAA", "score"] == pytest.approx(S_A, abs=1e-9)


# ---------------------------------------------------------------------------
# e. refusals before any write; f. a late failure; g. the entry coverage gate
# ---------------------------------------------------------------------------


def test_a_target_without_one_lead_1_forecast_refuses_before_any_label_read(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, bad_lead={"T_AAA"})
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "decision_date_invalid"
    assert w.label_reads == [] and w.frames == [] and w.closed == [True]


def test_a_bad_lead_1_forecast_on_a_non_entered_event_is_not_refused(tmp_path, monkeypatch):
    # T_W05 is declined by the entry (width_declined), so it is not a lead-1 decision date; the run goes on.
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, bad_lead={"T_W05"})
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert w.label_reads != [] and len(w.frames) == 1
    rows = _only(w)
    assert _pick(rows, "T_W05") == ("non_trade", "width_declined", False)
    assert _pick(rows, "T_AAA") == ("taken", None, True)
    assert _pick(rows, "T_BBB") == ("non_trade", "below_cutoff", False)


def test_a_late_failure_propagates_with_no_frame_and_publishes_only_the_fill_inputs(tmp_path, monkeypatch):
    boom = fail("EXPERIMENT_IDENTITY_CONFLICT", "x", details={"reason": "facts_boom"})
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, facts_error=boom)
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "facts_boom"
    assert w.frames == [] and w.closed == [True]
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]


def test_decide_refuses_a_fill_whose_entry_coverage_is_not_printed():
    err = _refusal(lambda: decide_mod.decide_twin_p(types.SimpleNamespace(entry_state=None)))
    assert _reason(err) == "entry_coverage_unprinted"


# ---------------------------------------------------------------------------
# h. dte fallback: no exit-date chain, so dte_exit is -1 and the decision uses (expiry - plan exit_date).days
# ---------------------------------------------------------------------------


def test_a_missing_exit_chain_falls_back_to_expiry_minus_exit_date_and_keeps_s_a(tmp_path, monkeypatch):
    quotes = {(r, k): (qt._mid(k) - HALF["AAA"], qt._mid(k) + HALF["AAA"]) for k in SEVEN for r in ("P", "C")}
    # Entry-date chain only, expiry equal to the exit date: (expiry - exit_date).days == 0.
    frames = {("AAA", pd.Timestamp(FEB[0])): qt._listing("AAA", FEB[0], expiry=FEB[1], strikes=SEVEN, quotes=quotes)}
    w = _world(tmp_path, monkeypatch, TARGETS[:1], frames=frames)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    row = _only(w).loc["T_AAA"]
    assert (row["status"], row["reason"]) == ("undetermined", "thin_history")
    assert row["score"] == pytest.approx(S_A, abs=1e-9)


# ---------------------------------------------------------------------------
# i. a second structure in the history: its universe scores (S_C) must not move the TWIN-P bar from S_A
# ---------------------------------------------------------------------------


def test_another_structures_universe_scores_do_not_move_the_twin_p_cutoff(tmp_path, monkeypatch):
    # 60 second-structure events (ids X00-X59, ticker CCC so each scores S_C). They carry no "C" prefix, so _world
    # gives them the default mcap 5e10 (a universe member), unlike the C-prefixed history events at mcap 1e9. Pooled
    # into the 100-event history, 60 S_C scores move the 0.8 quantile from S_A to S_C; 21 would not.
    second = [(f"X{i:02d}", "CCC", *JAN) for i in range(60)]
    events = _history() + second + TARGETS
    w = _world(tmp_path, monkeypatch, events)
    decide = run_module.decide_twin_p

    def relabel(fill):
        rows, entry_events = fill.entry_state
        other = rows["event_id"].astype(str).str.startswith("X")
        fill.entry_state = (rows.assign(structure=rows["structure"].mask(other, "OTHER")), entry_events)
        return decide(fill)

    monkeypatch.setattr(run_module, "decide_twin_p", relabel)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    rows = _only(w)
    assert _pick(rows, "T_AAA") == ("taken", None, True)
    assert rows.loc["T_AAA", "cutoff"] == pytest.approx(S_A, abs=1e-9)
    # The relabel must have really happened: exactly the 60 second-structure rows read "OTHER", with score S_C.
    others = rows[rows["structure"] == "OTHER"]
    assert sorted(others.index) == sorted(e for e, *_ in second)
    assert list(others["score"]) == pytest.approx([S_C] * 60, abs=1e-9)


# ---------------------------------------------------------------------------
# j. the monthly cutoff window opens on the first of the target's month, six months back. Both sets of history carry
# S_C (above S_A): 30 CCC events entered Feb 1 (event Feb 2, in the target's own month, before the Feb 6 targets) and
# 30 CCC events entered 2023-07-09 (event Jul 10, older than the window, which opens Aug 1 2023). Only the 100 January
# events (79 S_B, 21 S_A) may count, so the 0.8 quantile is S_A. Donors are available from 2023-01-03 so that the
# July events have a donor pool at their own decision date; their event date is 2022-12-30, before availability,
# as read_labels requires.
# ---------------------------------------------------------------------------
OLD_DONORS = [("2023-01-03", 6.0)] * 300
OLD_DONOR_DAY = "2022-12-30"


def test_the_monthly_cutoff_counts_only_the_six_months_before_the_first_of_the_targets_month(tmp_path, monkeypatch):
    feb_prior = [(f"F{i:02d}", "CCC", "2024-02-01", FEB[1]) for i in range(30)]
    old = [(f"O{i:02d}", "CCC", "2023-07-09", JAN[1]) for i in range(30)]
    w = _world(tmp_path, monkeypatch, _history() + feb_prior + old + TARGETS, donors=OLD_DONORS,
               donor_day=OLD_DONOR_DAY)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    rows = _only(w)
    assert rows.loc["F00", "score"] == pytest.approx(S_C, abs=1e-9)
    assert _pick(rows, "T_AAA") == ("taken", None, True)
    assert rows.loc["T_AAA", "cutoff"] == pytest.approx(S_A, abs=1e-9)
    assert rows.loc["T_AAA", "score"] == pytest.approx(S_A, abs=1e-9)


# ---------------------------------------------------------------------------
# k. the spread cap (MAX_REL_SPREAD 25%). NNN quotes only the ATM strike (mean relative spread 22.9%, debit 3.85663),
# so its 100 January scores set the bar at S_NARROW. WWW quotes 96 and 104 (mean relative spread 29.6%, debit 3.77263),
# so its scores are above the bar. The 30 January WWW events must stay out of the February cutoff, and the February
# WWW event (above the bar, mcap 5e10) must be universe_filter.
# ---------------------------------------------------------------------------
SPREAD_HALVES = {"NNN": {100.0: 0.8}, "WWW": {96.0: 0.6, 104.0: 0.6}}
NARROW_DEBIT, WIDE_DEBIT = 3.85663, 3.77263
S_NARROW, S_WIDE = 8 / NARROW_DEBIT - 1, 8 / WIDE_DEBIT - 1


def _shaped_frames(events, halves):
    """The chains _frames builds, but each ticker's half-spread is set per strike: ``halves`` maps a ticker to
    {strike: half}; every other strike is quoted with half 0.0005."""
    frames = {}
    for _, ticker, entry, exit_ in events:
        quotes = {}
        for k in SEVEN:
            half = halves.get(ticker, {}).get(k, 0.0005)
            for r in ("P", "C"):
                quotes[(r, k)] = (qt._mid(k) - half, qt._mid(k) + half)
        for day in (entry, exit_):
            frame = qt._listing(ticker, day, expiry=qt.EXPIRY, strikes=SEVEN, quotes=quotes)
            frames[(ticker, pd.Timestamp(day))] = frame.assign(dte=0) if day in EXIT_DAYS else frame
    return frames


def test_a_wide_spread_event_above_the_bar_is_universe_filtered_and_its_score_stays_out_of_the_cutoff(
        tmp_path, monkeypatch):
    narrow = [(f"N{i:03d}", "NNN", *JAN) for i in range(100)]
    wide_jan = [(f"W{i:02d}", "WWW", *JAN) for i in range(30)]
    wide_feb = [("WF00", "WWW", "2024-02-01", FEB[1])]
    shaped = narrow + wide_jan + wide_feb
    frames = {**_frames(TARGETS), **_shaped_frames(shaped, SPREAD_HALVES)}
    w = _world(tmp_path, monkeypatch, shaped + TARGETS, frames=frames)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    rows = _only(w)
    assert _pick(rows, "WF00") == ("non_trade", "universe_filter", False)
    assert rows.loc["WF00", "score"] == pytest.approx(S_WIDE, abs=1e-9)
    assert rows.loc["WF00", "cutoff"] == pytest.approx(S_NARROW, abs=1e-9)
    assert _pick(rows, "T_AAA") == ("taken", None, True)
    assert rows.loc["T_AAA", "cutoff"] == pytest.approx(S_NARROW, abs=1e-9)


# ---------------------------------------------------------------------------
# l. dte fallback with a positive day count: the exit chain is missing and expiry is 7 days after the exit (2024-02-08).
# The fallback gives dte_exit 7. The exit is valued at spot 94 and 106 (a zero-error move of 6.0 and a zero-error crush
# of -12 give vol 0.30 * 0.88 = 0.264). Each branch's value depends on the day count, and the sign of the move is drawn,
# so the score must lie in the two-branch oracle envelope at 7 days. That envelope must sit more than 1e-4 away from
# S_A, the 0-day oracle (a constant-0 fallback), and a sign-flipped fallback (dte -7) is refused, so its score is None.
# ---------------------------------------------------------------------------
PRE_IV, CRUSH = 30.0, -12.0
EXPIRY_7_DAYS_AFTER_EXIT = "2024-02-15"


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_put(spot, strike, days, crush=CRUSH):
    """Independent Black-Scholes put, zero rate and dividend; intrinsic at zero days. ``crush`` sets the exit vol."""
    if days == 0:
        return max(strike - spot, 0.0)
    t, vol = days / 365.0, (PRE_IV / 100.0) * (1.0 + crush / 100.0)
    d1 = (math.log(spot / strike) + 0.5 * vol * vol * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    return strike * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def _oracle_returns(days, move=6.0, crush=CRUSH):
    """Sorted returns over the AAA debit at spot 100 - move and 100 + move (the two spots a move can reach). The
    TWIN-P position is long 2x100, 116, 84 puts and short 104, 108, 96, 92 puts (the LEGS of the entry fixtures)."""
    def value(spot):
        longs = 2 * _bs_put(spot, 100.0, days, crush) + _bs_put(spot, 116.0, days, crush) \
            + _bs_put(spot, 84.0, days, crush)
        shorts = sum(_bs_put(spot, k, days, crush) for k in (104.0, 108.0, 96.0, 92.0))
        return longs - shorts
    return tuple(sorted((value(s) - DEBIT["AAA"]) / DEBIT["AAA"] for s in (100.0 - move, 100.0 + move)))


def test_a_missing_exit_chain_with_expiry_after_the_exit_scores_at_the_seven_day_oracle(tmp_path, monkeypatch):
    quotes = {(r, k): (qt._mid(k) - HALF["AAA"], qt._mid(k) + HALF["AAA"]) for k in SEVEN for r in ("P", "C")}
    frames = {("AAA", pd.Timestamp(FEB[0])): qt._listing("AAA", FEB[0], expiry=EXPIRY_7_DAYS_AFTER_EXIT,
                                                         strikes=SEVEN, quotes=quotes)}
    w = _world(tmp_path, monkeypatch, TARGETS[:1], frames=frames)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    row = _only(w).loc["T_AAA"]
    assert (row["status"], row["reason"]) == ("undetermined", "thin_history")
    assert row["score"] is not None
    lo, hi = _oracle_returns(7)
    assert lo - 1e-9 <= row["score"] <= hi + 1e-9
    zero_lo, zero_hi = _oracle_returns(0)
    assert zero_lo == pytest.approx(S_A, abs=1e-9) and zero_hi == pytest.approx(S_A, abs=1e-9)
    assert S_A < lo - 1e-4 or S_A > hi + 1e-4


# ---------------------------------------------------------------------------
# m. nonzero donor residuals. Every donor's realised move is 3.0 against a prediction of 6.0 (move error e_m = -3.0),
# and its realised crush is -7.0 against -12.0 (crush error e_c = +5.0), so every paired draw is (-3.0, +5.0).
# Target move = 6 + e_m = 3 percent, spots 97 and 103.
# ---------------------------------------------------------------------------
E_M_DONOR, CRUSH_DONOR = 3.0, -7.0
PRED_MOVE = 6.0
# The 7-day test uses a larger crush residual (donor crush -2.0, error +10.0, so the exit vol is 0.30 * 0.98 = 0.294):
# with -7.0 the crush shift of the wrong cases is too small to separate from the correct interval.
CRUSH_DONOR_7 = -2.0


def test_nonzero_residuals_at_zero_days_score_the_intrinsic_at_spots_97_and_103(tmp_path, monkeypatch):
    # Intrinsic of TWIN-P (longs 2x100, 116, 84; shorts 104, 108, 96, 92): at 97 longs 2*3 + 19 = 25, shorts 7 + 11 = 18,
    # value 7; at 103 longs 13, shorts 1 + 5 = 6, value 7. Both branches are 7, so the score is 7 / debit - 1.
    # Mutations at 0 days: dropping the move residual moves the target to 6 (intrinsic 8, S_A). Swapping err_move and
    # err_crush moves it to 6 + 5 = 11 (intrinsic 5). Flipping the move residual's sign moves it to 9, whose intrinsic
    # is 7 again: TWIN-P's payoff is symmetric about the anchor 100, so a 0-day score cannot see that sign. The 7-day
    # test below pins it. The crush residual is invisible at 0 days (intrinsic only).
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, donors=[(DONOR_DAY, E_M_DONOR)] * 300,
               crush=CRUSH_DONOR)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    score = _only(w).loc["T_AAA", "score"]
    assert score == pytest.approx(7 / DEBIT["AAA"] - 1, abs=1e-9)
    assert abs(score - (8 / DEBIT["AAA"] - 1)) > 1e-2   # move residual dropped
    assert abs(score - (5 / DEBIT["AAA"] - 1)) > 1e-2   # err_move and err_crush swapped


def test_nonzero_residuals_at_seven_days_score_inside_the_oracle_interval_and_each_wrong_residual_leaves_it(
        tmp_path, monkeypatch):
    # Expiry 7 days after the exit (fallback path, as in test l). Every draw is the same paired residual pair: move error
    # E_M_DONOR - PRED_MOVE = -3.0 and crush error CRUSH_DONOR_7 - CRUSH = +10.0. The only randomness left is the sign:
    # expected_pnl draws rng.choice((-1, 1)), a fair seeded coin per draw. So score = p * V_up + (1 - p) * V_down, where
    # p is the share of +1 draws out of DRAWS = 4000 (engine.pnl_sim). Its standard error is 0.5 / sqrt(4000) = 0.0079,
    # and the 0.05 tolerance on p is 6.3 standard errors, so a fair coin does not flake it.
    def accepted(lo, hi):
        """The interval a score may fall in: centre +/- 5% of the envelope width."""
        mid, width = (lo + hi) / 2, hi - lo
        return mid - 0.05 * width, mid + 0.05 * width

    quotes = {(r, k): (qt._mid(k) - HALF["AAA"], qt._mid(k) + HALF["AAA"]) for k in SEVEN for r in ("P", "C")}
    frames = {("AAA", pd.Timestamp(FEB[0])): qt._listing("AAA", FEB[0], expiry=EXPIRY_7_DAYS_AFTER_EXIT,
                                                         strikes=SEVEN, quotes=quotes)}
    w = _world(tmp_path, monkeypatch, TARGETS[:1], frames=frames, donors=[(DONOR_DAY, E_M_DONOR)] * 300,
               crush=CRUSH_DONOR_7)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    row = _only(w).loc["T_AAA"]
    assert (row["status"], row["reason"]) == ("undetermined", "thin_history")
    assert row["score"] is not None
    # Correct residuals: target move 6 + (-3) = 3 (spots 97 and 103), target crush -12 + 10 = -2.
    lo, hi = _oracle_returns(7, move=E_M_DONOR, crush=CRUSH_DONOR_7)
    assert abs(row["score"] - (lo + hi) / 2) <= 0.05 * (hi - lo) + 1e-9
    c_lo, c_hi = accepted(lo, hi)
    E_M_ERR, E_C = E_M_DONOR - PRED_MOVE, CRUSH_DONOR_7 - CRUSH
    # "e_m dropped" is not listed: its interval overlaps the correct one at 7 days. The zero-day test pins a dropped move residual.
    wrong = {
        "e_c omitted": (E_M_DONOR, CRUSH),                       # crush stays at the prediction, -12
        "e_c sign flipped": (E_M_DONOR, CRUSH - E_C),            # crush -12 - 10 = -22
        "e_m sign flipped": (PRED_MOVE - E_M_ERR, CRUSH_DONOR_7),  # move 6 + 3 = 9
        "errors swapped": (PRED_MOVE + E_C, CRUSH + E_M_ERR),    # move 6 + 10 = 16, crush -12 - 3 = -15
    }
    for name, (move, crush) in wrong.items():
        w_lo, w_hi = accepted(*_oracle_returns(7, move=move, crush=crush))
        assert w_hi < c_lo - 1e-4 or w_lo > c_hi + 1e-4, name


# ---------------------------------------------------------------------------
# n. the six-month window's oldest month. Target Feb 2024 opens the window on Aug 1 2023. The 100 January events
# (79 S_B, 21 S_A) and 30 CCC events entered 2023-08-08 (event Aug 9, universe mcap, score S_C) make 130 universe scores.
# Sorted: 79 S_B, 21 S_A, 30 S_C, so the 0.8 quantile (index 103.2) is S_C. A window of 5 or fewer months drops August:
# the cutoff is S_A, T_AAA's score equals it, and it is taken instead of below_cutoff.
# ---------------------------------------------------------------------------


def test_the_sixth_month_before_the_targets_month_is_inside_the_cutoff_window(tmp_path, monkeypatch):
    aug = [(f"G{i:02d}", "CCC", "2023-08-08", JAN[1]) for i in range(30)]
    w = _world(tmp_path, monkeypatch, _history() + aug + TARGETS, donors=OLD_DONORS, donor_day=OLD_DONOR_DAY)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    rows = _only(w)
    assert rows.loc["G00", "score"] == pytest.approx(S_C, abs=1e-9)
    assert rows.loc["T_AAA", "cutoff"] == pytest.approx(S_C, abs=1e-9)
    assert _pick(rows, "T_AAA") == ("non_trade", "below_cutoff", False)


# ---------------------------------------------------------------------------
# o. missing_spread: an entered row with NaN relative spread and a score BELOW the bar (T_BBB, S_B < S_A).
# ---------------------------------------------------------------------------


def test_a_missing_spread_is_undetermined_even_when_the_score_is_below_the_bar(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS)
    decide = run_module.decide_twin_p

    def unspread(fill):
        rows, entry_events = fill.entry_state
        blank = rows["event_id"].astype(str) == "T_BBB"
        fill.entry_state = (rows.assign(rel_spread=rows["rel_spread"].mask(blank, math.nan)), entry_events)
        return decide(fill)

    monkeypatch.setattr(run_module, "decide_twin_p", unspread)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    rows = _only(w)
    assert rows.loc["T_BBB", "score"] == pytest.approx(S_B, abs=1e-9)
    assert rows.loc["T_BBB", "cutoff"] == pytest.approx(S_A, abs=1e-9)
    assert _pick(rows, "T_BBB") == ("undetermined", "missing_spread", None)


# ---------------------------------------------------------------------------
# p. unsimulable: expected_pnl declines T_AAA while the pool holds 300 donors before its event date (>= MIN_POOL), so
# the reason is unsimulable, not thin_pool. Monkeypatched (the real-input route was not verified: it needs an upstream
# fill that accepts an expiry before the exit date).
# ---------------------------------------------------------------------------


def test_the_draw_key_is_the_entered_event_id_once_per_scored_event(tmp_path, monkeypatch):
    # T_AAA, T_BBB and T_CCC are entered (each has a lead-1 decision date and a finite pre_iv30), so each is
    # scored once. The keys must be exactly those ids: a constant key or an empty key fails here.
    real = decide_mod.expected_pnl
    keys = []

    def spy(**kwargs):
        keys.append(kwargs["key"])
        return real(**kwargs)

    monkeypatch.setattr(decide_mod, "expected_pnl", spy)
    w = _world(tmp_path, monkeypatch, TARGETS[:3])
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert sorted(keys) == ["T_AAA", "T_BBB", "T_CCC"]
    assert _only(w).loc["T_AAA", "score"] == pytest.approx(S_A, abs=1e-9)


def test_an_event_the_simulator_declines_with_a_full_pool_is_undetermined_unsimulable(tmp_path, monkeypatch):
    assert len(DEFAULT_DONORS) >= MIN_POOL
    real = decide_mod.expected_pnl

    def declined(**kwargs):
        return None if kwargs["key"] == "T_AAA" else real(**kwargs)

    monkeypatch.setattr(decide_mod, "expected_pnl", declined)
    w = _world(tmp_path, monkeypatch, _history() + TARGETS)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    row = _only(w).loc["T_AAA"]
    assert (row["status"], row["reason"], row["take"]) == ("undetermined", "unsimulable", None)
    assert row["score"] is None and row["cutoff"] is None


# ---------------------------------------------------------------------------
# q. design 6.2: a known outside-universe candidate is a counted non-trade before any other classification. Each row is
# outside the universe and the old order would have classed it otherwise: (i) pre_iv30 missing (undetermined,
# missing_pre_iv30), (ii) thin history (undetermined, thin_history), (iii) score below the bar (below_cutoff), (iv) mcap
# NaN with spread over the cap (undetermined, missing_mcap).
# ---------------------------------------------------------------------------
WIDE_TARGET = ("T_WWW", "WWW", *FEB)


@pytest.mark.parametrize("drop, extra, facts, target", [
    pytest.param((), (), {"T_CCC": {"pre_iv30": math.nan}}, "T_CCC", id="pre_iv30_missing"),
    pytest.param(("B00",), (), None, "T_CCC", id="thin_history"),
    pytest.param((), (), {"T_BBB": {"mcap_usd": 1e9}}, "T_BBB", id="score_below_the_bar"),
    pytest.param((), (WIDE_TARGET,), {"T_WWW": {"mcap_usd": math.nan}}, "T_WWW", id="mcap_nan_spread_over_cap"),
])
def test_a_known_outside_universe_candidate_is_a_counted_non_trade_before_any_other_classification(
        tmp_path, monkeypatch, drop, extra, facts, target):
    base = _history(drop=drop) + TARGETS
    frames = {**_frames(base), **_shaped_frames(list(extra), SPREAD_HALVES)}
    w = _world(tmp_path, monkeypatch, base + list(extra), facts=facts, frames=frames)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert _pick(_only(w), target) == ("non_trade", "universe_filter", False)


# ---------------------------------------------------------------------------
# r. universe boundaries are inclusive (mcap >= 10e9, rel <= 0.25), and the exact-boundary history counts. The 30 K events
# (CCC, score S_C) sit on both boundaries and are history. Sorted history: 79 S_B, 21 S_A, 30 S_C, so the 0.8 quantile
# (index 103.2) is S_C. Excluding the K events would leave S_A as the cutoff.
# ---------------------------------------------------------------------------


def test_universe_boundaries_are_inclusive_and_exact_boundary_history_counts(tmp_path, monkeypatch):
    edge = [(f"K{i:02d}", "CCC", *JAN) for i in range(30)]
    targets = [("T_EDGE_M", "CCC", *FEB), ("T_EDGE_R", "CCC", *FEB)]
    facts = {**{e: {"mcap_usd": 10e9} for e, *_ in edge}, "T_EDGE_M": {"mcap_usd": 10e9}}
    w = _world(tmp_path, monkeypatch, _history() + edge + targets, facts=facts)
    decide = run_module.decide_twin_p

    def edge_spread(fill):
        rows, entry_events = fill.entry_state
        ids = rows["event_id"].astype(str)
        at_edge = ids.str.startswith("K") | (ids == "T_EDGE_R")
        fill.entry_state = (rows.assign(rel_spread=rows["rel_spread"].mask(at_edge, 0.25)), entry_events)
        return decide(fill)

    monkeypatch.setattr(run_module, "decide_twin_p", edge_spread)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    rows = _only(w)
    assert _pick(rows, "T_EDGE_M") == ("taken", None, True)   # mcap exactly MCAP_FLOOR
    assert _pick(rows, "T_EDGE_R") == ("taken", None, True)   # rel_spread exactly MAX_REL_SPREAD
    assert rows.loc["T_EDGE_R", "cutoff"] == pytest.approx(S_C, abs=1e-9)


# ---------------------------------------------------------------------------
# s. the cutoff is the top-20% bar, i.e. the 0.8 quantile. History: 70 S_B, 15 S_A, 15 S_C. Sorted, indices 0-69 are S_B,
# 70-84 S_A, 85-99 S_C. The 0.8 quantile sits at index 0.8 * 99 = 79.2; indices 79 and 80 are both S_A, so linear
# interpolation gives S_A exactly. The 0.7 quantile (index 69.3) mixes S_B and S_A, and the 0.9 quantile (index 89.1) is S_C.
# ---------------------------------------------------------------------------


def test_the_cutoff_is_the_0_8_quantile_of_the_history(tmp_path, monkeypatch):
    events = ([(f"B{i:02d}", "BBB", *JAN) for i in range(70)] + [(f"A{i:02d}", "AAA", *JAN) for i in range(15)]
              + [(f"K{i:02d}", "CCC", *JAN) for i in range(15)] + TARGETS)
    w = _world(tmp_path, monkeypatch, events)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    rows = _only(w)
    assert _pick(rows, "T_AAA") == ("taken", None, True)
    assert rows.loc["T_AAA", "cutoff"] == pytest.approx(S_A, abs=1e-9)
