"""EXP-190 Stage B slice K4a (experiments.size_quantile_stage_b_decide), driven through run_module.run with the REAL
enter_twin_p and decide_twin_p, on synthetic chains, donors and M0 rows written here (tmp_path only, never data/). The
frame the real decide_twin_p returns is captured by a wrapper on run_module.decide_twin_p. Expected values are literals
or the hand oracle below, never computed by the code under test."""
import types

import pandas as pd
import pytest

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


def _donor_frames(spec):
    """Donor events outside the plan, as (event frame, label rows) with predictions 6.0 / -12.0; ``spec`` is
    (available, abs_move) per donor."""
    ids = [f"D{i:03d}" for i in range(len(spec))]
    events = pd.DataFrame({"event_id": ids, "event_date": pd.Timestamp("2023-03-01")})
    labels = pd.DataFrame({"event_id": ids, "abs_move": [m for _, m in spec], "crush_pct_iv30": -12.0,
                           readers.AVAILABLE: [d for d, _ in spec]})
    return events, labels


def _world(tmp_path, monkeypatch, events, *, donors=DEFAULT_DONORS, bad_lead=(), facts=None, facts_error=None,
           frames=None):
    """The real driver over the fills fixtures. M0 pred is 6.0 for every plan event except T_NOM0 (no row) and T_W05
    (0.5). Facts: pre_iv30 30.0 and mcap 5e10, the CCC history and T_CCC mcap 1e9, then ``facts`` (event -> column
    overrides). Labels are donor labels only. ``bad_lead`` events have a horizon-2 forecast instead of lead 1."""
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
    donor_events, w.labels = _donor_frames(donors)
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
