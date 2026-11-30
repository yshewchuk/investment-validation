"""Issue #2170: ``legacy_score`` keeps the planned event window after a finality walk-back.

Drives the real ``legacy_adapter._action_score`` and ``_action_decision_replay`` through the
real ``engine.score.score_calendar``. Only the scorer, the feature load, the events read, the
strike ladder and ``_check_features_current`` are stubbed (the harness of
``test_generated_population``). One refusal test and the replay test replace ``score_calendar``
itself with a stub. Every expected population key below is a hand-written literal.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from engine.v2.ops import legacy_adapter
from engine.v2.ops.errors import OpsError

REQUESTED = "2026-10-30"
RESOLVED = "2026-10-29"
HORIZON = 35  # planned window: 2026-10-30 .. 2026-12-04

# The strategies the real score_calendar emits per event (engine/structures.py STRUCTURES,
# all live). DYN-SV is never planned: the chooser appends it itself.
PLANNED_BBB = (
    "BBB|BFLY-P|2026-10-30", "BBB|BFLY-P5|2026-10-30", "BBB|CAL-P|2026-10-30",
    "BBB|CND-P|2026-10-30", "BBB|CND-PS|2026-10-30", "BBB|CTR5|2026-10-30",
    "BBB|RAMP7|2026-10-30", "BBB|STR-RUNUP|2026-10-30", "BBB|STR-THRU|2026-10-30",
    "BBB|TWIN-P|2026-10-30", "BBB|TWIN-P5|2026-10-30",
)
PLANNED_CCC = (
    "CCC|BFLY-P|2026-12-04", "CCC|BFLY-P5|2026-12-04", "CCC|CAL-P|2026-12-04",
    "CCC|CND-P|2026-12-04", "CCC|CND-PS|2026-12-04", "CCC|CTR5|2026-12-04",
    "CCC|RAMP7|2026-12-04", "CCC|STR-RUNUP|2026-12-04", "CCC|STR-THRU|2026-12-04",
    "CCC|TWIN-P|2026-12-04", "CCC|TWIN-P5|2026-12-04",
)
PLANNED_AAA = (  # the day-before event, planned only by the operator in test 4
    "AAA|BFLY-P|2026-10-29", "AAA|BFLY-P5|2026-10-29", "AAA|CAL-P|2026-10-29",
    "AAA|CND-P|2026-10-29", "AAA|CND-PS|2026-10-29", "AAA|CTR5|2026-10-29",
    "AAA|RAMP7|2026-10-29", "AAA|STR-RUNUP|2026-10-29", "AAA|STR-THRU|2026-10-29",
    "AAA|TWIN-P|2026-10-29", "AAA|TWIN-P5|2026-10-29",
)
PLANNED = PLANNED_BBB + PLANNED_CCC
AAA_STRATEGIES = {key.split("|")[1] for key in PLANNED_AAA}
CHOOSER_KEYS = {"BBB|DYN-SV|2026-10-30", "CCC|DYN-SV|2026-12-04"}
REFUSED_MESSAGE = "score population differs from planned inputs"


def _events(extra=()):
    """``earnings_events`` rows: AAA the day before, BBB on the requested session, CCC on the
    planned window end, DDD beyond it, plus any ``extra`` (ticker, day) pairs."""
    rows = [("AAA", "2026-10-29"), ("BBB", "2026-10-30"), ("CCC", "2026-12-04"),
            ("DDD", "2026-12-05"), *extra]
    return pd.DataFrame([{"event_id": f"{ticker}_{day}", "ticker": ticker,
                          "event_date": pd.Timestamp(day), "session": "AMC"}
                         for ticker, day in rows])


def _finality(date):
    return {"date": date, "is_final": True, "market_wide": True, "daily_share": 1.0,
            "chain_share": 1.0, "covered": 1, "detail": "final"}


class _FakeCalendar:
    def resolve_offsets(self, *args, **kwargs):
        raise KeyError("synthetic: no calendar range")  # plan_events skips: no chain index needed


class _FakeScorer:
    analog_entry_coverage = 1.0

    def __init__(self, *args, **kwargs):
        self.calendar = _FakeCalendar()
        self._live_features_cache = {}

    def score(self, request, chain_index=None):
        from engine.score import ScoreResult
        return ScoreResult(ticker=request.ticker, strategy=request.strategy,
                           as_of=pd.Timestamp(request.chain_as_of), event_date=request.event_date,
                           session=request.session, spot=100.0, exp_pnl_sim=0.01)


def _run_score(monkeypatch, tmp_path, *, finality_date, population, score_stub=None,
               extra_events=()):
    """Run the real ``_action_score`` on the synthetic events and return the strike-ladder frames.

    ``extra_events`` is an optional list of (ticker, day) pairs added to the events read; each
    such ticker is also passed as a scoring ticker."""
    import engine.dashboard.nightly as nightly_module
    import engine.features as features_module
    import engine.score as score_module

    frame = _events(extra_events)
    ladder_frames = []

    def fake_ladder(scored, **kwargs):
        ladder_frames.append(scored)
        return []

    monkeypatch.setattr(score_module, "Scorer", _FakeScorer)
    monkeypatch.setattr(score_module.store, "read_table", lambda *a, **k: frame.copy())
    monkeypatch.setattr(features_module.FeatureContext, "load",
                        staticmethod(lambda t, years: object()))
    monkeypatch.setattr(nightly_module, "strike_ladder", fake_ladder)
    monkeypatch.setattr(legacy_adapter, "_check_features_current",
                        lambda root, parameters=None: None)
    if score_stub is not None:
        monkeypatch.setattr(score_module, "score_calendar", score_stub)
    (tmp_path / "finality.json").write_text(json.dumps(_finality(finality_date)))
    legacy_adapter._action_score({
        "tickers": ["AAA", "BBB", "CCC", "DDD", *(ticker for ticker, _ in extra_events)],
        "year_start": 2026, "year_end": 2027,
        "session": REQUESTED, "horizon_days": HORIZON, "alt_strikes": 1,
        "expected_population": tuple(population)}, tmp_path)
    return ladder_frames


def test_walk_back_scores_the_planned_window_and_drops_the_unplanned_pre_session_event(
        monkeypatch, tmp_path, capsys):
    ladder = _run_score(monkeypatch, tmp_path, finality_date=RESOLVED, population=PLANNED)

    document = json.loads((tmp_path / "score.json").read_text())
    assert set(document["observed_population"]) == set(PLANNED) | CHOOSER_KEYS
    assert {(row["ticker"], row["event_date"]) for row in document["rows"]} == {
        ("BBB", "2026-10-30"), ("CCC", "2026-12-04")}
    assert document["session"] == RESOLVED
    assert document["requested_session"] == REQUESTED
    [strike_frame] = ladder
    assert set(strike_frame["ticker"]) == {"BBB", "CCC"}
    # The dropped AAA event contributes its 11 strategy rows plus the chooser's AAA row.
    walk_back_lines = [line for line in capsys.readouterr().err.splitlines()
                       if "finality walked back" in line]
    assert walk_back_lines == [
        "[score] finality walked back: requested 2026-10-30, resolved 2026-10-29; "
        "planned window ends 2026-12-04; dropped 1 unplanned pre-session events (12 rows)"]


def test_multi_day_walk_back_widens_the_horizon_and_drops_every_pre_session_event(
        monkeypatch, tmp_path, capsys):
    import engine.score as score_module

    real_score_calendar = score_module.score_calendar
    horizons = []

    def spy_score_calendar(as_of, **kwargs):
        horizons.append(kwargs["horizon_days"])
        return real_score_calendar(as_of, **kwargs)

    # EEE sits on the resolved day (2026-10-28), two days before the requested session.
    _run_score(monkeypatch, tmp_path, finality_date="2026-10-28", population=PLANNED,
               score_stub=spy_score_calendar, extra_events=[("EEE", "2026-10-28")])

    # 2026-10-28 + 37 days = 2026-12-04: CCC is inside the window, DDD (12-05) is not.
    assert horizons == [37]
    document = json.loads((tmp_path / "score.json").read_text())
    assert {(row["ticker"], row["event_date"]) for row in document["rows"]} == {
        ("BBB", "2026-10-30"), ("CCC", "2026-12-04")}
    assert set(document["observed_population"]) == set(PLANNED) | CHOOSER_KEYS
    walk_back_lines = [line for line in capsys.readouterr().err.splitlines()
                       if "finality walked back" in line]
    assert walk_back_lines == [
        "[score] finality walked back: requested 2026-10-30, resolved 2026-10-28; "
        "planned window ends 2026-12-04; dropped 2 unplanned pre-session events (24 rows)"]


def test_walk_back_refuses_a_plan_without_the_requested_session_event(monkeypatch, tmp_path):
    population = tuple(key for key in PLANNED if not key.startswith("BBB|"))

    with pytest.raises(OpsError) as refused:
        _run_score(monkeypatch, tmp_path, finality_date=RESOLVED, population=population)

    assert refused.value.code == "VALIDATION_FAILED"
    assert refused.value.problem.message == REFUSED_MESSAGE
    details = refused.value.problem.details
    assert "BBB|STR-THRU|2026-10-30" in details["unplanned"]
    assert not any(key.endswith("|2026-10-29") for key in details["unplanned"])
    assert not (tmp_path / "score.json").exists()


def test_walk_back_still_refuses_an_unplanned_event_on_or_after_the_requested_session(
        monkeypatch, tmp_path):
    population = tuple(key for key in PLANNED if not key.startswith("CCC|"))

    with pytest.raises(OpsError) as refused:
        _run_score(monkeypatch, tmp_path, finality_date=RESOLVED, population=population)

    assert refused.value.code == "VALIDATION_FAILED"
    details = refused.value.problem.details
    assert refused.value.problem.message == REFUSED_MESSAGE
    assert "CCC|STR-THRU|2026-12-04" in details["unplanned"]
    assert not any(key.endswith("|2026-10-29") for key in details["unplanned"])
    assert not (tmp_path / "score.json").exists()


def test_walk_back_still_refuses_a_missing_planned_key(monkeypatch, tmp_path):
    population = PLANNED + ("ZZZ|STR-THRU|2026-11-02",)

    with pytest.raises(OpsError) as refused:
        _run_score(monkeypatch, tmp_path, finality_date=RESOLVED, population=population)

    assert refused.value.code == "VALIDATION_FAILED"
    assert refused.value.problem.message == REFUSED_MESSAGE
    assert refused.value.problem.details["missing"] == ["ZZZ|STR-THRU|2026-11-02"]
    assert not (tmp_path / "score.json").exists()


def test_an_operator_planned_pre_session_event_is_kept_with_its_rows(monkeypatch, tmp_path):
    _run_score(monkeypatch, tmp_path, finality_date=RESOLVED,
               population=PLANNED + PLANNED_AAA)

    document = json.loads((tmp_path / "score.json").read_text())
    assert set(document["observed_population"]) == (
        set(PLANNED + PLANNED_AAA) | CHOOSER_KEYS | {"AAA|DYN-SV|2026-10-29"})
    aaa_strategies = {row["strategy"] for row in document["rows"] if row["ticker"] == "AAA"}
    assert AAA_STRATEGIES <= aaa_strategies


def test_no_walk_back_keeps_the_window_and_stays_silent(monkeypatch, tmp_path, capsys):
    ladder = _run_score(monkeypatch, tmp_path, finality_date=REQUESTED, population=PLANNED)

    document = json.loads((tmp_path / "score.json").read_text())
    assert set(document["observed_population"]) == set(PLANNED) | CHOOSER_KEYS
    # 2026-10-30 + 35 days = 2026-12-04: CCC is inside, DDD and the day-before AAA are not.
    assert {(row["ticker"], row["event_date"]) for row in document["rows"]} == {
        ("BBB", "2026-10-30"), ("CCC", "2026-12-04")}
    assert document["session"] == REQUESTED
    assert set(ladder[0]["ticker"]) == {"BBB", "CCC"}
    assert "walked back" not in capsys.readouterr().err


def test_no_walk_back_still_refuses_a_pre_session_row_score_calendar_returns(
        monkeypatch, tmp_path):
    def pre_session_score_calendar(as_of, **kwargs):
        return pd.DataFrame([{"ticker": "AAA", "strategy": "STR-THRU",
                              "event_date": "2026-10-29", "session": "AMC"}])

    with pytest.raises(OpsError) as refused:
        _run_score(monkeypatch, tmp_path, finality_date=REQUESTED, population=PLANNED,
                   score_stub=pre_session_score_calendar)

    assert refused.value.code == "VALIDATION_FAILED"
    assert refused.value.problem.message == REFUSED_MESSAGE
    assert refused.value.problem.details["unplanned"] == ["AAA|STR-THRU|2026-10-29"]
    assert not (tmp_path / "score.json").exists()


def test_decision_replay_with_a_walk_back_scores_the_window_from_the_resolved_session(
        monkeypatch, tmp_path):
    import engine.features as features_module
    import engine.score as score_module

    row = {"ticker": "BBB", "strategy": "STR-THRU", "event_date": "2026-10-30",
           "as_of": RESOLVED, "session": "AMC", "fill": 0.5, "strike_offset": None,
           "exp_pnl_model": 0.1}
    (tmp_path / "score.json").write_text(json.dumps({"rows": [row]}))
    (tmp_path / "finality.json").write_text(json.dumps(_finality(RESOLVED)))
    calls = {}

    # A second, pre-session row the population never listed: replay must drop it.
    pre_session_row = dict(row, event_date="2026-10-29")

    def fake_score_calendar(as_of, *, horizon_days, alt_strikes, scorer, tickers, **kwargs):
        calls["as_of"] = str(pd.Timestamp(as_of).date())
        calls["horizon_days"] = horizon_days
        return pd.DataFrame([row, pre_session_row])

    monkeypatch.setattr(features_module.FeatureContext, "load",
                        staticmethod(lambda t, years: object()))
    monkeypatch.setattr(score_module, "Scorer", lambda context: object())
    monkeypatch.setattr(score_module, "score_calendar", fake_score_calendar)

    legacy_adapter._action_decision_replay(
        {"session": REQUESTED, "tickers": ("BBB",), "year_start": 2026, "year_end": 2027,
         "horizon_days": HORIZON}, tmp_path)

    assert calls == {"as_of": "2026-10-29", "horizon_days": 36}
    document = json.loads((tmp_path / "replay.json").read_text())
    assert document["session"] == RESOLVED
    assert document["population"] == ["BBB|STR-THRU|2026-10-30"]
    assert [
        (r["ticker"], r["strategy"], r["event_date"]) for r in document["replayed_rows"]
    ] == [("BBB", "STR-THRU", "2026-10-30")]
    assert document["findings"] == []
