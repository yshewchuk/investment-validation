"""EXP-190 Stage B slice K3b exit (experiments.size_quantile_stage_b_exit), driven through run_module.run with the REAL
enter_twin_p, the REAL exit_twin_p, the real ladder, the F reader and model A, on synthetic chains under tmp_path (never
data/). The taken set stands in for K4's decisions: a wrapper records the ids the driver passes (the stored taken set)
and then runs the real exit on the test's ids. Expected values are literals worked by hand in the comments, never from the code under
test; the entry fixtures' quotes are test data.

Hand oracle. Entry chain: TIGHT (half-spread 0.005), debit at mid 3.52, model A debit 3.5284, harsh debit 3.56. Exit
chain: literal put mids with half-spread 0.005. The TWIN-P legs hold 2 x 100, 116, 84 long and 104, 108, 96, 92 short,
8 contracts. Mid exit 6.10 = 2*2.50 + 16.00 + 0.10 - (5.00 + 8.50 + 1.00 + 0.50). Model A exit 6.10 - 0.21*0.005*8 =
6.0916. Harsh exit 6.10 - 0.005*8 = 6.06. CAPITAL_PER_TRADE = 10_000.0 (engine/portfolio.py), so lots = floor(10000 /
(debit*100)) = 28 for each view's debit (3.5284 -> 28.34, 3.52 -> 28.41, 3.56 -> 28.09).
"""
import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import size_quantile_stage_b_entry as stage_b_entry
from experiments import size_quantile_stage_b_exit as stage_b_exit
from experiments import size_quantile_stage_b_report as stage_b_report
from experiments import size_quantile_stage_b_run as run_module
from tests.v2.research import test_size_quantile_stage_b_fills as sbf
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as tfr
from tests.v2.research.test_size_quantile_stage_b_entry import (
    ENTRY, EXIT, SEVEN, TIGHT, _chains, _drive_ok, _plan, _world_for)
from tests.v2.research.test_size_quantile_stage_b_run import _reason, _refusal

EXIT_PUT_MIDS = {84.0: 0.10, 92.0: 0.50, 96.0: 1.00, 100.0: 2.50, 104.0: 5.00, 108.0: 8.50, 116.0: 16.00}
EXIT_COLUMNS = [
    "event_id", "event_date", "exit_date", "structure", "entry_cost", "exit_value", "rung", "lots", "pnl_per_share",
    "pnl_dollars", "exit_fair_mid", "exit_negative", "exit_value_mid", "pnl_dollars_mid", "entry_cost_mid",
    "rung_ladder", "entry_cost_harsh",
    "exit_value_harsh", "pnl_dollars_harsh", "entry_cost_unknown0", "exit_value_unknown0", "pnl_dollars_unknown0",
    "entry_cost_unknown1", "exit_value_unknown1", "pnl_dollars_unknown1", "entry_cost_midfloor", "exit_value_midfloor",
    "pnl_dollars_midfloor", "exit_value_at_v", "proceeds_F", "debit_F", "excluded_rung3", "excluded_unpriceable"]
EXIT_DATE_2024 = pd.Timestamp(EXIT)


def _exit_quotes(mids=EXIT_PUT_MIDS, overrides=None):
    """Put quotes at the literal mids with half-spread 0.005; calls keep TIGHT; ``overrides`` replaces (right, strike)."""
    quotes = dict(TIGHT)
    quotes.update({("P", k): (m - 0.005, m + 0.005) for k, m in mids.items()})
    quotes.update(overrides or {})
    return quotes


def _exit_chain(quotes=None):
    listing = qt._listing("AAA", EXIT, expiry=qt.EXPIRY, strikes=SEVEN, quotes=quotes or _exit_quotes())
    return {("AAA", pd.Timestamp(EXIT)): listing}


def _frames(quotes=None, *, exit_chain=True):
    """Entry chain for AAA (TIGHT), and the exit chain unless ``exit_chain`` is False."""
    frames = _chains([("AAA", ENTRY)])
    if exit_chain:
        frames.update(_exit_chain(quotes))
    return frames


def _take(w, monkeypatch, ids, *, before=None, decided=None):
    """Stands in for K4: the stored decisions take ``decided`` (default ``ids``), the real exit_scope reads them, and
    the driver passes their taken ids to exit_twin_p, recorded in w.passed; the real exit then runs on ``ids`` (after
    ``before(fill)``, when given) and keeps the frame in w.exit_frames. score_and_report is faked, so nothing is
    published after the exit. w.mark is the number of quote reads before the exit, so w.calls[w.mark:] are the
    exit's reads."""
    real = stage_b_exit.exit_twin_p
    taken = ids if decided is None else decided
    w.passed, w.exit_frames, w.fills, w.mark = [], [], [], 0

    def wrapper(fill, passed):
        w.passed.append(tuple(passed))
        w.fills.append(fill)
        w.mark = len(w.calls)
        if before is not None:
            before(fill)
        frame = real(fill, ids)
        w.exit_frames.append(frame)
        return frame
    monkeypatch.setattr(run_module, "exit_twin_p", wrapper)
    decisions = {"rows": [{"event_id": e, "status": "taken"} for e in taken]}
    monkeypatch.setattr(run_module, "decide_twin_p", lambda *a, **k: {"decisions": decisions})
    monkeypatch.setattr(run_module, "exit_scope", stage_b_report.exit_scope)
    monkeypatch.setattr(run_module, "score_and_report", lambda *a: {"content_hash": "fake"})


def _unprint(fill):
    fill.entry_state = None


def _refused(tmp_path, monkeypatch, events, preds, ids, *, before=None, decided=None):
    """Drives the run with the real exit on ``ids``, which must be refused; checks the facts every refusal shares and
    returns the reason."""
    w = _world_for(tmp_path, monkeypatch, _frames(), _plan(*events), preds)
    _take(w, monkeypatch, ids, before=before, decided=decided)
    out = tmp_path / "out"
    err = _refusal(lambda: sbf._drive(w, out, w.f_pins))
    reason = _reason(err)
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    assert not any((pd.to_datetime(c["obs_date"]) == EXIT_DATE_2024).any() for c in w.calls)
    assert len(w.index_calls) == 1 and w.closed == [True] and w.exit_frames == []
    return reason


# ---------------------------------------------------------------------------
# a. walking skeleton: one entered event, taken
# ---------------------------------------------------------------------------


def test_the_walking_skeleton_exits_at_model_a_and_the_driver_completes(tmp_path, monkeypatch):
    w = _world_for(tmp_path, monkeypatch, _frames(), _plan(("E1", "AAA", ENTRY, EXIT)), {"E1": 6.0})
    _take(w, monkeypatch, ("E1",))
    out = tmp_path / "out"
    _drive_ok(w, out)
    assert w.passed == [("E1",)]
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    frame = w.exit_frames[0]
    assert list(frame.columns) == EXIT_COLUMNS and len(frame) == 1
    row = frame.iloc[0]
    assert (row["event_id"], row["structure"], row["rung"], row["rung_ladder"]) == ("E1", "TWIN-P", "rung1", "rung1")
    assert pd.Timestamp(row["event_date"]) == pd.Timestamp("2024-02-06")
    assert pd.Timestamp(row["exit_date"]) == pd.Timestamp("2024-02-08")
    assert row["lots"] == pytest.approx(28.0)
    assert float(row["entry_cost"]) == pytest.approx(3.5284, abs=1e-9)
    assert float(row["exit_value"]) == pytest.approx(6.0916, abs=1e-9)
    assert float(row["entry_cost_mid"]) == pytest.approx(3.52, abs=1e-9)
    assert float(row["entry_cost_harsh"]) == pytest.approx(3.56, abs=1e-9)
    assert float(row["exit_value_harsh"]) == pytest.approx(6.06, abs=1e-9)
    assert float(row["proceeds_F"]) == pytest.approx(6.0916, abs=1e-9)
    assert float(row["debit_F"]) == pytest.approx(3.5284, abs=1e-9)
    # (6.0916 - 3.5284) * 100 * 28; (6.06 - 3.56) * 100 * 28; the mid view is (6.10 - 3.52) * 100 * 28
    assert float(row["pnl_per_share"]) == pytest.approx(2.5632, abs=1e-9)
    assert float(row["pnl_dollars"]) == pytest.approx(7176.96, abs=1e-6)
    assert float(row["pnl_dollars_harsh"]) == pytest.approx(7000.0, abs=1e-6)
    assert float(row["exit_value_mid"]) == pytest.approx(6.10, abs=1e-9)
    assert float(row["pnl_dollars_mid"]) == pytest.approx(7224.0, abs=1e-6)
    assert bool(row["exit_negative"]) is False
    assert bool(row["excluded_rung3"]) is False and bool(row["excluded_unpriceable"]) is False


# ---------------------------------------------------------------------------
# b. the unmodified driver: an empty taken set reads no exit chain and no exit quote
# ---------------------------------------------------------------------------


def test_a_driver_run_that_takes_nothing_loads_no_exit_chain_and_reads_no_exit_quote(tmp_path, monkeypatch):
    w = _world_for(tmp_path, monkeypatch, _frames(), _plan(("E1", "AAA", ENTRY, EXIT)), {"E1": 6.0})
    _drive_ok(w, tmp_path / "out")
    assert len(w.index_calls) == 1  # the entry's single quarter load, nothing more
    assert w.calls and not any((pd.to_datetime(c["obs_date"]) == EXIT_DATE_2024).any() for c in w.calls)


# ---------------------------------------------------------------------------
# c. refusals: each is typed, reads no exit quote, loads nothing extra, closes the sources, publishes nothing new
# ---------------------------------------------------------------------------


def test_a_duplicate_taken_id_is_refused(tmp_path, monkeypatch):
    assert _refused(tmp_path, monkeypatch, [("E1", "AAA", ENTRY, EXIT)], {"E1": 6.0}, ("E1", "E1")) == \
        "taken_not_entered"


def test_a_taken_id_that_is_not_entered_is_refused(tmp_path, monkeypatch):
    # E2 has no forecast, so it is undetermined at entry.
    events = [("E1", "AAA", ENTRY, EXIT), ("E2", "AAA", ENTRY, EXIT)]
    assert _refused(tmp_path, monkeypatch, events, {"E1": 6.0}, ("E2",)) == "taken_not_entered"


def test_an_unknown_taken_id_is_refused(tmp_path, monkeypatch):
    assert _refused(tmp_path, monkeypatch, [("E1", "AAA", ENTRY, EXIT)], {"E1": 6.0}, ("E9",), decided=()) == \
        "taken_not_entered"


def test_an_unprinted_entry_coverage_wins_over_a_bad_id(tmp_path, monkeypatch):
    # E9 is unknown too: the coverage refusal is first, so the bad id is never looked at.
    reason = _refused(tmp_path, monkeypatch, [("E1", "AAA", ENTRY, EXIT)], {"E1": 6.0}, ("E1", "E9"),
                      before=_unprint, decided=("E1",))
    assert reason == "entry_coverage_unprinted"


def test_a_second_entry_that_fails_part_way_leaves_no_coverage_so_the_exit_refuses(tmp_path, monkeypatch):
    # The driver's entry is chain index call 1; the wrapper's second entry is call 2 and fails before its coverage print.
    w = _world_for(tmp_path, monkeypatch, _frames(), _plan(("E1", "AAA", ENTRY, EXIT)), {"E1": 6.0}, fail_at=2)

    def reenter(fill):
        with pytest.raises(OpsError) as caught:
            stage_b_entry.enter_twin_p(fill)
        assert caught.value.problem.details["reason"] == "chain_unreadable"
        assert fill.entry_state is None
    _take(w, monkeypatch, ("E1",), before=reenter)
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "entry_coverage_unprinted"
    assert w.exit_frames == [] and w.closed == [True]


def test_a_reloaded_chunk_that_lacks_a_taken_id_is_refused(tmp_path, monkeypatch):
    # The exit pass's chain index holds no entry chain for E1's quarter, so the real ladder drops E1 from the reloaded
    # chunk (no_entry_chain) and the exit refuses after that quarter's one load, before any of its events is priced.
    exit_loads = []

    def empty_index(fill):
        def load_index(keys):
            exit_loads.append(set(keys))
            return qt._Index({})
        fill.sources.load_index = load_index

    w = _world_for(tmp_path, monkeypatch, _frames(), _plan(("E1", "AAA", ENTRY, EXIT)), {"E1": 6.0})
    _take(w, monkeypatch, ("E1",), before=empty_index)
    out = tmp_path / "out"
    err = _refusal(lambda: sbf._drive(w, out, w.f_pins))
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert _reason(err) == "taken_not_entered"
    assert len(exit_loads) == 1
    assert not any((pd.to_datetime(c["obs_date"]) == EXIT_DATE_2024).any() for c in w.calls)
    assert w.exit_frames == []
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    assert w.closed == [True]


# ---------------------------------------------------------------------------
# d. ladder rung 3: a crossed exit leg, or no exit chain at all, is the worst case and the row is kept
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exit_chain, quotes", [
    pytest.param(True, _exit_quotes(overrides={("P", 100.0): (2.55, 2.45)}), id="crossed_exit_leg"),
    pytest.param(False, None, id="whole_exit_chain_missing"),
])
def test_a_rung3_exit_is_the_worst_case_and_the_row_is_kept(tmp_path, monkeypatch, exit_chain, quotes):
    w = _world_for(tmp_path, monkeypatch, _frames(quotes, exit_chain=exit_chain), _plan(("E1", "AAA", ENTRY, EXIT)),
                   {"E1": 6.0})
    _take(w, monkeypatch, ("E1",))
    _drive_ok(w, tmp_path / "out")
    row = w.exit_frames[0].iloc[0]
    assert row["rung"] == "exit_unquoted_worst_case" and float(row["exit_value"]) == 0.0
    assert bool(row["excluded_rung3"]) is True and bool(row["excluded_unpriceable"]) is False
    assert pd.isna(row["proceeds_F"])
    # (0 - 3.5284) * 100 * 28
    assert float(row["pnl_dollars"]) == pytest.approx(-9879.52, abs=1e-6)
    # the ladder's mid view is also the worst case: (0 - 3.52) * 100 * 28
    assert float(row["exit_value_mid"]) == 0.0
    assert float(row["pnl_dollars_mid"]) == pytest.approx(-9856.0, abs=1e-6)


# ---------------------------------------------------------------------------
# e. F-unpriceable but not rung 3: one exit leg with bid 0 and ask 0 is ladder rung 2
# ---------------------------------------------------------------------------


def test_an_unpriceable_leg_is_a_worst_case_for_f_and_keeps_the_mid_value(tmp_path, monkeypatch):
    # The 84 put is a long leg; its mid is 0, so the mid exit is 6.10 - 0.10 = 6.00.
    quotes = _exit_quotes(overrides={("P", 84.0): (0.0, 0.0)})
    w = _world_for(tmp_path, monkeypatch, _frames(quotes), _plan(("E1", "AAA", ENTRY, EXIT)), {"E1": 6.0})
    _take(w, monkeypatch, ("E1",))
    _drive_ok(w, tmp_path / "out")
    row = w.exit_frames[0].iloc[0]
    assert row["rung"] == "exit_unquoted_worst_case" and float(row["exit_value"]) == 0.0
    assert bool(row["excluded_unpriceable"]) is True and bool(row["excluded_rung3"]) is False
    assert row["rung_ladder"] == "rung2"
    assert float(row["exit_value_mid"]) == pytest.approx(6.00, abs=1e-9)
    # (6.00 - 3.52) * 100 * 28
    assert float(row["pnl_dollars_mid"]) == pytest.approx(6944.0, abs=1e-6)


# ---------------------------------------------------------------------------
# f. negative proceeds are kept, not floored
# ---------------------------------------------------------------------------


def test_negative_exit_proceeds_are_kept(tmp_path, monkeypatch):
    # Longs (2 x 100, 116, 84) at mid 0.10 each: 0.40. Shorts (104, 108, 96, 92) at 5.00 + 8.50 + 1.00 + 0.50 = 15.00.
    # Model A: -14.60 - 0.21 * 0.005 * 8 = -14.6084.
    mids = {**EXIT_PUT_MIDS, 100.0: 0.10, 116.0: 0.10, 84.0: 0.10}
    w = _world_for(tmp_path, monkeypatch, _frames(_exit_quotes(mids)), _plan(("E1", "AAA", ENTRY, EXIT)), {"E1": 6.0})
    _take(w, monkeypatch, ("E1",))
    _drive_ok(w, tmp_path / "out")
    row = w.exit_frames[0].iloc[0]
    assert float(row["exit_value"]) == pytest.approx(-14.6084, abs=1e-9)
    assert bool(row["exit_negative"]) is True
    # (-14.6084 - 3.5284) * 100 * 28
    assert float(row["pnl_dollars"]) == pytest.approx(-50783.04, abs=1e-6)


# ---------------------------------------------------------------------------
# g. two quarters: the taken order changes nothing, and a quarter is loaded only when it has a taken id
# ---------------------------------------------------------------------------


def test_the_taken_order_changes_nothing_and_the_quarters_keep_their_rows(tmp_path, monkeypatch):
    preds = {eid: 6.0 for eid in tfr.IDS}
    frames = {}
    for name, ids in (("sorted", ("E1", "E2", "E3", "E4")), ("reversed", ("E4", "E3", "E2", "E1"))):
        sub = tmp_path / name
        sub.mkdir()
        w = _world_for(sub, monkeypatch, tfr._frames(), tfr.PLAN, preds)
        _take(w, monkeypatch, ids)
        _drive_ok(w, sub / "out")
        assert w.passed == [("E1", "E2", "E3", "E4")]
        frames[name] = w.exit_frames[0]
    assert list(frames["sorted"]["event_id"]) == ["E1", "E2", "E3", "E4"]  # 2024Q1 first, then 2025Q1
    for name in ("sorted", "reversed"):
        assert not frames[name]["exit_value_mid"].isna().any()
    pd.testing.assert_frame_equal(frames["sorted"], frames["reversed"])


def test_taking_one_quarter_loads_only_that_quarter_again_and_counts_its_coverage_once(tmp_path, monkeypatch, capsys):
    w = _world_for(tmp_path, monkeypatch, tfr._frames(), tfr.PLAN, {eid: 6.0 for eid in tfr.IDS})
    _take(w, monkeypatch, ("E3",))
    _drive_ok(w, tmp_path / "out")
    later = {(t, pd.Timestamp(d)) for t in ("AAA", "BBB") for d in ("2025-02-05", "2025-02-08")}
    assert len(w.index_calls) == 3  # entry: 2024Q1, 2025Q1; exit: 2025Q1 only
    assert w.index_calls[1] == later and w.index_calls[2] == later
    reads = w.calls[w.mark:]
    assert reads and not any((pd.to_datetime(c["obs_date"]) == pd.Timestamp("2024-02-08")).any() for c in reads)
    assert capsys.readouterr().err.count("[stage_b_entry] entry coverage") == 1
    coverage = w.fills[0].run.pricing.fills.quotes.coverage
    assert sum(1 for c in coverage if (c["point"] == "entry").any()) == 2  # one entry item per loaded entry quarter


# ---------------------------------------------------------------------------
# h. a late failure on the exit pass's second quarter: typed, nothing new published, sources closed
# ---------------------------------------------------------------------------


def test_a_late_exit_chain_failure_is_typed_and_publishes_nothing_new(tmp_path, monkeypatch):
    # Chain index calls 1 and 2 are the entry's two quarters; 3 and 4 are the exit pass's, so call 4 is the second.
    w = _world_for(tmp_path, monkeypatch, tfr._frames(), tfr.PLAN, {eid: 6.0 for eid in tfr.IDS}, fail_at=4)
    _take(w, monkeypatch, tuple(tfr.IDS))
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "chain_unreadable"
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    assert w.exit_frames == [] and w.closed == [True]
