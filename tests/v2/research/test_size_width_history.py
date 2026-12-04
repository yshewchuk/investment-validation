"""EXP-189 #3472: the sweep histories kept in scratch (experiments/size_width_history.py).

The windowed decision is checked against the full-history decision computed from the same frames, with the real
size_pnl_shortvol.decide: that full history is the oracle, so no expected value here comes from the windowing code.
"""
import gc
import tempfile
import weakref

import numpy as np
import pandas as pd
import pytest

from engine.pnl_sim import WINDOW_MONTHS
from engine.v2.ops.errors import OpsError
from experiments import size_pnl_shortvol as sv
from experiments import size_width_fallback
from experiments import size_width_history as history
from experiments import size_width_spool as spool_mod
from experiments.size_pnl_pool import build_pool
from experiments.size_width_band import PHIS
from experiments.size_width_deviation import DeviationSweep, decline_table
from experiments.size_width_sweep import Sweep
from tests.v2.research.test_size_pnl_shortvol import _tables, scored_frame, scored_row
from tests.v2.research.test_size_width_deviation import JUNE, _cur
from tests.v2.research.test_size_width_sweep import DRAW, NAME, _small_window, _two_months

MONTHS = 14
ZERO_MONTH = 6   # a zero-row frame in the middle
UNDET_MONTH = 9  # three undetermined rows with a reason


def _one(eid, date, value=0.0):
    """A one-row scored frame for ``date``."""
    return pd.DataFrame([{"event_id": eid, "event_date": pd.Timestamp(date), "structure": sv.NAMES[0], "width": 0.04,
                          "entry_cost": 2.0, "rel_spread": 0.05, "mcap_usd": 2e10, "exp_pnl_sim": value,
                          "status": "scored", "reason": None, "alpha": 0.5}], columns=sv.SCORE_COLS)


def _monthly_frames():
    """14 monthly frames of 30 scored rows (seeded exp_pnl_sim), the zero-row frame in the middle, undetermined rows in one month."""
    rng = np.random.default_rng(3472)
    out = []
    for m in range(MONTHS):
        if m == ZERO_MONTH:
            out.append(pd.DataFrame(columns=sv.SCORE_COLS))
            continue
        start = pd.Timestamp("2024-01-01") + pd.DateOffset(months=m)
        rows = []
        for i in range(30):
            value, status, reason = float(rng.normal()), "scored", None
            if m == UNDET_MONTH and i < 3:
                value, status, reason = np.nan, "undetermined", "unsimulable"
            rows.append({"event_id": f"m{m:02d}-{i:02d}", "event_date": start + pd.Timedelta(days=i % 27),
                         "structure": sv.NAMES[0], "width": 0.04, "entry_cost": 2.0, "rel_spread": 0.05,
                         "mcap_usd": 2e10, "exp_pnl_sim": value, "status": status, "reason": reason, "alpha": 0.5})
        out.append(pd.DataFrame(rows, columns=sv.SCORE_COLS))
    return out


def test_the_windowed_decision_equals_the_full_history_decision_for_every_month():
    frames = _monthly_frames()
    log = history.FrameLog(spool_mod.Spool())
    late_mixed = False
    for m, frame in enumerate(frames):
        log.append(frame)
        since = history.window_start(frame)
        windowed = sv.decide(pd.concat(log.recent(since), ignore_index=True))
        full = sv.decide(pd.concat(frames[: m + 1], ignore_index=True))
        ids = set(frame["event_id"])
        got = windowed[windowed["event_id"].isin(ids)].reset_index(drop=True)
        want = full[full["event_id"].isin(ids)].reset_index(drop=True)
        pd.testing.assert_frame_equal(got, want)
        if m >= 8 and {"taken", "not_taken"} <= set(got["status"]) and got["cutoff"].notna().any():
            late_mixed = True
    assert late_mixed
    assert len(log.recent(history.window_start(frames[-1]))) < len(log)


def test_a_full_history_decide_as_the_t8_report_runs_it_matches_each_months_windowed_decision():
    frames = _monthly_frames()
    report = sv.decide(pd.concat(frames, ignore_index=True))  # all months, as size_width_deviation.decline_table runs it
    log = history.FrameLog(spool_mod.Spool())
    late_mixed = False
    for m, frame in enumerate(frames):
        log.append(frame)
        if not len(frame):
            continue
        since = history.window_start(frame)
        windowed = sv.decide(pd.concat(log.recent(since), ignore_index=True))
        ids = set(frame["event_id"])
        got = windowed[windowed["event_id"].isin(ids)].reset_index(drop=True)
        want = report[report["event_id"].isin(ids)].reset_index(drop=True)
        # check_dtype=False: the all-months concat also holds the later zero-row frame (object columns),
        # which this month's window does not contain yet, so event_id's dtype can differ; values are what's compared.
        pd.testing.assert_frame_equal(got, want, check_dtype=False)
        if m >= 8 and {"taken", "not_taken"} <= set(want["status"]):
            late_mixed = True
    assert late_mixed


def test_a_month_exactly_window_months_back_is_kept_and_one_more_is_dropped():
    assert WINDOW_MONTHS == 6
    log = history.FrameLog(spool_mod.Spool())
    log.append(_one("one_more_back", "2023-12-15"))  # WINDOW_MONTHS + 1 before the month below
    log.append(_one("exactly_back", "2024-01-15"))   # WINDOW_MONTHS before it
    log.append(pd.DataFrame(columns=sv.SCORE_COLS))  # a zero-row frame is always kept
    log.append(_one("day_before", "2023-12-31"))     # one day before the boundary: dropped
    log.append(_one("on_boundary", "2024-01-01"))    # newest == since: kept
    now = _one("now", "2024-07-10")
    log.append(now)
    since = history.window_start(now)
    assert since == pd.Timestamp("2024-01-01")
    kept = [f["event_id"].iloc[0] if len(f) else None for f in log.recent(since)]
    assert kept == ["exactly_back", None, "on_boundary", "now"]


def test_a_spooled_frame_leaves_memory_and_reads_back_equal():
    spool = spool_mod.Spool()
    log, rows = history.FrameLog(spool), history.RecordLog(spool)
    frame = _one("a", "2024-03-05", value=1.5)
    expected = _one("a", "2024-03-05", value=1.5)
    ref = weakref.ref(frame)
    before = spool.bytes
    log.append(frame)
    assert spool.bytes > before
    before = spool.bytes
    rows.extend([{"event_id": "a", "k": 1.0}, {"event_id": "b", "k": 2.0}])
    assert spool.bytes > before
    del frame
    gc.collect()
    assert ref() is None
    assert len(log) == 1
    pd.testing.assert_frame_equal(log[0], expected)
    pd.testing.assert_frame_equal(log[-1], expected)
    back = list(log)
    assert len(back) == 1
    pd.testing.assert_frame_equal(back[0], expected)
    assert [f.dtypes.to_dict() for f in log.recent(None)] == [expected.dtypes.to_dict()]
    assert len(rows) == 2 and list(rows) == [{"event_id": "a", "k": 1.0}, {"event_id": "b", "k": 2.0}]


def test_the_decline_table_reads_a_spooled_history():
    prior = [scored_row(f"P{i}", pnl=i / 100.0, date="2024-01-15", name=NAME) for i in range(120)]
    now = [_cur("t1"), _cur("t2"), _cur("b1", pnl=-100.0),
           _cur("c1", status="undetermined", reason="ladder_too_coarse"),
           _cur("c2", status="undetermined", reason="ladder_too_coarse"),
           _cur("s1", status="undetermined", reason="structure_unresolved")]
    sweep = Sweep()
    log = history.FrameLog(sweep.spool)
    log.append(scored_frame(*prior))
    log.append(scored_frame(*now))
    sweep.scored[(NAME, 1.0)] = log
    rows = decline_table(sweep, {"jun": JUNE})
    cell = {r["reason"]: r for r in rows if r["structure"] == NAME and r["tier"] == "ge_10B"}
    assert {k: v["n"] for k, v in cell.items()} == {"taken": 2, "below_cutoff": 1, "ladder_too_coarse": 2,
                                                    "structure_unresolved": 1}


def test_a_record_log_is_an_append_only_list_of_dicts_with_no_hash():
    spool = spool_mod.Spool()
    rows = history.RecordLog(spool)
    assert rows == [] and len(rows) == 0
    before = spool.bytes
    rows.extend([])
    assert spool.bytes == before and rows == []
    rows += [{"x": 1}]
    assert isinstance(rows, history.RecordLog)
    assert list(rows) == [{"x": 1}] and len(rows) == 1 and rows == [{"x": 1}]
    rows.extend(iter([{"x": 2}, {"x": 3}]))
    assert list(rows) == [{"x": 1}, {"x": 2}, {"x": 3}] and len(rows) == 3
    with pytest.raises(TypeError):
        hash(rows)


def test_a_frame_log_returns_frames_in_append_order_and_negative_indexes():
    log = history.FrameLog(spool_mod.Spool())
    for eid, date in (("a", "2024-01-03"), ("b", "2024-02-03"), ("c", "2024-03-03")):
        log.append(_one(eid, date))
    assert [f["event_id"].iloc[0] for f in log] == ["a", "b", "c"]
    assert log[-2]["event_id"].iloc[0] == "b" and log[0]["event_id"].iloc[0] == "a"
    assert [f["event_id"].iloc[0] for f in log.recent(pd.Timestamp("2024-02-01"))] == ["b", "c"]
    assert len(log.recent(None)) == 3


def test_a_real_sweep_keeps_its_histories_in_scratch(monkeypatch):
    _small_window(monkeypatch)
    pool = build_pool(*_tables(), floor=None)
    chunk, prior, cur, sessions = _two_months()
    sweep = Sweep()
    sweep.add_month(chunk, prior, pool, output=False, sessions=sessions, draws=DRAW)
    assert isinstance(sweep.scored[(NAME, 1.0)], history.FrameLog)
    sweep.add_month(chunk, cur, pool, output=True, sessions=sessions, draws=DRAW)
    for store in (sweep.scored, sweep.taken, sweep.declined_frames):
        assert isinstance(store[(NAME, 1.0)], history.FrameLog)


def test_the_deviation_sweep_keeps_its_rows_in_scratch():
    sweep = DeviationSweep()
    assert isinstance(sweep.deviation, history.RecordLog)
    assert sweep.deviation == []


def test_the_fallback_sweep_keeps_its_trials_in_scratch(monkeypatch):
    monkeypatch.setattr(size_width_fallback, "frozen_bands", lambda *a, **kw: None)
    monkeypatch.setattr(size_width_fallback, "band_range", lambda *a, **kw: None)
    fb = size_width_fallback.FallbackSweep(dict.fromkeys(sv.NAMES, 1.0), None, None, PHIS[0])
    assert isinstance(fb.trials, history.RecordLog)
    assert fb.trials == []


def test_a_scratch_write_failure_during_add_month_refuses(monkeypatch):
    pool = build_pool(*_tables(), floor=None)
    chunk, prior, _cur, sessions = _two_months()
    sweep = Sweep()

    def no_scratch(*args, **kwargs):
        raise OSError("no scratch file")
    monkeypatch.setattr(tempfile, "TemporaryFile", no_scratch)
    with pytest.raises(OpsError) as caught:
        sweep.add_month(chunk, prior, pool, output=False, sessions=sessions, draws=DRAW)
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "scratch_unavailable"
