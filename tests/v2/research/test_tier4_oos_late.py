"""W0b part 3a: late-printing label counts, end to end through tier4.main, plus direct unit tests of tier4_oos_late.

Expected values are hand-written literals derived from fixture dates, never computed by the module under test.

A training row is late for a fold event when its label print is on or after that event's entry close (equality counts).
Prints: size uses the calendar (first_post_print over the session candidates); crush uses the ticker's own next daily row.

Calendar = the set of daily_market dates only (no weekend logic). Base events add 2014-06-01 and 2014-06-02; each stored March 1 (AMC)
adds that day and the next. Around the 2017 March fold the daily dates are:
  2017-02-23  only GAP23 (test_crush_post_row_is_the_label_print_not_the_calendar)
  2017-02-24, 02-27, 02-28  neutral ticker CAL, plus the extra tickers' own rows
  2017-03-01  EVT2017 (AMC) and BMO17 (BMO) rows
  2017-03-02  EVT2017's next day
02-25 and 02-26 are not calendar days, so 02-24 is followed by 02-27 directly.

The 2017 March fold has two events:
  EVT2017  AMC on 03-01: entry close 03-01 (AMC: the event day's own close).
  BMO17    BMO on 03-01: entry close 02-28 (BMO: the trading day before 03-01).
"""
import pandas as pd
from engine.models.training import iv_crush, size_model
from engine.v2.research._pricing import TradingCalendar
from experiments import tier4_oos_check as tier4
from experiments import tier4_oos_late as late
from tests.v2.research.test_tier4_oos_check import (  # noqa: F401  (models and stub_registry are autouse fixtures)
    _Mean, _argv, _clean_rows, _daily, _earnings, _forecast, _panel, _pred, _receipt, _snapshot, models, stub_registry,
)

PRODUCERS = ("pred_abs_move", "pred_iv_crush_30")
YEARS = range(2015, 2026)
T = pd.Timestamp

NO_LATE_FOLD = {"late_train_rows_min": 0, "late_train_rows_max": 0, "late_events_min": 0, "late_events_max": 0,
                "events": 1, "events_unknown_session": 0, "events_no_entry_close": 0}
QUIET_YEAR = {**NO_LATE_FOLD, "folds": 1, "folds_with_late": 0}
# Two training rows print on 02-28 (BMO28 and AMC27); one event (BMO17, entry 02-28) is late. EVT2017 (entry 03-01) is not.
BOUNDARY_FOLD = {"late_train_rows_min": 2, "late_train_rows_max": 2, "late_events_min": 1, "late_events_max": 1,
                 "events": 2, "events_unknown_session": 0, "events_no_entry_close": 0}


def _calendar():
    """Neutral ticker CAL defines the trading days 2017-02-24, 02-27 and 02-28."""
    return [_daily("CAL", T(day), 100.0) for day in ("2017-02-24", "2017-02-27", "2017-02-28")]


def _bmo17(pred):
    """BMO on 2017-03-01: entry close 02-28. Daily: 02-28 (pre, iv30 100), 03-01 (post, iv30 150) => crush +50, print 03-01."""
    row = _forecast("BMO17", T("2017-03-01"), pred, T("2017-03-01"))
    return row, [_earnings("BMO17", T("2017-03-01"), "BMO")], [_daily("BMO17", T("2017-02-28"), 100.0), _daily("BMO17", T("2017-03-01"), 150.0)]


def _snapshot_2017(tmp_path, *, over=None, bmo_pred=None, rows=(), panel=(), events=(), daily=(), skip=()):
    """Clean 2015-2025 fixture plus BMO17 in the 2017 fold. `rows` are extra stored rows; `skip` drops those tickers' own
    earnings and daily rows (the caller supplies them in `events` / `daily`)."""
    row, bmo_events, bmo_daily = _bmo17(_pred(2) if bmo_pred is None else bmo_pred)
    return _snapshot(tmp_path, _clean_rows(over) + [row, *rows], skip=("BMO17", *skip), extra_panel=panel,
                     extra_events=[*bmo_events, *events], extra_daily=[*_calendar(), *bmo_daily, *daily])


def _training_2017():
    """Three training rows dated before the 2017 fold, complete features, size label 4 and crush from their own daily pairs.
    BMO27 (BMO 02-27): pre 02-24 (100), post 02-27 (90): prints 02-27 for both producers.
    BMO28 (BMO 02-28): pre 02-27 (100), post 02-28 (90): prints 02-28.
    AMC27 (AMC 02-27): pre 02-27 (100), post 02-28 (150): size prints 02-28 (next calendar day); crush prints 02-28 (next own row)."""
    panel = [_panel("BMO27", T("2017-02-27"), 4.0), _panel("BMO28", T("2017-02-28"), 4.0), _panel("AMC27", T("2017-02-27"), 4.0)]
    events = [_earnings("BMO27", T("2017-02-27"), "BMO"), _earnings("BMO28", T("2017-02-28"), "BMO"), _earnings("AMC27", T("2017-02-27"), "AMC")]
    daily = [_daily("BMO27", T("2017-02-24"), 100.0), _daily("BMO27", T("2017-02-27"), 90.0),
             _daily("BMO28", T("2017-02-27"), 100.0), _daily("BMO28", T("2017-02-28"), 90.0),
             _daily("AMC27", T("2017-02-27"), 100.0), _daily("AMC27", T("2017-02-28"), 150.0)]
    return panel, events, daily


def _fold(doc, p, start="2017-03-01"):
    (fold,) = [f for f in doc["refit"][p]["folds"] if f["fold_start"] == start]
    return fold


def test_clean_fixture_has_no_late_labels(tmp_path, capsys):
    # Training rows of each March fold are the 2014-06-02 base and earlier March 1 events (prints 2014-06-02 .. 2016-03-02),
    # all before any later March 1 entry close, so no fold has a late row.
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 3
    err = capsys.readouterr().err
    assert "pred_abs_move late labels (caveat, not a failure): none" in err
    assert "pred_iv_crush_30 late labels (caveat, not a failure): none" in err
    doc = _receipt(tmp_path)
    for p in PRODUCERS:
        assert len(doc["refit"][p]["folds"]) == 11
        for fold in doc["refit"][p]["folds"]:
            assert fold["rows"] == 1
            assert fold["late_labels"] == NO_LATE_FOLD
        assert doc["refit"][p]["late_labels_by_year"] == {str(y): QUIET_YEAR for y in YEARS}


def test_boundary_equality_and_pre_entry_prints(tmp_path, capsys):
    # BMO27 prints 02-27 (before entry 02-28: not late). BMO28 prints 02-28 == entry (late). AMC27 prints 02-28 (late).
    # Only BMO17 (entry 02-28) is affected. EVT2017 (entry 03-01) has no training print on or after 03-01.
    # The extra rows change the stub means, so the 2017 fold mismatches and the run ends exit 1 with the receipt still carrying the counts.
    panel, events, daily = _training_2017()
    snap = _snapshot_2017(tmp_path, panel=panel, events=events, daily=daily)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert doc["failure"]["reason"] == "refit_mismatch"
    err = capsys.readouterr().err
    for p in PRODUCERS:
        fold = _fold(doc, p)
        assert fold["rows"] == 2 and fold["late_labels"] == BOUNDARY_FOLD
        assert f"{p} late labels (caveat, not a failure) year 2017: train rows 2..2, events 1..1" in err
        by_year = doc["refit"][p]["late_labels_by_year"]
        # Per-year sums of the single 2017 fold, which has one late fold.
        assert by_year["2017"] == {**BOUNDARY_FOLD, "folds": 1, "folds_with_late": 1}
        # Every other year: no late rows, one event, one fold.
        assert all(by_year[str(y)] == QUIET_YEAR for y in YEARS if y != 2017)


def test_training_row_without_a_session_counts_in_max_only(tmp_path):
    # NOSESS has no earnings_events row: its size candidates are BMO (prints 02-27) and AMC (prints 02-28), so lo 02-27, hi 02-28.
    # Max: hi 02-28 >= BMO17's entry 02-28, counted. Min: lo 02-27 < the largest entry-hi 02-28, not counted.
    # Crush labels come from earnings_events (dropna on session), so NOSESS is not a crush training row.
    snap = _snapshot_2017(tmp_path, panel=[_panel("NOSESS", T("2017-02-27"), 4.0)])
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert _fold(doc, "pred_abs_move")["late_labels"] == {
        "late_train_rows_min": 0, "late_train_rows_max": 1, "late_events_min": 0, "late_events_max": 1,
        "events": 2, "events_unknown_session": 0, "events_no_entry_close": 0}
    assert _fold(doc, "pred_iv_crush_30")["late_labels"] == {
        "late_train_rows_min": 0, "late_train_rows_max": 0, "late_events_min": 0, "late_events_max": 0,
        "events": 2, "events_unknown_session": 0, "events_no_entry_close": 0}


def test_unknown_session_fold_event_widens_events_max(tmp_path):
    # UNK17 (2017-03-01, session NULL): candidates AMC (entry 03-01) and BMO (entry 02-28), so entry_lo 02-28, entry_hi 03-01, unknown.
    # BMO28 prints 02-28 for both producers. Train min and max: entry_hi min is 02-28 (BMO17), and BMO28's print is on it: 1 each.
    # Events min: only BMO17 has entry_hi <= 02-28 (UNK17's entry_hi is 03-01): 1.
    # Events max: BMO17 and UNK17 both have entry_lo 02-28 <= 02-28: 2. Without UNK17 it would be 1, so the unknown event widens the max only.
    unk = _forecast("UNK17", T("2017-03-01"), _pred(2), T("2017-03-01"))
    panel = [_panel("BMO28", T("2017-02-28"), 4.0)]
    events = [_earnings("BMO28", T("2017-02-28"), "BMO"), _earnings("UNK17", T("2017-03-01"), None)]
    daily = [_daily("BMO28", T("2017-02-27"), 100.0), _daily("BMO28", T("2017-02-28"), 90.0),
             _daily("UNK17", T("2017-02-28"), 100.0), _daily("UNK17", T("2017-03-01"), 150.0)]
    snap = _snapshot_2017(tmp_path, rows=[unk], panel=panel, events=events, daily=daily, skip=("UNK17",))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    expected = {"late_train_rows_min": 1, "late_train_rows_max": 1, "late_events_min": 1, "late_events_max": 2,
                "events": 3, "events_unknown_session": 1, "events_no_entry_close": 0}
    for p in PRODUCERS:
        fold = _fold(doc, p)
        assert fold["rows"] == 3
        assert fold["late_labels"] == expected


def test_crush_post_row_is_the_label_print_not_the_calendar(tmp_path):
    # GAP23 (AMC 02-23): its own next daily row is 02-28 (a 5-day gap, within MAX_GAP_DAYS), so the crush print is 02-28, equal to BMO17's entry: late.
    # The calendar's next trading day after 02-23 is 02-24 (CAL), before entry, so the size print is 02-24: not late.
    # Expected: crush 1 late training row, abs-move 0.
    panel = [_panel("GAP23", T("2017-02-23"), 4.0)]
    events = [_earnings("GAP23", T("2017-02-23"), "AMC")]
    daily = [_daily("GAP23", T("2017-02-23"), 100.0), _daily("GAP23", T("2017-02-28"), 150.0)]
    snap = _snapshot_2017(tmp_path, panel=panel, events=events, daily=daily)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert _fold(doc, "pred_iv_crush_30")["late_labels"] == {
        "late_train_rows_min": 1, "late_train_rows_max": 1, "late_events_min": 1, "late_events_max": 1,
        "events": 2, "events_unknown_session": 0, "events_no_entry_close": 0}
    assert _fold(doc, "pred_abs_move")["late_labels"] == {
        "late_train_rows_min": 0, "late_train_rows_max": 0, "late_events_min": 0, "late_events_max": 0,
        "events": 2, "events_unknown_session": 0, "events_no_entry_close": 0}


def test_late_labels_never_fail_the_run(tmp_path, capsys, monkeypatch):
    # Constant fits, and every stored forecast in every year equals its producer's constant (size 4, crush -10), so the training
    # extras cannot change any prediction. Every fold matches, and the run stays exit 3 despite late labels in the 2017 fold.
    monkeypatch.setattr(size_model, "fit", lambda X, y, seed: _Mean(4.0))
    monkeypatch.setattr(iv_crush, "fit", lambda X, y, seed: _Mean(-10.0))
    constant = {"pred_abs_move": 4.0, "pred_iv_crush_30": -10.0}
    panel, events, daily = _training_2017()
    snap = _snapshot_2017(tmp_path, over={y: constant for y in YEARS}, bmo_pred=constant, panel=panel, events=events, daily=daily)
    assert tier4.main(_argv(tmp_path, snap)) == 3
    err = capsys.readouterr().err
    doc = _receipt(tmp_path)
    assert doc["status"] == "incomplete" and doc["failure"] is None
    for p in PRODUCERS:
        assert doc["refit"][p]["mismatches"] == 0 and doc["refit"][p]["failed_years"] == []
        assert _fold(doc, p)["late_labels"] == BOUNDARY_FOLD
        assert doc["refit"][p]["late_labels_by_year"]["2017"] == {**BOUNDARY_FOLD, "folds": 1, "folds_with_late": 1}
        assert f"{p} late labels (caveat, not a failure) year 2017: train rows 2..2, events 1..1" in err


def test_fold_counts_empty_training_set_counts_nothing():
    no_prints = pd.Series([], dtype="datetime64[ns]")
    entries = pd.Series(pd.to_datetime(["2017-03-01"]))
    # No training rows: every late_train_* and late_events_* count is 0. The one event has a known session and an entry close.
    assert late.fold_counts(no_prints, no_prints, entries, entries, pd.Series([False])) == {
        "late_train_rows_min": 0, "late_train_rows_max": 0, "late_events_min": 0, "late_events_max": 0,
        "events": 1, "events_unknown_session": 0, "events_no_entry_close": 0}


def test_fold_counts_nat_entry_is_no_entry_close_and_never_late():
    prints = pd.Series(pd.to_datetime(["2017-02-28"]))
    entry_lo = pd.Series(pd.to_datetime(["2017-02-28", pd.NaT]))
    entry_hi = pd.Series(pd.to_datetime(["2017-02-28", pd.NaT]))
    # Event 0 (entry 02-28) is late for the 02-28 print: equality counts, so 1 in every late_* count.
    # Event 1 has no entry close: it counts in events_no_entry_close only, since NaT comparisons are False.
    assert late.fold_counts(prints, prints, entry_lo, entry_hi, pd.Series([False, False])) == {
        "late_train_rows_min": 1, "late_train_rows_max": 1, "late_events_min": 1, "late_events_max": 1,
        "events": 2, "events_unknown_session": 0, "events_no_entry_close": 1}


def test_bounds_with_no_earlier_trading_day_is_nat():
    # The calendar starts on the event day. A BMO print has no earlier close, so the pre-print lookup fails and both bounds are NaT.
    cal = TradingCalendar(pd.to_datetime(["2017-02-27", "2017-02-28", "2017-03-01"]))
    events = pd.DataFrame({"ticker": ["X"], "event_date": pd.to_datetime(["2017-02-27"]), "session": ["BMO"]})
    keys = pd.DataFrame({"ticker": ["X"], "day": pd.to_datetime(["2017-02-27"])})
    lo, hi, unknown = late.bounds(keys, events, cal, "last_pre_print")
    assert pd.isna(lo.iloc[0]) and pd.isna(hi.iloc[0])
    assert not unknown.iloc[0]


def test_bounds_with_no_later_trading_day_is_timestamp_max():
    # The calendar ends on the event day. An AMC print has no next close, so the post-print lookup fails and both bounds are Timestamp.max.
    cal = TradingCalendar(pd.to_datetime(["2017-02-27", "2017-02-28"]))
    events = pd.DataFrame({"ticker": ["X"], "event_date": pd.to_datetime(["2017-02-28"]), "session": ["AMC"]})
    keys = pd.DataFrame({"ticker": ["X"], "day": pd.to_datetime(["2017-02-28"])})
    lo, hi, unknown = late.bounds(keys, events, cal, "first_post_print")
    assert lo.iloc[0] == pd.Timestamp.max and hi.iloc[0] == pd.Timestamp.max
    assert not unknown.iloc[0]


def test_by_year_sums_fields_and_counts_folds_by_late_train_rows_max():
    # Literal fold records. 2017 has two folds, listed 09-01 first: A (03-01) has late rows, B (09-01) has late_train_rows_max 0.
    # 2018 has one fold. Every field differs per fold, so a sum, a first-value and a last-value give different results.
    folds = [
        {"fold_start": "2017-09-01", "late_labels": {"late_train_rows_min": 0, "late_train_rows_max": 0, "late_events_min": 4,
                                                     "late_events_max": 6, "events": 7, "events_unknown_session": 3, "events_no_entry_close": 1}},
        {"fold_start": "2017-03-01", "late_labels": {"late_train_rows_min": 0, "late_train_rows_max": 3, "late_events_min": 1,
                                                     "late_events_max": 2, "events": 5, "events_unknown_session": 1, "events_no_entry_close": 2}},
        {"fold_start": "2018-03-01", "late_labels": {"late_train_rows_min": 2, "late_train_rows_max": 5, "late_events_min": 8,
                                                     "late_events_max": 9, "events": 11, "events_unknown_session": 4, "events_no_entry_close": 3}},
    ]
    assert late.by_year(folds) == {
        # 2017 sums: train min 0+0, train max 0+3, events min 4+1, events max 6+2, events 7+5, unknown 3+1, no entry close 1+2.
        "2017": {"late_train_rows_min": 0, "late_train_rows_max": 3, "late_events_min": 5, "late_events_max": 8, "events": 12,
                 "events_unknown_session": 4, "events_no_entry_close": 3, "folds": 2, "folds_with_late": 1},
        # 2018 is the single fold's own values; folds_with_late 1 because its late_train_rows_max 5 is above 0.
        "2018": {"late_train_rows_min": 2, "late_train_rows_max": 5, "late_events_min": 8, "late_events_max": 9, "events": 11,
                 "events_unknown_session": 4, "events_no_entry_close": 3, "folds": 1, "folds_with_late": 1},
    }


def test_fold_counts_each_late_count_uses_its_own_bound():
    # Entry bounds differ, so each late_* count depends on using the right one: train min uses min(entry_hi), train max uses min(entry_lo),
    # events min uses max(print_lo), events max uses max(print_hi). All three events have an unknown session.
    print_lo = pd.Series(pd.to_datetime(["2017-02-28", "2017-03-01", "2017-02-24"]))
    print_hi = pd.Series(pd.to_datetime(["2017-02-28", "2017-03-02", "2017-02-27"]))
    entry_lo = pd.Series(pd.to_datetime(["2017-02-27", "2017-03-02"]))
    entry_hi = pd.Series(pd.to_datetime(["2017-03-01", "2017-03-03"]))
    unknown = pd.Series([True, True])
    assert late.fold_counts(print_lo, print_hi, entry_lo, entry_hi, unknown) == {
        # Train min: only print_lo 03-01 is >= min(entry_hi) 03-01.
        "late_train_rows_min": 1,
        # Train max: all three print_hi values are >= min(entry_lo) 02-27.
        "late_train_rows_max": 3,
        # Events min: only entry_hi 03-01 is <= max(print_lo) 03-01.
        "late_events_min": 1,
        # Events max: both entry_lo values (02-27, 03-02) are <= max(print_hi) 03-02.
        "late_events_max": 2,
        # Two events in the fold.
        "events": 2,
        # Both events have an unknown session.
        "events_unknown_session": 2,
        # Both entry closes are present.
        "events_no_entry_close": 0,
    }
