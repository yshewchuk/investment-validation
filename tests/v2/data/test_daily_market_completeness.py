"""Market-wide daily snapshots must be ordered oldest-first and complete.

Two adjacent failures let an under-filled ORATS market-wide response become the
surviving row for a date: the fetch index was ordered by opaque cache key, and a
full rebuild had no coverage guard before it replaced ``daily_market``. These
tests pin the fetch-time precedence and the pre-writer refusal.
"""
from __future__ import annotations

import gzip
import json

import pandas as pd
import pytest

from engine.data import rebuild, store
from engine.data.normalize import n_daily
from engine.data.validate import validate_daily

DATES = ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
LOW_DATE = "2024-01-03"
TICKERS = [f"T{i:02d}" for i in range(10)]

#: Three names lack the low date, so a full build sees only 7 of 10 — below the
#: 75% floor but above a mere 50% rule.
MISSING_ON_LOW = frozenset(TICKERS[i] for i in (0, 2, 3))


def _write_market_wide(
    root,
    key,
    *,
    fetched_at,
    spot=None,
    trade_date="2024-01-02",
    rows=None,
    endpoint="hist/summaries",
    status=200,
    params=None,
):
    directory = root / "orats" / key[:2]
    directory.mkdir(parents=True, exist_ok=True)
    if rows is None:
        rows = [{"ticker": "AAA", "tradeDate": trade_date, "stockPrice": spot}]
    payload = {"data": rows}
    with gzip.open(directory / f"{key}.body.gz", "wb") as fh:
        fh.write(json.dumps(payload).encode())
    (directory / f"{key}.meta.json").write_text(
        json.dumps(
            {
                "key": key,
                "source": "orats",
                "endpoint": endpoint,
                "params": params if params is not None else {"tradeDate": trade_date},
                "status": status,
                "fetched_at": fetched_at,
            }
        )
    )


def _frame(
    ticker,
    missing_date=None,
    missing_tickers=(),
    invalid_date=None,
    invalid_tickers=(),
):
    dates = [
        day
        for day in DATES
        if not (ticker in missing_tickers and day == missing_date)
    ]
    parsed = pd.to_datetime(dates)
    frame = pd.DataFrame(
        {
            "ticker": ticker,
            "date": parsed.astype("datetime64[ns]"),
            "year": parsed.year.astype("int64"),
            "spot": 100.0,
        }
    )
    if ticker in invalid_tickers and invalid_date is not None:
        frame.loc[frame["date"] == pd.Timestamp(invalid_date), "spot"] = -1.0
    return frame


def _install_daily_source(
    monkeypatch,
    *,
    missing_date=None,
    missing_tickers=(),
    invalid_date=None,
    invalid_tickers=(),
):
    def fake_list_tickers(root=None, *, include_fetch=True):
        return list(TICKERS)

    def fake_normalize_ticker(ticker, **_):
        return (
            _frame(
                ticker,
                missing_date,
                missing_tickers,
                invalid_date,
                invalid_tickers,
            ),
            {"ticker": ticker},
        )

    monkeypatch.setattr(n_daily, "list_tickers", fake_list_tickers)
    monkeypatch.setattr(n_daily, "normalize_ticker", fake_normalize_ticker)


def test_latest_fetched_market_wide_snapshot_wins(tmp_path, monkeypatch):
    """The newer fetch wins; its cache key sorts before the older response."""
    from engine import paths

    root = tmp_path / "fetch"
    monkeypatch.setattr(paths, "RAW_FETCH", root)
    newer_key = "aa" + "1" * 62
    older_key = "zz" + "0" * 62
    assert newer_key < older_key
    _write_market_wide(
        root, older_key, fetched_at="2026-09-01T12:00:00+00:00", spot=20.0
    )
    _write_market_wide(
        root, newer_key, fetched_at="2026-09-02T12:00:00+00:00", spot=10.0
    )

    n_daily.fetch_daily_index.cache_clear()
    try:
        frame, _ = n_daily.normalize_ticker(
            "AAA", summaries_dir=tmp_path / "absent", cores_dir=tmp_path / "absent"
        )
    finally:
        n_daily.fetch_daily_index.cache_clear()

    assert len(frame) == 1
    assert frame["spot"].iloc[0] == pytest.approx(10.0)


def test_latest_fetched_cores_snapshot_sets_market_cap(tmp_path, monkeypatch):
    """A newer market-wide cores fetch wins even when its key sorts first."""
    from engine import paths

    root = tmp_path / "fetch"
    monkeypatch.setattr(paths, "RAW_FETCH", root)
    trade_date = "2024-01-02"
    _write_market_wide(
        root,
        "aa" + "0" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date=trade_date,
        rows=[{"ticker": "AAA", "tradeDate": trade_date, "stockPrice": 100.0}],
    )
    newer_key = "aa" + "1" * 62
    older_key = "zz" + "0" * 62
    assert newer_key < older_key
    _write_market_wide(
        root,
        older_key,
        fetched_at="2026-09-01T12:00:00+00:00",
        trade_date=trade_date,
        rows=[{"ticker": "AAA", "tradeDate": trade_date, "mktCap": 1000}],
        endpoint="hist/cores",
    )
    _write_market_wide(
        root,
        newer_key,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date=trade_date,
        rows=[{"ticker": "AAA", "tradeDate": trade_date, "mktCap": 2000}],
        endpoint="hist/cores",
    )

    n_daily.fetch_daily_index.cache_clear()
    try:
        frame, _ = n_daily.normalize_ticker(
            "AAA", summaries_dir=tmp_path / "absent", cores_dir=tmp_path / "absent"
        )
    finally:
        n_daily.fetch_daily_index.cache_clear()

    expected = 2_000_000_000.0
    assert len(frame) == 1
    assert frame["mcap_usd"].iloc[0] == pytest.approx(expected)


def test_fetch_index_is_compact_and_keeps_row_content_and_fetch_order(
    tmp_path, monkeypatch
):
    """The retained index is columnar, but expands to the original rows."""
    from engine import paths

    root = tmp_path / "fetch"
    monkeypatch.setattr(paths, "RAW_FETCH", root)
    older_rows = [
        {
            "ticker": "AAA",
            "tradeDate": "2024-01-02",
            "stockPrice": 20.0,
            "rVol30": 0.2,
        },
        {"ticker": "AAA", "tradeDate": "2024-01-03", "stockPrice": 21.0},
    ]
    newer_rows = [
        {
            "ticker": "AAA",
            "tradeDate": "2024-01-02",
            "stockPrice": 10.0,
            "impliedMove": 0.1,
        }
    ]
    # The keys sort opposite to fetch time: fetch time, not the key, sets order.
    _write_market_wide(
        root,
        "zz" + "0" * 62,
        fetched_at="2026-09-01T12:00:00+00:00",
        rows=older_rows,
    )
    _write_market_wide(
        root,
        "aa" + "1" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        rows=newer_rows,
    )

    n_daily.fetch_daily_index.cache_clear()
    try:
        index = n_daily.fetch_daily_index()
        summaries = index["AAA"]["summaries"]
        assert isinstance(summaries._columns["stockPrice"], tuple)
        assert summaries._columns["impliedMove"][:2] == (summaries._MISSING,) * 2
        assert not isinstance(summaries, list)
        assert list(summaries) == [
            {"tradeDate": "2024-01-02", "stockPrice": 20.0, "rVol30": 0.2},
            {"tradeDate": "2024-01-03", "stockPrice": 21.0},
            {"tradeDate": "2024-01-02", "stockPrice": 10.0, "impliedMove": 0.1},
        ]
    finally:
        n_daily.fetch_daily_index.cache_clear()


def test_compact_index_preserves_daily_normalization_and_count_behavior(
    tmp_path, monkeypatch
):
    """Rows expanded from the compact index feed both daily consumers unchanged."""
    from engine import paths

    root = tmp_path / "fetch"
    monkeypatch.setattr(paths, "RAW_FETCH", root)
    summaries = [
        {"ticker": "AAA", "tradeDate": "2024-03-01", "stockPrice": 10.0},
        {"ticker": "AAA", "tradeDate": "2024-03-01", "stockPrice": 20.0},
        {"ticker": "AAA", "tradeDate": "2024-03-02", "stockPrice": 0.0},
        # rVol30 first appears in this later row; earlier rows omit it.
        {
            "ticker": "AAA",
            "tradeDate": "2024-03-03",
            "stockPrice": 30.0,
            "rVol30": 0.25,
        },
    ]
    cores = [{"ticker": "AAA", "tradeDate": "2024-03-05", "mktCap": 1000.0}]
    _write_market_wide(
        root,
        "aa" + "0" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-03-01",
        rows=summaries,
    )
    _write_market_wide(
        root,
        "bb" + "1" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-03-05",
        rows=cores,
        endpoint="hist/cores",
    )
    absent = tmp_path / "absent"

    n_daily.fetch_daily_index.cache_clear()
    try:
        index = n_daily.fetch_daily_index()
        compact = index["AAA"]["summaries"]
        assert isinstance(compact._columns["stockPrice"], tuple)
        assert compact._columns["rVol30"][:3] == (compact._MISSING,) * 3
        assert list(compact) == [
            {"tradeDate": "2024-03-01", "stockPrice": 10.0},
            {"tradeDate": "2024-03-01", "stockPrice": 20.0},
            {"tradeDate": "2024-03-02", "stockPrice": 0.0},
            {"tradeDate": "2024-03-03", "stockPrice": 30.0, "rVol30": 0.25},
        ]
        assert list(index["AAA"]["cores"]) == [
            {"tradeDate": "2024-03-05", "mktCap": 1000.0},
        ]
        frame, _ = n_daily.normalize_ticker(
            "AAA", summaries_dir=absent, cores_dir=absent
        )
        counted = n_daily.count_daily_dates(
            "AAA", pd.DataFrame(summaries), lambda: pd.DataFrame(cores)
        )
    finally:
        n_daily.fetch_daily_index.cache_clear()

    expected_present = {
        pd.Timestamp("2024-03-01"),
        pd.Timestamp("2024-03-02"),
        pd.Timestamp("2024-03-03"),
        pd.Timestamp("2024-03-05"),
    }
    expected_counts = {
        pd.Timestamp("2024-03-01"): 1,
        pd.Timestamp("2024-03-03"): 1,
        pd.Timestamp("2024-03-05"): 1,
    }
    assert frame.loc[frame["date"] == pd.Timestamp("2024-03-01"), "spot"].iloc[0] == (
        pytest.approx(20.0)
    )
    assert counted == (expected_present, expected_counts)


def test_low_date_refuses_before_writer_and_preserves_prior_table(tmp_root, monkeypatch):
    prior = pd.DataFrame(
        {
            "ticker": ["OLD"],
            "date": pd.to_datetime(["2024-01-02"]).astype("datetime64[ns]"),
            "year": [2024],
            "spot": [42.0],
        }
    )
    store.write_table(prior, "daily_market")
    before = store.read_table("daily_market")
    before_hash = store.table_stats("daily_market").content_hash

    _install_daily_source(
        monkeypatch, missing_date=LOW_DATE, missing_tickers=MISSING_ON_LOW
    )

    class _WriterMustNotBeConstructed:
        def __init__(self, *args, **kwargs):
            raise AssertionError("writer constructed before the preflight")

    monkeypatch.setattr(store, "PartitionedWriter", _WriterMustNotBeConstructed)

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.build_daily_table()

    error = excinfo.value
    assert error.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert error.date == LOW_DATE
    assert error.count == 7
    assert error.previous_count == 10
    assert error.next_count == 10
    assert error.threshold == pytest.approx(7.5)
    assert error.details["date"] == LOW_DATE
    assert error.details["count"] == 7
    assert error.details["previous_count"] == 10
    assert error.details["next_count"] == 10
    assert error.details["threshold"] == pytest.approx(7.5)
    assert error.details["reason"] == error.reason
    assert LOW_DATE in error.reason
    assert error.reason == (
        "daily_market has 7 rows on 2024-01-03, below 75% of the median "
        "of its adjacent published dates (10 and 10); threshold 7.5"
    )
    assert str(error) == f"{error.code}: {error.reason}"

    pd.testing.assert_frame_equal(store.read_table("daily_market"), before)
    assert store.table_stats("daily_market").content_hash == before_hash


def test_first_date_refuses_against_its_only_neighbour(tmp_root, monkeypatch):
    first = DATES[0]
    _install_daily_source(
        monkeypatch, missing_date=first, missing_tickers=MISSING_ON_LOW
    )

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.build_daily_table()

    error = excinfo.value
    assert error.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert error.date == first
    assert error.count == 7
    assert error.previous_count is None
    assert error.next_count == 10
    assert error.threshold == pytest.approx(7.5)
    assert error.details["previous_count"] is None
    assert error.details["next_count"] == 10
    assert "only adjacent published date (10)" in error.reason


def test_last_date_refuses_against_its_only_neighbour(tmp_root, monkeypatch):
    last = DATES[-1]
    _install_daily_source(
        monkeypatch, missing_date=last, missing_tickers=MISSING_ON_LOW
    )

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.build_daily_table()

    error = excinfo.value
    assert error.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert error.date == last
    assert error.count == 7
    assert error.previous_count == 10
    assert error.next_count is None
    assert error.threshold == pytest.approx(7.5)
    assert error.details["previous_count"] == 10
    assert error.details["next_count"] is None
    assert "only adjacent published date (10)" in error.reason


def test_invalid_rows_on_low_date_are_excluded_before_the_count(
    tmp_root, monkeypatch
):
    rows = pd.concat(
        [
            _frame(ticker, invalid_date=LOW_DATE, invalid_tickers=MISSING_ON_LOW)
            for ticker in TICKERS
        ],
        ignore_index=True,
    )
    low_rows = rows["date"] == pd.Timestamp(LOW_DATE)
    assert low_rows.sum() == len(TICKERS)
    clean, _ = validate_daily(rows)
    assert (clean["date"] == pd.Timestamp(LOW_DATE)).sum() == 7

    _install_daily_source(
        monkeypatch, invalid_date=LOW_DATE, invalid_tickers=MISSING_ON_LOW
    )

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.build_daily_table()

    error = excinfo.value
    assert error.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert error.date == LOW_DATE
    assert error.count == 7
    assert error.threshold == pytest.approx(7.5)


def test_date_whose_raw_rows_all_fail_validation_still_refuses(
    tmp_root, monkeypatch
):
    invalid_day = DATES[2]
    _install_daily_source(
        monkeypatch, invalid_date=invalid_day, invalid_tickers=set(TICKERS)
    )
    monkeypatch.setattr(rebuild, "_market_wide_snapshot_dates", lambda: [])

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.build_daily_table()

    error = excinfo.value
    assert error.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert error.date == invalid_day
    assert error.count == 0
    assert error.previous_count == len(TICKERS)
    assert error.next_count == len(TICKERS)
    assert error.threshold == pytest.approx(7.5)


def test_asymmetric_neighbours_use_their_arithmetic_median(
    tmp_root, monkeypatch
):
    previous_day = pd.Timestamp("2024-02-01")
    centre_day = pd.Timestamp("2024-02-02")
    next_day = pd.Timestamp("2024-02-03")
    tickers = [f"N{i:02d}" for i in range(16)]

    def fake_list_tickers(root=None, *, include_fetch=True):
        return list(tickers)

    def fake_normalize_daily(ticker, cache):
        index = int(ticker[1:])
        days = [next_day]
        if index < 8:
            days.append(previous_day)
        if index < 7:
            days.append(centre_day)
        frame = pd.DataFrame(
            {
                "ticker": ticker,
                "date": pd.to_datetime(days),
                "year": [day.year for day in days],
                "spot": 100.0,
            }
        )
        return frame, {"ticker": ticker}

    monkeypatch.setattr(n_daily, "list_tickers", fake_list_tickers)
    monkeypatch.setattr(rebuild, "_normalize_daily", fake_normalize_daily)
    monkeypatch.setattr(rebuild, "_market_wide_snapshot_dates", lambda: [])

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.build_daily_table()

    error = excinfo.value
    assert error.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert error.date == centre_day.date().isoformat()
    assert error.count == 7
    assert error.previous_count == 8
    assert error.next_count == 16
    assert error.threshold == pytest.approx(9.0)


def test_sample_zero_is_a_full_build_and_refuses_the_gap(tmp_root, monkeypatch):
    _install_daily_source(
        monkeypatch, missing_date=LOW_DATE, missing_tickers=MISSING_ON_LOW
    )

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.build_daily_table(sample=0)

    assert excinfo.value.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert excinfo.value.date == LOW_DATE
    assert excinfo.value.count == 7


def test_the_public_builder_has_no_preflight_switch(tmp_root, monkeypatch):
    """A caller cannot opt out of the guard through the public signature."""
    _install_daily_source(
        monkeypatch, missing_date=LOW_DATE, missing_tickers=MISSING_ON_LOW
    )

    with pytest.raises(
        TypeError,
        match=r"build_daily_table\(\) got an unexpected keyword argument 'preflight'",
    ):
        rebuild.build_daily_table(preflight=False)


def test_empty_market_wide_snapshot_is_a_zero_count_date(tmp_root, monkeypatch):
    from engine import paths

    root = tmp_root / "fetch"
    monkeypatch.setattr(paths, "RAW_FETCH", root)
    _write_market_wide(
        root,
        "aa" + "0" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-01-08",
        rows=[],
    )
    _install_daily_source(monkeypatch)

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.build_daily_table()

    error = excinfo.value
    assert error.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert error.date == "2024-01-08"
    assert error.count == 0
    assert error.previous_count == 10
    assert error.next_count is None
    assert error.threshold == pytest.approx(7.5)


def test_market_wide_candidates_need_success_and_no_ticker(tmp_root, monkeypatch):
    from engine import paths

    root = tmp_root / "fetch"
    monkeypatch.setattr(paths, "RAW_FETCH", root)
    _write_market_wide(
        root,
        "aa" + "0" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-01-08",
    )
    _write_market_wide(
        root,
        "bb" + "1" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-01-09",
        endpoint="hist/cores",
    )
    _write_market_wide(
        root,
        "cc" + "2" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-01-10",
        status=500,
    )
    _write_market_wide(
        root,
        "dd" + "3" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-01-11",
        params={"ticker": "AAA", "tradeDate": "2024-01-11"},
    )
    _write_market_wide(
        root,
        "ee" + "4" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-01-12",
        endpoint="hist/strikes",
    )

    dates = rebuild._market_wide_snapshot_dates()
    assert [pd.Timestamp(day).date().isoformat() for day in dates] == [
        "2024-01-08",
        "2024-01-09",
    ]


@pytest.mark.parametrize("entry_point", ["build_daily_table", "rebuild"])
def test_oversized_metadata_sidecar_refuses_before_the_writer(
    tmp_root, monkeypatch, entry_point
):
    from engine import paths

    root = tmp_root / "fetch"
    monkeypatch.setattr(paths, "RAW_FETCH", root)
    _write_market_wide(
        root,
        "aa" + "0" * 62,
        fetched_at="2026-09-02T12:00:00+00:00",
        trade_date="2024-01-08",
        params={"tradeDate": "2024-01-08", "padding": "x" * (64 * 1024)},
    )

    def _daily_index_must_not_be_read(*args, **kwargs):
        raise AssertionError("daily index read before the preflight refusal")

    def _normalize_must_not_run(ticker, cache):
        return n_daily.fetch_daily_index()

    class _WriterMustNotBeConstructed:
        def __init__(self, *args, **kwargs):
            raise AssertionError("writer constructed before the preflight")

    def _run():
        if entry_point == "build_daily_table":
            rebuild.build_daily_table()
        else:
            rebuild.rebuild(tables=("daily",), finalize=False)

    n_daily.fetch_daily_index.cache_clear()
    monkeypatch.setattr(n_daily, "fetch_daily_index", _daily_index_must_not_be_read)
    monkeypatch.setattr(rebuild, "_normalize_daily", _normalize_must_not_run)
    monkeypatch.setattr(store, "PartitionedWriter", _WriterMustNotBeConstructed)

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        _run()

    error = excinfo.value
    assert error.code == "DAILY_MARKET_METADATA_TOO_LARGE"
    assert "metadata sidecar" in error.reason
    assert "exceeds cap of 65536 bytes" in error.reason


def test_incomplete_daily_preflight_prevents_the_events_builder(
    tmp_root, monkeypatch
):
    from engine import paths

    _install_daily_source(
        monkeypatch, missing_date=LOW_DATE, missing_tickers=MISSING_ON_LOW
    )
    paths.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    paths.SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    paths.MANIFEST.write_text("prior manifest")
    paths.SNAPSHOT_FILE.write_text('{"snapshot": "prior"}')
    called = []
    monkeypatch.setattr(
        rebuild, "build_events_table", lambda *a, **k: called.append("events")
    )

    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        rebuild.rebuild(tables=("events", "daily"), finalize=False)

    assert excinfo.value.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert called == []
    assert paths.MANIFEST.read_text() == "prior manifest"
    assert paths.SNAPSHOT_FILE.read_text() == '{"snapshot": "prior"}'


def test_rebuild_skips_the_guard_when_daily_is_not_selected(
    tmp_root, monkeypatch
):
    _install_daily_source(
        monkeypatch, missing_date=LOW_DATE, missing_tickers=MISSING_ON_LOW
    )

    result = rebuild.rebuild(tables=("securities",), finalize=False)

    assert result.reports["securities"]["rows"] == 0


def test_rebuild_sample_skips_the_guard(tmp_root, monkeypatch):
    _install_daily_source(
        monkeypatch, missing_date=LOW_DATE, missing_tickers=MISSING_ON_LOW
    )

    result = rebuild.rebuild(tables=("daily",), sample=2, finalize=False)

    assert result.reports["daily"]["tickers"] == 2
    assert result.reports["daily"]["rows"] == 7


def test_the_preflight_does_not_quarantine_before_the_write_pass(
    tmp_root, monkeypatch
):
    from engine import paths
    from engine.data import validate

    _install_daily_source(
        monkeypatch, invalid_date=LOW_DATE, invalid_tickers={"T00"}
    )

    calls = []
    real_quarantine = validate.quarantine

    def record_quarantine(source_file, reason, details=None, *, root=None):
        calls.append((source_file, reason, details, root))
        return real_quarantine(source_file, reason, details, root=root)

    monkeypatch.setattr(validate, "quarantine", record_quarantine)

    report = rebuild.build_daily_table()

    # T00's invalid row is excluded from the clean count, so the build still
    # succeeds; only the write pass calls the quarantine helper, exactly once,
    # with a source path. The counting pass passes no source path and adds no call.
    assert report["rows"] == len(TICKERS) * len(DATES) - 1
    assert len(calls) == 1
    assert calls[0][0] == "orats/summaries/T00.json.gz"
    assert calls[0][3] is None
    assert "daily row validation" in calls[0][1]
    assert len(list(paths.QUARANTINE.glob("*.flag.json"))) == 1


def test_complete_full_build_passes(tmp_root, monkeypatch):
    _install_daily_source(monkeypatch)

    report = rebuild.build_daily_table()

    expected = len(TICKERS) * len(DATES)
    assert report["tickers"] == len(TICKERS)
    assert report["skipped"] == 0
    assert report["rows"] == expected
    table = store.read_table("daily_market")
    assert len(table) == expected
    assert set(table["ticker"]) == set(TICKERS)
    assert (table["spot"] > 0).all()
    assert table["spot"].eq(100.0).all()


def test_sample_build_skips_the_guard(tmp_root, monkeypatch):
    """The same low-date fixture is fine when sampling, because it is partial."""
    _install_daily_source(
        monkeypatch, missing_date=LOW_DATE, missing_tickers=MISSING_ON_LOW
    )

    report = rebuild.build_daily_table(sample=2)

    # T00 lacks the low date; T01 has all four.
    assert report["tickers"] == 2
    assert report["rows"] == 7
    table = store.read_table("daily_market")
    assert len(table) == 7
    assert set(table["ticker"]) == {"T00", "T01"}
    assert (table["spot"] > 0).all()
    assert table["spot"].eq(100.0).all()


def test_preflight_accepts_the_exact_75_percent_threshold(monkeypatch):
    """A date at exactly 75% of its neighbours is accepted; one below is refused."""
    previous = pd.Timestamp("2024-02-01")
    centre = pd.Timestamp("2024-02-02")
    following = pd.Timestamp("2024-02-03")
    tickers = [f"N{i:02d}" for i in range(8)]

    def run(present):
        def fake_normalize_daily(ticker, cache):
            index = int(ticker[1:])
            days = [previous, following]
            if index < present:
                days.append(centre)
            frame = pd.DataFrame(
                {
                    "ticker": ticker,
                    "date": pd.to_datetime(days),
                    "year": [day.year for day in days],
                    "spot": 100.0,
                }
            )
            return frame, {"ticker": ticker}

        monkeypatch.setattr(rebuild, "_normalize_daily", fake_normalize_daily)
        monkeypatch.setattr(rebuild, "_market_wide_snapshot_dates", lambda: [])
        return rebuild._preflight_daily_completeness(tickers, None)

    # 6 of 8 is exactly 75% of the neighbours' count, so it is accepted.
    try:
        run(6)
    except rebuild.DailyMarketCompletenessError as exc:
        pytest.fail(f"a date at exactly 75% must be accepted: {exc}")

    # 5 of 8 falls below the same 6.0 threshold, so it is refused.
    with pytest.raises(rebuild.DailyMarketCompletenessError) as excinfo:
        run(5)

    error = excinfo.value
    assert error.code == "DAILY_MARKET_DATE_INCOMPLETE"
    assert error.date == centre.date().isoformat()
    assert error.count == 5
    assert error.previous_count == 8
    assert error.next_count == 8
    assert error.threshold == pytest.approx(6.0)


def test_preflight_skips_a_lone_date_with_no_neighbour(monkeypatch):
    """A single published date has no neighbour, so the guard intentionally skips it."""
    day = pd.Timestamp("2024-02-02")

    def fake_normalize_daily(ticker, cache):
        frame = pd.DataFrame(
            {
                "ticker": ticker,
                "date": pd.to_datetime([day]),
                "year": [day.year],
                "spot": [100.0],
            }
        )
        return frame, {"ticker": ticker}

    monkeypatch.setattr(rebuild, "_normalize_daily", fake_normalize_daily)
    monkeypatch.setattr(rebuild, "_market_wide_snapshot_dates", lambda: [])

    assert rebuild._preflight_daily_completeness(["T00"], None) is None


def _expected_dates_and_counts(ticker, src, cores):
    frame, _ = n_daily.normalize_frames(
        ticker, src.copy(), lambda: cores.copy() if cores is not None else None
    )
    if frame.empty:
        return set(), {}
    present = {pd.Timestamp(day) for day in frame["date"].dropna().unique()}
    clean, _ = validate_daily(frame)
    counts = {
        pd.Timestamp(day): int(n)
        for day, n in clean.groupby("date").size().items()
    }
    return present, counts


def _summary_rows(**overrides):
    row = {
        "tradeDate": "2024-03-01",
        "stockPrice": 100.0,
        "iv30d": 0.3,
        "impliedMove": 0.05,
        "rVol30": 0.2,
    }
    row.update(overrides)
    return row


def test_count_daily_dates_matches_normalized_validated_output():
    src = pd.DataFrame(
        [
            _summary_rows(tradeDate="2024-03-01", stockPrice=10.0),
            # Duplicate trade date: keep="last" decides both value and validity.
            _summary_rows(tradeDate="2024-03-01", stockPrice=20.0),
            # A zero spot survives clipping but fails validation: date stays
            # present with no validated row.
            _summary_rows(tradeDate="2024-03-02", stockPrice=0.0),
            # Malformed dates are dropped before the date set is taken.
            _summary_rows(tradeDate="not-a-date", stockPrice=10.0),
            # FLT_MAX is a missing sentinel, not an invalid price.
            _summary_rows(tradeDate="2024-03-03", stockPrice=1e30),
            # A negative IV is clipped to NaN, which is valid, not rejected.
            _summary_rows(tradeDate="2024-03-04", iv30d=-0.1),
            # Keep-last can also replace a valid row with an invalid one.
            _summary_rows(tradeDate="2024-03-08", stockPrice=10.0),
            _summary_rows(tradeDate="2024-03-08", stockPrice=0.0),
        ]
    )
    cores = pd.DataFrame(
        [
            # Cores-only date with a usable market cap.
            {"tradeDate": "2024-03-05", "mktCap": 1000.0},
            # A zero market cap is not usable, so this date does not join.
            {"tradeDate": "2024-03-06", "mktCap": 0.0},
            # Keep-last: the later invalid market cap removes the date.
            {"tradeDate": "2024-03-07", "mktCap": 1000.0},
            {"tradeDate": "2024-03-07", "mktCap": None},
            # Already present from summaries, so it is not a cores-only date.
            {"tradeDate": "2024-03-01", "mktCap": 1000.0},
        ]
    )

    expected_present = {
        pd.Timestamp("2024-03-01"),
        pd.Timestamp("2024-03-02"),
        pd.Timestamp("2024-03-03"),
        pd.Timestamp("2024-03-04"),
        pd.Timestamp("2024-03-05"),
        pd.Timestamp("2024-03-08"),
    }
    expected_counts = {
        pd.Timestamp("2024-03-01"): 1,
        pd.Timestamp("2024-03-03"): 1,
        pd.Timestamp("2024-03-04"): 1,
        pd.Timestamp("2024-03-05"): 1,
    }

    present, counts = n_daily.count_daily_dates("AAA", src, lambda: cores.copy())
    assert (present, counts) == (expected_present, expected_counts)
    assert (present, counts) == _expected_dates_and_counts("AAA", src, cores)
    assert counts[pd.Timestamp("2024-03-01")] == 1
    assert counts[pd.Timestamp("2024-03-04")] == 1
    assert counts.get(pd.Timestamp("2024-03-02"), 0) == 0
    assert pd.Timestamp("2024-03-08") in present
    assert counts.get(pd.Timestamp("2024-03-08"), 0) == 0


def test_count_daily_dates_ignores_cores_without_market_cap():
    src = pd.DataFrame([_summary_rows(tradeDate="2024-03-01")])
    cores = pd.DataFrame([{"tradeDate": "2024-03-02"}])

    expected = _expected_dates_and_counts("AAA", src, cores)
    assert n_daily.count_daily_dates("AAA", src, lambda: cores.copy()) == expected
    assert expected[0] == {pd.Timestamp("2024-03-01")}


def test_count_daily_dates_handles_empty_and_malformed_summaries():
    empty = pd.DataFrame(columns=["tradeDate", "stockPrice"])
    assert n_daily.count_daily_dates("AAA", empty, lambda: None) == (set(), {})

    no_trade_date = pd.DataFrame([{"stockPrice": 10.0}])
    assert n_daily.count_daily_dates("AAA", no_trade_date, lambda: None) == (set(), {})

    all_bad = pd.DataFrame([_summary_rows(tradeDate="not-a-date")])
    assert n_daily.count_daily_dates("AAA", all_bad, lambda: None) == (set(), {})

    good = pd.DataFrame([_summary_rows(tradeDate="2024-03-01")])
    assert n_daily.count_daily_dates("AAA", good, lambda: None) == (
        {pd.Timestamp("2024-03-01")},
        {pd.Timestamp("2024-03-01"): 1},
    )
