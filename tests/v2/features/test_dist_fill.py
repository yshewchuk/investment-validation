"""dist_fill: fill dist_high/dist_ema for tickers the legacy price block never covered."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.data.features import panel as legacy
from engine.v2.data import reference_catalog
from engine.v2.data import errors
from engine.v2.data.errors import DataError
from engine.v2.data.reference_catalog import ReferenceInput
from engine.v2.data.repository import Repository
from engine.v2.features.dist_fill import FILL_COLUMNS, fill_missing_dist
from engine.v2.features.dist_fill_inputs import (LEGACY_PRICE_COLUMNS, price_history_loader,
                                                 uncovered_tickers)
from engine.v2.ops.catalog import transaction
from engine.v2.ops.price_history_store import capture
from tests.data_scan_support import (catalog_and_store, commit_tables, contract_for,
                                     contract_ref_for, publish_and_inspect)

_IDX = (301, 311, 321)
CAP = 10_000_000  # a generous per-object byte cap for every real price_history read
_SEC = contract_for("securities")
_SEC_REF = contract_ref_for(_SEC)


def _quiet(_line: str) -> None:
    return None


def _prices(n: int = 400, offset: float = 0.0) -> pd.DataFrame:
    k = np.arange(n)
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n),
                         "close_adj": 100.0 + 0.25 * ((k * 37) % 101) + 0.5 * k + offset})


def _events(ticker: str, dates) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame({"ticker": ticker, "date": pd.to_datetime(list(dates)),
                         "move": np.where(np.arange(n) % 2, -1.0, 2.0), "n_prior": np.arange(n) + 8,
                         "ema12_prior_abs_move": np.arange(n) + 30.0,
                         "mean_prior_abs_move": np.arange(n) + 10.0})


def _panel(ticker: str, dates) -> pd.DataFrame:
    frame = pd.DataFrame({"ticker": ticker, "date": pd.to_datetime(list(dates))})
    for column in LEGACY_PRICE_COLUMNS:
        frame[column] = np.nan
    return frame


def _write_px(directory: Path, ticker: str, px: pd.DataFrame) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    frame = px.assign(close_raw=px["close_adj"], high_raw=px["close_adj"])
    frame[["date", "close_adj", "close_raw", "high_raw"]].to_csv(
        directory / f"px_{ticker}.csv", index=False, float_format="%.17g")


def _read_px(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], float_precision="round_trip")


def _oracle(directory: Path, ticker: str, px: pd.DataFrame, dates) -> pd.DataFrame:
    """The legacy builder's features for ``dates`` over ``px`` written under ``directory``."""
    _write_px(directory, ticker, px)
    return legacy.add_runup_features(_events(ticker, dates), px_dir=directory, as_of_column="date")


def _write_tier1(source: Path, ticker: str, frame: pd.DataFrame, *, key: str, fetched_at: str) -> None:
    """A Tier-1 yfinance retrieval whose Adj Close (-> close_adj) is ``frame["close_adj"]``."""
    directory = source / "data" / "raw" / "fetch" / "yfinance" / key[:2]
    directory.mkdir(parents=True, exist_ok=True)
    lines = ["Date,Open,High,Low,Close,Adj Close,Volume"]
    for day, close in zip(frame["date"].dt.strftime("%Y-%m-%d"), frame["close_adj"]):
        value = float(close)
        lines.append(f"{day},{value!r},{value!r},{value!r},{value!r},{value!r},1000")
    body = gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0)
    (directory / f"{key}.body.gz").write_bytes(body)
    (directory / f"{key}.meta.json").write_text(json.dumps({
        "source": "yfinance", "endpoint": "history", "key": key,
        "params": {"ticker": ticker, "period": "max"}, "fetched_at": fetched_at, "status": 200}))


_EARLY_RETRIEVAL = 1640995200.0  # 2022-01-01T00:00:00Z, before every Tier-1 fetched_at below


def test_covered_ticker_is_byte_identical_and_uncovered_ticker_matches_legacy(tmp_path):
    archive, fresh = tmp_path / "archive", tmp_path / "fresh"
    _write_px(archive, "ZZARCH", _prices())
    new_px = _prices()
    _write_px(fresh, "ZZNEW", new_px)
    dates = new_px.date.iloc[list(_IDX)]
    events = pd.concat([_events("ZZARCH", dates), _events("ZZNEW", dates)], ignore_index=True)
    panel = legacy.add_runup_features(events, px_dir=archive, as_of_column="date")
    before = panel.copy(deep=True)
    calls: list[str] = []

    def prices_for(ticker: str):
        calls.append(ticker)
        return _prices(offset=50.0) if ticker == "ZZARCH" else _read_px(fresh / "px_ZZNEW.csv")

    filled, rows = fill_missing_dist(panel, prices_for, log=_quiet)
    arch = panel.ticker.eq("ZZARCH").to_numpy()
    new = ~arch
    assert calls == ["ZZNEW"]
    pd.testing.assert_frame_equal(filled[arch], panel[arch], check_exact=True)
    expected = legacy.add_runup_features(_events("ZZNEW", dates), px_dir=fresh, as_of_column="date")
    for column in FILL_COLUMNS:
        values = filled[column].to_numpy()[new]
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values, expected[column].to_numpy())
    assert np.isnan(filled[["ret5", "ret10", "ret20"]].to_numpy()[new]).all()
    others = [column for column in panel.columns if column not in FILL_COLUMNS]
    pd.testing.assert_frame_equal(filled[others], panel[others], check_exact=True)
    pd.testing.assert_frame_equal(panel, before, check_exact=True)
    assert rows.status.tolist() == ["filled"] * 3


def test_each_refusal_status_is_reported_and_partial_events_stay_nan(tmp_path):
    px = _prices()
    dates = px.date.iloc[[100, 301]]
    _write_px(tmp_path, "ZZINS", px)
    panel = _panel("ZZINS", dates)
    filled, rows = fill_missing_dist(panel, lambda _t: px, log=_quiet)
    oracle = legacy.add_runup_features(_events("ZZINS", dates), px_dir=tmp_path, as_of_column="date")
    assert rows.status.tolist() == ["insufficient_bars", "filled"]
    np.testing.assert_array_equal(filled[list(FILL_COLUMNS)].to_numpy(),
                                  oracle[list(FILL_COLUMNS)].to_numpy())
    assert pd.isna(rows.price_asof.iloc[0])
    assert rows.price_asof.iloc[1] < rows.date.iloc[1]

    short = fill_missing_dist(_panel("ZZSHORT", px.date.iloc[[280]]),
                              lambda _t: px.iloc[:299], log=_quiet)[1]
    assert short.status.tolist() == ["short_history"]
    none = fill_missing_dist(_panel("ZZNONE", dates), lambda _t: None, log=_quiet)[1]
    assert none.status.tolist() == ["no_price_history"] * 2


@pytest.mark.parametrize("event_index", [301, 330])
def test_filled_value_ignores_prices_on_and_after_the_event(event_index):
    px = _prices()
    panel = _panel("ZZASOF", px.date.iloc[[event_index]])
    base, rows = fill_missing_dist(panel, lambda _t: px, log=_quiet)
    changed = px.copy()
    changed.loc[changed.index >= event_index, "close_adj"] *= 3.0
    after, _ = fill_missing_dist(panel, lambda _t: changed, log=_quiet)
    assert rows.status.iloc[0] == "filled"
    np.testing.assert_array_equal(after[list(FILL_COLUMNS)].to_numpy(),
                                  base[list(FILL_COLUMNS)].to_numpy())
    assert rows.price_asof.iloc[0] == px.date.iloc[event_index - 1]


_BAD_CLOSES = (np.nan, 0.0, -5.0)


def test_bad_close_before_both_events_invalidates_both_rows():
    px = _prices()
    changed = px.copy()
    changed.loc[50, "close_adj"] = np.nan
    panel = _panel("ZZEARLY", px.date.iloc[[301, 330]])
    filled, rows = fill_missing_dist(panel, lambda _t: changed, log=_quiet)
    assert rows.status.tolist() == ["invalid_price"] * 2
    assert np.isnan(filled[list(FILL_COLUMNS)].to_numpy()).all()
    assert rows.price_asof.isna().all()


@pytest.mark.parametrize("position", [310, 301])
@pytest.mark.parametrize("bad", _BAD_CLOSES)
def test_bad_close_taints_only_events_anchored_on_or_after_it(tmp_path, position, bad):
    """Position 310 is after the first anchor (300); 301 is the first event's own date (anchor 300)."""
    px = _prices()
    dates = px.date.iloc[[301, 330]]
    changed = px.copy()
    changed.loc[position, "close_adj"] = bad
    filled, rows = fill_missing_dist(_panel("ZZLATE", dates), lambda _t: changed, log=_quiet)
    clean = _oracle(tmp_path, "ZZLATE", px, dates)
    assert rows.status.tolist() == ["filled", "invalid_price"]
    np.testing.assert_array_equal(filled[list(FILL_COLUMNS)].to_numpy()[0],
                                  clean[list(FILL_COLUMNS)].to_numpy()[0])
    assert rows.price_asof.iloc[0] == px.date.iloc[300]
    assert np.isnan(filled[list(FILL_COLUMNS)].to_numpy()[1]).all()
    assert pd.isna(rows.price_asof.iloc[1])


def test_anchor_needs_252_prior_bars_and_matches_legacy_at_the_edge(tmp_path):
    px = _prices()
    dates = px.date.iloc[[252, 253]]
    filled, rows = fill_missing_dist(_panel("ZZEDGE", dates), lambda _t: px, log=_quiet)
    oracle = _oracle(tmp_path, "ZZEDGE", px, dates)
    assert rows.status.tolist() == ["insufficient_bars", "filled"]
    np.testing.assert_array_equal(filled[list(FILL_COLUMNS)].to_numpy(),
                                  oracle[list(FILL_COLUMNS)].to_numpy())
    assert rows.price_asof.iloc[1] == px.date.iloc[252]


def test_series_of_300_rows_is_accepted_and_299_is_short_history(tmp_path):
    px = _prices(300)
    dates = px.date.iloc[[299]]
    filled, rows = fill_missing_dist(_panel("ZZ300", dates), lambda _t: px, log=_quiet)
    oracle = _oracle(tmp_path, "ZZ300", px, dates)
    assert rows.status.tolist() == ["filled"]
    np.testing.assert_array_equal(filled[list(FILL_COLUMNS)].to_numpy(),
                                  oracle[list(FILL_COLUMNS)].to_numpy())
    short = fill_missing_dist(_panel("ZZ299", px.date.iloc[[280]]), lambda _t: px.iloc[:299], log=_quiet)[1]
    assert short.status.tolist() == ["short_history"]


def test_one_finite_legacy_value_marks_a_ticker_covered():
    px = _prices()
    panel = _panel("ZZCOV", px.date.iloc[[301, 311]])
    panel.loc[0, "ret20"] = 1.5
    calls: list[str] = []

    def prices_for(ticker: str):
        calls.append(ticker)
        return px

    assert uncovered_tickers(panel) == ()
    filled, rows = fill_missing_dist(panel, prices_for, log=_quiet)
    assert calls == []
    assert rows.empty and list(rows.columns) == ["ticker", "date", "status", "price_asof"]
    pd.testing.assert_frame_equal(filled, panel, check_exact=True)


def test_missing_column_refuses_before_any_price_is_read():
    panel = _panel("ZZVAL", _prices().date.iloc[[301]]).drop(columns="ret10")
    calls: list[str] = []

    def prices_for(ticker: str):
        calls.append(ticker)
        return _prices()

    with pytest.raises(DataError) as raised:
        fill_missing_dist(panel, prices_for, log=_quiet)
    assert raised.value.code == "CONTRACT_MISMATCH"
    assert "ret10" in str(raised.value)
    assert calls == []


def test_duplicate_labels_and_unsorted_rows_land_on_the_right_rows(tmp_path):
    px = _prices()
    dates = px.date.iloc[list(_IDX)]
    oracle = _oracle(tmp_path, "ZZIDX", px, dates)[list(FILL_COLUMNS)].to_numpy()
    reference, _ = fill_missing_dist(_panel("ZZIDX", dates), lambda _t: px, log=_quiet)
    np.testing.assert_array_equal(reference[list(FILL_COLUMNS)].to_numpy(), oracle)
    shuffled = _panel("ZZIDX", dates[::-1])
    shuffled.index = [7, 7, 3]
    filled, rows = fill_missing_dist(shuffled, lambda _t: px, log=_quiet)
    assert filled.index.equals(shuffled.index)
    np.testing.assert_array_equal(filled[list(FILL_COLUMNS)].to_numpy(), oracle[::-1])
    assert rows.date.tolist() == shuffled.date.tolist()


def _capture_setup(tmp_path):
    conn, clock, store = catalog_and_store(tmp_path)
    securities = dict(ticker="AAPL", year=2024, first_date=None, last_date=None, mcap_usd=1.5e9,
                      mcap_log=21.1, mcap_raw=1.5, mcap_unit_era="billions", mcap_quantized=False,
                      n_obs=250, src="orats")
    record = publish_and_inspect(store, _SEC, _SEC_REF, [securities], "2024")
    base = commit_tables(conn, clock, {"securities": [record]}, {"securities": _SEC}, scope="shadow",
                         receipt_id="base-r1")
    ref = ReferenceInput(kind="calendar", legacy_path="calendar.csv", object_id="art_cal",
                         content_hash="sha256:" + "cd" * 32, byte_size=5)
    with transaction(conn):
        reference_catalog.insert_reference_inputs(conn, "base-r1", [ref])
    return conn, clock, store, base


def test_real_price_history_read_matches_legacy_and_absent_ticker_has_no_history(tmp_path):
    conn, clock, store, _base = _capture_setup(tmp_path)
    source = tmp_path / "legacy"
    px_dir = source / "earnings_predictions" / "data" / "raw" / "yfinance"
    px = _prices()
    _write_px(px_dir, "ZZREAL", px)
    report = capture(conn, store, source, root=tmp_path, scope="shadow", clock=clock)
    assert report["by_outcome"] == {"added": 1}

    repository = Repository(conn, store)
    loader = price_history_loader(repository, repository.resolve(report["result_snapshot_id"]),
                                  max_object_bytes=CAP)
    assert loader("ZZABSENT") is None
    dates = px.date.iloc[[301, 330]]
    empty = tmp_path / "empty"
    empty.mkdir()
    events = pd.concat([_events("ZZREAL", dates), _events("ZZABSENT", dates)], ignore_index=True)
    panel = legacy.add_runup_features(events, px_dir=empty, as_of_column="date")
    filled, rows = fill_missing_dist(panel, loader, log=_quiet)

    expected = legacy.add_runup_features(_events("ZZREAL", dates), px_dir=px_dir, as_of_column="date")
    assert np.isfinite(expected[list(FILL_COLUMNS)].to_numpy()).all()
    real = panel.ticker.eq("ZZREAL").to_numpy()
    for column in FILL_COLUMNS:
        np.testing.assert_array_equal(filled[column].to_numpy()[real], expected[column].to_numpy())
    assert rows.status.tolist() == ["no_price_history"] * 2 + ["filled"] * 2


def test_loader_refuses_a_snapshot_without_a_price_history_table(tmp_path):
    conn, _clock, store, base = _capture_setup(tmp_path)
    repository = Repository(conn, store)
    with pytest.raises(DataError) as raised:
        price_history_loader(repository, repository.resolve(base.snapshot_id), max_object_bytes=CAP)
    assert raised.value.code == "CONTRACT_MISMATCH"


@pytest.mark.parametrize(("column", "value"), [("ticker", None), ("date", pd.NaT)])
def test_null_ticker_or_date_refuses_before_any_price_is_read(column, value):
    panel = _panel("ZZNULL", _prices().date.iloc[[301, 311]])
    panel.loc[0, column] = value
    calls: list[str] = []

    def prices_for(ticker: str):
        calls.append(ticker)
        return _prices()

    with pytest.raises(DataError) as raised:
        fill_missing_dist(panel, prices_for, log=_quiet)
    assert raised.value.code == "CONTRACT_MISMATCH"
    assert calls == []


def _uncovered_entry(panel: pd.DataFrame):
    return uncovered_tickers(panel)


def _fill_entry(panel: pd.DataFrame):
    def prices_for(_ticker: str):
        raise AssertionError("prices read before the panel was validated")

    return fill_missing_dist(panel, prices_for, log=_quiet)


@pytest.mark.parametrize("entry", [_uncovered_entry, _fill_entry], ids=["uncovered_tickers", "fill_missing_dist"])
@pytest.mark.parametrize("breakage", ["missing_ret10", "null_ticker"])
def test_both_public_paths_refuse_a_malformed_panel(entry, breakage):
    panel = _panel("ZZADM", _prices().date.iloc[[301, 311]])
    if breakage == "missing_ret10":
        panel = panel.drop(columns="ret10")
    else:
        panel.loc[0, "ticker"] = None
    with pytest.raises(DataError) as raised:
        entry(panel)
    assert raised.value.code == "CONTRACT_MISMATCH"


def test_prices_for_exception_propagates():
    panel = _panel("ZZRAISE", _prices().date.iloc[[301]])

    def prices_for(_ticker: str):
        raise OSError("price read failed")

    with pytest.raises(OSError, match="price read failed"):
        fill_missing_dist(panel, prices_for, log=_quiet)


def test_restated_history_is_read_whole_from_the_latest_capture(tmp_path):
    conn, clock, store, _base = _capture_setup(tmp_path)
    source = tmp_path / "legacy"
    px_dir = source / "earnings_predictions" / "data" / "raw" / "yfinance"
    px = _prices()
    _write_px(px_dir, "ZZRS", px)
    os.utime(px_dir / "px_ZZRS.csv", (_EARLY_RETRIEVAL, _EARLY_RETRIEVAL))
    first = capture(conn, store, source, root=tmp_path, scope="shadow", clock=clock)
    assert first["by_outcome"] == {"added": 1}

    # A later retrieval: the whole history rescaled by 0.5 and extended by five bars.
    extension = pd.DataFrame({"date": pd.date_range(px.date.iloc[-1] + pd.Timedelta(days=1), periods=5),
                              "close_adj": 50.0 + np.arange(5.0)})
    restated = pd.concat([px.assign(close_adj=px["close_adj"] * 0.5), extension], ignore_index=True)
    _write_tier1(source, "ZZRS", restated, key="k1", fetched_at="2024-06-01T00:00:00+00:00")
    second = capture(conn, store, source, root=tmp_path, scope="shadow", clock=clock)
    assert second["failed_tickers"] == 0
    assert second["rows_added"] == len(restated)

    repository = Repository(conn, store)
    loader = price_history_loader(repository, repository.resolve(second["result_snapshot_id"]),
                                  max_object_bytes=CAP)
    second_dir = tmp_path / "second"
    _write_px(second_dir, "ZZRS", restated)
    pd.testing.assert_frame_equal(loader("ZZRS"), _read_px(second_dir / "px_ZZRS.csv")[["date", "close_adj"]],
                                  check_exact=True)

    dates = restated["date"].iloc[[301, 330, 404]]
    filled, rows = fill_missing_dist(_panel("ZZRS", dates), loader, log=_quiet)
    oracle = _oracle(second_dir, "ZZRS", restated, dates)
    assert rows.status.tolist() == ["filled"] * 3
    np.testing.assert_array_equal(filled[list(FILL_COLUMNS)].to_numpy(),
                                  oracle[list(FILL_COLUMNS)].to_numpy())


def test_partial_restatement_still_reads_one_basis(tmp_path):
    conn, clock, store, _base = _capture_setup(tmp_path)
    source = tmp_path / "legacy"
    px_dir = source / "earnings_predictions" / "data" / "raw" / "yfinance"
    px = _prices()
    _write_px(px_dir, "ZZPR", px)
    os.utime(px_dir / "px_ZZPR.csv", (_EARLY_RETRIEVAL, _EARLY_RETRIEVAL))
    first = capture(conn, store, source, root=tmp_path, scope="shadow", clock=clock)
    assert first["by_outcome"] == {"added": 1}

    # A later retrieval: bars before position 200 rescaled by 0.99 (a dividend-style restatement),
    # the later bars unchanged, and five new bars.
    extension = pd.DataFrame({"date": pd.date_range(px.date.iloc[-1] + pd.Timedelta(days=1), periods=5),
                              "close_adj": 50.0 + np.arange(5.0)})
    partial = px.copy()
    partial.loc[partial.index < 200, "close_adj"] *= 0.99
    partial = pd.concat([partial, extension], ignore_index=True)
    partial["close_adj"] = partial["close_adj"].round(4)
    _write_tier1(source, "ZZPR", partial, key="k1", fetched_at="2024-06-01T00:00:00+00:00")
    second = capture(conn, store, source, root=tmp_path, scope="shadow", clock=clock)
    assert second["failed_tickers"] == 0
    # Versioned rows: the 200 restated dates (close and raw columns both move) plus the 5 new dates.
    assert second["rows_added"] == 200 + 5

    repository = Repository(conn, store)
    loader = price_history_loader(repository, repository.resolve(second["result_snapshot_id"]),
                                  max_object_bytes=CAP)
    second_dir = tmp_path / "second"
    _write_px(second_dir, "ZZPR", partial)
    pd.testing.assert_frame_equal(loader("ZZPR"), _read_px(second_dir / "px_ZZPR.csv")[["date", "close_adj"]],
                                  check_exact=True)

    dates = partial["date"].iloc[[301, 330, 404]]
    filled, rows = fill_missing_dist(_panel("ZZPR", dates), loader, log=_quiet)
    oracle = _oracle(second_dir, "ZZPR", partial, dates)
    assert rows.status.tolist() == ["filled"] * 3
    np.testing.assert_array_equal(filled[list(FILL_COLUMNS)].to_numpy(),
                                  oracle[list(FILL_COLUMNS)].to_numpy())


class _Untouchable:
    """Stands in for a repository or snapshot; any attribute access means the factory read storage."""

    def __getattr__(self, name):
        raise AssertionError(f"repository touched: {name}")


@pytest.mark.parametrize("bad", [None, 0, -1, True])
def test_loader_refuses_an_unbounded_cap_before_touching_the_repository(bad):
    with pytest.raises(DataError) as raised:
        price_history_loader(_Untouchable(), _Untouchable(), max_object_bytes=bad)
    assert raised.value.code == "QUERY_NOT_BOUNDED"


def test_loader_requires_the_byte_cap_argument():
    with pytest.raises(TypeError):
        price_history_loader(_Untouchable(), _Untouchable())


def test_oversized_fragment_is_refused_by_the_forwarded_cap(tmp_path):
    conn, clock, store, _base = _capture_setup(tmp_path)
    source = tmp_path / "legacy"
    _write_px(source / "earnings_predictions" / "data" / "raw" / "yfinance", "ZZCAP", _prices())
    report = capture(conn, store, source, root=tmp_path, scope="shadow", clock=clock)
    repository = Repository(conn, store)
    loader = price_history_loader(repository, repository.resolve(report["result_snapshot_id"]),
                                  max_object_bytes=1)
    with pytest.raises(DataError) as raised:
        fill_missing_dist(_panel("ZZCAP", _prices().date.iloc[[301]]), loader, log=_quiet)
    assert raised.value.code == "RESULT_LIMIT_EXCEEDED"


def test_repository_error_from_the_loader_propagates(tmp_path, monkeypatch):
    conn, clock, store, _base = _capture_setup(tmp_path)
    source = tmp_path / "legacy"
    _write_px(source / "earnings_predictions" / "data" / "raw" / "yfinance", "ZZCAP", _prices())
    report = capture(conn, store, source, root=tmp_path, scope="shadow", clock=clock)
    repository = Repository(conn, store)
    loader = price_history_loader(repository, repository.resolve(report["result_snapshot_id"]),
                                  max_object_bytes=CAP)
    sentinel = errors.fail("CONTRACT_MISMATCH", "boom")

    def failing_scan(*_args, **_kwargs):
        raise sentinel

    monkeypatch.setattr(repository, "scan", failing_scan)
    panel = _panel("ZZCAP", _prices().date.iloc[[301]])
    before = panel.copy(deep=True)
    with pytest.raises(DataError) as raised:
        fill_missing_dist(panel, loader, log=_quiet)
    assert raised.value is sentinel
    pd.testing.assert_frame_equal(panel, before, check_exact=True)


def test_bad_close_on_the_anchor_bar_invalidates_its_event():
    px = _prices()
    changed = px.copy()
    changed.loc[300, "close_adj"] = np.nan
    filled, rows = fill_missing_dist(_panel("ZZANCH", px.date.iloc[[301]]), lambda _t: changed, log=_quiet)
    assert rows.status.tolist() == ["invalid_price"]
    assert np.isnan(filled[list(FILL_COLUMNS)].to_numpy()).all()
    assert pd.isna(rows.price_asof.iloc[0])


def test_unparseable_date_refuses_before_any_price_is_read():
    panel = _panel("ZZDATE", _prices().date.iloc[[301]])
    panel["date"] = ["not-a-date"]
    calls: list[str] = []

    def prices_for(ticker: str):
        calls.append(ticker)
        return _prices()

    with pytest.raises(DataError) as raised:
        fill_missing_dist(panel, prices_for, log=_quiet)
    assert raised.value.code == "CONTRACT_MISMATCH"
    assert calls == []
