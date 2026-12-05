"""The market-wide daily index keeps only the columns the normalizer reads.

``fetch_daily_index`` used to hold every raw ORATS column of every market-wide
row, and cores rows carry well over a hundred. These tests pin the projection to
``SOURCE_COLUMNS``, check that normalization output is unchanged by it, and check
the stderr-only progress lines.
"""
from __future__ import annotations

import gzip
import itertools
import json
import types

import pandas as pd
import pytest

from engine.data.normalize import n_daily

ABSENT_NAME = "absent"


def _key(prefix: str) -> str:
    return prefix + "0" * 62


def _write_response(root, key, *, endpoint, rows, fetched_at="2026-09-02T12:00:00+00:00"):
    """A market-wide response: no ``ticker`` in its params."""
    directory = root / "orats" / key[:2]
    directory.mkdir(parents=True, exist_ok=True)
    with gzip.open(directory / f"{key}.body.gz", "wb") as fh:
        fh.write(json.dumps({"data": rows}).encode())
    (directory / f"{key}.meta.json").write_text(
        json.dumps(
            {
                "key": key,
                "source": "orats",
                "endpoint": endpoint,
                "params": {"tradeDate": "2024-03-01"},
                "status": 200,
                "fetched_at": fetched_at,
            }
        )
    )


@pytest.fixture
def fetch_root(tmp_root, monkeypatch):
    from engine import paths

    root = tmp_root / "fetch"
    monkeypatch.setattr(paths, "RAW_FETCH", root)
    n_daily.fetch_daily_index.cache_clear()
    try:
        yield root
    finally:
        n_daily.fetch_daily_index.cache_clear()


def _absent(tmp_root):
    return tmp_root / ABSENT_NAME


def test_index_rows_keep_only_used_columns_in_raw_order(fetch_root, tmp_root):
    _write_response(
        fetch_root,
        _key("aa"),
        endpoint="hist/summaries",
        rows=[
            {
                "ticker": "AAA",
                "stockPrice": 10.0,
                "tradeDate": "2024-03-01",
                "iv60d": 0.31,
                "unused_a": "x",
                "confidence": 0.9,
            },
            {"ticker": "AAA", "tradeDate": "2024-03-02", "iv30d": 0.3, "unused_a": 1},
            {"ticker": "AAA", "iv60d": 0.4, "unused_a": "w", "confidence": 0.5},
        ],
    )
    _write_response(
        fetch_root,
        _key("bb"),
        endpoint="hist/cores",
        rows=[
            {
                "ticker": "AAA",
                "unused_b": 5,
                "tradeDate": "2024-03-05",
                "mktCap": 1000.0,
                "confidence": 0.5,
            },
            {"ticker": "AAA", "unused_b": 1, "confidence": 0.2},
        ],
    )

    index = n_daily.fetch_daily_index()

    summaries = list(index["AAA"]["summaries"])
    assert summaries == [
        {"stockPrice": 10.0, "tradeDate": "2024-03-01"},
        {"tradeDate": "2024-03-02", "iv30d": 0.3},
        {},
    ]
    assert list(index["AAA"]["cores"]) == [
        {"tradeDate": "2024-03-05", "mktCap": 1000.0},
        {},
    ]


def test_projected_index_normalizes_byte_identically_to_full_rows(fetch_root, tmp_root):
    full_summaries = [
        {
            "ticker": "AAA",
            "tradeDate": "2024-03-01",
            "stockPrice": 10.0,
            "iv30d": 0.3,
            "rVol30": 0.2,
            "iv60d": 0.31,
            "unused_a": "x",
            "confidence": 0.9,
        },
        # Integer price beside floats, and a None that must read as missing.
        {
            "ticker": "AAA",
            "tradeDate": "2024-03-02",
            "stockPrice": 12,
            "iv30d": None,
            "impliedMove": 0.04,
            "unused_a": "y",
            "confidence": 0.8,
        },
        {
            "ticker": "AAA",
            "tradeDate": "2024-03-04",
            "stockPrice": 11.5,
            "iv30d": 0.25,
            "impliedMove": 0.04,
            "unused_a": "z",
        },
    ]
    full_cores = [
        {
            "ticker": "AAA",
            "tradeDate": "2024-03-01",
            "mktCap": 1500,
            "unused_b": 5,
            "confidence": 0.5,
        },
        # Cores-only date: 2024-03-05 has no summaries row.
        {"ticker": "AAA", "tradeDate": "2024-03-05", "mktCap": 2000.0, "unused_b": 6},
    ]
    _write_response(
        fetch_root, _key("aa"), endpoint="hist/summaries", rows=full_summaries
    )
    _write_response(fetch_root, _key("bb"), endpoint="hist/cores", rows=full_cores)

    projected, _ = n_daily.normalize_ticker(
        "AAA", summaries_dir=_absent(tmp_root), cores_dir=_absent(tmp_root)
    )
    oracle, _ = n_daily.normalize_frames(
        "AAA",
        pd.DataFrame(full_summaries),
        lambda: pd.DataFrame(full_cores),
    )

    pd.testing.assert_frame_equal(projected, oracle, check_exact=True)
    assert projected.to_parquet(index=False) == oracle.to_parquet(index=False)

    # Hand-computed values, so both paths cannot be empty together.
    day1 = projected.loc[projected["date"] == pd.Timestamp("2024-03-01")].iloc[0]
    assert day1["spot"] == pytest.approx(10.0)
    assert day1["iv30"] == pytest.approx(30.0)
    assert day1["mcap_usd"] == pytest.approx(1.5e9)
    cores_only = projected.loc[projected["date"] == pd.Timestamp("2024-03-05")].iloc[0]
    assert pd.isna(cores_only["spot"])
    assert cores_only["mcap_usd"] == pytest.approx(2.0e9)


def test_every_summary_field_and_mktcap_survive_projection(fetch_root, tmp_root):
    raw_fields = (
        "stockPrice",
        "iv10d",
        "iv30d",
        "exErnIv10d",
        "exErnIv30d",
        "impliedMove",
        "rVol30",
        "skewing",
        "contango",
        "fwd90_30",
        "fexErn90_30",
        "ieeEarnEffect",
    )
    output_columns = (
        "spot",
        "iv10",
        "iv30",
        "exern_iv10",
        "exern_iv30",
        "implied_move",
        "rvol30",
        "skew",
        "contango",
        "fwd90_30",
        "fexern90_30",
        "iee",
    )
    assert set(raw_fields) == set(n_daily.SUMMARY_FIELDS)

    summary = {"ticker": "AAA", "tradeDate": "2024-03-01"}
    summary.update(
        zip(
            raw_fields,
            (100.0, 0.25, 0.3, 0.2, 0.22, 0.05, 0.2, 2.0, 1.0, 0.1, 0.12, 0.5),
        )
    )
    _write_response(fetch_root, _key("aa"), endpoint="hist/summaries", rows=[summary])
    _write_response(
        fetch_root,
        _key("bb"),
        endpoint="hist/cores",
        rows=[{"ticker": "AAA", "tradeDate": "2024-03-01", "mktCap": 1500}],
    )

    frame, _ = n_daily.normalize_ticker(
        "AAA", summaries_dir=_absent(tmp_root), cores_dir=_absent(tmp_root)
    )

    assert len(frame) == 1
    for column in (*output_columns, "mcap_usd"):
        assert frame[column].notna().all(), column

    expected = {
        "spot": 100.0,
        "iv10": 25.0,
        "iv30": 30.0,
        "exern_iv10": 20.0,
        "exern_iv30": 22.0,
        "implied_move": 5.0,
        "rvol30": 20.0,
        "skew": 2.0,
        "contango": 1.0,
        "fwd90_30": 10.0,
        "fexern90_30": 12.0,
        "iee": 0.5,
    }
    assert set(expected) == set(output_columns)
    for column, value in expected.items():
        assert frame[column].iloc[0] == pytest.approx(value), column
    # mktCap 1500 on 2024-03-01 is in the "millions" era (x1e6): 1500 * 1e6.
    assert frame["mcap_usd"].iloc[0] == 1.5e9


def test_index_build_logs_progress_to_stderr_only(fetch_root, capsys):
    _write_response(
        fetch_root,
        _key("aa"),
        endpoint="hist/summaries",
        rows=[{"ticker": "AAA", "tradeDate": "2024-03-01", "stockPrice": 10.0}],
    )
    _write_response(
        fetch_root,
        _key("bb"),
        endpoint="hist/cores",
        rows=[{"ticker": "AAA", "tradeDate": "2024-03-01", "mktCap": 1500}],
    )
    capsys.readouterr()

    n_daily.fetch_daily_index()
    captured = capsys.readouterr()

    assert captured.out == ""
    lines = captured.err.splitlines()
    assert lines
    assert all(line.startswith("[daily index] ") for line in lines)
    assert any(
        line.startswith("[daily index] start hist/summaries ") and "rss=" in line
        for line in lines
    )
    assert any(
        line.startswith("[daily index] start hist/cores ") and "rss=" in line
        for line in lines
    )
    done = [line for line in lines if line.startswith("[daily index] done ")]
    assert len(done) == 1
    assert "tickers=1" in done[0]
    assert "rows=2" in done[0]
    assert "rss=" in done[0]


def _use_fake_clock(monkeypatch, step: float) -> None:
    """Replace ``n_daily``'s clock: each ``monotonic()`` call advances ``step``s.

    Only ``n_daily.time`` is replaced, never the global ``time.monotonic``.
    """
    ticks = itertools.count()
    monkeypatch.setattr(
        n_daily,
        "time",
        types.SimpleNamespace(monotonic=lambda: float(next(ticks)) * step),
    )
    monkeypatch.setattr(n_daily, "rss_bytes", lambda: 2_500_000_000)


def _write_progress_fixture(fetch_root) -> None:
    """Two market-wide summaries responses (one row each) and one cores response."""
    _write_response(
        fetch_root,
        _key("aa"),
        endpoint="hist/summaries",
        rows=[{"ticker": "AAA", "tradeDate": "2024-03-01", "stockPrice": 10.0}],
        fetched_at="2026-09-02T12:00:00+00:00",
    )
    _write_response(
        fetch_root,
        _key("cc"),
        endpoint="hist/summaries",
        rows=[{"ticker": "AAA", "tradeDate": "2024-03-02", "stockPrice": 11.0}],
        fetched_at="2026-09-03T12:00:00+00:00",
    )
    _write_response(
        fetch_root,
        _key("bb"),
        endpoint="hist/cores",
        rows=[{"ticker": "AAA", "tradeDate": "2024-03-01", "mktCap": 1500}],
        fetched_at="2026-09-04T12:00:00+00:00",
    )


def test_periodic_progress_lines_at_31s_per_clock_call(fetch_root, monkeypatch, capsys):
    _write_progress_fixture(fetch_root)
    # monotonic() calls in fetch_daily_index, in order, at 31s per call:
    #   0 started=0 | 31 last_log (summaries) | 62 response 1 -> 62-31>=30, logs
    #   93 response 2 -> 93-62>=30, logs | 124 last_log (cores)
    #   155 response 3 -> 155-124>=30, logs | 186 done elapsed
    _use_fake_clock(monkeypatch, step=31)

    n_daily.fetch_daily_index()
    lines = capsys.readouterr().err.splitlines()

    assert lines == [
        "[daily index] start hist/summaries rss=2.50G",
        "[daily index] hist/summaries responses=1 rows=0 elapsed=62s responses/s=0.02 rss=2.50G",
        "[daily index] hist/summaries responses=2 rows=1 elapsed=93s responses/s=0.02 rss=2.50G",
        "[daily index] start hist/cores rss=2.50G",
        "[daily index] hist/cores responses=3 rows=2 elapsed=155s responses/s=0.02 rss=2.50G",
        "[daily index] done tickers=1 rows=3 elapsed=186s rss=2.50G",
    ]


def test_no_periodic_progress_when_clock_advances_1s_per_call(fetch_root, monkeypatch, capsys):
    _write_progress_fixture(fetch_root)
    # Every gap between calls is 1s, below the 30s interval, so only the
    # start lines and the done line are written.
    _use_fake_clock(monkeypatch, step=1)

    n_daily.fetch_daily_index()
    lines = capsys.readouterr().err.splitlines()

    assert lines == [
        "[daily index] start hist/summaries rss=2.50G",
        "[daily index] start hist/cores rss=2.50G",
        "[daily index] done tickers=1 rows=3 elapsed=6s rss=2.50G",
    ]
