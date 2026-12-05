"""Fill dist_high/dist_ema from price_history for tickers the legacy block missed.

An "uncovered" ticker has every row NaN in all LEGACY_PRICE_COLUMNS (no legacy source was
usable). Only those are filled, via runup_math._price_features over price_history. Covered
tickers and ret5/10/20 are never touched; abs_dist_ema is derived in engine/features.py.
"""
from __future__ import annotations

import resource
import sys
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from engine.v2.features import dist_fill_inputs, runup_math

FILL_COLUMNS = ("dist_high", "dist_ema")
MIN_SERIES_ROWS = 300  # the legacy ``len(px) < 300`` gate
STATUSES = ("filled", "insufficient_bars", "short_history", "no_price_history", "invalid_price")
_NAT = np.datetime64("NaT", "ns")


def _peak_rss() -> str:
    return f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.2f}G"


def _refusal(px: pd.DataFrame | None) -> str | None:
    """The status that blocks computing this ticker, or None when px is usable."""
    if px is None:
        return "no_price_history"
    if len(px) < MIN_SERIES_ROWS:
        return "short_history"
    closes = px["close_adj"].to_numpy(dtype=float)
    return None if np.all(np.isfinite(closes) & (closes > 0)) else "invalid_price"


def _fill_ticker(group: pd.DataFrame, px: pd.DataFrame | None):
    """(status, price_asof, dist_high, dist_ema) for one uncovered ticker's rows."""
    n = len(group)
    nan = np.full(n, np.nan)
    reason = _refusal(px)
    if reason is not None:
        return np.full(n, reason, dtype=object), np.full(n, _NAT), nan, nan.copy()
    feats = runup_math._price_features(group, px, group["date"].to_numpy(dtype="datetime64[ns]"))
    ok = np.isfinite(feats["dist_high"]) & np.isfinite(feats["dist_ema"])
    return (np.where(ok, "filled", "insufficient_bars").astype(object),
            np.where(ok, feats["runup_asof"], _NAT),
            np.where(ok, feats["dist_high"], nan), np.where(ok, feats["dist_ema"], nan))


def fill_missing_dist(panel: pd.DataFrame, prices_for: Callable[[str], pd.DataFrame | None], *,
                      log: Callable[[str], None] = lambda line: print(line, file=sys.stderr, flush=True),
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(filled_panel, rows)``; the input is not mutated.

    ``filled_panel`` keeps row order, index, columns and dtypes; only FILL_COLUMNS
    cells of uncovered tickers that become finite differ. ``rows`` has one raw row
    per panel row of each uncovered ticker (aggregation belongs to slice 2).
    """
    dates = dist_fill_inputs.validate_panel(panel)
    tickers = panel["ticker"].to_numpy()
    positions = pd.Series(np.arange(len(panel))).groupby(tickers).indices
    uncovered = dist_fill_inputs.uncovered_tickers(panel)
    mask = np.zeros(len(panel), dtype=bool)
    for ticker in uncovered:
        mask[positions[ticker]] = True
    values = {column: panel[column].to_numpy(copy=True) for column in FILL_COLUMNS}
    status = np.full(len(panel), "", dtype=object)
    asof = np.full(len(panel), _NAT, dtype="datetime64[ns]")
    total, started = len(uncovered), time.monotonic()
    log(f"dist_fill: {total} uncovered tickers, {int(mask.sum())} rows, {_peak_rss()}")
    for done, ticker in enumerate(uncovered, 1):
        pos = positions[ticker]
        row_status, anchor, high, ema = _fill_ticker(pd.DataFrame({"date": dates[pos]}),
                                                     prices_for(ticker))
        values["dist_high"][pos], values["dist_ema"][pos] = high, ema
        status[pos], asof[pos] = row_status, anchor
        if done % 50 == 0:
            rate = done / max(time.monotonic() - started, 1e-9)
            log(f"dist_fill: {done}/{total} tickers, {rate:.1f}/s, eta {(total - done) / rate:.0f}s")
    counts = ", ".join(f"{s}={int((status == s).sum())}" for s in STATUSES)
    log(f"dist_fill: done in {time.monotonic() - started:.1f}s; {counts}; {_peak_rss()}")
    filled = panel.copy()
    for column, array in values.items():
        filled[column] = array
    rows = pd.DataFrame({"ticker": tickers[mask], "date": dates[mask], "status": status[mask],
                         "price_asof": asof[mask]},
                        columns=["ticker", "date", "status", "price_asof"])
    return filled, rows
