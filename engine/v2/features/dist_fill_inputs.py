"""Input admission for dist_fill: panel contract, coverage, and pinned price_history reads."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from engine.v2.contracts import PriceQuery
from engine.v2.data import errors, price_history_query

LEGACY_PRICE_COLUMNS = ("dist_high", "dist_ema", "ret5", "ret10", "ret20")
_FAR_FUTURE = "9999-12-31"


def uncovered_tickers(panel: pd.DataFrame) -> tuple[str, ...]:
    """Sorted tickers whose every row is NaN in all five legacy price columns."""
    all_nan = panel[list(LEGACY_PRICE_COLUMNS)].isna().to_numpy().all(axis=1)
    flags = pd.Series(all_nan).groupby(panel["ticker"].to_numpy()).all()
    return tuple(sorted(flags.index[flags.to_numpy()]))


def validate_panel(panel: pd.DataFrame) -> np.ndarray:
    """Refuse a malformed panel before any price is read; return the event dates."""
    required = ["ticker", "date", *LEGACY_PRICE_COLUMNS]
    missing = [column for column in required if column not in panel.columns]
    if missing:
        raise errors.fail("CONTRACT_MISMATCH", f"dist_fill panel is missing columns {missing}")
    try:
        dates = pd.to_datetime(panel["date"])
    except (TypeError, ValueError) as exc:
        raise errors.fail("CONTRACT_MISMATCH", f"dist_fill dates are unparseable: {exc}") from None
    if dates.isna().any() or panel["ticker"].isna().any():
        raise errors.fail("CONTRACT_MISMATCH", "dist_fill panel has a null date or ticker")
    return dates.to_numpy(dtype="datetime64[ns]")


def price_history_loader(repository, snapshot, *, max_object_bytes: int) -> Callable[[str], pd.DataFrame | None]:
    """Per-ticker loader over the pinned snapshot; a missing table refuses CONTRACT_MISMATCH up front.

    Each call returns the FULL latest series on ONE adjustment basis: price_history.diff_retrieval refuses
    a retrieval that omits any live date or starts later than stored history, and versions every date that differs;
    so an unversioned date equals the latest value (close_adj within CLOSE_ADJ_RTOL). Safe: the anchor
    precedes each event and EMA/rolling-max only look backward. Repository errors propagate unchanged."""
    if not isinstance(max_object_bytes, int) or isinstance(max_object_bytes, bool) or max_object_bytes <= 0:
        raise errors.fail("QUERY_NOT_BOUNDED", "dist_fill needs a positive max_object_bytes")
    available = frozenset(price_history_query.tickers_with_price_history(repository, snapshot))

    def prices_for(ticker: str) -> pd.DataFrame | None:
        if ticker not in available:
            return None
        query = PriceQuery(ticker=ticker, session_date=_FAR_FUTURE,
                           observation_ceiling=_FAR_FUTURE, lookback_sessions=0)
        rows = price_history_query.get_price_series(repository, query, snapshot,
                                                    max_object_bytes=max_object_bytes)
        closes = [np.nan if row.close_adj is None else row.close_adj for row in rows]
        return pd.DataFrame({"date": pd.to_datetime([row.date for row in rows]),
                             "close_adj": np.asarray(closes, dtype=float)})

    return prices_for
