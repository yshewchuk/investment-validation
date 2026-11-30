"""EXP-191 S4 bias-corrected production arm BC (design guides/size_model_width_design.md, section 2.1): r_month = sum(abs_move) / sum(M0 forecast) over M0's own admitted rows in the 12 months before the month, with labels available strictly before the label cutoff C; fewer than MIN_N rows fall back to 1.0; no clipping. Manual-only: consumed by size_mw_arms/prepare/inner/outer."""
import math
import sys
import time

import pandas as pd

from engine.calendar import UNSCHEDULED_CLOSURES, projected_trading_days
from engine.v2.foundation import content_hash
from experiments import size_pnl_driver as base, size_pnl_readers as readers

ARM, READ_FROM, WINDOW_MONTHS, MIN_N, FALLBACK = "BC", "2022-01-01", 12, 500, 1.0

def _log(message): print(f"[size_mw] bias {message}", file=sys.stderr)

def label_cutoff(plan_frame, period):
    """C of month ``period``: the earlier of the month start and the last session before the month's first entry (whole plan)."""
    first = pd.to_datetime(plan_frame.loc[pd.to_datetime(plan_frame["event_date"]).dt.to_period("M") == period, "entry_date"]).min()
    days = [d for d in projected_trading_days(first - pd.Timedelta(days=15), first - pd.Timedelta(days=1)) if d.date().isoformat() not in UNSCHEDULED_CLOSURES]
    return min(period.start_time, days[-1])

def model_id(m0_id):
    return content_hash({"source": "bias_correction", "m0_model_id": m0_id, "rule": {"design": "2.1", "read_from": READ_FROM, "window_months": WINDOW_MONTHS, "min_n": MIN_N, "fallback_ratio": FALLBACK, "statistic": "sum(abs_move)/sum(f_M0)"}})

def forecasts(src, end):
    """M0's own production rows over ADMITTED events from READ_FROM to ``end``: no plan restriction, no facts rule. Columns event_date, pred_move, pred_crush; index event_id."""
    return readers.read_production(src.fetch, src.admitted, expected_hash=src.production_hash, table_hash=src.production_table_hash, start=READ_FROM, end=end)["frame"]

def ratio(production, labels, plan_frame, period):
    """The JSON-safe receipt entry of month ``period`` (a pd.Period M): its window (window_start clamped to READ_FROM, the range actually read), cutoff C, rows n, sum_y, sum_f, r, fallback flag and the rows hash."""
    cut = label_cutoff(plan_frame, period)
    start = min(max(period.start_time - pd.DateOffset(months=WINDOW_MONTHS), pd.Timestamp(READ_FROM)), period.start_time)
    printed = base._printed(labels, cut.date().isoformat())[["abs_move", "available"]]
    rows = production[["event_date", "pred_move"]].join(printed, how="inner")
    dates = pd.to_datetime(rows["event_date"])
    rows = rows[(dates >= start) & (dates < period.start_time) & (rows["pred_move"] > 0) & (rows["pred_move"] < math.inf)].sort_index(key=lambda ix: ix.astype(str))
    n = len(rows)
    sum_y, sum_f = math.fsum(rows["abs_move"].tolist()), math.fsum(rows["pred_move"].tolist())
    fallback = n == 0 or n < MIN_N
    digest = content_hash([[str(e), pd.Timestamp(d).date().isoformat(), float(f), float(y), str(a)] for e, d, f, y, a in zip(rows.index, pd.to_datetime(rows["event_date"]), rows["pred_move"], rows["abs_move"], rows["available"])])
    return {"month": str(period), "window_start": start.date().isoformat(), "window_end": period.start_time.date().isoformat(), "label_cutoff": cut.date().isoformat(), "n": n, "sum_y": sum_y, "sum_f": sum_f, "r": FALLBACK if fallback else sum_y / sum_f, "bias_fallback": fallback, "rows_sha256": digest}

def _entry(production, labels, plan_frame, period):
    entry = ratio(production, labels, plan_frame, period)
    _log(f"{entry['month']} n={entry['n']} r={entry['r']:.6g} fallback={entry['bias_fallback']} C={entry['label_cutoff']}")
    return entry

def plan_months(plan_frame, first, last):
    """Sorted unique monthly pd.Periods of the plan's event dates with first <= month <= last."""
    return sorted({p for p in pd.to_datetime(plan_frame["event_date"]).dt.to_period("M") if first <= p <= last})

def fixed(src, windows):
    """The bias_ratio receipt body for the outer year ``windows.outer_year``: the plan months from the month of ``windows.data_start`` through January of the outer year, from production and labels before ``windows.inner_end`` only (R6), under the readers' coverage (a label without crush_pct_iv30 is excluded, design 2.1). Returns (body, labels)."""
    started = time.monotonic()
    year = windows.outer_year
    _log(f"start year={year} rss={base._rss_mb():.0f}MB")
    production = forecasts(src, windows.inner_end)
    labels = readers.read_labels(src.fetch, src.admitted, start=READ_FROM, end=windows.inner_end, event_ids=None)
    months = plan_months(src.plan_frame, pd.Period(windows.data_start[:7], "M"), pd.Period(f"{year}-01", "M"))
    body = {"stage": "bias_ratio", "months": {str(p): _entry(production, labels, src.plan_frame, p) for p in months}}
    entries = body["months"].values()
    _log(f"end months={len(months)} production={len(production)} labels={len(labels)} rows={sum(e['n'] for e in entries)} fallback_months={sum(e['bias_fallback'] for e in entries)} elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB")
    return body, labels

def later(entries, production, labels, plan_frame, year, period):
    """Adds to ``entries`` every plan month from February of ``year`` through ``period`` it lacks, computed whether or not the caller visits it (an event the ladder skips is still a pool donor). Returns ``entries``."""
    for p in plan_months(plan_frame, pd.Period(f"{year}-02", "M"), period):
        if str(p) not in entries: entries[str(p)] = _entry(production, labels, plan_frame, p)
    return entries

def scale(frame, entries, columns=("pred_move",)):
    """A copy of ``frame`` whose ``columns`` are multiplied by the r of each row's own event month in ``entries``; a month without an entry gives NaN."""
    factor = pd.to_datetime(frame["event_date"]).dt.strftime("%Y-%m").map({m: e["r"] for m, e in entries.items()}).to_numpy(dtype=float)
    out = frame.copy()
    for c in columns: out[c] = frame[c].to_numpy(dtype=float) * factor
    return out
