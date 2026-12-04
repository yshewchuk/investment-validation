"""EXP-189 W5: realised-width deviation of today's trades and the decline table (T8, design 12.2); descriptive only."""
import numpy as np
import pandas as pd

from engine.forecast_sizing import forecast_params
from engine.structures import STRUCTURES
from experiments import size_pnl_shortvol as sv
from experiments import size_width_account as account
from experiments import size_width_history
from experiments.size_width_band import tier
from experiments.size_width_sweep import Sweep, in_window

QUANTILES = (10, 25, 50, 75, 90)


def bucket(ratio):
    """Bucket of a finite ratio; 0.9 and 1.1 both fall in the middle one."""
    return "lt_0.9" if ratio < 0.9 else "0.9_1.1" if ratio <= 1.1 else "gt_1.1"


def realised_ratio(chunk, i, name, pred, pricing=sv):
    """|strike(b) - strike(a)| / (spot * width) over the width legs (a, b) of event ``i``, resolved by ``pricing``; None when it does not resolve."""
    legs, _ = pricing.resolve(chunk, i, name, pred)
    params = None if legs is None else forecast_params(name, float(pred))
    a, b = STRUCTURES[name]().params["width_legs"]
    strike = {leg["name"]: leg["strike"] for leg in legs or []}
    if params is None or a not in strike or b not in strike:
        return None
    return abs(strike[b] - strike[a]) / (float(chunk["spot_entry"][i]) * params["width_moneyness"])


class DeviationSweep(Sweep):
    """A drop-in Sweep that also records T8's raw rows: one per production (arm 1.0) taken trade."""
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.deviation, self.unavailable = size_width_history.RecordLog(self.spool), 0

    def _decide(self, chunk, events, frame, name, arm, ids, output, sessions):
        super()._decide(chunk, events, frame, name, arm, ids, output, sessions)
        if not output or arm != 1.0:
            return
        pos = {str(e): i for i, e in enumerate(chunk["event_id"])}
        info = {str(r["event_id"]): r for r in events.to_dict("records")}
        taken_now = self.taken[(name, arm)][-1]  # one re-read from scratch
        exit_col = account.deciding_columns(taken_now)[0]
        batch = []
        for row in taken_now.to_dict("records"):
            eid, ev = str(row["event_id"]), info[str(row["event_id"])]
            ratio = realised_ratio(chunk, pos[eid], name, ev["pred_move"], self.pricing)
            self.unavailable += ratio is None
            batch.append({"structure": name, "event_id": eid, "event_date": row["event_date"],
                          "mcap_usd": float("nan") if pd.isna(ev["mcap_usd"]) else float(ev["mcap_usd"]),
                          "ratio": float("nan") if ratio is None else ratio,
                          "ret": row[exit_col] / row["entry_cost"] - 1.0})
        self.deviation.extend(batch)


def _cells(sweep, windows, column):
    """(window, structure, value, cell) for every non-empty cell of the finite-ratio rows; windows are half-open on event date."""
    frame = pd.DataFrame(list(sweep.deviation), columns=["structure", "event_id", "event_date", "mcap_usd", "ratio", "ret"])
    frame["ratio"] = pd.to_numeric(frame["ratio"], errors="coerce").astype(float)
    frame = frame[np.isfinite(frame["ratio"])].assign(tier=lambda f: f["mcap_usd"].map(tier), bucket=lambda f: f["ratio"].map(bucket))
    for label, window in windows.items():
        inside = in_window(frame, window)
        for (name, value), cell in inside.groupby(["structure", column]):
            yield label, name, value, cell


def quantile_table(sweep, windows):
    """Numpy percentiles (linear interpolation) of the realised/target ratio per (window, structure, tier)."""
    return [{"window": w, "structure": s, "tier": t, "n": len(c),
             **{f"q{p}": float(v) for p, v in zip(QUANTILES, np.percentile(c["ratio"], QUANTILES))}}
            for w, s, t, c in _cells(sweep, windows, "tier")]


def bucket_table(sweep, windows):
    """Mean realised return per (window, structure, bucket); descriptive only (snap deviation tracks price level and spacing)."""
    return [{"window": w, "structure": s, "bucket": b, "n": len(c), "mean_ret": float(c["ret"].astype(float).mean())}
            for w, s, b, c in _cells(sweep, windows, "bucket")]


def decline_table(sweep, windows):
    """Share of each outcome ("taken" included) per (window, structure, tier) over the production candidates."""
    decided = {n: sweep.pricing.decide(pd.concat(list(f), ignore_index=True)) for n in sv.NAMES if (f := sweep.scored.get((n, 1.0)))}
    rows = []
    for label, window in windows.items():
        for name, frame in decided.items():
            cells = in_window(frame, window).assign(tier=lambda f: f["mcap_usd"].map(tier), reason=lambda f: f["reason"].fillna("taken"))
            totals = cells.groupby("tier").size()
            rows += [{"window": label, "structure": name, "tier": t, "reason": reason, "n": int(n), "share": float(n / totals[t])}
                     for (t, reason), n in cells.groupby(["tier", "reason"]).size().items()]
    return rows


def tables(sweep, windows):
    """T8's three tables over ``windows`` and the count of realised widths that were not computable (JSON-safe)."""
    return {"quantiles": quantile_table(sweep, windows), "buckets": bucket_table(sweep, windows),
            "declines": decline_table(sweep, windows), "deviation_unavailable": int(sweep.unavailable)}
