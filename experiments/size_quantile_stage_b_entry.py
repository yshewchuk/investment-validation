"""EXP-190 Stage B slice K3b (entry half): TWIN-P model A entry, guard and entry coverage, through the
driver's fill stage.

Manual-only; the only caller is the Stage B driver (size_quantile_stage_b_run). Stores no artifact;
size_quantile_stage_b_decide stores them and binds the M0 table hash. After the coverage print it keeps ``fill.entry_state`` =
(rows, events) for the exit half (size_quantile_stage_b_exit); the attribute is None until then. ``fill.entry_sim`` holds,
for each ENTERED event only, the simulation facts K4 needs (size_quantile_stage_b_decide). dte_exit (a calendar day
count of the ladder chunk, no exit price) is the only exit-side chunk field kept, for the decision's simulation; entry
statuses and debit still use no exit field, and no exit-side F table is built. The ladder loader (EXP-188's, unchanged)
loads both the entry-date and exit-date chains into the chunk. Row statuses: entered; non_trade (width_declined,
ladder_too_coarse, or a fill skip reason); undetermined (event_not_in_ladder, forecast_missing, structure_unresolved,
entry_quote_unusable).
"""
import math
import sys
from collections import Counter

import pandas as pd

from engine.fills import FillModel
from engine.v2.research.progress import Progress, decision, stage
from experiments import (
    size_pnl_ladder,
    size_pnl_readers,
    size_width_f_report_inputs,
    size_width_fills,
)

# The private refusal translator of size_quantile_stage_b_fills, reused rather than copied.
from experiments.size_quantile_stage_b_fills import _typed

STRUCTURE = "TWIN-P"
ENTRY_COLS = ["event_id", "event_date", "structure", "status", "reason", "debit", "rel_spread"]
_NON_TRADE = ("width_declined", "ladder_too_coarse")
_NAN = math.nan


def _finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _outcome(run, chunk, pos, eid, pred, sims):
    """(status, reason, debit, rel_spread) of one event; the checks run in the order of the design. An entered event
    also records its simulation facts in ``sims``."""
    if eid not in pos:
        return "undetermined", "event_not_in_ladder", _NAN, _NAN
    if not _finite(pred):
        return "undetermined", "forecast_missing", _NAN, _NAN
    i = pos[eid]
    priced, legs, reason = run.pricing.resolve_priced(chunk, i, STRUCTURE, float(pred), FillModel(0.5))
    if reason is not None:
        return ("non_trade" if reason in _NON_TRADE else "undetermined"), reason, _NAN, _NAN
    got = run.pricing.fills.entry(size_width_fills.Trade(chunk, i, eid, STRUCTURE, tuple(legs)), priced)
    if got is None:
        return "undetermined", "entry_quote_unusable", _NAN, _NAN
    # Design 6.1, 6.2, 6.10 (spec stage_b rows, entry_exit): once strikes resolve, a leg status (f_unpriceable,
    # f_rate_unknown, f_no_fair_value) or a guard failure is a counted non-trade, never "undetermined".
    if isinstance(got, size_width_fills.Skip):
        return "non_trade", got.reason, _NAN, _NAN
    sims[eid] = (legs, float(chunk["spot_entry"][i]), pd.Timestamp(chunk["expiry"][i]), int(chunk["dte_exit"][i]))
    return "entered", None, got[0], got[1]


def enter_chunk(run, chunk, events, sims):
    """One ENTRY_COLS row per row of ``events`` (event_id, event_date, pred_move), in the same order."""
    pos = {str(e): i for i, e in enumerate(chunk["event_id"])}
    rows = []
    tick = Progress("stage B TWIN-P entry events", len(events))
    for ev in events.to_dict("records"):
        eid = str(ev["event_id"])
        status, reason, debit, rel = _outcome(run, chunk, pos, eid, ev["pred_move"], sims)
        rows.append([eid, ev["event_date"], STRUCTURE, status, reason, debit, rel])
        tick.tick()
    return pd.DataFrame(rows, columns=ENTRY_COLS)


def enter_twin_p(fill):
    """TWIN-P entry for every plan event of ``fill`` (open_fill_stage's namespace); returns the ENTRY_COLS frame."""
    with _typed(), stage("stage B TWIN-P entry"):
        fill.entry_state, fill.entry_sim = None, {}
        src, plan = fill.sources, fill.sources.plan
        ids = [str(e) for e in plan["event_id"]]
        m0 = src.fetch(size_pnl_readers.PRODUCTION_COLUMNS, ids).assign(event_id=lambda f: f["event_id"].astype(str))
        events = plan[["event_id", "event_date"]].assign(event_id=ids).merge(
            m0[["event_id", "pred_abs_move", "pred_iv_crush_30"]].rename(
                columns={"pred_abs_move": "pred_move", "pred_iv_crush_30": "pred_crush"}), on="event_id", how="left")
        quarters = pd.to_datetime(events["event_date"]).dt.to_period("Q").astype(str)
        total = quarters.nunique()
        tick = Progress("stage B TWIN-P entry quarters", total)
        parts = []
        for number, (label, chunk) in enumerate(size_pnl_ladder.ladder_chunks(src.admitted, plan, src.load_index), 1):
            part = events[quarters == label].sort_values("event_id", kind="mergesort")
            with stage(f"stage B TWIN-P entry quarter {label} {number}/{total} events={len(part)}"):
                parts.append(enter_chunk(fill.run, chunk, part, fill.entry_sim))
            tick.tick()
        rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ENTRY_COLS)
        coverage = fill.run.pricing.fills.quotes.coverage
        counts = (size_width_f_report_inputs.merge_counts(coverage) if coverage
                  else pd.DataFrame(columns=size_width_f_report_inputs.POINT_COLS))
        entry = counts[counts["point"] == "entry"]
        print("[stage_b_entry] entry coverage\n" + entry.to_csv(index=False), file=sys.stderr, end="")
        fill.entry_state = (rows, events)
        tally = Counter(f"{s}:{r}" for s, r in zip(rows["status"], rows["reason"]))
        decision("stage B TWIN-P entry", f"rows={len(rows)} counts={dict(sorted(tally.items()))} "
                 f"rss={size_pnl_ladder._rss_mib():.0f}MiB")
    return rows
