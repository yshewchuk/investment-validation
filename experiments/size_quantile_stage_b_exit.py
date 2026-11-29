"""EXP-190 Stage B slice K3b (exit half): TWIN-P exits under model A, through the driver's fill stage.

Manual-only; the only caller is the Stage B driver (size_quantile_stage_b_run). Refusal order: entry_coverage_unprinted
(the fill holds no entry_state), then taken_not_entered for a duplicate or not-entered id (an id with no "entered" entry
row, unknown ids included), both before any chain load. taken_not_entered is also raised when a reloaded quarter chunk
lacks a taken id, after that quarter's chain load and before any of its events is priced. Taken events are priced
quarter by quarter from the WHOLE quarter of plan events, so each chunk is the entry chunk. Stores no artifact. R6: only
decided trades are passed in; the driver passes none until decisions are stored (K4b) and K5 wires the taken set.
"""
from collections import Counter

import pandas as pd

from engine.v2.research.progress import Progress, decision, stage
from experiments import size_pnl_ladder, size_width_f_rows
from experiments import size_quantile_stage_a as qa
from experiments.size_quantile_stage_b_entry import STRUCTURE

# The private refusal translator of size_quantile_stage_b_fills, reused rather than copied (as the entry module does).
from experiments.size_quantile_stage_b_fills import _typed

EXIT_COLS = ["event_id", "event_date", "exit_date", "structure", "entry_cost", "exit_value", "rung", "lots",
             "pnl_per_share", "pnl_dollars", "exit_fair_mid", "exit_negative", "exit_value_mid", "pnl_dollars_mid"]
EXIT_COLS += [name for name in size_width_f_rows.F_COLS if name not in EXIT_COLS]


def _price(pricing, chunk, eid, debit, ev, event_date, exit_date):
    """The EXIT_COLS row of one taken event at model A; score re-prices the entry and checks it equals ``debit``."""
    mine = pd.DataFrame([{"event_id": eid, "structure": STRUCTURE, "status": "taken", "entry_cost": debit,
                          "alpha": 0.5}])
    primary = pricing.score(chunk, ev, mine, STRUCTURE, 0.5)
    mid, extra = size_width_f_rows.views(pricing, chunk, ev, mine, STRUCTURE, primary)
    extra = extra.drop(columns=[c for c in extra.columns if c in primary.columns and c != "event_id"])
    row = primary.merge(extra, on="event_id", how="left")
    mid_cols = mid[["event_id", "exit_value", "pnl_dollars"]].rename(
        columns={"exit_value": "exit_value_mid", "pnl_dollars": "pnl_dollars_mid"})
    row = row.merge(mid_cols, on="event_id", how="left")
    row["event_date"], row["exit_date"] = event_date, exit_date
    return row


def exit_twin_p(fill, ids):
    """TWIN-P exit rows (EXIT_COLS) for the taken ``ids`` of ``fill``: one row per id, in quarter then event_id order."""
    with _typed(), stage("stage B TWIN-P exit"):
        if getattr(fill, "entry_state", None) is None:
            raise qa._refuse("entry_coverage_unprinted", "the TWIN-P entry coverage is not printed for this fill")
        rows, events = fill.entry_state
        taken = [str(e) for e in ids]
        entered = rows[rows["status"] == "entered"].set_index("event_id")
        duplicates = len(taken) - len(set(taken))
        missing = [e for e in set(taken) if e not in entered.index]
        if duplicates or missing:
            raise qa._refuse("taken_not_entered",
                             f"{duplicates + len(missing)} taken id(s) are duplicates or not entered")
        if not taken:
            decision("stage B TWIN-P exit", "taken=0; no exit quote read, no chain load; rows=0")
            return pd.DataFrame(columns=EXIT_COLS)
        plan = fill.sources.plan
        quarter = pd.to_datetime(plan["event_date"]).dt.to_period("Q").astype(str)
        quarter_of = dict(zip(plan["event_id"].astype(str), quarter))
        exit_of = dict(zip(plan["event_id"].astype(str), pd.to_datetime(plan["exit_date"])))
        taken_quarters = sorted({quarter_of[e] for e in taken})
        in_quarters = plan[quarter.isin(taken_quarters)]
        pricing = fill.run.pricing
        tick = Progress("stage B TWIN-P exit events", len(taken))
        quarter_tick = Progress("stage B TWIN-P exit quarters", len(taken_quarters))
        parts = []
        chunks = size_pnl_ladder.ladder_chunks(fill.sources.admitted, in_quarters, fill.sources.load_index)
        for number, (label, chunk) in enumerate(chunks, 1):
            mine = sorted(e for e in taken if quarter_of[e] == label)
            present = {str(e) for e in chunk["event_id"]}
            if any(e not in present for e in mine):
                raise qa._refuse("taken_not_entered", "a taken event is not in its quarter's ladder chunk")
            with stage(f"stage B TWIN-P exit quarter {label} {number}/{len(taken_quarters)} taken={len(mine)}"):
                for eid in mine:
                    ev = events[events["event_id"] == eid][["event_id", "event_date", "pred_move"]]
                    debit = float(entered.loc[eid, "debit"])
                    parts.append(_price(pricing, chunk, eid, debit, ev, entered.loc[eid, "event_date"], exit_of[eid]))
                    tick.tick()
            quarter_tick.tick()
        frame = pd.concat(parts, ignore_index=True)[EXIT_COLS]
        tally = Counter(frame["rung"])
        decision("stage B TWIN-P exit", f"rows={len(frame)} counts={dict(sorted(tally.items()))} "
                 f"rss={size_pnl_ladder._rss_mib():.0f}MiB")
    return frame
