"""EXP-190 Stage B slice K4a: P0 decisions on TWIN-P, through the driver's decision stage.

Manual-only; the only caller is the Stage B driver (size_quantile_stage_b_run). Refusal order: entry_coverage_unprinted,
decision_date_invalid (before any label read), then the upstream M0, label and facts reader refusals. Stores no artifact:
K4b stores decisions with TF_s and the receipt (M0 binding included). Cutoff history = universe candidates' scores only,
as pre-registered: spec take_rule and design 6.2 "own earlier universe scores" (universe: mcap, spread; NOT every score).
"""
import math
from collections import Counter

import numpy as np
import pandas as pd

from engine.entry_rules import MAX_REL_SPREAD, MCAP_FLOOR
from engine.pnl_sim import MIN_POOL, QUANTILE, WINDOW_MONTHS, ResidualPool, expected_pnl, trailing_cutoff
from engine.structures import BUY, SELL
from engine.v2.research.progress import Progress, decision, stage
from experiments import size_pnl_ladder, size_pnl_readers as readers, size_quantile_stage_a as qa
from experiments.size_pnl_pool import pool_history
from experiments.size_quantile_baselines import lead1_decision_dates
from experiments.size_quantile_stage_b_fills import _typed

DECISION_COLS = ["event_id", "structure", "month", "status", "reason", "score", "cutoff", "take", "debit"]
MIN_WINDOW = 100
OPPOSITE, TAKE = {BUY: SELL, SELL: BUY}, {"taken": True, "non_trade": False}


def _num(x):
    return math.nan if x is None or pd.isna(x) else float(x)


def _p0(rec, score, cutoff, mcap, rel):
    """(status, reason) of the P0 rule; ``score`` is (exp_pnl_sim or None, the reason it is None)."""
    if rec["status"] != "entered":
        return rec["status"], rec["reason"]
    if mcap < MCAP_FLOOR or rel > MAX_REL_SPREAD:   # a NaN fact compares False: one known failing term is enough
        return "non_trade", "universe_filter"
    value, why = score
    if value is None:
        return "undetermined", why
    if cutoff is None:
        return "undetermined", "thin_history"
    if math.isnan(rel):
        return "undetermined", "missing_spread"
    if math.isnan(mcap):
        return "undetermined", "missing_mcap"
    if value < cutoff:
        return "non_trade", "below_cutoff"
    return "taken", None


def _scores(fill, src, days, info, production, labels, facts, events):
    """({event_id: (exp_pnl_sim or None, reason)}, donor pool builds); the held pool is rebuilt on a donor-count change."""
    available = pd.to_datetime(labels["available"])
    sorted_days = np.sort(available.to_numpy())
    exit_of = dict(zip(src.plan["event_id"].astype(str), pd.to_datetime(src.plan["exit_date"])))
    out, pool, held, builds = {}, None, -1, 0
    tick = Progress("stage B decision scores", len(days))
    for eid in sorted(days.index, key=lambda e: (days[e], e)):
        rec, iv = info[eid], _num(facts.at[eid, "pre_iv30"])
        if not (math.isfinite(iv) and iv > 0):
            out[eid] = (None, "missing_pre_iv30")
        else:
            day = pd.Timestamp(days[eid])
            n = int(np.searchsorted(sorted_days, day.to_datetime64(), "right"))
            if n != held:
                held, builds = n, builds + 1
                pool = ResidualPool(pool_history(production["frame"], labels[available <= day], floor=None))
            legs, spot, expiry, dte = fill.entry_sim[eid]
            dte = (expiry - exit_of[eid]).days if dte < 0 else dte
            exits = [{"strike": l["strike"], "side": OPPOSITE[l["side"]], "qty": l["qty"]}
                     for l in legs if l["qty"] > 0]
            edate = pd.Timestamp(rec["event_date"])
            got = expected_pnl(exit_legs=exits, spot=spot, entry_cost=rec["debit"], pre_iv30=iv,
                               pred_abs_move=events.at[eid, "pred_move"], pred_iv_crush=events.at[eid, "pred_crush"],
                               dte_exit=dte, event_date=edate, pool=pool, key=eid)
            if got is None or not math.isfinite(got["exp_pnl_sim"]):
                out[eid] = (None, "thin_pool" if pool.before(edate) < MIN_POOL else "unsimulable")
            else:
                out[eid] = (got["exp_pnl_sim"], None)
        tick.tick()
    return out, builds


def decide_twin_p(fill):
    """The DECISION_COLS frame of the P0 decisions on TWIN-P for the entries of ``fill``; stores nothing."""
    with _typed(), stage("stage B decisions"):
        if getattr(fill, "entry_state", None) is None:
            raise qa._refuse("entry_coverage_unprinted", "the TWIN-P entry coverage is not printed for this fill")
        src = fill.sources
        rows, events = fill.entry_state
        days = lead1_decision_dates(src.target_events, list(rows.loc[rows["status"] == "entered", "event_id"]))
        with stage("stage B M0 and labels read"):
            production = readers.read_production(src.fetch, src.admitted, expected_hash=src.production_hash,
                                                 table_hash=src.production_table_hash)
            labels = readers.read_labels(src.fetch, src.admitted)
        with stage("stage B facts read"):
            facts = src.facts(list(rows["event_id"])).rename(index=str)
        events = events.assign(event_id=events["event_id"].astype(str)).set_index("event_id")
        info = {str(r["event_id"]): r for r in rows.to_dict("records")}
        with stage("stage B scores"):
            scores, builds = _scores(fill, src, days, info, production, labels, facts, events)
        mcap = {e: _num(facts.at[e, "mcap_usd"]) for e in info}
        rel = {e: _num(r["rel_spread"]) for e, r in info.items()}
        uni = {e: r["status"] == "entered" and mcap[e] >= MCAP_FLOOR and rel[e] <= MAX_REL_SPREAD
               for e, r in info.items()}
        p0_hist = pd.DataFrame([(info[e]["event_date"], info[e]["structure"], v) for e, (v, _) in scores.items()
                                if uni[e] and v is not None], columns=["event_date", "structure", "exp_pnl_sim"])
        key = {e: (info[e]["structure"], pd.Timestamp(r["event_date"]).strftime("%Y-%m")) for e, r in info.items()}
        bars = {(s, m): trailing_cutoff(p0_hist[p0_hist["structure"] == s], m + "-01", window_months=WINDOW_MONTHS,
                                        quantile=QUANTILE, min_window=MIN_WINDOW) for s, m in sorted(set(key.values()))}
        p0 = {e: _p0(info[e], scores.get(e, (None, None)), bars[key[e]], mcap[e], rel[e]) for e in info}
        records = []
        for e in sorted(info):
            rec, score = info[e], scores.get(e, (None, None))[0]
            status, reason = p0[e]
            debit = _num(rec["debit"])
            records.append({"event_id": e, "structure": rec["structure"],
                            "month": key[e][1], "status": status, "reason": reason,
                            "score": score, "cutoff": bars[key[e]] if score is not None else None,
                            "take": TAKE.get(status), "debit": None if math.isnan(debit) else debit})
        tally = dict(sorted(Counter(f"{s}:{r}" for s, r in p0.values()).items()))
        decision("stage B decisions", f"targets={len(days)} donor_pool_builds={builds} P0={tally} "
                 f"rss={size_pnl_ladder._rss_mib():.0f}MiB")
    return pd.DataFrame(records, columns=DECISION_COLS, dtype=object)
