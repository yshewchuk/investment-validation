"""EXP-190 Stage B slice K4: P0 and TF_s decisions on TWIN-P, through the driver's decision stage.

Manual-only; the only caller is the Stage B driver (size_quantile_stage_b_run). Refusal order: entry_coverage_unprinted,
sealed_binding_changed, decision_date_invalid (before any label read), then the upstream reader refusals (M0, labels,
facts), then publish tf_ratio_changed, decisions_changed. Nothing is written until every row is computed; tf_ratio is
published first and decisions binds its content hash. Universe history = scores of universe candidates only (design 6.2;
size_pnl_shortvol.decide keeps every score). A universe event for TF's median has its TWIN-P candidate in the universe.
"""
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from engine.entry_rules import MAX_REL_SPREAD, MCAP_FLOOR
from engine.pnl_sim import DRAWS, MIN_POOL, QUANTILE, WINDOW_MONTHS, ResidualPool, expected_pnl, trailing_cutoff
from engine.structures import BUY, SELL
from engine.v2.foundation import content_hash
from engine.v2.research.progress import Progress, decision, stage
from experiments import size_pnl_ladder, size_pnl_readers as readers, size_quantile_stage_a as qa
from experiments.size_pnl_pool import pool_history
from experiments.size_quantile_baselines import lead1_decision_dates
from experiments.size_quantile_calibration import QCOLS
from experiments.size_quantile_stage_b_entry import STRUCTURE
from experiments.size_quantile_stage_b_fills import _typed, fill_spec

SOURCES, ARMS = ("Q", "Q_raw"), (("P0", None), ("TF_Q", "Q"), ("TF_Q_raw", "Q_raw"))
MIN_WINDOW, ZERO_MEDIAN = 100, 1e-9
OPPOSITE, TAKE = {BUY: SELL, SELL: BUY}, {"taken": True, "non_trade": False}


def _num(x):
    return math.nan if x is None or pd.isna(x) else float(x)


def _r(quotes, eid, source):
    """(R, reason): (q75 - q25) / q50 of the event's quantile row under ``source``, or why it has none."""
    row = quotes.get((source, eid))
    if row is None or row["status"] != "ok":
        return math.nan, ("quantiles_missing" if row is None else "quantile_" + row["status"])
    q25, q50, q75 = (row["levels"][QCOLS.index(c)] for c in ("q25", "q50", "q75"))
    return (math.nan, "zero_median") if q50 <= ZERO_MEDIAN else ((q75 - q25) / q50, None)


def _p0(rec, score, cutoff, mcap, rel):
    """(status, reason) of the P0 rule; ``score`` is (exp_pnl_sim or None, the reason it is None)."""
    if rec["status"] != "entered":
        return rec["status"], rec["reason"]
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
    if not (mcap >= MCAP_FLOOR and rel <= MAX_REL_SPREAD):
        return "non_trade", "universe_filter"
    return "taken", None


def _tf(rec, p0, r, median):
    """(status, reason) of the TF rule for one source; ``r`` is (R, the reason it is unavailable)."""
    if p0[0] == "undetermined" or rec["status"] != "entered":
        return p0
    value, why = r
    if why is not None:
        return "undetermined", why
    if median is None:
        return "undetermined", "thin_r_history"
    if p0[0] != "taken":
        return p0
    return ("non_trade", "r_above_median") if value > median else ("taken", None)


def _sim(sim):
    """The simulation facts K4 binds for an entered event; None when the event has none."""
    if sim is None:
        return None
    legs, spot, expiry, dte = sim
    return [spot, pd.Timestamp(expiry).strftime("%Y-%m-%d"), dte, [[l["strike"], l["side"], l["qty"]] for l in legs]]


def _tally(res):
    return dict(sorted(Counter(f"{s}:{r}" for s, r in res.values()).items()))


def _scores(fill, src, days, info, production, labels, facts, events):
    """({event_id: (exp_pnl_sim or None, reason)} for the entered events, donor pool builds). Targets are scored in
    (decision date, event_id) order; the one held pool is rebuilt only when the eligible donor count changes."""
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
            exits = [{"strike": l["strike"], "side": OPPOSITE[l["side"]], "qty": l["qty"]} for l in legs if l["qty"] > 0]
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


def decide_twin_p(fill, quantiles, spec, spec_hash, run_inputs_hash, out_dir):
    """Publishes stage_b_tf_ratio.json, then stage_b_decisions.json, for the TWIN-P entries of ``fill``; returns both."""
    with _typed(), stage("stage B decisions"):
        if getattr(fill, "entry_state", None) is None:
            raise qa._refuse("entry_coverage_unprinted", "the TWIN-P entry coverage is not printed for this fill")
        src, doc = fill.sources, quantiles["document"]
        if doc["inputs"]["sealed_binding"] != src.sealed_binding:
            raise qa._refuse("sealed_binding_changed", "the quantile document is bound to another sealed panel")
        rows, events = fill.entry_state
        entered = list(rows.loc[rows["status"] == "entered", "event_id"])
        days = lead1_decision_dates(src.target_events, entered)
        with stage("stage B M0 and labels read"):
            production = readers.read_production(src.fetch, src.admitted, expected_hash=src.production_hash,
                                                 table_hash=src.production_table_hash)
            labels = readers.read_labels(src.fetch, src.admitted)
        with stage("stage B facts read"):
            facts = src.facts(list(rows["event_id"]))
            facts.index = facts.index.astype(str)
        events = events.assign(event_id=events["event_id"].astype(str)).set_index("event_id")
        info = {str(r["event_id"]): r for r in rows.to_dict("records")}
        with stage("stage B scores"):
            scores, builds = _scores(fill, src, days, info, production, labels, facts, events)
        mcap = {e: _num(facts.at[e, "mcap_usd"]) for e in info}
        rel = {e: _num(r["rel_spread"]) for e, r in info.items()}
        uni = {e: r["status"] == "entered" and mcap[e] >= MCAP_FLOOR and rel[e] <= MAX_REL_SPREAD
               for e, r in info.items()}
        p0_hist = pd.DataFrame([{"event_date": info[e]["event_date"], "exp_pnl_sim": scores[e][0]} for e in scores
                                if uni[e] and scores[e][0] is not None])
        cut = {e: trailing_cutoff(p0_hist, info[e]["event_date"], window_months=WINDOW_MONTHS, quantile=QUANTILE,
                                  min_window=MIN_WINDOW) for e in info}
        p0 = {e: _p0(info[e], scores.get(e, (None, None)), cut[e], mcap[e], rel[e]) for e in info}
        quotes = {(q["source"], str(q["event_id"])): q for q in doc["rows"]}
        rr, med = {}, {}
        for s in SOURCES:
            rr[s] = {e: _r(quotes, e, s) for e in info}
            hist = pd.DataFrame([{"event_date": info[e]["event_date"], "exp_pnl_sim": rr[s][e][0]} for e in info
                                 if uni[e] and math.isfinite(rr[s][e][0])])
            med[s] = {e: trailing_cutoff(hist, info[e]["event_date"], window_months=WINDOW_MONTHS, quantile=0.5,
                                         min_window=MIN_WINDOW) for e in info}
        tf = {s: {e: _tf(info[e], p0[e], rr[s][e], med[s][e]) for e in info} for s in SOURCES}
        fill_map, variant = fill_spec(spec)
        res_of = {name: p0 if source is None else tf[source] for name, source in ARMS}
        arms, decisions = {}, []
        for name, source in ARMS:
            cfg = {"structure": STRUCTURE, "sizing": "forecast_params(M0)", "draws": DRAWS,
                   "cutoff_window_months": WINDOW_MONTHS, "cutoff_quantile": QUANTILE, "cutoff_min_values": MIN_WINDOW}
            if source is not None:
                cfg.update(r_window_months=WINDOW_MONTHS, r_min_values=MIN_WINDOW)
            desc = {"arm": "P0" if source is None else "TF", "source": source, "family": "twin", "configuration": cfg,
                    "spec_hash": spec_hash, "fvf_id": fill_map["fvf_id"], "constants_id": fill_map["constants_id"],
                    "variant": variant}
            arm_id = content_hash(desc)
            arms[arm_id] = desc
            for e in sorted(info):
                rec, score = info[e], scores.get(e, (None, None))[0]
                status, reason = res_of[name][e]
                decisions.append({"arm_id": arm_id, "event_id": e, "structure": rec["structure"],
                                  "month": pd.Timestamp(rec["event_date"]).strftime("%Y-%m"), "status": status,
                                  "reason": reason, "score": score, "cutoff": cut[e] if score is not None else None,
                                  "take": TAKE.get(status), "debit": _num(rec["debit"])})
        tf_rows = [{"event_id": e, "source": s, "r": rr[s][e][0], "median": med[s][e], "p0_status": p0[e][0],
                    "p0_reason": p0[e][1]} for s in SOURCES for e in sorted(info)]
        held = [[e, pd.Timestamp(r["event_date"]).strftime("%Y-%m-%d"), r["status"], r["reason"], r["debit"],
                 r["rel_spread"], events.at[e, "pred_move"], events.at[e, "pred_crush"], _sim(fill.entry_sim.get(e))]
                for e, r in sorted(info.items())]
        inputs = {"spec_hash": spec_hash, "run_inputs_hash": run_inputs_hash, "quantiles_hash": doc["content_hash"],
                  "fill_inputs_hash": fill.receipt["content_hash"], "sealed_binding": src.sealed_binding,
                  "crush_snapshot_id": src.crush_snapshot_id, "m0_table_hash": src.production_table_hash,
                  "m0_binding": production["binding"],
                  "labels_hash": content_hash(qa._plain(sorted(
                      [str(e), a, c, str(v)] for e, a, c, v in zip(labels.index, labels["abs_move"],
                                                                    labels["crush_pct_iv30"], labels["available"])))),
                  "facts_hash": content_hash(qa._plain(sorted(
                      [str(e), p, m] for e, p, m in zip(facts.index, facts["pre_iv30"], facts["mcap_usd"])))),
                  "decision_dates_hash": content_hash(sorted([e, pd.Timestamp(d).strftime("%Y-%m-%d")]
                                                             for e, d in days.items())),
                  "entry_hash": content_hash(qa._plain(held)), "fvf_id": fill_map["fvf_id"],
                  "constants_id": fill_map["constants_id"], "variant": variant}
        with stage("stage B publish"):
            tf_doc = qa._publish(Path(out_dir), {"schema_version": "stage_b_tf_ratio.v1", "inputs": inputs,
                                                 "rows": tf_rows}, "stage_b_tf_ratio.json", "tf_ratio_changed")
            dec_doc = qa._publish(Path(out_dir), {"schema_version": "stage_b_decisions.v1", "inputs": inputs,
                                                  "tf_ratio_hash": tf_doc["content_hash"], "arms": arms,
                                                  "rows": decisions}, "stage_b_decisions.json", "decisions_changed")
        summary = " ".join(f"{name}={_tally(res_of[name])}" for name, _ in ARMS)
        decision("stage B decisions", f"targets={len(entered)} donor_pool_builds={builds} {summary} "
                 f"rss={size_pnl_ladder._rss_mib():.0f}MiB")
    return {"decisions": dec_doc, "tf_ratio": tf_doc}
