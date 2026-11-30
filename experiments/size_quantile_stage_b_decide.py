"""EXP-190 Stage B slice K4b: P0 and TF_s decisions on TWIN-P, stored, through the driver's decision stage.

Manual-only; the only caller is the Stage B driver (size_quantile_stage_b_run). Refusals: entry_coverage_unprinted,
sealed_binding_changed (before any lead-1 date, label or facts read), decision_date_invalid, reader refusals, then
tf_ratio_changed and decisions_changed. Writes stage_b_tf_ratio.json, then stage_b_decisions.json naming it by hash.
Cutoff and R-median history = universe candidates' own scores and R only (design 6.2).
"""
import math
import pathlib
from collections import Counter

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

MIN_WINDOW = 100
SOURCES = ("Q", "Q_raw")
OPPOSITE, TAKE = {BUY: SELL, SELL: BUY}, {"taken": True, "non_trade": False}


def _num(x):
    return math.nan if x is None or pd.isna(x) else float(x)


def _outside(mcap, rel):
    return mcap < MCAP_FLOOR or rel > MAX_REL_SPREAD  # design 6.2, defined once; a NaN compares False


def _p0(rec, score, cutoff, mcap, rel):
    """(status, reason) of the P0 rule; ``score`` is (exp_pnl_sim or None, the reason it is None)."""
    if rec["status"] != "entered":
        return rec["status"], rec["reason"]
    if _outside(mcap, rel):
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


def _r(quotes, eid, source):
    row = quotes.get((eid, source))
    if row is None:
        return math.nan, "quantiles_missing"
    if row["status"] != "ok":
        return math.nan, "quantile_" + row["status"]
    q25, q50, q75 = (row["levels"][QCOLS.index(c)] for c in ("q25", "q50", "q75"))
    return ((q75 - q25) / q50, None) if q50 > 1e-9 else (math.nan, "zero_median")


def _tf(rec, p0, r, median):
    if rec["status"] != "entered" or p0[0] == "undetermined" or p0 == ("non_trade", "universe_filter"):
        return p0
    if r[1] is not None:
        return "undetermined", r[1]
    if median is None:
        return "undetermined", "thin_r_history"
    if p0[0] != "taken":
        return p0
    return ("non_trade", "r_above_median") if r[0] > median else ("taken", None)


def _descriptor(arm, source, spec_hash, model, variant):
    config = {"structure": STRUCTURE, "sizing": "forecast_params(M0)", "draws": DRAWS,
              "cutoff_window_months": WINDOW_MONTHS, "cutoff_quantile": QUANTILE, "cutoff_min_values": MIN_WINDOW}
    if arm == "TF":
        config.update(r_window_months=WINDOW_MONTHS, r_min_values=MIN_WINDOW)
    return {"arm": arm, "source": source, "family": "twin", "configuration": config, "spec_hash": spec_hash,
            "fvf_id": model["fvf_id"], "constants_id": model["constants_id"], "variant": variant}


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


def decide_twin_p(fill, quantiles, spec, spec_hash, run_inputs_hash, out_dir):
    """Decides P0 and TF_s on TWIN-P; publishes both documents into ``out_dir``; returns {"decisions", "tf_ratio"}."""
    with _typed(), stage("stage B decisions"):
        if getattr(fill, "entry_state", None) is None:
            raise qa._refuse("entry_coverage_unprinted", "the TWIN-P entry coverage is not printed for this fill")
        src, quant = fill.sources, quantiles["document"]
        if quant["inputs"]["sealed_binding"] != src.sealed_binding:
            raise qa._refuse("sealed_binding_changed", "the quantile document is bound to another sealed panel")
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
        uni = {e: info[e]["status"] == "entered" and not math.isnan(mcap[e]) and not math.isnan(rel[e])
               and not _outside(mcap[e], rel[e]) for e in info}
        p0_hist = pd.DataFrame([(info[e]["event_date"], info[e]["structure"], v) for e, (v, _) in scores.items()
                                if uni[e] and v is not None], columns=["event_date", "structure", "exp_pnl_sim"])
        key = {e: (info[e]["structure"], pd.Timestamp(r["event_date"]).strftime("%Y-%m")) for e, r in info.items()}
        bars = {(s, m): trailing_cutoff(p0_hist[p0_hist["structure"] == s], m + "-01", window_months=WINDOW_MONTHS,
                                        quantile=QUANTILE, min_window=MIN_WINDOW) for s, m in sorted(set(key.values()))}
        p0 = {e: _p0(info[e], scores.get(e, (None, None)), bars[key[e]], mcap[e], rel[e]) for e in info}
        quotes = {(str(q["event_id"]), q["source"]): q for q in quant["rows"]}
        ratio = {(e, s): _r(quotes, e, s) for e in info for s in SOURCES}
        medians = {}
        for s in SOURCES:
            hist = pd.DataFrame([(info[e]["event_date"], ratio[e, s][0]) for e in info
                                 if uni[e] and math.isfinite(ratio[e, s][0])], columns=["event_date", "exp_pnl_sim"])
            medians.update({(s, m): trailing_cutoff(hist, m + "-01", window_months=WINDOW_MONTHS, quantile=0.5,
                                                    min_window=MIN_WINDOW) for m in {m for _, m in key.values()}})
        outcome = {("P0", None): p0}
        for s in SOURCES:
            outcome[("TF", s)] = {e: _tf(info[e], p0[e], ratio[e, s], medians[s, key[e][1]]) for e in info}
        model, variant = fill_spec(spec)
        decisions, arms, tallies = [], {}, {}
        for (arm, source), status_of in outcome.items():
            desc = _descriptor(arm, source, spec_hash, model, variant)
            arm_id = content_hash(desc)
            arms[arm_id] = desc
            tallies[arm if source is None else f"{arm}_{source}"] = dict(
                sorted(Counter(f"{s}:{r}" for s, r in status_of.values()).items()))
            for e in sorted(info):
                (status, reason), score = status_of[e], scores.get(e, (None, None))[0]
                debit = _num(info[e]["debit"])
                decisions.append({"arm_id": arm_id, "event_id": e, "structure": info[e]["structure"],
                                  "month": key[e][1], "status": status, "reason": reason, "score": score,
                                  "cutoff": bars[key[e]] if score is not None else None, "take": TAKE.get(status),
                                  "debit": None if math.isnan(debit) else debit})
        label_rows = sorted([str(e), float(r["abs_move"]), float(r["crush_pct_iv30"]),
                             pd.Timestamp(r["available"]).strftime("%Y-%m-%d")] for e, r in labels.iterrows())
        facts_rows = sorted([str(e), _num(f["pre_iv30"]), _num(f["mcap_usd"])] for e, f in facts.iterrows())
        date_rows = sorted([str(e), pd.Timestamp(d).strftime("%Y-%m-%d")] for e, d in days.items())
        entry_rows = []
        for rec in rows.to_dict("records"):
            e = str(rec["event_id"])
            sim = fill.entry_sim.get(e)
            sim_row = None if sim is None else [sim[1], sim[2].strftime("%Y-%m-%d"), sim[3],
                                                [[l["strike"], l["side"], l["qty"]] for l in sim[0]]]
            entry_rows.append([e, pd.Timestamp(rec["event_date"]).strftime("%Y-%m-%d"), rec["status"], rec["reason"],
                               _num(rec["debit"]), _num(rec["rel_spread"]), _num(events.at[e, "pred_move"]),
                               _num(events.at[e, "pred_crush"]), sim_row])
        inputs = {"spec_hash": spec_hash, "run_inputs_hash": run_inputs_hash, "quantiles_hash": quant["content_hash"],
                  "fill_inputs_hash": fill.receipt["content_hash"], "sealed_binding": src.sealed_binding,
                  "crush_snapshot_id": src.crush_snapshot_id, "m0_table_hash": src.production_table_hash,
                  "m0_binding": production["binding"], "labels_hash": content_hash(qa._plain(label_rows)),
                  "facts_hash": content_hash(qa._plain(facts_rows)),
                  "decision_dates_hash": content_hash(qa._plain(date_rows)),
                  "entry_hash": content_hash(qa._plain(sorted(entry_rows))),
                  "fvf_id": model["fvf_id"], "constants_id": model["constants_id"], "variant": variant}
        tf_rows = [{"event_id": e, "source": s, "r": ratio[e, s][0], "median": medians[s, key[e][1]],
                    "p0_status": p0[e][0], "p0_reason": p0[e][1]} for s in SOURCES for e in sorted(info)]
        out = pathlib.Path(out_dir)
        with stage("stage B publish"):
            tf_doc = qa._publish(out, {"schema_version": "stage_b_tf_ratio.v1", "inputs": inputs, "rows": tf_rows},
                                 "stage_b_tf_ratio.json", "tf_ratio_changed")
            doc = qa._publish(out, {"schema_version": "stage_b_decisions.v1", "inputs": inputs,
                                    "tf_ratio_hash": tf_doc["content_hash"], "arms": arms, "rows": decisions},
                              "stage_b_decisions.json", "decisions_changed")
        entered = int((rows["status"] == "entered").sum())
        decision("stage B decisions", f"entered={entered} donor_pool_builds={builds} "
                 + " ".join(f"{name}={tally}" for name, tally in tallies.items())
                 + f" rss={size_pnl_ladder._rss_mib():.0f}MiB")
    return {"decisions": doc, "tf_ratio": tf_doc}
