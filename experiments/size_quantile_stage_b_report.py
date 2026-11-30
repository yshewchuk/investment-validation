"""EXP-190 Stage B slice K5: exit scope, stage_b_outcomes.json, then (last) a stage_b_report.json with no verdict.
Manual-only; the only caller is the Stage B driver. Refusals in order: causality_limit_missing (before any exit quote),
outcomes_changed, outcomes_cutoff_invalid, outcomes_exit_date_invalid, report_changed."""
import contextlib
import hashlib
import math
import pathlib
import re
from collections import Counter
from datetime import date

import pandas as pd

from engine.v2.research.progress import decision, stage
from experiments import size_pnl_ladder
from experiments import size_quantile_stage_a as qa  # publisher, refusal: private until #3198
from experiments.fair_value_fills import VARIANTS
from experiments.size_quantile_run import SMOKE_SALT

OUTCOMES_NAME, REPORT_NAME = "stage_b_outcomes.json", "stage_b_report.json"
VIEWS = {"A": ("entry_cost", "exit_value"), "mid": ("entry_cost_mid", "exit_value_mid"),  # (debit, proceeds) columns
         "harsh": ("entry_cost_harsh", "exit_value_harsh"),
         **{v: (f"entry_cost_{v}", f"exit_value_{v}") for v in VARIANTS}}
REPORTED = ("A", "mid", "harsh")
NO_VERDICT = "none: no success rule is applied (control E and the success rule are later slices)"


def exit_scope(plan, decisions, spec, tickers):
    """The stored decision rows to exit and report; ``tickers`` (the smoke) keeps that many by smallest sha256 rank."""
    try:
        (limit,) = [a["f6_fill"]["fit_disclosure"]["causality_limit"] for a in spec["amendments"]
                    if a.get("id") == "A1b"]
    except (KeyError, TypeError, ValueError, AttributeError):
        limit = None
    if not (isinstance(limit, str) and limit):
        raise qa._refuse("causality_limit_missing", "the spec lacks model A's causality limit in its A1b entry")
    ticker_of = dict(zip(plan["event_id"].astype(str), plan["ticker"].astype(str)))
    chosen = None
    if tickers is not None:
        chosen = sorted(set(ticker_of.values()),
                        key=lambda t: (hashlib.sha256(f"{t}|{SMOKE_SALT}".encode()).hexdigest(), t))[:tickers]
    rows = [r for r in decisions["rows"] if chosen is None or ticker_of[r["event_id"]] in chosen]
    taken = sorted({r["event_id"] for r in rows if r["status"] == "taken"})
    before = (pd.to_datetime(plan["exit_date"]).max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    decision("stage B exit scope", f"plan_tickers={len(set(ticker_of.values()))} "
             f"smoke_tickers={None if chosen is None else len(chosen)} rows={len(rows)} taken={len(taken)}")
    return {"rows": rows, "taken": taken, "smoke_tickers": chosen, "causality_limit": limit, "exits_before": before}


def _day(value, reason):
    with contextlib.suppress(ValueError):
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value).isoformat()
    raise qa._refuse(reason, "not a YYYY-MM-DD date")


def read_exits(outcomes, before):
    """Outcome rows with an exit date strictly before ``before``; every date is checked before any row is released."""
    cutoff = _day(before, "outcomes_cutoff_invalid")
    dated = [(_day(r.get("exit_date"), "outcomes_exit_date_invalid"), r) for r in outcomes["rows"]]
    return [r for day, r in dated if day < cutoff]


def _view(row, debit_col, proceeds_col):
    debit, proceeds = float(row[debit_col]), float(row[proceeds_col])
    valued = math.isfinite(debit) and math.isfinite(proceeds) and debit > 0
    return {"debit": debit, "proceeds": proceeds, "return": (proceeds - debit) / debit if valued else None}


def _outcome(taken, row):
    return {"arm_id": taken["arm_id"], "event_id": taken["event_id"], "structure": taken["structure"],
            "exit_status": row["rung"], "exit_status_ladder": row["rung_ladder"],
            "exit_date": pd.Timestamp(row["exit_date"]).strftime("%Y-%m-%d"),
            "exit_fair_mid": bool(row["exit_fair_mid"]), "exit_negative": bool(row["exit_negative"]),
            "views": {name: _view(row, *cols) for name, cols in VIEWS.items()}}


def _summary(arms, rows, released, sources):
    """One report row per arm and event year; a trade with no defined return is counted as unvalued, never dropped."""
    groups = {}
    for r in rows:
        groups.setdefault((r["arm_id"], r["month"][:4]), []).append(r)
    out = []
    for (arm_id, year), mine in groups.items():
        arm, source = arms[arm_id]["arm"], arms[arm_id]["source"]
        trades = [released[arm_id, r["event_id"]] for r in mine if r["status"] == "taken"]
        why = {s: dict(sorted(Counter(r["reason"] for r in mine if r["status"] == s).items()))
               for s in ("non_trade", "undetermined")}
        returns = {v: [t["views"][v]["return"] for t in trades if t["views"][v]["return"] is not None]
                   for v in REPORTED}
        out.append({"arm_id": arm_id, "arm": arm, "source": source,
                    "role": "control" if source is None else sources[source]["role"], "year": year,
                    "candidates": len(mine), "trades": len(trades), "declines": sum(why["non_trade"].values()),
                    "declines_by_reason": why["non_trade"], "undetermined": sum(why["undetermined"].values()),
                    "undetermined_by_reason": why["undetermined"],
                    "mean_return": {v: math.fsum(x) / len(x) if x else None for v, x in returns.items()},
                    "unvalued": {v: len(trades) - len(x) for v, x in returns.items()}})
    return sorted(out, key=lambda r: (r["arm"], r["source"] or "", r["year"]))


def score_and_report(scope, exits, decisions, receipt, tickers, out_dir):
    """Publishes the outcomes of the taken decision rows, then the report from the exits its reader releases."""
    out = pathlib.Path(out_dir)
    inputs = {k: decisions["inputs"][k] for k in ("spec_hash", "run_inputs_hash", "fill_inputs_hash")}
    inputs["decisions_hash"] = decisions["content_hash"]
    with stage("stage B outcomes"):
        by_event = {str(r["event_id"]): r for r in exits.to_dict("records")}
        rows = [_outcome(r, by_event[r["event_id"]]) for r in scope["rows"] if r["status"] == "taken"]
        outcomes = qa._publish(out, {"schema_version": "stage_b_outcomes.v1", "inputs": inputs,
                                     "smoke_tickers": scope["smoke_tickers"], "rows": rows},
                               OUTCOMES_NAME, "outcomes_changed")
        decision("stage B outcomes", f"rows={len(rows)} "
                 f"exit_status={dict(sorted(Counter(r['exit_status'] for r in rows).items()))}")
    with stage("stage B report"):
        released = {(r["arm_id"], r["event_id"]): r for r in read_exits(outcomes, scope["exits_before"])}
        sources = {s: {"deciding": v["deciding"], "role": "deciding" if v["deciding"] else "informational"}
                   for s, v in receipt["sources"].items()}
        report = qa._publish(out, {"schema_version": "stage_b_report.v1", "inputs": inputs,
                                   "outcomes_hash": outcomes["content_hash"], "label": receipt["label"],
                                   "sources": sources, "causality_limit": scope["causality_limit"],
                                   "verdict": NO_VERDICT, "tickers": tickers,
                                   "smoke_tickers": scope["smoke_tickers"], "exits_before": scope["exits_before"],
                                   "rows": _summary(decisions["arms"], scope["rows"], released, sources)},
                             REPORT_NAME, "report_changed")
        decision("stage B report", f"trades={len(rows)} rss={size_pnl_ladder._rss_mib():.0f}MiB")
    return report
