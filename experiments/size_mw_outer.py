"""EXP-191 S1b outer stage: the M0 2025 stage at k = 1 under model A. Manual-only: no production entrypoint calls it.
Refusals in order: prereg, the outer window from the spec's periods, bounded, sources, M0 only, the F run (before any quote read), the
prepared population (the whole M0 table), the committed M0 inner summary (inner_incomplete). Nothing is written before the checks.
Each output month is frozen (R6) before its labels are read; the outer summary is written last (the commit)."""
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

from engine.pnl_sim import DRAWS
from engine.v2.foundation import content_hash
from engine.v2.ops.errors import fail
from experiments import size_mw_inner as inner, size_mw_prepare as prepare, size_mw_prereg, size_pnl_decisions as decisions, size_pnl_driver as base
from experiments import size_pnl_readers as readers, size_pnl_receipts as receipts, size_width_driver as driver
from experiments import size_width_f_select as select, size_width_f_store as store
from experiments.size_pnl_pool import build_pool
from experiments.size_pnl_shortvol import Refusal

def _outer_window(receipt):
    """The outer year from the spec's periods (the last item, four digits) when (Y-01-01, (Y+1)-01-01) is the shared loader's OUTER; else windows_invalid."""
    periods = receipt.get("periods")
    year = periods[-1] if isinstance(periods, list) and periods and isinstance(periods[-1], str) else ""
    if not (re.fullmatch(r"[0-9]{4}", year) and (f"{year}-01-01", f"{int(year) + 1}-01-01") == tuple(base.OUTER)):
        raise fail("INVALID_EXPERIMENT_SPEC", "the spec's periods must end with the outer year, whose window must be the shared loader's", details={"reason": "windows_invalid"})
    return year

def _inner_summary(out, inputs_hash):
    """The committed M0 inner summary of these inputs, with its sources still bound; any failure to read or bind it is inner_incomplete."""
    try:
        body = receipts.load_receipt(out / "models" / "M0" / "receipts" / "inner_summary.json")
        if not (body["stage"] == "inner" and body["model"] == "M0" and body["inputs_hash"] == inputs_hash and inner._sources_bind(body["sources"])): raise ValueError("not the M0 inner stage of these inputs")
        return body
    except (Refusal, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise inner._refuse("inner_incomplete", "the M0 inner stage is missing, unreadable or bound to other inputs or sources") from exc

def run(src, out_dir, *, model, f_inputs, prereg=size_mw_prereg.require_preregistration) -> dict:
    """The M0 outer stage at k = 1: per 2025 month, freeze then score and label; then the stage summary (written last)."""
    receipt = prereg(); year = _outer_window(receipt)
    if os.environ.get("BOUNDED_RUN_NESTED") != "1": raise fail("RESOURCE_UNAVAILABLE", "run under tools/bounded_run.py --heavy", details={"reason": "not_bounded"})
    base.check_sources(src); inner.check_model(model)
    started = time.monotonic(); print(f"[size_mw] stage=outer start rss={base._rss_mb():.0f}MB", file=sys.stderr)
    f = select.open_run(receipt["fill_model"], f_inputs, src.plan_frame, src.snapshot_id)  # refuses before any quote read
    if f is None: raise inner._refuse("fill_model_missing", "the spec selects no fill model; M0 is priced under model A")
    out = Path(out_dir)
    pop, stored = inner._population(out, receipt, len(src.plan_frame))
    loaded = driver._load(src, "outer", None, receipt)
    if loaded["inputs_hash"] != pop["inputs"]["inputs_hash"]: raise inner._refuse("population_changed", "the M0 inputs differ from the prepared population's")
    table = loaded["table"][loaded["table"].index.astype(str).isin(set(src.plan_frame["event_id"].astype(str)))]
    inner._check_forecasts(table, stored)  # the whole table, 2025 forecasts included
    bound = {"population_receipt": pop["content_hash"], "population_sha256": pop["population_sha256"], "fill_model": f.binding}
    inputs_hash = content_hash({**bound, "load": loaded["inputs_hash"]})
    inner_summary = _inner_summary(out, inputs_hash)
    (mdir := out / "models" / "M0").mkdir(parents=True, exist_ok=True)
    base._receipt(mdir / "receipts" / "inputs_outer.json", {**loaded["inputs"], **bound, **f.recorded, "inputs_hash": inputs_hash, "model": "M0", "inner_summary": inner_summary["content_hash"]}, "inputs_receipt_changed")
    sweep = inner._AtP(ks=(1.0,), pricing=f.pricing, ladder=True)
    sweep.store = store.open_store(mdir, "outer", sweep.pricing)
    start = pd.Timestamp(base.OUTER[0])
    months = list(driver._months(src, loaded["plan"], table, loaded["facts_all"], loaded["exits"], start))  # months before start are gate history only
    print(f"[size_mw] outer materialised months={len(months)} rss={base._rss_mb():.0f}MB", file=sys.stderr)
    sweep.store.print_entry_coverage(c for c, _e, _o in months)  # before any exit quote or outcome is priced
    total, record, labels, fresh_labels, read_to = driver._total(loaded["plan"]), {}, loaded["labels"], [], start  # labels: every one before start
    for done, (chunk, events, output) in enumerate(months, start=1):
        period = driver._period(events)
        if read_to < period.start_time:  # a gap with no scoped event: its labels are read now, it has no decisions to freeze
            gap = readers.read_labels(src.fetch, src.admitted, start=read_to, end=period.start_time, event_ids=None)
            print(f"[size_mw] outer gap labels {read_to.date()}..{period.start_time.date()} rows={len(gap)}", file=sys.stderr)
            fresh_labels.append(gap); labels = pd.concat([labels, gap]); read_to = period.start_time
        cutoff, rows, printed = inner.pool_inputs(table, labels, src.plan_frame, period)
        pool = build_pool(rows, printed)
        sims = sweep.pricing.simulate(chunk, events, pool, draws=DRAWS)
        simulated = sorted(str(e) for e in events["event_id"] if sims.get(str(e)) is not None)
        fresh = sweep.add_month(chunk, events, pool, output=output, sessions=loaded["sessions"], sims=sims)
        declined = sweep.declined_rows()  # read right after add_month
        sweep.store.flush(chunk)
        donors = sorted(set(rows.index.astype(str)) & set(printed.index.astype(str)))
        record[str(period)] = {"label_cutoff": cutoff.date().isoformat(), "pool_rows": len(donors), "pool_ids": content_hash(donors), "simulated_ids": content_hash(simulated), "output": output}
        if output:  # R6: freeze the decisions, then the scored rows, then read this month's labels, then write them
            decisions.freeze_month(mdir, period, [fresh.assign(model_id="M0", book="short_vol", arm_or_rule=fresh["arm"], status="taken", reason=None), declined.assign(model_id="M0", book="short_vol", arm_or_rule=lambda d: d["arm"])])
            record[str(period)].update(decisions_sha256=decisions._file_sha256(mdir / "months" / f"{period}.parquet"), scored_sha256=inner._write_scored(mdir, period, events, fresh, declined))
            got = readers.read_labels(src.fetch, src.admitted, start=period.start_time, end=(period + 1).start_time, event_ids=None)
            fresh_labels.append(got); labels = pd.concat([labels, got]); read_to = (period + 1).start_time
            record[str(period)]["labels_sha256"] = inner._write_labels(mdir, period, events, got)
        print(f"[size_mw] outer {period} C={cutoff.date().isoformat()} pool_rows={len(donors)} simulated={len(simulated)} of {len(events)} output={output}", file=sys.stderr)
        driver._progress("size_mw outer", done, total, started)
    sweep.store.close(inputs_hash, None)  # report inputs are bound before the summary
    body = {"stage": "outer", "model": "M0", "inputs_hash": inputs_hash, **bound, "inner_summary": inner_summary["content_hash"], "outer_period": year,
            "outer_labels": content_hash(base._label_rows(fresh_labels)), "months": record, "sources": prepare.source_hashes(),
            "report_inputs": receipts.load_receipt(mdir / "receipts" / "report_inputs_outer.json")["content_hash"]}
    receipts.write_receipt(mdir / "receipts" / "outer_summary.json", body)  # the stage commit, written last
    print(f"[size_mw] stage=outer end elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return {"stage": "outer", "model": "M0", "months": len(record), "output_months": sum(bool(m["output"]) for m in record.values())}
