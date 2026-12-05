"""EXP-191 outer stage: an arm's outer-year stage under model A (M0, BC, M3, E-log, N-log, Q_raw) at all 10 widths and arm E (S3). BC's outer-year ratios are computed monthly, after each earlier month's decisions are frozen and its labels read (R6). Manual-only: no production entrypoint calls it.
Refusals in order: prereg, windows_invalid (the spec's windows), bounded, sources, model_unknown, the F run (before any quote read), population_missing, population_changed, reference_missing (an arm other than M0 needs M0's outer), inner_incomplete (every model's inner must be committed), every model's tuning receipts (tuning_receipt_missing, tuning_receipt_unreadable, tuning_receipt_changed), then population_mismatch in the loop.
The width factors are frozen from those receipts before any write; outer never tunes.
Nothing is written before the checks. Each output month is frozen (R6) before its labels are read; the outer summary is written last (the commit)."""
import os
import sys
import time
from pathlib import Path

import pandas as pd

from engine.pnl_sim import DRAWS
from engine.v2.foundation import content_hash
from engine.v2.ops.errors import fail
from experiments import size_mw_arms as arms, size_mw_bias as bias, size_mw_inner as inner, size_mw_prepare as prepare, size_mw_prereg, size_mw_tuning as mw_tuning, size_pnl_decisions as decisions, size_pnl_driver as base
from experiments import size_pnl_readers as readers, size_pnl_receipts as receipts, size_width_choices as choices, size_width_driver as driver
from experiments import size_width_f_select as select, size_width_f_store as store
from experiments.size_pnl_pool import build_pool

def run(src, out_dir, *, model, f_inputs, prereg=size_mw_prereg.require_preregistration) -> dict:
    """The arm's outer stage at all ten widths and arm E: per outer-year month, freeze then score and label; then the stage summary (written last)."""
    receipt = prereg(); windows = arms.windows_of(receipt)
    if os.environ.get("BOUNDED_RUN_NESTED") != "1": raise fail("RESOURCE_UNAVAILABLE", "run under tools/bounded_run.py --heavy", details={"reason": "not_bounded"})
    base.check_sources(src); inner.check_model(model)
    started = time.monotonic(); print(f"[size_mw] stage=outer start rss={base._rss_mb():.0f}MB", file=sys.stderr)
    arms.log_window(windows, model)
    f = select.open_run(receipt["fill_model"], f_inputs, src.plan_frame, src.snapshot_id)  # refuses before any quote read
    if f is None: raise inner._refuse("fill_model_missing", "the spec selects no fill model; M0 is priced under model A")
    out = Path(out_dir)
    pop, stored = inner._population(out, receipt, len(src.plan_frame))
    run_as = pop["arms"][model]["run_as"]
    if run_as != model: print(f"[size_mw] {model} shares its model_id with {run_as}: it runs as {run_as}", file=sys.stderr)
    model = run_as
    loaded = driver._load(src, "outer", None, receipt, windows=windows)
    if loaded["inputs_hash"] != pop["inputs"]["inputs_hash"]: raise inner._refuse("population_changed", "the M0 inputs differ from the prepared population's")
    ids = set(src.plan_frame["event_id"].astype(str)) & set(stored["event_id"].astype(str))  # the population E
    table, arm_binding = arms.stage_table(src, "outer", pop, model, loaded["table"], stored, receipt)
    table = table[table.index.astype(str).isin(ids)]
    bc = model == "BC"
    if bc:  # before any write: BC's ratios through January (fixed, R6) and the outer-year production, which is a forecast source only
        entries, bc_labels = inner.bias_entries(src, pop, windows)
        production = bias.forecasts(src, windows.outer_end)
        inner._check_forecasts(bias.scale(table, entries), stored, "BC", pd.Timestamp(f"{windows.outer_year}-02-01"))  # stored f_BC is NaN from February on
    else: inner._check_forecasts(table, stored, model)  # the whole table, outer-year forecasts included
    if model != "M0": inner._check_forecasts(loaded["table"][loaded["table"].index.astype(str).isin(ids)], stored, "M0")  # every common row is in the reloaded M0 table, so facts_all holds its complete facts (E is within M0's rows)
    bound = {"population_receipt": pop["content_hash"], "population_sha256": pop["population_sha256"], "fill_model": f.binding}
    inputs_hash = content_hash({**bound, "load": loaded["inputs_hash"]})
    arm_info = {"model_id": pop["arms"][model]["model_id"], "arms": pop["arms"][model]["names"], "arm_binding": arm_binding}
    ref = None if model == "M0" else inner.summary_of(out, "M0", "outer", inputs_hash, "reference_missing")
    inners = {a: inner.summary_of(out, a, "inner", inputs_hash, "inner_incomplete") for a in dict.fromkeys(pop["arms"][x]["run_as"] for x in arms.ARMS)}  # every model's inner, BC's included (it runs its own)
    by = mw_tuning.frozen(out, inners, model)  # the R6 freeze of the width factors: outer never tunes, and reads no receipt twice
    inner_summary = inners[model]
    (mdir := out / "models" / model).mkdir(parents=True, exist_ok=True)
    base._receipt(mdir / "receipts" / "inputs_outer.json", {**loaded["inputs"], **bound, **f.recorded, "inputs_hash": inputs_hash, "model": model, **arm_info, "inner_summary": inner_summary["content_hash"]}, "inputs_receipt_changed")
    sweep = mw_tuning.new_sweep(f.pricing)
    sweep.store = store.open_store(mdir, "outer", sweep.pricing, windows)
    start = pd.Timestamp(windows.inner_end)
    months = list(driver._months(src, loaded["plan"], table, loaded["facts_all"], loaded["exits"], start))  # months before start are gate history only
    print(f"[size_mw] outer materialised months={len(months)} rss={base._rss_mb():.0f}MB", file=sys.stderr)
    sweep.store.print_entry_coverage(c for c, _e, _o in months)  # before any exit quote or outcome is priced
    total, record, labels, fresh_labels, read_to, persisted = driver._total(loaded["plan"]), {}, loaded["labels"], [], start, []  # labels: every one before start
    for done, (chunk, events, output) in enumerate(months, start=1):
        period = driver._period(events)
        if read_to < period.start_time:  # a gap with no scoped event: its labels are read now, it has no decisions to freeze
            gap = readers.read_labels(src.fetch, src.admitted, start=read_to, end=period.start_time, event_ids=None)
            print(f"[size_mw] outer gap labels {read_to.date()}..{period.start_time.date()} rows={len(gap)}", file=sys.stderr)
            fresh_labels.append(gap); labels = pd.concat([labels, gap]); read_to = period.start_time
        if bc:  # the month's ratio needs only labels dated before this month (R6); pool and decisions use the scaled rows
            bias.later(entries, production, pd.concat([bc_labels, *fresh_labels]), src.plan_frame, windows.outer_year, period)
            events, pool_table = bias.scale(events, entries, ("pred_move", "pred_abs_move")), bias.scale(table, entries)
        else: pool_table = table
        cutoff, rows, printed = inner.pool_inputs(pool_table, labels, src.plan_frame, period)
        pool = build_pool(rows, printed, floor=pd.Timestamp(windows.data_start))
        sims = sweep.pricing.simulate(chunk, events, pool, draws=DRAWS)
        simulated = sorted(str(e) for e in events["event_id"] if sims.get(str(e)) is not None)
        inner.check_simulated(ref, period, content_hash(simulated), model)
        fresh = sweep.add_month(chunk, events, pool, output=output, sessions=loaded["sessions"], sims=sims)
        declined = sweep.declined_rows()  # read right after add_month
        sweep.store.flush(chunk)
        donors = sorted(set(rows.index.astype(str)) & set(printed.index.astype(str)))
        record[str(period)] = {"label_cutoff": cutoff.date().isoformat(), "pool_rows": len(donors), "pool_ids": content_hash(donors), "simulated_ids": content_hash(simulated), "output": output}
        if output:  # R6: freeze the decisions, then the scored rows, then read this month's labels, then write them
            decisions.freeze_month(mdir, period, [fresh.assign(model_id=arm_info["model_id"], book="short_vol", arm_or_rule=fresh["arm"], status="taken", reason=None), declined.assign(model_id=arm_info["model_id"], book="short_vol", arm_or_rule=lambda d: d["arm"])])
            persisted.append(choices.write_month(mdir, period, sweep.fresh_choices))
            record[str(period)].update(decisions_sha256=decisions._file_sha256(mdir / "months" / f"{period}.parquet"), scored_sha256=inner._write_scored(mdir, period, sweep, events, fresh, declined, model), e_choices_sha256=persisted[-1]["sha256"])
            got = readers.read_labels(src.fetch, src.admitted, start=period.start_time, end=(period + 1).start_time, event_ids=None)
            fresh_labels.append(got); labels = pd.concat([labels, got]); read_to = (period + 1).start_time
            record[str(period)]["labels_sha256"] = inner._write_labels(mdir, period, events, got)
        print(f"[size_mw] outer {period} C={cutoff.date().isoformat()} pool_rows={len(donors)} simulated={len(simulated)} of {len(events)} output={output} model={model}", file=sys.stderr)
        driver._progress("size_mw outer", done, total, started)
    sweep.store.close(inputs_hash, None)  # report inputs are bound before the summary
    choice_receipt = choices.write_receipt(mdir, "outer", inputs_hash, None, persisted)
    results, stats = mw_tuning.account_tables(sweep, by, (windows.periods[-1][0],), windows)
    body = {"stage": "outer", "model": model, "inputs_hash": inputs_hash, **bound, **arm_info, "inner_summary": inner_summary["content_hash"], "outer_period": str(windows.outer_year),
            "outer_labels": content_hash(base._label_rows(fresh_labels)), "months": record, "sources": prepare.source_hashes(),
            "report_inputs": receipts.load_receipt(mdir / "receipts" / "report_inputs_outer.json")["content_hash"],
            "tunings": inner_summary["tunings"], "results": results, "stats": stats, "e_choices": choice_receipt["content_hash"],
            **({"bias_ratios": {m: e for m, e in entries.items() if m >= f"{windows.outer_year}-02"}} if bc else {})}  # BC only: the months computed in the loop
    receipts.write_receipt(mdir / "receipts" / "outer_summary.json", body)  # the stage commit, written last
    print(f"[size_mw] stage=outer end elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return {"stage": "outer", "model": model, "months": len(record), "output_months": sum(bool(m["output"]) for m in record.values())}
