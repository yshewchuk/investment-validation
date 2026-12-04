"""EXP-191 inner stage: an arm's stage under model A (M0, BC, M3, E-log, N-log, Q_raw) at all 10 widths and arm E (S3). BC's table is M0's scaled by its bias ratios (size_mw_bias); Q_raw's is the population's own f_Q_raw. Manual-only: no production entrypoint calls it.
Refusals in order: prereg, windows_invalid (the spec's windows), bounded, sources, model_unknown, the F run (before any quote read), population_missing, population_changed, reference_missing (an arm other than M0 needs M0's inner), then population_mismatch in the loop.
Nothing is written before the reference check. Per output month: the E choices (`e_choices/`) first, then scored rows (every width arm, E's k per event), then labels. After the loop: A, B, D tuned and E summarised (tuning receipts), then the summary, written last (the commit). No resume or skip logic (a later slice)."""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from engine.pnl_sim import DRAWS
from engine.v2.foundation import content_hash
from engine.v2.models import frozen_state_io
from engine.v2.ops.errors import fail
from experiments import size_mw_arms as arms, size_mw_bias as bias, size_mw_prepare as prepare, size_mw_prereg, size_mw_tuning as mw_tuning, size_pnl_decisions as decisions, size_pnl_driver as base, size_pnl_receipts as receipts, size_pnl_straddle as straddle, size_width_choices as choices, size_width_driver as driver, size_width_f_report_inputs as report_inputs, size_width_f_select as select, size_width_f_store as store
from experiments.size_mw_bias import label_cutoff
from experiments.size_pnl_pool import build_pool
from experiments.size_pnl_shortvol import Refusal

HERE, _CONFLICT = Path(__file__).resolve().parent, "EXPERIMENT_IDENTITY_CONFLICT"

def check_model(model):
    """The arms in arms.ARMS are available; None and every other name refuse before any input is read."""
    if model not in arms.ARMS: raise fail(_CONFLICT, "unknown model", details={"reason": "model_unknown"})

def pool_inputs(table, labels, plan_frame, period):
    """(C, the M0 rows dated before the month, the labels printed strictly before C): the month's pool (R6)."""
    return (cutoff := label_cutoff(plan_frame, period)), table[table.event_date < period.start_time], base._printed(labels, cutoff.date().isoformat())

def _refuse(reason, message): return Refusal(_CONFLICT, message, {"reason": reason})

def _sources_bind(sources):
    """True when ``sources`` is a non-empty dict naming every required source, each file under this folder still at its recorded sha256."""
    return isinstance(sources, dict) and bool(sources) and prepare.required_sources() <= set(sources) and all((HERE / name).is_file() and decisions._file_sha256(HERE / name) == sha for name, sha in sources.items())

def _check_forecasts(table, stored, arm, cut=None):
    """The reloaded arm table on the plan (rows dated before ``cut`` when given, else all rows) equals the prepared population's rows; else population_changed."""
    built = pd.DataFrame({"event_id": table.index.astype(str), "event_date": pd.to_datetime(table["event_date"]).to_numpy(), f"f_{arm}": table["pred_move"].to_numpy(dtype=float), "pred_crush": table["pred_crush"].to_numpy(dtype=float)}).sort_values("event_id", kind="mergesort", ignore_index=True)
    stored = stored[["event_id", "event_date", f"f_{arm}", "pred_crush"]]
    if cut is not None: built, stored = built.loc[lambda d: d["event_date"] < cut], stored.loc[lambda s: s["event_date"] < cut]
    if not pd.DataFrame(built.values.tolist()).equals(pd.DataFrame(stored.reset_index(drop=True).values.tolist())): raise _refuse("population_changed", f"the {arm} forecasts differ from the prepared population")

def _population(out, receipt, max_rows):
    """The prepared population bound to this run: its fill model, its parquet's sha256, every source file's sha256, and receipts/bias_ratio.json (missing -> population_missing) bound by population.json's "bias_ratio" hash (else population_changed); for BC the rows and ratios are recomputed in bias_entries (called by the inner and outer run functions), not here. The parquet is decoded only after these bind, and its footer bounds the decode."""
    if not ((out / "receipts" / "population.json").is_file() and (out / "population.parquet").is_file() and (out / "receipts" / "bias_ratio.json").is_file()): raise _refuse("population_missing", "run the prepare stage first")
    try:
        pop = receipts.load_receipt(out / "receipts" / "population.json")
        found = frozen_state_io.read_hashed(out / "population.parquet", decisions.MAX_DECISIONS_BYTES, "population.parquet is larger than MAX_DECISIONS_BYTES")
        ok = found is not None and found[0] == "sha256:" + pop["population_sha256"] and pop["fill_model"] == receipt["fill_model"] and _sources_bind(pop["sources"]) and receipts.load_receipt(out / "receipts" / "bias_ratio.json")["content_hash"] == pop["bias_ratio"]
        if not ok: raise _refuse("population_changed", "population.json does not bind this population, its sources or its bias_ratio.json")
        meta = pq.read_metadata(found[1])
        if meta.schema.names != ["event_id", "event_date", *(f"f_{a}" for a in arms.ARMS), "pred_crush"] or meta.num_rows > max_rows or sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups)) > decisions.MAX_DECISIONS_BYTES: raise _refuse("population_changed", "population.parquet must have the prepared columns, at most the plan's rows, and at most MAX_DECISIONS_BYTES decoded")
        found[1].seek(0)
        parsed = pd.read_parquet(found[1])
    except (Refusal, OSError, ValueError, KeyError, TypeError, AttributeError, pyarrow.ArrowException) as exc: raise _refuse("population_changed", str(exc)) from exc
    return pop, parsed

def bias_entries(src, pop, windows):
    """BC's monthly ratios through January of the outer year (and the labels read for them), recomputed and bound to the prepared population's bias_ratio hash; else population_changed."""
    body, labels = bias.fixed(src, windows)
    if receipts.receipt_hash(body) != pop["bias_ratio"]: raise _refuse("population_changed", "the BC rows or ratios differ from the prepared population's")
    return dict(body["months"]), labels

def summary_of(out, arm, stage, inputs_hash, reason):
    """The committed ``stage`` summary of ``arm`` under these inputs, with its sources still bound; any failure to read or bind it is ``reason``."""
    try:
        body = receipts.load_receipt(out / "models" / arm / "receipts" / f"{stage}_summary.json")
        if not (body["stage"] == stage and body["model"] == arm and body["inputs_hash"] == inputs_hash and _sources_bind(body["sources"])): raise ValueError("not the stage of this arm and these inputs")
        return body
    except (Refusal, OSError, ValueError, KeyError, TypeError, AttributeError) as exc: raise _refuse(reason, f"the {arm} {stage} stage is missing, unreadable or bound to other inputs or sources") from exc

def check_simulated(ref, period, simulated_hash, arm):
    """An arm simulates in each month the events the M0 reference simulates there, else population_mismatch (``ref`` is None for M0)."""
    if ref is not None and ref["months"].get(str(period), {}).get("simulated_ids") != simulated_hash: raise _refuse("population_mismatch", f"{arm} simulates other events than M0 in {period}")

def _write_scored(mdir, period, sweep, events, fresh, declined, arm):
    """One output month's scored rows under ``mdir/scored``: one per event x structure x width arm, the sweep's arm kept as ``width_arm``. ``k`` is the width scored: a grid arm's float, or for E the k chosen for that event in this month's E frame. A reader of the P rule filters width_arm == '1.0'. Returns the sha256."""
    chosen = {(s, str(e)): float(k) for (s, a), frames in sweep.scored.items() if a == "E" for e, k in zip(frames[-1]["event_id"], frames[-1]["k"])}
    taken = fresh.assign(status="taken", reason=None, lots=pd.Series([straddle.lots(c) for c in fresh["entry_cost"]], index=fresh.index, dtype=float))
    rows = pd.concat([taken, declined], ignore_index=True).rename(columns={"arm": "width_arm"})
    rows["k"] = pd.Series([chosen[(s, str(e))] if w == "E" else float(w) for s, e, w in zip(rows["structure"], rows["event_id"], rows["width_arm"])], index=rows.index, dtype=float)
    forecasts = events[["event_id", "pred_move", "pred_crush", "implied_move", "mcap_usd"]].rename(columns={"pred_move": f"f_{arm}"})
    scored = rows.merge(forecasts, on="event_id", how="left").sort_values(["structure", "event_id", "width_arm"], kind="mergesort", ignore_index=True)
    (mdir / "scored").mkdir(parents=True, exist_ok=True)
    return report_inputs._publish(mdir / "scored", str(period), scored)

def _write_labels(mdir, period, events, labels):
    """One output month's labels (the events' ids, abs_move, crush and available date) under ``mdir/labels``; returns their sha256."""
    labelled = pd.DataFrame({"event_id": labels.index.astype(str), "abs_move": labels["abs_move"].to_numpy(), "crush": labels["crush_pct_iv30"].to_numpy(), "available_as_of_date": labels["available"].to_numpy()})
    labelled = labelled[labelled["event_id"].isin(set(events["event_id"].astype(str)))].sort_values("event_id", kind="mergesort", ignore_index=True)
    (mdir / "labels").mkdir(parents=True, exist_ok=True)
    return report_inputs._publish(mdir / "labels", str(period), labelled)

def run(src, out_dir, *, model, f_inputs, prereg=size_mw_prereg.require_preregistration) -> dict:
    """The arm's inner stage at all ten widths and arm E: per output month a scored and a labels file under models/<arm>, then the stage summary (written last)."""
    receipt = prereg(); windows = arms.windows_of(receipt)
    if os.environ.get("BOUNDED_RUN_NESTED") != "1": raise fail("RESOURCE_UNAVAILABLE", "run under tools/bounded_run.py --heavy", details={"reason": "not_bounded"})
    base.check_sources(src); check_model(model)
    started = time.monotonic(); print(f"[size_mw] stage=inner start model={model} rss={base._rss_mb():.0f}MB", file=sys.stderr)
    arms.log_window(windows, model)
    f = select.open_run(receipt["fill_model"], f_inputs, src.plan_frame, src.snapshot_id)  # refuses before any quote read
    if f is None: raise _refuse("fill_model_missing", "the spec selects no fill model; M0 is priced under model A")
    out = Path(out_dir)
    pop, stored = _population(out, receipt, len(src.plan_frame))
    run_as = pop["arms"][model]["run_as"]
    if run_as != model: print(f"[size_mw] {model} shares its model_id with {run_as}: it runs as {run_as}", file=sys.stderr)
    model = run_as
    loaded = driver._load(src, "inner", None, receipt, windows=windows)
    if loaded["inputs_hash"] != pop["inputs"]["inputs_hash"]: raise _refuse("population_changed", "the M0 inputs differ from the prepared population's")
    ids = set(src.plan_frame["event_id"].astype(str)) & set(stored["event_id"].astype(str))  # the population E: every table, pool and comparison is on it
    table, arm_binding = arms.stage_table(src, "inner", pop, model, loaded["table"], stored, receipt)
    table = table[table.index.astype(str).isin(ids)]
    if model == "BC": table = bias.scale(table, bias_entries(src, pop, windows)[0])  # each row at its own month's r, before any check or pool
    _check_forecasts(table, stored, model, pd.Timestamp(windows.inner_end))  # rows before inner_end only: the outer year's forecasts are the outer stage's to bind
    if model != "M0": _check_forecasts(loaded["table"][loaded["table"].index.astype(str).isin(ids)], stored, "M0", pd.Timestamp(windows.inner_end))  # every common row is in the reloaded M0 table, so facts_all holds its complete facts (E is within M0's rows)
    bound = {"population_receipt": pop["content_hash"], "population_sha256": pop["population_sha256"], "fill_model": f.binding}
    inputs_hash = content_hash({**bound, "load": loaded["inputs_hash"]})
    arm_info = {"model_id": pop["arms"][model]["model_id"], "arms": pop["arms"][model]["names"], "arm_binding": arm_binding}
    ref = None if model == "M0" else summary_of(out, "M0", "inner", inputs_hash, "reference_missing")
    (mdir := out / "models" / model).mkdir(parents=True, exist_ok=True)
    base._receipt(mdir / "receipts" / "inputs_inner.json", {**loaded["inputs"], **bound, **f.recorded, "inputs_hash": inputs_hash, "model": model, **arm_info}, "inputs_receipt_changed")
    sweep = mw_tuning.new_sweep(f.pricing)
    sweep.store = store.open_store(mdir, "inner", sweep.pricing, windows)
    months = list(driver._months(src, loaded["plan"], table, loaded["facts_all"], loaded["exits"], pd.Timestamp(windows.emit_from)))
    print(f"[size_mw] inner materialised months={len(months)} rss={base._rss_mb():.0f}MB", file=sys.stderr)
    sweep.store.print_entry_coverage(c for c, _e, _o in months)  # before any exit quote or outcome is priced
    total, record, persisted = driver._total(loaded["plan"]), {}, []
    for done, (chunk, events, output) in enumerate(months, start=1):
        period = driver._period(events)
        cutoff, rows, printed = pool_inputs(table, loaded["labels"], src.plan_frame, period)
        pool = build_pool(rows, printed, floor=pd.Timestamp(windows.data_start))
        sims = sweep.pricing.simulate(chunk, events, pool, draws=DRAWS)
        simulated = sorted(str(e) for e in events["event_id"] if sims.get(str(e)) is not None)
        check_simulated(ref, period, content_hash(simulated), model)
        fresh = sweep.add_month(chunk, events, pool, output=output, sessions=loaded["sessions"], sims=sims)
        declined = sweep.declined_rows()  # read right after add_month
        sweep.store.flush(chunk)
        if output: persisted.append(choices.write_month(mdir, period, sweep.fresh_choices))
        donors = sorted(set(rows.index.astype(str)) & set(printed.index.astype(str)))
        record[str(period)] = {"label_cutoff": cutoff.date().isoformat(), "pool_rows": len(donors), "pool_ids": content_hash(donors), "simulated_ids": content_hash(simulated), "output": output}
        if output: record[str(period)].update(e_choices_sha256=persisted[-1]["sha256"], scored_sha256=_write_scored(mdir, period, sweep, events, fresh, declined, model), labels_sha256=_write_labels(mdir, period, events, loaded["labels"]))
        print(f"[size_mw] inner {period} C={cutoff.date().isoformat()} pool_rows={len(donors)} simulated={len(simulated)} of {len(events)} output={output} model={model}", file=sys.stderr)
        driver._progress("size_mw inner", done, total, started)
    sweep.store.close(inputs_hash, None)  # report inputs are bound before the summary
    choice_receipt = choices.write_receipt(mdir, "inner", inputs_hash, None, persisted)
    tuned = mw_tuning.tune_inner(sweep, mdir, model, inputs_hash, windows)  # the tuning receipts; a failure here leaves no summary
    body = {"stage": "inner", "model": model, "inputs_hash": inputs_hash, **bound, **arm_info, "months": record, "sources": prepare.source_hashes(), "report_inputs": receipts.load_receipt(mdir / "receipts" / "report_inputs_inner.json")["content_hash"], **tuned, "e_choices": choice_receipt["content_hash"]}
    receipts.write_receipt(mdir / "receipts" / "inner_summary.json", body)  # the stage commit, written last
    print(f"[size_mw] stage=inner end elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return {"stage": "inner", "model": model, "months": len(record), "output_months": sum(bool(m["output"]) for m in record.values())}
