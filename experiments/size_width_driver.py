"""EXP-189 driver: the width sweep's inner (the spec's ``windows`` block) and outer (both on the spec's ``windows`` block) stages over EXP-188's inputs (design sections 3-6).

Every sweep is built on the run's pricing: ``PRICING`` (current marks), or the F copy an F spec opens. The inner stage does not hold every quarter chunk in
memory: it writes them once to scratch (size_width_spool), and every pass (pricing, fake draws, anchor, fallback) re-reads one quarter at a time (W3's
contract: the fake and the anchor re-use the months). The outer stage freezes each outer month before its labels are read (R6)."""
import contextlib
import functools
import itertools
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError, fail
from experiments import experiment_windows, size_pnl_inputs as pnl_inputs
from experiments import size_pnl_decisions as decisions
from experiments import size_pnl_driver as base
from experiments import size_pnl_readers as readers
from experiments import size_pnl_receipts as receipts
from experiments import size_width_band as band
from experiments import size_width_choices as choices
from experiments import size_width_deviation as deviation
from experiments import size_width_errmodel as errmodel
from experiments import size_width_fake as fake
from experiments import size_width_flex as flex
from experiments import size_width_f_quotes, size_width_f_select, size_width_f_store, size_width_prereg, size_width_spool, size_width_workers, worker_pool
from experiments import size_width_tuning as tuning
from experiments import size_width_resume
from experiments.size_pnl_pool import build_pool
from experiments.size_pnl_shortvol import NAMES, Refusal
from experiments.size_width_pricing import PRICING
from experiments.size_width_sweep import RET_COLS, inner_names, inner_span, period_spans, pooled_label, report_names, tuning_label
from experiments.size_width_success import LADDER, breakeven_alpha, recommend, success_table

_CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"


def _log(message):
    print(f"[width_driver] {message}", file=sys.stderr)


def _progress(tag, done, total, started, files=""):
    elapsed = max(time.monotonic() - started, 1e-9)
    rate = done / elapsed * 60
    eta = (total - done) * elapsed / done
    _log(f"{tag} month {done}/{total} rate={rate:.2f}/min eta={eta:.0f}s rss={base._rss_mb():.0f}MB{files}")


def _files(sweep, loaded):  # The F table files of the stage plan built so far, as a progress suffix; "" for current pricing.
    needed, quotes = loaded.get("needed", ()), getattr(getattr(sweep.pricing, "fills", None), "quotes", None)
    return f" quote_files={len(set(needed) & set(getattr(quotes, 'table_hashes', {})))}/{len(needed)}" if needed else ""


def _total(plan):
    return int(pd.to_datetime(plan["event_date"]).dt.to_period("M").nunique())


def _period(events):
    return events["event_date"].dt.to_period("M").iloc[0]


def _pool(table, labels, start, windows=experiment_windows.REGISTERED):
    return build_pool(table[table["event_date"] < start], base._printed(labels, start.date().isoformat()), floor=pd.Timestamp(windows.data_start))


def _months(src, plan, table, facts_all, exits, emit_from):
    """(chunk, events, output) per ladder chunk and calendar month of ``plan``; ``output`` is False before ``emit_from``, where a month only adds history."""
    for _label, chunk in base.ladder.ladder_chunks(src.admitted, plan, src.load_index):
        events = base.model_events(table, facts_all, chunk, exits)
        months = events["event_date"].dt.to_period("M")
        for period in sorted(months.unique()):
            yield chunk, events[months == period], bool(period.start_time >= emit_from)


def _mean(rows, col):
    if rows.empty or col not in rows.columns:
        return None
    value = float(pd.to_numeric(rows[col], errors="coerce").mean())
    return value if math.isfinite(value) else None


def _stats(sweep, by_structure, window):
    rows = sweep.rows([(n, by_structure[n]) for n in NAMES], window)
    means = {col: _mean(rows, col) for col in RET_COLS}
    x = None
    if all(means[col] is not None for col in RET_COLS):
        found = breakeven_alpha({a: {"mean": means[col]} for a, col in zip(LADDER, RET_COLS)})
        x = None if found is None else float(found)
    return {"trades": int(len(rows)), "x": x, "mid": means.get("ret_a0.50"), "alpha0": means.get("ret_a0.00")}


def _declined(sweep):
    out = {}
    for (name, arm), reasons in sweep.declined.items():
        declined = sum(reasons.values())
        taken = sum(len(f) for f in sweep.taken.get((name, arm), []))
        out.setdefault(name, {})[str(arm)] = float(declined / (declined + taken)) if declined + taken else 0.0
    return out


def _require_priced(sweep, ids, stage):
    """A smoke scope that priced no event in any month refuses before the stage writes anything after its sweep loop."""
    _log(f"{stage} priced_events={sweep.priced}")
    if ids is not None and sweep.priced == 0:
        raise Refusal(_CONFLICT, "the smoke scope priced no event in any month", {"reason": "smoke_priced_nothing", "stage": stage})


def _load(src, stage, ids, receipt, f=None, windows=experiment_windows.REGISTERED, binding=None):
    """The loaded run: the M0 table on the stage's plan with its facts and labels, and the inputs body (stage-independent but for the table and plan bindings)."""
    # The scope limits the events priced, never the pool history: history is read and kept whole, and only the plan is scoped.
    roster, bound, _production = base._prepare(src, stage, None, windows, binding)
    m0 = next((m["model_id"] for m in roster["models"] if "M0" in m["roles"]), None)
    entry = bound["tables"].get(m0)
    if entry is None or entry["status"] != "ready":
        raise Refusal(_CONFLICT, "M0 inputs are missing or failed", {"reason": "m0_inputs_missing"})
    ready = {"M0": entry}
    full = src.plan_frame
    if full[[c for c in ("event_date", "entry_date", "exit_date") if c in full.columns]].isna().to_numpy().any():
        raise fail("INVALID_EXPERIMENT_SPEC", "plan dates must not be null", details={"reason": "plan_dates_null"})
    base.ladder.check_plan(src.admitted, full)
    plan = base._plan_window(full, base._window(stage, windows), ids)
    if plan.empty:
        raise Refusal(_CONFLICT, "the plan window holds no events", {"reason": "empty_population"})
    inner_window = base._plan_window(full, windows.inner, ids)
    stage_ids = {str(e) for e in plan["event_id"]}
    full_inner = base._plan_window(full, windows.inner, None)  # the unscoped inner window: the history a full run drops by NaN facts
    full_stage = base._plan_window(full, base._window(stage, windows), None)
    wanted = ({str(e) for e in full_stage["event_id"]} | {str(e) for e in full_inner["event_id"]}) & set(ready["M0"]["table"].index.astype(str))
    facts_all = base._load_facts(src, wanted)
    ready = base._drop_facts_missing(src, ready, facts_all)
    labels = readers.read_labels(src.fetch, src.admitted, start=windows.data_start, end=windows.inner_end, event_ids=None)  # labels up to the outer year's start
    unlabelled = base._unlabelled(full_inner, labels)  # the full-run rule for the history
    _log(f"facts_missing={len(base._facts_missing(facts_all))} unlabelled={len(unlabelled)}")
    ready = base._drop_ids(ready, unlabelled)
    table = ready["M0"]["table"]
    if table.empty:
        raise Refusal(_CONFLICT, "no event survives the exclusions", {"reason": "empty_population"})
    dates = pd.to_datetime(table["event_date"])
    if stage == "outer" and not ((dates >= pd.Timestamp(windows.outer[0])) & (dates < pd.Timestamp(windows.outer[1]))).any():
        raise Refusal(_CONFLICT, "2025 predictions are not bound for M0", {"reason": "outer_predictions_unbound"})
    survivors = facts_all[~facts_all.index.astype(str).isin(base._facts_missing(facts_all))]
    inner_ids = {str(e) for e in inner_window["event_id"]}
    inner_table = table[pd.to_datetime(table["event_date"]) < pd.Timestamp(windows.inner_end)]
    body = {"stage": "inputs", "spec_hash": receipt["spec_hash"], "identity": bound["identity"], "snapshot": src.snapshot_id, "windows": windows.block(),
            "crush_table_hash": src.crush_table_hash, "production_hash": src.production_hash,
            "labels": content_hash(base._label_rows([labels])), "scope": base._scope(ids),
            "inner_table": content_hash(sorted([str(i), str(d), float(m), float(c)] for i, d, m, c in zip(inner_table.index, inner_table["event_date"], inner_table["pred_move"], inner_table["pred_crush"]))),
            "inner_plan": content_hash(base._plan_rows(inner_window)), "inner_facts": content_hash(base._facts_rows(survivors, inner_ids))}
    if f is not None:
        body["fill_model"] = f.binding
    inputs_hash = content_hash(body)
    # recorded per stage, outside inputs_hash and fill_model
    inputs = {**body, **(f.recorded if f is not None else {}), "inputs_hash": inputs_hash, "table": base._table_binding(ready["M0"], ids),
              "plan": content_hash(base._plan_rows(plan)), "facts": content_hash(base._facts_rows(survivors, stage_ids))}
    return {"ids": ids, "plan": plan, "table": table, "labels": labels, "facts_all": facts_all, "sessions": base._sessions(src),
            "exits": base._exits(src), "inputs_hash": inputs_hash, "inputs": inputs, "pricing": f.pricing if f is not None else PRICING, "windows": windows}


def _tap(store, arm):
    """The on_sweep hook of a fake or anchor call: the store's count_sweep for ``arm``; None when the stage has no store."""
    return None if store is None else functools.partial(store.count_sweep, arm)


def _inner(src, out, loaded):
    """The inner stage. Its months are written once to scratch (``months``, size_width_spool); the fake and the anchor re-read them, one quarter at a time (W3's contract)."""
    ids, plan, table, labels, windows = loaded["ids"], loaded["plan"], loaded["table"], loaded["labels"], loaded["windows"]
    sessions, inputs_hash = loaded["sessions"], loaded["inputs_hash"]
    months = size_width_spool.Months(_months(src, plan, base._restrict(table, ids), loaded["facts_all"], loaded["exits"], pd.Timestamp(windows.emit_from)))
    _log(f"materialised months={len(months)} scratch={months.bytes / 2**20:.0f}MiB rss={base._rss_mb():.0f}MB")
    sweep, started, total = deviation.DeviationSweep(ladder=True, pricing=loaded.get("pricing", PRICING), choices=True), time.monotonic(), _total(plan)
    sweep.store = size_width_f_store.open_store(out, "inner", sweep.pricing, windows)
    if sweep.store: sweep.store.print_entry_coverage((c for c, _e, _o in months), loaded.get("needed", ()))  # before any exit quote or outcome is priced (A1.7)
    checkpoint = size_width_resume.Checkpoint(out, sweep, loaded["inputs"], base._scope(ids))  # after the entry coverage print: that coverage is rebuilt on every run, so saving it in month 0 would double it on restore
    done_months, persisted = checkpoint.restore(months)
    started = time.monotonic()
    with contextlib.closing(size_width_workers.scored(itertools.islice(months, done_months, None), sweep, functools.partial(_pool, table, labels, windows=windows), loaded.get("parallel"), "inner pricing")) as ready_months:
        for done, (chunk, events, output, ready) in enumerate(ready_months, start=done_months + 1):
            sweep.add_month(chunk, events, None if ready else _pool(table, labels, _period(events).start_time, windows), output=output, sessions=sessions, **ready)
            if sweep.store: sweep.store.flush(chunk)
            if output:
                persisted.append(choices.write_month(out, _period(events), sweep.fresh_choices))
            checkpoint.save(events, output)
            _progress("inner", done - done_months, total - done_months, started, _files(sweep, loaded))
    _require_priced(sweep, ids, "inner")
    choices.write_receipt(out, "inner", inputs_hash, base._scope(ids), persisted)
    fit_rows = table[pd.to_datetime(table["event_date"]) < pd.Timestamp(windows.inner_end)]
    printed = base._printed(labels, windows.inner_end)
    try:
        model = errmodel.fit(fit_rows["pred_move"].to_numpy(dtype=float), printed["abs_move"].reindex(fit_rows.index).to_numpy(dtype=float))
    except OpsError as exc:
        if ids is None or exc.problem.details.get("reason") != "m0_inputs_insufficient":
            raise
        model, c = None, {"status": "smoke_no_fake", "calibration": None}
    else:
        on_c = None if sweep.store is None else functools.partial(sweep.store.add_counts, "C")
        on_anchor = None if sweep.store is None else functools.partial(
            sweep.store.add_counts, "anchor")
        quotes = None if sweep.store is None else sweep.store.quotes
        units = functools.partial(size_width_resume.Units, out, "inner_fake",
                                  inputs=loaded["inputs"], scope=base._scope(ids), quotes=quotes)
        c = fake.run_fake(months, table, printed, model, sessions, out, inputs_hash,
                          pricing=loaded.get("pricing", PRICING), on_counts=on_c,
                          parallel=loaded.get("parallel"), windows=windows,
                          anchor=True, on_anchor_counts=on_anchor, checkpoint=units)
    _log(f"c_status={c['status']}")
    # run_fake returns the anchor whenever it ran the draws (status ok); fake_not_calibrated
    # and smoke_no_fake have none, so the anchor is recomputed here.
    anchor_rows = c["anchor"] if "anchor" in c else fake.run_anchor(months, table, printed, sessions, pricing=loaded.get("pricing", PRICING), on_sweep=_tap(sweep.store, "anchor"), windows=windows)
    anchor = {name: {str(k): v for k, v in row.items()} for name, row in anchor_rows.items()}
    res = tuning.run_inner(sweep, out, inputs_hash, windows)
    results, spans, names = res["results"], period_spans(windows), inner_names(windows)
    by = {"production": {n: 1.0 for n in NAMES}, "A": tuning.factors("A", res["tuned"]["A"]), "B": tuning.factors("B", res["tuned"]["B"]),
          "D": tuning.factors("D", res["tuned"]["D"]), "E": tuning.factors("E", res["tuned"]["E"])}
    if c["status"] == "ok":
        by["C"] = tuning.factors("C", c["body"])
        results["C"] = {w: tuning.evaluate(sweep, by["C"], spans[w]) for w in names}
    stats = {label: {w: _stats(sweep, by[label], spans[w]) for w in names} for label in by}
    bands = band.build_bands(flex.curves(res["tuned"]["B"], c["body"] if c["status"] == "ok" else None, anchor, tuning.MIN_TRADES))
    band.write_bands(out, bands, inputs_hash, tuning_label(windows))
    flexed = flex.inner(by, months, total, sweep, out, inputs_hash, sessions, loaded.get("pricing", PRICING), windows,
                        pool_for=functools.partial(_pool, table, labels, windows=windows), parallel=loaded.get("parallel"))
    if sweep.store: sweep.store.close(inputs_hash, base._scope(ids))  # before the summary: a summary implies bound report inputs
    body = {"stage": "inner", "inputs_hash": inputs_hash, "scope": base._scope(ids), "smoke": ids is not None, "c_status": c["status"],
            "model": model, "calibration": c.get("calibration"), "anchor": anchor, "results": results, "stats": stats,
            "declined": _declined(sweep), "bands": bands, "t8": deviation.tables(sweep, {pooled_label(windows): inner_span(windows)}), "flex": flexed,
            "inputs_inner": content_hash(loaded["inputs"])}
    receipts.write_receipt(out / "receipts" / "inner_summary.json", body)
    return {"stage": "inner", "c_status": c["status"], "arms": sorted(by), "months": len(months)}


def _preflight(out, loaded):
    """The outer preflight: the inner summary (with its fallback stage), every arm's frozen factors and the tuning_band receipt."""
    ids, inputs_hash, windows = loaded["ids"], loaded["inputs_hash"], loaded.get("windows", experiment_windows.REGISTERED)
    inner = receipts.load_receipt(out / "receipts" / "inner_summary.json")
    if inner["inputs_hash"] != inputs_hash or inner["scope"] != base._scope(ids):
        raise Refusal(_CONFLICT, "inner_summary.json is bound to other inputs or another scope", {"reason": "tuning_receipt_changed"})
    arms = [a for a in ("A", "B", "C", "D", "E") if a != "C" or inner["c_status"] == "ok"]
    by = {arm: tuning.frozen(out, arm, inputs_hash, windows) for arm in arms}
    flex.admit(inner, band.frozen_bands(out, inputs_hash, tuning_label(windows)), {"production": {n: 1.0 for n in NAMES}, **by}, windows=windows)
    return arms, by, inner


def _outer(src, out, loaded):
    """The outer stage: preflight first, then each outer-year month is frozen before its labels are read (R6)."""
    ids, inputs_hash, plan, windows = loaded["ids"], loaded["inputs_hash"], loaded["plan"], loaded.get("windows", experiment_windows.REGISTERED)
    arms, by, inner = _preflight(out, loaded)
    name = windows.periods[-1][0]
    span = period_spans(windows)[name]
    sweep, labels, table, sessions = deviation.DeviationSweep(ladder=True, pricing=loaded.get("pricing", PRICING), choices=True), loaded["labels"], loaded["table"], loaded["sessions"]
    total, started, count, fresh_labels, persisted = _total(plan), time.monotonic(), 0, [], []
    read_to = pd.Timestamp(windows.outer[0])  # every outer label of an event dated before read_to has been read
    def outer_months(): return _months(src, plan, base._restrict(table, ids), loaded["facts_all"], loaded["exits"], pd.Timestamp(windows.outer[0]))
    sweep.store = size_width_f_store.open_store(out, "outer", sweep.pricing, windows)
    if sweep.store: sweep.store.print_entry_coverage((c for c, _e, _o in outer_months()), loaded.get("needed", ()))  # A1.7: before any exit quote or outcome
    for count, (chunk, events, output) in enumerate(outer_months(), start=1):
        period = _period(events)
        if read_to < period.start_time:  # months with no scoped event: read their labels now, they have no decisions to freeze
            gap = readers.read_labels(src.fetch, src.admitted, start=read_to, end=period.start_time, event_ids=None)
            _log(f"outer gap labels {read_to.date()}..{period.start_time.date()} rows={len(gap)}")
            fresh_labels.append(gap)
            labels = pd.concat([labels, gap])
            read_to = period.start_time
        fresh = sweep.add_month(chunk, events, _pool(table, labels, period.start_time, windows), output=output, sessions=sessions)
        if sweep.store: sweep.store.flush(chunk)
        _progress("outer", count, total, started, _files(sweep, loaded))
        if output:
            taken = fresh.assign(model_id="M0", book="short_vol", arm_or_rule=fresh["arm"], status="taken", reason=None)
            dec = sweep.declined_rows().assign(model_id="M0", book="short_vol", arm_or_rule=lambda f: f["arm"])
            decisions.freeze_month(out, period, [taken, dec])
            persisted.append(choices.write_month(out, period, sweep.fresh_choices))
            got = readers.read_labels(src.fetch, src.admitted, start=period.start_time, end=(period + 1).start_time, event_ids=None)
            fresh_labels.append(got)
            labels = pd.concat([labels, got])
            read_to = (period + 1).start_time
    _require_priced(sweep, ids, "outer")
    choices.write_receipt(out, "outer", inputs_hash, base._scope(ids), persisted)
    results = tuning.run_outer(sweep, out, arms, inputs_hash, windows)
    by = {"production": {n: 1.0 for n in NAMES}, **by}
    stats = {label: {name: _stats(sweep, by[label], span)} for label in results}
    tuned_e = receipts.load_receipt(out / "receipts" / "tuning_E.json")["body"]
    merged = {label: {**inner["results"][label], name: results[label]} for label in results}
    rec = recommend(success_table(merged["production"], {l: r for l, r in merged.items() if l != "production"},
                                  {l: {name: stats[l][name]["x"]} for l in merged}, tuned_e, report_names(windows)))
    # The fallback pass runs after the outer recommendation; phi comes from the inner summary.
    months = ((chunk, events, output, _pool(table, labels, _period(events).start_time, windows)) for chunk, events, output in outer_months())
    flexed = flex.outer(by, inner["flex"], rec, months, total, sweep, out, inputs_hash, sessions, loaded.get("pricing", PRICING), _stats, windows=windows)
    if sweep.store: sweep.store.close(inputs_hash, base._scope(ids))  # before the summary: a summary implies bound report inputs
    body = {"stage": "outer", "inputs_hash": inputs_hash, "scope": base._scope(ids), "smoke": ids is not None, "arms": arms,
            "results": {label: {name: results[label]} for label in results}, "stats": stats, "declined": _declined(sweep),
            "inputs_outer": content_hash(loaded["inputs"]), f"labels_{windows.outer_year}": content_hash(base._label_rows(fresh_labels)),
            "t8": deviation.tables(sweep, {name: span}), "flex": flexed}
    receipts.write_receipt(out / "receipts" / "outer_summary.json", body)
    return {"stage": "outer", "arms": arms, "months": count}


def run(src, stage, out_dir, *, event_ids=None, prereg=size_width_prereg.require_preregistration, f_inputs=None, workers=1, worker_memory_bytes=None, memory_cap_bytes=None):
    """Run one stage and write its receipts under ``out_dir``; returns a JSON-safe summary. ``event_ids`` is an optional smoke set; ``f_inputs`` (``size_width_f_select.FInputs``: pins, quote reader, snapshot id) is required iff the spec selects F.
    ``workers`` > 1 (inner stage only) scores the inner pricing and width_flex months in a process pool and runs the fake draws and the anchor in it; the memory settings are admitted before anything is written. The inner pricing pass resumes from the months committed under ``resume/`` in the same out-dir (size_width_resume).
    The fake draws and the anchor resume from the units under ``resume/inner_fake`` (size_width_resume)."""
    started = time.monotonic()
    _log(f"stage={stage} start rss={base._rss_mb():.0f}MB")
    receipt = prereg()
    spec, digest = size_width_prereg.load_spec()
    if digest != receipt["spec_hash"]: raise Refusal(_CONFLICT, "the spec differs from the preregistered one", {"reason": "spec_not_preregistered"})
    windows, binding = experiment_windows.parse_windows(spec), pnl_inputs.selection_binding(spec)
    _log(f"window data_start={windows.data_start} emit_from={windows.emit_from} inner_end={windows.inner_end} outer_year={windows.outer_year} " f"periods={','.join(name for name, _s, _e in windows.periods)}")
    if os.environ.get("BOUNDED_RUN_NESTED") != "1":
        raise fail("RESOURCE_UNAVAILABLE", "run under tools/bounded_run.py --heavy", details={"reason": "not_bounded"})
    base.check_sources(src)
    if stage not in base.STAGES:
        raise ValueError(f"stage must be one of {base.STAGES}, got {stage!r}")
    parallel = None
    if type(workers) is not int or workers != 1:
        if stage != "inner": raise fail("INVALID_EXPERIMENT_SPEC", "workers apply to the inner stage only", details={"reason": "workers_inner_only"})
        parallel = {"workers": workers, "worker_memory_bytes": worker_memory_bytes, "memory_cap_bytes": memory_cap_bytes}
        worker_pool.ordered_map(abs, (), name="inner workers", **parallel)  # admission only: refuses bad settings or workers x memory over the cap
    out = Path(out_dir)
    ids = base._smoke(src, event_ids)
    _log(f"scope={'smoke' if ids is not None else 'full'} events={'all' if ids is None else len(ids)}")
    f = size_width_f_select.open_run(receipt.get("fill_model"), f_inputs, src.plan_frame, src.snapshot_id)  # refuses before any load or write
    _log(f"fill_model={f.binding['fill_model_id']} variant={f.binding.get('variant')} constants_id={f.binding.get('constants_id')} fvf_id={f.binding['fvf_id']}" if f is not None else "fill_model=current")
    loaded = _load(src, stage, ids, receipt, f, windows, binding)
    loaded["parallel"] = parallel
    if f is not None: loaded["needed"] = size_width_f_quotes.require_pins(loaded["plan"], f.binding["every_table_file_sha256"])  # refuses before any quote is read, any preflight, and any write
    if stage == "outer":
        _preflight(out, loaded)  # before the receipt: a failed preflight leaves no inputs_outer.json
    out.mkdir(parents=True, exist_ok=True)
    base._receipt(out / "receipts" / f"inputs_{stage}.json", loaded["inputs"], "inputs_receipt_changed")
    summary = _inner(src, out, loaded) if stage == "inner" else _outer(src, out, loaded)
    _log(f"stage={stage} end elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB")
    return summary
