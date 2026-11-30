"""EXP-191 report (S1a part 2b, S6a, S6b part 1): the one-table report of M0 at production widths (k = 1), the pass bar over every model (size_mw_verdict), the per-model tables (size_mw_tables) and the recommended model's 2025 declined share, manual-only; the P rows are the taken rows with width_arm '1.0'. Refusal order: the guard, the windows (INVALID_EXPERIMENT_SPEC), model_stage_missing for M0's stages, population_changed for population.json, model_stage_missing for every run model's stages, then
population_changed (M0's inner summary onward; the tuning_receipt_* refusals keep their reason). It reads only the bound receipts, receipts/bias_ratio.json (hash bound by population.json), the bound M0 scored files and, when the recommendation is P, A, B or D, the recommended run model's bound outer scored files (declined_share); never a source, the population parquet or an unbound file. Files written: proposed_rule.json, then REPORT.md last; both only on success, and every value is computed before either is written."""
import hashlib, json, os, sys, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from engine.v2.foundation import fsync_directory
from engine.v2.models import frozen_state_io
from engine.v2.ops.errors import fail
from experiments import experiment_windows, size_mw_arms as arms, size_mw_prereg, size_mw_success as mw, size_mw_tables as mw_tables, size_mw_tuning as mw_tuning, size_mw_verdict as verdict, size_pnl_decisions as decisions, size_pnl_driver as base, size_pnl_receipts as receipts, size_pnl_report as tables, size_pnl_shortvol as sv, size_width_account as account, size_width_diag as diag, size_width_driver as driver, size_width_f_views as views, size_width_sweep as sweep
from experiments.size_mw_inner import _refuse
from experiments.size_pnl_shortvol import Refusal

PERIODS, VIEW_ROWS = ("2023H2", "2024"), (("model A", "primary"), ("mid", "mid"), ("harsh", "harsh"))
MONEY = ("entry_cost", "exit_value", "entry_cost_mid", "exit_value_mid", "entry_cost_harsh", "exit_value_harsh", "secured_per_contract")
COLUMNS = ["event_id", "event_date", "structure", "status", "width_arm", "entry_date", "exit_date", *MONEY]
HEADERS = ["period", "fill view", "trades", "funded", "final equity $", "return %", "max drawdown %"]


def _bad(message):
    return _refuse("population_changed", message)


def _bind(summary, pop, receipt):
    """The inner summary, the population and the guard bind one M0 stage, one population, one spec and one fill model (A); returns the variant."""
    fill, bound = receipt["fill_model"], summary["fill_model"]
    ok = (summary["stage"] == "inner" and summary["model"] == "M0" and pop["content_hash"] == summary["population_receipt"]
          and pop["population_sha256"] == summary["population_sha256"] and pop["inputs"]["spec_hash"] == receipt["spec_hash"]
          and pop["fill_model"] == fill and bound["fill_model_id"] == "A" == fill["id"] and bound["constants_id"] == fill["constants_id"]
          and bound["fvf_id"] == fill["fvf_id"] and bound["variant"] in views.A_VARIANTS)
    if not ok: raise _bad("the inner summary, the population and the guard do not bind one M0 stage")
    return bound["variant"]


def _decode(data, month, used):
    """One scored file's COLUMNS, read only after its footer passes: typed and encoded as diag allows, within the budget of all files so far."""
    pf = pq.ParquetFile(data)
    schema, md = pf.schema_arrow, pf.metadata
    if not set(COLUMNS) <= set(schema.names): raise _bad(f"scored file {month} lacks a needed column")
    chunks = [c for c in (md.row_group(i).column(j) for i in range(md.num_row_groups) for j in range(md.num_columns)) if c.path_in_schema in COLUMNS]
    if not all(diag._allowed(schema.field(c).type) or pyarrow.types.is_null(schema.field(c).type) for c in COLUMNS) or any(not set(c.encodings) <= diag.ENCODINGS for c in chunks):
        raise _bad(f"scored file {month} has a column of another type or encoding")
    used[0] += sum(c.total_uncompressed_size for c in chunks)
    used[1] += md.num_rows
    if used[0] > diag.MAX_DECODED_BYTES or used[1] > diag.MAX_ROWS: raise _bad(f"scored file {month} exceeds the decoded size or row budget")
    data.seek(0)
    table = pq.ParquetFile(data, read_dictionary=[c for c in COLUMNS if diag._is_text(schema.field(c).type)]).read(columns=COLUMNS)
    used[0] += sum(diag._expanded(table.column(c)) for c in COLUMNS if pyarrow.types.is_dictionary(table.schema.field(c).type))
    if used[0] > diag.MAX_DECODED_BYTES: raise _bad(f"scored file {month} exceeds the decoded size or row budget")
    for i, field in enumerate(table.schema):  # dictionary columns become their value type, as in size_width_diag
        if pyarrow.types.is_dictionary(field.type): table = table.set_column(i, field.name, table.column(i).cast(field.type.value_type))
    return table.to_pandas()


def _frames(scored, summary, months, started, label):
    """One frame per bound output month: each file hashed before it is parsed, _decode budgeted across this call's files, the month check on every row."""
    used = [0, 0]
    for done, month in enumerate(months, start=1):
        found = frozen_state_io.read_hashed(scored / f"{month}.parquet", decisions.MAX_DECISIONS_BYTES, "scored file is larger than MAX_DECISIONS_BYTES")
        if found is None or found[0] != "sha256:" + summary["months"][month]["scored_sha256"]: raise _bad(f"scored file {month} does not match its bound sha256")
        frame = _decode(found[1], month, used)
        if not (pd.to_datetime(frame["event_date"]).dt.strftime("%Y-%m").eq(month).fillna(False)).all(): raise _bad(f"scored file {month} has a row dated outside its month")
        driver._progress(label, done, len(months), started)
        yield frame


def _rows(scored, summary, months, started):
    """The P rows (taken, width_arm '1.0') of the bound output months, by structure in NAMES order, then month, then file order; the month check covers all rows."""
    parts = [frame[(frame["status"] == "taken") & (frame["width_arm"] == "1.0")] for frame in _frames(scored, summary, months, started, "size_mw report")]
    taken = pd.concat(parts or [pd.DataFrame(columns=COLUMNS)], ignore_index=True)
    order = {name: i for i, name in enumerate(sv.NAMES)}
    if taken["structure"].map(order).isna().any(): raise _bad("a taken row has a structure outside NAMES")
    if not np.isfinite(taken[list(MONEY)].to_numpy(dtype=float)).all(): raise _bad("a taken row has a non-finite money value")
    if any(pd.to_datetime(taken[col]).isna().any() for col in ("entry_date", "exit_date")): raise _bad("a taken row has a missing entry_date or exit_date")
    return taken.sort_values("structure", key=lambda s: s.map(order), kind="mergesort", ignore_index=True)


def _declined(out, pop, stages, bodies, rec, started):
    """{structure: declined / (declined + taken)} of the recommended width's 2025 rows from the run model's bound outer files; {} and no read for no_change or E."""
    if rec is None or rec[1] == "E": return {}
    run, width, factors = pop["arms"][rec[0]]["run_as"], rec[1], verdict.factors(pop, bodies, rec)
    outer = stages[run]["outer"]
    months = sorted(m for m, v in outer["months"].items() if v["output"] is True)
    if any(str(pd.Period(m, "M")) != m or not sweep.WINDOWS["2025"][0] <= pd.Period(m, "M").start_time < sweep.WINDOWS["2025"][1] for m in months): raise _bad("a bound outer month is not a 2025 YYYY-MM month")
    counts = {n: [0, 0] for n in sv.NAMES}  # declined, total
    for frame in _frames(out / "models" / run / "scored", outer, months, started, "size_mw report declined"):
        if frame["status"].isna().any(): raise _bad(f"outer scored file of {run} has a null status")
        for n in sv.NAMES:
            part = frame[(frame["structure"] == n) & (frame["width_arm"] == str(float(factors[n])))]
            counts[n][0] += int((part["status"] != "taken").sum())
            counts[n][1] += len(part)
    print(f"[size_mw] report declined_share model={run} width={width} months={len(months)}", file=sys.stderr)
    return {n: (d / t if t else None) for n, (d, t) in counts.items()}


def _table(rows, periods):
    """One row per period and view: the seven-structure $200,000 account of the period's taken rows that exit before the window ends."""
    body = []
    for period in periods:
        window = sweep.WINDOWS[period]
        part = sweep.in_window(rows, window)
        part = part[pd.to_datetime(part["exit_date"]) < window[1]]
        if part.empty: continue
        for label, mark in VIEW_ROWS:
            acct = account.simulate_account(part, mark)
            body.append([period, label, len(part), acct["funded"], f"{acct['final_equity']:.2f}", f"{100 * acct['total_return']:.2f}", f"{100 * acct['max_drawdown']:.2f}"])
    return body


def _text(summary, pop, receipt, variant, body, periods, bound, rule_sha, per_model, passing):
    unavailable = [f"{p}: not available (no bound output month)." if p not in bound else f"{p}: not available (no reportable trade in its bound months)." for p in PERIODS if p not in periods]
    blocks = ["# EXP-191 report", f"Model A variant `{variant}`; structures {', '.join(sv.NAMES)}; one cash-secured $200,000 account per period, started fresh; a trade counts in a period when its event date is in it and it exits before the period ends; each view funds at its own debit; the taken set is model A's; mid and harsh never decide. Every model's inner and outer stages and tuning receipts are bound too.",
              f"Bound: spec hash {receipt['spec_hash']}, population receipt hash {pop['content_hash']}, inner summary content_hash {summary['content_hash']}.", f"proposed_rule.json sha256 {rule_sha}", *unavailable,
              "2025: not in this table (it reads M0's inner stage only); per-model accounts, 2025 included, follow.", "## Seven-structure $200,000 accounts, M0 at P", "**POST-HOC (EXP-191, model A)**", tables.md_table(HEADERS, body), per_model, passing]
    return "\n\n".join(blocks) + "\n"


def _publish(out, rule_text, text):
    """proposed_rule.json, then REPORT.md last: each from a same-directory temporary file, fsynced before it is replaced. When REPORT.md cannot be replaced,
    proposed_rule.json is unlinked so no rule outlives its report. No temporary file outlives the call."""
    names = []
    try:
        for data in (rule_text, text):
            with tempfile.NamedTemporaryFile("w", dir=out, delete=False, suffix=".tmp", encoding="utf-8") as handle:
                names.append(handle.name)
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(names[0], out / "proposed_rule.json")
        try:
            os.replace(names[1], out / "REPORT.md")
        except BaseException:
            (out / "proposed_rule.json").unlink(missing_ok=True)
            raise
        fsync_directory(out)
    finally:
        for name in names: Path(name).unlink(missing_ok=True)


def run(out_dir, *, prereg=size_mw_prereg.require_preregistration) -> dict:
    """The M0 report at k = 1 and the pass bar over every model's bound stages; proposed_rule.json and REPORT.md are published last, and only when every check passed."""
    receipt = prereg()
    windows = arms.windows_of(receipt)
    if windows.periods != experiment_windows.REGISTERED.periods:
        raise fail("INVALID_EXPERIMENT_SPEC", "the pass bar covers only the registered periods and their date boundaries (#3326)", details={"reason": "windows_invalid"})
    out = Path(out_dir)
    m0 = out / "models" / "M0" / "receipts"
    missing = [f"M0/{s}" for s in ("inner", "outer") if not (m0 / f"{s}_summary.json").is_file()]
    if missing: raise _refuse("model_stage_missing", f"the stages have not run: {', '.join(missing)} missing")
    started = time.monotonic()
    print(f"[size_mw] stage=report start rss={base._rss_mb():.0f}MB", file=sys.stderr)
    try: pop = receipts.load_receipt(out / "receipts" / "population.json")
    except (Refusal, OSError, ValueError, KeyError, TypeError, AttributeError) as exc: raise _bad(str(exc)) from exc
    missing = [f"{m}/{s}" for m in verdict.run_models(pop) for s in ("inner", "outer") if not (out / "models" / m / "receipts" / f"{s}_summary.json").is_file()]
    if missing: raise _refuse("model_stage_missing", f"the stages have not run: {', '.join(missing)} missing")
    try: summary = receipts.load_receipt(m0 / "inner_summary.json")
    except (Refusal, OSError, ValueError, KeyError, TypeError, AttributeError) as exc: raise _bad(str(exc)) from exc
    try:  # a summary that cannot load is population_changed, not a tuning reason
        stages = verdict.load_stages(out, pop, summary, windows)
        print(f"[size_mw] report stages bound models={len(stages)}", file=sys.stderr)
    except (Refusal, OSError, ValueError, KeyError, TypeError, AttributeError) as exc: raise _bad(str(exc)) from exc
    try:
        variant = _bind(summary, pop, receipt)
        months = sorted(m for m, v in summary["months"].items() if v["output"] is True)
        if any(str(pd.Period(m, "M")) != m for m in months): raise _bad("a bound month key is not a YYYY-MM month")
        bound = [p for p in PERIODS if any(sweep.WINDOWS[p][0] <= pd.Period(m, "M").start_time < sweep.WINDOWS[p][1] for m in months)]
        rows = _rows(out / "models" / "M0" / "scored", summary, months, started)
        body = _table(rows, bound)
        periods = [p for p in PERIODS if any(line[0] == p for line in body)]
        print(f"[size_mw] report decision variant={variant} output_months={len(months)} unavailable={','.join(p for p in PERIODS if p not in periods) or 'none'}", file=sys.stderr)
        bodies = {}  # every model's tuning bodies, each bound to its inner summary
        mw_tuning.frozen(out, {m: s["inner"] for m, s in stages.items()}, None, bodies)
        table, rec, results, breakevens = verdict.decide(pop, stages, bodies)
        declined = _declined(out, pop, stages, bodies, rec, started)
        rule = verdict.proposed(pop, stages, bodies, table, rec, variant, receipt, summary["fill_model"], declined)
        rule_text = json.dumps(rule, indent=2, sort_keys=True, allow_nan=False) + "\n"
        per_model = mw_tables.markdown(out, pop, stages, bodies)
        text = _text(summary, pop, receipt, variant, body, periods, bound, hashlib.sha256(rule_text.encode("utf-8")).hexdigest(), per_model, verdict.markdown(pop, table, rec, variant, results, breakevens, rule))
        print(f"[size_mw] report verdict candidates={len(mw.CANDIDATES)} passed={sum(r['passed'] for r in table.values())} recommendation={'no_change' if rec is None else f'{rec[0]}/{rec[1]}'} variant={variant}", file=sys.stderr)
    except Refusal as exc:
        if str(exc.details.get("reason")).startswith("tuning_receipt_"): raise  # tuning refusals keep their own reason
        raise _bad(str(exc)) from exc
    except (OSError, ValueError, KeyError, TypeError, AttributeError, pyarrow.ArrowException) as exc: raise _bad(str(exc)) from exc
    _publish(out, rule_text, text)
    print(f"[size_mw] stage=report end elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return {"stage": "report", "model": "M0", "months": len(months), "periods": periods, "recommendation": rule["recommendation"], "recommended_model": None if rec is None else rec[0]}
