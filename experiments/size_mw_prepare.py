"""EXP-191 prepare stage (S1a, S2, S2b): the population (the spec's windowed events, the common event set of the stored arms: M0, M3, E-log, N-log; BC's rows are M0's), the BC ratios through January of the outer year (bias_ratio receipt), with Q_raw's forecasts (f_Q_raw, read from the pinned fit files, not part of the common set), then the population receipt as the stage commit."""
import os
import sys
import time
from pathlib import Path

import pandas as pd

from engine.v2.foundation import ensure_directory
from engine.v2.ops.errors import fail
from experiments import size_mw_arms as arms, size_mw_bias as bias, size_mw_prereg, size_mw_qraw as qraw, size_pnl_decisions as decisions, size_pnl_driver as base
from experiments import size_width_a_fills, size_width_driver as driver
from experiments import size_width_f_report_inputs as report_inputs

HERE = Path(__file__).resolve().parent


def required_sources() -> set: return {*size_width_a_fills.SOURCE_FILES, *(p.name for p in HERE.glob("size_mw_*.py")), "EXP-189_short_vol_width_tuning/run.py", "EXP-191_model_x_width_short_vol/run.py", "label_availability.py", "size_pnl_decisions.py", "size_pnl_driver.py", "size_pnl_inputs.py", "size_pnl_outer_inputs.py", "size_pnl_readers.py", "size_pnl_receipts.py"}


def source_hashes() -> dict:
    """sha256 by name of the source files a stage binds: the required sources and the loaded modules of this folder, computed now."""
    loaded_files = (Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None))
    names = {*required_sources(), *(p.name for p in loaded_files if p.parent == HERE)}
    return {name: decisions._file_sha256(HERE / name) for name in sorted(names)}


def run(src, out_dir, *, prereg=size_mw_prereg.require_preregistration, fits_dir=None) -> dict:
    """Load the outer-stage M0 inputs and the Q_raw fit files (fits_dir), publish the population (the common event set of the stored arms: M0, M3, E-log, N-log; f_Q_raw on it), its bias_ratio receipt (bound by population.json's "bias_ratio" hash), then receipt it (Q_raw's arm binds the loaded file hashes); returns a JSON-safe summary. Refusals before publishing write nothing; a refusal or failure while publishing the receipts (e.g. report_input_changed, population_changed) can leave an unbound parquet or bias_ratio.json."""
    receipt = prereg(); windows = arms.windows_of(receipt)
    if os.environ.get("BOUNDED_RUN_NESTED") != "1": raise fail("RESOURCE_UNAVAILABLE", "run under tools/bounded_run.py --heavy", details={"reason": "not_bounded"})
    base.check_sources(src)
    probe = Path(out_dir) / "receipts"  # refuse a bad --out-dir before loading; creates nothing (a symlink to a directory is fine)
    while not os.path.lexists(probe): probe = probe.parent
    if not probe.is_dir(): raise fail("INVALID_EXPERIMENT_SPEC", "--out-dir must be a directory or a new path under one", details={"reason": "out_dir_invalid"})
    started = time.monotonic()
    print(f"[size_mw] stage=prepare start rss={base._rss_mb():.0f}MB", file=sys.stderr)
    arms.log_window(windows, ",".join(arms.ARMS))
    bound_arms = arms.bind(src, windows)
    q_pins = qraw.pins(receipt)
    hashes, values = qraw.load_fits(fits_dir, q_pins)
    loaded = driver._load(src, "outer", None, receipt, windows=windows)
    print(f"[size_mw] stage=prepare loaded rows={len(loaded['table'])} elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    plan = set(src.plan_frame["event_id"].astype(str))
    own = {"M0": set(loaded["table"].index.astype(str)) & plan}  # the loaded M0 table is already cut by the facts and label rules
    missing, labelled = base._facts_missing(loaded["facts_all"]), set(loaded["labels"].index.astype(str))  # labelled covers every admitted pre-outer event, not only M0's rows: driver._load reads labels with event_ids=None
    for arm in arms.STORED[1:]:
        t = bound_arms[arm]["table"]
        ids = set(t.index.astype(str)) & plan
        extra = ids - set(loaded["facts_all"].index.astype(str))
        miss = missing | (base._facts_missing(base._load_facts(src, extra)) if extra else set())
        pre = {str(e) for e, d in zip(t.index, pd.to_datetime(t["event_date"])) if d < pd.Timestamp(windows.inner_end)}
        own[arm] = ids - miss - (pre - labelled)
    common = set.intersection(*own.values())  # E is within own["M0"], the loaded M0 rows: the rows driver._load fetches facts for
    bias_body, _ = bias.fixed(src, windows)  # R1 order: reader refusals before empty_population; nothing is written yet
    table = loaded["table"][loaded["table"].index.astype(str).isin(common)]
    if not (pd.to_datetime(table["event_date"]) >= pd.Timestamp(windows.inner_end)).any(): raise fail("EXPERIMENT_IDENTITY_CONFLICT", f"the planned population is empty or has no {windows.outer_year} event", details={"reason": "empty_population" if table.empty else "outer_predictions_unbound"})
    eids = table.index.astype(str)
    q_forecast = qraw.forecasts(values, eids, pd.to_datetime(table["event_date"]).dt.year.to_numpy())  # after the empty and unbound checks; aligned with eids
    population = pd.DataFrame({"event_id": eids, "event_date": pd.to_datetime(table["event_date"]).to_numpy(), "f_M0": table["pred_move"].to_numpy(dtype=float), "f_BC": bias.scale(table, bias_body["months"])["pred_move"].to_numpy(dtype=float),
                               **{f"f_{a}": bound_arms[a]["table"]["pred_move"].set_axis(bound_arms[a]["table"].index.astype(str)).reindex(eids).to_numpy(dtype=float) for a in arms.STORED[1:]}, "f_Q_raw": q_forecast, "pred_crush": table["pred_crush"].to_numpy(dtype=float)})
    population = population.sort_values("event_id", kind="mergesort", ignore_index=True)
    out = Path(out_dir)
    ensure_directory(out / "receipts")
    digest = report_inputs._publish(out, "population", population)
    admitted = pd.to_datetime(src.admitted["events"]["event_date"]).dt.year
    years, year_of = list(range(int(windows.data_start[:4]), windows.outer_year + 1)), {str(e): pd.Timestamp(d).year for e, d in zip(src.plan_frame["event_id"], src.plan_frame["event_date"])}
    coverage = {}
    for y in years:  # lost_only over the stored arms only; BC has M0's own coverage, so it is not another arm in any "others"
        own_y = {a: {e for e in own[a] if year_of[e] == y} for a in arms.STORED}
        lost = {}
        for a in arms.STORED:
            others = [own_y[b] for b in arms.STORED if bound_arms[b]["model_id"] != bound_arms[a]["model_id"]]
            lost[a] = len(set.intersection(*others) - own_y[a]) if others else 0
        own_n = {a: len(own_y[a]) for a in arms.STORED}
        coverage[str(y)] = row = {"admitted": int((admitted == y).sum()), "common": sum(year_of[e] == y for e in common), "own": {a: own_n["M0" if a == "BC" else a] for a in arms.ARMS if a != qraw.ARM}, "lost_only": {a: lost["M0" if a == "BC" else a] for a in arms.ARMS if a != qraw.ARM}}  # BC's own and lost_only are M0's
        print(f"[size_mw] coverage {y} admitted={row['admitted']} common={row['common']} excluded={row['admitted'] - row['common']} own={row['own']} lost_only={row['lost_only']}", file=sys.stderr)
    bias_hash = base._receipt(out / "receipts" / "bias_ratio.json", bias_body, "population_changed")["content_hash"]
    body = {"stage": "prepare", "inputs": loaded["inputs"], "fill_model": receipt["fill_model"], "coverage": coverage,
            "events": len(population), "population_sha256": digest, "sources": source_hashes(), "bias_ratio": bias_hash,
            "arms": {**{a: {k: bound_arms[a][k] for k in ("model_id", "run_as", "names", "bindings")} for a in bound_arms},
                     qraw.ARM: {"model_id": qraw.model_id(q_pins), "run_as": qraw.ARM, "names": [qraw.ARM], "bindings": {"inner": qraw.binding(hashes), "outer": qraw.binding(hashes)}}}}
    base._receipt(out / "receipts" / "population.json", body, "population_changed")
    print(f"[size_mw] stage=prepare end elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return {"stage": "prepare", "events": len(population), "coverage": coverage}
