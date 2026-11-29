"""EXP-191 S1a prepare stage: the M0 population (2023-2025 events), then its receipt as the stage commit."""
import os
import sys
import time
from pathlib import Path

import pandas as pd

from engine.v2.foundation import ensure_directory
from engine.v2.ops.errors import fail
from experiments import size_mw_prereg, size_pnl_decisions as decisions, size_pnl_driver as base
from experiments import size_width_a_fills, size_width_driver as driver
from experiments import size_width_f_report_inputs as report_inputs

HERE = Path(__file__).resolve().parent


def required_sources() -> set: return {*size_width_a_fills.SOURCE_FILES, *(p.name for p in HERE.glob("size_mw_*.py")), "EXP-189_short_vol_width_tuning/run.py", "EXP-191_model_x_width_short_vol/run.py", "label_availability.py", "size_pnl_decisions.py", "size_pnl_driver.py", "size_pnl_inputs.py", "size_pnl_outer_inputs.py", "size_pnl_readers.py", "size_pnl_receipts.py"}


def source_hashes() -> dict:
    """sha256 by name of the source files a stage binds: the required sources and the loaded modules of this folder, computed now."""
    loaded_files = (Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None))
    names = {*required_sources(), *(p.name for p in loaded_files if p.parent == HERE)}
    return {name: decisions._file_sha256(HERE / name) for name in sorted(names)}


def run(src, out_dir, *, prereg=size_mw_prereg.require_preregistration) -> dict:
    """Load the outer-stage M0 inputs, publish the population, then receipt it; returns a JSON-safe summary."""
    receipt = prereg()
    if os.environ.get("BOUNDED_RUN_NESTED") != "1": raise fail("RESOURCE_UNAVAILABLE", "run under tools/bounded_run.py --heavy", details={"reason": "not_bounded"})
    base.check_sources(src)
    probe = Path(out_dir) / "receipts"  # refuse a bad --out-dir before loading; creates nothing (a symlink to a directory is fine)
    while not os.path.lexists(probe): probe = probe.parent
    if not probe.is_dir(): raise fail("INVALID_EXPERIMENT_SPEC", "--out-dir must be a directory or a new path under one", details={"reason": "out_dir_invalid"})
    started = time.monotonic()
    print(f"[size_mw] stage=prepare start rss={base._rss_mb():.0f}MB", file=sys.stderr)
    loaded = driver._load(src, "outer", None, receipt)
    print(f"[size_mw] stage=prepare loaded rows={len(loaded['table'])} elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    table = loaded["table"].loc[lambda t: t.index.astype(str).isin(set(src.plan_frame["event_id"].astype(str)))]
    if not (pd.to_datetime(table["event_date"]) >= pd.Timestamp(base.OUTER[0])).any(): raise fail("EXPERIMENT_IDENTITY_CONFLICT", "the planned population is empty or has no 2025 event", details={"reason": "empty_population" if table.empty else "outer_predictions_unbound"})
    population = pd.DataFrame({"event_id": table.index.astype(str), "event_date": pd.to_datetime(table["event_date"]).to_numpy(),
                               "f_M0": table["pred_move"].to_numpy(dtype=float), "pred_crush": table["pred_crush"].to_numpy(dtype=float)})
    population = population.sort_values("event_id", kind="mergesort", ignore_index=True)
    out = Path(out_dir)
    ensure_directory(out / "receipts")
    digest = report_inputs._publish(out, "population", population)
    admitted, common = pd.to_datetime(src.admitted["events"]["event_date"]).dt.year, pd.to_datetime(population["event_date"]).dt.year
    coverage = {str(y): {"admitted": int((admitted == y).sum()), "common": int((common == y).sum())} for y in (2023, 2024, 2025)}
    for year, row in coverage.items():
        print(f"[size_mw] coverage {year} admitted={row['admitted']} common={row['common']} excluded={row['admitted'] - row['common']}", file=sys.stderr)
    body = {"stage": "prepare", "inputs": loaded["inputs"], "fill_model": receipt["fill_model"], "coverage": coverage,
            "events": len(population), "population_sha256": digest, "sources": source_hashes()}
    base._receipt(out / "receipts" / "population.json", body, "population_changed")
    print(f"[size_mw] stage=prepare end elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return {"stage": "prepare", "events": len(population), "coverage": coverage}
