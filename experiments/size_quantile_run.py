"""EXP-190 Q6c: `python -m experiments.size_quantile_run --sources-config CFG --out-dir DIR [--tickers 50]
[--spec-path SPEC]`. Writes run_inputs.json (size_quantile_run_inputs.v2, which also binds the panel, snapshot ids
and the windows block) before any fit, then fits/ and stage_a_report.json; a smoke writes fits/ and smoke_record.json
(size_quantile_smoke.v1: timing, no verdict, score or ledger row). Years run from Y0 through the last sealed year. The
spec's windows block (stage_a_windows) gives outer_year, and the walk-forward's first year is walk_forward.y0 when the
spec pins it (A1d), else the emit_from year: a computed Y0 that differs from that refuses, and the full run refuses
unless the last sealed year is outer_year. A spec declaring `selection_binding: pre_selection` runs on a sealed,
unrun search and refuses seal_unavailable unless the driver seal is recorded: B3 is not_testable (selection_absent)
and the selection record is never read. `--workers N` (default 1) runs the walk-forward fits, arm S's within-year
fits (years stay serial) and arm CRPS scoring in N spawned processes; the fit receipts and the Stage A report are
identical for any N (the smoke record's timing and peak RSS are not). Manual-only."""
import argparse
import functools
import hashlib
import json
import os
import resource
import sqlite3
import sys
import time
from pathlib import Path

from engine.v2.contracts import ArtifactRef
from engine.v2.data.errors import DataError
from engine.v2.foundation import DocumentError, content_hash, from_document
from engine.v2.ops.errors import OpsError, fail
from engine.v2.ops.experiments import experiment_spec_from_document
from engine.v2.research.progress import decision, stage
from experiments import size_pnl_inputs, size_pnl_sources as sources, size_pnl_tables
from experiments.magnitude_search_records import read_record
from experiments.memory_guard import rss_watchdog
from experiments.size_pnl_readers import admit_events, read_production
from experiments.size_quantile_b3 import bind_series
from experiments.size_quantile_binding import bind_b3
from experiments.size_quantile_pool import SERIAL, Pool, admit
from experiments.size_quantile_prereg import SPEC_PATH, load_spec, require_preregistration
from experiments.size_quantile_sources import load_sealed_panel
from experiments.size_quantile_stage_a import _publish, check_decision_dates, run_stage_a, stage_a_windows, walk_start
from experiments.size_quantile_walk import fit_walk_forward
from experiments.size_quantile_y0 import y0_report

CAP_BYTES, SMOKE_SALT = 8 * 2**30, "exp190-smoke"


@stage("quantile inputs")
def load_inputs(cfg, conn, store, binding_mode=None):
    try:
        spec = experiment_spec_from_document(sources._read_json(cfg["spec"], "input_unreadable"))
        ref = from_document(ArtifactRef, sources._read_json(cfg["plan_ref"], "input_unreadable"))
    except (DocumentError, TypeError):
        raise fail("INVALID_EXPERIMENT_SPEC", "input unreadable", details={"reason": "input_unreadable"}) from None
    pre = binding_mode == size_pnl_inputs.PRE_SELECTION
    sealed = load_sealed_panel(conn, store, spec, ref, require_seal=pre)
    repo, snap, cap = sealed["repository"], sealed["snapshot"], sources.MAX_OBJECT_BYTES
    if snap.snapshot_id != cfg["snapshot_id"]:
        raise sources._snapshot_mismatch()
    sources._bound_snapshot(conn, cfg["crush_snapshot_id"])
    crush = sources._snapshot(repo, cfg["crush_snapshot_id"])
    admitted = admit_events(repo, snap, sealed["as_of_month"], max_object_bytes=cap)
    tables = size_pnl_tables.tables(repo, snap, admitted, crush_snapshot=crush, max_object_bytes=cap,
                                    expected_hash=cfg["production_hash"])
    cached = functools.cache(tables.fetch)
    def fetch(columns, ids):  # one read per key: the production rows bound in run_inputs.json are the rows Stage A uses
        return cached(tuple(columns), tuple(ids)).copy()
    production = read_production(fetch, admitted, expected_hash=cfg["production_hash"], table_hash=tables.table_hash)
    read = functools.partial(read_record, conn, store, sealed["plan"]["anchor"]["run_id"])
    binding = bind_b3(sealed["plan"], None if pre else read("selection"), binding_mode=binding_mode)
    admit = size_pnl_inputs.population_admit(repo, snap, sealed["as_of_month"], max_object_bytes=cap)
    b3 = {**bind_series(sealed["plan"], read, binding, admit), "rule": binding["rule"],
          "m3_candidate_id": binding["m3_candidate_id"]}
    return {"sealed": sealed, "admitted": admitted, "fetch": fetch, "production": production,
            "table_hash": tables.table_hash, "b3": b3, "b3_read": read, "b3_admit": admit}


def smoke_subset(sealed, count):
    ranked = sorted({e["ticker"] for e in sealed["events"]},
                    key=lambda t: (hashlib.sha256(f"{t}|{SMOKE_SALT}".encode()).hexdigest(), t))
    chosen = ranked[:count]
    events = [e for e in sealed["events"] if e["ticker"] in chosen]
    ids = {e["event_id"] for e in events}
    rows = [r for r in sealed["rows"] if r["event_id"] in ids]
    decision("quantile smoke", f"tickers={len(ranked)} kept={len(chosen)} events={len(events)} rows={len(rows)}")
    return {**sealed, "events": events, "rows": rows,
            "binding": content_hash({"sealed": sealed["binding"], "smoke_tickers": chosen})}, chosen


def _run(sources_config, out_dir, tickers, pool=SERIAL, **paths):
    guard, out_dir = require_preregistration(**paths), Path(out_dir)
    if tickers is not None and (type(tickers) is not int or tickers < 1):
        raise fail("INVALID_EXPERIMENT_SPEC", "tickers invalid", details={"reason": "smoke_tickers_invalid"})
    if not next(p for p in (out_dir, *out_dir.parents) if os.path.lexists(p)).is_dir():
        raise fail("INVALID_EXPERIMENT_SPEC", "out dir not a directory", details={"reason": "out_dir_not_directory"})
    if tickers is not None and out_dir.exists() and any(out_dir.iterdir()):
        raise fail("INVALID_EXPERIMENT_SPEC", "out dir not fresh", details={"reason": "smoke_out_dir_not_fresh"})
    admit(pool)
    spec, digest = load_spec(paths.get("spec_path", SPEC_PATH))
    if digest != guard["spec_hash"]:
        raise fail("EXPERIMENT_IDENTITY_CONFLICT", "spec changed", details={"reason": "spec_changed"})
    windows = stage_a_windows(spec)
    start = walk_start(spec, windows)
    decision("quantile walk start", f"y0={start} first_period={windows.periods[0][0]}")
    mode = size_pnl_inputs.selection_binding(spec)
    if mode:
        decision("quantile B3",
                 "mode=pre_selection reason=selection_absent (declared by the spec; selection is not read)")
    else:
        decision("quantile B3", "mode=selected reason=no_declaration")
    cfg = sources._config(sources_config)
    conn, store = sources._open(cfg)
    try:
        inputs = load_inputs(cfg, conn, store, binding_mode=mode)
        y0 = y0_report(inputs["sealed"], spec)
        if int(y0["y0"]) != start:  # refuse before any artifact, for full and smoke alike
            raise fail("INVALID_EXPERIMENT_SPEC", f"windows invalid: computed Y0 {y0['y0']} differs from the spec's Y0 "
                       f"{start}", details={"reason": "windows_invalid"})
        years = [str(y) for y in range(int(y0["y0"]), int(y0["sealed_years"][-1]) + 1)]
        # the full run's periods end in the spec's outer_year; refuse before any artifact
        if tickers is None and y0["sealed_years"][-1] != str(windows.outer_year):
            raise fail("INVALID_EXPERIMENT_SPEC", "years invalid", details={"reason": "stage_a_years_invalid"})
        sealed, chosen = (inputs["sealed"], None) if tickers is None else smoke_subset(inputs["sealed"], tickers)
        if tickers is not None:  # the full path runs this in run_stage_a, after run_inputs.json
            check_decision_dates(sealed, years, windows)
        body = {"schema_version": "size_quantile_run_inputs.v2", "mode": "full" if tickers is None else "smoke",
                "spec_hash": guard["spec_hash"], "preregistered_at": guard["preregistered_at"],
                "plan_id": sealed["plan"]["plan_id"], "panel_id": sealed["panel_id"],
                "snapshot_id": sealed["snapshot"].snapshot_id, "sealed_binding": sealed["binding"], "years": years,
                "y0": y0, "windows": windows.block(),
                "production_binding": inputs["production"]["binding"], "production_table_hash": inputs["table_hash"],
                "b3_binding": inputs["b3"]["binding"], "smoke_tickers": chosen}
        record = _publish(out_dir, body, "run_inputs.json", "run_inputs_changed")
        if tickers is None:
            doc = run_stage_a(sealed, years, inputs["admitted"], inputs["fetch"], out_dir,
                              production_hash=cfg["production_hash"], table_hash=inputs["table_hash"],
                              b3_read=inputs["b3_read"], b3_admit=inputs["b3_admit"],
                              bound_b3_binding=inputs["b3"]["binding"], run_inputs_hash=record["content_hash"],
                              bound_spec_hash=guard["spec_hash"], pool=pool, **paths)
            return {"mode": "full", "status": doc["status"], "reasons": doc["reasons"],
                    "content_hash": doc["content_hash"], "report": str(out_dir / "stage_a_report.json")}
        started = time.monotonic()
        receipts = fit_walk_forward(sealed, spec, years, out_dir / "fits", pool=pool)
        smoke = {"schema_version": "size_quantile_smoke.v1", "run_inputs_hash": record["content_hash"],
                 "events": len(sealed["events"]), "tickers": len(chosen), "fit_seconds": time.monotonic() - started,
                 "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                 "fit_status": {y: r["status"] for y, r in receipts.items()},
                 "fit_receipt_hashes": {y: r["content_hash"] for y, r in receipts.items()}}
        return _publish(out_dir, smoke, "smoke_record.json", "smoke_record_changed")
    finally:
        conn.close()


def run(sources_config, out_dir, tickers=None, *, cap_bytes=CAP_BYTES, pool=SERIAL,
        **paths):  # paths: the guard's path overrides
    try:
        with rss_watchdog(cap_bytes), stage("quantile stage A run"):
            return _run(sources_config, out_dir, tickers, pool, **paths)
    except MemoryError:
        raise fail("RESOURCE_LIMIT_EXCEEDED", "stage A ran out of memory") from None
    except sqlite3.Error:
        raise fail("RESOURCE_UNAVAILABLE", "catalog unavailable", details={"reason": "catalog_unavailable"}) from None


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tickers", type=int, default=None, help="smoke: this many tickers (smallest sha256 ranks)")
    parser.add_argument("--no-ledger", action="store_true", help="accepted no-op: this runner never writes the ledger")
    parser.add_argument("--spec-path", default=None, help="EXP-190 spec or a widened new-id spec")
    parser.add_argument("--workers", type=int, default=1, help="spawned worker processes (1 = serial)")
    parser.add_argument("--worker-memory-gb", type=int, default=1, help="resident bound per worker, GiB")
    parser.add_argument("--pool-memory-gb", type=int, default=8, help="cap on workers x worker memory, GiB")
    args = parser.parse_args(argv)
    paths = {} if args.spec_path is None else {"spec_path": Path(args.spec_path)}
    pool = Pool(args.workers, args.worker_memory_gb * 2**30, args.pool_memory_gb * 2**30)
    try:
        print(json.dumps(run(args.sources_config, args.out_dir, args.tickers, pool=pool, **paths)))
    except (OpsError, DataError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
