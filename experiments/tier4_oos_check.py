"""Tier-4 out-of-sample check, parts 1-3b of W0b (guides/experiment_widening_design.md). Each row needs fold_start = event month's first day
Never after event; champion model id. Part 2 (tier4_oos_refit) refits each champion: each fold trains only on rows dated strictly before fold_start <= event date.
Part 3a (tier4_oos_late) counts late-printing labels per fold and per year as a caveat, never a failure. Part 3b (tier4_oos_legacy): when the v2 contract lacks
any model_id/fold_start column, a pinned legacy tier4 table is read; fold_rows then runs on the legacy table, and v2_equality requires
its keys and every non-key v2 column to equal v2; refit runs on v2. Exit 0 pass, 1 fail,
2 refused. Manual CLI, bounded_run."""
import argparse, contextlib, hashlib, json, os, resource, sqlite3, sys, tempfile, time
from pathlib import Path

import pandas as pd

from engine.models import registry
from engine.models.training import common, iv_crush, size_model
from engine.v2.contracts.data import TimeInterval
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore
from engine.v2.models.frozen_state_io import read_bounded_state
from engine.v2.research._scan import _scan_interval
from experiments import tier4_oos_late as late, tier4_oos_legacy as legacy, tier4_oos_refit as refit
from experiments.tier4_oos_refit import Failed, _log

SCHEMA, YEARS, TABLE, KEY = "tier4_oos.v1", (2015, 2025), "tier4_forecasts", ["ticker", "event_date"]
PRODUCERS = {"pred_abs_move": "size", "pred_iv_crush_30": "iv_crush"}
PROVENANCE = [f"{p}_{s}" for p in PRODUCERS for s in ("model_id", "fold_start")]
COLUMNS = [*KEY, *PRODUCERS, *PROVENANCE]
ALL_TIME = TimeInterval(column="event_date", start_inclusive="1900-01-01", end_exclusive="2100-01-01")
MAX_REGISTRY_BYTES, MAX_OBJECT_BYTES, MAX_TABLE_ROWS, MAX_SOURCE_BYTES = 16 << 20, 512 << 20, 2_000_000, 1 << 20


def champion_rows(registry_bytes):
    models = json.loads(registry_bytes)["models"]
    rows = list(models.values()) if isinstance(models, dict) else models
    out = {}
    for producer, role in PRODUCERS.items():
        hits = [r for r in rows if r.get("champion") and r.get("role") == role and r.get("strategy") == "*"]
        if len(hits) != 1:
            raise Failed("champion_missing", f"{role}: {len(hits)} champion rows")
        out[producer] = hits[0]
    return out


def _load(args, inputs):
    raw = read_bounded_state(Path(registry.REGISTRY_PATH), MAX_REGISTRY_BYTES)
    champs = champion_rows(raw)
    inputs["registry_sha256"], inputs["champions"] = hashlib.sha256(raw).hexdigest(), {p: r["id"] for p, r in champs.items()}
    if not Path(args.store_root).is_dir():
        raise Failed("store_missing", args.store_root)
    with contextlib.closing(sqlite3.connect(Path(args.catalog).resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        repo = Repository(conn, ArtifactStore(args.store_root), pin_snapshots=True)
        snap = repo.resolve(args.snapshot_id)
        if TABLE not in snap.table_versions:
            raise Failed("table_missing", TABLE)
        inputs.update(snapshot_id=args.snapshot_id, table_manifest_hashes={TABLE: snap.table_versions[TABLE].manifest_hash})
        contract = repo.table_contract(snap, TABLE)
        names = [x.name for x in contract.columns]
        if absent := [c for c in COLUMNS if c not in names]:
            # Fallback only when every absent column is provenance and both legacy flags were given (main refuses a lone flag).
            if not set(absent) <= set(PROVENANCE) or args.legacy_tier4 is None:
                raise Failed("column_missing", json.dumps(absent))
        read = names if absent else COLUMNS
        expected = sum(r.row_count for r in repo.fragment_records(snap, TABLE))
        if expected > MAX_TABLE_ROWS:
            raise Failed("table_too_large", f"{expected} manifest rows exceed {MAX_TABLE_ROWS}")
        # No partition column, and key filters only take eq/in over a ticker list we would have to get elsewhere.
        frames = _scan_interval(repo, snap, TABLE, contract, read, (), ALL_TIME, max_object_bytes=MAX_OBJECT_BYTES)
        t4 = pd.concat(frames or [pd.DataFrame(columns=read)], ignore_index=True)
        t4 = t4.assign(ticker=t4["ticker"].astype(str), event_date=pd.to_datetime(t4["event_date"]).dt.normalize())
        if len(t4) != expected:
            raise Failed("incomplete_read", f"read {len(t4)} of {expected} manifest rows")
        inputs["table_rows"] = len(t4)
        if t4.duplicated(KEY).any():
            raise Failed("duplicate_keys", "a tier4 key repeats")
        for p in PRODUCERS:
            if not set(range(2016, 2026)) <= set(t4.loc[t4[p].notna(), "event_date"].dt.year):
                raise Failed("empty_year", f"{p}: a year 2016-2025 has no stored forecast")
        legacy_frame = None
        if absent:
            _log(f"fallback: contract lacks {', '.join(absent)}; reading the pinned legacy tier4 table for them")
            inputs["legacy_tier4"] = {"absent_columns": absent, "sha256": None, "rows": None}
            required = [*KEY, *absent, *(c for c in names if c not in KEY)]
            legacy_frame = legacy.load_legacy(args.legacy_tier4, args.legacy_tier4_sha256, required, KEY, MAX_TABLE_ROWS,
                                              inputs["legacy_tier4"])
        inputs["module_sha256"] = {Path(m.__file__).name: hashlib.sha256(read_bounded_state(Path(m.__file__), MAX_SOURCE_BYTES)).hexdigest()
                                   for m in (size_model, iv_crush, common, refit, late, legacy, sys.modules[__name__])}
        rows = refit.load_refit(repo, snap, champs, inputs)
    return (t4, legacy_frame, inputs["champions"], *rows)


def _fold_rows(t4, champions, rec):
    checks, started, failures = {}, time.monotonic(), 0
    for done, p in enumerate(PRODUCERS, start=1):
        rows = t4[t4[p].notna() & t4["event_date"].dt.year.between(*YEARS)]
        fold_start = pd.to_datetime(rows[f"{p}_fold_start"], errors="coerce")
        masks = {"bad_fold_start": fold_start != rows["event_date"].dt.to_period("M").dt.to_timestamp(),
                 "bad_model_id": rows[f"{p}_model_id"] != champions[p], "cutoff_not_before_event": ~(fold_start <= rows["event_date"])}
        bad = pd.concat(masks, axis=1).any(axis=1)
        years = sorted({int(y) for y in rows.loc[bad, "event_date"].dt.year})
        checks[p] = {"rows": len(rows), **{k: int(m.sum()) for k, m in masks.items()}, "failed_years": years}
        failures += bool(bad.any())
        rate = done / max(time.monotonic() - started, 1e-9)
        _log(f"producers done {done}/{len(PRODUCERS)}, rate {rate:.2f}/s, ETA {(len(PRODUCERS) - done) / rate:.0f} s, failures {failures}")
    rec["row_checks"] = checks
    if failures:
        raise Failed("fold_row_mismatch", json.dumps(checks, sort_keys=True))


def _run(args, rec):
    state, failure = [], None
    stages = (("inputs", lambda: state.extend(_load(args, rec["inputs"]))),
              ("fold_rows", lambda: _fold_rows(state[0] if state[1] is None else state[1], state[2], rec)),
              ("v2_equality", lambda: legacy.v2_equality(state[0], state[1], KEY, rec)),
              ("refit", lambda: refit.refit(state[0], state[2], *state[3:], rec)))
    for stage, run in stages:
        started = time.monotonic()
        _log(f"stage {stage} start")
        try:
            run()
        except Exception as exc:
            reason, detail = exc.args if isinstance(exc, Failed) else (getattr(exc, "code", type(exc).__name__), str(exc)[:500])
            failure = {"stage": stage, "reason": reason, "detail": detail}
        finally:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            _log(f"stage {stage} end elapsed={time.monotonic() - started:.1f}s rss={rss:.0f}MiB")
        if failure:
            _log(f"failed at stage {stage}: {failure['reason']}")
            break
    else:
        _log("all stages passed; late-printing label counts are a caveat to read, not a failure")
    rec["failure"], rec["status"] = failure, ("fail" if failure else "pass")


def _publish(out, doc):
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=".tier4_oos.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(json.dumps(doc, sort_keys=True, indent=1, allow_nan=False).encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, out)
    finally:
        os.unlink(tmp)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Tier-4 out-of-sample check: writes one tier4_oos.json receipt.")
    for flag in ("--catalog", "--store-root", "--snapshot-id", "--out"):
        parser.add_argument(flag, required=True)
    parser.add_argument("--legacy-tier4", help="pinned legacy tier4_forecasts.parquet, for provenance columns the v2 contract lacks")
    parser.add_argument("--legacy-tier4-sha256", help="sha256 hex pinned for --legacy-tier4")
    args = parser.parse_args(argv)
    if (args.legacy_tier4 is None) != (args.legacy_tier4_sha256 is None):
        _log("refused: --legacy-tier4 and --legacy-tier4-sha256 must be given both or neither. Nothing read or written.")
        return 2
    out = Path(args.out)
    if out.exists() or not out.parent.is_dir():
        _log(f"refused: {out} exists or its parent is not a directory. Nothing read or written.")
        return 2
    rec = {"schema": SCHEMA, "status": None, "failure": None, "years": list(YEARS), "row_checks": None, "v2_equality": None, "refit": None,
           "inputs": dict.fromkeys(["snapshot_id", "table_manifest_hashes", "registry_sha256", "champions", "table_rows", "module_sha256",
                                    "refit_rows", "legacy_tier4"])}
    _run(args, rec)
    try:
        _publish(out, rec)
    except FileExistsError:
        _log(f"refused: {out} appeared during the run. No receipt written.")
        return 2
    print(f"{rec['status']} {out}")
    return 1 if rec["status"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
