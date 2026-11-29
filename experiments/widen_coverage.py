"""Manual CLI: `python -m experiments.widen_coverage --sources-config config15.json --out coverage.json`.
W0a part 1 of guides/experiment_widening_design.md section 8: per-year chain coverage of the sealed panel.
It reads no outcome, forecast or crush value and moves no window. The report has no timestamp or path."""
import argparse
import json
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from engine.v2.contracts import ArtifactRef
from engine.v2.data.errors import DataError, fail as data_fail
from engine.v2.data.repository import Repository
from engine.v2.foundation import DocumentError, content_hash, from_document, to_document
from engine.v2.ops.errors import OpsError, fail
from engine.v2.ops.experiments import experiment_spec_from_document
from engine.v2.research._pricing import AMC, BMO, trading_calendar_from_snapshot
from engine.v2.research.progress import Progress, decision, stage
from experiments.native_registration import read_native_registration
from experiments.size_pnl_sources import (_bound_snapshot, _config, _open, _read_json, _refuse, _snapshot,
                                          CHAIN_MAX_OBJECT_BYTES, chain_decode_cap, _snapshot_mismatch, derive_panel_id)
from experiments.size_pnl_tables import _session, windows
from experiments.size_quantile_sources import load_sealed_panel
from experiments.size_quantile_stage_a import _publish
from experiments.size_quantile_y0 import _parse, capped_chain_keys

YEARS = range(2016, 2026)
CHAIN_SHARE_FLOOR = 0.45  # EXP-190's floor: reported only, never a refusal
NO_WINDOW = ("session", "no_entry_close", "no_exit_close")
_CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"


def coverage(sealed, *, calendar=trading_calendar_from_snapshot, chain_keys=capped_chain_keys):
    """Per-year chain counts. An empty 2016..2025 population refuses before any calendar or chain read."""
    repo, snap = sealed["repository"], sealed["snapshot"]
    parsed = [(str(eid), ticker, day, session) for eid, ticker, day, session in _parse(sealed)]
    events = [ev for ev in parsed if ev[2].year in YEARS]
    if not events:
        raise data_fail("POPULATION_COLLAPSED", "no admitted event falls in 2016..2025")
    rows, progress = [], Progress("widen coverage years", len(YEARS))
    with stage("widen coverage chains"):
        cal = calendar(repo, snap, max_object_bytes=CHAIN_MAX_OBJECT_BYTES)
        for year in YEARS:
            mine = [ev for ev in events if ev[2].year == year]
            drops = dict.fromkeys(NO_WINDOW, 0)
            pairs, months = [], defaultdict(set)
            for _, ticker, day, session in mine:
                sess = _session(session)
                entry, after, reason = windows(cal, day, sess) if sess in (AMC, BMO) else (None, None, "session")
                if reason:
                    drops[reason] += 1
                    continue
                keys = tuple((ticker, pd.Timestamp(d).normalize()) for d in (entry, after))
                pairs.append(keys)
                for key in keys:
                    months[(key[1].year, key[1].month)].add(key)
            present = set()
            with chain_decode_cap(CHAIN_MAX_OBJECT_BYTES):
                for ym in sorted(months):
                    present |= chain_keys(repo, snap, sorted(months[ym]), max_object_bytes=CHAIN_MAX_OBJECT_BYTES)
            n, with_c = len(mine), sum(all(k in present for k in keys) for keys in pairs)
            share = "na" if not n else f"{with_c / n:.3f}"
            rows.append({"year": str(year), "events": n, "no_window": drops, "with_chains": with_c,
                         "no_chains": len(pairs) - with_c, "chain_share": with_c / n if n else None})
            reasons = " ".join(f"{k}={v}" for k, v in drops.items())
            decision("widen coverage", f"year={year} events={n} with_chains={with_c} "
                     f"no_chains={len(pairs) - with_c} dropped: {reasons} chain_share={share}")
            progress.tick()
    below = [r["year"] for r in rows if r["chain_share"] is None or r["chain_share"] < CHAIN_SHARE_FLOOR]
    dropped = {"not_admitted": sealed["excluded_events"], "outside_years": len(parsed) - len(events)}
    decision("widen coverage", f"years_below_floor={','.join(below) or 'none'} "
             f"not_admitted={dropped['not_admitted']} outside_years={dropped['outside_years']}")
    return {"years": rows, "years_below_floor": below, "dropped": dropped, "event_ids": sorted(ev[0] for ev in events)}


def _build(conn, store, cfg, spec, ref, readers):
    pinned = read_native_registration(conn, store, spec).document.get("snapshot")
    if not (isinstance(pinned, dict) and pinned.get("snapshot_id") == cfg["snapshot_id"]):
        raise _snapshot_mismatch()
    with stage("widen coverage binding"):
        repository = Repository(conn, store, pin_snapshots=True)
        _bound_snapshot(conn, cfg["snapshot_id"])
        snapshot = _snapshot(repository, cfg["snapshot_id"])
        snapshot_doc, tables = to_document(snapshot), snapshot.table_versions
        if snapshot_doc != pinned:
            raise _snapshot_mismatch()
        table = tables.get("tier4_forecasts")
        if table is None or table.manifest_hash != cfg["production_hash"]:
            raise fail(_CONFLICT, "the production table does not match the expected hash",
                       details={"reason": "production_hash_mismatch"})
    with stage("widen coverage sealed panel"):
        sealed = load_sealed_panel(conn, store, spec, ref, max_object_bytes=CHAIN_MAX_OBJECT_BYTES)
    sealed.pop("rows", None)
    counted = coverage(sealed, **readers)
    inputs = {"plan_id": sealed["plan"]["plan_id"], "panel_id": derive_panel_id(sealed["plan"]),
              "sealed_binding": sealed["binding"], "snapshot_id": cfg["snapshot_id"],
              "snapshot_hash": content_hash(snapshot_doc), "production_table_hash": table.manifest_hash,
              "event_ids_hash": content_hash(counted["event_ids"])}
    return {"schema_version": "widen_coverage.v1", "stages": ["chain_keys"], "inputs": inputs,
            "chain_share_floor": CHAIN_SHARE_FLOOR, "years_below_floor": counted["years_below_floor"],
            "dropped": counted["dropped"], "years": counted["years"]}


def run(config_path, out_path, **readers):
    if os.path.lexists(out_path):
        raise _refuse("output_exists", "the output already exists")
    if not os.path.isdir(os.path.dirname(os.path.abspath(out_path))):
        raise _refuse("output_dir_missing", "the output directory is missing")
    cfg = _config(config_path)
    try:
        spec = experiment_spec_from_document(_read_json(cfg["spec"], "input_unreadable"))
        ref = from_document(ArtifactRef, _read_json(cfg["plan_ref"], "input_unreadable"))
    except (DocumentError, TypeError):
        raise _refuse("input_unreadable", "a SIZE input document is invalid") from None
    conn = None
    try:
        conn, store = _open(cfg)
        body = _build(conn, store, cfg, spec, ref, readers)
    except MemoryError:
        raise fail("RESOURCE_LIMIT_EXCEEDED", "the coverage report ran out of memory") from None
    except sqlite3.Error:
        raise fail("RESOURCE_UNAVAILABLE", "catalog unavailable", details={"reason": "catalog_unavailable"}) from None
    finally:
        if conn is not None:
            conn.close()
    return _publish(Path(os.path.dirname(os.path.abspath(out_path))), body, os.path.basename(out_path), "output_exists")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Per-year chain coverage of the sealed panel (W0a, widening design section 8).")
    parser.add_argument("--sources-config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        document = run(args.sources_config, args.out)
    except (OpsError, DataError) as exc:
        details = getattr(getattr(exc, "problem", None), "details", None) or {}
        print(f"[widen coverage] refused {exc.code} {details.get('reason', '')}".rstrip(), file=sys.stderr)
        return 2
    print(json.dumps({k: document[k] for k in ("content_hash", "years_below_floor")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
