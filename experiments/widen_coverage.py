"""Manual CLI: `python -m experiments.widen_coverage --sources-config config15.json --out coverage.json`.
W0a (parts 1 and 2) of guides/experiment_widening_design.md section 8: per-year chain coverage of the sealed panel,
then tier-4 forecast and crush label presence for the events with both chain keys. It reads no outcome value and no
crush value; forecasts are read for presence only. The report has no timestamp or path."""
import argparse
import json
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from engine.v2.contracts import ArtifactRef, KeyPredicate
from engine.v2.data.errors import DataError, fail as data_fail
from engine.v2.data.repository import Repository
from engine.v2.foundation import DocumentError, content_hash, from_document, to_document
from engine.v2.ops.errors import OpsError, fail
from engine.v2.ops.experiments import experiment_spec_from_document
from engine.v2.research._pricing import AMC, BMO, trading_calendar_from_snapshot
from engine.v2.research._scan import read_table
from engine.v2.research.progress import Progress, decision, stage
from experiments import sealed_panel_read
from experiments.native_registration import read_native_registration
from experiments.size_pnl_sources import (_bound_snapshot, _config, _open, _read_json, _refuse, _snapshot,
                                          CHAIN_MAX_OBJECT_BYTES, MAX_OBJECT_BYTES, chain_decode_cap, _snapshot_mismatch,
                                          derive_panel_id)
from experiments.size_pnl_tables import (_CRUSH_EVENT_COLUMNS, _KEY, _RecordMemo, _floats, _flag, _guarded, _invalid,
                                         _missing, _norm, _session, _values_ok, label_rows, windows)
from experiments.size_quantile_sources import load_sealed_panel
from experiments.size_quantile_stage_a import _publish
from experiments.size_quantile_y0 import _parse, capped_chain_keys

YEARS = range(2016, 2026)
CHAIN_SHARE_FLOOR = 0.45  # EXP-190's floor: reported only, never a refusal
NO_WINDOW = ("session", "no_entry_close", "no_exit_close")
_CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
_PREDS = ("pred_abs_move", "pred_iv_crush_30")
_OUTCOMES = ("crush_context_conflict", "crush_label_missing", "crush_label_skipped", "with_crush_label")


def _text(count, events):
    return "na" if not events else f"{count / events:.3f}"


def _share(count, events):
    return count / events if events else None


def _forecast_keys(repo, snap, keys, read):
    """(ticker, day) keys whose tier4 row holds both predictions: one read, values checked, never kept."""
    if not keys:
        return set()

    def keep(batch):
        norm = _norm(batch, "event_date")
        return batch.loc[np.asarray([k in keys for k in zip(norm["ticker"], norm["event_date"])], dtype=bool)]

    key_filter = (KeyPredicate(column="ticker", operator="in", values=tuple(sorted({t for t, _ in keys}))),)
    frame = _norm(_guarded("tier4_forecasts", read, repo, snap, "tier4_forecasts", [*_KEY, *_PREDS], batch_filter=keep,
                           key_filter=key_filter, max_object_bytes=MAX_OBJECT_BYTES), "event_date")
    if frame.duplicated(_KEY).any():
        raise _invalid("the forecast table repeats a (ticker, event_date) key")
    for col in _PREDS:
        frame[col] = _floats(frame, col)
    if not all(_values_ok(frame[col], allow_nan=True) for col in _PREDS):
        raise _invalid("forecast values must be finite or NaN and below the FLT_MAX sentinel")
    ok = frame["pred_abs_move"].notna() & frame["pred_iv_crush_30"].notna()
    return set(zip(frame.loc[ok, "ticker"], frame.loc[ok, "event_date"]))


def _crush_outcomes(repo, crush, survivors, read, labels):
    """Each tier-4 survivor's crush outcome: context conflict, label missing, label skipped or counted."""
    if not survivors:
        return {}
    ids, keys = {ev[0] for ev in survivors}, {(ev[1], ev[2]) for ev in survivors}

    def keep(batch):
        norm = _norm(batch, "event_date")
        hit = [eid in ids or key in keys
               for eid, key in zip(norm["event_id"].astype(str), zip(norm["ticker"], norm["event_date"]))]
        return batch.loc[np.asarray(hit, dtype=bool)]

    events = _norm(_guarded("earnings_events", read, repo, crush, "earnings_events", _CRUSH_EVENT_COLUMNS,
                            batch_filter=keep, max_object_bytes=MAX_OBJECT_BYTES), "event_date")
    flagged = events["date_conflict"].map(_flag).astype(bool).to_numpy() | events.duplicated(_KEY, keep=False).to_numpy()
    clean = events.loc[~flagged]
    passing = set(zip(clean["event_id"].astype(str), clean["ticker"], clean["event_date"],
                      clean["session"].map(_session)))
    memo = _RecordMemo(repo)
    have = {(r.partition_key, r.time_min)
            for r in _guarded("iv_crush_targets", memo.fragment_records, crush, "iv_crush_targets")}
    out, want = {}, []
    for eid, ticker, day, sess in survivors:
        if (eid, ticker, day, sess) not in passing:
            out[eid] = "crush_context_conflict"
        elif (ticker, day.date().isoformat()) not in have:
            out[eid] = "crush_label_missing"
        else:
            want.append((eid, ticker, day))
    if not want:
        return out
    frame = pd.DataFrame(want, columns=["event_id", "ticker", "event_date"])
    fetched = _guarded("iv_crush_targets", labels, memo, crush, "iv_crush_targets", [*_KEY, "skipped"], frame,
                       max_object_bytes=MAX_OBJECT_BYTES)
    rows = _norm(pd.DataFrame(fetched, columns=[*_KEY, "skipped"]), "event_date")
    if rows.duplicated(_KEY).any() or not set(zip(rows["ticker"], rows["event_date"])) <= {(t, d) for _, t, d in want}:
        raise _invalid("iv_crush_targets must hold at most one row per requested event")
    skipped = dict(zip(zip(rows["ticker"], rows["event_date"]), rows["skipped"].astype(bool)))
    for eid, ticker, day in want:
        out[eid] = "crush_label_missing" if (ticker, day) not in skipped else (
            "crush_label_skipped" if skipped[(ticker, day)] else "with_crush_label")
    return out


def coverage(sealed, *, crush_snapshot, calendar=trading_calendar_from_snapshot, chain_keys=capped_chain_keys,
             read=read_table, labels=label_rows):
    """Per-year chain counts, then tier-4 and crush label presence for events with both chain keys. An empty
    2016..2025 population refuses before any calendar or chain read."""
    repo, snap = sealed["repository"], sealed["snapshot"]
    parsed = [(str(eid), ticker, day, session) for eid, ticker, day, session in _parse(sealed)]
    events = [ev for ev in parsed if ev[2].year in YEARS]
    if not events:
        raise data_fail("POPULATION_COLLAPSED", "no admitted event falls in 2016..2025")
    counts, progress = {}, Progress("widen coverage years", len(YEARS))
    with stage("widen coverage chains"):
        cal = calendar(repo, snap, max_object_bytes=CHAIN_MAX_OBJECT_BYTES)
        for year in YEARS:
            mine = [ev for ev in events if ev[2].year == year]
            drops = dict.fromkeys(NO_WINDOW, 0)
            pairs, months = [], defaultdict(set)
            for eid, ticker, day, session in mine:
                sess = _session(session)
                entry, after, reason = windows(cal, day, sess) if sess in (AMC, BMO) else (None, None, "session")
                if reason:
                    drops[reason] += 1
                    continue
                keys = tuple((ticker, pd.Timestamp(d).normalize()) for d in (entry, after))
                pairs.append(((eid, ticker, day, sess), keys))
                for key in keys:
                    months[(key[1].year, key[1].month)].add(key)
            present = set()
            with chain_decode_cap(CHAIN_MAX_OBJECT_BYTES):
                for ym in sorted(months):
                    present |= chain_keys(repo, snap, sorted(months[ym]), max_object_bytes=CHAIN_MAX_OBJECT_BYTES)
            both = [ev for ev, keys in pairs if all(k in present for k in keys)]
            n, with_c = len(mine), len(both)
            share = "na" if not n else f"{with_c / n:.3f}"
            counts[year] = (n, drops, len(pairs), both)
            reasons = " ".join(f"{k}={v}" for k, v in drops.items())
            decision("widen coverage", f"year={year} events={n} with_chains={with_c} "
                     f"no_chains={len(pairs) - with_c} dropped: {reasons} chain_share={share}")
            progress.tick()
    cands = [ev for year in YEARS for ev in counts[year][3]]
    with stage("widen coverage tier4"):
        decision("widen coverage", f"tier4 candidates={len(cands)}")
        forecast = _forecast_keys(repo, snap, {(ev[1], ev[2]) for ev in cands}, read)
    survivors = [ev for ev in cands if (ev[1], ev[2]) in forecast]
    with stage("widen coverage crush label"):
        decision("widen coverage", f"crush candidates={len(survivors)}")
        outcome = _crush_outcomes(repo, crush_snapshot, survivors, read, labels)
    rows = []
    for year in YEARS:
        n, drops, pairs_n, both = counts[year]
        kept = [ev for ev in both if (ev[1], ev[2]) in forecast]
        tally = {k: sum(outcome[ev[0]] == k for ev in kept) for k in _OUTCOMES}
        row = {"year": str(year), "events": n, "no_window": drops, "with_chains": len(both),
               "no_chains": pairs_n - len(both), "chain_share": _share(len(both), n),
               "forecast_missing": len(both) - len(kept), "with_forecasts": len(kept),
               "forecast_share": _share(len(kept), n), **tally,
               "crush_label_share": _share(tally["with_crush_label"], n)}
        rows.append(row)
        decision("widen coverage", f"year={year} events={n} forecast_missing={row['forecast_missing']} "
                 f"with_forecasts={len(kept)} forecast_share={_text(len(kept), n)} "
                 + " ".join(f"{k}={tally[k]}" for k in _OUTCOMES)
                 + f" crush_label_share={_text(tally['with_crush_label'], n)}")
    below = [r["year"] for r in rows if r["chain_share"] is None or r["chain_share"] < CHAIN_SHARE_FLOOR]
    dropped = {"not_admitted": sealed["excluded_events"], "outside_years": len(parsed) - len(events)}
    decision("widen coverage", f"years_below_floor={','.join(below) or 'none'} "
             f"not_admitted={dropped['not_admitted']} outside_years={dropped['outside_years']}")
    return {"years": rows, "years_below_floor": below, "dropped": dropped, "event_ids": sorted(ev[0] for ev in events)}


def _build(conn, store, cfg, spec, ref, readers, workers):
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
        _bound_snapshot(conn, cfg["crush_snapshot_id"])
        crush = _snapshot(repository, cfg["crush_snapshot_id"])
        if "iv_crush_targets" not in crush.table_versions:
            raise fail(_CONFLICT, "the crush snapshot has no iv_crush_targets",
                       details={"reason": "crush_snapshot_invalid"})
        if "earnings_events" not in crush.table_versions:
            raise _missing("earnings_events is absent from the crush snapshot")
    with stage("widen coverage sealed panel"):
        sealed = load_sealed_panel(conn, store, spec, ref, max_object_bytes=CHAIN_MAX_OBJECT_BYTES, workers=workers)
    sealed.pop("rows", None)
    counted = coverage(sealed, crush_snapshot=crush, **readers)
    inputs = {"plan_id": sealed["plan"]["plan_id"], "panel_id": derive_panel_id(sealed["plan"]),
              "sealed_binding": sealed["binding"], "snapshot_id": cfg["snapshot_id"],
              "snapshot_hash": content_hash(snapshot_doc), "production_table_hash": table.manifest_hash,
              "event_ids_hash": content_hash(counted["event_ids"]), "crush_snapshot_id": cfg["crush_snapshot_id"],
              "crush_snapshot_hash": content_hash(to_document(crush)),
              "crush_targets_table_hash": crush.table_versions["iv_crush_targets"].manifest_hash,
              "crush_events_table_hash": crush.table_versions["earnings_events"].manifest_hash}
    return {"schema_version": "widen_coverage.v1", "stages": ["chain_keys", "tier4_forecasts", "crush_label"],
            "inputs": inputs,
            "chain_share_floor": CHAIN_SHARE_FLOOR, "years_below_floor": counted["years_below_floor"],
            "dropped": counted["dropped"], "years": counted["years"]}


def run(config_path, out_path, *, workers=1, **readers):
    sealed_panel_read.admit_workers(workers)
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
        body = _build(conn, store, cfg, spec, ref, readers, workers)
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
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        document = run(args.sources_config, args.out, workers=args.workers)
    except (OpsError, DataError) as exc:
        details = getattr(getattr(exc, "problem", None), "details", None) or {}
        print(f"[widen coverage] refused {exc.code} {details.get('reason', '')}".rstrip(), file=sys.stderr)
        return 2
    print(json.dumps({k: document[k] for k in ("content_hash", "years_below_floor")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
