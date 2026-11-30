"""EXP-190 Stage B K2: rebuilds Stage A's Q, Q_raw quantiles and tail pools from stored fit receipts and bound labels;
nothing is refit. Manual-only: no production caller (only the manual Stage B CLI). `--tickers` never narrows this
stage (donor pools are cross-ticker). Artifact stage_b_quantiles.json (stage_b_quantiles.v1); refusals in order."""
import sqlite3
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from engine.v2.contracts import ArtifactRef
from engine.v2.foundation import DocumentError, content_hash, from_document
from engine.v2.ops.errors import OpsError, fail
from engine.v2.ops.experiments import experiment_spec_from_document
from engine.v2.research.progress import Progress, decision, stage
from experiments import size_pnl_sources as sources, size_quantile_walk as walk
from experiments.size_quantile_calibration import QCOLS, calibrate, predictions_from_receipts
from experiments.size_quantile_sources import load_sealed_panel, training_labels
from experiments.size_quantile_stage_a import REPORT, SCHEMA as REPORT_SCHEMA, _in_period, _plain, _publish, _refuse
from experiments.size_quantile_stage_b_receipt import ARMS, _load
MALFORMED = (KeyError, TypeError, AttributeError, ValueError, IndexError)
@contextmanager
def sealed_session(sources_config):
    """One sealed load per run: yields load(), which opens the panel on its first call and returns that same namespace
    after. Every connection opened is closed when the block ends, on success or error."""
    opened, shared = [], []

    def load():
        if not shared:
            cfg = sources._config(sources_config)
            try:
                spec = experiment_spec_from_document(sources._read_json(cfg["spec"], "input_unreadable"))
                ref = from_document(ArtifactRef, sources._read_json(cfg["plan_ref"], "input_unreadable"))
            except (DocumentError, TypeError):
                raise fail("INVALID_EXPERIMENT_SPEC", "input unreadable", details={"reason": "input_unreadable"})
            conn, store = sources._open(cfg)
            opened.append(conn)
            with stage("stage B sealed panel"):
                sealed = load_sealed_panel(conn, store, spec, ref)
            if sealed["snapshot"].snapshot_id != cfg["snapshot_id"]: raise sources._snapshot_mismatch()
            shared.append(SimpleNamespace(cfg=cfg, conn=conn, store=store, sealed=sealed))
        return shared[0]

    try:
        yield load
    except sqlite3.Error:
        raise fail("RESOURCE_UNAVAILABLE", "catalog unavailable", details={"reason": "catalog_unavailable"}) from None
    finally:
        for conn in opened: conn.close()
def _receipts(original, base):
    """Steps 2-3: stored paired rows per source, then each fit receipt the report names, bound to its pinned hash."""
    try:
        stored = {s: [(r["event_id"], [r[c] for c in QCOLS]) for r in original["arms"][s]["conditional"]["rows"]]
                  for s in ARMS}
        if not all(stored[s] and all(isinstance(e, str) for e, _ in stored[s]) for s in ARMS):
            raise ValueError("no stored rows, or a non-str event id")
    except MALFORMED:
        raise _refuse("quantile_rebuild_mismatch", "the original report's stored paired rows are malformed") from None
    try:
        years, hashes = original["inputs"]["years"], original["inputs"]["fit_receipt_hashes"]
        if not (isinstance(years, list) and years and isinstance(hashes, dict) and set(hashes) == set(years)):
            raise ValueError("years and fit_receipt_hashes disagree")
        receipts, progress = {}, Progress("stage B fit receipts", len(years))
        for year in years:
            name = f"fit_{year}.json"
            try:
                receipts[year] = _load(base / "fits" / name, name, walk.SCHEMA, hashes[year])
            except OpsError as exc:
                if exc.problem.details.get("reason") == "stage_a_not_passed":
                    raise _refuse("quantile_receipt_unbound", f"{name} is missing or not bound to its hash") from None
                raise
            progress.tick()
        return stored, predictions_from_receipts(receipts)
    except MALFORMED:
        raise _refuse("quantile_receipt_unbound", "the fit receipts do not give a usable prediction set") from None
def _bind(sealed, predictions, inputs):
    """Steps 5-7: the binding and cutoff before any label read; then the labels, their hashes, and calibrate."""
    try:
        if sealed["binding"] != inputs.get("sealed_binding"):
            raise _refuse("quantile_inputs_unbound", "sealed_binding differs from the original report")
        if sealed["evaluation_labels_before"] != inputs.get("evaluation_labels_before"):
            raise _refuse("quantile_inputs_unbound", "evaluation_labels_before differs from the original report")
        targets = pd.DataFrame(sealed["context"]["target_events"]).set_index("event_id")
        ids = sorted(set(predictions.index) | set(_in_period(sealed, targets)))
        moves = training_labels(sealed, [e["event_id"] for e in sealed["events"]], sealed["evaluation_labels_before"])
        frame = moves[moves["event_id"].astype(str).isin(ids)]
        pairs = frame[["event_id", "absolute_move_pct"]].values.tolist()
        avail = [[str(e), float(a), str(t)] for e, a, t in
                 zip(moves["event_id"], moves["absolute_move_pct"], moves["target_available_on"])]
        hashes = {"evaluation_labels_hash": content_hash(sorted(_plain(pairs))),
                  "b1b2_labels_hash": content_hash(sorted(_plain(avail)))}
        for key, value in hashes.items():
            if value != inputs.get(key):
                raise _refuse("quantile_inputs_unbound", f"{key} differs from the original report")
        labelled = frame.assign(event_id=frame["event_id"].astype(str)).set_index("event_id").reindex(predictions.index)
        events = targets.loc[predictions.index, ["event_date", "ticker", "label_end"]].assign(
            y=labelled["absolute_move_pct"].to_numpy(float), available=labelled["target_available_on"].to_numpy(object))
        arms, pools, _ = calibrate(predictions, events)
        return arms, pools, hashes
    except MALFORMED:
        raise _refuse("quantile_inputs_unbound", "the sealed inputs do not bind to the original report") from None
def _rows(sealed, arms, pools, stored):
    """Steps 8-9: the stored rows that differ, then per source in ARMS order every admitted event's row."""
    years = pd.to_datetime(pd.DataFrame(sealed["context"]["target_events"]).set_index("event_id")["event_date"]).dt.year
    rows, bad = [], []
    for s in ARMS:
        pos, values = {e: k for k, e in enumerate(arms[s].index)}, arms[s][QCOLS].to_numpy(float).tolist()
        reasons, months = arms[s]["reason"].tolist(), arms[s]["month"].tolist()
        for e, levels in stored[s]:
            k = pos.get(e)
            if k is None or not pd.isna(reasons[k]) or values[k] != levels:
                bad.append(f"{s}/{e}")
        decision("stage B rebuild", f"{s} stored rows compared={len(stored[s])}")
        block = []
        for e in sorted(x["event_id"] for x in sealed["events"]):
            k = pos.get(e)
            status = "no_fit_prediction" if k is None else "ok" if pd.isna(reasons[k]) else reasons[k]
            block.append({"event_id": e, "source": s, "year": int(years[e]), "status": status,
                          "levels": values[k] if status == "ok" else None,
                          "thin_tail": status == "ok" and (s, months[k]) not in pools})
        decision("stage B rebuild", f"{s} status={dict(sorted(Counter(r['status'] for r in block).items()))} "
                 f"thin_tail={sum(r['thin_tail'] for r in block)}")
        rows += block
    return rows, bad
def rebuild_quantiles(load, stage_a_dir, out_dir, pins, spec_hash) -> dict:
    """Rebuild and publish stage_b_quantiles.json; returns {"document": the doc, "pools": calibrate's pools}."""
    original = _load(Path(stage_a_dir) / REPORT, REPORT, REPORT_SCHEMA, pins["original_report_content_hash"])
    with stage("stage B fit receipts"):
        stored, predictions = _receipts(original, Path(stage_a_dir))
    sealed = load().sealed
    with stage("stage B labels"):
        arms, pools, hashes = _bind(sealed, predictions, original["inputs"])
    with stage("stage B rebuild"):
        rows, bad = _rows(sealed, arms, pools, stored)
        if bad: raise _refuse("quantile_rebuild_mismatch", f"{len(bad)} stored row(s) differ; first {bad[0]}")
        events = sorted([x["event_id"], x["event_date"], x["label_end"]] for x in sealed["events"])
        body = {"schema_version": "stage_b_quantiles.v1", "spec_hash": spec_hash, "level_columns": QCOLS,
                "inputs": {"original_report_content_hash": pins["original_report_content_hash"],
                           "fit_receipt_hashes": original["inputs"]["fit_receipt_hashes"], "sealed_binding":
                           sealed["binding"], "evaluation_labels_before": sealed["evaluation_labels_before"],
                           **hashes, "events_hash": content_hash(events)},
                "tail_pools_hash": content_hash([[a, f"{m:%Y-%m}", lo.tolist(), hi.tolist()]
                                                 for (a, m), (lo, hi) in sorted(pools.items())]),
                "rows": rows}
        document = _publish(Path(out_dir), body, "stage_b_quantiles.json", "quantiles_changed")
    return {"document": document, "pools": pools}
