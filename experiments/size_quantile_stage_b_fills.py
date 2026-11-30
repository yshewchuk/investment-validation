"""EXP-190 Stage B slice K3a: binds the model A fill inputs for the driver's fill stage. Order: fill_spec, load_pins,
load_sources, size_width_f_select.open_run (A1b model A load order, then manifest and snapshot), all before any quote
read; publishes stage_b_fill_inputs.json (stage_b_fill_inputs.v2). The plan is first kept to the walk-forward years
(reason outside_walk_forward_years, before any quote read). Prices nothing: TWIN-P entry is in
size_quantile_stage_b_entry and its exit and worst-case marking in size_quantile_stage_b_exit. Refusals:
f_inputs_missing, f_pins_unreadable, input_too_large, fill_model_invalid, fill_model_id, input_unreadable, pins_invalid,
constants_id_mismatch, variant_unknown, manifest_binding, snapshot_binding, fill_inputs_changed, plus the
upstream sources refusals (unchanged codes); no fill_inputs file on a refusal.
The ladder's option_chains reads are decode-capped like the F reader's (_chain_loader)."""
import contextlib
import json
import os
import pathlib
import sqlite3
import stat
import types

import pandas as pd

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import fail
from engine.v2.research.progress import decision, stage
from experiments import fair_value_inputs as fvi
from experiments import fair_value_legs as fvl
from experiments import (
    size_pnl_ladder,
    size_pnl_readers,
    size_pnl_tables,
    size_width_f_chains,
    size_width_f_select,
)
from experiments import size_pnl_shortvol as sv
from experiments import size_pnl_sources as sources
from experiments import size_quantile_stage_a as qa

NAME, SCHEMA, MAX_PINS_BYTES = "stage_b_fill_inputs.json", "stage_b_fill_inputs.v2", 1 << 20
OUTSIDE = "outside_walk_forward_years"


@contextlib.contextmanager
def _typed():
    try:
        yield
    except (fvi.FairValueRefusal, fvl.FairValueRefusal, sv.Refusal) as exc:
        raise fail(exc.code, str(exc), details={"reason": exc.details["reason"]}) from None
    except sqlite3.Error:
        raise fail("RESOURCE_UNAVAILABLE", "catalog unavailable", details={"reason": "catalog_unavailable"}) from None


def fill_spec(spec):
    try:
        (entry,) = [a for a in spec["amendments"] if a.get("id") == "A1b"]
        model = entry["f6_fill"]["model"]
        fill = {**spec["stage_b"]["fill_model"], "id": model["id"], "constants_id": model["constants_id"],
                "fvf_id": model["fvf_id"]}
        variant = model["variant"]
    except (KeyError, TypeError, ValueError, AttributeError):
        raise qa._refuse("fill_model_invalid", "the spec lacks one A1b entry with a complete f6_fill model") from None
    if model["id"] != "A":
        raise qa._refuse("fill_model_id", "the A1b f6_fill model is not model A")
    return fill, variant


def load_pins(path):
    if path is None:
        raise qa._refuse("f_inputs_missing", "the spec selects F: pass --f-pins")
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("the f pins are not a regular file")
            if info.st_size > MAX_PINS_BYTES:
                raise fail("RESOURCE_LIMIT_EXCEEDED", "input_too_large: f pins", details={"reason": "input_too_large"})
            data = handle.read(MAX_PINS_BYTES + 1)
        if len(data) > MAX_PINS_BYTES:
            raise fail("RESOURCE_LIMIT_EXCEEDED", "input_too_large: f pins", details={"reason": "input_too_large"})
        return json.loads(data.decode("utf-8"))
    except (OSError, ValueError, RecursionError, TypeError):
        raise qa._refuse("f_pins_unreadable", "the f pins are missing, not a regular file or not JSON") from None


class _CappedScans:
    """A repository whose every scan passes the decode cap; everything else is the wrapped repository's."""

    def __init__(self, repository, cap):
        self._repository, self._cap = repository, cap

    def scan(self, query, *, table_name, max_object_bytes=None):
        return self._repository.scan(query, table_name=table_name, max_object_bytes=self._cap)

    def __getattr__(self, name):
        return getattr(self._repository, name)


def _chain_loader(repo, snap):
    """The ladder's load_index over ``repo``; each option_chains fragment decode is capped at the F reader's cap."""
    cap = size_width_f_chains.MAX_OBJECT_BYTES
    load = size_pnl_ladder.default_load_index(_CappedScans(repo, cap), snap)

    def load_index(keys):
        with stage("stage B TWIN-P chain load"), sources.chain_decode_cap(cap):
            return load(keys)
    return load_index


def _panel_plan(plan, targets):
    """The plan rows whose event_id is a sealed-panel target, in plan order; one stderr line counts the others."""
    inside = plan["event_id"].astype(str).isin({str(t["event_id"]) for t in targets}).to_numpy()
    gone = plan.loc[~inside, "event_date"]
    by_year = {int(y): int(n) for y, n in sorted(pd.to_datetime(gone).dt.year.value_counts().items())}
    decision("stage B plan", f"plan={len(plan)} kept={int(inside.sum())} excluded={len(gone)} by_year={by_year}")
    if not inside.any():
        raise fail("EXPERIMENT_IDENTITY_CONFLICT", "empty_population: no plan event is a sealed-panel target",
                   details={"reason": "empty_population"})
    return plan[inside].reset_index(drop=True)


def _window_plan(plan, years):
    """Keeps the plan rows whose event date (not entry) is in the walk-forward years, in plan order. Whole calendar
    years, so the kept quarters' ladder chunks are unchanged. One stderr line counts the excluded rows."""
    first, last = min(int(y) for y in years), max(int(y) for y in years)
    year = pd.to_datetime(plan["event_date"]).dt.year
    inside = year.between(first, last).to_numpy()
    by_year = {str(int(y)): int(n) for y, n in sorted(year[~inside].value_counts().items())}
    kept, gone = plan[inside].reset_index(drop=True), int((~inside).sum())
    decision("stage B window", f"years={first}..{last} kept={len(kept)} excluded={gone} reason={OUTSIDE} "
             f"by_year={by_year}")
    if kept.empty:
        raise fail("EXPERIMENT_IDENTITY_CONFLICT", "empty_population: no plan event is dated in the walk-forward years",
                   details={"reason": "empty_population"})
    return kept, {"first_year": first, "last_year": last, "excluded_reason": OUTSIDE, "excluded_events": gone,
                  "excluded_by_year": by_year}


def load_sources(load):
    shared = load()
    cfg, conn, sealed = shared.cfg, shared.conn, shared.sealed
    try:
        # The quote snapshot read below is sealed["snapshot"]: load_sealed_panel applies sources._bound_snapshot to
        # its pinned id before resolving it. cfg["snapshot_id"] is only compared (snapshot_binding), never read.
        repo, snap, cap = sealed["repository"], sealed["snapshot"], sources.MAX_OBJECT_BYTES
        sources._bound_snapshot(conn, cfg["crush_snapshot_id"])
        crush = sources._snapshot(repo, cfg["crush_snapshot_id"])
        admitted = size_pnl_readers.admit_events(repo, snap, sealed["as_of_month"], max_object_bytes=cap)
        tables = size_pnl_tables.tables(repo, snap, admitted, crush_snapshot=crush, max_object_bytes=cap,
                                        expected_hash=cfg["production_hash"])
        read = size_width_f_chains.option_chain_reader(repo, snap, max_object_bytes=size_width_f_chains.MAX_OBJECT_BYTES)
        index = _chain_loader(repo, snap)
        plan = _panel_plan(tables.plan_frame, sealed["context"]["target_events"])
    except BaseException:
        conn.close()
        raise
    sealed.pop("rows", None)  # load_sources is the last reader of the shared load: the panel rows go before pricing
    return types.SimpleNamespace(plan=plan, read_quotes=read, snapshot_id=cfg["snapshot_id"],
                                 expected_snapshot_id=snap.snapshot_id, sealed_binding=sealed["binding"],
                                 close=conn.close, admitted=admitted, load_index=index, fetch=tables.fetch,
                                 facts=tables.facts, target_events=sealed["context"]["target_events"],
                                 production_hash=cfg["production_hash"], production_table_hash=tables.table_hash,
                                 crush_snapshot_id=cfg["crush_snapshot_id"])


def open_fill_stage(spec, spec_hash, run_inputs_hash, load, f_pins, out_dir, years):
    with _typed(), stage("stage B fill inputs"):
        fill, variant = fill_spec(spec)
        pins = load_pins(f_pins)
        src = load_sources(load)
        try:
            src.plan, window = _window_plan(src.plan, years)
            inputs = size_width_f_select.FInputs(pins, src.read_quotes, src.snapshot_id, variant)
            run = size_width_f_select.open_run(fill, inputs, src.plan, src.expected_snapshot_id)
            plan = sorted([str(r["event_id"]), str(r["ticker"]), pd.Timestamp(r["entry_date"]).strftime("%Y-%m-%d"),
                           pd.Timestamp(r["exit_date"]).strftime("%Y-%m-%d")] for r in src.plan.to_dict("records"))
            body = {"schema_version": SCHEMA, "spec_hash": spec_hash, "run_inputs_hash": run_inputs_hash,
                    "plan_hash": content_hash(plan), "sealed_binding": src.sealed_binding,
                    "plan_events": len(src.plan), "plan_window": window, "fill_model": run.binding, **run.recorded}
            doc = qa._publish(pathlib.Path(out_dir), body, NAME, "fill_inputs_changed")
        except BaseException:
            src.close()
            raise
        note = f"constants_id={fill.get('constants_id')} variant={variant} events={len(src.plan)}"
        decision("stage B fill inputs", note)
    return types.SimpleNamespace(run=run, sources=src, receipt=doc, close=src.close)
