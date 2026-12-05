"""Parallel decode of the sealed qualified panel for consumers. Lives outside the size_panel.py source closure;
workers=1 is the unchanged serial reader. Minimal pool of its own; migrate to the shared helper when #3478 lands."""
import math
import os
from concurrent.futures.process import BrokenProcessPool, ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

from engine.v2.data import query as query_mod
from engine.v2.data.errors import fail
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore
from engine.v2.ops.errors import fail as ops_fail
from engine.v2.research import _magnitude_panel_store as store
from engine.v2.research import eligible_history_pool as shared
from engine.v2.research import magnitude_panel_qualified_table as table
from engine.v2.research._snapshot import artifact_store
from engine.v2.research.progress import Progress, decision

_UNITS_PER_WORKER = 16


def admit_workers(workers):
    if type(workers) is not int or workers < 1:
        raise ops_fail("INVALID_EXPERIMENT_SPEC", "panel read workers must be a positive integer",
                       details={"reason": "workers_invalid"})


def read(repository, snapshot, context, columns, *, workers=1):
    admit_workers(workers)
    if workers == 1:
        return store.read(repository, snapshot, context, columns, lineage=False)
    if (store.existing(repository, context) != snapshot or set(snapshot.table_versions) != {table.TABLE}
            or repository.table_contract(snapshot, table.TABLE) != table.CONTRACT):
        raise fail("HOLDOUT_ACCESS_DENIED", "input is not the exact qualified panel artifact")
    query = repository._validated_query(store._bounded_query(repository, snapshot, context))
    contract, records = repository._table_records(repository.resolve(query.snapshot_id), table.TABLE,
                                                  query.table_contract_ref, query.key_filter)
    query_mod.validate_query(contract, query)
    population = query_mod.plan_scan_population(contract, records, key_filter=query.key_filter,
                                                time_interval=query.time_interval)
    repository._check_population_bound(query, population)
    bounds = {r.fragment_id: query_mod.fragment_key_bounds(r, contract) for r in population.records}
    groups = list(repository._fragment_groups(population.records, bounds))
    expected = {(t["event_id"], c["horizon_sessions"]): (t, c)
                for t in context["target_events"] for c in t["forecasts"]}
    ordered = sorted(expected)
    size = max(1, math.ceil(len(groups) / (workers * _UNITS_PER_WORKER)))
    units, offset = [], 0
    for start in range(0, len(groups), size):
        cut = [r for group in groups[start:start + size] for r in group]
        n = sum(r.row_count for r in cut)
        targets = [{**expected[k][0], "forecasts": [expected[k][1]]} for k in ordered[offset:offset + n]]
        units.append((cut, targets))
        offset += n
    if offset != len(ordered):
        raise fail("CONTRACT_MISMATCH", "qualified panel cohort incomplete")
    keep = (*(m for m in table.METADATA if m != "lineage"), *columns)
    history = {"context_id": context["history_context"]["context_id"]}
    setup = (str(artifact_store(repository).root), contract, query, context["request"]["limits"]["max_object_bytes"],
             {"context_id": context["context_id"], "history_context": history}, keep)
    decision("sealed panel read", f"workers={workers} fragments={len(population.records)} units={len(units)}")
    progress, out, peaks, pending = Progress("sealed panel read rows", len(ordered)), [], {}, []

    def consume(future):
        rows, failure, pid, rss = future.result()
        peaks[pid] = max(peaks.get(pid, 0), rss)
        if failure is not None:
            raise shared._unpack(failure)
        out.extend(rows)
        for _ in rows:
            progress.tick()

    executor = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=shared._init,
                                   initargs=setup)
    try:
        for unit in units:
            while len(pending) >= 2 * workers:
                consume(pending.pop(0))
            pending.append(executor.submit(_run_unit, unit))
        while pending:
            consume(pending.pop(0))
        peak = ", ".join(f"worker pid {pid} peak RSS {mb:.0f} MB" for pid, mb in sorted(peaks.items()))
        decision("sealed panel read", f"{peak}; parent peak RSS {shared._peak_rss_mb():.0f} MB")
    except BrokenProcessPool:
        raise fail("RESOURCE_UNAVAILABLE", "panel read worker process died") from None
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return out


def _run_unit(unit):
    rows, failure = [], None
    try:
        records, targets = unit
        root, contract, query, max_object_bytes, pins, keep = shared._SETUP
        repository = Repository(None, ArtifactStore(root), pin_snapshots=True)
        n = sum(r.row_count for r in records)
        scoped = replace(query, max_result_rows=n, max_batch_rows=min(query.max_batch_rows, n))
        batches = (r for b in repository._execute_scan(contract, records, scoped, max_object_bytes)
                   for r in b.to_pylist())
        rows = [{k: r[k] for k in keep} for r in store._validate(batches, {**pins, "target_events": targets})]
    except Exception as error:
        rows, failure = [], shared._pack(error)
    return rows, failure, os.getpid(), shared._peak_rss_mb()
