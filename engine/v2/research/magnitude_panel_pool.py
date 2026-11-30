"""Spawn-pool row producers for size_panel.materialize(workers=N); the parent keeps serial order."""
import functools
import itertools
import os
import sqlite3
from concurrent.futures.process import BrokenProcessPool, ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from engine.v2.data.errors import fail
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore, canonical_json
from engine.v2.research import eligible_history_pool as shared
from engine.v2.research import magnitude_panel_qualified as panel
from engine.v2.research._snapshot import artifact_store, catalog_connection
from engine.v2.research.progress import decision


@functools.cache
def _worker():
    catalog, store_root, source_id, price_id, context, inputs, admit_producer = shared._SETUP
    if canonical_json(admit_producer({})) != canonical_json(context["producer"]):
        raise fail("INPUT_CHANGED", "worker panel producer differs from the parent's admission")
    conn = sqlite3.connect(Path(catalog).as_uri() + "?mode=ro", uri=True, isolation_level=None, timeout=30)
    conn.row_factory = sqlite3.Row
    repository = Repository(conn, ArtifactStore(store_root), pin_snapshots=True)
    return panel._row_builder(repository, *map(repository.resolve, (source_id, price_id)), context, inputs)


def _run_unit(unit):
    rows, failure = [], None
    try:
        for stored in unit:
            rows.append(_worker()(stored))
    except Exception as error:
        failure = shared._pack(error)
    return rows, failure, os.getpid(), shared._peak_rss_mb()


def _guarded(history_rows, late):
    """A stream error ends the stream; it is raised after every earlier row is applied."""
    try:
        yield from history_rows
    except Exception as error:
        late.append(error)


def _consume(future, peaks):
    rows, failure, pid, rss = future.result()
    peaks[pid] = max(peaks.get(pid, 0), rss)
    yield from rows
    if failure is not None:
        raise shared._unpack(failure)


def rows(repository, source, price_snapshot, context, inputs, history_rows, *, workers, admit_producer):
    """Row stream in serial order; at most 2 * workers units are submitted and not yet consumed."""
    catalog = [path for _, name, path in catalog_connection(repository).execute("PRAGMA database_list")
               if name == "main"][0]
    if not catalog:
        raise fail("CONTRACT_MISMATCH", "parallel panel requires a file catalog")
    by_event = {target["event_id"]: target["ticker"] for target in context["target_events"]}
    setup = (catalog, str(artifact_store(repository).root), source.snapshot_id, price_snapshot.snapshot_id,
             context, inputs, admit_producer)
    decision("qualified panel workers", f"{workers} workers, {len(context['target_events'])} targets")
    peaks, pending, late = {}, [], []
    executor = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=shared._init,
                                   initargs=setup)
    try:
        for _, run in itertools.groupby(_guarded(history_rows, late), lambda row: by_event[row["event_id"]]):
            while len(pending) >= 2 * workers:
                yield from _consume(pending.pop(0), peaks)
            pending.append(executor.submit(_run_unit, list(run)))
        while pending:
            yield from _consume(pending.pop(0), peaks)
        if late:
            raise late[0]
        peak = ", ".join(f"worker pid {pid} peak RSS {mb:.0f} MB" for pid, mb in sorted(peaks.items()))
        decision("qualified panel workers", f"{peak}; parent peak RSS {shared._peak_rss_mb():.0f} MB")
    except BrokenProcessPool:
        raise fail("RESOURCE_UNAVAILABLE", "panel worker process died") from None
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
