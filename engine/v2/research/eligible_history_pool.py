"""Spawn-pool producers for eligible_history.materialize(workers=N); the parent keeps serial order."""
import functools
import os
import pickle
import sqlite3
from concurrent.futures.process import BrokenProcessPool, ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa

from engine.v2.data.errors import fail
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore
from engine.v2.research import eligible_history as history
from engine.v2.research._snapshot import artifact_store, catalog_connection
from engine.v2.research.progress import Progress, decision

_SETUP = None


def _init(*setup):
    global _SETUP
    _SETUP = setup
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


@functools.cache
def _worker():
    """One admission per process, over its own read-only pinned catalog; a failure is not cached."""
    catalog, store_root, snapshot_id, context_id, request, admit_producer, published = _SETUP
    uri = Path(catalog).as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=30)
    conn.row_factory = sqlite3.Row
    repository = Repository(conn, ArtifactStore(store_root), pin_snapshots=True)
    snapshot = repository.resolve(snapshot_id)
    prepared = history._prepare(repository, snapshot, **request, producer=admit_producer(request))
    if prepared[0]["context_id"] != context_id:
        raise fail("INPUT_CHANGED", "worker history context differs from the parent's admission")
    return (artifact_store(repository), history._row_builder(snapshot, prepared), prepared[0]["targets"],
            context_id, request["limits"], published)


def _run_unit(start, stop):
    records, sizes, failure = [], [], None
    try:
        store, build, targets, context_id, limits, published = _worker()
        meter = Progress(f"eligible history worker {os.getpid()} unit", stop - start)
        # A skipped publication (None record) means the whole output exceeds the cap; the parent's
        # ordered admission refuses before `records` could be returned.
        def admit(size):
            sizes.append(size)
            history._admit_object(size, size, limits)
            with published.get_lock():
                published.value += size
                return published.value <= limits["max_total_bytes"]
        for target in targets[start:stop]:
            records.append(history._target_record(store, build(target), context_id, limits, admit))
            meter.tick()
    except Exception as error:
        failure = _pack(error)
    return records, sizes, failure, os.getpid(), _peak_rss_mb()


def _pack(error):
    packed = (type(error), error.args, dict(error.__dict__))
    try:
        pickle.loads(pickle.dumps(packed))
    except Exception:
        packed = (RuntimeError, (f"history worker {type(error).__name__}: {error}",), {})
    return packed


def _unpack(packed):
    cls, args, state = packed
    error = cls.__new__(cls, *args)
    error.args = args
    error.__dict__.update(state)
    return error


def _peak_rss_mb():
    """VmHWM is reset at exec; ru_maxrss would inherit the parent's peak."""
    try:
        with open("/proc/self/status", encoding="ascii", errors="replace") as handle:
            lines = handle.read(65536).splitlines()
        return next(int(line.split()[1]) / 1024 for line in lines if line.startswith("VmHWM:"))
    except (OSError, StopIteration):
        return 0


def _units(targets):
    cuts = [i for i in range(1, len(targets)) if targets[i]["ticker"] != targets[i - 1]["ticker"]]
    bounds = [0, *cuts, len(targets)]
    return list(zip(bounds, bounds[1:]))


def records(store, snapshot, prepared, limits, *, repository, request, admit_producer, workers):
    """Fragment records in target order, or the serial refusal of the earliest failing target."""
    catalog = next(path for _, name, path in catalog_connection(repository).execute("PRAGMA database_list")
                   if name == "main")
    if not catalog:
        raise fail("CONTRACT_MISMATCH", "parallel history requires a file catalog")
    units = _units(prepared[0]["targets"])
    context = get_context("spawn")
    published = context.Value("q", 0)
    initargs = (catalog, str(store.root), snapshot.snapshot_id, prepared[0]["context_id"],
                request, admit_producer, published)
    decision("eligible history workers",
             f"{workers} workers, {len(units)} units, {len(prepared[0]['targets'])} targets")
    meter = Progress("eligible history targets", len(prepared[0]["targets"]))
    out, peaks, total = [], {}, 0
    executor = ProcessPoolExecutor(workers, mp_context=context, initializer=_init,
                                   initargs=initargs)
    try:
        results = executor.map(_run_unit, *zip(*units))
        for (start, stop), (done, sizes, failure, pid, rss) in zip(units, results):
            for size in sizes:
                total += size
                history._admit_object(size, total, limits)
            if failure is not None:
                raise _unpack(failure)
            out.extend(done)
            peaks[pid] = max(peaks.get(pid, 0), rss)
            meter.tick(stop - start)
        peak = ", ".join(f"worker pid {pid} peak RSS {mb:.0f} MB" for pid, mb in sorted(peaks.items()))
        decision("eligible history workers", f"{peak}; parent peak RSS {_peak_rss_mb():.0f} MB")
    except BrokenProcessPool:
        raise fail("RESOURCE_UNAVAILABLE", "history worker process died") from None
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return out
