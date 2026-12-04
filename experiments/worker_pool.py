"""Ordered worker-pool map for experiment passes.

API contract:
- ``ordered_map(task, items, *, workers, worker_memory_bytes, memory_cap_bytes, name, initializer=None,
  initargs=(), check=None, crash_message=...)`` returns an iterator with one result per item, in
  submission order regardless of completion order.
- Admission runs at call time, before any initializer, pool or task: each setting must be ``int >= 1``
  (else INVALID_EXPERIMENT_SPEC); ``workers * worker_memory_bytes`` must not exceed ``memory_cap_bytes``
  (else a decision line is written and INVALID_EXPERIMENT_SPEC is raised). The bound is admission only;
  enforcing a worker's RSS is the initializer's job.
- ``workers == 1`` runs in the calling process: ``initializer(*initargs)`` once, then each task in order.
  Task and initializer must be safe to run in the caller; exceptions propagate unchanged.
- ``workers > 1`` uses a spawn ProcessPoolExecutor with at most ``2 * workers`` tasks in flight; task,
  initializer, items and results must be picklable.
- ``check(result)`` runs in the parent in submission order; its return value is yielded. If it raises,
  that is a task failure.
- The earliest failure in submission order is raised. For ``workers > 1``, any exit other than normal
  exhaustion (task or check error, dead worker, ``close()``, KeyboardInterrupt) cancels queued tasks and
  terminates and joins the workers. A dead worker raises RESOURCE_UNAVAILABLE with ``crash_message``.
- The helper writes no files or records. Callers publish artifacts only after taking every result. The
  pool is shut down and the stage closed before the last result is yielded, so a caller that takes exactly
  ``len(items)`` results leaves no workers behind, and closing the iterator afterwards does nothing.
- stderr: ``stage(name)`` start/done/failed lines and ``Progress(name, len(items))`` progress lines.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

from engine.v2.ops.errors import fail
from engine.v2.research.progress import Progress, decision, stage

__all__ = ["abort_executor", "ordered_map"]


def abort_executor(executor):
    """Cancel queued work, terminate workers, and join them after child cleanup."""
    processes = list(getattr(executor, "_processes", {}).values())
    terminate = getattr(executor, "terminate_workers", None)
    if callable(terminate):
        terminate()
    else:
        for process in processes:
            if process.is_alive():
                process.terminate()
    for process in processes:
        process.join()
    executor.shutdown(wait=True, cancel_futures=True)


def ordered_map(task, items, *, workers, worker_memory_bytes, memory_cap_bytes, name, initializer=None,
                initargs=(), check=None, crash_message="worker process exited unexpectedly"):
    """Return an iterator of ``task(item)`` results in item order; admission is checked now (see module doc)."""
    if any(type(value) is not int or value < 1 for value in (workers, worker_memory_bytes, memory_cap_bytes)):
        raise fail("INVALID_EXPERIMENT_SPEC", "worker pool settings are invalid")
    if workers * worker_memory_bytes > memory_cap_bytes:
        decision(name, f"refusing workers={workers}; worker_memory_bytes={worker_memory_bytes}; "
                       f"memory_cap_bytes={memory_cap_bytes}")
        raise fail("INVALID_EXPERIMENT_SPEC", "worker memory bound exceeds the caller cap")
    items = list(items)
    if workers == 1:
        return _in_process(task, items, name, initializer, initargs, check)
    return _pooled(task, items, workers, name, initializer, initargs, check, crash_message)


def _in_process(task, items, name, initializer, initargs, check):
    last = []
    with stage(name):
        if initializer is not None:
            initializer(*initargs)
        meter = Progress(name, len(items))
        for index, item in enumerate(items):
            result = task(item)
            if check is not None:
                result = check(result)
            meter.tick()
            if index < len(items) - 1:
                yield result
            else:
                last.append(result)
    yield from last


def _pooled(task, items, workers, name, initializer, initargs, check, crash_message):
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                   initializer=initializer, initargs=initargs)
    last = []
    with stage(name):
        meter = Progress(name, len(items))
        window, submitted = deque(), 0
        try:
            while submitted < len(items) or window:
                while submitted < len(items) and len(window) < 2 * workers:
                    window.append(executor.submit(task, items[submitted]))
                    submitted += 1
                result = window.popleft().result()
                if check is not None:
                    result = check(result)
                meter.tick()
                if window or submitted < len(items):
                    yield result
                else:
                    last.append(result)
        except BrokenProcessPool:
            abort_executor(executor)
            raise fail("RESOURCE_UNAVAILABLE", crash_message) from None
        except BaseException:
            abort_executor(executor)
            raise
        else:
            executor.shutdown()
    yield from last
