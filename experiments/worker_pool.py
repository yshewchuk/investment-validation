"""Ordered worker-pool map for experiment passes.

API contract:
- ``ordered_map(task, items, *, workers, worker_memory_bytes, memory_cap_bytes, name, initializer=None,
  initargs=(), check=None, crash_message=..., total=None)`` returns an iterator with one result per item, in
  submission order regardless of completion order.
- Admission runs at call time, before any initializer, pool, task or item pull: each setting must be ``int >= 1``
  (else INVALID_EXPERIMENT_SPEC); ``workers * worker_memory_bytes`` must not exceed ``memory_cap_bytes``
  (else a decision line is written and INVALID_EXPERIMENT_SPEC is raised). The bound is admission only;
  enforcing a worker's RSS is the initializer's job.
- Items are consumed lazily and never copied. The item count is ``total`` when given (it must be
  ``type(total) is int and total >= 0``, else INVALID_EXPERIMENT_SPEC); otherwise it is ``len(items)``, so an
  unsized iterable without ``total=`` is refused at call time with INVALID_EXPERIMENT_SPEC. The count is used
  only for progress lines. An error raised by iterating items aborts the run when that item is pulled.
- ``workers == 1`` runs in the calling process: ``initializer(*initargs)`` once, then each task in order, with
  items pulled one ahead. Task and initializer must be safe to run in the caller; exceptions propagate unchanged.
- ``workers > 1`` uses a spawn ProcessPoolExecutor with at most ``2 * workers`` tasks in flight; at most
  ``2 * workers`` items are pulled beyond results taken. Task, initializer, items and results must be picklable.
- ``check(result)`` runs in the parent in submission order; its return value is yielded. If it raises,
  that is a task failure.
- The earliest failure in submission order is raised. For ``workers > 1``, any exit other than normal
  exhaustion (task or check error, dead worker, ``close()``, KeyboardInterrupt) cancels queued tasks and
  terminates and joins the workers. A dead worker raises RESOURCE_UNAVAILABLE with ``crash_message``.
- The helper writes no files or records. Callers publish artifacts only after taking every result. The
  pool is shut down and the stage closed before the last result is yielded, so a caller that takes exactly
  ``len(items)`` results leaves no workers behind, and closing the iterator afterwards does nothing.
- stderr: ``stage(name)`` start/done/failed lines and ``Progress(name, total)`` progress lines.
"""
import collections.abc
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

from engine.v2.ops.errors import fail
from engine.v2.research.progress import Progress, decision, stage

__all__ = ["abort_executor", "ordered_map"]

_END = object()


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
                initargs=(), check=None, crash_message="worker process exited unexpectedly", total=None):
    """Return an iterator of ``task(item)`` results in item order; admission is checked now (see module doc)."""
    if any(type(value) is not int or value < 1 for value in (workers, worker_memory_bytes, memory_cap_bytes)):
        raise fail("INVALID_EXPERIMENT_SPEC", "worker pool settings are invalid")
    if workers * worker_memory_bytes > memory_cap_bytes:
        decision(name, f"refusing workers={workers}; worker_memory_bytes={worker_memory_bytes}; "
                       f"memory_cap_bytes={memory_cap_bytes}")
        raise fail("INVALID_EXPERIMENT_SPEC", "worker memory bound exceeds the caller cap")
    if total is None:
        if not isinstance(items, collections.abc.Sized):
            raise fail("INVALID_EXPERIMENT_SPEC", "worker pool item count is required")
        total = len(items)
    elif type(total) is not int or total < 0:
        raise fail("INVALID_EXPERIMENT_SPEC", "worker pool item count is required")
    if workers == 1:
        return _in_process(task, items, total, name, initializer, initargs, check)
    return _pooled(task, items, total, workers, name, initializer, initargs, check, crash_message)


def _in_process(task, items, total, name, initializer, initargs, check):
    last = []
    with stage(name):
        if initializer is not None:
            initializer(*initargs)
        meter = Progress(name, total)
        source = iter(items)
        item = next(source, _END)
        while item is not _END:
            result = task(item)
            if check is not None:
                result = check(result)
            meter.tick()
            item = next(source, _END)
            if item is not _END:
                yield result
            else:
                last.append(result)
    yield from last


def _pooled(task, items, total, workers, name, initializer, initargs, check, crash_message):
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                   initializer=initializer, initargs=initargs)
    last = []
    with stage(name):
        meter = Progress(name, total)
        window = deque()
        source = iter(items)
        exhausted = False

        def fill():
            nonlocal exhausted
            while not exhausted and len(window) < 2 * workers:
                item = next(source, _END)
                if item is _END:
                    exhausted = True
                else:
                    window.append(executor.submit(task, item))

        try:
            fill()
            while window:
                result = window.popleft().result()
                if check is not None:
                    result = check(result)
                meter.tick()
                fill()
                if window:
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
