"""EXP-190 Stage A worker pool, for workers > 1. Callers: size_quantile_fits, size_quantile_calibration,
size_quantile_walk, size_quantile_stage_a and size_quantile_run; workers=1 keeps their serial code. Workers compute
only: the parent writes every artifact. Results are in submission order."""
from collections import namedtuple
from functools import partial

import numpy as np
from threadpoolctl import threadpool_limits

from engine.v2.models.training.fit_inputs import check_fitting_allowed
from engine.v2.models.training.magnitude_ridge_hgb import fit_regression_predictions
from experiments.memory_guard import rss_watchdog
from experiments.worker_pool import ordered_map

Pool = namedtuple("Pool", "workers worker_memory_bytes memory_cap_bytes", defaults=(1, 2**30, 8 * 2**30))
SERIAL = Pool()
_SHARED = None
_LIMIT = None


def admit(pool):
    ordered_map(len, [], workers=pool.workers, worker_memory_bytes=pool.worker_memory_bytes,
                memory_cap_bytes=pool.memory_cap_bytes, name="quantile pool")


def _init(limit_bytes, shared):
    """Per-worker setup: single-threaded BLAS, plus the memory limit and shared inputs for this worker's tasks."""
    global _SHARED, _LIMIT
    threadpool_limits(limits=1)  # persists for the worker's life, so workers x threads == workers
    _LIMIT = limit_bytes
    _SHARED = shared


def _bounded(task, item):
    """Run one task under the memory watchdog; the watchdog is armed only for the duration of one task."""
    with rss_watchdog(_LIMIT):
        return task(item)


def pool_map(task, items, pool, name, shared=None):
    return ordered_map(partial(_bounded, task), items, workers=pool.workers,
                       worker_memory_bytes=pool.worker_memory_bytes, memory_cap_bytes=pool.memory_cap_bytes,
                       name=name, initializer=_init,
                       initargs=(pool.worker_memory_bytes, shared),
                       crash_message="quantile worker process exited unexpectedly (a worker over its memory bound "
                                     "can cause this)")


def fit_task(job):
    """(recipe, rows, held) -> predictions. A ValueError propagates; the helper raises the earliest in order."""
    recipe, rows, held = job
    x, y, eval_x, columns = _SHARED
    train_x, train_y = (x, y) if rows is None else (x[rows], y[rows])
    fit = fit_regression_predictions(recipe, train_x, train_y, eval_x if held is None else x[held], columns=columns)
    return np.asarray(fit["predictions"], float)


def fit_map(jobs, pool, name, shared):
    check_fitting_allowed("experiments.size_quantile_pool.fit_map")  # in the parent: the guard is absent in workers
    return pool_map(fit_task, jobs, pool, name, shared)
