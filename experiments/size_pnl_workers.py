"""EXP-188 pass A fan-out: ``fan_out`` runs ``fn(item, shared)`` per item in spawn workers (``workers`` > 1), results in item order;
the serial path is a list comprehension in the caller. Writes no files or records. ``admit`` bounds the pool: workers * worker bytes
+ parent bytes <= max RSS. The per-worker bound is admission only; bounded_run's tree RSS cap enforces memory."""
import math
import sys
from dataclasses import dataclass

from engine.v2.ops.errors import OpsError, fail
from engine.v2.research.progress import decision
from experiments.size_pnl_shortvol import Refusal
from experiments.worker_pool import ordered_map

GIB = 1 << 30
_FN = _SHARED = None  # set in each spawned worker by _init


@dataclass(frozen=True)
class FanOut:
    workers: int = 1
    worker_bytes: int = 1
    cap_bytes: int = 1


SERIAL = FanOut()


def _refuse(message, reason="workers_invalid"):
    return fail("INVALID_EXPERIMENT_SPEC", message, details={"reason": reason})


def admit(workers, worker_memory_gb, parent_memory_gb, max_rss_gb):
    """SERIAL for one worker (memory ignored); else the pool, or a refusal when its bound does not fit ``max_rss_gb``."""
    if type(workers) is not int or workers < 1: raise _refuse("workers must be an int >= 1")
    if workers == 1: return SERIAL
    gbs = (worker_memory_gb, parent_memory_gb, max_rss_gb)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in gbs): raise _refuse("workers > 1 needs finite memory bounds > 0")
    worker, parent, cap = (int(v * GIB) for v in gbs)
    if min(worker, parent, cap) < 1: raise _refuse("memory bounds are below one byte")
    line = f"workers={workers}; worker_memory_gb={worker_memory_gb}; parent_memory_gb={parent_memory_gb}; max_rss_gb={max_rss_gb}"
    if workers * worker + parent > cap:
        decision("pnl workers", f"refusing {line}")
        raise _refuse("worker memory bound exceeds max RSS", "workers_memory")
    decision("pnl workers", f"admitted {line}")
    return FanOut(workers, worker, cap - parent)


def _init(fn, shared):
    global _FN, _SHARED
    _FN, _SHARED = fn, shared
    sys.stdout = sys.stderr  # run.py's stdout is one JSON document


def _task(item):
    try: return ("ok", _FN(item, _SHARED))
    except Refusal as exc: return ("refusal", exc.code, str(exc), exc.details)
    except OpsError as exc: return ("ops", exc.problem)


def _unpack(got):
    if got[0] == "ok": return got[1]
    if got[0] == "refusal": raise Refusal(*got[1:])
    raise OpsError(got[1])


def fan_out(fan, fn, items, shared, name):
    """``[fn(item, shared) for item in items]``, in item order; a spawn pool when ``fan.workers`` > 1. Refusals keep their class."""
    if fan.workers == 1: return [fn(item, shared) for item in items]
    return list(ordered_map(_task, items, workers=fan.workers, worker_memory_bytes=fan.worker_bytes, memory_cap_bytes=fan.cap_bytes, name=name,
                            initializer=_init, initargs=(fn, shared), check=_unpack, crash_message="pnl pass A worker process exited unexpectedly"))
