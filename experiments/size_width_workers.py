"""EXP-189 #3468: per-month simulate and candidate scoring in a worker pool, consumed in month order by the parent.
``scored`` yields ``(chunk, events, output, ready)``; ``ready`` is ``{"sims", "frames"}`` from a worker, or ``{}`` where the parent scores the month. Scratch is removed when it ends.
``swept`` (#3499) runs whole fake draws one per task, each draw's months serial in its worker; a draw that fails in a worker is recomputed in the parent.
The anchor is one more swept task (#3524); ``scored(scorers=)`` also scores the inner width_flex months, one frames/trials pair per scorer, in the pool."""
import contextlib
import os
import pickle
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from engine import pnl_sim
from engine.v2.ops.errors import fail
from experiments import size_pnl_shortvol as sv, size_width_f_quotes, size_width_f_rows, size_width_pricing
from experiments.size_pnl_ladder import _rss_mib
from experiments.size_width_sweep import Sweep
from experiments.worker_pool import ordered_map

class _TableQuotes(size_width_f_quotes.FQuotes):
    """A worker's quote adapter: the tables the parent shipped for the current chunk, and no reader."""
    def __init__(self, plan, model): self._plan, self._model, self.entry, self.exit = plan, model, None, None

    def table(self, chunk, *, exit=False):
        if (table := self.exit if exit else self.entry) is None: raise ValueError("the worker holds no such quote table")
        return table

_STATE = {}
MAX_PAYLOAD_BYTES = 4 << 30  # per scratch payload (a quarter chunk with its F entry table); read at call time

def _log(msg): print(f"[width_workers] {msg}", file=sys.stderr)

@contextlib.contextmanager
def _scratch():
    try: yield
    except (OSError, EOFError, pickle.UnpicklingError) as exc: raise fail("RESOURCE_UNAVAILABLE", "scratch worker payload failed", details={"reason": "scratch_unavailable"}) from exc

def _dump(path, obj):
    with _scratch(), open(path, "wb") as handle: pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with _scratch(): return os.path.getsize(path)

def _read(path):
    with _scratch(), open(path, "rb") as handle:
        if os.fstat(handle.fileno()).st_size > MAX_PAYLOAD_BYTES: raise fail("RESOURCE_UNAVAILABLE", "scratch worker payload exceeds the size cap", details={"reason": "payload_too_large"})
        return pickle.load(handle)

def _pricing(recipe):
    if recipe is None or recipe == "sv": return (size_width_pricing.PRICING if recipe is None else sv), None
    cls, plan, quote_model, model = recipe; quotes = _TableQuotes(plan, quote_model); fills = cls(quotes) if model is None else cls(quotes, model)
    return size_width_pricing.load(fills=fills), fills

def _recipe(pricing):
    return (type(pricing.fills), pricing.fills.quotes._plan, pricing.fills.quotes._model, getattr(pricing.fills, "model", None)) if size_width_f_rows.is_f(pricing) else ("sv" if pricing is sv else None)

def _init(pool_for, ks, names, recipe, scorers=None):
    """Worker initializer: the pricing (current, or F on an entry-only quote adapter) and the scoring sweeps (``scorers(pricing)`` when given), once per process."""
    pricing, fills = _pricing(recipe)
    _STATE.update(pricing=pricing, sweeps=scorers(pricing) if scorers is not None else [Sweep(ks, names, pricing=pricing)], own=scorers is not None, pool_for=pool_for, fills=fills, chunk=(None, None, None))

def _task(month_path):
    """``("ok", sims, [(frames, trials) per sweep], memo)`` for one month payload, or ``("error", exception class name)``."""
    try:
        pricing, sweeps, fills, own = _STATE["pricing"], _STATE["sweeps"], _STATE["fills"], _STATE["own"]
        chunk_path, events = _read(month_path)
        if _STATE["chunk"][0] != chunk_path: _STATE["chunk"] = (chunk_path, *_read(chunk_path))  # re-read only when the path changes
        _, chunk, entry, _ = _STATE["chunk"]
        if fills is not None: fills.quotes.entry, fills._chunk, fills._memo = entry, chunk, {}
        pool = _STATE["pool_for"](pd.to_datetime(events["event_date"]).dt.to_period("M").iloc[0].start_time)
        sims = pricing.simulate(chunk, events, pool, draws=pnl_sim.DRAWS)
        kept = events[np.array([sims.get(str(e)) is not None for e in events["event_id"]], dtype=bool)]  # as Sweep.add_month filters
        each = []
        for sweep in sweeps:
            if own: sweep.trials = []
            frames = {name: sweep._frames(chunk, kept, sims, name) for name in sweep.names}
            each.append((frames, sweep.trials if own else []))
        return ("ok", sims, each, dict(fills._memo) if fills is not None else None)
    except Exception as exc:  # the refusal classes do not all pickle: the parent recomputes the month and raises its own
        return ("error", type(exc).__name__)

def _write(months, scratch, fills, name):
    meta, last, chunk_path, total, started = [], None, None, 0, time.monotonic()
    for index, (chunk, events, output) in enumerate(months):
        if chunk is not last:
            last, chunk_path = chunk, os.path.join(scratch, f"chunk_{index}.pkl")
            tables = (None, None) if fills is None else (fills.quotes.table(chunk), fills.quotes.table(chunk, exit=True) if fills.quotes.has_exit() else None)
            total += _dump(chunk_path, (chunk, *tables))
        month_path = os.path.join(scratch, f"month_{index}.pkl"); total += _dump(month_path, (chunk_path, events)); meta.append((output, month_path, chunk_path))
    _log(f"{name} payloads end months={len(meta)} MiB={total / 2**20:.1f} elapsed={time.monotonic() - started:.1f}s rss={_rss_mib():.0f}MiB")
    return meta

def scored(months, sweep, pool_for, parallel, name, scorers=None):
    """(chunk, events, output, ready) per month, in order. ``parallel`` None or one worker passes every month through with ``ready`` {}.
    Otherwise a pool of ``parallel`` workers scores the months; ``ready`` is {"sims", "frames"}, or with ``scorers`` (picklable ``scorers(pricing) -> [sweep]``)
    {"sims", "each"} with one (frames, trials) per sweep. A month that failed in a worker is passed through."""
    if parallel is None or (type(parallel["workers"]) is int and parallel["workers"] == 1):
        for chunk, events, output in months: yield chunk, events, output, {}
        return
    admit_pricing(sweep.pricing)
    fills = sweep.pricing.fills if size_width_f_rows.is_f(sweep.pricing) else None
    with _scratch(): tmp = tempfile.TemporaryDirectory(prefix="exp189-workers-")
    with tmp as scratch:
        meta = _write(months, scratch, fills, name)
        results = ordered_map(_task, [m[1] for m in meta], name=name, initializer=_init, initargs=(pool_for, sweep.ks, sweep.names, _recipe(sweep.pricing), scorers), **parallel)
        loaded_path, chunk = None, None
        try:
            for index, ((output, month_path, chunk_path), result) in enumerate(zip(meta, results, strict=True)):
                if chunk_path != loaded_path: chunk, loaded_path = _read(chunk_path)[0], chunk_path  # one chunk object per quarter, as size_width_spool.Months
                events = _read(month_path)[1]
                with _scratch(): os.remove(month_path)
                if result[0] == "error":
                    _log(f"{name} month {index} failed in a worker ({result[1]}); recomputing in the parent")
                    yield chunk, events, output, {}
                    continue
                if fills is not None:
                    if fills._chunk is not chunk: fills._chunk, fills._memo = chunk, {}
                    fills._memo.update(result[3])
                yield chunk, events, output, ({"sims": result[1], "each": result[2]} if scorers is not None else {"sims": result[1], "frames": result[2][0][0]})
        finally:
            results.close()  # no worker outlives the generator

def admit(parallel):
    """True when ``parallel`` asks for a pool; bad settings, or workers x worker memory over the cap, refuse here, before any pool or scratch."""
    if parallel is None: return False
    ordered_map(abs, (), name="workers admission", **parallel)
    return parallel["workers"] > 1

def admit_pricing(pricing):
    """Refuses a pricing the workers cannot rebuild (F, ``sv`` or the current PRICING); called before any scratch."""
    if not (size_width_f_rows.is_f(pricing) or pricing is sv or pricing is size_width_pricing.PRICING):
        raise fail("INVALID_EXPERIMENT_SPEC", "workers cannot rebuild this pricing", details={"reason": "workers_pricing"})

def swept(months, run, items, pricing, parallel, name):
    """``run(months, item, pricing)`` per item, in item order; with workers > 1 each item is one pool task over scratch copies of ``months``, which must be re-iterable (a worker failure is recomputed here)."""
    if not admit(parallel): yield from (run(months, item, pricing) for item in items); return
    admit_pricing(pricing)
    items = list(items)
    with _scratch(): tmp = tempfile.TemporaryDirectory(prefix="exp189-workers-")
    with tmp as scratch:
        meta = _write(months, scratch, pricing.fills if size_width_f_rows.is_f(pricing) else None, name)
        results = ordered_map(_sweep_task, items, name=name, initializer=_sweep_init, initargs=(run, meta, _recipe(pricing)), **parallel)
        try:
            for item, result in zip(items, results, strict=True):
                if result[0] == "error": _log(f"{name} item {item} failed in a worker ({result[1]}); recomputing in the parent"); yield run(months, item, pricing)
                else: yield result[1]
        finally: results.close()  # no worker outlives the generator

def _sweep_init(run, meta, recipe): pricing, fills = _pricing(recipe); _STATE.update(run=run, meta=meta, pricing=pricing, fills=fills)

def _replay():
    path, chunk, fills = None, None, _STATE["fills"]
    for output, month_path, chunk_path in _STATE["meta"]:
        if chunk_path != path:
            path, (chunk, entry, exit_) = chunk_path, _read(chunk_path)
            if fills is not None: fills.quotes.entry, fills.quotes.exit = entry, exit_
        yield chunk, _read(month_path)[1], output

def _sweep_task(item):
    try: return ("ok", _STATE["run"](_replay(), item, _STATE["pricing"]))
    except Exception as exc: return ("error", type(exc).__name__)  # as _task: the parent recomputes the item and raises its own
