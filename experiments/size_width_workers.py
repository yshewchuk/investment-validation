"""EXP-189 #3468: per-month simulate and candidate scoring in a worker pool, consumed in month order by the parent.
``scored`` yields ``(chunk, events, output, ready)``; ``ready`` is ``{"sims", "frames"}`` from a worker, or ``{}`` where the parent scores the month. Scratch is removed when it ends."""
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
from experiments import size_width_f_quotes, size_width_f_rows, size_width_pricing
from experiments.size_pnl_ladder import _rss_mib
from experiments.size_width_sweep import Sweep
from experiments.worker_pool import ordered_map

class _EntryQuotes(size_width_f_quotes.FQuotes):
    """A worker's quote adapter: the parent's entry table of the current chunk, and no reader."""
    def __init__(self, plan, model): self._plan, self._model, self.entry = plan, model, None

    def table(self, chunk, *, exit=False):
        if exit: raise ValueError("a worker prices entries only")
        return self.entry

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

def _init(pool_for, ks, names, recipe):
    """Worker initializer: the pricing (current, or F on an entry-only quote adapter) and the scoring sweep, once per process."""
    fills = None
    if recipe is None: pricing = size_width_pricing.PRICING
    else:
        cls, plan, quote_model, model = recipe
        quotes = _EntryQuotes(plan, quote_model)
        fills = cls(quotes) if model is None else cls(quotes, model)
        pricing = size_width_pricing.load(fills=fills)
    _STATE.update(pricing=pricing, sweep=Sweep(ks, names, pricing=pricing), pool_for=pool_for, fills=fills, chunk=(None, None, None))

def _task(month_path):
    """``("ok", sims, frames, memo)`` for one month payload, or ``("error", exception class name)``."""
    try:
        pricing, sweep, fills = _STATE["pricing"], _STATE["sweep"], _STATE["fills"]
        chunk_path, events = _read(month_path)
        if _STATE["chunk"][0] != chunk_path: _STATE["chunk"] = (chunk_path, *_read(chunk_path))  # re-read only when the path changes
        _, chunk, entry = _STATE["chunk"]
        if fills is not None: fills.quotes.entry, fills._chunk, fills._memo = entry, chunk, {}
        pool = _STATE["pool_for"](pd.to_datetime(events["event_date"]).dt.to_period("M").iloc[0].start_time)
        sims = pricing.simulate(chunk, events, pool, draws=pnl_sim.DRAWS)
        kept = events[np.array([sims.get(str(e)) is not None for e in events["event_id"]], dtype=bool)]  # as Sweep.add_month filters
        frames = {name: sweep._frames(chunk, kept, sims, name) for name in sweep.names}
        return ("ok", sims, frames, dict(fills._memo) if fills is not None else None)
    except Exception as exc:  # the refusal classes do not all pickle: the parent recomputes the month and raises its own
        return ("error", type(exc).__name__)

def scored(months, sweep, pool_for, parallel, name):
    """(chunk, events, output, ready) per month, in order. ``parallel`` None or one worker passes every month through with ``ready`` {}.
    Otherwise a pool of ``parallel`` workers scores the months; a month that failed in a worker is passed through."""
    if parallel is None or (type(parallel["workers"]) is int and parallel["workers"] == 1):
        for chunk, events, output in months: yield chunk, events, output, {}
        return
    fills = sweep.pricing.fills if size_width_f_rows.is_f(sweep.pricing) else None
    recipe = None if fills is None else (type(fills), fills.quotes._plan, fills.quotes._model, getattr(fills, "model", None))
    with _scratch(): tmp = tempfile.TemporaryDirectory(prefix="exp189-workers-")
    with tmp as scratch:
        meta, last, chunk_path, total, started = [], None, None, 0, time.monotonic()
        for index, (chunk, events, output) in enumerate(months):
            if chunk is not last:
                last, chunk_path = chunk, os.path.join(scratch, f"chunk_{index}.pkl")
                total += _dump(chunk_path, (chunk, None if fills is None else fills.quotes.table(chunk)))
            month_path = os.path.join(scratch, f"month_{index}.pkl")
            total += _dump(month_path, (chunk_path, events))
            meta.append((output, month_path, chunk_path))
        last = None  # the parent keeps paths and flags only
        _log(f"{name} payloads end months={len(meta)} MiB={total / 2**20:.1f} elapsed={time.monotonic() - started:.1f}s rss={_rss_mib():.0f}MiB")
        results = ordered_map(_task, [m[1] for m in meta], name=name, initializer=_init, initargs=(pool_for, sweep.ks, sweep.names, recipe), **parallel)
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
                yield chunk, events, output, {"sims": result[1], "frames": result[2]}
        finally:
            results.close()  # no worker outlives the generator
