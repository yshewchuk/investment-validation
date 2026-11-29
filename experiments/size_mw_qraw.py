"""EXP-191 S2b: the Q_raw arm (design 2.2), EXP-190's q50 median read from the three pinned registered-full-run fit receipts. Nothing is refitted or drawn, and calibrated Q is never read. Manual-only: consumed by size_mw_prepare (pins, load_fits, forecasts, model_id, binding, table via the population), size_mw_arms (stage binding and table for Q_raw) and run.py (split_sources_config).

WHY split_sources_config: the real --sources and --f-quotes factories read --sources-config through size_pnl_sources._config, which refuses unknown keys, and size_pnl_* may not change. The exp190_fits_dir key is therefore stripped for those factories (they see a config they accept) and its value is given to prepare as fits_dir."""
import json
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from engine.v2.foundation import content_hash
from engine.v2.models.frozen_state_io import read_bounded_state
from engine.v2.ops.errors import fail
from experiments import size_pnl_driver as base, size_quantile_walk as walk

ARM, FILES = "Q_raw", ("fit_2023.json", "fit_2024.json", "fit_2025.json")  # FILES in year order
_CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"


def _refuse(reason, message): return fail(_CONFLICT, f"{ARM} {message}", details={"reason": reason})


def pins(receipt):
    """receipt["q_raw"]["fit_content_hashes"], a dict whose keys are exactly FILES; else q_raw_pins_invalid."""
    block = receipt.get("q_raw")
    hashes = block.get("fit_content_hashes") if isinstance(block, dict) else None
    if not (isinstance(hashes, dict) and set(hashes) == set(FILES)): raise fail("INVALID_EXPERIMENT_SPEC", f"{ARM} pins must map exactly {', '.join(FILES)} to content hashes", details={"reason": "q_raw_pins_invalid"})
    return dict(hashes)


def model_id(pins): return content_hash({"arm": ARM, "rule": "EXP-191 design 2.2", "fit_content_hashes": pins})


def binding(hashes): return {"model": ARM, "fit_content_hashes": dict(hashes)}


def _forecasts(name, doc):
    """The (event_id, forecast) rows of a checked receipt: each row's outputs sorted and floored at 0, read at the position of 0.5 in levels, from the raw key of its configuration; NaN where any output is non-finite."""
    try:
        matrix = np.asarray(doc["raw"]["{}x{}".format(*doc["configuration"])], float)
        event_ids, levels = doc["event_ids"], list(doc["levels"])
        if matrix.shape != (len(event_ids), len(levels)): raise ValueError("shape")
        forecast = np.maximum(np.sort(matrix, axis=1), 0.0)[:, levels.index(0.5)]
        forecast[~np.isfinite(matrix).all(axis=1)] = np.nan
    except (KeyError, TypeError, ValueError, IndexError): raise _refuse("fit_receipt_unreadable", f"{name} has no readable forecast") from None
    return [(str(e), float(f)) for e, f in zip(event_ids, forecast)]


def load_fits(fits_dir, pins):
    """(hashes, values): each file's recomputed content hash, and the (event_id, forecast) rows of all files in year order. Each file is fully checked before the next is opened."""
    if fits_dir is None: raise _refuse("model_inputs_missing", f"has no fits directory (exp190_fits_dir); the first file is {FILES[0]}")
    hashes, values = {}, []
    for name in FILES:
        started = time.monotonic()
        try: data = read_bounded_state(Path(fits_dir) / name, walk.MAX_RECEIPT_BYTES, no_follow=True)
        except FileNotFoundError: raise _refuse("model_inputs_missing", f"fit file {name} is absent") from None
        except (OSError, ValueError): raise _refuse("fit_receipt_unreadable", f"fit file {name} is a symlink, not a regular file, oversize or unreadable") from None
        try: doc = json.loads(data)
        except (ValueError, RecursionError): raise _refuse("fit_receipt_unreadable", f"fit file {name} is not JSON") from None
        if not isinstance(doc, dict) or doc.get("schema_version") != walk.SCHEMA: raise _refuse("fit_receipt_unreadable", f"fit file {name} is not a {walk.SCHEMA} receipt")
        status = doc.get("status")
        if status != "ok": raise _refuse("fit_receipt_unreadable", f"fit file {name} has status={str(status)[:40]!r}, not 'ok'")
        stored = doc.pop("content_hash", None)
        try: recomputed = content_hash(doc)
        except Exception: raise _refuse("fit_receipt_unreadable", f"fit file {name} has no computable content hash") from None
        if recomputed != stored: raise _refuse("fit_receipt_unreadable", f"fit file {name} does not verify its content hash")
        if recomputed != pins[name]: raise _refuse("fit_receipt_changed", f"fit file {name} is self-consistent but not the pinned fit")
        hashes[name] = recomputed
        rows = _forecasts(name, doc)
        values.extend(rows)
        print(f"[size_mw] {ARM} loaded {name} rows={len(rows)} elapsed={time.monotonic() - started:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return hashes, values


def forecasts(values, event_ids, years):
    """Each event's forecast, aligned with event_ids (years parallel): exactly one finite value across the files, else model_inputs_missing with the bad counts by year. Extra ids in the files are ignored; E is never narrowed."""
    found = {}
    for event, value in values:
        if np.isfinite(value): found.setdefault(event, []).append(value)
    bad = [int(y) for e, y in zip(event_ids, years) if len(found.get(str(e), [])) != 1]
    if bad: raise _refuse("model_inputs_missing", f"lacks exactly one finite forecast for {len(bad)} common-set events by year: {({y: bad.count(y) for y in sorted(set(bad))})}")
    return np.array([found[str(e)][0] for e in event_ids], dtype=float)


def table(m0_table, stored):
    """M0's table with pred_move set to the population's own f_Q_raw, by event_id (the forecasts bound by the population receipt)."""
    return m0_table.assign(pred_move=stored.set_index("event_id")["f_Q_raw"].reindex(m0_table.index.astype(str)).to_numpy(dtype=float))


@contextmanager
def split_sources_config(args):
    """Yield the exp190_fits_dir value of args.sources_config (a non-blank str, else None). When the key is present, the --sources and --f-quotes factories run with args.sources_config pointing at a copy without it (in a temporary directory, removed on exit); the original value is restored. Without the key, or when the config is unreadable, unparsable or not a dict, args stay untouched and the factories refuse as before."""
    path = getattr(args, "sources_config", None)
    try: doc = json.loads(read_bounded_state(Path(path), 1 << 20, no_follow=True)) if path is not None else None
    except (OSError, ValueError, RecursionError): doc = None
    if not (isinstance(doc, dict) and "exp190_fits_dir" in doc):
        yield None
        return
    fits_dir, original = doc.pop("exp190_fits_dir"), args.sources_config
    with tempfile.TemporaryDirectory() as tmp:
        stripped = Path(tmp) / "sources_config.json"
        stripped.write_text(json.dumps(doc), encoding="utf-8")
        args.sources_config = str(stripped)
        try: yield fits_dir if isinstance(fits_dir, str) and fits_dir.strip() else None
        finally: args.sources_config = original
