"""EXP-189 inner stage resume (#3473, slice 1): the inner pricing pass commits each month under ``<out>/resume/inner_pricing/``, so a rerun in the same out-dir skips the committed months.
Per month: a pickled state (the sweep's new scored, taken and declined frames, deviation rows, declined counts, priced, unavailable and arm E choices) and a receipt, written last, binding its sha256, inputs, scope, code and month.
F runs (a store from size_width_f_store) are checkpointed too: the state adds the month's report-input part metadata, exit-flag counts, part number and exit coverage. A restored month whose published part is missing or altered refuses resume_state_invalid before any month is computed. Slices 3 and 4 of #3572 (fake draws and anchor, width_flex) still recompute.
Failures: a changed binding or month refuses resume_binding_changed; a gap, truncated, altered or symlinked state refuses resume_state_invalid before any unpickling; an unwritable state refuses resume_state_unwritable."""
import hashlib
import itertools
import os
import pickle
import stat
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import fail
from experiments import size_pnl_decisions as decisions, size_pnl_receipts as receipts, size_width_choices as choices, size_width_history
from experiments.size_pnl_ladder import _rss_mib
from experiments.size_pnl_shortvol import Refusal

_CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
MAX_STATE_BYTES, MAX_SOURCE_BYTES = 1 << 30, 4 << 20
PROGRESS_SECONDS = 30
LOGS = ("scored", "taken", "declined_frames")
ROOT = Path(__file__).resolve().parents[1]
def _log(message): print(f"[width_resume] {message}", file=sys.stderr)
def _refuse(reason, message): return Refusal(_CONFLICT, message, {"reason": reason})
def _read_regular(path, cap):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        if not stat.S_ISREG((st := os.fstat(handle.fileno())).st_mode) or st.st_size > cap or len(data := handle.read(cap + 1)) > cap: raise ValueError(str(path))
        return data


def code_hash():
    """Content hash of the experiments and engine sources under the repo root, with the numpy and pandas versions."""
    files = sorted([*(ROOT / "experiments").glob("*.py"), *(ROOT / "engine").glob("**/*.py")])
    hashes = {}
    try:
        for p in files: hashes[p.relative_to(ROOT).as_posix()] = hashlib.sha256(_read_regular(p, MAX_SOURCE_BYTES)).hexdigest()
    except (OSError, ValueError) as exc: raise _refuse("resume_source_invalid", f"resume source {p} cannot be read within bounds") from exc
    return content_hash({"files": hashes, "numpy": np.__version__, "pandas": pd.__version__})


def _period(events): return events["event_date"].dt.to_period("M").iloc[0]
def _month_key(events, output): return {"period": str(_period(events)), "output": bool(output), "events": content_hash([str(e) for e in events["event_id"]])}


def _state_bytes(path, receipt):
    """The state file's bytes, read through one no-follow, non-blocking descriptor; its size and sha256 must match the receipt before any unpickling."""
    try:
        data = _read_regular(path, min(receipt["bytes"], MAX_STATE_BYTES))
        if len(data) != receipt["bytes"]: raise ValueError(str(path))
    except (OSError, ValueError) as exc:
        raise _refuse("resume_state_invalid", f"resume state {path} is missing, not a regular file, or not the size its receipt binds") from exc
    if hashlib.sha256(data).hexdigest() != receipt["sha256"]: raise _refuse("resume_state_invalid", f"resume state {path} does not match its receipt")
    return data


class Checkpoint:
    """The inner pricing pass's committed months: ``restore`` before the pass, ``save`` after each month (see the module docstring)."""
    def __init__(self, out, sweep, inputs, scope):
        self._out, self._sweep, self._dir = Path(out), sweep, Path(out) / "resume" / "inner_pricing"
        self._binding, self._next = {"inputs": content_hash(inputs), "scope": scope, "code": code_hash()}, 0
        self._marks = self._snapshot()

    def _snapshot(self):  # the log lengths after the last save or restore: a month's new frames are those past the marks
        s = self._sweep
        return {**{name: {k: len(log) for k, log in getattr(s, name).items()} for name in LOGS}, "deviation": s.deviation.spooled(),
                "store": None if s.store is None else s.store.mark()}

    def _state(self):
        s, marks = self._sweep, self._marks
        logs = {name: {k: [log[i] for i in range(marks[name].get(k, 0), len(log))] for k, log in getattr(s, name).items()} for name in LOGS}
        return {**logs, "deviation": s.deviation.rows_from(marks["deviation"]), "declined": s.declined, "priced": s.priced,
                "unavailable": s.unavailable, "choices": s.fresh_choices, "f": None if s.store is None else s.store.since(marks["store"])}

    def _apply(self, state):
        s = self._sweep
        if s.store is not None and (bad := s.store.altered(state["f"])):  # before any mutation: a missing or altered part refuses here
            raise _refuse("resume_state_invalid", f"resume report-input part {', '.join(bad)} is missing or altered")
        for name in LOGS:
            for key, frames in state[name].items():
                log = getattr(s, name).setdefault(key, size_width_history.FrameLog(s.spool))
                for frame in frames: log.append(frame)
        s.deviation.extend(state["deviation"])
        s.declined, s.priced, s.unavailable = state["declined"], state["priced"], state["unavailable"]
        if s.store is not None: s.store.replay(state["f"])
        self._marks = self._snapshot()

    def save(self, events, output):
        """Commit the month just added to the sweep (and its e_choices file): state file (fsync, replace), directory fsync, then the receipt."""
        name = f"month_{self._next:04d}"
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            for path in (self._out, self._out / "resume", self._dir): receipts._fsync_dir(path)
            data = pickle.dumps(self._state(), protocol=pickle.HIGHEST_PROTOCOL)
            tmp = decisions._unique_tmp(self._dir)
            try:
                with open(tmp, "wb") as handle: handle.write(data); handle.flush(); os.fsync(handle.fileno())
                os.replace(tmp, self._dir / f"{name}.pkl")
            finally: tmp.unlink(missing_ok=True)
            receipts._fsync_dir(self._dir)
            receipts.write_receipt(self._dir / f"{name}.json", {**self._binding, "month": _month_key(events, output),
                                                                 "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
        except OSError as exc:
            raise fail("RESOURCE_UNAVAILABLE", "the resume state cannot be written", details={"reason": "resume_state_unwritable"}) from exc
        self._next, self._marks = self._next + 1, self._snapshot()

    def restore(self, months):
        """(k, persisted): replays the k committed months (state and e_choices files) into the sweep. Refuses before any month is computed."""
        committed = sorted(p.name for p in self._dir.glob("month_*.json")) if self._dir.is_dir() else []
        k, total = len(committed), len(months)
        if committed != [f"month_{i:04d}.json" for i in range(k)] or k > total:
            raise _refuse("resume_state_invalid", "the committed inner-pricing months are not the first months of this run")
        if k == 0: _log("no committed months"); return 0, []
        _log(f"start committed months={k}/{total}")
        started = last = time.monotonic()
        persisted = []
        for i, (_chunk, events, output) in enumerate(itertools.islice(months, k)):
            name = f"month_{i:04d}"
            receipt = receipts.load_receipt(self._dir / f"{name}.json")
            if any(receipt.get(f) != v for f, v in {**self._binding, "month": _month_key(events, output)}.items()):
                raise _refuse("resume_binding_changed", f"resume month {i} is bound to other inputs, scope, code or month")
            state = pickle.loads(_state_bytes(self._dir / f"{name}.pkl", receipt))
            self._apply(state)
            if output: persisted.append(choices.write_month(self._out, _period(events), state["choices"]))
            now = time.monotonic()
            if now - last >= PROGRESS_SECONDS and i + 1 < k: last = now; _log(f"restoring {i + 1}/{k} eta={(k - i - 1) * (now - started) / (i + 1):.0f}s rss={_rss_mib():.0f}MB")
        self._next = k
        _log(f"restored {k}/{total} months elapsed={time.monotonic() - started:.1f}s rss={_rss_mib():.0f}MB")
        return k, persisted
