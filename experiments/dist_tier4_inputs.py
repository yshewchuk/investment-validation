"""Build tier4_forecasts from a v2 snapshot: legacy fits and folds, stand-in ``prepare``."""

import contextlib
import dataclasses
import hashlib
import os
import stat
import tempfile
from pathlib import Path
from resource import RUSAGE_SELF, getrusage

import pandas as pd

from engine import calendar, features, paths
from engine.data.features import tier4
from engine.models import registry
from engine.models.training import implied_t1, iv_crush, runup_move, size_model
from engine.v2.data import errors
from engine.v2.research._scan import _scan_interval, read_table
from engine.v2.research.progress import decision, stage
from experiments.tier4_oos_check import ALL_TIME
from experiments.tier4_oos_refit import MAX_OBJECT_BYTES, WINDOW

TABLES = ("feature_panel", "earnings_events", "daily_market")
STORED = "tier4_forecasts"
MAX_FILE_BYTES = 16 << 20
#: Preflight must require every panel column the producers read; derived names read their source.
_SOURCE = {**features.ABSOLUTE_FEATURES, **features.QUOTE_INDICATORS}
_READS = (*size_model.FEATURES, *iv_crush.FEATURES, *features.EVENT_HISTORY_FEATURES)
_PANEL_READS = sorted({size_model.TARGET, *(_SOURCE.get(name, name) for name in _READS)})
#: table -> (row cap, columns it must carry).
SPEC = {
    "feature_panel": (2_000_000, ["ticker", "date", *_PANEL_READS]),
    "earnings_events": (2_000_000, ["event_id", "ticker", "event_date", "session"]),
    "daily_market": (40_000_000, ["ticker", "date", "src_iv", *features.DAILY_STATE_FIELDS]),
    STORED: (2_000_000, list(tier4.COLUMNS)),
}
_WINDOWS = {"feature_panel": WINDOW, STORED: ALL_TIME}
#: What ``registry_from_text`` raises for text that is not a registry document.
_REGISTRY_ERRORS = (
    UnicodeDecodeError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    registry.RegistryError,
)


def _refuse(reason, message):
    return errors.fail("CONTRACT_MISMATCH", message, details={"reason": reason})


def _read_outside(path, name):
    """The bytes of a regular file outside the snapshot, read once and capped."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise OSError("not a regular file")
            data = f.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise OSError(f"over {MAX_FILE_BYTES} bytes")
    except OSError as exc:
        raise _refuse(f"{name}_unreadable", f"{path}: {exc}") from None
    return data


@contextlib.contextmanager
def _pinned_calendar(data):
    """Point ``paths.GSPC_DAILY`` at a private copy of ``data`` for the legacy loader."""
    source = paths.GSPC_DAILY
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "gspc_daily.csv"
        copy.write_bytes(data)
        try:
            paths.GSPC_DAILY = copy
            calendar.trading_calendar.cache_clear()
            yield
        finally:
            paths.GSPC_DAILY = source
            calendar.trading_calendar.cache_clear()


def _keyed(frame, date_col, by):
    """Stable sort by ``by``; events use (year, event_id), the order the legacy reader returns."""
    dates = pd.to_datetime(frame[date_col])
    keyed = frame.assign(ticker=frame["ticker"].astype(str), _y=dates.dt.year, **{date_col: dates})
    return keyed.sort_values(by, kind="stable").drop(columns="_y").reset_index(drop=True)


def _crush(panel, events, daily):
    crush = iv_crush.crush_frame(events, daily)[["ticker", "event_date", iv_crush.TARGET]]
    merged = panel.merge(crush, left_on=["ticker", "date"], right_on=["ticker", "event_date"])
    return merged.drop(columns="event_date")


def stand_in_models(events, daily, champions):
    """The four producers: each champion's own model, with a stand-in ``prepare``."""
    in_window = events["event_date"].dt.year.isin(list(tier4.IM_T1_YEARS))
    window = events[in_window & events["session"].notna()].reset_index(drop=True)
    years = list(range(min(tier4.IM_T1_YEARS) - 1, max(tier4.IM_T1_YEARS) + 1))
    day = daily[daily["date"].dt.year.isin(years)]

    def implied_prepare(panel):
        frame = implied_t1.build_dataset(
            window, panel=panel, daily=day, decision_days=(tier4.IM_T1_HORIZON,)
        )
        return frame.rename(columns={"event_date": "date"})

    def runup_prepare(panel):
        frame = runup_move.build_dataset(window, panel=panel, daily=day, horizon=runup_move.HORIZON)
        return frame.rename(columns={"event_date": "date"})

    implied = dataclasses.replace(
        tier4.im_t1_feature_model(registry=champions), prepare=implied_prepare
    )
    runup = dataclasses.replace(
        tier4.runup_move_feature_model(registry=champions), prepare=runup_prepare
    )
    crush = dataclasses.replace(
        tier4.iv_crush_feature_model(registry=champions),
        prepare=lambda panel: _crush(panel, events, daily),
    )
    models = (tier4.size_feature_model(registry=champions), implied, runup, crush)
    return {m.produces: m for m in models}


def _check(repository, snapshot, name):
    if name not in snapshot.table_versions:
        raise _refuse("table_missing", f"{name} is not in the snapshot")
    cap, need = SPEC[name]
    columns = [c.name for c in repository.table_contract(snapshot, name).columns]
    absent = [c for c in need if c not in columns]
    if absent:
        raise _refuse("column_missing", f"{name} lacks {absent}")
    frags = repository.fragment_records(snapshot, name)
    rows = sum(f.row_count for f in frags)
    if rows > cap:
        raise _refuse("table_too_large", f"{name}: {rows} manifest rows exceed {cap}")
    if name == "feature_panel" and len(frags) != 1:
        raise _refuse("panel_fragments", f"feature_panel has {len(frags)} fragments, need one")
    return rows, (columns if name == "feature_panel" else need), frags


def _read(repository, snapshot, name, cols):
    window = _WINDOWS.get(name)
    if window is None:
        return read_table(repository, snapshot, name, cols, max_object_bytes=MAX_OBJECT_BYTES)
    contract = repository.table_contract(snapshot, name)
    parts = _scan_interval(
        repository, snapshot, name, contract, cols, (), window, max_object_bytes=MAX_OBJECT_BYTES
    )
    return pd.concat(parts or [pd.DataFrame(columns=cols)], ignore_index=True)


def read_stored(repository, snapshot):
    """The snapshot's stored ``tier4_forecasts``, normalized, under build()'s refusal rules."""
    rows, cols, _ = _check(repository, snapshot, STORED)
    frame = _read(repository, snapshot, STORED, cols)
    if len(frame) != rows:
        raise _refuse("incomplete_read", f"{STORED}: read {len(frame)} of {rows}")
    frame = tier4.normalize(frame)
    if frame.duplicated(["ticker", "event_date"]).any():
        raise _refuse("duplicate_keys", f"{STORED} key repeats")
    return frame


def build(repository, snapshot, *, log):
    """``(tier4 frame, binding)`` for ``snapshot``: reads the three snapshot tables, the legacy
    trading calendar and the model registry from disk, each file once. Temporarily repoints
    ``paths.GSPC_DAILY`` (not thread-safe)."""
    checked = {name: _check(repository, snapshot, name) for name in TABLES}
    calendar_bytes = _read_outside(paths.GSPC_DAILY, "calendar")
    registry_bytes = _read_outside(registry.REGISTRY_PATH, "registry")
    try:
        champions = registry.registry_from_text(registry_bytes.decode())
    except _REGISTRY_ERRORS as exc:
        raise _refuse("registry_unreadable", f"{registry.REGISTRY_PATH}: {exc}") from None
    frames = {}
    with stage("read"):
        for name, (rows, cols, _) in checked.items():
            frames[name] = _read(repository, snapshot, name, cols)
            if len(frames[name]) != rows:
                raise _refuse("incomplete_read", f"{name}: read {len(frames[name])} of {rows}")
    decision("tier4", f"peak RSS {getrusage(RUSAGE_SELF).ru_maxrss} kB after read")
    if frames["feature_panel"].duplicated(["ticker", "date"]).any():
        raise _refuse("duplicate_keys", "feature_panel key repeats")
    # Mirrors legacy load_panel(): dates, absolute features, quote indicators, key order.
    dated = frames["feature_panel"].assign(date=pd.to_datetime(frames["feature_panel"]["date"]))
    panel = features.add_quote_indicators(features.add_absolute_features(dated))
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    events = _keyed(frames["earnings_events"], "event_date", ["_y", "event_id"])
    daily = _keyed(frames["daily_market"], "date", ["ticker", "date"])
    models = stand_in_models(events, daily, champions)
    panel_sha = checked["feature_panel"][2][0].object_ref.content_hash.removeprefix("sha256:")
    with stage("build"), _pinned_calendar(calendar_bytes):
        frame = tier4.normalize(
            tier4.build_forecasts(panel, models=models, tier3_snapshot=panel_sha, log=log)
        )
    decision("tier4", f"peak RSS {getrusage(RUSAGE_SELF).ru_maxrss} kB after build")
    binding = {
        "snapshot_id": snapshot.snapshot_id,
        "table_manifest_hashes": {n: snapshot.table_versions[n].manifest_hash for n in TABLES},
        "panel_object_sha256": panel_sha,
        "registry_sha256": hashlib.sha256(registry_bytes).hexdigest(),
        "calendar_sha256": hashlib.sha256(calendar_bytes).hexdigest(),
        "models": {p: m.model_id for p, m in models.items()},
    }
    return frame, binding
