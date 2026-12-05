"""Build tier4_forecasts from a v2 snapshot: legacy fits and folds, stand-in ``prepare``."""

import dataclasses
import hashlib
from pathlib import Path
from resource import RUSAGE_SELF, getrusage

import pandas as pd

from engine import calendar, paths
from engine.data.features import tier4
from engine.features import DAILY_STATE_FIELDS, add_absolute_features, add_quote_indicators
from engine.models import registry
from engine.models.training import implied_t1, iv_crush, runup_move
from engine.v2.data import errors
from engine.v2.research._scan import _scan_interval, read_table
from engine.v2.research.progress import decision, stage
from experiments.tier4_oos_refit import WINDOW

TABLES = ("feature_panel", "earnings_events", "daily_market")
MAX_OBJECT_BYTES = 512 << 20
#: table -> (row cap, columns it must carry).
SPEC = {
    "feature_panel": (2_000_000, ["ticker", "date", *iv_crush.PANEL_VOL_COLUMNS]),
    "earnings_events": (2_000_000, ["event_id", "ticker", "event_date", "session"]),
    "daily_market": (40_000_000, ["ticker", "date", "src_iv", *DAILY_STATE_FIELDS]),
}


def _refuse(reason, message):
    return errors.fail("CONTRACT_MISMATCH", message, details={"reason": reason})


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _as_date(frame):
    return frame if frame.empty else frame.rename(columns={"event_date": "date"})


def _keyed(frame, date_col, by):
    """Stable sort by ``by``; events use (year, event_id), the order the legacy reader returns."""
    dates = pd.to_datetime(frame[date_col])
    keyed = frame.assign(ticker=frame["ticker"].astype(str), _y=dates.dt.year, **{date_col: dates})
    return keyed.sort_values(by, kind="stable").drop(columns="_y").reset_index(drop=True)


def _panel(frame):
    dated = frame.assign(date=pd.to_datetime(frame["date"]))
    featured = add_quote_indicators(add_absolute_features(dated))
    return featured.sort_values(["ticker", "date"]).reset_index(drop=True)


def _crush(panel, events, daily):
    crush = iv_crush.crush_frame(events, daily)[["ticker", "event_date", iv_crush.TARGET]]
    merged = panel.merge(crush, left_on=["ticker", "date"], right_on=["ticker", "event_date"])
    return merged.drop(columns="event_date")


def stand_in_models(events, daily):
    """The four producers: each champion's own model, with a stand-in ``prepare``."""
    in_window = events["event_date"].dt.year.isin(list(tier4.IM_T1_YEARS))
    window = events[in_window & events["session"].notna()].reset_index(drop=True)
    years = list(range(min(tier4.IM_T1_YEARS) - 1, max(tier4.IM_T1_YEARS) + 1))
    day = daily[daily["date"].dt.year.isin(years)]

    def implied_prepare(panel):
        frame = implied_t1.build_dataset(
            window, panel=panel, daily=day, decision_days=(tier4.IM_T1_HORIZON,)
        )
        return _as_date(frame)

    def runup_prepare(panel):
        frame = runup_move.build_dataset(window, panel=panel, daily=day, horizon=runup_move.HORIZON)
        return _as_date(frame)

    implied = dataclasses.replace(tier4.im_t1_feature_model(), prepare=implied_prepare)
    runup = dataclasses.replace(tier4.runup_move_feature_model(), prepare=runup_prepare)
    crush = dataclasses.replace(
        tier4.iv_crush_feature_model(), prepare=lambda panel: _crush(panel, events, daily)
    )
    return {m.produces: m for m in (tier4.size_feature_model(), implied, runup, crush)}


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
    if name != "feature_panel":
        return read_table(repository, snapshot, name, cols, max_object_bytes=MAX_OBJECT_BYTES)
    contract = repository.table_contract(snapshot, name)
    parts = _scan_interval(
        repository, snapshot, name, contract, cols, (), WINDOW, max_object_bytes=MAX_OBJECT_BYTES
    )
    return pd.concat(parts or [pd.DataFrame(columns=cols)], ignore_index=True)


def build(repository, snapshot, *, log):
    """``(tier4 frame, binding)`` for ``snapshot``, reading only the three inputs."""
    checked = {name: _check(repository, snapshot, name) for name in TABLES}
    if not Path(paths.GSPC_DAILY).exists():
        raise _refuse("calendar_missing", f"{paths.GSPC_DAILY} is missing")
    calendar.trading_calendar.cache_clear()
    calendar_sha = _file_sha256(paths.GSPC_DAILY)
    frames = {}
    with stage("read"):
        for name, (rows, cols, _) in checked.items():
            frames[name] = _read(repository, snapshot, name, cols)
            if len(frames[name]) != rows:
                raise _refuse("incomplete_read", f"{name}: read {len(frames[name])} of {rows}")
    decision("tier4", f"peak RSS {getrusage(RUSAGE_SELF).ru_maxrss} kB after read")
    if frames["feature_panel"].duplicated(["ticker", "date"]).any():
        raise _refuse("duplicate_keys", "feature_panel key repeats")
    panel = _panel(frames["feature_panel"])
    events = _keyed(frames["earnings_events"], "event_date", ["_y", "event_id"])
    daily = _keyed(frames["daily_market"], "date", ["ticker", "date"])
    models = stand_in_models(events, daily)
    panel_sha = checked["feature_panel"][2][0].object_ref.content_hash.removeprefix("sha256:")
    with stage("build"):
        frame = tier4.normalize(
            tier4.build_forecasts(panel, models=models, tier3_snapshot=panel_sha, log=log)
        )
    if _file_sha256(paths.GSPC_DAILY) != calendar_sha:
        raise _refuse("calendar_changed", "the calendar changed during the build")
    decision("tier4", f"peak RSS {getrusage(RUSAGE_SELF).ru_maxrss} kB after build")
    binding = {
        "snapshot_id": snapshot.snapshot_id,
        "table_manifest_hashes": {n: snapshot.table_versions[n].manifest_hash for n in TABLES},
        "panel_object_sha256": panel_sha,
        "registry_sha256": _file_sha256(registry.REGISTRY_PATH),
        "calendar_sha256": calendar_sha,
        "models": {p: m.model_id for p, m in models.items()},
    }
    return frame, binding
