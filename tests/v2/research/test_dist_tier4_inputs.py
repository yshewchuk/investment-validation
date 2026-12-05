"""experiments/dist_tier4_inputs.py build() on a real v2 catalog.

The UNCHANGED legacy tier4 builder (legacy store, legacy prepares) is the oracle.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from engine import calendar, paths
from engine.data import store
from engine.data.features import tier4
from engine.data.schemas import SCHEMAS
from engine.features import (
    DAILY_STATE_FIELDS,
    EVENT_HISTORY_FEATURES,
    clear_panel_caches,
    load_panel,
)
from engine.models import registry
from engine.models.training import iv_crush, size_model
from engine.v2.data import errors, objects
from engine.v2.data.query import ARROW_TYPES
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore
from engine.v2.ops.bootstrap import open_catalog
from experiments import dist_tier4_inputs as tool
from tests.data_scan_support import (
    commit_tables,
    contract_for,
    contract_ref_for,
    publish_and_inspect,
)
from tests.ops_support import FakeClock

TABLES = tool.TABLES
TICKERS = ["A", "AA", "T2", "T3", "T4"]
EXTRA_PANEL = {"dist_high", "dist_ema", "or_implied", "or_rvol30", "abs_move", "move"}
EXCLUDED = {"abs_dist_high", "abs_dist_ema", "has_implied_quote"}
PANEL_FEATURES = sorted(
    (set(size_model.FEATURES) | set(iv_crush.FEATURES) | set(EVENT_HISTORY_FEATURES)
     | set(iv_crush.PANEL_VOL_COLUMNS) | EXTRA_PANEL) - EXCLUDED
)


def _data():
    """Five tickers with monthly prints 2016-2018 (2016 falls outside IM_T1_YEARS), some null
    sessions, daily rows from 2015, rows shuffled."""
    rng = np.random.default_rng(3553)
    months = pd.bdate_range("2016-01-01", "2018-12-31", freq="MS") + pd.offsets.BDay(9)
    panel, events = [], []
    for t, ticker in enumerate(TICKERS):
        for k, day in enumerate(months):
            row = {"ticker": ticker, "date": day, "k": k, "n_prior": k,
                   "move": rng.normal(0, 6), "abs_move": abs(rng.normal(0, 6)) + 0.5,
                   "signed_streak": int(rng.integers(-3, 4))}
            row.update({f: rng.normal() for f in PANEL_FEATURES if f not in row})
            row.update(or_implied=abs(rng.normal(8, 2)), or_rvol30=abs(rng.normal(30, 5)))
            panel.append(row)
            session = None if k % 9 == 4 else ("BMO" if (k + t) % 2 else "AMC")
            events.append({"event_id": f"{ticker}_{day:%Y-%m-%d}", "ticker": ticker,
                           "event_date": day, "session": session})
    days = pd.bdate_range("2015-06-01", "2019-06-30")
    daily = pd.concat(
        [pd.DataFrame({"ticker": ticker, "date": days, "src_iv": "orats",
                       **{f: 30 + rng.normal(0, 2, len(days)) for f in DAILY_STATE_FIELDS}})
         for ticker in TICKERS],
        ignore_index=True,
    )

    def shuffled(frame):
        return frame.sample(frac=1, random_state=7).reset_index(drop=True)

    return shuffled(pd.DataFrame(panel)), shuffled(pd.DataFrame(events)), shuffled(daily)


def _default(kind):
    if pa.types.is_floating(kind):
        return 0.0
    if pa.types.is_integer(kind):
        return 1
    if pa.types.is_boolean(kind):
        return False
    return pd.Timestamp("2000-01-03") if pa.types.is_timestamp(kind) else "UNK"


def _rows(contract, frame):
    """One v2 row per frame row over every declared column; columns the frame lacks take
    typed defaults."""
    rows = []
    for rec in frame.to_dict("records"):
        row = {}
        for col in contract.columns:
            kind = ARROW_TYPES.get(col.physical_type, pa.string())
            value = rec.get(col.name)
            if value is None or pd.isna(value):
                value = None if col.nullable else _default(kind)
            elif pa.types.is_string(kind) and isinstance(value, pd.Timestamp):
                value = value.strftime("%Y-%m-%d")
            row[col.name] = value
        rows.append(row)
    return rows


def _nullable(name, column):
    (found,) = [c for c in contract_for(name).columns if c.name == column]
    return found.nullable


_DATE_COLUMN = {"earnings_events": "event_date", "daily_market": "date"}


def _fragment(v2, contract, frame, partition_key):
    """One fragment over ``frame``, rows in the contract's primary-key order (v2 fragments
    must be ordered by primary key)."""
    rows = _rows(contract, frame)
    rows.sort(key=lambda row: tuple(row[column] for column in contract.primary_key))
    return publish_and_inspect(v2, contract, contract_ref_for(contract), rows, partition_key)


def _publish(v2, name, frame):
    """Publish ``frame`` as fragments, returned as a list in ascending partition-key order.

    An unpartitioned table is one fragment keyed ``"all"``. A table partitioned by ``year``
    (earnings_events, daily_market) gets one fragment per year, keyed ``str(year)``, with the
    year taken from the table's date column, so every row belongs to its fragment's partition."""
    contract = contract_for(name)
    if not contract.partition_columns:
        return [_fragment(v2, contract, frame, "all")]
    assert contract.partition_columns == ("year",), contract.partition_columns
    frame = frame.assign(year=frame[_DATE_COLUMN[name]].dt.year)
    return [_fragment(v2, contract, part, str(int(year)))
            for year, part in frame.groupby("year", sort=True)]


def _checkpoint(conn):
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


@pytest.fixture(scope="module", autouse=True)
def calendar_csv(tmp_path_factory):
    """The legacy trading calendar reads ``paths.GSPC_DAILY``: a synthetic yfinance CSV."""
    path = tmp_path_factory.mktemp("calendar") / "gspc_daily.csv"
    lines = [
        "Price,Close,High,Low,Open,Volume",
        "Ticker,^GSPC,^GSPC,^GSPC,^GSPC,^GSPC",
        "Date,,,,,",
    ]
    days = pd.bdate_range("2015-06-01", "2019-06-30")
    lines += [f"{day:%Y-%m-%d},100.0,100.0,100.0,100.0,1" for day in days]
    path.write_text("\n".join(lines) + "\n")
    patches = pytest.MonkeyPatch()
    patches.setattr(paths, "GSPC_DAILY", path)
    calendar.trading_calendar.cache_clear()
    try:
        yield path
    finally:
        calendar.trading_calendar.cache_clear()
        patches.undo()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A shadow catalog of the three inputs, and the legacy builder's table as the oracle."""
    base = tmp_path_factory.mktemp("tier4_inputs")
    assert _nullable("earnings_events", "session"), "session must be nullable: None is a value"
    panel, events, daily = _data()
    root = base / "store"
    root.mkdir()
    clock, v2 = FakeClock(), ArtifactStore(root)
    conn = open_catalog(root / "catalog.sqlite", clock=clock)
    records = {
        "feature_panel": _publish(v2, "feature_panel", panel),
        "earnings_events": _publish(v2, "earnings_events", events),
        "daily_market": _publish(v2, "daily_market", daily),
    }
    assert len(records["feature_panel"]) == 1, "feature_panel must be one fragment"
    panel_sha = records["feature_panel"][0].object_ref.content_hash.removeprefix("sha256:")
    # Tiny folds for the whole module: the build under test must use the oracle's thresholds.
    patches = pytest.MonkeyPatch()
    try:
        patches.setattr(paths, "CURATED", base / "legacy")
        patches.setattr(tier4, "MIN_TRAIN_ROWS", 30)
        patches.setattr(tier4, "FIRST_FOLD", pd.Timestamp("2017-01-01"))
        for name, frame, col in (("earnings_events", events, "event_date"),
                                 ("daily_market", daily, "date")):
            # Mirrors the legacy writer: sort by primary key, then partition by year.
            ordered = frame.sort_values(list(SCHEMAS[name].primary_key), kind="stable")
            for year, part in ordered.groupby(ordered[col].dt.year, sort=True):
                store.write_partition(part.reset_index(drop=True), name, int(year))
        pd.DataFrame(_rows(contract_for("feature_panel"), panel)).to_parquet(
            base / "panel.parquet", index=False)
        clear_panel_caches()
        tier4.clear_prepared_frames()
        legacy = load_panel(base / "panel.parquet")
        oracle = tier4.normalize(
            tier4.build_forecasts(legacy, tier3_snapshot=panel_sha, log=lambda _m: None)
        )
        tier4.clear_prepared_frames()
        commit_tables(conn, clock, records,
                      {name: contract_for(name) for name in TABLES},
                      scope="shadow", receipt_id="r-shadow", attempt_id="att-shadow")
        _checkpoint(conn)
        yield SimpleNamespace(root=root, conn=conn, clock=clock, oracle=oracle,
                              records=records, panel_sha=panel_sha, base=base)
    finally:
        tier4.clear_prepared_frames()
        patches.undo()
        conn.close()


def _repository(world):
    return Repository(world.conn, ArtifactStore(world.root))


def _scope(world, name, names):
    """Commit ``names`` under a new scope on the shared catalog."""
    records = {n: world.records[n] for n in names}
    commit_tables(world.conn, world.clock, records, {n: contract_for(n) for n in names},
                  scope=name, receipt_id=f"r-{name}", attempt_id=f"att-{name}")
    _checkpoint(world.conn)
    return name


def _build(world, scope="shadow"):
    repo = _repository(world)
    return tool.build(repo, repo.resolve_pinned(scope), log=lambda _m: None)


def _no_reads(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("a table was read before the refusal")

    monkeypatch.setattr(tool, "read_table", refuse)
    monkeypatch.setattr(tool, "_scan_interval", refuse)


def _reason(excinfo) -> str:
    assert excinfo.value.code == "CONTRACT_MISMATCH"
    return excinfo.value.problem.details["reason"]


def test_build_matches_the_legacy_oracle_without_reading_the_legacy_store(world, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("the build read the legacy store")

    monkeypatch.setattr(store, "read_table", refuse)
    tier4.clear_prepared_frames()
    repo = _repository(world)
    snap = repo.resolve_pinned("shadow")
    assert "tier4_forecasts" not in snap.table_versions

    frame, binding = tool.build(repo, snap, log=lambda _m: None)

    pd.testing.assert_frame_equal(tier4.normalize(frame), world.oracle)
    for produces in tier4.PRODUCES:
        assert frame[produces].notna().sum() > 0, produces
    panel_file = objects.verify_object_path(ArtifactStore(world.root),
                                            world.records["feature_panel"][0].object_ref)
    independent = hashlib.sha256(Path(panel_file).read_bytes()).hexdigest()
    assert binding["panel_object_sha256"] == independent == world.panel_sha
    assert binding["table_manifest_hashes"] == {
        n: snap.table_versions[n].manifest_hash for n in TABLES}
    assert binding["snapshot_id"] == snap.snapshot_id
    calendar_file = Path(paths.GSPC_DAILY)
    assert binding["calendar_sha256"] == hashlib.sha256(calendar_file.read_bytes()).hexdigest()
    registry_file = Path(registry.REGISTRY_PATH)
    assert binding["registry_sha256"] == hashlib.sha256(registry_file.read_bytes()).hexdigest()
    assert set(binding["models"]) == set(tier4.PRODUCES)
    expected = {p: world.oracle[f"{p}_model_id"].dropna().iloc[0] for p in tier4.PRODUCES}
    assert binding["models"] == expected


def test_build_ignores_a_calendar_cached_from_another_file(world, monkeypatch, tmp_path):
    fixture = paths.GSPC_DAILY
    lines = Path(fixture).read_text().splitlines()
    rows = [line for line in lines[3:] if line[:10] <= "2017-06-30"]
    truncated = tmp_path / "truncated.csv"
    truncated.write_text("\n".join(lines[:3] + rows) + "\n")
    tier4.clear_prepared_frames()
    try:
        monkeypatch.setattr(paths, "GSPC_DAILY", truncated)
        calendar.trading_calendar.cache_clear()
        calendar.trading_calendar()
        monkeypatch.setattr(paths, "GSPC_DAILY", fixture)
        frame, _ = _build(world)
        pd.testing.assert_frame_equal(tier4.normalize(frame), world.oracle)
    finally:
        calendar.trading_calendar.cache_clear()
        tier4.clear_prepared_frames()


def test_a_calendar_changed_after_the_read_is_not_used(world, monkeypatch, tmp_path):
    source = tmp_path / "gspc_daily.csv"
    source.write_bytes(Path(paths.GSPC_DAILY).read_bytes())
    original = source.read_bytes()
    monkeypatch.setattr(paths, "GSPC_DAILY", source)
    real = tier4.build_forecasts

    def truncate_source_then_build(*args, **kwargs):
        lines = original.decode().splitlines()
        rows = [line for line in lines[3:] if line[:10] <= "2017-06-30"]
        source.write_text("\n".join(lines[:3] + rows) + "\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(tier4, "build_forecasts", truncate_source_then_build)
    tier4.clear_prepared_frames()
    try:
        frame, binding = _build(world)
        pd.testing.assert_frame_equal(tier4.normalize(frame), world.oracle)
        assert binding["calendar_sha256"] == hashlib.sha256(original).hexdigest()
        assert paths.GSPC_DAILY == source
    finally:
        calendar.trading_calendar.cache_clear()
        tier4.clear_prepared_frames()


def test_the_calendar_path_is_restored_when_the_build_raises(world, monkeypatch, tmp_path):
    source = tmp_path / "gspc_daily.csv"
    source.write_bytes(Path(paths.GSPC_DAILY).read_bytes())
    monkeypatch.setattr(paths, "GSPC_DAILY", source)

    def fail(*_args, **_kwargs):
        raise tier4.Tier4Error("forced failure")

    monkeypatch.setattr(tier4, "build_forecasts", fail)
    tier4.clear_prepared_frames()
    try:
        with pytest.raises(tier4.Tier4Error):
            _build(world)
        assert paths.GSPC_DAILY == source
    finally:
        calendar.trading_calendar.cache_clear()
        tier4.clear_prepared_frames()


def test_a_missing_calendar_is_refused_before_any_read(world, monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "GSPC_DAILY", tmp_path / "absent.csv")
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "calendar_unreadable"


def test_a_fifo_calendar_is_refused_without_blocking(world, monkeypatch, tmp_path):
    fifo = tmp_path / "gspc_daily.csv"
    os.mkfifo(fifo)
    monkeypatch.setattr(paths, "GSPC_DAILY", fifo)
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "calendar_unreadable"


def test_a_calendar_over_the_size_cap_is_refused_before_any_read(world, monkeypatch):
    monkeypatch.setattr(tool, "MAX_FILE_BYTES", 64)
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "calendar_unreadable"


def test_a_registry_over_the_size_cap_is_refused_before_any_read(world, monkeypatch, tmp_path):
    small = tmp_path / "gspc_daily.csv"
    small.write_text("x\n")
    monkeypatch.setattr(paths, "GSPC_DAILY", small)
    monkeypatch.setattr(tool, "MAX_FILE_BYTES", 64)
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "registry_unreadable"


def test_a_symlinked_registry_is_refused_before_any_read(world, monkeypatch, tmp_path):
    link = tmp_path / "registry.json"
    link.symlink_to(registry.REGISTRY_PATH)
    monkeypatch.setattr(registry, "REGISTRY_PATH", link)
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "registry_unreadable"


def test_a_registry_changed_after_the_read_is_not_used(world, monkeypatch, tmp_path):
    original = Path(registry.REGISTRY_PATH).read_bytes()
    copy = tmp_path / "registry.json"
    copy.write_bytes(original)
    monkeypatch.setattr(registry, "REGISTRY_PATH", copy)
    real = tool._read_outside

    def garble_after_registry_read(path, name):
        data = real(path, name)
        if name == "registry":
            copy.write_bytes(b"garbage")
        return data

    monkeypatch.setattr(tool, "_read_outside", garble_after_registry_read)
    tier4.clear_prepared_frames()
    try:
        frame, binding = _build(world)
        pd.testing.assert_frame_equal(tier4.normalize(frame), world.oracle)
        assert binding["registry_sha256"] == hashlib.sha256(original).hexdigest()
    finally:
        calendar.trading_calendar.cache_clear()
        tier4.clear_prepared_frames()


@pytest.mark.parametrize("text", ["{not json", "[]", "1", '"x"'])
def test_a_registry_that_is_not_a_registry_object_is_refused_before_any_read(
    world, monkeypatch, tmp_path, text
):
    bad = tmp_path / "registry.json"
    bad.write_text(text)
    monkeypatch.setattr(registry, "REGISTRY_PATH", bad)
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "registry_unreadable"


def test_a_snapshot_without_feature_panel_is_refused_before_any_read(world, monkeypatch):
    scope = _scope(world, "no-panel", ("earnings_events", "daily_market"))
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world, scope)
    assert _reason(err) == "table_missing"


@pytest.mark.parametrize("name", TABLES)
def test_a_missing_required_column_is_refused_before_any_read(world, monkeypatch, name):
    cap, need = tool.SPEC[name]
    monkeypatch.setitem(tool.SPEC, name, (cap, [*need, "no_such_column"]))
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "column_missing"


@pytest.mark.parametrize("name", TABLES)
def test_a_table_over_its_row_cap_is_refused_before_any_read(world, monkeypatch, name):
    monkeypatch.setitem(tool.SPEC, name, (1, tool.SPEC[name][1]))
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "table_too_large"


def _panel_rows(world):
    repo = _repository(world)
    snap = repo.resolve_pinned("shadow")
    return sum(f.row_count for f in repo.fragment_records(snap, "feature_panel"))


def test_a_panel_at_exactly_its_row_cap_passes_the_preflight(world, monkeypatch):
    class Sentinel(Exception):
        pass

    def reached_read(*_args, **_kwargs):
        raise Sentinel

    cols = tool.SPEC["feature_panel"][1]
    monkeypatch.setitem(tool.SPEC, "feature_panel", (_panel_rows(world), cols))
    monkeypatch.setattr(tool, "_read_outside", reached_read)
    with pytest.raises(Sentinel):
        _build(world)


def test_a_panel_one_row_over_its_cap_is_refused_before_any_read(world, monkeypatch):
    cols = tool.SPEC["feature_panel"][1]
    monkeypatch.setitem(tool.SPEC, "feature_panel", (_panel_rows(world) - 1, cols))
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "table_too_large"


def test_a_panel_scan_returning_fewer_rows_than_the_manifest_is_refused(world, monkeypatch):
    real = tool._scan_interval

    def drop_last(repo, snap, name, contract, cols, parts, window, **kwargs):
        frames = real(repo, snap, name, contract, cols, parts, window, **kwargs)
        if name != "feature_panel":
            return frames
        return [pd.concat(frames, ignore_index=True).iloc[:-1]]

    monkeypatch.setattr(tool, "_scan_interval", drop_last)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "incomplete_read"


def test_a_panel_split_over_two_fragments_is_refused_before_any_read(world, monkeypatch):
    real = Repository.fragment_records

    def doubled(self, snapshot, name):
        records = real(self, snapshot, name)
        return [*records, *records] if name == "feature_panel" else records

    monkeypatch.setattr(Repository, "fragment_records", doubled)
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "panel_fragments"


def test_duplicate_panel_keys_are_refused(world, monkeypatch):
    real = tool._scan_interval

    def repeat_first_key(repo, snap, name, contract, cols, parts, window, **kwargs):
        frames = real(repo, snap, name, contract, cols, parts, window, **kwargs)
        if name != "feature_panel":
            return frames
        frame = pd.concat(frames, ignore_index=True)
        # Overwrite the last row's key with the first row's key: row count is unchanged.
        frame.iloc[-1, frame.columns.get_loc("ticker")] = frame["ticker"].iloc[0]
        frame.iloc[-1, frame.columns.get_loc("date")] = frame["date"].iloc[0]
        return [frame]

    monkeypatch.setattr(tool, "_scan_interval", repeat_first_key)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "duplicate_keys"


@pytest.mark.parametrize("column", [
    "n_prior",
    "abs_move",
    "dist_high",
    "dist_ema",
    "or_implied",
    "ema12r_abs",
    "spy_vol20",
    "mean_prior_or_implied",
    "pre_iv30",
    "ret5",
    "ticker",
    "date",
    "signed_streak",
    "or_rvol30",
    "mcap_log",
    "spy_dd252",
    "or_skewing",
    "or_fwd90_30",
    "pre_exern_iv10",
    "ema2_prior_abs_move",
])
def test_a_panel_column_a_producer_reads_is_required(world, monkeypatch, column):
    real = Repository.table_contract

    def without(self, snapshot, name):
        contract = real(self, snapshot, name)
        if name != "feature_panel":
            return contract
        return SimpleNamespace(columns=[c for c in contract.columns if c.name != column])

    monkeypatch.setattr(Repository, "table_contract", without)
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "column_missing"


#: Hand-written, not read from ``tool.SPEC``: the columns the build needs from each table.
EVENT_COLUMNS = ["event_id", "ticker", "event_date", "session"]
DAILY_COLUMNS = [
    "ticker",
    "date",
    "src_iv",
    "iv10",
    "iv30",
    "exern_iv10",
    "exern_iv30",
    "implied_move",
    "spot",
]
COLUMN_CASES = [
    *(("earnings_events", column) for column in EVENT_COLUMNS),
    *(("daily_market", column) for column in DAILY_COLUMNS),
]


@pytest.mark.parametrize(("name", "column"), COLUMN_CASES)
def test_a_table_column_the_build_needs_is_required(world, monkeypatch, name, column):
    real = Repository.table_contract

    def without(self, snapshot, table):
        contract = real(self, snapshot, table)
        if table != name:
            return contract
        return SimpleNamespace(columns=[c for c in contract.columns if c.name != column])

    monkeypatch.setattr(Repository, "table_contract", without)
    _no_reads(monkeypatch)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "column_missing"


def test_a_read_returning_fewer_rows_than_the_manifest_is_refused(world, monkeypatch):
    real = tool.read_table

    def drop_last(*args, **kwargs):
        return real(*args, **kwargs).iloc[:-1]

    monkeypatch.setattr(tool, "read_table", drop_last)
    with pytest.raises(errors.DataError) as err:
        _build(world)
    assert _reason(err) == "incomplete_read"
