"""Parallel qualified SIZE panel producers: serial parity, refusals, bounded window and cleanup."""
import multiprocessing
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from engine.v2.data.errors import DataError, fail
from engine.v2.foundation import to_document
from engine.v2.research import eligible_history_pool
from engine.v2.research import magnitude_panel_pool as pool
from engine.v2.research import magnitude_panel_qualified_table as table
from experiments import size_panel
from tests.v2.research.magnitude_trial_support import catalog_rows, history_event
from tests.v2.research.test_magnitude_panel_qualified import _panel_fixture

# The only wall-clock column of data_import_receipts (name must exist; asserted in _receipt).
TIMESTAMP_COLUMNS = {"registered_at"}


def _extra_events():
    return [history_event("2023-06-02", ticker="OTHER"), history_event("2024-06-17", ticker="OTHER"),
            history_event("2024-06-17", ticker="THIRD")]


def _ids():
    return {"synth": history_event("2024-06-17")["event_id"],
            "other_2023": history_event("2023-06-02", ticker="OTHER")["event_id"],
            "other_2024": history_event("2024-06-17", ticker="OTHER")["event_id"],
            "third": history_event("2024-06-17", ticker="THIRD")["event_id"]}


def _spec(horizons=(1, 3, 5)):
    """Four targets over three tickers; sorted by event_id they form three ticker runs."""
    return {"tickers": ["SYNTH", "OTHER", "THIRD"], "extra_events": _extra_events(),
            "event_ids": list(_ids().values()), "horizons": list(horizons)}


def _object_bytes(data):
    root = Path(data.repository._store.root)
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in (root / "objects").rglob("*") if p.is_file()}


def _receipt(data, result):
    slot = "qualified-size-panel-" + result["context"]["context_id"].removeprefix("sha256:")
    cursor = data.conn.execute("SELECT * FROM data_import_receipts WHERE receipt_id = ?", (slot,))
    names = [column[0] for column in cursor.description]
    assert TIMESTAMP_COLUMNS <= set(names)
    row = dict(zip(names, cursor.fetchone()))
    return {k: v for k, v in row.items() if k not in TIMESTAMP_COLUMNS}


@pytest.mark.parametrize("horizons", [(1, 3, 5), (1,)])
def test_parallel_matches_serial_and_reads_back_literal_panel(tmp_path, capfd, horizons):
    # Hand-derived: each target's prior is its own ticker's 2023-06-02 event (SYNTH and OTHER 2024-06-17),
    # 381 calendar days (366 across 29 Feb 2024 to 2024-06-02, then 15 more); OTHER 2023-06-02 and
    # THIRD 2024-06-17 have no prior, so cal_days_since_prior is None.
    # With horizons (1,) a 3-row fragment spans the OTHER, SYNTH and THIRD targets, not one ticker.
    spec = _spec(horizons)
    serial = _panel_fixture(tmp_path / "serial", spec)
    parallel = _panel_fixture(tmp_path / "parallel", spec)
    try:
        assert to_document(serial.panel_source) == to_document(parallel.panel_source)
        one = size_panel.materialize(serial.repository, serial.panel_source, workers=1, **serial.panel_request)
        capfd.readouterr()
        two = size_panel.materialize(parallel.repository, parallel.panel_source, workers=2,
                                     **parallel.panel_request)
        captured = capfd.readouterr()
        assert captured.out == ""
        assert "[qualified panel workers]" in captured.err and "peak RSS" in captured.err
        targets = two["context"]["target_events"]
        assert len(targets) >= 3 and len({t["ticker"] for t in targets}) >= 3
        assert one["context"] == two["context"]
        assert to_document(one["feature_snapshot"]) == to_document(two["feature_snapshot"])
        assert (serial.repository.fragment_records(one["feature_snapshot"], table.TABLE)
                == parallel.repository.fragment_records(two["feature_snapshot"], table.TABLE))
        assert _object_bytes(serial) == _object_bytes(parallel)
        assert _receipt(serial, one) == _receipt(parallel, two)
        ids = _ids()
        expected_keys = [(event_id, h) for event_id in sorted(ids.values()) for h in horizons]
        rows = size_panel.read(parallel.repository, parallel.panel_source, two["feature_snapshot"],
                               columns=["cal_days_since_prior"], **parallel.panel_request)["rows"]
        assert [(r["event_id"], r["horizon_sessions"]) for r in rows] == expected_keys
        cal = {ids["synth"]: 381, ids["other_2024"]: 381, ids["other_2023"]: None, ids["third"]: None}
        assert all(r["cal_days_since_prior"] == cal[r["event_id"]] for r in rows)
    finally:
        serial.conn.close()
        parallel.conn.close()


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "2", None])
def test_workers_refuse_before_any_fingerprint_or_io(monkeypatch, workers):
    def boom(*args, **kwargs):
        raise AssertionError("workers check must run before fingerprinting")
    monkeypatch.setattr(size_panel, "_fingerprint", boom)
    with pytest.raises(DataError) as caught:
        size_panel.materialize(None, None, workers=workers)
    assert str(caught.value) == "CONTRACT_MISMATCH: panel workers must be a positive integer"
    assert caught.value.code == "CONTRACT_MISMATCH"
    assert caught.value.problem.retryable is False


def test_serial_builds_no_pool_and_committed_artifact_reuses_without_one(tmp_path, monkeypatch):
    data = _panel_fixture(tmp_path, _spec())
    try:
        def no_pool(*args, **kwargs):
            raise AssertionError("a pool was constructed")
        monkeypatch.setattr(pool, "ProcessPoolExecutor", no_pool)
        one = size_panel.materialize(data.repository, data.panel_source, workers=1, **data.panel_request)
        two = size_panel.materialize(data.repository, data.panel_source, workers=2, **data.panel_request)
        assert two == one
    finally:
        data.conn.close()


def _other_producer(request):
    return {"drifted": "producer"}


def _dying_producer(request):
    os._exit(1)


def test_worker_producer_drift_refuses_without_commit(tmp_path, monkeypatch):
    data = _panel_fixture(tmp_path, _spec())
    real_rows = pool.rows
    monkeypatch.setattr(pool, "rows", lambda *args, **kwargs: real_rows(
        *args, **{**kwargs, "admit_producer": _other_producer}))
    try:
        before = catalog_rows(data.conn)
        with pytest.raises(DataError) as caught:
            size_panel.materialize(data.repository, data.panel_source, workers=2, **data.panel_request)
        assert str(caught.value) == "INPUT_CHANGED: worker panel producer differs from the parent's admission"
        assert caught.value.code == "INPUT_CHANGED"
        assert caught.value.problem.retryable is True
        assert catalog_rows(data.conn) == before
        assert multiprocessing.active_children() == []
    finally:
        data.conn.close()


def test_killed_worker_refuses_resource_unavailable_and_leaves_no_children(tmp_path, monkeypatch):
    data = _panel_fixture(tmp_path, _spec())
    real_rows = pool.rows
    monkeypatch.setattr(pool, "rows", lambda *args, **kwargs: real_rows(
        *args, **{**kwargs, "admit_producer": _dying_producer}))
    try:
        before = catalog_rows(data.conn)
        with pytest.raises(DataError) as caught:
            size_panel.materialize(data.repository, data.panel_source, workers=2, **data.panel_request)
        assert str(caught.value) == "RESOURCE_UNAVAILABLE: panel worker process died"
        assert caught.value.code == "RESOURCE_UNAVAILABLE"
        assert caught.value.problem.retryable is True
        assert catalog_rows(data.conn) == before
        assert multiprocessing.active_children() == []
    finally:
        data.conn.close()


def test_parent_publication_refusal_closes_pool_and_commits_nothing(tmp_path, monkeypatch):
    data = _panel_fixture(tmp_path, _spec())
    store = data.repository._store
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise fail("RESULT_LIMIT_EXCEEDED", "synthetic publication refusal")
    monkeypatch.setattr(store, "publish_bytes", refuse)
    try:
        before = catalog_rows(data.conn)
        with pytest.raises(DataError) as caught:
            size_panel.materialize(data.repository, data.panel_source, workers=2, **data.panel_request)
        assert caught.value.code == "RESULT_LIMIT_EXCEEDED"
        assert str(caught.value) == "RESULT_LIMIT_EXCEEDED: synthetic publication refusal"
        assert caught.value.problem.retryable is fail(
            "RESULT_LIMIT_EXCEEDED", "synthetic publication refusal").problem.retryable
        assert len(calls) == 1
        assert catalog_rows(data.conn) == before
        assert multiprocessing.active_children() == []
    finally:
        data.conn.close()


class _Lazy:
    def __init__(self, thunk):
        self.thunk = thunk

    def result(self):
        return self.thunk()


def _scripted(monkeypatch, script):
    """In-process executor: script(index, unit) supplies each submitted unit's _run_unit result."""
    log = SimpleNamespace(submitted=[], shutdowns=[])

    class FakePool:
        def __init__(self, workers, **kwargs):
            self.workers = workers

        def submit(self, fn, unit):
            index = len(log.submitted)
            log.submitted.append(unit)
            return _Lazy(lambda: script(index, unit))

        def shutdown(self, **kwargs):
            log.shutdowns.append(kwargs)

    monkeypatch.setattr(pool, "ProcessPoolExecutor", FakePool)
    return log


def _case(tickers):
    """One target and one history row per ticker, in history order."""
    context = {"target_events": [{"event_id": f"E{i}", "ticker": t} for i, t in enumerate(tickers)]}
    return context, [{"event_id": f"E{i}"} for i in range(len(tickers))]


def _raising(rows, error):
    yield from rows
    raise error


def _run(tmp_path, context, history_rows, *, workers=2):
    conn = sqlite3.connect(tmp_path / "catalog.sqlite")
    repository = SimpleNamespace(_conn=conn, _store=SimpleNamespace(root=tmp_path))
    snapshot = SimpleNamespace(snapshot_id="snap_1")
    return pool.rows(repository, snapshot, snapshot, context, {}, history_rows,
                     workers=workers, admit_producer=None)


def test_earlier_unit_failure_wins_after_its_partial_rows(tmp_path, monkeypatch):
    context, rows = _case(["A", "B", "C"])
    first = eligible_history_pool._pack(fail("CONTRACT_MISMATCH", "first", details={"unit": 0}))
    second = eligible_history_pool._pack(fail("CONTRACT_MISMATCH", "second", details={"unit": 1}))
    scripted = {0: (["r0"], first), 1: (["r1"], second), 2: (["r2"], None)}
    _scripted(monkeypatch, lambda index, unit: (*scripted[index], 1, 1.0))
    seen = []
    with pytest.raises(DataError) as caught:
        for row in _run(tmp_path, context, iter(rows)):
            seen.append(row)
    assert seen == ["r0"]
    assert (caught.value.code, str(caught.value), caught.value.problem.details) == (
        "CONTRACT_MISMATCH", "CONTRACT_MISMATCH: first", {"unit": 0})


def test_late_stream_error_follows_every_earlier_row(tmp_path, monkeypatch):
    context, rows = _case(["A", "B"])
    _scripted(monkeypatch, lambda index, unit: ([f"r{index}"], None, 1, 1.0))
    seen = []
    with pytest.raises(DataError) as caught:
        for row in _run(tmp_path, context, _raising(rows, fail("CONTRACT_MISMATCH", "stream broke"))):
            seen.append(row)
    assert seen == ["r0", "r1"]
    assert (caught.value.code, str(caught.value)) == ("CONTRACT_MISMATCH", "CONTRACT_MISMATCH: stream broke")
    assert caught.value.problem.retryable is False


def test_late_stream_error_loses_to_an_earlier_unit_failure(tmp_path, monkeypatch):
    context, rows = _case(["A", "B"])
    failure = eligible_history_pool._pack(fail("CONTRACT_MISMATCH", "unit zero"))
    _scripted(monkeypatch, lambda index, unit: (["r0"], failure, 1, 1.0) if index == 0 else ([], None, 1, 1.0))
    seen = []
    with pytest.raises(DataError) as caught:
        for row in _run(tmp_path, context, _raising(rows, fail("CONTRACT_MISMATCH", "stream broke"))):
            seen.append(row)
    assert seen == ["r0"]
    assert (caught.value.code, str(caught.value)) == ("CONTRACT_MISMATCH", "CONTRACT_MISMATCH: unit zero")
    assert caught.value.problem.retryable is False


def test_submissions_are_bounded_by_twice_the_workers_and_shutdown_waits(tmp_path, monkeypatch):
    context, rows = _case(list("ABCDEFGH"))
    log = _scripted(monkeypatch, lambda index, unit: ([f"r{index}"], None, 1, 1.0))
    got, submitted_at_first = [], None
    for row in _run(tmp_path, context, iter(rows), workers=2):
        if submitted_at_first is None:
            submitted_at_first = len(log.submitted)
        got.append(row)
    assert submitted_at_first == 4
    assert got == [f"r{i}" for i in range(8)]
    assert log.shutdowns == [{"wait": True, "cancel_futures": True}]


def test_units_are_maximal_contiguous_ticker_runs(tmp_path, monkeypatch):
    context, rows = _case(["A", "A", "B", "A"])
    log = _scripted(monkeypatch, lambda index, unit: ([s["event_id"] for s in unit], None, 1, 1.0))
    assert list(_run(tmp_path, context, iter(rows))) == ["E0", "E1", "E2", "E3"]
    assert log.submitted == [[rows[0], rows[1]], [rows[2]], [rows[3]]]


def test_stream_error_mid_run_builds_the_partial_run_before_raising(tmp_path, monkeypatch):
    context, rows = _case(["A", "A", "A"])
    log = _scripted(monkeypatch, lambda index, unit: ([s["event_id"] for s in unit], None, 1, 1.0))
    seen = []
    with pytest.raises(DataError) as caught:
        for row in _run(tmp_path, context, _raising(rows[:2], fail("CONTRACT_MISMATCH", "stream broke"))):
            seen.append(row)
    assert log.submitted == [rows[:2]]
    assert seen == ["E0", "E1"]
    assert (caught.value.code, str(caught.value)) == ("CONTRACT_MISMATCH", "CONTRACT_MISMATCH: stream broke")
    assert caught.value.problem.retryable is False


def test_run_unit_keeps_the_rows_built_before_a_failure(monkeypatch):
    a, b, c = {"event_id": "a"}, {"event_id": "b"}, {"event_id": "c"}
    calls = []

    def builder(stored):
        calls.append(stored)
        if len(calls) == 1:
            return stored
        raise fail("CONTRACT_MISMATCH", "boom")
    monkeypatch.setattr(pool, "_worker", lambda: builder)
    rows, failure, _pid, _rss = pool._run_unit([a, b, c])
    assert rows == [a]
    error = eligible_history_pool._unpack(failure)
    assert type(error) is DataError
    assert error.code == "CONTRACT_MISMATCH"
    assert str(error) == "CONTRACT_MISMATCH: boom"
    assert error.problem.retryable is False


def test_catalog_without_a_file_refuses_before_any_pool(tmp_path, monkeypatch):
    def no_pool(*args, **kwargs):
        raise AssertionError("a pool was constructed")
    monkeypatch.setattr(pool, "ProcessPoolExecutor", no_pool)
    context, rows = _case(["A", "B"])
    conn = sqlite3.connect(":memory:")
    repository = SimpleNamespace(_conn=conn, _store=SimpleNamespace(root=tmp_path))
    snapshot = SimpleNamespace(snapshot_id="snap_1")
    with pytest.raises(DataError) as caught:
        list(pool.rows(repository, snapshot, snapshot, context, {}, iter(rows),
                       workers=2, admit_producer=None))
    assert str(caught.value) == "CONTRACT_MISMATCH: parallel panel requires a file catalog"
    assert caught.value.code == "CONTRACT_MISMATCH"
    assert caught.value.problem.retryable is False
