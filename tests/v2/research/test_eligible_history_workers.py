"""Parallel eligible-history producers: serial parity, refusals and parent ordering."""
import multiprocessing
import os
import sqlite3
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import pyarrow as pa

from engine.v2.data.errors import DataError, fail
from engine.v2.foundation import ArtifactError, canonical_json, to_document
from engine.v2.research import eligible_history as internal
from engine.v2.research import eligible_history_pool as pool
from engine.v2.research.eligible_history_table import FEATURES, TABLE
from experiments import eligible_history as history
from tests.v2.research.magnitude_trial_support import catalog_rows, history_event
from tests.v2.research.test_eligible_history import LIMITS, source

# The only wall-clock column of data_import_receipts (name must exist; asserted in _receipt).
TIMESTAMP_COLUMNS = {"registered_at"}
TWO_UNITS = [{"ticker": "A"}, {"ticker": "B"}]
THREE_UNITS = [{"ticker": t} for t in "AABA"]


def _fixture(root):
    """SYNTH target plus OTHER and THIRD extras; sorted by event_id the targets form three units."""
    extra = [history_event("2023-06-02", ticker="OTHER"), history_event("2024-06-17", ticker="OTHER"),
             history_event("2024-06-17", ticker="THIRD")]
    data = source(root, extra_events=extra)
    ids = [data.events[6]["event_id"], *(e["event_id"] for e in extra)]
    return data, {**data.request, "event_ids": ids}, ids


def _object_bytes(data):
    root = Path(data.repository._store.root)
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in (root / "objects").rglob("*") if p.is_file()}


def _receipt(data, result):
    slot = "eligible-history-" + result["context"]["context_id"].removeprefix("sha256:")
    cursor = data.conn.execute("SELECT * FROM data_import_receipts WHERE receipt_id = ?", (slot,))
    names = [column[0] for column in cursor.description]
    assert TIMESTAMP_COLUMNS <= set(names)
    row = dict(zip(names, cursor.fetchone()))
    return {k: v for k, v in row.items() if k not in TIMESTAMP_COLUMNS}


def test_parallel_matches_serial_and_reads_back_literal_rows(tmp_path, capfd):
    serial, request, ids = _fixture(tmp_path / "serial")
    parallel, _, _ = _fixture(tmp_path / "parallel")
    try:
        assert to_document(serial.snapshot) == to_document(parallel.snapshot)
        one = history.materialize(serial.repository, serial.snapshot, workers=1, **request)
        capfd.readouterr()
        two = history.materialize(parallel.repository, parallel.snapshot, workers=2, **request)
        captured = capfd.readouterr()
        assert captured.out == ""
        assert "[eligible history workers]" in captured.err and "peak RSS" in captured.err
        assert one["context"] == two["context"]
        assert to_document(one["feature_snapshot"]) == to_document(two["feature_snapshot"])
        assert (serial.repository.fragment_records(one["feature_snapshot"], TABLE)
                == parallel.repository.fragment_records(two["feature_snapshot"], TABLE))
        assert _object_bytes(serial) == _object_bytes(parallel)
        assert _receipt(serial, one) == _receipt(parallel, two)
        rows = history.read(parallel.repository, parallel.snapshot, two["feature_snapshot"],
                            columns=list(FEATURES), **request)["rows"]
        # Hand-derived from the fixture dates: SYNTH 2024-06-17 has priors 2022-06-02, 2023-01-03,
        # 2023-06-02; OTHER 2024-06-17 has prior OTHER 2023-06-02; OTHER 2023-06-02 and THIRD
        # 2024-06-17 have none.
        prior = {ids[0]: 3, ids[1]: 0, ids[2]: 1, ids[3]: 0}
        assert [(r["event_id"], r["horizon_sessions"]) for r in rows] == [
            (event_id, h) for event_id in sorted(ids) for h in (1, 3, 5)]
        assert all(r["n_prior"] == prior[r["event_id"]] for r in rows)
    finally:
        serial.conn.close()
        parallel.conn.close()


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "2", None])
def test_workers_refuse_before_any_producer_or_repository_access(monkeypatch, workers):
    def boom(*args, **kwargs):
        raise AssertionError("workers check must run before admission")
    monkeypatch.setattr(history, "_producer", boom)
    with pytest.raises(DataError) as caught:
        history.materialize(None, None, workers=workers)
    assert str(caught.value) == "CONTRACT_MISMATCH: history workers must be a positive integer"
    assert caught.value.code == "CONTRACT_MISMATCH"
    assert caught.value.problem.retryable is False


def test_serial_builds_no_pool_and_workers_reuse_committed_artifact(tmp_path, monkeypatch):
    data, request, _ = _fixture(tmp_path)
    try:
        def no_pool(*args, **kwargs):
            raise AssertionError("a pool was constructed")
        monkeypatch.setattr(pool, "ProcessPoolExecutor", no_pool)
        one = history.materialize(data.repository, data.snapshot, workers=1, **request)
        two = history.materialize(data.repository, data.snapshot, workers=2, **request)
        assert two["context"] == one["context"]
        assert to_document(two["feature_snapshot"]) == to_document(one["feature_snapshot"])
    finally:
        data.conn.close()


def test_worker_context_drift_refuses_input_changed(tmp_path, monkeypatch):
    data, request, _ = _fixture(tmp_path)
    try:
        real = history._producer()
        drifted = {**real, "environment": {**real["environment"], "drift": "extra key"}}
        monkeypatch.setattr(history, "_producer", lambda: drifted)
        monkeypatch.setattr(history, "_IMPORTED_PRODUCER", canonical_json(drifted))
        before = catalog_rows(data.conn)
        with pytest.raises(DataError) as caught:
            history.materialize(data.repository, data.snapshot, workers=2, **request)
        assert str(caught.value) == "INPUT_CHANGED: worker history context differs from the parent's admission"
        assert caught.value.code == "INPUT_CHANGED"
        assert caught.value.problem.retryable is True
        assert catalog_rows(data.conn) == before
    finally:
        data.conn.close()


def _die(request):
    os._exit(1)


def test_dead_worker_refuses_resource_unavailable_and_leaves_no_children(tmp_path):
    data, request, _ = _fixture(tmp_path)
    try:
        before = catalog_rows(data.conn)
        build = partial(pool.records, repository=data.repository, request=request,
                        admit_producer=_die, workers=2)
        with pytest.raises(DataError) as caught:
            internal._materialize(data.repository, data.snapshot,
                                  producer=history._admitted_producer(request),
                                  build_records=build, **request)
        assert str(caught.value) == "RESOURCE_UNAVAILABLE: history worker process died"
        assert caught.value.code == "RESOURCE_UNAVAILABLE"
        assert caught.value.problem.retryable is True
        assert catalog_rows(data.conn) == before
        assert multiprocessing.active_children() == []
    finally:
        data.conn.close()


def _without_source_admission(request):
    internal.admit_source = lambda *args, **kwargs: None
    return history._admitted_producer(request)


def _serial_sizes(root):
    data, request, _ = _fixture(root)
    try:
        artifact = history.materialize(data.repository, data.snapshot, workers=1, **request)
        records = data.repository.fragment_records(artifact["feature_snapshot"], TABLE)
        return [r.object_ref.byte_size for r in records]
    finally:
        data.conn.close()


def _expected_sizes(tmp_path, cap):
    """Serial object sizes under the same capped request, with nothing refused."""
    real_admit = internal._admit_object
    sizes = []

    def recording_admit(size, total, limits):
        sizes.append(size)
        return real_admit(size, total, {**limits, "max_total_bytes": 10**9})

    data, request, _ = _fixture(tmp_path / "expected")
    try:
        request = {**request, "limits": {**request["limits"], "max_total_bytes": cap}}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(internal, "admit_source", lambda *args, **kwargs: None)
            mp.setattr(internal, "_admit_object", recording_admit)
            internal._materialize(data.repository, data.snapshot, producer=history._admitted_producer(request),
                                  **request)
    finally:
        data.conn.close()
    return sizes


def _refuse_with_real_workers(monkeypatch, data, request):
    """Real spawn pool; source admission is bypassed in the parent here and in each child."""
    monkeypatch.setattr(internal, "admit_source", lambda *args, **kwargs: None)
    build = partial(pool.records, repository=data.repository, request=request,
                    admit_producer=_without_source_admission, workers=2)
    with pytest.raises(DataError) as caught:
        internal._materialize(data.repository, data.snapshot,
                              producer=history._admitted_producer(request),
                              build_records=build, **request)
    return caught.value


@pytest.mark.parametrize("cap", [lambda sizes: sizes[0], lambda sizes: sum(sizes) - 1],
                         ids=["first_object", "all_but_one_byte"])
def test_workers_never_publish_beyond_cumulative_cap(tmp_path, monkeypatch, cap):
    sizes = _serial_sizes(tmp_path / "control")
    assert len(sizes) == 4
    data, request, _ = _fixture(tmp_path / "capped")
    try:
        request = {**request, "limits": {**request["limits"], "max_total_bytes": cap(sizes)}}
        before_rows = catalog_rows(data.conn)
        before_objects = _object_bytes(data)
        caught = _refuse_with_real_workers(monkeypatch, data, request)
        assert str(caught) == "RESULT_LIMIT_EXCEEDED: history output exceeds physical byte limits"
        assert catalog_rows(data.conn) == before_rows
        after_objects = _object_bytes(data)
        published = sum(len(v) for k, v in after_objects.items() if k not in before_objects)
        assert published <= request["limits"]["max_total_bytes"]
    finally:
        data.conn.close()


@pytest.mark.parametrize("k", [1, 3], ids=["refuse_at_second", "refuse_at_last"])
def test_adverse_reservation_order_cannot_move_parent_refusal(tmp_path, monkeypatch, k):
    sizes = _serial_sizes(tmp_path / "control")
    assert len(sizes) == 4
    cap = sum(sizes[:k]) + sizes[k] // 2
    # Expected sizes come from the same capped request: the object hash embeds limits.max_total_bytes,
    # so default-limit control sizes can differ by a few bytes from the capped run.
    expected = _expected_sizes(tmp_path, cap)
    assert sum(expected[:k]) <= cap < sum(expected[:k + 1])
    data, request, _ = _fixture(tmp_path / "capped")
    ran, calls, armed = {}, [], [False]
    real_admit = internal._admit_object

    def recording_admit(size, total, limits):
        if armed[0]:
            calls.append((size, total))
        return real_admit(size, total, limits)

    class ReverseExecutor:
        def __init__(self, workers, *, mp_context, initializer, initargs):
            initializer(*initargs)

        def map(self, fn, starts, stops):
            units = list(zip(starts, stops))
            done = {unit: fn(*unit) for unit in reversed(units)}
            ran.update(done)
            armed[0] = True
            return iter([done[unit] for unit in units])

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(internal, "admit_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(internal, "_admit_object", recording_admit)
    monkeypatch.setattr(pool, "ProcessPoolExecutor", ReverseExecutor)
    monkeypatch.setattr(pool, "_SETUP", None)
    cpu, io = pa.cpu_count(), pa.io_thread_count()
    pool._worker.cache_clear()
    request = {**request, "limits": {**request["limits"], "max_total_bytes": cap}}
    build = partial(pool.records, repository=data.repository, request=request,
                    admit_producer=_without_source_admission, workers=2)
    try:
        before_rows = catalog_rows(data.conn)
        before_objects = _object_bytes(data)
        with pytest.raises(DataError) as caught:
            internal._materialize(data.repository, data.snapshot,
                                  producer=history._admitted_producer(request),
                                  build_records=build, **request)
        assert str(caught.value) == "RESULT_LIMIT_EXCEEDED: history output exceeds physical byte limits"
        assert calls == [(expected[i], sum(expected[:i + 1])) for i in range(k + 1)]
        flat = [record for unit in sorted(ran) for record in ran[unit][0]]
        assert any(flat[i] is None for i in range(k))
        assert catalog_rows(data.conn) == before_rows
        after_objects = _object_bytes(data)
        published = sum(len(v) for key, v in after_objects.items() if key not in before_objects)
        assert published <= request["limits"]["max_total_bytes"]
    finally:
        pool._worker.cache_clear()
        pa.set_cpu_count(cpu)
        pa.set_io_thread_count(io)
        data.conn.close()


def test_worker_object_refusal_publishes_no_objects(tmp_path, monkeypatch):
    sizes = _serial_sizes(tmp_path / "control")
    data, request, _ = _fixture(tmp_path / "refused")
    try:
        request = {**request, "limits": {**request["limits"], "max_object_bytes": min(sizes) - 1}}
        before_rows = catalog_rows(data.conn)
        before_objects = _object_bytes(data)
        caught = _refuse_with_real_workers(monkeypatch, data, request)
        assert str(caught) == "RESULT_LIMIT_EXCEEDED: history output exceeds physical byte limits"
        assert catalog_rows(data.conn) == before_rows
        assert set(_object_bytes(data)) == set(before_objects)
    finally:
        data.conn.close()


def _fake_pool(monkeypatch, results):
    class FakePool:
        def __init__(self, *args, **kwargs):
            pass

        def map(self, fn, starts, stops):
            return (results[(a, b)] for a, b in zip(starts, stops))

        def shutdown(self, **kwargs):
            pass
    monkeypatch.setattr(pool, "ProcessPoolExecutor", FakePool)


def _file_repo(tmp_path):
    return SimpleNamespace(_conn=sqlite3.connect(tmp_path / "catalog.sqlite"))


def _call(tmp_path, targets, *, limits=LIMITS):
    prepared = [{"targets": targets, "context_id": "sha256:ctx"}]
    return pool.records(SimpleNamespace(root=tmp_path), SimpleNamespace(snapshot_id="snap_1"), prepared,
                        limits, repository=_file_repo(tmp_path), request={}, admit_producer=None, workers=2)


def test_earlier_unit_failure_wins_over_later_failure(tmp_path, monkeypatch):
    first = pool._pack(fail("CONTRACT_MISMATCH", "same", details={"unit": 0}))
    second = pool._pack(fail("CONTRACT_MISMATCH", "same", details={"unit": 1}))
    _fake_pool(monkeypatch, {(0, 2): ([], [], first, 1, 1.0), (2, 3): ([], [], second, 2, 1.0),
                             (3, 4): ([], [], None, 3, 1.0)})
    with pytest.raises(DataError) as caught:
        _call(tmp_path, THREE_UNITS)
    assert (caught.value.code, str(caught.value), caught.value.problem.details) == (
        "CONTRACT_MISMATCH", "CONTRACT_MISMATCH: same", {"unit": 0})


def test_cumulative_cap_precedes_a_later_packed_failure(tmp_path, monkeypatch):
    limits = {**LIMITS, "max_object_bytes": 100, "max_total_bytes": 50}
    _fake_pool(monkeypatch, {(0, 1): (["r0"], [30], None, 1, 1.0),
                             (1, 2): ([], [25], pool._pack(fail("CONTRACT_MISMATCH", "later")), 1, 1.0)})
    with pytest.raises(DataError) as caught:
        _call(tmp_path, TWO_UNITS, limits=limits)
    assert caught.value.code == "RESULT_LIMIT_EXCEEDED"
    assert str(caught.value) == "RESULT_LIMIT_EXCEEDED: history output exceeds physical byte limits"


def test_records_concatenate_in_unit_order(tmp_path, monkeypatch):
    _fake_pool(monkeypatch, {(0, 1): (["r0"], [1], None, 1, 1.0),
                             (1, 2): (["r1", "r2"], [1, 1], None, 2, 1.0)})
    assert _call(tmp_path, TWO_UNITS) == ["r0", "r1", "r2"]


class Unpicklable(Exception):
    pass


def test_pack_round_trips_native_errors_and_degrades_unpicklable_ones():
    original = fail("RESULT_LIMIT_EXCEEDED", "too big", details={"n": 1})
    rebuilt = pool._unpack(pool._pack(original))
    assert type(rebuilt) is DataError and str(rebuilt) == str(original) and rebuilt.code == original.code
    artifact = ArtifactError("ARTIFACT_CODE", "artifact message")
    rebuilt = pool._unpack(pool._pack(artifact))
    assert type(rebuilt) is ArtifactError and str(rebuilt) == str(artifact) and rebuilt.code == artifact.code
    error = Unpicklable("boom")
    error.handle = lambda: None
    rebuilt = pool._unpack(pool._pack(error))
    assert type(rebuilt) is RuntimeError and str(rebuilt) == "history worker Unpicklable: boom"


def test_units_split_on_every_ticker_change():
    assert pool._units([{"ticker": t} for t in "AABA"]) == [(0, 2), (2, 3), (3, 4)]


def test_run_unit_ticks_worker_meter_after_every_target(monkeypatch):
    from engine.v2.research.progress import Progress

    events = []

    def build(target):
        events.append(("build", target))
        return target

    class RecordingMeter:
        def __init__(self, name, total):
            events.append(("meter", name, total))

        def tick(self):
            events.append(("tick",))

    monkeypatch.setattr(pool, "_worker", lambda: (None, build, ["t0", "t1", "t2", "t3"], "sha256:ctx",
                                                  {"max_object_bytes": 100, "max_total_bytes": 1000}, None))
    monkeypatch.setattr(internal, "_target_record", lambda store, rows, context_id, limits, admit: rows)
    monkeypatch.setattr(pool, "Progress", RecordingMeter)
    result = pool._run_unit(1, 4)
    assert result[0] == ["t1", "t2", "t3"]
    assert result[2] is None
    name = f"eligible history worker {os.getpid()} unit"
    assert events == [("meter", name, 3),
                      ("build", "t1"), ("tick",), ("build", "t2"), ("tick",), ("build", "t3"), ("tick",)]

    lines = []
    monkeypatch.setattr(pool, "Progress", partial(Progress, min_interval=0.0, emit=lines.append))
    pool._run_unit(1, 4)
    assert len(lines) == 3
    assert "3/3" in lines[-1] and "ETA" in lines[-1]


def test_non_file_catalog_refuses_before_any_pool(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("pool built for a non-file catalog")
    monkeypatch.setattr(pool, "ProcessPoolExecutor", boom)
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    prepared = [{"targets": TWO_UNITS, "context_id": "sha256:ctx"}]
    with pytest.raises(DataError) as caught:
        pool.records(SimpleNamespace(root=tmp_path), SimpleNamespace(snapshot_id="snap_1"), prepared, LIMITS,
                     repository=SimpleNamespace(_conn=conn), request={}, admit_producer=None, workers=2)
    assert str(caught.value) == "CONTRACT_MISMATCH: parallel history requires a file catalog"
    assert caught.value.code == "CONTRACT_MISMATCH"
    assert caught.value.problem.retryable is False
