"""Physical byte admission for eligible-history output fragments before any publication."""
import pyarrow.parquet as pq
import pytest

from engine.v2.data.errors import DataError
from engine.v2.research import eligible_history as backend
from engine.v2.research.eligible_history_table import FEATURES, TABLE
from experiments import eligible_history as history
from tests.v2.research.magnitude_trial_support import catalog_rows
from tests.v2.research.test_eligible_history import LIMITS, source

REFUSAL = "RESULT_LIMIT_EXCEEDED: history output exceeds physical byte limits"


def _request(data):
    events = data.events
    return {**data.request, "event_ids": [events[1]["event_id"], events[5]["event_id"], events[-1]["event_id"]]}


def _committed_sizes(tmp_path):
    """Byte sizes of the committed fragments of an identical control run in its own tmp dir."""
    control = source(tmp_path / "control")
    try:
        artifact = history.materialize(control.repository, control.snapshot, **_request(control))
        sizes = [r.object_ref.byte_size for r in control.repository.fragment_records(artifact["feature_snapshot"], TABLE)]
    finally:
        control.conn.close()
    assert len(sizes) == 3
    return sizes


def test_cumulative_output_bytes_refuse_before_catalog_commit(tmp_path, monkeypatch):
    sizes = _committed_sizes(tmp_path)
    data = source(tmp_path / "case")
    try:
        monkeypatch.setattr(backend, "admit_source", lambda *args, **kwargs: None)
        before = catalog_rows(data.conn)
        request = _request(data)
        with pytest.raises(DataError) as caught:
            history.materialize(data.repository, data.snapshot,
                **{**request, "limits": {**LIMITS, "max_total_bytes": sum(sizes) - 1}})
        assert caught.value.code == "RESULT_LIMIT_EXCEEDED"
        assert str(caught.value) == REFUSAL
        assert catalog_rows(data.conn) == before
        exact = {**request, "limits": {**LIMITS, "max_total_bytes": sum(sizes)}}
        artifact = history.materialize(data.repository, data.snapshot, **exact)
        committed = list(data.repository.fragment_records(artifact["feature_snapshot"], TABLE))
        assert [r.object_ref.byte_size for r in committed] == sizes
        assert sum(r.row_count for r in committed) == 3 * len(request["horizons"])
        rows = history.read(data.repository, data.snapshot, artifact["feature_snapshot"],
            columns=list(FEATURES), **exact)["rows"]
        assert sorted((r["event_id"], r["horizon_sessions"]) for r in rows) == [
            (event_id, horizon)
            for event_id in sorted(request["event_ids"])
            for horizon in sorted(request["horizons"])]
    finally:
        data.conn.close()


def test_size_admission_runs_before_any_publish(tmp_path, monkeypatch):
    sizes = _committed_sizes(tmp_path)
    data = source(tmp_path / "case")
    try:
        monkeypatch.setattr(backend, "admit_source", lambda *args, **kwargs: None)

        def forbidden(*args, **kwargs):
            raise AssertionError("oversized history output reached publication")
        monkeypatch.setattr(data.repository._store, "publish_bytes", forbidden)
        before = catalog_rows(data.conn)
        # Every control fragment is at least min(sizes) bytes, so the first admission must refuse.
        request = {**_request(data), "limits": {**LIMITS, "max_object_bytes": min(sizes) - 1}}
        with pytest.raises(DataError) as caught:
            history.materialize(data.repository, data.snapshot, **request)
        assert caught.value.code == "RESULT_LIMIT_EXCEEDED"
        assert str(caught.value) == REFUSAL
        assert catalog_rows(data.conn) == before
    finally:
        data.conn.close()


def test_admit_object_boundaries_are_inclusive_for_each_limit():
    limits = {"max_object_bytes": 10, "max_total_bytes": 20}
    backend._admit_object(10, 20, limits)
    for size, total in ((11, 11), (10, 21)):
        with pytest.raises(DataError) as caught:
            backend._admit_object(size, total, limits)
        assert caught.value.code == "RESULT_LIMIT_EXCEEDED"
        assert str(caught.value) == REFUSAL


def _object_path(store, record):
    hexdigest = record.object_ref.content_hash.removeprefix("sha256:")
    return store.root / "objects" / hexdigest[:2] / hexdigest


def test_uncompressed_read_cap_boundary_on_real_target_record(tmp_path, monkeypatch):
    data = source(tmp_path)
    try:
        request = _request(data)
        producer = history._admitted_producer(request)
        prepared = backend._prepare(data.repository, data.snapshot, **request, producer=producer)
        rows = next(backend._rows(data.snapshot, prepared))
        # Pad history so the payload compresses below its expanded size; otherwise the cap never reaches the uncompressed branch.
        rows = [{**row, "history_json": "x" * 200_000} for row in rows]
        context_id = prepared[0]["context_id"]
        store = backend.artifact_store(data.repository)

        huge = {**LIMITS, "max_object_bytes": 1 << 30, "max_total_bytes": 1 << 40}
        record = backend._target_record(store, rows, context_id, huge,
            lambda size: backend._admit_object(size, size, huge))
        with pq.ParquetFile(_object_path(store, record)) as parquet:
            expanded = sum(parquet.metadata.row_group(i).total_byte_size for i in range(parquet.num_row_groups))
        assert record.object_ref.byte_size < expanded

        exact = {**LIMITS, "max_object_bytes": expanded, "max_total_bytes": 1 << 40}
        ok = backend._target_record(store, rows, context_id, exact,
            lambda size: backend._admit_object(size, size, exact))
        assert ok.object_ref.byte_size == record.object_ref.byte_size

        tight = {**LIMITS, "max_object_bytes": expanded - 1, "max_total_bytes": 1 << 40}

        def forbidden(*args, **kwargs):
            raise AssertionError("unreadable output reached object publication")
        monkeypatch.setattr(store, "publish_bytes", forbidden)
        with pytest.raises(DataError) as caught:
            backend._target_record(store, rows, context_id, tight,
                lambda size: backend._admit_object(size, size, tight))
        assert caught.value.code == "RESULT_LIMIT_EXCEEDED"
        assert str(caught.value) == "RESULT_LIMIT_EXCEEDED: history output exceeds native uncompressed read limit"
    finally:
        data.conn.close()
