"""Physical byte admission for eligible-history output fragments before any publication."""
import pytest

from engine.v2.data.errors import DataError
from engine.v2.research import eligible_history as backend
from engine.v2.research.eligible_history_table import TABLE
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
        artifact = history.materialize(data.repository, data.snapshot,
            **{**request, "limits": {**LIMITS, "max_total_bytes": sum(sizes)}})
        assert artifact["feature_snapshot"] != data.snapshot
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
