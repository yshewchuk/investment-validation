"""Parallel sealed-panel reads: oracle and byte identity, unit shapes, refusals, worker failure and the loaders."""
import copy
import multiprocessing
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from engine.v2.data import objects
from engine.v2.data.errors import DataError
from engine.v2.foundation import canonical_json, to_document
from engine.v2.ops.errors import OpsError
from engine.v2.research import magnitude_panel_qualified_table as table
from engine.v2.research.magnitude_panel_qualified_table import recipe
from experiments import sealed_panel_read as spr
from experiments import size_panel
from experiments import size_quantile_sources as qsrc
from experiments import widen_coverage as wc
from tests.v2.research.test_magnitude_panel_qualified import _panel_fixture
from tests.v2.research.test_magnitude_panel_workers import _spec
from tests.v2.research.test_size_quantile_sources import PLAN_REF, SPEC, _patch_real

HMOSX = recipe("HMOSX")["model_columns"]
KEEP = (*(m for m in table.METADATA if m != "lineage"), *HMOSX)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    data = _panel_fixture(tmp_path_factory.mktemp("panel"), _spec())
    try:
        artifact = size_panel.materialize(data.repository, data.panel_source, **data.panel_request)
        yield SimpleNamespace(data=data, artifact=artifact)
    finally:
        data.conn.close()


def _read(built, workers, context=None):
    return spr.read(built.data.repository, built.artifact["feature_snapshot"], context or built.artifact["context"],
                    HMOSX, workers=workers)


def _oracle(data, feature):
    """Rows straight from the stored parquet objects, without the code under test."""
    rows = []
    for record in data.repository.fragment_records(feature, table.TABLE):
        path = objects.verify_object_path(data.repository._store, record.object_ref)
        rows += pq.read_table(path).to_pylist()
    rows.sort(key=lambda r: (r["event_id"], r["horizon_sessions"]))
    return [{k: r[k] for k in KEEP} for r in rows]


def _canon(rows):
    try:
        return canonical_json(rows)
    except (TypeError, ValueError):
        return repr(rows)


def test_every_worker_count_matches_the_oracle_byte_for_byte(built):
    feature = built.artifact["feature_snapshot"]
    assert len(list(built.data.repository.fragment_records(feature, table.TABLE))) > 1
    oracle = _oracle(built.data, feature)
    assert len(oracle) == 12
    for workers in (1, 2, 3):
        result = _read(built, workers)
        assert result == oracle
        assert _canon(result) == _canon(oracle)
        assert multiprocessing.active_children() == []


def test_multi_fragment_units_match_the_oracle(built, monkeypatch, capsys):
    monkeypatch.setattr(spr, "_UNITS_PER_WORKER", 1)
    assert _read(built, 2) == _oracle(built.data, built.artifact["feature_snapshot"])
    assert "fragments=4 units=2" in capsys.readouterr().err
    assert multiprocessing.active_children() == []


def test_a_context_expecting_more_keys_than_stored_refuses_identically_serially_and_in_parallel(built, monkeypatch):
    context = copy.deepcopy(built.artifact["context"])
    last = max(context["target_events"], key=lambda t: t["event_id"])
    extra = dict(last["forecasts"][-1])
    extra["horizon_sessions"] = 99
    last["forecasts"].append(extra)
    with pytest.raises(DataError) as serial:
        _read(built, 1, context=context)
    assert serial.value.code == "CONTRACT_MISMATCH"
    assert serial.value.problem.message == "qualified panel cohort incomplete"

    def no_pool(*args, **kwargs):
        raise AssertionError("a pool was constructed")
    monkeypatch.setattr(spr, "ProcessPoolExecutor", no_pool)
    with pytest.raises(DataError) as parallel:
        _read(built, 2, context=context)
    assert parallel.value.code == "CONTRACT_MISMATCH"
    assert parallel.value.problem.message == "qualified panel cohort incomplete"
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("workers", [0, -1, True, "2", 1.0])
def test_invalid_workers_refuse_before_anything_is_touched(workers):
    with pytest.raises(OpsError) as caught:
        spr.read(None, None, None, HMOSX, workers=workers)
    assert caught.value.problem.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details.get("reason") == "workers_invalid"
    assert caught.value.problem.message == "panel read workers must be a positive integer"


def test_zero_workers_refuse_through_the_loader_and_the_report(tmp_path):
    with pytest.raises(OpsError) as caught:
        qsrc.load_sealed_panel(None, None, None, None, workers=0)
    assert caught.value.problem.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details.get("reason") == "workers_invalid"
    out = tmp_path / "o.json"
    with pytest.raises(OpsError) as caught:
        wc.run("no-config", str(out), workers=0)
    assert caught.value.problem.details.get("reason") == "workers_invalid"
    assert not out.exists()


def test_a_snapshot_that_is_not_the_qualified_panel_refuses_before_any_pool(built, monkeypatch):
    def no_pool(*args, **kwargs):
        raise AssertionError("a pool was constructed")
    monkeypatch.setattr(spr, "ProcessPoolExecutor", no_pool)
    with pytest.raises(DataError) as caught:
        spr.read(built.data.repository, built.data.panel_source, built.artifact["context"], HMOSX, workers=2)
    assert caught.value.code == "HOLDOUT_ACCESS_DENIED"
    assert caught.value.problem.message == "input is not the exact qualified panel artifact"


def test_corrupt_stored_object_refuses_with_the_same_code_serially_and_in_parallel(tmp_path):
    data = _panel_fixture(tmp_path, _spec())
    try:
        artifact = size_panel.materialize(data.repository, data.panel_source, **data.panel_request)
        feature, context = artifact["feature_snapshot"], artifact["context"]
        last = list(data.repository.fragment_records(feature, table.TABLE))[-1]
        path = objects.verify_object_path(data.repository._store, last.object_ref)
        path.chmod(0o644)
        blob = bytearray(path.read_bytes())
        blob[len(blob) // 2] ^= 0xFF
        path.write_bytes(bytes(blob))
        with pytest.raises(DataError) as serial:
            spr.read(data.repository, feature, context, HMOSX, workers=1)
        with pytest.raises(DataError) as parallel:
            spr.read(data.repository, feature, context, HMOSX, workers=2)
        assert serial.value.code == parallel.value.code == "OBJECT_CORRUPT"
        assert multiprocessing.active_children() == []
    finally:
        data.conn.close()


def test_row_validation_failure_in_a_worker_maps_like_serial(built):
    context = copy.deepcopy(built.artifact["context"])
    last = max(context["target_events"], key=lambda t: t["event_id"])
    last["event_date"] = "2000-01-01"
    messages = []
    for workers in (1, 2):
        with pytest.raises(DataError) as caught:
            _read(built, workers, context=context)
        assert caught.value.code == "CONTRACT_MISMATCH"
        messages.append(caught.value.problem.message)
    assert messages[0] == messages[1]
    assert multiprocessing.active_children() == []


def test_a_dead_worker_refuses_resource_unavailable_and_shuts_the_pool_down(built, monkeypatch):
    calls = []

    class DeadFuture:
        def result(self):
            raise BrokenProcessPool("synthetic worker death")

    class DeadPool:
        def __init__(self, workers, **kwargs):
            pass

        def submit(self, fn, unit):
            return DeadFuture()

        def shutdown(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(spr, "ProcessPoolExecutor", DeadPool)
    with pytest.raises(DataError) as caught:
        _read(built, 2)
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.message == "panel read worker process died"
    assert calls == [{"wait": True, "cancel_futures": True}]


def test_loader_returns_the_same_rows_at_every_worker_count(built, monkeypatch):
    data, context = built.data, built.artifact["context"]
    ids = [e["event_id"] for e in context["target_events"]]
    _patch_real(monkeypatch, data, {"context": context,
                                    "feature_snapshot": to_document(built.artifact["feature_snapshot"])}, ids)
    real_pool, pools = spr.ProcessPoolExecutor, []

    def recording_pool(max_workers, **kwargs):
        pools.append(max_workers)
        return real_pool(max_workers, **kwargs)
    monkeypatch.setattr(spr, "ProcessPoolExecutor", recording_pool)
    serial = qsrc.load_sealed_panel(data.conn, data.repository._store, SPEC, PLAN_REF)["rows"]
    assert pools == []
    parallel = qsrc.load_sealed_panel(data.conn, data.repository._store, SPEC, PLAN_REF, workers=2)["rows"]
    assert pools == [2]
    assert len(serial) == len(ids)
    assert parallel == serial


@pytest.mark.parametrize("argv, workers", [(["--workers", "3"], 3), ([], 1)])
def test_widen_coverage_main_passes_the_workers_flag_to_run(monkeypatch, argv, workers):
    seen = {}

    def fake_run(config_path, out_path, **kwargs):
        seen.update(kwargs)
        return {"content_hash": "sha256:synthetic", "years_below_floor": []}
    monkeypatch.setattr(wc, "run", fake_run)
    assert wc.main(["--sources-config", "config.json", "--out", "coverage.json", *argv]) == 0
    assert seen == {"workers": workers}
