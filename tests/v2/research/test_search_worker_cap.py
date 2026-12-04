"""Stage-2 worker cap: max(8, usable CPUs) at request time, CPU/memory bounds at preflight."""
import os
import sqlite3

import pytest

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from experiments import magnitude_search_request as compiler
from experiments.regression_search_request_v2 import compile_request as compile_regression_v2
from experiments.v2_magnitude_search_run import _parallel_preflight
from tests.v2.research.test_magnitude_search_request import request as v2_request
from tests.v2.research.test_regression_search_request_v2 import v2_request as regression_v2_request

GIB = 1024 ** 3
V14 = "magnitude_search_request.v14"


def pin_cpus(monkeypatch, count):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(count)), raising=False)


def refusal_message(document):
    with pytest.raises(OpsError) as caught:
        compiler.validate_workers(document)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    return caught.value.problem.message


def test_32_cpus_accepts_16_and_32_and_refuses_33(monkeypatch):
    pin_cpus(monkeypatch, 32)
    assert compiler.validate_workers({"schema_version": V14, "workers": 16}) == 16
    assert compiler.validate_workers({"schema_version": V14, "workers": 32}) == 32
    assert refusal_message({"schema_version": V14, "workers": 33}) == \
        "stage-2 workers requires an integer from 1 through 32"


def test_4_cpus_keeps_floor_of_8(monkeypatch):
    pin_cpus(monkeypatch, 4)
    assert compiler.validate_workers({"schema_version": V14, "workers": 8}) == 8
    assert refusal_message({"schema_version": V14, "workers": 9}) == \
        "stage-2 workers requires an integer from 1 through 8"


@pytest.mark.parametrize("error", [AttributeError, OSError, ValueError])
def test_affinity_failure_falls_back_to_floor_of_8(monkeypatch, error):
    def raise_error(pid):
        raise error("affinity unavailable")

    monkeypatch.setattr(os, "sched_getaffinity", raise_error, raising=False)
    assert compiler.validate_workers({"schema_version": V14, "workers": 8}) == 8
    assert refusal_message({"schema_version": V14, "workers": 9}) == \
        "stage-2 workers requires an integer from 1 through 8"


def test_absent_workers_returns_one_without_affinity_call(monkeypatch):
    def fail_if_called(pid):
        raise AssertionError("sched_getaffinity must not be called without workers")

    monkeypatch.setattr(os, "sched_getaffinity", fail_if_called, raising=False)
    assert compiler.validate_workers({"schema_version": V14}) == 1


@pytest.mark.parametrize("cpus, child_memory, workers, accepted", [
    (32, 8 * GIB, 16, True),
    (32, 8 * GIB, 17, False),
    (32, 9 * GIB, 14, True),
    (32, 9 * GIB, 15, False),
    (32, 9 * GIB, 16, False),
    (12, 1 * GIB, 12, True),
    (12, 1 * GIB, 13, False),
])
def test_preflight_cpu_and_memory_bounds(monkeypatch, tmp_path, cpus, child_memory, workers, accepted):
    pin_cpus(monkeypatch, cpus)
    db_path = tmp_path / "catalog.sqlite"
    conn = sqlite3.connect(str(db_path))
    try:
        document = {"limits": {"parent": {"memory_bytes": 128 * GIB}}}
        limits = {"memory_bytes": child_memory}
        if accepted:
            found_cpus, database = _parallel_preflight(conn, document, limits, workers)
            assert found_cpus == list(range(cpus))
            assert os.path.realpath(database) == os.path.realpath(db_path)
        else:
            before = sorted(os.listdir(tmp_path))
            with pytest.raises(OpsError) as caught:
                _parallel_preflight(conn, document, limits, workers)
            assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
            assert caught.value.problem.message == "search worker count exceeds CPU or memory bounds"
            assert sorted(os.listdir(tmp_path)) == before
    finally:
        conn.close()


def test_workers_identity_with_and_without_field_on_32_cpus(monkeypatch):
    pin_cpus(monkeypatch, 32)
    without = v2_request()
    with_workers = v2_request()
    with_workers["workers"] = 16
    compiled = compiler.compile_request(with_workers)
    assert compiled == compiler.compile_request(without)
    assert "workers" not in compiled["request"]
    assert compiled["request"] == v2_request()
    assert compiled["request_id"] == content_hash(compiled["request"])


def test_regression_v2_workers_bounded_by_usable_cpus(monkeypatch):
    pin_cpus(monkeypatch, 32)
    assert compile_regression_v2(regression_v2_request(workers=16)) == \
        compile_regression_v2(regression_v2_request())
    with pytest.raises(OpsError) as caught:
        compile_regression_v2(regression_v2_request(workers=33))
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.message == "stage-2 workers requires an integer from 1 through 32"


def test_regression_v2_workers_refuse_above_floor_on_8_cpus(monkeypatch):
    pin_cpus(monkeypatch, 8)
    with pytest.raises(OpsError) as caught:
        compile_regression_v2(regression_v2_request(workers=9))
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.message == "stage-2 workers requires an integer from 1 through 8"
