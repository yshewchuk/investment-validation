"""Pooled SIZE refit units: a real spawn byte-identity oracle against workers=1, plus fake-pool admission and failure ordering."""
import hashlib
import shutil
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore, canonical_json, content_hash
from engine.v2.ops.catalog import connect
from engine.v2.ops.errors import OpsError, fail
from experiments import magnitude_search_outer as outer
from experiments import size_comparison_run as comparison
from experiments import v2_magnitude_search_run as run
from experiments import worker_pool
from experiments.magnitude_search_records import read_record
from experiments.magnitude_search_refits import refit_units
from tests.v2.research.test_magnitude_search_selection_workers import _FakeExecutor, pool  # noqa: F401
from tests.v2.research.test_size_search_integration import build_parity_context

LIMITS = {"memory_bytes": 1, "cpu_seconds": 1, "wall_seconds": 1}
TIMING = {"score_seconds", "fit_seconds", "rss_delta_kib"}
EXACT = ("outer-terminal:", "outer-forecasts:", "outer-execution:", "outer-validation:", "outer-inputs:", "comparison-terminal:")


def _timing_key(key):
    return key in TIMING or any(part in key for part in ("elapsed", "rss", "timing", "duration"))


def _strip(value):
    if isinstance(value, dict):
        return {key: _strip(item) for key, item in value.items() if not _timing_key(key)}
    if isinstance(value, list):
        return [_strip(item) for item in value]
    return value


def _has_timing(value):
    if isinstance(value, dict):
        return any(_timing_key(key) or _has_timing(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_has_timing(item) for item in value)
    return False


def _copy(conn, store_root, dest):
    """Sqlite backup of the catalog plus a directory copy of the artifact store."""
    dest.mkdir()
    target = sqlite3.connect(dest / "catalog.sqlite")
    try:
        conn.backup(target)
    finally:
        target.close()
    shutil.copytree(store_root, dest / "store")
    return dest / "catalog.sqlite", dest / "store"


def _journal(paths, run_id):
    conn = connect(str(paths[0]), must_exist=True)
    try:
        store = ArtifactStore(paths[1])
        slots = [row[0] for row in conn.execute(
            "SELECT slot FROM magnitude_search_records WHERE run_id = ? ORDER BY slot", (run_id,))]
        return {slot: read_record(conn, store, run_id, slot) for slot in slots}
    finally:
        conn.close()


@pytest.mark.xdist_group("search_refit_workers")
@pytest.mark.test_timeout(1200)
def test_pooled_refits_match_serial_journal_and_report_bytes(tmp_path, monkeypatch):
    context, plan, generator, data = build_parity_context(tmp_path / "base", 1)
    try:
        conn, store, _, registration, request, ref = context
        limits = request["limits"]["child"]

        class Sentinel(Exception):
            pass

        def refuse(*args, **kwargs):
            raise Sentinel()
        monkeypatch.setattr(run, "execute_outer_fold", refuse)
        with pytest.raises(Sentinel):
            run.run_search(*context, limits=limits)
        monkeypatch.undo()
        base_slots = [row[0] for row in conn.execute(
            "SELECT slot FROM magnitude_search_records WHERE run_id = ?", (registration.run_id,))]
        assert "selection" in base_slots
        assert not [slot for slot in base_slots if slot.startswith(("outer-", "comparison-"))]

        serial_paths = _copy(conn, store.root, tmp_path / "serial")
        pooled_paths = _copy(conn, store.root, tmp_path / "pooled")
        calls = []
        original = worker_pool.ProcessPoolExecutor

        def spy(*args, **kwargs):
            calls.append(kwargs.get("max_workers"))
            return original(*args, **kwargs)
        monkeypatch.setattr(worker_pool, "ProcessPoolExecutor", spy)

        def run_copy(paths, workers):
            copy_conn = connect(str(paths[0]), must_exist=True)
            try:
                copy_store = ArtifactStore(paths[1])
                repository = Repository(copy_conn, copy_store, pin_snapshots=True)
                copy_request = {**request, "workers": workers}
                return run.run_search(copy_conn, copy_store, repository, registration, copy_request, ref, limits=limits)
            finally:
                copy_conn.close()

        serial_report = run_copy(serial_paths, 1)
        assert calls == []
        pooled_report = run_copy(pooled_paths, 2)
        assert calls and set(calls) == {2}
        assert canonical_json(serial_report) == canonical_json(pooled_report)

        serial_journal = _journal(serial_paths, registration.run_id)
        pooled_journal = _journal(pooled_paths, registration.run_id)
        assert serial_journal.keys() == pooled_journal.keys()
        checked = [slot for slot in serial_journal if slot.startswith(("outer-", "comparison-"))]
        assert any(slot.startswith("outer-terminal:") for slot in checked)
        for slot in checked:
            assert canonical_json(_strip(serial_journal[slot])) == canonical_json(_strip(pooled_journal[slot])), slot
            if slot.startswith(EXACT) and not _has_timing(serial_journal[slot]):
                assert serial_journal[slot] == pooled_journal[slot], slot
        expected_units = sum(len(refit_units(plan, item)) for item in serial_journal["selection"]["selections"])
        assert sum(slot.startswith("outer-terminal:") for slot in pooled_journal) == expected_units
    finally:
        conn.close()
        try:
            next(generator)
        except StopIteration:
            pass


def _selection():
    return {"selections": [{"outer_year": "2024", "selected_candidate_id": "overall",
                            "winners": {}, "distinct_winner_ids": ["overall", "rmse"]}],
            "prospective_candidate_id": "overall"}


def _plan(folds=("2024",)):
    return {"plan_id": "plan", "request": {"limits": {"child": LIMITS}},
            "selection": {"winner_rules": ["overall", "rmse", "mae"]},
            "candidates": [{"candidate_id": value} for value in ("overall", "rmse", "extra")],
            "folds": [{"outer": {"year": year}} for year in folds]}


def test_refit_pooled_unit_refuses_a_selection_mismatch_before_any_write(monkeypatch):
    stored = _selection()
    for records, selection_id in (({"selection": None}, "any"), ({"selection": stored}, "parent-id")):
        admitted = Mock()
        monkeypatch.setattr(outer, "validate_execution_limits", lambda limits: None)
        monkeypatch.setattr(outer, "require_current", lambda *args: None)
        monkeypatch.setattr(outer, "read_search_plan", lambda *args: _plan())
        monkeypatch.setattr(outer, "read_record", lambda conn, store, run_id, slot: records.get(slot))
        monkeypatch.setattr(outer, "_execute_admitted", admitted)
        with pytest.raises(OpsError) as caught:
            outer.refit_pooled_unit(None, None, None, Mock(run_id="run"), {}, None, "2024", "rmse",
                                    selection_id, limits=LIMITS)
        assert caught.value.problem == fail("EXPERIMENT_IDENTITY_CONFLICT",
                                            "refit selection differs from the parent's verified freeze").problem
        admitted.assert_not_called()


def test_refit_pooled_unit_refuses_a_candidate_outside_the_refit_units(monkeypatch):
    stored = _selection()
    admitted = Mock()
    monkeypatch.setattr(outer, "validate_execution_limits", lambda limits: None)
    monkeypatch.setattr(outer, "require_current", lambda *args: None)
    monkeypatch.setattr(outer, "read_search_plan", lambda *args: _plan())
    monkeypatch.setattr(outer, "read_record", lambda conn, store, run_id, slot: stored if slot == "selection" else None)
    monkeypatch.setattr(outer, "_execute_admitted", admitted)
    with pytest.raises(OpsError) as caught:
        outer.refit_pooled_unit(None, None, None, Mock(run_id="run"), {}, None, "2024", "extra",
                                content_hash(stored), limits=LIMITS)
    assert (caught.value.problem.code, caught.value.problem.message) == (
        "INVALID_EXPERIMENT_SPEC", "refit unit is outside the sealed selection")
    admitted.assert_not_called()


def test_refit_pooled_unit_refuses_an_unknown_year_or_a_missing_candidate(monkeypatch):
    admitted = Mock()
    monkeypatch.setattr(outer, "validate_execution_limits", lambda limits: None)
    monkeypatch.setattr(outer, "require_current", lambda *args: None)
    monkeypatch.setattr(outer, "read_search_plan", lambda *args: _plan())
    monkeypatch.setattr(outer, "_execute_admitted", admitted)
    cases = (("2025", "rmse", "outer fold is outside the sealed search plan"),
             ("2024", None, "refit unit is outside the sealed selection"))
    for year, candidate_id, message in cases:
        with pytest.raises(OpsError) as caught:
            outer.refit_pooled_unit(None, None, None, Mock(run_id="run"), {}, None, year, candidate_id, "any",
                                    limits=LIMITS)
        assert (caught.value.problem.code, caught.value.problem.message) == ("INVALID_EXPERIMENT_SPEC", message)
    admitted.assert_not_called()


@pytest.mark.parametrize("schema, expected", [
    ("native_experiment_registration.v1.7", ["2024", "2025"]),
    ("native_experiment_registration.v1.5", []),
])
def test_admit_pooled_refits_compares_each_requested_fold_once_in_plan_order(monkeypatch, schema, expected):
    selection = {"plan_id": "plan", "selections": [], "prospective_candidate_id": "overall"}
    compared = []
    registration = Mock(run_id="run", document={"schema_version": schema,
                                                "magnitude_execution": {"evaluation_labels_before": "2025-01-01"}})
    plan = _plan(folds=("2024", "2025", "2026"))
    monkeypatch.setattr(outer, "validate_execution_limits", lambda limits: None)
    monkeypatch.setattr(outer, "require_current", lambda *args: None)
    monkeypatch.setattr(outer, "read_search_plan", lambda *args: plan)
    monkeypatch.setattr(outer, "SearchTrials", lambda *args: object())
    monkeypatch.setattr(outer, "_native_selection", lambda *args: selection)
    monkeypatch.setattr(outer, "diagnostic_keys", lambda document: ())
    monkeypatch.setattr(comparison, "execute",
                        lambda conn, store, repository, reg, plan, fold, **kwargs: compared.append(
                            (fold["year"], fold["evaluation_labels_before"], kwargs["replay_only"])))
    result = outer.admit_pooled_refits(None, None, None, registration, {}, None, ["2025", "2024", "2025"], limits=LIMITS)
    assert [year for year, _, _ in compared] == expected
    assert all(label == "2025-01-01" and replay is False for _, label, replay in compared)
    assert result == "sha256:" + hashlib.sha256(
        b'{"plan_id":"plan","prospective_candidate_id":"overall","selections":[]}').hexdigest()


def _refit_args(fresh, workers, limits):
    return dict(conn=None, store=SimpleNamespace(root="root"), repository=None,
                registration=Mock(run_id="run"), request={"limits": {"parent": {"memory_bytes": 8}}},
                plan_ref=None, trials=None, fresh=fresh, workers=workers, cpus=[0, 1],
                conn_path="db", limits=limits)


FRESH = [("2024", "a"), ("2024", "b"), ("2025", "c"), ("2025", "d")]


def test_refit_pool_raises_the_first_failing_unit_in_submission_order_and_aborts(monkeypatch, pool):
    monkeypatch.setattr(run, "admit_pooled_refits", lambda *args, **kwargs: "sel")
    monkeypatch.setattr(run, "release_parent_caches", lambda *args: None)
    receipts = {("2024", "b"): run._worker_problem(fail("EXPERIMENT_IDENTITY_CONFLICT", "first")),
                ("2025", "d"): run._worker_problem(fail("EXPERIMENT_VARIANT_FAILED", "later"))}

    def task(item):
        pair = item[0]
        return receipts.get(pair, ("ok", (pair[0], pair[1], False)))
    monkeypatch.setattr(run, "_parallel_refit_task", task)
    with pytest.raises(OpsError) as caught:
        run._refit_pool(**_refit_args(FRESH, 2, {"memory_bytes": 1}))
    assert caught.value.problem == fail("EXPERIMENT_IDENTITY_CONFLICT", "first").problem
    assert len(pool) == 1 and pool[0] is _FakeExecutor.instances[-1]


def test_refit_pool_logs_failed_units_in_unit_order(monkeypatch, pool):
    monkeypatch.setattr(run, "admit_pooled_refits", lambda *args, **kwargs: "sel")
    monkeypatch.setattr(run, "release_parent_caches", lambda *args: None)
    lines = []
    monkeypatch.setattr(run, "decision", lambda name, message: lines.append((name, message)))
    monkeypatch.setattr(run, "_parallel_refit_task",
                        lambda item: ("ok", (item[0][0], item[0][1], item[0][1] in ("b", "d"))))
    run._refit_pool(**_refit_args(FRESH, 2, {"memory_bytes": 1}))
    assert lines == [("search refit failed", "b year=2024"), ("search refit failed", "d year=2025")]


def test_refit_pool_refuses_worker_memory_above_the_parent_cap_before_any_executor(monkeypatch, pool):
    monkeypatch.setattr(run, "admit_pooled_refits", lambda *args, **kwargs: "sel")
    monkeypatch.setattr(run, "release_parent_caches", lambda *args: None)
    args = _refit_args(FRESH, 2, {"memory_bytes": 2})
    args["request"] = {"limits": {"parent": {"memory_bytes": 3}}}
    with pytest.raises(OpsError) as caught:
        run._refit_pool(**args)
    assert caught.value.problem == fail("INVALID_EXPERIMENT_SPEC", "worker memory bound exceeds the caller cap").problem
    assert _FakeExecutor.instances == []


def _refit_task(monkeypatch, unit_result):
    trials = SimpleNamespace(repository=None, request={}, plan_ref=None, registration=Mock(run_id="run"))
    monkeypatch.setattr(run, "_PARALLEL", (None, None, trials, None, None))
    monkeypatch.setattr(run.os, "sched_setaffinity", lambda *args: None)
    monkeypatch.setattr(run, "refit_pooled_unit", unit_result)
    return (("2024", "a"), 0, "sel", LIMITS)


def test_parallel_refit_task_reports_whether_the_unit_failed(monkeypatch):
    task = _refit_task(monkeypatch, lambda *args, **kwargs: {"status": "failed"})
    assert run._parallel_refit_task(task) == ("ok", ("2024", "a", True))
    monkeypatch.setattr(run, "refit_pooled_unit", lambda *args, **kwargs: {"status": "succeeded"})
    assert run._parallel_refit_task(task) == ("ok", ("2024", "a", False))


def test_parallel_refit_task_receipt_reraises_the_worker_problem(monkeypatch):
    def boom(*args, **kwargs):
        raise fail("EXPERIMENT_VARIANT_FAILED", "boom")
    task = _refit_task(monkeypatch, boom)
    receipt = run._parallel_refit_task(task)
    with pytest.raises(OpsError) as caught:
        run._verified_payload(receipt)
    assert caught.value.problem == fail("EXPERIMENT_VARIANT_FAILED", "boom").problem
