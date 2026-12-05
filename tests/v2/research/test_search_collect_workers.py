"""Pooled outer collect: a real spawn oracle against workers=1, admission refusals, selection mismatch and failure ordering on fakes."""
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine.v2.foundation import canonical_json, content_hash
from engine.v2.ops.errors import OpsError, fail
from experiments import magnitude_search_outer as outer
from experiments import v2_magnitude_search_run as run
from experiments import worker_pool
from tests.v2.research.test_magnitude_search_selection_workers import _FakeExecutor, pool  # noqa: F401
from tests.v2.research.test_search_refit_workers import LIMITS, _plan, _selection
from tests.v2.research.test_size_search_integration import build_parity_context


@pytest.mark.xdist_group("search_refit_workers")
@pytest.mark.test_timeout(1200)
def test_pooled_collect_matches_serial_report_and_callbacks_without_writes(tmp_path, monkeypatch):
    context, plan, generator, data = build_parity_context(tmp_path / "base", 1)
    try:
        conn, store, repository, registration, request, ref = context
        limits = request["limits"]["child"]
        run.run_search(*context, limits=limits, collect_results=False)

        calls = []
        original = worker_pool.ProcessPoolExecutor

        def spy(*args, **kwargs):
            calls.append(kwargs.get("max_workers"))
            return original(*args, **kwargs)
        monkeypatch.setattr(worker_pool, "ProcessPoolExecutor", spy)

        def collect(workers, stored):
            records = []

            def callback(fold, inputs):
                records.append(canonical_json([fold, inputs]))
            changes = conn.total_changes
            rows = conn.execute("SELECT COUNT(*) FROM magnitude_search_records").fetchone()[0]
            report = outer.collect_outer_results(conn, store, repository, registration, {**request, "workers": workers}, ref,
                                                 input_callback=callback, stored_selection=stored)
            assert conn.total_changes == changes
            assert conn.execute("SELECT COUNT(*) FROM magnitude_search_records").fetchone()[0] == rows
            return report, records

        for stored in (False, True):
            calls.clear()
            serial, serial_records = collect(1, stored)
            assert calls == []
            pooled, pooled_records = collect(2, stored)
            assert calls and set(calls) == {2}
            assert canonical_json(serial) == canonical_json(pooled)
            assert serial_records and serial_records == pooled_records

        # Admission refusals run before any frozen-selection check or replay; no pool may be constructed.
        calls.clear()
        sealed = outer.read_search_plan(conn, store, registration, request, ref)
        monkeypatch.setattr(outer, "read_search_plan", lambda *args: sealed)
        small_parent = {**request, "workers": 2, "limits": {**request["limits"], "parent": {"memory_bytes": 1}}}
        with pytest.raises(OpsError) as caught:
            outer.collect_outer_results(conn, store, repository, registration, small_parent, ref)
        assert caught.value.problem.code == "INVALID_EXPERIMENT_SPEC"
        assert caught.value.problem.message == "search worker count exceeds CPU or memory bounds"
        for bad in (0, "2"):
            with pytest.raises(OpsError) as caught:
                outer.collect_outer_results(conn, store, repository, registration, {**request, "workers": bad}, ref)
            assert caught.value.problem.code == "INVALID_EXPERIMENT_SPEC"
            assert caught.value.problem.message.startswith("stage-2 workers requires an integer")
        assert calls == []

        # Read-only oracle: the collect worker startup opens the catalog read-only, with the same initargs replay_pool uses.
        monkeypatch.setattr(run, "_PARALLEL", None)
        monkeypatch.setattr(run.signal, "signal", lambda *args: None)
        monkeypatch.setattr(run, "start_rss_watchdog", lambda *args, **kwargs: (lambda: None))
        collect_request = {key: value for key, value in request.items() if key != "workers"}
        database_path = conn.execute("PRAGMA database_list").fetchone()[2]
        run._init_trial_worker(database_path, str(store.root), registration.run_id, collect_request, ref,
                               2 ** 40, False, True)
        assert isinstance(run._PARALLEL, tuple)
        try:
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                run._PARALLEL[0].execute("CREATE TABLE collect_readonly_probe(x)")
        finally:
            run._PARALLEL[0].close()
    finally:
        conn.close()
        try:
            next(generator)
        except StopIteration:
            pass


def test_replay_pooled_unit_refuses_a_selection_mismatch_before_any_replay(monkeypatch):
    admitted = Mock()
    monkeypatch.setattr(outer, "validate_execution_limits", lambda limits: None)
    monkeypatch.setattr(outer, "require_current", lambda *args: None)
    monkeypatch.setattr(outer, "read_search_plan", lambda *args: _plan())
    monkeypatch.setattr(outer, "read_record", lambda conn, store, run_id, slot: _selection() if slot == "selection" else None)
    monkeypatch.setattr(outer, "_execute_admitted", admitted)
    with pytest.raises(OpsError) as caught:
        outer.replay_pooled_unit(None, None, None, Mock(run_id="run"), {}, None, "2024", "rmse", "parent-id",
                                 limits=LIMITS, want_inputs=True)
    assert caught.value.problem == fail("EXPERIMENT_IDENTITY_CONFLICT",
                                        "refit selection differs from the parent's verified freeze").problem
    admitted.assert_not_called()


def test_replay_pooled_unit_returns_the_callback_payload_only_when_wanted(monkeypatch):
    def replay(conn, store, repository, registration, plan, fold, selection, limits, *, replay_only, candidate_id, input_callback):
        assert replay_only is True
        if input_callback is not None:
            input_callback(fold, "inputs")
        return "outcome"
    monkeypatch.setattr(outer, "validate_execution_limits", lambda limits: None)
    monkeypatch.setattr(outer, "require_current", lambda *args: None)
    monkeypatch.setattr(outer, "read_search_plan", lambda *args: _plan())
    monkeypatch.setattr(outer, "read_record", lambda conn, store, run_id, slot: _selection() if slot == "selection" else None)
    monkeypatch.setattr(outer, "_execute_admitted", replay)
    selection_id = content_hash(_selection())
    args = (None, None, None, Mock(run_id="run"), {}, None, "2024", "rmse", selection_id)
    assert outer.replay_pooled_unit(*args, limits=LIMITS, want_inputs=True) == ("outcome", ({"year": "2024"}, "inputs"))
    assert outer.replay_pooled_unit(*args, limits=LIMITS, want_inputs=False) == ("outcome", None)


def test_replay_pool_raises_the_earliest_failing_unit_and_calls_back_only_before_it(monkeypatch, pool):
    monkeypatch.setattr(run, "release_parent_caches", lambda *args: None)
    receipts = {("2024", "b"): run._worker_problem(fail("EXPERIMENT_IDENTITY_CONFLICT", "first")),
                ("2025", "d"): run._worker_problem(fail("EXPERIMENT_VARIANT_FAILED", "later"))}

    def task(item):
        pair = item[0]
        return receipts.get(pair, ("ok", (f"outcome-{pair[1]}", ({"year": pair[0]}, pair[1]))))
    monkeypatch.setattr(run, "_parallel_replay_task", task)
    seen = []
    pending = [({"year": year}, LIMITS, unit) for year, unit in (("2024", "a"), ("2024", "b"), ("2025", "c"), ("2025", "d"))]
    with pytest.raises(OpsError) as caught:
        run.replay_pool(SimpleNamespace(root="root"), Mock(run_id="run"), {"limits": {"parent": {"memory_bytes": 8}}},
                        None, pending, [True] * 4, "sel", ([0, 1], "db", LIMITS),
                        lambda fold, inputs: seen.append(inputs), 2)
    assert caught.value.problem == fail("EXPERIMENT_IDENTITY_CONFLICT", "first").problem
    assert seen == ["a"]
    assert len(pool) == 1 and pool[0] is _FakeExecutor.instances[-1]


def test_replay_pool_tears_down_its_pool_when_the_callback_raises(monkeypatch, pool):
    monkeypatch.setattr(run, "release_parent_caches", lambda *args: None)

    def task(item):
        pair = item[0]
        return ("ok", (f"outcome-{pair[1]}", ({"year": pair[0]}, pair[1])))
    monkeypatch.setattr(run, "_parallel_replay_task", task)

    class CallbackBoom(Exception):
        pass

    def callback(fold, inputs):
        raise CallbackBoom(inputs)
    pending = [({"year": year}, LIMITS, unit) for year, unit in (("2024", "a"), ("2024", "b"))]
    with pytest.raises(CallbackBoom) as caught:
        run.replay_pool(SimpleNamespace(root="root"), Mock(run_id="run"), {"limits": {"parent": {"memory_bytes": 8}}},
                        None, pending, [True] * 2, "sel", ([0, 1], "db", LIMITS), callback, 2)
    # Torn down while the exception and its traceback (which references replay_pool's frame) are still alive.
    assert caught.value.args == ("a",)
    assert len(pool) == 1 and pool[0] is _FakeExecutor.instances[-1]
    assert pool[0].shut
