"""Serial/parallel SIZE selection verification: equivalence, earliest failure, and pool orchestration; per-worker memory is one stored cohort plus one record under limits["memory_bytes"] (the child watchdog bound), and the parent holds at most 2*workers records in its window (not measured)."""
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import pytest

from engine.v2.foundation import ArtifactStore, SystemClock, canonical_json, content_hash
from engine.v2.ops.catalog import connect
from engine.v2.ops.errors import OpsError, fail
from experiments import magnitude_search_trials as trials
from experiments import v2_magnitude_search_run as run
from experiments import worker_pool
from tests.v2.research.test_magnitude_search_trial_integrity import forge_complete, native_inputs


def _journal(tmp_path, name, monkeypatch):
    conn = connect(tmp_path / f"{name}.sqlite")
    conn.execute("CREATE TABLE experiment_runs(run_id TEXT PRIMARY KEY) STRICT")
    conn.execute("INSERT INTO experiment_runs VALUES ('run')")
    store = ArtifactStore(tmp_path / name)
    plan = {"plan_id": "plan", "horizons": [5, 3, 1], "candidates": [
        {"candidate_id": key, "recipe": {}} for key in ("z-last", "m-mid", "a-first")], "folds": [{
        "outer": {"year": "2024"}, "inner": [{"year": "2023", "evaluation_event_ids": ["event"],
        "evaluation_labels_before": "2024-01-01"}]}]}
    recorder = trials.SearchTrials(conn, store, None, SimpleNamespace(run_id="run", document={}), {}, None)
    monkeypatch.setattr(recorder, "_binding", lambda: (plan, {"plan_id": "plan"}))
    monkeypatch.setattr(recorder, "_inputs", lambda inner: native_inputs())
    recorder.seal(clock=SystemClock())
    return SimpleNamespace(conn=conn, store=store, recorder=recorder, plan=plan)


def _first_use(plan):
    return [(outer["outer"]["year"], inner["year"], candidate["candidate_id"])
            for outer in plan["folds"] for candidate in plan["candidates"] for inner in outer["inner"]]


def _stub(recorder, plan, asked, reached=None, closed=None):
    """A verify callable whose generator reads each trial lazily with the serial verifier."""
    def items(order):
        try:
            for args in order:
                if reached is not None:
                    reached.append(args)
                _, record = recorder._terminal(plan, *args)
                yield record, content_hash(record), len(canonical_json(record).encode("utf-8"))
        finally:
            if closed is not None:
                closed.append(True)

    def verify(order):
        asked.append(list(order))
        return items(order)
    return verify


def test_verified_freeze_matches_serial_bytes_and_asks_first_use_order(tmp_path, monkeypatch):
    serial = _journal(tmp_path, "serial", monkeypatch)
    parallel = _journal(tmp_path, "parallel", monkeypatch)
    forge_complete(serial)
    forge_complete(parallel)
    asked, closed = [], []
    expected = serial.recorder.freeze()
    actual = parallel.recorder.freeze(verify=_stub(parallel.recorder, parallel.plan, asked, closed=closed))
    assert asked == [_first_use(parallel.plan)]
    assert len(set(asked[0])) == len(asked[0]) == 3
    assert closed == [True]
    assert canonical_json(actual) == canonical_json(expected)
    assert content_hash(actual) == content_hash(expected)
    assert canonical_json(parallel.recorder._read("selection")) == canonical_json(expected)
    assert actual["prospective_candidate_id"] == "a-first"
    assert [item["candidate_id"] for item in actual["selections"][0]["scores"]] == ["z-last", "m-mid", "a-first"]
    for item in actual["attempts"]:
        stored = parallel.recorder._read("terminal:" + item["trial_id"])
        assert item["terminal_id"] == content_hash(stored)


def test_verified_freeze_raises_earliest_failure_and_closes_iterator(tmp_path, monkeypatch):
    journal = _journal(tmp_path, "journal", monkeypatch)
    mid = content_hash(["plan", "2024", "2023", "m-mid"])
    late = content_hash(["plan", "2024", "2023", "a-first"])
    append = journal.recorder._append

    def publish(slot, body, **kwargs):
        if slot == "terminal:" + mid:
            body = {**body, "metrics": {**body["metrics"], "rmse": 42}}  # evidence-chain failure at plan position 2
        if slot == "terminal:" + late:
            return None  # missing terminal at plan position 3: must never be raised
        return append(slot, body, **kwargs)
    monkeypatch.setattr(journal.recorder, "_append", publish)
    forge_complete(journal)
    expected = fail("EXPERIMENT_IDENTITY_CONFLICT", "search trial evidence chain differs").problem
    with pytest.raises(OpsError) as serial:
        journal.recorder.freeze()
    assert serial.value.problem == expected
    reached, closed = [], []
    asked = []
    with pytest.raises(OpsError) as caught:
        journal.recorder.freeze(verify=_stub(journal.recorder, journal.plan, asked, reached, closed))
    assert caught.value.problem == expected
    assert asked == [_first_use(journal.plan)]
    assert reached == [("2024", "2023", "z-last"), ("2024", "2023", "m-mid")]
    assert closed == [True]
    assert journal.recorder._read("selection") is None


class _FakeFuture(Future):
    def __init__(self, owner):
        super().__init__()
        self._owner = owner

    def result(self, timeout=None):
        self._owner.outstanding -= 1
        return super().result(timeout)


class _FakeExecutor:
    """Runs each submitted callable immediately; futures count as outstanding until their result is taken."""
    instances = []
    broken = False

    def __init__(self, *, max_workers, mp_context, initializer, initargs):
        self.max_workers, self.outstanding, self.peak = max_workers, 0, 0
        self.shut = False
        _FakeExecutor.instances.append(self)

    def submit(self, fn, *args):
        self.outstanding += 1
        self.peak = max(self.peak, self.outstanding)
        future = _FakeFuture(self)
        if self.broken:
            future.set_exception(BrokenProcessPool("gone"))
            return future
        try:
            future.set_result(fn(*args))
        except BaseException as error:
            future.set_exception(error)
        return future

    def terminate_workers(self):
        pass

    def shutdown(self, wait=True, cancel_futures=False):
        self.shut = True


class _BrokenExecutor(_FakeExecutor):
    broken = True


class _FakeTrials:
    def __init__(self, records, failures):
        self.records, self.failures, self.calls = records, failures, []

    def verified_terminal(self, plan, outer_year, inner_year, candidate_id):
        args = (outer_year, inner_year, candidate_id)
        self.calls.append(args)
        if args in self.failures:
            raise self.failures[args]
        record = self.records[args]
        return record, content_hash(record), len(canonical_json(record).encode("utf-8"))


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(_FakeExecutor, "instances", [])
    monkeypatch.setattr(worker_pool, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(run.os, "sched_setaffinity", lambda pid, mask: None)
    aborted = []
    original_abort = worker_pool.abort_executor

    def abort(executor):
        aborted.append(executor)
        original_abort(executor)
    monkeypatch.setattr(worker_pool, "abort_executor", abort)
    return aborted


def _payload(record):
    return (record, content_hash(record), len(canonical_json(record).encode("utf-8")))


def test_pool_yields_plan_order_with_bounded_window(monkeypatch, pool):
    order = [("2024", "2023", f"c{index}") for index in range(6)]
    records = {args: {"status": "succeeded", "index": index} for index, args in enumerate(order)}
    fake = _FakeTrials(records, {})
    monkeypatch.setattr(run, "_PARALLEL", (None, None, fake, None, {"plan_id": "plan"}))
    payloads = list(run._verify_pool(order, 2, [0, 1], ("initargs",), 1, 8))
    executor = _FakeExecutor.instances[-1]
    assert payloads == [_payload(records[args]) for args in order]
    assert fake.calls == order
    assert executor.max_workers == 2
    assert executor.peak == 2 * 2
    assert executor.shut and pool == []


def test_pool_raises_first_failing_receipt_in_plan_order_and_aborts(monkeypatch, pool):
    order = [("2024", "2023", f"c{index}") for index in range(6)]
    records = {args: {"status": "succeeded", "index": index} for index, args in enumerate(order)}
    failures = {order[2]: fail("EXPERIMENT_IDENTITY_CONFLICT", "first"),
                order[4]: fail("EXPERIMENT_VARIANT_FAILED", "later")}
    monkeypatch.setattr(run, "_PARALLEL", (None, None, _FakeTrials(records, failures), None, {"plan_id": "plan"}))
    generator = run._verify_pool(order, 2, [0], (), 1, 8)
    yielded = [next(generator), next(generator)]
    with pytest.raises(OpsError) as caught:
        next(generator)
    assert caught.value.problem == fail("EXPERIMENT_IDENTITY_CONFLICT", "first").problem
    assert yielded == [_payload(records[order[0]]), _payload(records[order[1]])]
    assert len(pool) == 1 and pool[0] is _FakeExecutor.instances[-1]


def test_pool_close_before_exhaustion_aborts_executor(monkeypatch, pool):
    order = [("2024", "2023", f"c{index}") for index in range(3)]
    records = {args: {"status": "succeeded", "index": index} for index, args in enumerate(order)}
    monkeypatch.setattr(run, "_PARALLEL", (None, None, _FakeTrials(records, {}), None, {"plan_id": "plan"}))
    generator = run._verify_pool(order, 2, [0], (), 1, 8)
    assert next(generator) == _payload(records[order[0]])
    generator.close()
    assert len(pool) == 1 and pool[0] is _FakeExecutor.instances[-1]


def test_pool_worker_crash_is_resource_unavailable_and_aborts(monkeypatch, pool):
    monkeypatch.setattr(worker_pool, "ProcessPoolExecutor", _BrokenExecutor)
    order = [("2024", "2023", "c0")]
    monkeypatch.setattr(run, "_PARALLEL", (None, None, _FakeTrials({}, {}), None, {"plan_id": "plan"}))
    with pytest.raises(OpsError) as caught:
        list(run._verify_pool(order, 2, [0], (), 1, 8))
    assert caught.value.problem == fail("RESOURCE_UNAVAILABLE", "search worker process exited unexpectedly").problem
    assert caught.value.problem.code == "RESOURCE_UNAVAILABLE"
    assert len(pool) == 1


def test_freeze_through_shared_pool_matches_serial_selection_bytes(tmp_path, monkeypatch, pool):
    serial = _journal(tmp_path, "serial", monkeypatch)
    pooled = _journal(tmp_path, "pooled", monkeypatch)
    forge_complete(serial)
    forge_complete(pooled)
    expected = serial.recorder.freeze()
    monkeypatch.setattr(run, "_PARALLEL", (None, None, pooled.recorder, None, pooled.plan))
    actual = pooled.recorder.freeze(verify=lambda order: run._verify_pool(order, 2, [0], (), 1, 8))
    assert canonical_json(actual) == canonical_json(expected)
    assert canonical_json(serial.recorder._read("selection")) == canonical_json(pooled.recorder._read("selection"))
    assert len(_FakeExecutor.instances) == 1
    assert _FakeExecutor.instances[0].shut
    assert pool == []


def test_verify_only_pool_branch_rejects_limits_differing_from_sealed_request(monkeypatch):
    monkeypatch.setattr(run, "validate_workers", lambda request: 2)
    monkeypatch.setattr(run, "validate_execution_limits", lambda limits: None)
    monkeypatch.setattr(run, "_admit_driver", lambda *args: {"folds": []})
    monkeypatch.setattr(run, "SearchTrials", lambda *args: SimpleNamespace(_memo=None))
    monkeypatch.setattr(run, "log_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(run, "_roster", lambda plan: [])
    monkeypatch.setattr(run, "possible_slots", lambda plan: [])
    monkeypatch.setattr(run, "_parallel_preflight", lambda conn, request, limits, workers: (1, None))
    monkeypatch.setattr(run, "_plan_bound", lambda plan_ref: None)
    request = {"limits": {"child": {"memory_bytes": 1}}}
    with pytest.raises(OpsError) as caught:
        run._run_search(None, None, None, None, request, None, limits={"memory_bytes": 2})
    assert caught.value.problem == fail("INVALID_EXPERIMENT_SPEC", "v2 trial limits differ from sealed request").problem
