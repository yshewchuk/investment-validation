"""Generic worker-pool helper: order, in-process mode, admission refusals, failures, and progress."""
import functools
import multiprocessing
import os
import time

import pytest

from engine.v2.ops.errors import OpsError, fail
from engine.v2.research.progress import Progress
from experiments import worker_pool

EVENTS = []


def _square(x):
    return x * x


def _double(x):
    return x * 2


def _plus_one(result):
    return result + 1


def _traced_pid_square(x):
    EVENTS.append(("task", x))
    return (os.getpid(), x * x)


def _record_init(tag):
    EVENTS.append(("init", tag))


def _wait_for_marker(item):
    name, marker = item
    if name == "first":
        deadline = time.monotonic() + 30
        while not os.path.exists(marker):
            if time.monotonic() > deadline:
                raise RuntimeError("marker never created")
            time.sleep(0.01)
        return name
    with open(marker, "w"):
        pass
    return name


def _fail_on_bad(item):
    if item == "bad":
        raise ValueError("bad item")
    return item


def _die_on_marker(item):
    if item == "die":
        os._exit(3)
    return item


TAG = None


def _set_tag(tag):
    global TAG
    TAG = tag


def _tagged_item(item):
    return (TAG, item)


def _fail_in_order(item):
    name, marker = item
    if name == "first":
        _wait_for_marker(item)
        raise ValueError("earlier")
    with open(marker, "w"):
        pass
    raise ValueError("later")


def _no_pool(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a pool was constructed")
    monkeypatch.setattr(worker_pool, "ProcessPoolExecutor", boom)


def test_results_keep_submission_order_when_completion_is_reversed(tmp_path):
    marker = str(tmp_path / "second-done")
    items = [("first", marker), ("second", marker)]
    results = list(worker_pool.ordered_map(_wait_for_marker, items, workers=2, worker_memory_bytes=1,
                                           memory_cap_bytes=8, name="order"))
    assert results == ["first", "second"]


def test_pooled_initializer_seeds_every_worker():
    results = list(worker_pool.ordered_map(_tagged_item, [1, 2, 3], workers=2, worker_memory_bytes=1,
                                           memory_cap_bytes=8, name="seeded", initializer=_set_tag,
                                           initargs=("seeded",)))
    assert results == [("seeded", 1), ("seeded", 2), ("seeded", 3)]


def test_check_runs_in_parent_for_unpicklable_closure():
    def check(result):
        return (os.getpid(), result)
    results = list(worker_pool.ordered_map(_square, [1, 2], workers=2, worker_memory_bytes=1,
                                           memory_cap_bytes=8, name="parent-check", check=check))
    assert results == [(os.getpid(), 1), (os.getpid(), 4)]


def test_one_worker_runs_in_process_after_one_initializer_call(monkeypatch):
    _no_pool(monkeypatch)
    EVENTS.clear()
    results = list(worker_pool.ordered_map(_traced_pid_square, [2, 3], workers=1, worker_memory_bytes=1,
                                           memory_cap_bytes=8, name="serial", initializer=_record_init,
                                           initargs=("tag",)))
    assert results == [(os.getpid(), 4), (os.getpid(), 9)]
    assert EVENTS == [("init", "tag"), ("task", 2), ("task", 3)]


@pytest.mark.parametrize("workers", [1, 2])
def test_check_output_is_the_same_serial_and_pooled(workers):
    results = list(worker_pool.ordered_map(_double, [1, 2, 3], workers=workers, worker_memory_bytes=1,
                                           memory_cap_bytes=8, name="checked", check=_plus_one))
    assert results == [3, 5, 7]


def test_memory_bound_is_refused_at_call_time_before_any_work(monkeypatch, capsys):
    _no_pool(monkeypatch)
    calls = []
    with pytest.raises(OpsError) as caught:
        worker_pool.ordered_map(_square, [1, 2], workers=3, worker_memory_bytes=10, memory_cap_bytes=29,
                                name="refused", initializer=lambda *args: calls.append(args))
    assert caught.value.problem == fail("INVALID_EXPERIMENT_SPEC", "worker memory bound exceeds the caller cap").problem
    assert calls == []
    assert "workers=3" in capsys.readouterr().err


@pytest.mark.parametrize("workers", [1, 2])
def test_items_are_consumed_lazily(workers):
    pulled = []

    def gen():
        for value in range(20):
            pulled.append(value)
            yield value

    results = worker_pool.ordered_map(_square, gen(), total=20, workers=workers, worker_memory_bytes=1,
                                      memory_cap_bytes=8, name="lazy")
    assert pulled == []
    assert next(results) == 0
    assert len(pulled) == (2 if workers == 1 else 5)
    assert list(results) == [1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225, 256, 289, 324, 361]


def test_unsized_items_without_total_are_refused_at_call_time(monkeypatch):
    _no_pool(monkeypatch)
    pulled = []

    def gen():
        for value in range(3):
            pulled.append(value)
            yield value

    with pytest.raises(OpsError) as caught:
        worker_pool.ordered_map(_square, gen(), workers=2, worker_memory_bytes=1, memory_cap_bytes=8,
                                name="unsized")
    assert caught.value.problem == fail("INVALID_EXPERIMENT_SPEC", "worker pool item count is required").problem
    assert pulled == []


@pytest.mark.parametrize("total", [-1, True, 1.5, "3"])
def test_invalid_total_is_refused_at_call_time(monkeypatch, total):
    _no_pool(monkeypatch)
    with pytest.raises(OpsError) as caught:
        worker_pool.ordered_map(_square, [1, 2, 3], total=total, workers=2, worker_memory_bytes=1,
                                memory_cap_bytes=8, name="bad-total")
    assert caught.value.problem == fail("INVALID_EXPERIMENT_SPEC", "worker pool item count is required").problem


def test_memory_bound_equal_to_cap_is_admitted():
    results = list(worker_pool.ordered_map(_square, [1, 2], workers=3, worker_memory_bytes=10,
                                           memory_cap_bytes=30, name="admitted"))
    assert results == [1, 4]


@pytest.mark.parametrize("setting", ["workers", "worker_memory_bytes", "memory_cap_bytes"])
@pytest.mark.parametrize("value", [0, True, 1.5, None])
def test_invalid_settings_are_refused_at_call_time(monkeypatch, setting, value):
    _no_pool(monkeypatch)
    settings = {"workers": 2, "worker_memory_bytes": 1, "memory_cap_bytes": 8, setting: value}
    with pytest.raises(OpsError) as caught:
        worker_pool.ordered_map(_square, [1], name="invalid", **settings)
    assert caught.value.problem == fail("INVALID_EXPERIMENT_SPEC", "worker pool settings are invalid").problem


def test_invalid_setting_wins_over_too_small_cap(monkeypatch):
    _no_pool(monkeypatch)
    with pytest.raises(OpsError) as caught:
        worker_pool.ordered_map(_square, [1], workers=3, worker_memory_bytes=10, memory_cap_bytes=0, name="invalid")
    assert caught.value.problem == fail("INVALID_EXPERIMENT_SPEC", "worker pool settings are invalid").problem


def test_worker_exception_raises_at_its_position_and_leaves_no_children():
    results = worker_pool.ordered_map(_fail_on_bad, ["a", "b", "bad", "c"], workers=2, worker_memory_bytes=1,
                                      memory_cap_bytes=8, name="failing")
    assert next(results) == "a"
    assert next(results) == "b"
    with pytest.raises(ValueError, match="^bad item$"):
        next(results)
    assert multiprocessing.active_children() == []


def test_earliest_failure_in_submission_order_wins_in_a_real_pool(tmp_path):
    marker = str(tmp_path / "later-raised")
    results = worker_pool.ordered_map(_fail_in_order, [("first", marker), ("second", marker)], workers=2,
                                      worker_memory_bytes=1, memory_cap_bytes=8, name="earliest")
    with pytest.raises(ValueError, match="^earlier$"):
        list(results)
    assert multiprocessing.active_children() == []


def test_in_process_exception_propagates_at_its_position(monkeypatch, capsys):
    _no_pool(monkeypatch)
    results = worker_pool.ordered_map(_fail_on_bad, ["a", "bad", "c"], workers=1, worker_memory_bytes=1,
                                      memory_cap_bytes=8, name="serial-failing")
    assert next(results) == "a"
    with pytest.raises(ValueError, match="^bad item$"):
        next(results)
    assert "[serial-failing] failed after" in capsys.readouterr().err


def test_dead_worker_is_resource_unavailable_and_leaves_no_children():
    with pytest.raises(OpsError) as caught:
        list(worker_pool.ordered_map(_die_on_marker, ["ok", "die"], workers=2, worker_memory_bytes=1,
                                     memory_cap_bytes=8, name="crashing"))
    assert caught.value.problem == fail("RESOURCE_UNAVAILABLE", "worker process exited unexpectedly").problem
    assert multiprocessing.active_children() == []


def test_close_after_first_result_leaves_no_children():
    results = worker_pool.ordered_map(_square, [1, 2, 3, 4], workers=2, worker_memory_bytes=1,
                                      memory_cap_bytes=8, name="closed")
    assert next(results) == 1
    results.close()
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("workers", [1, 2])
def test_taking_exactly_len_items_leaves_no_children_without_another_next(workers, capsys):
    results = worker_pool.ordered_map(_square, [1, 2, 3], workers=workers, worker_memory_bytes=1,
                                      memory_cap_bytes=8, name="exact")
    assert next(results) == 1
    assert next(results) == 4
    assert next(results) == 9
    assert multiprocessing.active_children() == []
    captured = capsys.readouterr()
    assert "[exact] done in " in captured.err
    assert "[exact] failed" not in captured.err
    results.close()
    assert "failed" not in capsys.readouterr().err


def test_stage_and_progress_lines_go_to_stderr_only(monkeypatch, capsys):
    monkeypatch.setattr(worker_pool, "Progress", functools.partial(Progress, min_interval=0))
    results = list(worker_pool.ordered_map(_square, [2, 3], workers=1, worker_memory_bytes=1,
                                           memory_cap_bytes=8, name="metered"))
    assert results == [4, 9]
    captured = capsys.readouterr()
    for line in ("[metered] start", "1/2", "2/2", "ETA", "/s", "[metered] done"):
        assert line in captured.err
    assert "[metered] done in " in captured.err
    assert "peak RSS" in captured.err
    assert captured.out == ""
