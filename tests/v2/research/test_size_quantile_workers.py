"""EXP-190 Stage A worker pool: pooled runs (workers > 1) write the same bytes as the serial path (workers=1). The
walk's pooled fits are checked on real fits, since spawned workers cannot see monkeypatches. The full Stage A
byte-identity check lives in test_size_quantile_stage_a.py. CRPS scoring matches frame for frame, a worker's
ValueError is raised in the parent, a worker over its memory bound refuses, admission refuses before any input is
read, and the no-fit guard stops the pool before it exists. Fixtures come from the walk, calibration, run and
Stage A tests."""
import multiprocessing
import os
import time

import numpy as np
import pandas as pd
import pytest

from engine.v2.models.no_fit import RuntimeFitForbidden, no_fit_guard
from engine.v2.models.training.magnitude_ridge_hgb import fit_regression_predictions
from engine.v2.ops.errors import OpsError
from experiments import size_quantile_calibration as calib
from experiments import size_quantile_fits as fits
from experiments import size_quantile_pool as quantile_pool
from experiments import size_quantile_run as run_mod
from experiments import size_quantile_stage_a as stage_a
from experiments import size_quantile_walk as walk
from experiments import worker_pool
from experiments.size_quantile_pool import Pool
from tests.v2.research import test_size_quantile_calibration as ct
from tests.v2.research import test_size_quantile_run as rt
from tests.v2.research import test_size_quantile_walk as wt

POOL = Pool(workers=3, worker_memory_bytes=2**30)
POOL2 = Pool(workers=2, worker_memory_bytes=2**30)


def _pid(_):
    return os.getpid()


def _available(end):
    return (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _label_reader(monkeypatch):
    """Real fits, fake labels: the parent reads the walk's labels, so only that read is patched."""
    ends = {e: end for e, _, _, end in wt.EVENTS}

    def read_labels(sealed, event_ids, labels_before):
        return pd.DataFrame({"event_id": list(event_ids), "absolute_move_pct": [wt.LABEL[e] for e in event_ids],
                             "target_available_on": [_available(ends[e]) for e in event_ids]})

    monkeypatch.setattr(walk, "training_labels", read_labels)


def test_pooled_walk_writes_the_same_bytes_as_the_serial_oracle(monkeypatch, tmp_path, capsys):
    _label_reader(monkeypatch)
    sealed = wt._sealed()
    serial, pooled = tmp_path / "serial" / "fits", tmp_path / "pooled" / "fits"
    walk_serial = walk.fit_walk_forward(sealed, wt.SPEC, wt.YEARS, serial)
    serial_err = capsys.readouterr().err
    walk_pooled = walk.fit_walk_forward(sealed, wt.SPEC, wt.YEARS, pooled, pool=POOL)
    assert "[quantile fold pool] start" in capsys.readouterr().err
    assert "[quantile fold pool] start" not in serial_err
    assert {y: r["status"] for y, r in walk_serial.items()} == {y: "ok" for y in wt.YEARS}
    assert {y: r["status"] for y, r in walk_pooled.items()} == {y: "ok" for y in wt.YEARS}
    names = sorted(p.name for p in serial.iterdir())
    assert names == sorted(p.name for p in pooled.iterdir())
    assert len(names) == len(wt.YEARS)
    for name in names:
        assert (serial / name).read_bytes() == (pooled / name).read_bytes()


def test_pooled_score_crps_matches_serial_over_arms_and_other_frames():
    events, frame = ct._crps_frames()
    shifted = frame.assign(**{c: frame[c] + 0.5 for c in calib.QCOLS})
    frames = {"Q": frame, "B0": frame, "B1": shifted}
    calibrated = {("Q", pd.Timestamp("2023-07-01")): (np.full(30, -5 / 3), np.full(30, 4 / 3))}
    serial = calib.score_crps(frames, events, calibrated)
    pooled = calib.score_crps(frames, events, calibrated, pool=POOL)
    assert list(serial[0]) == list(pooled[0]) == ["Q", "B0", "B1"]
    for name in frames:
        pd.testing.assert_frame_equal(pooled[0][name], serial[0][name], check_exact=True)
    assert pooled[1] == serial[1]
    pd.testing.assert_frame_equal(pd.DataFrame(pooled[2]), pd.DataFrame(serial[2]), check_exact=True)


def test_pooled_score_crps_memory_error_refuses_resource_limit(monkeypatch):
    events, frame = ct._crps_frames()
    shifted = frame.assign(**{c: frame[c] + 0.5 for c in calib.QCOLS})
    frames = {"Q": frame, "B0": frame, "B1": shifted}
    calibrated = {("Q", pd.Timestamp("2023-07-01")): (np.full(30, -5 / 3), np.full(30, 4 / 3))}

    def out_of_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(calib, "pool_map", out_of_memory)
    with pytest.raises(OpsError) as refusal:
        calib.score_crps(frames, events, calibrated, pool=POOL)
    assert refusal.value.problem.code == "RESOURCE_LIMIT_EXCEEDED"
    assert refusal.value.problem.message == "quantile CRPS ran out of memory"


def test_fit_map_raises_a_worker_value_error_in_the_parent_with_the_serial_message():
    sealed = wt._sealed()
    recipe = fits.recipe_for(wt.SPEC, sealed, (7, 300), 0.5)
    columns = sealed["model_columns"]
    x = np.array([[float(i), i / 10, np.nan] for i in range(6)])
    # two labels for six training rows: a bad training label vector
    labels, eval_x = np.array([1.0, 2.0]), x[:2]
    with pytest.raises(ValueError) as serial:
        fit_regression_predictions(recipe, x, labels, eval_x, columns=columns)
    with pytest.raises(ValueError) as pooled:
        list(quantile_pool.fit_map([(recipe, None, None)], POOL2, "worker test", (x, labels, eval_x, columns)))
    assert str(pooled.value) == str(serial.value)


def test_no_worker_outlives_its_pool():
    results = quantile_pool.pool_map(_pid, [0, 1, 2], POOL2, "pid test")
    pids = [next(results) for _ in range(3)]
    assert all(pid != os.getpid() for pid in pids)
    assert not {child.pid for child in multiprocessing.active_children()} & set(pids)


def test_a_worker_over_its_memory_bound_stops_the_pool():
    tiny = Pool(workers=2, worker_memory_bytes=1_000_000)
    # Over-bound can surface during a task (MemoryError) or while the worker is idle or starting (OpsError).
    with pytest.raises((MemoryError, OpsError)) as exc:
        list(quantile_pool.pool_map(time.sleep, [30, 30], tiny, "memory test"))
    if isinstance(exc.value, OpsError):
        assert exc.value.problem.code == "RESOURCE_UNAVAILABLE"
    assert multiprocessing.active_children() == []


def test_a_dead_worker_refuses_resource_unavailable():
    with pytest.raises(OpsError) as exc:
        list(quantile_pool.pool_map(os._exit, [1, 1], POOL2, "dead test"))
    assert exc.value.problem.code == "RESOURCE_UNAVAILABLE"
    assert exc.value.problem.message == ("quantile worker process exited unexpectedly (a worker over its memory "
                                         "bound can cause this)")
    assert multiprocessing.active_children() == []


def test_the_worker_watchdog_is_armed_for_the_worker_lifetime(monkeypatch):
    armed, stopped, finalized = [], [], []

    def stop():
        stopped.append(True)

    def fake_start(limit_bytes):
        armed.append(limit_bytes)
        return stop

    class Recorder:
        def __init__(self, obj, callback, exitpriority=None):
            finalized.append((obj, callback, exitpriority))

    monkeypatch.setattr(quantile_pool, "start_rss_watchdog", fake_start)
    monkeypatch.setattr(quantile_pool, "Finalize", Recorder)
    monkeypatch.setattr(quantile_pool, "threadpool_limits", lambda **_kwargs: None)
    monkeypatch.setattr(quantile_pool, "_SHARED", None)
    quantile_pool._init(123, None)
    assert armed == [123]
    assert stopped == []
    assert len(finalized) == 1
    obj, callback, exitpriority = finalized[0]
    assert obj is None and callback is stop and exitpriority is not None


def test_a_pooled_fit_memory_error_refuses_the_walk_and_writes_no_fit_receipt(monkeypatch, tmp_path):
    _label_reader(monkeypatch)

    def out_of_memory(*_args, **_kwargs):
        raise MemoryError("simulated worker memory exhaustion")
    monkeypatch.setattr(fits, "fit_map", out_of_memory)
    out = tmp_path / "fits"
    with pytest.raises(OpsError) as exc:
        walk.fit_walk_forward(wt._sealed(), wt.SPEC, wt.YEARS, out, pool=POOL2)
    assert exc.value.problem.code == "RESOURCE_LIMIT_EXCEEDED"
    assert not list(out.glob("fit_*.json"))


def test_admission_refuses_an_over_cap_pool_before_any_input_is_opened_or_file_written(monkeypatch, tmp_path):
    guard, out = rt._guard(tmp_path), tmp_path / "out"
    monkeypatch.setattr(run_mod.sources, "_config", rt._no_config)
    over = Pool(workers=9, worker_memory_bytes=2**30, memory_cap_bytes=8 * 2**30)
    with pytest.raises(OpsError) as exc:
        run_mod.run("cfg.json", out, pool=over, **rt._paths(guard))
    assert exc.value.problem.code == "INVALID_EXPERIMENT_SPEC"
    assert not out.exists()


def test_fit_fold_under_the_no_fit_guard_refuses_before_any_pool_is_created(monkeypatch):
    def no_pool(*_args, **_kwargs):
        raise AssertionError("a pool was created")
    monkeypatch.setattr(worker_pool, "ProcessPoolExecutor", no_pool)
    training = [(e, wt.LABEL[e]) for e in wt.T23]
    with no_fit_guard(), pytest.raises(RuntimeFitForbidden):
        fits.fit_fold(wt.SPEC, wt._sealed(), training, wt.E23, pool=POOL)


SETTINGS_MESSAGE = "worker pool settings are invalid"
CAP_MESSAGE = "worker memory bound exceeds the caller cap"
INVALID_POOLS = [
    (Pool(workers=True), SETTINGS_MESSAGE),
    (Pool(1, 0, 0), SETTINGS_MESSAGE),
    (Pool(workers=0), SETTINGS_MESSAGE),
    (Pool(workers=-1), SETTINGS_MESSAGE),
    (Pool(2, 2**30, 2**30), CAP_MESSAGE),
]


@pytest.mark.parametrize("pool, message", INVALID_POOLS)
def test_direct_entry_points_refuse_an_invalid_pool_before_any_read_or_file_write(pool, message, tmp_path):
    out = tmp_path / "out"
    calls = {
        "fit_fold": lambda: fits.fit_fold(None, None, None, None, pool=pool),
        "score_crps": lambda: calib.score_crps(None, None, None, pool=pool),
        "fit_walk_forward": lambda: walk.fit_walk_forward(None, None, None, out, pool=pool),
        "run_stage_a": lambda: stage_a.run_stage_a(None, None, None, None, out, production_hash=None,
                                                   table_hash=None, b3_read=None, b3_admit=None, pool=pool),
    }
    for name, call in calls.items():
        with pytest.raises(OpsError) as exc:
            call()
        assert exc.value.problem.code == "INVALID_EXPERIMENT_SPEC", name
        assert exc.value.problem.message == message, name
    assert list(tmp_path.rglob("*")) == []


def test_a_walk_refused_by_admission_writes_no_fit_file(tmp_path):
    out = tmp_path / "fits"
    with pytest.raises(OpsError) as exc:
        walk.fit_walk_forward(None, None, None, out, pool=Pool(workers=0))
    assert exc.value.problem.code == "INVALID_EXPERIMENT_SPEC"
    assert list(tmp_path.rglob("*")) == []
