"""EXP-190 Stage A worker pool: pooled runs (workers > 1) write the same bytes as the serial path (workers=1). The
walk's pooled fits are checked on real fits, since spawned workers cannot see monkeypatches. The full Stage A
byte-identity check lives in test_size_quantile_stage_a.py. CRPS scoring matches frame for frame, a worker's
ValueError is raised in the parent, a worker over its memory bound refuses, admission refuses before any input is
read, and the no-fit guard stops the pool before it exists. Fixtures come from the walk, calibration, run and
Stage A tests."""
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
from experiments import size_quantile_walk as walk
from experiments import worker_pool
from experiments.size_quantile_pool import Pool
from tests.v2.research import test_size_quantile_calibration as ct
from tests.v2.research import test_size_quantile_run as rt
from tests.v2.research import test_size_quantile_walk as wt

POOL = Pool(workers=3, worker_memory_bytes=2**30)
POOL2 = Pool(workers=2, worker_memory_bytes=2**30)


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


def test_a_worker_over_its_memory_bound_refuses_and_writes_no_fit_receipt(monkeypatch, tmp_path):
    _label_reader(monkeypatch)
    out = tmp_path / "fits"
    tiny = Pool(workers=2, worker_memory_bytes=1_000_000)
    with pytest.raises(OpsError) as exc:
        walk.fit_walk_forward(wt._sealed(), wt.SPEC, wt.YEARS, out, pool=tiny)
    assert exc.value.problem.code in {"RESOURCE_UNAVAILABLE", "RESOURCE_LIMIT_EXCEEDED"}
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
