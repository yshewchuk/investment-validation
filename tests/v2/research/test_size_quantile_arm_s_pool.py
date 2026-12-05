"""EXP-190 arm S within-year fits through the quantile pool: byte identity with the serial path, failure order, and
admission. Synthetic only (no data/, no store). Fits are faked in the parent or run for real; spawned workers cannot
see monkeypatches, so the real-fit test patches only parent-side label reads and folds."""
import numpy as np
import pytest

from engine.v2.models.training.magnitude_ridge_hgb import fit_regression_predictions
from engine.v2.ops.errors import OpsError
from experiments import size_quantile_arm_s as arm_s
from experiments.size_quantile_pool import Pool
from tests.v2.research import test_size_quantile_arm_s as at

POOL = Pool(workers=3, worker_memory_bytes=2**30)
OOF = ["e21a", "e21b", "e22a", "e22b", *at.E23]  # the scale fit's training rows: every out-of-fold residual


def _panel():
    rng = np.random.default_rng(0)
    events, rows, labels = [], [], {}
    for year in range(2019, 2024):
        for i in range(400):
            event_id, date = f"r{year}_{i:03d}", f"{year}-{1 + i % 12:02d}-15"
            b = float(rng.normal())
            events.append({"event_id": event_id, "ticker": "T", "event_date": date, "label_end": date})
            rows.append({"event_id": event_id, "f_a": float(rng.normal()), "f_b": b, "f_empty": None})
            labels[event_id] = 1.0 + abs(b) + 0.5 * float(rng.random())
    sealed = {"context": {"target_events": events}, "rows": rows, "model_columns": ["f_a", "f_b", "f_empty"],
              "dictionary_hash": at.DICT, "binding": at.BINDING,
              "plan": {"plan_id": "P1", "candidates": at._candidates()}}
    ids = {y: [e["event_id"] for e in events if e["event_date"][:4] == y] for y in ("2022", "2023")}
    return sealed, ids, labels, events


def _patch_folds(monkeypatch, events, ids):
    def folds(_sealed, years):
        return {y: {"training_labels_before": f"{y}-01-01", "evaluation_event_ids": ids[y],
                    "training_event_ids": [e["event_id"] for e in events if e["event_date"] < f"{y}-01-01"]}
                for y in years}
    monkeypatch.setattr(arm_s, "annual_folds", folds)


def test_pooled_fits_write_the_serial_bytes_and_reads_follow_receipts(monkeypatch, tmp_path, capsys):
    sealed, ids, labels, events = _panel()
    _patch_folds(monkeypatch, events, ids)
    spec = at._spec(min_events=20)
    receipts = {y: at._receipt(y, spec, event_ids=ids[y], configuration=[7, 300]) for y in ids}
    serial_dir, pooled_dir = tmp_path / "serial", tmp_path / "pooled"
    at._install(monkeypatch, serial_dir, labels=labels, real=True)
    capsys.readouterr()
    serial = arm_s.fit_arm_s(sealed, spec, receipts, serial_dir)
    assert "[arm S fit pool] start" not in capsys.readouterr().err
    calls = at._install(monkeypatch, pooled_dir, labels=labels, real=True)
    pooled = arm_s.fit_arm_s(sealed, spec, receipts, pooled_dir, pool=POOL)
    assert "[arm S fit pool] start" in capsys.readouterr().err

    assert {y: o["status"] for y, o in serial.items()} == {"2022": "ok", "2023": "ok"}
    assert {y: o["status"] for y, o in pooled.items()} == {"2022": "ok", "2023": "ok"}
    names = sorted(p.name for p in serial_dir.iterdir())
    assert names == ["arm_s_fit_2022.json", "arm_s_fit_2023.json"]
    assert sorted(p.name for p in pooled_dir.iterdir()) == names
    for name in names:
        assert (serial_dir / name).read_bytes() == (pooled_dir / name).read_bytes()
    assert pooled == serial
    median = np.asarray(serial["2023"]["receipt"]["raw"]["S"], float)[:, 0]
    scale = np.asarray(serial["2023"]["receipt"]["raw"]["S"], float)[:, 1]
    assert np.ptp(median) > 0  # the identity is meaningful only if the fits are not constant
    assert np.ptp(scale) > 0  # the median and scale columns must both vary

    reads = [c for c in calls["labels"] if set(ids["2022"]) & set(c["ids"])]
    assert reads  # 2023's training labels include 2022's evaluation events
    for call in calls["labels"]:
        for year in ids:
            if set(ids[year]) & set(call["ids"]):
                assert f"arm_s_fit_{year}.json" in call["files"], (year, call["before"])


def test_a_real_worker_valueerror_fails_only_its_year(monkeypatch, tmp_path):
    sealed, ids, labels, events = _panel()
    _patch_folds(monkeypatch, events, ids)
    spec = at._spec(min_events=20)
    receipts = {y: at._receipt(y, spec, event_ids=ids[y], configuration=[7, 300]) for y in ids}
    out = tmp_path / "arm"
    at._install(monkeypatch, out, labels=labels, real=True)
    real_fit_map = arm_s.fit_map
    seen = []

    def corrupt_first_call(jobs, pool, name, shared):
        jobs = list(jobs)
        if not seen:  # 2022's first inner job gets no training rows, so the real fit raises inside a spawned worker
            recipe, _, held = jobs[0]
            jobs[0] = (recipe, [], held)
        seen.append({"job": jobs[0], "shared": shared})
        return real_fit_map(jobs, pool, name, shared)

    monkeypatch.setattr(arm_s, "fit_map", corrupt_first_call)
    result = arm_s.fit_arm_s(sealed, spec, receipts, out, pool=POOL)

    assert len(seen) == 2  # both years reached the pool
    x, y, eval_x, cols = seen[0]["shared"]
    recipe, _, held = seen[0]["job"]
    with pytest.raises(ValueError) as exc:
        fit_regression_predictions(recipe, x[[]], y[[]], x[held], columns=cols)
    oracle = str(exc.value)[:200]
    assert result["2022"]["status"] == "fit_failed"
    assert result["2022"]["receipt"]["failure"] == oracle
    assert result["2022"]["receipt"]["raw"] == {}
    assert (out / "arm_s_fit_2022.json").exists()
    assert result["2023"]["status"] == "ok"  # a failed year does not stop later ones


def _role(train_ids):
    return "median" if train_ids == at.T24 else "scale" if train_ids == OOF else "inner"


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("faulty, failure", [
    (("inner", "scale", "median"), "inner"),
    (("scale", "median"), "scale"),
    (("median",), "median"),
])
def test_the_first_failing_fit_in_serial_order_is_the_failure(monkeypatch, tmp_path, workers, faulty, failure):
    spec, out = at._spec(), tmp_path / "arm"
    at._install(monkeypatch, out)
    closed = []

    def parent_fit(recipe, train_x, y, eval_x, *, columns):
        name = _role(at._ids(train_x))  # serial: every fit runs here; pooled: only the scale fit does
        if name in faulty:
            raise ValueError(name)
        return {"predictions": [float(np.mean(y))] * len(eval_x)}

    def fake_fit_map(jobs, pool, name, shared):
        x, y, eval_x = shared[0], shared[1], shared[2]

        def results():
            try:
                for _, rows, held in jobs:  # inner jobs carry rows; the median job is (recipe, None, None)
                    role = "median" if rows is None else "inner"
                    if role in faulty:
                        raise ValueError(role)
                    train = y if rows is None else y[rows]
                    yield np.asarray([float(np.mean(train))] * len(eval_x if held is None else x[held]), float)
            finally:
                closed.append(True)
        return results()

    monkeypatch.setattr(arm_s, "fit_regression_predictions", parent_fit)
    monkeypatch.setattr(arm_s, "fit_map", fake_fit_map)
    result = arm_s.fit_arm_s(at._sealed(), spec, {"2024": at._receipt("2024", spec)}, out,
                             pool=Pool(workers=workers, worker_memory_bytes=2**30))
    assert result["2024"]["receipt"]["status"] == "fit_failed"
    assert result["2024"]["receipt"]["failure"] == failure
    if workers == 3:
        assert closed == [True]  # the pooled generator is closed however the year ends


@pytest.mark.parametrize("workers, message", [
    (9, "worker memory bound exceeds the caller cap"),
    (0, "worker pool settings are invalid"),
])
def test_an_out_of_range_pool_refuses_before_any_label_read_fit_or_write(monkeypatch, tmp_path, workers, message):
    out = tmp_path / "arm"
    calls = at._install(monkeypatch, out)
    with pytest.raises(OpsError) as exc:
        arm_s.fit_arm_s(at._sealed(), at._spec(), {"bad": "receipts"}, out,
                        pool=Pool(workers=workers, worker_memory_bytes=2**30))
    assert exc.value.problem.code == "INVALID_EXPERIMENT_SPEC"
    assert exc.value.problem.message == message
    assert calls == {"labels": [], "fits": []} and not out.exists()
