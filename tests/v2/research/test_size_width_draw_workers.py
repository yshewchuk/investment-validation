"""EXP-189 #3499 (slice 2): the fake draws of run_fake run one whole draw per pool task; the oracle is the serial path (parallel None).

Spawn workers see no parent monkeypatches, so each worker initializer below applies its stubs and then calls the real ``_sweep_init``."""
import functools
import multiprocessing
import tempfile

import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import size_pnl_receipts as receipts
from experiments import size_pnl_shortvol as sv
from experiments import size_width_driver as driver
from experiments import size_width_errmodel as errmodel
from experiments import size_width_fake as fake
from experiments import size_width_pricing
from experiments import size_width_tuning as tuning
from experiments import size_width_workers as workers_mod
from tests.v2.research import test_size_width_f_run as fr
from tests.v2.research import test_size_width_fake as fk
from tests.v2.research.test_size_width_f_run import bounded, registered_windows, stubbed  # noqa: F401 (autouse and stub fixtures)
from tests.v2.research.test_size_width_spool import _tree, _world, m0  # noqa: F401 (m0 is a fixture)
from tests.v2.research.test_size_width_sweep import _small_window
from tests.v2.research.test_size_width_workers import PARALLEL, _inner, _requests, _stubbed_worker_init

_REAL_SWEEP_INIT = workers_mod._sweep_init


def _small_window_init(run, meta, recipe):
    """Spawn worker: the parent's ``_small_window`` patch of trailing_cutoff, then the real initializer."""
    real = sv.trailing_cutoff
    sv.trailing_cutoff = lambda history, as_of, **kw: real(history, as_of, **{**kw, "min_window": 1})
    _REAL_SWEEP_INIT(run, meta, recipe)


def _failing_init(run, meta, recipe):
    """Spawn worker: simulate raises, so every draw fails in the worker and the parent recomputes it."""
    def refused(*args, **kwargs): raise RuntimeError("simulate refused in the worker")
    sv.simulate = refused
    _REAL_SWEEP_INIT(run, meta, recipe)


def _f_init(run, meta, recipe):
    """Spawn worker: the ``stubbed`` fixture's simulate and decide on each loaded pricing copy and on the current-marks seam, the stubbed pool, then the real initializer."""
    real_load = size_width_pricing.load

    def load(fills=None):
        copy = real_load(fills)
        copy.simulate, copy.decide = fr._sim, fr._decide
        return copy
    size_width_pricing.load = load
    size_width_pricing.PRICING.simulate, size_width_pricing.PRICING.decide = fr._sim, fr._decide
    fake.build_pool = driver.build_pool = lambda table, labels, **kw: None
    _REAL_SWEEP_INIT(run, meta, recipe)


def _tuning_c(out):
    return (out / "receipts" / "tuning_C.json").read_bytes()


def test_current_pricing_draws_in_workers_write_the_serial_receipt(tmp_path, monkeypatch, capsys):
    _small_window(monkeypatch)
    monkeypatch.setattr(workers_mod, "_sweep_init", _small_window_init)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 2)
    monkeypatch.setattr(tuning, "FAKE_SIM_DRAWS", fk.DRAW)
    table, labels, model = fk._world()
    months, sessions = fk._months()
    serial = fake.run_fake(months, table, labels, model, sessions, tmp_path / "serial", "hash-1", n=2, draws=fk.DRAW)
    capsys.readouterr()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    pooled = fake.run_fake(months, table, labels, model, sessions, tmp_path / "pooled", "hash-1", n=2, draws=fk.DRAW, parallel=PARALLEL)
    err = capsys.readouterr().err
    assert serial["pooled"]["CND-PS"][1.0]["trades"] > 0
    assert pooled == serial
    assert _tuning_c(tmp_path / "pooled") == _tuning_c(tmp_path / "serial")
    assert "fake draws" in err and "recomputing in the parent" not in err
    assert multiprocessing.active_children() == []
    assert list(scratch.iterdir()) == []


def test_the_f_inner_stage_runs_arm_c_in_the_workers_and_writes_the_serial_bytes(tmp_path, monkeypatch, m0, stubbed, capsys):
    monkeypatch.setattr(workers_mod, "_sweep_init", _f_init)
    monkeypatch.setattr(workers_mod, "_init", _stubbed_worker_init)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 2)
    monkeypatch.setattr(fake, "run_fake", functools.partial(fake.run_fake, n=2))
    monkeypatch.setattr(errmodel, "fit", lambda pred, label: dict(fk.C_MODEL))
    monkeypatch.setattr(fake, "calibration", lambda *a, **k: {"ok": True, "rmse_rel": 0.0, "mae_rel": 0.0})
    frames, pins, src = _world(tmp_path, monkeypatch)
    serial, pooled = tmp_path / "serial", tmp_path / "pooled"
    serial_calls, pooled_calls = [], []
    _inner(src, serial, pins, frames, serial_calls)
    capsys.readouterr()
    _inner(src, pooled, pins, frames, pooled_calls, **PARALLEL)
    err = capsys.readouterr().err
    got, want = _tree(pooled), _tree(serial)
    assert set(got) == set(want)
    assert sorted(n for n in want if got[n] != want[n]) == []
    assert "receipts/tuning_C.json" in want
    assert serial_calls and _requests(pooled_calls) == _requests(serial_calls)
    assert receipts.load_receipt(pooled / "receipts" / "inner_summary.json")["c_status"] == "ok"
    counts = pd.read_parquet(pooled / "report_inputs" / "inner" / "anchor_c_nontrades.parquet")
    assert (counts["arm"] == "C").any()
    assert (counts["arm"] == "anchor").any()  # the pooled anchor's A1.4 counts reach the same table as the serial ones
    assert "fake draws" in err and "inner flex" in err and "recomputing in the parent" not in err


def test_a_draw_that_fails_in_the_worker_is_recomputed_in_the_parent(tmp_path, monkeypatch, capsys):
    _small_window(monkeypatch)
    monkeypatch.setattr(workers_mod, "_sweep_init", _failing_init)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 2)
    monkeypatch.setattr(tuning, "FAKE_SIM_DRAWS", fk.DRAW)
    table, labels, model = fk._world()
    months, sessions = fk._months()
    fake.run_fake(months, table, labels, model, sessions, tmp_path / "serial", "hash-1", n=2, draws=fk.DRAW)
    capsys.readouterr()
    fake.run_fake(months, table, labels, model, sessions, tmp_path / "pooled", "hash-1", n=2, draws=fk.DRAW, parallel=PARALLEL)
    err = capsys.readouterr().err
    assert _tuning_c(tmp_path / "pooled") == _tuning_c(tmp_path / "serial")
    assert "recomputing in the parent" in err


@pytest.mark.parametrize("settings, message", [
    (dict(workers=3, worker_memory_bytes=10, memory_cap_bytes=20), "worker memory bound exceeds the caller cap"),
    (dict(workers=2, worker_memory_bytes=None, memory_cap_bytes=None), "worker pool settings are invalid"),
    (dict(workers=True, worker_memory_bytes=1, memory_cap_bytes=2), "worker pool settings are invalid"),
], ids=["over_cap", "none_settings", "bool_workers"])
def test_run_fake_refuses_bad_worker_settings_before_any_work(settings, message, tmp_path, monkeypatch):
    table, labels, model = fk._world()
    months, sessions = fk._months()
    monkeypatch.setattr(fake, "calibration", lambda *a, **k: pytest.fail("no calibration for refused worker settings"))
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        fake.run_fake(months, table, labels, model, sessions, out, "hash-1", draws=fk.DRAW, parallel=settings)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.message == message
    assert not out.exists()


def test_run_fake_refuses_on_sweep_with_workers_before_any_work(tmp_path, monkeypatch):
    table, labels, model = fk._world()
    months, sessions = fk._months()
    monkeypatch.setattr(fake, "calibration", lambda *a, **k: pytest.fail("no calibration with on_sweep and workers"))
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        fake.run_fake(months, table, labels, model, sessions, out, "hash-1", draws=fk.DRAW, parallel=PARALLEL, on_sweep=lambda sweep: None)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.message == "on_sweep cannot run in workers"
    assert caught.value.problem.details["reason"] == "workers_on_sweep"
    assert not out.exists()


def test_swept_refuses_a_pricing_the_workers_cannot_rebuild_before_any_scratch(monkeypatch):
    monkeypatch.setattr(workers_mod.tempfile, "TemporaryDirectory", lambda *a, **k: pytest.fail("no scratch before the pricing refusal"))
    with pytest.raises(OpsError) as caught:
        list(workers_mod.swept([], lambda *args: None, range(2), object(), PARALLEL, "fake draws"))
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.message == "workers cannot rebuild this pricing"
    assert caught.value.problem.details["reason"] == "workers_pricing"


@pytest.mark.parametrize("parallel", [dict(workers=1, worker_memory_bytes=1, memory_cap_bytes=1), None], ids=["one_worker", "none"])
def test_swept_with_one_worker_or_none_runs_in_process_with_no_pool_or_scratch(parallel, monkeypatch):
    monkeypatch.setattr(workers_mod.tempfile, "TemporaryDirectory", lambda *a, **k: pytest.fail("no scratch for in-process sweeps"))
    monkeypatch.setattr(workers_mod, "_write", lambda *a, **k: pytest.fail("no payloads for in-process sweeps"))
    months, sentinel = object(), object()
    got = list(workers_mod.swept(months, lambda months, item, pricing: (months, item, pricing), range(2), sentinel, parallel, "fake draws"))
    assert got == [(months, 0, sentinel), (months, 1, sentinel)]
    assert multiprocessing.active_children() == []


def test_a_worker_table_it_does_not_hold_raises_value_error():
    quotes = workers_mod._TableQuotes(None, None)
    assert quotes.entry is None and quotes.exit is None
    with pytest.raises(ValueError, match="no such quote table"):
        quotes.table(None, exit=True)
    with pytest.raises(ValueError, match="no such quote table"):
        quotes.table(None)
    quotes.entry = "entry table"
    assert quotes.table(None) == "entry table"
