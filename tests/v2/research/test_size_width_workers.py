"""EXP-189 #3468 slice 1 covers `--workers` on the inner stage's pricing pass only (experiments/size_width_workers.py); the oracle is the serial path (workers=1, the unchanged code); spawn workers see no parent monkeypatches, so the F stage test applies its `simulate` stub inside each worker through `_stubbed_worker_init`.
"""
import contextlib
import functools
import json
import multiprocessing
import tempfile

import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import size_width_a_fills as af
from experiments import size_width_driver as driver
from experiments import size_width_f_quotes as wf
from experiments import size_width_f_select as sel
from experiments import size_width_pricing, size_width_report, size_width_sweep
from experiments import size_width_workers as workers_mod
from experiments.size_pnl_pool import build_pool
from tests.v2.research import test_size_pnl_driver as pnl
from tests.v2.research.test_size_width_a_run import DOC, _constants
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as fr
from tests.v2.research.test_size_pnl_shortvol import _tables, chunk_of, events_for
from tests.v2.research.test_size_width_f_run import bounded, registered_windows, stubbed  # noqa: F401 (autouse and stub fixtures)
from tests.v2.research.test_size_width_run import FAKE, _argv, _gates, _install, _run_main
from tests.v2.research.test_size_width_spool import IDS, _tree, _world, m0  # noqa: F401 (m0 is a fixture)

PARALLEL = dict(workers=2, worker_memory_bytes=1, memory_cap_bytes=2)


def _pool(seed, start):
    """A pool built from the synthetic table (the same for every call); a top-level function, so a worker can unpickle it."""
    return build_pool(*_tables(seed), floor=None)


def _start(events):
    return pd.to_datetime(events["event_date"]).dt.to_period("M").iloc[0].start_time


def _feed(months, parallel):
    """Sweep the months on the current pricing as the driver does (scored, then add_month); returns (sweep, the fresh taken frames)."""
    sweep = size_width_sweep.Sweep(ks=(1.0,), names=("CND-PS",), pricing=size_width_pricing.PRICING)
    pool_for = functools.partial(_pool, 7)
    fresh = []
    for chunk, events, output, ready in workers_mod.scored(months, sweep, pool_for, parallel, "test pricing"):
        fresh.append(sweep.add_month(chunk, events, None if ready else pool_for(_start(events)), output=output, sessions={}, **ready))
    return sweep, fresh


def _months():
    """Two chunks of four events, two months each; the second chunk's second month is burn-in (output False)."""
    a = chunk_of(("A1", {}), ("A2", {}), ("A3", {}), ("A4", {}))
    b = chunk_of(("B1", {}), ("B2", {}), ("B3", {}), ("B4", {}))
    return [(a, events_for("A1", "A2", date="2024-06-10"), True), (a, events_for("A3", "A4", date="2024-07-10"), True),
            (b, events_for("B1", "B2", date="2024-06-12"), True), (b, events_for("B3", "B4", date="2024-07-12"), False)]


def _stack(log):
    return pd.concat(list(log), ignore_index=True)


def _inner(src, out, pins, frames, calls, **kw):
    """The F inner stage of the synthetic world; the quote reader appends each of its reads to ``calls``."""
    inputs = sel.FInputs(pins, qt._reader(qt._base(frames), calls), "snap-1")
    return driver.run(src, "inner", out, event_ids=IDS, prereg=lambda: fr._receipt(fr._fill(pins)), f_inputs=inputs, **kw)


def _requests(calls):
    return [tuple(map(tuple, c.astype(str).to_numpy().tolist())) for c in calls]


def _stubbed_worker_init(*args):
    """Runs in a spawn worker: the same ``simulate`` stub the ``stubbed`` fixture applies in the parent, then the real initializer."""
    real_load = size_width_pricing.load

    def load(fills=None):
        copy = real_load(fills)
        copy.simulate = fr._sim
        return copy
    size_width_pricing.load, size_width_pricing.PRICING.simulate = load, fr._sim
    workers_mod._init(*args)


def test_the_f_inner_stage_with_two_workers_writes_the_serial_bytes_and_reads_the_same_requests(tmp_path, monkeypatch, m0, stubbed, capsys):
    monkeypatch.setattr(workers_mod, "_init", _stubbed_worker_init)
    frames, pins, src = _world(tmp_path, monkeypatch)
    serial, pooled = tmp_path / "serial", tmp_path / "pooled"
    serial_calls, pooled_calls = [], []
    _inner(src, serial, pins, frames, serial_calls)
    capsys.readouterr()
    _inner(src, pooled, pins, frames, pooled_calls, workers=2, worker_memory_bytes=1, memory_cap_bytes=2)
    err = capsys.readouterr().err
    got, want = _tree(pooled), _tree(serial)
    assert set(got) == set(want)
    assert sorted(n for n in want if got[n] != want[n]) == []
    assert "receipts/inner_summary.json" in want
    assert any(n.startswith("report_inputs/") and n.split("/")[-1].startswith("taken_") for n in want)
    assert any(n.startswith("report_inputs/") and n.split("/")[-1].startswith("legs_") for n in want)
    assert serial_calls
    # Same requests in the same order: the serial run also builds every entry table first, in print_entry_coverage.
    two_requests, serial_requests = _requests(pooled_calls), _requests(serial_calls)
    assert two_requests == serial_requests
    assert "inner pricing" in err and "recomputing in the parent" not in err


def test_scoring_in_workers_gives_the_serial_sweep(capsys):
    months = _months()
    serial, serial_fresh = _feed(months, None)
    capsys.readouterr()
    pooled, pooled_fresh = _feed(months, PARALLEL)
    assert serial.priced > 0
    assert pooled.priced == serial.priced
    assert pooled.declined == serial.declined
    assert set(pooled.scored) == set(serial.scored) and set(pooled.taken) == set(serial.taken)
    for key in serial.scored:
        pd.testing.assert_frame_equal(_stack(pooled.scored[key]), _stack(serial.scored[key]))
    for key in serial.taken:
        pd.testing.assert_frame_equal(_stack(pooled.taken[key]), _stack(serial.taken[key]))
    assert len(pooled_fresh) == len(serial_fresh) == len(months)
    for got, want in zip(pooled_fresh, serial_fresh):
        pd.testing.assert_frame_equal(got, want)


def _a_pricing(tmp_path, frames, name):
    """A model A pricing on a fresh pinned root under tmp_path/name (CONSTANTS_PATH is already set by the test). Simulate and
    decide are stubbed as in the F stage: decide runs only in the parent, and the worker's simulate is the same stub."""
    base = qt._base(frames)
    root = qt._write(tmp_path / name, base)
    model = af.load(DOC["constants_id"], "primary")[0]
    quotes = wf.FQuotes(qt.DEFAULT_PLAN, qt._reader(base), tables_root=root, pins=qt._pins(root), snapshot_id="snap-1",
                        expected_snapshot_id="snap-1", vol_scale=0.01, rate_scale=0.01, model=model)
    pricing = size_width_pricing.load(fills=af.AFills(quotes, model))
    pricing.simulate, pricing.decide = fr._sim, fr._decide
    return pricing


def _a_feed(pricing, months, parallel):
    """As _feed, on the given pricing. The parent passes no pool: the sims come from the stub or from a worker's month."""
    sessions = {e: (pd.Timestamp(qt.ENTRY), pd.Timestamp(qt.EXIT)) for e in ("E0", "E1")}
    # In the synthetic F world CND-PS is skipped (f_spread_over_debit at k=1.0); BFLY-P scores.
    sweep = size_width_sweep.Sweep(ks=(1.0,), names=("BFLY-P",), pricing=pricing)
    fresh = []
    for chunk, events, output, ready in workers_mod.scored(months, sweep, functools.partial(_pool, 7), parallel, "test pricing"):
        fresh.append(sweep.add_month(chunk, events, None, output=output, sessions=sessions, **ready))
    return sweep, fresh


def test_model_a_scoring_in_workers_gives_the_serial_sweep(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(workers_mod, "_init", _stubbed_worker_init)
    _constants(tmp_path, monkeypatch)
    frames = qt._frames()
    chunk = qt._chunk(frames, qt.DEFAULT_PLAN)
    months = [(chunk, events_for("E0", date="2024-02-06"), True), (chunk, events_for("E1", date="2024-02-06"), True)]
    serial_pricing = _a_pricing(tmp_path, frames, "serial")
    serial, serial_fresh = _a_feed(serial_pricing, months, None)
    capsys.readouterr()
    pooled_pricing = _a_pricing(tmp_path, frames, "pooled")
    pooled, pooled_fresh = _a_feed(pooled_pricing, months, PARALLEL)
    err = capsys.readouterr().err
    assert serial.priced > 0
    assert pooled.priced == serial.priced
    assert pooled.declined == serial.declined
    assert set(pooled.scored) == set(serial.scored) and set(pooled.taken) == set(serial.taken)
    for key in serial.scored:
        pd.testing.assert_frame_equal(_stack(pooled.scored[key]), _stack(serial.scored[key]), check_exact=True)
    for key in serial.taken:
        pd.testing.assert_frame_equal(_stack(pooled.taken[key]), _stack(serial.taken[key]), check_exact=True)
    for got, want in zip(pooled_fresh, serial_fresh):
        pd.testing.assert_frame_equal(got, want)
    assert set(pooled_pricing.fills._memo) == set(serial_pricing.fills._memo)
    # not vacuous: a scored row exists, and decide took some rows
    assert any((_stack(log)["status"] == "scored").any() for log in serial.scored.values())
    assert any(len(_stack(log)) for log in serial.taken.values())
    assert "recomputing in the parent" not in err


def test_scratch_is_removed_after_a_pooled_run_and_after_a_consumer_failure(tmp_path, monkeypatch, capsys):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    _feed(_months(), PARALLEL)
    assert list(scratch.iterdir()) == []
    sweep = size_width_sweep.Sweep(ks=(1.0,), names=("CND-PS",), pricing=size_width_pricing.PRICING)
    with pytest.raises(RuntimeError):
        with contextlib.closing(workers_mod.scored(_months(), sweep, functools.partial(_pool, 7), PARALLEL, "test pricing")) as ready_months:
            for done, _ in enumerate(ready_months, start=1):
                if done == 1: raise RuntimeError("the parent fails after one month")
    assert list(scratch.iterdir()) == []
    assert multiprocessing.active_children() == []
    capsys.readouterr()


def test_an_unwritable_scratch_refuses_with_scratch_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))
    sweep = size_width_sweep.Sweep(ks=(1.0,), names=("CND-PS",), pricing=size_width_pricing.PRICING)
    with pytest.raises(OpsError) as caught:
        list(workers_mod.scored(_months(), sweep, functools.partial(_pool, 7), PARALLEL, "test pricing"))
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "scratch_unavailable"


def test_a_worker_failure_reproduces_the_serial_refusal(capsys):
    a = chunk_of(("A1", {}), ("A2", {}))
    months = [(a, events_for("A1", date="2024-06-10"), True), (a, events_for("A2", date="2024-07-10").drop(columns="pred_crush"), True)]
    with pytest.raises(Exception) as serial:
        _feed(months, None)
    capsys.readouterr()
    with pytest.raises(Exception) as pooled:
        _feed(months, PARALLEL)
    assert type(pooled.value) is type(serial.value)
    assert "recomputing in the parent" in capsys.readouterr().err


def test_worker_settings_that_do_not_fit_refuse_before_any_write(tmp_path, monkeypatch):
    frames, pins, src = _world(tmp_path, monkeypatch)
    calls = []
    for settings in (dict(workers=3, worker_memory_bytes=10, memory_cap_bytes=20), dict(workers=2)):
        out = tmp_path / f"out{settings['workers']}"
        with pytest.raises(OpsError) as caught:
            _inner(src, out, pins, frames, calls, **settings)
        assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
        assert not out.exists()
    assert calls == []


@pytest.mark.parametrize("value", [True, 1.0])
def test_a_non_int_worker_count_refuses_before_any_write(tmp_path, monkeypatch, value):
    frames, pins, src = _world(tmp_path, monkeypatch)
    calls, out = [], tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        _inner(src, out, pins, frames, calls, workers=value, worker_memory_bytes=1, memory_cap_bytes=2)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert not out.exists()
    assert calls == []
    sweep = size_width_sweep.Sweep(ks=(1.0,), names=("CND-PS",), pricing=size_width_pricing.PRICING)
    with pytest.raises(OpsError) as scored_caught:
        list(workers_mod.scored(_months(), sweep, functools.partial(_pool, 7), dict(workers=value, worker_memory_bytes=1, memory_cap_bytes=2), "test pricing"))
    assert scored_caught.value.code == "INVALID_EXPERIMENT_SPEC"


def test_workers_apply_to_the_inner_stage_only(tmp_path, monkeypatch):
    frames, pins, src = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        driver.run(src, "outer", out, event_ids=IDS, prereg=lambda: fr._receipt(fr._fill(pins)), workers=2, worker_memory_bytes=1, memory_cap_bytes=2)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "workers_inner_only"
    assert not out.exists()


def test_run_py_passes_the_worker_settings_to_the_driver_only_when_asked(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    _gates(monkeypatch)
    _install(monkeypatch, lambda args: pnl.sources())
    seen = []

    def fake_run(src, stage, out_dir, *, event_ids=None, prereg, **kwargs):
        seen.append(kwargs)
        return {"stage": stage}

    monkeypatch.setattr(driver, "run", fake_run)
    assert run_py.main(_argv(tmp_path, "--workers", "2", "--worker-memory-bytes", "1", "--memory-cap-bytes", "2", sources=FAKE)) == 0
    assert run_py.main(_argv(tmp_path, sources=FAKE)) == 0
    assert seen == [{"workers": 2, "worker_memory_bytes": 1, "memory_cap_bytes": 2}, {}]
    capsys.readouterr()


def test_run_py_refuses_workers_with_the_report_stage(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    _gates(monkeypatch)

    def boom(out_dir, **kwargs):
        raise AssertionError("report must not run when workers are refused")

    monkeypatch.setattr(size_width_report, "assemble", boom)
    assert run_py.main(_argv(tmp_path, "--workers", "2", "--worker-memory-bytes", "1", "--memory-cap-bytes", "2", stage="report")) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "workers_not_supported"


def test_read_refuses_an_over_cap_payload_before_unpickling(tmp_path, monkeypatch):
    path = tmp_path / "payload.pkl"
    size = workers_mod._dump(path, {"x": 1})
    monkeypatch.setattr(workers_mod, "MAX_PAYLOAD_BYTES", size - 1)

    def no_load(*args, **kwargs):
        raise AssertionError("an over-cap payload must not be unpickled")

    monkeypatch.setattr(workers_mod.pickle, "load", no_load)
    with pytest.raises(OpsError) as caught:
        workers_mod._read(path)
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "payload_too_large"


def test_read_accepts_a_payload_at_exactly_the_cap(tmp_path, monkeypatch):
    path = tmp_path / "payload.pkl"
    size = workers_mod._dump(path, {"x": 1})
    monkeypatch.setattr(workers_mod, "MAX_PAYLOAD_BYTES", size)
    assert workers_mod._read(path) == {"x": 1}


def test_read_refuses_a_truncated_payload_with_scratch_unavailable(tmp_path):
    path = tmp_path / "payload.pkl"
    path.write_bytes(b"")
    with pytest.raises(OpsError) as caught:
        workers_mod._read(path)
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "scratch_unavailable"


def test_a_pooled_run_with_the_parent_cap_too_small_refuses_payload_too_large(monkeypatch):
    monkeypatch.setattr(workers_mod, "MAX_PAYLOAD_BYTES", 10)
    sweep = size_width_sweep.Sweep(ks=(1.0,), names=("CND-PS",), pricing=size_width_pricing.PRICING)
    with pytest.raises(OpsError) as caught:
        list(workers_mod.scored(_months(), sweep, functools.partial(_pool, 7), PARALLEL, "test pricing"))
    assert caught.value.problem.details["reason"] == "payload_too_large"
    assert multiprocessing.active_children() == []
