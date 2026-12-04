"""EXP-191 #3425: ``--model all`` fans the arms out through size_mw_workers.run_arms (M0 first, then each distinct run_as arm).

The byte oracle (test A) runs the serial path (workers=1, in one spawn child per stage) and the pooled path (workers=2, spawn arm
processes) on the same prepared population and compares every file. Spawn children see no parent monkeypatches, so the task
``_stubbed_task`` rebuilds the fixtures' stubs once per process and then runs the REAL arm task. Synthetic only: tmp_path, no ledger,
no data/. Expected values are hand-written; nothing here computes an expected value with the code under test."""
import json
import os
import shutil
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import pytest

from engine import paths
from engine.v2.ops.errors import OpsError
from experiments import lib, size_mw_qraw as qraw, size_mw_workers as workers, size_pnl_driver as base, size_pnl_readers as readers
from experiments import size_pnl_receipts as receipts, size_width_a_fills as af, size_width_driver as driver, size_width_fake as fake
from experiments import size_width_pricing as seam, size_mw_prereg as guard
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research import test_size_mw_prepare as mprep
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as fr
from tests.v2.research.test_size_mw_inner import _inner_argv, _narrow, _prepare, _receipt, _world  # noqa: F401
from tests.v2.research.test_size_mw_prepare import RUN_MODULE, _expected_file, isolated, passed_guard  # noqa: F401 (isolated is autouse)
from tests.v2.research.test_size_width_f_run import m0, stubbed  # noqa: F401 (fixtures)
from tests.v2.research.test_size_width_spool import _tree

ARMS_ORDER = ["M0", "BC", "M3", "E-log", "N-log", "Q_raw"]  # hand-written: design order, every run_as distinct
PARALLEL = dict(workers=2, worker_memory_bytes=1, memory_cap_bytes=2)
TMP_ENV = "EXP191_WORKERS_TEST_TMP"  # the parent's tmp_path, for the children
SOURCES_MODULE = "size_mw_workers_test_sources"  # the module the children register for --sources and --f-quotes
REAL_TASK = workers._arm_task  # a fresh child imports this module before any parent patch exists
_INSTALLED = []  # the once-per-process guard of _stubbed_task


@pytest.fixture(autouse=True)
def _narrow_grid(monkeypatch):
    _narrow(monkeypatch)


def _install():
    """In this process: the stubs the fixtures of the parent apply (isolated, m0, stubbed, _world, _narrow, passed_guard, the factories).
    The tables are already on disk under tmp_path, so only the frames, the sources and the pins are recomputed here."""
    mp = pytest.MonkeyPatch()  # never undone: the process is a throwaway child
    tmp = Path(os.environ[TMP_ENV])
    frames = fr._frames()
    pins = qt._pins(tmp / "root")
    table = pd.DataFrame({"event_date": fr.PLAN["event_date"].to_numpy(), "pred_move": 6.0, "pred_crush": -12.0},
                         index=pd.Index(fr.IDS, name="event_id"))  # the m0 fixture's table

    def tables(bound, roster, admitted, production, **kw):
        key = next(m["model_id"] for m in roster["models"] if "M0" in m["roles"])
        return {key: {"status": "ready", "table": table, "binding": {"model": "M0"}}}

    real_load = seam.load

    def load(fills=None):  # the stubbed fixture's simulate and decide on every pricing copy
        copy = real_load(fills)
        copy.simulate, copy.decide = fr._sim, fr._decide
        return copy
    mp.setattr(lib, "LEDGER_PATH", tmp / "absent" / "LEDGER.csv")
    mp.setattr(base.outer_inputs, "bind_outer", lambda plan, read, bound, roster, admit, **kw: bound)
    mp.setattr(base, "_prepare", mprep._with_arms)
    mp.setattr(qraw, "pins", lambda receipt: dict(mprep.QPINS))
    mp.setattr(qraw, "load_fits", lambda fits_dir, pins: (dict(mprep.QPINS), list(mprep.QRAW.items())))
    mp.setattr(readers, "model_tables", tables)
    mp.setattr(seam, "load", load)
    mp.setattr(seam.PRICING, "simulate", fr._sim)
    mp.setattr(seam.PRICING, "decide", fr._decide)
    mp.setattr(driver, "build_pool", lambda table, labels, **kw: None)
    mp.setattr(fake, "build_pool", lambda table, labels, **kw: None)
    mp.setattr(paths, "ROOT", tmp)
    mp.setattr(base.ladder, "ladder_chunks", fr._chunks(frames))
    mp.setattr(af, "CONSTANTS_PATH", tmp / "model_a_constants.json")
    _narrow(mp)
    receipt = _receipt(pins)
    mp.setattr(guard, "require_preregistration", lambda *a, **k: dict(receipt))
    module = types.ModuleType(SOURCES_MODULE)
    module.make = lambda args: fr._sources()
    module.quotes = lambda args: (qt._reader(qt._base(frames)), "snap-1")
    sys.modules[SOURCES_MODULE] = module


def _stubbed_task(item):
    """A spawn child's arm task: rebuilds the stubs once per process, then runs the REAL arm task on the same (arm, argv) item."""
    if not _INSTALLED:
        _install()
        _INSTALLED.append(True)
    return REAL_TASK(item)


def _serial_run(argv, out):
    """Runs in a spawn child: the serial path (workers=1) through the stubbed task."""
    workers._arm_task = _stubbed_task
    return workers.run_arms(argv, out, workers=1)


# ---- A: the byte oracle ------------------------------------------------------------------

def test_the_pooled_arms_write_the_serial_bytes_for_inner_then_outer(tmp_path, monkeypatch, m0, stubbed, capfd):  # noqa: ARG001
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)  # the population is prepared once; both runs start from a copy of it
    serial, pooled = tmp_path / "serial", tmp_path / "pooled"
    shutil.copytree(out, serial)
    shutil.copytree(out, pooled)
    pins_file = tmp_path / "pins.json"
    pins_file.write_text(json.dumps(pins), encoding="utf-8")
    expected = _expected_file(tmp_path)
    monkeypatch.setenv(TMP_ENV, str(tmp_path))
    monkeypatch.setattr(workers, "_arm_task", _stubbed_task)
    for stage in ("inner", "outer"):
        argv = ["--stage", stage, "--out-dir", "unused", "--expected", str(expected), "--sources", f"{SOURCES_MODULE}:make",
                "--f-pins", str(pins_file), "--f-quotes", f"{SOURCES_MODULE}:quotes", "--no-ledger"]
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as executor:
            serial_doc = executor.submit(_serial_run, argv, str(serial)).result()
        capfd.readouterr()  # drop the serial child's output
        pooled_doc = workers.run_arms(argv, pooled, **PARALLEL)
        captured = capfd.readouterr()
        # children's stderr is not captured by _arm_task's stdout redirect, so it reaches fd 2 and the operator
        for arm in ARMS_ORDER:
            assert any(line.startswith(f"[size_mw] {stage} ") and line.endswith(f" model={arm}") for line in captured.err.splitlines())
        assert captured.err.count(f"[size_mw] stage={stage} end ") == len(ARMS_ORDER)
        assert pooled_doc == serial_doc
        assert [d["model"] for d in serial_doc["arms"]] == ARMS_ORDER
        assert [d["model"] for d in pooled_doc["arms"]] == ARMS_ORDER
        got, want = _tree(pooled), _tree(serial)
        assert set(got) == set(want)
        assert sorted(n for n in want if got[n] != want[n]) == []
        for arm in ARMS_ORDER:
            assert (serial / "models" / arm / "receipts" / f"{stage}_summary.json").is_file()
            assert (pooled / "models" / arm / "receipts" / f"{stage}_summary.json").is_file()


# ---- B: admission, before any arm or write ------------------------------------------------

@pytest.mark.parametrize("settings,message", [
    (dict(workers=2, worker_memory_bytes=2, memory_cap_bytes=3), "worker memory bound exceeds the caller cap"),  # 2 x 2 > 3
    (dict(workers=2), "worker pool settings are invalid"),  # the memory settings are missing
    (dict(workers=0, worker_memory_bytes=1, memory_cap_bytes=1), "worker pool settings are invalid"),
    (dict(workers=True, worker_memory_bytes=1, memory_cap_bytes=2), "worker pool settings are invalid"),  # a bool is not an int
], ids=["over_cap", "memory_missing", "zero_workers", "bool_workers"])
def test_admission_refuses_before_any_arm_starts_or_any_write(tmp_path, monkeypatch, settings, message):
    calls = []
    monkeypatch.setattr(workers, "_arm_task", lambda item: calls.append(item))
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        workers.run_arms([], out, **settings)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert message in str(caught.value)
    assert calls == [] and not out.exists()


# ---- C: M0's refusal is the run's refusal, and no other arm starts ------------------------

def test_an_m0_refusal_is_raised_and_no_other_arm_starts(tmp_path, monkeypatch):
    calls = []

    def fake(item):
        calls.append(item[0])
        return (item[0], 2, {"refused": "EXPERIMENT_IDENTITY_CONFLICT", "message": "x", "reason": "population_missing"})
    monkeypatch.setattr(workers, "_arm_task", fake)
    with pytest.raises(Refusal) as caught:
        workers.run_arms(["--stage", "inner"], tmp_path / "out")
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details == {"reason": "population_missing", "arm": "M0"}
    assert "M0: x" in str(caught.value)
    assert calls == ["M0"]


# ---- D: each distinct run_as runs once; a later arm's refusal names the arm ---------------

RUN_AS = {"M0": "M0", "BC": "BC", "M3": "M0", "E-log": "E-log", "N-log": "E-log", "Q_raw": "Q_raw"}  # M3 and N-log share a model


def _population(out):
    receipts.write_receipt(out / "receipts" / "population.json", {"arms": {arm: {"run_as": run_as} for arm, run_as in RUN_AS.items()}})


def _recorder(calls, refuse=None):
    """A fake arm task: records each (arm, argv) item; ``refuse`` names the arm that refuses (population_changed)."""
    def task(item):
        arm, _argv = item
        calls.append(item)
        if arm == refuse:
            return (arm, 2, {"refused": "EXPERIMENT_IDENTITY_CONFLICT", "message": "x", "reason": "population_changed"})
        return (arm, 0, {"stage": "inner", "model": arm, "months": 1, "output_months": 1})
    return task


def test_arms_sharing_a_model_run_once_in_design_order_after_m0(tmp_path, monkeypatch):
    out = tmp_path / "out"
    _population(out)
    calls = []
    monkeypatch.setattr(workers, "_arm_task", _recorder(calls))
    summary = workers.run_arms(["--stage", "inner"], out)
    assert [arm for arm, _ in calls] == ["M0", "BC", "E-log", "Q_raw"]
    for arm, argv in calls:
        assert argv[:2] == ["--stage", "inner"]
        assert argv[-6:] == ["--out-dir", str(out), "--model", arm, "--workers", "1"]
    assert summary == {"stage": "inner", "model": "all",
                       "arms": [{"stage": "inner", "model": m, "months": 1, "output_months": 1} for m in ("M0", "BC", "E-log", "Q_raw")]}


def test_a_later_arms_refusal_names_the_arm_and_no_arm_after_it_starts(tmp_path, monkeypatch):
    out = tmp_path / "out"
    _population(out)
    calls = []
    monkeypatch.setattr(workers, "_arm_task", _recorder(calls, refuse="BC"))
    with pytest.raises(Refusal) as caught:
        workers.run_arms(["--stage", "inner"], out)
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details == {"reason": "population_changed", "arm": "BC"}
    assert "BC: x" in str(caught.value)
    assert [arm for arm, _ in calls] == ["M0", "BC"]


# ---- E: the run.py gates of --model all and --workers ------------------------------------

def test_workers_go_only_with_model_all_on_the_inner_and_outer_stages(tmp_path, capsys, passed_guard):  # noqa: ARG001
    expected = _expected_file(tmp_path)
    cases = [_inner_argv(tmp_path, expected, "--model", "M0", "--workers", "2"),  # one arm with workers
             mprep._argv(tmp_path, expected) + ["--workers", "2"],  # prepare with workers
             mprep._argv(tmp_path, expected) + ["--model", "all"]]  # prepare with model all (the new check precedes the old one)
    for argv in cases:
        assert RUN_MODULE.main(argv) == 2
        refusal = json.loads(capsys.readouterr().out)
        assert refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "workers_need_all"
        assert "--model all and --workers > 1 go together, on the inner and outer stages only" in refusal["message"]
    assert not (tmp_path / "out").exists()


def test_model_all_with_workers_and_no_memory_flags_refuses_invalid_spec(tmp_path, capsys, passed_guard):  # noqa: ARG001
    code = RUN_MODULE.main(_inner_argv(tmp_path, _expected_file(tmp_path), "--model", "all", "--workers", "2"))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "INVALID_EXPERIMENT_SPEC"
    assert "worker pool settings are invalid" in refusal["message"]
    assert not (tmp_path / "out").exists()


def test_model_all_with_workers_refuses_on_the_real_guard_first(tmp_path, capsys):
    code = RUN_MODULE.main(_inner_argv(tmp_path, tmp_path / "missing.json", "--model", "all", "--workers", "2"))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and refusal["reason"] == "planned_row_missing"
    assert "no PLANNED row for EXP-191 in the ledger" in refusal["message"]  # size_mw_prereg's literal
    assert not (tmp_path / "out").exists()


def test_model_all_on_the_inner_stage_calls_run_arms_and_prints_only_its_document(tmp_path, monkeypatch, capsys, passed_guard):  # noqa: ARG001
    doc = {"stage": "inner", "model": "all", "arms": [{"stage": "inner", "model": "M0", "months": 1, "output_months": 1}]}
    seen = []

    def fake_run_arms(argv, out_dir, *, workers=1, worker_memory_bytes=None, memory_cap_bytes=None):
        seen.append((list(argv), out_dir, workers, worker_memory_bytes, memory_cap_bytes))
        return doc
    monkeypatch.setattr(workers, "run_arms", fake_run_arms)
    argv = _inner_argv(tmp_path, _expected_file(tmp_path), "--model", "all", "--workers", "2", "--worker-memory-bytes", "1", "--memory-cap-bytes", "2")
    assert RUN_MODULE.main(argv) == 0
    captured = capsys.readouterr()
    assert captured.out == json.dumps(doc) + "\n"  # exactly the one document
    assert seen == [(argv, str(tmp_path / "out"), 2, 1, 2)]
