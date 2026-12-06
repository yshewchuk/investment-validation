"""EXP-189 #3524: the inner width_flex months scored in the pool, and the anchor as one more fake-draw task. The oracle is always the serial path (parallel None).

The fallback runs on the hand-computation fixture's OracleStub, put on the shortvol module: a spawn worker sees no parent monkeypatch, so each worker initializer below applies the stubs and then calls the real ``_init`` or ``_sweep_init``."""
import multiprocessing
import tempfile

import numpy as np
import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import size_pnl_shortvol as sv
from experiments import size_width_band
from experiments import size_width_fake as fake
from experiments import size_width_flex as flex
from experiments import size_width_tuning as tuning
from experiments import size_width_workers as workers_mod
from experiments.size_width_band import PHIS, write_bands
from experiments.size_width_sweep import Sweep
from tests.v2.research import test_size_width_fake as fk
from tests.v2.research.test_size_width_draw_workers import _small_window_init
from tests.v2.research.test_size_width_flex import OracleStub, _factors
from tests.v2.research.test_size_width_sweep import _small_window
from tests.v2.research.test_size_width_workers import PARALLEL

NAME = "CND-PS"
SHORTVOL = ("simulate", "score_events", "resolve", "decide", "score", "secured")
SPANS = {"T1": ("2023-08-01", "2023-08-02"), "R1": ("2023-09-05", "2023-09-06"),
         "T2": ("2024-02-01", "2024-02-02"), "R2": ("2024-03-05", "2024-03-06"),
         "T3": ("2025-02-01", "2025-02-02"), "R3": ("2025-03-05", "2025-03-06")}
SESSIONS = {eid: (pd.Timestamp(a), pd.Timestamp(b)) for eid, (a, b) in SPANS.items()}
_REAL_INIT = workers_mod._init


def _months():
    """Six one-event months: T events are taken at production width; R events (pred_move 5.0) are declined ladder_too_coarse there."""
    return [({"event_id": np.array([eid])}, pd.DataFrame({"event_id": [eid], "event_date": [pd.Timestamp(a)], "pred_move": [5.0], "mcap_usd": [20e9]}), True)
            for eid, (a, _b) in SPANS.items()]


def _bands():
    """NAME's B curve has a band at each phi (the hand-computation fixture's); every other structure has none."""
    none = {"lo": None, "hi": None, "peak_k": None, "flags": ["no_positive_peak"]}
    band = {"0.8": {"lo": 0.5, "hi": 3.0, "peak_k": 1.0, "flags": []}, "0.9": {"lo": 0.5, "hi": 1.0, "peak_k": 1.0, "flags": []},
            "0.95": {"lo": 1.1, "hi": 3.0, "peak_k": 1.5, "flags": []}}
    body = {n: {"primary": "B", "curves": {"B": {str(p): none for p in PHIS}}} for n in sv.NAMES}
    body[NAME] = {"primary": "B", "curves": {"B": band}}
    return body


def _stub_sv(monkeypatch):
    for name in SHORTVOL: monkeypatch.setattr(sv, name, getattr(OracleStub, name))


def _setup(tmp_path, monkeypatch):
    """The oracle seam on sv, a recovering tuning_band receipt, and the no-fallback base over every month (the inner stage reads the first four)."""
    _stub_sv(monkeypatch)
    monkeypatch.setattr(size_width_band, "MIN_RECOVERED", 1)
    write_bands(tmp_path, _bands(), "H")
    months = _months()
    base = Sweep(ladder=True, pricing=sv)
    for chunk, events, _output in months: base.add_month(chunk, events, None, output=True, sessions=SESSIONS)
    return months, base


def _no_pool(start):
    """The pool a flex month is scored with: the oracle ignores it, so none is built."""
    return None


def _serial(months):
    return [(chunk, events, output, None) for chunk, events, output in months]


def _stack(log):
    return pd.concat(list(log), ignore_index=True) if len(log) else pd.DataFrame()


def _tuning_c(out):
    return (out / "receipts" / "tuning_C.json").read_bytes()


def _oracle_init(*args):
    """Spawn worker: the oracle functions on the shortvol module, then the real initializer."""
    for name in SHORTVOL: setattr(sv, name, getattr(OracleStub, name))
    _REAL_INIT(*args)


def _failing_init(*args):
    """Spawn worker: as _oracle_init, but simulate raises on the month that holds T2, so that month fails in the worker."""
    real = OracleStub.simulate

    def simulate(chunk, events, pool, **kw):
        if "T2" in set(events["event_id"].astype(str)): raise RuntimeError("simulate refused in the worker")
        return real(chunk, events, pool, **kw)
    _oracle_init(*args)
    sv.simulate = simulate


def _refused(*args, **kwargs):
    raise RuntimeError("anchor refused")


def _refusing_anchor_init(run, meta, recipe):
    """Spawn worker: run_anchor raises, so the anchor fails in the worker and the parent recomputes it."""
    fake.run_anchor = _refused
    _small_window_init(run, meta, recipe)


# ---- the inner width_flex stage in the pool ----------------------------------

def test_inner_width_flex_scored_in_workers_gives_the_serial_result_and_sweeps(tmp_path, monkeypatch, capsys):
    months, base = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(workers_mod, "_init", _oracle_init)
    serial = flex.inner({"production": _factors()}, _serial(months[:4]), 4, base, tmp_path, "H", SESSIONS, sv)
    serial_sweeps = flex._run({"production": _factors()}, _serial(months[:4]), 4, tmp_path, "H", SESSIONS, sv, False, "serial")
    capsys.readouterr()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    pooled = flex.inner({"production": _factors()}, months[:4], 4, base, tmp_path, "H", SESSIONS, sv, pool_for=_no_pool, parallel=PARALLEL)
    err = capsys.readouterr().err
    pooled_sweeps = flex._run({"production": _factors()}, months[:4], 4, tmp_path, "H", SESSIONS, sv, False, "pooled", pool_for=_no_pool, parallel=PARALLEL)
    assert any(t["rho"] is not None for phi in PHIS for t in serial_sweeps["production"][phi].trials)  # not vacuous: a fallback recovers
    assert pooled == serial
    for phi in PHIS:
        got, want = pooled_sweeps["production"][phi], serial_sweeps["production"][phi]
        assert list(got.trials) == list(want.trials)
        assert set(got.taken) == set(want.taken)
        for key in want.taken: pd.testing.assert_frame_equal(_stack(got.taken[key]), _stack(want.taken[key]))
    assert "inner flex" in err and "recomputing in the parent" not in err
    assert multiprocessing.active_children() == []
    assert list(scratch.iterdir()) == []


def test_a_month_that_fails_in_a_flex_worker_is_recomputed_in_the_parent_and_gives_the_serial_result(tmp_path, monkeypatch, capsys):
    months, base = _setup(tmp_path, monkeypatch)
    serial = flex.inner({"production": _factors()}, _serial(months[:4]), 4, base, tmp_path, "H", SESSIONS, sv)
    capsys.readouterr()
    monkeypatch.setattr(workers_mod, "_init", _failing_init)
    pooled = flex.inner({"production": _factors()}, months[:4], 4, base, tmp_path, "H", SESSIONS, sv, pool_for=_no_pool, parallel=PARALLEL)
    err = capsys.readouterr().err
    assert pooled == serial
    assert "recomputing in the parent" in err


@pytest.mark.parametrize("parallel, pool_for, pricing, message, reason", [
    (dict(workers=3, worker_memory_bytes=10, memory_cap_bytes=20), _no_pool, sv, "worker memory bound exceeds the caller cap", None),
    (PARALLEL, None, sv, "workers need pool_for", "workers_pool"),
    (PARALLEL, _no_pool, object(), "workers cannot rebuild this pricing", "workers_pricing"),
], ids=["over_cap", "no_pool_for", "unrebuildable_pricing"])
def test_flex_inner_refuses_before_any_fallback_sweep_or_write(parallel, pool_for, pricing, message, reason, tmp_path, monkeypatch):
    monkeypatch.setattr(flex, "FallbackSweep", lambda *a, **k: pytest.fail("no fallback sweep before the refusal"))
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        flex.inner({"production": _factors()}, _months(), 4, None, out, "H", SESSIONS, pricing, pool_for=pool_for, parallel=parallel)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.message == message
    if reason is not None: assert caught.value.problem.details["reason"] == reason
    assert not out.exists()


def test_scored_refuses_unrebuildable_pricing_before_any_scratch(monkeypatch):
    monkeypatch.setattr(workers_mod.tempfile, "TemporaryDirectory", lambda *a, **k: pytest.fail("no scratch before the refusal"))
    monkeypatch.setattr(workers_mod, "_write", lambda *a, **k: pytest.fail("no write before the refusal"))
    sweep = Sweep(pricing=object())
    with pytest.raises(OpsError) as caught:
        list(workers_mod.scored(_months(), sweep, _no_pool, PARALLEL, "test"))
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.message == "workers cannot rebuild this pricing"
    assert caught.value.problem.details["reason"] == "workers_pricing"


# ---- the anchor as one more fake-draw task -----------------------------------

def test_run_fake_anchor_in_the_pool_gives_the_serial_anchor_and_tuning_c(tmp_path, monkeypatch, capsys):
    _small_window(monkeypatch)
    monkeypatch.setattr(workers_mod, "_sweep_init", _small_window_init)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 2)
    monkeypatch.setattr(tuning, "FAKE_SIM_DRAWS", fk.DRAW)
    table, labels, model = fk._world()
    months, sessions = fk._months()
    serial = fake.run_fake(months, table, labels, model, sessions, tmp_path / "serial", "hash-1", n=2, draws=fk.DRAW)
    plain = fake.run_fake(months, table, labels, model, sessions, tmp_path / "plain", "hash-1", n=2, draws=fk.DRAW, anchor=True)
    anchor = fake.run_anchor(months, table, labels, sessions, draws=fk.DRAW)
    # run_fake(anchor=True) returns the anchor even in serial mode; anchor=False returns none
    assert "anchor" not in serial
    assert plain["anchor"] == anchor
    capsys.readouterr()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    pooled = fake.run_fake(months, table, labels, model, sessions, tmp_path / "pooled", "hash-1", n=2, draws=fk.DRAW, parallel=PARALLEL, anchor=True)
    err = capsys.readouterr().err
    assert pooled["anchor"] == anchor
    assert _tuning_c(tmp_path / "pooled") == _tuning_c(tmp_path / "serial")
    assert "anchor elapsed" in err and "recomputing in the parent" not in err
    assert multiprocessing.active_children() == []
    assert list(scratch.iterdir()) == []


def test_an_anchor_that_fails_in_the_worker_and_the_parent_leaves_tuning_c_and_no_anchor_counts(tmp_path, monkeypatch, capsys):
    _small_window(monkeypatch)
    monkeypatch.setattr(workers_mod, "_sweep_init", _refusing_anchor_init)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 2)
    monkeypatch.setattr(tuning, "FAKE_SIM_DRAWS", fk.DRAW)
    table, labels, model = fk._world()
    months, sessions = fk._months()
    fake.run_fake(months, table, labels, model, sessions, tmp_path / "serial", "hash-1", n=2, draws=fk.DRAW)
    capsys.readouterr()
    monkeypatch.setattr(fake, "run_anchor", _refused)
    counts = []
    with pytest.raises(RuntimeError, match="anchor refused"):
        fake.run_fake(months, table, labels, model, sessions, tmp_path / "pooled", "hash-1", n=2, draws=fk.DRAW, parallel=PARALLEL, anchor=True, on_anchor_counts=counts.append)
    err = capsys.readouterr().err
    assert _tuning_c(tmp_path / "pooled") == _tuning_c(tmp_path / "serial")
    assert counts == []
    assert "recomputing in the parent" in err
    assert multiprocessing.active_children() == []
