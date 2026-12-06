"""EXP-189 inner resume, slice 3 (#3572): the fake draws and the anchor are committed units under resume/inner_fake/. The oracle is
the uninterrupted workers=1 run, and the whole output tree outside resume/ must match it byte for byte.

The F-driver checks share one oracle run and one stopped run: the stopped run is copied before any resume, so each resume starts
from the same state. Each spy or patch lives in its own ``monkeypatch.context()`` so steps do not leak into each other."""
import functools
import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from experiments import size_width_errmodel as errmodel
from experiments import size_width_fake as fake
from experiments import size_width_resume as resume
from experiments import size_width_tuning as tuning
from experiments import size_width_workers as workers_mod
from experiments.size_pnl_shortvol import Refusal
from experiments.size_width_f_quotes import FQuotes
from tests.v2.research import test_size_width_fake as fk
from tests.v2.research.test_size_width_draw_workers import (  # noqa: F401 (m0, stubbed, bounded and registered_windows are fixtures)
    PARALLEL, _f_init, _inner, _stubbed_worker_init, _world, bounded, m0, registered_windows, stubbed)
from tests.v2.research.test_size_width_sweep import _small_window

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
UNITS = 4  # three draws and the anchor


def _setup(monkeypatch):
    """The F stage as the draw workers test runs it, with three draws (the protocol count is patched; admit_draws reads it at call time)."""
    monkeypatch.setattr(workers_mod, "_sweep_init", _f_init)
    monkeypatch.setattr(workers_mod, "_init", _stubbed_worker_init)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 3)
    monkeypatch.setattr(fake, "run_fake", functools.partial(fake.run_fake, n=3))
    monkeypatch.setattr(errmodel, "fit", lambda pred, label: dict(fk.C_MODEL))
    monkeypatch.setattr(fake, "calibration", lambda *a, **k: {"ok": True, "rmse_rel": 0.0, "mae_rel": 0.0})


def _tree(out):
    """Every file under ``out`` outside resume/, by relative path, with its bytes."""
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file() and p.relative_to(out).parts[0] != "resume"}


def _stopped(monkeypatch, k, run):
    """``run()`` stopped once unit k is committed: the k-th Units.save raises KeyboardInterrupt after it has saved."""
    real, saved = resume.Units.save, []

    def save(self, value):
        real(self, value)
        saved.append(value)
        if len(saved) == k: raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(resume.Units, "save", save)
        with pytest.raises(KeyboardInterrupt): run()


def _spy_draws(monkeypatch):
    """Records the draw number of every fake.run_draw call (the real one still runs)."""
    seen, real = [], fake.run_draw

    def spy(months, table, labels, model, d, *args, **kwargs):
        seen.append(d)
        return real(months, table, labels, model, d, *args, **kwargs)
    monkeypatch.setattr(fake, "run_draw", spy)
    return seen


def _spy_anchor(monkeypatch):
    """Records every fake.run_anchor call (the real one still runs)."""
    seen, real = [], fake.run_anchor

    def spy(*args, **kwargs):
        seen.append(True)
        return real(*args, **kwargs)
    monkeypatch.setattr(fake, "run_anchor", spy)
    return seen


# ---- F driver: a stop after the first unit, then a rerun, writes the oracle's bytes ----------------

# six real F inner runs (oracle, stopped, serial resume, completed rerun, pooled, tally-dropped): over the 600s default on CI
@pytest.mark.test_timeout(1800)
def test_f_driver_stop_and_resume_steps_write_the_oracle_tree(tmp_path, monkeypatch, m0, stubbed, capsys):
    """One oracle run and one run stopped after unit 1, copied for the pooled and bitten steps. Steps:
    1. resume ``out`` serially; 2. rerun the completed ``out``; 3. resume ``pooled`` with workers; 4. resume ``bitten`` with the
    restored tallies dropped, which must change the anchor_c_nontrades counts."""
    _setup(monkeypatch)
    frames, pins, src = _world(tmp_path, monkeypatch)
    oracle, out = tmp_path / "oracle", tmp_path / "out"
    pooled, bitten = tmp_path / "pooled", tmp_path / "bitten"
    _inner(src, oracle, pins, frames, [])
    oracle_tree = _tree(oracle)
    assert "report_inputs/inner/coverage.parquet" in oracle_tree, "the oracle has no coverage output"
    _stopped(monkeypatch, 1, lambda: _inner(src, out, pins, frames, []))
    shutil.copytree(out, pooled)
    shutil.copytree(out, bitten)

    # step 1: serial resume of the stopped run computes only the remaining draws and the anchor
    with monkeypatch.context() as m:
        drawn, anchored = _spy_draws(m), _spy_anchor(m)
        builds, real_build = [], FQuotes._build

        def build(self, chunk, side):
            builds.append((self._key, side))
            return real_build(self, chunk, side)
        m.setattr(FQuotes, "_build", build)
        capsys.readouterr()
        _inner(src, out, pins, frames, [])
        err = capsys.readouterr().err
        assert f"restored 1/{UNITS} units pass=inner_fake" in err, "step 1: unit 1 was not restored"
        assert drawn == [1, 2] and anchored == [True], f"step 1: computed draws {drawn} and anchors {anchored}"
        assert any(side == "entry" for _key, side in builds), "step 1: no entry table was built"
        entry_builds = [pair for pair in builds if pair[1] == "entry"]
        assert len(entry_builds) == len(set(entry_builds)), f"step 1: an entry table was built twice: {entry_builds}"
        assert _tree(out) == oracle_tree, "step 1: serial resume tree differs from the oracle"

    # step 2: rerunning the completed run restores all units and computes no draw and no anchor
    with monkeypatch.context() as m:
        drawn, anchored = _spy_draws(m), _spy_anchor(m)
        capsys.readouterr()
        _inner(src, out, pins, frames, [])
        err = capsys.readouterr().err
        assert f"restored {UNITS}/{UNITS} units pass=inner_fake" in err, "step 2: not all units were restored"
        assert drawn == [] and anchored == [], f"step 2: recomputed draws {drawn} and anchors {anchored}"
        assert _tree(out) == oracle_tree, "step 2: rerun tree differs from the oracle"

    # step 3: resuming the stopped copy with workers restores unit 1 and has no worker failure
    capsys.readouterr()
    _inner(src, pooled, pins, frames, [], **PARALLEL)
    err = capsys.readouterr().err
    assert f"restored 1/{UNITS} units pass=inner_fake" in err, "step 3: unit 1 was not restored"
    assert "failed in a worker" not in err, "step 3: a worker failed"
    assert _tree(pooled) == oracle_tree, "step 3: parallel resume tree differs from the oracle"

    # step 4: restored tallies dropped; the anchor_c_nontrades counts must then differ from the oracle's
    real_restore = resume.Units.restore
    with monkeypatch.context() as m:
        m.setattr(resume.Units, "restore", lambda self: [(scores, []) for scores, _tally in real_restore(self)])
        _inner(src, bitten, pins, frames, [])
    name = "report_inputs/inner/anchor_c_nontrades.parquet"
    assert name in oracle_tree, "step 4: the oracle has no anchor_c_nontrades output"
    assert _tree(bitten)[name] != oracle_tree[name], "step 4: dropping restored tallies did not change anchor_c_nontrades"


# ---- resume.Units, directly (no pricing) ----------------------------------------------------------

class _Quotes:
    """A stand-in quote adapter: ``log`` is what it has read so far, ``replayed`` the states it was asked to replay."""
    def __init__(self):
        self.log, self.replayed = [], []

    def mark(self):
        return len(self.log)

    def since(self, mark):
        return self.log[mark:]

    def replay(self, state):
        self.replayed.append(state)


def _units_at(out, units=None, quotes=None):
    units = [(f"draw_{d:04d}", {"draw": d}) for d in range(2)] + [("anchor", {"anchor": True})] if units is None else units
    return resume.Units(out, "inner_fake", units, {"stage": "inputs"}, "scope-1", quotes=quotes)


def _unit_dir(out):
    return out / "resume" / "inner_fake"


def test_units_round_trip_restores_the_values_in_unit_order(tmp_path):
    first = _units_at(tmp_path)
    assert first.restore() == []
    first.save({"a": 1})
    first.save(("b", [2]))
    again = _units_at(tmp_path)
    assert again.restore() == [{"a": 1}, ("b", [2])]
    again.save("anchor value")
    assert _units_at(tmp_path).restore() == [{"a": 1}, ("b", [2]), "anchor value"]


def test_a_saved_unit_refuses_resume_binding_changed_for_other_inputs_scope_or_code(tmp_path, monkeypatch):
    units = _units_at(tmp_path)
    units.restore()
    units.save("v0")
    unit_list = [("draw_0000", {"draw": 0}), ("draw_0001", {"draw": 1}), ("anchor", {"anchor": True})]

    def assert_refused(changed):
        with pytest.raises(Refusal) as caught:
            changed.restore()
        assert caught.value.code == CONFLICT and caught.value.details["reason"] == "resume_binding_changed"
        assert "bound to other inputs" in str(caught.value)
    assert_refused(resume.Units(tmp_path, "inner_fake", unit_list, {"stage": "other"}, "scope-1"))
    assert_refused(resume.Units(tmp_path, "inner_fake", unit_list, {"stage": "inputs"}, "scope-2"))
    with monkeypatch.context() as m:
        m.setattr(resume, "code_hash", lambda: "other-code-hash")
        assert_refused(_units_at(tmp_path))


def test_a_unit_stopped_before_its_receipt_is_not_committed_and_is_replaced(tmp_path, monkeypatch):
    units = _units_at(tmp_path)
    units.restore()
    units.save("v0")

    def boom(*args, **kwargs):
        raise RuntimeError("receipt write failed")
    with monkeypatch.context() as m:
        m.setattr(resume.receipts, "write_receipt", boom)
        with pytest.raises(RuntimeError): units.save("lost")
    assert (_unit_dir(tmp_path) / "draw_0001.pkl").exists()
    assert not (_unit_dir(tmp_path) / "draw_0001.json").exists()

    again = _units_at(tmp_path)
    assert again.restore() == ["v0"]  # the orphan state is not committed, and it is no refusal
    again.save("v1-new")
    assert _units_at(tmp_path).restore() == ["v0", "v1-new"]


def test_save_stores_the_quotes_since_the_mark_and_restore_replays_them_in_order(tmp_path):
    quotes = _Quotes()
    units = _units_at(tmp_path, quotes=quotes)
    units.restore()
    quotes.log.append("x1")
    units.save("v0")
    quotes.log.extend(["x2", "x3"])
    units.save("v1")
    replay = _Quotes()
    assert _units_at(tmp_path, quotes=replay).restore() == ["v0", "v1"]
    assert replay.replayed == [["x1"], ["x2", "x3"]]


def test_a_changed_unit_key_refuses_resume_binding_changed(tmp_path):
    units = _units_at(tmp_path)
    units.restore()
    units.save("v0")
    changed = _units_at(tmp_path, units=[("draw_0000", {"draw": 9}), ("draw_0001", {"draw": 1}), ("anchor", {"anchor": True})])
    with pytest.raises(Refusal) as caught:
        changed.restore()
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "resume_binding_changed"
    assert "bound to other inputs" in str(caught.value)


def test_a_gap_in_the_units_refuses_resume_state_invalid(tmp_path):
    units = _units_at(tmp_path)
    units.restore()
    units.save("v0")
    units.save("v1")
    (_unit_dir(tmp_path) / "draw_0000.json").unlink()
    with pytest.raises(Refusal) as caught:
        _units_at(tmp_path).restore()
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "resume_state_invalid"
    assert "not the first units" in str(caught.value)


def test_altered_state_bytes_refuse_resume_state_invalid_before_unpickling(tmp_path, monkeypatch):
    units = _units_at(tmp_path)
    units.restore()
    units.save("v0")
    pkl = _unit_dir(tmp_path) / "draw_0000.pkl"
    data = bytearray(pkl.read_bytes())
    data[len(data) // 2] ^= 0xFF  # the same size, other bytes
    pkl.write_bytes(bytes(data))
    refused, real = bytes(data), pickle.loads

    def loads(raw):
        assert raw != refused, "an altered unit state was unpickled"
        return real(raw)
    monkeypatch.setattr(resume, "pickle", SimpleNamespace(dumps=pickle.dumps, loads=loads, HIGHEST_PROTOCOL=pickle.HIGHEST_PROTOCOL))
    with pytest.raises(Refusal) as caught:
        _units_at(tmp_path).restore()
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "resume_state_invalid"
    assert "does not match its receipt" in str(caught.value)


def test_an_unknown_json_in_the_unit_dir_refuses_resume_state_invalid(tmp_path):
    units = _units_at(tmp_path)
    units.restore()
    units.save("v0")
    (_unit_dir(tmp_path) / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(Refusal) as caught:
        _units_at(tmp_path).restore()
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "resume_state_invalid"
    assert "not the first units" in str(caught.value)


# ---- run_fake with the anchor as an item -----------------------------------------------------------

def test_run_fake_with_anchor_returns_the_direct_anchor_with_no_pool(tmp_path, monkeypatch):
    _small_window(monkeypatch)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 2)
    monkeypatch.setattr(tuning, "FAKE_SIM_DRAWS", fk.DRAW)
    table, labels, model = fk._world()
    months, sessions = fk._months()
    res = fake.run_fake(months, table, labels, model, sessions, tmp_path, "hash-1", n=2, draws=fk.DRAW, anchor=True)
    assert res["anchor"] == fake.run_anchor(months, table, labels, sessions, draws=fk.DRAW)


def test_a_stop_between_the_anchor_state_and_its_receipt_reruns_over_the_written_tuning_c(tmp_path, monkeypatch, capsys):
    """The anchor's state file is committed but its receipt is not: the rerun restores the two draws, computes only the anchor,
    and gives the oracle's result, tuning_C bytes and anchor counts."""
    _small_window(monkeypatch)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 2)
    monkeypatch.setattr(tuning, "FAKE_SIM_DRAWS", fk.DRAW)
    table, labels, model = fk._world()
    months, sessions = fk._months()

    def run(out, counts):
        checkpoint = functools.partial(resume.Units, out, "inner_fake", inputs={"stage": "inputs"}, scope="s")
        return fake.run_fake(months, table, labels, model, sessions, out, "hash-1", n=2, draws=fk.DRAW, anchor=True,
                             checkpoint=checkpoint, on_anchor_counts=counts.append)
    a, b = tmp_path / "a", tmp_path / "b"
    oracle_counts = []
    oracle = run(a, oracle_counts)
    oracle_tuning = (a / "receipts" / "tuning_C.json").read_bytes()

    real_write = resume.receipts.write_receipt

    def write_receipt(path, *args, **kwargs):
        if Path(path).name == "anchor.json": raise RuntimeError("anchor receipt write failed")
        return real_write(path, *args, **kwargs)

    # step 2: the stop lands after the anchor's state file and before its receipt
    with monkeypatch.context() as m:
        m.setattr(resume.receipts, "write_receipt", write_receipt)
        with pytest.raises(RuntimeError): run(b, [])
    assert (b / "receipts" / "tuning_C.json").read_bytes() == oracle_tuning
    assert (b / "resume" / "inner_fake" / "anchor.pkl").exists()
    assert not (b / "resume" / "inner_fake" / "anchor.json").exists()

    # step 3: the rerun, unpatched, restores 2 of 3 units and finishes as the oracle did
    rerun_counts = []
    capsys.readouterr()
    result = run(b, rerun_counts)
    err = capsys.readouterr().err
    assert "restored 2/3 units pass=inner_fake" in err, "the rerun did not restore the two draws"
    assert result == oracle, "the rerun result differs from the oracle"
    assert (b / "receipts" / "tuning_C.json").read_bytes() == oracle_tuning, "the rerun changed tuning_C"
    assert len(rerun_counts) == len(oracle_counts), "the rerun has a different number of anchor count frames"
    for got, want in zip(rerun_counts, oracle_counts):
        pd.testing.assert_frame_equal(got, want)
    assert (b / "resume" / "inner_fake" / "anchor.json").exists()


class _Stop(Exception):
    """The sentinel a stand-in checkpoint's restore raises, so run_fake stops before any unit is computed."""


def _stop():
    raise _Stop()


def test_run_fake_builds_the_unit_keys_and_computes_no_draw(tmp_path, monkeypatch):
    _small_window(monkeypatch)
    monkeypatch.setattr(tuning, "FAKE_DRAWS", 2)
    monkeypatch.setattr(tuning, "FAKE_SIM_DRAWS", fk.DRAW)
    monkeypatch.setattr(fake, "calibration", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(fake, "run_draw", lambda *a, **k: pytest.fail("no draw before restore"))
    monkeypatch.setattr(fake, "run_anchor", lambda *a, **k: pytest.fail("no anchor before restore"))
    table, labels, model = fk._world()
    months, sessions = fk._months()

    def units_of(model_dict, **kwargs):
        recorded = []

        def checkpoint(units):
            recorded.append(list(units))
            return SimpleNamespace(restore=_stop)
        with pytest.raises(_Stop):
            fake.run_fake(months, table, labels, model_dict, sessions, tmp_path, "hash-1", n=2, draws=fk.DRAW,
                          anchor=True, checkpoint=checkpoint, **kwargs)
        assert len(recorded) == 1
        return recorded[0]

    units = units_of(model)
    assert [name for name, _key in units] == ["draw_0000", "draw_0001", "anchor"]
    assert units[0][1] == {"draw": 0, "model": content_hash(model), "sim_draws": fk.DRAW, "counts": False}
    assert units[1][1] == {"draw": 1, "model": content_hash(model), "sim_draws": fk.DRAW, "counts": False}
    assert units[2][1] == {"anchor": True, "sim_draws": fk.DRAW, "counts": False}

    counted = units_of(model, on_counts=[])
    assert counted[0][1]["counts"] is True and counted[1][1]["counts"] is True
    assert counted[2][1]["counts"] is False

    changed_model = {**model, "s": model["s"] + 0.1}
    changed = units_of(changed_model)
    assert changed[0][1]["model"] == content_hash(changed_model)
    assert changed[0][1]["model"] != units[0][1]["model"]
