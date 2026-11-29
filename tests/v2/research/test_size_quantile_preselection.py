"""EXP-190 W6: the pre-selection binding (a spec declaring selection_binding: pre_selection) on synthetic data only (no
data/, no catalog, no ledger writes). Expected values are literals or hashes written here, never produced by the code
under test."""
import json
from types import SimpleNamespace

import pytest

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from experiments import size_quantile_b3 as b3mod
from experiments import size_quantile_binding as binding
from experiments import size_quantile_run as run_mod
from experiments import size_quantile_sources as qsrc
from experiments import size_quantile_stage_a as stage_a
from tests.v2.research import test_size_quantile_b3 as tb3
from tests.v2.research import test_size_quantile_binding as tbind
from tests.v2.research import test_size_quantile_run as rt
from tests.v2.research import test_size_quantile_sources as tsrc
from tests.v2.research import test_size_quantile_stage_a as base
from tests.v2.research.test_size_quantile_sources import world  # noqa: F401  (fixture)

PRE = "pre_selection"
QCOLS = ["q10", "q25", "q40", "q50", "q60", "q75", "q90"]
SELECTION_ABSENT_YEARS = {"2023": "selection_absent", "2024": "selection_absent", "2025": "selection_absent"}


def _raise(*_args, **_kwargs):
    raise AssertionError("the pre-selection binding reads nothing")


# --------------------------------------------------------------------------
# 1. bind_b3
# --------------------------------------------------------------------------


def test_pre_selection_binding_is_the_selection_absent_record():
    assert binding.bind_b3(tbind._plan(), None, binding_mode=PRE) == {
        "plan_id": "P1", "m3_candidate_id": None, "b3_candidate_id": None, "rule": "selection_absent", "kind": None,
        "m3_pinball_p50_from_mae": None, "m3_band_status": "selection_absent", "m3_band": []}


def test_pre_selection_refuses_a_selection_or_a_report():
    plan = tbind._plan()
    sel = tbind._selection("HM2", [tbind._ok("HM2", 1.0)])
    assert tbind._reason(lambda: binding.bind_b3(plan, sel, binding_mode=PRE)) == "selection_binding_mismatch"
    assert tbind._reason(lambda: binding.bind_b3(plan, None, {"plan_id": "P1"}, binding_mode=PRE)) == \
        "selection_binding_mismatch"


def test_pre_selection_malformed_plan_is_m3_unbound():
    assert tbind._reason(lambda: binding.bind_b3({"candidates": []}, None, binding_mode=PRE)) == "m3_unbound"


def test_selected_mode_never_infers_pre_selection_from_a_missing_or_stored_record():
    plan = tbind._plan()
    assert tbind._reason(lambda: binding.bind_b3(plan, None)) == "m3_unbound"
    assert tbind._reason(lambda: binding.bind_b3(plan, None, binding_mode=None)) == "m3_unbound"
    stored = {"binding_mode": PRE, "selections": []}
    assert tbind._reason(lambda: binding.bind_b3(plan, stored)) == "v14_selection_mismatch"


# --------------------------------------------------------------------------
# 2-3. bind_series and b3_quantiles on the pre-selection binding
# --------------------------------------------------------------------------


def test_pre_selection_series_binds_no_year_and_reads_nothing():
    plan = tbind._plan()
    bound = binding.bind_b3(plan, None, binding_mode=PRE)
    out = b3mod.bind_series(plan, _raise, bound, _raise)
    assert out["years"] == SELECTION_ABSENT_YEARS and out["b3_candidate_id"] is None
    assert len(out["series"]) == 0
    assert out["binding"] == content_hash({"plan_id": "P1", "b3_candidate_id": None, "years": [
        ["2023", "selection_absent", None], ["2024", "selection_absent", None], ["2025", "selection_absent", None]]})
    assert out["series_hash"] == content_hash([])


def test_pre_selection_b3_quantiles_are_all_not_testable_with_nan_quantiles():
    table, labels = tb3._world()
    plan = tbind._plan()
    events = tb3._events(table)
    bound = b3mod.bind_series(plan, _raise, binding.bind_b3(plan, None, binding_mode=PRE), _raise)
    out = b3mod.b3_quantiles(table, labels, events, bound)
    assert len(out) > 0 and out.index.equals(events.index)
    assert (out["reason"] == "not_testable").all()
    assert out[QCOLS].isna().all().all()
    assert (out["n_rows"] == 0).all()


# --------------------------------------------------------------------------
# 4. load_sealed_panel seal check (the sources fixture `world` records every call)
# --------------------------------------------------------------------------


def test_require_seal_refuses_before_any_snapshot_admission_or_panel_read(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(qsrc, "read_record", lambda conn, store, run_id, slot: None)
    with pytest.raises(OpsError) as exc:
        qsrc.load_sealed_panel(tsrc.CONN, tsrc.STORE, tsrc.SPEC, tsrc.PLAN_REF, require_seal=True)
    assert base._refusal(exc) == ("EXPERIMENT_IDENTITY_CONFLICT", "seal_unavailable")
    assert world.calls == ["registration", "plan"]


def test_require_seal_with_a_recorded_seal_loads_and_reads_the_driver_seal_slot(world, monkeypatch):  # noqa: F811
    seen = []

    def read_record(conn, store, run_id, slot):
        seen.append((run_id, slot))
        return "SEAL"
    monkeypatch.setattr(qsrc, "read_record", read_record)
    sealed = qsrc.load_sealed_panel(tsrc.CONN, tsrc.STORE, tsrc.SPEC, tsrc.PLAN_REF, require_seal=True)
    assert seen == [("RUN", "driver-seal")]
    assert [e["event_id"] for e in sealed["events"]] == ["e4", "e1", "e2"]


def test_default_loading_never_reads_the_seal(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(qsrc, "read_record", _raise)
    sealed = qsrc.load_sealed_panel(tsrc.CONN, tsrc.STORE, tsrc.SPEC, tsrc.PLAN_REF)
    assert [e["event_id"] for e in sealed["events"]] == ["e4", "e1", "e2"]


# --------------------------------------------------------------------------
# 5. load_inputs: the selection record is never read in pre-selection
# --------------------------------------------------------------------------


def test_pre_selection_load_inputs_never_reads_the_selection_and_requires_the_seal(monkeypatch):
    rt._patch_load(monkeypatch, [])
    seen = {}
    sealed = {"snapshot": SimpleNamespace(snapshot_id="SNAP"), "repository": "REPO", "as_of_month": "2025-12-01",
              "plan": {"plan_id": "P", "anchor": {"run_id": "RUN"}}, "binding": "SB"}

    def load_sealed(conn, store, spec, ref, **kwargs):
        seen["require_seal"] = kwargs["require_seal"]
        return sealed

    def read_record(conn, store, run_id, slot):
        raise AssertionError(f"no slot may be read in the pre-selection binding: {slot}")
    monkeypatch.setattr(run_mod, "load_sealed_panel", load_sealed)
    monkeypatch.setattr(run_mod, "read_record", read_record)
    monkeypatch.setattr(run_mod, "bind_b3", binding.bind_b3)
    monkeypatch.setattr(run_mod, "bind_series", b3mod.bind_series)
    out = run_mod.load_inputs(rt.CFG, rt._Conn(), object(), binding_mode=PRE)
    assert seen == {"require_seal": True}
    assert out["b3"]["rule"] == "selection_absent" and out["b3"]["b3_candidate_id"] is None
    assert out["b3"]["m3_candidate_id"] is None and out["b3"]["years"] == SELECTION_ABSENT_YEARS


def test_selected_load_inputs_does_not_require_the_seal_and_reads_the_selection(monkeypatch):
    rt._patch_load(monkeypatch, [])
    seen = {}
    sealed = {"snapshot": SimpleNamespace(snapshot_id="SNAP"), "repository": "REPO", "as_of_month": "2025-12-01",
              "plan": {"plan_id": "P", "anchor": {"run_id": "RUN"}}, "binding": "SB"}

    def load_sealed(conn, store, spec, ref, **kwargs):
        seen["require_seal"] = kwargs["require_seal"]
        return sealed

    def bind_b3(plan, selection, report=None, *, binding_mode=None):
        seen["bind_b3"] = (selection, binding_mode)
        return rt.B3_PLAN
    monkeypatch.setattr(run_mod, "load_sealed_panel", load_sealed)
    monkeypatch.setattr(run_mod, "bind_b3", bind_b3)
    run_mod.load_inputs(rt.CFG, rt._Conn(), object())
    assert seen == {"require_seal": False, "bind_b3": ("SELECTION", None)}


# --------------------------------------------------------------------------
# 6. run(): the declared mode is read from the hash-checked spec and passed on
# --------------------------------------------------------------------------


def test_unknown_selection_binding_refuses_before_the_config_is_read(monkeypatch, tmp_path):
    guard = base._guard(tmp_path, declare="sometimes")
    monkeypatch.setattr(run_mod.sources, "_config", rt._no_config)
    with pytest.raises(OpsError) as exc:
        run_mod.run("cfg.json", tmp_path / "out", **rt._paths(guard))
    assert base._refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "selection_binding_invalid")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("declare", [PRE, None])
def test_run_passes_the_declared_binding_mode_to_load_inputs(monkeypatch, tmp_path, declare):
    world_ = rt._world()  # the y0 stub is 2022, so the spec's windows start in 2022 too
    guard, out = base._guard(tmp_path, declare=declare, windows=base.WINDOWS_2022, quarters=14), tmp_path / "out"
    inputs, seen = rt._inputs(world_, out), []
    rt._env(monkeypatch, world_, out)

    def load(_cfg, _conn, _store, binding_mode=None):
        seen.append(binding_mode)
        return inputs
    monkeypatch.setattr(run_mod, "load_inputs", load)
    monkeypatch.setattr(run_mod, "run_stage_a", lambda *_args, **_kwargs: {
        "status": "passed", "reasons": [], "content_hash": "x"})
    result = run_mod.run("cfg.json", out, **rt._paths(guard))
    assert seen == [declare] and result["mode"] == "full"


# --------------------------------------------------------------------------
# 7-8. run_stage_a on the pre-selection spec, with the real binders and a reader that raises on every slot
# --------------------------------------------------------------------------


def _pre_stage_a(world_, out, guard, monkeypatch):
    base._install(monkeypatch, world_)
    monkeypatch.setattr(stage_a, "bind_b3", binding.bind_b3)
    monkeypatch.setattr(stage_a, "bind_series", b3mod.bind_series)
    fetch = base._fake_fetch(world_, out, [])
    return stage_a.run_stage_a(world_["sealed"], base.YEARS, world_["admitted"], fetch, out,
                               production_hash=base.TABLE_HASH, table_hash=base.TABLE_HASH, b3_read=_raise,
                               b3_admit=_raise, spec_path=guard["spec_path"], ledger_path=guard["ledger_path"],
                               run_log_path=guard["run_log_path"], experiments_dir=guard["experiments_dir"])


def test_pre_selection_full_run_publishes_b3_as_selection_absent_and_gates_nothing(monkeypatch, tmp_path):
    pre_world = base._world()
    pre_guard, pre_out = base._guard(tmp_path / "pre", declare=PRE), tmp_path / "pre" / "out"
    pre = _pre_stage_a(pre_world, pre_out, pre_guard, monkeypatch)
    assert (pre_out / base.REPORT).exists()

    sel_world = base._world()
    sel_guard, sel_out = base._guard(tmp_path / "sel"), tmp_path / "sel" / "out"
    base._install(monkeypatch, sel_world)
    selected = base._run(sel_world, sel_out, sel_guard)

    b3 = pre["inputs"]["b3"]
    assert b3["rule"] == "selection_absent" and b3["b3_candidate_id"] is None and b3["m3_candidate_id"] is None
    assert b3["years"] == SELECTION_ABSENT_YEARS
    assert pre["reported"]["B3"]["status"] == "not_testable"
    assert pre["reported"]["B3"]["not_testable_reasons"][0] == "selection_absent"
    assert len(pre["crps_rows"]) > 0
    assert all(row["B3"] is None for row in pre["crps_rows"])
    pre_ids = sorted(row["event_id"] for row in pre["crps_rows"])
    assert pre_ids == sorted(row["event_id"] for row in selected["crps_rows"])
    b3_flags = [row for row in pre["headline_flags"] if row["baseline"] == "B3"]
    assert len(b3_flags) == 2 and all(row["n"] == 0 and row["lost"] is None for row in b3_flags)
    assert pre["status"] == selected["status"] and pre["reasons"] == selected["reasons"]
    assert pre["arm_verdicts"] == selected["arm_verdicts"]
    assert "selection_absent" not in json.dumps(selected, sort_keys=True)


def test_selected_bound_b3_binding_refuses_a_pre_selection_spec_before_any_fit(monkeypatch, tmp_path):
    world_, guard, out = base._world(), base._guard(tmp_path, declare=PRE), tmp_path / "out"
    reads = base._spy(monkeypatch, world_)
    monkeypatch.setattr(stage_a, "bind_b3", binding.bind_b3)
    monkeypatch.setattr(stage_a, "bind_series", b3mod.bind_series)
    fetch = base._fake_fetch(world_, out, [])
    with pytest.raises(OpsError) as exc:
        stage_a.run_stage_a(world_["sealed"], base.YEARS, world_["admitted"], fetch, out,
                            production_hash=base.TABLE_HASH, table_hash=base.TABLE_HASH, b3_read=_raise,
                            b3_admit=_raise, spec_path=guard["spec_path"], ledger_path=guard["ledger_path"],
                            run_log_path=guard["run_log_path"], experiments_dir=guard["experiments_dir"],
                            bound_b3_binding=base.B3_BINDING)
    assert base._refusal(exc) == ("EXPERIMENT_IDENTITY_CONFLICT", "stage_a_b3_changed")
    assert reads == [] and not out.exists()


def test_unknown_selection_binding_refuses_run_stage_a_before_any_read_or_fetch(monkeypatch, tmp_path):
    world_, guard, out = base._world(), base._guard(tmp_path, declare="sometimes"), tmp_path / "out"
    reads = base._spy(monkeypatch, world_)
    fetch_calls = []
    fetch = base._fake_fetch(world_, out, fetch_calls)
    with pytest.raises(OpsError) as exc:
        stage_a.run_stage_a(world_["sealed"], base.YEARS, world_["admitted"], fetch, out,
                            production_hash=base.TABLE_HASH, table_hash=base.TABLE_HASH, b3_read=_raise,
                            b3_admit=_raise, spec_path=guard["spec_path"], ledger_path=guard["ledger_path"],
                            run_log_path=guard["run_log_path"], experiments_dir=guard["experiments_dir"])
    assert base._refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "selection_binding_invalid")
    assert reads == [] and fetch_calls == [] and not out.exists()
