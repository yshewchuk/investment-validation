"""EXP-188 widening W2: the pre-selection M0 binding, on synthetic fixtures only (no store, no data/, no sqlite file outside tmp_path).

Fixtures come from the sibling Sources and windows test modules. Every expected value is a hand-written literal or a hash
computed by the foundation helper, never by the code under test.
"""
import copy
import types

import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from experiments import size_pnl_driver as driver
from experiments import size_pnl_inputs as inputs
from experiments import size_pnl_ladder as ladder
from experiments import size_pnl_readers as readers
from experiments import size_pnl_receipts as tuning
from experiments import size_pnl_sources as src
from tests.v2.research.test_size_pnl_driver_windows import (  # noqa: F401 (bounded is autouse; probe is a fixture)
    ADMITTED, BASE, FACTS, OK, PLAN_FRAME, SHIFTED, SEAL as WINDOWS_SEAL, bounded, chunk, probe, sources, use_chunks, _months)
from tests.v2.research.test_size_pnl_sources import _cfg, _plan, _seal, _store_plan, _write, env  # noqa: F401 (env is a fixture)

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
SEAL = {"seal": "s1"}
PANEL = "bind-src-1"
M0_ID = content_hash({"source": "production", "candidate_id": "size_v1_4", "target_transform": "none"})
PRE_RECORD = {"binding_mode": "pre_selection", "selections": []}
PRE_SPEC = {"selection_binding": "pre_selection"}
BLENDS = [{"blend_id": "b1", "name": "size_b1_v1"}, {"blend_id": "b2", "name": "size_b2_v1"}]
M0_MODEL = {"model_id": M0_ID, "source": "production", "candidate_id": "size_v1_4", "target_transform": "none",
            "kind": "production", "roles": ["M0"]}
C_HSQ_ID = content_hash({"source": "v14", "candidate_id": "c-hsq", "target_transform": "none"})
M1_MODEL = {"model_id": C_HSQ_ID, "source": "v14", "candidate_id": "c-hsq", "target_transform": "none",
            "kind": "candidate", "roles": ["M1"]}
NOT_TESTABLE = [{"role": role, "reason": "selection_absent"}
                for role in ("M1", "M2", "M3", "M4", "M5", "H-sq", "H-abs", "E-raw", "E-log", "N-raw", "N-log")]
CANDIDATE = {"model_id": "m-hsq", "source": "v14", "candidate_id": "c-hsq", "target_transform": "none",
             "kind": "candidate", "roles": ["H-sq"]}


def _refusal(exc):
    return exc.value.problem.code, exc.value.problem.details.get("reason")


def _identities(plan):
    return {"plan_id": plan["plan_id"], "registration_id": "r1", "seal_id": content_hash(SEAL), "panel_id": PANEL}


def _seal_reads(monkeypatch, seal):
    """A read_record fake: records every slot. The selection slot must never be read; only the driver seal is served."""
    reads = []

    def read_record(conn, store, run_id, slot):
        reads.append(slot)
        if slot == "selection":
            raise AssertionError("the selection record must not be read in pre-selection mode")
        return seal if slot == "driver-seal" else None

    monkeypatch.setattr(src, "read_record", read_record)
    return reads


def _record_seams(monkeypatch):
    """Patch the snapshot, population, admission, table and index seams so that any call is recorded."""
    calls = []
    for owner, name in ((src, "_bound_snapshot"), (src, "_snapshot"), (src.size_pnl_tables, "tables"),
                        (inputs, "population_admit"), (readers, "admit_events"), (ladder, "default_load_index")):
        monkeypatch.setattr(owner, name, lambda *a, _n=name, **k: calls.append(_n))
    return calls


def _e2e_tables(monkeypatch):
    """The table providers and admission for the walking-skeleton data of the windows test."""
    fake = types.SimpleNamespace(fetch=lambda columns, ids: BASE[BASE["event_id"].isin(list(ids))],
                                 facts=lambda ids: FACTS.reindex(list(ids)), plan_frame=PLAN_FRAME, table_hash="H",
                                 crush_table_hash="CTH", exclusions={})
    monkeypatch.setattr(src.size_pnl_tables, "tables",
                        lambda repository, snapshot, admitted, *, crush_snapshot, max_object_bytes, expected_hash: fake)
    monkeypatch.setattr(readers, "admit_events", lambda repository, snapshot, as_of_month, *, max_object_bytes: ADMITTED)
    monkeypatch.setattr(inputs, "population_admit", lambda repository, snapshot, as_of_month, *, max_object_bytes:
                        (lambda ids: {"admitted": sorted(ids), "dropped": []}))
    monkeypatch.setattr(ladder, "default_load_index", lambda repository, snapshot: (lambda keys: None))


def _assert_pre_roster(receipt, plan):
    assert receipt["roster"]["binding_mode"] == "pre_selection"
    assert [(m["model_id"], m["roles"]) for m in receipt["roster"]["models"]] == [(M0_ID, ["M0"])]
    assert receipt["identity"] == _identities(plan)
    assert receipt["snapshot"] == "snap-1"


# --- (1) selection_binding ----------------------------------------------------

@pytest.mark.parametrize("spec", [None, {}, {"windows": {}}])
def test_selection_binding_absent_means_the_selected_mode(spec):
    assert inputs.selection_binding(spec) is None


def test_selection_binding_declared_pre_selection():
    assert inputs.selection_binding({"selection_binding": "pre_selection"}) == "pre_selection"


@pytest.mark.parametrize("spec", [
    {"selection_binding": None},
    {"selection_binding": "selected"},
    {"selection_binding": "PRE_SELECTION"},
    {"selection_binding": True},
    {"selection_binding": []},
    "pre_selection",
    [],
])
def test_selection_binding_refuses_any_other_declaration(spec):
    with pytest.raises(OpsError) as exc:
        inputs.selection_binding(spec)
    assert _refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "selection_binding_invalid")


# --- (2) an invalid declaration refuses before the config is read --------------

@pytest.mark.parametrize("spec", [{"selection_binding": "selected"}, "pre_selection"], ids=["wrong_value", "non_dict"])
def test_invalid_declaration_refuses_before_the_config_is_read(monkeypatch, capsys, spec):
    opened = []
    monkeypatch.setattr(src, "_open", lambda cfg: opened.append(cfg))
    # No sources_config: a config read would refuse with sources_config_invalid instead.
    with pytest.raises(OpsError) as exc:
        src.build_sources(types.SimpleNamespace(experiment_spec=spec))
    assert _refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "selection_binding_invalid")
    assert opened == []
    assert "[pnl_sources] refused: code=INVALID_EXPERIMENT_SPEC reason=selection_binding_invalid elapsed=" in capsys.readouterr().err


# --- (3) resolve_roster in pre-selection mode ------------------------------------

def test_pre_selection_roster_is_m0_only_and_ignores_blends_and_extra_refits(capsys):
    plan = _plan(blends=BLENDS)  # blends and extra refits are present; this mode must ignore both
    roster = inputs.resolve_roster(plan, PRE_RECORD, outer_year=2021, pair_candidates={}, blend_ids={})
    assert roster == {"models": [M0_MODEL], "not_testable": NOT_TESTABLE,
                      "pairs": {"H": "not_testable", "E": "not_testable", "N": "not_testable"},
                      "binding_mode": "pre_selection"}
    assert roster["models"][0]["model_id"] == content_hash({"source": "production", "candidate_id": "size_v1_4",
                                                            "target_transform": "none"})
    assert "[pnl_inputs] binding mode=pre_selection models=M0 not_testable=11 reason=selection_absent" in capsys.readouterr().err


def test_pre_selection_record_is_a_fresh_literal():
    record = inputs.pre_selection_record()
    assert record == PRE_RECORD
    record["selections"].append({})
    assert inputs.pre_selection_record() == PRE_RECORD


def test_registered_roster_has_no_binding_mode_key():
    # The selected winner c-hsq is a candidate in the plan (an HGB recipe, so transform "none"): M1 resolves to it.
    selection = {"selections": [{"outer_year": 2021, "selected_candidate_id": "c-hsq", "winners": {}}]}
    roster = inputs.resolve_roster(_plan(blends=BLENDS), selection, outer_year=2021, pair_candidates={}, blend_ids={})
    assert "binding_mode" not in roster
    assert roster["models"] == [M0_MODEL, M1_MODEL]


# --- (4) non-M0 refusals through resolve_roster ----------------------------------

PRE_REFUSALS = [
    pytest.param(PRE_RECORD, {"E-log": "c"}, {}, id="pair_candidate"),
    pytest.param(PRE_RECORD, {}, {"M4": "b1"}, id="blend_id"),
    pytest.param({**PRE_RECORD, "selections": [{"outer_year": 2021, "selected_candidate_id": "c-hsq",
                                                "winners": {"rmse": {"candidate_id": "c-hsq"}}}]}, {}, {},
                 id="selection_with_winners"),
    pytest.param({**PRE_RECORD, "extra": 1}, {}, {}, id="extra_key"),
    pytest.param({**PRE_RECORD, "binding_mode": "other"}, {}, {}, id="other_binding_mode"),
]


@pytest.mark.parametrize("selection,pair_candidates,blend_ids", PRE_REFUSALS)
def test_pre_selection_admits_only_m0_through_resolve_roster(capsys, selection, pair_candidates, blend_ids):
    with pytest.raises(OpsError) as exc:
        inputs.resolve_roster(_plan(blends=BLENDS), selection, outer_year=2021, pair_candidates=pair_candidates, blend_ids=blend_ids)
    assert _refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "pre_selection_non_m0")
    assert "[pnl_inputs] refused: reason=pre_selection_non_m0" in capsys.readouterr().err


# --- (5) bind_models refuses a non-M0 pre-selection roster before any read or admit ---

@pytest.mark.parametrize("models", [[M0_MODEL, CANDIDATE], [CANDIDATE]], ids=["extra_candidate", "single_non_m0"])
def test_bind_models_refuses_a_non_m0_pre_selection_roster_before_any_read_or_admit(models):
    def refuse(*args, **kwargs):
        raise AssertionError("no read or admit may run before the pre-selection refusal")

    roster = {"models": models, "not_testable": NOT_TESTABLE, "pairs": {}, "binding_mode": "pre_selection"}
    with pytest.raises(OpsError) as exc:
        inputs.bind_models(_plan(), refuse, roster, refuse)
    assert _refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "pre_selection_non_m0")


# --- (6) build_sources in pre-selection mode -------------------------------------

def test_pre_selection_build_binds_the_seal_and_never_reads_the_selection(env, monkeypatch, capsys):
    plan = _plan(blends=BLENDS)
    _store_plan(env, plan)
    env.slots["selection"] = {"selections": [{"outer_year": 2021, "selected_candidate_id": "c-hsq", "winners": {}}]}
    reads = _seal_reads(monkeypatch, SEAL)
    env.args.experiment_spec = PRE_SPEC
    env.args.expected_identities = _identities(plan)
    sources_ = src.build_sources(env.args)
    assert sources_.selection == PRE_RECORD
    assert sources_.pair_candidates == {} and sources_.blend_ids == {}
    assert sources_.plan["blends"] == BLENDS and sources_.plan["selection"]["extra_refits"]  # present, unused
    assert reads == ["driver-seal"]
    assert env.conn.closed is False
    err = capsys.readouterr().err
    assert "[pnl_sources] start binding_mode=pre_selection rss=" in err
    assert "[pnl_sources] opened snapshot=snap-1 crush_snapshot=snap-crush admitted=1" in err
    assert " binding_mode=pre_selection elapsed=" in err


# --- (7) the seal is required, and every refusal is logged once ------------------

@pytest.mark.parametrize("case", ["seal_unavailable", "plan_id_mismatch", "registration_id_mismatch",
                                  "seal_id_mismatch", "panel_id_mismatch", "lead_unavailable"])
def test_pre_selection_identity_refuses_before_snapshot_population_tables_and_index(env, monkeypatch, capsys, case):
    plan = _plan(blends=BLENDS)
    if case == "lead_unavailable":
        plan = _seal({**plan, "horizons": [5, 3]})
    _store_plan(env, plan)
    reads = _seal_reads(monkeypatch, None if case == "seal_unavailable" else SEAL)
    calls = _record_seams(monkeypatch)
    expected = _identities(plan)
    wrong = {"plan_id_mismatch": "plan_id", "registration_id_mismatch": "registration_id",
             "seal_id_mismatch": "seal_id", "panel_id_mismatch": "panel_id"}
    if case in wrong:
        expected[wrong[case]] = "WRONG"
    env.args.experiment_spec = PRE_SPEC
    env.args.expected_identities = expected
    with pytest.raises(OpsError) as exc:
        src.build_sources(env.args)
    assert _refusal(exc) == (CONFLICT, case)
    assert env.conn.closed is True
    assert calls == []
    assert set(reads) == {"driver-seal"}
    err = capsys.readouterr().err
    assert err.count("[pnl_sources] refused:") == 1
    assert f"[pnl_sources] refused: code={CONFLICT} reason={case} elapsed=" in err


# --- (8) a missing declaration is never inferred as pre-selection ----------------

@pytest.mark.parametrize("spec", [None, {}], ids=["no_declaration", "empty_mapping"])
def test_missing_declaration_never_infers_pre_selection(env, spec):
    env.slots.pop("selection")
    env.slots["driver-seal"] = SEAL
    if spec is not None:
        env.args.experiment_spec = spec
    with pytest.raises(OpsError) as exc:
        src.build_sources(env.args)
    assert _refusal(exc) == (CONFLICT, "selection_missing")
    assert env.conn.closed is True


# --- (9) end to end: build_sources, then the real driver run inner and outer ------

def test_end_to_end_pre_selection_walks_inner_then_outer_on_the_m0_arm_only(env, tmp_path, monkeypatch, probe):
    plan = _plan(blends=BLENDS)
    _store_plan(env, plan)
    reads = _seal_reads(monkeypatch, SEAL)
    _e2e_tables(monkeypatch)
    _write(tmp_path / "config.json", {**_cfg(tmp_path), "production_hash": "H"})
    env.args.experiment_spec = PRE_SPEC
    env.args.expected_identities = _identities(plan)
    built = src.build_sources(env.args)
    assert built.selection == PRE_RECORD and built.pair_candidates == {} and built.blend_ids == {}
    # The hash-checked spec declares the binding the factory's argument declares.
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: (
        {"windows": copy.deepcopy(SHIFTED), "selection_binding": "pre_selection"}, "SPEC"))

    use_chunks(monkeypatch, [("2019Q2", chunk("E1")), ("2020Q3", chunk("E2"))])
    inner = driver.run(built, "inner", tmp_path, prereg=OK)
    assert inner["models"] == [M0_ID]
    _assert_pre_roster(tuning.load_receipt(tmp_path / "receipts" / "inputs_inner.json"), plan)
    inner_rows = pd.read_parquet(tmp_path / "decisions_inner.parquet")
    assert set(inner_rows["model_id"]) == {M0_ID} and _months(inner_rows) == ["2020-08"]

    use_chunks(monkeypatch, [("2020Q3", chunk("E2")), ("2021Q1", chunk("E3", "E4"))])
    outer = driver.run(built, "outer", tmp_path, prereg=OK)
    assert outer["models"] == [M0_ID]
    _assert_pre_roster(tuning.load_receipt(tmp_path / "receipts" / "inputs_outer.json"), plan)
    outer_rows = pd.read_parquet(tmp_path / "decisions.parquet")
    assert set(outer_rows["model_id"]) == {M0_ID} and _months(outer_rows) == ["2021-01", "2021-02"]
    assert set(reads) == {"driver-seal"}  # no "selection", "terminal:" or "outer-" slot was ever read


# --- (10) the real driver refuses a pre-selection source that carries a non-M0 arm ---

@pytest.mark.parametrize("arm", [{"blend_ids": {"M4": "b1"}}, {"pair_candidates": {"E-log": "c"}}], ids=["blend", "pair"])
def test_driver_refuses_a_pre_selection_source_that_carries_a_non_m0_arm(tmp_path, probe, monkeypatch, arm):
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: (
        {"windows": copy.deepcopy(SHIFTED), "selection_binding": "pre_selection"}, "SPEC"))
    touched = []

    def read(slot):
        touched.append(("read", slot))
        return WINDOWS_SEAL if slot == "driver-seal" else None

    pre = sources(read=read, fetch=lambda columns, ids: touched.append("fetch"), selection=PRE_RECORD, **arm)
    with pytest.raises(OpsError) as exc:
        driver.run(pre, "inner", tmp_path / "out", prereg=OK)
    assert _refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "pre_selection_non_m0")
    assert "fetch" not in touched
    assert not (tmp_path / "out").exists()


# --- (11) the hash-checked spec, not the factory, decides the binding ------------

@pytest.mark.parametrize("selection,declaration", [
    pytest.param(PRE_RECORD, None, id="pre_selection_sources_undeclared_spec"),
    pytest.param({"selections": []}, "pre_selection", id="selected_sources_declared_spec"),
])
def test_driver_refuses_a_binding_the_hash_checked_spec_does_not_declare(tmp_path, probe, monkeypatch, selection, declaration):
    spec = {"windows": copy.deepcopy(SHIFTED)}
    if declaration is not None:
        spec["selection_binding"] = declaration
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: (spec, "SPEC"))
    touched = []
    src_ = sources(read=lambda slot: touched.append(("read", slot)) or WINDOWS_SEAL,
                   fetch=lambda columns, ids: touched.append("fetch"), selection=selection)
    with pytest.raises(OpsError) as exc:
        driver.run(src_, "inner", tmp_path / "out", prereg=OK)
    assert _refusal(exc) == (CONFLICT, "selection_binding_mismatch")
    assert touched == []  # no read slot and no fetch
    assert not (tmp_path / "out").exists()


def test_prepare_without_a_declared_binding_refuses_pre_selection_sources():
    reads = []

    def read(slot):
        reads.append(slot)
        return None

    pre = sources(read=read, selection=PRE_RECORD)
    with pytest.raises(OpsError) as exc:
        driver._prepare(pre, "inner")  # no binding argument, as size_width_driver calls it
    assert _refusal(exc) == (CONFLICT, "selection_binding_mismatch")
    assert reads == []


def test_unknown_selection_binding_refuses_before_any_source_call(tmp_path, probe, monkeypatch):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)  # the binding is read before the bounded-run check
    spec = {"windows": copy.deepcopy(SHIFTED), "selection_binding": "bogus"}
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: (spec, "SPEC"))
    touched = []
    src_ = sources(read=lambda slot: touched.append(("read", slot)), fetch=lambda columns, ids: touched.append("fetch"))
    with pytest.raises(OpsError) as exc:
        driver.run(src_, "inner", tmp_path / "out", prereg=OK)
    assert _refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "selection_binding_invalid")
    assert touched == []
    assert not (tmp_path / "out").exists()


def test_factory_argument_cannot_declare_pre_selection_past_the_hash_checked_spec(env, tmp_path, monkeypatch, probe):
    plan = _plan(blends=BLENDS)
    _store_plan(env, plan)
    _seal_reads(monkeypatch, SEAL)
    _e2e_tables(monkeypatch)
    _write(tmp_path / "config.json", {**_cfg(tmp_path), "production_hash": "H"})
    env.args.experiment_spec = PRE_SPEC  # the factory's argument declares pre_selection
    env.args.expected_identities = _identities(plan)
    built = src.build_sources(env.args)
    assert built.selection == PRE_RECORD
    spec = {"windows": copy.deepcopy(SHIFTED)}  # the hash-checked spec declares nothing
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: (spec, "SPEC"))
    with pytest.raises(OpsError) as exc:
        driver.run(built, "inner", tmp_path / "out", prereg=OK)
    assert _refusal(exc) == (CONFLICT, "selection_binding_mismatch")
    assert not (tmp_path / "out").exists()
