"""EXP-191 S2 arms, through the stage runs: the arm binding and its refusals, the common population and its coverage, and the M3
inner and outer stages with their reference, population and freeze checks. The synthetic world of the inner and outer tests.

Expected values are hand-written here; nothing calls the code under test to make an oracle."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from engine.fills import FillModel
from experiments import size_mw_arms as arms, size_mw_inner as inner, size_mw_prepare as prepare, size_pnl_driver as base, size_pnl_receipts as receipts
from experiments import size_pnl_shortvol as sv
from tests.v2.research import test_size_mw_prepare as mp
from tests.v2.research import test_size_width_f_run as f_run
from tests.v2.research.test_size_mw_inner import _chunk_2024, _inner, _narrow, _prepare, _refused, _world  # noqa: F401
from tests.v2.research.test_size_mw_outer import _inner_done, _no_outer_writes, _outer, pools  # noqa: F401
from tests.v2.research.test_size_mw_prepare import isolated  # noqa: F401
from tests.v2.research.test_size_width_a_run import _a_oracle
from tests.v2.research.test_size_width_f_run import _quote, m0, stubbed  # noqa: F401

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"


@pytest.fixture(autouse=True)
def _narrow_grid(monkeypatch):
    _narrow(monkeypatch)


def _per_arm(m0_=0, m3=0, elog=0, nlog=0):
    return {"M0": m0_, "BC": m0_, "M3": m3, "E-log": elog, "N-log": nlog}  # BC's coverage is M0's


def _one_m3_event_short(monkeypatch):
    """The stubbed simulate skips the first event carrying M3's 5.5: M3 simulates one event fewer than M0 does."""
    real = f_run._sim

    def sim(chunk, events, pool, **kw):
        sims = real(chunk, events, pool, **kw)
        skipped = [str(e) for e, p in zip(events["event_id"], events["pred_move"]) if p == 5.5][:1]
        return {**sims, **{e: None for e in skipped}}
    monkeypatch.setattr(f_run, "_sim", sim)


# ---- the common population and the coverage, by hand -----------------------------------

def test_the_population_is_the_intersection_of_every_arms_own_coverage(tmp_path, monkeypatch, capsys, m0):
    full = m0.copy()  # the M0 table as the fixture holds it; the other arms are built from this copy
    m0.drop("E2", inplace=True)  # M0 loses E2 (2024), which the other arms keep
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: full.drop("E1").assign(pred_move=5.5))  # M3 lacks E1 (2024)
    monkeypatch.setitem(mp.OTHERS, "E-log", lambda t: full.drop("E3").assign(pred_move=6.5))  # E-log lacks E3 (2025); E4 stays
    monkeypatch.setitem(mp.OTHERS, "N-log", lambda t: full.assign(pred_move=7.0))
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    summary = prepare.run(src, out, prereg=lambda: receipt)
    coverage = {"2023": {"admitted": 0, "common": 0, "own": _per_arm(), "lost_only": _per_arm()},
                "2024": {"admitted": 2, "common": 0, "own": _per_arm(1, 1, 2, 2), "lost_only": _per_arm(m0_=1, m3=1)},  # E2 is lost_only M0
                "2025": {"admitted": 2, "common": 1, "own": _per_arm(2, 2, 1, 2), "lost_only": _per_arm(elog=1)}}  # E3 is lost_only E-log
    assert summary == {"stage": "prepare", "events": 1, "coverage": coverage}
    frame = pd.read_parquet(out / "population.parquet")
    assert list(frame.columns) == ["event_id", "event_date", "f_M0", "f_BC", "f_M3", "f_E-log", "f_N-log", "f_Q_raw", "pred_crush"]
    assert frame["event_id"].tolist() == ["E4"]
    assert frame[["f_M0", "f_M3", "f_E-log", "f_N-log", "f_Q_raw", "pred_crush"]].to_numpy().tolist() == [[6.0, 5.5, 6.5, 7.0, 6.25, -12.0]]
    assert frame["f_BC"].isna().all()  # E4 is dated 2025-02: after the fixed months, so BC has no value until the outer stage
    assert "[size_mw] coverage 2025 admitted=2 common=1 excluded=1 own={'M0': 2, 'BC': 2, 'M3': 2, 'E-log': 1, 'N-log': 2} lost_only={'M0': 0, 'BC': 0, 'M3': 0, 'E-log': 1, 'N-log': 0}" in capsys.readouterr().err
    body = receipts.load_receipt(out / "receipts" / "population.json")
    assert body["coverage"] == coverage
    assert body["arms"]["M3"] == {"model_id": "id-M3", "run_as": "M3", "names": ["M3"], "bindings": {"inner": {"model": "M3"}, "outer": {"model": "M3"}}}
    assert body["arms"]["M0"]["run_as"] == "M0" and body["arms"]["M0"]["names"] == ["M0"]


# ---- arms sharing a model id -------------------------------------------------------------

def test_arms_sharing_a_model_id_run_once_under_the_first_name(tmp_path, monkeypatch, m0, stubbed):  # noqa: ARG001
    real = base._prepare

    def shared(src, stage, ids=None, *admission):  # N-log's role moves onto E-log's model: one model id, two names
        roster, bound, production = real(src, stage, ids, *admission)
        models = [{**m, "roles": [*m["roles"], "N-log"]} if m["model_id"] == "id-E-log" else m for m in roster["models"] if m["model_id"] != "id-N-log"]
        return {**roster, "models": models}, bound, production
    monkeypatch.setattr(base, "_prepare", shared)
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    arms = receipts.load_receipt(out / "receipts" / "population.json")["arms"]
    expected = {"model_id": "id-E-log", "run_as": "E-log", "names": ["E-log", "N-log"], "bindings": {"inner": {"model": "E-log"}, "outer": {"model": "E-log"}}}
    assert arms["E-log"] == expected and arms["N-log"] == expected
    _inner(src, out, frames, pins, receipt)  # M0's reference first
    summary = _inner(src, out, frames, pins, receipt, model="N-log")  # the alias runs as E-log
    assert summary == {"stage": "inner", "model": "E-log", "months": 1, "output_months": 1}
    assert not (out / "models" / "N-log").exists()
    body = receipts.load_receipt(out / "models" / "E-log" / "receipts" / "inner_summary.json")
    assert body["model"] == "E-log" and body["model_id"] == "id-E-log" and body["arms"] == ["E-log", "N-log"]


# ---- the arm binding's refusals: each writes nothing ---------------------------------------

# periods differ from the block's names: windows_of refuses at the period-names check, before any outer-window rule
@pytest.mark.parametrize("periods", [["2023H2", "2024"], []], ids=["ends_with_2024", "empty"])
def test_periods_differ_from_the_block_names_refuse_windows_invalid_and_write_nothing(tmp_path, monkeypatch, m0, periods):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    exc = _refused("windows_invalid", lambda: prepare.run(src, out, prereg=lambda: {**receipt, "periods": periods}))
    assert exc.code == "INVALID_EXPERIMENT_SPEC"
    assert not out.exists()


def test_model_unresolved_refuses_with_the_real_resolver_and_writes_nothing(tmp_path, monkeypatch, m0):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    monkeypatch.setattr(base, "_prepare", mp.REAL_PREPARE)  # the default selection resolves M0 only
    exc = _refused("model_unresolved", lambda: prepare.run(src, out, prereg=lambda: receipt))
    assert exc.code == CONFLICT
    assert "M3 is not in the resolved roster" in str(exc)
    assert not out.exists()


def test_an_unresolved_arm_wins_over_a_missing_input_of_an_earlier_arm(tmp_path, monkeypatch, m0):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    real = base._prepare

    def short(src_, stage, ids=None, *admission):  # M3's inputs are missing, and N-log has no role
        roster, bound, production = real(src_, stage, ids, *admission)
        tables = {**bound["tables"], "id-M3": {"status": "excluded", "reason": "missing"}}
        return {**roster, "models": [m for m in roster["models"] if m["model_id"] != "id-N-log"]}, {**bound, "tables": tables}, production
    monkeypatch.setattr(base, "_prepare", short)
    exc = _refused("model_unresolved", lambda: prepare.run(src, out, prereg=lambda: receipt))
    assert exc.code == CONFLICT
    assert not out.exists()


def test_an_excluded_arm_refuses_model_inputs_missing_and_names_the_arm(tmp_path, monkeypatch, m0):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    real = base._prepare

    def excluded(src_, stage, ids=None, *admission):
        roster, bound, production = real(src_, stage, ids, *admission)
        return roster, {**bound, "tables": {**bound["tables"], "id-E-log": {"status": "excluded", "reason": "partial"}}}, production
    monkeypatch.setattr(base, "_prepare", excluded)
    exc = _refused("model_inputs_missing", lambda: prepare.run(src, out, prereg=lambda: receipt))
    assert exc.code == CONFLICT
    assert "E-log" in str(exc) and "partial" in str(exc)
    assert not out.exists()


def test_an_arm_without_a_2025_forecast_refuses_model_inputs_missing(tmp_path, monkeypatch, m0):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    monkeypatch.setitem(mp.OTHERS, "N-log", lambda t: t.loc[["E1", "E2"]])  # N-log has 2024 rows only
    exc = _refused("model_inputs_missing", lambda: prepare.run(src, out, prereg=lambda: receipt))
    assert exc.code == CONFLICT
    assert "N-log" in str(exc) and "2025" in str(exc)
    assert not out.exists()


def test_an_arm_whose_inner_inputs_are_not_ready_refuses_model_inputs_missing(tmp_path, monkeypatch, m0):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    real = base._prepare

    def inner_partial(src_, stage, ids=None, *admission):  # M3's inner entry is partial; its outer entry stays ready
        roster, bound, production = real(src_, stage, ids, *admission)
        if stage == "inner": bound = {**bound, "tables": {**bound["tables"], "id-M3": {"status": "excluded", "reason": "partial"}}}
        return roster, bound, production
    monkeypatch.setattr(base, "_prepare", inner_partial)
    exc = _refused("model_inputs_missing", lambda: prepare.run(src, out, prereg=lambda: receipt))
    assert exc.code == CONFLICT
    assert "M3" in str(exc) and "partial" in str(exc)
    assert not out.exists()


# ---- the M3 inner stage ------------------------------------------------------------------

def test_the_inner_stage_of_m3_writes_under_its_own_directory_with_its_forecasts(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.assign(pred_move=5.5))
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)  # M0 first: the reference M3 is checked against
    pooled, seen = [], []
    real_pool = inner.pool_inputs

    def recorded_pool(table, labels, plan, period):
        seen.append(table.copy())
        return real_pool(table, labels, plan, period)
    monkeypatch.setattr(inner, "pool_inputs", recorded_pool)
    monkeypatch.setattr(inner, "build_pool", lambda rows, labels, **kw: pooled.append(rows.copy()))
    summary = _inner(src, out, frames, pins, receipt, model="M3")
    assert summary == {"stage": "inner", "model": "M3", "months": 1, "output_months": 1}
    assert len(seen) == 1 and set(seen[0].index.astype(str)) == {"E1", "E2", "E3", "E4"} and (seen[0]["pred_move"] == 5.5).all()
    assert len(pooled) == 1 and pooled[0].empty  # no M3 row is dated before the 2024-02 cutoff
    mdir = out / "models" / "M3"
    scored = pd.read_parquet(mdir / "scored" / "2024-02.parquet")
    assert "f_M3" in scored.columns and "f_M0" not in scored.columns
    assert not scored.empty
    assert set(scored["event_id"].astype(str)) == {"E1", "E2"}
    assert set(scored["structure"]) == {"TWIN-P", "TWIN-P5", "CND-PS", "BFLY-P", "BFLY-P5", "RAMP7", "CTR5"}
    assert set(scored["width_arm"]) == {"1.0", "1.5", "E"}
    triples = list(zip(scored["event_id"].astype(str), scored["structure"], scored["width_arm"]))
    assert len(triples) == 14 * 3 and len(set(triples)) == 14 * 3  # 2 events x 7 structures x 3 width arms, one row each
    base_rows = scored[scored["width_arm"] == "1.0"]
    pairs = list(zip(base_rows["event_id"].astype(str), base_rows["structure"]))
    assert len(pairs) == 14 and len(set(pairs)) == 14  # 2 events x 7 structures, one row each
    assert (scored["f_M3"] == 5.5).all()
    body = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")
    assert body["model"] == "M3" and body["model_id"] == "id-M3" and body["arms"] == ["M3"] and body["arm_binding"] == {"model": "M3"}
    inputs = receipts.load_receipt(mdir / "receipts" / "inputs_inner.json")
    assert inputs["model"] == "M3" and inputs["arm_binding"] == {"model": "M3"}


def _m3_traded(chunk, pos, eid, structure):
    """The traded legs (quantity > 0) of ``structure`` for event ``eid`` at M3's own forecast, 5.5: the strikes resolve at 5.5
    (M0's 6.0, which ``_traded`` uses, is not used here). Strikes come from resolve_priced, as the test file's other helpers do."""
    _priced, legs, reason = sv.resolve_priced(chunk, pos[eid], structure, 5.5, FillModel(0.5))
    assert reason is None, reason
    traded = [leg for leg in legs if leg["qty"] > 0]
    assert all(chunk["right"][leg["idx"]] == 0 for leg in traded)  # every leg is a put, as the fixture's oracle assumes
    return traded


def test_the_m3_inner_taken_rows_match_an_independent_oracle_at_its_own_forecast(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.assign(pred_move=5.5))
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)  # M0 first
    _inner(src, out, frames, pins, receipt, model="M3")
    scored = pd.read_parquet(out / "models" / "M3" / "scored" / "2024-02.parquet")
    taken = scored[(scored["status"] == "taken") & (scored["width_arm"] == "1.0")]
    assert len(taken) >= 1
    chunk, pos = _chunk_2024()
    # Hand pin, TWIN-P on E1 at 5.5: width_moneyness = (5.5 / 100) / 1.5 = 0.0367 of spot 100, so up1 sits at 103.67 and snaps to the
    # listed 104. The other six strikes are exact mirrors: up2 = 2 * 104 - 100 = 108, up4 = 2 * 108 - 100 = 116, dn1 = 96, dn2 = 92, dn4 = 84.
    assert sorted(leg["strike"] for leg in _m3_traded(chunk, pos, "E1", "TWIN-P")) == [84.0, 92.0, 96.0, 100.0, 104.0, 108.0, 116.0]
    for rec in taken.to_dict("records"):
        traded = _m3_traded(chunk, pos, str(rec["event_id"]), rec["structure"])
        legs = [(float(chunk["strike"][leg["idx"]]), leg["side"] == "buy", float(leg["qty"])) for leg in traded]
        debit, proceeds = _a_oracle(traded, chunk, "primary")
        assert rec["entry_cost"] == pytest.approx(debit, rel=1e-9, abs=1e-12)
        assert rec["exit_value"] == pytest.approx(proceeds, rel=1e-9, abs=1e-12)
        mid_debit = sum(q * (1.0 if buy else -1.0) * _quote(k)[0] for k, buy, q in legs)  # the mid mark is the same at entry and exit
        assert rec["entry_cost_mid"] == pytest.approx(mid_debit, rel=1e-9, abs=1e-12)
        assert rec["exit_value_mid"] == pytest.approx(mid_debit, rel=1e-9, abs=1e-12)
        assert rec["entry_cost_harsh"] == pytest.approx(sum(q * (_quote(k)[2] if buy else -_quote(k)[1]) for k, buy, q in legs), rel=1e-9, abs=1e-12)  # pay the ask, receive the bid
        assert rec["exit_value_harsh"] == pytest.approx(sum(q * (_quote(k)[1] if buy else -_quote(k)[2]) for k, buy, q in legs), rel=1e-9, abs=1e-12)  # the reverse at exit


# ---- reference_missing: an arm before M0's stage writes nothing ----------------------------

def test_an_arm_before_m0s_inner_refuses_reference_missing_and_writes_nothing(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    calls = []
    exc = _refused("reference_missing", lambda: _inner(src, out, frames, pins, receipt, model="M3", calls=calls))
    assert exc.code == CONFLICT
    assert not (out / "models" / "M3").exists() and calls == []


def test_an_arm_before_m0s_outer_refuses_reference_missing_and_writes_nothing(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)  # every arm's inner is committed; M0's outer is not
    m3 = out / "models" / "M3"  # M3's inner stage is committed, so the directory already exists
    files_before = {p for p in m3.rglob("*") if p.is_file()}
    calls = []
    exc = _refused("reference_missing", lambda: _outer(src, out, frames, pins, receipt, model="M3", calls=calls))
    assert exc.code == CONFLICT
    assert not (m3 / "months").exists()
    assert not (m3 / "receipts" / "inputs_outer.json").exists()
    assert not (m3 / "receipts" / "outer_summary.json").exists()
    assert {p for p in m3.rglob("*") if p.is_file()} == files_before
    assert calls == []


# ---- inner_incomplete, then each arm's outer stage ---------------------------------------

def test_an_outer_stage_needs_every_arms_inner_and_then_each_arm_runs(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    for arm in ("M0", "BC", "M3", "E-log", "Q_raw"): _inner(src, out, frames, pins, receipt, model=arm)  # N-log's inner is missing
    calls = []
    exc = _refused("inner_incomplete", lambda: _outer(src, out, frames, pins, receipt, model="M0", calls=calls))
    assert exc.code == CONFLICT
    assert calls == []
    _no_outer_writes(out)
    _inner(src, out, frames, pins, receipt, model="N-log")
    assert _outer(src, out, frames, pins, receipt, model="M0") == {"stage": "outer", "model": "M0", "months": 1, "output_months": 1}
    assert _outer(src, out, frames, pins, receipt, model="M3") == {"stage": "outer", "model": "M3", "months": 1, "output_months": 1}
    assert receipts.load_receipt(out / "models" / "M3" / "receipts" / "outer_summary.json")["model_id"] == "id-M3"
    frozen = pd.read_parquet(out / "models" / "M3" / "months" / "2025-02.parquet")  # the M3 happy run: taken and declined rows, all under M3's id
    assert not frozen.empty and set(frozen["model_id"]) == {"id-M3"}
    for status in frozen["status"].unique(): assert set(frozen.loc[frozen["status"] == status, "model_id"]) == {"id-M3"}


# ---- population_mismatch: an arm simulating other events than M0 -------------------------

def test_an_inner_arm_that_simulates_other_events_refuses_population_mismatch(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.assign(pred_move=5.5))
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)
    _one_m3_event_short(monkeypatch)
    exc = _refused("population_mismatch", lambda: _inner(src, out, frames, pins, receipt, model="M3"))
    assert exc.code == CONFLICT
    assert not (out / "models" / "M3" / "receipts" / "inner_summary.json").exists()


def test_an_outer_arm_that_simulates_other_events_refuses_population_mismatch(tmp_path, monkeypatch, m0, stubbed):
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.assign(pred_move=5.5))
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    _outer(src, out, frames, pins, receipt, model="M0")
    _one_m3_event_short(monkeypatch)
    exc = _refused("population_mismatch", lambda: _outer(src, out, frames, pins, receipt, model="M3"))
    assert exc.code == CONFLICT
    assert not (out / "models" / "M3" / "receipts" / "outer_summary.json").exists()


# ---- population_changed: an arm's table moved after prepare ------------------------------

def test_an_arm_table_that_moved_after_prepare_refuses_population_changed(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.assign(pred_move=5.5))
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.assign(pred_move=6.5))  # M3's forecasts change after prepare
    exc = _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, model="M3"))
    assert exc.code == CONFLICT
    assert not (out / "models" / "M3").exists()


def _rebound(real, arm, binding):
    """``real`` (base._prepare) with the table of ``arm``'s model (found by its role) given ``binding``; its rows and forecasts stay."""
    def rebound(src, stage, ids=None, *admission):
        roster, bound, production = real(src, stage, ids, *admission)
        mid = next(m["model_id"] for m in roster["models"] if arm in m["roles"])
        return roster, {**bound, "tables": {**bound["tables"], mid: {**bound["tables"][mid], "binding": binding}}}, production
    return rebound


def _m0_binding_moves_in(monkeypatch, stage):
    """M0's binding moves only while arms.stage_table runs in ``stage``: the shared loader and the rest of the run see the prepared binding."""
    real_table, real_prepare = arms.stage_table, base._prepare

    def moved(src, stage_, pop, arm, m0_table, stored, receipt):
        if stage_ != stage: return real_table(src, stage_, pop, arm, m0_table, stored, receipt)
        monkeypatch.setattr(base, "_prepare", _rebound(real_prepare, "M0", {"model": "M0", "moved": True}))
        try: return real_table(src, stage_, pop, arm, m0_table, stored, receipt)
        finally: monkeypatch.setattr(base, "_prepare", real_prepare)
    monkeypatch.setattr(arms, "stage_table", moved)


def test_an_m3_binding_that_moved_after_prepare_refuses_population_changed_at_inner(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.assign(pred_move=5.5))
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)  # M0 first
    monkeypatch.setattr(base, "_prepare", _rebound(base._prepare, "M3", {"model": "M3", "moved": True}))  # the binding moves; the values do not
    exc = _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, model="M3"))
    assert exc.code == CONFLICT
    assert not (out / "models" / "M3").exists()


def test_an_m3_binding_that_moved_after_prepare_refuses_population_changed_at_outer(tmp_path, monkeypatch, m0, stubbed):
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: t.assign(pred_move=5.5))
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)  # every inner and M0's outer run before the binding moves
    _outer(src, out, frames, pins, receipt, model="M0")
    monkeypatch.setattr(base, "_prepare", _rebound(base._prepare, "M3", {"model": "M3", "moved": True}))
    m3 = out / "models" / "M3"
    files_before = {p for p in m3.rglob("*") if p.is_file()}
    calls = []
    exc = _refused("population_changed", lambda: _outer(src, out, frames, pins, receipt, model="M3", calls=calls))
    assert exc.code == CONFLICT
    assert calls == [] and not (m3 / "months").exists()
    assert not (m3 / "receipts" / "inputs_outer.json").exists() and not (m3 / "receipts" / "outer_summary.json").exists()
    assert {p for p in m3.rglob("*") if p.is_file()} == files_before


def test_the_m0_stage_records_the_binding_the_population_holds(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)
    mdir = out / "models" / "M0"
    assert receipts.load_receipt(out / "receipts" / "population.json")["arms"]["M0"]["bindings"]["inner"] == {"model": "M0"}
    assert receipts.load_receipt(mdir / "receipts" / "inner_summary.json")["arm_binding"] == {"model": "M0"}
    assert receipts.load_receipt(mdir / "receipts" / "inputs_inner.json")["arm_binding"] == {"model": "M0"}


def test_an_m0_binding_that_moved_after_prepare_refuses_population_changed_at_inner(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    _m0_binding_moves_in(monkeypatch, "inner")  # M0's binding moves for the arm check only; the loader still sees the prepared one
    exc = _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt))
    assert exc.code == CONFLICT
    assert "M0 inputs differ" in str(exc)
    assert not (out / "models" / "M0").exists()


def test_an_m0_binding_that_moved_after_prepare_refuses_population_changed_at_outer(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)  # every inner stage runs first, with the prepared binding
    _m0_binding_moves_in(monkeypatch, "outer")
    exc = _refused("population_changed", lambda: _outer(src, out, frames, pins, receipt, model="M0"))
    assert exc.code == CONFLICT
    assert "M0 inputs differ" in str(exc)
    _no_outer_writes(out)


def test_an_m0_table_that_lost_a_common_event_refuses_an_m3_outer_population_changed(tmp_path, monkeypatch, m0, stubbed):
    full = m0.copy()  # M3 keeps the full table, so only M0's reloaded table differs at the outer stage
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: full.copy())
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    _outer(src, out, frames, pins, receipt, model="M0")
    m0.drop("E4", inplace=True)  # a 2025 common-set event leaves M0's table after prepare, every inner and M0's outer
    m3 = out / "models" / "M3"
    files_before = {p for p in m3.rglob("*") if p.is_file()}
    calls = []
    exc = _refused("population_changed", lambda: _outer(src, out, frames, pins, receipt, model="M3", calls=calls))
    assert exc.code == CONFLICT
    assert "the M0 forecasts differ" in str(exc) and calls == []
    assert not (m3 / "months").exists() and not (m3 / "receipts" / "inputs_outer.json").exists() and not (m3 / "receipts" / "outer_summary.json").exists()
    assert {p for p in m3.rglob("*") if p.is_file()} == files_before


# ---- arm events that M0 lacks ---------------------------------------------------------------

def _simulated_during(seen, run):
    """The stub's records (event id, pre_iv30, mcap_usd, implied_move) for the events it was handed while ``run`` ran (``seen`` is its running log)."""
    mark = len(seen)
    run()
    return seen[mark:]


def test_an_arm_event_m0_lacks_is_never_simulated_pooled_or_scored(tmp_path, monkeypatch, m0, stubbed, pools):  # noqa: ARG001
    full = m0.copy()  # the M0 table before the drop: M3 and the other arms are built from it
    m0.drop(["E1", "E3"], inplace=True)  # M0 lacks E1 (2024) and E3 (2025); the other arms keep both
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: full.assign(pred_move=5.5))
    monkeypatch.setitem(mp.OTHERS, "E-log", lambda t: full.copy())
    monkeypatch.setitem(mp.OTHERS, "N-log", lambda t: full.copy())
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    assert pd.read_parquet(out / "population.parquet")["event_id"].tolist() == ["E2", "E4"]
    seen, real_sim = [], f_run._sim  # every event the simulate stub is handed, in order: (id, pre_iv30, mcap_usd, implied_move)

    def recording(chunk, events, pool, **kw):
        seen.extend(zip(events["event_id"].astype(str), events["pre_iv30"], events["mcap_usd"], events["implied_move"]))
        return real_sim(chunk, events, pool, **kw)
    monkeypatch.setattr(f_run, "_sim", recording)
    inner_pools = []
    monkeypatch.setattr(inner, "build_pool", lambda rows, labels, **kw: inner_pools.append(rows.copy()))
    _inner(src, out, frames, pins, receipt, model="M0")
    _inner(src, out, frames, pins, receipt, model="BC")  # BC's inner runs after M0's; the pool mark below is taken after it
    pool_mark = len(inner_pools)
    m3_inner = _simulated_during(seen, lambda: _inner(src, out, frames, pins, receipt, model="M3"))
    m3_inner_pools = inner_pools[pool_mark:]
    _inner(src, out, frames, pins, receipt, model="E-log")
    _inner(src, out, frames, pins, receipt, model="N-log")
    _inner(src, out, frames, pins, receipt, model="Q_raw")
    _outer(src, out, frames, pins, receipt, model="M0")
    pool_mark = len(pools)  # the autouse pools fixture records each outer month's (rows, labels)
    m3_outer = _simulated_during(seen, lambda: _outer(src, out, frames, pins, receipt, model="M3"))
    m3_outer_pools = pools[pool_mark:]
    assert {rec[0] for rec in m3_inner} == {"E2"} and {rec[0] for rec in m3_outer} == {"E4"}
    assert [rec[1:] for rec in m3_inner + m3_outer] == [(40.0, 2e10, 5.0), (40.0, 2e10, 5.0)]  # the two M3 events' facts, none NaN
    assert [set(rows.index.astype(str)) for rows in m3_inner_pools] == [set()]  # E2 is dated 2024-02-05, after the 2024-02 month start
    assert [set(rows.index.astype(str)) for rows, _labels in m3_outer_pools] == [{"E2"}]  # the 2025-02 pool rows: E2 only
    mdir = out / "models" / "M3"
    for sub in ("scored", "labels", "months"):
        files = sorted((mdir / sub).rglob("*.parquet"))
        assert files, sub
        for path in files:
            assert set(pd.read_parquet(path)["event_id"].astype(str)) <= {"E2", "E4"}, path
    assert any(not pd.read_parquet(path).empty for path in (mdir / "scored").rglob("*.parquet"))


def test_an_arm_only_event_obeys_the_facts_and_label_rules_in_coverage(tmp_path, monkeypatch, m0):
    full = m0.copy()
    m0.drop(["E2", "E3"], inplace=True)  # M0 lacks E2 (2024) and E3 (2025): both are arm-only events
    monkeypatch.setitem(mp.OTHERS, "M3", lambda t: full.assign(pred_move=5.5))
    monkeypatch.setitem(mp.OTHERS, "E-log", lambda t: full.copy())
    monkeypatch.setitem(mp.OTHERS, "N-log", lambda t: full.copy())
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    facts = f_run.FACTS.copy()
    facts.loc["E3", "pre_iv30"] = np.nan  # the arm-only 2025 event E3 has a NaN fact
    label_rows = f_run.LABELS
    label_requested = set()

    def fetch(columns, ids):  # E1 has no label row, so the shared loader drops it from M0's table too: M0 does not keep it
        if "abs_move" in columns:
            label_requested.update(ids)
        return label_rows[label_rows["event_id"].isin(list(ids)) & (label_rows["event_id"] != "E1")].copy()
    src = dataclasses.replace(src, facts=lambda ids: facts.reindex(list(ids)), fetch=fetch)
    summary = prepare.run(src, out, prereg=lambda: receipt)
    coverage = {"2023": {"admitted": 0, "common": 0, "own": _per_arm(), "lost_only": _per_arm()},
                "2024": {"admitted": 2, "common": 0, "own": _per_arm(0, 1, 1, 1), "lost_only": _per_arm(m0_=1)},  # E2 is counted for M3, E-log, N-log; lost only by M0
                "2025": {"admitted": 2, "common": 1, "own": _per_arm(1, 1, 1, 1), "lost_only": _per_arm()}}  # E3 (NaN fact) is in no arm's own
    assert summary == {"stage": "prepare", "events": 1, "coverage": coverage}
    frame = pd.read_parquet(out / "population.parquet")
    assert frame["event_id"].tolist() == ["E4"]
    assert frame[["f_M0", "f_M3", "f_E-log", "f_N-log", "f_Q_raw", "pred_crush"]].to_numpy().tolist() == [[6.0, 5.5, 6.0, 6.0, 6.25, -12.0]]
    assert "E2" in label_requested  # the arm-only labelled E2 (dropped from M0, kept by M3) is among the label reads
