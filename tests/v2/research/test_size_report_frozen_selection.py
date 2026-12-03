"""SIZE report reads the run's frozen selection, verified against receipts and attempts, without recomputing it."""
from copy import deepcopy
from unittest.mock import Mock

import pytest

from engine.v2.foundation import canonical_json, content_hash
from engine.v2.ops.errors import OpsError
from experiments import magnitude_search_outer as outer
from experiments import magnitude_search_plan as planner
from experiments import magnitude_search_trials as trials
from experiments import size_comparison_run as comparison
from experiments import size_search_report as report_module
from experiments.magnitude_search_inputs import load_fit_inputs
from experiments.magnitude_search_records import read_record
from experiments.magnitude_search_refits import failed_terminal, refit_key
from experiments.v2_magnitude_search_run import run_search
from tests.v2.research.magnitude_trial_support import poison_outcomes
from tests.v2.research.test_size_candidate_lifecycle import candidate_case, generic_result  # noqa: F401
from tests.v2.research.test_size_search_integration import lead_one_case  # noqa: F401

pytestmark = pytest.mark.xdist_group("size_search_integration")


def _install_worker(case, monkeypatch):
    """Native size and comparator fits run for real; numeric rivals are cheap fakes."""
    native = trials.run_fitted_trial

    def worker(source, fold, plan, execution, resolved, progress):
        if execution.get("model") == "size_v1_4" or execution["schema_version"] == "size_comparison_execution.v1":
            return native(source, fold, plan, execution, resolved, progress)
        inputs = load_fit_inputs(case.store, source["manifest"], source["inputs_id"],
            fold["evaluation_event_ids"], plan["horizons"], execution["features"])
        return generic_result(inputs, fold, plan, execution, progress)

    poison_outcomes(monkeypatch, case.repository, case.panel_source, ["2023-03-20", "2023-04-03", "2023-05-15"])
    for module in (trials, outer, comparison):
        monkeypatch.setattr(module, "run_fitted_trial", worker)


def _complete(case):
    assert run_search(*case.context, limits=case.request["limits"]["child"], collect_results=False) is None


def _tampered_attempt(selection):
    selection["attempts"][0]["terminal_id"] = content_hash("wrong terminal")
    return selection


def _changes(name, selection, key, terminal):
    """Slot -> mutation maps; every mutation receives a deep copy of the stored record."""
    if name == "missing":
        return {"selection": lambda _: None}
    if name == "plan_id":
        altered_id = content_hash({**selection, "plan_id": "other-plan"})
        return {"selection": lambda value: {**value, "plan_id": "other-plan"},
                "outer-start:" + key: lambda value: {**value, "selection_id": altered_id}}
    if name == "selection_content":
        return {"selection": lambda value: {**value, "prospective_candidate_id": "tampered"}}
    if name == "outer_start_selection_id":
        return {"outer-start:" + key: lambda value: {**value, "selection_id": content_hash("tampered")}}
    if name == "inner_terminal":
        return {"terminal:" + terminal: lambda value: {**value, "tampered": True}}
    altered_id = content_hash(_tampered_attempt(deepcopy(selection)))
    return {"selection": _tampered_attempt,
            "outer-start:" + key: lambda value: {**value, "selection_id": altered_id}}


def _forbid(monkeypatch):
    monkeypatch.setattr(trials.SearchTrials, "freeze", lambda *a, **k: pytest.fail("freeze was called"))
    monkeypatch.setattr(outer, "_execute_admitted", lambda *a, **k: pytest.fail("refit admission ran"))
    monkeypatch.setattr(outer, "append_record", lambda *a, **k: pytest.fail("a record was written"))


def test_stored_selection_report_equals_the_recompute_path_and_never_freezes(candidate_case, monkeypatch):
    case = candidate_case
    _install_worker(case, monkeypatch)
    _complete(case)
    real_collect = report_module.collect_outer_results
    freezes = []
    real_freeze = trials.SearchTrials.freeze

    def spy(self, *args, **kwargs):
        freezes.append(self)
        return real_freeze(self, *args, **kwargs)

    def recompute(*args, **kwargs):
        return real_collect(*args, **{**kwargs, "stored_selection": False})

    with monkeypatch.context() as patch:
        patch.setattr(report_module, "collect_outer_results", recompute)
        patch.setattr(trials.SearchTrials, "freeze", spy)
        expected = report_module.collect(*case.context)
    assert freezes

    monkeypatch.setattr(trials.SearchTrials, "freeze", lambda *a, **k: pytest.fail("stored path recomputed the freeze"))
    before = case.conn.total_changes
    report = report_module.collect(*case.context)
    assert canonical_json(report) == canonical_json(expected)
    assert case.conn.total_changes == before


@pytest.mark.parametrize(("name", "reason"), [
    ("missing", "frozen_selection_missing"),
    ("plan_id", "frozen_selection_mismatch"),
    ("selection_content", "frozen_selection_mismatch"),
    ("outer_start_selection_id", "frozen_selection_mismatch"),
    ("inner_terminal", "frozen_selection_mismatch"),
    ("attempt_and_receipt", "frozen_selection_mismatch"),
])
def test_stored_selection_refuses_tampered_evidence_without_recomputing(candidate_case, monkeypatch, name, reason):
    case = candidate_case
    _install_worker(case, monkeypatch)
    _complete(case)
    selection = read_record(case.conn, case.store, case.registration.run_id, "selection")
    key = refit_key(case.plan, "2024")
    inner = case.plan["folds"][0]["inner"][0]
    terminal = planner.trial_key(case.plan, "2024", inner["year"], case.plan["candidates"][0]["candidate_id"])
    changes = _changes(name, selection, key, terminal)
    original = outer.read_record

    def altered(conn, store, run_id, slot):
        value = original(conn, store, run_id, slot)
        return changes[slot](deepcopy(value)) if slot in changes else value

    monkeypatch.setattr(outer, "read_record", altered)
    _forbid(monkeypatch)
    before = case.conn.total_changes
    with pytest.raises(OpsError) as caught:
        report_module.collect(*case.context)
    problem = caught.value.problem
    assert problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert problem.retryable is False
    assert problem.message == {
        "frozen_selection_missing": "stored frozen selection is missing",
        "frozen_selection_mismatch": "stored frozen selection does not match its sealed plan or receipts",
    }[reason]
    assert problem.details == {"reason": reason}
    assert case.conn.total_changes == before


def test_stored_selection_refuses_altered_seal_before_reading_selection(candidate_case, monkeypatch):
    case = candidate_case
    _install_worker(case, monkeypatch)
    _complete(case)
    original_trials_read, original_outer_read = trials.read_record, outer.read_record

    def guard(slot):
        if slot == "selection":
            pytest.fail("selection was read before the seal was admitted")

    def altered(conn, store, run_id, slot):
        guard(slot)
        value = original_trials_read(conn, store, run_id, slot)
        return {**value, "tampered": True} if slot == "seal" else value

    def outer_read(conn, store, run_id, slot):
        guard(slot)
        return original_outer_read(conn, store, run_id, slot)

    monkeypatch.setattr(trials, "read_record", altered)
    monkeypatch.setattr(outer, "read_record", outer_read)
    _forbid(monkeypatch)
    before = case.conn.total_changes
    with pytest.raises(OpsError) as caught:
        report_module.collect(*case.context)
    problem = caught.value.problem
    assert problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert problem.retryable is False
    assert problem.message == "search recording requires its exact sealed plan"
    assert case.conn.total_changes == before


def _fake_plan():
    return {"plan_id": "plan",
            "selection": {"winner_rules": ["overall", "rmse", "mae"]},
            "candidates": [{"candidate_id": value} for value in ("a", "b")],
            "folds": [{"outer": {"year": "2024"}, "inner": [{"year": "2023"}]}],
            "horizons": [1]}


def _fake_stored(plan):
    """Stored selection whose attempts name each fake trial's terminal, as freeze would."""
    keys = [planner.trial_key(plan, "2024", "2023", candidate["candidate_id"]) for candidate in plan["candidates"]]
    attempts = [{"trial_id": key, "terminal_id": content_hash({"trial": key})} for key in keys]
    return keys, {"plan_id": plan["plan_id"], "attempts": attempts,
                  "selections": [{"outer_year": "2024", "selected_candidate_id": "a",
                                  "distinct_winner_ids": ["a", "b"]}],
                  "prospective_candidate_id": "a"}


def _fake_collect(monkeypatch, plan, records, execute):
    keys, _ = _fake_stored(plan)

    def admit(plan, read, visit=None):
        for key in keys:
            visit(key, {"trial": key})

    monkeypatch.setattr(outer, "require_current", lambda *args: None)
    monkeypatch.setattr(outer, "read_search_plan", lambda *args: plan)
    monkeypatch.setattr(outer, "read_record", lambda conn, store, run_id, slot: records.get(slot))
    monkeypatch.setattr(outer, "validate_execution_limits", lambda limits: None)
    monkeypatch.setattr(outer, "_admit_native_trials", admit)
    monkeypatch.setattr(outer, "_native_selection", lambda *args: pytest.fail("stored path recomputed the selection"))
    monkeypatch.setattr(outer, "_execute_admitted", execute)
    monkeypatch.setattr(outer, "magnitude_metrics", lambda *args, **kwargs: {})
    monkeypatch.setattr(trials.SearchTrials, "_admit", lambda self: None)
    monkeypatch.setattr(trials.SearchTrials, "freeze", lambda *a, **k: pytest.fail("freeze was called"))


def _winner_records(plan, stored, *, b_selection_id=None):
    key_a, key_b = refit_key(plan, "2024", "a"), refit_key(plan, "2024", "b")
    selection_id = content_hash(stored)
    return key_a, key_b, {"selection": stored,
               "outer-start:" + key_a: {"limits": {}, "selection_id": selection_id},
               "outer-start:" + key_b: {"limits": {}, "selection_id": b_selection_id or selection_id},
               "outer-terminal:" + key_a: {"status": "succeeded"},
               "outer-terminal:" + key_b: failed_terminal(key_b, "2024", "b", "inputs-b")}


def test_stored_selection_accepts_matching_receipts_for_every_winner_unit(monkeypatch):
    plan = _fake_plan()
    _, stored = _fake_stored(plan)
    key_a, key_b, records = _winner_records(plan, stored)
    fold_a = {"outer_year": "2024",
              "predictions": [{"event_id": "event", "horizon_sessions": 1,
                               "predicted_absolute_move_pct": 1.0, "absolute_move_pct": 2.0}],
              "event_count": 1, "forecast_count": 1, "prospective_candidate_id": "a",
              "holdout_results": {"random": "excluded", "rolling": "excluded"}}
    failed_b = failed_terminal(key_b, "2024", "b", "inputs-b")
    _fake_collect(monkeypatch, plan, records,
                  lambda *args, candidate_id=None, **kwargs: fold_a if candidate_id == "a" else failed_b)

    result = outer.collect_outer_results(None, None, None, Mock(run_id="run"), {}, None, stored_selection=True)

    assert result["refits"] == [
        {"outer_year": "2024", "candidate_id": "a", "status": "completed", "result": fold_a},
        {"outer_year": "2024", "candidate_id": "b", "status": "failed", "result": failed_b},
    ]
    assert result["folds"] == [fold_a]


def test_stored_selection_refuses_one_mismatched_winner_receipt(monkeypatch):
    plan = _fake_plan()
    _, stored = _fake_stored(plan)
    _, _, records = _winner_records(plan, stored, b_selection_id=content_hash("other"))
    _fake_collect(monkeypatch, plan, records, lambda *a, **k: pytest.fail("refit admission ran"))

    with pytest.raises(OpsError) as caught:
        outer.collect_outer_results(None, None, None, Mock(run_id="run"), {}, None, stored_selection=True)

    problem = caught.value.problem
    assert problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert problem.retryable is False
    assert problem.message == "stored frozen selection does not match its sealed plan or receipts"
    assert problem.details == {"reason": "frozen_selection_mismatch"}
