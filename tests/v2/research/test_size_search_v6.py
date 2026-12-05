"""Synthetic v6 source admission, sealed neural execution and read-only replay."""
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from engine.models.no_fit import no_fit_guard as legacy_no_fit_guard
from engine.v2.contracts import ArtifactRef
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore, SystemClock, from_document
from engine.v2.models.no_fit import no_fit_guard
from engine.v2.ops.catalog import connect
from engine.v2.research.magnitude_panel_qualified_table import recipe
from experiments import eligible_history, size_panel
from experiments import magnitude_search_plan as planner
from experiments import magnitude_search_trials as trials
from experiments import size_search_binding as binding
from experiments.native_registration import reserve_native_registration, verify_native_registration
from experiments.v2_magnitude_search_run import seal_search_run
from tests.v2.models.training.test_magnitude_mlp import independent_oracle
from tests.v2.research.magnitude_trial_support import poison_outcomes, prediction_spec
from tests.v2.research.test_magnitude_panel_qualified import panel_data
from tests.v2.research.test_magnitude_search_request_v6 import (
    PROFILES, V8_ADDITIONS, v6_request, v8_request)


def _case(tmp_path, request, experiment_id, *, days=None, values=None, labels_before="2025-01-01",
          outer_year="2024", inner_year="2023", calendar_end=None, as_of_month=None):
    days = days or ["2022-06-02", "2022-09-06", "2022-11-01", "2023-01-03", "2023-06-02", "2024-06-17"]
    values = values or [2., 3., 4., 5., 6., 7.]
    panel_parameters = {"days": days, "values": values}
    if calendar_end is not None:
        panel_parameters["calendar_end"] = calendar_end
    if as_of_month is not None:
        panel_parameters["as_of_month"] = as_of_month
    generator = panel_data.__wrapped__(tmp_path, SimpleNamespace(param=panel_parameters))
    data = next(generator)
    ids = [event["event_id"] for event in data.events]
    history_request = {**data.request, "limits": data.panel_request["limits"],
                       "event_ids": ids, "horizons": [1]}
    history = eligible_history.materialize(data.repository, data.panel_source, **history_request)
    panel_request = {**data.panel_request, "event_ids": ids, "horizons": [1],
                     "history_snapshot": history["feature_snapshot"]}
    panel = size_panel.materialize(data.repository, data.panel_source, **panel_request)
    panel_request.update(feature_snapshot_id=panel["feature_snapshot"].snapshot_id,
        history_snapshot=history["feature_snapshot"].snapshot_id, price_history_snapshot=data.prices.snapshot_id)
    request["space"] = {family: {axis: values[:1] for axis, values in axes.items()}
                        for family, axes in request["space"].items()}
    request.update(feature_dictionary_hash=recipe("HMO")["dictionary_hash"],
        feature_snapshot_id=panel["feature_snapshot"].snapshot_id,
        history_snapshot_id=history["feature_snapshot"].snapshot_id,
        outer_years=[outer_year], inner_years={outer_year: [inner_year]}, max_candidates=13, max_fits=14)
    request["eligibility_policy_ref"].update(plan_id=panel["context"]["eligibility_plan"]["plan_id"])
    # Existing bounded synthetic integration policy, not new estimator/runtime limits.
    request["limits"] = {"child": {"memory_bytes": 2 << 30, "cpu_seconds": 30, "wall_seconds": 60},
        "parent": {"memory_bytes": 4 << 30, "wall_seconds": 600},
        "build": {"memory_bytes": 3 << 30, "wall_seconds": 60}, "job": {"wall_seconds": 600}}
    spec = prediction_spec(experiment_id=experiment_id, folds=(outer_year,),
                           runner="experiments/size_search.py")
    registration, spec = binding.prepare(data.repository, spec, request, panel_request,
        scope="panel-source", training_start="2022-01-01", labels_before=labels_before)
    store = data.repository._store
    reserve_native_registration(data.conn, store, registration, spec)
    verify_native_registration(data.conn, store, registration)
    sealed = planner.seal_search_plan(data.conn, store, registration, request)
    ref = from_document(ArtifactRef, sealed["plan_ref"])
    context = (data.conn, store, data.repository, registration, request, ref)
    seal_search_run(*context, clock=SystemClock())
    yield SimpleNamespace(**{**vars(data), "store": store, "request": request, "registration": registration,
                             "plan": sealed["plan"], "ref": ref, "context": context})
    try:
        next(generator)
    except StopIteration:
        pass


@pytest.fixture
def case(tmp_path):
    yield from _case(tmp_path, v6_request(PROFILES[:1]), "synthetic-qualified-size-v6")


@pytest.fixture
def v8_case(tmp_path):
    yield from _case(tmp_path, v8_request(V8_ADDITIONS[:1]), "synthetic-qualified-size-v8")


@pytest.fixture
def cutoff_case(tmp_path):
    yield from _case(
        tmp_path, v6_request(PROFILES[:1]), "synthetic-qualified-size-cutoff",
        days=["2022-06-02", "2022-09-06", "2022-11-01", "2023-01-03", "2023-06-02",
              "2024-06-12", "2024-06-17", "2024-12-30", "2025-12-12", "2025-12-30"],
        values=[2., 3., 4., 5., 6., 5., 7., 6., 8., 9.], labels_before="2026-01-01",
        outer_year="2025", inner_year="2024", calendar_end="2026-01-05",
        as_of_month="2026-06")



def test_v8_chrono_native_fit_date_evidence_and_replay(v8_case, monkeypatch):
    plan = v8_case.plan
    assert v8_case.request["schema_version"] == "magnitude_search_request.v8"
    assert plan["schema_version"] == "magnitude_search_plan.v3"
    neural = [candidate for candidate in plan["candidates"] if candidate["recipe"].get("model") == "mlp"]
    assert len(neural) == 3
    assert {candidate["recipe"]["profile"] for candidate in neural} == {V8_ADDITIONS[0]}
    assert {len(candidate["recipe"]["features"]) for candidate in neural} == {11, 28, 43}
    assert all(candidate["recipe"]["requires_event_dates"] is True for candidate in neural)
    assert planner.read_search_plan(
        v8_case.conn, v8_case.store, v8_case.registration, v8_case.request, v8_case.ref) == plan

    selected = min(neural, key=lambda candidate: len(candidate["recipe"]["features"]))
    recorder = trials.SearchTrials(*v8_case.context)
    receipt = recorder.execute("2024", "2023", selected["candidate_id"],
                               limits=v8_case.request["limits"]["child"])
    assert receipt["status"] == receipt["terminal"]["status"] == "succeeded"
    assert receipt["fit_attempt_count"] == receipt["completed_fit_count"] == 1
    diagnostics = receipt["diagnostics"][0]
    assert diagnostics["component_fits"] == 1
    assert diagnostics["loss_scale"] == "standardized_target"
    assert np.isfinite(diagnostics["loss"])
    assert 0 < diagnostics["n_iter"] <= 400
    assert diagnostics["converged"] is (diagnostics["n_iter"] < 400)

    replay = trials.SearchTrials(*v8_case.context)
    before = v8_case.conn.total_changes
    poison_outcomes(monkeypatch, v8_case.repository, v8_case.panel_source, (), all_outcomes=True)
    monkeypatch.setattr(trials, "run_fitted_trial", lambda *args: pytest.fail("replay launched a child"))
    monkeypatch.setattr(trials, "evaluation_targets", lambda *args: pytest.fail("replay opened labels"))
    monkeypatch.setattr(v8_case.store, "publish_bytes", lambda *args, **kwargs: pytest.fail("replay wrote an artifact"))
    with no_fit_guard(), legacy_no_fit_guard():
        assert replay.execute("2024", "2023", selected["candidate_id"],
                              limits=v8_case.request["limits"]["child"]) == receipt
    assert v8_case.conn.total_changes == before


def _clone_case(case, path):
    conn = connect(path / "catalog.sqlite")
    case.conn.backup(conn)
    shutil.copytree(case.store.root, path / "store")
    store = ArtifactStore(path / "store")
    return (conn, store, Repository(conn, store, pin_snapshots=True),
            case.registration, case.request, case.ref)


def test_v6_workers_one_and_two_match_candidates_results_and_metrics(case, tmp_path, monkeypatch):
    import math

    from experiments import v2_magnitude_search_run as search_run
    from experiments import worker_pool
    from experiments.magnitude_report import magnitude_metrics
    from experiments.size_search_report import collect

    assert any(candidate["recipe"].get("model") == "mlp" for candidate in case.plan["candidates"])
    original_executor, executor_calls = search_run.ProcessPoolExecutor, []

    def spy_executor(*args, **kwargs):
        executor_calls.append(kwargs.get("max_workers"))
        return original_executor(*args, **kwargs)

    monkeypatch.setattr(search_run, "ProcessPoolExecutor", spy_executor)
    monkeypatch.setattr(worker_pool, "ProcessPoolExecutor", spy_executor)

    def execute(name, workers):
        path = tmp_path / name
        path.mkdir()
        conn, store, repository, registration, _, plan_ref = _clone_case(case, path)
        request = {**case.request, "workers": workers}
        context = (conn, store, repository, registration, request, plan_ref)
        try:
            result = search_run.run_search(*context, limits=request["limits"]["child"])
            report = collect(*context)
        finally:
            conn.close()
        return result, report

    serial_result, serial_report = execute("serial", 1)
    parallel_result, parallel_report = execute("parallel", 2)
    # prepublish pool (1), trial pool, selection-verify pool, refit pool, run_search's collect replay pool,
    # then the report's collect replay pool (2 each).
    assert executor_calls == [1, 2, 2, 2, 2, 2]

    # The timing/execution identities differ between serial and worker runs: folds[*].selection_id,
    # folds[*].result_id, and the top-level result_id. They depend on terminal IDs whose records
    # include runtime score_seconds and rss_delta_kib. Remove only these known paths from shallow
    # copies; do not recurse or recompute hashes, and keep all remaining fields exact.
    def shallow_normalize(result):
        normalized = {key: value for key, value in result.items() if key != "result_id"}
        normalized["folds"] = [
            {key: value for key, value in fold.items()
             if key not in ("selection_id", "result_id")}
            for fold in result["folds"]]
        return normalized

    normalized_serial = shallow_normalize(serial_result)
    normalized_parallel = shallow_normalize(parallel_result)
    assert normalized_serial == normalized_parallel
    assert serial_result["folds"][0]["candidate"] == parallel_result["folds"][0]["candidate"]
    assert serial_result["folds"][0]["predictions"] == parallel_result["folds"][0]["predictions"]
    assert serial_result["metrics"] == parallel_result["metrics"]
    assert serial_result["prospective_candidate_id"] == parallel_result["prospective_candidate_id"]

    # Assert worker parity, not a closure-sensitive winner pin: source binding changes candidate IDs and tie-breaks.
    planned_ids = {candidate["candidate_id"] for candidate in case.plan["candidates"]}
    assert serial_result["prospective_candidate_id"] in planned_ids
    (prediction,) = serial_result["predictions"]
    assert prediction["event_id"] == "SYNTH:2024-06-17:0"
    assert prediction["horizon_sessions"] == 1
    assert prediction["absolute_move_pct"] == 7.0
    assert prediction["outer_year"] == "2024"

    # Recompute count, MAE and RMSE from each result's own predictions; this catches pooled
    # metric fields replaced with unrelated constants without pinning any selected value.
    def consistency_oracle(result):
        predictions = result["predictions"]
        errors = [abs(row["absolute_move_pct"] - row["predicted_absolute_move_pct"])
                  for row in predictions]
        scale = max(errors)
        expected = {
            "count": len(errors),
            "mae": math.fsum(errors) / len(errors),
            "rmse": scale * math.sqrt(math.fsum((error / scale) ** 2 for error in errors) / len(errors))
                    if scale else 0.0,
        }
        metrics = result["metrics"]
        assert metrics["count"] == expected["count"]
        assert metrics["mae"] == pytest.approx(expected["mae"], rel=1e-12, abs=1e-12)
        assert metrics["rmse"] == pytest.approx(expected["rmse"], rel=1e-12, abs=1e-12)

    consistency_oracle(serial_result)
    consistency_oracle(parallel_result)

    known_metrics = magnitude_metrics([
        {"absolute_move_pct": 0.0, "predicted_absolute_move_pct": 1.0},
        {"absolute_move_pct": 0.0, "predicted_absolute_move_pct": 3.0},
    ])
    assert known_metrics["count"] == 2
    assert known_metrics["mae"] == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert known_metrics["rmse"] == pytest.approx(math.sqrt(5.0), rel=1e-12, abs=1e-12)

    for report in (serial_report, parallel_report):
        report_ids = [row["candidate_id"] for row in report["inner_fits"]]
        assert len(report_ids) == len(set(report_ids)) == len(planned_ids)
        assert set(report_ids) == planned_ids
    serial_inner = {row["candidate_id"]: row["inner_metrics"] for row in serial_report["inner_fits"]}
    parallel_inner = {row["candidate_id"]: row["inner_metrics"] for row in parallel_report["inner_fits"]}
    assert serial_inner.keys() == parallel_inner.keys() == planned_ids
    for candidate_id in planned_ids:
        serial_metrics = serial_inner[candidate_id]
        assert isinstance(serial_metrics, list) and serial_metrics
        assert all(isinstance(entry, dict) and entry for entry in serial_metrics)
        assert serial_metrics == parallel_inner[candidate_id]


def test_v6_native_seal_neural_trial_and_no_fit_no_label_replay(case, monkeypatch):
    plan = case.plan
    assert plan["schema_version"] == "magnitude_search_plan.v3"
    assert plan["candidate_count"] == 13 and plan["planned_fit_count"] == 14
    assert plan["counts"]["total_component_fits"] == 18
    neural = [c for c in plan["candidates"] if c["recipe"].get("model") == "mlp"]
    assert len(neural) == 3
    assert {len(c["recipe"]["features"]) for c in neural} == {11, 28, 43}
    assert len([c for c in plan["candidates"] if c["recipe"]["schema_version"] ==
                "size_history_mean_candidate.v1"]) == 1
    assert planner.read_search_plan(case.conn, case.store, case.registration, case.request, case.ref) == plan
    selected = min(neural, key=lambda c: len(c["recipe"]["features"]))
    recorder = trials.SearchTrials(*case.context)
    receipt = recorder.execute("2024", "2023", selected["candidate_id"], limits=case.request["limits"]["child"])
    assert receipt["status"] == receipt["terminal"]["status"] == "succeeded"
    assert receipt["fit_attempt_count"] == receipt["completed_fit_count"] == 1
    assert receipt["diagnostics"][0]["component_fits"] == 1
    assert receipt["diagnostics"][0]["converged"] is True
    assert receipt["evaluation_authority"] == "none"
    # New recorder proves durable reconstruction, rather than a warm fit/input memo.
    replay = trials.SearchTrials(*case.context)
    before = case.conn.total_changes
    poison_outcomes(monkeypatch, case.repository, case.panel_source, (), all_outcomes=True)
    monkeypatch.setattr(trials, "run_fitted_trial", lambda *args: pytest.fail("replay launched a child"))
    monkeypatch.setattr(trials, "evaluation_targets", lambda *args: pytest.fail("replay opened labels"))
    monkeypatch.setattr(case.store, "publish_bytes", lambda *args, **kwargs: pytest.fail("replay wrote an artifact"))
    with no_fit_guard(), legacy_no_fit_guard():
        assert replay.execute("2024", "2023", selected["candidate_id"],
                              limits=case.request["limits"]["child"]) == receipt
    assert case.conn.total_changes == before


def test_v6_neural_selection_outer_and_report_replay(case, monkeypatch):
    """Real neural/fallback children and journals; explicit cheap numeric rivals."""
    from experiments import magnitude_search_outer as outer
    from experiments import size_comparison_run as comparison
    from experiments.magnitude_search_inputs import load_fit_inputs
    from experiments.size_search_report import collect
    from experiments.v2_magnitude_search_run import run_search
    from tests.v2.research.test_size_candidate_lifecycle import generic_result

    native = trials.run_fitted_trial
    outer_inputs = []
    jobs = {"mlp": 0, "size_v1_4": 0, "comparator": 0, "numeric_rivals": 0}

    def worker(source, fold, plan, execution, resolved, progress):
        inputs = load_fit_inputs(case.store, source["manifest"], source["inputs_id"],
            fold["evaluation_event_ids"], plan["horizons"], execution["features"])
        assert set(inputs) == {"training", "features"}
        assert {row["event_id"] for row in inputs["training"]}.isdisjoint(fold["evaluation_event_ids"])
        assert all("absolute_move_pct" not in row for row in inputs["features"])
        family = execution.get("model")
        if family in ("mlp", "size_v1_4"):
            jobs[family] += 1
            if family == "mlp" and fold["year"] == "2024":
                outer_inputs.append((inputs, fold, execution))
            return native(source, fold, plan, execution, resolved, progress)
        if execution["schema_version"] == "size_comparison_execution.v1":
            jobs["comparator"] += 1
            return native(source, fold, plan, execution, resolved, progress)
        jobs["numeric_rivals"] += 1
        return generic_result(inputs, fold, plan, execution, progress)

    for module in (trials, outer, comparison):
        monkeypatch.setattr(module, "run_fitted_trial", worker)
    recorder = trials.SearchTrials(*case.context)
    for candidate in case.plan["candidates"]:
        recorder.execute("2024", "2023", candidate["candidate_id"], limits=case.request["limits"]["child"])
    selection = recorder.freeze()
    chosen = selection["selections"][0]["selected_candidate_id"]
    candidate = next(c for c in case.plan["candidates"] if c["candidate_id"] == chosen)
    assert candidate["recipe"].get("model") == "mlp"
    result = outer.execute_outer_fold(*case.context, "2024", limits=case.request["limits"]["child"])
    assert len(result["predictions"]) == 1
    assert candidate["recipe"]["profile"] == PROFILES[0]
    (inputs, fold, execution), = outer_inputs
    indexed = {row["event_id"]: row for row in inputs["features"] if row["horizon_sessions"] == 1}
    train = inputs["training"]
    matrices = [[[indexed[event][column] for column in execution["features"]] for event in events]
                for events in ([row["event_id"] for row in train], fold["evaluation_event_ids"])]
    # Convert JSON nulls to NaN at the numeric boundary, before missing indicators.
    matrices = [np.asarray(matrix, dtype=float) for matrix in matrices]
    _, expected = independent_oracle(matrices[0], [row["absolute_move_pct"] for row in train], matrices[1])
    assert all(value > 0 for value in expected)
    assert [(row["event_id"], row["horizon_sessions"], row["predicted_absolute_move_pct"])
            for row in result["predictions"]] == [
                (event, 1, value) for event, value in zip(fold["evaluation_event_ids"], expected)]
    report = collect(*case.context)
    assert report["paired"]["challenger_abstentions"] == 0
    assert report["paired"]["broad_coverage_metrics"]["challenger"]["count"] == 1
    assert jobs == {"mlp": 4, "size_v1_4": 1, "comparator": 1, "numeric_rivals": 9}
    before = case.conn.total_changes
    # The unchanged comparator revalidates admitted training targets during replay.
    # Prohibit new outer evaluation reads, fitting and writes, not that existing check.
    monkeypatch.setattr(outer, "load_magnitude_targets", lambda *a, **k: pytest.fail("replay outer labels"))
    monkeypatch.setattr(case.store, "publish_bytes", lambda *a, **k: pytest.fail("replay artifact write"))
    for module in (trials, outer, comparison):
        monkeypatch.setattr(module, "run_fitted_trial", lambda *a, **k: pytest.fail("replay fit"))
    with no_fit_guard(), legacy_no_fit_guard():
        assert run_search(*case.context, limits=case.request["limits"]["child"]) == report["search"]
        assert collect(*case.context) == report
    assert case.conn.total_changes == before


def test_v6_outer_cutoff_event_is_excluded_before_targets(cutoff_case, monkeypatch):
    from engine.v2.contracts import SnapshotRef
    from engine.v2.research.magnitude_inputs import load_magnitude_targets
    from experiments import magnitude_search_outer as outer
    from experiments import magnitude_search_trials as search_trials
    from experiments import size_search_binding as size_binding
    from experiments.v2_magnitude_search_run import run_search

    document = cutoff_case.registration.document
    events = document["size_panel"]["context"]["target_events"]
    inner_cutoff = next(event for event in events if event["event_date"] == "2024-12-30")
    inner_retained = next(event for event in events if event["event_date"] == "2024-06-12")
    outer_cutoff = next(event for event in events if event["event_date"] == "2025-12-30")
    outer_retained = next(event for event in events if event["event_date"] == "2025-12-12")
    inner_cutoff_id, inner_retained_id = inner_cutoff["event_id"], inner_retained["event_id"]
    outer_cutoff_id, outer_retained_id = outer_cutoff["event_id"], outer_retained["event_id"]
    assert inner_cutoff["label_end"] == "2024-12-31"
    assert outer_cutoff["label_end"] == "2025-12-31"

    snapshot = from_document(SnapshotRef, document["snapshot"])
    holdout_as_of_month = document["holdouts"]["holdout_as_of_month"]
    inner_stored = load_magnitude_targets(
        cutoff_case.repository, snapshot, as_of_month=holdout_as_of_month,
        labels_before="2025-01-02", event_ids=[inner_cutoff_id], omit_not_computed=True)
    assert inner_stored.loc[0, "target_available_on"] == "2025-01-01"
    outer_stored = load_magnitude_targets(
        cutoff_case.repository, snapshot, as_of_month=holdout_as_of_month,
        labels_before="2026-01-02", event_ids=[outer_cutoff_id], omit_not_computed=True)
    assert outer_stored.loc[0, "target_available_on"] == "2026-01-01"

    (group,) = cutoff_case.plan["folds"]
    outer_fold = group["outer"]
    (inner_fold,) = group["inner"]
    assert outer_fold["training_labels_before"] == "2025-01-01"
    assert inner_fold["evaluation_labels_before"] == "2025-01-01"
    outer_evaluation_cutoff = outer_fold.get(
        "evaluation_labels_before", document["magnitude_execution"]["evaluation_labels_before"])
    assert outer_evaluation_cutoff == "2026-01-01"
    cutoff_reason = ["label_available_at_or_after_cutoff"]
    assert {"event_id": inner_cutoff_id, "reasons": cutoff_reason} in (
        outer_fold["training_exclusions"])
    assert {"event_id": inner_cutoff_id, "reasons": cutoff_reason} in (
        inner_fold["evaluation_exclusions"])
    assert {"event_id": outer_cutoff_id, "reasons": cutoff_reason} in (
        outer_fold["evaluation_exclusions"])

    for fold in (outer_fold, *group["inner"]):
        for cutoff_id in (inner_cutoff_id, outer_cutoff_id):
            assert cutoff_id not in fold["training_candidate_event_ids"]
            assert cutoff_id not in fold["evaluation_event_ids"]
    assert inner_retained_id in inner_fold["evaluation_event_ids"]
    assert outer_retained_id in outer_fold["evaluation_event_ids"]
    assert outer_cutoff["event_date"] < outer_evaluation_cutoff

    seen = {"training": [], "evaluation": []}
    real_training = size_binding.qualify_magnitude_training_targets

    def training(*args, **kwargs):
        rows = real_training(*args, **kwargs)
        seen["training"].extend(rows["event_id"].tolist())
        return rows

    def evaluation(loader):
        def load(*args, **kwargs):
            rows = loader(*args, **kwargs)
            seen["evaluation"].extend(rows["event_id"].tolist())
            return rows
        return load

    monkeypatch.setattr(size_binding, "qualify_magnitude_training_targets", training)
    monkeypatch.setattr(outer, "load_magnitude_targets",
                        evaluation(outer.load_magnitude_targets))
    monkeypatch.setattr(search_trials, "load_magnitude_targets",
                        evaluation(search_trials.load_magnitude_targets))

    result = run_search(*cutoff_case.context, limits=cutoff_case.request["limits"]["child"])
    assert seen["training"] and seen["evaluation"]
    assert inner_cutoff_id not in seen["training"]
    assert outer_cutoff_id not in seen["training"]
    assert inner_cutoff_id not in seen["evaluation"]
    assert outer_cutoff_id not in seen["evaluation"]
    assert inner_retained_id in seen["evaluation"]
    assert outer_retained_id in seen["evaluation"]
    (fold,) = result["folds"]
    scored = {row["event_id"] for row in fold["predictions"]}
    assert inner_cutoff_id not in scored
    assert outer_cutoff_id not in scored
    assert inner_retained_id not in scored
    assert scored == {outer_retained_id}
    assert fold["event_count"] == 1
