"""Mixed candidate terminal states retain diagnostics without inventing convergence."""
from types import SimpleNamespace

import pytest

from experiments import size_search_report as report
from experiments.magnitude_search_refits import refit_key
from experiments.size_distribution_report import TrialArrays


def test_mixed_failed_and_successful_trials_report_diagnostics(monkeypatch):
    plan = {"plan_id": "plan", "horizons": [5, 3, 1], "folds": [{"outer": {"year": "2024",
        "training_candidate_event_ids": ["e"], "evaluation_event_ids": ["e"]},
        "inner": [{"year": "2023", "training_candidate_event_ids": ["e"]}]}],
        "candidates": [{"candidate_id": "ok"}, {"candidate_id": "failed"}]}
    result = {"predictions": [{"event_id": "e", "outer_year": "2024", "horizon_sessions": 1,
                "predicted_absolute_move_pct": 2.0, "absolute_move_pct": 2.0}],
        "folds": [{"outer_year": "2024", "candidate": {"candidate_id": "ok"},
                   "evaluation_inputs": {"omitted_labels": []}}]}
    registration = SimpleNamespace(run_id="run", document={"size_panel": {"context": {
        "target_events": [{"event_id": "e"}], "eligibility_plan": {"frozen": True}}}})
    monkeypatch.setattr(report, "_admit_driver", lambda *a: plan)
    monkeypatch.setattr(report, "collect_outer_results", lambda *a, **k: result)
    monkeypatch.setattr(report, "resource_report", lambda p: {})
    monkeypatch.setattr(report, "paired_report", lambda *a, **k: {"paired": True})
    def read(conn, store, run, slot):
        if slot.startswith("execution:"):
            succeeded = slot.endswith(report.content_hash(["plan", "2024", "2023", "ok"]))
            if succeeded:
                return {"status": "succeeded", "fit_attempt_count": 3, "completed_fit_count": 3,
                    "fits": [{"horizon_sessions": 1}, {"horizon_sessions": 5}],
                    "diagnostics": [{"converged": True}]}
            return {"status": "failed", "fit_attempt_count": 3, "completed_fit_count": 2,
                "fits": [{"horizon_sessions": 1}],
                "diagnostics": [{"converged": False}]}
        if slot.startswith("fit-completed:"):
            success_key = report.content_hash(["plan", "2024", "2023", "ok"])
            if slot.startswith("fit-completed:" + success_key + ":"):
                horizon = slot.rsplit(":", 1)[-1]
                return {"horizon_sessions": int(horizon), "fit_seconds": 1.25 if horizon == "1" else 2.75}
            if slot.endswith(":1"):
                return {"horizon_sessions": 1, "fit_seconds": 0.5}
            return None
        if slot.startswith("terminal:"):
            succeeded = slot.endswith(report.content_hash(["plan", "2024", "2023", "ok"]))
            terminal = {"status": "succeeded" if succeeded else "failed",
                "score_seconds": 0.7 if succeeded else 0.3,
                "rss_delta_kib": 2048 if succeeded else 512}
            if succeeded:
                terminal["inner_metrics"] = [{"horizon_sessions": 1, "mean_absolute_move_pct": 0.4}]
                terminal["predictions"] = [{"event_id": "e", "horizon_sessions": 1,
                    "predicted_absolute_move_pct": 2.0, "absolute_move_pct": 2.0}]
            return terminal
        if slot.startswith("outer-forecasts:"):
            return []
        return {"result": {"forecasts": [], "fit_details": [
            {"horizon_sessions": 1, "component_fits": 2, "logical_fits": 1}]}}
    monkeypatch.setattr(report, "read_record", read)
    observed = report.collect(None, None, None, registration, {}, None)
    succeeded, failed = observed["inner_fits"]
    assert [f["status"] for f in observed["inner_fits"]] == ["succeeded", "failed"]
    assert [f["fit_attempt_count"] for f in observed["inner_fits"]] == [3, 3]
    assert [f["completed_fit_count"] for f in observed["inner_fits"]] == [3, 2]
    assert succeeded["diagnostics"] == [{"converged": True}]
    assert failed["diagnostics"] == []
    assert succeeded["fit_seconds"] == [
        {"horizon_sessions": 5, "seconds": 2.75},
        {"horizon_sessions": 3, "seconds": 2.75},
        {"horizon_sessions": 1, "seconds": 1.25},
    ]
    assert failed["fit_seconds"] == [{"horizon_sessions": 1, "seconds": 0.5}]
    assert succeeded["score_seconds"] == 0.7
    assert failed["score_seconds"] == 0.3
    assert succeeded["rss_delta_kib"] == 2048
    assert failed["rss_delta_kib"] == 512
    assert succeeded["inner_metrics"] == [{"horizon_sessions": 1, "mean_absolute_move_pct": 0.4}]
    assert failed["inner_metrics"] is None
    assert observed["comparison_fits"][0]["component_fits"] == 2
    assert observed["distribution"]["schema_version"] == "size_distribution.v1"
    assert [row["distribution"]["status"] for row in observed["inner_fits"]] == ["no_pool", "trial_failed"]


def test_candidate_evidence_distinguishes_missing_metrics_from_empty(monkeypatch):
    plan = {"plan_id": "plan", "horizons": [1], "folds": [{"outer": {"year": "2024"},
        "inner": [{"year": "2023"}]}], "candidates": [
            {"candidate_id": "legacy"}, {"candidate_id": "empty"}]}
    legacy_key = report.content_hash(["plan", "2024", "2023", "legacy"])
    empty_key = report.content_hash(["plan", "2024", "2023", "empty"])

    def read(conn, store, run_id, slot):
        if slot.startswith("execution:"):
            return {"status": "succeeded", "fits": []}
        if slot.startswith("fit-completed:"):
            return None
        if slot == "terminal:" + legacy_key:
            return {"status": "succeeded", "predictions": [{"event_id": "e", "horizon_sessions": 1,
                "predicted_absolute_move_pct": 2.0, "absolute_move_pct": 3.0}]}
        if slot == "terminal:" + empty_key:
            return {"status": "succeeded", "inner_metrics": [], "predictions": []}
        raise AssertionError(f"unexpected journal slot: {slot}")

    monkeypatch.setattr(report, "read_record", read)
    rows = report._candidate_evidence(None, None, "run", plan)

    assert [row["inner_metrics"] for row in rows] == [None, []]

    predictions = TrialArrays()
    report._candidate_evidence(None, None, "run", plan, predictions)
    assert set(predictions) == {legacy_key, empty_key}
    assert predictions[legacy_key][1][0].tolist() == [2.0]
    assert predictions[legacy_key][1][1].tolist() == [3.0]
    assert predictions[legacy_key][1][2].tolist() == ["e"]
    assert predictions[empty_key][1][0].size == 0


def test_candidate_evidence_predictions_skip_failed_and_target_plans(monkeypatch):
    plan = {"plan_id": "plan", "horizons": [1], "folds": [
        {"outer": {"year": "2024"}, "inner": [{"year": "2023"}]}],
        "candidates": [{"candidate_id": "ok"}, {"candidate_id": "failed"}]}
    ok_key = report.content_hash(["plan", "2024", "2023", "ok"])
    failed_key = report.content_hash(["plan", "2024", "2023", "failed"])

    def read(conn, store, run_id, slot):
        if slot.startswith("execution:"):
            return {"status": "succeeded"}
        if slot.startswith("fit-completed:"):
            return None
        if slot == "terminal:" + ok_key:
            return {"status": "succeeded", "predictions": [{"event_id": "e", "horizon_sessions": 1,
                "predicted_absolute_move_pct": 2.0, "absolute_move_pct": 3.0}]}
        if slot == "terminal:" + failed_key:
            return {"status": "failed", "predictions": [{"event_id": "e", "horizon_sessions": 1,
                "predicted_absolute_move_pct": 9.0, "absolute_move_pct": 9.0}]}
        raise AssertionError(f"unexpected journal slot: {slot}")

    monkeypatch.setattr(report, "read_record", read)
    predictions = TrialArrays()
    report._candidate_evidence(None, None, "run", plan, predictions)
    assert set(predictions) == {ok_key}
    assert predictions[ok_key][1][0].tolist() == [2.0]
    assert predictions[ok_key][1][1].tolist() == [3.0]
    predictions = TrialArrays()
    report._candidate_evidence(None, None, "run",
        {**plan, "target": {"column": "absolute_move_pct"}}, predictions)
    assert predictions == {}


def test_candidate_evidence_refuses_malformed_stored_prediction(monkeypatch):
    plan = {"plan_id": "plan", "horizons": [1], "folds": [
        {"outer": {"year": "2024"}, "inner": [{"year": "2023"}]}],
        "candidates": [{"candidate_id": "malformed"}]}
    key = report.content_hash(["plan", "2024", "2023", "malformed"])

    def read(conn, store, run_id, slot):
        if slot.startswith("execution:"):
            return {"status": "succeeded"}
        if slot.startswith("fit-completed:"):
            return None
        if slot == "terminal:" + key:
            return {"status": "succeeded", "predictions": [{"event_id": "e"}]}
        raise AssertionError(f"unexpected journal slot: {slot}")

    monkeypatch.setattr(report, "read_record", read)
    with pytest.raises(KeyError):
        report._candidate_evidence(None, None, "run", plan, TrialArrays())


def test_collect_uses_verified_callback_inputs_per_outer_fold(monkeypatch):
    folds = [{"outer": {"year": year, "training_candidate_event_ids": ["t" + year],
                        "evaluation_event_ids": ["e" + year]}, "inner": []}
             for year in ("2024", "2025")]
    plan = {"plan_id": "plan", "horizons": [1], "folds": folds, "candidates": []}
    result = {"predictions": [
        {"event_id": "e" + group["outer"]["year"], "outer_year": group["outer"]["year"],
         "horizon_sessions": 1,
         "predicted_absolute_move_pct": 3.0, "absolute_move_pct": 4.0} for group in folds],
        "folds": [{"outer_year": group["outer"]["year"],
                   "candidate": {"candidate_id": "c" + group["outer"]["year"]},
                   "evaluation_inputs": {"omitted_labels": []}} for group in folds]}
    registration = SimpleNamespace(run_id="run", document={
        "size_panel": {"context": {
            "target_events": [{"event_id": "e2024"}, {"event_id": "e2025"}],
            "eligibility_plan": {"frozen": True}}},
        "magnitude_execution": {"evaluation_labels_before": "2025-01-01"}})
    monkeypatch.setattr(report, "_admit_driver", lambda *a: plan)
    monkeypatch.setattr(report, "resource_report", lambda p: {})
    invoked = []

    def fake_collect(*args, input_callback=None, stored_selection=None):
        assert input_callback is not None
        assert stored_selection is True
        for group in folds:
            outer = group["outer"]
            fold = {**outer, "evaluation_labels_before": "2025-01-01"}
            inputs = {"training": [{"event_id": "t" + outer["year"], "absolute_move_pct": 4.0}],
                      "features": [
                          {"event_id": "t" + outer["year"], "horizon_sessions": 1, "implied_move": 2.0},
                          {"event_id": "e" + outer["year"], "horizon_sessions": 1, "implied_move": 3.0},
                          {"event_id": "e" + outer["year"], "horizon_sessions": 3, "implied_move": 9.0}]}
            input_callback(fold, inputs)
            invoked.append(outer["year"])
        return result

    monkeypatch.setattr(report, "collect_outer_results", fake_collect)
    captured = {}
    paired_report_result = {"paired": True}

    def paired(*args, **kwargs):
        captured.update(kwargs)
        return paired_report_result

    monkeypatch.setattr(report, "paired_report", paired)

    def read(conn, store, run_id, slot):
        if slot.startswith("outer-forecasts:"):
            return []
        return {"result": {"forecasts": [], "fit_details": []}}

    monkeypatch.setattr(report, "read_record", read)
    observed = report.collect(None, None, None, registration, {}, None)

    assert observed["paired"] is paired_report_result
    assert "winners" not in observed
    assert invoked == ["2024", "2025"]
    assert captured["implied_scales"] == {
        "2024": {"scale": 2.0, "fit_n": 1}, "2025": {"scale": 2.0, "fit_n": 1}}
    assert captured["implied_moves"] == {("e2024", 1): 3.0, ("e2025", 1): 3.0}
    assert observed["distribution"]["schema_version"] == "size_distribution.v1"
    assert [row["status"] for row in observed["distribution"]["outer"]
            if row["arm"] == "selected"] == ["no_pool", "no_pool"]
    assert not hasattr(report, "fold_inputs")
    assert not hasattr(report, "read_stored_panel")
    assert not hasattr(report, "_panel_columns")
    assert not hasattr(report, "qualified_recipe")
    assert not hasattr(report, "SnapshotRef")
    assert not hasattr(report, "from_document")
    assert not hasattr(report, "_implied_move_scales")
    assert not hasattr(report, "_implied_moves")


def test_collect_releases_trial_arrays_after_distribution(monkeypatch):
    plan = {"plan_id": "plan", "horizons": [1], "folds": [{"outer": {"year": "2024",
        "training_candidate_event_ids": ["e"], "evaluation_event_ids": ["e"]},
        "inner": [{"year": "2023", "training_candidate_event_ids": ["e"]}]}],
        "candidates": [{"candidate_id": "c"}]}
    result = {"predictions": [], "folds": [{"outer_year": "2024",
        "candidate": {"candidate_id": "c"},
        "evaluation_inputs": {"omitted_labels": []}}]}
    registration = SimpleNamespace(run_id="run", document={"size_panel": {"context": {
        "target_events": [], "eligibility_plan": {}}}})
    key = report.content_hash(["plan", "2024", "2023", "c"])

    def read(conn, store, run_id, slot):
        if slot.startswith("execution:"):
            return {"status": "succeeded"}
        if slot.startswith("fit-completed:"):
            return None
        if slot == "terminal:" + key:
            return {"status": "succeeded", "predictions": [{"event_id": "e", "horizon_sessions": 1,
                "predicted_absolute_move_pct": 2.0, "absolute_move_pct": 3.0}]}
        if slot.startswith("outer-forecasts:"):
            return []
        return {"result": {"forecasts": [], "fit_details": []}}

    monkeypatch.setattr(report, "_admit_driver", lambda *a: plan)
    monkeypatch.setattr(report, "collect_outer_results", lambda *a, **k: result)
    monkeypatch.setattr(report, "resource_report", lambda p: {})
    monkeypatch.setattr(report, "paired_report", lambda *a, **k: {})
    monkeypatch.setattr(report, "read_record", read)
    retained, sizes = [], []

    def distribution(plan_arg, arrays, outer_rows, selected_ids):
        retained.append(arrays)
        sizes.append(len(arrays))
        return {"schema_version": "size_distribution.v1", "status": "ok", "inner": []}

    monkeypatch.setattr(report, "collect_distribution", distribution)
    observed = report.collect(None, None, None, registration, {}, None)
    assert sizes == [1]
    assert retained[0] == {}
    assert observed["distribution"]["status"] == "ok"


@pytest.mark.parametrize("value", [-1, True, "2.0", float("nan"), float("inf")])
def test_fit_implied_scale_rejects_invalid_non_null_implied_move(value):
    features = [{"event_id": "e", "horizon_sessions": 1, "implied_move": value}]
    with pytest.raises(ValueError, match="invalid implied move"):
        report.fit_implied_scale(["e"], {"e": 4.0}, features, [1])


def test_fit_implied_scale_null_training_feature_abstains_without_fit_count():
    features = [
        {"event_id": "e1", "horizon_sessions": 1, "implied_move": None},
        {"event_id": "e2", "horizon_sessions": 1, "implied_move": 2.0},
    ]
    result = report.fit_implied_scale(["e1", "e2"], {"e1": 100.0, "e2": 4.0}, features, [1])
    assert result == {"scale": 2.0, "fit_n": 1}


def test_fit_implied_scale_null_only_training_feature_abstains():
    features = [{"event_id": "e", "horizon_sessions": 1, "implied_move": None}]
    result = report.fit_implied_scale(["e"], {"e": 4.0}, features, [1])
    assert result == {"scale": None, "fit_n": 0}


def test_fit_implied_scale_zero_no_quote_sentinel_rows_abstain():
    features = [
        {"event_id": "zero", "horizon_sessions": 1, "implied_move": 0},
        {"event_id": "zero", "horizon_sessions": 3, "implied_move": 0.0},
        {"event_id": "nonzero", "horizon_sessions": 1, "implied_move": 2.0},
        {"event_id": "nonzero", "horizon_sessions": 3, "implied_move": 4.0},
    ]
    result = report.fit_implied_scale(
        ["zero", "nonzero"], {"zero": 100.0, "nonzero": 4.0}, features, (1, 3))
    assert result == {"scale": pytest.approx(1.2), "fit_n": 2}


def test_fit_implied_scale_still_skips_unavailable_or_invalid_labels():
    features = [
        {"event_id": "missing", "horizon_sessions": 1, "implied_move": 3.0},
        {"event_id": "invalid", "horizon_sessions": 1, "implied_move": 3.0},
        {"event_id": "valid", "horizon_sessions": 1, "implied_move": 2.0},
    ]
    labels = {"invalid": float("nan"), "valid": 4.0}
    result = report.fit_implied_scale(["missing", "invalid", "valid"], labels, features, [1])
    assert result == {"scale": 2.0, "fit_n": 1}


@pytest.mark.parametrize("horizon", [True, 1.0])
def test_fit_implied_scale_refuses_malformed_feature_horizon(horizon):
    features = [{"event_id": "e", "horizon_sessions": horizon, "implied_move": 2.0}]
    with pytest.raises(ValueError, match="invalid feature horizon"):
        report.fit_implied_scale(["e"], {"e": 4.0}, features, [1])


@pytest.mark.parametrize("horizons", [(), [], (True,), (1.0,), (2,), (1, 1)])
def test_fit_implied_scale_refuses_invalid_horizon_declarations(horizons):
    features = [{"event_id": "e", "horizon_sessions": 1, "implied_move": 2.0}]
    with pytest.raises(ValueError, match="nonempty unique subset of integer leads"):
        report.fit_implied_scale(["e"], {"e": 4.0}, features, horizons)


def test_collect_outer_selected_arm_reports_ok_with_allowed_pool(monkeypatch):
    ids = [f"e{index}" for index in range(100)]
    plan = {"plan_id": "plan", "horizons": [1], "folds": [{
        "outer": {"year": "2024", "training_candidate_event_ids": ids,
                  "evaluation_event_ids": ["outer"]},
        "inner": [{"year": "2021", "training_candidate_event_ids": ids}]}],
        "candidates": [{"candidate_id": "c"}]}
    rows = [{"event_id": event_id, "horizon_sessions": 1,
             "predicted_absolute_move_pct": float(index + 1),
             "absolute_move_pct": 2.0 * (index + 1)}
            for index, event_id in enumerate(ids)]
    key = report.content_hash(["plan", "2024", "2021", "c"])
    result = {"predictions": [{"event_id": "outer", "outer_year": "2024",
                "horizon_sessions": 1, "predicted_absolute_move_pct": 10.0,
                "absolute_move_pct": 20.0}],
        "folds": [{"outer_year": "2024", "candidate": {"candidate_id": "c"},
                   "evaluation_inputs": {"omitted_labels": []}}]}
    registration = SimpleNamespace(run_id="run", document={"size_panel": {"context": {
        "target_events": [{"event_id": "outer"}], "eligibility_plan": {}}}})
    monkeypatch.setattr(report, "_admit_driver", lambda *a: plan)
    monkeypatch.setattr(report, "collect_outer_results", lambda *a, **k: result)
    monkeypatch.setattr(report, "resource_report", lambda p: {})
    monkeypatch.setattr(report, "paired_report", lambda *a, **k: {})

    def read(conn, store, run, slot):
        if slot.startswith("execution:"):
            return {"status": "succeeded"}
        if slot.startswith("fit-completed:"):
            return None
        if slot == "terminal:" + key:
            return {"status": "succeeded", "predictions": rows}
        if slot.startswith("outer-forecasts:"):
            return []
        return {"result": {"forecasts": [], "fit_details": []}}

    monkeypatch.setattr(report, "read_record", read)
    observed = report.collect(None, None, None, registration, {}, None)
    selected = next(row for row in observed["distribution"]["outer"]
                    if row["arm"] == "selected")
    assert selected["status"] == "ok"
    assert selected["pooled"]["n_pool"] == 100 and selected["pooled"]["n_scored"] == 1
    assert "pinball_p50" in selected["pooled"]


def test_collect_adds_winners_rows_for_winner_rules_plans(monkeypatch):
    years = ("2024", "2025")
    plan = {"plan_id": "plan", "horizons": [1], "folds": [
        {"outer": {"year": year, "training_candidate_event_ids": ["t" + year],
                   "evaluation_event_ids": ["e" + year]}, "inner": []} for year in years],
        "candidates": [{"candidate_id": "a", "recipe": {}}, {"candidate_id": "b", "recipe": {}}],
        "selection": {"winner_rules": ["overall", "rmse", "mae"], "extra_refits": ["x"]}}
    refits = [{"outer_year": year, "candidate_id": cid, "status": "completed", "result": {}}
              for year in years for cid in ("a", "b", "x")]
    result = {"predictions": [
        {"event_id": "e" + year, "outer_year": year, "horizon_sessions": 1,
         "predicted_absolute_move_pct": 3.0, "absolute_move_pct": 4.0} for year in years],
        "folds": [{"outer_year": year, "candidate": {"candidate_id": "a"},
                   "evaluation_inputs": {"omitted_labels": []}} for year in years],
        "refits": refits}
    registration = SimpleNamespace(run_id="run", document={"size_panel": {"context": {
        "target_events": [{"event_id": "e" + year, "ticker": ticker, "event_date": year + "-01-20"}
                          for year, ticker in zip(years, ("A", "B"))],
        "eligibility_plan": {"frozen": True}}}})
    score_rows = [{"candidate_id": "a", "metrics": {"rmse": 2.0, "mae": 1.0}, "normalized": {}, "blend_score": 0.5},
                  {"candidate_id": "b", "metrics": {"rmse": 1.0, "mae": 1.5}, "normalized": {}, "blend_score": 0.4}]
    selection = {"selections": [
        {"outer_year": year, "scores": score_rows, "selected_candidate_id": "a",
         "winners": {"overall": {"candidate_id": "a", "tie_band": 0.1},
                     "rmse": {"candidate_id": "b", "tie_band": 0.1},
                     "mae": {"candidate_id": "a", "tie_band": 0.2}}}
        for year in years]}
    offsets = {"a": -1.0, "b": -0.5, "x": -2.0}
    outer = {"outer-forecasts:" + refit_key(plan, year, cid): [
                {"event_id": "e" + year, "horizon_sessions": 1, "predicted_absolute_move_pct": 4.0 + offsets[cid]}]
             for year in years for cid in offsets}
    comparison = {"comparison-terminal:" + report.content_hash([plan["plan_id"], year, "comparison"]): {
                      "result": {"forecasts": [{"event_id": "e" + year, "horizon_sessions": 1,
                                                "predicted_absolute_move_pct": 2.0, "abstention": None,
                                                "history_mean": 4.0, "quote_status": "present"}],
                                 "fit_details": []}}
                  for year in years}
    monkeypatch.setattr(report, "_admit_driver", lambda *a: plan)
    monkeypatch.setattr(report, "collect_outer_results", lambda *a, **k: result)
    monkeypatch.setattr(report, "resource_report", lambda p: {})
    slots = []

    def read(conn, store, run, slot):
        slots.append(slot)
        if slot == "selection":
            return selection
        if slot in outer:
            return outer[slot]
        if slot in comparison:
            return comparison[slot]
        raise AssertionError(f"unexpected journal slot: {slot}")

    monkeypatch.setattr(report, "read_record", read)
    observed = report.collect(None, None, None, registration, {}, None)

    winners = {row["candidate_id"]: row for row in observed["winners"]}
    assert [row["candidate_id"] for row in observed["winners"]] == ["a", "b"]
    assert winners["a"]["rules"] == ["mae", "overall"] and winners["a"]["primary"] is True
    assert winners["b"]["rules"] == ["rmse"] and winners["b"]["primary"] is False
    assert winners["a"]["status"] == "completed" and winners["b"]["status"] == "completed"
    assert "x" not in winners
    for year in years:
        for cid in ("a", "b"):
            assert "outer-forecasts:" + refit_key(plan, year, cid) in slots
        assert "outer-forecasts:" + refit_key(plan, year, "x") not in slots
    # The primary (overall-winner) paired result is still built from the selected candidate "a".
    assert observed["paired"]["paired_events"] == 2
    assert observed["paired"]["difference"]["mae"] == pytest.approx(-1.0)
