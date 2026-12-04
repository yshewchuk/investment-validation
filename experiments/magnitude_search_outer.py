"""Bounded selected-candidate outer fits; immutable evidence, no final authority."""
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from engine.models.no_fit import forbid_fitting as forbid_legacy_fitting
from engine.v2.contracts import SnapshotRef
from engine.v2.foundation import ArtifactError, canonical_json, content_hash, from_document
from engine.v2.models.no_fit import forbid_fitting
from engine.v2.ops.errors import OpsError, fail
from engine.v2.ops.fingerprints import source_closure
from engine.v2.ops.migrations import require_current
from engine.v2.research.magnitude_inputs import load_magnitude_targets
from engine.v2.research.progress import decision, stage
from experiments.magnitude_failure_reason import valid_reason
from experiments.magnitude_report import magnitude_metrics
from experiments.magnitude_search_evidence import (
    _requires_event_dates,
    admit_fold_inputs,
    evaluation_targets,
    fit_evidence,
    forecast_target,
    normalize_forecasts,
    validate_targets,
)
from experiments.magnitude_search_execution import (
    execution_limits,
    run_fitted_trial,
    validate_execution_limits,
)
from experiments.magnitude_search_inputs import load_inputs, publish_inputs
from experiments.magnitude_search_plan import PLAN_V2, PLAN_V3, read_search_plan, trial_key
from experiments.magnitude_search_records import MIGRATIONS, OWNER, append_record, read_record
from experiments.magnitude_search_blend_outer import blend_outer_result
from experiments.magnitude_search_request import validate_workers
from experiments.magnitude_search_refits import (
    blend_components,
    failed_terminal,
    per_candidate,
    refit_key,
    refit_units,
    required_units,
)
from experiments.magnitude_search_trials import (
    SearchTrials,
    freeze_is_verified,
    plan_key,
)
from experiments.magnitude_search_trials import (
    _completed_fit as _valid_completed_fit,
)
from experiments.magnitude_search_trials import (
    _timing as _valid_timing,
)
from experiments.search_memory_log import log_memory, panel_memo_holder
from experiments.size_fit_diagnostics import evidence as diagnostic_evidence
from experiments.size_fit_diagnostics import keys as diagnostic_keys
from experiments.size_job_budget import resolved_limits
from experiments.size_search_binding import execution_for_candidate


def _conflict():
    return fail("EXPERIMENT_IDENTITY_CONFLICT", "outer evaluation evidence differs from its sealed inputs")


def _equal(left, right):
    if canonical_json(left) != canonical_json(right):
        raise _conflict()


def _failed(outcome):
    return isinstance(outcome, dict) and outcome.get("status") == "failed"


def _blend_record(plan, candidate_id):
    return next(blend for blend in plan["blends"] if blend["blend_id"] == candidate_id)


def _timed_shape(result, keys, *, legacy=False, untimed=False):
    if not isinstance(result, dict):
        return False
    observed = set(result)
    if "failure_reason" in observed:
        if result.get("event") != "failed" or not valid_reason(result["failure_reason"]):
            return False
        observed.discard("failure_reason")
    if untimed:
        return observed == keys
    if observed == keys:
        return legacy
    return observed == keys | {"score_seconds", "rss_delta_kib"} and _valid_timing(result)


def _equal_completed_fit(fit, expected, *, legacy=False):
    if not isinstance(fit, dict):
        raise _conflict()
    if not legacy or "fit_seconds" in fit:
        if not _valid_completed_fit(fit, expected):
            raise _conflict()
        return
    _equal(fit, expected)


_SHARED = None


@contextmanager
def shared_freeze(run_id, plan_ref, value):
    """Driver-only scope: run_search shares the one freeze it verified with the refit units of its own run/plan.

    ``value`` must be an object returned by a SearchTrials.freeze() call in this process, bound to
    the producing run, plan and the result's content; a caller cannot supply evidence it did not verify.
    """
    global _SHARED
    key = plan_key(plan_ref)
    if not freeze_is_verified(value, run_id, key):
        raise fail("EXPERIMENT_IDENTITY_CONFLICT", "shared freeze must be a verified trials.freeze() result")
    previous = _SHARED
    _SHARED = (run_id, key, value)
    try:
        yield
    finally:
        _SHARED = previous


def _admit_native_trials(plan, read, visit=None):
    """Presence and limits checks for each distinct native inner trial; ``visit(key, terminal)`` runs once per passing key."""
    seen = set()
    for outer in plan["folds"]:
        for candidate in plan["candidates"]:
            for inner in outer["inner"]:
                args = (outer["outer"]["year"], inner["year"], candidate["candidate_id"])
                key = trial_key(plan, *args)
                if key in seen:
                    continue
                seen.add(key)
                execution, terminal = read("execution:" + key), read("terminal:" + key)
                if not isinstance(execution, dict) or not isinstance(terminal, dict):
                    raise fail("EXPERIMENT_IDENTITY_CONFLICT", "outer evaluation requires completed native inner trials")
                try:
                    attempt = execution["attempt"]
                    limits = attempt["limits"]
                    expected = {"limits": limits, "candidate_id": candidate["candidate_id"], "trial_id": key}
                    execution_start = read("execution-start:" + key)
                    if (not isinstance(attempt, dict) or set(attempt) != {"limits", "candidate_id", "trial_id"}
                            or canonical_json(attempt) != canonical_json(expected)
                            or not isinstance(execution_start, dict)
                            or canonical_json(execution_start) != canonical_json(expected)):
                        raise ValueError
                    validate_execution_limits(limits)
                except (KeyError, TypeError, ValueError, OpsError):
                    raise _conflict() from None
                if plan.get("schema_version") in (PLAN_V2, PLAN_V3, "regression_search_plan.v1") and limits != plan["request"]["limits"]["child"]:
                    raise fail("INVALID_EXPERIMENT_SPEC", "native trial limits differ from sealed request")
                if visit is not None:
                    visit(key, terminal)


def _native_selection(trials, plan, read, frozen=None):
    """Presence checks plus freeze verification make completed replays strict.

    ``frozen`` is passed only by execute_outer_fold from an active shared_freeze scope whose
    run_id and plan_ref match (the driver's refit stage); direct callers cannot supply it
    through execute_outer_fold. When ``frozen`` is None the freeze is recomputed via trials.freeze();
    otherwise the shared value is compared against the stored selection.
    """
    print("[stage] native_selection start", file=sys.stderr)
    started = time.monotonic()
    selection = read("selection")
    if selection is None:
        raise fail("EXPERIMENT_IDENTITY_CONFLICT", "outer evaluation requires an existing frozen selection")
    _admit_native_trials(plan, read)
    if frozen is None:
        _equal(trials.freeze(), selection)
    else:
        _equal(frozen, selection)
    print(f"[stage] native_selection done in {time.monotonic() - started:.1f}s", file=sys.stderr)
    return selection


_STORED_MISMATCH = "stored frozen selection does not match its sealed plan or receipts"


def _frozen_refusal(reason, message):
    print(f"[stage] frozen_selection refused reason={reason}", file=sys.stderr)
    return fail("EXPERIMENT_IDENTITY_CONFLICT", message, details={"reason": reason})


def _stored_selection_head(plan, read):
    """Stored-selection step b: the run's frozen selection must exist and name this plan."""
    print("[stage] frozen_selection start", file=sys.stderr)
    selection = read("selection")
    if selection is None:
        raise _frozen_refusal("frozen_selection_missing", "stored frozen selection is missing")
    if not isinstance(selection, dict) or selection.get("plan_id") != plan["plan_id"]:
        raise _frozen_refusal("frozen_selection_mismatch", _STORED_MISMATCH)
    return selection


def _verify_stored_selection(plan, read, selection, pending, started):
    """Stored-selection steps d-f: outer-start receipts must name this selection's hash and its attempts must match the stored terminal hashes; nothing is recomputed."""
    selection_id = content_hash(selection)
    for fold, _, unit in pending:
        record = read("outer-start:" + refit_key(plan, fold["year"], unit))
        if not isinstance(record, dict) or record.get("selection_id") != selection_id:
            raise _frozen_refusal("frozen_selection_mismatch", _STORED_MISMATCH)
    keys = [trial_key(plan, outer["outer"]["year"], inner["year"], candidate["candidate_id"])
            for outer in plan["folds"] for candidate in plan["candidates"] for inner in outer["inner"]]
    total, ids, progress = len(set(keys)), {}, [0, time.monotonic()]

    def visit(key, terminal):
        ids[key] = content_hash(terminal)
        progress[0] += 1
        now = time.monotonic()
        if now - progress[1] >= 60:
            progress[1] = now
            rate = progress[0] / (now - started)
            eta = (total - progress[0]) / rate
            print(f"[frozen-selection] {progress[0]}/{total} trials, {rate:.1f} trials/s, ETA {eta:.0f}s", file=sys.stderr)

    _admit_native_trials(plan, read, visit)
    expected = [{"trial_id": key, "terminal_id": ids[key]} for key in keys]
    if canonical_json(selection.get("attempts")) != canonical_json(expected):
        raise _frozen_refusal("frozen_selection_mismatch", _STORED_MISMATCH)
    print(f"[stage] frozen_selection done in {time.monotonic() - started:.1f}s trials={total} selection_id={selection_id}", file=sys.stderr)
    log_memory("after frozen selection", panel_memo=panel_memo_holder())
    return selection


def _inputs(repository, binding, fold, *, plan=None):
    return admit_fold_inputs(repository, binding, fold, history_failure=_conflict(), strict_json=True, plan=plan)


def _forecasts(rows, fold, horizons, target=None):
    try:
        return normalize_forecasts(rows, fold, horizons, strict_json=True, target=target)
    except (ValueError, TypeError, KeyError, OverflowError):
        raise _conflict() from None


def _validate_targets(inputs, validation, fold):
    try:
        if set(validation) != {"evaluation_inputs", "targets"}:
            raise ValueError
        validate_targets(inputs["preflight"], fold, validation["evaluation_inputs"], validation["targets"], strict_json=True)
    except (ValueError, TypeError, KeyError, OverflowError):
        raise _conflict() from None


def _result(started, inputs, inputs_id, execution, forecasts, validation, fold, horizons, target=None):
    _validate_targets(inputs, validation, fold)
    column = (target or {}).get("column", "absolute_move_pct")
    targets = {row["event_id"]: row[column] for row in validation["targets"]}
    predictions = [{**row, column: targets[row["event_id"]]}
                   for row in forecasts if row["event_id"] in targets]
    result = {"schema_version": "magnitude_search_outer_result.v1", "outer_id": started["outer_id"],
        "plan_id": started["plan_id"], "outer_year": fold["year"], "candidate": started["candidate"],
        "selection_id": started["selection_id"], "inputs_id": inputs_id,
        "execution_id": content_hash(execution), "validation_id": content_hash(validation),
        "evaluation_inputs": validation["evaluation_inputs"],
        "fit_attempt_count": execution["fit_attempt_count"], "event_count": len(targets),
        "forecast_count": len(predictions), "predictions": predictions, "metrics": magnitude_metrics(predictions, target=target),
        "per_horizon": [{"horizon_sessions": horizon, **magnitude_metrics([
            row for row in predictions if row["horizon_sessions"] == horizon], target=target)} for horizon in horizons],
        "prospective_candidate_id": started["prospective_candidate_id"],
        "evaluation_authority": "selected_outer_fold_only", "final_read_authority": "none",
        "holdout_results": {"random": "excluded; not evaluated", "rolling": "excluded; not evaluated"},
        **({"fit_diagnostics": [{k: v for k, v in item.items() if k != "training_event_ids"}
                                for item in execution["diagnostics"]]} if "diagnostics" in execution else {})}
    if target is not None:
        result.update(schema_version="regression_search_outer_result.v1", target=target)
    return {**result, "result_id": content_hash(result)}


def _replay(read, store, started, fold, plan, execution, binding, *, input_callback=None):
    regression = execution.get("schema_version") == "regression_candidate_execution.v1"
    try:
        _equal(read("start"), started)
        record = read("inputs")
        inputs_id = read("terminal")["inputs_id"]
        try:
            inputs = load_inputs(store, record, inputs_id)
        except OpsError as error:
            if error.problem.retryable:
                raise
            raise _conflict() from None
        fits = fit_evidence(inputs, fold, plan, execution)
        forecasts = _forecasts(read("forecasts"), fold, plan["horizons"], forecast_target(plan, execution.get("fit_recipe", {})))
        receipt = {"status": "succeeded", "fits": fits, "fit_attempt_count": len(fits),
                   "completed_fit_count": len(fits), "forecasts_id": content_hash(forecasts)}
        worker = read("worker-result")
        if worker is None and execution.get("schema_version") in ("size_candidate_execution.v1", "regression_candidate_execution.v1"):
            raise _conflict()
        timed_worker = None
        if worker is not None:
            if not _timed_shape(worker, {"event", "forecasts"} | diagnostic_keys(binding),
                                legacy=True, untimed=regression):
                raise _conflict()
            if worker.get("event") != "succeeded":
                raise _conflict()
            timed_worker = "score_seconds" in worker
            _equal(worker["forecasts"], forecasts)
            if diagnostic_keys(binding):
                receipt.update(diagnostic_evidence(worker, execution, plan["horizons"], inputs, fold))
        _equal(read("execution"), receipt)
        for fit in fits:
            _equal(read("fit-started:" + str(fit["horizon_sessions"])), fit)
            marker = read("fit-completed:" + str(fit["horizon_sessions"]))
            marker_timed = isinstance(marker, dict) and "fit_seconds" in marker
            if timed_worker is None:
                if marker_timed:
                    raise _conflict()
            elif marker_timed != timed_worker:
                raise _conflict()
            _equal_completed_fit(marker, fit, legacy=not bool(timed_worker))
        result = _result(started, inputs, inputs_id, receipt, forecasts, read("validation"), fold, plan["horizons"], plan.get("target"))
        _equal(read("terminal"), result)
    except (KeyError, TypeError, ValueError, OverflowError):
        raise _conflict() from None
    if input_callback is not None:
        input_callback(fold, inputs)
    return result


def _replay_failed(saved, store, started, key, outer_year, chosen, fold, plan, execution):
    try:
        _equal(saved("start"), started)
        terminal = saved("terminal")
        if not isinstance(terminal, dict) or "inputs_id" not in terminal:
            raise _conflict()
        _equal(terminal, failed_terminal(key, outer_year, chosen, terminal["inputs_id"]))
        inputs_id = terminal["inputs_id"]
        try:
            inputs = load_inputs(store, saved("inputs"), inputs_id)
        except OpsError as error:
            if error.problem.retryable:
                raise
            raise _conflict() from None
        expected = fit_evidence(inputs, fold, plan, execution)
        worker = saved("worker-result")
        receipt = saved("execution")
        regression = execution.get("schema_version") == "regression_candidate_execution.v1"
        required = {"status", "fits", "fit_attempt_count", "completed_fit_count", "forecasts_id"}
        if (not isinstance(worker, dict) or worker.get("event") != "failed"
                or not _timed_shape(worker, {"event"}, untimed=regression)
                or not isinstance(receipt, dict) or not set(receipt) >= required):
            raise _conflict()
        fits = receipt["fits"]
        if not isinstance(fits, list):
            raise _conflict()
        k = len(fits)
        if receipt["status"] != "failed" or receipt["forecasts_id"] is not None:
            raise _conflict()
        _equal(fits, expected[:k])
        if receipt["completed_fit_count"] != k:
            raise _conflict()
        if (type(receipt["fit_attempt_count"]) is not int
                or type(receipt["completed_fit_count"]) is not int):
            raise _conflict()
        attempts = receipt["fit_attempt_count"]
        if attempts not in (k, k + 1) or (attempts == k + 1 and k + 1 > len(expected)):
            raise _conflict()
        for fit in fits:
            slot = ":" + str(fit["horizon_sessions"])
            _equal(saved("fit-started" + slot), fit)
            _equal_completed_fit(saved("fit-completed" + slot), fit, legacy=False)
        if attempts == k + 1:
            _equal(saved("fit-started:" + str(expected[k]["horizon_sessions"])), expected[k])
        for index, fit in enumerate(expected):
            slot = ":" + str(fit["horizon_sessions"])
            if index < k:
                continue
            if index == k and attempts == k + 1:
                if saved("fit-completed" + slot) is not None:
                    raise _conflict()
                continue
            if (saved("fit-started" + slot) is not None
                    or saved("fit-completed" + slot) is not None):
                raise _conflict()
        rebuilt = {"status": "failed", "fits": receipt["fits"], "fit_attempt_count": receipt["fit_attempt_count"],
                   "completed_fit_count": len(receipt["fits"]), "forecasts_id": None,
                   **diagnostic_evidence(worker, execution, plan["horizons"], inputs, fold)}
        _equal(receipt, rebuilt)
    except (KeyError, TypeError, ValueError):
        raise _conflict() from None
    return terminal


def _checked_unit(plan, selection, outer_year, candidate_id):
    item = next((entry for entry in selection["selections"] if entry["outer_year"] == outer_year), None)
    try:
        units = [] if item is None else refit_units(plan, item)
    except (ValueError, TypeError, KeyError):
        raise _conflict() from None
    if candidate_id is not None and candidate_id not in units:
        raise fail("INVALID_EXPERIMENT_SPEC", "refit unit is outside the sealed selection")


def _admitted_selection(trials, plan, read, registration, plan_ref):
    shared = _SHARED
    if shared is not None and shared[:2] == (registration.run_id, plan_key(plan_ref)):
        return _native_selection(trials, plan, read, shared[2])
    return _native_selection(trials, plan, read)


def _bound_fold(binding, plan, fold):
    key = "regression_execution" if "target" in plan else "magnitude_execution"
    return {**fold, "evaluation_labels_before": binding[key]["evaluation_labels_before"]}


def _compare(conn, store, repository, registration, plan, fold, limits, replay_only):
    if registration.document.get("schema_version") in ("native_experiment_registration.v1.6", "native_experiment_registration.v1.7", "native_experiment_registration.v1.8"):
        from experiments.size_comparison_run import execute as compare
        _equal(limits, plan["request"]["limits"]["child"])
        compare(conn, store, repository, registration, plan, fold, limits=limits, replay_only=replay_only)


def execute_outer_fold(conn, store, repository, registration, request, plan_ref, outer_year, *, limits,
                       candidate_id=None):
    """Refit one frozen unit (the overall winner, or a winner_rules refit unit by candidate_id) once; replay complete evidence without fitting.

    Inside the driver's shared_freeze scope for this run and plan, the freeze run_search verified is reused; otherwise the freeze is recomputed.
    """
    validate_execution_limits(limits)
    require_current(conn, OWNER, MIGRATIONS)
    plan = read_search_plan(conn, store, registration, request, plan_ref)
    try:
        fold = next(item["outer"] for item in plan["folds"] if item["outer"]["year"] == outer_year)
    except StopIteration:
        raise fail("INVALID_EXPERIMENT_SPEC", "outer fold is outside the sealed search plan") from None
    if candidate_id is None:
        if per_candidate(plan):
            raise fail("INVALID_EXPERIMENT_SPEC", "refit unit is outside the sealed selection")
    elif not per_candidate(plan):
        raise fail("INVALID_EXPERIMENT_SPEC", "refit unit is outside the sealed selection")
    def read(slot):
        return read_record(conn, store, registration.run_id, slot)
    trials = SearchTrials(conn, store, repository, registration, request, plan_ref)
    selection = _admitted_selection(trials, plan, read, registration, plan_ref)
    _checked_unit(plan, selection, outer_year, candidate_id)
    return _execute_admitted(conn, store, repository, registration, plan, fold, selection, limits,
                             candidate_id=candidate_id)


def admit_pooled_refits(conn, store, repository, registration, request, plan_ref, years, *, limits):
    """Parent step before the refit pool: admit the shared freeze, then journal each requested fold's comparison once so workers only replay it."""
    validate_execution_limits(limits)
    require_current(conn, OWNER, MIGRATIONS)
    plan = read_search_plan(conn, store, registration, request, plan_ref)
    trials = SearchTrials(conn, store, repository, registration, request, plan_ref)
    selection = _admitted_selection(trials, plan, lambda slot: read_record(conn, store, registration.run_id, slot),
                                    registration, plan_ref)
    with stage("refit shared work"):
        for item in plan["folds"]:
            if item["outer"]["year"] in years:
                fold = _bound_fold(registration.document, plan, item["outer"])
                _compare(conn, store, repository, registration, plan, fold, limits, False)
                decision("refit shared work", f"comparison year={item['outer']['year']}")
    if diagnostic_keys(registration.document):
        resolved_limits(conn, store, registration, plan, limits)
    return content_hash(selection)


def _admit_pooled_unit(conn, store, registration, request, plan_ref, outer_year, candidate_id, selection_id, *, limits):
    """Shared worker admission for refit and replay units: the stored selection must hash to the parent's verified selection_id."""
    validate_execution_limits(limits)
    require_current(conn, OWNER, MIGRATIONS)
    plan = read_search_plan(conn, store, registration, request, plan_ref)
    fold = next((item["outer"] for item in plan["folds"] if item["outer"]["year"] == outer_year), None)
    if fold is None:
        raise fail("INVALID_EXPERIMENT_SPEC", "outer fold is outside the sealed search plan")
    if (candidate_id is None) == per_candidate(plan):
        raise fail("INVALID_EXPERIMENT_SPEC", "refit unit is outside the sealed selection")
    selection = read_record(conn, store, registration.run_id, "selection")
    if selection is None or content_hash(selection) != selection_id:
        raise fail("EXPERIMENT_IDENTITY_CONFLICT", "refit selection differs from the parent's verified freeze")
    _checked_unit(plan, selection, outer_year, candidate_id)
    return plan, fold, selection


def refit_pooled_unit(conn, store, repository, registration, request, plan_ref, outer_year, candidate_id, selection_id, *, limits):
    """Worker step for the driver's refit pool only; selection_id is the hash admit_pooled_refits returned in the parent. The selection journal is immutable, so the hash binds this worker to what the parent verified."""
    plan, fold, selection = _admit_pooled_unit(conn, store, registration, request, plan_ref, outer_year, candidate_id,
                                               selection_id, limits=limits)
    return _execute_admitted(conn, store, repository, registration, plan, fold, selection, limits,
                             candidate_id=candidate_id)


def replay_pooled_unit(conn, store, repository, registration, request, plan_ref, outer_year, candidate_id, selection_id, *,
                       limits, want_inputs):
    """Read-only worker step for the collect pool: replays one sealed unit and returns (outcome, captured); captured is the (fold, inputs) the callback would receive, or None."""
    plan, fold, selection = _admit_pooled_unit(conn, store, registration, request, plan_ref, outer_year, candidate_id,
                                               selection_id, limits=limits)
    captured = []
    outcome = _execute_admitted(conn, store, repository, registration, plan, fold, selection, limits, replay_only=True,
                                candidate_id=candidate_id,
                                input_callback=(lambda *pair: captured.append(pair)) if want_inputs else None)
    return outcome, (captured[0] if captured else None)


def _execute_admitted(conn, store, repository, registration, plan, fold, selection, limits, *,
                      replay_only=False, input_callback=None, candidate_id=None):
    """Bind each fold independently after this call's complete native admission."""
    binding, outer_year = registration.document, fold["year"]
    fold = _bound_fold(binding, plan, fold)
    item = next(entry for entry in selection["selections"] if entry["outer_year"] == outer_year)
    overall = item["selected_candidate_id"]
    required = required_units(plan, item) if per_candidate(plan) else [overall]
    chosen = candidate_id or overall
    candidate = next((item for item in plan["candidates"] if item["candidate_id"] == chosen), None)
    if candidate is None:
        raise fail("EXPERIMENT_VARIANT_FAILED", "selected winner is not a plan candidate; blend winner outer evaluation is not supported yet")
    try:
        sources = source_closure(Path(__file__).resolve().parents[1], [
            "experiments/magnitude_search_outer.py", "experiments/magnitude_search_worker.py"])
    except (OpsError, ArtifactError, OSError, SyntaxError, ValueError):
        raise _conflict() from None
    key = refit_key(plan, outer_year, candidate_id)
    started = {"outer_id": key, "plan_id": plan["plan_id"], "outer_year": outer_year,
        "selection_id": content_hash(selection), "candidate": candidate, "limits": dict(limits),
        "outer_sources": sources, "prospective_candidate_id": selection["prospective_candidate_id"]}
    def saved(slot):
        return read_record(conn, store, registration.run_id, "outer-" + slot + ":" + key)
    def append(slot, body):
        return append_record(conn, store, registration.run_id, "outer-" + slot + ":" + key, body, replay=False)
    if "target" in plan and saved("start") is not None and saved("terminal") is None:
        raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search journal slot is already committed")
    _compare(conn, store, repository, registration, plan, fold, limits, replay_only)
    execution = execution_for_candidate(binding, candidate)
    regression = execution.get("schema_version") == "regression_candidate_execution.v1"
    if replay_only or saved("terminal") is not None:
        # A failed non-overall slot replays only its exact durable terminal; every other slot
        # (including a committed overall winner, which never commits a failed terminal) uses
        # the ordinary evidence replay.
        if per_candidate(plan):
            terminal = saved("terminal")
            if isinstance(terminal, dict) and terminal.get("status") == "failed":
                if chosen in required:
                    raise _conflict()
                return _replay_failed(saved, store, started, key, outer_year, chosen, fold, plan, execution)
        return _replay(saved, store, started, fold, plan, execution, binding, input_callback=input_callback)
    forbid_fitting("execute_outer_fold")
    forbid_legacy_fitting("execute_outer_fold")
    resolved = resolved_limits(conn, store, registration, plan, limits) if diagnostic_keys(binding) else execution_limits(limits)
    use_plan = "target" in plan or _requires_event_dates(plan)
    inputs = _inputs(repository, binding, fold, plan=plan) if use_plan and saved("start") is None else None
    append("start", started)
    if inputs is None:
        inputs = _inputs(repository, binding, fold, plan=plan) if use_plan else _inputs(repository, binding, fold)
    manifest, inputs_id = publish_inputs(store, inputs)
    append("inputs", manifest)
    expected = fit_evidence(inputs, fold, plan, execution)
    fits, pending = [], []
    def progress(state, fit):
        index = len(fits)
        if (state not in ("started", "completed") or index >= len(expected)
                or (state == "started") == bool(pending)):
            raise _conflict()
        if state == "started" or regression:
            _equal(fit, expected[index])
        else:
            _equal_completed_fit(fit, expected[index])
        append("fit-" + state + ":" + str(fit["horizon_sessions"]), fit)
        if state == "started":
            pending.append(fit)
        else:
            fits.append(pending.pop())
    source = {"manifest": manifest, "inputs_id": inputs_id, "store_root": str(store.root)}
    if diagnostic_keys(binding):
        resolved = resolved_limits(conn, store, registration, plan, limits)
    result = run_fitted_trial(source, fold, plan, execution, resolved, progress)
    succeeded = result.get("event") == "succeeded"
    # On winner_rules plans the overall winner may have failed before any horizon start, refusing with EXPERIMENT_VARIANT_FAILED; legacy plans are unchanged.
    failed_pending_ok = len(pending) in (0, 1) if per_candidate(plan) else len(pending) == 1
    if ((succeeded and (pending or len(fits) != len(expected)
                        or not _timed_shape(result, {"event", "forecasts"} | diagnostic_keys(binding), untimed=regression)))
            or (not succeeded and (not _timed_shape(result, {"event"}, untimed=regression)
                                   or result.get("event") != "failed" or not failed_pending_ok))):
        raise _conflict()
    forecasts = _forecasts(result["forecasts"], fold, plan["horizons"], forecast_target(plan, execution.get("fit_recipe", {}))) if succeeded else None
    if succeeded:
        _equal(result["forecasts"], forecasts)
    receipt = {"status": result["event"], "fits": fits, "fit_attempt_count": len(fits) + len(pending),
               "completed_fit_count": len(fits), "forecasts_id": content_hash(forecasts) if succeeded else None,
               **diagnostic_evidence(result, execution, plan["horizons"], inputs, fold)}
    append("worker-result", result)
    append("execution", receipt)
    if not succeeded:
        if chosen in required:
            raise fail("EXPERIMENT_VARIANT_FAILED", "selected outer candidate failed; replacement and retry are forbidden")
        # A failed non-overall refit is terminal: targets never open and resume never retries it.
        terminal = failed_terminal(key, outer_year, chosen, inputs_id)
        append("terminal", terminal)
        return terminal
    append("forecasts", forecasts)
    # All predictions and successful fit accounting are durable before any outer target opens.
    labels = evaluation_targets(repository, binding, fold) if "target" in plan else load_magnitude_targets(repository, from_document(SnapshotRef, binding["snapshot"]),
        as_of_month=binding["holdouts"]["holdout_as_of_month"], labels_before=fold["evaluation_labels_before"],
        event_ids=fold["evaluation_event_ids"], omit_not_computed=True)
    validation = {"evaluation_inputs": dict(labels.attrs),
                  "targets": labels[["event_id", plan.get("target", {}).get("column", "absolute_move_pct")]].to_dict("records")}
    _validate_targets(inputs, validation, fold)
    append("validation", validation)
    append("terminal", _result(started, inputs, inputs_id, receipt, forecasts, validation, fold, plan["horizons"], plan.get("target")))
    return _replay(saved, store, started, fold, plan, execution, binding, input_callback=input_callback)


def collect_outer_results(conn, store, repository, registration, request, plan_ref, *, input_callback=None,
                          stored_selection=False):
    """Read every completed outer fold; pool event errors, never rank by outer loss.

    ``input_callback`` optionally receives each sealed outer fold and its verified
    in-memory inputs; callers must not retain those rows. ``stored_selection`` verifies and reuses the
    run's frozen selection instead of recomputing trials.freeze(); a refusal never falls back to recompute.
    """
    require_current(conn, OWNER, MIGRATIONS)
    plan = read_search_plan(conn, store, registration, request, plan_ref)
    workers = validate_workers(request)
    admitted = None
    if workers > 1:
        from experiments import v2_magnitude_search_run as driver
        admitted = driver.admit_collect_workers(conn, request, plan_ref, workers)
    log_memory("collect start", panel_memo=panel_memo_holder())
    def read(slot):
        return read_record(conn, store, registration.run_id, slot)
    frozen_started = time.monotonic()
    if stored_selection:
        SearchTrials(conn, store, repository, registration, request, plan_ref)._admit()
    frozen = _stored_selection_head(plan, read) if stored_selection else None
    refit_plan = per_candidate(plan)
    overall_by_year, required_by_year = {}, {}
    pending = []
    if refit_plan:
        stored = read_record(conn, store, registration.run_id, "selection")
        if not isinstance(stored, dict):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "outer report requires every completed outer fold")
        try:
            by_year = {item["outer_year"]: item for item in stored["selections"]}
        except (KeyError, TypeError):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "outer report requires every completed outer fold") from None
        for item in plan["folds"]:
            year = item["outer"]["year"]
            try:
                selection_item = by_year[year]
                overall = selection_item["selected_candidate_id"]
            except (KeyError, TypeError):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "outer report requires every completed outer fold") from None
            overall_by_year[year] = overall
            try:
                units = refit_units(plan, selection_item)
                required_by_year[year] = required_units(plan, selection_item)
            except (ValueError, TypeError, KeyError):
                raise _conflict() from None
            for unit in units:
                key = refit_key(plan, year, unit)
                started = read_record(conn, store, registration.run_id, "outer-start:" + key)
                terminal = read_record(conn, store, registration.run_id, "outer-terminal:" + key)
                if not isinstance(started, dict) or not isinstance(terminal, dict):
                    raise fail("EXPERIMENT_IDENTITY_CONFLICT", "outer report requires every completed outer fold")
                try:
                    validate_execution_limits(started["limits"])
                except (KeyError, OpsError):
                    raise _conflict() from None
                pending.append((item["outer"], started["limits"], unit))
    else:
        for item in plan["folds"]:
            year = item["outer"]["year"]
            key = refit_key(plan, year)
            started = read_record(conn, store, registration.run_id, "outer-start:" + key)
            terminal = read_record(conn, store, registration.run_id, "outer-terminal:" + key)
            if not isinstance(started, dict) or not isinstance(terminal, dict):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "outer report requires every completed outer fold")
            try:
                validate_execution_limits(started["limits"])
            except (KeyError, OpsError):
                raise _conflict() from None
            pending.append((item["outer"], started["limits"], None))
    if stored_selection:
        selection = _verify_stored_selection(plan, read, frozen, pending, frozen_started)
    else:
        trials = SearchTrials(conn, store, repository, registration, request, plan_ref)
        selection = _native_selection(trials, plan, read)
    wanted = [input_callback is not None and (unit is None or unit == required_by_year[fold["year"]][0])
              for fold, _, unit in pending]
    if workers > 1:
        replayed = driver.replay_pool(store, registration, request, plan_ref, pending, wanted, content_hash(selection),
                                      admitted, input_callback, workers)
    else:
        replayed = [_execute_admitted(conn, store, repository, registration, plan, fold, selection, limits,
                                      replay_only=True, candidate_id=unit, input_callback=input_callback if want else None)
                    for (fold, limits, unit), want in zip(pending, wanted)]
    log_memory("after outer replays", panel_memo=panel_memo_holder())
    refits = []
    if refit_plan:
        outcomes, folds, blend_results = {}, [], {}
        for (fold, _, unit), outcome in zip(pending, replayed):
            year = fold["year"]
            outcomes[(year, unit)] = outcome
            failed = _failed(outcome)
            refits.append({"outer_year": year, "candidate_id": unit,
                           "status": "failed" if failed else "completed", "result": outcome})
        for item in plan["folds"]:
            year = item["outer"]["year"]
            overall = overall_by_year[year]
            # Required units completed (a required failure already raised), so blend results are complete.
            winners = list(dict.fromkeys([overall, *sorted(by_year[year].get("distinct_winner_ids", []))]))
            for candidate_id in winners:
                components = blend_components(plan, candidate_id)
                if components is None:
                    continue
                results = [outcomes[(year, component)] for component in components]
                failed = any(_failed(result) for result in results)
                blend_results[(year, candidate_id)] = None if failed else blend_outer_result(
                    plan, _blend_record(plan, candidate_id), year, results,
                    [read_record(conn, store, registration.run_id, "outer-forecasts:" + refit_key(plan, year, component))
                     for component in components])
                refits.append({"outer_year": year, "candidate_id": candidate_id, "kind": "blend",
                               "component_candidate_ids": components,
                               "status": "failed" if failed else "completed",
                               "result": blend_results[(year, candidate_id)]})
            folds.append(blend_results[(year, overall)] if blend_components(plan, overall) is not None
                         else outcomes[(year, overall)])
    else:
        folds = replayed
    predictions = [{**row, "outer_year": fold["outer_year"]} for fold in folds for row in fold["predictions"]]
    result = {"schema_version": "magnitude_search_outer_report.v1", "plan_id": plan["plan_id"],
        "folds": folds, "predictions": predictions, "metrics": magnitude_metrics(predictions, target=plan.get("target")),
        "event_count": sum(fold["event_count"] for fold in folds), "forecast_count": len(predictions),
        "per_horizon": [{"horizon_sessions": horizon, **magnitude_metrics([
            row for row in predictions if row["horizon_sessions"] == horizon], target=plan.get("target"))} for horizon in plan["horizons"]],
        "prospective_candidate_id": folds[-1]["prospective_candidate_id"],
        "winner_policy": "latest_outer_inner_selection_before_its_evaluation",
        "final_read_authority": "none", "holdout_results": folds[0]["holdout_results"]}
    if refit_plan:
        result["refits"] = refits
    if "target" in plan:
        result.update(schema_version="regression_search_outer_report.v1", target=plan["target"])
    return {**result, "result_id": content_hash(result)}
