"""Immutable search recording, bounded native inner fits and forecast-based selection."""
import copy
import json
import math
import resource
import sqlite3
import sys
import time
from numbers import Integral, Real
from pathlib import Path

from engine.models.no_fit import forbid_fitting as forbid_legacy_fitting
from engine.v2.contracts import DATA_FAILURE_CODES, FAILURE_CODES, Problem, SnapshotRef
from engine.v2.foundation import (
    ArtifactError,
    canonical_json,
    content_hash,
    from_document,
    to_document,
)
from engine.v2.models.no_fit import forbid_fitting
from engine.v2.ops.errors import OpsError, fail
from engine.v2.ops.fingerprints import source_closure
from engine.v2.ops.migrations import migrate, require_current
from engine.v2.research.magnitude_inputs import load_magnitude_targets
from experiments.iv_selection import signed_event_score, training_mean_rows
from experiments.magnitude_failure_reason import valid_reason
from experiments.magnitude_report import magnitude_metrics
from experiments.magnitude_search_blends import best_non_blend_id, score_blends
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
from experiments.magnitude_search_plan import (
    PLAN_V2,
    PLAN_V3,
    canonical_inner,
    cohort_key,
    read_search_plan,
    trial_key,
)
from experiments.magnitude_search_records import MIGRATIONS, OWNER, append_record, read_record
from experiments.magnitude_search_selection import (
    CURRENT_TIE_RULE,
    ZeroComparatorError,
    blended_event_score,
    history_mean_rows,
    selection_contract_tie_rule,
    selection_tie_band,
)
from experiments.magnitude_search_shards import manifest_id
from experiments.magnitude_search_winners import rule_winners
from experiments.size_fit_diagnostics import evidence as diagnostic_evidence
from experiments.size_fit_diagnostics import keys as diagnostic_keys
from experiments.size_job_budget import resolved_limits
from experiments.size_search_binding import execution_for_candidate


def _problem(problem):
    """Persist only registered policy and recorder-owned text, never caller diagnostics."""
    registry = {**DATA_FAILURE_CODES, **FAILURE_CODES}
    if not isinstance(problem, Problem) or not isinstance(problem.code, str) or problem.code not in registry:
        raise fail("INVALID_EXPERIMENT_SPEC", "trial failure requires a registered Problem")
    category, retryable = registry[problem.code]
    return to_document(Problem(code=problem.code, category=category, retryable=retryable,
                               message="search trial did not complete"))


def _candidate_failure(problem):
    return problem["code"] == "EXPERIMENT_VARIANT_FAILED"


def _blended_failure(error):
    """Map expected blended-selection failures to fixed, recorder-owned diagnostics."""
    if isinstance(error, ZeroComparatorError):
        return ("blended inner selection metrics are undefined: nonzero candidate error "
                "has a zero-error history_mean comparator")
    return "blended inner selection metrics are undefined: malformed or misaligned metric rows"


def _finite_nonnegative(value):
    return not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value) and value >= 0


def _nonnegative_int(value):
    return not isinstance(value, bool) and isinstance(value, Integral) and value >= 0


def _timing(record):
    return (isinstance(record, dict) and _finite_nonnegative(record.get("score_seconds"))
            and _nonnegative_int(record.get("rss_delta_kib")))


def _completed_fit(marker, static):
    """An enriched completed marker equals its static evidence plus one valid fit_seconds."""
    return (isinstance(marker, dict) and set(marker) == set(static) | {"fit_seconds"}
            and _finite_nonnegative(marker.get("fit_seconds"))
            and canonical_json({key: value for key, value in marker.items() if key != "fit_seconds"})
            == canonical_json(static))


_NOT_ADMITTED = object()
_FREEZE_CACHE_BYTES = 32 << 20
_FREEZES = []  # most recent (result, run_id, plan_key, digest) from trials.freeze() in this process (bounded to 4)


def freeze_is_verified(value, run_id, plan_key):
    """True only for this process's own freeze(): same object, same run and plan, and unchanged content."""
    if run_id is None:
        return False
    return any(item[0] is value and item[1] == run_id and item[2] == plan_key
               and content_hash(value) == item[3] for item in _FREEZES)


def plan_key(plan_ref):
    """Canonical key of a plan reference; the single derivation used by freeze provenance."""
    return canonical_json(to_document(plan_ref))


def _lean(registration):
    """Worker-lean view when the registration offers one; plain registrations (and test doubles) use their document."""
    lean = getattr(registration, "lean", None)
    return registration.document if lean is None else lean


class SearchTrials:
    """Native inner fits or submitted forecasts; no outer evaluation or final authority."""

    def __init__(self, conn, store, repository, registration, request, plan_ref):
        self.conn, self.store, self.repository = conn, store, repository
        self.registration, self.plan_ref = registration, plan_ref
        self._memo = {}
        self._published = {}  # cohort -> (manifest, inputs_id) of this instance's successful publication.
        self.adopt_published = False
        self.trusted_plan = None
        try:
            self.request = json.loads(json.dumps(request, allow_nan=False))
            if self.request != request:
                raise ValueError
        except (TypeError, ValueError, RecursionError):
            raise fail("INVALID_EXPERIMENT_SPEC", "search request must be canonical JSON") from None

    def _read(self, slot):
        return read_record(self.conn, self.store, self.registration.run_id, slot)

    def _append(self, slot, body, **kwargs):
        return append_record(self.conn, self.store, self.registration.run_id, slot, body, **kwargs)

    def _refused(self, key, error):
        problem = _problem(error.problem)
        try:
            body = {"status": "refused", "problem": problem}
            completed = self._read("execution:" + key)
            if _timing(completed):
                body.update({"score_seconds": completed["score_seconds"],
                             "rss_delta_kib": completed["rss_delta_kib"]})
            self._append("terminal:" + key, body)
        except (OpsError, OSError, sqlite3.Error) as publication_error:
            raise error from publication_error

    def _binding(self):
        # A worker trusts the plan its parent fully verified and sealed; `_admit` still compares the seal.
        plan = (self.trusted_plan if self.trusted_plan is not None
                else read_search_plan(self.conn, self.store, self.registration, self.request, self.plan_ref))
        try:
            sources = source_closure(Path(__file__).resolve().parents[1], ["experiments/magnitude_search_trials.py",
                "experiments/magnitude_search_worker.py"])
        except (OpsError, ArtifactError, OSError, SyntaxError, ValueError):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search recorder sources cannot be verified") from None
        return plan, {"plan_ref": to_document(self.plan_ref), "plan_id": plan["plan_id"],
                      "recorder_sources": sources, "estimator_execution": "unverified_submitted_forecasts"}

    def seal(self, *, clock):
        """Explicitly initialize journal ownership and reserve one plan before label reads."""
        _, binding = self._binding()
        migrate(self.conn, OWNER, MIGRATIONS, clock=clock)
        return self._append("seal", binding)

    def _admit(self):
        require_current(self.conn, OWNER, MIGRATIONS)
        plan, binding = self._binding()
        if self._read("seal") != binding:
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search recording requires its exact sealed plan")
        return plan

    @staticmethod
    def _trial(plan, outer_year, inner_year, candidate_id):
        try:
            outer = next(fold for fold in plan["folds"] if fold["outer"]["year"] == outer_year)
            requested = next(fold for fold in outer["inner"] if fold["year"] == inner_year)
            candidate = next(item for item in plan["candidates"] if item["candidate_id"] == candidate_id)
        except StopIteration:
            raise fail("INVALID_EXPERIMENT_SPEC", "trial is outside the sealed search plan") from None
        if plan.get("schema_version") == PLAN_V3:
            owner_year, inner = canonical_inner(plan, outer_year, inner_year)
            return trial_key(plan, owner_year, inner_year, candidate_id), inner, candidate
        return trial_key(plan, outer_year, inner_year, candidate_id), requested, candidate

    def _inputs(self, inner, plan=None):
        schema = _lean(self.registration).get("schema_version")
        if plan is None and schema == "native_experiment_registration.v1.8":
            plan = self._admit()
        kwargs = ({"plan": plan} if schema == "native_experiment_registration.v1.8"
                  or _requires_event_dates(plan) else {})
        return admit_fold_inputs(self.repository, self.registration.document, inner,
            history_failure=fail("EXPERIMENT_IDENTITY_CONFLICT", "search native history binding changed"), **kwargs)

    def _cohort_inputs(self, cohort, inner, plan=None):
        """Keep only the latest cohort resident; a revisit of a published cohort reloads its manifest; failures are never memoised."""
        if cohort not in self._memo:
            self._memo.clear()  # at most one cohort resident: release the previous one before loading
            record = self._read("cohort:" + cohort) if self.adopt_published and cohort not in self._published else None
            if record is not None:
                self._published[cohort] = (record, manifest_id(record))
            if cohort in self._published:
                manifest, inputs_id = self._published[cohort]
                self._memo[cohort] = load_inputs(self.store, manifest, inputs_id)
            elif plan is not None and (_lean(self.registration).get("schema_version") == "native_experiment_registration.v1.8"
                    or _requires_event_dates(plan)):
                self._memo[cohort] = self._inputs(inner, plan=plan)
            else:
                self._memo[cohort] = self._inputs(inner)
        return self._memo[cohort]

    def prepublish(self, trials):
        """Admit and publish each distinct fresh cohort once, so workers adopt instead of re-admitting."""
        plan = self._admit()
        seen = set()
        for outer_year, inner_year, candidate_id in trials:
            _, inner, _ = self._trial(plan, outer_year, inner_year, candidate_id)
            owner_year, _ = canonical_inner(plan, outer_year, inner_year)
            cohort = cohort_key(plan, owner_year, inner_year)
            if cohort in seen:
                continue
            seen.add(cohort)
            inputs = self._cohort_inputs(cohort, inner, plan=plan)
            self._published[cohort] = publish_inputs(self.store, inputs)
            self._append("cohort:" + cohort, self._published[cohort][0])
            del inputs  # the next cohort is admitted while this one would otherwise still be resident
        self._memo.clear()

    def _cohort(self, admitted):
        """Load a stored cohort (v2 manifest or v1 whole record) bound to its admitted id."""
        record = self._read("cohort:" + admitted["cohort"])
        if record is None:
            raise ValueError
        try:
            return load_inputs(self.store, record, admitted["inputs_id"])
        except OpsError as error:
            if error.problem.retryable:
                raise
            # Identity conflicts take each caller's own evidence-chain message.
            raise ValueError from None

    def start(self, outer_year, inner_year, candidate_id):
        """Admit fresh IV inputs before claiming; claimed attempts cannot be restarted."""
        return self._start(outer_year, inner_year, candidate_id)

    def _start(self, outer_year, inner_year, candidate_id, execution=None, admitted=_NOT_ADMITTED, *, detach=True):
        plan = self._admit() if admitted is _NOT_ADMITTED else admitted
        key, inner, candidate = self._trial(plan, outer_year, inner_year, candidate_id)
        owner_year, _ = canonical_inner(plan, outer_year, inner_year)
        started = {"trial_id": key, "outer_year": owner_year, "inner_year": inner_year, "candidate": candidate}
        if execution is not None:
            started["execution"] = execution
        cohort = cohort_key(plan, owner_year, inner_year)
        existing_start = self._read("start:" + key)
        inputs = self._cohort_inputs(cohort, inner, plan=plan) if "target" in plan and existing_start is None else None
        if plan.get("schema_version") == PLAN_V3 and existing_start is not None:
            if execution is not None:
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search trial is unfinished")
            if canonical_json(existing_start) != canonical_json(started):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search trial is unfinished")
            admitted = self._read("inputs:" + key)
            if (not isinstance(admitted, dict) or set(admitted) != {"cohort", "inputs_id"}
                    or admitted["cohort"] != cohort or self._read("cohort:" + cohort) is None):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search trial is unfinished")
        else:
            self._append("start:" + key, started, replay=False)
        if execution is not None:
            self._append("execution-start:" + key, execution, replay=False)
        if inputs is None:
            inputs = self._cohort_inputs(cohort, inner, plan=plan)
        # Shards first (outside the catalog transaction); the manifest append is the commit point.
        if cohort not in self._published:
            self._published[cohort] = publish_inputs(self.store, inputs)
        manifest, inputs_id = self._published[cohort]
        self._append("cohort:" + cohort, manifest)
        self._append("inputs:" + key, {"cohort": cohort, "inputs_id": inputs_id})
        # Serial/public callers may mutate their copy; the process worker borrows its memo read-only.
        return {**started, "inputs": copy.deepcopy(inputs) if detach else inputs}

    def execute(self, outer_year, inner_year, candidate_id, *, limits):
        """Run one bounded native inner trial once, or verify its completed replay."""
        return self._execute(outer_year, inner_year, candidate_id, limits=limits, detach=True)

    def _execute_borrowed(self, outer_year, inner_year, candidate_id, *, limits):
        """Internal process-pool path: borrow this worker's one-cohort memo without copying."""
        return self._execute(outer_year, inner_year, candidate_id, limits=limits, detach=False)

    def _execute(self, outer_year, inner_year, candidate_id, *, limits, detach):
        plan = self._admit()
        key, inner, candidate = self._trial(plan, outer_year, inner_year, candidate_id)
        bounded_plan = plan.get("schema_version") in (PLAN_V2, PLAN_V3, "regression_search_plan.v1")
        if bounded_plan and limits != plan["request"]["limits"]["child"]:
            raise fail("INVALID_EXPERIMENT_SPEC", "v2 trial limits differ from sealed request")
        validate_execution_limits(limits)
        attempt = {"limits": dict(limits), "candidate_id": candidate_id, "trial_id": key}
        completed = self._read("execution:" + key)
        if completed is not None:
            return self._executed(plan, outer_year, inner_year, candidate_id, attempt)
        forbid_fitting("SearchTrials.execute")
        forbid_legacy_fitting("SearchTrials.execute")
        resolved = resolved_limits(self.conn, self.store, self.registration, plan, limits) if bounded_plan else execution_limits(limits)
        started = self._start(outer_year, inner_year, candidate_id, attempt, plan, detach=detach)
        inputs = started["inputs"]
        execution = execution_for_candidate(_lean(self.registration), candidate)
        regression = execution.get("schema_version") == "regression_candidate_execution.v1"
        fits, pending = [], []
        expected = self._fit_evidence(inputs, inner, plan, execution)

        def progress(state, fit):
            index = len(fits)
            if index >= len(expected) or (state == "started") == bool(pending):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search fit progress differs from admitted inputs")
            if state == "started" or regression:
                if canonical_json(fit) != canonical_json(expected[index]):
                    raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search fit progress differs from admitted inputs")
            elif not _completed_fit(fit, expected[index]):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search fit progress differs from admitted inputs")
            if state == "started":
                pending.append(fit)
            self._append("fit-" + state + ":" + key + ":" + str(fit["horizon_sessions"]), fit, replay=False)
            if state == "completed":
                pending.pop()
                fits.append(expected[index])

        # The child streams the admitted manifest's shards itself; no inputs cross the pipe.
        admitted = self._read("inputs:" + key)
        source = {"manifest": self._read("cohort:" + admitted["cohort"]), "inputs_id": admitted["inputs_id"],
                  "store_root": str(self.store.root)}
        if bounded_plan:
            resolved = resolved_limits(self.conn, self.store, self.registration, plan, limits)
        result = run_fitted_trial(source, inner, plan, execution, resolved, progress)
        succeeded = isinstance(result, dict) and result.get("event") == "succeeded"
        timing = set() if regression else {"score_seconds", "rss_delta_kib"}
        if (not isinstance(result, dict) or result.get("event") not in ("succeeded", "failed")
                or (not regression and not _timing(result))
                or (succeeded and (pending or len(fits) != len(plan["horizons"]) or set(result) != {"event", "forecasts"} | timing | diagnostic_keys(_lean(self.registration))))
                or (not succeeded and (len(pending) != 1 or set(result) - {"failure_reason"} != {"event"} | timing
                                       or ("failure_reason" in result and not valid_reason(result["failure_reason"]))))):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search fit completion differs from admitted attempts")
        # run_fitted_trial has returned only after checking exit and reaping the child.
        # Bind the admitted id (a manifest hash for sharded cohorts), the id reconcile compares.
        forecasts = (self._forecasts(result["forecasts"], inner, plan["horizons"],
            forecast_target(plan, candidate["recipe"])) if succeeded else None)
        if succeeded and canonical_json(forecasts) != canonical_json(result["forecasts"]):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search worker forecasts are not canonical")
        forecasts_id = content_hash(forecasts) if succeeded else None
        self._append("execution-result:" + key, {"attempt": attempt,
                     "inputs_id": self._read("inputs:" + key)["inputs_id"], "result": result}, replay=False)
        evidence = {"attempt": attempt, "fit_attempt_count": len(fits) + len(pending),
                    "completed_fit_count": len(fits), "fits": fits, "status": result["event"],
                    "forecasts_id": forecasts_id,
                    **{name: result[name] for name in timing},
                    **({"failure_reason": result["failure_reason"]} if "failure_reason" in result else {}),
                    **diagnostic_evidence(result, execution, plan["horizons"], inputs, inner)}
        self._append("execution:" + key, evidence, replay=False)
        self._record(outer_year, inner_year, candidate_id, native=True, **({"forecasts": result["forecasts"]} if succeeded
            else {"failure": fail("EXPERIMENT_VARIANT_FAILED", "fitted magnitude estimator failed").problem}))
        return self._executed(plan, outer_year, inner_year, candidate_id, attempt)

    def reconcile(self, outer_year, inner_year, candidate_id, *, limits):
        """Finish publication from a durable child result; never retry any fitting."""
        plan = self._admit()
        key, _, _ = self._trial(plan, outer_year, inner_year, candidate_id)
        validate_execution_limits(limits)
        attempt = {"limits": dict(limits), "candidate_id": candidate_id, "trial_id": key}
        result, evidence = self._result_evidence(plan, outer_year, inner_year, candidate_id, attempt)
        completed = self._read("execution:" + key)
        if completed is not None and canonical_json(completed) != canonical_json(evidence):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search execution accounting differs")
        if self._read("terminal:" + key) is not None:
            _, terminal = self._terminal_record(plan, outer_year, inner_year, candidate_id)
            return self._execution_receipt(plan, outer_year, inner_year, candidate_id, terminal, attempt,
                                           verified_evidence=evidence)
        self._append("execution:" + key, evidence)
        self._record(outer_year, inner_year, candidate_id, native=True, reconcile=True,
            **({"forecasts": result["forecasts"]} if result["event"] == "succeeded" else
               {"failure": fail("EXPERIMENT_VARIANT_FAILED", "fitted magnitude estimator failed").problem}))
        _, terminal = self._terminal_record(plan, outer_year, inner_year, candidate_id)
        return self._execution_receipt(plan, outer_year, inner_year, candidate_id, terminal, attempt,
                                       verified_evidence=evidence)

    def _result_evidence(self, plan, outer_year, inner_year, candidate_id, attempt):
        """Independently verify durable result, admission, and exact progress prefix."""
        key, inner, candidate = self._trial(plan, outer_year, inner_year, candidate_id)
        owner_year, _ = canonical_inner(plan, outer_year, inner_year)
        cohort = cohort_key(plan, owner_year, inner_year)
        try:
            started = {"trial_id": key, "outer_year": owner_year, "inner_year": inner_year,
                       "candidate": candidate, "execution": attempt}
            if (canonical_json(self._read("start:" + key)) != canonical_json(started)
                    or canonical_json(self._read("execution-start:" + key)) != canonical_json(attempt)):
                raise ValueError
            admitted = self._read("inputs:" + key)
            if not isinstance(admitted, dict) or set(admitted) != {"cohort", "inputs_id"} or admitted["cohort"] != cohort:
                raise ValueError
            inputs = self._cohort(admitted)
            durable = self._read("execution-result:" + key)
            if (not isinstance(durable, dict) or set(durable) != {"attempt", "inputs_id", "result"}
                    or canonical_json(durable["attempt"]) != canonical_json(attempt)
                    or durable["inputs_id"] != admitted["inputs_id"]):
                raise ValueError
            result = durable["result"]
            if not isinstance(result, dict) or result.get("event") not in ("succeeded", "failed"):
                raise ValueError
            succeeded = result["event"] == "succeeded"
            timing = {"score_seconds", "rss_delta_kib"}
            timed = "score_seconds" in result or "rss_delta_kib" in result
            if "target" in plan and timed:
                raise ValueError
            if not succeeded and "failure_reason" in result and not valid_reason(result["failure_reason"]):
                raise ValueError
            observed = set(result) if succeeded else set(result) - {"failure_reason"}
            if timed:
                if (not _timing(result)
                        or observed != (({"event", "forecasts"} | timing | diagnostic_keys(_lean(self.registration))) if succeeded else {"event"} | timing)):
                    raise ValueError
            elif observed != (({"event", "forecasts"} | diagnostic_keys(_lean(self.registration))) if succeeded else {"event"}):
                raise ValueError
            forecasts = None
            if succeeded:
                try:
                    forecasts = self._forecasts(result["forecasts"], inner, plan["horizons"], forecast_target(plan, candidate["recipe"]))
                except OpsError:
                    raise ValueError from None
                if canonical_json(forecasts) != canonical_json(result["forecasts"]):
                    raise ValueError
            submitted = self._read("forecasts:" + key)
            if submitted is not None and canonical_json(submitted) != canonical_json(forecasts):
                raise ValueError
            if succeeded and submitted is not None:
                validation = self._read("validation:" + cohort)
                if validation is not None:
                    self._validation(inner, admitted, inputs, validation)
            execution = execution_for_candidate(_lean(self.registration), candidate)
            expected = self._fit_evidence(inputs, inner, plan, execution)
            started_fits, completed_fits = [], []
            for fit in expected:
                suffix = ":" + key + ":" + str(fit["horizon_sessions"])
                started_fits.append(self._read("fit-started" + suffix))
                completed_fits.append(self._read("fit-completed" + suffix))
            count = sum(item is not None for item in started_fits)
            completed = count if succeeded else count - 1
            if not 1 <= count <= len(expected) or (succeeded and count != len(expected)):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search execution accounting differs")
            for index, fit in enumerate(expected):
                if index < completed:
                    completed_ok = (_completed_fit(completed_fits[index], fit) if timed
                                    else canonical_json(completed_fits[index]) == canonical_json(fit))
                else:
                    completed_ok = completed_fits[index] is None
                if (canonical_json(started_fits[index]) != canonical_json(fit if index < count else None)
                        or not completed_ok):
                    raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search execution accounting differs")
        except (ValueError, TypeError, KeyError, OverflowError):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search durable execution result differs") from None
        receipt = {"attempt": attempt, "fit_attempt_count": count, "completed_fit_count": completed,
                   "fits": expected[:completed], "status": result["event"],
                   "forecasts_id": content_hash(forecasts) if succeeded else None,
                   **diagnostic_evidence(result, execution, plan["horizons"], inputs, inner)}
        if timed:
            receipt.update({"score_seconds": result["score_seconds"],
                            "rss_delta_kib": result["rss_delta_kib"]})
        if "failure_reason" in result:
            receipt["failure_reason"] = result["failure_reason"]
        return result, receipt

    @staticmethod
    def _fit_evidence(inputs, inner, plan, execution):
        return fit_evidence(inputs, inner, plan, execution)

    def _executed(self, plan, outer_year, inner_year, candidate_id, attempt):
        _, terminal = self._terminal_record(plan, outer_year, inner_year, candidate_id)
        return self._execution_receipt(plan, outer_year, inner_year, candidate_id, terminal, attempt)

    def _execution_receipt(self, plan, outer_year, inner_year, candidate_id, terminal, attempt, *, verified_evidence=None):
        key, _, _ = self._trial(plan, outer_year, inner_year, candidate_id)
        record = self._read("execution:" + key)
        if (not isinstance(record, dict) or not isinstance(attempt, dict)
                or set(attempt) != {"limits", "candidate_id", "trial_id"}
                or attempt["candidate_id"] != candidate_id or attempt["trial_id"] != key
                or canonical_json(record.get("attempt")) != canonical_json(attempt)):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search execution accounting differs")
        try:
            validate_execution_limits(attempt["limits"])
        except OpsError:
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search execution accounting differs") from None
        # Reconcile may supply evidence freshly checked earlier in this same call.
        receipt = verified_evidence
        if receipt is None:
            _, receipt = self._result_evidence(plan, outer_year, inner_year, candidate_id, attempt)
        if (canonical_json(record) != canonical_json(receipt)
                or (receipt["status"] == "succeeded") != (terminal["status"] in ("succeeded", "refused"))):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search execution accounting differs")
        return {**receipt, "terminal": terminal, "evaluation_authority": "none"}

    @staticmethod
    def _forecasts(forecasts, inner, horizons, target=None):
        try:
            return json.loads(canonical_json(normalize_forecasts(forecasts, inner, horizons, target=target)))
        except (ValueError, TypeError, OverflowError):
            raise fail("INVALID_EXPERIMENT_SPEC", "trial forecasts require complete finite event-horizon coverage") from None

    @staticmethod
    def _metrics(rows, plan):
        return magnitude_metrics(rows, target=plan["target"]) if "target" in plan else magnitude_metrics(rows)

    def record(self, outer_year, inner_year, candidate_id, *, forecasts=None, failure=None):
        """Submit forecasts/failure, or replay a completed trial; never recover native work."""
        return self._record(outer_year, inner_year, candidate_id, forecasts=forecasts, failure=failure)

    def _record(self, outer_year, inner_year, candidate_id, *, forecasts=None, failure=None, native=False, reconcile=False):
        """Commit forecasts before labels; a journaled cohort validation is reused; native reconciliation can finish publication."""
        plan = self._admit()
        key, inner, candidate = self._trial(plan, outer_year, inner_year, candidate_id)
        column = plan.get("target", {}).get("column", "absolute_move_pct")
        if self._read("start:" + key) is None:
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "trial must be started before recording")
        if (forecasts is None) == (failure is None):
            raise fail("INVALID_EXPERIMENT_SPEC", "record exactly one forecast submission or failure")
        execution = self._read("execution-start:" + key)
        if "target" in plan and execution is None:
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "regression recording requires native execution accounting")
        submitted = None
        if execution is not None:
            if not native and self._read("terminal:" + key) is None:
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "native execution must finish before recording")
            completed = self._read("execution:" + key)
            if not isinstance(completed, dict) or completed.get("status") != ("failed" if failure is not None else "succeeded"):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "native completion differs from recording")
            if forecasts is not None:
                submitted = self._forecasts(forecasts, inner, plan["horizons"], forecast_target(plan, candidate["recipe"]))
                if content_hash(submitted) != completed.get("forecasts_id"):
                    raise fail("EXPERIMENT_IDENTITY_CONFLICT", "native completion differs from recording")
        if failure is not None:
            problem = _problem(failure)
            if not _candidate_failure(problem):
                raise OpsError(from_document(Problem, problem))
            if self._read("inputs:" + key) is None:
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "trial has no admitted native inputs")
            body = {"status": "failed", "problem": problem}
            if execution is not None and _timing(completed):
                body.update({"score_seconds": completed["score_seconds"],
                             "rss_delta_kib": completed["rss_delta_kib"]})
            terminal = self._append("terminal:" + key, body, absent=("forecasts:" + key,))
            # Native execute/reconcile verifies the receipt once at its return boundary.
            return terminal if native else self._terminal(plan, outer_year, inner_year, candidate_id)[1]
        if submitted is None:
            submitted = self._forecasts(forecasts, inner, plan["horizons"], forecast_target(plan, candidate["recipe"]))
        terminal = self._read("terminal:" + key)
        if terminal is not None:
            if self._read("forecasts:" + key) != submitted:
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "terminal trial cannot accept another submission")
            return self._terminal(plan, outer_year, inner_year, candidate_id)[1]
        admitted = self._read("inputs:" + key)
        if admitted is None:
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "trial has no admitted native inputs")
        self._append("forecasts:" + key, submitted, replay=reconcile, absent=("terminal:" + key,))
        validation = self._read("validation:" + admitted["cohort"])
        stored = None
        if validation is None:
            try:
                stored = self._cohort(admitted)
            except ValueError:
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "trial native inputs changed after start") from None
            if (content_hash(self._cohort_inputs(admitted["cohort"], inner, plan=plan))
                    != content_hash(stored)):
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "trial native inputs changed after start")
            binding = _lean(self.registration)
            labels = evaluation_targets(self.repository, binding, inner) if "target" in plan else load_magnitude_targets(self.repository, from_document(SnapshotRef, binding["snapshot"]),
                as_of_month=binding["holdouts"]["holdout_as_of_month"], labels_before=inner["evaluation_labels_before"],
                event_ids=inner["evaluation_event_ids"], omit_not_computed=True)
            validation = {"inputs_id": admitted["inputs_id"], "evaluation_inputs": dict(labels.attrs),
                          "targets": labels[["event_id", column]].to_dict("records")}
        try:
            self._validation(inner, admitted, stored if stored is not None else self._cohort(admitted), validation)
        except (ValueError, TypeError, KeyError, OverflowError):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search validation evidence differs") from None
        validation = self._append("validation:" + admitted["cohort"], validation)
        targets = {row["event_id"]: row[column] for row in validation["targets"]}
        scored = [{**row, column: targets[row["event_id"]]}
                  for row in submitted if row["event_id"] in targets]
        try:
            if execution is not None and _timing(completed):
                metric_start = time.monotonic()
                metrics = self._metrics(scored, plan)
                metric_seconds = time.monotonic() - metric_start
                terminal = {"status": "succeeded", "inputs_id": admitted["inputs_id"],
                            "validation_id": content_hash(validation), "evaluation_inputs": validation["evaluation_inputs"],
                            "predictions": scored, "metrics": metrics,
                            "score_seconds": completed["score_seconds"] + metric_seconds,
                            "rss_delta_kib": completed["rss_delta_kib"],
                            "inner_metrics": self._inner_metrics(scored, plan["horizons"])}
            else:
                terminal = {"status": "succeeded", "inputs_id": admitted["inputs_id"],
                            "validation_id": content_hash(validation), "evaluation_inputs": validation["evaluation_inputs"],
                            "predictions": scored, "metrics": self._metrics(scored, plan)}
        except OpsError as error:
            if _candidate_failure(_problem(error.problem)):
                self._refused(key, error)
            raise
        return self._append("terminal:" + key, terminal)

    @staticmethod
    def _validation(inner, admitted, inputs, validation):
        """Check a native-derived shared target authority against the admitted preflight."""
        if (set(validation) != {"inputs_id", "evaluation_inputs", "targets"}
                or validation["inputs_id"] != admitted["inputs_id"]):
            raise ValueError
        validate_targets(inputs["preflight"], inner, validation["evaluation_inputs"], validation["targets"])

    @staticmethod
    def _inner_metrics(predictions, horizons):
        """Large-move diagnostics on scored rows, one ordered object per plan horizon."""
        result = []
        for horizon in horizons:
            rows = [row for row in predictions if row["horizon_sessions"] == horizon]
            metrics = magnitude_metrics(rows)
            large = [row for row in rows if row["absolute_move_pct"] >= 10.0]
            under = (sum(1 for row in large if row["predicted_absolute_move_pct"] < row["absolute_move_pct"])
                     / len(large)) if large else None
            shortfall = (sum(max(row["absolute_move_pct"] - row["predicted_absolute_move_pct"], 0.0)
                             for row in large) / len(large)) if large else None
            result.append({"horizon_sessions": horizon, "count": metrics["count"], "mae": metrics["mae"],
                           "rmse": metrics["rmse"], "large_move_underprediction_rate": under,
                           "large_move_mean_shortfall": shortfall})
        return result

    def _terminal(self, plan, outer_year, inner_year, candidate_id):
        key, record = self._terminal_record(plan, outer_year, inner_year, candidate_id)
        attempt = self._read("execution-start:" + key)
        if attempt is not None:
            self._execution_receipt(plan, outer_year, inner_year, candidate_id, record, attempt)
        return key, record

    def verified_terminal(self, plan, outer_year, inner_year, candidate_id):
        """Verify one trial's evidence chain; returns (record, content_hash(record), canonical byte size)."""
        _, record = self._terminal(plan, outer_year, inner_year, candidate_id)
        return record, content_hash(record), len(canonical_json(record).encode("utf-8"))

    def _terminal_record(self, plan, outer_year, inner_year, candidate_id):
        """Verify terminal evidence; the caller also verifies any native receipt."""
        key, inner, candidate = self._trial(plan, outer_year, inner_year, candidate_id)
        owner_year, _ = canonical_inner(plan, outer_year, inner_year)
        cohort_id = cohort_key(plan, owner_year, inner_year)
        record = self._read("terminal:" + key)
        column = plan.get("target", {}).get("column", "absolute_move_pct")
        prediction = plan.get("target", {}).get("prediction_column", "predicted_absolute_move_pct")
        if record is None:
            raise fail("EXPERIMENT_VARIANT_FAILED", "search selection requires every terminal attempt")
        try:
            expected = {"trial_id": key, "outer_year": owner_year, "inner_year": inner_year, "candidate": candidate}
            attempt = self._read("execution-start:" + key)
            native = attempt is not None
            timed = False
            if native:
                expected["execution"] = attempt
                execution = self._read("execution:" + key)
                if not isinstance(execution, dict):
                    raise ValueError
                timed = "score_seconds" in execution or "rss_delta_kib" in execution
                if timed and ("target" in plan or not _timing(execution)):
                    raise ValueError
            if canonical_json(self._read("start:" + key)) != canonical_json(expected):
                raise ValueError
            admitted = self._read("inputs:" + key)
            if admitted is None or set(admitted) != {"cohort", "inputs_id"}:
                raise ValueError
            if admitted["cohort"] != cohort_id:
                raise ValueError
            cohort = self._cohort(admitted)
            submitted = self._read("forecasts:" + key)
            if submitted is not None:
                try:
                    submitted = self._forecasts(submitted, inner, plan["horizons"], forecast_target(plan, candidate["recipe"]))
                except OpsError:
                    raise ValueError from None
                validation = self._read("validation:" + admitted["cohort"])
                self._validation(inner, admitted, cohort, validation)
            if record["status"] == "succeeded":
                fields = {"status", "inputs_id", "validation_id", "evaluation_inputs", "predictions", "metrics"}
                if timed:
                    fields |= {"score_seconds", "rss_delta_kib", "inner_metrics"}
                if set(record) != fields:
                    raise ValueError
                forecasts = [{name: row[name] for name in ("event_id", "horizon_sessions", prediction)}
                             for row in record["predictions"]]
                targets = {row["event_id"]: row[column] for row in validation["targets"]}
                scored_forecasts = ([row for row in submitted if row["event_id"] in targets]
                                    if submitted is not None else None)
                if (submitted is None or record["inputs_id"] != admitted["inputs_id"]
                        or forecasts != scored_forecasts
                        or record["validation_id"] != content_hash(validation)
                        or record["evaluation_inputs"] != validation["evaluation_inputs"]):
                    raise ValueError
                expected_rows = [{**row, column: targets[row["event_id"]]} for row in scored_forecasts]
                if canonical_json(record["predictions"]) != canonical_json(expected_rows):
                    raise ValueError
                try:
                    metrics = self._metrics(record["predictions"], plan)
                except (OpsError, OverflowError):
                    raise ValueError from None
                if canonical_json(record["metrics"]) != canonical_json(metrics):
                    raise ValueError
                if timed:
                    try:
                        inner_metrics = self._inner_metrics(record["predictions"], plan["horizons"])
                    except OpsError:
                        raise ValueError from None
                    if (not _finite_nonnegative(record.get("score_seconds"))
                            or not _nonnegative_int(record.get("rss_delta_kib"))
                            or record["score_seconds"] < execution["score_seconds"]
                            or canonical_json(record["rss_delta_kib"])
                            != canonical_json(execution["rss_delta_kib"])
                            or canonical_json(record["inner_metrics"]) != canonical_json(inner_metrics)):
                        raise ValueError
            elif record["status"] not in ("failed", "refused"):
                raise ValueError
            else:
                try:
                    normalized = _problem(from_document(Problem, record["problem"]))
                except OpsError:
                    raise ValueError from None
                fields = {"status", "problem"} | ({"score_seconds", "rss_delta_kib"} if timed else set())
                if (set(record) != fields or normalized != record["problem"]
                        or not _candidate_failure(normalized)
                        or (record["status"] == "failed") != (submitted is None)):
                    raise ValueError
                if timed:
                    if (not _finite_nonnegative(record.get("score_seconds"))
                            or not _nonnegative_int(record.get("rss_delta_kib"))
                            or canonical_json(record["score_seconds"])
                            != canonical_json(execution["score_seconds"])
                            or canonical_json(record["rss_delta_kib"])
                            != canonical_json(execution["rss_delta_kib"])):
                        raise ValueError
        except (ValueError, TypeError, KeyError, OverflowError):
            raise fail("EXPERIMENT_IDENTITY_CONFLICT", "search trial evidence chain differs") from None
        return key, record

    def freeze(self, verify=None):
        """Freeze every outer choice from all terminal attempts; no evaluation authority."""
        started = time.monotonic()
        print(f"[selection] freeze start rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}",
              file=sys.stderr)
        try:
            result = self._freeze() if verify is None else self._freeze(verify)
            run_id = getattr(getattr(self, "registration", None), "run_id", None)
            plan_ref = getattr(self, "plan_ref", None)
            key = plan_key(plan_ref)
            _FREEZES.append((result, run_id, key, content_hash(result)))
            del _FREEZES[:-4]
            return result
        finally:
            elapsed = time.monotonic() - started
            print(f"[selection] freeze done elapsed={elapsed:.3f}s "
                  f"rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", file=sys.stderr)

    def _freeze(self, verify=None):
        """Freeze every outer choice from all terminal attempts; no evaluation authority."""
        plan = self._admit()
        uses, first = {}, []
        for outer in plan["folds"]:
            for candidate in plan["candidates"]:
                for inner in outer["inner"]:
                    args = (outer["outer"]["year"], inner["year"], candidate["candidate_id"])
                    key = trial_key(plan, *args)
                    if key not in uses:
                        first.append(args)
                    uses[key] = uses.get(key, 0) + 1
        fetched = verify(first) if verify is not None else None
        try:
            selected = self._freeze_plan(plan, uses, fetched)
            if fetched is not None:
                next(fetched, None)  # resumes the verify generator so its pool shuts down normally
            return selected
        finally:
            if hasattr(fetched, "close"):
                fetched.close()

    def _freeze_plan(self, plan, uses, fetched):
        cache, cache_bytes, got = {}, 0, set()
        selections, attempts = [], []
        total_trials = sum(uses.values())
        processed_trials = 0
        last_progress = time.monotonic()
        progress_started = last_progress
        print(f"[selection] planned trials={total_trials}", file=sys.stderr)
        policy = plan.get("request", {}).get("selection")
        signed = plan.get("selection", {}).get("metric") == "blend_rmse_mae"
        winner_rules = plan.get("selection", {}).get("winner_rules")
        blends = plan.get("blends") or []
        component_ids = {c for b in blends for c in b["component_candidate_ids"]}

        def history_rows_for(cohort, validation):
            if signed:
                return training_mean_rows(cohort, validation, target=plan["target"])
            return history_mean_rows(cohort, validation)

        def score_rows(candidate_rows, baseline_rows):
            if signed:
                return signed_event_score(candidate_rows, baseline_rows,
                    metric_weights=policy["metric_weights"], target=plan["target"])
            return blended_event_score(candidate_rows, baseline_rows,
                metric_weights=policy["metric_weights"],
                large_move_threshold_pct=policy["large_move_threshold_pct"])

        history_cohort_uses = {}
        for planned_outer in plan["folds"]:
            for planned_inner in planned_outer["inner"]:
                owner_year, _ = canonical_inner(plan, planned_outer["outer"]["year"], planned_inner["year"])
                cohort_id = cohort_key(plan, owner_year, planned_inner["year"])
                history_cohort_uses[cohort_id] = history_cohort_uses.get(cohort_id, 0) + 1
        history_rows_cache = {}
        for outer in plan["folds"]:
            history_rows_by_year = {}
            scores = []
            component_years, failed_components = {}, set()
            for candidate in plan["candidates"]:
                rows, yearly_rows, failed = [], {}, False
                for inner in outer["inner"]:
                    key = trial_key(plan, outer["outer"]["year"], inner["year"], candidate["candidate_id"])
                    cached = cache.get(key)
                    if cached is None and fetched is not None and key not in got:
                        record, terminal_id, size = next(fetched)
                        got.add(key)
                        record_bytes = size if uses[key] > 1 else 0
                    elif cached is None:
                        _, record = self._terminal(plan, outer["outer"]["year"], inner["year"],
                                                   candidate["candidate_id"])
                        terminal_id = content_hash(record)
                        record_bytes = len(canonical_json(record).encode("utf-8")) if uses[key] > 1 else 0
                    else:
                        record, terminal_id, record_bytes = cached
                    attempts.append({"trial_id": key, "terminal_id": terminal_id})
                    processed_trials += 1
                    if time.monotonic() - last_progress >= 60:
                        elapsed = time.monotonic() - progress_started
                        rate = processed_trials / elapsed if elapsed > 0 else 0.0
                        eta = (total_trials - processed_trials) / rate if rate > 0 else 0.0
                        print(f"[selection] {processed_trials}/{total_trials} trials, "
                              f"{rate:.3f} trials/s, ETA {eta:.0f}s", file=sys.stderr)
                        last_progress = time.monotonic()
                    failed |= record["status"] != "succeeded"
                    if record["status"] == "succeeded":
                        rows.extend(record["predictions"])
                        yearly_rows[inner["year"]] = record["predictions"]
                        if policy is not None and inner["year"] not in history_rows_by_year:
                            admitted = self._read("inputs:" + key)
                            cohort_id = admitted["cohort"]
                            if cohort_id not in history_rows_cache:
                                cohort = self._cohort(admitted)
                                validation = self._read("validation:" + cohort_id)
                                self._validation(inner, admitted, cohort, validation)
                                history_rows_cache[cohort_id] = history_rows_for(cohort, validation)
                                del cohort, validation
                            history_rows_by_year[inner["year"]] = history_rows_cache[cohort_id]
                    uses[key] -= 1
                    if uses[key] == 0:
                        removed = cache.pop(key, None)
                        if removed is not None:
                            cache_bytes -= removed[2]
                    elif key not in cache and 0 < record_bytes <= _FREEZE_CACHE_BYTES:
                        while cache and cache_bytes + record_bytes > _FREEZE_CACHE_BYTES:
                            oldest_key = next(iter(cache))
                            _, _, removed_bytes = cache.pop(oldest_key)
                            cache_bytes -= removed_bytes
                        cache[key] = (record, terminal_id, record_bytes)
                        cache_bytes += record_bytes
                if candidate["candidate_id"] in component_ids:
                    if failed:
                        failed_components.add(candidate["candidate_id"])
                    else:
                        component_years[candidate["candidate_id"]] = {
                            year: [row for row in rows_ if row.get("horizon_sessions") == 1]
                            for year, rows_ in yearly_rows.items()}
                if failed:
                    scores.append({"candidate_id": candidate["candidate_id"], "metrics": None})
                elif policy is None:
                    scores.append({"candidate_id": candidate["candidate_id"], "metrics": self._metrics(rows, plan)})
                else:
                    try:
                        pooled_history = [
                            row for year in sorted(outer["inner"], key=lambda item: item["year"])
                            for row in history_rows_by_year[year["year"]]]
                        pooled = score_rows(rows, pooled_history)
                        yearly = {}
                        for year in sorted(yearly_rows):
                            try:
                                yearly[year] = score_rows(yearly_rows[year],
                                    history_rows_by_year[year])
                            except ZeroComparatorError:
                                yearly[year] = None
                    except (KeyError, TypeError, ValueError, OverflowError) as error:
                        raise fail("EXPERIMENT_VARIANT_FAILED", _blended_failure(error)) from None
                    scores.append({"candidate_id": candidate["candidate_id"], **pooled, "yearly": yearly})
            if blends and policy is not None:
                try:
                    scores.extend(score_blends(blends, component_years,
                        [year["year"] for year in sorted(outer["inner"], key=lambda item: item["year"])],
                        history_rows_by_year, score_rows, failed_components))
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    raise fail("EXPERIMENT_VARIANT_FAILED", _blended_failure(error)) from None
            eligible = [score for score in scores if score["metrics"] is not None]
            if not eligible:
                raise fail("EXPERIMENT_VARIANT_FAILED", "all candidates failed for an outer fold")
            if policy is None:
                selected = min(eligible, key=lambda score: (score["metrics"]["rmse"], score["candidate_id"]))
                selection = {"outer_year": outer["outer"]["year"], "scores": scores,
                             "selected_candidate_id": selected["candidate_id"]}
            else:
                try:
                    try:
                        tie_rule = selection_contract_tie_rule(plan.get("selection"))
                    except ValueError:
                        raise fail("EXPERIMENT_IDENTITY_CONFLICT",
                                   "sealed search plan has an unsupported selection tie rule") from None
                    if tie_rule != CURRENT_TIE_RULE:
                        raise fail("EXPERIMENT_IDENTITY_CONFLICT",
                                   "sealed search plan has an unsupported selection tie rule")
                    best = min(eligible,
                               key=lambda score: (score["blend_score"], score["candidate_id"]))
                    leader_yearly_missing = any(
                        value is None for value in best["yearly"].values())
                    yearly_scores = [score for score in eligible if all(
                        value is not None for value in score["yearly"].values())]
                    if leader_yearly_missing:
                        yearly_scores = [{"candidate_id": best["candidate_id"], "yearly": {},
                                          "diagnostic_unavailable": True},
                                         *yearly_scores]
                    selected_id, tie_band = selection_tie_band(eligible, yearly_scores,
                        floor=policy["tie_band_floor"], tie_rule=tie_rule)
                    if winner_rules:
                        winners = rule_winners(eligible, yearly_scores,
                            floor=policy["tie_band_floor"], tie_rule=tie_rule,
                            rules=winner_rules)
                    pooled_history = [row for year in sorted(outer["inner"], key=lambda item: item["year"])
                        for row in history_rows_by_year[year["year"]]]
                    history_score = score_rows(pooled_history, pooled_history)
                    history_score["yearly"] = {year: score_rows(
                        history_rows_by_year[year], history_rows_by_year[year])
                        for year in sorted(history_rows_by_year)}
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    raise fail("EXPERIMENT_VARIANT_FAILED", _blended_failure(error)) from None
                selection = {"outer_year": outer["outer"]["year"], "scores": scores,
                    "history_mean": history_score, "tie_band": tie_band,
                    "selected_candidate_id": selected_id}
                if winner_rules:
                    selection["winners"] = winners["winners"]
                    selection["distinct_winner_ids"] = winners["distinct_winner_ids"]
                    if blends:
                        selection["best_non_blend_id"] = best_non_blend_id(eligible)
            selections.append(selection)
            failed_candidates = sum(score["metrics"] is None for score in scores)
            print(f"[selection] outer={selection['outer_year']} "
                  f"selected={selection['selected_candidate_id']} "
                  f"failed_candidates={failed_candidates}"
                  + (f" distinct_winners={len(selection['distinct_winner_ids'])}"
                     if winner_rules else ""), file=sys.stderr)
            for inner in outer["inner"]:
                owner_year, _ = canonical_inner(plan, outer["outer"]["year"], inner["year"])
                cohort_id = cohort_key(plan, owner_year, inner["year"])
                history_cohort_uses[cohort_id] -= 1
                if history_cohort_uses[cohort_id] == 0:
                    history_rows_cache.pop(cohort_id, None)
                history_rows_by_year.pop(inner["year"], None)
        result = {"plan_id": plan["plan_id"], "attempts": attempts, "selections": selections,
                  "prospective_candidate_id": selections[-1]["selected_candidate_id"],
                  "estimator_execution": "unverified_submitted_forecasts", "evaluation_authority": "none"}
        return self._append("selection", result)
