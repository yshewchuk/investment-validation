# Native experiment interfaces

The first distribution experiment is now [prediction-only evaluation](DISTRIBUTION_PREDICTION/README.md): proper scores, causal baselines and calibration diagnostics before any STR-THRU study. Its standalone prediction-only CLI is `python -m experiments.distribution_prediction_run`; the existing strategy operator below remains separate and unchanged.

`iv_crush_search.prepare` / `validate_registration` are registration APIs, using shared
`native_registration.prepare_regression_registration`; the dedicated IV CLI below composes them.
It pins committed source, qualified-panel and IV-target snapshots plus explicit
signed target/clocks; only metadata is read. Both preparation APIs admit specification type/plan fields through the existing resolver before dependent reads; the IV wrapper validates both snapshot-reference shapes before either table-contract lookup. Resolver field/type errors retain `INVALID_EXPERIMENT_SPEC`; annual-window errors retain native `CONTRACT_MISMATCH`, generic target-descriptor errors retain `ValueError`, and malformed references retain native `SNAPSHOT_UNRESOLVED`. The ordinary native reserve/read/verify
APIs persist/replay it; reserve/read apply registration-only `iv_crush_registration` policy by requested
spec runner even for downgraded documents, while generic verification stays target-agnostic. v1.8 requested reserve/read reuse preparation's supported-spec/no-external-input rule; prior size checks retain precedence. Preparation, default v1.8 reserve and low-level artifact reads use the existing 16 MiB cap;
full panel/label qualification remains the later fold-admission responsibility.

`iv_crush_plan.target` / `plan` provide metadata-only signed IV30 temporal planning via the shared admitted population/calendar path. No CLI, production caller, sealed registration, target read or fit is provided; invalid target metadata raises `ValueError`, native admission errors propagate.

These unlayered entrypoints compose the v2 platform. See [ARCHITECTURE.md](ARCHITECTURE.md)
for registration, single-arm evaluation and staged sweep contracts.

## Proposed research designs

[STR-THRU distribution forecasts](STR_THRU_DISTRIBUTION/DESIGN.md) proposes an
isolated conditional-distribution and net-profit comparison, reusing SIZE's causal
boundaries. Design only: no registered experiment, runnable recipe or read authority.

## IV-crush preparation

`iv_crush_prepare.prepare_iv_crush_targets` uses a pinned research workspace and
shared selection controls to reconstruct signed IV30 targets and skip coverage.
It streams daily rows with one-ticker quote lifetime, preserves full metadata,
writes only after successful scan exhaustion, and returns separate source
and target snapshots; no search registration, fitting or provider calls occur.
This opt-in preparation API has no production caller or CLI wiring; only synthetic
tests invoke it in this slice. It does not activate an IV search or experiment run.

## Shared APIs

The owning modules expose these helpers to native experiment callers; no compatibility aliases are provided.

| Owner and public function | Inputs, result and effects |
| --- | --- |
| `worker_pool.ordered_map` / `abort_executor` | Ordered map over a spawn pool (`workers=1` in-process), results in item order; items consumed lazily (`total=` for unsized iterables). Refuses `INVALID_EXPERIMENT_SPEC` at call time for settings not `int >= 1` or `workers * worker_memory_bytes > memory_cap_bytes`; a dead worker is `RESOURCE_UNAVAILABLE`; writes nothing. `abort_executor` cancels, terminates and joins a pool. Used by the search selection verify, outer refit pool, outer collect replays, `size_pnl_workers`, `size_width_workers`, `size_width_driver` (EXP-189 #3468), `size_quantile_pool` and `size_mw_workers` (EXP-191 #3425); contract in the module docstring. |
| `size_mw_workers.run_arms` (EXP-191 `run.py --model all --workers N`, default 1) | Runs an inner or outer stage's arms, M0 first, then each other distinct `run_as` arm, through `worker_pool.ordered_map`; admission refuses before any arm. Used only by that `run.py`; reads `size_mw_arms.ARMS` and `receipts/population.json`; contract in the module docstring. |
| `size_pnl_workers.admit` / `fan_out` (EXP-188 `run.py --workers N`, default 1) | Pass A fan-out over models for `size_pnl_driver` (inner, outer, synthetic). Pass B, the history, the shared mask and R6 label reads stay in the parent; outputs are byte-identical for any N. N above 1 needs `--worker-memory-gb`, `--parent-memory-gb` and `--max-rss-gb` (the enclosing `bounded_run` cap), else `INVALID_EXPERIMENT_SPEC` (`workers_invalid`, `workers_memory`) before the sources factory; the report stage refuses `workers_not_supported`. |
| `size_panel.materialize(repository, source, *, workers=1, **request)` | `workers` is a run-time choice outside the request and receipts. Explicit frozen-policy/history/source/price snapshot request and finite limits publish qualified HMOSX rows under the `.v5` table contract and return context plus a feature SnapshotRef. Publishes through the native artifact/catalog path; exact replay reuses the admitted receipt. No fitting or production caller. |
| `size_panel.read(repository, source, feature_snapshot, *, columns=None, **request)` | Same bound request re-admits the exact stored panel, returning serialized feature snapshot/context/rows with a closed projection. No rebuild or producer override; malformed shape/projection, changed source, incompatible artifact, protected access and exceeded limits retain typed data refusals. See the owning [architecture contract](ARCHITECTURE.md#qualified-size-panel-opt-in). |
| `eligible_history.iter_read(repository, source, feature_snapshot, *, columns=None, **request)` | Public installed-code-bound eligible-history admission returning context and a re-iterable lazy row stream. Every iteration enforces exact target/cutoff coverage and stored-query limits; used by SIZE composition, stored reads and receipt replay. |
| `size_search_binding.validate_panel_request` / `prepare` / `prepare_plan` / `verify_installation` / `validator_identity`, `size_preflight_receipt.input_bindings` / `issue` / `admit` | SIZE CLI/planner admit closed requests, installed source/environment and stored panel/folds into new v1.7 registrations or replayed v1.6/v1.7 anchors. V3 requests seal v2 plans; v2 and v4-v12 requests seal v3 plans. Preflight validates once, publishes the bounded CAS shards and an immutable `size_preflight_receipt`; register (`--receipt-ref`) checks the receipt against its own inputs and the current validator identity instead of re-validating, then reserves. Compact bindings remain capped at 16 MiB and referenced v1.7 artifacts at 1 GiB total; invalid requests, drift and exceeded limits retain typed refusals. |
| `size_registration_artifacts.pack_size_registration` / `hydrate_size_registration` / `size_registration_artifact_bytes` / `native_registration.load_registration_document` | Registration preparation writes bounded CAS sections for large ordered SIZE values and stores content-hash descriptors; hydration checks the aggregate 1 GiB reference-byte cap, verifies each shard and recomputes logical artifact hashes before restoring planner fields. Missing, altered or malformed objects refuse `EXPERIMENT_IDENTITY_CONFLICT`; aggregate overflow refuses `RESOURCE_LIMIT_EXCEEDED`. |
| `size_search_binding.read_panel` / `read_stored_panel` | The former resolves the pinned request and delegates installed `size_panel.read`. The latter shares one process-local panel across SIZE/IV folds, keyed by repository identity, full source ref, request and ordered columns; every call validates the request and delegates projection admission to the native qualified-table `admit_columns` before key construction (invalid cold/warm projections retain `HOLDOUT_ACCESS_DENIED`), warm hits verify saved context/feature-snapshot fingerprints and callers receive deep copies. SIZE also verifies its full bound metadata; IV rechecks feature/policy/participant pins before each causal training read. No label-admission cache, hidden build or fit; native refusals propagate. |
| `regression_search_binding.fold_inputs` | Shared `magnitude_search_evidence.admit_fold_inputs` dispatches v1.8 bindings with a caller-verified sealed plan here; an exact inner/normalized outer fold and native repository yield causal panel rows, IV training labels and separate receipts. Installed source/environment, target/policy/fold drift refuses before training-label reads; evaluation/holdout labels are not opened. No fitting or evaluation-label read. |
| `size_search_binding.fold_inputs` / `execution_for_candidate` | Comparison/search evidence and `DistributionTrials.start` use the former to require an exact reconstructed inner/normalized outer fold before admitting the stored panel (fully once per process, then a memoised copy re-checked by content hash against the binding) and re-qualifying training targets; trials/outer use the latter to bind a candidate execution dict; v1.8 additionally supplies a closed target-aware execution for admitted signed trials/outer callers. No hidden materialization or fitting; admission failures propagate. |
| `size_comparator.COLUMNS` / `native_recipe` / `recipe` / `candidate_recipe` / `fit_evidence` / `candidate_fit_details` / `forecasts` | Binding/comparison/worker consume ordered input names, native/complete detached recipes and causal OLS+MLP forecasts from admitted arrays. Reads installed registry metadata, not market sources; fresh guarded fits, unchanged raw predictions (including negatives). The standalone comparator abstains; one fixed HMO-attributed v5 candidate uses causal history-mean fallback instead. `candidate_recipe(comparison)` derives its distinct identity from verified metadata; `candidate_fit_details(inputs, fold, horizons)` reconstructs fit/fallback counts without outcomes. Neither model failures nor invalid fallback inputs are replaced; invalid recipe/metadata raises `ValueError`, bounded registry refusal raises typed `OpsError`. `fit_evidence(inputs, fold, plan)` binds eligible ordered 14-column arrays, not estimator entry; the full admitted cohort remains in the input manifest. |
| `iv_crush_comparator.COLUMNS` / `native_recipe` / `recipe` / `fit_evidence` / `forecasts` | Shared comparison journal/worker and synthetic callers: pinned native IV HGB causal refits use 41 ordered features from 38 forecast-cutoff columns, including explicit `has_implied_quote`. Both no-fit guards precede forecast input inspection; complete finite predictors and 500 eligible training rows govern incumbent abstention, while arithmetic training mean uses all admitted labels. Empty/nonfinite training refuses `INVALID_EXPERIMENT_SPEC`; recipe drift raises `ValueError`, bounded registry failures retain typed resource errors. No evaluation labels, source loader, dedicated CLI, clipping or production-population reproduction. |
| `size_comparison_run.execute` | SIZE/IV outer execution passes sealed plan/fold/limits; returns validated forecasts and persists create-only input/fit/terminal receipts. `replay_only=True` reads exact evidence or refuses, never fits/writes; a missing or unsupported sealed selection tie rule refuses `EXPERIMENT_IDENTITY_CONFLICT` before any comparison journal read or write; identity/resource/native failures retain their policy. |
| `size_fit_diagnostics.keys` / `evidence` | Trials/outer select versioned receipt keys and validate magnitude/regression family diagnostics against execution recipe/horizons (including closed MLP convergence/width/iteration/loss and one-component evidence for nonnegative SIZE and signed regression MLP recipes), plus exact SIZE accounting reconstructed from admitted features/training; pure set/dict results, no I/O; mismatches refuse `EXPERIMENT_IDENTITY_CONFLICT`. |
| `size_job_budget.remaining` / `resolved_limits` | CLI/trials/outer/comparison supply an admitted plan; persist the first immutable deadline, then return seconds/clamped child limits. No reset/retry; mismatched evidence/limits or exhausted/backward time refuse. |
| `magnitude_search_selection.history_mean_prediction(feature, training_mean)` | Shared by candidate forecasting and history comparison rows: validates causal prior metadata, uses stored mean when `n_prior > 0`, otherwise finite qualified-training mean; missing/invalid fallback values refuse. No outcomes or source I/O. |
| `size_paired_report.paired_report` | SIZE collector passes events, challenger/incumbent forecasts, targets and optional exclusions; returns matched metrics/coverage/bootstrap without I/O/fits. Structural/numeric errors propagate; missing incumbent inputs remain abstentions. |
| `size_search_report.collect` / `resource_report` | SIZE CLI uses verified read-only driver/outer/comparator replay for paired reports; `collect` includes selected-outer `paired.v1_4_fallbacks`, per-trial timings, RSS and inner metrics by run id after plan and journal admission; the pure `resource_report` reports schedule-dependent maximum counts and configured bounds, not measured feasibility. `collect` also reports a report-only `distribution` (pinball p50/p90/mean and p90 / p10-p90 coverage from a multiplicative band pooled from earlier folds' donors that are in the destination fold's training population; first folds are `no_pool`; see ARCHITECTURE.md). With `winner_rules`, `collect` also adds `report["winners"]`, one row per distinct winner with its rules, inner scores, paired comparison and `status`. `report["paired"]` stays the overall winner and no row re-selects. No missing-work fallback; admission/receipt failures propagate. |
| `distribution_prediction_run.PredictionRun` | Separate prediction CLI's admitted, contained single-use fit/freeze/evaluate/report lifecycle and verified no-fit collection. Complete 1/3/5 and four-arm evidence; no quote, payoff, economic or book inputs. [Contract](DISTRIBUTION_PREDICTION/ARCHITECTURE.md), [operator](DISTRIBUTION_PREDICTION/README.md#operator-lifecycle). |
| `distribution_run_request.validate_request` / `distribution_book.validate_book_config` | Validate explicit research request/book policies; detached request and book mappings, no data access or execution. [Contract and units](#distribution-explicit-policy). |
| `distribution_book.funded_book(intents, quotes, *, config, report_end)` | Explicit research callers/tests supply immutable intents, total-USD quotes and a complete reporting horizon; returns detached event dispositions, settlement curve and summary without source/storage I/O. [Book contract](#distribution-premium-funded-book). |
| `distribution_prediction_scores.arm_forecasts` / `score_forecasts` | Neutral supplied-forecast controls and proper scores; no payoff/book/quote imports. Existing `distribution_scores` exports re-export these functions unchanged. [Prediction contract](DISTRIBUTION_PREDICTION/ARCHITECTURE.md). |
| `distribution_prediction_baseline.training_baseline` / `score_training_baseline` | Same-admitted-training empirical reference bound to the completed fit and complete evaluation event/status roster; no outcome reads, fits, economic inputs or run authority. |
| `distribution_scores.economic_forecast` / `profit_scores` | Explicit strategy callers/tests compose frozen bridge/economics and supplied outcomes into distinct net EV/profit probability and Brier scores. Explicit scale/cost and supplied cash/probabilities are checked before availability exits. No reads, fits or writes. [D4 contract](STR_THRU_DISTRIBUTION/ARCHITECTURE.md#d4-source-free-scores-and-forecast-report). |
| `distribution_report.forecast_report` | Supplied single-pass score rows and common opportunities yield h1-primary paired CRPS, coverage/tail diagnostics and conditional cluster intervals; available-arm targets must agree before the CRPS mask. No probability calibration, source access or final authority. [D4 contract](STR_THRU_DISTRIBUTION/ARCHITECTURE.md#d4-source-free-scores-and-forecast-report). |
| `distribution_report.paired_report` | Supplied common opportunities and book documents yield paired USD/opportunity summaries and declared calendar/ticker uncertainty; no execution or data access. [Contract](#distribution-paired-report). |
| `distribution_pipeline.evaluate_outer` / `finish_reports` | Explicit callers compose admitted C fits/pools, pinned D-1 decisions and immutable all-alpha intents before native outcomes, then conditional forecast/profit/book reports; no fitting, orchestration or production activation. [Contract](STR_THRU_DISTRIBUTION/ARCHITECTURE.md#causal-outer-pipeline). |
| `distribution_run.DistributionRun` / `distribution_cli.main` | Explicit dedicated-process callers and `python -m experiments.distribution_run` prepare/register/preflight/seal/run/collect/report with native source admission, fixed bounded children and read-only replay; no hidden source preparation, retries or automatic execution authority. [Operator](STR_THRU_DISTRIBUTION/README.md#operator-lifecycle). |
| `distribution_run_plan.DistributionRunPlan` / `contained` | Explicit local callers/tests verify and seal metadata/artifacts, publish or collect CAS sections, and optionally contain a dedicated process; no experiment runner or source eligibility authority. [Contract](STR_THRU_DISTRIBUTION/ARCHITECTURE.md#run-metadata-and-containment). |
| `distribution_containment.contained` | Neutral dedicated Linux main-thread CPU/RSS/wall context; legacy run-plan re-export is the identical helper, with unchanged limits/refusals/restoration. |
| `magnitude_candidate_recipe.candidate_recipe` | Exact family/parameter keys (including standalone `mlp` with one named `profile`) plus ordered columns and dictionary hash yield the existing closed family recipe; no training, source reads or admission proof. |
| `distribution_candidate_recipe.candidate_recipe` / `validate_candidate_recipe` | One explicit qualified-dictionary H/HM/HMO descriptor and optional `classifier_variant` yield a detached versioned histogram/matched-point recipe and ID; the marker-free default is raw and `regularised_v1` adds only its marker, L2 and early-stopping switch. Validation refuses altered semantics, including an explicit `raw` marker or unknown variant. Static descriptors are not qualified data, preregistration or fitting authority. |
| `distribution_candidate_recipe.fit_budget` / `trial_identity` | Declared fold counts and explicit child limits yield conservative raw-pair fit/tree counts; opaque context/fold/cohort/budget references plus role/horizon yield an identity only. No source authentication, total-job containment or journal claim. |
| `distribution_class_support.training_support` / `early_stopping_decision` / `class_histogram` | Exactly 81 bin counts yield support/tree metadata; the shared decision returns requested/used/fallback reason for fit and replay; explicit class labels/probabilities yield the numerical histogram with absent zeros and unchanged tail validation. Degenerate support refuses; no fitting, source reads or smoothing. |
| `distribution_plan.prepare_plan` | Verify distinct distribution v1.0 and source SIZE v1.7 registrations plus the exact native search-plan ref; return a compact distribution plan and the verified source plan. Cross-anchor population/clocks, installed code/environment, recipe and derived raw-pair limits are bound; no registration, source outcomes, fitting or SIZE search execution. |
| `distribution_prediction_plan.PredictionPlan` / `validate_request` | Neutral explicit prediction limits/report policy, native-source seal, create-only prediction journal and bounded evidence sections. Consumed by `PredictionRun` for metadata/evidence lifecycle; this class itself performs no execution or deep collection. |
| `distribution_prediction_evidence.freeze_outer` / `read_frozen_outer` | Freeze/reverify all three bounded fit horizons plus deterministic shared OOF and training references before targets. Rebuild native provenance on read-only replay; no source outcome reads. |
| `distribution_prediction_evaluation.evaluate_outer` / `read_evaluated_outer` | Frozen all-horizon evidence precedes the native bounded outer-target read; persist full physical/cutoff/holdout receipt, all four score/status and interval/PIT rows, then regenerate/verify on source-free replay. |
| `distribution_prediction_collection.report_evidence` | `PredictionRun` uses verified stored evaluation evidence for compact four-arm/all-horizon score/diagnostic summaries. Default prediction roots seal its reporting dependencies; the adapter performs no fits, new outcome reads or writes. |
| `distribution_trials.DistributionTrials` | `seal(clock=...)` binds that plan in the distribution run's existing journal; `start(role, outer_year, inner_year=None)` claims once before central native fold admission and publishes shared cohort shards. `read_admission(...)` verifies stored admission without reopening native outcomes; `read_fit_context(...)` also returns the verified fold and projected training/features for C. Detached receipts contain manifest/input IDs and three horizon identities, never fit completion. |
| `distribution_candidate_fit.fit_candidate` | Both no-fit guards precede inspection of the closed recipe, ordered columns and supplied matrices. Fits one fixed histogram/matched-point pair; returns probability rows, one shared train-only tail and numerical diagnostics, not admitted forecasts or sealed receipts. No source/storage access, eligibility policy, calibration or retry. |
| `distribution_fitted.validate_fit_output` / `publish_fit_output` / internal `distribution_worker` | Shared numeric-result validation before transport-only CAS publication and fixed numeric child; no admission/journal completion/launcher. [Worker protocol](STR_THRU_DISTRIBUTION/README.md#fixed-cas-worker). |
| `distribution_execution.run_distribution_fit` | Fixed bounded CAS child; C opts in with `fit(..., bounded=True)` and validates before immutable completion. No experiment runner or retry. [Contract](STR_THRU_DISTRIBUTION/README.md#bounded-admitted-fit). |
| `distribution_fitted.DistributionFits` | Explicit `fit(...)` binds B's verified context, unique trial claim and ordered matrix evidence to a fixed pair and sharded result; `read(...)` verifies completion without refitting. No retries, new source reads or whole-job containment; [contract](STR_THRU_DISTRIBUTION/ARCHITECTURE.md). |
| `distribution_oof.residual_pool` / `control_for_prediction` | Exact earlier-inner completed fits join only to destination admitted training labels; return shared identified residuals and explicit unavailable states, then empirical support controls per forecast. No learned probability calibration or additional estimator fit. |
| `magnitude_candidate_fit.fit_candidate` | Both no-fit guards precede inspection; exact schema/model dispatch delegates one horizon to the existing numeric fitter and preserves its complete result and native errors. No source qualification, selection, retry or I/O. |
| `magnitude_report.magnitude_metrics` | Optional admitted target metadata selects explicit target/prediction columns; absence preserves the magnitude defaults. Complete scored rows yield stable pooled RMSE, MAE and count; empty rows or nonfinite metrics refuse `EXPERIMENT_VARIANT_FAILED`. Fixed and history reporters, the search recorder and the outer evaluator (fold and aggregate metrics) share this scorer. |
| `magnitude_search_selection` (`CURRENT_TIE_RULE`, `LEGACY_TIE_RULE`, `blended_event_score`, `history_mean_rows`, `history_mean_prediction`, `selection_contract_tie_rule`, `selection_tie_band`, `validate_tie_rule`) | Pure lead-1 per-event RMSE/MAE/large-move scoring against `history_mean`; sealed blended plans select the lowest pooled blend score (candidate ID only for exact score equality), with the max(sample-SE, floor) band and its candidate list diagnostic only. `LEGACY_TIE_RULE` remains the unblended `candidate_id_ascending` contract, not a blended replay policy. No journal or persistence access. |
| `magnitude_search_blends` (`average_component_rows`, `score_blends`) | Pure blend inner scoring; consumer: `SearchTrials.freeze`. Components' lead-1 rows are averaged per event (`fsum`, sorted component order) and scored with the freeze's scorer; a failed component excludes the blend, misaligned events or targets refuse `EXPERIMENT_IDENTITY_CONFLICT`. No fits or I/O. |
| `magnitude_search_blend_outer` (`average_forecasts`, `blend_outer_result`) | Pure blend outer forecast averaging; consumers: `collect_outer_results`, `size_search_report.collect`. Component forecast rows keyed by event and horizon are averaged (`fsum`, sorted component order, signed values kept) and must align on events and targets, else refuse `EXPERIMENT_IDENTITY_CONFLICT`. No fits or I/O. |
| `magnitude_search_evidence.admit_fold_inputs` | Repository, registered binding, fold and optional sealed plan yield protected preflight, stored-input identity, projected participant features and qualified training targets without writes. v1.8 requires the verified plan; missing plan or installed-source/target/fold/policy mismatch refuses `EXPERIMENT_IDENTITY_CONFLICT` before training reads. Legacy calls revalidate stored rows; unselected corruption refuses. Slim cohorts get new hashes/source-bound seals; old seals are not migrated. History drift raises the caller's `history_failure`; native admission errors propagate. |
| `magnitude_search_evidence.fit_evidence` / `evaluation_targets` | Search/outer adapters, `distribution_fitted` and `distribution_worker` pass admitted inputs, folds, horizons and columns to obtain ordered event/matrix identities without fitting or I/O. An admitted target descriptor selects the training-label column; absence preserves the legacy absolute_move_pct hash. `evaluation_targets(repository, binding, fold)` dispatches protected native IV/magnitude loaders; trials/outer call it only after durable forecasts. Native label-admission failures propagate. |
| `magnitude_search_evidence.forecast_target` / `normalize_forecasts` | The former selects prediction-domain metadata from the admitted plan/recipe (signed SIZE fallback, existing target otherwise); it does not change labels or admission. Forecast rows, fold and horizons delegate to shared `research.regression_evidence` with optional admitted target columns/domain; absence preserves ordered complete finite nonnegative magnitude predictions. Default Real/Integral admission supports inner submissions; `strict_json=True` requires JSON-native numbers. Malformed input raises structural/numeric exceptions for caller-owned refusal mapping. |
| `magnitude_search_evidence.validate_targets` | Preflight, fold, target receipt and rows must match protected membership, cutoff, recipe and finite targets; IV preflight selects the signed native receipt validator, while magnitude defaults remain nonnegative; returns None without I/O. Default Real support and optional strict-JSON validation preserve caller policies; malformed evidence raises structural/numeric exceptions. |
| `magnitude_search_shards.write_section` / `build_manifest` / `manifest_id` / `verify_manifest` / `iter_section` / `LIST_MEMBERS` / `list_members` | Called by `magnitude_search_inputs.load_inputs` and `load_fit_inputs` (`iter_section`) and `publish_inputs` (`write_section`, `build_manifest`, `manifest_id`). `distribution_fitted` also uses `write_section`/`iter_section` for forecasts and shared tails. Rows with a strictly increasing key publish as canonical content-addressed shards through `ArtifactStore`; the manifest hash is the cohort `inputs_id`; `iter_section` streams one verified shard at a time after validating all shard metadata. Imports foundation, contracts, ops errors and `magnitude_search_errors`. Contract: [ARCHITECTURE.md](ARCHITECTURE.md#sharded-cohort-inputs). |
| `magnitude_search_inputs.publish_inputs` | The one cohort publisher: publishes the shards of an admitted inputs dict and returns `(manifest, inputs_id)`; the caller appends the manifest. An IV cohort requires explicit `target.column=crush_pct_iv30` before any shard publication; a missing/wrong pin refuses `EXPERIMENT_IDENTITY_CONFLICT`. Callers: `SearchTrials._start` (`cohort:`), the outer writer (`outer-inputs:`) and `DistributionTrials.start` (`distribution:admission:`). |
| `magnitude_search_inputs.load_inputs` | The one cohort loader: a v2 manifest is verified and streamed shard by shard into the inputs shape, a v1 whole-cohort record is bound by content hash. Consumers: `SearchTrials` (record, reconcile, freeze, `_validation`) and outer replay. Imports foundation, ops errors and `magnitude_search_shards`. |
| `magnitude_search_inputs.load_fit_inputs` | Store, manifest, expected `inputs_id`, evaluation events, horizons, feature columns and an optional explicit target column yield the fit child's projected `{features, training}` rows, streamed shard by shard from the `training` and `features` sections after the manifest hash check; any mismatch is `EXPERIMENT_IDENTITY_CONFLICT` (retryable store errors propagate; a projected row missing a requested column raises `KeyError`, which the child reports as unavailable). Default target remains `absolute_move_pct`; the closed IV layout requires `crush_pct_iv30`, bound before shard reads. Consumers: `magnitude_search_worker` and `distribution_worker` (fixed fit children, including the signed regression route), `DistributionTrials.read_admission` / `read_fit_context` (stored admission replay and fit context), and synthetic IV projection tests. |
| `magnitude_search_errors.artifact_failure` / `SearchArtifactError` | Artifact error plus caller-owned messages yields a redacted `OpsError` with identity/resource policy; the subtype identifies artifact-origin failures without parsing messages. Journal reference syntax and publication `UNSAFE_PATH` are identity conflicts; read-time `UNSAFE_PATH` after syntax admission is a retryable resource failure, with no attempt-retry authorization. Plan publication retains its resource policy. |
| `magnitude_search_trials.SearchTrials` | Verified plan/anchor, catalog/store and native repository; `seal(clock=...)`, `start(outer_year, inner_year, candidate_id)`, `record(..., forecasts=... or failure=Problem)` and `freeze()` persist immutable all-attempt evidence and selections from submitted forecasts. Candidate terminals are guarded here by stage and canonical `EXPERIMENT_VARIANT_FAILED` admission. A native-derived validation cohort independently binds terminal targets and the complete receipt to admitted preflight/cutoff/recipe; replay never reopens labels. This detects inconsistent journal evidence, not wholesale fabrication of all evidence. These methods never fit models. Regression `record` requires native execution accounting; legacy submissions remain supported. When native execution evidence exists, `record` checks completion status and the submitted forecast digest; terminal replay verifies the stored receipt and execution evidence. Legacy magnitude and closed IV requests retain all-horizon RMSE selection; IV does not admit the SIZE selection declaration. Requests with the validated blended-selection declaration use `magnitude_search_selection` for lead-1 per-event normalized RMSE/MAE/large-move scoring against inner-fold `history_mean`, pooled plus per-year reporting, score-first winner selection under the sealed tie rule, and band diagnostics. Native `execute` is described below. No outer evaluation or final authority. |
| `SearchTrials.execute` | One declared candidate/inner fold plus explicit CPU-time, wall-time and resident-memory (RSS watchdog) limits runs fresh native horizon fits in a fixed child. Immutable fit admission/completion counts and matrix/forecast digests feed the existing journal; completed replay launches nothing. Each native response verifies its execution receipt once, with fresh journal reads on every replay and exact caller limits checked. Fresh IV native input admission precedes its trial/outer claim: a refusal permits a later explicit admission call under the same durable job deadline. After a claim, resource/shared failures stay unfinished with no fit retry; magnitude/SIZE ordering is unchanged. No outer-evaluation or final-read authority is added. |
| `SearchTrials.reconcile` | The same trial and exact limits finish missing publication only from its immutable post-exit `execution-result` record. Verifies the original admission, fit markers, result and forecast bytes; never fits, reclaims a start or substitutes caller forecasts. Missing/incomplete results refuse. Existing validation is reused, otherwise native admission precedes label reads. Completed replay is read-only under both no-fit guards and reuses only evidence verified within that same call; separate calls recheck current durable evidence. Original source/plan identity still applies. |
| `magnitude_search_execution.validate_execution_limits` / `execution_limits` | Admit exactly three positive platform-representable integer limits without effects; the latter also selects the lowest currently allowed Linux CPU or refuses `RESOURCE_UNAVAILABLE`. Neither claims a trial or reserves host resources. |
| `magnitude_search_execution.run_fitted_trial` | An admitted cohort source (`manifest`, `inputs_id`, `store_root`), fold, horizons, recipe, resolved limits and a progress callback drive the fixed internal `magnitude_search_worker` child. Requires exactly the validated resource trio plus a non-Boolean integer `cpu_id` in `[0, 2**31 - 1)`; malformed limits refuse `INVALID_EXPERIMENT_SPEC` before input access or effects. Both no-fit guards apply; the child streams the manifest's shards and projects only consumed identity/numeric rows and qualified targets, with no input byte cap (child output stays capped at 16 MiB); bounded I/O and child resource limits constrain execution, and each fit marker awaits the callback before acknowledgement. Returns the child outcome; always reaps the child and removes scratch inputs. The worker is an internal protocol entrypoint, not a public caller API. Its closed regression route uses shared horizon fitting with explicit signed target/prediction columns and verified family diagnostics; the internal regression_forecasts adapter preserves numeric candidate versus infrastructure failure classification. Native IV trial/selected-outer execution reuses this same child and its existing containment. Its closed untimed result/fit-marker contract is separate from timed magnitude/SIZE evidence; signed replay rejects added timing fields rather than applying SIZE-only inner metrics. |
| `magnitude_fitted.fitted_forecasts` | Shared `research.horizon_fitted` runs fixed-nonnegative magnitude horizons; the wrapper preserves exact legacy error policy and evidence. Optional progress callbacks bracket each fit and include its elapsed seconds in the completion marker. Bounded execution opts into propagating resource/infrastructure errors. Existing callers retain their previous failure mapping. |
| `native_registration.prepare_native_registration` | A validated spec, repository, source root and holdout context produce `(NativeRegistration, normalized_spec)`; resolves one scope pin or verifies an explicit `SnapshotRef`, reads eligible metadata only, and writes nothing. SIZE's wrapper publishes its versioned CAS artifacts on its preflight path (register only reads them via the receipt). Optional `max_evidence_bytes` bounds admission rereads; omitted/None retains this low-level helper's prior policy. |
| `native_registration.valid_registration_read_budget` | Pure predicate shared by read/register/require, optional prepare/reserve bounds, RUNUP registration and CLI parsers: true only for built-in integers from 1 through `2**62 - 1`. Returns false for booleans, None, other types and out-of-range values; no coercion, I/O or exceptions. Entry boundaries own their existing typed refusal or argparse diagnostic. |
| `native_registration.register_native`, `read_native_registration`, `require_native_registration` | Require a finite built-in integer `max_evidence_bytes` in `[1, 2**62 - 1]` (default 16 MiB UTF-8); invalid/None refuses `INVALID_EXPERIMENT_SPEC` before preparation/I/O. Register bounds prepared bytes before publication/reservation; read and require bound catalog transfer/reference size before each registration object load, including require's admission and final existence recheck. Binding overflow refuses nonretryable `RESOURCE_LIMIT_EXCEEDED` with `registration_bytes`/`max_registration_bytes`; oversized catalog evidence, corruption/mismatch remain `EXPERIMENT_IDENTITY_CONFLICT`, absence R1. Reads are write-free; raw storage errors propagate. Preparation allocation is not capped. Existing oversized bindings require an explicit finite override for each public call; seals are not rewritten. |
| `native_registration.native_registration_exists` | An expected `NativeRegistration` gives false when absent, true for exact verified catalog/object evidence, or `EXPERIMENT_IDENTITY_CONFLICT`; read-only. Optional `max_evidence_bytes` bounds stored catalog/object JSON through the shared ops verifier; registration reference overflow propagates `RESOURCE_LIMIT_EXCEEDED`. Default None preserves legacy policy; v1.8 artifact reads still default to 16 MiB. |
| `native_registration.verify_native_registration` | Catalog/store and a `NativeRegistration` verify stored admission, returning None without writes or current-request revalidation. Wrong type, absent/conflicting registration or malformed/oversized catalog evidence refuses `EXPERIMENT_IDENTITY_CONFLICT`; optional `max_evidence_bytes` forwards the bound and registration reference overflow propagates `RESOURCE_LIMIT_EXCEEDED`. Default None preserves legacy limits; v1.8 artifact reads still default to 16 MiB. Foundation `ArtifactError` is converted to `EXPERIMENT_IDENTITY_CONFLICT`; raw `OSError`/`sqlite3.Error` propagate. |
| `native_registration.reserve_native_registration` | Accepts the matching prepared registration/spec pair from the preparer. v1.8 checks the requested spec hash, canonical resolved execution plan and derived run ID before publishing/reserving; requested IV runners also enforce IV policy, refusing legacy wire. Legacy non-IV reservations retain the matching-pair precondition. Read-side spec-hash checks cover every format; v1.8 adds plan checks. Conflicts refuse R6; sweep seals apply. Optional `max_evidence_bytes` bounds prepared binding/catalog bytes before publication and both stored checks; invalid explicit budgets refuse R1, binding overflow `RESOURCE_LIMIT_EXCEEDED` with byte details, catalog overflow R6. Default None selects 16 MiB for v1.8 and preserves legacy low-level compatibility; public register cannot select None. Exact replay is idempotent. Publication may leave an unreferenced complete object if reservation fails. |
| `native_registration.read_native_gate_sweep` | Catalog/experiment ID yields stored text or None for absence. SQL atomically caps returned bytes at 16 MiB (32 MiB for UTF-16 catalogs), then decoding enforces 16 MiB UTF-8; wrong type, invalid encoding or oversize gives `EXPERIMENT_IDENTITY_CONFLICT`. Preparation, sealing and reservation share it; SQLite internals/decoded-object overhead are not capped. |
| `native_registration.decode_native_gate_sweep` | Roster JSON text yields an object after a 16 MiB UTF-8 cap; malformed/oversized stored rows refuse `EXPERIMENT_IDENTITY_CONFLICT`. The new-seal writer requests `INVALID_EXPERIMENT_SPEC` before insertion. No writes or identity normalization. |
| `native_gate_worker.read_native_staged_input` | A path yields bounded bytes from a no-follow regular-file descriptor; malformed files refuse `INVALID_EXPERIMENT_SPEC` and I/O errors propagate to the caller's typed boundary. |
| `native_gate_worker.admit_native_gate_inputs` | Staged parameters/root, read-only catalog and store yield `(spec, registration)` only after exact identity, source and environment admission. No evaluation or writes; this does not replace supervisor launch verification. |
| `native_gate_worker.write_native_gate_receipt` | A destination and document install complete canonical bytes create-only; existing destinations survive. Serialization/I/O errors propagate; only private temporary names are cleaned. |
| `native_gate_worker.native_gate_data_failure` | A `DataError` yields a redacted `OpsError` for pricing/evaluation: existing ops codes retain their policy; data-only codes map by registered category/retryability, retaining the original code only in private details. |
| `v2_gate_sweep.register_sweep` | Catalog connection/store/repository, closed roster, source root, holdout month and optional scope/event IDs yield the sealed roster hash. Captures one common pin, seals immutable evidence and resumes matching arm reservations; no jobs or scientific outcomes. The complete new roster, containing every binding, is capped at 16 MiB UTF-8 before sealing (`INVALID_EXPERIMENT_SPEC`); per-arm stored checks/reservation retain their low-level None policy. |
| `v2_gate_sweep.submit_sweep` | The same inputs require the existing exact seal and complete registrations; stages bound inputs and atomically returns independent job submission receipts, replaying their IDs. Does not start the supervisor or collect/record results; partial staging artifacts may precede a submission refusal. Optional `max_evidence_bytes` forwards a collector-selected bound to stored registration verification; default None leaves existing callers unchanged. Optional `max_failure_bytes=None` and `receipt_decode_failure_code=None` validate receipt policy before staging and forward it to `submit_graph`. Omitted/None failure budget means 8 MiB; historical recovery can explicitly select a larger finite budget. Collection supplies fixed 1 MiB/R6; default queue/resource/progress decoder exceptions remain unchanged. |
| `native_sweep_collection.collect_sweep` | The same sealed inputs plus exactly one smoke/ledger mode yield an index and terminal artifact reference (otherwise None). Existing nonregular ledger entries refuse `INVALID_EXPERIMENT_SPEC`; absent destinations/parents remain valid. The no-follow leaf metadata check is preflight, not replacement-race protection; raw metadata I/O remains retryable. Requires an existing directory for `code_root` (`INVALID_EXPERIMENT_SPEC` otherwise); root-stat I/O remains retryable. Rechecks the import-time installed-source snapshot and caller coordinator entry files before submission. Recognized propagated source-read I/O interruptions are retryable `RESOURCE_UNAVAILABLE`; other unverifiable-source failures refuse R6, including a failed import baseline or known installed drift. Verifies exact attempts and bounded failure/result/native evidence bytes; recorded mode reconciles native outcomes/CSV/report exports, smoke only sweep artifacts. Identity/raw constraint conflicts refuse R6; raw boundary I/O is retryable `RESOURCE_UNAVAILABLE`. Delegated APIs retain their own error policies, including unchanged foundation `ArtifactError` from direct collector-owned intent/smoke-report/index publication (the CLI preserves its code); unexpected programming errors reaching the collector boundary propagate. |
| `native_outcomes.publish_native_outcome`, `replay_native_outcome`, `export_native_report` | Existing native publication/reconciliation APIs accept optional `max_evidence_bytes` for catalog evidence and registration/outcome/completion JSON reads and matching writes. Default None preserves existing caller behavior; collection opts into 16 MiB. Reports are verified at their registered size. With the opt-in bound, existing REPORT.md comparisons open a no-follow regular descriptor, reject sizes above the expected report and read at most its byte length plus one; mismatches refuse R6, storage I/O remains retryable. This is a comparison bound, not the JSON size ceiling for reports. Existing native policy maps structural KeyError/TypeError/ValueError to R6 and RuntimeError to retryable `RESOURCE_UNAVAILABLE`; the collector preserves those delegated refusals. |
| `v2_gate_collect.run_sweep` | Collection inputs and a positive finite timeout observe submitted jobs until terminal/deadline, then collect. Returns the same index shape; never owns workers, retries jobs or stops the supervisor. Observer I/O/non-constraint SQLite failures are retryable `RESOURCE_UNAVAILABLE`; integrity constraints or malformed stored receipts refuse R6 (malformed stored job failures retain `INTEGRITY_FAILED`, while collection's explicit 1 MiB size ceiling refuses R6). Library/CLI timeout defaults are 3600 seconds. |
| `v2_gate_collect.main` | CLI argument list selects collect/run. Non-sweep purpose refuses `HOLDOUT_ACCESS_DENIED`; missing/conflicting mode refuses `INVALID_EXPERIMENT_SPEC`, before opening inputs/catalog. Prints sorted index or typed refusal JSON: returns 0 for complete success, 2 for incomplete results/handled refusals; unexpected programming errors propagate. Requires an existing migrated catalog; missing/nonregular catalog admission refuses `INVALID_EXPERIMENT_SPEC`, other stat errors and raw SQLite failures reaching the CLI remain `RESOURCE_UNAVAILABLE` (the stat check is not race-proof). Rejected roster path/access or bounded-JSON admission refuses non-retryable `INVALID_EXPERIMENT_SPEC`; I/O outside that admission policy remains retryable `RESOURCE_UNAVAILABLE`. Detailed error classifications are covered by the collection boundary tests. Artifact/data refusals retain their original code. |
| `fair_value_pricer.american_put` / `european_call` | Broadcastable spot, strike, years, volatility and rate give unclamped, zero-dividend values. NaN (no value): invalid spot, strike or years; unexpired with invalid volatility or rate; put-tree probability outside (0,1). Expired: intrinsic. Only puts floor positive volatility (0.01). Pure, NumPy only; the zero-dividend reference, whose helpers `fair_value_carry` reuses. |
| `fair_value_carry.carry_rate` / `dividend` / `value` | `carry_rate`: carry `b` from decimal `borrow30` (to 30 days) and `borrow2yr` (at 730), linear between, flat beyond; one non-finite uses the other, both give `b` = rate, flagged. `dividend`: design section 4's case table gives the applied amount and the fallback and applied flags. `value`: a call with no dividend and `b` >= rate >= 0 is European with carry `b`; every put and other call is a 200-step American tree, escrowed for the dividend, with vol floored at 0.01. NaN: `fair_value_pricer`'s invalid inputs, non-finite `b` on unexpired rows, or a tree probability outside (0,1). Expired: intrinsic. Pure, NumPy only; called by `fair_value_legs`. |
| `fair_value_legs.leg_values` | Whole listed expiries (`ticker`, `obs_date`, `expiry`, `strike`, `right`, `bid`, `ask`, `iv`, `spot`, `quote_repaired`, decimal `rate`, decimal `borrow30` and `borrow2yr`, `divAmt`, `divDate`; the output adds `b`, `carry_fallback`, `dividend_fallback`, `dividend_applied`, which are NaN and false unless the row has a rate, a priceable quote, a positive spot and time left) and a decimal `smvVol` table give one row per quote: `status` (`ok`, `unpriceable`, `rate_unknown`, `no_fair_value`), clamped `V`, `vol`, `source` (`smvvol`, `smile`, `intrinsic`; null when expiry or `obs_date` is missing), `rate`, `clamp_side`, effective quote. `vol` is the input vol before the 0.01 floor (puts and tree calls); it is NaN on non-`ok` and expiry-day rows. Public helpers: `effective_quote` (repaired-quote bounds), `fit_smile` (weighted quadratic, or None), `smile_vol` (edge value held), `float_array` (nulls to NaN) and `FairValueRefusal` (`code`, `details.reason`). Missing columns, duplicate quote or vol keys, a `right` outside `C`/`P`, or a null or non-boolean `quote_repaired` raise `FairValueRefusal`. Snapshot binding, unit and rate rules and chunking are the caller's. Called by `fair_value_fills.leg_fills` (fill model F). |
| `fair_value_fills.leg_fills` / `structure_entry` / `structure_exit` / `return_on_debit` | `leg_values` inputs plus `open_interest`, `bid_size`, `ask_size` give the leg table with spread, thin terms (0, 0.5, 1) and unknown flags, concession, fills and the `unknown0`, `unknown1`, `midfloor` sensitivities. Concession is set wherever the quote is priceable; fills only on `ok` rows. Entry and exit take one leg-table row per resolved leg with opening `side` and positive `qty`. Entry returns the debits, spread sum, per-leg flags and `enter`, `skip` (guard reason) or `undetermined`; the guard runs only here and reads the base fills, and sensitivity debits are also returned on a skip. Exit takes exit-date rows and returns unclipped proceeds or `unpriceable`, with `exit_fair_mid`, `exit_negative` and per-leg flags. `return_on_debit` expects the `debit_F` of an `enter` result. Missing columns (`column_missing`), or `leg_invalid` (no legs, a `side` other than `buy`/`sell`, a `qty` that is not finite and positive, or an unknown `status`), raise `FairValueRefusal` (`EXPERIMENT_IDENTITY_CONFLICT`). `fair_value_run` times `leg_fills` and `size_width_f_quotes` calls it; `size_width_f_fills` calls the structure functions; `fair_value_apply` calls `leg_fills` and `structure_entry` and reuses F's leg checks, leg flags, proceeds and array helpers (fill model F; [contract](ARCHITECTURE.md#fill-model-f)). |
| `fair_value_inputs.bind_quotes` / `load_tables` / `attach_vol` / `lookup_inputs` / `lookup_rate` / `usable_quote` / `entry_coverage` | Snapshot-id binding (row origin unverified), hash-pinned smoothed-vol and rate tables (same-run unverified) with required unit scales and two rate-rule options (the rates table also carries borrow and dividend columns; the manifest must label borrow `percent` and `divAmt` `dollars_per_share`, else `input_unit`; borrow is divided by 100, and outside [-1.00, 0.20] it is missing and counted in the load log; `annIdiv`, `annActDiv`, `assetType` are diagnostics only; `lookup_inputs` returns the rate and these columns from one selected row), and entry input coverage (rows bound; one stdout emit, before outcomes). Failures raise this module's own `FairValueRefusal` with `details.reason`. `fair_value_run` calls `bind_quotes`, `load_tables` and `lookup_inputs`, and `size_width_f_quotes` calls them too; `entry_coverage` has no caller yet (fill model F; [contract](ARCHITECTURE.md#fill-model-f)). |
| `fair_value_run.fvf_id` / `require_fvf_id` / `requested_expiries` / `run_smoke` / `main` | `fvf_id` hashes the five F source files and `MIN_MEANINGFUL_COST` (not this runner); a different expected id refuses `fvf_id_mismatch`. `python3 -m experiments.fair_value_run` is the pricing smoke: a manual CLI with no production caller. Inputs: `--legs` CSV (`structure_id`, `ticker`, `entry_date`, `exit_date`, `expiry`; other columns ignored); `--quotes-dir` with one `<year>Q<n>.parquet` per quarter, taken by the caller from its pinned snapshot, with every listed row of each requested expiry; `--tables-root`, `--pins` (JSON `manifest_sha256`, `files`), `--snapshot-id`, `--expected-snapshot-id`, `--vol-scale`, `--rate-scale`, `--max-rss-mb`; optional `--expected-fvf-id`; default rate rules. Pins are capped at 1 MiB and legs at 1 GiB. `--max-rss-mb` also caps each load's table budget and each quote file: its size, then an estimate from its footer (the larger of all columns' uncompressed size and 128 bytes a row) before only the needed columns are decoded. It prices each entry-date and exit-date expiry once, by quarter, in whole-expiry batches, loading only the months those dates need. stdout is one JSON line of counts, `load_s`, `price_s` and per-quarter `peak_rss_mb` (Linux `/proc`); progress goes to stderr. A requested expiry with no rows counts in `expiries_missing`. It stores nothing and does not evaluate or time structures ([remainder](https://github.com/yshewchuk/investment-validation/issues/2944)). Refusals print one JSON line and exit 2: `fvf_id_mismatch`, `legs_invalid`, `quotes_file_absent`, `table_absent`, `rss_limit`, `pins_invalid` (wrong shape), `input_too_large` (`RESOURCE_LIMIT_EXCEEDED`), those of `fair_value_inputs` and `fair_value_legs`, and `rss_over_limit` (`RESOURCE_LIMIT_EXCEEDED`, checked after each load and batch; this check is not a hard limit, so run it under the caller's own `bounded_run`, which the CLI does not apply). From `main`, any other `ValueError`, `OSError` or Arrow error (unreadable or malformed pins, legs or quote file) is `input_unreadable`, with the error in `details.error`; `run_smoke` raises it unchanged. |
| `fair_value_fit.price_fills` / `run_fit` / `main` | Slice F6a of [section 9](../guides/fair_value_fill_design.md), a manual CLI with no production caller (`python3 -m experiments.fair_value_fit --fills F --out-dir D`; `D` must not exist, its parent must). **User decisions 2026-11-27**, recorded in section 9: B1, `V` is priced at the matched quote snapshot's own `spot` and clamped to its quote, and only fills within 60 minutes of the snapshot (either side, 60 included: supervisor's judgement) are used; B2, fitted base and spread give a new constants id, with a named spread sensitivity variant (next row). 1b, observed fills are in **price space**, `x = (price - mid)/half_spread` for a buy and `(mid - price)/half_spread` for a sell on the effective quote (+1 is the side hit; `v` is `V` likewise), and the fit minimises the mean `|actual x - predicted x|`; observed `c` is dropped because `V`, built from the prior day's `smvVol`, clamps to the quote edge on 45% of near-close fills, which makes `c` unstable. The fitted model is mid-anchored (next row), so `v` enters only the current-F residuals. The fills file is private: never commit it. CSV, one row per fill, empty = null, all columns required (extras ignored). Never null: `fill_time`, `snapshot_time` (ISO 8601 with a UTC offset), `ticker`, `expiry`, `strike`, `right` (`C`/`P`), `side` (`buy`/`sell`), `qty` (not used as a weight), `price` (per share), `quote_repaired` (`true`/`false`). Nullable: the snapshot's `bid`, `ask`, `bid_size`, `ask_size`, `open_interest`, `spot`; `vol_date`, `smvVol`; `rates_date`, `iRate5wk`, `iRateLt`, `borrow30`, `borrow2yr`, `divAmt` (dollars per share), `divDate`. Vols, rates and borrow are annualised decimals; dates are `YYYY-MM-DD`. The order date is the New York date of `fill_time`; `vol_date` and `rates_date` are the caller's latest end of day before it (that they are the latest is not checked). Section 4's rate interpolation, fallbacks and day counts run from the order date; a `rates_date` over 7 days old gives no rate; out-of-bounds rate or borrow cells are missing and counted. There is no smile fallback. Whole-file refusals, in order: `out_dir_exists`; `input_too_large` (over 16 MiB, `RESOURCE_LIMIT_EXCEEDED`); `fills_unreadable`; `column_missing`; `fills_empty`; `value_invalid` (also an expiry before the order date); `not_causal` (`vol_date` or `rates_date` not before the order date, or values without their date); `vol_unit` (median positive `smvVol` outside (0.05, 5)). `main` reports other read or write errors as `input_unreadable`; refusals print one JSON line and exit 2, and name only reasons, columns, counts and exception types. Each fill then counts under the first of `outside_window`, `unpriceable`, `rate_unknown`, `no_fair_value`, `zero_half_spread` (effective half-spread at most 1e-9), else `used` (`V` at a quote edge is used), grouped `unflagged`, `size_only` (side hit), `oi_only`, `both`, `unknown`. `price_fills` takes the file path and returns `(used rows, receipt)`, the rows having `x`, `v`, `spread_term`, `thin_size`, `thin_oi`, `group`, effective `mid` and `half_spread`, stored `bid` and `ask`, `order`; `run_fit` stores `constants.json` and `fit_receipt.json` (both or neither on a process failure; no `fsync`). The receipt has `input_sha256` (the bytes parsed), `base_fvf_id`, `fit_source_sha256`, `window_minutes`, `counts`, first and last used order date, and, described in the next row, `constants_id`, `constants_sha256`, `constants_source_sha256`, `solve_source_sha256`, `fit` and `residuals`. Progress goes to stderr. It is not in `fvf_id` and changes no F constant. |
| `fair_value_solve.solve` / `fair_value_constants.constants_document` | Slice F6b of section 9, run by `run_fit`. **Model A, mid-anchored** (user decision 2026-11-27, which replaces section 9's fair-value-anchored fit): `c = min(1, base + spread*spread_term + thin_size_w*thin_size + thin_oi_w*thin_oi)` and `x_pred = c`, so a predicted buy is `mid + c*half_spread` and a sell `mid - c*half_spread`. No fair value, minimum concession or tick rule enters the prediction. The fills used are still the previous row's, so one counted there as `rate_unknown` or `no_fair_value` is excluded. Loss is the mean `\|x - x_pred\|`, on a deterministic grid of 0.00 to 1.00 in 0.01 steps; losses within 1e-9 tie. Base and spread are fitted on `unflagged` (ties: largest sum, then largest base; this order is the owner's judgement); under 100 fills both keep F's current values (section 9). Then, with base and spread fixed (supervisor's judgement), each thin penalty minimises the same loss on `size_only` or `oi_only` (ties: larger); under 30 fills it keeps the current value. No new refusals. `constants.json` holds `anchor` (`mid`), `constants` (the four constants and F's unchanged ones), `sensitivity_variants` and `constants_id`, the SHA-256 of the canonical JSON (sorted keys, no spaces) of the other three. The one variant is `spread050` (user: only `C_SPREAD` changes, to 0.50; same id). It holds a constant whether fitted or kept; `fit` in the receipt says which. The receipt (written last) adds `constants_id`, `constants_sha256` (the file's bytes), `constants_source_sha256`, `solve_source_sha256`, `fit` (per block `n`, `fitted`, `loss` at the final constants, null when `n` is 0, and `tie_count`, null if kept) and `residuals` (`n`, `mean`, `median`, `mean_abs`, `p10`, `p90`, null when empty; `fitted` is `x - x_pred` for all five groups; `current_unflagged` is `x - min(1, v + c(1 - v))` under current F, which is anchored at `V`). F's fill code does not use these constants; `fair_value_apply` (next row) applies them. Multiplier for spread orders without leg prices: not built. |
| `fair_value_apply.load_constants` / `leg_fills` / `structure_entry` / `structure_exit` | [F6c](https://github.com/yshewchuk/investment-validation/issues/3104) part 2: applies model A. Consumed by `size_width_a_fills`; outside `fvf_id`; stores nothing. `load_constants(document, expected_id, variant)` refuses, in order: `constants_invalid` (not a dict; a fitted value missing, bool, negative or non-finite; anything but `constants_id` differing from the document rebuilt from those four), `constants_id_mismatch` (rebuilt id, pin and document id must be equal), `variant_unknown`. `variant` is `primary` or `spread050` (replaces only `C_SPREAD`). `leg_fills(quotes, vol_table, document, expected_id, variant)` loads before pricing and returns F's leg table with model A `c` and fills on the effective quote (buy `mid + c*half_spread`, sell `mid - c*half_spread`, no `V`; fills NaN off `ok` rows), F's thin flags and `unknown0`/`unknown1`; `midfloor` equals the base because `c >= 0`; it adds `constants_id` and `variant` columns. `structure_entry(legs)` is F's, with `fill_over_fair` replaced by `fill_over_mid` (`debit - debit_mid > 0.25*debit_mid`; the guard is the supervisor's judgement). It does not check the pin. In F's `EntryResult`/`ExitResult`, `debit_F` and `proceeds_F` hold model A values. `structure_exit(legs, document, expected_id, variant)` refuses, in order: the load refusals, F's leg checks, `legs_unbound` (a binding column missing or null), `legs_constants_mismatch` (any row differs from the arguments). Fallback legs take model A fills and keep `exit_fair_mid`. All refusals are `FairValueRefusal` (`EXPERIMENT_IDENTITY_CONFLICT`), with no partial output. `leg_fills` logs pin, variant and row count to stderr. The binding (#3104 choice B) is the next row. |
| `size_width_a_fills` (`load`, `ModelA`, `AFills`) | EXP-189 Amendment 2, consumed by `size_width_f_select` (EXP-191's `size_mw_prepare` hashes its `SOURCE_FILES`): model A behind the F seam; `debit_F`/`proceeds_F` and the F view then hold model A values. `load(constants_id, variant)` reads `EXP-189_short_vol_width_tuning/model_a_constants.json` (committed by the spec slice; 64 KiB cap) before any quote and refuses `constants_unreadable`, `input_too_large`, then `fair_value_apply.load_constants`' reasons. `size_width_f_quotes.FQuotes(model=)` prices with it and keeps `constants_id` and `variant` on every leg row, unlisted exits included. Entry and exit refuse `legs_unbound` or `legs_constants_mismatch` unless every row carries the pinned pair. The A guard is counted `f_fill_over_mid` (`size_width_f_fills.SKIP_REASONS`). A runs add `constants_id` and `variant` to the `legs_`/`taken_` report inputs, and `exit_value_at_eff_mid` to `taken_`. The report stage accepts an A out-dir (`size_width_f_views` below). |
| `size_width_f_quotes.ladder_rows` / `FQuotes` | EXP-189 Amendment 1 quote adapter for F; `size_width_f_fills.FFills` calls `legs`, `size_width_f_store` calls `table` and `leg_key` and reads `coverage`, `size_width_workers` (#3499) calls `table` and `has_exit` (whether the current chunk's exit table is built, or a restored month holds its exit coverage) and subclasses `FQuotes` for its workers, and `size_width_f_select.open_run` constructs it. The caller injects `read_quotes`, which must return every listed row of each requested expiry from the pinned snapshot (`size_width_f_chains` is that reader). `admit_inputs`, shared with `size_width_f_select.open_run`, refuses a non-callable reader (`f_quotes_invalid`) and malformed pins, including an empty `files` mapping or a non-string entry (`pins_invalid`); a malformed plan, or a chunk event absent from it, refuses `plan_invalid`, both before quotes are read. A `read_quotes` result over `MAX_QUOTE_ROWS` rows (per chunk side) refuses `input_too_large` (`RESOURCE_LIMIT_EXCEEDED`) before any further processing; it does not bound the reader's own memory. A result lacking a `QUOTE_COLUMNS` column refuses `required_column` before its rows are used. `FQuotes` prices in whole-expiry batches (`fair_value_run.BATCH_ROWS`) and logs each at INFO; EXP-189 `run.py` configures INFO logging to stderr, and a library caller configures its own. `open_run` gives one private copy of the pins to the table loads and the receipt. `ladder_rows` keeps, for a repeated quote key, the row the ladder keeps (entry or exit ranking), stored values unchanged; drops are counted per side. `FQuotes.table` builds one F leg table per quarter chunk and side, once per run: a built table goes to scratch (`size_width_spool`), only the current chunk's tables stay in memory, and a rebuilt chunk with the same events and expiries (a later fake draw, the fallback pass) reloads them without reading quotes again (A1.7 R2). A build loads only that side's pinned table months (an unpinned one is `table_absent`) with `load_tables`; the entry side reads no exit-date quotes. `FQuotes.legs` returns one row per resolved leg, in order (the caller adds `side` and `qty`, and passes only traded legs to F). A stored bid or ask that differs from a value the chunk did not blank is `f_quote_mismatch`; so is a leg with no row, except an exit contract whose chunk quotes are both blank, which is returned as `unpriceable`. It passes `fair_value_inputs.lookup_inputs` (F7 carry and dividend) to `fair_value_fills`; it does not check `fvf_id`. |
| `size_width_f_chains.option_chain_reader` / `build_f_quotes` | EXP-189 Amendment 1 `option_chains` reader. `build_f_quotes` is the `run.py --f-quotes experiments.size_width_f_chains:build_f_quotes` factory (its only caller). It reads only the snapshot that `--sources-config` pins (`snapshot_id`, which it returns; `catalog` and `store_root` come from the same file), with no substitute. Each read scans the requested years in manifest partition order, pushes the ticker and `obs_date` sets into the scan, and narrows every batch to the requested (ticker, `obs_date`, `expiry`). `--f-max-object-bytes` (default 768 MiB, shared with the Y0 chain cap) bounds each scanned fragment's file bytes and uncompressed row-group bytes before decoding, not the returned frame. Largest measured (generation 106, partition 2026): 466.7 MiB file, 519.2 MiB uncompressed. Refusals, in order: a cap below 1 (`QUERY_NOT_BOUNDED`); the sources adapter's config, catalog, snapshot-size and `snapshot_missing` refusals; a table absent from the snapshot (`CONTRACT_MISMATCH`); a contract lacking a `QUOTE_COLUMNS` column (`required_column`). During a read, an over-cap fragment is `RESOURCE_LIMIT_EXCEEDED` (`decode_cap_exceeded`) and no partial frame is returned. It writes nothing; the F inputs receipts bind the snapshot id, not the cap. Each read logs a start line (expiry and ticker counts, partitions, cap, RSS) and an end line (rows, elapsed, RSS) to stderr; the shared scan logs progress in between. |
| `size_width_f_fills.FFills` / `ENTRY_REASONS` / `EXIT_FLAGS` | EXP-189 Amendment 1 fill model F as a `size_width_fills.Fills` object; plugged in as `size_width_pricing.load(fills=FFills(quotes))` by `size_width_f_select.open_run`, read by `size_width_f_rows` (`entry_result` / `exit_result` / `exit_value_at_v`; `SKIP_REASONS` by `size_width_f_counts` and `size_width_f_report_counts`, `ENTRY_REASONS` by `size_width_f_report_counts` and `size_width_report`; `quotes` and `was_priced` by `size_width_f_store`; `size_quantile_stage_b_entry` calls `entry` on the model A subclass and reads `quotes.coverage`). `quotes` supplies F's leg rows (`FQuotes.legs`). Entry returns `debit_F` at any alpha with today's stored-quote relative spread, `None` when `size_pnl_shortvol.entry` refuses (`entry_quote_unusable`), or a `Skip` named in `ENTRY_REASONS`: leg statuses first (`f_unpriceable`, `f_rate_unknown`, `f_no_fair_value`), then F's guard (`f_not_a_debit`, `f_fill_over_fair`, `f_spread_over_debit`). Exit returns `proceeds_F`, negative kept, with the `exit_fair_mid` and `exit_negative` flag columns; an F-`unpriceable` leg gives 0.0 and the row's rung becomes `exit_unquoted_worst_case`. Only positive-quantity legs go to F. `entry_result` / `exit_result` give F's full results (debits, sensitivities, leg flags). Results are kept per chunk. |
| `size_width_spool` (`Spool`, `Months`) | EXP-189 #3467: `size_width_driver`'s inner stage writes its quarter chunks and months once (`Months`) and every pass re-reads one quarter at a time; `FQuotes` keeps its leg tables in a `Spool`. Each is one anonymous temporary file under `TMPDIR` (unlinked at creation, so success, failure and a kill leave nothing); it needs disk comparable to the memory it replaces, and a memory-backed `TMPDIR` saves nothing. A write or read failure refuses `RESOURCE_UNAVAILABLE` (`scratch_unavailable`), so no stage summary is written. Receipts and outputs are unchanged. |
| `size_width_history` (`FrameLog`, `RecordLog`, `window_start`) | EXP-189 #3472; callers `size_width_sweep` (scored, taken, declined frames), `size_width_deviation` (T8 rows), `size_width_fallback` (trials), `size_width_resume` (#3473: reads and replays a sweep's logs, `RecordLog.spooled`/`rows_from`); each sweep's histories are in its own anonymous scratch file; the decision reads only the trailing `WINDOW_MONTHS`; scratch failure refuses `RESOURCE_UNAVAILABLE` `scratch_unavailable`. |
| `size_width_workers.scored` | EXP-189 #3468; consumed by `size_width_driver`'s inner pricing pass and by `size_width_flex.inner` (month simulate and fallback frames in the pool; the parent's loaded bands are shipped, workers read no receipt; decisions, trials order, F store flush serial; direct `flex.inner(parallel=)`, with workers over 1, refuses before any sweep or receipt read: bad settings, then `workers_pool` without `pool_for`, then `workers_pricing`). With workers over 1, `scored` itself refuses `workers_pricing` before scratch (a pricing workers cannot rebuild). `run.py --workers N` (default 1; with `--worker-memory-bytes` and `--memory-cap-bytes`, admitted by `worker_pool.ordered_map` in `size_width_driver.run` before its smoke scope, F open, loads and writes; the outer stage refuses) simulates and scores months in the pool; decisions, histories and writes stay serial. Same bytes for any N. A month whose task raises in a worker is recomputed in the parent (a dead worker or initializer failure refuses instead). Payloads are a scratch directory under `TMPDIR`, removed on exit but not after a kill (`scratch_unavailable`; over `MAX_PAYLOAD_BYTES`, `payload_too_large`). Worker memory is admission only. |
| `size_width_resume.Checkpoint`, `Units` | EXP-189 #3473; consumed by `size_width_driver._inner` (`Units` through `size_width_fake.run_fake(checkpoint=)`). A rerun of the inner stage in the same out-dir skips the pricing-pass months already committed under `resume/inner_pricing/` (F and A runs are checkpointed too: their state also holds the month's report-input part metadata, exit-flag counts and exit coverage; a restored month whose published part is missing or altered refuses `resume_state_invalid`; width_flex always recomputes, #3572). Calibrated fake draws and their anchor are units under `resume/inner_fake/` (`draw_NNNN`, `anchor`), committed by the parent in order and holding scores, A1.4 counts and F exit coverage; a changed fake model, simulation draw count or counting flag refuses `resume_binding_changed`, and the committed receipts must be those of the first units. A state file without its receipt (a stop before the commit) is not committed: it is recomputed and replaced. Without a calibrated fake the anchor recomputes. Each month is a pickled state file, bound by sha256 to its receipt (trusted like the out-dir), kept after success. Refusals: `resume_binding_changed` (inputs, scope, code or month key differ) and `resume_state_invalid` (gap, truncated, altered or symlinked state, or a missing or altered published part; EXPERIMENT_IDENTITY_CONFLICT; an unreadable commit receipt is `tuning_receipt_unreadable`), and `resume_state_unwritable` (RESOURCE_UNAVAILABLE). A source file in the code hash that is symlinked, not regular or over `MAX_SOURCE_BYTES` refuses `resume_source_invalid`. A changed inputs receipt refuses first (`inputs_receipt_changed`). |
| `size_width_workers.swept` / `admit` | EXP-189 #3499; consumed only by `size_width_fake.run_fake` (`parallel`, `on_counts`), which `size_width_driver` gives the same `--workers` settings. Each fake draw is one whole sweep in one task (draws share no state; its months stay serial); the parent takes results and A1.4 counts in draw order and writes `tuning_C` after all draws. `run_fake` admits the settings before anything and refuses `on_sweep` with workers over 1 (`workers_on_sweep`); a pricing workers cannot rebuild refuses `workers_pricing` before scratch. F workers get only the quote tables the parent has already built; a draw that fails in a worker, for that or any task error (scratch included), is recomputed in the parent (a dead worker or initializer failure refuses `RESOURCE_UNAVAILABLE`). Same bytes for any N. With `run_fake(anchor=True)` the anchor follows the draws at any N; its result and A1.4 counts are taken only after `tuning_C` is written. The outer stage's fallback pass stays serial. |
| `size_width_f_report_inputs` (`carried_matches`, `exit_flag_counts`, `leg_counts`, `merge_counts`, `publish`, `write`) | EXP-189 Amendment 1 W7c3: summable report-input counts and the hash-bound writer. `size_width_f_quotes` counts each priced quote row; `size_width_f_store` publishes and checks restored parts (`carried_matches`); `size_quantile_stage_b_entry` calls `merge_counts` for its entry coverage. The receipt lists every table's hash, rows and bytes, with totals. Schema and refusals: module docstring. |
| `size_width_f_store` (`open_store`, `Store`) | W7c3 part b. In an F run, `size_width_driver` (and, under model A, EXP-191's `size_mw_inner` and `size_mw_outer`) opens one per stage, prints entry coverage before the sweep prices any exit, and writes the receipt before the stage summary; the main and fallback sweeps feed it. It writes one `legs_` part per flushed month, plus `taken_` (one row per `arm`, `event_id`, `structure`, `k`; the last three are the key into the legs), `coverage` and `exit_flags`. Legs are stored raw: entry rows for grid-`k` candidates F priced, entry and exit rows for taken trades; anchor and fake draws are not stored. A leg can repeat identically across the main and fallback parts, so a reader must dedupe on (`event_id`, `structure`, `k`, `point`, `right`, `strike`, `side`). `smvVol` is the table's value; `vol` is the one F used (the smile when `source` is `smile`; no smile is fitted on `smvvol` expiries). `size_width_diag` reads the `taken_` parts; nothing reads the others yet. `sweep_counts(sweep, windows)` (one sweep's A1.4 counts, called by `size_width_fake` per draw) and `Store.add_counts(arm, frame)` (passed by `size_width_driver` as `on_counts`) are the two halves of `count_sweep`. |
| `size_width_driver.run` windows | Both stages follow the hash-checked spec's `windows` block (`spec_not_preregistered`, `windows_invalid`, before the bounded check). An F stage whose plan needs an unpinned table (`size_width_f_quotes.require_pins`, paths from `table_paths`) refuses `table_absent` before any quote read or write. It consumes `size_pnl_inputs.selection_binding` and `experiment_windows`; the other importers of `experiment_windows` are `size_width_tuning`, `size_width_fake`, `size_width_flex`, `size_width_f_store`, `size_pnl_driver`, `size_pnl_synthetic`, `size_pnl_assemble`, `size_mw_arms`, `size_quantile_{arm_tables,arm_verdict,calibration,reported,stage_a}` `size_width_report`, `size_width_diag` and the EXP-188 and EXP-189 `run.py` files. |
| `size_width_f_select` (`fill_model`, `open_run`, `check_report`, `FInputs`) | EXP-189 selection of model F (Amendment 1) or A (Amendment 2), consumed by `size_width_prereg` (adds the receipt's `fill_model`), `size_width_driver.run` and `size_quantile_stage_b_fills.open_fill_stage` (`open_run`), EXP-189 `run.py` and EXP-191's `size_mw_prereg` (`fill_model`), `size_mw_inner` and `size_mw_outer` (`open_run`) and `run.py` (`FInputs`). A lone `amendments[]` entry carrying `fill_model` selects its id; two are allowed only as F then A in order, selecting A; none means current marks. An A `fill_model` also needs `constants_id`. `run.py --fill-variant` (`primary` default, or `spread050`) needs the F inputs; with F it refuses `fill_variant_unexpected`. An A binding adds `constants_id`, `variant` and `model_a_source_sha256`; `constants_file_sha256` is a top-level inputs-receipt key per stage, outside `inputs_hash` (a reformat between stages is recorded, not refused). They are added after `carry_dividend_mode` is checked and `size_width_a_fills.load` passes. Selection refusals: `fill_model_ambiguous`, `fill_model_invalid`, `fill_model_id`, `fvf_id_mismatch`, checked at preregistration and at `open_run`. F inputs, which a model A spec needs too, reach `run.py` (inner and outer) as `--f-pins` (JSON: `manifest_sha256`, and `files` mapping each table path under `reingest.path` to its SHA-256) plus `--f-quotes MODULE:FUNC`, called with the parsed args and returning `(read_quotes, snapshot_id)`; a real run passes `--f-quotes experiments.size_width_f_chains:build_f_quotes`. `reingest.path` is relative to `engine.paths.ROOT`. `run.py` refuses `f_inputs_incomplete` and `f_quotes_invalid`; `open_run` refuses `f_inputs_missing`, `f_inputs_invalid` (not an `FInputs`), `f_inputs_unexpected`, `f_quotes_invalid`, `fill_model_invalid`, `carry_dividend_mode`, `pins_invalid`, `unit_scale`, `input_too_large` (`manifest.json` over its read cap), `manifest_binding` (the pins, `manifest.json` or its units differ from the spec) and `snapshot_binding`, all before a quote is read; table hashes are checked when each table loads (`table_hash`). The inputs receipts bind, under `fill_model` and so under `inputs_hash`: `fill_model_id`, `fvf_id`, `reingest_manifest_sha256`, `every_table_file_sha256` (the pins), `quote_snapshot_id`, `units`, both rate rules and `carry_dividend_mode`; a changed binding refuses on replay. `check_report` makes the report stage refuse `f_report_unbound` unless the out-dir's inner inputs bind what the registration selects: for an F spec, F under the same `spec_hash` (a missing inputs receipt refuses `tuning_receipt_missing`); for an A spec, also the selected `constants_id` and a known variant; without F, no `fill_model` (an old F out-dir is never reported under a current-marks registration). |
| `size_width_f_rows.F_COLS` / `is_f` / `views` / `ladder_pricing` | EXP-189 Amendment 1 W7b1/W7b2: F-primary taken rows when the sweep's pricing is an F copy; consumed by `size_width_sweep` (`is_f` also by `size_width_f_store`; `views` and `F_COLS` also by `size_quantile_stage_b_exit`). The columns and their meaning are in the module docstring; mid and harsh, and (`ladder_pricing`) the breakeven ladder and arm E's choice ladder, are priced by a separate CurrentFills copy (`size_width_pricing.PRICING`). On such rows `size_width_account` (consumed by `size_width_tuning`, `_deviation`, `_fallback`, `_f_counts` and EXP-191's `size_mw_report`) makes the objective, accounts, T8 and T9 read F (`deciding_mark`, `deciding_columns`); each other view funds at its own debit. |
| `size_width_diag` (`section`) | Report diagnostics D1 and D2, reported and never deciding, over the periods and calendar years of the report's windows (`section(..., windows)`); consumed by `size_width_report` in an F or model A run (a current-marks report is unchanged: it stores no inner per-trade rows); `size_mw_report` reuses its decode helpers. `size_width_sweep` stores `exp_pnl_sim`, the score at the run's fill model, on every taken row of every grid `k` and arm E (so in `report_inputs/<stage>/taken_*` and the frozen months) and on every declined row. Input: the `taken_*` parts bound by `receipts/report_inputs_{inner,outer}.json`; each part is read once and its SHA-256 checked before the same bytes are parsed. A label's rows are those whose `arm` is its factor for the row's structure, in T5's windows (event date inside the period, exit before its end). D1: share with `pnl_dollars > 0` (run's fill model) and `pnl_dollars_mid > 0` (mid), per arm, period and structure plus `all`, for production, A, B, D, E. D2, fixed-width arms only (production, A, B, D): Spearman of predicted against realised return, pooled, within structure x calendar year (mean weighted by events) and per year, with predicted-quintile means; three pairs: mid/mid, mid/fill, fill/fill. Predicted at fill is `exp_pnl_sim`; at mid it is `(exp_pnl_sim + 1) * entry_cost / entry_cost_mid - 1` (the simulated exit value does not depend on the fill). Realised is `exit_value / entry_cost - 1`, and the `_mid` columns for mid. A pair drops rows without a finite value on both sides (a non-positive mid debit); a pair with fewer than five rows or a constant prediction has no quintile rows. Refusals, `EXPERIMENT_IDENTITY_CONFLICT` before anything is written, checked inner then outer: receipt missing or tampered (`tuning_receipt_missing`, or the receipt reader's own); bound to another stage, inputs or scope (`tuning_receipt_changed`); a part missing, non-regular, oversized or changed (`report_input_changed`); a part without a required column (`diag_columns_missing`: an out-dir written before `exp_pnl_sim` was stored is refused, never back-filled); before a part is decoded, over 256 MiB of uncompressed required columns or 2,000,000 rows, summed across both stages (`report_input_too_large`; only those columns are decoded; a required column that is not text, dictionary-of-text, or an integer, float, boolean, timestamp or date, or one using an encoding other than plain, RLE, dictionary or bit-packed, is refused first as `report_input_changed`; text columns are read dictionary-encoded and their expanded value bytes join the byte total before any expansion); and, after both stages have loaded, a non-finite `exp_pnl_sim` or a repeated (`arm`, `event_id`, `structure`) (`diag_rows_invalid`). So an outer-stage file refusal wins over an inner-stage row fault. The diagnostics store no artifact of their own: their tables go into `REPORT.md`; they log one stderr line. |
| `size_mw_prereg`, `size_mw_arms`, `size_mw_bias`, `size_mw_qraw`, `size_mw_prepare`, `size_mw_inner`, `size_mw_outer`, `size_mw_tuning`, `size_mw_report`, `size_mw_verdict`, `size_mw_tables`, `size_mw_workers` | EXP-191 `run.py` has stages `prepare`, `inner` (`size_mw_inner`: one arm, M0, BC, M3, E-log, N-log or Q_raw, or every arm with `--model all`, at all ten widths and arm E under model A, writing `models/<arm>`; an alias writes under the first name), `outer` (`size_mw_outer`: the same for the outer year) and `report` (`size_mw_report` with `size_mw_verdict` and `size_mw_tables`: `REPORT.md` and `proposed_rule.json`), manual-only (no production entrypoint reaches them): model-A-only registration guard, then `population.parquet` (events common to the four stored arms, one forecast column per arm; `f_BC` through January of the outer year, NaN later; `report` does not read it) and `receipts/bias_ratio.json` (`size_mw_bias`: BC's monthly ratios on M0's forecasts through that January; later ones go to BC's `outer_summary.json`), both bound with the arm bindings and coverage by `receipts/population.json` (written last; without it they are unbound). `size_mw_arms` binds the four stored arms through `size_pnl_driver._prepare` (BC uses M0's binding); arms sharing a `model_id` run once, under the first name. `size_mw_qraw` (consumed by `prepare`, `size_mw_arms` and `run.py`) adds `Q_raw` (`f_Q_raw`, outside the common set): EXP-190's sorted-row median from three pinned fit files under the `--sources-config` key `exp190_fits_dir`, which `run.py` removes from the config copy the factories read. |
| `size_width_f_counts.add` | EXP-189 Amendment 1 W7b2, consumed only by `size_width_tuning.evaluate` on an F sweep: per-view accounts with mean return per trade, non-trade counts by reason per structure and arm over the window's event dates (F skips, `SKIP_REASONS`, against production; E's any-k share), and on ladder sweeps per-alpha counts of taken trades with no ladder return (non-positive debit). `size_width_fallback.accounts` keeps, under `f`, both sweeps' account views, ladder counts (when that sweep has a ladder) and per-structure non-trade counts; the fallback arm's production comparison reads the base sweep's `k = 1.0`. These reach the stage receipts through the results and flex accounts. It imports `size_width_account`, `size_width_f_fills` (`SKIP_REASONS`), `size_width_sweep`, `size_width_success` (`LADDER`) and, as `size_width_account` also does, `fair_value_fills.VARIANTS`. F taken rows carry the A1.3 exit-concession inputs (`FFills.exit_value_at_v` supplies the value at V); an F run's stages store them through `size_width_f_store`. |

`v2_gate`, `v2_prediction`, `v2_magnitude_search` and `v2_magnitude_search_run` expose `--max-registration-bytes`
(default 16777216) for initial catalog/object loading. Gate and prediction also
apply it to prepared registration bytes before publication/reservation and both
current-request registration rechecks (including magnitude admission). This flag
does not impose a new budget on later outcome/report APIs or worker paths. Larger
populations may need an explicit finite override; history binds its temporal plan twice.
Saved identity and later outcome/worker APIs' separate read policies do not change.

## Consumers and authority

`distribution_prediction_cli` provides the separate prediction operator boundary, consumed by `distribution_prediction_run.__main__`; `distribution_prediction_preparation` preserves the qualified native source/owner binding. See the [prediction operator contract](DISTRIBUTION_PREDICTION/README.md#operator-lifecycle) for required inputs, fresh installation identity, contained action routing and read-only replay. This boundary neither registers source data implicitly nor grants study execution authority.

`distribution_report.forecast_report` now consumes `paired_report` for shared cohort/uncertainty admission; matching `test_distribution_report.py` and `test_distribution_forecast_report.py` synthetic tests cover both. These helpers remain library APIs without production activation; the explicit research runner/operator is documented under [STR-THRU distribution](STR_THRU_DISTRIBUTION/README.md#operator-lifecycle).

`record_export` (run-record export) is consumed by `v2_gate` and `v2_prediction` `run`; it depends on `lib` (EXP numbering) and ops errors only.

`python -m experiments.size_quantile_run` (EXP-190 Stage A and its `--tickers` smoke) is manual-only: the supervisor runs it under `bounded_run` after pre-registration; no production entrypoint calls it, and it never writes the ledger; `--no-ledger` is accepted as a no-op. Stage A's periods and quarter thresholds come from the spec's `windows` block. The walk-forward starts at `walk_forward.y0` (else the `emit_from` year). A different computed Y0, or an invalid pin, refuses `windows_invalid` before any artifact. A1d's run needs a fresh out-dir; the A1 re-read refuses it (`amended_run_inputs_unbound`).

`--workers N` (default 1) with `--worker-memory-gb` (1) and `--pool-memory-gb` (8) runs each year's walk-forward fits, arm S's inner-fold and median fits and the per-arm CRPS scoring through `size_quantile_pool` (consumed only by the Stage A modules); years and arm S's scale fit stay serial, and fit receipts and the Stage A report are identical for any N (smoke timing and peak RSS are not). Invalid settings, or N times the worker bound over the pool cap, refuse `INVALID_EXPERIMENT_SPEC` after the pre-registration and argument checks, before any input is opened or file written (direct calls of the Stage A functions that take `pool` check it first); a dead worker is `RESOURCE_UNAVAILABLE`. The worker watchdog is armed for the whole worker lifetime: over the bound during a task the run reports `RESOURCE_LIMIT_EXCEEDED`, and outside a task the worker may die (`RESOURCE_UNAVAILABLE`). The 8 GiB run watchdog and the smoke record's peak RSS cover the parent only.

`python -m experiments.size_quantile_amendment --out-dir DIR` (EXP-190 Amendment 1, post-hoc re-read of the one stored Stage A run) is manual-only: it has no production caller, writes only its own amended report beside the stored one, and never writes the ledger; `--no-ledger` is accepted as a no-op.

`python -m experiments.size_quantile_stage_b_run --sources-config CFG --stage-a-dir DIR --out-dir DIR [--tickers N] [--f-pins PINS]` (EXP-190 Stage B, slices K1-K5) is manual-only, with no production caller, and never writes the ledger (`--no-ledger` is a no-op). After the argument and pre-registration checks, `require_f6_complete` reads the spec only and refuses `stage_b_amendment_pending` unless exactly one amendment has `f6_complete: true` with all four answers, and its `fill_gate` answer says model A satisfies the gate under the `constants_id` that A1b pins (user, A0 question 4). The constants file and fill tables are checked by the fill stage, under its own refusals below. The pass receipt comes next. With an A1d entry, only a passed `stage_a_report.json` starting at `walk_forward.y0`, with its `run_inputs.json` (whose four-digit `years` equal the report's, in order), pinned by one A1e entry, opens Stage B; otherwise `stage_a_not_passed`. Past that gate (the committed spec passes it; the pre-registration guard and pass receipt still apply), slice K2 reads `--sources-config` and `--stage-a-dir` and writes `stage_b_quantiles.json`: Stage A's Q and Q_raw calibrated quantiles for every admitted event, rebuilt from the stored fit receipts and bound labels with nothing refit, checked exactly against the stored paired rows. `--tickers` does not narrow it, because donor pools are cross-ticker. The fill stage (K3), the TWIN-P entry, the decisions, the TWIN-P exit, the outcomes and the report run next. The sealed panel is loaded once per run (`sealed_session`): the quantile stage opens it after its report and fit-receipt checks, and the fill stage reuses it, then drops the panel rows. On success the driver prints the report's path and content hash as JSON on stdout.

After the quantiles, the fill stage (`size_quantile_stage_b_fills.open_fill_stage`; its only caller is this driver) binds the model A fill inputs and reads no quote. `--f-pins` is EXP-189's pins JSON: `manifest_sha256`, and `files` mapping each table path to its SHA-256 (at most 1 MiB). The stage builds the fill mapping from `stage_b.fill_model` and A1b's model A pins, takes the run's one sealed load, and calls `size_width_f_select.open_run` (model A load, then the manifest and quote-snapshot checks). It writes `stage_b_fill_inputs.json` (`stage_b_fill_inputs.v2`): `spec_hash`, `run_inputs_hash`, `sealed_binding`, `plan_hash`, `plan_events`, `plan_window`, `fill_model` (A1b's receipt bindings) and `constants_file_sha256`. Table files are checked against their pins when a later slice loads them. Identical bytes replay; different bytes refuse `fill_inputs_changed`. The Stage B plan (here and in every later step) holds only events that are sealed-panel targets (user decision 2026-11-30): other admitted events are dropped before any fill, with no row, and stderr counts them by event year; a plan with none left refuses `empty_population`. A kept, entered target with an invalid lead-1 decision date still refuses `decision_date_invalid`.

**Price window** (design 4 and 6.5: Stage B rows start at Y0). The plan is then kept to events whose **event date** is in the walk-forward years, Y0 through the last fitted year, read from the quantile document's `fit_receipt_hashes` (bound to the pinned Stage A report). This is before any quote read, so entry, decisions, exit and the smoke's ticker choice see only these events, and `plan_hash` and `plan_events` describe them. `plan_window` records `first_year`, `last_year`, `excluded_events`, `excluded_by_year` and `excluded_reason` = `outside_walk_forward_years`; if none is left it refuses `empty_population`. M0 and label donor history, admission and quantiles are not narrowed. With Y0 2023, no cutoff from 2023H2 on needs an earlier event. January to June 2023 are history months: their cutoffs see only 2023 scores, and the minimal report's 2023 row includes them. How the first N1/N2 fit gets rows is open ([#3410](https://github.com/yshewchuk/investment-validation/issues/3410)).

Refusals, in order: the sealed load's own (first raised in the quantile stage, codes below); then `fill_model_invalid` or `fill_model_id` (spec); the pins, opened once without following symlinks: `f_inputs_missing`, `f_pins_unreadable` (not an openable regular file), `input_too_large`, `f_pins_unreadable` (not UTF-8 JSON); the fill stage's source reads; then the window's `empty_population`; then those of `size_width_a_fills.load` and `open_run` (see `size_width_f_select`). A refusal writes no fill-inputs file; `stage_b_run_inputs.json` and `stage_b_quantiles.json` stay. The sealed load's codes are unchanged (`input_unreadable` is `INVALID_EXPERIMENT_SPEC`, before the catalog opens; a data-layer `DataError` passes through as raised, and the CLI exits 1); if it fails, neither quantiles nor fill inputs are written. The fill stage itself prices nothing.

The TWIN-P entry (`size_quantile_stage_b_entry.enter_twin_p`; its only caller is this driver) runs on the open fill stage. It fetches the production forecast M0 for every plan event before reading a chain, through `size_pnl_tables`' `fetch`: an event has an M0 only with both the move and the crush forecast (P0's simulation needs both), any other event is `forecast_missing`, and a plan in which no event has both refuses `empty_population`. It then walks `size_pnl_ladder.ladder_chunks` one quarter at a time, over all windowed plan events (`--tickers` does not narrow it). Each plan event gets one row: `entered` (model A debit and mean relative spread), `non_trade` (`width_declined`, `ladder_too_coarse` or the fill model's skip reason: a leg status or a guard failure after strikes resolve is a non-trade, design 6.1 and 6.10) or `undetermined`, checked in the order `event_not_in_ladder`, `forecast_missing`, then `structure_unresolved` or `entry_quote_unusable`. Entry coverage prints to stderr once, after the last quarter. The ladder loads entry-date and exit-date chains together; entry statuses and debit use no exit field, and entry builds no exit-side F table and requests no exit-date F quotes (it keeps the ladder's `dte_exit` day count for the decision's simulation). The rows stay in memory: this stage writes no artifact, so a failure in it leaves only the earlier stages' complete files. The ladder's `option_chains` reads use the F quote reader's per-fragment decode cap; an over-cap fragment refuses `decode_cap_exceeded` (`RESOURCE_LIMIT_EXCEEDED`).

The decisions (`size_quantile_stage_b_decide.decide_twin_p`; its only caller is this driver, slices K4a-K4b) give one row per plan event in each arm: P0, TF_Q and TF_Q_raw. Each entered event is scored by `engine.pnl_sim.expected_pnl` on the model A debit (draw key `event_id`, `dte_exit` as in EXP-188), with M0 and a `ResidualPool` of donors whose label is available on or before the target's lead-1 decision date. The take bar is `trailing_cutoff` over earlier scores of universe candidates only (market cap and mean spread; design 6.2). An entered event known to be outside the universe is a `non_trade` (`universe_filter`) before any other check; otherwise a missing fact is `undetermined`, never "no". 

TF_s (design 6.3) takes a P0 take whose R = (q75 - q25)/q50, from source s, is at or below the median of one R per entered universe event in the 6 months before the month (at least 100; equal takes). It copies a P0 row that has no entry, is `universe_filter` or is `undetermined`; otherwise a missing R (`quantiles_missing`, `quantile_<status>`), `zero_median` or `thin_r_history` is `undetermined`, ahead of `below_cutoff`. TF rows keep P0's score and cutoff; the R median is stored only in `tf_ratio`.

`stage_b_tf_ratio.json` is published first (event, source, R, median, P0 status and reason), then `stage_b_decisions.json`, which names it by `tf_ratio_hash`. Both carry the same input hashes, including the M0 binding and the loaded labels, facts, decision dates and entry rows. Refusals, in order: `entry_coverage_unprinted`, `sealed_binding_changed` (quantiles against the loaded panel), `decision_date_invalid` (all before any label read), reader refusals, `tf_ratio_changed`, `decisions_changed`. Nothing is written until every row is computed; a failure between the two publishes leaves a complete `tf_ratio` file.

The TWIN-P exit (`size_quantile_stage_b_exit.exit_twin_p(fill, ids)`; its only caller is this driver) prices only the taken ids it is given. No exit may be scored before its decision is written (design 6.10 R6). The driver passes the ids that any arm takes in the stored decisions, each priced once; an empty set loads no chain and reads no exit quote. Before any chain load it refuses `entry_coverage_unprinted` (no completed entry on this fill), then `taken_not_entered` (a duplicate id, or one without an `entered` row; also raised if a reloaded chunk lacks a taken id). It reloads only the quarters that hold a taken id, each with all its plan events, and uses the entry's own debit, which the scorer re-prices and checks. One row per taken id has the model A result (`entry_cost`, `exit_value`, `rung`, lots, P&L), the exit date, and the mid view, harsh view, sensitivities and flags of `size_width_f_rows`. A ladder rung 3 or a leg model A cannot price is `exit_unquoted_worst_case` with `exit_value` 0.0 (`proceeds_F` NaN); mid and harsh then keep the ladder's own marks. Negative proceeds are kept. It writes no artifact.

Outcomes and report (slice K5, `size_quantile_stage_b_report`; its only caller is this driver). Before any exit quote, `exit_scope` reads model A's causality limit from A1b (`causality_limit_missing`) and picks the rows. `--tickers N` keeps the N plan tickers with the smallest sha256 of `<ticker>|exp190-smoke` and narrows **only the exits, outcomes and report**: quantiles, fills, entry, decisions and their histories always use the whole plan.

`stage_b_outcomes.json` (`stage_b_outcomes.v1`) has one row per arm and taken event: arm id, event id, structure, `exit_status` (model A's rung), `exit_status_ladder` (the mid and harsh rung), exit date, the `exit_fair_mid` and `exit_negative` flags, and debit, proceeds and return on that view's own debit for A, mid, harsh, unknown0, unknown1 and midfloor. A return without a finite proceeds and a positive debit is null. It records `smoke_tickers` and binds the spec, run inputs, fill inputs (plan, snapshot, table pins) and decisions hashes.

`read_exits(outcomes, before)` releases only rows with an exit date strictly before `before`. A malformed cutoff refuses `outcomes_cutoff_invalid`; any row's malformed exit date refuses `outcomes_exit_date_invalid` before any row is released. The report reads through it with `exits_before`, the day after the plan's last exit.

`stage_b_report.json` (`stage_b_report.v1`) is written last. It carries the POST-HOC label, each source's role (`deciding` or `informational`; P0 is `control`), model A's causality limit and **no verdict**. Each arm and event year has candidates, trades, declines and undetermined (both by reason), mean return per trade at A, mid and harsh, and `unvalued` counts (trades with no return in that view). It binds the same inputs and the outcomes hash. A failed exit leaves the decisions and no outcomes; `outcomes_changed` leaves no report; `report_changed` leaves both files untouched.

**Runbook** (supervisor only: one heavy job at a time; A1c's PLANNED row must be registered; never write the ledger). Each run needs its own empty out-dir: another `--tickers` value in a used one refuses `run_inputs_changed`.

Smoke, then the full run:

    python3 tools/bounded_run.py --heavy --max-rss-gb 9 -- python3 -m experiments.size_quantile_stage_b_run --sources-config CFG --stage-a-dir STAGE_A_DIR --f-pins F_PINS --out-dir SMOKE_OUT --tickers 50 --no-ledger > SMOKE_LOG 2>&1
    python3 tools/bounded_run.py --heavy --max-rss-gb 9 -- python3 -m experiments.size_quantile_stage_b_run --sources-config CFG --stage-a-dir STAGE_A_DIR --f-pins F_PINS --out-dir FULL_OUT --no-ledger > FULL_LOG 2>&1

Check the exit status, then that the report exists. Record the smoke's time (the `stage B run` stage's elapsed line) and peak RSS (`peak_rss=` on the `complete` line) from its log. The smoke tunes nothing. **Its time is close to the full run's:** only the exits and report are narrowed, since narrowing earlier stages would change the causal histories and so the decisions. The run time is unmeasured and it is single-process.

`size_pnl_driver.run` and `run_synthetic` are consumed only by the EXP-188 `run.py` (`--stage inner`, `outer` or `synthetic`); it calls the `experiment_windows` (also used by `size_pnl_assemble`, `size_pnl_synthetic`, `size_mw_arms`, that `run.py` and EXP-190's `size_quantile_{arm_tables,arm_verdict,calibration,reported,stage_a}`), `size_pnl_inputs`, `size_pnl_outer_inputs`, `size_pnl_readers`, `size_pnl_ladder`, `size_pnl_shortvol`, `size_pnl_straddle` (both through the `size_pnl_pricing` copies, also used by `size_pnl_equivalence` and `size_pnl_gprod`; on `engine.chain_index.price_structure_indexed`, with output identical to the originals in the synthetic tests), `size_pnl_decisions`, `size_pnl_receipts` and `size_pnl_gprod` (the optional G_PROD arm, `Sources.gate`) slices and `label_availability`, and has no other caller.

`size_pnl_sources.build_sources` is the EXP-188 `run.py` `--sources` factory (`--sources-config`); it consumes `size_pnl_inputs`, `size_pnl_readers`, `size_pnl_ladder`, `size_pnl_tables` (table-backed `fetch`/`facts`/`plan_frame`), `size_pnl_gprod.load_gate` (optional gate entries), `ArtifactStore.read_verified` (the sealed plan, not re-derived), `magnitude_search_records.read_record` and `native_registration.read_native_registration`.

`size_pnl_gate_fold` is a supervisor CLI, outside CI and `run.py` (its outputs are consumed by `run.py --sources-config` through `size_pnl_gprod`): it refits production's STR-THRU gate through 2024 and builds the admitted-2025 gate input table.

`size_pnl_board_match` (Amendment 6, board-match check) is consumed only by `size_pnl_assemble` (`--stage report`; the optional `board_ledger` directory comes from `--sources-config` through `Sources.board_ledger`); it calls `engine.ledger.canonical_predictions` on rows read from `*.jsonl` files under size and row caps, and never writes. Its tests use synthetic jsonl; the real ledger is never read in tests.

`size_pnl_audit` (Amendment 6, production-audit table) is consumed only by `size_pnl_assemble` (`--stage report`); it calls `size_pnl_report.md_table` and holds static text with no I/O.

`size_pnl_breakeven` (Amendment 7, breakeven alpha) is consumed only by `size_pnl_driver` (`_rows` adds the `pnl_dollars_a0/_a1` endpoint columns) and `size_pnl_assemble` (`--stage report`, the breakeven section); it calls `engine.fills.breakeven_alpha` and never reads or writes files. It is experiment-only: it has no production entrypoint and nothing on the board reaches it.

`size_width_band` and `size_width_fallback` (EXP-189 W5) never touch the ledger. `size_width_fallback` is consumed only by `size_width_flex`; `size_width_band` by it, `size_width_flex`, `size_width_deviation` (`tier`), `size_width_driver` and `size_width_report` (`frozen_bands`). `size_width_band` imports `math`, `pathlib`, `size_pnl_receipts` and `size_pnl_shortvol` (`NAMES`, `Refusal`); it is pure except `write_bands` / `frozen_bands`, which write and read the write-once `tuning_band.json`: a missing receipt refuses `tuning_receipt_missing`, an unreadable or hash-mismatched one `tuning_receipt_unreadable`, a malformed, mismatched or empty-hash one `tuning_receipt_changed`, an oversize one `tuning_receipt_too_large`; a bad band body or `inputs_hash` on write raises `ValueError`. `size_width_fallback` imports `pandas`, `engine.structures.BUY`, `size_pnl_shortvol`, `size_width_account`, `size_width_band`, `size_width_sweep` and `size_width_tuning.evaluate`; `FallbackSweep` loads its bands only through `frozen_bands`, retries only `ladder_too_coarse` declines (every other reason is left as is) and logs one stderr line per structure with a band and month.
`size_width_success` (EXP-189 W6a) is consumed only by `size_width_report` (and `size_width_sweep`, `size_width_choices`, `size_width_f_counts` and `size_width_f_report_counts` for `LADDER`, `size_width_driver` for `breakeven_alpha`, `success_table` and `recommend`) and by `size_mw_success`, `size_mw_verdict` and `size_mw_tables` (`size_mw_verdict` also imports `size_width_report`); it is pure, reads and writes nothing, and imports `engine.evaluate.breakeven_alpha_from_sweep`, `size_pnl_report.md_table`, `size_pnl_shortvol.NAMES` and `size_width_sizing.GRID`. `breakeven_alpha` reads a mean-return ladder sweep keyed by alpha or its `.2f` string, as `alpha_sweep` returns (None when not computable); `success_table` and `render_t7` take `periods`, outer first (default: the registered ones); `success_table` applies the section 7 rule and returns typed fails (`missing_<period>`, `not_beat_<period>`, `breakeven_not_available`, `breakeven_margin`, `guard`, `same_k`, `e_summary_missing`) instead of raising on bad rows; `board_rule` and `render_rule` raise `ValueError` on malformed input. Experiment-only.

EXP-191 failure contract. The `size_mw_prereg` guard never writes, refuses a spec or ledger file that is itself a symlink (parent directories and the run log are not covered), and refuses with `EXPERIMENT_IDENTITY_CONFLICT`; only EXP-191 PLANNED rows count (missing ledger: `planned_row_missing`; symlinked, non-regular, oversize or malformed: `ledger_malformed`). `size_mw_prepare.run` checks guard, windows, bounded run, sources, then the output path (`out_dir_invalid`) before loading; arms refuse `model_unresolved`, then `model_inputs_missing` (any arm, M0 included, not ready; arms other than M0 also with no outer-year forecast, where M0's missing year instead refuses `outer_predictions_unbound` or `empty_population`). After the arms bind and before the loaders, `Q_raw`'s pins (`q_raw_pins_invalid`) and each fit file in year order are checked (`model_inputs_missing`, `fit_receipt_unreadable`, `fit_receipt_changed`); after the population checks every common event needs exactly one finite forecast (`model_inputs_missing`). `population.json` binds the three loaded hashes (later stages do not reread those fit files) and the `bias_ratio.json` hash, which both later stages check; a refused or later failed prepare can leave that file unbound too, and `inner_incomplete` covers `Q_raw`. Refusals before publishing write nothing. `receipts/population.json` is written last, so a later failure or receipt refusal can leave an unbound parquet. It records each arm's inner and outer table bindings, which the arm's stages check and record. Its `sources` cover `experiments/` files and the EXP-189 and EXP-191 runners, not `engine/`.

`prepare`, `inner`, `outer` and `run.py` read the spec's `windows` block (in the guard receipt) through `size_mw_arms.windows_of`, before the bounded check, with no registered fallback: a missing or malformed block, `periods` other than its period names, or an outer window other than the shared loader's refuses `windows_invalid`. The block sets tables, pool floor, emitted months, tuning and account-table periods, coverage years (from `data_start`) and outer year; `population.json` and `inputs_<stage>.json` record it, and a later change refuses `population_changed`. `Q_raw`'s fit-file list and `size_mw_success`'s periods are not windowed yet. `size_mw_outer.run` then checks: bounded run, sources, `model_unknown`, F inputs (and `fill_model_missing`), `population_missing`, `population_changed` (the arm's table binding and its rows on the common events; for another arm, M0's reloaded rows too; in both stages a missing `bias_ratio.json` is `population_missing`, and a `bias_ratio.json` that `population.json` does not bind is `population_changed` for every arm, as are BC's recomputed fixed ratios when they differ), `reference_missing` (not M0: M0's summary of this stage is missing, unreadable or bound to other inputs or sources; the inner stage checks this too), `inner_incomplete` (some arm's `inner_summary` is missing or unreadable, is of another stage or arm, has another inputs hash, or its sources lack a required file or no longer match); these write nothing. In both stages an arm whose monthly simulated events differ from M0's refuses `population_mismatch`, leaving no summary. Resume and `model_stage_partial` are not built yet. Each outer month is frozen (`months/`, `e_choices/`, then `scored/`) before its labels are read; a rerun with other frozen bytes refuses (for `months/` and `e_choices/` it refuses `month_freeze_changed`, for `scored/` it refuses `report_input_changed`). `outer_summary.json` is written last, so a later failure leaves unbound files and no summary.

`size_mw_tuning` (EXP-191) reuses `size_width_tuning` (`tune`, `e_summary`, `factors`, `evaluate`), `size_width_sweep.Sweep` and `size_width_driver._stats`; the stages store arm E's choices through `size_width_choices`. `scored/` has one row per event, structure and `width_arm` (a grid k or `E`; `k` is the width used). A reader of rule P must filter `width_arm == "1.0"`. After the month loop, inner computes every result, writes `tuning_{A,B,D,E}.json`, then its summary, which binds their hashes, the `e_choices` receipt, and `results` and `stats` for P, A, B, D, E. After `inner_incomplete`, outer loads each model's four receipts once, before any write: `tuning_receipt_missing`, the reader's `tuning_receipt_unreadable`, or `tuning_receipt_changed` (not the hash that model's inner summary binds). It never tunes; its summary stores the same tables for 2025 (not blind).

`size_mw_report.run(out_dir)` (`--stage report`) needs no bounded run and reads no sources or `--expected`. It refuses in order: guard, `windows_invalid` (periods or date boundaries other than the registered ones, #3326), `model_stage_missing` (M0's two summaries; then, after the population receipt loads, every run model's, before any summary is parsed), then `population_changed` (also an unloadable population receipt); tuning-receipt refusals keep their reason. It reads the bound summaries, tuning receipts, population receipt, `receipts/bias_ratio.json` (the hash `population.json` binds, else `population_changed`), M0's inner `scored/` files and, for a P, A, B or D recommendation only, its run model's outer `scored/` files (bound months, all in 2025). Its M0 table is at k = 1 (`width_arm == '1.0'`; 2023H2, 2024; model A, mid, harsh). `size_mw_tables` (consumed only by the report) adds coverage, BC ratios and, per run model, factors with E's k shares, curves, accounts (2025 included) and non-trades, all from bound receipts. `size_mw_verdict` adds the pass table, recommendation (`Q_raw` last, user Q10) and proposed width rule; each rule row carries `flatness_se` (`size_width_report._flatness`: k = 1.0 on arm B's curve) and the 2025 `declined_share` at its k (null without candidates; null `status` is `population_changed`). `proposed_rule.json` is replaced first, `REPORT.md` last, only on success; if the second replace fails, the new rule is removed. A refusal leaves earlier files untouched. It reuses `size_width_account.simulate_account`, `size_width_f_views.A_VARIANTS`, `size_width_diag`'s decode helpers, `size_width_driver._progress` and `size_pnl_report.md_table`. Only the needed columns are decoded, within `size_width_diag`'s type, encoding, byte and row limits (all-null columns allowed), summed over files. Every scored row must be dated in its bound month. A period without a reportable trade (event in the period, exit before it ends) gets no row, only a `not available` line giving the reason.

`size_mw_success` (EXP-191 S5, design section 5): `pass_table` calls `success_table`, then adds the positive-return bar; `recommend` applies candidate order. `results` needs the full six-model by five-width grid; `breakevens` and `e_summaries` may be partial. `recommend` raises `ValueError` unless the table has exactly the 29 candidate rows, each with a bool `passed`. Pure; unknown model or width keys and wrong types along the paths read raise `ValueError`; missing values fail the candidate and extra cell keys are ignored. Imports `size_width_success` and `size_pnl_shortvol.NAMES`. `size_mw_verdict` consumes it.

`size_width_driver` (EXP-189 W6b) is consumed by the EXP-189 `run.py` (`--stage inner|outer`) and, through its helpers, by EXP-191's `size_mw_prepare`, `size_mw_inner`, `size_mw_outer`, `size_mw_tuning` and `size_mw_report`. `run(src, stage, out_dir, event_ids=)` takes EXP-188's `size_pnl_driver.Sources` unchanged and calls its `_prepare`, `_plan_window`, `_load_facts`, `_drop_ids`, `_sessions` and `model_events` helpers, `size_pnl_readers.read_labels`, `size_pnl_decisions.freeze_month`, `size_pnl_receipts`, `size_width_f_store` (F and A runs only: the report inputs) and the `size_width_sweep`, `_tuning`, `_fake`, `_errmodel`, `_prereg`, `_band`, `_deviation`, `_flex`, `_pricing`, `_success`, `_choices` and `_resume` (the inner pricing, fake and anchor resume state under `resume/`) modules. `run(..., f_inputs=)` calls `size_width_f_select.open_run` on the receipt's `fill_model` after the source, bound, stage-name and smoke-id checks and before inputs are loaded or written; an F run prices every sweep, the fake, the anchor and the fallback on the F copy it returns, while the alpha ladder stays on current marks (`size_width_f_rows.ladder_pricing`). A refusal while pricing (`table_hash`, `f_quote_mismatch`, or `table_absent` for a pinned table file missing on disk; an unpinned table of the stage plan is refused before any write by `require_pins`) can come after the stage has written files: the inputs receipt, and month files already frozen (R6 freezes month by month). That stage writes no summary, so the report refuses (no partial report); rerun in a fresh out-dir (A1.9). Both stages also write arm E's `e_choices/` month files and their `e_choices_<stage>` receipt. Inner writes `inputs_inner`, `tuning_A..E` and `inner_summary`; outer refuses without them (`tuning_receipt_missing`, `tuning_receipt_changed`), freezes each 2025 month before it reads that month's labels, and writes `outer_summary`. `event_ids` is the smoke set: it limits only the events priced, never the pool or fit history; its receipts are scope-bound; a stage that prices no event refuses `smoke_priced_nothing`; with too few history pairs no fake is fitted (`smoke_no_fake`). Without F, `PRICING` is the pricing seam (`size_width_pricing`) passed to each of those. Inner also writes `tuning_band` and puts bands, T8 and the per-arm fallback in `inner_summary`; outer needs both and adds T8 and the fallback. Experiment-only: no production entrypoint reaches it.

`size_width_pricing`, `size_width_flex` and `size_width_deviation` are consumed by the driver (`size_width_flex.render` also by the report). `size_width_pricing` is a private second copy of `size_pnl_shortvol` on `engine.chain_index.price_structure_indexed`, with one cached snapshot per event of the current chunk (chunks are read-only); with the default fills, results equal `price_structure`'s. Its entry and exit marks come from a `size_width_fills.Fills` object (default `CurrentFills`, which calls `size_pnl_shortvol`'s functions); `size_width_f_select.open_run` also consumes `size_width_pricing.load` (the F copy); `size_width_fills` is consumed by it, by `size_width_f_fills` (model F), by `size_width_f_store` (`Trade`), by `size_quantile_stage_b_entry` (`Trade`, `Skip`; it calls `resolve_priced` on the open F run's pricing copy) and by `size_width_f_rows`, which also imports `size_width_pricing` (`PRICING`, for the mid and harsh views and the ladder); `size_width_sweep` takes the seam's copies as its `pricing` argument. A model gets each event's `Trade` (chunk, index, structure, resolved legs). A `Skip` reason replaces `entry_quote_unusable` on its `score_events` row; at `score` re-pricing, the `ValueError` names it. A model lists `exit_flags`, boolean `score` columns it sets through `Exit`; an undeclared flag (or one naming a `score` column) raises `ValueError`, as does a nonzero `unquoted` value; an `unquoted` exit (value 0.0) is labelled `exit_unquoted_worst_case` and obeys `drop_unquoted`. `size_width_choices` is consumed by `size_width_sweep` (rows), the driver, `size_mw_inner` and `size_mw_outer` (month files, receipts) and the report (T5b count line); it persists only. `size_width_flex` runs design 12.3-12.4: inner, every fixed-factor arm (production, A-D) over the inner window of the spec's `windows` block (registered: 2023-24), where each arm's `phi` is chosen; outer, a second pass over the 2025 months for k = 1 and the recommended arm, because the recommendation needs the 2025 results. Its 2025 decisions are not frozen month by month: `rho`, bands and `phi` use no 2025 label (12.5). If E is recommended it has no fixed factors: only k = 1 is reported and adoption is no (`recommended_arm_e_has_no_fixed_factors`). `size_width_flex.admit` is the one check of the fallback summaries, run by the outer preflight and by the report: bands equal to `tuning_band`, factors equal to the frozen ones and well-formed T8 and per-`phi` results (the report also checks the outer body); otherwise `tuning_receipt_changed`. `size_width_deviation` computes T8.

`size_width_report.assemble(out_dir, expected=, w5_tables=, windows=)` (EXP-189 W6b) is consumed only by the EXP-189 `run.py --stage report`, which also calls `size_width_driver.run` for `inner` and `outer` (the only caller of its `run`). It reads receipts (`size_pnl_receipts.load_receipt`; a missing one refuses `tuning_receipt_missing`) and, in an F or model A run, the stored `taken_` parts that `size_width_diag` needs for D1 and D2, first checks that the stage summaries, both inputs receipts and every arm's tuning receipt belong to one driver run (stage, `inputs_hash`, scope, smoke flag, each summary's full-inputs digest, arm list, `size_width_tuning.frozen`; else `EXPERIMENT_IDENTITY_CONFLICT`, `tuning_receipt_changed`) and that `expected` (run.py passes `--expected`) matches the receipted identity (`expected_mismatch`), writes `REPORT.md` and `proposed_rule.json` into the out-dir, and renders T1-T7 through `size_width_errmodel`, `size_width_fake.t4_markdown` and `size_width_success`, and in an F or model A run T5, the beside-fill T6 and the labels through `size_width_f_views`. When an `e_choices_<stage>` receipt exists it adds the T5b count line through `size_width_choices`; one bound to another stage, inputs or scope refuses `tuning_receipt_changed`. In an A-D proposed rule, `flatness_se` is T3's `k = 1` flatness of the primary curve (C when calibrated, else B), whichever arm is recommended. When either summary carries fallback results, the report admits both (`size_width_flex.admit`; only one carrying them refuses `tuning_receipt_changed`) and renders T8 and T9 with `size_width_flex.render`; when neither does, a "not available" placeholder. A given `w5_tables` string replaces them. It runs under the `windows` block both inputs receipts bind (none bound: the registered windows); `run.py --stage report` loads the preregistered spec, as inner and outer do (`spec_not_preregistered`, `windows_invalid`), and passes its windows. Before anything is written the report refuses differing receipt windows (`tuning_receipt_changed`), an invalid block (`INVALID_EXPERIMENT_SPEC`, `windows_invalid`), spec windows that differ (`report_windows_mismatch`) and, after the receipt-binding checks, any label whose `results` or `stats` lack a period of their stage, hold a non-mapping cell or hold an extra period (`report_period_missing`, naming each); a period is never dropped. Table rows and success rules follow those windows, and the outer period decides T7's breakeven margin and structure guard. Fixed captions name the registered years whatever the windows are. stderr: start, periods and missing ones, elapsed and RSS. The operator steps are `guides/size_width_runbook.md`. Experiment-only.

`size_width_f_views` (EXP-189 Amendment 1, W7c1) is consumed by `size_width_report`; `size_width_f_select` and EXP-191's `size_mw_report` read its `A_VARIANTS`. A run is an F run when both inputs receipts bind the same `fill_model` with `fill_model_id` "F" (a one-sided, differing or other binding refuses `tuning_receipt_changed`). Amendment 2: the same binding with id "A", a non-empty `constants_id` and variant `primary` or `spread050` is a model A run. It has the same refusals, views and tables, with F read as "model A" in the generated fill sections, `f_fill_over_mid` counted in place of `f_fill_over_fair` (a nonzero count of the other model's reason refuses), an Amendment 2 label naming the variant (spread050's also says it is not the verdict), and fixed disclosure paragraphs (each report holds one run; spread050 and F are compared by hand, F with Amendment 1's stored report; no exit statistic is defined). The F wording below is for F runs. `size_width_driver` writes that key, into the inputs body before it is hashed and receipted, when the spec selects F. The report reads the beside-F values that W7b2 ([#2998](https://github.com/yshewchuk/investment-validation/pull/2998)) stores in each stage summary's `results`: the account's `views` (F, mid, harsh, `unknown0`, `unknown1`, `midfloor`) and each structure's `views` (F, mid, harsh), each view with `total_return`, `mean_ret` and `wanted`. Until the stages store them, F receipts refuse `tuning_receipt_changed`. The same refusal applies to an F run whose views are missing or malformed, whose `wanted` differs from the entry's `trades`, or whose F `total_return` differs from the account's or a structure's own `total_return`, and to views in a non-F run. These refusals come before anything is written. In an F report, T5's deciding table comes from the F cells, beside-F tables show every view (T6: mid and harsh), "at marks_mid" reads "at F fills", every heading and `proposed_rule.json` (`label`) carry "POST-HOC (Amendment 1, F fills)", and 2025 titles keep their not-blind note. A non-F report is unchanged.

`size_width_f_report_counts` (EXP-189 Amendment 1, W7c2 part 1) is consumed only by `size_width_report`. In an F or model A run (A's reasons as above) it reads each stage summary's stored `nontrades` and `nonpositive_debit`, renders T2c (2023-24), T5c (2025) and T5d, and missing, malformed or inconsistent counts refuse `EXPERIMENT_IDENTITY_CONFLICT` (`tuning_receipt_changed`; a missing, extra or non-mapping period or label cell refuses `report_period_missing` first, for counts and views alike) before anything is written. It renders no exit concession, coverage or F diagnostics: `size_width_f_store` writes those inputs, but of them only the `taken_` parts have a reader (`size_width_diag`); the rest have none yet (#3039), and design A1.10 "Report inputs" says the run waits for them.

`size_pnl_gprod` (Amendment 3, G_PROD) is consumed only by `size_pnl_driver` (`Sources.gate`, the outer stage) and `size_pnl_sources.build_sources` (`load_gate`); it calls `size_pnl_gate_fold` (constants), `size_pnl_pool.pool_history`, `size_pnl_straddle.decide` (the `size_pnl_pricing` copy), `label_availability` and production's `tier4.interval_for`, and has no other caller.

`distribution_trials` and `distribution_fitted` also consume the shared immutable journal APIs. `v2_magnitude_search_run` consumes `magnitude_search_plan.read_search_plan`/`plan_memo`, `magnitude_search_records.MIGRATIONS`/`OWNER`/`append_record`/`read_record`, `magnitude_search_trials.SearchTrials`, `magnitude_search_execution.validate_execution_limits`, `magnitude_search_refits.possible_slots`/`refit_units`/`per_candidate`, and `magnitude_search_outer.execute_outer_fold`/`shared_freeze`/`collect_outer_results`/`admit_pooled_refits`/`refit_pooled_unit`/`replay_pooled_unit` for source-sealed orchestration. `magnitude_search_outer` consumes `magnitude_search_request.validate_workers` and, for a pooled collect, lazily imports the runner (`admit_collect_workers`/`replay_pool`). `size_search_binding.prepare_plan` consumes `magnitude_search_plan.memoized_plan`; `shared_freeze` consumes `magnitude_search_trials.freeze_is_verified`; `magnitude_search_trials.plan_key` is consumed by `magnitude_search_outer.shared_freeze`/`execute_outer_fold`. Fresh inner trials and selected outer refits may use bounded process execution, as may collect's replays; other replay remains serial.
Its CLI also consumes `native_registration.read_native_registration`/`valid_registration_read_budget`/`MAX_NATIVE_EVIDENCE_BYTES` and `native_gate_worker.read_native_staged_input`. The runner uses `worker_pool.ordered_map`/`abort_executor`, `magnitude_search_request.validate_workers`, `size_job_budget.remaining`, `memory_guard.start_rss_watchdog`, and both no-fit guards; direct engine dependencies are contracts, data, foundation, models, ops and research (including legacy `engine.models.no_fit`). The [driver section](#serial-magnitude-search-driver) defines the public seal/run helpers and each CLI action's authority.

`magnitude_search_plan` is research-only metadata planning invoked by the standalone
`v2_magnitude_search prepare|verify` and `v2_magnitude_search_run` CLIs; it has no
production caller.
Planning requires the registration-pinned snapshot's native `computed_move_bounds` table and
contract, admits it through the public bounded-snapshot API under fixed catalog caps before
table access, reads only sealed event keys, seals per-event `label_bounds_missing`,
present-null `label_bounds_unavailable` and strict-cutoff exclusions, and
refuses a missing or drifted table contract with `CONTRACT_MISMATCH`. A fold whose strict
label exclusions remove every evaluation event refuses `INVALID_EXPERIMENT_SPEC` before plan
publication. A malformed non-null stored date refuses `EXPERIMENT_IDENTITY_CONFLICT`, never a
label-bounds exclusion. It publishes only the immutable plan artifact and writes no ledger.
Trial (`magnitude_search_trials`), evidence (`magnitude_search_evidence`), selected-outer
report (`magnitude_search_outer`) and history report (`magnitude_history_report`) consumers
use their plan's filtered fold `training_candidate_event_ids`/`evaluation_event_ids`, not
per-event exclusion lists.
Its cutoff rule comes from the shared `experiments.label_availability` interface
(`available_before`, `label_cutoff_reason`), which `size_search_binding` also consumes for
SIZE fold admission.

`magnitude_search_request.compile_request` preserves the source-free v2 request
validator and its closed H/HM/HMO 33-candidate grid.
`magnitude_search_request_versions.compile_request` keeps v2 replay intact and
dispatches `magnitude_search_request_v3.compile_request` requests with bounded
request-declared Ridge/ElasticNet axes; HGB remains unchanged in v3. Request v4
(same compiler) adds the HGB axes `learning_rate`, `max_leaf_nodes`,
`min_samples_leaf` and `l2_regularization` with per-axis bounds, and its HGB
candidates use `magnitude_ridge_hgb_recipe.v2` (early stopping, `max_iter` 500
cap), so they get new candidate ids; the early-stopping holdout is a random 10%
of training rows, not time-ordered, and only picks the tree count. The design
grid (2x2x2x2 HGB, 99 candidates over H/HM/HMO) is in #1848 section 5. Qualified
SIZE v1.6 keeps request v2 replay; v1.7 sealing and admission accept v2 through v12. V5 adds one fixed HMO-attributed
SIZE v1.4 plus causal history-mean fallback candidate, not three duplicate variants.
V11 requires the HMOSX dictionary hash and allows `H/HM/HMO/MO-/M/HMOS/HMOSX`; `size_v1_4`
stays HMO-only; adding HMOSX to k sets gives (k+1)*G candidates plus the single HMO `size_v1_4` candidate when HMO is in the sets.
V6 is an explicit opt-in: retain v5's four family grids and admit the original three closed MLP profiles. V7 retains those grids and admits seven more: `es_relu32_l2_0p01`, `es_relu32_l2_1`, `es_relu64x32_l2_0p01`, `es_relu64x32_l2_1`, `fixed200_relu64x32_l2_1`, `fixed200_relu64x32_l2_10`, and `fixed200_relu64x32_l2_100`. V8 adds six chronological profiles: `chrono15_relu32_l2_0p01`, `chrono15_relu32_l2_1`, `chrono15_relu64x32_l2_0p01`, `chrono15_relu64x32_l2_1`, `chrono10_relu64x32_l2_0p01` and `chrono10_relu64x32_l2_1`.
Choose one or more unique profiles in lexicographic order; each adds H/HM/HMO candidates, not independent optimizer axes. The [fixed neural recipes](../engine/v2/models/training/README.md#standalone-neural-magnitude-primitive-opt-in-foundation) use train-only preprocessing/target scaling, seed 20260829 and one CPU thread.
The four `es_` profiles stop on sklearn early stopping (`max_iter=400`, patience 10), using a seeded random 10% of training rows as validation. The three `fixed200_` profiles disable early stopping and complete at the 200-epoch budget. Original profiles retain training-loss stopping at up to 400 epochs. The six `chrono15_`/`chrono10_` profiles require aligned ISO dates, fit earlier rows and hold out the latest 15%/10% chronologically, with patience 20 and a best-holdout restore; the chrono family allows its declared 400-epoch cap.
The 1000-candidate ceiling and explicit logical-fit, child/parent/build/job budgets
still apply; MLP costs one component per horizon, while the fixed SIZE candidate
retains its two-component worst-case allowance. V2+ accepts the optional `workers` contract: an integer 1..max(8,usable-CPUs) (omission means 1), removed before request identity hashing; fresh inner trials may run in the bounded process pool, while worker CPU/memory admission remains in force. Neural fits remain one-thread-per-child.

Request v9 accepts any nonempty subsequence of the ordered feature sets H, HM, HMO, MO-, M; v10 adds HMOS and v11 adds HMOSX and v12 adds HMOSXL and HMOSXLP at the end of that order (v12 requires the HMOSXLP dictionary hash, and `prepare` refuses the derived sets until the fit path is wired); candidate and fit counts use only the selected sets. MO- has 28 audited non-history market/options features and M has 15 audited price/market features. The audit drops `ema12r_abs` because its registered derivation selects a prior-earnings-move mean, and drops `mean_prior_or_implied` because it computes a prior-move mean when history exists. V9 accepts 1..max(8,usable-CPUs) workers; the selected-grid fit counts must fit `max_candidates` and `max_fits`.
Only inner folds select; outer results never tune profiles. Use `experiments.size_search`
with fresh source seals; v1-v5 declarations, current runs and the production comparator
are unchanged. Invalid/unknown profiles refuse before expansion; convergence or
numerical failures retain the existing terminal fit-failure policy and stored replay.
`size_search.preflight` publishes the receipt consumed by `register`; legacy
previews retain their outputs/refusals. The documented v3 grid example is ElasticNet
alpha `[0.001, 0.003, 0.01, 0.03, 0.1, 1]`, l1 ratio `[0.25, 0.75]`, and Ridge
alpha `[0.01, 0.1, 1, 10, 100]`, producing 57 candidates. Compilation alone
grants no source or fit authority.
`regression_search_request.v1` adds a closed qualified-panel request and causal IV incumbent/training-mean comparison counts. Rejected IV comparison shapes/references name `iv_crush_causal_refit` and `training_mean` in the nonretryable `INVALID_EXPERIMENT_SPEC` diagnostic; SIZE wording and shared cap refusals are unchanged. Compilation and both plan bindings reuse pure `size_panel_request.validate_panel_request` (also re-exported by `size_search_binding`); malformed panels refuse `INVALID_EXPERIMENT_SPEC` before candidate expansion, without I/O or caller mutation; regression previews also require native price snapshot syntax, matching panel/request feature/history IDs and child memory within the parent cap. `magnitude_search_plan.seal_search_plan` / `read_search_plan` dispatch v1.8 anchors through IV-policy-checking `iv_crush_search.prepare_plan` to shared `regression_search_binding.prepare_plan`. The sealed target-aware nested plan requires the complete installed runner source closure (not worker-only additions), and verifies feature and target identity without reading their payloads; native signed trials and selected-only outer fits use the same journal, inner-only freeze, bounded child and durable budget. Evaluation targets open only after forecasts/fit receipts persist; complete replay never refits or reopens labels. The library driver and dedicated IV CLI below are supported; magnitude and SIZE CLIs still refuse regression before catalog access. The IV-owned comparator recipe is sealed into the plan. Every selected outer fold first persists the causal incumbent/training-mean comparison and exact fit markers through the shared comparison journal; `iv_crush_search_report.collect` composes the verified search with descriptive paired/broad metrics and accounting. Native catalog/artifact and source-fingerprint errors retain their existing policy.
`magnitude_candidate_recipe` and `magnitude_candidate_fit` are consumed by qualified plan construction and the bounded worker, as well as synthetic tests.
They reuse public model recipe/fitter APIs; admitted stored inputs and the sealed execution route, not compiler specifications alone, authorize fitting.

`distribution_candidate_recipe` is consumed by the distribution plan/journal, numeric-fit adapters and fixed worker; `distribution_class_support` is consumed by the numeric fitter and by admitted fit replay validation, with synthetic tests for both.
Bundle B uses a separate distribution-owned native metadata run and references the qualified SIZE registration/plan for source and folds only. It does not run SIZE candidates or write distribution claims under the SIZE run. Existing v1.7/CAS/native admission own transport and central holdout policy; no panel/context payload is embedded in the distribution plan.
Their [contract](ARCHITECTURE.md#distribution-declarations) keeps raw uncalibrated policy, conservative tree counts and opaque-reference limitations explicit. Synthetic checks: `python -m pytest tests/v2/research/test_distribution_candidate_recipe.py tests/v2/research/test_distribution_class_support.py`.
The [admission contract](ARCHITECTURE.md#distribution-native-admission) describes immutable input claims, not completed trials or a runnable experiment. Bundle C's [causal fit/control contract](STR_THRU_DISTRIBUTION/ARCHITECTURE.md) uses this admission; D's [contained runner/operator](STR_THRU_DISTRIBUTION/README.md#operator-lifecycle) uses its bounded distribution-output dispatch. Focused synthetic catalog tests: `python -m pytest tests/v2/research/test_distribution_plan_trials.py tests/v2/research/test_distribution_native_admission.py`.

`v2_gate_sweep` uses registration preparation/lookup/reservation, the bounded reader and `gate_report.validate_gate_spec`.
`native_sweep_collection` consumes `v2_gate_sweep.submit_sweep`, sealed registration, `native_outcomes`, `gate_report.render_gate_report`, ops transactions/bounded SQL-text helpers/registered artifacts/spec parsing/source closure/bounded native evidence readers and writers/job reads/`MAX_JOB_FAILURE_BYTES`/errors, contracts and foundation. `v2_gate_collect` consumes that collector, staged-input reading, ops catalog/job reads/errors, data `Repository`/errors and foundation artifacts.
`v2_gate_sweep` consumes ops catalog/transactions, checkpoints, errors, spec parsing, fingerprints, migration/schema admission, stage registry and atomic submission; data supplies `Repository`/typed errors, contracts supply jobs/snapshots, and foundation supplies artifacts, clock and canonical serialization.
`native_gate_evaluation` shares admission/receipt writing with the pricing worker;
its other edges are data errors/`Repository`, contracts' failure registry, foundation artifacts/decoding, ops errors/`NativeGateParameters`, and `gate_report` for the fixed runner and result. It shares the worker's data-error mapping. Registration reservation and sweep preparation use the bounded roster decoder.
The fixed entrypoint admits only those two worker names after supervisor launch checks.
The evaluation child maps receipt serialization failures to `EXPERIMENT_VARIANT_FAILED`;
receipt I/O remains `INPUT_CHANGED`. Public worker entrypoints retain purpose/smoke checks
before catalog access; shared admission repeats smoke validation for direct callers.
Submission creates jobs; supervised execution produces staged child evidence.
Neither grants scientific collection or ledger authority.

## EXP-191 runbook

Contract: `guides/size_model_width_design.md`. Only the supervisor runs real-data jobs: one heavy job at a time, never beside the nightly. Every stage takes `--no-ledger`; no code or other agent writes `experiments/LEDGER.csv`, only the supervisor.

### Before the real run

All must be done before the pinned commit, in this order:

- [ ] **`windows` block** ([#3395](https://github.com/yshewchuk/investment-validation/issues/3395)). `spec.yaml` has none, so every stage refuses `windows_invalid`. The report requires exactly the registered periods (it does not check `data_start`). Registered: `data_start: "2023-01-01"`, `emit_from: "2023-07-01"`, `inner_end: "2025-01-01"`, `outer_year: 2025`, and `periods` (`name`, `start`, `end`) `2023H2` 2023-07-01 to 2024-01-01, `2024` to 2025-01-01, `2025` to 2026-01-01. **Supervisor decision:** the [widening design](../guides/experiment_widening_design.md) instead puts EXP-191's first PLANNED row on a widened spec (P4, v15). That also needs [#3326](https://github.com/yshewchuk/investment-validation/issues/3326) (report periods; its `Q_raw` fit-year question, which the widening design does not list as open) and [#3279](https://github.com/yshewchuk/investment-validation/issues/3279). This runbook's dates and month counts are for the registered periods.
- [ ] **Smoke support** ([#3424](https://github.com/yshewchuk/investment-validation/issues/3424)): build it, or the user amends the design.
- [ ] **Stage resume, `model_stage_partial`, T1** ([#3245](https://github.com/yshewchuk/investment-validation/issues/3245), needed before the full run): none is built.
- [ ] **Memory:** each model's sweep of eleven width arms (ten widths and E) is unmeasured against the 8 GB cap ([#3301](https://github.com/yshewchuk/investment-validation/issues/3301) G12).
- [ ] **F pins:** EXP-191 has no pin preflight ([#3285](https://github.com/yshewchuk/investment-validation/issues/3285)): a missing table can refuse mid-stage, after writes. Check that the pins list every quote and rate month that 2023-01 to 2025-12 entries and exits read.
- [ ] **Q10 wording** in `spec.yaml` and the design ([#3177](https://github.com/yshewchuk/investment-validation/issues/3177), [#3399](https://github.com/yshewchuk/investment-validation/issues/3399)): both still say open; the user settled `Q_raw` last (2026-11-30, comment on #3177).
- [ ] **Spec PR** with the above and `preregistered_at`; then the supervisor appends one PLANNED row with its hash. Check: `python3 -c "from experiments import size_mw_prereg as p; print(p.require_preregistration())"`.

Not run blockers, but check: the report's decode budget is untested on real files ([#3236](https://github.com/yshewchuk/investment-validation/issues/3236)); D1-D4, T1 and forecast level, which design section 7 requires, are not in the report ([#3413](https://github.com/yshewchuk/investment-validation/issues/3413)).

### Inputs and run time

Run every stage of a run from one pinned commit in a checkout nobody else changes: receipts hash `experiments/` sources (not `engine/`). Use a fresh `OUT` under `experiments/EXP-191_model_x_width_short_vol/results/`, and keep logs. `EXPECTED` and `CFG` follow the [EXP-188 runbook](../guides/size_pnl_runbook.md); `CFG` adds `exp190_fits_dir`, the directory of the three pinned `fit_YYYY.json`. `F_PINS` is EXP-189's Amendment 1 pins format.

Estimate: **about 35-40 h heavy** (supervisor's figure; not in the design). The design's planning ceiling is 48 h, about 5 GB peak per model (from EXP-189); `spread050` doubles the time. The widening design estimates about 140 h if widened. None is measured on EXP-191.

### Smoke: not runnable yet

The design requires a 50-ticker `--no-ledger` smoke (EXP-189's rule, tag `exp191`) after the PLANNED row, recording time and peak RSS per stage. `run.py` has no ticker or event option ([#3424](https://github.com/yshewchuk/investment-validation/issues/3424), which owes the commands). Do not use a full-population stage as a smoke: it is part of the registered run and scores outcomes.

### Full run

Set `OUT`, `LOGS`, `EXPECTED`, `CFG`, `F_PINS`; run from the repository root:

    mkdir -p "$LOGS"
    RUN="python3 experiments/EXP-191_model_x_width_short_vol/run.py --no-ledger --out-dir $OUT --expected $EXPECTED --sources experiments.size_pnl_sources:build_sources --sources-config $CFG"
    HEAVY="python3 tools/bounded_run.py --heavy --max-rss-gb 8 --"
    $HEAVY $RUN --stage prepare > "$LOGS/prepare.log" 2>&1

Then list the arms to run. Arms sharing a `model_id` run once: run only names that equal their `run_as` (an alias would recompute it).

    python3 -c "import sys; from experiments import size_pnl_receipts as r; print({a: v['run_as'] for a, v in r.load_receipt(sys.argv[1])['arms'].items()})" "$OUT/receipts/population.json"

Run all inners, then all outers, M0 first, one stage at a time. Remove any alias from `ARMS`. The loop stops at the first nonzero exit; check M0's inner log and receipts while it runs.

    ARMS="M0 BC M3 E-log N-log Q_raw"
    F="--f-pins $F_PINS --f-quotes experiments.size_width_f_chains:build_f_quotes"
    for STAGE in inner outer; do for M in $ARMS; do
      $HEAVY $RUN --stage $STAGE --model $M $F > "$LOGS/${STAGE}_$M.log" 2>&1 || break 2
    done; done

Only after every stage's summary exists:

    $RUN --stage report > "$LOGS/report.log" 2>&1

After a stop (see Resume), do not restart the whole loop: run only the unfinished stages, in the same order.

### Arms in parallel

`--model all` replaces one stage's per-arm loop: M0 first, then every other distinct `run_as` arm, each a whole single-arm run writing only `models/<arm>/` (`size_mw_workers`). Run `inner`, then `outer`. `--workers N` (default 1) runs N arm processes and needs `--worker-memory-bytes` (one arm) and `--memory-cap-bytes` (all arms; N x the first must fit), with `bounded_run --max-rss-gb` raised to match. Successful output is the same for any N. For N=5 at the unmeasured 8 GiB bound per arm:

    HEAVY5="python3 tools/bounded_run.py --heavy --max-rss-gb 42 --cores 5 --"
    $HEAVY5 $RUN --stage inner --model all --workers 5 --worker-memory-bytes 8589934592 --memory-cap-bytes 42949672960 $F > "$LOGS/inner.log" 2>&1

The first refusal in arm order stops the rest; with N above 1, later arms may already have committed, and a stopped arm has no summary (its `/tmp` config copy can remain). Do not rerun `--model all` over completed arms: rename each partial `models/<arm>/` first (see Resume), then resume with single-arm commands. Months inside an arm are still serial.

### What to check

After each command: exit 0; the log's `[bounded] exited 0` line (heavy stages); the final JSON line; the artifact. A refusal exits 2 with `{"refused", "message", "reason"}`. Record each stage's elapsed time and last `rss=` (`size_mw` lines report the process peak).

| Stage | Expected outputs | Check in the log |
| --- | --- | --- |
| `prepare` | `population.parquet`; `receipts/bias_ratio.json`; `receipts/population.json`, written last | `window` line shows the registered dates; three `Q_raw loaded` lines; 25 `bias` month lines (2023-01 to 2025-01) and `fallback_months` in `bias end`, each fallback explained; `coverage` per year: `common` above 0, `excluded` and `lost_only` plausible (design section 3: M0 lacks about 20% over a wider window); `stage=prepare end` |
| `inner` | under `models/<arm>/`: `scored/`, `labels/`, `e_choices/`, report inputs, `receipts/tuning_A/B/D/E.json`, `receipts/inner_summary.json`, written last | early, before waiting hours: `receipts/inputs_inner.json` has `fill_model.variant` as intended; `[f_store] entry coverage` precedes month lines; `size_mw inner month done/total`, rate, ETA (about 24 months, 18 output); each month's `C=`, `pool_rows`, `simulated=N of M`; `tuning model=` factors and E `same_k`; `stage=inner end`; JSON `output_months` |
| `outer` | under `models/<arm>/`: `months/` (outer only), `scored/`, `labels/`, `e_choices/`, report inputs, `receipts/outer_summary.json`, written last | `tuning receipts verified=` is 4 per distinct model; 2025 `C=` dates; any `outer gap labels` line; about 18 months, 12 output; BC: 2025-02 onward `bias` lines; `stage=outer end` |
| `report` | `REPORT.md`, `proposed_rule.json` | `stages bound models=` matches the distinct arms; `unavailable=none`; `verdict candidates=29`, `passed=`, `recommendation=`, `variant=`; `stage=report end`; both files carry **POST-HOC (EXP-191, model A)**; 2025 titles say **2025 NOT blind for widths or models** |

`population_mismatch` means an arm simulated other events than M0: stop and report it.

### `spread050`

Required only if a candidate passes in `primary`. It is a second full run of all arms: same commit and inputs, a fresh `OUT` and `LOGS` (reset `RUN`), `prepare` again, and `--fill-variant spread050` appended to `F`, so **every** inner and outer gets it (not `prepare` or `report`). Check the variant in each `inputs_inner.json` and `variant=spread050` in the report. Compare both pass tables and recommendations by hand. `primary` decides; report any difference as sensitive to wide-leg cost.

### Resume

Nothing retries or skips automatically: design section 6's completed-stage skip and `model_stage_partial` are not built (#3245).

- **Completed stage** (its summary exists): do not rerun it; today's code would recompute it.
- **`prepare` without `population.json`:** start again in a fresh `OUT`.
- **Partial inner or outer** (files, no summary): **nothing refuses a rerun in place** (`model_stage_partial` is unbuilt, #3245). It writes into the old directory; old and new files can mix, or differing ones refuse late. So **before any rerun**, rename `models/<arm>/` to `models/<arm>.partial-1` (new suffix each time; keep, never read), then rerun that arm's inner and, after all inners, its outer. Find the cause first; a memory kill needs the supervisor, not a quietly raised cap.
- **`reference_missing`, `inner_incomplete`:** a required stage may simply be unfinished (M0's, or an arm's inner); finish it. Otherwise treat as changed.
- **Changed commit, spec, sources or inputs** (`population_changed`, `tuning_receipt_changed`): restore them, or start a fresh `OUT`. A changed spec first needs an amendment and a new PLANNED row. Never delete or edit a receipt.
- **Report:** a refusal writes nothing. Before rerunning over an earlier report, copy both files ([#3394](https://github.com/yshewchuk/investment-validation/issues/3394)). A decode-budget refusal (`population_changed`, "budget") is the #3236 limit: keep `OUT`.

### Parallelisation

The run far exceeds 15 minutes. `--model all --workers N` fans out arms ("Arms in parallel"); month workers within an arm are not built ([#3519](https://github.com/yshewchuk/investment-validation/issues/3519)). Independent: after M0's inner, other inners; after all inners and M0's outer, other outers (each writes only its `models/<arm>/`). Serial: `prepare`, M0 first, all inners before outers, months within a stage, tuning, summaries, report. Per width: one sweep scores all ten widths and E, which chooses across them, so there is no per-width arm to split off. Memory: each arm process loads its own data, about 5 GB each (EXP-189 figure, unmeasured here), and the whole fan-out is one heavy job whose cap covers all workers. The default, one arm at a time, is unchanged. With equal arm times (assumed), six distinct arms gain 1.5x at N=2 and 3x at N=5.

## RUNUP daily exit comparison

Run `python -m experiments.v2_runup_exits --catalog CATALOG --store-root STORE
--snapshot-id SNAPSHOT --as-of-month YYYY-MM --request REQUEST.json --no-ledger` on a pinned
native snapshot. The command prints one exploratory JSON report (or a refusal)
and exits 0 on success, 2 on refusal. It writes no catalog, ledger or report files.
`--no-ledger` is optional and has no effect; the request must be a regular file.

The closed request has `event_ids` (nonempty unique strings), `fill_alpha` (0–1),
`threshold_units` (`quote_price_times_quantity` or `entry_debit_fraction`) and `arms` (1–8 objects).
Each arm has exactly `arm_id`, positive `target_pnl` and negative `stop_pnl`;
`fixed_day` is reserved for the control. IDs and arm names must be unique.
The existing STR-RUNUP D−14 entry and pre-print exit are fixed; this tool does not
choose a cohort or search thresholds. All events need all held-leg daily marks.

`runup_exit_report.compare_runup_exits(repository, snapshot, *, as_of_month,
document)` exposes the same read-only comparison. Reports include every arm's
entry cost, exit proceeds, mark-based P&L and paired difference from fixed-day,
with contracts, exit reason, ambiguity and reproducibility pins. Fractional thresholds
are signed ratios of each position's positive net opening debit at declared alpha,
not gross premium, percentage points or portfolio returns. They are converted once;
reports include that basis and effective thresholds. Zero/credit entries and unusable
conversions refuse. Absolute requests retain their existing report shape. P&L always
uses quote-price × quantity; bid/ask spread is modeled but commissions, fees and ×100 are not. Daily marks
cannot establish intraday stop execution or a trading advantage.

### Registered single-candidate RUNUP comparison

`python -m experiments.v2_runup_study register` seals one candidate before any
market-data read; `run` re-admits that seal, evaluates or replays, and publishes
immutable no-ledger JSON evidence. Both require `--spec SPEC.json --catalog CATALOG
--store-root STORE --snapshot-id SNAPSHOT --scope SCOPE --as-of-month YYYY-MM`
and repeatable `--event-id ID`. The catalog must already exist; no implicit migration
or current-head substitution is performed. Original spec and exact arguments are
required for replay, even after the scope head moves. The installed source closure
and numerical environment must still match; changed code needs a new registration.

Use the native `ExperimentSpec` document with runner `experiments/v2_runup_study.py`,
a nonblank hypothesis, exactly one named primary arm, seed 0, empty folds and no
input files. Economics are exactly `fill` and `exit`; exit requires `kind: target_stop`,
`trading_days: 14`, explicit `threshold_units` and signed `target_pnl`/`stop_pnl`.
The cohort and thresholds are caller choices. The fixed-day control is implicit
in this runner's contract, not a second attempted variant. No fitting is performed.

`registered_runup.comparison_request` validates without I/O; `register_runup` and
`run_runup` accept catalog/store/repository/spec plus explicit `snapshot` (SnapshotRef),
`scope`, `as_of_month` and `event_ids`. Registration reads canonical event metadata
only. Run rechecks the entire binding before outcome access; terminal replay reads
metadata/evidence but no market payloads. Missing common-horizon marks fail the whole
candidate, with no successful report or survivor subset. Supported scientific failures
become immutable terminals; resource interruptions leave publication resumable.

After argument parsing, the CLI emits one JSON document and exits 0 on success, 2 on refusal (including replayed scientific failure). Argparse errors exit 2 with stderr diagnostics and empty stdout. Run returns
`variant_id`, `run_id`, `replayed`, `outcome`, `receipt` and `receipt_ref`;
`receipt.report_ref` identifies canonical comparison JSON in the artifact store.
Its existing exploratory report schema/mode stays unchanged; the enclosing native
registration/outcome establishes the registered execution. No `REPORT.md` export or
CSV ledger is written; optional `--no-ledger` is an accepted no-op. Both actions forward
`--max-evidence-bytes` (default 16 MiB): registration preflights new binding/catalog bytes
and bounds both stored-evidence checks; run bounds registration/outcome JSON admission.
The public RUNUP helpers require a positive integer budget; None never disables it.
This does not cap market scans or report size; spec files are capped at 16 MiB.
This is reconstructed-history selection evidence, with the daily-mark economics above.
It does not establish OOS validation, as-known prices, threshold-search completeness
or release authority. Multi-arm selection and actual study design remain separate.

## Scientific sweep collection

After sealing a roster, `python -m experiments.v2_gate_collect run` accepts the
`--roster`, `--catalog`, `--store-root`, `--code-root`, `--as-of-month` and either `--no-ledger` or
`--ledger PATH`, with optional `--scope` (default `shadow`), repeatable `--event-id`
and `--purpose` (only `sweep`). It submits the exact sealed jobs, waits for the ordinary running
ops supervisor (up to `--timeout-seconds`, default 3600), and collects terminal
attempts. `collect` submits/revalidates and collects immediately. Neither command
starts or stops a supervisor; timeout leaves workers/jobs untouched.
Both print an index plus its immutable artifact reference when terminal; exit 0
requires every arm to succeed, while pending/incomplete results and refusals exit 2.

`native_sweep_collection.collect_sweep` owns collection; `v2_gate_collect.run_sweep`
adds only waiting on the ordinary supervisor. The collection intent binds mode, ledger
address, sealed roster and collector sources before reading results. Recorded
mode publishes each supported native outcome and successful report, using the
existing replay-keyed CSV sink. Smoke publishes sweep metadata/report artifacts
only, never native outcome/smoke slots, exported reports or CSV rows. Modes have
distinct collection run IDs; their independent recording policy does not change
or resubmit the already sealed child jobs. Repeating either API resumes partial
publication without evaluating or counting any variant twice. A terminal failure
retains completed siblings and permanently leaves that mode's index incomplete.

Immutable roster/source/mode/destination conflicts refuse R6 with recovery context.
Restore the original installed sources and ledger address to replay, or seal a new
experiment identity; existing intent and failed `(id, spec_hash)` CSV rows never change to success.
Never replace an existing collection intent. If import-time source capture failed, start a fresh process after restoring source access; the failed process has no trustworthy baseline.
The inherited shared `source_closure` currently refuses `.py` files over 8 MiB with `INPUT_CHANGED`; collector source admission maps this to `EXPERIMENT_IDENTITY_CONFLICT`. Catalog, artifact, result, failure and report comparison bounds remain enforced.

## Selected outer folds

After explicitly completing native inner trials and calling `SearchTrials.freeze`,
call `magnitude_search_outer.execute_outer_fold(conn, store, repository,
registration, request, plan_ref, outer_year, limits=...)`. Limits use the existing
explicit `memory_bytes`, `cpu_seconds`, `wall_seconds` contract. This library API
refits only that year's frozen inner winner on qualified prior labels (with `winner_rules`, pass `candidate_id=` once per refit unit). Submitted
forecasts alone cannot authorize it. All planned native inner completions,
including permitted candidate failures, are verified before outer execution.

The immutable outer journal owns source bindings, native inputs and full fit evidence.
Returned results contain the selected recipe, evidence IDs, the inputs ID
(training lineage by reference) and evaluation receipt, actual fit count, complete forecast/target pairs, event/forecast counts
and pooled/per-horizon RMSE/MAE; they do not inline all journal evidence. Forecasts
are durably fixed before that fold's evaluation targets open.
Repeating a completed call verifies the original evidence without fitting or
opening native payloads. Any incomplete outer attempt must remain unresolved;
there is no retry, replacement candidate or recovery API in this slice.

`collect_outer_results(conn, store, repository, registration, request, plan_ref, *, input_callback=None, stored_selection=False)`
requires all outer folds complete, returns verified results plus pooled
and per-horizon event-error metrics (plus `refits`, one row per unit, under `winner_rules`). After inventorying every outer terminal/limit,
it verifies the native inner inventory once per call, then independently replays each fold.
`stored_selection=True` (SIZE) checks the stored selection, never refreezing.
No admission is cached across calls. Never launches missing work or chooses
winner using outer results: `prospective_candidate_id` is latest fold's inner
selection. Collection returns only a dictionary; no aggregate
artifact, export or ledger row. CLI below composes these.
No real-data execution, holdout/final access, ledger publication or release
authority is implied.

`magnitude_search_evidence` supplies shared fold input admission, matrix evidence,
forecast normalization and target-receipt validation. Inner wrappers retain submitted
Real/Integral support and their original refusal envelopes; outer wrappers enforce
JSON-native numeric types. The static dependency is included in source seals.

<a id="serial-magnitude-search-driver"></a>

## Magnitude search driver

`python -m experiments.v2_magnitude_search_run` accepts `seal`, `run` or `collect` for the low-level non-qualified request path. Qualified SIZE v2-v12 requests are refused by this CLI and must run through `python -m experiments.size_search` for job/parent containment.
Every action requires `--spec SPEC.json --request REQUEST.json --plan-ref REF.json
--catalog CATALOG --store-root STORE`. Supply the original registered v1.5 spec,
the supported non-qualified request, and its `plan_ref` object (not a command's entire output envelope).
Inputs must be regular, nonsymlink-leaf JSON objects of at most 16 MiB; duplicate
keys and nonfinite JSON constants refuse. The catalog and store must already exist.

Run `seal` explicitly once after preparing the plan; identical seals are safe to
repeat. It binds driver sources in a separate immutable journal slot before any
trial or selection. An already sealed empty library journal is allowed; started
library journals cannot acquire a driver binding retroactively. `run` requires
that exact journal and additionally requires positive integer
`--memory-bytes`, `--cpu-seconds` and `--wall-seconds`. These are per-child limits,
not a reservation or total-search allowance. For example, after choosing limits
appropriate for the machine and experiment:

```bash
common=(--spec SPEC.json --request REQUEST.json --plan-ref REF.json \
        --catalog CATALOG --store-root STORE)
python -m experiments.v2_magnitude_search_run seal "${common[@]}"
python -m experiments.v2_magnitude_search_run run "${common[@]}" \
    --memory-bytes "$MEMORY_BYTES" --cpu-seconds "$CPU_SECONDS" \
    --wall-seconds "$WALL_SECONDS" > search-report.json
python -m experiments.v2_magnitude_search_run collect "${common[@]}"
```

These three search actions accept `--max-registration-bytes` (default 16777216); use an explicit larger finite budget for a larger saved registration. The shared loader validator requires an integer from 1 through `2**62 - 1` before storage access; here the option affects initial registration loading, not saved identity or later read policies. Prediction/gate registration also applies it before reservation, as described above.

`run_search(conn, store, repository, registration, request, plan_ref, *, limits,
collect_results=True, before_dispatch=None)`
is the same orchestration API used by the contained SIZE runner. Only `magnitude_search_request.v2+` and regression-v2
requests may declare `workers` in 1..max(8,usable-CPUs) (omission means 1); a declared
field on a legacy or regression-v1 request refuses before admission. This execution
setting is removed before request hashing and does not change candidate, plan or
trial identities. It traverses outer folds, candidates and inner folds in sealed
roster order. Fresh trials run serially with one worker or in a bounded process
pool otherwise; claimed replay and completed outer replay stay serial (the final collect pools with `workers>1`). Results
are collected in roster order, then the driver freezes selections, evaluates
each selected outer winner, and collects every completed outer fold
(`collect_results=False` skips that collect and returns None; `size_search` run
collects once via `collect`).

Each pool worker starts the same RSS watchdog for its own process, holds at most
one decoded cohort and borrows that cohort read-only across its trials; serial
and public callers still receive detached copies. Each worker launches at most
one fit child at a time; its decoded cohort remains resident while trial records
are verified and published. Both the worker and that fit child have independent
`child.memory_bytes` RSS watchdogs. The process tree can therefore use about
`2 * workers * child.memory_bytes`, plus the driver's own RSS. The admission
check requires `workers * child.memory_bytes <= parent.memory_bytes`; these
per-process limits and admission check do not reserve or cap total host memory.
The SIZE CLI runs parent CPU-availability, memory and file-backed-catalog
checks before committing the shared job deadline and before replay writes.
On memory refusal, a worker stops repeated RSS watchdog interrupts before it
returns the tagged refusal. Worker startup and per-task affinity checks return tagged
refusals; each dispatched trial applies the same unfinished-claim rule as the
serial path. In the trial pool, at most `workers` tasks and status results are in flight at
once, with each batch traversed in roster order. Pool errors cancel pending
work; active fit children are stopped and reaped before workers exit.
Valid candidate failures are excluded by the sealed policy; all-candidate failure
refuses. It never chooses a winner from outer scores.

With `workers>1`, fresh outer refit units also run in `worker_pool.ordered_map`
(`workers=1` keeps the serial parent loop). The parent first admits the frozen
selection, runs each fold's shared comparison once and, for diagnostic registrations, fixes the job deadline.
Each worker refuses `EXPERIMENT_IDENTITY_CONFLICT` before writing unless the
stored selection matches the parent's hash, then writes only its unit's slots.
The admission and per-worker RSS bound are those above. The first failing unit
in unit order is raised and the pool is terminated; units then in flight stay
unfinished claims, which refuse on resume.

With `workers>1`, `collect_outer_results` (direct calls, the SIZE and IV
reports, and `run_search`'s own collect) also replays its (fold, unit) slots in
that pool; `workers=1` keeps the serial loop and the report is identical.
Admission comes before selection checks or replays: the schema check and plan
read, the `workers` value, then CPU count, `workers * child memory <= parent memory`, a
file-backed catalog (`INVALID_EXPERIMENT_SPEC`) and the plan-reference size
bound. Workers open the catalog read-only and refuse
`EXPERIMENT_IDENTITY_CONFLICT` unless the stored selection hashes to the
parent's. They return replayed inputs only for units feeding `input_callback`,
which the parent calls in unit order; blends and metrics stay serial. The first
failing unit in unit order is raised, the pool is terminated and no report is
returned. Collect writes nothing, so rerunning after a failure is safe.

Repeating `run` reconciles publication only when the original native start and
post-exit child result are both durable, using exactly the original limits.
Unfinished inner claims without that result, unfinished outer claims, or premature
selections refuse before fitting. All claimed inner results and completed outer
results are verified before fresh fitting. No reset, claim takeover, fit retry,
replacement candidate or source-binding migration is performed. The installation
must match registration, plan and journal; install the complete implementation
before registering/sealing, rather than reusing older source-bound evidence.

`run` and `collect` exit 0 with one canonical `magnitude_search_outer_report.v1` JSON
document, preserving its `result_id`, all fold predictions, metrics and provenance.
The stdout budget is 64 MiB of UTF-8 including the newline: excess refuses with
`RESOURCE_LIMIT_EXCEEDED` before any report bytes are printed, without truncation
or undoing completed records. Output staging uses disposable temporary storage.
The selected stdout stream consumes each chunk using reported progress, then flushes before returning.
Zero/unavailable/invalid progress and write/flush errors propagate without a second document; staging closes without closing caller-owned stdout.
Typed refusals exit 2 as `{"refused": <Problem>}` with original fields; pre-emission
filesystem/SQLite errors are redacted as `RESOURCE_UNAVAILABLE`. Parser errors
exit 2 on stderr; incidental Python progress also goes to stderr.

`collect` verifies the driver seal, opens the catalog read-only and never starts
or repairs work. The existing report hash covers scientific results; the separate
driver seal, whose hash `seal` returns as `driver_id`, supplies driver provenance.
`seal_search_run(..., clock=...)` exposes the explicit seal as a library API.
`seal` and `collect` reject resource flags. Optional `--no-ledger` is a no-op:
all modes exclude ledger/outcome publication, final holdouts, releases and orders.

Native inner recording normalizes each successful forecast submission once within
the recording call, reusing that local value for its completion digest and publication.
This adds no cross-call cache: fresh reads, validation order and receipt verification remain unchanged.

## Qualified SIZE v2 development entrypoint

The qualified-panel route is additive: old v1 search and source-free v1/v2
previews are not silently upgraded. It requires an explicitly built v3 panel,
its exact eligible-history artifact and a fresh native v1.7 experiment/arm.
This is a causal research refit, not byte-identical production reproduction.
Historical publication/event-schedule knowledge remains reconstructed/unverified.
No command below authorizes real data access, providers, registration, execution,
final holdouts, release or merging. The user separately authorizes local data runs.

**Developer synthetic checks (no private datasets):**

```sh
python -m pytest tests/v2/research/test_size_comparator.py tests/v2/research/test_size_paired_report.py
python -m pytest tests/v2/research/test_size_search_integration.py
```

The integration fixture creates synthetic native sources, materializes both
qualified artifacts, executes 33 candidates on one inner fold (102 search fits
including the outer refit), and checks deterministic no-refit replay. Its tiny
cohort correctly makes the 500-row incumbent unavailable; separate synthetic
500-row numerical tests establish native OLS+MLP parity, while report tests
establish exact matched metrics and clustered bootstrap arithmetic.

**User-local preparation:** inspect `SUPER_SIZE/request.v2.example.json` and
`SUPER_SIZE/spec.v2.example.json`. These concrete syntax fixtures use synthetic
identity tokens, not usable data references or recommended resource budgets.
Replace every snapshot/plan token with exact locally admitted artifacts, choose
an unused experiment/arm, and measure resource limits in a separately authorized
pilot. Keep fixed H/HM/HMO grids, 1/3/5 clocks and 30-day policy. The three-outer,
six-inner example requests 603 search fits, 9 comparator logical/18 component
fits, at most 612 logical/621 component fits total; another schedule differs.

Write `panel-request.json` with the exact original public `size_panel` request:
`feature_snapshot_id`, `history_snapshot` and `price_history_snapshot` are native
snapshot ID strings; retain `as_of_month`, `policy`, `event_ids`, `horizons`,
`history_start`, `source_start`, `limits` and `metadata_limits` from materialization.
Do not pass a producer ID. Both arms consume this same stored clean history.
No builder runs from the search worker. Preserve actual label anchors and frozen
membership; do not relabel annual evaluation as protected confirmation.

```sh
COMMON="--spec spec.json --request request.json --catalog /local/catalog.sqlite --store-root /local/store --no-ledger"
PREP="--panel-request panel-request.json --scope frozen-development --training-start 2010-01-01 --labels-before 2025-01-01"
python -m experiments.size_search preflight $COMMON $PREP > preflight.json
python -c 'import json; print(json.dumps(json.load(open("preflight.json"))["receipt_ref"]))' > receipt-ref.json
# Only after separate local registration/execution authorization:
python -m experiments.size_search register $COMMON $PREP --receipt-ref receipt-ref.json > registered.json
python -c 'import json; print(json.dumps(json.load(open("registered.json"))["plan_ref"]))' > plan-ref.json
python -m experiments.size_search seal $COMMON --plan-ref plan-ref.json
python -m experiments.size_search run $COMMON --plan-ref plan-ref.json > comparison.json
python -m experiments.size_search report $COMMON --plan-ref plan-ref.json > verified-comparison.json
```

Preflight checks actual stored admission, schedule feasibility and label windows,
not a memory/performance promise. CLI parent resident memory (RSS watchdog) and
parent/job wall ceilings are enforced; child CPU/resident memory/affinity/wall are
contained by the existing worker. Child memory must not exceed parent memory. Library callers
must provide parent containment themselves. Build limits are not consumed or
measured here because artifacts must already exist. Reports state these limits.
Progress/RSS goes to stderr; stdout is JSON. No `--ledger` mode exists.

Every candidate attempt precedes selection; infrastructure failure blocks it.
Completed runs replay exact evidence without refitting. An interrupted start
without durable result is not retry permission: preserve the journal and diagnose
it; never reset claims or raise caps automatically. Changed bindings require new
artifacts/experiment identity. Comparator masks can cause explicit abstention;
no history-mean substitution conceals an unavailable incumbent. Main pairing
uses the selected horizon subset (all three horizons by default); broad coverage,
exclusions and history-mean metrics remain visible. Bootstrap intervals do not
erase prior adaptive design reuse.

The first execution stores one immutable job deadline in the existing journal.
The legacy search CLI rejects qualified requests; use the SIZE entry point above.
Registration and replay share the native 16 MiB evidence cap; reports require the exact driver seal.
Resuming cannot reset it or enlarge child limits; completed read-only reports
remain available after expiry. Inner ElasticNet convergence, coefficients and
selected-column evidence are included in the report and retained in bounded
journal receipts; `magnitude_search_records.read_record(conn, store, run_id, slot)`
reads the reported execution slot with the existing 16 MiB record bound.

Start a fresh process after code changes: installed source identity is captured
at import and checked before preparation/replay, refusing subsequent tree drift.
This assumes stable process startup, not proof of arbitrary stale prior imports.

The panel-request wire envelope is closed and typed before source/catalog access.
Source seals include the dynamic fit-worker entrypoint and its estimator imports.
Child jobs count inner candidates + outer challengers + outer comparators:
the 603-search-fit example has 204 children, even if every comparator abstains.


## SIZE real-data preparation (`size_prep_inputs`)

Library-only helpers for preparing SIZE inputs inside a caller-supplied write root. They grant no data-run, registration, fitting or final-holdout authority; the user authorizes local runs separately. Holdout, embargo and fold-cutoff controls are never reimplemented here: they stay in `ExperimentHoldouts` (3% random plus rolling six months), `eligibility_policy` (`grouped_ticker_embargo.v1`, 30 days) and the registration's metadata folds, consumed by `eligible_history` and `size_panel`.

**`tier1_history_manifest.v1`** `{schema_version, session_ceiling, entries, manifest_id}`; each entry is `{ticker, key, fetched_at, body_sha256}` (sorted by ticker, one per ticker). `manifest_id` is `content_hash` of the other fields. `build_manifest(source_root, *, session_ceiling, tickers, allow_exclusions=False)` pins, per explicit ticker, the entry the existing Tier-1 rule would pick (newest successful `yfinance` `history period=max`); `allow_exclusions` must be a boolean. `pinned_history_fetcher(source_root, manifest)` returns a no-network fetcher with the `tier1_yfinance_history_fetcher` shape; it serves only pinned entries and re-verifies on construction that each key still exists with the same `fetched_at`, status 200 and body hash, and `fetch` re-hashes the bytes it serves (`INPUT_CHANGED` on mismatch). Outside the manifest the default fetcher returns `legitimate_empty` (never newest-wins); strict mode refuses unpinned refresh targets, except that v2 admits empty history only for its explicit exclusions. Legacy `generate_bounds` rejects v2, so exclusions cannot enter that write-root path.

**Workspace exclusion admission.** `build_manifest(..., allow_exclusions=True)` emits `tier1_history_manifest.v2` with a sorted `excluded_tickers` list for requested tickers without a Tier-1 entry. Before reading the workspace snapshot, `admit_manifest(workspace, scope, manifest, *, clock)` calls `resolve_size_scope_snapshot` to validate the workspace handle and scope; invalid inputs refuse `WORKSPACE_REFUSED` without source reads or writes, while unexpected snapshot-read failures map to `WORKSPACE_REFUSED` / `storage_failure`. It checks exclusions against the pinned snapshot's `earnings_events` table with a 64 MiB pre-decode object cap per fragment before any admission writes. After event checks, it records a workspace-local scope-head pin, the manifest object and the admission read pin. An excluded ticker with an event, or an exclusion list when that table is absent, refuses `PUBLICATION_REFUSED`; an oversized event fragment refuses `RESULT_LIMIT_EXCEEDED`. The legacy write-root `generate_bounds` rejects v2 with `WORKSPACE_REFUSED`.

**Two dates, never merged.** `session_ceiling` bounds the market sessions used: it must equal the refresh `as_of`, which truncates each series. `fetched_at` is the retrieval vintage of the pinned bytes and may be later than the ceiling. Close prices are split-adjusted as of retrieval, so a late `fetched_at` is reconstructed provenance, not a point-in-time vintage.

**`generate_bounds(...)`** runs `run_computed_moves_refresh(..., include_source_bounds=True, use_cached_receipts=False)` with the pinned fetcher against `<write_root>/catalog.sqlite` (must exist and resolve directly inside `write_root`, opened with the migrating `open_catalog`); `write_root` must be a literal non-symlink path and unrelated (equal, ancestor or descendant) to every path in the required `production_roots` argument, which must be non-empty; the object root is `write_root` itself; its input document and the supervisor lock are written there only. The refresh regenerates `computed_moves` for the snapshot's own refresh targets (each must be pinned; an unpinned target refuses before commit), adds the `computed_move_bounds.v1` sibling table, and commits one new snapshot that advances the selected scope's head in that write-root catalog (catalog rows and objects included); it writes nothing outside `write_root`.

**`size_prep_provenance.v1`** `{schema_version, label: "reconstructed", refresh_noop, session_ceiling, manifest_id, manifest_entry_count, entry_count, earliest_fetched_at, latest_fetched_at, entries_fetched_after_ceiling, source_snapshot_id, bounds_snapshot_id, record_id}` is written to `<write_root>/size_prep/provenance-<hash>.json` (atomic rename) and returned. `entry_count`, `earliest/latest_fetched_at` and `entries_fetched_after_ceiling` describe only the pinned entries the refresh actually served (`manifest_entry_count` is the whole manifest); a no-op rerun that re-fetches the same bytes reports them for that run. `source_snapshot_id` is the pre-refresh parent; `bounds_snapshot_id` is the refresh result (equal to the parent, with `refresh_noop: true`, if the refresh committed nothing; this is accepted only when the head already carries source bounds, so a rerun after an interrupted earlier run records the parent that already holds the bounds, not the original pre-bounds source).

| Failure | Code |
|---|---|
| Malformed manifest, ceiling, ticker list, non-boolean `allow_exclusions`, or `catalog.sqlite` not directly inside `write_root` | `INVALID_REQUEST` |
| Requested ticker has no eligible Tier-1 entry at build; or, in `generate_bounds` (strict fetcher), a refresh target not pinned in the manifest (refused during capture, before any commit) | `SOURCE_NOT_FOUND` |
| Empty manifest without an explicit nonempty v2 exclusion list | `INVALID_REQUEST` |
| Invalid workspace handle or scope during admission (before source reads or writes) | `WORKSPACE_REFUSED` |
| Unexpected workspace snapshot read failure during admission | `WORKSPACE_REFUSED`, `storage_failure` |
| Pinned event fragment exceeds the 64 MiB scan object cap (before decoding that fragment) | `RESULT_LIMIT_EXCEEDED` |
| Excluded ticker has an event, or exclusions cannot be checked because the pinned snapshot lacks `earnings_events` | `PUBLICATION_REFUSED`, `excluded_ticker_has_events` / `event_coverage_unavailable` |
| `source_root` not an existing directory (`build_manifest`, pinned fetcher, `generate_bounds`) | `INVALID_REQUEST` |
| Sidecar or cache body not a regular file (symlink, FIFO), sidecar above `MAX_META_BYTES` (1 MiB), an unreadable file, or a corrupt gzip body; each file is opened once with `O_NOFOLLOW|O_NONBLOCK`, checked with `fstat` and read through a byte cap (non-JSON sidecars, and sidecars whose `key` differs from the file name, are skipped as not entries). Scans and generation log bounded progress (every 100,000 sidecars: count, rate, ETA bound, RSS) to stderr | `SOURCE_INVALID` |
| `write_root` a symlink path, empty `production_roots`, or `write_root` equal to, containing or contained by a production root; unhashable or non-string ticker entries | `INVALID_REQUEST` |
| Refusals raised by the shared refresh (`computed_moves_command`: missing scope head, held supervisor lock, input or contract mismatches) | propagated unchanged |
| Refresh was a no-op and the head carries no source bounds | `PUBLICATION_REFUSED` |
| Decompressed cache body above `MAX_BODY_BYTES` (64 MiB), or more than `MAX_SIDECARS` (2,000,000) sidecars scanned | `RESOURCE_LIMIT_EXCEEDED` |
| Pinned entry missing, `fetched_at`, status or body hash changed | `INPUT_CHANGED` |
| `as_of` differs from `session_ceiling` | `INVALID_REQUEST` |
| Another supervisor holds the write-root catalog | `RESOURCE_UNAVAILABLE` |

## Distribution premium-funded book

`distribution_book.funded_book(intents, quotes, *, config, report_end)` consumes unique event/ticker/date intents with an immutable selected flag and separate total-USD entry/exit quotes. The caller owns native clocks, contract identity, multiplier/quantity, quote quality and all costs; the book checks the supplied quantity/multiplier and limits but does not price or authenticate quotes. It returns `distribution_book.v1` with per-event dispositions, settlement curve and summary, leaving inputs unchanged. Invalid supported inputs/arithmetic refuse `INVALID_EXPERIMENT_SPEC`; there is no source/storage I/O, source admission, retry or partial publication. After those checks it projects normalized opportunities into the [shared premium-settlement core](../engine/v2/evaluation/ARCHITECTURE.md), maps bucket refusals back to `ticker_cap`, and rejoins detached event/quote metadata. Core `CONTRACT_MISMATCH` retains the book’s existing fixed error envelope; other failure codes and unexpected errors propagate. The adapter still owns bounded stage/action progress.

Premium/capacity remain reserved through calendar-day settlement, not merely exit. Explicit same-time ordering and lexicographic event IDs resolve competition; no fractional contracts. Entry debit includes supplied entry costs. `report_end` must cover every supplied scheduled exit and its settlement date: either date beyond it refuses the whole input, even with missing exit cash. This is a complete-report-horizon contract, not an interim report of trades scheduled to close later. Missing entry is an execution refusal; missing exit cash with covered dates remains funded and unknown through report end. A trade's future exit availability does not change its own frozen selection or entry affordability; earlier realized settlements do affect cash available to later entries. Exact decimal-spelling Fraction arithmetic avoids comparison epsilons; O(n log n) time and O(n) workspace, bounded-cadence stderr progress.

Closing costs may produce negative cash, so this is not a fully fee-reserved executable allocator. Equity/drawdown use settled P&L with open positions displayed at debit cost, not mark-to-market or Sharpe. Full net profit per common opportunity is unavailable with unresolved positions; zero funded trades are not evidence of profitability/capacity. No production ledger, eligibility policy or holdout authority.

## Distribution explicit policy

These are additive policy contracts for the distribution experiment, not a runnable experiment. `validate_request(request)` returns a deep-detached closed `distribution_run_request.v1`; `validate_book_config(config)` returns a detached flat book policy. Pure helpers `number(value, positive=False)` and `require(condition)` serve this module family. Unknown, missing or unsupported inputs refuse `INVALID_EXPERIMENT_SPEC`; no repair, economic defaults, source reads, writes, retries or eligibility decisions.

Required request fields: quote snapshot ID; alpha grid (including 0/0.25/0.5) and primary alpha; existing bridge/benchmark ArtifactRefs by outer year; required arms and strict-benchmark flag; economics; book; selector policy/positive minimum net EV; report end; uncertainty; risk; parent/job limits; maximum opportunities; h1 decision horizon; reconstructed-snapshot availability policy. Required primary arms are histogram/same_mean/matched_point. Optional incumbent/gate coverage is enforced later by metadata preflight, not certified by this validator.

Economics are USD with standard multiplier100: commission/exchange fee per contract/leg/side, minimum fee per two-leg side, adverse per-share/per-leg slippage and maximum relative spread. Alpha already represents spread pricing. `unsupported_native_standard` and `not_established_no_depth` disclose that native adjustment identity and executable depth/volume capacity are not established; validation does not detect adjusted contracts.

Book fields are initial cash, positive integer contracts/trade, maximum trade/ticker debit, maximum concurrent positions, calendar-day settlement delay and explicit same-time settlement/entry order. These do not promise a production allocator or executable fee-reserved portfolio. Uncertainty requires seed, resamples, fixed block days/origin and confidence. Risk requires minimum USD uplift per common opportunity, maximum whole-book loss, maximum settled drawdown and funded-outcome completeness floor; later checks are diagnostic, not stops/promotion.

The initial selector is `fixed_preregistered_net_ev.v1`, with a caller-supplied positive USD threshold. It does not guarantee top-20% coverage or learn thresholds from outer outcomes. All numeric economic/resource values must be chosen before a real run; this PR authorizes none. Stdlib validation and the existing native limit/ArtifactRef contracts cover the need without a new dependency or framework.

## Distribution native market adapter

Public `distribution_market.read_bridge(store, entry, fold)` requires a matching entry/fold outer year before CAS, then validates an existing PayoffLineArtifact: STR-THRU/abs_move/exact alpha, finite coefficients/residuals, n>0 and canonical nonempty window with `window_end < cutoff <= outer training cutoff`. Both artifact readers enforce the existing 0<byte_size<=16MiB request limit before storage reads; referenced benchmark row shards retain the existing shared loader contract. It fits no bridge. `read_benchmark(store, entry, fold)` reads optional `distribution_benchmark.v1` with outer year, canonical training cutoff, h1/native-source-session policy and existing `distribution_benchmark` shard descriptor. Rows exactly cover the fold: event_id, finite nonnegative nonempty incumbent_magnitudes or null, Boolean gate_selected or null. Missing entry returns no benchmark; origin/declared causality are assumptions, not authenticated source proof or current-strategy parity.

`decision_quotes(repository, snapshot, events, alphas, economics, *, calendar=None)` reads only D−1 chains, derives sessions from native h1 forecasts, requires the planned decision date to equal the h1 source-session ceiling, and selects contracts once per alpha. One calendar/decision-chain read serves all alphas; a supplied run-local calendar avoids repeated construction. Unplannable events are absent from the quote map; callers must rejoin their original cohort and treat missing map entries as abstentions, not drop opportunities. Planned events with missing decision quotes retain explicit None values. `outcome_quotes(repository, snapshot, decisions, alpha, economics, contracts)` must be called only after intents are frozen; it prices the exact D−1 leg pins at D0/D+1, not newly ATM legs, retaining missing entry/exit values. This low-level adapter does not enforce orchestration order itself or apply `replay_one` future-survivor filtering.

`side_cost(economics, contracts)` returns USD per two-leg side: per-leg/contract commission+exchange fee subject to a side minimum, plus adverse per-share/per-leg slippage. It checks positive plain-integer quantity, USD/standard integer multiplier100, finite nonnegative consumed costs and the computed side cost. Outcome pricing checks these before quote reads; both quote readers check finite nonnegative relative-spread limits before native reads. Both quote readers reject nonfinite, Boolean or out-of-range alpha outside [0,1] before calendar/chain reads. The relative-spread limit gates decision/entry quotes only; pinned adverse exits remain priced to avoid hiding realized losses, not as proof of executable liquidity. Alpha already prices spread; no double spread surcharge. Native adjustment identity, depth/volume/quote-age capacity and production allocator parity are not established. The preceding request contract still owns the full closed policy schema.

Uses native plan_events/ChainSnapshot/price_structure/ChainIndex, existing ArtifactStore/shards and stdlib/Pandas; no new dependency, reader, registration, provider call, persistent cache or eligibility policy. The documented reference-size/identity/clock and consumed cost/quantity checks refuse `INVALID_EXPERIMENT_SPEC`; native artifact/storage and unexpected malformed-document errors propagate. Other policy fields and native event shape retain the preceding validated-request boundary rather than duplicate its full schema. Unpriceable/missing quotes return unavailable values, never fabricated zero proceeds. Read-only helpers publish nothing, offer no retry/partial transaction, and grant no fitting/holdout authority. Iteration logs bounded progress; memory scales with supplied event/cohort/quote reads and remains caller-contained.

## Distribution paired report

`paired_report(opportunities, books, *, seed, resamples, block_days, block_origin, confidence)` accepts a list of unique event_id/ticker/decision_date opportunities and arm→`distribution_book.v1` documents (or None). Every available arm must cover the exact same event set, book configuration, report end and event/ticker/decision clocks. Comparable pricing, fees, slippage and quote policies remain the caller’s responsibility; these economic identities are not present in the book document. It returns `distribution_paired_report.v1` with detached arm summaries, contrasts and explicit uncertainty settings. Invalid supplied shapes, status/value semantics, alignment or nonfinite numerics refuse `INVALID_EXPERIMENT_SPEC`; unexpected programming errors propagate. There are no source reads, writes, partial publication, retries or admission authority.

Event dates must agree between arms even when their decision dates match. For the producer's unplanned abstention (`decision_at=None`), the known `event_date` supplies only the calendar-grouping fallback; it is not an invented decision date or proof of historical availability.

| Paired-report condition | Outcome |
| --- | --- |
| Invalid book policy, shape, finite-value/status semantics, cohort/clocks or uncertainty parameters | `INVALID_EXPERIMENT_SPEC`; no report publication or source/storage writes. Book policy admission reuses `validate_book_config`. |
| Missing arm, unresolved paired outcome or fewer than two clusters | Explicit unavailable/incomplete contrast or interval, not a zero-return substitute. |

Histogram minus same_mean is primary; matched_point/incumbent/gate are secondary. Net deltas use total USD per common opportunity, not a selected-winner denominator. No-trades/refusals are zero; unresolved funded events are unknown. Any unresolved paired outcome disables the full-opportunity contrast, while scoreable-only diagnostics retain explicit exclusions. Missing arms are unavailable, not zero-return books.

Fixed occupied calendar blocks and ticker clusters resample whole-event paired deltas with a ratio-of-sums mean. Fewer than two clusters yields an unavailable interval. These intervals condition on the realized allocation and supplied fitted results; they do not refit models, replay competing cash allocations, correct multiple testing, establish executable capacity or support promotion/current-strategy superiority. Seed, resamples, confidence, block origin and block width are mandatory caller choices. Complexity is O(events log events + resamples × clusters) time and O(events + resamples) working memory per contrast; bounded-cadence stderr progress covers resampling.

`magnitude_candidate_fit.fit_candidate` is the guarded lazy compatibility wrapper of shared
`engine.v2.models.training.magnitude_candidate.fit_candidate`; SIZE recipes,
results, both no-fit guards and errors remain unchanged. The SIZE execution route dispatches
directly to the shared fitter, so this wrapper's typed missing-floor refusal is test-only;
gamma's 0.01 floor is generated by the canonical candidate recipe and applied by shared training.

### Distribution declarations (Bundle B prerequisite)

`distribution_candidate_recipe.candidate_recipe(feature_set, classifier_variant="raw")` declares one explicit v3 H/HM/HMO feature subset, native seven-leaf HGB point recipe and matched log-loss classifier, the existing 81-bin output, train-only empirical tail policy and uncalibrated/no-smoothing/absent-zero policy. The marker-free default is raw; `regularised_v1` changes only L2 and early stopping and carries that marker, while validation refuses an explicit raw marker or unknown variant. `validate_candidate_recipe` returns detached installed semantics with exact canonical identity; neither is preregistration, fitting or native admission. `fit_budget` counts two estimator fits per declared inner/outer fold and each of horizons 5/3/1. Histogram trees use the conservative 81-per-iteration ceiling, not actual binary counts. Its child-limit syntax reuses the public executor validator; additional calibration/incumbent/payoff fits, preparation, memory feasibility and parent/job containment are excluded. `trial_identity` hashes recipe, opaque context/fold/input/budget references, role and horizon; references authenticate no rows, clocks, grouped eligibility or authority.
`distribution_class_support.training_support` requires 81 nonnegative integer counts and at least two observed bins, returning detached counts/classes/sample total and one tree per binary iteration or one per observed multiclass. `class_histogram` maps explicit distinct class labels positionally (including unsorted labels), pads absent bins with zero and delegates probability/tail validation to the numerical histogram owner without smoothing or repair. These source-free helpers use public feature/native model recipes, `distribution_candidate_recipe.validate_candidate_recipe`, foundation hashing, native errors and numerical histograms; the plan/journal below consumes recipe identities, while both fresh numeric fitting and admitted fit replay consume the shared class-support decision; synthetic tests cover both. These declarations add no registration/CAS transport, journal, reader, eligibility or holdout policy and create no executable plan or resource reservation. Outputs have fixed feature/class dimensions, not row payloads; no input-byte/allocation cap, I/O, cache, writes, transaction or retry is provided. Omitted required arguments raise Python `TypeError`.

| Distribution declaration condition | Outcome |
| --- | --- |
| Malformed/changed recipe, references, class mapping, counts or resource syntax; insufficient fit/tree caps | Nonretryable `INVALID_EXPERIMENT_SPEC`; insufficient caps instead use `RESOURCE_LIMIT_EXCEEDED`. No partial plan or execution. |
| Fewer than two observed classes; malformed histogram probabilities/tail | `EXPERIMENT_VARIANT_FAILED` for degenerate support; numerical owner's `CONTRACT_MISMATCH` propagates unchanged for probabilities/tail. |

### Distribution native admission

`distribution_plan.prepare_plan(conn, store, own_registration, source_registration, source_request, source_plan_ref, recipe, budget_caps)` returns `(distribution_plan, verified_native_source_plan)`. It verifies a distinct native v1.0 distribution run and compact SIZE v1.7 source registration, matching snapshot/scope/holdout month/membership/event roster, seed-zero computed-move ownership and outer years. The registered runner must differ from SIZE's; its installed source closure/environment and the distribution implementation are bound. Bundle D owns the genuine `distribution_run.py` runner/activation checks; its operator prepares a matching owner without changing B source policy.
The public native search-plan reader reconstructs and verifies exact source/fold metadata; its candidate schedule, request-bound selection and execution budget are not distribution policy. No SIZE execution is required. Both registration byte strings retain the 16 MiB ceiling before decoding; native v1.0's flat event roster must fit that existing bound. Oversize refuses, without copying v1.7 packing, raising caps or duplicating panel/metadata payloads.
`distribution_plan.v1` binds both registration refs/run/variant IDs, source plan ref/ID, qualified context ID, recipe, installed sources/environment and derived raw-pair budget. The identity contains no event/feature rows; actual inner/outer schedule counts replace caller fold counts. The returned native plan is invocation-local metadata, not copied into distribution evidence. These are raw-pair limits only: calibration/control fits and whole-job feasibility remain excluded until explicitly budgeted.
`DistributionTrials` takes the same arguments plus `repository`, with detached request/recipe/caps. `seal(clock=...)` revalidates dependencies and explicitly initializes the existing magnitude-search journal migrations, then appends the immutable plan in `distribution:seal` under the distribution run ID. Exact seal replay is idempotent; different plans refuse. No new store, catalog schema, registration version or holdout policy is introduced.
`start(role, outer_year, inner_year=None)` internally selects an exact native inner or normalized outer fold. Its identity includes the full fold, enclosing outer year and role; all three horizons remain together. Before claiming, it requires a callable repository `resolve` entrypoint without invoking it; this shape check does not pre-read or certify source availability/integrity. A create-only `distribution:start:<fold_id>` claim precedes public `fold_inputs` and any fresh training outcome read. Central qualification owns protected/future exclusions and authentic label anchors; the adapter does not filter eligibility itself.
Only after full native admission are feature rows projected to the recipe's installed H/HM/HMO columns. Existing `publish_inputs` writes immutable cohort shards; `distribution:admission:<fold_id>` commits their manifest, actual inputs ID, qualified-context/recipe/budget-bound horizon identities and status `admitted`. The receipt returns detached reference metadata, not labels, forecasts or a completed fit. No source outcome or private-data authority follows from calling recipe/plan constructors.
`read_admission(...)` revalidates registration/plan/claim identity and uses public `load_fit_inputs` to verify stored training/feature shards before returning the exact receipt. It does not reopen native outcomes, refit, repair or claim execution completion. It can read previously admitted training bytes, so it is not a metadata-only storage operation. Each call revalidates; no cross-call admission cache is added.

| Distribution admission condition | Outcome |
| --- | --- |
| Malformed recipe/caps/fold selector or missing/noncallable repository `resolve`; insufficient raw-pair caps; either registration over 16 MiB | `INVALID_EXPERIMENT_SPEC`; insufficient caps or oversized registration use `RESOURCE_LIMIT_EXCEEDED`, before a claim. Omitted arguments retain Python `TypeError`. |
| Verified registration/source-plan ownership, population, clock or installed digest mismatch; absent/changed seal or stored receipt; duplicate start or unfinished admission replay | Identity comparisons refuse `EXPERIMENT_IDENTITY_CONFLICT`; no new outcome read or automatic restart. Missing journal migrations retain native `INTEGRITY_FAILED`; dependency verification failures propagate their native errors. |
| Retryable `OpsError` or `DataError` during native fold admission, cohort publication or admission-record append after a successful start claim | Nonretryable `EXPERIMENT_IDENTITY_CONFLICT` with a fixed interruption message and no original details; the single-use claim cannot restart. Published unreferenced shards may remain. No release, retry or whole-operation rollback is introduced. |
| Failure before a successful start claim (including missing/oversized implementation source, `INPUT_CHANGED`), nonretryable `OpsError`/`DataError`, untyped error, or failure during `read_admission` | Original failure and retryability propagate. Existing append transactions own atomic associations; an already committed claim stays consumed, and replay verifies stored evidence only. |

Current consumers are the C adapters below and synthetic unit/native-catalog tests. Dependencies are native registration, public SIZE plan/fold admission, shared cohort publisher/loader and immutable journal/migrations, foundation hashing/CAS, installed fingerprints and bounded stderr stage logging. This admission boundary adds no estimator, provider, CLI, final read or production path. Native v1.7 hydration and cohort processing retain their existing bounds; this adapter does not establish memory feasibility or add a scheduler. C below supplies causal OOF/result contracts; D must supply a narrow bounded distribution-worker dispatch rather than coercing histogram output into scalar `SearchTrials` forecasts.

### IV causal incumbent numeric policy

`iv_crush_comparator` maps nine legacy `or_*` names to the qualified daily-state aliases;
`pre_iv30`, `pre_iv10`, `pre_exern_iv30`, `pre_exern_iv10` read the supplied horizon
row’s `iv30`, `iv10`, `exern_iv30`, `exern_iv10`, never future pre-print target fields.
`abs_dist_high` is `abs(dist_high)`; the other 27 inputs retain their native names.
No units are rescaled. This is a causal refit, not exact legacy population reproduction:
no source-level `n_prior>=4` filter is invented beyond the explicit native recipe.
`forecasts` accepts admitted indexed feature rows, a training-only DataFrame, fold/plan
metadata, the exact recipe and a progress callback. Each eligible horizon constructs
a fresh one-thread native HGB (learning rate 0.06, 300 iterations, seed 20260829).
`fit_evidence` reuses shared ordered matrix hashes and marks eligibility, not actual
estimator entry. Incomplete rows abstain; missing required projected fields refuse.
Estimator errors propagate without retry or partial returned results. Registry metadata
is the only file input; numeric fitting opens no repository, provider or target source.

```bash
python -m pytest tests/v2/research/test_iv_crush_comparator.py
```

### Durable IV comparison

`iv_crush_comparison_run.execution` and `validate_result` provide only the closed
IV recipe/result policy to `size_comparison_run.execute`; there is no second journal,
transport or executor. The existing child opens only training/feature shards and
ACKs each immutable fit marker. Before any selected outer target opens, comparator
forecasts, abstentions, training mean and per-horizon component counts are durable.
Fresh native admission precedes the create-only comparison claim; an incomplete
claim refuses before readmission, publication or fitting, with no retry/takeover.
Each child rechecks the unchanged whole-job deadline. Completed IV comparison
replay reads stored cohort evidence only, under both no-fit guards, without reopening
source labels or starting a deadline. Missing/changed recipe, fold, limits, target,
result shape or fit evidence refuses `EXPERIMENT_IDENTITY_CONFLICT`. The driver seal
also refuses already-started IV comparison work. The dedicated CLI below uses this
path; no actual study, feasibility or release claim follows from its availability.

### IV development report

`iv_crush_search_report.collect` admits the exact IV driver and collects completed
outer/comparison evidence once; missing work refuses, never falls back to execution.
It returns the selected-only search, candidate diagnostics/accounting, actual
comparator fits and configured resource counts. IV timing stays explicitly unknown.
`iv_crush_paired_report.paired_report` pairs complete forecast events across every
selected horizon, then joins the complete admitted IV labels. It reports signed
RMSE/MAE/bias, challenger-minus-incumbent loss differences and year/horizon breakdowns;
whole-event pairing gives equal event weight. Broad challenger/training-mean losses
retain events omitted by incumbent abstention. Coverage records every arm/status;
no matched events is an explicit unavailable comparison, not a success or zero loss.
The existing shared regression loss/forecast helpers own finite signed arithmetic
and exact challenger coverage. `paired_report_v2` (used by the search report for
v2 requests) adds an `implied_ex_earnings` arm, common-matched metrics and ticker/event-month
cluster-bootstrap differences. Neither helper adds promotion thresholds, SIZE large-move
rules, provider access, a new winner or final authority.

### Contained IV lifecycle

Run the bounded synthetic lifecycle without supplying data or metadata files:

```bash
python -m pytest -q tests/v2/research/test_iv_crush_cli.py::test_real_cli_preflight_register_seal_run_and_guarded_replay
```

It constructs temporary native inputs, invokes the actual five-action CLI and checks
guarded replay. The fixture seals 2 GiB/30 CPU-second/60 wall-second child ceilings,
3 GiB parent memory and 1,800-second parent/job ceilings; no private inputs or providers.
Use the installed Linux test environment and pinned dependencies, not a live catalog.

`python -m experiments.iv_crush_search` delegates to `iv_crush_run.main` for
`preflight`, `register`, `seal`, `run` and `report`; every action requires `--no-ledger`.
Inputs are an existing native catalog/store, a spec with runner
`experiments/iv_crush_search.py` and price source `iv_crush_targets`, and the closed
`regression_search_request.v1` (or `.v2`: five SIZE feature sets, exact selection) JSON. The request pins the qualified panel, history,
dictionary, development windows, all candidates, causal comparison and explicit
child/parent/build/job limits. Use IV policy, not a renamed SIZE request or selection rule.
For the commands below, set each variable to its explicit input path, native scope/ID
or date, and use a separate output directory. The source scope must resolve committed
population/calendar metadata; the request must pin an existing qualified HMO panel and
history, and the target ID an existing signed IV target snapshot. Those inputs and
matching fold windows are prerequisites, not artifacts this lifecycle creates.

```bash
common=(--spec "$IV_SPEC" --request "$IV_REQUEST" --catalog "$CATALOG" --store-root "$STORE" --no-ledger)
fresh=(--scope "$SOURCE_SCOPE" --target-snapshot-id "$IV_TARGET_SNAPSHOT" --training-start "$TRAINING_START" --labels-before "$LABELS_BEFORE")
python -m experiments.iv_crush_search preflight "${common[@]}" "${fresh[@]}"
python -m experiments.iv_crush_search register "${common[@]}" "${fresh[@]}" > registration.json
python -c 'import json; print(json.dumps(json.load(open("registration.json"))["plan_ref"]))' > plan-ref.json
python -m experiments.iv_crush_search seal "${common[@]}" --plan-ref plan-ref.json
python -m experiments.iv_crush_search run "${common[@]}" --plan-ref plan-ref.json > report.json
python -m experiments.iv_crush_search report "${common[@]}" --plan-ref plan-ref.json > replay.json
```

Preflight is explicitly metadata-only: it checks native contracts/population/clocks and
prints configured caps/counts, not measured fit/memory feasibility. It publishes nothing;
register repeats that preparation, reserves the native registration and seals its plan.
There is no redundant preflight receipt: unlike SIZE's heavier qualification, payload
admission remains in the IV fold path. Targets must already exist (the preparation API
above is separate); this command never builds datasets or calls providers.
Seal creates the immutable driver before work. Run uses the existing native execute
path, never public `start` followed by `execute`; selected-only outer work includes the
causal comparison and collects once. Completed run/report verify stored evidence under
no-fit semantics without reopening source labels or resetting an execution deadline.
Both open the catalog read-only first; only an admitted incomplete run reopens writable,
revalidates registration and executes. Failed probes never trigger writable fallback.
Report missing work refuses rather than executing. Replay does not switch journal mode;
SQLite may coordinate existing WAL sidecars, so live-WAL sidecar immutability is not promised.

Request compilation precedes catalog access; shared SIZE parent alarm/RSS containment
precedes native registration and immutable whole-job budgeting bounds child launch.
Metadata files use the shared 1 MiB bounded reader; canonical JSON output is rendered
within the shared 64 MiB cap before stdout, with bounded stage/progress/RSS on stderr.
Unreadable input JSON files refuse as `INVALID_EXPERIMENT_SPEC`; corrupt/unsafe artifacts
as `INTEGRITY_FAILED`, while actual missing storage remains `RESOURCE_UNAVAILABLE`.
Typed failures exit 2, cancel the alarm and close resources; incomplete claims cannot
retry, be removed or taken over. Library callers still own parent containment.
Finite operands do not guarantee finite loss arithmetic: opposite values near
`±1e308` still raise the shared `OpsError(EXPERIMENT_VARIANT_FAILED)`, not `ValueError`.
The CLI preserves that code and exits 2; it adds no clipping, coercion or repair.
The synthetic subprocess regression runs all five actions and guarded replay over real
native storage/children; it does not establish private-data readiness or authorize a study.

## Widening coverage report (W0a)

`python -m experiments.widen_coverage --sources-config config15.json --out coverage.json` is a manual CLI
(widening design section 8). It takes the SIZE sources config, opens the catalog read-only and counts, per year
2016-2025 over admitted sealed-panel events, three nested sets: (1) both `windows()` chain keys exist; (2) also both
`pred_abs_move` and `pred_iv_crush_30` non-null in the snapshot's `tier4_forecasts`, validated as
`size_pnl_tables` does and never stored; (3) also a crush label: the crush snapshot's event-context check, an
`iv_crush_targets` fragment, then an event-isolated read of `ticker, event_date, skipped` only (a skipped row does
not count; the contract makes the value null exactly when skipped). It reads no outcome or crush value and moves no
window. `coverage.json` (`widen_coverage.v1`, `stages` `chain_keys`, `tier4_forecasts`, `crush_label`) holds per
year `events`; `with_chains`, `with_forecasts`, `with_crush_label` and their shares of `events`; one drop reason per
other event (`no_window`, `no_chains`, `forecast_missing`, `crush_context_conflict`, `crush_label_missing`,
`crush_label_skipped`); and `years_below_floor` (chain share under 0.45 or no events; reported, exit stays 0).
`inputs` holds the plan, panel and sealed-binding ids or hashes, both snapshot ids and hashes, the production,
crush-target and crush-event table hashes and the event-id hash. Refusals exit 2 and publish nothing:
`output_exists`, `output_dir_missing`, the sources-config and input reasons, `catalog_unavailable`,
`snapshot_mismatch`, `production_hash_mismatch`, the crush snapshot's `snapshot_missing`,
`snapshot_metadata_too_large`, `crush_snapshot_invalid` or `source_table_missing` (all before the sealed panel
loads), the sealed-panel refusals, `POPULATION_COLLAPSED` (no admitted event in 2016-2025), `source_value_invalid`
(a bad or repeated forecast or label row), planner `HOLDOUT_ACCESS_DENIED`, `RESOURCE_LIMIT_EXCEEDED` (out of
memory, or a chain object over the decode cap) and `RESULT_LIMIT_EXCEEDED` (another object over a decode cap).
The report is published atomically and never overwritten; real runs are the supervisor's.
`--workers N` (default 1) decodes the sealed panel fragments in N spawn processes with identical rows
(`experiments/sealed_panel_read.py`); N that is not a positive integer refuses `INVALID_EXPERIMENT_SPEC` (`workers_invalid`) before anything is
read, and a dead worker refuses `RESOURCE_UNAVAILABLE`; any failure writes no report. Each worker is a separate
process with its own interpreter and decode memory.

## Tier-4 out-of-sample check (W0b)

`python -m experiments.tier4_oos_check --catalog C --store-root S --snapshot-id ID --out DIR/tier4_oos.json` is a manual
CLI (widening design sections 3 and 8). Stages: `inputs`, `fold_rows`, `v2_equality`, `refit`. The receipt
(`tier4_oos.v1`) is `pass` (exit 0) or `fail` (exit 1); exit 2 = refused, nothing published.

**Legacy fallback.** `--legacy-tier4 PATH --legacy-tier4-sha256 HEX` (both or neither) is used only when the v2
contract lacks any `model_id`/`fold_start` column; the contract must still have keys and forecasts. Otherwise the file
is never opened and `v2_equality` is `not_needed`. In the fallback, `inputs` reads the bytes once, matches the pin, then
parses those bytes (fail-receipt reasons, exit 1: `legacy_unreadable`, `legacy_hash_mismatch`, `legacy_column_missing`,
`legacy_too_large`, `legacy_duplicate_keys`; without the flags, `column_missing`). `legacy_too_large` covers the
file bytes, the row count, the footer's uncompressed size and the running decoded size. `fold_rows` (and its
`row_checks`) runs on the legacy table; `v2_equality` then needs the same keys and exact equality (null equals null) on every non-key v2 column,
else `v2_mismatch` with counts; `refit` uses v2. `inputs.legacy_tier4` records absent columns, sha256 and rows.
One process, no `workers` option; `refit` time on a full store is unmeasured.

**Late-printing labels (a caveat, never a failure).** Per producer, `refit.<producer>.folds[].late_labels` and
`late_labels_by_year` count training rows dated before `fold_start` whose own label prints on or after the entry close
(last pre-print close) of an event in that fold. An abs-move label prints at the row's first post-print close; an
IV-crush label at the daily row it was computed from. Dates are compared, so the same close counts. Trading days are
the dates in the snapshot's `daily_market`, any ticker: a ticker's own missing closes do not delay an abs-move print.
`late_train_rows_*` counts rows late for at least one fold event; `late_events_*` counts fold events with at least one
late row. `_min` and `_max` differ only through unknown sessions (no AMC or BMO row; both are tried):
`_min` is late whichever applies, `_max` is the upper bound. `events_no_entry_close` events are left out of both.
Year values sum folds, so rows are row-and-fold pairs.

## Tier-4 build from a v2 snapshot

`experiments.dist_tier4_inputs.build(repository, snapshot, log=...)` returns `(frame, binding)`: the tier-4 table built
from `snapshot`, in memory. It publishes nothing; the parity and publish commands below call it. The legacy
`tier4.build_forecasts` runs its fits and monthly walk-forward folds unchanged. The implied-move, run-up and IV-crush
producers get a stand-in `prepare` that reads the snapshot instead of the legacy store; the size producer's `prepare`
reads only the panel and is unchanged. `earnings_events` is fed in the legacy writer's order (event year, then
`event_id`), because the implied-move and run-up fits depend on row order. The only snapshot tables read are
`feature_panel`, `earnings_events` and `daily_market`.

**Two files are read from outside the snapshot** (besides the installed code): the legacy trading calendar
(`paths.GSPC_DAILY`) and the model registry (`registry.REGISTRY_PATH`). Each must be a regular, non-symlink file of at
most 16 MiB. Each is read once; `binding` hashes those bytes and the build consumes the same bytes. The registry is
parsed from them. The calendar is served to the legacy loader from a temporary copy, with `paths.GSPC_DAILY` repointed
and restored around the build, so `build` is not thread-safe.

**Refusals** are `DataError` `CONTRACT_MISMATCH` with `details.reason`, in this order: for each table in turn
`table_missing`, `column_missing` (`feature_panel` needs every column a producer reads), `table_too_large`,
`panel_fragments`; then `calendar_unreadable` and `registry_unreadable` (all before any table read); after reads
`incomplete_read` and `duplicate_keys`. `registry_unreadable` also covers a registry that does not parse. Other data
errors and `tier4.Tier4Error` propagate. No partial result is returned.

`binding` holds `snapshot_id`, `table_manifest_hashes` (the three tables), `panel_object_sha256` (also each row's
`tier3_snapshot`), `registry_sha256`, `calendar_sha256` and `models` (producer to model id).

Progress goes to stderr through `stage`/`decision` and `log`; the legacy training modules also print `[train]` lines to
stdout. One process, no `workers` option.

### Parity against the stored table

`python3 -m experiments.dist_tier4_parity --store-root DIR --out NEW [--scope shadow]` is the real-data check of `build`,
run by the supervisor only (a heavy job, under `bounded_run`) on the unfilled parent snapshot. It opens
`DIR/catalog.sqlite` read-only, builds from the scope head and compares with that snapshot's stored `tier4_forecasts`.

**Pass** (exit 0): the same (`ticker`, `event_date`) keys and null positions; equal `model_id`, `fold_start` and
`resid_n`; point, p10, p90 and sd equal or within 1e-6 absolute; at least one built row. `tier3_snapshot` is not
compared. A mismatch or an empty build is `fail` (exit 1), still published.

**Refusals** (exit 2, a JSON line on stderr, nothing published), in order: `out_exists`, `out_parent_missing`,
`catalog_missing`; catalog and scope errors; the stored table's `table_missing`, `column_missing`, `table_too_large`,
`incomplete_read` and `duplicate_keys`; then the build's refusals above, with `tier4.Tier4Error` as `tier4_build`.
Any other error propagates and publishes nothing; it also exits 1, so only a receipt is a verdict.

**Artifacts** are written to a sibling staging directory, renamed once to `--out`:

- `tier4_forecasts.parquet`: the built table.
- `diffs.parquet`: `ticker, event_date, column, built, stored`; one row per mismatching cell, and `column` `__key__`
  (`present`/`missing`) for a key on one side only.
- `receipt.json` (also the only stdout): `schema_version` (`dist_tier4_parity.v1`), the keys of `binding` (with the
  stored table added to `table_manifest_hashes`), `scope`, `tolerance`, `rows`, `built_forecasts`, `diff_rows` (per column), `stored_tier3_snapshot_rows`,
  `built_sha256`, `diffs_sha256`, `verdict`.

The real-data run on the unfilled parent passed: 227,300 rows, no diffs, 129 minutes, 7.3 GB peak.

No `workers` option: producers could run in separate processes (`produces=`), but folds within one share residual pools,
each process would hold its own panel and daily frames, and per-producer time and memory are unmeasured.

### Publishing the rebuilt tier-4 table

`experiments.dist_tier4_child` is the library half of the publish step, called by the command below.
It writes only into a private, unsealed store copy where `v2_dist_fill_store.py`
has published the filled panel: P is that run's source snapshot (head of the target scope, `shadow`), C1 its child.

`lineage(conn, repository, store_root, scope, fill)` takes the parsed `dist_fill_publish.v1` receipt (shape checked by
the caller) and refuses with `DataError` and `details.reason`, in this order: `store_sealed` (any sealed search
artifact); `fill_child_mismatch` (C1 is not the publish scope's head, its `feature_panel` manifest hash or import receipt
differ, or it still has `tier4_forecasts`); `fill_parent_mismatch`; `scope_missing`; `head_moved`; `table_missing`
(P has no tier-4); `tier4_fragments`; then C1's receipt must pin reference inputs (`SNAPSHOT_NOT_READY`).

`commit(store_root, scope, found, frame, staging)` refuses `empty_build` (a producer with no forecast) before writing,
and `output_too_large` (staged parquet over 512 MiB, `RESULT_LIMIT_EXCEEDED`) before publishing anything. It commits C2, a child of C1 with every C1 table plus the new `tier4_forecasts`, carries C1's reference-input pins, and
moves the scope from P to C2 in one compare-and-swap transaction, re-checking the seal inside it. A failure up to and
including that transaction leaves the head at P and only unreferenced objects; one after it leaves the head at C2.
Calling `lineage` and `commit` again with the same frame returns the same result. `staging` receives
`tier4_forecasts.parquet`; the caller owns and removes it.

It returns `child_snapshot_id`, `production_hash` (C2's `tier4_forecasts` manifest hash, the value EXP-192 pins),
`parent_tier4_manifest_hash` and `tier4_parquet_sha256`. EXP-192's sealed binding is not
filled here: it names the snapshot the capture chain publishes from C2. Walk-forward causality is the unchanged legacy
build's; the W0b check (`experiments.tier4_oos_check`) must run again on the published table. No `spec.yaml` changes.

#### The publish command

`python3 -m experiments.dist_tier4_publish --store-root DIR --fill-report DIR2 --out NEW [--scope shadow]` (under
`bounded_run`; `DIR2` is the fill run's `--out`) checks the lineage, reads P's stored `tier4_forecasts`, runs `build` on
C1, writes the forecast counts, commits C2 and publishes `--out`.

**Refusals** (exit 2, a JSON line on stderr), in order: `out_exists`, `out_parent_missing`, `catalog_missing`,
`fill_receipt_unreadable`, `fill_receipt_invalid` (not a `dist_fill_publish.v1` receipt with its six string keys, its
`source_scope` is not `--scope`, or its publish scope is); catalog compatibility; `lineage`; P's stored table's
`column_missing`, `table_too_large`, a read over the byte cap (`RESULT_LIMIT_EXCEEDED`), `incomplete_read` and
`duplicate_keys`; the build's refusals, with `tier4.Tier4Error` as `tier4_build`; `commit`'s; then `head_moved` if the
scope is not at the returned child.

A failure before the commit transaction, including in the counts, leaves the head unchanged. A failure after it leaves
the scope moved to C2, unless another writer has moved it again (`head_moved`). Neither creates `--out`. A rerun with a new `--out` rebuilds and
returns the same child only if the scope is still at C2 and the build repeats exactly; otherwise it refuses. Other errors
propagate and exit 1, so only a receipt shows success.

**Artifacts** (sibling staging directory, one rename): `tier4_forecasts.parquet` (the published table),
`forecast_rows.parquet` and `receipt.json` (also the only stdout): `schema_version` (`dist_tier4_publish.v1`), the keys
of `binding` (`snapshot_id` is C1), the fields `commit` returns, `scope`, `publish_scope`, `source_snapshot_id` (P),
`fill_receipt_sha256`, `forecast_rows_sha256` and `forecast_years`.

`forecast_rows.parquet` compares P's stored table with the built one: one row per (`ticker`, `event_date`) in either,
with `in_parent`, `in_child` and, per producer, `<producer>_before` and `<producer>_after` (forecast non-null).
`forecast_years` gives, per event year, `rows_before`, `rows_after` and per producer `before`, `after`, `new` and
`lost`. The B0-scorable share is not computed here; these raw rows are kept so a later report can derive it.

No `workers` option, for the same reasons as the parity command: this is the same build, followed by one serial commit.
