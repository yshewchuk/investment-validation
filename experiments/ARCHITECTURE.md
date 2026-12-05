# Experiments architecture

## IV-crush preparation and native preregistration

`iv_crush_prepare.prepare_iv_crush_targets` accepts a research workspace, selection month/optional event IDs, positive row/decoded-byte/object/output-byte caps; it returns distinct source/target snapshots and aggregate arithmetic target/skip coverage. `iv_crush_plan.target` / `plan` bind signed relative IV30 change `100*(post/pre-1)` and the native target contract hash into shared metadata-only temporal planning. The planner adds no -100 floor, fixed-contract/maturity interpretation, target read, fit or production entrypoint. The source snapshot supplies population/calendar only; v1.8 registration separately binds target and feature snapshots without changing the planner. Shared population admission precedes daily reads. All original earnings metadata (including excluded aliases/conflicts) survives; selected tickers retain all adjacent daily IV30 rows in percent units, streamed in primary-key order and consumed one ticker at a time. Canonical midnight dates are required; `iv_crush.build_rows` defines signed labels/skips without imputation.
Shared native-row reads avoid nullable-integer loss; shared event-target publication writes only the workspace catalog/store. Source identities and reconstructed availability are not authenticated publication evidence. Invalid workspace/dates/IV units refuse `CONTRACT_MISMATCH`; existing holdout/resource/native refusals propagate, no partial snapshot/retry/provider/fitting/registration. Metadata and targets remain collected; no full daily list or all-ticker quote copies remain. Publication starts only after successful scan exhaustion. Bounded stages, row/ticker progress and aggregate coverage/skip reasons go to stderr.
`native_registration.register_native` registers one resolved arm before evaluation; `require_native_registration` is read-only admission. Both pin the scope head once and read canonical metadata through the shared holdout population reader, never outcomes or prior results. The stable key is experiment ID plus primary arm. For v1.8, reserve checks that key before writes and reserve/read require the requested spec hash and canonical resolved execution plan to match, otherwise `EXPERIMENT_IDENTITY_CONFLICT`; legacy admission semantics are unchanged and read checks spec hashes universally. The immutable binding also includes exact snapshot, static source closure, numerical environment/single-thread policy, scope, eligible event IDs and versioned holdout context. External input files and non-Python runner paths are refused.
The caller supplies the checkout root for source fingerprinting. `prepare_regression_registration` composes v1.0 base admission with explicit regression planning into closed v1.8; `iv_crush_search.prepare` supplies the signed IV definition and native feature/target table contract checks. It pins separate committed source/feature/target refs, evaluation cutoff and 5/3/1 metadata clocks; ordinary APIs persist/replay the same canonical bytes/catalog records. Reserve/read dispatch by the spec runner to IV-owned `iv_crush_registration.validate_registration`, requiring the complete signed IV target and IV runner/price source; changing the document runner cannot bypass it. Generic ops wire verification stays target-agnostic. The inline 16 MiB cap refuses before publication. Signed IV search runs through the library driver and contained IV CLI; magnitude and SIZE CLIs refuse IV. Feature coverage, causal panel context and label qualification remain fold admission, not registration claims. Invalid wire bindings use `EXPERIMENT_IDENTITY_CONFLICT`.`iv_crush_run.main` is reached through `python -m experiments.iv_crush_search preflight|register|seal|run|report --no-ledger`. It reuses the shared bounded metadata reader/output renderer, SIZE parent alarm/RSS watchdog and completed-marker routing, native registration/plan/driver seal and immutable job budget. v2 `preflight`/`register` take `--event-ids FILE` (one id per line, <=1 MiB) restricting the population; the sorted ids enter the registration's `event_ids`, so the plan identity. An empty, blank, padded, duplicate, non-UTF-8 or unreadable file, or use with v1 or other actions, is INVALID_EXPERIMENT_SPEC; unknown or holdout-excluded ids keep HOLDOUT_ACCESS_DENIED, ids outside the window CONTRACT_MISMATCH, ids outside the request panel are reported by preflight and refused by register (`EXPERIMENT_IDENTITY_CONFLICT`). Preflight publishes nothing; register repeats its cheap preparation before reservation, adding no receipt format or payload-feasibility claim. Run executes the native driver directly, collects once with IV policy and refuses incomplete claims without retry. Completed run/report verify journals without label reads (beyond the per-process-cached skip-flag scan), fits or a new deadline; both open SQLite read-only, and only an admitted incomplete run reopens writable and revalidates registration. A failed probe/collection never falls back to writes or switches journal mode. Missing work/identity drift and native errors keep their typed refusal; unreadable input metadata or malformed JSON/spec/closed request is INVALID_EXPERIMENT_SPEC, corrupt/unsafe artifacts INTEGRITY_FAILED, missing artifacts or storage unavailability RESOURCE_UNAVAILABLE and memory/alarm exhaustion RESOURCE_LIMIT_EXCEEDED. Refusals exit 2 and close catalog/watchdog/alarm; unexpected exceptions stay visible. Metadata is capped at 1 MiB, output is rendered within 64 MiB before stdout, and stage/progress/RSS go to stderr.`read_native_registration` uses the ops bounded verifier with the existing native 16 MiB UTF-8 default evidence/object budget: one SQL snapshot caps evidence transfer (twice the budget for UTF-16, followed by UTF-8 admission), then validates the registration reference size before the verified object read. Missing registration remains R1;
malformed/conflicting evidence and oversized catalog evidence remain R6. Raw storage exceptions propagate. This bounds transferred bytes only. It loads v1.0–v1.8 without rewriting saved bindings; current-source admission still requires a matching closure.
Larger registrations can supply `max_evidence_bytes` (`--max-registration-bytes` on the gate, prediction, search-plan and magnitude-search CLIs); magnitude history binds its temporal plan twice, so 16 MiB is no universal bound.
`valid_registration_read_budget` admits only built-in integer budgets in `[1, 2**62 - 1]`; loader, CLI parsers and `register_native` share it; None cannot disable a boundary.
`register_native` defaults to 16 MiB; prediction/gate register forward their flag to the same reservation.
The cap counts serialized UTF-8 bytes, checked before publication/reservation, not construction memory.
Public require/magnitude admission forward finite bounds through both rechecks; low-level optional admission/outcome APIs retain their policies. Changed source fingerprints require fresh preregistration, never seal migration.

Registration publishes canonical bytes through `ArtifactStore`, then reserves
the existing primary `hypotheses`/`experiment_runs` records in one catalog
transaction. Re-registering identical content returns the same identity.
The reserved arm is planned; registration does not mark a variant as tried.
Admission verifies the stored object and compares a freshly built binding;
returned documents are copies of registered bytes, not views.
Sweep seal reading consumes ops catalog `sql_text_budget`/`decode_bounded_text`, keeping its bound and R6 policy. Registration preparation/reservation and worker I/O/admission/error helpers: owning modules ([README.md](README.md) lists contracts, callers). Saved binding bytes, declared source roots are not rewritten.

Optional `final_read` metadata creates a versioned native registration that seals recipe, completeness-bar and frozen-model artifact references.`prepare_final_holdout_request` verifies the original, deriving an immutable experiment-ID-keyed request; missing declarations or malformed request metadata refuse `INVALID_EXPERIMENT_SPEC`, and changed catalog/artifact identity refuses `EXPERIMENT_IDENTITY_CONFLICT`.
Preparation reads only registration metadata: no repository/head/population/result access, writes or authority. Foundation owns shared request decoding, avoiding ops–research peer imports; later read admission must verify referenced evidence and completeness first.

Optional `magnitude_training_start` binds v1.2 to a `computed_moves` spec;
years come only from `spec.folds`, validated by pure `magnitude_window`.
The metadata-only planner owns the sealed temporal plan, selected event IDs
and holdout context from one pinned snapshot; caller-supplied plans are refused.
Equivalent explicit/bulk membership gives identical bytes with other inputs fixed;
omission preserves v1.0/v1.1 bytes and identities.

Admission requires the catalog-owned original, even without `expected`, and a
complete fresh binding match. Stored integrity does not establish current
semantic admission: calendar arithmetic and fold reconstruction belong to the planner.
The closed stored schema requires canonical dates, nonempty ordered years,
fixed recipe/policy/availability declarations and snapshot-linked source identities.
Events and fold lists follow `(event_date, event_id)` order.
Registration has no feature/label reads, fitting, aggregation or final-read authority.

Optional `magnitude_labels_before`, together with `magnitude_training_start`,
creates v1.3 and seals a fixed `magnitude_execution.v1` contract. The explicit
evaluation-label cutoff: canonical day strictly after every evaluation
event; neither forecast ceiling nor training fit boundary.
The contract declares a fold-local arithmetic-mean baseline, constant intercept,
event-pooled RMSE with MAE, omitted skipped/unavailable/late training labels, and
complete finite evaluation labels available strictly before that cutoff.
Seed zero and empty economics
are required; this baseline has no hyperparameter or feature search declaration.
Omitting the new option preserves v1.0/v1.1/v1.2 bytes. Admission binds the original
v1.3 reservation before metadata scans; changing or omitting its execution policy
is an identity conflict. Registration reads metadata only. Only sealed v1.3
opens the intercept baseline; v1.4 below adds stored history. v1.2 remains metadata-only; none permits final reads.

`magnitude_inputs.admit_magnitude_inputs` requires this v1.3 registration with
the explicit training/evaluation clocks, then derives the union of all sealed
fold training candidates and evaluation IDs. It calls the research physical
preflight on exactly that union before any label read, returning the original
registration and detached preflight evidence. Unused selected-window events
are excluded. Refusals propagate with no writes, retry or partial return.
The magnitude CLI uses this admission before replay; its finite `max_evidence_bytes` (default 16 MiB, None invalid) reaches both registration rechecks before label preflight.

### Fixed magnitude baseline

`v2_prediction --target absolute_move` requires both magnitude clocks; the
default positive-move target refuses those options before store access.
`magnitude_report` validates the fixed seed-zero specification and sealed v1.3,
preflights every fold participant before labels, then qualifies each training
fold and freezes its arithmetic mean before opening that fold's evaluation labels.
All evaluation labels must be complete, finite and strictly cutoff-available;
empty training or any invalid evaluation refuses the whole assessment.
Each event retains all 5/3/1 full-session forecasts with the same intercept.
Primary RMSE pools equally weighted events, never fold RMSEs; MAE and per-horizon
metrics are also reported. Numerically scaled errors avoid square overflow.
The report binds every opened object, training omission, cutoff and sealed plan.
Schedule/source availability stays unverified reconstruction; quantile calibration,
market/history-feature model fitting, search and final evaluation are not implemented.
The native report/outcome/completion, ledger and replay lifecycle applies;
no-ledger runs still persist smoke evidence. Replay admits metadata but does not refit.

| Magnitude registration condition | Outcome |
|---|---|
| Invalid window, non-`computed_moves` source, or combined `final_read` | `INVALID_EXPERIMENT_SPEC` before repository access. |
| Execution cutoff without a magnitude window, malformed cutoff, nonzero seed or nonempty economics | `INVALID_EXPERIMENT_SPEC` before repository access. |
| Execution cutoff on/before any evaluation event | `INVALID_EXPERIMENT_SPEC` after metadata planning but before publication or reservation. |
| Missing admission reservation | `INVALID_EXPERIMENT_SPEC`; no metadata scan or implicit registration. |
| Changed/omitted mode, conflicting expected identity, or malformed/cross-context stored plan | `EXPERIMENT_IDENTITY_CONFLICT`; prior evidence remains unchanged. |
| On admission (`require_native_registration`): mode/request/source/environment/scope/snapshot/month drift or rehashed malformed/permuted metadata | Refusal before population/calendar scans. |
| Planner admission, calendar or empty-fold failure | Shared typed error propagates; no partial registration. |
| v1.2–v1.5 final-request preparation (all fixed and fitted baselines) | `INVALID_EXPERIMENT_SPEC`; final declarations remain exclusive to v1.1. |

### Stored-history mean model (v1.4)

`--target absolute_move --magnitude-model history_mean` additionally requires
`--magnitude-feature-snapshot-id` and `--magnitude-history-start` on register and run.
Both magnitude clocks remain mandatory. Omitted model or explicit `pooled_mean`
uses v1.3; positive-move and pooled-mean modes reject history options before store access.
The library selects v1.4 by the same two history arguments (both required), with seed zero,
empty economics and runner `experiments/v2_prediction.py`.

The closed registration adds `magnitude_history_request` (exact feature snapshot ID,
canonical history start) and `magnitude_history` (binding version, full feature pin,
supported producer context). `magnitude_history_execution.v1` seals two model columns,
the empty-history fallback, evaluation cutoff and equal event/horizon RMSE policy.
The supported context is freshly derived from the original source, calendar, population,
holdout versions, forecast ceilings, history recipe and installed producer fingerprint;
its plan/source must exactly match the outer registration. Caller-supplied contexts fail.
Old wire policies remain unchanged for identical bound inputs; runner-source
changes still require new preregistration.

`magnitude_history_inputs` bridges research metadata admission into registration.
Admission checks mode/request drift before population scans, then derived context,
exact committed feature receipt/contract and complete object isolation before any
feature or outcome payload. Missing/changed feature identity refuses
`EXPERIMENT_IDENTITY_CONFLICT` before attempt/replay; protected isolation refusals retain
`HOLDOUT_ACCESS_DENIED`. There is no implicit build, repair, alternative pin or retry.

`magnitude_history_report` uses the original stored-only reader; it never recomputes history.
Each fold qualifies training labels and freezes their arithmetic mean, then fixes every
evaluation forecast before opening evaluation labels. Positive `n_prior` uses stored
`mean_prior_abs_move`, including zero; only empty history uses the fold mean.
All three forecasts per event are required. RMSE pools event/horizon squared errors,
giving each complete event equal weight; MAE and genuine per-horizon metrics accompany it.
The report distinguishes events from forecasts and binds both snapshots, stored input
digest, every decoded column/object/row, fallback inputs and actual model columns.
The native smoke/recorded/replay lifecycle applies; replay re-admits metadata without
reading feature payloads, labels or computing predictions. No search, quantiles,
holdout evaluation or observed point-in-time claim is added.

| Stored-history execution condition | Outcome |
|---|---|
| Missing/malformed history pair, incompatible runner/mode, unconsumed CLI options | `INVALID_EXPERIMENT_SPEC` (CLI parser errors exit 2 before store access). |
| Changed pin, context, receipt or registered source/environment | Non-retryable `EXPERIMENT_IDENTITY_CONFLICT`; no attempt or ledger slot. |
| Empty qualified training, incomplete evaluation or invalid stored numeric/missingness | Whole assessment refuses; no partial report. Native failure-stage rules apply after attempt. |

### Fixed fitted-history candidates (v1.5)

`--magnitude-model history_ridge|history_hgb` uses the same two clocks and exact
stored-history pair. Library callers additionally pass `magnitude_fit_model`.
Each registration selects one closed recipe; absent fitting preserves v1.4.
The v1.5 execution binds all eleven stored columns in their original order,
the recipe, separate fold/horizon fits, original percentage-point targets,
nonnegative prediction projection, one numerical thread and equal event/horizon loss.
There are no caller-supplied hyperparameters, target transforms or search.
`models.training.magnitude` owns guarded fitting using maintained sklearn APIs;
the reporter passes recipe data only after ops validates the closed execution policy.
Ridge uses training-only median imputation (all-empty columns retain zero),
all-column missing indicators and StandardScaler before fixed alpha-one Ridge.
HGB uses squared-error loss, fixed seed/iterations and no automatic validation
split or warm start. Training-all-null columns are frozen to zero in train/predict
matrices; other nulls remain native. This avoids sklearn 1.9.0's empty-bin failure
without dropping columns or events and without learning from evaluation values.
Every fold/horizon uses a fresh estimator and only strictly qualified training
events. Empty history is handled by the declared preprocessing, not mean fallback.

The history reporter retains whole-run physical preflight and supported producer
admission. `magnitude_candidate_fit` lazily delegates to shared training dispatch; `magnitude_fitted` delegates the horizon loop to shared `research.horizon_fitted` with fixed nonnegative `absolute_move_pct` labels.
Its thin compatibility boundary preserves legacy guard exceptions and strict/non-strict estimator-failure policy; shared preparation/progress errors stay outside that mapping. Active guards now refuse before matrix preparation/progress (after the wrapper projects training labels), rather than first estimator entry.
Ordered input hashes and detached forecasts still freeze before evaluation labels open; evidence/results remain unchanged.
It never builds features. The result adds per-horizon fit evidence and a distinct
schema; existing fixed-history result bytes/policy remain unchanged for identical inputs.
Registration/replay never fit. Native smoke/recorded publication remains unchanged.

| Fitted-history condition | Outcome |
| --- | --- |
| Unknown recipe or missing magnitude/history inputs | `INVALID_EXPERIMENT_SPEC` before repository admission; CLI parser errors exit 2 before store access. |
| Changed recipe, parameter, feature order, preprocessing, source or pin | Non-retryable `EXPERIMENT_IDENTITY_CONFLICT`; no implicit registration or fit. |
| Invalid fit arrays, estimator failure, wrong-shaped/nonfinite predictions | `EXPERIMENT_VARIANT_FAILED`; no partial successful report or baseline fallback. |
| A no-fit guard raises `RuntimeFitForbidden` (v2 or legacy type) during a fit | Propagates unchanged; it is never converted to `EXPERIMENT_VARIANT_FAILED`. |
| Missing/late evaluation labels or empty qualified training | Existing whole-assessment refusal; no row dropping or horizon omission. |

| Condition | Outcome |
| --- | --- |
| Invalid resolver plan fields, external inputs, unsupported runner path, or missing/malformed/indirect source | `INVALID_EXPERIMENT_SPEC` before registration; regression preparation admits spec type/plan fields before dependent reads. Annual-window validation preserves native `CONTRACT_MISMATCH`; generic target-descriptor validation preserves `ValueError`. The IV wrapper admits both feature/target reference shapes before either table-contract read; malformed references retain native `SNAPSHOT_UNRESOLVED`. v1.8 requested reserve/read also reuse preparation's supported-spec rule (no external inputs, safe Python runner, nonblank hypothesis/experiment/arm) before reservation or requested admission; prior size/refusal ordering is unchanged. |
| Current scope head cannot be resolved | `SNAPSHOT_UNRESOLVED`; no fallback. |
| Invalid context or explicitly excluded/unknown event | Shared `HOLDOUT_ACCESS_DENIED`; no outcome read. |
| Admission has no native registration | `INVALID_EXPERIMENT_SPEC`; no implicit registration. |
| Loader/register/require budget is not a built-in integer in `[1, 2**62 - 1]` | `INVALID_EXPERIMENT_SPEC` before preparation or catalog/store access; booleans and None are invalid. Magnitude admission delegates this finite bound after pure clock validation, before labels. |
| Any CLI action accepting `--max-registration-bytes`, including gate/prediction register, receives an invalid value | Argument-parser error exits 2 before catalog/store access; noninteger text uses argparse's integer-conversion diagnostic, out-of-range integers use the positive SQLite-safe budget diagnostic. |
| Prepared registration bytes or a schema/expected-ref-valid stored registration reference exceed the explicit cap | Non-retryable `RESOURCE_LIMIT_EXCEEDED`, fixed message and integer `registration_bytes`/`max_registration_bytes` details; before publication/reservation or object read. Existing oversized bindings need a consistent explicit larger finite cap, not repair. Prediction/gate CLI expose details and may publish their existing refusal receipt, never a reservation/outcome. |
| Catalog evidence exceeds its UTF-8/canonical budget, has malformed text/JSON, or registration evidence fails integrity | Non-retryable `EXPERIMENT_IDENTITY_CONFLICT`; SQL transfer and reference-size admission precede decoding/object reads, respectively. No writes. |
| Loader encounters raw `OSError` or `sqlite3.Error` | Original exception propagates unchanged; no rewrite, implicit registration or retry. |
| Existing key has changed code, environment, plan, snapshot, population or context, or corrupt stored evidence | Non-retryable `EXPERIMENT_IDENTITY_CONFLICT`; existing catalog and artifact bytes stay unchanged. |
| Publication or catalog commit fails | No partial registration is admitted; a complete unreferenced artifact may remain. No automatic retry. |

## Sealed magnitude search plans

`magnitude_search_plan.seal_search_plan` / `read_search_plan` compile and verify `magnitude_search_plan.v1` artifacts from a catalog-owned fitted v1.5 registration; planning requires the native `computed_move_bounds` table and contract in the registration-pinned `binding["snapshot"]` before any bounds scan, and a missing table or different contract refuses `CONTRACT_MISMATCH`. Before table access it opens that registration-pinned snapshot through the public `bounded_snapshot.open_bounded_snapshot` API under fixed positive table, fragment and catalog-byte caps, so planned bounds reads never begin from an unbounded resolve.
It reads only the sealed plan's exact `(ticker, event_date)` keys. A missing row excludes only that event as `label_bounds_missing`; a present row with a null post-close date excludes it as `label_bounds_unavailable`; a label at or after a fold's strict cutoff is excluded with `label_end_at_or_after_cutoff` or `label_available_at_or_after_cutoff`. Those exclusions retain their reasons in the sealed plan identity; remaining eligible events and folds proceed, but if any outer or inner evaluation fold is emptied, planning refuses before publication. Trial (`magnitude_search_trials`), evidence (`magnitude_search_evidence`), selected-outer report (`magnitude_search_outer`) and history report (`magnitude_history_report`) consumers use their plan's filtered fold `training_candidate_event_ids`/`evaluation_event_ids`, not per-event exclusion lists. Malformed non-null stored dates refuse `EXPERIMENT_IDENTITY_CONFLICT` at preparation.
Qualified SIZE plans use the request compiler: request v2 replays its fixed grid, and requests v3-v12 compile the request's bounded grid into a plan schema before sealing or reconstruction; request v3 is bound to the v2 plan schema (others refuse early); v4-v12 follow the v2 rule. Request v5 adds a zero-parameter `size_v1_4` candidate (HMO-attributed, fourteen inputs). Its history-mean fallback keeps coverage complete; it remains a research refit (`production_reproduction: false`, see candidate policy); generic model recipe assembly stays source-free and four-family. Sealing writes the current contract: blended plans seal score-first `selection.ties`, unblended plans `candidate_id_ascending`. `read_search_plan` reconstructs under the current contract (one `run_search` call shares the SIZE rebuild; registration and installation checks still run each read); a differing reference refuses `EXPERIMENT_IDENTITY_CONFLICT`, so re-prepare old-rule plans.
The standalone `python -m experiments.v2_magnitude_search prepare|verify` CLI and
`v2_magnitude_search_run` are the plan's callers; none is production. It consumes an existing native catalog/store, anchor spec and request JSON; verify also takes plan-ref JSON. Request parsing and numeric capability ranges are owned by `engine.v2.ops.native_registration` and re-exported by `experiments.magnitude_search_request_schema`; regression v1 stays distinct. The public research fold rule supplies metadata boundaries; standard-library Cartesian enumeration supplies candidate recipes. Direct dependencies are `engine.v2.contracts`, `engine.v2.data.bounded_snapshot`, `engine.v2.data.computed_move_bounds`, `engine.v2.data.errors`, `engine.v2.data.repository`, foundation, ops and research, plus the native-registration adapter, `experiments.label_availability` for the shared cutoff rule, `experiments.magnitude_search_selection` for the sealed tie rule, and `experiments.size_search_binding` for qualified plan preparation. Planning code identity uses this installed repository root; the supplied anchor must match that installation. This research-only CLI reads the bounded label-bounds table; `--no-ledger` is a runner-compatibility no-op: both flag states publish/verify the same plan and never write a ledger.

| Condition | Enforced outcome |
|---|---|
| Experiment CLI or helper reads one fixed snapshot | Its `Repository` is built with `pin_snapshots=True`: scans reuse table membership cached per instance by immutable ids; output is identical to an unpinned read. |
| Request shape | Unqualified legacy `magnitude_search_request.v1` retains its closed preview contract; v2 keeps its original closed grid and replay behavior. New v3 declares `inner_years`, `space`, `max_candidates`, `max_fits`; its Ridge and ElasticNet alpha axes are request supplied in `[1e-6, 10000]` and `[1e-6, 1000]` respectively, ElasticNet l1-ratio in `[1e-6, 1]`, all strictly increasing and length capped at 32. Optional `workers` accepts integers 1..max(8,usable-CPUs) for v2+ and is stripped before request identity is computed. The v3 design grid is ElasticNet alpha `[0.001, 0.003, 0.01, 0.03, 0.1, 1]`, l1-ratio `[0.25, 0.75]`, and Ridge alpha `[0.01, 0.1, 1, 10, 100]`. v3 keeps HGB on the fixed `max_leaf_nodes` axis `[7, 15]` and the old HGB recipe. New v4 (same compiler) declares four HGB axes with bounds: `learning_rate` `[0.001, 1]`, `max_leaf_nodes` `[2, 64]` and `min_samples_leaf` `[1, 1000]` (integers), `l2_regularization` `[0, 1000]`, and refuses more than 1000 total candidates before expansion; its HGB candidates use `magnitude_ridge_hgb_recipe.v2` (early stopping, `max_iter` 500, 10% random validation split) and so get new ids. New v5 preserves v4 axes and adds the fixed `size_v1_4` family as an empty parameter object, counted once under HMO rather than once per feature set; it refuses more than 1000 candidates before expansion. V6 preserves the v5 request shape and admits the original three closed MLP profiles; v7 retains the v6 shape and adds seven named stopping profiles, and v8 adds six chronological-holdout profiles, all without changing existing recipe identities. V9 inherits the v8 request shape and MLP profiles while accepting any nonempty ordered subset of the feature sets H/HM/HMO/MO-/M; candidate and fit counts use only the selected sets. The stage-2 compiler accepts optional `horizons` for v2-v12, defaults to `(5, 3, 1)`, and filters the legacy schedule order for a validated subset; v1 and regression-v1 retain their prior plan derivation and refuse a non-default external selector. V3 may declare the closed fixed blended-selection policy (the registered values are the only accepted declaration); V4-v12 require it, and declarations are validated and hashed. A request declaring it must include lead 1 in its horizons, else compilation refuses `INVALID_EXPERIMENT_SPEC`. V3 requests without the policy retain legacy selection. Qualified SIZE v1.6 anchors retain v2 replay; v1.7 accepts v2-v9 requests under the qualified plan envelope. |
| Valid fitted anchor and closed request | Return detached canonical plan bytes binding request, anchor, installed sources/environment, full recipes/hashes, grouped event/horizon metadata, count limits and recorded selection policy. Planning does not construct estimators, fit, read features or produce results; it does perform the bounded exact-key `computed_move_bounds` read to filter/seal label availability. |
| Request/grid failures: missing/extra fields, malformed years/axes or horizon subsets, nonfinite/nonpositive (v4 `l2_regularization` may be 0)/out-of-bound values, unordered/duplicate/overlong axes, or insufficient candidate/fit caps | Nonretryable `INVALID_EXPERIMENT_SPEC` no writes; equal canonical requests give equal schedules and IDs. v3 HGB stays `[7, 15]`. v14 `space.log_target` (`elasticnet`/`mlp` base-axis sub-grids) adds twins. v14 `blends` resolve against base candidates, are sealed as `plan.blends`, and add components plus one best-single refit to the fit bound. v14 `selection.extra_refits` (sorted unique `sha256:` ids; needs `winner_rules`) adds its length to that bound; plan build refuses unknown ids and seals it. Candidate IDs ignore it but not `max_fits`. |
| Reconstructed outer metadata differs from the anchor | Nonretryable `EXPERIMENT_IDENTITY_CONFLICT`; no publication. |
| Inner-year map omits an outer year or lacks earlier training/evaluation candidates | Nonretryable `INVALID_EXPERIMENT_SPEC`; no fold skipping or publication. |
| Registration-pinned snapshot lacks `computed_move_bounds`, or its contract differs from the native bounds contract | Nonretryable `CONTRACT_MISMATCH` before any bounds scan or publication. |
| An exact planned event key has no bounds row, or its present row has a null post-close date | Absent rows are excluded as `label_bounds_missing`, present null rows as `label_bounds_unavailable`; remaining eligible siblings and folds proceed and the reason is sealed, but an emptied outer or inner evaluation fold refuses before publication. |
| The bounds read raises an integrity `DataError`, or a stored non-null label end is malformed | Integrity failures and malformed non-null dates are nonretryable `EXPERIMENT_IDENTITY_CONFLICT` at preparation; any other `DataError` passes through as its typed refusal; no publication. |
| A label is at or after its fold's strict cutoff | Exclude it with `label_end_at_or_after_cutoff` or `label_available_at_or_after_cutoff`; retain the reason in the sealed plan. |
| Strict label exclusions leave a fold with no eligible evaluation events | Nonretryable `INVALID_EXPERIMENT_SPEC` naming the fold and exclusion counts, before plan publication; no empty fold is sealed. |
| Valid nested metadata | Inner events come only from outer training membership; each event remains grouped across horizons. The shared annual rule defines the conservative fit boundary. Recorded label/selection policies are metadata, not evidence of qualified labels or a selected winner. |
| Candidate/inner-fold/horizon fits plus outer-fold/horizon refits (three per fold under `winner_rules`) exceed the explicit fit cap | Nonretryable `INVALID_EXPERIMENT_SPEC` before Cartesian expansion/publication. No time, memory or accuracy guarantee. |
| Catalog ownership, fitted schema, installed anchor sources or environment differ | Nonretryable `EXPERIMENT_IDENTITY_CONFLICT`; no publication. |
| Prepare succeeds or repeats unchanged inputs | Publish/return the same immutable content-addressed plan; no catalog reservation, attempt, ledger or final authority. Existing anchor/producer bytes remain unchanged. |
| Verify/`read_search_plan` receives a reference differing from the complete plan reconstructed from the registration and request, including bounded label-bounds admission | `read_search_plan` reconstructs under the current contract (one `run_search` call reuses the verified comparison per registration, request and reference). A differing reference is nonretryable `EXPERIMENT_IDENTITY_CONFLICT` before the plan opens. |
| Verified bytes fail integrity | Nonretryable `EXPERIMENT_IDENTITY_CONFLICT`; no repair or automatic retry. |
| Non-integrity foundation `ArtifactError` at plan publication/read, including a missing plan object | `RESOURCE_UNAVAILABLE` with a sanitized `Problem`; no automatic retry or partial success. |
| Opened CLI spec/request/plan-ref descriptor is nonregular or exceeds 1 MiB, or opening refuses a leaf symlink | Nonretryable `INVALID_EXPERIMENT_SPEC` before catalog access; bounded descriptor reads reject growth beyond the cap. |
| CLI typed refusal | Preserve the full `Problem` (including native spec conversion), return exit 2 and close an opened catalog connection. Filesystem/artifact unavailability, including an unopenable socket path, maps to `RESOURCE_UNAVAILABLE`; malformed or excessively nested JSON maps to `INVALID_EXPERIMENT_SPEC`. |
| Unexpected builtin exception from catalog/registration/planning code | Propagate it after closing the catalog; do not misclassify it as malformed user JSON. |

## Stage-2 declarations and qualified execution

Direct v2-v9 schedules accept nonempty unique lead subsets in ascending or filtered legacy order and emit selected clocks in filtered `(5,3,1)` order; malformed horizons refuse `INVALID_EXPERIMENT_SPEC` before expansion. Regression v1 derives the same schedule subset from its validated panel request and scales horizon-dependent counts; the full three-lead output remains unchanged.

`magnitude_search_request.compile_request` preserves the source-free v2 request validator. `magnitude_search_request_versions.compile_request` retains v2 replay and dispatches v3 (linear axes), v4 (linear plus HGB axes), v5 (v4 axes plus the fixed `size_v1_4` candidate), v6 (v5 axes plus the original three closed MLP profiles) and v7 (v6 shape plus seven stopping variants) and v8 (v7 shape plus six chronological-holdout profiles) and v9 (v8 shape and profiles with any nonempty ordered H/HM/HMO/MO-/M feature-set subset), v10 (v9 plus `HMOS`, requiring the `HMOS` dictionary hash) and v11 (v10 plus `HMOSX`, requiring the `HMOSX` hash; the feature groups are specified in the research `ARCHITECTURE.md`) and v12 (v11 plus `HMOSXL` and `HMOSXLP`, requiring the `HMOSXLP` hash; `prepare` and `prepare_plan` refuse the derived sets with `INVALID_EXPERIMENT_SPEC` until the fit path is wired) with bounded request-declared grids; panel dictionary adaptation uses public recipes and recomputes request/candidate identities. Qualified SIZE v1.6 retains v2 replay; v1.7 plan sealing and native registration admission accept v2-v12 requests. JSON/product and canonical hashing provide normalization/enumeration; no extra schema library or scheduler is needed. V2 H/HM/HMO retain 33 candidates. The standard v3 ElasticNet alpha/l1-ratio grids are `[0.001, 0.003, 0.01, 0.03, 0.1, 1]` and `[0.25, 0.75]`; Ridge alpha is `[0.01, 0.1, 1, 10, 100]`. Together with v3's unchanged HGB axes these produce 57 candidates (v4's 2x2x2x2 HGB grid gives 99) and 1,035 search fits for six inner/three outer folds (plus 9 logical/18 component comparison fits). Counts cap attempts, not completed fits, input bytes, coverage or cost feasibility. Unknown shapes, columns, hashes, grids, policies or insufficient caps refuse before expansion. A preview grants no source, fit, selection or holdout authority.
`magnitude_search_request.compile_request` also validates additive `regression_search_request.v1`; its fixed H/HM/HMO Ridge/ElasticNet/HGB grid has 33 candidates. Regression plan publication requires the installed runner closure. The v1 request requires the qualified full-HMO v3 dictionary, a qualified-panel request and the causal IV incumbent/training-mean comparison policy; both compiler entrypoints refuse other dictionaries, malformed snapshot IDs, inconsistent panel/request IDs and child-over-parent memory before expansion. The incumbent needs one component fit per horizon; the training mean none. `regression_search_request.v2` admits an ordered subset of HMO/HMOS/HMOSX/HMOSXL/HMOSXLP under the HMOSXLP dictionary hash, a required exact `selection` (RMSE 0.67, MAE 0.33, lead 1 only, finite `tie_band_floor` >= 0, no tail term) and optional `workers` 1..max(8,usable-CPUs) outside identity; hgb requires `max_leaf_nodes`, `learning_rate`, `min_samples_leaf`, `l2_regularization` and takes optional `max_iter` (default 500) and `loss` (default `squared_error`; `quantile` needs its axis; `gamma`/`poisson` refused), defaults filled before sealing, axes ascending within v3 bounds; elasticnet takes optional `spline_knots` (0 or 4..6; `[0]` equals omitting; above 0 only when every set is HMOSX/HMOSXL/HMOSXLP) and optional `mlp` takes sorted known `profile` names, building signed spline/MLP recipes; candidate, fit and component counts must fit `max_candidates`, `max_fits` and `comparison.max_component_fits`, else `INVALID_EXPERIMENT_SPEC`. `regression_search_binding.prepare_plan` reuses native registration verification. v2 binding needs events within the panel's, reports `iv_events`/`in_size_panel`/`outside`, refuses `outside > 0` (`EXPERIMENT_IDENTITY_CONFLICT`) and seals `selection.metric` `blend_rmse_mae` (v1 `inner_pooled_rmse`). v2 plans select via `experiments/iv_selection.py`: `training_mean_rows` gives each fold's baseline and `signed_event_score` scores pooled lead-1 rows as `0.67*rmse/rmse0 + 0.33*mae/mae0` (zero baseline with nonzero error raises `ZeroComparatorError`; empty, duplicate or misaligned rows raise `ValueError`). `selection_tie_band` is reused; `SearchTrials.freeze` dispatches on `selection.metric` (bad rows refuse; v1 unchanged). v2 `read_search_plan` and IV `seal`/`run` admit v2 and run through that dispatch. `fold_inputs` requires the sealed plan and an exact fold, re-admitting pre-cutoff training labels over the declared sets' stored columns (L/P derive at fit time); plan/fold mismatch refuses `EXPERIMENT_IDENTITY_CONFLICT` before training reads; training labels precede the panel read, so panel-binding drift refuses after them. Planning drops events with a `skipped` IV target (`skipped_iv_crush_targets`) from every fold's training and evaluation sets, never imputed: sealed `label_exclusions` (counts by reason, per event) enter plan identity and `fold_inputs` reapplies them; an emptied fold refuses `INVALID_EXPERIMENT_SPEC`.New SIZE registrations use v1.7: the compact binding retains source, request, fold and execution identity while large ordered values (plan events, panel target events, metadata and fragment lists) are stored as bounded immutable CAS shards. The binding carries content-hash references and row counts; metadata mappings use sorted key/value rows. Logical artifact hashes bind the canonical value and artifact kind. Shards preserve order and each row is limited to 8 MiB; compact registration remains limited to 16 MiB and referenced shards to 1 GiB.
Preparation checks the compact budget and aggregate shard cap with a no-write preview before publication. Native admission checks the v1.7 reference envelope and aggregate cap before shard reads, then verifies each CAS object. The SIZE registration loader hydrates rows and recomputes logical artifact hashes for planner consumers; storage and hashing never assemble the cohort into one JSON payload. Missing, altered, malformed or mismatched shards refuse `EXPERIMENT_IDENTITY_CONFLICT`; aggregate overflow refuses `RESOURCE_LIMIT_EXCEEDED`. Existing v1.5/v1.6 registrations retain inline admission and replay unchanged. A requested SIZE development target on an ambiguous-random ticker is refused `HOLDOUT_ACCESS_DENIED` by panel preparation, so valid bindings hold no such fold IDs. Before scoring, the fold binder filters training and evaluation candidates whose magnitude label is not available before the effective fold cutoff (availability date is the panel `label_end` plus one calendar day, so a label available on the cutoff day is excluded) or whose ticker is embargoed; typed exclusion reasons are carried into the prepared plan. Training uses each fold's own `training_labels_before`; evaluation uses its own fold cutoff, except that repeated `PLAN_V3` inner-year evaluation membership filters with the minimum owner-specific evaluation cutoff while each fold retains its own recorded cutoff metadata (request schema `magnitude_search_request.v3` remains legacy `PLAN_V2`). That membership must match after eligibility during preparation before registration publication and is rechecked at plan construction; differing post-eligibility training/evaluation IDs refuse `EXPERIMENT_IDENTITY_CONFLICT`. If filtering leaves no evaluation IDs, preparation refuses `INVALID_EXPERIMENT_SPEC`; if it removes every training candidate, the `_require` invariant refuses `EXPERIMENT_IDENTITY_CONFLICT`.
**SIZE preflight receipt** (`size_preflight_receipt`). `preflight` runs the full `prepare` validation once, publishes the compact v1.7 registration and its CAS shards, then publishes an immutable `size_preflight_receipt.v1` artifact and prints its `receipt_ref`. The receipt holds no timestamp, so identical inputs give an identical ref. It binds: `spec_hash`; content hashes of the request and panel request; scope, training start and labels-before; the resolved scope, feature, history and price-history `SnapshotRef` documents; the request/panel/metadata limits; the validator identity (`size_search_binding.validator_identity()`: source closure of `size_search.py`, its worker and the registry, plus `environment_identity(1)`); and the registration run id and payload `ArtifactRef`. `register` requires `--receipt-ref`, recomputes only these cheap bindings, and on a full match loads the payload (shard hydration verifies each CAS object) and reserves it, never re-reading the panel, daily_market, metadata index or stored history. Reservation, evidence-budget and sweep-binding checks and `seal_search_plan` remain register-owned; `seal`/`run` still re-admit through `verify_installation` and `fold_inputs`. The first `fold_inputs` per process fully re-admits the stored panel; later calls reuse an in-process memo, re-checking its content hash against `binding["size_panel"]` and refusing with `EXPERIMENT_IDENTITY_CONFLICT` on mismatch, and callers receive deep copies. `read_stored_panel` exposes that same single-entry memo to IV fold admission: the key binds repository identity, the complete source reference, current validated request and ordered columns. `admit_columns` validates each projection before key construction; malformed or unknown columns retain `HOLDOUT_ACCESS_DENIED` without a read or memo mutation. Cold reads retain full native admission; warm hits compare saved context/feature-snapshot fingerprints, and SIZE also checks its bound metadata. Key changes evict the prior panel; read exceptions are never cached. IV still checks installed plan, fold, pins and causal target admission for every fold. Full-panel deep copying remains.
`size_search` is the local no-ledger preflight/register/seal/run/report entrypoint. `run` computes outer results once (`run_search(collect_results=False)`). CLI-owned limits cap child memory at the parent ceiling; libraries need external containment. **Memory ceiling** (`experiments/memory_guard.py`): `memory_bytes` bounds VmRSS, never address space (no `RLIMIT_AS`). 50 ms sampling thread (parent and fit child) raises `MemoryError` in main thread when sampled RSS exceeds `memory_bytes`. R2: parent prints `RESOURCE_LIMIT_EXCEEDED`, exit 2; child emits `resource_limit`. R3: child above parent refuses `INVALID_EXPERIMENT_SPEC`; unreadable `/proc` status refuses `RESOURCE_UNAVAILABLE` at start; nothing is retried. R4: sampling may overshoot; OOM killer is backstop (killed child: `RESOURCE_UNAVAILABLE`, claim kept). **Isolation:** CLIs run `run_search(isolate=True)`: fresh `workers=1` trials use one-worker spawn pool, so parent never materializes trial inputs; libraries keep in-process serial. Pool admission (trials, selection verify) uses `workers>1` preflight, refusing before any claim, no in-process fallback; selection verify uses `experiments.worker_pool.ordered_map`: plan-order, earliest failure. **Release:** `run_search` calls `release_parent_caches` before pools, before `freeze`, after refits and before `collect`, clearing panel memo and `SearchTrials._memo` (never `_published`), then `gc.collect` and `malloc_trim`. **Pre-publish:** before trial pool, one-worker spawn child (parent `memory_bytes` cap) admits and publishes each distinct fresh cohort once (`SearchTrials.prepublish`: `cohort:` slot and body that first trial appends) and exits; workers adopt it (`adopt_published`) and release panel memo per trial. Failure refuses with first-trial admission's code; killed child is `RESOURCE_UNAVAILABLE`. Failed release logs and continues. **Compact worker registration:** v1.7 worker keeps `verified_registration_bytes` check, freeing its rows: `registration.lean` holds only execution, snapshot and holdout sections, stored verified plan (`SearchTrials.trusted_plan`) replaces per-trial rebuild, `_admit` still compares seal, and prepublish child hydrates once.
`SearchTrials`/outer reuse sharded inputs, the bounded fit-only worker and immutable zero-retry journal. Candidate IDs bind full numeric recipes, ordered dictionary, context and sources. ElasticNet convergence/coefficients/selected columns survive in verified receipts. Only inner scores select; outer outcomes cannot choose models. Requests without blended selection retain pooled all-horizon RMSE. Declaring it scores per the `freeze()` row below. The scoring helper validates finite numeric target and prediction values on every supplied horizon row before discarding non-lead rows. An undefined yearly ratio is null for a non-leading candidate and does not block pooled selection. Under the current score-first rule a finite pooled score still proceeds when the lowest-score leader's yearly diagnostic is unavailable: `standard_error` stays null and the band width uses the floor. The tie rule sealed in the plan is replayed exactly: current plans select the lowest blend score (candidate ID only for exact equality), with the band and its candidate list diagnostic only; other tie rules are rejected. The comparator uses admitted inner-training labels and causal history, falling back to the training-label mean when no prior exists; it is report-only. Zero metric/baseline parity scores 1, while nonzero error against a zero baseline raises `ZeroComparatorError`. Legacy v3 plans retain pooled-RMSE metadata.

Native SIZE inner trials record per-candidate evidence: each `fit-completed:<trial>:<horizon>` marker carries monotonic model-call duration, while execution receipt `fits` remains equal to static `fit-started` evidence; a successful terminal's `score_seconds` is worker elapsed time from before its bounded manifest read through forecast production plus parent pooled-metric time (failed trials keep worker elapsed only, which can overlap fit duration). Terminals carry peak RSS delta KiB; successful ones add per-horizon count, MAE, RMSE, and large-move (actual >=10%) underprediction rate and mean shortfall. Failed/refused terminals omit `inner_metrics`; absent legacy metrics project as `None`, not an empty list. Internal `_candidate_evidence` reads each horizon's duration from `fit-completed` and returns the per-trial row (IDs, years, statuses, attempt counts, `fit_seconds`, `inner_metrics`, `score_seconds`, `rss_delta_kib`, diagnostics, `failure_reason`); `size_search_report.collect` and `iv_crush_search_report.collect` expose it after admitting the plan and journals, in `inner_fits` (SIZE without receipt/R4 re-verification), and SIZE report adds `inner_fit_failures` (failed-trial counts by reason). Failure semantics (R1-R6): R1 durations use monotonic clocks, RSS delta is larger nonnegative increase in current RSS and process high-water RSS above pre-trial baselines, and successful horizon metrics use immutable terminal predictions and admitted labels. R2 fit duration publishes with its completion marker; score duration and RSS publish with terminal timing, and metrics atomically with successful terminals. R3 failures fabricate no fit or inner metrics; unfinished horizons have no completion marker. R4 timed replay validates terminal timing/RSS as finite nonnegative real numbers (integer KiB for RSS, bool rejected), matches them to execution evidence, and compares recomputed metric structures without Python's bool/int equality; mistyped or mismatched values refuse `EXPERIMENT_IDENTITY_CONFLICT`. Pre-evidence native and submitted-forecast records replay unchanged. R5 evidence changes no identity, selection or holdout authority. R6 malformed/partial timing in fresh native and outer execution refuses `EXPERIMENT_IDENTITY_CONFLICT`; outer replay validates persisted worker result independently of diagnostic fields, requires event `succeeded` and timing state to match completed-fit markers. A `size_candidate_execution.v1` record must contain worker evidence; an absent worker result is accepted only for an untimed legacy record. Failed native fit's worker event and `execution:<trial>` evidence may carry one `failure_reason` (`nonconvergence`, `invalid_prediction`, `value_error`, `arithmetic_error`, `data_error`, `other`) classified from exception type and policy-owned messages, never free-form text; the terminal problem text stays generic, and legacy records report `unrecorded`. No migration, retry or silent rewrite. Horizon with no scored label of absolute move at least 10% reports `None` for `large_move_underprediction_rate` and `large_move_mean_shortfall` (unavailable, not zero).

`size_comparison_run` admits exact sealed plan/fold before fresh comparator claim, checks both no-fit guards first, freezes forecasts before outer labels. Missing or unsupported sealed selection tie rules refuse `EXPERIMENT_IDENTITY_CONFLICT` before comparison record reads or writes. `iv_crush_comparison_run.execution` / `validate_result` supply closed IV policy to existing `size_comparison_run.execute` journal and worker, not another pipeline. Its plan seals installed comparator recipe; normalized outer execution completes this comparison before selected outer labels open. Fresh inputs are admitted before create-only claim, and incomplete claims refuse before readmission; publication/fit failure leaves claim consumed. Child rechecks immutable job budget. Completed IV replay verifies stored cohort target, result shape, coverage, training mean and both horizon fit markers without native label reads, fitting or budget creation; mismatch refuses `EXPERIMENT_IDENTITY_CONFLICT`. Driver sealing includes absent IV comparison claims, and partial outer claims refuse before comparison replay. `iv_crush_comparator` is its separate thin numeric policy: pins complete native signed IV HGB recipe, reuses `check_fitting_allowed`/`fit_recipe_estimator` and `prepare_horizon_inputs`, and maps 41 inputs from 38 qualified forecast-cutoff fields. Four legacy pre-volatility aliases use same-row IV values, never future pre-print fields; abs_dist_high is abs(dist_high), no rescaling or extra n_prior filter. Complete-case predictors and 500 eligible training rows govern abstention; arithmetic training mean uses all admitted finite labels. Empty/nonfinite training refuses `INVALID_EXPERIMENT_SPEC`, drift raises `ValueError`, bounded registry failures preserve resource errors, fit errors propagate without retries/partial returned results. Both fit guards precede forecast input inspection; each eligible horizon uses fresh one-thread native HGB without clipping.`size_comparator` keeps standalone fourteen-input causal OLS+MLP comparator: complete-row/n_prior>=4 training, 500 eligible training rows, fixed predictor/training-target masks, explicit abstentions. Its markers bind eligible ordered arrays; actual logical/component fits are separate from admitted attempts. v5 selectable candidate instead binds `size_history_mean_candidate.v1`: already-verified comparator recipe plus explicit history-mean fallback policy, one fixed HMO-attributed specification, and finite signed prediction domain. Plan counts both estimator components, including conservative SIZE outer-winner allowance; `max_fits` remains logical search-fit cap. Candidate preserves each complete event/horizon grid: unusable inputs or fewer than 500 eligible training rows use that event's stored causal history mean, or admitted fold-training mean with zero prior events. Fallback is evaluated independently at each forecast cutoff, never using evaluation labels or another horizon. Invalid/nonfinite fallback data refuses; estimator fit/predict ValueError/ArithmeticError becomes failed candidate, while resource, integrity, I/O and other programming failures remain refusals. No failed fit is silently replaced by baseline. Candidate fit diagnostics bind training IDs, actual logical/component fits and fallback-reason counts per horizon; replay reconstructs them from admitted rows and compares canonical JSON, rejecting Boolean counts. No partial-grid normalization, extra submission journal, incomplete-selection branch, retry or silent migration remains.
`size_search_report` admits complete journals, reusing `run`'s frozen selection (never refreezing; seal/outer-receipt/terminal-hash missing/mismatch: `EXPERIMENT_IDENTITY_CONFLICT`; inner receipts/timing not re-verified, `inner_fits` diagnostics are as stored), then `size_paired_report` preserves standalone comparator's matched-event comparison and broad complete-challenger/history metrics. Its `implied_move` arm uses qualified panel's forecast-session `implied_move` feature as percent-point absolute-move prediction; null and hard-zero no-quote sentinel both abstain, all arms are scored on its available subset; full-pair metrics are unchanged. `implied_move_scaled` arm multiplies same feature by one no-intercept least-squares scale fitted per outer year only on available qualified-panel feature/label pairs from that year's training events (labels available before that outer year); null and zero-sentinel rows enter neither fit pairs nor fit-row count; report records scale and fit-row count. Calibration is not model trial and has no selection, fit or gate authority. Both implied arms report coverage, subset/per-year metrics and quarter-cluster bootstrap results. Selected SIZE fallback counts appear by outer year/horizon in paired report; inner counts stay in candidate diagnostics. All candidates score same admitted labeled population. Raw negative blend predictions stay negative; magnitude targets stay nonnegative. Source/registry/policy/limits drift refuses before recipe evaluation; replay is read-only and interrupted claims cannot restart. `winner_rules` plans add `report["winners"]`: one row per distinct winner; failed non-overall refits show `status: failed` and error code. `size_search_report.collect` adds report-only forecast-distribution score (`distribution`, schema `size_distribution.v1`, module `size_distribution_report`) from stored terminal `predictions`; changes no fit, candidate identity or selection, reads no holdout. Band (empirical residual-ratio): per plan horizon, scored forecast `f` falls in one of 5 buckets cut at pool forecast quintiles; quantile `q` is `max(f, 0.05) * Q_q(y / max(pool_f, 0.05))` over that bucket's pool rows, q in {0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95}. Inner-trial pool: same candidate's succeeded terminals in same outer fold's strictly earlier inner years; selected outer arm: that candidate's succeeded inner terminals of that fold; only donor rows with events in destination fold's admitted `training_candidate_event_ids` count, so no donor label is newer than destination forecast cutoff. Metrics per horizon and pooled by row count: pinball at 0.5 and 0.9, mean pinball, coverage of `y <= q90` and `q10 <= y <= q90`, row counts, pool years. Failure semantics (R1-R6): R1 first inner fold or empty pool is `no_pool` (never in-sample). R2 horizon without scored rows is `no_scored_rows`; any pool bucket under 20 rows is `pool_too_small`; buckets never merge or fill. R3 failed or refused scored trial is `trial_failed` (malformed journal records abort collection); earlier failed trials leave pool. R4 pooled metrics exist only when every plan horizon is `ok`, else row status is first non-`ok` horizon status. R5 comparison arms (`incumbent`, `history_mean`, `implied_move`) store no inner forecasts, report `no_pool`. R6 regression-`target` plans report `unsupported_target`; at most estimated 256 MiB of trial arrays retained (object arrays at 72 bytes per element), past which distribution is `skipped_resource_cap`; non-finite values refuse report; nothing retried or written.
`iv_crush_search_report.collect` validates registration/driver, collects verified outer/comparison results once, then projects candidate evidence/resource counts; v2 requests get `paired_report_v2` (challenger `distribution`, outer-input `iv30`/`exern_iv30`), v1 requests `paired_report`; selection stays the signed blended inner score. `paired_report` uses shared signed validation, pairs whole events across horizons by incumbent availability, keeps broad errors and arm/status counts, and reports equal-event RMSE/MAE/bias differences and year/horizon breakdowns; no matched events is explicit unavailability; malformed inputs refuse. `_v2` adds `implied_ex_earnings` arm (abstains, never imputed), common-matched metrics and cluster-bootstrap differences (`size_paired_report._bootstrap`, `truth` keyword). Native replay/identity errors propagate; pure shape/numeric errors use `ValueError` (invalid horizons stay `INVALID_EXPERIMENT_SPEC`).
`iv_distribution_report` (schema `iv_distribution.v1`) is the report-only signed SIZE-band analogue, read from stored terminal and outer `predictions`; `collect` adds it as `distribution`. Quantile `q` of a scored forecast `f` is `f + Q_q(y - pool_f)` over its pool-quintile bucket (additive). Metrics per horizon and pooled: pinball p10/p50/p90/mean and `coverage_p10`, `coverage_p90`, `coverage_p10_p90`. R1-R6 are SIZE's statuses (`no_pool`, `pool_too_small`, `no_scored_rows`, `trial_failed`, `skipped_resource_cap` at the shared 256 MiB cap, `ok`), with comparison arms `incumbent` and `training_mean` reporting `no_pool`. Metrics never enter identity or selection; SIZE's `unsupported_target` gate is unchanged.
Results concern the frozen dataset's development population, not source-wide completeness, untouched confirmation, production reproduction or release authority. Publication/event-schedule knowledge remains reconstructed/unverified; known dates, actual label windows, holdout union and source ceilings are still mandatory.

| Qualified SIZE condition | Outcome |
| --- | --- |
| Malformed closed panel request or mismatched request/anchor version; an ambiguous-random ticker embargo or evaluation cutoff leaving a fold with no evaluation IDs | `INVALID_EXPERIMENT_SPEC` before reservation/execution (the fold case before target preflight; no scoring). |
| Training event whose magnitude label availability (`label_end` plus one calendar day) is at or after its fold's `training_labels_before`, or evaluation event whose availability is at or after its own fold cutoff, with repeated `PLAN_V3` inner evaluation membership filtered at the minimum owner-specific evaluation cutoff | Filter from the derived fold before registration packing/publication; record `label_end_at_or_after_cutoff` when `label_end` itself is late, or `label_available_at_or_after_cutoff` for the next-day boundary, alongside `embargo_ticker` when applicable; retain the strict filtered-set availability invariant. |
| `PLAN_V3` repeated inner-year membership differs after cutoff/embargo eligibility | `EXPERIMENT_IDENTITY_CONFLICT` during preparation before registration publication; plan construction repeats the validation. |
| Changed binding/hash/environment, driver seal or replay receipt | `EXPERIMENT_IDENTITY_CONFLICT`; no replacement, new fit or replay write. Native admission failures retain their own codes. |
| Compact registration or installed registry over 16 MiB; referenced v1.7 shard bytes over 1 GiB; an individual shard row over 8 MiB; new work beyond original deadline | `RESOURCE_LIMIT_EXCEEDED`; preserve existing evidence, no retry or automatic cap increase. Shards already published before a compact-size refusal remain unreferenced CAS objects. |
| `register` receipt: R1 missing (`MISSING` artifact); R2 bound to other inputs (spec, request, panel request, scope, cutoffs, snapshot, limit); R3 stale validator (source closure or environment differs); R4 corrupt (integrity failure, malformed JSON/schema, payload hash/run id mismatch, payload not bound to the receipt; typed shard-hydration refusals keep their own codes) | R1 `INVALID_EXPERIMENT_SPEC` (`details.reason=receipt_missing`), before any panel, daily_market or catalog write. R2 `EXPERIMENT_IDENTITY_CONFLICT` (`receipt_input_mismatch`), no reservation. R3 same code (`receipt_validator_stale`); re-run `preflight` under current code. R4 same code (`receipt_corrupt`), never repaired or replaced. |
| R5 concurrent `preflight`/`register`; R6 storage outage reading the receipt | R5: receipts and shards are immutable, content-addressed and idempotent to publish; register only reads them and reservation keeps its transactional conflicts, so no lock and no extra refusal. R6: retryable `RESOURCE_UNAVAILABLE`, never reported as R1/R4. |
| Missing, altered, malformed or content-hash-mismatched referenced v1.7 shard | `EXPERIMENT_IDENTITY_CONFLICT` before plan replay; no replacement or replay write. |
| Raw storage exception during native v1.7 admission, or typed `RESOURCE_UNAVAILABLE` during shard hydration | Preserve the storage failure for the caller; do not misclassify an outage as `EXPERIMENT_IDENTITY_CONFLICT`. |
| Read-only collection: complete expired replay; missing terminal | Verified read-only report remains available; missing evidence refuses before work, never invokes a mutable fallback. |
| CLI malformed reference/spec; raw storage failure; recoverable parent `MemoryError`; unexpected programming error | Typed `INVALID_EXPERIMENT_SPEC`; sanitized `RESOURCE_UNAVAILABLE`; static `RESOURCE_LIMIT_EXCEEDED` JSON and exit 2 if refusal output/cleanup can complete; unexpected errors propagate. Fatal OS/interpreter exhaustion cannot guarantee a response. |

## Source-free candidate recipe and single-horizon fit

`magnitude_candidate_recipe.candidate_recipe(family, parameters, *, columns, feature_dictionary_hash)` maps exact `ridge`/`elasticnet`/`hgb`/`mlp` names and closed parameter-key sets (MLP takes one named `profile`) to the existing public model recipe constructors. Those constructors own all values, ordered-column/hash validation and fixed policies; this helper returns their detached family recipe, not a new wrapper schema. It imports no training, sklearn, dictionary or admission module.

`magnitude_candidate_fit.fit_candidate(recipe, train_features, train_labels, prediction_features, *, columns)` checks both legacy/v2 no-fit guards before inspection, then lazily imports the public fitter for the exact recipe schema/model. Successful dispatch also loads the existing training package's transitive legacy training/data modules; importing those definitions is not a source read or admission. One call delegates one horizon's fit exactly once and returns its entire result, including ElasticNet's coefficient/convergence evidence and MLP's one-component, learned-width, iteration and optimizer-loss diagnostics, without retry or wrapping. `size_fit_diagnostics.evidence` validates MLP v1 against its closed recipe and ordered horizons for fresh receipts and replay: exact keys/hash/schema, bounded positive integer iteration/width, one component, finite nonnegative standardized-target optimizer loss, and a Boolean convergence claim. `converged=False` is accepted only for a fixed-budget or chrono recipe at its declared `max_iter` (200 or 400), where the completed budget is successful but sklearn reported optimizer non-convergence. This route is nonnegative SIZE-only, not signed regression. Malformed evidence refuses `EXPERIMENT_IDENTITY_CONFLICT`, never retraining or migrating it. Only opt-in requests v6, v7, v8, v9, v10, v11 and v12 admit MLP; v1-v5 still reject it; v7 adds stopping variants and v8 adds chronological-holdout profiles, and v9 inherits the v8 MLP profiles while admitting ordered feature-set subsets, all without changing earlier recipe identities. New execution sources require fresh seals and do not alter existing reservations. The existing family APIs own closed-policy/order checks, train-only preprocessing, fresh one-thread fitting and finite nonnegative predictions. Native family errors propagate: ElasticNet's numeric conversion can raise TypeError/OverflowError; this helper does not silently normalize it to Ridge/HGB's conversion policy.

| Condition | Outcome |
| --- | --- |
| Unknown family, non-dict parameters or missing/extra parameter keys; non-dict recipe or unsupported schema/model pair | `ValueError` before recipe construction for the former, before delegation or numeric inspection for the latter; family constructors own value refusals. |
| Either no-fit guard active | Its `RuntimeFitForbidden` precedes recipe, columns and numeric inspection. |
| Valid dispatch envelope with invalid policy/order/numeric inputs | Existing family refusal; no retry or partial result. |
| Malformed MLP diagnostics against the bound recipe or ordered horizons | `EXPERIMENT_IDENTITY_CONFLICT` on fresh evidence and replay; no fitting, retry or migration. |
| Valid numeric call | Unmodified family result/schema/recipe ID; no new candidate seal or evidence of source qualification. |

Qualified SIZE plan construction and its bounded worker consume these helpers; v1 execution remains explicit and unchanged. Columns/digests/arrays alone prove no source qualification or fit permission: the v1.6/v1.7 binding, admitted stored inputs and v2 journal route supply those checks.

## Distribution explicit policy

`distribution_run_request.validate_request` and `distribution_book.validate_book_config` are source-free research policy validators, consumed by explicit local callers and synthetic tests; `distribution_report.paired_report` also consumes the book validator. They detach the closed request and refuse unsupported/missing values as `INVALID_EXPERIMENT_SPEC`; no pricing, registration, fitting or holdout authority. `distribution_book.funded_book` consumes separate immutable intents and later USD quotes to compute the research-only settlement cash overlay. Its complete-report-horizon policy requires every supplied scheduled exit and its calendar-day settlement to be on or before `report_end`, regardless of exit-quote availability. Existing stdlib/ArtifactRef, native execution-limit validation and `engine.v2.research.progress` provide dependencies; the book delegates only admitted cash accounting to [evaluation premium settlement](../engine/v2/evaluation/ARCHITECTURE.md), retaining its clocks, metadata, `ticker_cap` status and fixed experiment error envelope. [Field units and limitations](README.md#distribution-explicit-policy) and the [book contract](README.md#distribution-premium-funded-book) apply. `distribution_market` reuses existing native calendar/plan/chain/pricing and CAS artifact APIs for frozen bridges/baselines and D−1 pinned STR-THRU quotes; [clock/import/pricing contract](README.md#distribution-native-market-adapter). `distribution_report.paired_report` reuses book policy validation for common-opportunity histogram-minus-control summaries and calendar/ticker intervals, with NumPy and existing ops/progress helpers; no source/storage reads, writes, fitting or allocator replay. The [paired-report contract](README.md#distribution-paired-report) owns units, clocks, missingness and synthetic producer oracles.

| Distribution book/adapter/report condition | Outcome |
| --- | --- |
| Book: supplied exit/settlement after `report_end` or invalid supported input/arithmetic. Adapter: root ref outside (0,16MiB], bridge outer-year mismatch, invalid alpha or invalid consumed cost/quantity/spread. Report: invalid supplied policy, shape, arithmetic, cohort/clocks or uncertainty. | `INVALID_EXPERIMENT_SPEC`: whole book/report call refuses without partial result/publication; adapter refuses before storage/native quote reads. Full policy schema remains D1-owned. |
| Missing quotes or insufficient entry funding | Book: covered-date funded trade with missing `exit_cash` stays reserved, profit unknown through `report_end`, full net profit per opportunity unavailable. Missing selected entry quote or failed funding limit gives a per-event execution refusal, no debit/unresolved funded position. Adapter: unplannable/missing/unpriceable quote gives an absent map entry or None; caller rejoins the original cohort without survivor filtering. Report: missing paired arm/outcome or insufficient clusters yields incomplete/unavailable contrasts or intervals, never zero substitutes. |
| Adapter native artifact/storage or unexpected malformed-input error | Propagates; no partial publication, source mutation or automatic retry. |

### Distribution declarations

`distribution_candidate_recipe` declares and validates one histogram/matched-point H/HM/HMO recipe with a marker-free `raw` default and an optional `regularised_v1` classifier variant, conservative raw-pair fit/tree budget and opaque trial identities; `distribution_class_support` depends on `distribution_candidate_recipe.validate_candidate_recipe`, maps explicit observed classes to the unchanged 81-bin numerical histogram without smoothing, and its shared class-support decision is consumed by both fresh fitting and admitted fit replay. Public feature/model recipes, numerical histograms, foundation hashing, native errors and executor-limit validation own their contracts. These source-free declarations grant no admission, fitting, holdout or resource-reservation authority; [full policies and refusals](README.md#distribution-declarations-bundle-b-prerequisite) apply.

### Distribution native admission

`distribution_plan.prepare_plan(...)` returns a compact installed-source/environment-bound distribution plan plus the verified native source plan. A distinct native v1.0 distribution run references SIZE v1.7 only for exact source/fold dependencies, with matching population/clocks and existing 16 MiB registration limits; neither SIZE execution nor copied panel payloads is introduced. `DistributionTrials.seal` binds the plan to the existing immutable journal; `start` owns a single-use fold claim and publishes admitted shared CAS cohorts; `read_admission` revalidates stored claims and shards without reopening native outcomes or fitting. A missing/noncallable repository resolver refuses `INVALID_EXPERIMENT_SPEC` before a claim; registrations over 16 MiB refuse `RESOURCE_LIMIT_EXCEEDED`, while missing/oversized implementation sources retain native `INPUT_CHANGED`. Verified identity mismatches refuse `EXPERIMENT_IDENTITY_CONFLICT`; dependency verification failures preserve native errors. Post-claim retryable `OpsError`/`DataError` becomes a fixed-message nonretryable `EXPERIMENT_IDENTITY_CONFLICT`; other errors and preclaim/read-only replay failures propagate unchanged. Claims stay consumed; no whole-operation rollback. Foundation/CAS, native registration, SIZE plan/fold admission, cohort loaders, migrations, native data/ops errors and bounded stderr progress are reused. Current consumers are the C adapters below and synthetic tests; bounded execution remains separate. [Full interface, identity, resource and interruption contract](README.md#distribution-native-admission).

### Distribution fitting and earlier-OOF controls (Bundle C)

`distribution_candidate_fit` supplies the raw fixed numeric pair; `distribution_fitted.DistributionFits` adds admitted, immutable single-use fit/results; `distribution_oof` builds strictly earlier-inner residual controls from centrally admitted training labels. [The complete contract](STR_THRU_DISTRIBUTION/ARCHITECTURE.md) specifies APIs, dependencies, refusal/replay, tail provenance, resource limits and the explicit distinction between residual controls and calibrated probabilities. The B `read_fit_context` seam returns verified plan/fold/admission and projected stored training/features without reopening native outcomes. C is synthetic-tested research code, not a bounded runner or production activation. D's fixed CAS worker and transport-only publication seam are described in the linked contract; C can explicitly select bounded child launch/verification; whole-job containment remains separate.

## Recorded magnitude-search selection

`magnitude_search_trials.SearchTrials` exposes journal API composed by magnitude-search orchestration CLI, which supports bounded-worker inner fitting. `magnitude_search_records` owns journal tables, immutability triggers and reference binding over SQLite/foundation; `magnitude_search_errors` tags artifact failures. Direct dependencies include contracts, foundation, ops migrations/catalog/fingerprints/errors, research target reads, `magnitude_search_blends`, `magnitude_search_evidence` and the `magnitude_search_inputs` cohort loader, which owns native admission through `magnitude_history_inputs.history_binding` and research stored-history/target reads; `magnitude_search_plan.read_search_plan` owns plan admission. Both `engine.models.no_fit` and `engine.v2.models.no_fit` guard native fitting; `magnitude_search_execution` owns its fixed child and consumes `engine.v2.ops.executor.THREAD_VARIABLES`. `magnitude_report.magnitude_metrics` wraps `research.regression_evidence.error_metrics` for pooled RMSE/MAE; `magnitude_search_evidence.normalize_forecasts` wraps that platform's numeric validator with admitted target columns/domain and unchanged nonnegative defaults. For v1.8, same trial/outer journal binds signed IV forecasts, exact native evaluation receipts and target-bearing result schemas; shared helpers grant no independent source authority. IV requests exclude SIZE's blended-selection declaration and retain signed all-horizon pooled RMSE with candidate-ID ties. IV keeps closed untimed worker protocol: completed markers equal static fit evidence, results contain no timing fields, and replay rejects timing-bearing IV evidence. SIZE large-move diagnostics are never applied to signed targets. One `SearchTrials` instance admits each (plan, outer year, inner year) cohort once and shares admitted inputs across cohort trials; `start` returns detached inputs (memo deep copies). In-memory memo holds at most ONE cohort (admitting another drops it), is never persisted and never holds failed admission. Revisits of cohorts this instance already published reload from published manifest (`load_inputs`, bound to published `inputs_id`), not re-admitted from native sources, so returned cohorts always match journaled identity. `_record` compares stored cohort with admitted inputs by streaming `content_hash` (canonical-JSON equality). Drift between instances is detected on re-admission by fresh instance (see Input drift below); within one instance native sources are not re-read after cohort's first admission. First trial of cohort loads labels and journals `validation:<cohort>`; later trials reuse stored record, verified against admitted preflight/inputs_id binding by `_validation`; tampered records refuse `EXPERIMENT_IDENTITY_CONFLICT` and never falls back to a reload.

| Condition | Outcome |
|---|---|
| A submission violates multiple boundaries | Schema/plan/seal admission takes precedence over trial identity; missing start takes precedence over argument/content refusal; content refusal takes precedence over missing native-input binding. Later phase outcomes require preceding guards to pass. |
| `seal(clock=...)` | Verify the plan and installed sources before explicitly initializing the search-owned journal through ops migrations; bind one plan per anchor to those recorder sources. |
| `start`, `record` or `freeze` with missing/older, newer or checksum-mismatched journal migrations | `INTEGRITY_FAILED` with the migration reason before plan/evidence/native reads; no implicit migration. |
| `start(outer_year, inner_year, candidate_id)` for an unclaimed planned trial with valid native source/stored-feature bindings, inner participant preflight and training labels strictly before the sealed inner-fit cutoff | Fresh IV native input admission precedes its immutable start claim and cohort publication; legacy magnitude/SIZE claims still precede native reads. Success returns stored feature rows and qualified training targets bound to the same immutable cohort for every candidate in the fold. |
| Trial outside the sealed plan; `record` before `start`; unsupported SIZE plan schema | `INVALID_EXPERIMENT_SPEC` for an unplanned trial; `EXPERIMENT_IDENTITY_CONFLICT` for a missing start or schema; no native reads. |
| Shared v3 inner folds differ in training/evaluation membership after owner-specific eligibility | Refuse `EXPERIMENT_IDENTITY_CONFLICT` before publishing the executable plan. |
| An admitted, started trial receives both or neither of `forecasts`/`failure` | `INVALID_EXPERIMENT_SPEC` before native input/label reads or any record publication; a missing start takes precedence as `EXPERIMENT_IDENTITY_CONFLICT`. |
| Complete numeric forecast row coverage (no `None` abstentions), finite real predictions in the admitted target domain (signed IV and SIZE blend predictions; nonnegative magnitude otherwise) and integral horizons; complete inner validation labels before the sealed outer-fit cutoff | Normalized evidence preserves every expected event-horizon row. Immutable JSON float/int forecast evidence predates validation-label reads. Scoring and successful terminals require one immutable validation cohort binding native-derived targets and the full receipt to admitted preflight membership, cutoff and recipe; concurrent candidates must agree exactly. Nonempty future/holdout exclusions in an explicit-ID receipt refuse `EXPERIMENT_IDENTITY_CONFLICT`. |
| Non-JSON request; Boolean, malformed or incomplete forecasts, including any `None` prediction | `INVALID_EXPERIMENT_SPEC` before any validation-label read; a malformed native child result is refused during normalization before its `execution-result` is journaled. |
| Explicit `EXPERIMENT_VARIANT_FAILED` fit failure after input admission; defensive local scoring refusal | Record a candidate terminal. An initial scoring refusal raises its original error; a failed terminal write is chained as its cause, leaving an unfinished claim. No other stage creates automatic candidate refusals. |
| `record(failure=...)` receives a registered non-candidate Problem | Raise its sanitized registered policy without a terminal; retain the unfinished claim. Unregistered/non-Problem values refuse `INVALID_EXPERIMENT_SPEC`. |
| Native-input/label admission failure | Fresh IV trial/outer input admission propagates the original exception before claims or shard publication; a later explicit call may retry admission under the unchanged whole-job deadline. Existing IV claims refuse before re-admission; competing fresh callers may both read, but the create-only claim permits only one to publish inputs or fit. Legacy magnitude/SIZE admission and every post-claim failure retain the original exception and unfinished attempt, blocking selection regardless of error code. Public `start` and `record` refuse restart or forecast resubmission, even for a retryable resource Problem. Fresh `start` and native `execution-start` claims are create-only; an already observed claim refuses `EXPERIMENT_IDENTITY_CONFLICT` before native admission. A v3 identical public `start` replay is allowed only when the original start has a committed `inputs:<trial>` association; otherwise it refuses `EXPERIMENT_IDENTITY_CONFLICT` before another native admission. Native `reconcile` may idempotently reuse the exact committed forecasts only after verifying the durable child result and original admission; it never restarts fitting or replaces forecasts. |
| SIZE plan schema is neither v2 nor v3, or a v3 request is paired with another plan schema | Refuse `EXPERIMENT_IDENTITY_CONFLICT` before registration reads or fold admission. |
| Input drift between instances | A fresh `SearchTrials` instance re-admits cohorts; the first trial of a cohort with no journaled validation compares stored vs admitted inputs and refuses changed inputs with `EXPERIMENT_IDENTITY_CONFLICT` "trial native inputs changed after start"; once `validation:<cohort>` is journaled, later trials reuse it verified by `_validation` and do not re-read labels or re-compare native inputs. Within one instance the memoised admission is reused, so drift is not re-read. |
| Durable journal write; raw SQLite error in migration checks, reference reads or transactions | Publish artifacts before catalog commits; a failed commit may leave an unreferenced object, never admitted evidence. Raw `sqlite3.Error` propagates unchanged, except as the chained cause of a refusal-persistence failure; failed transactions roll back. SQLite failure never becomes a candidate terminal. Records are capped at 16 MiB and cannot be updated, deleted or replaced. |
| `freeze()` with every planned candidate/inner-fold attempt terminal | Exclude a candidate after any failed/refused inner fold. Without blended selection: pooled RMSE, ID ties. With it, score one lead-1 row per event against same-row `history_mean` under the declared policy. Under the current `lowest_score_then_candidate_id_ascending` contract, the lowest pooled blend score wins and candidate ID breaks only exact ties; the leader's max(yearly sample-SE, floor) band is diagnostic only (unavailable: `standard_error` null). Freeze outer choices plus the prospective candidate. A pooled-scoring refusal propagates `EXPERIMENT_VARIANT_FAILED` for the whole freeze. SIZE plan v3 supports ordered rolling inner years and shares a repeated year/candidate under `content_hash([plan_id, inner_year, candidate_id])` with cohort `content_hash([plan_id, inner_year])`; the earliest outer fold owns the key after matching post-eligibility training/evaluation membership. Plan v2 keeps outer-scoped identities. For blended selection, an unsupported or missing sealed tie rule refuses `EXPERIMENT_IDENTITY_CONFLICT` without publishing a selection. Request v14 admits optional `selection.winner_rules` (overall, rmse, mae only; else `INVALID_EXPERIMENT_SPEC`); the plan records it, and each outer selection adds per-rule `winners` (ID, tie band) and sorted `distinct_winner_ids`; `selected_candidate_id` stays overall. `plan.blends` entries score as candidate rows (`kind: blend`, ID `blend_id`) in every rule from the equal-weight mean of component lead-1 inner rows (`magnitude_search_blends`); a failed component excludes the blend, misaligned rows refuse `EXPERIMENT_IDENTITY_CONFLICT`. Shared terminals are reused only within one freeze call's 32 MiB cache; evictions reverify. |
| Missing/started-only attempt or outer fold without a successful candidate | Refuse `EXPERIMENT_VARIANT_FAILED`; publish no selection. |
| Exact terminal/freeze replay | Verify submitted-forecast terminals against the separate validation cohort and successful targets/receipt against its exact bytes, without reopening native inputs/labels. SIZE uses the same complete forecast grid; no parallel raw-submission or prediction-subset artifact exists. Return the original result idempotently; refused replay returns its durable envelope without rerunning scoring or raising the initial error again. |
| Current migrated journal missing its seal; valid submission/evidence without admitted inputs, repeated start, changed submission, another plan for the anchor, source drift or corrupt evidence | Refuse `EXPERIMENT_IDENTITY_CONFLICT`; no retry authorization. Missing migrations instead refuse `INTEGRITY_FAILED` under schema admission above. |
| Unavailable artifact, raw `OSError`, or read-time `UNSAFE_PATH` after stored-path syntax admission | Refuse sanitized retryable `RESOURCE_UNAVAILABLE`, including open-time OS errors and symlink rejection; no journal association changes, symlink traversal or attempt-retry authorization. |
| Invalid stored-path syntax or reference; publication `UNSAFE_PATH` | Refuse `EXPERIMENT_IDENTITY_CONFLICT`; invalid reference syntax is rejected before artifact access. Content/hash mismatch during verified reads remains an identity conflict. |
| Journal payload exceeds 16 MiB | Refuse nonretryable `RESOURCE_LIMIT_EXCEEDED` before publishing that record; incomplete attempts remain unfinished and block selection. |
| Submitted-forecast selection | These submission/selection methods do not fit or authenticate estimator execution; wholesale fabrication of matching evidence is outside their consistency guarantee. Native fitting is separately described under [bounded inner-trial execution](#bounded-inner-trial-execution). Neither path grants outer evaluation, deployment, ledger or final-read authority. |

## Sharded cohort inputs

`cohort:<id>` / `outer-inputs:<id>` hold v2 manifests bound by trial inputs, execution results and outer results. Parent/child share transport; v1 records remain replay-only and new fits stream manifests. Feature, training, preflight
planned-input/event-ID and population-sized training-receipt lists are ordered content-addressed sections.
Legacy magnitude sections and bytes remain unchanged (absent/null preflight schema remains legacy). The closed IV preflight schema selects consumed inputs,
excluded-future events and holdout-exclusion sections instead of invented magnitude qualification receipts.
Only scalar leaves stay inline, including the IV target descriptor; a missing IV target-column pin or projection target mismatch refuses before shard reads. Legacy absent pins retain the `absolute_move_pct` default.

* A shard is canonical JSON `{schema_version: magnitude_search_shard.v1, section, rows}`
  published with `ArtifactStore.publish_bytes`; its `ArtifactRef` is its address and it
  names no cohort or position. Rows keep the admitted order. The cut is deterministic
  (target 4 MiB; hard maximum 8 MiB; at most 8192 shards in total across all sections of
  one manifest, so a manifest of ~0.5 KB entries stays under ~4 MiB, well below the
  16 MiB record cap), so equal rows give equal shards; a row or count above the
  maxima is `RESOURCE_LIMIT_EXCEEDED`.
* `cohort:<id>` and `outer-inputs:<id>` hold a small manifest (inline scalar members plus,
  per section, `row_count` and ordered `{ref, rows, first_key, last_key}`).
  `magnitude_search_shards` requires inline values to be JSON scalars (str, int, float,
  bool, None); a list or dict value is refused (`INVALID_EXPERIMENT_SPEC` at build,
  `EXPERIMENT_IDENTITY_CONFLICT` at verify). `inputs_id`
  is `content_hash(manifest)`. A whole-cohort record is read through the loader's v1
  adapter, bound by its content hash; none is rewritten.
* One streaming reader serves parent and child: each shard is `read_verified` (size is
  the allocation bound) and checked for schema, section, row count and boundary keys;
  totals equal `row_count`. Each section has one key comparator (the row's sort key):
  within a shard keys strictly increase, and across shards the previous `last_key` is
  strictly below the next `first_key`, so out-of-order or overlapping shards are refused.
  An empty section has `row_count` 0, an empty shard list and no keys; any shard listed
  for it, or a nonzero count with an empty list, is a count disagreement. Parent and
  child apply the same rule. Matrix evidence keeps today's training / evaluation list
  order. The child transport supplies a header with the inner fold, horizons, execution spec,
  manifest, expected `inputs_id` and store root; limits remain a separate argument and no
  input rows are sent. The child (`load_fit_inputs`) verifies the manifest against the
  expected id, reads only `training`/`features`, and projects rows for selected training/evaluation events and horizons; it opens no repository, catalog or validation target.
  Only recipes declaring `requires_event_dates` project feature dates; missing or noncanonical ISO dates refuse `EXPERIMENT_IDENTITY_CONFLICT`.
  Training dates enter `FitInputs` and identity only on opt-in, preserving existing projections and identities otherwise.
  Manifest, hash, shape and shard failures in the child are infrastructure failures
  (`RESOURCE_UNAVAILABLE`); a header above the 16 MiB record cap ends as `resource_limit`.
  Transport memory is the projected fit rows plus one shard, bounded by the child's
  resident-memory watchdog; child output remains capped at 16 MiB.
* Shards are published, outside the catalog transaction, before the manifest append,
  which is the commit point. Every cohort is sharded, including empty and one-row cohorts.
* `magnitude_search_shards` implements the cut rule, writer, manifest hash and verified reader
  and lists the list-valued members (`LIST_MEMBERS`) as data. A legacy member without a strictly
  increasing sort key carries a `problem` note and no key function; the writer takes a
  caller-supplied key and does not consult the inventory; keyless members are written as
  `{position, row}` rows below.

* `magnitude_search_inputs.load_inputs(store, record, expected_id)` is the one loader every
  consumer (`_record`, reconcile, freeze, outer replay, `_validation`) reads
  through; the fit child and distribution admission/fit context instead call `load_fit_inputs` (same verification
  and reader, projected to the fit rows). A record with the manifest schema is verified against `expected_id`, its sections
  are streamed shard by shard and placed at their dotted paths beside the inline members, which
  are flat scalars keyed by dotted path (`preflight.count`); any other
  record is a v1 whole cohort whose id is its content hash. Both return the same inputs shape.
  A section without a sort key stores rows `{position, row}` (position 0, 1, ...; the loader
  checks it is consecutive and unwraps `row`), so every section has a strictly increasing key.
  A manifest carries exactly the legacy `LIST_MEMBERS` or native IV receipt sections selected by its preflight schema. Non-retryable loader conflicts
  surface as each caller's own evidence-chain refusal; retryable errors propagate unchanged.

| Condition | Outcome |
|---|---|
| Shard missing or `OSError` | Retryable `RESOURCE_UNAVAILABLE`; no association change or candidate failure. |
| Explicit preflight schema other than `research_magnitude_preflight.v1` / `research_iv_crush_preflight.v1` (legacy absent/null remains supported); IV cohort lacks an explicit `target.column=crush_pct_iv30` pin; projection target differs from its cohort | `EXPERIMENT_IDENTITY_CONFLICT` before shard reads or publication; the generic v1 whole-cohort adapter is unchanged. |
| Hash/size mismatch, wrong schema or section, count or boundary-key disagreement, duplicate key, invalid or unsafe ref syntax, manifest hash differing from `inputs_id` (parent or child), a manifest `inline` value that is a list or dict | `EXPERIMENT_IDENTITY_CONFLICT`; no rows used. Inside the fit child every loader failure (conflict, retryable store error, invalid projection arguments, a row missing a requested column) is instead reported as `unavailable`, so the parent refuses `RESOURCE_UNAVAILABLE`; only `MemoryError` (including an oversized header) is `resource_limit` (see the execution table). |
| Crash after some shards, before the manifest | Orphan shards confer no authority and are reclaimable by the store owner; the immutable claim stays unfinished. |
| Manifest committed, later shard lost or corrupted | Fails closed as above on every read. |
| Same slot, different manifest | `EXPERIMENT_IDENTITY_CONFLICT`. |
| Same slot, same manifest (retry after an ambiguous append) | No-op success; shards are content-addressed, so republishing is harmless. |
| A row above 8 MiB or more than 8192 shards | Nonretryable `RESOURCE_LIMIT_EXCEEDED` before the manifest append; published shards stay unreferenced. A stored manifest or section listing more than 8192 shards is `EXPERIMENT_IDENTITY_CONFLICT`. |
| Writer given a row whose sort key is missing, not a tuple of strings/integers, or not strictly above the previous key, or a row that is not canonical JSON or uses the reserved `__nonfinite__` key, or a manifest builder given a malformed manifest or section | `INVALID_EXPERIMENT_SPEC` before that shard is published. |
| Read-time `UNSAFE_PATH` (for example a symlink) on a syntactically valid shard ref | Retryable `RESOURCE_UNAVAILABLE`, like a missing shard; invalid ref syntax stays a conflict. |
| Loader given a manifest with a missing or extra inventory section, an inline member colliding with a section path, or a keyless-section row that is not exactly `{position, row}` with consecutive positions from 0; or a record that is not a dict | `EXPERIMENT_IDENTITY_CONFLICT`; no rows used. |
| Whole-cohort record whose content hash differs from the expected `inputs_id` | `EXPERIMENT_IDENTITY_CONFLICT`; no rewrite. |

Registration, snapshot, plan and execution-spec bindings are unchanged. `inputs:<trial>`,
`execution-result:<trial>` and the outer result bind the manifest hash, so every shard. Outer
replay takes the expected id from the stored terminal and the loader verifies the manifest against
it before reading any shard. Source closures include the shard module, so seals change. Journals
written before activation (smoke and test runs) bound the whole-cohort hash and stop replaying;
this is accepted. Replay identity holds within one format version.

## Stored research-history entrypoint

`python -m experiments.magnitude_history_store build|read` requires an existing catalog file.
Other inputs are an existing artifact-store directory, exact source snapshot, holdout month, evaluation years,
training start, history start (on/before every forecast ceiling) and optional repeatable `--event-id`.
`read` also requires the exact feature snapshot.
The entrypoint fingerprints its installed source closure and numerical environment;
callers cannot submit features, a context document or an alternative producer.
Research owns the native contract, protected build and stored-only reader; ops
supplies existing bootstrap/fingerprinting, with no peer-layer import added.
The CLI uses `engine.v2.data` Repository/errors and foundation ArtifactStore/errors/clock.
Build returns the source/context/output identities; read returns stored rows.
Both actions run shared catalog bootstrap/migrations.
A missing/non-directory store root refuses `UNSAFE_PATH` before bootstrap or ArtifactStore construction;
the CLI never initializes a missing root. Native object admission then checks source contents.
Both are local operations (no provider downloads or model runs). Data/ops failures retain code/message; artifact failures only their
code. Raw local OS/SQLite failures produce `INPUT_CHANGED` without exception text.
Handled runtime failures are stdout JSON and exit 2; argument refusals use argparse stderr.
No partial output or ledger entry is returned.

## Native outcome publication

`native_outcomes.publish_native_outcome` records one admitted success or typed
refusal; `replay_native_outcome` completes its interrupted publication without
evaluation. Both verify the supplied native registration. Callers must also
perform current-request admission before replay or fitting. A success requires
an actual attempt; registration alone never counts as an attempted variant.
Immutable report and outcome objects use `ArtifactStore`; existing catalog evidence
owns separate smoke and recorded outcome slots, globally binding the
registration, result, original row date and hashed ledger destination. Snapshot
and holdout provenance derive from the verified registration, never duplicate fields. No new
catalog table or supervisor coordinator is introduced. File/CSV effects stay outside
short catalog transactions; completion follows durable append and never authorizes promotion.
`export_native_report` creates `REPORT.md` at the registration's fixed store-local
smoke/recorded address only after verified completion; existing bytes never change.
The export has an independent inode (a private copy, flushed and synced before
create-only installation), so editing it cannot alter stored report bytes;
an existing export sharing the stored object's inode is an identity conflict.
Report-bearing publication, replay and export preflight the fixed destination
before new result artifacts, intent reservation, ledger append or completion.
Existing non-directory ancestors and other destination conflicts are R6 before
effects; preflight and CSV/export are not one atomic transaction.
Recorded destinations must be nonempty and bind the exact normalized path used
for append. Saved outcomes require the complete canonical schema, object-valued
failure details and a nonblank UTF-8 success report before any ledger effect.
Saved completion payloads must match canonical expected metadata, preserving JSON
scalar types, before any append or completion publication.
Outcome, report and completion references must match the exact identity rederived
from verified bytes; malformed metadata refuses before ledger or catalog effects.

| Condition | Outcome |
| --- | --- |
| R1 invalid specification, R2 unresolved snapshot, or R6 identity conflict | `publish_native_refusal` publishes private evidence only; no result or ledger row. |
| Empty, directory or symlinked recorded ledger destination | R1 before outcome reservation or ledger access; no default-ledger fallback or conflict evidence. |
| Publish, replay or export called within an active caller transaction | R1 before path access or artifact/CSV effects; leave the caller transaction unchanged. |
| Publish, replay or export with metadata-only magnitude v1.2 | Non-retryable `EXPERIMENT_IDENTITY_CONFLICT` with private refusal evidence only, before outcome/report reads or catalog/ledger/export effects. Validated v1.0/v1.1/v1.3/v1.4/v1.5 are accepted; v1.2 remains registration-only. |
| Admitted R3 look-ahead or R5 holdout denial | Immutable refusal and `refused` row, unless smoke; no current-attempt report. |
| Admitted R4 variant failure | Immutable refusal and `failed` row, unless smoke; no current-attempt report. |
| Same canonical registration/result/destination repeated, including tuple/list-equivalent refusal details | Reuse the first outcome and date; reconcile one terminal CSV row per experiment/variant identity without refitting. |
| Changed result, status, binding or recording destination; corrupt, incomplete or semantically invalid saved evidence | Non-retryable `EXPERIMENT_IDENTITY_CONFLICT` with private conflict evidence before ledger effects; preserve prior report, catalog slot and CSV bytes. |
| Publication/append/commit interruption | Keep complete published objects and any committed intent/row; no rollback or automatic retry. Explicit replay reconciles the same intent. |
| `no_ledger=True` | Do not resolve, read, create, lock or append any ledger path. The smoke slot cannot consume the recorded slot. |

Pre-admission receipts cannot invent admission; rejected-request ledger identities belong to the runner.

## Private run-record export

`record_export.export_run_record` copies one run's private record to
`experiments/EXP-NNN_<slug>/` so `tools/private_mirror.py` backs it up. The
gate and prediction CLIs call it after `run` through `record_export.export_or_skip`,
which returns `("skipped", None)` when no EXP number was given, `(public_result, None)` on success, and
`(None, {"refused": "record_export_failed", "cause": <code>})` when the export raises `OpsError`, `OSError` or `ValueError`; it adds no catalog table and does not
change outcome identity. Every data file sits under `results/`, which
`checks/repo_hygiene.py` blocks (`BLOCKED_SEGMENTS`) and `.gitignore` ignores; `REPORT.md` is
ignored by default-deny. The mirror includes both, including `results/runs/<key>/*.json`. This feature does not weaken
that policy.

Layout: `REPORT.md` (stub: ids, status, the success report text), and in `results/`
`spec.json`, `request.json`, `event_ids.json`, `outcome.json` (result or typed
refusal, replay flag, resource usage as elapsed seconds and peak RSS, snapshot id, commit id, source closure hash, environment, magnitude request, magnitude execution) and
`export_manifest.json` (experiment_id, EXP number, recording mode, trimmed files).
The first run of an experiment_id keeps this flat layout; a different run (another arm, or a recorded run after smoke)
is written under `results/runs/<key>/` (the same files plus its own `REPORT.md`), where `key` is the first 12 hex digits of the sha256
over the spec bytes, request bytes and recording mode.

The operator assigns the EXP number: `--exp-number N` (an integer of at least `lib.FIRST_NUMBER`, 101, or a digit string of at most 9 characters; numbers above 999999999 are refused for every input type, int or string).
The manifest links `experiment_id` to the number; a linked experiment_id reuses its number, so replay
needs no flag. Records are create-only and read back only as regular files capped at 1,000,000 bytes.
Manifest hashes describe the exact bytes on disk. Every conflict is detected before the first write.
Exports on one experiments root are serialized by an exclusive lock on `.record_export.lock` (created, with the root, before the checks below), covering the
ownership check, preflight and publication.
Prediction records also carry the target and model-selection options and the registration's magnitude request and execution documents.

| Condition | Outcome |
| --- | --- |
| `run` with no number and no existing link | `INVALID_EXPERIMENT_SPEC` before any evaluation. `--no-record-export` skips the export and warns loudly on stderr. |
| Malformed `--exp-number`, or a number below 101 | `INVALID_EXPERIMENT_SPEC` before any evaluation. |
| Number held by another experiment_id or an unlinked folder; experiment_id linked to another number (including direct export) | `EXPERIMENT_IDENTITY_CONFLICT`; no writes. |
| Existing result file that is over the cap, a symlink or not a regular file; folder, `results/` or `results/runs/` that is a symlink | `EXPERIMENT_IDENTITY_CONFLICT`; no writes. |
| JSON over the cap | A summary is written instead (original bytes and sha256; for a list, also the longest fitting prefix as `kept`) and listed under `trimmed`. |
| Existing result file whose bytes differ from the hash in its existing manifest, or a manifest missing a document hash | `EXPERIMENT_IDENTITY_CONFLICT`; no writes. |
| Non-finite number (NaN, Infinity) in a document | `INVALID_EXPERIMENT_SPEC`; exports are strict JSON. |
| Symlinked run folder, `results/` or `results/runs/` (see the row above) | Number resolution also refuses it when the followed manifest names the experiment or the explicit number matches the folder, before any evaluation. |
| Outcome published by a CLI error path (a typed refusal raised during evaluation) | Not exported by that invocation; the next replay `run` exports it. |
| Crash after some files, before the manifest | Retrying the same run (same spec bytes) with the same EXP number completes the folder and writes the manifest; a partial folder of a different spec, or one holding unknown files, is `EXPERIMENT_IDENTITY_CONFLICT`. |
| Report text over the cap | `REPORT.md` holds a truncated report plus a truncation line, so replay never exceeds the cap. |
| Manifest whose `exp_number` differs from its folder number | `EXPERIMENT_IDENTITY_CONFLICT`. |
| Non-string slug, non-JSON-serializable document, or empty/non-string experiment_id (resolution and export alike) | `INVALID_EXPERIMENT_SPEC`. |
| Supplied success report that cannot be read | `RESOURCE_UNAVAILABLE`; nothing is exported. |
| Replay over an existing record | A replay of the same run keeps the first persisted bytes silently. The result reports the persisted `trimmed` list from the existing manifest, not the new proposal's. |
| Export fails after the outcome was published | The outcome stays valid; the CLI exits 2 with `{"refused": "record_export_failed", "cause": <code>}`, where the cause is the `OpsError` code, `RESOURCE_UNAVAILABLE` for an OS error or `INVALID_EXPERIMENT_SPEC` for a value error. CLI output carries only the export `status` and `trimmed` list, never the export path. A rerun replays, then exports; a failure that left a manifestless partial folder is completed by a retry of the same run (see the crash row). |

## Reconstructed gate evaluation

`python -m experiments.v2_gate register|run` evaluates one preregistered arm.
It composes native registration, `gate_report` and native outcome/replay/export;
the separate supervisor pricing/evaluation kinds share the fixed child entrypoint.
The fixed recipe requires this runner, seed zero, ordered unique year folds,
option-chain prices, and exactly `strategy` and finite `fill` economics.
Other declarations refuse before repository access. Each arm independently
resolves its immutable plan and reprices its own training and evaluation rows.
The registration binds recipe source, environment, snapshot, population and
holdouts; the report also binds actual history, cutoffs and replay inputs.
This is exploratory reconstructed-history research.
Calendar sessions come from the exact snapshot without projected extensions.
The feature ceiling is the completed session strictly before the earlier of
the strategy's decision and entry. Protected `load_event_history` supplies
`n_prior` and `mean_prior_abs_move` from the calendar's first session onward.
Empty history alone maps the missing mean to zero, retaining its zero count.
History/source dates are never converted into claimed observation timestamps;
schedule-as-known and source publication remain unverified.

Folds partition by gate-decision year. Training uses earlier decision years
whose exits precede both the year start and earliest evaluation feature ceiling.
Each fold fits a fresh depth-one sklearn DecisionTreeClassifier on profitable
training trades, requiring both classes. The shared training-score median
rule freezes its threshold before evaluation quotes/outcomes are read.
Per-event test histories may incorporate earlier completed events, but test
labels never fit the model or threshold. Selection uses score >= threshold.
Every requested event must have a complete native calendar plan; each consumed
pricing set must be complete and finite, otherwise the whole arm refuses.

Reports contain selected and all-candidate mark-based mean P&L (no commissions), row counts,
fold memberships, scores, cash flows, feature ceilings and provenance, and make no
observed-PIT, fill-validation, holdout, promotion or winner claim.
One arm counts as one attempt only when evaluation starts. Recorded success
uses its own report and ledger identity; smoke never accesses a ledger path.
Replay re-admits current inputs then reconciles existing evidence without fitting.
Changed inputs under the same arm identity refuse R6, preserving prior evidence.

| Condition | Outcome |
| --- | --- |
| Explicit excluded/unknown event or final-read registration | `HOLDOUT_ACCESS_DENIED` before features, pricing or metrics; no partial report. |
| Missing prior session, empty fold, incomplete/nonfinite inputs or fitting failure | `EXPERIMENT_VARIANT_FAILED`; existing native failure publication applies. |
| Admission, publication or replay failure | Existing native lifecycle's typed refusal and interruption semantics apply. |

## Native gate-variant pricing

The `native_gate_pricing` supervisor kind launches only the fixed unlayered
`native_gate_entrypoint` child. After the ops stdin/PID launch gate it accepts exactly
`native_gate_pricing` and `native_gate_evaluation`, importing their fixed callbacks.
For pricing, both entrypoint and adapter belong to the verified registration/source snapshot.
The adapter reads staged `spec.json` and
`native_registration.json`, verifies existing preregistration, and checks
the requested identity, resolved plan, source closure and single-thread
environment before pricing. Required `economic_params.strategy` selects the
native strategy independently of arm IDs; the fixed worker requires it before
registration reads or effects, and declared strategies must be supported. Snapshot,
event IDs and holdout context come only from registration.
It never re-resolves a scope head or accepts a supplied trades frame.
Submission uses the existing `SubmitRequest` API and artifact input bindings;
no production entrypoint submits this kind. The worker's catalog connection is read-only.
Each staged document itself must be a nonsymlink regular file of at most 16 MiB;
pathname replacement cannot redirect admitted bytes.
The worker installs one `native_gate_consumption.v1.0` receipt with the immutable plan,
stage inputs and mark-based cash flows; the supervisor publishes it only after worker success.
Installation is create-only and never assigns partial bytes; unsupported hard links
refuse `INPUT_CHANGED`. Existing destinations are never opened, overwritten or unlinked.
This receipt is not an evaluation report or promotion evidence.

| Native worker condition | Outcome |
| --- | --- |
| Recording requested or missing smoke opt-in | Submission `INVALID_REQUEST`; worker defense `INVALID_EXPERIMENT_SPEC` before catalog access. |
| Non-mapping or ill-typed worker arguments, including non-string purpose; unsupported recipe or malformed staging, including missing/null required spec fields or excessive JSON nesting; missing staged bytes | `INVALID_EXPERIMENT_SPEC` before catalog access for malformed arguments and before pricing for malformed staging; `INPUT_CHANGED` for missing bytes. |
| Changed staged spec, registration, expected identity, source (including missing, unreadable or malformed Python) or numerical environment | Non-retryable `EXPERIMENT_IDENTITY_CONFLICT` before pricing; preserve registration and prior evidence. |
| Unresolved pin or non-sweep purpose | `SNAPSHOT_UNRESOLVED` or `HOLDOUT_ACCESS_DENIED`; no pricing receipt or partial report. |
| Incomplete/nonfinite pricing or caught pinned-data failure | `EXPERIMENT_VARIANT_FAILED` for pricing/validation failures; `DataError` uses the shared canonical ops mapping below, preserving ops policy for existing codes and data category/retryability for data-only codes. Underlying codes/types stay in private `data_failure_code`; no success receipt. The replay/catalog regressions define the catch boundary. |
| Unexpected programming failure | The existing worker classifier remains authoritative: unexpected replay exceptions such as `RuntimeError`, `IndexError` or `AttributeError` yield generic `WORKER_FAILED`, private type/location diagnostics and no successful output. This admission-only boundary does not reconcile full-sweep R4 outcomes. |
| Retry/cache/transaction | One attempt; no cross-job cache reuse, so admission is rechecked; no worker catalog transaction or CSV access; the path fits no gates, records no outcomes and orchestrates no sweeps. |
| Existing receipt destination or receipt I/O failure | Non-retryable `INPUT_CHANGED`; preserve existing destinations and the original failure. Private partial bytes or a complete assigned receipt may remain, never a partial assigned receipt or successful output. |
| Successful smoke | Operations job/output artifact rows only; no reusable checkpoint is stored. Native registration/outcome and experiment ledger rows stay unchanged. |

## Sealed gate sweep submission

`python -m experiments.v2_gate_sweep register|submit --no-ledger` accepts a bounded regular JSON roster, a catalog migrated through version 13, its store, explicit `--code-root` and a holdout month; read-only schema admission requires current checksums (`INTEGRITY_FAILED` otherwise), without migration. CLI success exits 0 with `{"roster": <hash>}` for registration or `{"state": "submitted_uncollected", "job_ids": [...]}` for submission; typed refusal exits 2 with only `{"refused": <code>}`. Untranslated foundation `ArtifactError` retains its code in CLI refusals; typed sweep/evaluation boundaries preserve registered codes, otherwise use `INTEGRITY_FAILED` with the original code in private `data_failure_code`. Existing data/registration translations remain authoritative. The closed `native_gate_sweep_request.v1.0` envelope contains `variants` and an ordered, two-member `primary_comparison`; other arms are exploratory. Arm order and explicit event-ID order are canonicalized. Every arm has one immutable `v2_gate.py` plan; experiment, hypothesis, strategy, folds, seed and price source must agree. Only supported fill economics may differ; other declarations refuse `INVALID_EXPERIMENT_SPEC` before population reads or reservation. No prior experiment output or shared prepriced frame is an input. `register_sweep` binds every arm to one verified scope-head `SnapshotRef` and eligible population; the roster seals requests, registrations (each with its environment), coordinator source and implementation ref. A shared SQL reader bounds stored text before Python materialization; the decoder caps JSON at 16 MiB UTF-8: malformed, non-object or oversized rows give `EXPERIMENT_IDENTITY_CONFLICT`; oversized new seals give `INVALID_EXPERIMENT_SPEC` before insertion. Missing seals give `INVALID_EXPERIMENT_SPEC` on submit; register may create one. Existing roster-arm/spec reservations are checked in the seal transaction before insertion. Every reservation call after sealing, including replay, must match the roster before artifact publication and again in its committing transaction; either writer ordering preserves roster-arm bindings. Earlier non-roster registrations remain independent and runnable, outside sweep submission/accounting. Catalogs without a roster table retain single-arm admission.

SQLite transactions and existing canonical JSON/content-hash helpers own identity and atomicity. `submit_sweep` requires matching catalog evidence before staging; `submit_graph` inserts children atomically and replays their job IDs. The regular operations service owns execution; submission never starts a supervisor. Single-arm `v2_gate.py` bindings retain their runner-only source roots. The sealed worker implementation manifest separately binds the evaluation entrypoint and is verified by the launch gate; existing registration bytes are never rewritten. The roster is preregistration, and job success is durable child evidence only. Neither registration nor submission creates scientific outcomes, CSV rows, reports, aggregate attempted counts or a completed sweep index. A failed child cannot imply scientific completion. This interface has no scientific collection, recording, reconciliation or incomplete-run accounting authority. Non-sweep purpose refuses `HOLDOUT_ACCESS_DENIED` before catalog/input access; missing smoke opt-in refuses before effects. No final-read authority is accepted.

| Condition | Outcome |
| --- | --- |
| Register replay or interrupted arm reservation | Verify the saved pin and resume missing reservations; never resolve a replacement head. |
| Submit with partial registration | Refuse `EXPERIMENT_IDENTITY_CONFLICT` before staging/jobs; only register resumes missing reservations. |
| Changed request, source bytes, environment, binding or existing roster arm | `EXPERIMENT_IDENTITY_CONFLICT`; preserve sealed evidence and create no roster for a pre-existing roster-arm/spec conflict. Earlier non-roster arms do not prevent sealing. Both Python APIs translate filesystem/SQLite failures during preparation, sealing, reservation, staging or graph submission to `INPUT_CHANGED`, with private exception type; existing typed errors retain their policy. |
| Unresolved initial or saved pin | `SNAPSHOT_UNRESOLVED`, without fallback. |
| `code_root` that is not path-like | `INVALID_EXPERIMENT_SPEC`, never a leaked `TypeError`. |
| Changed explicit IDs | Saved-pin metadata admission gives R5 for excluded/unknown IDs; changed eligible membership gives R6. |
| Child admission | Exact staged identity, runner-source closure and single-thread environment are required before inputs; malformed staged `ValueError`/`TypeError`/`KeyError`/`RecursionError` gives `INVALID_EXPERIMENT_SPEC`. |
| Child success | Independent prior-session history/fitting/pricing; one create-only `native_gate_result.v1.0` supervisor-committed artifact. |
| Child failure | No successful output or sibling suppression; one attempt, no reusable checkpoint or cache. |
| Data refusal (pricing and evaluation) | Codes registered by ops retain ops category/retryability, including non-retryable `INPUT_CHANGED`. Data-only codes map to a canonical ops code with the data registry's category/retryability (for example `OBJECT_CORRUPT` → `INTEGRITY_FAILED`); the original code stays in private `data_failure_code`. |
| Evaluation input refusal | Registered `ArtifactError` codes retain ops semantics; foundation-only codes give `INTEGRITY_FAILED`. Caught evaluation validation failures give `EXPERIMENT_VARIANT_FAILED`, with private `data_failure_code`. Raw filesystem/SQLite failures give `INPUT_CHANGED` in admission or evaluation. Unexpected programming errors keep generic worker classification. |
| Evaluation receipt | Serialization `ValueError`/`TypeError`/`RecursionError` gives `EXPERIMENT_VARIANT_FAILED` with private exception type; receipt I/O remains `INPUT_CHANGED`. Neither publishes successful output. |

`v2_gate_variant.price_variant(repository, snapshot, spec, *, strategy,
as_of_month, event_ids=None)` resolves one immutable single-arm plan and
freshly prices its eligible canonical events from that snapshot's option
chains and calendar. It accepts a finite `fill` and optional `strategy`
economics declaration, which must match the explicit strategy argument.
The resolver permits that key only for `native-gate-replay`, the fixed native worker and `v2_gate.py`.
The admitted worker requires that declaration; manual fill-only calls retain
their explicit strategy input. Replay consumes the resolved fill. Returned
stage inputs bind the strategy, alpha, snapshot, event population and holdout
context. No prepriced trade frame or previous experiment output is accepted.
The source population uses `research.experiment_population.load_population`
with `purpose="sweep"`; raw quotes are read only after exclusion succeeds.
This is a pricing prerequisite, with no gate fitting or sweep lifecycle.

`python -m experiments.v2_gate_variant --no-ledger` is the smoke entrypoint.
It pins the current scope head once, opens the existing catalog read-only,
and prints execution evidence. It writes no report, artifact or ledger row.
This manual CLI is separate from the admitted smoke worker; neither authorizes promotion.

| Condition | Outcome |
| --- | --- |
| Unknown runner/strategy, external input files, invalid fill, or other economics | `INVALID_EXPERIMENT_SPEC` before population or quote reads. |
| Missing or invalid pin/context, or an explicit excluded event | Preserve the shared population reader's typed refusal; no pricing result or report. |
| Replay cannot price every eligible event | `EXPERIMENT_VARIANT_FAILED`; no partial result is returned. Native data integrity refusals propagate. |
| Repeated call or failure | No cache, internal retry, transaction or publication; recompute from the same pin, retaining no partial result. |
| CLI omits `--no-ledger` | Refuse before opening the catalog. |

## Scientific gate sweep collection

| Condition | Outcome |
| --- | --- |
| Collection or observer requested | `native_sweep_collection.collect_sweep` returns immediately after sealed `submit_sweep` admission/exact job replay and collection. `v2_gate_collect.run_sweep` waits for submitted jobs to terminate or reach its positive finite timeout, then collects. Neither starts/stops workers or takes over supervisor ownership; timeout leaves jobs pending. Workers retain no recording authority. |
| CLI purpose, mode and context | Both actions require an existing migrated catalog and seal, explicit source/holdout context, and exactly one smoke opt-in or ledger destination. Non-sweep purpose refuses `HOLDOUT_ACCESS_DENIED`; missing/conflicting mode refuses `INVALID_EXPERIMENT_SPEC`, both before CLI catalog/input access. `main(argv)` prints sorted index/refusal JSON: exit 0 for complete success, 2 for incomplete results or handled refusals; unexpected programming errors propagate. |
| Collection/CLI dependency boundary | The collector consumes `v2_gate_sweep.submit_sweep`, native registration/outcomes, `gate_report.render_gate_report`, ops catalog transactions/bounded-text admission, registered artifacts, spec parsing, fingerprints, bounded native evidence readers/writers, job reads/`MAX_JOB_FAILURE_BYTES`/errors, contracts and foundation; `native_outcomes` consumes `ops.native_registration.read_native_evidence` and `native_evidence_json`. The CLI consumes staged-input reading, ops catalog/job reads/errors, data `Repository`/errors and foundation artifacts; its only execution edge is to the collector. |
| Immutable collection context and replay | The first canonical arm owns immutable `native_sweep_{mode}_intent` and `native_sweep_{mode}_index` references without replacing other registration evidence. The intent binds roster hash, installed collector-source closure, mode and normalized ledger address; its hash is the collection run ID. Drift under an existing mode refuses R6 with immutable-context recovery. Smoke/recorded identities are separate but use the same staged jobs. Exact replay compares immutable index/result bytes without fitting, job retry, duplicate recording or evidence replacement. Complete content-addressed objects may remain unreferenced after interrupted reservation. |
| Unverifiable collector implementation | R6 (a declared `.py` file over `source_closure`'s 8 MiB per-file size bound is an unverifiable source and refuses `EXPERIMENT_IDENTITY_CONFLICT`); recognized propagated source-read I/O interruptions instead yield retryable `RESOURCE_UNAVAILABLE`. Before submission, admission requires the installed on-disk closure to match its import-time snapshot and both caller coordinator entries to match installed entries; a failed baseline or known installed drift refuses before further source reads. The collector's installed-root exception in root architecture §5 permits source comparison only: no catalog/artifact/network effects or bytecode-attestation claim, and no caller-data path uses that root. Other worker sources remain governed by the seal. |
| Terminal output admissibility | Success requires the job's exact terminal attempt number/state/fence, its sole named canonical `native_gate_result` and exact registered identity/provenance, including the reference derived from verified bytes; outputs from other attempts cannot substitute. Cancellation/recovery may advance the job fence. After exact-attempt admission, a succeeded attempt’s sole `native_gate_result` output naming an absent artifact registration refuses `INTEGRITY_FAILED`. |
| Generic worker failure or missing result | A dispatched child ending in generic `WORKER_FAILED` or with neither a result nor a typed refusal receives immutable coordinator R4 (`EXPERIMENT_VARIANT_FAILED`) in either mode, distinct from the original ops retry policy. In recorded mode its permanent CSV row is keyed by `(id, spec_hash)` with `stage=failed`, preventing a later `ran` row under that identity. The original ops problem/diagnostic reference remains in the index; worker records are not rewritten. |
| Registered refusal | Apart from the explicit generic-worker R4 accounting above, preserve code, category and retryability. Native-supported R4/R5/feature refusals use existing outcomes; identity and typed infrastructure refusals remain indexed without fabricated scientific outcomes. |
| Recorded success | Render the arm's own result, compare/publish the existing native outcome, reconcile its replay-keyed ledger row and export its report. A conflicting earlier single-arm outcome refuses R6. |
| Smoke | Publish only mode-labelled report/index artifacts and sweep-specific metadata. Never call native outcome/replay/export APIs, write native smoke/outcome slots, or touch a ledger. |
| Interrupted publication | Collector/observer storage interruptions are retryable `RESOURCE_UNAVAILABLE`; catalog constraint violations and malformed stored collection evidence refuse R6. Collection opts into R6 for queue/resource/progress receipt corruption, including initial submission replay; malformed stored failure JSON retains `INTEGRITY_FAILED`. Unexpected programming errors propagate, and delegated APIs retain their documented refusal policies. Changed sealed context remains R6. Intent and per-arm native intents resume ledger/report reconciliation; no final index exists until every terminal arm's applicable publication finishes. |
| Invalid collection input or active caller transaction | `INVALID_EXPERIMENT_SPEC` for rejected mode, path or roster admission, or a non-idle catalog connection; other input-admission filesystem I/O remains retryable `RESOURCE_UNAVAILABLE`. Ledger admission rejects non-directory or looping parents and overlong paths, permits absent destinations/parents, and requires any existing leaf to be regular without following symlinks; this preflight does not prevent later replacement races. |
| Pending, attempted or failed arms | Each admitted/dispatched variant counts once, whatever its result; unattempted queued/cancelled jobs count zero. Pending states, including `retry_wait`, block completion, native recording and index freezing. With all children terminal, the immutable index has `complete=false` if any arm failed/refused, retaining successful siblings. |
| Native evidence byte admission | Collection's 16 MiB UTF-8 budget bounds native registration/outcome/completion/result JSON, registered-reference metadata and canonical evidence writes, including intent/index. An admitted registration reference over cap propagates nonretryable `RESOURCE_LIMIT_EXCEEDED` with byte details before object reads; native outcome APIs do not publish a conflict-refusal receipt for it. Other oversized or malformed native evidence retains R6. Registered-reference metadata admission instead retains `INTEGRITY_FAILED` for oversized, non-text or invalid-encoding values; admitted metadata that cannot be decoded as a reference refuses R6. Existing intent/index references must match the reference derived from bounded expected bytes; verified reads remain no-follow and bounded by registered size. `max_evidence_bytes` covers submission, registration verification and native outcome/replay/export; default None preserves existing callers. SQLite transactions, foundation identity/artifact verification and native publication own persistence; filesystem work stays outside catalog write transactions. |
| Existing report comparison | Collection accepts only an exact byte match through a bounded, no-follow regular-file read; oversize, growth or differing bytes refuse R6. The bound is expected report size, not a report-wide JSON ceiling; non-opting callers keep existing limits. |
| Stored job/attempt failures and authority | Collection explicitly opts into a 1 MiB UTF-8 ceiling for job-failure reads through initial submission replay and observation; its attempt-failure reads use the same ceiling. Oversized failures refuse R6 before decoding, without truncation. Wrong-type, invalid-encoding or malformed job failures retain `INTEGRITY_FAILED`; malformed attempt failures refuse R6. The shared default is 8 MiB, with explicit larger finite budgets for historical recovery. Future oversized supervisor failures preserve the full original `problem.v1.0` artifact and persist a bounded summary/ref. SQLite internals and other receipt fields are outside this failure-field bound. Collection grants no final-read, promotion or winner authority; reconstructed-history/holdout limitations remain unchanged. |

## Evaluation recording and promotion receipts

| Condition | Outcome |
| --- | --- |
| `record_evaluation_result` has no `run_dir` or its results are not a `Mapping` | Raise `LedgerError` before appending a `ran` row. |
| `publish_receipt=False` | Append the `ran` row; skip artifact validation, finalization, and receipt publication. |
| Receipt publication is enabled and the artifact matches the run and spec | Append the row, finalize the checklist and `recording_mode`, then publish a receipt for the exact final bytes. |
| Validation or receipt publication fails after the append | Keep the `ran` row; the row alone cannot authorize promotion. |
| Promotion consumes an artifact | Require matching artifact, requested spec, receipt, run ID, digest, and qualifying ledger row; otherwise refuse with `PROMOTION_LEDGER_RECEIPT_MISSING`. |
| An `EvalResult` is recorded | Use its own `run_dir` for its metrics artifact, including for grid arms. |

## Durable experiment CSV publication

`lib.ledger_append` and `ledger_ensure` serialize cooperating writers through
one stable `<ledger>.append.lock`, including first-file creation. Publication
preserves the exact previous byte prefix and exposes only complete CSV records.
Success guarantees file and directory durability, including interrupted parent
creation; unrelated ancestors need only traversal access. Existing access-mode
bits are retained; a newly created ledger is private.
This lock is distinct from the ops refusal identity lock, which may enclose an
append; the append helper never acquires that outer lock. Direct file editors
do not participate in this concurrency guarantee. No catalog transaction is
opened, and callers remain responsible for their outcome/receipt reconciliation.

| Condition | Outcome |
| --- | --- |
| Missing required row/header fields, invalid replay key or directory-creation marker, malformed CSV, exceeded CSV field limit, unterminated existing record, or symlinked destination | `LedgerError`; no CSV replacement. |
| `unique_by` omitted | Append every supplied row, preserving existing legacy duplicate-row behavior. |
| Optional `unique_by` names a previously stored key | An identical complete row is a no-op; contradictory or duplicate stored rows refuse with `LedgerError`. The return value counts newly appended rows. |
| Temporary write or file fsync fails before replacement | Prior CSV remains; a killed process may leave an unreferenced temporary file. No automatic retry. |
| Parent creation or its sync fails | No CSV publication. Persistent directory-creation markers let a retry finish only the required parent syncs. |
| Directory fsync fails after replacement | New complete CSV exists, durability is uncertain; no rollback. Exact keyed replay can complete directory sync without duplicating rows. |
| Existing CSV changes before replacement outside the shared lock | Refuse the observed conflict without restoring stale bytes. Concurrent uncooperative edits are unsupported. |
| Repeated `ledger_ensure`, or identical keyed replay | Existing CSV bytes remain unchanged. Neither operation emits a recording or promotion receipt. |

## Native prediction prior baseline

`prediction_report.validate_prediction_spec` admits only the Python runner
`experiments/v2_prediction.py`, `computed_moves`, empty economics and ordered,
unique four-digit year folds, with an integer seed in [0, 2**32) bound as run
identity. The prior estimator is deterministic and does not consume
randomness, so `prediction_result` supports only seed `0` and refuses other
valid seeds before computed-move outcome reads; registration may still bind
another valid seed as identity.
`prediction_result(repository, registration)` reads only registered eligible targets from the exact registered snapshot/month.
Each fold fits `DummyClassifier(strategy="prior")` through the shared fold helper
on earlier-year labels available strictly before its January 1; constant
intercept features make no market-feature claim. Fitting limits numerical
thread pools to one within a restoring context. Empty train/test or single-class
training refuses `EXPERIMENT_VARIANT_FAILED`; unsupported declarations refuse
`INVALID_EXPERIMENT_SPEC` before target reads. No final-read option exists.
The deterministic JSON result includes OOF/per-fold Brier and clipped log-loss,
ten fixed reliability bins with weighted ECE, and score/event-ID rank deciles.
Empty bins use null rates. Random and rolling holdouts are separately excluded.
`render_prediction_report(..., spec=..., no_ledger=...)` binds the supplied
hypothesis by spec hash and renders these metrics, provenance and limitations.
These functions have no cache, retry, writes or partial-result return; the caller
owns admission/publication/recording. No return, P&L or promotion claim follows.

`python -m experiments.v2_prediction register|run` consumes a JSON spec and an
existing catalog/store and explicit holdout month. It fingerprints its executing checkout. Register is
metadata-only. `read_native_registration` verifies the stored identity; run performs current
admission before replay or evaluation; missing registration is R1. R3/R4/R5
refusals use that admitted identity and never export a current-attempt report.
R1/R2/R6 preserve private receipts only. Unless `--no-record-export` is given, `run` (it requires `--exp-number N` unless the experiment_id is already linked) also writes the private run record after a published or replayed outcome on the normal path; a refusal published by the error path is exported by the next replay (see Private run-record export). Untyped evaluation/rendering errors use
retryable `WORKER_FAILED`, never terminal outcomes or CSV rows. `--no-ledger`
isolates smoke recording; otherwise `--ledger` is required. Completed `REPORT.md` is exported through the
shared immutable outcome lifecycle; retries reuse the original result/date.
Stored spec/source/snapshot/scope/environment identity is checked before population
admission, so a changed request cannot consume an original variant's refusal slot.
A current holdout denial preserves R5 and its private receipt even when an earlier
immutable completion prevents a second terminal CSV row; prior reports stay unchanged.

## Bounded inner-trial execution

`SearchTrials.execute(outer_year, inner_year, candidate_id, limits=...)` remains recorder-owned native inner fitting, without outer evaluation, reclaimed starts, ledger or final authority.
The same fixed child additionally accepts closed `regression_candidate_execution.v1`, bound to its target descriptor, recipe and ordered columns.
Its internal `regression_forecasts` policy adapter calls shared `training.fit_routes.check_fitting_allowed` before inspection and reuses `horizon_fitted` without a floor; target-aware matrix evidence and family diagnostics preserve signed values.
Native v1.8 trials/outer reuse this route: all 33 candidates finish inner evidence before freeze, only the selected one is refit per outer fold, and durable forecasts plus fit accounting precede IV evaluation-label reads. Regression `record` without native execution accounting refuses `EXPERIMENT_IDENTITY_CONFLICT` before forecast/terminal publication or evaluation reads; legacy submitted forecasts remain supported. Receipt replay checks exact native context, membership, objects and finite signed rows without reopening targets or fitting. Existing SIZE defaults remain unchanged; regression library runs use sealed child limits and the same immutable job deadline. The magnitude and SIZE CLIs refuse regression; causal incumbent/training-mean execution is not part of this search-only report.
The installed source seal covers the fixed child and all transitive fitting sources; the ACK, limits and zero-retry protocol is shared.

| Condition | Outcome |
|---|---|
| Explicit positive integer `memory_bytes`, `cpu_seconds`, `wall_seconds` | Bind these limits to the immutable trial execution start. Linux child affinity uses the lowest currently allowed CPU; numerical thread variables are one. This selects a core without reserving it from other host work. |
| Concurrent `SearchTrials.execute` calls on one host | Serialize trials per host or size `wall_seconds` for peak concurrency (#845). |
| Regression request passed to magnitude or SIZE CLI | `INVALID_EXPERIMENT_SPEC` before catalog access or dispatch; the SIZE route also refuses before other metadata or parent containment. |
| Missing/extra limit keys, Boolean/noninteger/nonpositive or platform-unrepresentable values | `INVALID_EXPERIMENT_SPEC` before a claim or subprocess launch. |
| Direct `run_fitted_trial` call | Requires exactly those three resource keys plus an integer `cpu_id` in `[0, 2**31 - 1)`, excluding Boolean values. Revalidates all limits before input access, scratch creation or launch; malformed resolved limits refuse `INVALID_EXPERIMENT_SPEC`. CPU availability is still enforced by child setup, not reserved by this pure check. |
| Parent Linux affinity query unavailable or empty | `RESOURCE_UNAVAILABLE` before a claim or subprocess launch. Child limit/affinity setup failure instead preserves the post-claim unfinished attempt and refuses `RESOURCE_UNAVAILABLE`. |
| `run_fitted_trial` source is not exactly `{manifest, inputs_id, store_root}` | `INVALID_EXPERIMENT_SPEC` before scratch creation or launch. |
| The child header exceeds 16 MiB | The child emits `resource_limit`; `RESOURCE_LIMIT_EXCEEDED`. |
| The child's manifest check, shard read, hash, shape or ordering fails, or a projection row lacks a fit column | The child emits `unavailable`; `RESOURCE_UNAVAILABLE` (infrastructure failure, unfinished claim kept). The loader itself raises `EXPERIMENT_IDENTITY_CONFLICT` (retryable store errors propagate); the child maps every loader error to `unavailable`. Inline paths colliding with a section or each other are refused like `load_inputs` does. |
| A buffered child-output record exceeds 16 MiB, or the child's resident memory exceeds its limit loading its rows | `RESOURCE_LIMIT_EXCEEDED`; preserve the unfinished claim, publish no candidate failure and block freeze. The input is not serialized and has no byte cap. |
| Started trial with admitted cohort | A fixed fit-only subprocess streams stored features and qualified training targets from the manifest, never a repository, catalog or validation targets. Every horizon uses the existing fresh-fit pipeline and declared candidate recipe. |
| Child reaches a horizon fit | Parent independently reconstructs its matrix/event evidence and commits a non-replayable fit admission before acknowledging. Completion is separately acknowledged only after its immutable evidence commits. Counts distinguish admitted fit attempts from completed fits; an interrupted admission does not prove the estimator was entered. |
| Child returns a checked result after exit and reap | Commit immutable `execution-result:<trial_id>` with the exact native result, original attempt/limits and admitted input hash before execution/forecast/scoring publication. Successful fits publish complete forecasts before validation labels open; original scoring policy applies. Public `record` cannot finish an unfinished native attempt. |
| Candidate scoring refuses after successful native fits | Preserve the successful execution receipt and durable `refused` terminal. Initial scoring propagates `EXPERIMENT_VARIANT_FAILED`; replay returns the intact receipt without refitting or rescoring, and freeze excludes that candidate while retaining successful peers. |
| Estimator-local `EXPERIMENT_VARIANT_FAILED`; signed route fit/forecast-validation `ValueError` or `ArithmeticError` | Record the attempted/completed prefix and candidate failure. The signed child emits only `failed`, never private diagnostics; memory/I/O/import/unexpected failures retain infrastructure/resource classification. Other candidates and folds remain required by `freeze`. |
| Memory, CPU or elapsed-time limit; launch/import/pipe/protocol/abnormal-exit failure | Limits refuse `RESOURCE_LIMIT_EXCEEDED`; invalid JSON, missing events, messages after a result or evidence/completion mismatches refuse `EXPERIMENT_IDENTITY_CONFLICT`; unsupported events/progress envelopes, setup, I/O, missing results and other infrastructure failures refuse `RESOURCE_UNAVAILABLE`. Retain the unfinished claim and block freeze; never convert these failures into candidate exclusion or retry, even for retryable Problems. |
| Resource enforcement | Child resident memory (VmRSS watchdog, see the memory ceiling contract) and `RLIMIT_CPU` bounds process CPU time; the parent bounds child elapsed lifetime, including waits for journal acknowledgements. Parent I/O is not preempted; an expired child deadline is checked when it returns and after child exit, before accepting completion. These are per-process fit caps, not shared-host reservations or a cap on parent admission/journal I/O. Only fixed single-threaded native estimators run. |
| Native completion replay/freeze | Revalidate the durable child result, every admitted/completed horizon, matrix digest, complete forecast digest and ordinary terminal chain; launch nothing and reopen no native labels/features. Changed limits, missing/corrupt evidence and caller-submitted terminals refuse native replay. |
| Interrupted execution or publication without a committed child result | Immutable claims cannot restart. Reconciliation refuses missing/incomplete result evidence, including a failure before the result association commits; unreferenced artifact bytes confer no authority. Selection remains blocked. |
| `SearchTrials.reconcile(outer_year, inner_year, candidate_id, limits=...)` | Revalidate the sealed source/plan, exact limits, admitted cohort, durable result and complete fit-marker prefix; idempotently finish only missing execution/forecast/validation/terminal writes. Conflicting existing evidence refuses. No child launch, fitting, claim deletion/reset, forecast replacement or candidate-count reduction; sealed retries remain zero. |
| Reconciliation needs validation evidence | Reuse independently checked durable shared validation without reopening labels/features; otherwise revalidate current native inputs and publish forecasts before native validation-label reads. Shared-input/resource errors propagate without candidate exclusion. Only estimator-local failure or candidate scoring refusal creates a candidate terminal. |
| Reconciliation after terminal publication | Re-read and verify the committed cohort, durable result and fit-marker evidence, then return the original receipt without writes or refitting, under both no-fit guards. A refused terminal retains its successful fit receipt and does not rescore. |
| Fitting guard active | Both parent no-fit guards refuse before a new claim or subprocess launch; completed replay remains read-only. |

The child uses standard-library subprocess, selectors, resource limits and JSON; no
optimizer, alternate estimator pipeline, scheduler, queue or retry engine is introduced.
Execution uses ops thread-environment constants and existing foundation/journal publication.
Journals sealed to older recorder sources are not automatically recoverable; missing native
result/forecast bytes cannot be replaced by a new fit.
Scratch inputs are removed when the call exits. Completed evidence is consistency-checked,
not authenticated against wholesale journal fabrication. Frozen selections
keep their submitted-forecast label and confer no execution authority.

## Exploratory RUNUP exit comparison

`runup_exit_report.compare_runup_exits` and `python -m experiments.v2_runup_exits`
compare a declared target/stop roster with the existing STR-RUNUP fixed-day control.
They use the merged native population, calendar, entry selector and exit walker;
there is no scheduler, model fitting, threshold search or production caller.
The closed request requires explicit unique event IDs, one fill alpha, explicit
`quote_price_times_quantity` or `entry_debit_fraction` threshold units and one to
eight named target/stop arms. Fractions are signed ratios of each position's positive
net opening debit at the declared alpha, including spread but excluding fees,
commissions and contract multipliers. No per-event thresholds, clipping or conversion
from percentage points is performed. Fractional reports additionally expose each
arm's effective quote-unit thresholds and entry-debit basis; P&L retains quote units.
The CLI requires an exact snapshot ID and holdout as-of month; its JSON input
must be a regular file bounded to 1 MiB. Admission precedes any quote read.
`--no-ledger` is an accepted no-op.

The existing D−14 entry and last-pre-print exit use only observed snapshot sessions.
All admitted events must plan successfully. Contracts are selected once from each
entry chain using native STR-RUNUP (long ATM call/put, first expiry at least 30 DTE).
Selected DTE must agree with expiry minus entry day; ATM ties use lower strikes.
A fixed-day walk validates every held leg on every session through the common
14-session horizon before any target/stop arm runs. Missing/ambiguous/unusable
marks, expiry overrun or incomplete calendar refuse the entire cohort, including
when an arm would have exited before the missing mark. No survivor subset returns.

Every arm retains those exact contracts, quantities, entry dates and fill alpha.
Daily crossing, equality and conservative ambiguous-stop behavior belong to
`experiment_exits.walk_exit`; ambiguous stops use alpha zero at exit. Monetary
outputs are quote price × quantity (spread modeled; commissions/fees and the contract
multiplier absent). These are daily mark-based hypothetical results,
not intraday execution, stop-price fills, realized returns or an optimized strategy.

The JSON report contains paired per-event outcomes and deltas, all-arm counts,
entry contracts, snapshot/holdout pins, full recipes, source closure and environment
identity. Its canonical binding hash identifies reproducible inputs; a separate
report hash covers the complete output. This is exploratory evidence, not a sealed
preregistration, immutable run or promotion authority.
The CLI opens the catalog read-only and prints once; neither helper nor CLI writes
reports, artifacts, ledger rows or orders. Refusals carry no partial metrics; there is
no retry, fallback source, projected calendar or partial-success mode.

| Condition | Refusal and context |
| --- | --- |
| Malformed/duplicate-key, nonregular, oversized or invalid request | `INVALID_EXPERIMENT_SPEC` before repository access; no stage/counts. |
| Holdout exclusion or invalid admission context | `HOLDOUT_ACCESS_DENIED`, population stage/counts. |
| Entry selection, common coverage, fractional debit/conversion or pairing fails | `EXPERIMENT_VARIANT_FAILED`, current stage/counts; zero compared. |
| Repository integrity or unresolved snapshot | Native code; stage/counts only after comparison admission starts. |
| CLI filesystem or SQLite failure | `INPUT_CHANGED`, no stage/counts. |

### Registered RUNUP execution

`v2_runup_study` composes `registered_runup` with existing native v1.0 registration/outcome
protocols; focused synthetic research tests are its other caller. Dependencies are
contracts/data/foundation/ops, `threadpoolctl`, the bounded staged-input reader and
`runup_exit_report`; no scheduler or schema is added. One explicit target/stop candidate
is compared with fixed-day 14 on the complete explicit cohort; seed zero/empty folds reject unsupported fitting declarations.
Callers supply an exact committed SnapshotRef; preparation never resolves
a scope head. Metadata-only registration seals spec hash, plan, snapshot, cohort,
holdout month/versions, source closure, single-thread numerical policy and the
installed `threadpoolctl` version (`environment.thread_control`; a changed version
refuses with EXPERIMENT_IDENTITY_CONFLICT). `run_runup` logs stage lines to stderr. Source
identity describes on-disk files, not loaded bytecode. Replay needs the original spec:
the seal retains only its hash.

Run validates the exact request and intact registration before accessing any outcome
slot. Terminal replay still re-prepares metadata only, skipping market payloads and
comparison. An unrelated scope-head move is safe; changed source/environment, pin,
scope, cohort or month cannot reuse the seal.
The comparison runs under `threadpool_limits(1)`; its inner report records
environment identity without a thread policy; the outer registration owns that
policy and runner identity. Canonical comparison JSON is stored directly as the native
report artifact, returned by reference without Markdown export; inner mode/hash stays intact.

Candidate plus control is one planned/attempted variant. Only calls reaching
comparison can publish its supported scientific failure terminal. No ledger path is
accepted; `--no-ledger` is an optional no-op and outcome/completion use the existing no-ledger slot. This seals reconstructed
selection evidence, not OOS, as-known data, a complete search or release permission.
Whole-cohort coverage and daily-mark units remain the exploratory comparison contract above.

| Condition | Enforced outcome |
|---|---|
| Invalid policy/cohort/spec JSON, missing/non-directory spec or catalog path, nonregular catalog, or missing registration | `INVALID_EXPERIMENT_SPEC` before comparison; no terminal association. Post-parser results are one JSON document, exit 0 on success or 2 on refusal (including replayed scientific failure); argparse errors exit 2 with stderr diagnostics and empty stdout. |
| Non-v1.0/final-read seal | `HOLDOUT_ACCESS_DENIED` before outcome access. |
| Changed request/source/environment or corrupt seal | `EXPERIMENT_IDENTITY_CONFLICT`; no outcome-slot access or replacement. |
| Registration population/holdout refusal | Native typed failure; no reservation or attempted variant. |
| Admitted comparison emits a supported scientific failure | Immutable failed/refused terminal, attempted count one, no report or partial cohort. Other typed failures propagate without a terminal. |
| Resource/publication interruption | Later snapshot/artifact/repository filesystem or SQLite failures remain `RESOURCE_UNAVAILABLE`; no synthesized scientific failure. A durable intent resumes without market reads; before intent exists, an exact retry may repeat the deterministic comparison. |
| Malformed/oversized stored evidence or conflicting terminal | Catalog/terminal integrity failures retain the native integrity refusal; admitted registration-reference or prepared-binding overflow instead gives nonretryable `RESOURCE_LIMIT_EXCEEDED` with `registration_bytes`/`max_registration_bytes`. No evidence replacement. Both register/run enforce the 16 MiB default or explicit JSON budget; reservation preflights binding/catalog bytes before publication and bounds both stored-evidence checks. Report/market bytes keep their own policies. |

## Selected-candidate outer evaluation

`magnitude_search_outer.execute_outer_fold` is a selected-fold runner. It requires an existing
frozen selection and completed native execution/terminal evidence for every inner
trial before public `freeze`/`execute` replay. Missing or submitted-only evidence
never launches inner work; permitted candidate failures retain sealed exclusions.
Outer execution uses the frozen winner and never reselects; it re-runs `freeze()` unless the driver shares its own. A distinct immutable `outer-*`
namespace binds the plan, selection, recipe, limits and installed outer/child sources. With `winner_rules`, slots are keyed `[plan_id, outer_year, candidate_id]`; a non-overall failure commits a failed terminal, never retried. A blend winner refits its components (`fsum` mean, `magnitude_search_blend_outer`); a failed component fails the blend (overall: refuses the run); `best_non_blend_id` is also refit; distribution `blend_not_distributed`.
Only refit units get bounded horizon refits. Every fit marker commits
before its child ACK; forecasts and accounting commit before
outer targets open. Training is strictly prior to the outer fit.

`magnitude_search_evidence` shares native input admission, matrix identities,
forecast coverage and target-receipt validation across inner and outer callers.
Stored-panel admission includes verified event dates only for opted-in recipes; missing or noncanonical dates refuse `EXPERIMENT_IDENTITY_CONFLICT`; other rows and `inputs_id` stay unchanged.
SearchTrials wrappers preserve their existing error boundaries and Real/Integral
submission semantics; outer wrappers require JSON-native numeric types. Target
validation reconstructs the protected receipt from admitted physical preflight.
Static imports bind these helpers into recorder/outer sources.
Completed replay verifies the full chain without payloads/fitting; native responses
require valid terminal/durable evidence bound to exact attempts and limits.
Replay is read-only and launch-free; every call rechecks journal integrity, except `run_search`'s refits share one `freeze()` (`workers>1`: admitted once, bound by hash; collect pooled); other values refuse `EXPERIMENT_IDENTITY_CONFLICT`; per-unit checks run.
Freeze and submitted recording require valid evidence.

Fresh inner/outer admission streams complete validation, retaining only fold participants'
primary keys and registered numeric features; full stored `inputs_id`, matrices and fits are preserved.
Slim cohort documents have their own content hashes, so their journal/result IDs
differ from the old full-row hashes. Changed producer/recorder closures require fresh build contexts and seals; old sealed
runs fail closed, and no historical receipt or artifact is rewritten. The child
projects qualified training/evaluation rows and selected horizons/columns while streaming
shards. Child output and the journal retain their 16 MiB limits; the input cap is removed,
so a large fold is bounded by the child's memory limit. Selection and cutoff rules are unchanged.

| Condition | Enforced outcome |
|---|---|
| Invalid outer year or limits | `INVALID_EXPERIMENT_SPEC`; no outer claim or payload access. Limit admission precedes journal/plan checks. |
| Missing/older/newer or checksum-mismatched journal migrations | `INTEGRITY_FAILED` before plan/evidence/native reads; no implicit migration. |
| Missing frozen selection, incomplete/submitted-only inner evidence, changed source/selection/input/result binding | `EXPERIMENT_IDENTITY_CONFLICT`; no missing inner execution or replacement. Prior journal associations remain unchanged. |
| Either no-fit guard on a new outer call | Its original `RuntimeFitForbidden` propagates before affinity resolution/claim; completed replay never invokes either guard. |
| Invalid child progress, completion or forecast coverage/types | `EXPERIMENT_IDENTITY_CONFLICT`; retain fit evidence; no targets or terminal. |
| Selected estimator fails after one or more horizon starts (zero: `winner_rules`) | `EXPERIMENT_VARIANT_FAILED`; persist attempted prefix, failed execution; no forecasts. Overall: no terminal; other `winner_rules` units commit a failed terminal, listed in `refits`. |
| Shared native-input/target admission or resource failure, including late/missing outer targets | Preserve the typed refusal; retain the unfinished claim and durable forecasts; no partial result, retry or replacement. |
| Repeated unfinished outer claim | `EXPERIMENT_IDENTITY_CONFLICT` at create-only start; no refit or recovery. |
| Artifact publication/read failure, 16 MiB journal cap, or raw SQLite failure | Existing journal policy applies: integrity conflicts, resource unavailability, `RESOURCE_LIMIT_EXCEEDED`, or unchanged raw SQLite error. Keep committed evidence/unreferenced complete objects; no retry or rollback of earlier records. |
| Invalid replay evidence or target receipt | `EXPERIMENT_IDENTITY_CONFLICT`; no native payloads, fitting or new associations. |
| Missing any outer terminal during collection | `EXPERIMENT_IDENTITY_CONFLICT` before any outer replay; no writes or missing-work launch. |
| Metric computation refuses | `EXPERIMENT_VARIANT_FAILED` propagates; no successful terminal/report or candidate substitution. |

The `outer-terminal` record binds training lineage by reference only: it carries `inputs_id` (Merkle hash of published `outer-inputs` manifest, which includes `training_inputs`) and neither inline `training_inputs` nor per-horizon `training_event_ids` in `fit_diagnostics`. `evaluation_inputs` stay inline. Replay loads the manifest for the terminal's `inputs_id` and verifies it by manifest hash before reading any shard; a missing manifest, or one whose hash differs from `inputs_id`, refuses `EXPERIMENT_IDENTITY_CONFLICT` (retryable store errors propagate); no inline fallback, no rewrite. Journal holding older terminal refuses replay; rerun. `collect_outer_results` inventories all outer terminals/limits, admits native inner evidence once per call (SIZE `stored_selection=True` never refreezes),
then verifies every fold's source/evidence bindings through a replay-only path, returning a deterministic
read-only aggregate; no admission is cached across calls. Fold/horizon metrics keep complete forecast-target pairs;
primary RMSE pools event/horizon errors, not fold RMSEs; equal complete
horizon counts keep event weights equal. The prospective recipe is the
latest outer fold's frozen INNER winner. Journals own source/fit/input evidence;
results carry only their IDs and selected summaries. Collection persists no report artifact, export or ledger row and adds no holdout evaluation, final read, release or deployment authority.
Research is reconstructed, not observed point-in-time. Direct dependencies are
the search plan/journal/trial/execution/evidence/inputs/refits modules, contracts, foundation,
ops migrations/fingerprints/errors, both no-fit guards, `engine.v2.research.magnitude_inputs.load_magnitude_targets`
for outer label reads and `magnitude_report.magnitude_metrics` for fold/aggregate scoring.
The evidence helper separately consumes native history admission and research stored-history/target APIs; no new scheduler, parser, estimator or third-party dependency is added.

## Magnitude search orchestration

`v2_magnitude_search_run` composes public plan, journal, trial and outer APIs as `seal`, `run` and read-only `collect`.
Run and CLI collection require the exact distinct driver seal binding plan/ref and full driver source closure. One pre-work roster check (unfinished claims, premature selections) gates serial and bounded-worker execution; fit children stay single-threaded (MLP too), preserving request identity and the parent/child memory contract.
Freeze precedes selected outer evaluation; no fit retries; winner policy unchanged.

CLI reuses bounded staged-input reader, strict duplicate-key decoder, typed spec/reference admission and shared canonical JSON stream. Collection preserves outer report identity, using read-only
SQLite. No persisted report framework, scheduler, ledger, final-read or release authority.

Each invocation revalidates bindings/evidence, without cross-call admission caching. CLI calls `seal_search_run`/`run_search`. Direct engine dependencies: contracts, data, foundation, models, ops, research.

| Condition | Enforced outcome |
|---|---|
| Invalid CLI flags/resource arguments, worker declaration, registration-read budget or embedded-NUL paths | Parser exit 2 with stderr and no stdout or storage. All actions share the loader's pure budget validator; `--max-registration-bytes` defaults to 16 MiB affecting only initial registration loading. Direct `run_search` limit admission refuses `INVALID_EXPERIMENT_SPEC` before journal access for an invalid worker declaration (Boolean, non-integer, or outside 1..max(8,usable-CPUs)) or invalid execution limits; only v2+ requests may declare workers. |
| Qualified SIZE request v2/v3/v4/v5/v6/v7/v8/v9/v10/v11/v12 passed to `v2_magnitude_search_run` | `INVALID_EXPERIMENT_SPEC` before catalog or registration access; use `experiments.size_search` for RSS watchdog, parent/job containment and receipt admission. |
| Missing metadata, catalog or store; raw artifact, filesystem or SQLite failure | CLI emits sanitized `RESOURCE_UNAVAILABLE`, exit 2; absent inputs are not created. |
| Malformed/duplicate-key JSON, nonobject metadata, invalid typed reference, or nonregular/symlink/oversized metadata file | `INVALID_EXPERIMENT_SPEC` before dispatch; no partial result. Metadata reads are capped at 16 MiB per file. |
| Run/collect with missing or incompatible journal migrations | Driver admission refuses `INTEGRITY_FAILED` before search-plan/evidence access; no implicit migration. |
| Missing/different driver seal or changed installed source/plan binding | `EXPERIMENT_IDENTITY_CONFLICT`; no fitting or binding replacement. An unbound started journal cannot acquire a driver seal. |
| First seal, exact seal replay or concurrent phase publication | Seal uses journal migrations, immutable append; the association transaction checks phase absence. Exact replay is read-only; losing that race refuses without driver association. |
| Unfinished/orphan inner or outer claim, or selection before fresh inner work | `EXPERIMENT_IDENTITY_CONFLICT` before fresh fits; no claim reset or fit retry. |
| Durable inner result or completed outer terminal | Verify/reconcile all claimed inner results, replay completed outer folds before fresh fits; finish only missing inner publication, never refit or replace evidence. |
| Candidate scoring refusal; shared/resource failure; no eligible candidate | Continue only after public reconciliation verifies durable refused terminal; other failures stop. No eligible candidate refuses `EXPERIMENT_VARIANT_FAILED` before new outer work. |
| Journal publication/transaction fails | Failed transactions roll back their association, earlier evidence and unreferenced complete objects remain; no whole-run rollback or automatic retry. |
| CLI typed `OpsError`/`DataError`; unexpected builtin failure | Preserve complete typed `Problem` in one refusal document, exit 2; unexpected builtin errors propagate. Opened connections close either way. |
| Output exceeds byte budget or output staging fails with an artifact, filesystem or SQLite error | Report bytes discarded; only the refusal document reaches stdout, emitting `RESOURCE_LIMIT_EXCEEDED` or sanitized `RESOURCE_UNAVAILABLE`. Other staging errors propagate. Prior journal commits remain. |
| Stdout write or flush failure | Original stream error propagates; no retry or second document; downstream may hold a prefix; stdout stays caller-owned. |

`eligible_history`/`size_panel` `materialize(workers=1)`: non-positive-integer `workers` refuses `CONTRACT_MISMATCH`; `workers>1` uses `eligible_history_pool`/`magnitude_panel_pool` (context/producer drift `INPUT_CHANGED`, dead worker `RESOURCE_UNAVAILABLE`, no partial commit).

### `size_quantile_metrics`

Pure. `crps_quantile`, `level_width`, `cell_scores` refuse bad input (`ValueError`; non-finite history drops); others assume finite aligned rows. No width: `level_width_burn_in`/`level_width_empty_bin`. Skips: `cell_small`, `constant_e`, `zero_e_residual`.

### Qualified SIZE panel (opt-in)

`size_panel.materialize(repository, source, *, workers=1, **request)` composes public eligible-history admission with research qualification, publishing immutable rows and returning context plus feature SnapshotRef. `size_panel.read(repository, source, feature_snapshot, *, columns=None, **request)` re-admits that artifact, returning context, serialized feature snapshot and projected rows; no rebuild. Both require explicit month, frozen 30-day policy, event IDs, all 1/3/5 horizons, history start/limits, history and price snapshots, source start and metadata limits, with no producer override. Malformed requests/projections refuse before dependent reads; changed installed source gives `INPUT_CHANGED`; contract, protected-membership and limit failures keep typed data refusals. Anchors are invocation-local, source-version-qualified detached cache values. Exact committed context reuses its snapshot; incompatible receipts refuse `IDENTITY_CONFLICT`. Native immutable objects publish before catalog commit; interruption can leave unreferenced objects, never a committed receipt. No production caller, fitting or final-holdout authority. Depends on eligible-history admission, research, data, foundation, ops fingerprints; installed-root discovery selects code only, never data roots. [Research architecture](../engine/v2/research/ARCHITECTURE.md) owns the v3 dictionary, reconstructed quote decoding/contribution boundary and stored-row contract.

### SIZE real-data preparation (`size_prep_inputs`)

Library-only, no data-run authority. Inputs: a Tier-1 source root (read-only: capped regular-file sidecars/bodies), explicit tickers, session ceiling and write root holding `catalog.sqlite`, non-symlink path unrelated to every named production root. Depends on `engine.v2.ops` (`bootstrap.open_catalog`, `errors.fail`, and `cli.computed_moves_command`), `engine.v2.foundation`, `engine.v2.data` (`Repository`, `computed_move_bounds.TABLE`) and `engine.data.fetch.CachedEntry` for Tier-1 sidecars. Outputs: `tier1_history_manifest.v1` (pins entry key, `fetched_at`, body hash; ceiling bounds sessions, `fetched_at` is retrieval vintage, never merged), source bounds and one `computed_moves` generation committed only under write root, and `size_prep_provenance.v1` record labelled reconstructed. Pinned fetcher re-hashes served bytes (`INPUT_CHANGED`); `generate_bounds` refuses unpinned refresh targets (`SOURCE_NOT_FOUND`) before commit, missing source root (`INVALID_REQUEST`), unsafe or oversized inputs (`SOURCE_INVALID`, `RESOURCE_LIMIT_EXCEEDED`) and no-op head without bounds (`PUBLICATION_REFUSED`). Supplied `history` pairs used as given (non-pair: `INVALID_REQUEST`); absent selects default fetcher. Failed provenance writes after bounds commit leave them unprovenanced; reruns no-op, recording bounded parent. Refresh targets come from shared computed-moves selection over write-root snapshot, not experiment membership; this module neither implements nor bypasses holdout, embargo or fold controls (`ExperimentHoldouts`, `eligibility_policy`, registration folds); detail: `experiments/README.md`.

**Workspace manifest admission.** `build_manifest(..., allow_exclusions=True)` produces `tier1_history_manifest.v2` with canonical `excluded_tickers` list for requested tickers lacking Tier-1 history; opt-in must be boolean. `validate_manifest` accepts only exact shape/version pairs: v1 has no `excluded_tickers`; v2 requires sorted, unique, trimmed list disjoint from entry tickers; entries and exclusions cannot both be empty. Malformed manifests refuse `INVALID_REQUEST`. In strict mode, pinned fetcher returns empty history only for v2 listed exclusions; unlisted targets refuse `SOURCE_NOT_FOUND`. Before snapshot read, `admit_manifest` calls `resolve_size_scope_snapshot` (`size_scope_repository`'s workspace/scope checks); invalid handles/scopes refuse `WORKSPACE_REFUSED` (reason `workspace_invalid` / `scope_invalid`) without source reads or workspace writes; unexpected snapshot-read failures: `WORKSPACE_REFUSED` (reason `storage_failure`). Reads pinned-snapshot event rows via read-only `workspace.source`, `MAX_EVENT_OBJECT_BYTES` (64 MiB) pre-decode cap per fragment: excluded tickers with events refuse `PUBLICATION_REFUSED` (reason `excluded_ticker_has_events`), nonempty exclusion list without `earnings_events` table refuses `PUBLICATION_REFUSED` (reason `event_coverage_unavailable`). `size_scope_repository` records workspace-local scope-head pin; admission publishes canonical manifest object under manifest version in `workspace.store`, registers it, records `size_prep_manifest_admission.v1` read pin in workspace catalog/store. Depends on `ResearchWorkspace`, `DataQuery`, `KeyPredicate`, `engine.v2.data.events.TABLE_NAME`, `register_artifact`, `transaction`, `resolve_size_scope_snapshot` and `size_scope_repository`. Legacy write-root `generate_bounds` refuses v2 manifests with `WORKSPACE_REFUSED` (reason `workspace_admission_required`). **Workspace bounds publication.** `generate_workspace_bounds(workspace, scope, manifest, *, source_root, as_of, clock)` publishes source bounds through `ResearchWorkspace` whose catalog rows (`copy_closure_rows`), closure objects (`admit_closure_objects`) and scope head (`commit_scope_head`) are in place; `scope` must be refresh namespace (`shadow`/`smoke`). Order: validate manifest (v1 or v2) and `as_of == session_ceiling`; `admit_manifest` (event-bearing exclusions refuse before any write); require workspace catalog's `scope` head exactly at pinned snapshot; run `cli.computed_moves_command(..., include_source_bounds=True, objects_root=workspace.paths.store)` with strict pinned fetcher against `<workspace>/catalog.sqlite`, `<workspace>/supervisor.lock` and workspace store; then write `size_prep_provenance.v1` record under `<workspace>/size_prep/` and `size-prep-bounds:<record_id>` read pin binding record, admission id and bounds snapshot. R1: refusals keep native codes (`WORKSPACE_REFUSED`, `PUBLICATION_REFUSED`, `SNAPSHOT_NOT_READY`, `SOURCE_NOT_FOUND`, `SNAPSHOT_CLOSURE_BROKEN`); head missing or differing from pinned snapshot refuses `WORKSPACE_REFUSED` (reason `head_not_pinned`). R2: refresh atomically commits one final snapshot; record follows; failures return nothing. R3: no repair, fallback, retry or history fetch beyond manifest. R4: moved heads, including by prior publication, refuse, so workspaces publish bounds once; failure between commit and record leaves workspace to discard and rebuild. R5: writes only under workspace root; Tier-1 source root is read-only. R6: malformed manifests, scopes or clocks fail closed. Stderr logs stage timings, exclusion count.

**Workspace eligible-history and panel preparation** (`experiments/size_prep_history.py`). The private `_derive_history_limits(repository, snapshot, event_count, *, margin=2)` reads bounds snapshot's `earnings_events`, `daily_market`, `computed_moves`, `computed_move_bounds` and `price_history` fragment records and returns `eligible_history`'s exact five-key limits: source rows, fragments, largest object and total bytes are snapshot totals times `margin`; object bytes also times `EXPANSION_FACTOR` (16); output rows are larger of `event_count * 3 * margin` and bounds table's rows times `margin`. Before resolving bounds snapshot, `prepare_workspace_panel` probes bounded catalog (tables, fragments, catalog bytes, per-table fragments, partitions) under caller `metadata_limits`, in rolled-back read transaction, covering every history table (missing: `CONTRACT_MISMATCH`); `RESULT_LIMIT_EXCEEDED` propagates unchanged. `event_count < 1` or a non-integer margin below 1 refuses `PUBLICATION_REFUSED` (reason `limits_unavailable`). `prepare_workspace_panel(workspace, scope, record, *, event_ids, as_of_month, history_start, source_start, metadata_limits, clock, workers=1)` composes producers (shared `workers`) over workspace holding a `generate_workspace_bounds` result: `record` must be that `size_prep_provenance.v1` record (recomputed `record_id`, label `reconstructed`, `source_snapshot_id` the workspace pin, and byte-equal to its `<workspace>/size_prep/` file), and workspace `scope` head must be its `bounds_snapshot_id`. Calls `eligible_history.materialize` and `size_panel.materialize` on a `Repository(workspace.conn, workspace.store, pin_snapshots=True)` with fixed policy `grouped_ticker_embargo.v1` (30 days), horizons `[1, 3, 5]`, `price_history_snapshot` as bounds snapshot and derived limits, and returns, with ref, `size-prep-panel:<id>` read pin binding record, history and feature snapshots, eligibility plan id, sorted-`event_ids` hash and limits. R1: producer codes propagate unchanged (`HOLDOUT_ACCESS_DENIED` when a target is excluded by grouped eligibility, `RESULT_LIMIT_EXCEEDED`, `CONTRACT_MISMATCH`, `INPUT_CHANGED`); failed record checks: `PUBLICATION_REFUSED` (reason `record_invalid`); non-bounds head: `WORKSPACE_REFUSED` (reason `head_not_bounds`). R2: pin follows panel return; failure after history snapshot commit leaves that complete, content-addressed snapshot unreferenced (reruns reuse it), returning nothing. R6: ids, scope, window fields, metadata-limits container, positive-integer `workers` are type-checked (`INVALID_REQUEST`) pre-producer; producers validate limit contents and date formats; record's provenance file: one capped no-follow regular-file open. **Workspace development targets** (`experiments/size_prep_targets.py`). `derive_workspace_targets(workspace, scope, record, *, tickers, event_start, event_end, as_of_month, history_start, metadata_limits, clock)` runs `prepare_workspace_panel`'s record, head and bounded-catalog checks (shared `checked_bounds`), resolves bounds snapshot, and first bounds `earnings_events` fragments by caller's `max_total_object_bytes` and `max_object_bytes` (`RESULT_LIMIT_EXCEEDED`, pre-read), then takes universe from `load_population` (already removing random and rolling-six-month holdout events) restricted to explicit sorted-unique `tickers` and half-open `[event_start, event_end)` ISO window. `eligible_history.plan_targets` then runs grouped-embargo plan (policy `grouped_ticker_embargo.v1`, 30 days, horizons `[1, 3, 5]`, limits derived from bounds snapshot for universe size) non-strictly, returning retained ids and ids with null label bounds (ticker with no bounds row stays fail-closed `CONTRACT_MISMATCH`). Development targets: universe ∩ retained; `dropped` lists other universe events with grouped-eligibility reasons, `label_bounds_unavailable`, `event_before_history_start` (dated before `history_start`) or `forecast_before_history_start` (earliest forecast ceiling before `history_start`, even for in-window dates). Planning excludes both before-start kinds; all non-strict-plan events, calendar, bounds and eligibility reads carry decoded-byte cap. Records a `size-prep-targets:<id>` read pin binding record id, window, a hash of `tickers`, hashes and counts of universe, targets and dropped, universe plan id (over universe less events removed as `forecast_before_history_start`, which `universe_sha` still covers; `materialize` recomputes its own over retained targets) and limits; returns that document, sorted target ids, dropped list and pin ref. R1: bad types, ticker list or window: `INVALID_REQUEST`; invalid record: `PUBLICATION_REFUSED` (`record_invalid`); empty universe or target set: `PUBLICATION_REFUSED` (`no_targets`); universe event neither retained nor accounted for: `plan_incomplete`; head, limits, plan and producer codes propagate unchanged. R2: pin written last; refusals return nothing. R3: no repair, retry, ticker substitution or window widening. R4: moved head: `WORKSPACE_REFUSED`; another workspace's record: `PUBLICATION_REFUSED` (`record_invalid`). R5: writes only through `workspace.conn`/`workspace.store`; production never opened. R6: malformed input fails closed pre-read; `materialize` still refuses `HOLDOUT_ACCESS_DENIED` for any unretained target.
`size_pnl_prereg.require_preregistration` returns `spec_hash_checked`/refuses `EXPERIMENT_IDENTITY_CONFLICT` (`planned_row_*`, `spec_*`, `preregistered_*`). `size_width_prereg`: `experiment_id_conflict`, `ledger_malformed`. `size_width_{sweep,tuning,band,flex,diag}`: `tuning_receipt_*`. `size_width_fallback`: `ladder_too_coarse` retry. `size_{width,pnl}_pricing`: `engine.chain_index`. `size_width_fake`: draws, `tuning_C`, anchor. `size_width_diag`: `report_input_{changed,too_large}`/`diag_*`. `size_width_report`: `report_period_missing`/`report_windows_mismatch`. `size_width_driver.run`, no output: `spec_not_preregistered` (also `run.py`); `windows_invalid` (`INVALID_EXPERIMENT_SPEC`); `require_pins` unpinned stage-plan table→`table_absent`, pre-quote. EXP-191 `size_mw_{prepare,inner,outer}`, `run.py`, guard-then-pre-bounding: `size_mw_arms.windows_of` refuses `windows_invalid` (`INVALID_EXPERIMENT_SPEC`: bad `windows`, `periods` unlike its names, other-than-shared outer window; no registered fallback); inputs bind the block; later change→`population_changed`.

EXP-188: `size_pnl_{inputs,outer_inputs}` bind v14/outer-year forecasts; `size_pnl_readers` keys (`HOLDOUT_ACCESS_DENIED`, `label_availability_missing`); `size_pnl_receipts`: 1/8 MiB caps, `SYNTHETIC_IN_TUNING`; `size_pnl_synthetic`: `SYNTHETIC_OUT_OF_SCOPE`. `size_pnl_sources.build_sources`: `sources_config_invalid`, `expected_invalid`, `input_unreadable`, `store_missing`, `catalog_unavailable`, `snapshot_{missing,mismatch,metadata_too_large}`, `crush_snapshot_invalid`, `plan_{hash_mismatch,schema_unknown,anchor_mismatch,registration_mismatch,id_mismatch,malformed,too_large,unreadable}`, `selection_missing`; `args.experiment_spec` `selection_binding: pre_selection`: seal before snapshot (`seal_unavailable`, `{plan,registration,seal,panel}_id_mismatch`, `lead_unavailable`), `selection` unread, `selection_binding_invalid`; driver: `selection_binding_invalid`, `selection_binding_mismatch` unless hashed spec agrees, `pre_selection_non_m0` (beyond M0); `size_pnl_tables`: `source_{table_missing,value_invalid}`, `plan_frame_empty`, `production_hash_mismatch`. `size_pnl_driver.run`, unreceipted pre-bounding: hash differs→`spec_not_preregistered`; bad `windows`→`experiment_windows` `windows_invalid`. Block receipted; bad plan, `facts_incomplete`: no receipt; replay: `*_receipt_changed`; outer: `inner_*_mismatch`, `scope_mismatch`, `outer_*`; smoke: `scope`.
`run_synthetic` publishes decisions, then `t11_synthetic.md` atomically. `size_pnl_assemble.assemble` (`--stage report`) writes `REPORT.md` likewise; (independent books, not board P&L; `size_pnl_audit` table); refusals `report_{scope_unsupported,windows_mismatch,period_missing,out_dir_invalid,receipt_stage,receipt_chain_mismatch,receipt_malformed,inputs_mismatch,tickers_invalid,ticker_missing,nonfinite_pnl}`, `report_decisions_{missing,mismatch,columns,empty,invalid}`, `tuning_receipt_{missing,unreadable}` (legacy). `size_pnl_account` loads EXP-134 `margin.py`. `size_pnl_gprod` (G_PROD; `--sources-config` `gate_fold`/`gate_inputs`): `gate_{config_incomplete,binding_invalid}` and `gate_{fold,inputs}_{missing,invalid,sha_mismatch}` refuse `INVALID_EXPERIMENT_SPEC` before catalog open; `gate_input_missing`, `gate_input_nan`, `thin_pool` are undetermined, never no; G_PROD is the straddle book (E_str); universe `Scorer._gate_in_domain` (missing cap passes); rows record `mcap_usd`; `entry_state` takes no cap.

EXP-190 (`guides/size_quantile_move_design.md`): `size_quantile_prereg` never writes ledger; refuses `stage_b_pending` (`planned_row_*`, `spec_*`, `preregistered*`, `experiment_id_conflict`, `ledger_malformed`, `run_log_malformed`); new ids: own `<id>_` directory. `size_quantile_binding.{bind_grid,bind_b3}` check v14: `v14_{grid,selection,report}_mismatch`, `m3_unbound`, `b3_unbound`, pre-selection-with-selection/report→`selection_binding_mismatch`.
`size_quantile_sources.load_sealed_panel`: `workers_invalid`, admission, then rows (`registration_schema_unknown`, `panel_binding_mismatch`, `dictionary_mismatch`, `panel_mismatch`, `admission_empty`, `sealed_malformed`, dead-worker→`RESOURCE_UNAVAILABLE`, unsealed-pre-selection→`seal_unavailable`). `training_labels`: admitted (`HOLDOUT_ACCESS_DENIED`, `event_ids_invalid`), before-cutoff.
`size_quantile_folds.annual_folds` (plan-sealed years; `fold_parity_mismatch`, `sealed_malformed`, `years_invalid`, `POPULATION_COLLAPSED`).
`size_quantile_y0.y0_report`: `y0_{inputs_invalid,none}`, `fold_parity_mismatch`, `sealed_malformed`, `RESOURCE_LIMIT_EXCEEDED`; chain cap 768 MiB → `RESOURCE_LIMIT_EXCEEDED`; bad caps → `QUERY_NOT_BOUNDED`.
`widen_coverage` (manual W0a CLI): [contract](README.md#widening-coverage-report-w0a).
`dist_tier4_parity` (CLI; legacy `tier4`, `data` Repository/errors, `foundation`, `ops.{bootstrap,errors}`, `research.progress`, `dist_tier4_inputs`, `tier4_oos_refit`): [contract](README.md#parity-against-the-stored-table).
`dist_tier4_publish` (CLI; parity imports, `tools.v2_dist_fill_store`, `dist_tier4_child` library): failure after commit leaves head moved; [contract](README.md#publishing-the-rebuilt-tier-4-table).
`size_quantile_baselines.{pool,band,implied}_quantiles`: unscored `forecast_missing`/`refused_draw`/`non_finite_output`/`pool_too_small`/`implied_move_invalid`; bad input `ValueError`.
`size_quantile_b3`: unbound year→`not_testable`; `b3_{plan_mismatch,series_unbound}`, `duplicate_event_id`. Pre-selection: B3 `selection_absent`.
`size_quantile_pool`: bad pool→`INVALID_EXPERIMENT_SPEC`; dead-worker→`RESOURCE_UNAVAILABLE`; over-bound→`RESOURCE_LIMIT_EXCEEDED`/`RESOURCE_UNAVAILABLE`.
`size_quantile_fits`: `panel_*`, `feature_*`, `selection_*`, `fixed_parameters_mismatch`, `training_label_invalid`, `fold_inputs_invalid`, `grid_invalid`, `RESOURCE_LIMIT_EXCEEDED`.
`size_quantile_walk.fit_walk_forward` write-once `fit_<year>.json`: gap→`years_not_contiguous`; changed/invalid receipt→`fit_receipt_{changed,unreadable}`; memory/oversize-publish→`RESOURCE_LIMIT_EXCEEDED`; fit `ValueError`→`fit_failed`, stops.
`size_quantile_arm_s.fit_arm_s` write-once `arm_s_fit_<year>.json`: `raw_receipt_mismatch`, walk refusals, `RESOURCE_LIMIT_EXCEEDED`; `fit_failed` year continues; `scale_burn_in`; inner/median fits pooled.
`size_quantile_calibration`: unscored `non_finite_output`/`calibration_burn_in`; `tail_pool_thin`→no-CRPS. `size_quantile_arm_{tables.evaluate_arm,verdict.{judge_arm,stage_a_verdict}}`: `scored_share_below_floor`/`period_no_paired_events`/`bootstrap_too_few_groups`/`no_usable_cell`/`conditional_bootstrap_too_few_groups`/`calibration_failed`(Q-arm-only)/`fit_failed`(also-Stage-A)→`not_testable`. Both: bad input `ValueError`; `RESOURCE_LIMIT_EXCEEDED`.
`size_quantile_stage_a.run_stage_a`: `windows_invalid`, `stage_a_{years_invalid,report_changed,tails_mismatch,b3_changed}`, `spec_changed`, `implied_move_unbound`, reader/B3/arm-S-refusals; atomic v4 report.
`size_quantile_run` (`--spec-path`; 8 GiB watchdog→`RESOURCE_LIMIT_EXCEEDED`): `smoke_{tickers_invalid,out_dir_not_fresh}`, `{input_unreadable,out_dir_not_directory,run_inputs_changed,stage_a_years_invalid,windows_invalid}`, unknown-declaration→`selection_binding_invalid`; guard, pre-label/B3 refusals precede fits.
`size_quantile_amendment`: `amendment_missing`, `amended_*`.
`size_quantile_stage_b_{run,receipt,quantiles,fills,entry,decide,exit,report}`→`stage_b_{run_inputs,quantiles,fill_inputs,tf_ratio,decisions,outcomes,report}.json`: `stage_b_amendment_pending` (until `f6_complete` seals `constants_id`); `stage_a_not_passed` (unequal/non-`YYYY` run/report `years`), `input_too_large`, run-inputs publish `OSError`→`WORKSPACE_REFUSED`/`run_inputs_publish_failed`, `quantile_{receipt_unbound,inputs_unbound,rebuild_mismatch}`/`quantiles_changed`/`{fill_*,f_*}`/`entry_coverage_unprinted`/`decision_date_invalid`/`taken_not_entered`/`causality_limit_missing`/`outcomes_{cutoff,exit_date}_invalid`/`{sealed_binding,tf_ratio,decisions,outcomes,report}_changed`. Plan: sealed-panel targets, walk-forward years; none: `empty_population`. `decide` (P0,TF_s): donors cut at lead-1 decision date; cutoff/R-median history: universe; `--tickers` narrows exits/report; outside-universe: `non_trade` first; else missing: `undetermined`. `sealed_binding_changed`, `decision_date_invalid` refuse pre-labels. Exits: pre-cutoff only.

## EXP-191 `report` stage

`size_mw_report.run`, manual-only. Refusal order: guard; `windows_invalid` (`INVALID_EXPERIMENT_SPEC`: bad block, or periods or boundaries unlike registered ones); `model_stage_missing` (M0's two summaries); `population_changed` (`population.json`, `run_as`); `model_stage_missing` (any run model's, before any summary is parsed); `population_changed` (bindings, scored files) or `tuning_receipt_{missing,unreadable,changed}` (except `windows_invalid`: `EXPERIMENT_IDENTITY_CONFLICT`). Refusals write nothing; no input repair. Reads only bound receipts, M0's inner and any P/A/B/D recommendation's outer `scored/` files. Publish: fsynced temporaries; replace `proposed_rule.json`, then `REPORT.md`; latter failure removes new rule (earlier unrestored; earlier report stays). `OSError` propagates (post-replace files stay). Non-atomic: mid-replace kill mixes generations; `REPORT.md` records rule sha256. Same-input reruns byte-identical. `size_mw_tuning.frozen(bodies=)`: None or empty dict, else `ValueError` before loads; filled `{model: {arm: body}}` from hash-verified receipts (partial on refusal).

## EXP-191 `BC` arm

`size_mw_bias`: `f_BC` is M0's forecast times its month's trailing-12-month `sum(abs_move)/sum(f_M0)` (readers' coverage from 2022, labels before cutoff; under 500 rows, 1.0). `prepare` writes `receipts/bias_ratio.json` (months from `data_start`), hash-bound by `population.json`, and `f_BC` through outer-year January; BC's `outer_summary.json` holds later ratios. Ratio-reader refusals precede prepare's `empty_population`. Before writing, stages refuse `population_missing`, `population_changed` (receipt or BC's recomputed ratios), `reference_missing`, outer `inner_incomplete`. [Full contract](README.md).

`--model all` (`size_mw_workers`): bad pairing `workers_need_all`; admission `INVALID_EXPERIMENT_SPEC`; dead worker `RESOURCE_UNAVAILABLE`; first arm-order refusal stops; `workers>1` may commit later arms.

## Fill model F

EXP-189 ([design](../guides/fair_value_fill_design.md)). `fair_value_carry` prices; `fair_value_legs` clamps; `fair_value_fills` fills (`engine.fills.MIN_MEANINGFUL_COST`; [README](README.md)). `size_width_a_fills` wires `fair_value_apply`.

|Condition|Outcome|
|-|-|
|Null liquidity|thin=0.5|
|Borrow/dividend fallback|`b=r`/none; flagged|
|`leg_invalid`|`FairValueRefusal` (`EXPERIMENT_IDENTITY_CONFLICT`)|
|Entry leg not `ok`|`undetermined`|
|Guard `not_a_debit`/`fill_over_fair`/`spread_over_debit`|`skip`|
|`fair_value_apply`: `fill_over_mid` replaces `fill_over_fair`|`skip`|
|`size_width_a_fills`(`constants_unreadable`)/`fair_value_apply`: `constants_invalid`/`constants_id_mismatch`/`variant_unknown`/`legs_unbound`/`legs_constants_mismatch`|`FairValueRefusal`, no output|
|Exit leg `unpriceable`|`unpriceable`|
|Exit fair value unavailable|mid, `exit_fair_mid`|
|`exit_negative`|kept|
|Invalid pricer input|NaN|
|Missing column, duplicate quote/vol key, invalid `right`/`quote_repaired`|`FairValueRefusal` (`EXPERIMENT_IDENTITY_CONFLICT`), no partial output|
|`fair_value_inputs`/`fair_value_run`/`fair_value_fit`/`size_width_f_quotes`/`size_width_f_select`(`fill_variant_unexpected`) check fails|`EXPERIMENT_IDENTITY_CONFLICT`|
|`fair_value_inputs`/`fair_value_run`/`fair_value_fit`/`size_width_f_quotes`/`size_width_f_select`/`size_width_a_fills`(`input_too_large`)/`size_width_f_chains`(`decode_cap_exceeded`) cap exceeded|`RESOURCE_LIMIT_EXCEEDED`|
