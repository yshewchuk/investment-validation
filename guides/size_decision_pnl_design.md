# SIZE decision-level P&L re-score (design)

**Amendment 6 (section 18, 2026-11-24, post-hoc user revision) makes this experiment production-exact: the re-tuned arm, R_L and R_L2 are removed; the original text below is kept unedited for the record.**

Design; S1 (PR #2570) adds the scaffold and guard, later slices add the rest. Contract text lands in the ARCHITECTURE files with the slice that changes a contract (net-zero: both docs are at their word ceiling). Experiment id **EXP-188** (next free: the local ledger ends at EXP-187, no open PR claims it; S1 re-checks).

**Question (user, 2026-11-17).** Short-vol structures have capped loss and set strike width from the forecast, so they may prefer a *median* forecast (MAE-like). Long straddles pay for the tail, so they may prefer a *mean* forecast (RMSE-like). Does decision P&L agree? A SEPARATE experiment: it reads stored SIZE predictions and scores the trading decisions they produce, selects nothing for SIZE and feeds no P&L back into it.

**Constraints, all binding.**
- No edit to any SIZE search module or any file in `source_closure(root, ["experiments/size_panel.py"])`, and no new module imported by that closure. Only new `size_pnl_*` modules and one `EXP-188_*` directory. S1 recomputes the closure hash before and after and requires equality.
- Nothing enters `STRUCTURES` (`engine/structures.py:1414`), the registry or the board; the straddle rule lives in an experiment module and existing factories are only called.
- The account cannot sell calls: short-vol books are the seven put-side structures; the straddle is long call + long put. No call-side short leg anywhere, baselines included.
- Holdouts are never read: `ExperimentHoldouts.classify` (`engine/v2/foundation/experiment_holdouts.py:31`) only labels events. Admission therefore uses the shared population admission and outcome-isolation checks (the research boundary in `engine/v2/research/ARCHITECTURE.md`) first; member and conflicting-sibling events are dropped before any quote or label read, counted by reason. Neither the chain loader nor any raw reader substitutes for it.
- Marks come only from `engine/fills.py`'s alpha ladder (`FillModel.buy/sell`); ambiguous exits are conservative and labelled (section 6).
- Every non-recorded run uses `--no-ledger` (a required CLI flag, as on the distribution and IV CLIs); the recorded run needs a PLANNED ledger row (section 7).

**Standard-tool check.** numpy is the only resampling code. Reused unchanged: `engine.pnl_sim` (`ResidualPool`, `expected_pnl`, `trailing_cutoff`), `engine.forecast_sizing`, `engine.fills`, `engine.structures` and `price_structure`, `experiments.common_v2.load_v2_chain_quotes`, and the cluster bootstrap in `experiments/size_paired_report.py` if its API fits (S8a checks; else a local numpy resampler, justified in that Spec). No standard format is hand-rolled.

## 1. How the forecast is used today (verified at f9db9dab3)

| Use | Where | Mechanism |
| --- | --- | --- |
| Strike geometry of 7 put-side short-vol structures | `engine/forecast_sizing.py` | `width_moneyness = (forecast/100)/k`; `k` is `PLATEAU_CENTRE` (TWIN-P), `FIVE_STRIKE_PEAK` (TWIN-P5) or `SHORT_VOL_OUTER[strategy]` (CND-PS, BFLY-P, BFLY-P5, RAMP7, CTR5). A width outside `[WIDTH_MIN, WIDTH_MAX]` or a non-positive/NaN forecast returns `None`: the candidate is declined (a non-trade, P&L 0, the event stays in E), never clipped. |
| Entry gate of the same 7 | `engine/entry_rules.py` (`_short_vol_rule`), `engine/pnl_sim.py`, `engine/v2/scoring/native_entry_rule.py` | Terms: `exp_pnl_sim >= trailing cutoff`, `rel_spread <= MAX_REL_SPREAD`, `mcap_usd >= MCAP_FLOOR`. `exp_pnl_sim` is the mean simulated return over 4,000 draws: `move = max(forecast + err_move, 0)`, `crush = pred_crush + err_crush`, paired residuals from `ResidualPool` (strictly earlier events, deciles of the forecast at that cutoff, whole-pool fallback below `MIN_POOL`), exit legs repriced by Black-Scholes. The cutoff is the top 20% of the prior six months of stored `exp_pnl_sim` (`trailing_cutoff`, at least 100 scores). A missing fact is undetermined, not "no". |
| DYN-SV chooser | `engine/score.py` (`width_over_forecast`, forecast features) | A trained chooser reads forecast-derived features. **Out of scope**: scoring it means retraining it per forecast model (Decision 3). |
| Size | `engine/portfolio.py` (`CAPITAL_PER_TRADE`, whole lots) | Flat dollars per trade; the forecast does not size the position. |
| Long straddle | `engine/structures.py` `straddle_through` (STR-THRU, in `STRUCTURES`, not on the board) | Long ATM call + same-strike put, first post-event expiry; entry last pre-print close, exit first post-print close. EXP-105/-184 gate it with a trained 41-feature GBM plus forecast features (incl. `forecast_edge = pred_abs_move - implied move`, `engine/v2/scoring/native_gate_features.py`), top-20% selection; EXP-185 (T-14 STR-RUNUP) uses a trailing 80th-percentile score cutoff. |

Two facts shape the design: the forecast changes only the **geometry** and the **entry simulation**; and the gate is a *trailing rank* rule, so a pure level shift between a median and a mean forecast is absorbed by the cutoff. What survives is the level's effect on strike width and the cross-sectional ranking.

## 2. Inputs, bound by identity (R1-R6)

Consumes the sealed **SIZE v14** run (`guides/size_search_v14_design.md`, PR #2550) and production `size_v1_4`. Nothing is read until every binding holds.

| Input | Source | Binding |
| --- | --- | --- |
| Inner predictions (2023, 2024) per candidate | stored trial arrays `(pred, y, event_ids)`, lead 1 (the board's horizon; S2a verifies, else refuses). The SIZE panel already admitted these events, so no protected event is in them. This experiment reads only `pred` and `event_ids`; it never uses the stored `y` (labels come from the label tables below) | plan id, registration id, driver seal, candidate id; content hash of the whole stored array object (hashing bytes is not a read of label values); event ids equal the sealed inner population |
| Outer (2025) predictions | v14 refit units only: overall, RMSE and MAE winners, blend components, averaged blend forecasts | slot `[plan_id, 2025, candidate_id]`, `status: completed` |
| Production | `size_v1_4` walk-forward tier-4 `pred_abs_move` | content hash of the stored table; no refit |
| Labels | `abs_move`, `crush_pct_iv30` | read from the label tables by admitted event keys only (a protected event's label is never opened, so physical isolation is by key at the table reader, not by masking a decoded array); a month's labels are read only after that month's decisions are written |
| Crush forecast | production tier-4 `pred_iv_crush_30`, **held fixed for every model** | only the move forecast varies; stated in every table header |
| Chains, exit quotes | the SIZE panel's pinned v2 snapshot | snapshot id; changed bytes refuse `INPUT_CHANGED` |

- **R1.** A model with missing, partial or `failed` stored predictions is excluded with its reason; contrasts needing it are `not_testable`. Nothing is imputed, retried or substituted. Whole-run refusals: unbound or mismatched plan/seal/panel (`EXPERIMENT_IDENTITY_CONFLICT`) and a failed production series.
- **R2.** One process, one heavy job at a time (never beside the v14 run), under `bounded_run`. Work is chunked by quarter; tables are compact numpy arrays. Over-limit refuses `RESOURCE_LIMIT_EXCEEDED`; no partial report.
- **R3.** `pnl_sim.expected_pnl` seeds from `sha256(key|event_date)`; the experiment passes `key = event_id`, **identical for every model and every structure** (the draw depends on the key, date, pool and forecast, never on the structure, so one per-event simulation table reproduces `expected_pnl` for each structure exactly and the cost is not multiplied by seven). Every model draws the same random stream. The residuals drawn still differ because each model's pool differs; the shared stream reduces, not removes, simulation noise between models. Roster order and the bootstrap seed are fixed in the spec.
- **R4.** Stage receipts (`inputs`, `inner`, `tuning`, `outer`) carry content hashes, are atomic and immutable; exact replay is read-only. A changed input under an existing receipt refuses `EXPERIMENT_IDENTITY_CONFLICT`; no repair. Intermediate arrays are disposable scratch under `/tmp`.
- **R5.** `model_id = content_hash({source, candidate_id|blend_id|"size_v1_4", target_transform})`. The roster is sealed in the spec before any read; the spec hash is in the PLANNED row.
- **R6.** Causality by **data dates**, never `computed_at`. Pool rows for an event dated D are events strictly before D whose labels had printed; the cutoff window is `[month_start - 6 months, month_start)`; tuning reads 2023/2024 only; the 2025 stage refuses to start without the immutable `tuning` receipt and freezes decisions **per month**: a month's decisions are written before that month's labels are read, and a decision may use only labels of events that had printed before the month began (the rolling pool and cutoff).

## 3. Pre-registered roster (no P&L-based search)

Fixed before any run; none is chosen from P&L. Winner identities come from the v14 selection record (inner RMSE/MAE/blend). Duplicates collapse to one model listing every role.

| Id | Model | Type |
| --- | --- | --- |
| M0 | production `size_v1_4` | reference |
| M1 | v14 overall winner (blend score) | reference |
| M2 | v14 RMSE winner | mean-type |
| M3 | v14 MAE winner | median-type |
| M4, M5 | blends `size_b1_v1`, `size_b2_v1` | mixed |
| Pair H | HGB, HMOSXLP, lr 0.03, l2 10, max_iter 3000, leaves 15, min_samples_leaf 300: `squared_error` (H-sq, mean) vs `absolute_error` (H-abs, median) | only the loss changes |
| Pair E | spline ElasticNet, HMOSXLP, alpha 0.03, l1_ratio 0.75, knots 6: raw (E-raw, mean) vs `log1p` twin (E-log, median if log residuals are symmetric) | only the target changes |
| Pair N | MLP `chrono15_relu64x32_l2_1`, HMOSXLP: raw (N-raw) vs `log1p` twin (N-log) | only the target changes |

At most 12 distinct models. Pair cells are fixed grid cells in the v14 design (B1's EN, an HGB loss, B1's MLP profile), not score-chosen. **Gap, closed (Decision 1 = a)**: v14 refits only winners and blend components for 2025; the six pair members come from v14's pre-registered `selection.extra_refits` (v14 S2b, PR #2565), not from a refit here. The primary H1/H2 test is the three matched pairs; M2-vs-M3 (differs in more than loss) and the M0/M1/M4/M5 rows are secondary, unadjusted for multiplicity, and never re-select anything.

The v14 log1p caveat applies: a log-target forecast is the median only if log residuals are symmetric. Every table reports `actual_above_forecast_share` per model (about 0.5 supports the median reading) and the mean forecast ratio median-type/mean-type, since geometry reacts to level.

## 4. Per-model residual pool

Reusing production's pool would bias the test: its residuals pair with production's forecast, so another forecast lands in the wrong decile and draws the wrong error. For each model m the experiment builds its own `ResidualPool` (unmodified) from rows `(event_date, pred_m, err_move_m = abs_move - pred_m, err_crush = crush_pct_iv30 - pred_iv_crush_30)`, `dropna` as in `Scorer._residual_pool` (`engine/score.py:3739`), strictly earlier events, the same decile rule and `MIN_POOL`.

- **Common support.** Candidates have stored predictions only from 2023; production has 2018 onward. Primary arm: **every model, production included, uses only events dated 2023-01-01 or later**, so pool size and burn-in are equal. Sensitivity arm (labelled): production with its native full-history pool; the gap shows how much of production's edge is pool length.
- **Burn-in.** An event is undetermined until its pool has `MIN_POOL` rows and its cutoff has 100 prior-window scores, so scoring starts in 2023H2 for all models alike. Events undetermined by burn-in or missing data (thin pool or cutoff history, no simulation, missing spread or mcap) under any roster model leave the **paired population E** for all models (counts per quarter). A per-(model, structure, c) non-trade (width declined, ladder too coarse, negative floor, entry not a debit) is not a burn-in event: it scores P&L 0, is counted by reason (the inner receipt's `non_trades`, at c=1.0 only), and the event stays in E and in every other model's, structure's and c's items. This covers the short-vol book only: a missing fact (no usable entry quote, or a listed strike absent) stays undetermined on either book and drops the event from E (a missing fact is undetermined, not no); the inner receipt counts these separately as `missing_facts`. Inner tuning still keeps such events in its items (they add no trade and no history); only the reported E drops them. A model with fewer than 300 selected inner trades pooled over the seven structures skips tuning (`c` = 1), labelled (section 5).
- **Fast path.** As in EXP-133 (`build.py`), expected P&L is linear in the legs: simulate once per (model, event) the mean exit value of a single put at each listed ladder strike (about 45); every (structure, width) is then a dot product. The runner first checks equivalence against `pnl_sim.expected_pnl` and `price_structure` on a fixed sample and aborts above 1e-9.

## 5. Short-vol scoring and geometry divisors

Per (model, event, structure): forecast, width by `forecast_sizing` (declined if out of range), strikes snapped to the listed ladder in dollars, zero floor re-checked on listed strikes (EXP-133 rule; a negative-floor candidate is dropped, meaning not traded: a non-trade at P&L 0 that keeps its event in E), entry cost at the alpha mark, `exp_pnl_sim` through the model's pool, trailing cutoff on that (model, structure)'s own prior scores, spread and mcap terms exactly as `_short_vol_rule`, then realized exit value at marks. Entry/exit conventions are the board's for each structure; S5 pins them from the factories and refuses if a factory default disagrees.

Two geometry arms, both pre-registered:
- **As-is.** Registered divisors and bounds: what the board does.
- **Re-tuned.** A multiplier `c` on every structure's divisor, grid `{0.5, 0.6, 0.67, 0.75, 0.9, 1.0}` (widened by Amendment 4, section 15), chosen **once per model, pooled over the seven structures** (Decision 5, settled) on 2023/2024 by the primary metric (summed flat-dollar P&L over the seven books) through the full entry rule with the cutoff recomputed per `c`, ties to `c` nearest 1, frozen in the `tuning` receipt and applied unchanged to 2025. A median forecast is lower, hence narrower wings, so as-is partly tests the forecast's *scale*; re-tuning removes scale and asks about *shape*. Why one `c`: live DYN-SV uses one fixed width per structure (forecast divided by a divisor, `engine/forecast_sizing.py`); EXP-133's per-event width search was falsified (it overfit, widened the universe about 2.6x and did worse); EXP-137's chosen widths clustered at 1.3-1.7x forecast and the live divisors are the conservative end. So the re-tune originally asked where in that band each model's forecast should sit; Amendment 4 (section 15) widens the grid to c = 0.5 (width 2x the forecast) through 1.0 (1x), beyond that band; per (model, structure) `c` would add 7x the freedom for no live counterpart.

Primary metric: **flat-dollar P&L per candidate event** in E (non-trades count 0), lots by `CAPITAL_PER_TRADE` whole lots as in `portfolio.py`, alpha 0.5; the alpha grid {0, 0.25, 0.5, 0.75, 1} is reported. Secondary: return per taken trade, trade count, hit rate, share declined by width.

## 6. Long-straddle buy rule (proposed) and marks

STR-THRU's registered gate is a trained GBM (EXP-105, -184), STR-RUNUP's a trailing percentile of a trained score (EXP-185); neither is a bare function of the forecast, and trained gates would need refitting per forecast model. The proposal is the **forecast part of those gates as a bare rule**:

- **R_L (primary).** Buy `straddle_through` when `edge = pred_abs_move_m - implied_move` is at or above the top-20% cutoff of the model's own `edge` over the prior six months (`trailing_cutoff` called on a frame whose `exp_pnl_sim` column holds the `edge` series; at least 100 scores, strictly before the month), within the short-vol universe filters (mcap floor, spread over the two entry legs). `edge` is the existing `forecast_edge`. Flat dollars, same lots rule. Missing implied move or legs, or an entry quote that is crossed, locked or zero-bid: undetermined, not "no".
- **R_L2 (secondary).** Fixed `edge >= 0`, no cutoff. A mean forecast sits above a median one, so this changes *how many* trades it takes, which R_L cannot see. Trade counts are reported beside P&L.

Neither rule fits anything or looks at a P&L.

**Marks and ambiguous exits.** Every leg is priced with `FillModel(alpha).buy/sell`. Per-leg fallback, each step labelled in the row: (1) valid, non-wide, non-zero-bid quote: alpha mark; (2) zero-bid or wide (`FillModel.is_wide`): alpha 0 (worst) for that leg; (3) no usable exit quote, including crossed (`bid > ask`, which `FillModel` refuses; a locked quote, bid equal to ask, is valid and priced normally): the **structure** is marked at its worst-case payoff (zero for the straddle; the defined-risk floor for put structures), labelled `exit_unquoted_worst_case`. Tables report each model's share per rung, so geometry landing on thinly quoted strikes cannot hide; a sensitivity row drops rung 3.

## 7. Hypotheses, pre-registration and judgement

**Stated in `spec.yaml` before any 2025 look:**
- **H1 (short vol):** matched-pair `d = P&L(median-type) - P&L(mean-type) > 0`.
- **H2 (long vol, R_L):** `d < 0`.
- **H3 (secondary, interaction):** `d_short - d_long > 0` in return per candidate event, so the books are comparable. This is the direct reading of the user's question.

**Pre-registration that binds.** S1 scaffolds with `experiments/new_experiment.py` (PLANNED row). `engine/evaluate.py` sets `spec_hash_checked = False` and does not fail when no planned row exists, so the guard would silently no-op. The runner therefore refuses `EXPERIMENT_IDENTITY_CONFLICT` (reason `planned_row_missing`) unless the PLANNED rows number one plus the spec's declared `amendments` and the last has a `spec_hash` equal to the spec's, and the spec's own `preregistered_at` is before the run log's first entry (the check `engine/evaluate.py` makes). The spec carries the roster, contrasts, arms, `c` grid, bootstrap settings and category rules. v14's 2025 forecasts and SIZE's own 2025 RMSE/MAE exist before this runs; the claim is only that **no 2025 P&L** is seen before the spec is fixed, and this PR merges before the v14 run completes.

**Stages.** `inner` (2023/2024: pools, cutoffs, tuning) writes the immutable `tuning` receipt; `outer` (2025) refuses without it. Reports print inner and outer separately; the headline is outer. The inner stage publishes its decisions (`decisions_inner.parquet`, receipt `inner_decisions`; rows from 2023H2 after six months of burn-in through 2024, same schema and population rule E as the outer file, plus `in_sample`, True for the retuned arm whose `c` was chosen on these years). T10 pools the inner and outer decisions by the rule below, and the retuned arm's 2024 sign is marked in-sample. The decisions pass is a second simulation of the inner window; `inner.json` and the tuning receipts keep their content.

**Judgement is by consistency, not a magnitude cutoff.** Units are calendar quarters (2023Q3 to 2025Q4) and years. For each contrast (a pair, per arm and book): sign by quarter (count and share), sign by year, mean `d` with a **paired bootstrap by quarter** (resample quarters) and a **paired bootstrap by ticker** (resample tickers, events kept together), 10,000 resamples, 90% intervals, fixed seed. Both are reported; neither alone decides. Categories, per hypothesis across the three pairs:
- **Clear:** predicted sign in at least 2 of 3 pairs, none clearly opposite; in each used pair, predicted sign in at least 75% of quarters and every full year (2024, 2025; 2023 partial); both intervals exclude 0; and the sign holds in **both** geometry arms (short vol) or both R_L and R_L2 (long vol).
- **Directional:** same pair and year signs, quarter share at least 60%, but an interval includes 0 or the sign fails in one arm.
- **No difference:** neither, and not reversed. **Reversed:** Clear in the opposite direction. **`not_testable`:** a pair with an excluded model.

The 75% and 60% shares are **my judgement calls**, not derived; the report shows raw counts so a reader can disagree. No category depends on a P&L magnitude. Results do not alter any SIZE winner.

## 8. Cost, memory, order, outputs

- **Order.** After the SIZE v14 run completes and its report is collected. Code PRs may land earlier and are smoke-tested on a 50-ticker `--event-ids` population with `--no-ledger`. One heavy job at a time, never beside the v14 run; container is 12 GiB.
- **Cost (estimates; the smoke measures, the report records RSS and wall time).** About 7,000 events, at most 12 models, 4,000 draws, about 45 strikes: roughly 1.5 x 10^10 Black-Scholes evaluations, tens of minutes single-core. Re-tuning adds dot products only. The model-independent ladder table is built once, tens of MB. Target RSS well under 4 GiB.
- **Progress logging (AGENTS.md).** Stage start/end with elapsed, quarter chunks done/total with rate and ETA, exclusions and skips with reasons, RSS at stage boundaries; stderr only.
- **Outputs** (`experiments/EXP-188_*/results/`): the four receipts; `decisions.parquet` (per model, structure, arm, event: forecast, width, `exp_pnl_sim`, cutoff, taken, marks with rung labels, P&L); `REPORT.md` with T1 roster and exclusions, T2 population E by quarter, T3 forecast level and `actual_above_forecast_share`, T4 short vol as-is, T5 short vol re-tuned with chosen `c`, T6 straddle R_L/R_L2 with trade counts, T7 pair contrasts (quarter and year signs, both bootstraps), T8 mark-rung shares, T9 pool-length sensitivity, T10 verdict per hypothesis. Scratch under `/tmp`, removed on success.

## 9. Split list (code PRs, about 150 non-test lines each)

| Slice | Scope | Code lines / test lines / doc words | After |
| --- | --- | --- | --- |
| S1 | Scaffold EXP-188 (`spec.yaml` from this design, PLANNED row), prereg guard that cannot no-op, closure-hash test | ~100 / ~120 / 60 | - |
| S2a | `size_pnl_inputs`: bind v14 plan/seal/panel, resolve roster, refusals; order: check event ids against the sealed population, apply admission, read `pred` and `event_ids` only (never stored `y`); the binding hash covers the array object and the admission result | ~160 / ~180 / 80 | S1, v14 S2c |
| S2b | Production and label readers, holdout drop, lead-1 check, per-model tables | ~140 / ~160 / 40 | S2a |
| S3 | Ladder-quote table over the pinned snapshot, quarter-chunked, progress | ~150 / ~150 / 40 | S1, S2b (admitted keys only) |
| S4 | Per-model pool, linear fast path, equivalence check | ~170 / ~180 / 40 | S2b, S3 |
| S5 | Short-vol scoring: geometry, entry rule, marks and rung labels | ~170 / ~200 / 60 | S4 |
| S6 | Divisor re-tune on inner, `tuning` receipt | ~110 / ~130 / 40 | S5 |
| S7 | Straddle rules R_L / R_L2 | ~110 / ~130 / 40 | S3, S2b |
| S8a | Contrast statistics: signs, two bootstraps, categories | ~140 / ~160 / 60 | - |
| S8b | Report tables T1-T10 | ~170 / ~150 / 40 | S6, S7, S8a |
| S9 | Driver (inner/outer), 50-ticker smoke, runbook, contract lines | ~120 / ~120 / 100 | S8b |

S1 and S8a can start in parallel (S3 waits for S2b's admitted keys); each slice changes behaviour only inside the new experiment.

## 10. Decisions (settled by the user, 2026-11-17)

1. **2025 forecasts for the matched pairs: (a).** The six pair members come from v14's pre-registered `selection.extra_refits` (v14 S2b, PR #2565). A pair member missing from the sealed v14 plan makes its pair `not_testable` (R1); this experiment never refits.
2. **Consistency thresholds: the design defaults.** 75% / 60% quarter shares, 90% intervals (section 7).
3. **Scope.** The DYN-SV chooser and the STR-THRU trained gate are OUT of EXP-188. Pre-registered **conditional follow-up**: if H1 or H2 is judged Clear or Directional, a per-model chooser retrain (and, for long vol, a STR-THRU gate refit) must run BEFORE any board change. No forecast swap reaches the board on per-structure evidence alone, because the chooser and gate were trained on the production forecast's features.
4. **Pool length: the design default.** Common 2023+ support is primary; production's native pool is the labelled sensitivity arm (section 4).
5. **Re-tune breadth: one `c` per model**, pooled over the seven structures (section 5 gives the rationale).

## 11. Addendum

A synthetic-predictor calibration arm (controls and power; never part of the roster or judgement) is designed in `guides/size_pnl_synthetic_calibration_design.md`.

## 12. Amendment: outer (2025) prediction binder (issue #2658)

**Problem.** `outer_predictions_unbound` refuses every non-production model because nothing binds v14's 2025 refit predictions. The `outer-terminal:<key>` record cannot be the source: `_result` writes the 2025 target (`absolute_move_pct`) into every prediction row, so reading it would open protected labels.

**Source (deviation from the issue's wording, safer).** v14 commits `outer-forecasts:<key>` (normalised forecasts, before any target opens: "all predictions and successful fit accounting are durable before any outer target opens") with `key = refit_key(plan, 2025, candidate_id)`. It holds only `event_id`, `horizon_sessions` and `predicted_absolute_move_pct` (plus fields the forecast normaliser already admits; none is a target). The binder reads that slot, never `outer-terminal`, `outer-validation` or `outer-inputs`. Labels keep coming from the S2b label reader with its holdout drop; no 2025 label reaches the binder.

**Module.** `experiments/size_pnl_outer_inputs.py`, one function `bind_outer(plan, read, bound, roster, admit, *, outer_year)`, called by `_prepare` for `--stage outer` only (the inner stage is unchanged). It adds `years[str(outer_year)]` to each `bound` candidate (and to each blend component) using the existing `bind_array` (lead-1 rows, duplicate ids, finiteness, admission check, array-object hash), so `_candidate_series` and `_blend_series` pick the year up unchanged. The model's `binding` hash is recomputed over all years, so the consumed-table hash and the receipts change with the outer binding.

**Identity checks per refit unit** (slots `outer-start`, `outer-execution`, `outer-forecasts`, all keyed by `refit_key(plan, 2025, candidate_id)`):

1. `outer-start.plan_id == plan_id`, `outer_year == 2025`, `candidate.candidate_id == candidate_id`.
2. `outer-execution.status == "succeeded"` (the worker event name; `failed` is a failed refit) and `forecasts_id == content_hash(forecasts)`: the forecasts are the ones the sealed run recorded.
3. Event ids equal the fold's sealed `evaluation_event_ids` (plan `folds[outer.year == 2025].outer`), through `bind_array`'s existing exact-set check. No label-omission logic is needed here: forecasts cover the whole sealed cohort, and the later labels join drops events without a printed label.

**Failure semantics (R1-R6 template).**

| Case | Result |
| --- | --- |
| R1 refit missing for a model (no `outer-forecasts` slot, or no `outer-execution`) | the model is excluded `outer_missing`; its contrasts are `not_testable`; nothing is imputed or retried |
| `outer-execution` is `failed` (a non-required refit) | excluded `outer_failed` |
| blend winner: any component missing or failed | the blend is excluded `component_outer_<reason>`; averaging is only over complete components (existing `_blend_series`) |
| pair member not in `extra_refits` | already `not_in_extra_refits` at the roster; the binder only sees roster models |
| R1 whole-run: `outer-start` identity mismatch, `forecasts_id` hash mismatch, duplicate or non-finite predictions, ids outside the population, a legacy (non per-candidate) plan | `EXPERIMENT_IDENTITY_CONFLICT` with `details.reason` in `outer_identity_mismatch`, `outer_forecasts_hash_mismatch`, `duplicate_event_id`, `nonfinite_prediction`, `event_ids_outside_population`, `outer_plan_unsupported`; no partial run |
| partial cohort (ids a strict subset of the sealed 2025 cohort) | excluded `partial` (same as inner) |
| R2 cost | reads one forecasts record per unit (at most 12 models, a few thousand rows each); no store scan, no chunking needed |
| R3 | no randomness |
| R4 | the outer receipts bind the per-model `binding`, so a changed forecasts record refuses at replay (`EXPERIMENT_IDENTITY_CONFLICT`) |
| R5 | `model_id` unchanged; the roster is already sealed |
| R6 | forecasts are labels-free; the 2025 decision month still precedes its label read in the driver |

**After the binder.** `_unbound_outer` stays as the safety net (a ready model with no 2025 rows still refuses); a model the binder excludes is simply not ready.

**Tests (synthetic records only).** Bound blend and candidate (the 2025 block present, ids/preds equal the record, no `absolute_move_pct` ever touched: the fake `read` raises for any `outer-terminal`/`outer-validation` slot); missing, failed, hash mismatch, wrong plan id, partial and duplicate cases; an outer-stage `_prepare` smoke with fake sources.

**Runbook step (supervisor, after v14 completes and is collected).** `guides/size_pnl_runbook.md` gains "Verify the outer binder": run the 50-ticker smoke `--stage outer --event-ids <ids.json> --no-ledger` against a fresh `/tmp` out-dir and read stderr `[pnl_outer]`: every roster model is `bound` or excluded with a reason, the production and v14 refit counts match `refit_units`, and no `outer_forecasts_hash_mismatch` appears. Only then the full outer run.

## 13. Amendment: real-store `--sources` adapter (issue #2659, first item)

**Problem.** Nothing builds `size_pnl_driver.Sources` for the real store, so EXP-188 cannot run, not even the smoke. `run.py` calls `--sources MODULE:FUNC` with only the parsed args.

**Interface.** `experiments/size_pnl_sources.py`, `build_sources(args) -> Sources`. `run.py` gains one optional argument, `--sources-config <json>` (a regular file of at most 1 MiB, read like `--expected`); the factory refuses `sources_config_invalid` without it. Config keys: `catalog`, `store_root`, `spec`, `plan_ref` (the v14 rerun's spec and sealed plan reference), `snapshot_id` (the pinned v2 snapshot), `crush_snapshot_id` (the second pinned snapshot that holds `iv_crush_targets`) and `production_hash`. Amendment 3 adds two optional entries, `gate_fold` and `gate_inputs` (each `{path, sha256}`, given together). Identities come from `args.expected_identities`; nothing else is configured. The catalog opens read-only (`file:...?mode=ro`), the store through `ArtifactStore`, records through `read_record`, the plan by loading the stored object, admission through `population_admit` and `admit_events`, chains through `default_load_index`. No record parsing is re-implemented.

**Sealed v14 records are consumed, not re-derived.** EXP-188 never calls `read_search_plan`, `prepare_plan` or `verify_installation`: they re-derive the plan with the installed code and require the installed source closure to equal v14's, which no later checkout can satisfy. The adapter reads the plan object named by `plan_ref` with `ArtifactStore.read_verified` (bounded by the ref's byte size, at most 64 MiB: `plan_too_large`; hashed against its content hash, a mismatch refuses `plan_hash_mismatch`; unparsable or schema-inconsistent bytes refuse `plan_malformed`), requires a known plan `schema_ref` (`plan_schema_unknown`), `plan["anchor"]["run_id"]` equal to the registration's run id (`plan_anchor_mismatch`), `variant_id` likewise, `plan["implementation"]` (source closure and environment) equal to the registration binding's own (`plan_registration_mismatch`) and `plan_id` equal to the content hash of the rest of the body (`plan_id_mismatch`; both are checks of stored bytes, not re-derivation), and leaves plan, seal and panel identities to `bind_run` against `--expected`. A read failure other than an integrity failure refuses `RESOURCE_UNAVAILABLE` (`plan_unreadable`). Integrity is tamper-evident through content hashes and the operator's expected ids; code identity is deliberately not required. The selection record is read from the store, never recomputed.

**Roster inputs from the sealed plan (no config).** `blend_ids = {M4: the plan blend named size_b1_v1, M5: named size_b2_v1}`. `pair_candidates[role]` is the unique `plan.selection.extra_refits` candidate matching `PAIR_RECIPES[role]` and `PAIR_TRANSFORM[role]` (`_recipe_matches`, `_transform`). Zero or several matches omit the role, and `resolve_roster` marks it `not_testable`.

**Table sources (read at the pinned snapshot; slice 2).**

| Input | Source |
| --- | --- |
| Production `pred_abs_move`, `pred_iv_crush_30` | `tier4_forecasts`, keyed (ticker, event_date), joined to `earnings_events` for `event_id`. `horizon_sessions` is not stored there; the adapter sets it to `LEAD` (1), the lead-horizon forecast. **Supervisor decision (real-store smoke 3):** an admitted event with no forecast row, or a NaN forecast, is not a whole-run refusal: it is left out of the fetch, excluded from the paired population E for every model (the existing common-support rule; `read_production` counts `production_missing` and each model table `no_crush_forecast`) and counted `production_forecast_missing` on stderr. `inf` or an FLT_MAX value in a present forecast still refuses `source_value_invalid`. Join key: (ticker, `event_date`) from `earnings_events`, exact (no session or horizon filter; `tier4_forecasts` has neither). |
| `production_hash`, `production_table_hash` | the `tier4_forecasts` dataset-version `manifest_hash` in the snapshot (`data_snapshot_tables` to `data_dataset_versions`). The expected value is run config. |
| Label `crush_pct_iv30` | `iv_crush_targets` **from the crush snapshot only** (config `crush_snapshot_id`), joined to the main snapshot's events on `event_id`; skipped or NaN rows drop in `read_labels`. The main snapshot has no `iv_crush_targets`, and there is no fallback to it. |
| Crush snapshot | a second pinned snapshot, admitted and bounded exactly like the main one (same caps, resolved read-only, no registration pin) and required to hold `iv_crush_targets`, else `crush_snapshot_invalid`. Measured on the real store: the IV-crush program's snapshots hold `earnings_events` and `iv_crush_targets` only and none shares v14's `earnings_events` version, so an event counts only when its `event_id` has the same ticker, event_date and session in the crush snapshot's `earnings_events`, that row is not a date conflict (flagged, or a repeated ticker and date, as in `experiment_population._canonical_events`), and an `iv_crush_targets` fragment exists for it. Any other event is excluded and counted as `crush_label_missing` (R1); nothing is imputed. The crush table's `manifest_hash` is receipted next to `production_hash` (`crush_table_hash`, bound between inner and outer). |
| Snapshot admission caps | the catalog evidence scans stop at cap+1 (`snapshot_metadata_too_large`): at most 1,048,576 fragments and 512 MiB of evidence rows. Measured on the v14 snapshot (11 tables): 256,680 fragments (`computed_moves` alone 249,177), about 120 MB of `data_fragments` rows and 59 MB of `data_objects` rows, so the first caps (65,536 and 64 MiB, copied from the label-bounds admission) refused the real input; the new caps leave about 4x headroom. |
| Label `abs_move` | **Supervisor default, the user may override:** absolute `computed_moves.realized_move_pct`, the labels v14 was selected on (price_source `computed_moves`). |
| Label availability | `available_as_of_date` of the same `computed_moves` and `iv_crush_targets` rows (a native data date). `read_labels` returns it per label and the driver admits a label to a month's pool only when it is strictly before the month start; this replaces `plan_frame.exit_date + 1`, which can precede it. A label with values but no valid `available_as_of_date` refuses `label_availability_missing`; there is no fallback to `exit_date`. The labels receipt hashes the availability date with each label, so a changed date is detected at replay. |
| Label reads | both label tables are read event-isolated (`event_history.plan_event_targets` plus one scan per event); only events with a single-day fragment (listed from fragment metadata) are planned; an event with no fragment, or a fragment with no row or a NaN value, is excluded from E and counted `move_label_missing` (R1, supervisor decision; nothing is imputed), while a fragment that is not event-isolated still refuses `HOLDOUT_ACCESS_DENIED` from the planner. The same per-event rule holds for `crush_label_missing` and `production_forecast_missing`; a missing table or column still refuses `source_table_missing`, and a run with no event left refuses `empty_population`. Excluded counts by reason are printed to stderr. |
| Facts `pre_iv30`, `mcap_usd` | `feature_panel` event row. Non-finite values refuse, and so does the FLT_MAX sentinel (`abs >= 3e38`); `mcap_usd` must be at least 1e6 (USD, not thousands or millions): a whole-run refusal, because it detects a unit error across the panel, not a bad row (each checked where present). **Supervisor decision (outer-stage refusal on 113 rows):** a non-positive `pre_iv30` or `implied_move` on a row is a missing-value sentinel (ORATS writes exactly 0.0 for micro-caps), not a refusal: `facts` returns NaN for that value and the event is excluded under `facts_missing` exactly like a NaN fact (no separate reason, so the driver, funnel, REPORT and receipts are unchanged; the count is not split out). Never imputed. **Supervisor decision (real-store smoke 4):** an event with no `feature_panel` row, or a NaN fact, is not a refusal: `facts` returns NaN for it and the driver drops it from the paired population E for every model, counted `facts_missing`; only a missing table or column refuses. The driver requests facts only for events still in E after the forecast exclusions. Nothing is imputed. |
| Fact `implied_move` | `feature_panel.or_implied`, the panel's own `implied_move` column (`engine/data/features/panel.py:77`), a pre-print quote; no outcome table is read for facts. |
| `plan_frame` | `event_id`, `ticker`, `event_date`, `session` from `earnings_events`. Entry is the last pre-print close, exit the first post-print close, on the snapshot calendar: AMC entry = event-day close, exit = next session close; BMO entry = prior session close, exit = event-day close. An existing calendar helper is reused. An event whose session is not AMC/BMO or that has no calendar window is dropped and counted on stderr; no surviving event refuses `plan_frame_empty`. `exit_date` dates the model rows only, never label availability. Dropped events are counted by reason on stderr: `session_missing` (null or empty), `session_unknown` (any other value, with the top values listed), `date_missing`, `no_entry_close` and `no_exit_close` (the calendar has no such session); any reason that is not a real calendar gap is a bug to fix. |

**Holdouts.** `admit_events` (`load_population`, `_exclude_holdouts`) drops holdout and conflicting-sibling events before any fetch; `fetch` does not filter. 2025 targets are reachable only through the label reader; from 2025 records the adapter reads predictions and ids only.

**Failure semantics (R1-R6).** Refusals use `EXPERIMENT_IDENTITY_CONFLICT` or `INVALID_EXPERIMENT_SPEC` with `details.reason`.

| Case | Result |
| --- | --- |
| R1 config missing, oversized, unknown key | `sources_config_invalid` |
| R1 snapshot missing or not committed | `snapshot_missing` |
| R1 registration, plan, driver seal or `--expected` mismatch | existing `bind_run` reasons; no receipt |
| R1 a record the roster needs is absent | existing per-model exclusions; a missing seal is `seal_unavailable` |
| hash mismatch (`tier4_forecasts` manifest hash vs `production_hash`) | `production_hash_mismatch` before any row is read |
| a table or column missing from the snapshot, or an admitted event absent from `earnings_events` | `source_table_missing`; no imputation |
| a `computed_moves` label fragment not event-isolated | `HOLDOUT_ACCESS_DENIED` from the planner, unchanged |
| an event with no forecast, no move label, no usable crush label or no facts | excluded from E, counted under exactly one reason: `production_forecast_missing`, `move_label_missing`, `crush_context_conflict` (the crush snapshot's `earnings_events` row is absent, differs in ticker, date or session, or is a date conflict), `crush_label_missing` (context fine, but no fragment, skipped or NaN target) or `facts_missing`; the per-reason counts sum to the dropped total and the inner stage prints the funnel (admitted, per-reason exclusions, final paired population); `empty_population` if none remains |
| the crush snapshot lacks `iv_crush_targets` | `crush_snapshot_invalid` |
| an event with no usable crush label | excluded, counted as `crush_label_missing` |
| R2 cost | each fetch is by sorted event ids, once per window or month; progress to stderr |
| R3, R5 | no randomness; model ids unchanged |
| R4 | receipts already bind the production rows, so a changed snapshot refuses at replay |
| R6 | labels are read per month through `read_labels`; the adapter adds no earlier read |

**Split list (estimates).** Slice 1: config, catalog and store open, `read`, `plan`, `selection`, `admit`, `load_index`, roster inputs, refusals (slice 2 replaced the `source_table_missing` stubs of `fetch`, `facts` and `plan_frame`): about 150 code lines (`size_pnl_sources.py` plus the one-line `run.py` argument), about 200 test lines, about 100 doc words (runbook). Slice 2: `fetch`, `facts`, `plan_frame`, hashes, and the runbook smoke command: about 200 code lines, about 250 test lines, about 200 doc words. Tests use synthetic fixtures only.

**Notes.** `--sources-config` is optional for `run.py` (other `--sources` factories ignore it) but required by `build_sources`. The `tier4_forecasts` row is the only `production_hash` source; `LEAD` makes the reader's `lead_unavailable` guard vacuous for this table, which is accepted because the walk-forward forecast is lead-1 by construction. The config file is read with the hostile-input pattern of `run.py` `_read_input`. Every runbook invocation adds `--sources-config <config.json>`.

## 14. Amendment 1 (2026-11-22): labelled exit-marking sensitivity arm `marks_mid`

**Reason.** User decision 2026-11-22, taken after a diagnostic on inner data only. **What was seen, verbatim:** a 500-ticker 2023-24 inner diagnostic (no 2025 data read) showed that design section 6's per-leg fallback rung 2 (a zero-bid or wide exit leg marked at alpha 0) fires on about 62% of taken short-vol trades and produces negative structure exit values on about 20% of them. Taken-trade mean return on debit was about -7% to -29% per model under the pre-registered marks vs about -14% to +27% with every leg at the alpha mark; EXP-133 marked every leg at the alpha mark.

**Unchanged.** No 2025 data was read for this amendment. The primary marks (section 6), primary metrics, hypotheses H1-H3, the verdict rules and the judgement thresholds, the roster, the tuning (the grid, as later widened by Amendment 4 in section 15, and `c` per model, frozen in the primary tuning receipts) and the T10 verdict are exactly as pre-registered. T10 is computed from the primary marks only.

**The arm.** `marks_mid` changes only the exit valuation of taken trades. Decisions are identical to the primary: same taken set, same `c` from the primary tuning receipt (no re-tuning), no change to entry, selection, cutoff or sizing. Rung-2 legs are marked at the run's alpha, like rung-1 legs; rung 3 (no usable exit quote: structure at its worst-case payoff) is unchanged. It applies to all seven short-vol structures and to the straddle (both rules), wherever the rung-2 rule applies.

**Storage.** Each taken row of `decisions.parquet` carries `exit_value` and `pnl_dollars` (primary) and `exit_value_mid` and `pnl_dollars_mid` (`marks_mid`); non-taken rows hold NaN in both mid columns. The rung label is the primary's.

**Report.** `REPORT.md` repeats the short-vol P&L tables (T4/T5, both arms), the straddle table (T6), the T7 contrasts and the T10 verdict computation on `pnl_dollars_mid`, each titled "Sensitivity (Amendment 1), not the pre-registered verdict". A `decisions.parquet` without the mid columns omits these sections with a not_testable note.

**Receipts.** Inner receipts keep their content apart from the spec hash binding: the spec change necessarily changes `spec_hash`, which the inputs receipts bind, so the amended spec needs a new PLANNED row and a new run. The outer receipt's `decisions_sha256` covers the added columns.

**Registration.** The spec declares the amendment in a top-level `amendments` list. The prereg guard then expects exactly one more PLANNED row than there are amendments, and the last must equal the spec hash (`--check` otherwise refuses `planned_row_ambiguous` or `spec_hash_mismatch`). `--register` appends the amendment's PLANNED row after the original one; the original row is kept.

## Amendment 3 (2026-11-23): production-gate STR-THRU sensitivity arm `G_PROD`

**Reason (user decision 2026-11-23).** The registered bare-edge rule R_L uses only `forecast_edge`, and 2025 results were near zero for every model. The production STR-THRU gate (`gate_midfill_str_thru_forecast_analog`, EXP-145 arm 7 / EXP-147) is a GBM on 50 features with a registered threshold on the predicted `ret` (0.0508851760203979, `engine/models/registry.json`). The user wants the model comparison also run under production-like selection. **Disclosure, verbatim:** the supervisor inspected the 2025 outer month outputs of the pre-registered run before this amendment. G_PROD is therefore a labelled sensitivity arm, never a verdict.

**Unchanged.** Primary metrics, H1-H3, the T10 verdict, R_L/R_L2, the tuning and the inner receipts' content.

**Findings (investigation, step 0).**
- *(a) The 8 forecast-derived inputs* (5 model-dependent, 3 analog) (`engine/v2/scoring/native_gate_features.py`, a port of `Scorer._forecast_for_gate`): `pred_abs_move` is the Tier-4 forecast; `pred_abs_move_p10/_p90/_sd` come from `forecast_interval` (the quantile 0.10/0.90 and sd of the held-out residual pool, per prediction-decile bucket when the bucket holds at least 250 residuals, else the flat pool, floored at 0, NaN below 250 flat residuals); `forecast_edge = forecast - im`. `analog_mean/_win_rate/_n` come from `Scorer._score_analogs` (`engine/score.py:3279`), which matches on market cap, DTE, moneyness and `im / mean_prior_or_implied`. **The analog match does not use the forecast**, so every model keeps production's analog values. Of the 8, the 5 model-dependent inputs (`pred_abs_move`, `_p10`, `_p90`, `_sd`, `forecast_edge`) are replaced per model and the 3 `analog_*` stay production's. The gate's 50 inputs = 5 model-dependent + 45 production-identical (of which 3 are analog columns).
- *(b) No through-2024 fold was stored.* `gate.train` (`engine/models/training/gate.py:165`) runs `walk_forward`, which discards each fold model and keeps predictions. The registered artifact is `fit_final`, trained on every row of 2020-2026, so it includes 2025.

**One refit, approved by the user.** Because no through-2024 fold was stored and the stored artifact was trained on 2020-2026 (2025 included), the user approved ONE refit of production's gate through 2024: the exact recipe (`engine.replay` STR-THRU trades at alpha 0.5 over the unselected universe via `train_all._engine_trades`, the same 50 features built with production's size forecast by `gate_forecast_analog.build_dataset`, `gate.fit` hyperparameters, seed 20260829, target `ret`, threshold unchanged at the registered value). One fit, not per model. The refit drops every trade whose event date or exit date is after 2024-12-31 before any feature is built, and asserts that no event in the training dataset is dated after 2024 (`size_pnl_gate_fold.train_fold`). **Holdouts.** The refit is production's own recipe over its unselected universe, so it trains on the same rows production did, including any 2018-2024 events that EXP-188's holdout classifier would label; applying EXP-188's admission would change the approved recipe. No 2025 label, hence no 2025 random or rolling holdout label, enters the fit, and G_PROD scores only events admitted by the shared population admission, so no holdout outcome is reported or scored. It writes only the `--out` artifact and its receipt (creating their directories; unique temp files, never overwriting, the artifact re-hashed against its receipt; a crash between the two publishes can leave an artifact without a receipt, which counts as a failed run) and refuses `data/models/`, the registry file and any existing file. Its receipt carries the artifact sha256, training rows, date range, `recipe_hash` (features, hyperparameters, seed, target, threshold, cutoff) and the count of boundary trades dropped.

**G_PROD (the arm; wiring and the Amendment 2 accounts land in slice 2a, the REPORT tables and the agreement check in slice 2b).** Per model and 2025 straddle candidate in the R_L universe, the 50 gate inputs are production's own (the `inputs` CLI table below), with only the 5 model-dependent inputs replaced from that model's forecast (the 45 production-identical inputs, including the 3 `analog_*`, are unchanged): `pred_abs_move` = the forecast; `forecast_edge` = forecast minus implied move; p10/p90/sd from production's `tier4.interval_for` over the model's own per-model residual pool (section 4: strictly earlier events; the model's predictions and `err_move`), production's band rule and `MIN_RESIDUALS`; `analog_*` unchanged. Buy when the frozen fold's prediction is at least the registered threshold, with R_L's universe filters, sizing, marks and exit; undetermined (NaN input, thin pool) is not "no". No refit and no threshold change. The report labels it "sensitivity (Amendment 3), production gate not refit per model (favours M0's forecast scale), not the pre-registered verdict". The fold and the input table are bound in `--sources-config` as `gate_fold` and `gate_inputs`, each `{"path": ..., "sha256": ...}` (both or neither; neither leaves the run as pre-registered). Each file is opened without following links, size-capped and hashed before any parse, and the verified bytes are the ones parsed. A missing file, a hash mismatch, a threshold other than the registered one, a `train_through` after 2024, or an input table whose columns are not `event_id` plus the fold's features refuses (`INVALID_EXPERIMENT_SPEC`, reasons `gate_*`), with no fallback to R_L. The band pool is the model's own month pool (strictly earlier months, labels printed before the month starts, 2023-01-01 floor), fed to production's `interval_for`. G_PROD rows are stored in `decisions.parquet` (`book` straddle, `arm_or_rule` `G_PROD`) and the outer receipt gains a `gate` key (rule, both sha256, threshold). They never enter E, H1-H3, T1-T10 or the verdicts: the assembler strips them before the primary path and feeds them only to the Amendment 2 accounts and the labelled G_PROD report sections (slice 2b). The registered threshold was chosen on all-year walk-forward predictions, a look-ahead caveat shared with EXP-187 arm B.

**Agreement check.** For M0 the arm must reproduce production's gate decisions. Stored decisions: EXP-187 arm B (`experiments/EXP-187_str_thru_gate_feature_threshold_decomposition/champion/results/transactions_*.csv`), the served gate with its registered threshold refit per walk-forward fold; its 2025 event ids are the selected set. Amendment 6 (A6-3a) replaced the input: `run.py --stage report --stored-gate` now takes that transactions CSV directly (see "A6-3a as built" in section 18), the scored set is M0's covered events, and a missing file refuses the report when G_PROD rows exist and M0 is in the run. A low rate is a finding, never a reason to tune. Known differences to report: EXP-187 refits on the v2-snapshot trades, the fold CLI on the legacy store's `engine.replay` trades.

**Inputs CLI.** `inputs --year 2025` writes the 50-feature table (event id plus features, no labels) for 2025 events using the same builder; the 45 production-identical inputs are therefore identical across models. `inputs` reads the same bounded daily context as `fit` (both build through the same `_real_wiring`, so `FeatureContext` is loaded for the trades' tickers and years only). Admission comes first: `inputs` requires `--admitted-events <json list of event ids>` (EXP-188's admitted population for the year, from the supervisor's smoke/outer population), and trades of 2025 events outside it are dropped before any feature is built (counted `excluded_events` in the receipt). Their outcomes therefore also leave the analog pool for later 2025 events, a small deviation from production's matcher pool that the REPORT notes.

**Supervisor commands (heavy; run once, one at a time, under `bounded_run`; not run by CI or the owner).**

```
python3 -m experiments.size_pnl_gate_fold fit --train-through 2024 --out /tmp/gate_fold/gate_fold_2024.joblib
python3 -m experiments.size_pnl_gate_fold inputs --year 2025 --admitted-events /tmp/gate_fold/admitted_2025.json --out /tmp/gate_fold/gate_inputs_2025.parquet
```

`fit` writes the joblib artifact at `--out` and its receipt at `<out>.receipt.json` (or `--receipt`); `inputs` writes the parquet at `--out` and its receipt the same way. Both commands create the output directory (and the receipt's directory) if it is missing, and refuse a receipt path equal to the out path. Each prints its receipt. Estimate from code (not measured): the cost is `gate_forecast_analog.build_dataset` (replay-trade features plus one analog match per event, logged every 2,000), with the daily context bounded to the trades' tickers and years (`engine/dashboard/model_evidence.py` measured a bounded context at about 5 GiB peak, and the unbounded one at 6.9 GiB) and the HGB fit on a few thousand rows in seconds: tens of minutes and about 5-8 GiB peak per command. Do not run beside another heavy job.

**Registration.** The spec's `amendments` list gains Amendment 3 with the G_PROD rule (slice 2a); the spec hash changes and the supervisor must register a new PLANNED row. `experiments/LEDGER.csv` is not touched here.

## 15. Amendment 4 (2026-11-23): wider re-tune grid

**Reason (verbatim).** User decision 2026-11-23. The synthetic positive control X1 failed in every book, because a perfect-move oracle earned less than noisy and shrunk forecasts. A read-only analysis of `decisions_synthetic.parquet` found that under the next-day exit, short-vol P&L rises with width / actual move up to about 1.5-2x for BFLY-P, CTR5 and RAMP7 (TWIN-P is fine near 1x). The registered grid's widest point `c = 0.75` (1.33x the forecast) was chosen by 10 of 12 models, at the grid edge.

**Disclosure.** The 2025 outer results of the pre-registered run, and two earlier interim inspections, were seen before this amendment. The amendment is therefore not blind to 2025; the choice of direction (wider) comes from the synthetic arm, but the reader should weigh the retuned arm accordingly.

**Why the upper points go.** In the pre-registered inner tuning (the same 2023/2024 data and scoring the rerun will use), no model chose 1.1, 1.25 or 1.5. Every model's total at each of those points was below its chosen `c` (0.75 for 10 models, 0.9 for E-log, 1.0 for H-abs). On identical data, removing non-argmax points cannot change any argmax, and the tie rule (nearest 1, then smaller) is unaffected. The grid stays at six points, so tuning time is unchanged. 1.0 stays as the as-is anchor and tie reference.

**Change.** The re-tuned arm's grid becomes `{0.5, 0.6, 0.67, 0.75, 0.9, 1.0}` (`size_pnl_tuning.C_GRID`, `spec.yaml` `short_vol.arms.retuned.c_grid`). The tie rule (nearest 1, then smaller), `MIN_TRADES` (300) and the pooling over the seven structures are unchanged. `WIDTH_MIN` and `WIDTH_MAX` (`engine/forecast_sizing.py`) are unchanged: a width beyond them declines as today (a non-trade at P&L 0) and is counted. Each tuning receipt now also records `declined`, the share of candidate rows declined by width per `c`, so the declined share at the chosen `c` is reported per model.

**Unchanged.** Primary metrics, H1-H3, the verdict rules, the as-is arm and the synthetic arm's own registered settings (it reads no `C_GRID`; the synthetic models are never tuned).

**Registration and rerun.** The spec change changes the spec hash, so a new PLANNED row is required (the supervisor registers it). The tuning receipts change and an inner rerun is planned.

## 16. Amendment 2 (2026-11-22): cash-secured $100,000 account sensitivity

**Reason (user instruction 2026-11-22).** The registered flat $10,000-per-trade sizing lets penny-debit trades take thousands of lots. In the 2025 outer output, VFC_2025-01-29 BFLY-P5 at a $0.015 debit bought 6,666 lots for +$666,600, the top trade for several models, and 42% of the models' top-10 trades had debits under $0.25. The user's real constraint is that every short put must be cash-secured.

**Disclosure.** The supervisor inspected the 2025-01 and 2025-02 outer month outputs of the running pre-registered run before this amendment was written. The amendment adds a report-only sensitivity; it cannot change any registered number.

**Unchanged.** The primary metrics, hypotheses H1-H3, the verdict rules, the roster, the tuning (the grid and `c` per model) and the T10 verdict are exactly as pre-registered. T10 stays on the flat-dollar primary marks. Decisions, the taken set and `pnl_dollars` do not change.

**Driver.** Each TAKEN row of `decisions.parquet` also carries `entry_date` and `exit_date` (the actual plan sessions) and `secured_per_contract`: the sum over traded SELL put legs of `qty x strike x 100`, no spread offset, long puts securing nothing (EXP-134 `margin.secured_per_contract`, called, not copied). Straddle rows hold 0. Non-taken rows hold NaN. Only the outer stage rows and the report change: the inner stage computes nothing new (`size_pnl_shortvol` gains an import of the account module and a `secured` helper that only the outer path calls; the synthetic run never computes it and its decisions carry none of the three columns), and the inner receipt bodies are unchanged.

**Account simulation (report only).** `size_pnl_account` loads EXP-134's `margin.py` by path (as EXP-136 does) and calls `margin.simulate` unchanged. Policy: EXP-136's primary as inherited by EXP-161, except `start_equity` = $100,000 (user): `cap` 0.66 of CURRENT equity, `target_share` 0.25 of headroom, `expensive_first=True`, every short put secured at strike x 100. Inputs: every taken row of `decisions.parquet` (not restricted to the evaluated population E, so the accounts hold every trade the run took; wanted counts can therefore exceed the E-based tables), per row: `entry_cost` and `exit_value` (per share), run under the primary marks and under the Amendment 1 `marks_mid`. Accounts: (a) per model x arm, ONE account trading all seven short-vol structures (same-event structures compete for headroom, expensive first); (b) per model x arm x structure; (c) per model x straddle rule. Per account: wanted, funded, final equity, total return, max drawdown (of the realised equity curve at exit dates) and peak open positions. Pair differences (H, E, N: median-type minus mean-type) and each model minus M0 in final equity (positive = the model did better), per account key. Every table is titled "Sensitivity (Amendment 2), not the pre-registered verdict". No bootstrap interval is computed.

**Judgement call (mine).** `margin.simulate` sizes `target_share` as `target_share x headroom / secured`, which is undefined for secured 0 (it would return infinite contracts). The straddle account (c) therefore passes the straddle's debit per contract (`entry_cost x 100`, the cash a long position needs) as its secured amount to the simulator, so it is capped by the same 66% headroom. The driver column stays 0.

**Receipts.** `spec_hash` is bound by the inner inputs receipt, so declaring this amendment in `spec.yaml` necessarily changes it and an existing inner run cannot replay under the amended spec (as with Amendment 1); the inner receipt bodies are otherwise unchanged. A new PLANNED row is required (supervisor registers it after merge). The outer receipt's `decisions_sha256` covers the added columns. A `decisions.parquet` without them omits the account sections with a not_testable note.

## 17. Amendment 5 (2026-11-23): the straddle book uses production's straddle universe

**Reason (user decision 2026-11-23).** R_L, R_L2 and, through them, G_PROD inherited the short-vol universe filters: `engine.entry_rules` `MCAP_FLOOR` ($10B) and `MAX_REL_SPREAD` (25%, written for 8-leg put structures). Production's STR-THRU declines only below `engine/score.py` `GATE_MCAP_FLOOR` ($1B; EXP-118 rationale in its docstring, `Scorer._gate_in_domain`). In 2025 production's walk-forward STR-THRU trades below $10B returned +10.5% per trade at mid against +3.2% above it, so the short-vol floor removed the straddle book's main territory. The change is made after the supervisor saw 2025 outputs (as for Amendment 3); the straddle H2 verdict is therefore labelled as run under Amendment 5.

**Rule.** The straddle universe is production's: `mcap_usd >= GATE_MCAP_FLOOR`, imported from `engine.score`, never copied. Source check: production's STR-THRU applies no spread or liquidity term: `engine/entry_rules.py` `ENTRY_RULES` has no STR-THRU entry (the 25% spread term lives only in the TWIN/short-vol rules), the gate's domain check is the mcap clause only (`engine/score.py` `_gate_in_domain`), and `WIDE_MARKET` is an advisory flag, not a decline. So the 25% spread term is dropped for straddles; `rel_spread` is still recorded. One production quote term does apply: `engine/score.py:2492-2499` and `2088-2099` withhold any straddle whose entry cost exceeds `BAD_QUOTE_COST_PCT` (30%, `engine.fills`) of spot before the gate runs, so the universe also refuses that (`not_taken`, reason `bad_quote`), with the cost taken at the mid mark (alpha 0.5, an approximation of production's priced cost). A name with a missing market cap stays undetermined (`missing_mcap`, as before; production does not decline it, but it cannot be placed in the universe, and coverage is reported). Applies to R_L, R_L2 and G_PROD alike.

**R_L cutoff.** The trailing top-20% cutoff (prior six months, at least 100 scores, strictly before the month: unchanged) is computed over the model's edges of events in the new universe (finite `mcap_usd >= GATE_MCAP_FLOOR`, and not refused as `bad_quote`), not over every event. An event whose entry quote is undetermined stays in the history when its market cap qualifies, since its BAD_QUOTE status is unknown. The history is the events that survive the shared scoreability drop (design section 4: an event with no simulation under any model leaves for all, cutoff history included, `size_pnl_driver.py` `_month`), a rule this amendment does not change.

**Populations.** Short-vol E is unchanged in definition and is now computed from the short-vol rows alone (burn-in, missing-data undetermined rows, non-trade exemptions as before). Straddle rows can no longer remove an event from E. Straddles get a paired population E_str: events where no model's R_L or R_L2 row is undetermined (`missing_forecast`, `no_ladder_chunk`, `no_atm_pair`, `entry_quote_unusable`, `missing_mcap`, `thin_history`). G_PROD-undetermined events stay in E_str, exactly as they stayed in E (the G_PROD coverage table reports them). Short-vol tables T4/T5, H1 and the short-vol T7 rows use E; H2, T6, the straddle T7 rows, the G_PROD sections and the T10 H2 verdict use E_str. Judgement call (mine): H3 crosses both books, so its paired events are E intersect E_str. T2 states E and the E_str count; T8 keeps its registered definition, rung shares per model pooled over its taken rows of both books (each book's rows come from its own population); it is not split per book.

**Cash-secured accounts.** Unchanged code: they read every taken row, so the straddle accounts follow the new universe and the short-vol accounts do not move.

**Unchanged.** Short-vol scoring, tuning and receipts' content, the roster, marks, sizing, alpha, the exit rules, R_L2's rule, G_PROD's gate and inputs, the `decisions.parquet` schema.

**Registration.** The spec's `amendments` list gains Amendment 5; the spec hash changes, so a new PLANNED row is needed (the supervisor registers it; `experiments/LEDGER.csv` is not touched here). Inner receipts bind `spec_hash`, so the supervisor reruns all stages.

## 18. Amendment 6 (2026-11-24): production-exact (post-hoc revision by the user)

**Reason (user decision 2026-11-24).** EXP-188 must compare forecast models only; every other behaviour is production's, except the divergences the audit below lists and the user keeps (primary marks, per-model residual pool, per-structure cutoff history, draw stream, D-1 timing, the fast-path simulator held to `expected_pnl`). Width tuning moves to a separate experiment (EXP-189, another owner); nothing here designs it. **This is a post-hoc revision by the user, made after the pre-registered verdict inputs were seen** (2025 outer outputs, as disclosed in Amendments 3-5). Sections 1-17 above, including the pre-registered H1-H3, R_L/R_L2, the re-tuned arm and the T5/T7/T10 definitions, stay unedited for the record; the report labels every changed verdict "post-hoc revision by the user, 2026-11-24" and the amended spec lists the original text under `preregistered_original`.

**Changes.**
1. **Short vol: as-is only.** Remove the re-tuned arm, the `c` tuning stage and the Amendment 4 grid. Width is production's rule at k=1 (`forecast_params(name, pred)`; no divisor `c`). T5 goes; T7 and T10 lose their retuned rows. The `tuning` receipt and `size_pnl_tuning` go with them; the inner stage keeps pools, cutoffs and decisions. The "sign holds in both geometry arms" Clear condition is dropped (one arm).
2. **Straddles: G_PROD only.** Production's gate refit once through 2024 (Amendment 3) is the only straddle rule; R_L and R_L2 are removed. H2 (`d < 0`) is evaluated on G_PROD over E_str. G_PROD is the primary rule only once the agreement finding below is explained or accepted by the user (slice A6-3a); until then H2 is labelled "not production-faithful". The G_PROD sensitivity framing goes, since it is now the rule; its look-ahead caveat (registered threshold chosen on all-year walk-forward predictions) and the "favours M0's forecast scale" caveat stay in the report. The "both R_L and R_L2" Clear condition is dropped. H3 pairs E with E_str as before.
3. **Seven independent books, no chooser.** The report states plainly: production's DYN-SV chooser trades one structure per event; EXP-188 scores all seven short-vol structures as independent books, so book totals are not board P&L.
4. **Production audit** (below): every divergence is fixed to production in the slices, or is an open question.
5. **Board-match check** for M0 (below).
6. **Kept unchanged:** marks (primary and `marks_mid`), the Amendment 2 cash-secured accounts, the synthetic T11 controls.
7. **Registration.** `spec.yaml` gains Amendment 6; the hash changes; a new PLANNED row (the supervisor registers it; `experiments/LEDGER.csv` is never written here); a full rerun of all stages.

### Production audit

"Imports" means the experiment calls or reads the production symbol. Rows 1, 3-6, 9-13 and 16 have a fix or a pinned test; rows marked *keep* are justified divergences, each flagged below as an open question where the user may disagree.

| # | Rule | Production source | EXP-188 today | Status and action |
| --- | --- | --- | --- | --- |
| 1 | Width rule (divisors) | `engine/forecast_sizing.py` `forecast_params`, `FORECAST_SIZED`, `PLATEAU_CENTRE`, `FIVE_STRIKE_PEAK`, `SHORT_VOL_OUTER` | `size_pnl_shortvol._width_params` calls `forecast_params(name, pred / c)` | Imports. Fix: drop `c`; call `forecast_params(name, pred)`. |
| 2 | `WIDTH_MIN/MAX`, decline | same module (inside the rules); `Scorer._size_from_forecast` (`engine/score.py`, the `forecast_params` call near line 3602) flags `NO_FORECAST`, no structure | `width_declined`, scored as P&L 0 with the event kept in E | Imports (implicitly). Production withholds the row (no structure, no trade); EXP-188 books P&L 0 so the paired population stays equal across models. Kept, counted by reason; the P&L is zero because nothing is traded, not because a trade earned zero. |
| 3 | Strike selection and snapping | `engine/structures.py` `StrikeSelector.select` (`offset_from`, `mirror`, `bracket`), driven by `price_structure`; the only width path is `width_moneyness` snapped to the listed ladder (no separate dollar-width path found, see Q7) | selectors imported via `STRUCTURES[name](**params)`, but `shortvol.resolve` re-implements `price_structure`'s resolve loop | **Re-implements (fix to import).** Resolve through `price_structure` on a `ChainSnapshot` built from the ladder chunk (one expiry, entry quotes; puts for short vol, puts and calls for the straddle, row 16); delete the local loop. Decline and error paths below. |
| 4 | `ladder_too_coarse` | `price_structure` raises `LadderTooCoarse` on any two legs (reference legs included) at the same exact `(right, strike, expiry)` | `np.isclose` over all leg pairs | **Re-implements (fix to import).** Falls out of row 3; the local check is deleted. A decline is a non-trade at P&L 0, as the board withholds (`NO_FORECAST`/error). |
| 5 | Zero-floor re-check | none: `_short_vol_rule` has only the `exp_pnl_sim`, spread and mcap terms, and production trades what `price_structure` returns | `_floor_ok` drops a negative-floor candidate (EXP-133 rule) | **Divergence, fix.** Delete the drop; the structure trades as production would. Count `negative_floor_taken` as a diagnostic in the report (never a rule). Rung-3 marks stay at zero; if the count is nonzero the report says so. |
| 6 | Entry cost not a debit | `pnl_sim.expected_pnl` returns `None` for `entry_cost <= 0`: `exp_pnl_sim` missing, verdict undetermined | `entry_not_debit` non-trade at P&L 0 for cost below `MIN_DEBIT` (1e-6), event stays in E | **Divergence, fix.** `cost <= 0` is undetermined (leaves E for all models, as any missing fact); a positive cost is simulated at any size. `MIN_DEBIT` is deleted. Counted by reason. |
| 7 | `exp_pnl_sim` | `engine/pnl_sim.py` `expected_pnl`, `ResidualPool`, `DRAWS`, `MIN_POOL` | imports `DRAWS`, `ResidualPool`; `put_means` + `structure_pnl` is the linear fast path | *Keep*, imports the constants. Held to `expected_pnl` within 1e-9 by the existing equivalence preflight, which also runs through the row-3 resolver. Seed: production `key=strategy` (`Scorer._expectation`); EXP-188 `key=event_id` (R3) so the stream is common across models and structures. Noise only. Q3. |
| 8 | Residual pool | `Scorer._residual_pool`: all Tier-4 history from 2018 | per-model `ResidualPool`, 2023+ common support | *Keep* (Decision 4; the model's own residuals are the forecast model). T9 reports the production-length pool as the labelled sensitivity. |
| 9 | Trailing cutoff | `pnl_sim.trailing_cutoff` (`WINDOW_MONTHS`, `QUANTILE`, `min_window=100`) over `load_history()`, ONE stored series for all strategies, seeded from EXP-129 | imports `trailing_cutoff`; copies `MIN_WINDOW = 100`; history is the model's own scores per structure | Function imports. **Fix:** delete the `MIN_WINDOW` copy (use the default). *Keep* the history: production's stored series is a function of production's forecast and cannot be reused per model. Per-structure vs pooled: Q2. |
| 10 | `MCAP_FLOOR`, `MAX_REL_SPREAD`, mean relative spread | `engine/entry_rules.py` (also copied in `engine/v2/scoring/native_entry_rule.py`); `engine.score._mean_relative_spread(priced)` | imports the two constants; `entry_legs` re-implements the spread (all resolved legs, mid > 0) | Constants import. **Fix:** compute the spread by calling `_mean_relative_spread` on the row-3 `StructurePrice`. A test pins the legacy constants equal to the native copy. |
| 11 | `CAPITAL_PER_TRADE`, lots | `engine/portfolio.py` `build_book`: `floor(capital / (cost * 100))`, floor of one, cost 0 gives 1 | imports `CAPITAL_PER_TRADE`, `CONTRACT_MULTIPLIER`; `straddle.lots` re-implements the line | The line is inline in `build_book`, not callable. Keep `lots`; a test runs `build_book` on synthetic ledger rows and requires equal contracts. |
| 12 | Entry/exit timing | factory `entry_offset=0`, `exit_offset=1`; `TradingCalendar.last_pre_print` (`engine/calendar.py:287`) | `pinned()` checks the factory defaults (imports); sessions from `plan_frame` through the existing calendar helper | Imports. Add a test: AMC and BMO synthetic events give the sessions `last_pre_print` gives. |
| 13 | Expiry selection | each factory leg's `ExpirySelector` (`first_post_event`; v2 port `engine/v2/research/_pricing.py`) | `size_pnl_ladder._SELECTOR = ExpirySelector(kind="first_post_event")`, hard-coded | **Copies (fix).** `pinned()` requires every leg's expiry selector equal to the ladder's (kind and `max_dte`), else `factory_default_mismatch`. |
| 14 | Straddle universe | `engine/score.py` `Scorer._gate_in_domain` (floor `GATE_MCAP_FLOOR`; a missing cap passes), `BAD_QUOTE_COST_PCT` (`engine/fills.py`) | imports both (Amendment 5) | Imports; calls the domain check (2026-11-25, below). The BAD_QUOTE cost is at the mid mark; it equals production's at alpha 0.5. |
| 15 | Straddle gate | registered threshold and recipe (`engine/models/registry.json`, `gate.fit`), refit through 2024 (Amendment 3) | `size_pnl_gate_fold` calls production's `fit`, `train_all._engine_trades`, `gate_forecast_analog.build_dataset` | Imports (user-approved refit). Unchanged. |
| 16 | Straddle legs and entry quotes | `STRUCTURES["STR-THRU"]` ATM via `StrikeSelector`; `price_structure` prices a zero-bid quote normally | `straddle.atm_legs` re-implements ATM (ties to the lower strike); `entry_state` refuses zero-bid and locked entries | **Re-implements and diverges (fix).** Resolve through `price_structure` as row 3; a zero-bid or locked entry quote is priced; a crossed or negative quote makes `FillModel` raise, and a non-finite quote is caught by the ladder's own entry check (NaN bid/ask); both stay undetermined. |
| 17 | Marks and exits | `engine/replay.py` `price_structure(..., closing=True)`, `structure_return`: every leg at the fill alpha | primary: rung-2 legs at alpha 0; `marks_mid`: every usable leg at alpha | Kept by user decision. Plainly: `marks_mid` is the production rule; the primary is the pre-registered conservative one. A test checks `marks_mid` against `structure_return`. |
| 18 | DYN-SV chooser | `engine/score.py` chooser | out of scope | Seven independent books; statement in the report (change 3). |

### Audit finding (supervisor, measured 2026-11-24, full5 run, read-only): G_PROD does not reproduce production's straddle picks

Of 5,479 covered 2025 events, M0's G_PROD took 279 (about 5%); production's walk-forward gate (EXP-187 arm B, `transactions_8c39c5e53beb.csv`, `gate_proba`) selected 1,010 (about 18%); 148 overlap. Production's picks earned +6.9% per trade at mid, the 862 G_PROD missed +8.2%, G_PROD's own picks -1.7%. Until this is explained G_PROD cannot be the primary straddle rule.

**How production's live gate decides (verified in code).** `engine/score.py` (`result.gate_pass = gate_score >= entry.threshold`, near line 4212): a FIXED threshold stored in the registry entry (`gate_midfill_str_thru_forecast_analog`: 0.0508851760203979, `engine/models/registry.json`), applied to the `fit_final` artifact's score, after the domain check (`GATE_MCAP_FLOOR`) and the BAD_QUOTE withhold. The threshold was set once by `gate.choose_threshold` (top 20% of ALL-year pooled walk-forward predictions, 2020-2026, `engine/models/training/gate.py`). So the rule G_PROD uses (fixed registered threshold) is the live rule, and EXP-187 arm B uses the same fixed threshold with a per-fold refit; only EXP-184's candidate used a per-fold top-20% rule. **The threshold-rule hypothesis is therefore not supported by the code**: EXP-187 arm B refits through 2024 for the 2025 fold, as G_PROD's fold does, yet selects about 18%. What remains are input and recipe differences, none yet measured:
- (a) of the 5 model-dependent inputs for M0, `pred_abs_move` and `forecast_edge` are production's own, and `pred_abs_move_p10/_p90/_sd` come from `interval_for` over the model's own pool (2023+, strictly earlier months, at least 250 residuals), where production's fold pool starts earlier; a thin pool gives undetermined rows (never "no"), which also lowers the selected count;
- (b) the 3 `analog_*` inputs, built with 2025 trades outside the admitted population removed from the analog pool (design section 14, `inputs` CLI);
- (c) the training universe: EXP-187 refits on v2-snapshot trades, the fold CLI on legacy `engine.replay` trades (Amendment 3, "Agreement check" and "Inputs CLI"), and the fold's score scale may sit below the registered threshold, which was set on a different pooled scale.

**Fix plan (slice A6-3a, before the straddle is rewired).** (1) A mandatory agreement section for M0 (no `not_available` unless the file is absent, which refuses the report): selection rate, overlap, Jaccard, per-group mean return at mid (both selected, only production, only G_PROD) and the quantiles of M0's gate score beside the registered threshold; the `--stored-gate` input is built from EXP-187's stored decisions. (2) "Scored" is defined honestly as EXP-188's covered set for the year: the transactions file holds SELECTED rows only, so an EXP-187 event absent from it is read as scored-and-not-selected only when it is in the covered set; events of the file outside the covered set are counted, not used. (3) A decomposition ladder on M0, labelled diagnostics and never a rule: score distribution (a); the band inputs from production's own `tier4.interval_for` over its full-history pool (a); the analog inputs from an unrestricted pool (b); each step reports the selection rate and overlap. (4) Only an explained gap (an input difference fixed to production's, or one named and accepted by the user) lets H2 run on G_PROD as the primary rule; otherwise H2 is reported on G_PROD labelled "not production-faithful, agreement X" and the user decides. No threshold is tuned to close the gap.

**A6-3a as built.** `--stored-gate` is EXP-187's `transactions_*.csv` (columns `event_id`, `ret`); the report refuses without it when G_PROD rows exist and M0 is in the run. The section refuses (`gate_agreement_below_bar`) when the Jaccard of the selected sets over M0's covered events is below `MIN_JACCARD = 0.5`, a bar the owner chose because this section names none; `--accept-gate-gap TEXT` reports the gap labelled "not production-faithful" instead. G_PROD decision rows gain `gate_score`. Ladder steps (a) and (b) come from `--gate-ladder`, produced by a separate supervisor diagnostic that is not part of this slice.

**A6-3 as built.** `size_pnl_straddle` resolves and prices the straddle through `price_structure` (the driver and G_PROD run its `size_pnl_pricing` copy, on `price_structure_indexed`) (`STRUCTURES["STR-THRU"]()` on a `ChainSnapshot` of the ladder chunk, both rights; row 16): a zero-bid or locked entry quote is priced, a crossed or NaN one is `entry_quote_unusable`, a missing call or put at the ATM strike is `no_atm_pair`. The spread is `_mean_relative_spread`, the BAD_QUOTE cost is `StructurePrice.cost`. R_L, R_L2, `RULES`, `history_rows`, the cutoff column and the straddle cutoff history are deleted; `decide(events, chunk, gate)` has one rule, G_PROD. Judgement calls (mine):
- *Threshold rule unchanged.* The registered threshold applied to the through-2024 refit is what EXP-187 arm B (the stored comparator of the agreement bar) does and what the live gate does; EXP-184's per-fold top-20% is a candidate-only rule. Switching to it would tune the threshold to close the gap, which the audit forbids, so G_PROD keeps the registered one. If the user wants the per-fold rule it needs a new fold artifact and is another slice.
- *E_str* is computed from the G_PROD rows: an event on which any model's G_PROD row is undetermined leaves E_str. The G_PROD coverage and M0 agreement sections cover every event with a G_PROD row, so another model's gap does not shrink M0's covered set.
- *Inner and synthetic stages bind no gate* (the fold is trained through 2024), so they emit no straddle rows; X4 is empty and H2/H3 and T10 rest on the 2025 rows. A verdict that requires the 2024 sign reads `not_testable` (FULL_YEARS is unchanged). The user decides whether H2's full-year rule should change.
- `spec.yaml` changes (the hash moves), so the PLANNED row must be registered by the supervisor after the series lands.

### Straddle fidelity check of the full7 run (2026-11-25)

**Correction to Amendment 5's missing-cap rule.** Production's domain check (`Scorer._gate_in_domain`) declines only a finite market cap below the floor; a missing one passes, and the gate then withholds on its non-finite `mcap_log` input. A zero or negative cap passes too (production builds no `mcap_log` from it); `facts` already refuses any present cap below 1e6. `in_universe` now calls that method, so the straddle book no longer emits `missing_mcap` (still listed as an E_str reason in section 17). No run result is expected to move: `facts_missing` drops an event with a missing cap before either book. Straddle rows now record `mcap_usd`: the straddle decision frame lacked the column, so the combined decisions file showed NaN on every straddle row. The spec text and hash are unchanged.

**Measured** (M0, 2025, read-only): the full7 `decisions.parquet` straddle book against EXP-187 arm B's `transactions_f30eefe5ee51.csv`, 1,025 selected events.

| Production picks in EXP-188 | Events |
| --- | --- |
| also taken | 356 |
| below the threshold | 301 |
| `universe_filter` | 249 |
| `bad_quote` | 1 |
| no row in either book | 118 |

**The 249.** Their market cap, read from the same events' short-vol rows, is finite and below $1B in all of them ($22M to $996M); the NaN seen on their straddle rows was the recording gap. They match the live floor. EXP-187 arm B applies no domain floor: its `select` needs only complete features and the threshold. The code has no spread term; the wide spreads on some of these rows play no part. M0's G_PROD score reaches the threshold on 235 of the 249.

Jaccard over M0's covered events, diagnostics only: 0.312 as run; 0.400 if the sub-$1B events leave both sides; 0.507 if G_PROD (hypothetically) had no floor. Dropping the floor would leave live production's rule, so it is a user decision and no rule changes here. On rows that reach the gate G_PROD takes 589 of 3,338 (17.6%).

**The 118.** 47 are random-holdout members (`ExperimentHoldouts.random_membership` on the event id; none of the other 907 picks is one): admission drops them by design, and EXP-187 kept them. Of the other 71, 70 belong to 53 tickers with no 2025 event anywhere in the run, large names included. The two files do not carry exclusion reasons, so these 71 are **not attributed** and no defect is shown. Candidates in code: ambiguous-metadata admission, plan-frame drops, `production_forecast_missing`, `facts_missing`, model-table common support, ladder skips, and the shared no-simulation drop (design section 4; it also removes straddles, although G_PROD needs no simulation). The ticker pattern suggests input coverage, unverified. Attributing them needs the run's per-reason event ids or reads of the snapshot tables.

**The 301 and the stored gate.** The champion STR-THRU gate is `gate_midfill_str_thru_forecast_analog`, and its registered threshold 0.0508851760203979 is the one G_PROD already uses. In the registry 0.056790907681124256 belongs to `gate_midfill_str_thru` (not champion) and 0.0725137593996064 to the STR-RUNUP gate. Only the fitted model differs, and there are two other candidates:

1. **Stored champion artifact (the live model).** `fit_final` trained on every row of 2020-2026, so 2025 scores would be in-sample. It is not EXP-187's model either (a per-fold refit). Needs: pinning the artifact by sha256 inside a fold payload, relaxing the `train_through <= 2024` refusal, an amendment, a `spec.yaml` change, a new PLANNED row, an in-sample label and a rerun. Not recommended.
2. **EXP-187's per-fold refit** (`experiments/common.py` `make_registered_gate`, v2-snapshot trades, registered threshold). Out of sample for 2025. Needs: a through-2024 fit on EXP-147's gate dataset (a new `size_pnl_gate_fold` path, or an export of that fold model, with the recipe checked for parity), a new fold and receipt (heavy), an amendment, a new PLANNED row and a rerun. How much of the 301 it recovers is unmeasured: the transactions file holds `gate_proba` (a calibrated win probability), not the predicted `ret`. Per-model band inputs and the restricted analog pool would still differ.

**Settled (user, 2026-11-25; a post-hoc acceptance of the agreement gap, made after these figures were seen).**

1. Keep the live $1B market-cap floor. Agreement is measured inside the live domain, with sub-$1B events leaving both sides: 0.400 as run.
2. Keep the current G_PROD refit. Neither the stored artifact nor EXP-187's per-fold refit is taken.
3. The user accepts the remaining gap (0.400 against the 0.5 bar), so G_PROD is the primary straddle rule (slice A6-3a). Straddle verdicts must still be labelled "agreement 0.40 inside the live domain, gap accepted by the user 2026-11-25; not fully production-faithful".
4. The real straddle test moves to EXP-190 (a distribution-based "move beats the implied move" arm).

No rule, threshold, bar or spec change follows. The report computes it: the agreement section prints the live-domain Jaccard beside the as-run one, and every T10 section labels H2 and H3 from the same computation. The refusal rule is unchanged (as-run Jaccard, bar 0.5), so the full7 report needs `--accept-gate-gap "gap accepted by the user 2026-11-25"`; the label then reads as above, with the run's own figure and that text. At or above the bar the label carries no acceptance wording.

**Slice impact.** Rows 3-4, 10 and 16 route resolution through `price_structure`, which runs about 600,000 times (7 structures x 12 models x ~7,000 events; the straddle adds one per model-event). If the 50-ticker smoke shows it too slow, the fallback is to keep the local resolver and add a runtime parity preflight over a fixed sample against `price_structure` (like the fast-path preflight), refusing on any difference; the audit row then reads "re-implements, held by preflight".

### Timing: D-1 vs D0

The board of record decides at D0 while the stored forecasts are lead-1 (made at D-1); the user approved this rule on 2026-10-31 and EXP-188 keeps it. Recommendation: keep it. The v14 predictions are sealed at lead 1 and are the object under comparison; a D0 decision needs different forecasts and breaks the sealed inputs. Any D0 test is another experiment.

### Board-match check (M0)

The ledger is `ledger/predictions/*.jsonl` (rows carry `event_id`, `strategy`, `structure.legs` with strike, side, qty). It starts 2026-09-02; EXP-188's population ends in 2025, so the common event set is expected to be empty. `read_predictions` takes no path (it reads `predictions_dir()`), so the reader takes a directory from `--sources-config` (optional `board_ledger`; never read in tests), parses its `*.jsonl` lines (regular files only, opened without following links; at most 64 MiB per file, 512 MiB and 1,000,000 rows in total, checked before parsing; an oversized input or a malformed line makes the section `not_available` with reason `board_ledger_too_large` or `board_ledger_malformed`, never a partial read) and passes the rows to `engine.ledger.canonical_predictions(rows)`, which accepts caller rows; the reader first drops rows a later row supersedes (the `read_predictions` rule), since `canonical_predictions` does not. It intersects on `event_id` and strategy for M0's as-is strikes, and reports the number of common events, strike-set matches and the match rate, with mismatches by cause (width, snap, collision). With no common events it writes `not_available` with reason `no_common_events` and both date ranges; an unreachable path writes `not_available` with `ledger_unreachable`. The board's recorded strikes come from a D0 decision with a live forecast, so a mismatch is expected to include forecast differences; the report says so. The in-run substitute for the same question is the row-3 resolver, which is production's own `price_structure`.

### Open questions for the user

1. **T11 (synthetic controls).** With tuning gone, T11 is a width-calibration control (X1 failed on width, Amendment 4) and costs about 1.75 h per run. Recommendation: keep it here as the power read of the as-is arm (a perfect-move oracle that loses under as-is widths is itself the finding), and let EXP-189 carry its own copy. Alternative: move T11 to EXP-189 and cut this run's cost.
2. **Cutoff history.** Production uses one stored series for the bar of all seven structures; EXP-188 uses each model's own scores per structure. Recommendation: keep per (model, structure); a single pooled series per model would mix structures whose returns differ by an order of magnitude.
3. **Draw stream.** Keep `key=event_id` (common random numbers across models; noise only), against production's `key=strategy` (7x the simulation cost).
4. **Residual pool length.** Keep Decision 4 (2023+ for every model, T9 shows production's full-history pool).
5. **D-1.** Keep (above).
6. **Which board.** Production exists twice, legacy `engine.*` and the v2 native stages; EXP-188 imports the legacy symbols and pins the native constants equal by test. Confirm legacy is the reference.
7. **"Dollar-width path."** I found one width path in `engine/structures.py` (`width_moneyness` snapped to the listed ladder, `LadderTooCoarse` on collision). If the board has a second path that sizes legs in dollars, name its file and the audit gains a row.

### Split list (code PRs, about 150 non-test lines each; deletions are free)

| Slice | Scope | Code / test lines, doc words | After |
| --- | --- | --- | --- |
| A6-1 | Remove the re-tuned arm, `c`, `size_pnl_tuning`, the tuning receipt, T5 and the retuned T7/T10 rows; width through `forecast_params(name, pred)`; `spec.yaml` Amendment 6 and `preregistered_original` | ~40 added / ~60 / 120 (mostly deletions) | - |
| A6-2a | Short-vol resolve through `price_structure` on a `ChainSnapshot` adapter (rows 3-4, 10); equivalence preflight through it | ~140 / ~160 / 60 | A6-1 |
| A6-2b | Delete `_floor_ok` and `MIN_DEBIT`, cost <= 0 undetermined (rows 5-6); `MIN_WINDOW` and expiry pin (rows 9, 13); tests for rows 11-12 | ~60 / ~120 / 60 | A6-2a |
| A6-3a | Mandatory M0 agreement section fed from EXP-187's stored decisions, score-distribution report and the decomposition ladder (audit finding above) | ~130 / ~140 / 80 | A6-1 |
| A6-3 | Straddle: G_PROD only, delete R_L/R_L2, `price_structure` legs (puts and calls) and entry quotes (row 16), H2 and T6/T7/T10 on G_PROD over E_str | ~120 / ~140 / 80 | A6-1, A6-2a, A6-3a |
| A6-4 | Board-match directory reader and report section; `marks_mid` vs `structure_return` test; `experiments/README.md` consumer lines | ~110 / ~120 / 80 | A6-2a |
| A6-5 | Report: post-hoc labels, the chooser statement, the audit table, renumbered tables; contract lines in the two `ARCHITECTURE.md` files; runbook | ~90 / ~80 / 300 | A6-3, A6-4 |

Each slice is within the ~150 code line target (limit ~300) and the ~1,250 doc word limit. A6-4 owns the board-match reader's tests on synthetic jsonl.

The PLANNED row is registered by the supervisor after A6-5; the spec hash changes in A6-1 and again if a later slice edits `spec.yaml`. No slice reads the real store, `/root/rebuild-logs` or the ledger; tests use synthetic fixtures, and nothing heavy runs.

**Standard-tool check.** The audit's rule is to import production's own symbols rather than copy them; the new code is the thin `ChainSnapshot` adapter and the ledger directory reader, which call production's `price_structure` and `canonical_predictions` (today only the former's constants and selectors are imported; the calls land in A6-2 and A6-4). Row 6 also removes cost <= 0 events from E for all models; the report counts them (the T2 funnel gains a reason).

### Headline marks, breakeven alpha and account size (Amendment 7, 2026-11-24)

**Post-hoc revision by the user, 2026-11-24, made after the 2025 results were seen** (the same disclosure as Amendments 3-6). It stays in this section; sections 1-17 and the original `spec.yaml` text (kept under `preregistered_original`: primary marks, `marks_mid_sensitivity.t10`, the $100,000 start) are unedited. It adds an `amendments` entry, so the hash changes and a new PLANNED row is needed (the supervisor registers it; `experiments/LEDGER.csv` is never written here). **Ledger chain rule:** each spec-changing slice after a registered row adds an `amendments` entry (the guard expects `len(amendments) + 1` PLANNED rows, the last equal to the spec hash, append-only), so the chain stays append-only. This entry is Amendment 7 and records both spec changes since the Amendment 6 row: A6-3 (G_PROD only, R_L and R_L2 moved to `preregistered_original`, H2 on G_PROD over E_str) and A6-6 (this subsection); A6-3 had added no entry.

1. **Headline marks are `marks_mid`** (alpha 0.5, every usable leg at the mid, rung-3 worst case unchanged). Every per-trade table (T4, T6, T8 inputs), the T7 contrasts, the T10 verdict and the H1-H3 signs read `pnl_dollars_mid`. Decisions, the taken set, lots and entry costs do not change; only the exit valuation differs, as Amendment 1 already stored it. Reason (user): the board's fill rule is the mid, so the mid is the realistic basis; a zero-bid leg marked at alpha 0 is a worst case, not an expected fill.
2. **Harsh fills** (the old primary: rung-2 zero-bid or wide legs at alpha 0) are still reported, in sections titled "Harsh fills, reported only, not a verdict basis", including their own T10 computation. They are never a verdict basis and never a tie-breaker.
3. **How the verdict categories read under mid.** The rules are unchanged (Clear, Directional, No difference, Reversed, `not_testable`; 75% / 60% quarter shares; both 90% intervals; the one-arm Clear condition from Amendment 6). Only the input P&L changes. A verdict is therefore "Clear under mid marks, post-hoc revision by the user"; it is not the pre-registered verdict, and the report prints the harsh T10 beside it so a reader sees whether the two agree. Disagreement is reported, never resolved by choosing.
4. **Breakeven alpha** per model and book (short vol as-is book, each straddle rule), for each calendar year present (2023, 2024, 2025), and pooled over the inner and outer windows through the per-year rows. Definition, reused from EXP-187 (`engine/fills.py`, `breakeven_alpha(pnl_at_worst, pnl_at_best)`): the fraction of the bid-ask spread a fill must capture for the book's P&L to reach zero. The two endpoints are the SAME taken trades with every leg filled at alpha 0 (worst) and at alpha 1 (best), exit marks at that alpha too. Whole lots are held at the mid-mark lots, so the dollar P&L is linear in alpha and the two endpoints fix the line. Reading: 0.5 means break-even at the mid; below 0.5 the book is profitable at the mid; a book profitable at alpha 0 reads "profitable at alpha 0 (breakeven 0)", one that loses at alpha 1 reads "loses even at alpha 1". Stored as `pnl_dollars_a0` and `pnl_dollars_a1` in `decisions.parquet` and `decisions_inner.parquet` (taken rows). The cost is two more scoring passes per month and structure (a repriced score with no decision re-check); no simulation reruns. Not a hypothesis test and carries no interval.
5. **Accounts start at $200,000** (the user's real account size), not $100,000. The `margin.simulate` policy is otherwise Amendment 2's: cap 0.66 of marked equity, target share 0.25 of headroom, expensive first, secured strike x 100. The tables lead with the mid marks (headline) and then the harsh marks (reported only). Contract counts roughly double against the $100,000 tables, so returns on the new start are not comparable with earlier reports.
6. **Unchanged:** the roster, pairs, populations E and E_str, G_PROD, the synthetic T11 controls, the audit table and the other A6 slices. Rows in decisions without a mid column (an older run) fall back to the stored primary marks and the report says the harsh section is `not_testable`.

**Standard-tool check.** `engine.fills.breakeven_alpha` and `FillModel` are called, not copied; the new module only sums stored endpoint columns and formats the table.

## Amendment 8 (2026-11-30): widened study on v15 (DRAFT, not registrable)

**Post-hoc: the 2023-2025 results had been seen.** Rules are `guides/experiment_widening_design.md`; `spec.yaml` holds `windows`, a record of the approved limits (`widening`; no EXP-188 code reads it, the capture request enforces them) and the replaced text (`preregistered_original.pre_widening`). Changed: v15 replaces v14; pools from 2016 (except possibly G_PROD's gate pool, open question 1); inner 2016H2-2024, outer 2025; quarters 2016Q3-2025Q4; every full year is 2017-2025 (2016H2 is partial). Unchanged: pairs, G_PROD (2025 straddle only), the 2023-2024 synthetic T11 control, `preregistered_at` and registration refusals. The chain, W0a and W0b have not run. It adds one `amendments` entry, so it needs one new PLANNED row (the supervisor's).

### Open questions (user; block registration)

1. **G_PROD pool floor** (#3233). `size_pnl_gprod.month_decider` calls `pool_history` with its default floor, 2023-01-01; the widened pools start at 2016-01-01. (a) Keep 2023: no code, G_PROD's pool rule as registered, but H3 compares books on different floors. (b) Follow `windows.data_start`: one common support, as design section 2 says, but needs a small code slice before registration and can move G_PROD's 2025 picks. Not decided here; `pool.g_prod_pool_floor` is `TBD-user`.
2. **Late-printing labels** (#3219): fail or accept, decided from the W0b counts (`TBD-user` after W0b).

### To confirm before registration

- Design section 9 Q9 keeps v14's 12.5 plus 6 GB swap run cap. The capture `params.json` records a later user approval (2026-11-29): 24 GB RSS, no swap, for v15 run and report on the cloud box. Operational, not sealed.
- Design names generation 106. `capture_manifest.json` (2026-11-29) names generation 108, `snap_566ee073136116ed428dbd1b0d2cd49e` (re-copied for price history, per the capture notes). v15 binds the bounds child through the sealed plan.
- `params.json` approvals approve `metadata_limits`; its `metadata_limits_status` field still says pending.

### Missing check code

W0a counts chain keys only (tier-4 and crush-label counts: #3217). W0b has no v2-equality stage, so it exits 3 `incomplete` and cannot pass (#3219). Both must land first.

### Placeholders: chain

Run by the supervisor: `bash run_chain.sh` (capture tooling outside the repo). `$OUT` is its output directory. `$BR` is `python3 tools/bounded_run.py --heavy --max-rss-gb 6.5 --`; Python commands run from the pinned worktree. `config15.json` is the section 13 sources config: `catalog` and `store_root` under `$OUT/root`, `spec` `$OUT/spec.json`, `plan_ref` `$OUT/plan-ref.json`, `snapshot_id` and `production_hash` from the rows below, and `crush_snapshot_id` from the crush row.

| Quantity | Value | Command |
| --- | --- | --- |
| v15 snapshot id | TBD-from-chain | `cat $OUT/bounded_snapshot_id.txt` |
| `production_hash` | TBD-from-chain | `python3 -c 'import sys,sqlite3; from engine.v2.data.repository import Repository as R; from engine.v2.foundation import ArtifactStore as S; c=sqlite3.connect(f"file:{sys.argv[1]}/catalog.sqlite?mode=ro",uri=True); c.row_factory=sqlite3.Row; print(R(c,S(sys.argv[1]),pin_snapshots=True).resolve(sys.argv[2]).table_versions["tier4_forecasts"].manifest_hash)' $OUT/root $(cat $OUT/bounded_snapshot_id.txt)` |
| Crush snapshot id, coverage | TBD-from-chain | `cat $OUT/iv_target_snapshot_id.txt; jq . $OUT/iv_target_coverage.json` |
| Dropped tickers (limit 0.05) | TBD-from-chain | `jq '{dropped,dropped_fraction}' $OUT/manifest_dropped.json` |
| Retained events per year; 2025/2024 (floor 0.5) | TBD-from-chain | `jq .retained_by_year $OUT/plan_2010-01-01.json` |
| Event count, hash | TBD-from-chain | `wc -w < $OUT/event_ids.txt; cat $OUT/events_sha.txt` |
| History limits | TBD-from-chain | `jq . $OUT/history_limits.json` |
| Six `extra_refits` ids | TBD-from-chain | `jq . $OUT/extra_refits.json` |
| Plan, registration, seal, panel ids (`expected.json`) | TBD-from-chain | `cat $OUT/plan-ref.json; grep '^{' $OUT/seal.out \| tail -1`, then runbook "Before any run" item 1 |
| 2025 gate-inputs sha256 (gate fold stays pinned) | TBD-from-chain | `$BR python3 -m experiments.size_pnl_gate_fold inputs --year 2025 --admitted-events admitted_2025.json --out gate_inputs_2025.parquet && sha256sum gate_inputs_2025.parquet` (the supervisor writes `admitted_2025.json`: the v15 sources' admitted 2025 ids) |

### Placeholders: W0a

`$BR python3 -m experiments.widen_coverage --sources-config config15.json --out coverage.json`, then `jq '.years, .years_below_floor' coverage.json`. A year under 0.45 chain share goes to the user.

| Year | Admitted events | Chain share | Plus tier-4 (#3217) | Plus crush label (#3217) |
| --- | --- | --- | --- | --- |
| 2016 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2017 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2018 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2019 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2020 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2021 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2022 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2023 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2024 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |
| 2025 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a |

### Placeholders: W0b

`$BR python3 -m experiments.tier4_oos_check --catalog $OUT/root/catalog.sqlite --store-root $OUT/root --snapshot-id $(cat $OUT/bounded_snapshot_id.txt) --out $OUT/tier4_oos.json`, then `jq '{status, failure, row_checks, refit: ((.refit // {}) | map_values({mismatches, failed_years, late_labels_by_year, max_abs_diff: ([.folds[].max_abs_diff] | max)}))}' $OUT/tier4_oos.json`.

| Quantity | `pred_abs_move` | `pred_iv_crush_30` |
| --- | --- | --- |
| Status, v2 equality (one receipt) | TBD-from-W0b | TBD-from-W0b |
| Row-check failed years | TBD-from-W0b | TBD-from-W0b |
| Refit mismatches, largest difference, failed years | TBD-from-W0b | TBD-from-W0b |
| Late-label train rows and events, per year (min, max) | TBD-from-W0b | TBD-from-W0b |

W0b must pass before the PLANNED row. A failure goes to the user.
