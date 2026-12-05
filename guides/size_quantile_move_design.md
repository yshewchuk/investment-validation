# Per-event quantile model of the earnings move (design, EXP-190)

**Status: design; code lands slice by slice** (section 11). Experiment **EXP-190** (user, 2026-11-25; Q1 re-checks the ledger id). This revision supersedes PR #2869. **Part 1** (sections 1-5, failure semantics in 7) is the model and Stage A, which does no trading. **Part 2** (section 6) is Stage B: fills, trading arms and success rule. **[D1]**-style tags point to section 10.

## 1. Question and evidence

Can one model give each event a usable distribution of |move|, sharper than production's, and does that help trading decisions?

**Motivation** (EXP-188 full7, mid marks, 2024-2025; **supervisor-measured, not re-derived here**):

- SIZE point models sit at different percentiles of actual |move| (E-log about p43, M3 about p47.5, production M0 about p53), though forecasts correlate 0.95-0.975 and v14 pinball and coverage are nearly identical across candidates.
- Centre-peaked short vol earned more with a low forecast (E-log best both years); the TWIN pair earned more with an accurate median.
- Straddles favoured high forecasts (weak: 2025 only, `G_PROD` not production-faithful).

Reading: each strategy wants a different point of the distribution.

**Disclosure.** 2024-2025 results shaped this design, and 2023 appeared in EXP-188 inner diagnostics. **No period is blind.** The quantile model has not been run; independent confirmation is only the forward period after the data end, not read here.

## 2. What is different from earlier work

| Prior work | Found | Difference here |
| --- | --- | --- |
| EXP-112, EXP-115 | Residual pools by forecast decile, now `ResidualPool` (10 buckets): 80% coverage 0.7276 to 0.7934; no established trade effect | The bar. Its width varies only with forecast level |
| EXP-114 | Quantile regression of the **residual** had the worst conditioned coverage (0.7516); `sigma_model_oof` had the best CRPS but lost on coverage | Quantiles of the **move**, causally calibrated; scale returns as arm S |
| EXP-173 | Surface-conditioned scale lowered 80% coverage (0.7932 to 0.7748) | Quantile fits, not a rescaled residual |
| `experiments/SUPER_SIZE/STAGE2_DESIGN.md` §3 | HGB q = 0.1/0.5/0.9, no crossing repair; never run | 7 monotone levels |

New: output judged on **conditional** sharpness (information beyond forecast level).

## 3. Constraints

Two sealed closures must hash unchanged (Q1 tests both against its merge base):

- **A, v14 panel:** `source_closure(root, ["experiments/size_panel.py"])`.
- **B, v14 search:** `source_closure(root, ["experiments/size_search.py", "experiments/magnitude_search_worker.py"])` plus the `engine/models/registry.json` hash, as `experiments/size_search_binding._source_files()` builds it.

Neither imports a new module; `engine/fills.py` and `engine/structures.py` do not change; no EXP-188 or EXP-189 file or spec changes. New code lives in `experiments/size_quantile_*` and one `EXP-190_*` directory (the shared fill module is `experiments/fair_value_*`). Nothing enters `STRUCTURES`, the registry or the board. No holdout reads: shared population admission first, labels by admitted event key only. `--no-ledger` for non-recorded runs. One heavy job at a time, under `bounded_run`.

## 4. Target, model, calibration

**Target.** `y = abs_move` (percent points), lead 1. Quantiles **p10, p25, p40, p50, p60, p75, p90** [D1]. No separate mean model. Production's point forecast M0 is **not** a quantile-model feature; it feeds part 2's selection models.

**Data and features** [D2]. The sealed v14 SIZE panel, with the **full v14 feature set**: the `HMOSXLP` dictionary (the largest: `HMOSX`, its quote indicator, and the derived `log1p` and product columns from `engine.v2.research.derived_features`, imported unchanged). The dictionary hash binds to the sealed v14 plan. Row masks are v14's; missing feature values stay NaN, handled natively as in v14's HGB cells. Sealed records are read by content hash (EXP-188 design §13), never through `read_search_plan`, `prepare_plan` or `verify_installation`. A training row needs its label **available before the fold's cutoff** (data dates, never `computed_at`). Nothing is rebuilt.

**Walk-forward range.** Annual folds, refit once per year (each level and configuration) [D4]. Part 2's selection models need earlier out-of-sample quantiles, so the walk-forward runs from **Y0 through 2025**. Y0 is the earliest year such that in every year Y0..2025 at least 30% of admitted panel events have stored entry and exit option chains (A1d; was 45%), and the panel holds at least 3 earlier calendar years of training rows (both thresholds judgement values). **Disclosure:** `chain_share_min` lowered from 0.50 (a judgement value set before coverage was counted) to 0.45 by the user on 2026-11-27, before registration, after the Y0 coverage count (2023 at 47.7%). No outcome or score was read. The gap is a capture-scope limit: ORATS holds 47 of 50 sampled missing chains, and a chain backfill is planned separately. **Second disclosure (A1d, post-hoc):** the user lowered it to **0.30** on 2026-11-30 (#3410), **after Stage A's original and amended results were seen**. With Y0 = 2023 the 2023 N1/N2 fit had no rows; fill vols (v4 `smvVol`) are zero until mid-2020, so 2021 is the earliest usable Y0. Stored chain shares: 2019 0.319, 2020 0.286, 2021 0.330, 2022 0.312, 2023 0.477. 0.30 was chosen to give **Y0 = 2021** (any threshold in (0.286, 0.312] does). The walk-forward and Stage B pricing start in 2021; the 2023 N1/N2 fit trains on 2021-2022 rows (burn-in sufficiency unmeasured). **Gate periods stay 2023H2-2025**. **User, 2026-11-26:** a year counts only with at least one label `training_labels` qualifies (after v14's label-end cutoff and embargo; these reads are allowed before registration). A year whose `annual_folds` raises `POPULATION_COLLAPSED` fails the test without refusing the report; no qualifying Y0 refuses `y0_none`: no fits, no report. **No range is claimed here:** the supervisor is checking chain coverage, and Q2 prints per-year counts and Y0 before any fit. Sealed v14 folds serve 2023-2025; this experiment builds earlier annual folds from sealed panel rows, and Q2 refuses unless its rule reproduces the sealed 2023-2025 training ids. The feature set and the grid values used 2023-2024 (section 5, periods used for selection), so folds through 2024 have causal fits but non-blind design choices; no period is blind (section 1).

**Primary arms** [D3, D7]: one `HistGradientBoostingRegressor(loss="quantile", quantile=q)` per level and fold. **Q** (causally calibrated) and **Q_raw** (uncalibrated) are **both eligible** in Stage A and both carry into Stage B.

**Arm S** (reported; cannot pass; details user, 2026-11-26): median plus scale. Both HGBs use the configuration the grid below chooses for year Y; S runs no selection of its own. An `absolute_error` HGB gives the median. A second, also `absolute_error` (a conditional **median** scale), fits `|y - median|` on **out-of-fold** residuals from year-blocked expanding folds inside the training rows: every training-row year that has an earlier training row gets out-of-fold predictions, from a fit trained only on labels available before that year. Scale is floored, `max(scale, 0.5)`, both when standardising and in `q`; the report MUST print, per year, the share of events where this floor binds (section 4's binding-share report). `z_q` comes from S's own earlier **out-of-sample** standardised residuals (`(y - median)` over the floored scale), labels available before the cutoff, the start of month m: trailing 12 months, refreshed monthly (same as Q), at least 500 events, else unscored (`scale_burn_in`); Y0 is unscored. Raw `q = median + scale * z_q`; it is scored after sort and floor at 0, and the crossing rate reads raw.

**Grid** [D5]: v14's HGB grid, model parameters only (quantile loss replaces the loss axis): `max_leaf_nodes` {7, 15} x `min_samples_leaf` {300, 1000}, with `learning_rate` 0.03, `l2_regularization` 10, `max_iter` 3000 and v14's early stopping (`validation_fraction` 0.1, `n_iter_no_change` 10, `tol` 1e-7, seed 0). Its random split stays inside the training rows, so no later data enters. Q1 refuses if the sealed v14 plan's values differ. This is **4 configurations**, the whole grid, so nothing is trimmed: **28 fits per year** (7 levels x 4), 224 if Y0 were 2018; arm S adds its own. **One configuration is shared by all levels**: for year Y, the lowest event-weighted mean 7-level pinball of raw sorted outputs over out-of-sample years Y0..Y-1, counting only labels available before Y's cutoff. Y0 uses leaves 7, leaf 300. Ties: fewer leaves, then larger leaf. The Q6 smoke measures fit time before the full run.

**Non-crossing** [D6]: sort the seven outputs per event (this never raises an event's summed pinball loss). Q_raw is the sorted output floored at 0.

**Causal conformal calibration** (Q; details user, 2026-11-26). For month m, the pool is out-of-sample events **dated** in the 12 months before m begins whose labels were available before m began; at least 500, else unscored (`calibration_burn_in`). Each pool event keeps the prediction of its **own year's chosen configuration** (what was actually forecast). Errors are **signed**, `y - qhat_q`, on **sorted, unfloored** predictions (never floored first). `delta_q` is their empirical q-quantile (numpy's default linear method, as everywhere here; no coverage guarantee). Add `delta_q` to the unfloored `qhat_q`, sort again, then floor at 0.

**Full distribution** [D8], per arm from its own predictions: inverse CDF linear between knots. Tails (user, 2026-11-26; kept simple and directional, not optimised) draw on a pool **fixed at the start of each month** (the calibration pool's events rule: dated in the prior 12 months, labels available before the month began). `quantile` is numpy linear; a jump at the knots is allowed.

- Above 0.9: over donors with `y > q90`, `d = (y - q90)/max(q90 - q50, 0.5)`; `Q(u) = q90 + s_hi * quantile(d, (u - 0.9)/0.1)`.
- Below 0.1: over donors with `y < q10`, `d = (y - q10)/max(q50 - q10, 0.5)`; `Q(u) = max(0, q10 + s_lo * quantile(d, u/0.1))`.

The event's own widths are `s_hi = max(q90 - q50, 0.5)` and `s_lo = max(q50 - q10, 0.5)`. Under **30** donors in a tail (`tail_pool_thin`; user, 2026-11-26, was 50 and whole-event), the event leaves that arm's **CRPS only**: it stays scored on every other metric and rule, `L`'s history included, and the report counts these exclusions per arm and year. The 0.5-point floor is a **user decision** (2026-11-26: "keep 0.5 floor and report"): the report **MUST** print, per arm and year, the share of events where the 0.5 floor binds, for the event width and for the donor normalisation; for arm S it also prints the scale-floor share above.

**Zero median.** Quantiles flooring to 0 are valid output, but a ratio over `q50` (`W / q50`; part 2's band ratios) is **undetermined** when `q50 <= 1e-9`: counted `zero_median`, never 0/0.

**Constants.** The 500-event minima (calibration, S's `z_q`, `L`, B2's donors), the 30-donor tail minimum and `L`'s `min(20, n // 100)` bins are **pre-registered judgement values**: no derivation or study supports them, and they were fixed before any quantile-model run.

**Tool check.** scikit-learn and numpy suffice; no conformal library. `size_pnl_contrast` bootstraps are reused.

## 5. Stage A: distribution skill (no trading)

**Baselines**, reduced to the same seven levels:

| Id | Baseline | Construction |
| --- | --- | --- |
| **B0 (the bar)** [D9] | production forecast + `ResidualPool` | stored tier-4 `pred_abs_move`; full-history pool, strictly earlier, **eligible donors only** (below); quantiles of `max(f + err_move, 0)` over the exact rows `draw` samples: the bucket, or the whole earlier pool when the bucket is under `MIN_POOL`; a refused draw is unscored |
| B1 | M0 with the v14 band | `size_distribution.v1` residual-ratio band, `max(f, 0.05) * Q_q(y / max(pool_f, 0.05))`, re-implemented with a parity test at shared levels. Monthly M0 donor pool, labels before the month, full history; **user decision (2026-11-26):** the v14 bucket rule: v14 quintile buckets of the forecast with the 20-row floor, below which the event is unscored (`pool_too_small`) |
| B2 | option-implied | panel `implied_move` times trailing earlier quantiles of `y / implied_move`: trailing 12 months, at least 500 donors, anchored at month start with labels before it. Donors with null, zero, negative or non-finite `implied_move` are dropped and counted; the event abstains if its own is invalid (user, 2026-11-26). An implied centre with a historical shape, **not** a chain-implied density |
| **B3** [D2] | best v14 point model + its own pool | sealed lead-1 predictions of **M3, the v14 MAE winner** (EXP-188 design §3); B0's construction on M3's own strictly earlier residuals, which start in 2023, same donor rule |

**B0/B3 donor eligibility** (user, 2026-11-27; Stage A). The native pool cuts donors by **event date** only, so in replay it holds outcomes not yet known at the lead-1 decision (an after-close donor dated D-1 for an after-close target on D; D-1 donors for a before-open target). A donor now counts only if its label's `available_as_of_date` (measured close + 1 day) is **on or before the target's lead-1 decision date**, the `source_session_ceiling` of its sealed horizon-1 forecast. Data dates only. The filter comes before the pool is formed (bucket edges, `MIN_POOL` fallback and sampled rows); a pool then too small is the same refused draw. It lives in new EXP-190 code (Q4c). `experiments/size_pnl_pool.py`, `engine/pnl_sim.py` and EXP-188/189 files do not change, so EXP-189's replay is unchanged. So B0 is no longer the native replay pool. The size of the removed look-ahead is not measured. Built (Q4c, #3094).

**Why M3.** MAE is twice the p50 pinball loss, so the MAE winner has the best inner median pinball. If M3 does not use `HMOSXLP`, B3 is the lowest inner-MAE `HMOSXLP` candidate with stored predictions; a missing year is `not_testable`. I did not read the v14 report; Q1 resolves the id from the sealed selection record and prints M3's inner pinball and coverage beside it. M3 was selected on 2023-2024, so B3 is optimistic there. **B3 minus B0** shows what the better point model gains; **Q minus B3** what the distribution model adds. Neither is pure: B3's loss differs and its pool is shorter than B0's.

**Population.** Events where the judged arm and B0 both have output, drops counted by reason and year; B1-B3 on common subsets. Periods: **2023H2, 2024, 2025**; ten quarters.

**Metrics** per period, quarter and pooled, per arm: pinball per level and mean; coverage of p25-p75 and p10-p90 (inclusive) and of each level; full-distribution CRPS; raw **crossing rate**; median width `q75 - q25`; MAE of p50 beside M0's and M3's.

**"More accurate" means lower mean pinball (quantile) loss** [D10], averaged over the seven levels and events. In plain words: each level is charged for how far the actual move lands from it, with the two sides weighted so that a p90 pays more for being too low than too high; a smaller average means the seven numbers sit closer to where moves really fall.

**Conditional tests.** Cells are quarter x B0's bucket index, holding B0's forecast level nearly fixed. `W = q75 - q25`, `e = |y - q50|`. The arm's `q50` still varies in a cell, so ranks of `W` and `e` are each residualised linearly on the rank of `q50`. Cells under 30 events or with constant `e` are skipped and counted. A `W` residual that is zero (within 1e-9) scores correlation 0 and tercile difference 0.

- Correlation of the residuals (partial Spearman) within cells, event-weighted, ticker bootstrap; B0's value beside it (not yet computed; its construction, #3042 item 2, is unrecorded; raw rows keep B0's quantiles, and it gates nothing).
- `W`-residual terciles within cells, pooled by period: mean `e`, realised interquartile range of `y` and both coverages.
- Reported only: the same with `W / q50`, and unconditional width terciles.

**Level-only width L (issue #2871).** That residualisation removes only a monotone `q50` effect, so a non-monotone function of `q50` could pass on level alone. For each month, from the arm's own out-of-sample `(q50, y)` pairs with labels available before it (expanding, at least 500), cut earlier `q50` into `min(20, n // 100)` equal-count bins. `L` for an event is p75 minus p25 of earlier `y` in its `q50` bin (outside the edges: the end bin). `L` knows nothing but level. It goes through **the same tests**, on the same events and cells as `W`. Under 500: the event leaves both comparisons (`level_width_burn_in`). Limit: a smooth level function finer than the bins could still edge past `L`.

**Pre-registered pass rule** [D10], applied separately to Q and Q_raw. All of:

1. **Accuracy:** the arm's mean pinball is below B0's in each period and in at least 8 of 10 quarters; for the per-event difference, arm minus B0, the 90% percentile bootstrap intervals by quarter **and** by ticker (10,000 resamples, fixed seed) lie below 0.
2. **Conditional sharpness:** in each period `W`'s partial Spearman is positive **and exceeds L's**, and `W`'s wide-minus-narrow tercile difference in mean `e` is positive **and exceeds L's**. Pooled over periods, the ticker interval for `W`'s Spearman, and that for `W`'s minus `L`'s, both lie above 0.
3. **Calibration guard:** for each band, `|coverage - nominal|` is no worse than B0's in at least 5 of 10 quarters.

No magnitude cutoff; quarter counts are mine. B1-B3 and S get the same tables; a pooled pinball loss to B1, B2 or B3 is flagged in the headline, not gated, each on its own common subset (scored by the arm, B0 and that baseline; #3042 item 1, owner default, user 2026-11-26).

**Verdict.** Stage A passes if **Q or Q_raw** passes. **Both arms then enter Stage B; only a passing arm can decide there** (6.1; user, 2026-11-27). **Multiplicity:** two eligible arms give two tries, uncorrected (they are highly correlated). Otherwise Stage B is not run. With no passing arm, Stage A is `not_passed` (`not_testable` stays for a Q_raw fit failure), arms labelled and reasons listed (#3042 item 4); the report does not store `stage_b_arms` (owner defaults, user 2026-11-26). The merged `stage_a_verdict` logs and returns passing arms as `stage_b_arms`: read that as the **deciding** arms.

**Anchor disclosure** (user, 2026-11-27: disclosed, not fixed). Calibration, tail, `L`, S's `z_q`, B1 and B2 pools are cut at the start of the event's month, not at each decision date, so an event decided before its month anchor can use labels not available at that decision. Annual folds are cut at the earlier of 1 January and every evaluation forecast's `source_session_ceiling`: yearly fits (`Q_raw`'s seven quantiles) have no such gap; Q's calibration and all tails do. B0 and B3 residual pools are cut at the decision date (below the table), so the two sides are not cut alike; for those events this can favour the judged arm.

**Periods used for selection** (the report repeats this) [D15]: the grid choice for year Y uses years before Y; B3's identity, the feature set and the grid values used 2023-2024; **the Stage A gate, which decides whether Stage B runs, uses 2023H2, 2024 and 2025.** **No feature set, grid value, configuration or baseline identity was selected by scoring 2025** (its monthly calibration, tail and L pools use earlier 2025 labels, causally). **It is not a clean test or holdout:** the Stage A gate reads it (Stage B scores 2025 only after a pass that read 2025 outcomes, which can flatter its 2025 result), and 2025 results shaped the design, EXP-188's and EXP-189's among them. Baselines here are B0-B3; Stage B's control arm E was recommended after its 2025 results were seen. Only the forward period after the data end is independent.

**Settlements 1-9** (supervisor-recommended on PR #2896, Q5a; **the user accepted them as proposed on 2026-11-25**; item 4 also records the user's two scored-share decisions). The user confirmed on 2026-11-26 that the acceptance covers the text as written here.

1. **Spearman bootstrap.** In a used cell with `n` events and rank residuals `rW`, `re`, each event gets `n * rW * re / sqrt(sum(rW^2) * sum(re^2))` (0 in a zero-`W` cell; `L` alike). Their mean is the event-weighted cell correlation. The `size_pnl_contrast` ticker bootstrap runs on them, and on their per-event difference for `W` minus `L`; ranks and residuals stay fixed across resamples. The seed is a parameter, default 188.
2. **Tercile difference** is taken inside each cell (top minus bottom tercile mean `e`) and weighted by cell event count; a zero-residual cell counts as 0. Events are ordered by residual, ties by event id, and split with `np.array_split`. The pooled-event tercile table is report only.
3. **Level-width burn-in** removes an event only from the conditional tests (`W`, `L` and B0's comparison value); it stays in accuracy and coverage.
4. **Minimum scored share: settled by the user 2026-11-25** (closes that point of #2879). `min_scored_share = 0.80` (the default), applied per period and per arm. **Denominator, settled by the user 2026-11-25** (option A of #2919): the share is measured against **all admitted events in the period** (shared population admission). The numerator counts admitted events scored by **both the arm and B0**, so gaps from either side count against it. Below the floor the arm is `not_testable`, reason `scored_share_below_floor`; the share is always reported. An admitted in-period event with no qualified label counts in the denominator but is never paired or scored (user, 2026-11-26, option B), counted per year. User's reason: known input discrepancies may leave some events unscored, and 80% is still solid. Q5b implements it.
5. **Missing data.** A period with no paired event or no usable cell, or a bootstrap with fewer than two groups, makes that arm `not_testable`. A missing quarter does not count towards a quarter requirement, which stays "of 10".
6. **Zero `e` residual.** A cell where `e` varies but its residual is all zero (the correlation would be 0/0) is skipped for both `W` and `L`, under its own count.
7. **`L` bins with tied `q50`.** Edges are numpy linear-method quantiles with duplicates removed; a value on an edge goes to the lower bin, for earlier and current events alike. **Added by the Q5a owner to the supervisor's recommendations, and part of the accepted item:** if ties leave the event's bin with no earlier `y`, the event has no `L` (`level_width_empty_bin`) and is treated as in item 3.
8. **CRPS** uses the section 4 tail rule for every arm. Tails are built upstream: the metric takes each event's piecewise-linear quantile function as `(u, x)` points and integrates it exactly.
9. **Crossing rate** is the share of events where any neighbouring pair of raw quantiles is strictly out of order. For Q too, raw means the unsorted fit outputs (user, 2026-11-26).

## 6. Stage B: trading (part 2; runs only if Stage A passes)

Rules marked "mine" are judgement calls for the user's review.

### 6.1 Sources, machinery, fills

- **Sources.** `s` is Q (calibrated) or Q_raw (uncalibrated), each with its own tails; an arm suffixed `_s` uses only `s`. **Both run whenever Stage A passes** (user, 2026-11-27), each labelled with its own Stage A verdict. A passing source is **deciding**. The other is **informational only**: its results (candidates and their controls) are reported, labelled informational, and never count toward Stage B's success verdict or any adoption. EQ runs only for a source that itself passed (section 10). A source with no quantiles (Q after a calibration failure) has no results to report.
- **Machinery.** EXP-188's production-exact rules as a library (its design section 18: strikes through `price_structure`, no zero-floor drop, entry and exit sessions, spread and market-cap terms, per-arm trailing cutoffs, exit rungs). No `size_pnl_*` or `size_width_*` file changes. The draw key is `event_id`, shared by all arms.
- **Superseded by A1b (section 12):** wherever this section says F, `debit_F` or `proceeds_F` decides something, read model A, accounts included.
- **Fill model F** (`guides/fair_value_fill_design.md`) is primary for **selection and scoring**: `debit_F` is the entry cost in `exp_pnl_sim`, in E's and EQ's `k` choice, in lots and in accounts; `debit_F` and `proceeds_F` give every deciding P&L and the selection-model target. The simulated exit inside `exp_pnl_sim` is unchanged (European, zero-rate, no concession). The spec pins the F design and its `fvf_id`, with carry and dividends (slice F7, merged).
- **Mid and harsh** are reported on the same F-selected taken set, from existing code: mid is `FillModel(0.5)`, harsh is every leg at alpha 0, entry and exit. F's three sensitivities (unknown liquidity 0, unknown 1, mid-floored; F design section 5) are reported per trade and per family account. None decides or breaks a tie.
- **Guard and statuses** (mine, as EXP-189 Amendment 1 A1.4 proposes in PR #2925): after geometry resolves (a quote that fails resolution is already undetermined, 6.2), a leg that is not `ok` or an F guard failure is a counted **non-trade** for that arm (`f_<status or guard reason>`). It has no score and stays out of cutoff history; the event stays. This is how F's "same skip" applies here: statuses and guard depend only on the resolved legs and entry-date inputs, so every arm, control and view resolving the same legs gets the same result; arms with other legs may differ. A passing guard has `debit_mid` and `debit_fair` above `MIN_MEANINGFUL_COST` and `debit_F >= debit_fair`, so a non-positive `debit_F` is an `f_not_a_debit` non-trade, never a training row.
- **Conservative exit.** An `unpriceable` exit leg, or exit rung 3, marks the structure at its worst-case payoff (EXP-188 design section 6: zero for the straddle, the defined-risk floor for put structures), labelled `exit_unquoted_worst_case`. F's `exit_fair_mid` rule applies. Negative `proceeds_F` is kept and flagged, not floored (mine). A held trade never leaves.

### 6.2 Universe, gate, populations

A **candidate** is (event, structure), or an event for the straddle. Short vol (seven put-side structures; families: **centre-peaked** CND-PS, BFLY-P, BFLY-P5, RAMP7, CTR5; **twin** TWIN-P, TWIN-P5): market cap >= $10B and mean relative spread <= 25% on stored quotes, as production. Straddle: STR-THRU long legs, EXP-188 Amendment 5's universe (market cap >= $1B, `BAD_QUOTE` refused at mid cost, no spread term). No call-side short leg.

Unless stated, an arm **takes** a candidate when its score (`exp_pnl_sim` on `debit_F`; N1 and N2: predicted return; ST and ST0: `P`) is at or above `trailing_cutoff` (6 months strictly before the month, top 20%, at least 100 scores) over **that arm's own** earlier universe scores, per structure.

A row is **determined** for an arm when it has a decision or a counted non-trade (width declined, `ladder_too_coarse`, F status or guard, outside the universe, take rule not met). A fact the arm's rule needs but lacks makes it **undetermined, never "no"**: forecast, quantiles, pool, cutoff history, market cap, spread, implied move (ST, ST0), or, at geometry resolution (before F), an absent strike or unusable entry quote. Each candidate arm has **one paired population**: the rows determined by it and all its controls. Its account and theirs walk only those rows; drops are counted by arm, reason and year. The determined share of admitted candidates is reported, not gated.

### 6.3 Controls and arms

| Id | Role | Strike width | Entry simulation or rule |
| --- | --- | --- | --- |
| **P0** | control: production | `forecast_params(name, M0)` at the pinned commit | `exp_pnl_sim` with M0 and the full-history `ResidualPool` (section 5's donor eligibility, A1c) |
| **E** | second control [D11] | per event and structure, the feasible grid `k` maximising `exp_pnl_sim` | EXP-189 arm E with its own pool rule, M0 |
| W_s | candidate | `forecast_params(name, Q_s(tau))` | M0 and P0's pool, on the new geometry |
| LW_s | control for W_s | `forecast_params(name, kappa * M0)` | as W_s |
| D_s | candidate | production | `exp_pnl_sim` with `QuantilePool_s` |
| WD_s, LWD_s | candidate, its control | as W_s, LW_s | `QuantilePool_s` |
| **TF_s** (twin filter; the first draft called it "F") | candidate | production | P0 takes it **and** `R = (q75 - q25)/q50` from `s` is at or below its trailing median [D13] |
| **EQ_s** (arm EQ) | candidate | E's grid, chosen with `QuantilePool_s` | section 10 |
| **N1_s** | candidate | production | selection model with quantile features (6.5) |
| N2_s | control for N1_s | production | the same model without them |
| **ST_s** | candidate | straddle | take on the probability that the move beats the implied move (6.6) |
| ST0 | control for ST_s | straddle | the same rule from B0 |

**E** is recomputed in this run. The spec pins EXP-189's design, every merged amendment (Amendments 1 and 2, re-pinned by A1c) and modules. Whatever fill that version uses, Stage B scores E under F, with the F guard a feasibility condition. E and EQ keep EXP-189's grid, ties, feasibility and no-feasible-`k` rule (choose among feasible widths; none: non-trade), own-score selection, funding and account rules. The "buildability fallback" section 10 names adds **no retry** (user, 2026-11-27): only buildable grid widths; if none, no trade.

**`QuantilePool_s`** exposes the two methods the simulators call, `draw` and `before`. `draw` calls the wrapped pool's `draw` (same M0 forecast, count and random stream), takes each drawn `err_move`'s rank `u = (rank + 0.5)/n` among the draws (ties in draw order; an empty draw passes through) and returns `Qinv_event(u) - forecast`, so the simulated move is the event's own quantile at `u`. `err_crush` is unchanged, keeping the historic move/crush rank dependence [D12]. D, WD and LWD wrap P0's pool; EQ wraps E's. `pnl_sim.expected_pnl` is unmodified; the fast path must match it within 1e-9 or the run aborts.

**LW** isolates the level effect of a different sizing number: `kappa` is the median `Q_s(tau)/M0` over the prior 12 months, strictly earlier events with `M0 > 0`, at least 100. **TF**'s median uses the same 6-month, 100-value window over one `R` per universe event; TF takes at or below it. The determined P0-taken rows **above** it are printed, not tested; event, `R`, median and P0's decision are stored raw. `q50 <= 1e-9` is `zero_median`.

### 6.4 Width quantile, walk-forward [D14]

One `tau` per family and source, from **{p10, p25, p40, p50, p60, p75}**. The objective (mine) is W_s's **family account** (6.8) return at F over the selection window, using only trades that also exit before the scored year: **2024** uses the best on 2023H2; **2025** the best on 2023H2-2024. All six are compared on rows determined at every `tau`. Ties: nearest p50, then smaller. A `tau` with fewer than 100 taken trades (mine) in the window is not eligible; with none eligible, p50. **2023H2** has no earlier window in this rule and uses **p50 for both families** (mine; no result chose it), labelled `tau_default`; the first draft's fixed 0.40 came from 2024-2025 observations and is dropped.

**The 2025 window compounds its two periods** (user, 2026-11-27): objective `(1 + r_2023H2)(1 + r_2024) - 1`, each `r` the return of that period's own fresh account (6.8). A trade belongs to its event date's period and must exit before 2025. A period with no trades returns 0. If either `1 + r <= 0`, the objective is -1. The 100-trade minimum (over the whole window) and the tie rules are unchanged. **Disclosed:** compounding ignores capital tied up across the period boundary and whole-contract re-rounding on the new balance (the user judged this small). Each `tau` is a complete arm: its cutoff history is its own scores over every earlier month, whatever `tau` the walk-forward used then; the walk-forward arm takes each period's decisions from that period's `tau`. LW, WD and LWD reuse W's choice (mine). **Every quantile is printed for every year** (W, LW, WD, LWD; both sources and families): returns, trades, declines and the chosen `tau`.

### 6.5 Selection models N1, N2 and trade-everything pricing

**Trade-everything pricing [N3].** Before any selection fit, entry and exit are priced under F (mid and harsh beside it) for **every** universe candidate at production widths, whatever any gate says, from Y0 [N4]. Each other geometry (W and LW at each `tau`, E, EQ) and every straddle is priced alike. The report gives **"trade every event" results per geometry** and year: candidates, non-trades by reason, mean return per trade at F, mid and harsh, and flat-dollar P&L (`CAPITAL_PER_TRADE` whole lots at `debit_F`). P0, D, TF, N1 and N2 share one geometry, so one line. Exits sit in a separate table whose reader releases a row to a fit or choice only if its exit date is before that fold's or period's cutoff.

**Model [N1].** One HGB per **family** per source: centre-peaked and twin, the family's structures pooled with a categorical structure id. **Target:** the candidate's return on debit under F, `(proceeds_F - debit_F)/debit_F`, conservative exits included, unclipped; `squared_error`, since the gate ranks expected return (mine). Non-trades are not training rows.

| Block | Features |
| --- | --- |
| Both N1 and N2 | structure id; M0's forecast [D1]; `implied_move`; M0 / `implied_move`; `debit_F / spot` (entry cost); breakevens: the distance from spot, as a share of spot, of the nearest and farthest expiry prices where the resolved structure's payoff equals `debit_F` (none: NaN) |
| **N1 only** | the seven quantiles of `s`; each over `implied_move`; band-width ratios `(q75 - q25)/q50` and `(q90 - q10)/q50` [D13] |

A missing `implied_move` or breakeven, or a zero denominator (including `zero_median`), leaves only that feature NaN; the row stays. **Quantile features are out-of-sample only:** an event in year Y takes the walk-forward output of the Y fold (Q's calibration uses earlier labels), never an in-sample fit. A row without `s` output is in neither model, so **N2_s trains and scores on exactly N1_s's rows**.

**Windows.** One fit per year, on all rows from Y0 whose exit date is before 1 January of that year (expanding; mine), from 2023 through 2025; 2023 predictions give 2023H2 its cutoff history. **One fixed configuration, no tuning** (mine): `max_leaf_nodes` 7, `min_samples_leaf` 300, `learning_rate` 0.03, `l2_regularization` 10, `max_iter` 300, early stopping off (a random split would separate one event's structures), seed 0. Under 1,000 training rows for a family: that year is undetermined (`selection_burn_in`).

**Rule.** Take when the predicted return is in the top 20% of that model's own trailing predictions (6.2's window, per structure) and the universe terms hold. A cutoff window can mix two annual fits. **N1 minus N2** is the value of the distribution for selection, reported per family and year.

### 6.6 Straddle: does the move beat the implied move

This is the real straddle test, moved from EXP-188 (user, 2026-11-25). For each event, `P = Pr(|move| > implied_move)` is read from the event's **full distribution** (section 4: knots and tails) as one minus the largest `u` whose inverse CDF is at or below `implied_move` (none: 1). **ST_s** takes the straddle when `P` is in the top 20% of its own trailing universe values (6.2's window). **ST0** is the same rule on B0's distribution, built as for CRPS (section 5, settlement 8) from B0's own earlier predictions, so only the distribution differs. `implied_move` is the panel's, in percent points; missing or non-positive is undetermined.

Reported for ST_s and ST0 on shared events, by year (descriptive; the account rule decides): the frequency of `y > implied_move` by fifth of `P`; the Brier score of `P` beside that of the earlier base rate; mean F return of taken, untaken and all straddles. E has no straddle form. `G_PROD`, where its EXP-188 artifacts bind, is re-scored under F for 2025 and labelled "not production-faithful"; otherwise `not_available`.

### 6.7 Outputs

By arm, structure, family and year: candidates, determined share, trades, declines by reason, mean P&L per candidate and per trade at F, mid and harsh, F sensitivities, breakeven alpha and accounts. Quarter and ticker bootstraps (`size_pnl_contrast`, 10,000 resamples, 90% intervals, seed 188) of each candidate minus each control in per-candidate return are reported, not gated. Also F's diagnostics, the 6.4 table, N1 minus N2, **EQ minus E** and 6.6. F's entry-date coverage prints **before any outcome is read**.

### 6.8 Accounts

The EXP-188 / EXP-189 policy: **$200,000 cash-secured**; EXP-134's `margin.simulate` unchanged through the existing account module: cap 0.66 of current equity, `target_share` 0.25, expensive first, every short put secured at strike x 100; a straddle secured at its debit x 100. Entry cost `debit_F`, exit value `proceeds_F`. Accounts: each structure; centre-peaked five; twin pair; all seven (reported); straddle. Verdicts use the **family** account (centre-peaked, twin or straddle). Each period (2023H2, 2024, 2025) starts a fresh account. Mid and harsh accounts walk the same taken set at their own costs. Slice W2 must pass each view's own entry cost and exit value: the existing `simulate_account` mid mark swaps only exit values. The policy is passed explicitly (module defaults unused) and the pinned code's behaviour governs: equity is cash plus open positions at cost; contracts are the floor of `min(max(target_share x headroom / secured, 1), headroom / secured)`, so `target_share` is an aim; under 1 is unfunded, no substitute; the cap limits secured cash only.

**Breakeven alpha** reprices the arm's F-selected taken set on the alpha ladder {0, 0.25, 0.5, 0.75, 1}, entry and exit, with `engine.evaluate.breakeven_alpha_from_sweep`. It needs at least two finite points. A None result reads 0.0 if every finite point is positive and 1.0 if every one is negative; fewer than two finite points, or any other None, is uncomputable (`not_testable`). It tests that set's fill robustness, not its F return. At a high alpha a repriced debit can be non-positive; that trade leaves that alpha's mean, counted.

### 6.9 Success rule and multiplicity [D15]

W, D, WD, N1 and EQ are judged per family; TF on twin; ST on straddle. LW, LWD, N2, ST0, P0 and E are never candidates.

| Candidate | Controls it must beat |
| --- | --- |
| W_s | P0, E, LW_s |
| D_s, EQ_s, TF_s | P0, E |
| WD_s | P0, E, LWD_s |
| N1_s | P0, E, N2_s |
| ST_s | ST0 |

A candidate **passes** iff all hold:

1. its family account return at F is **strictly** above every listed control's, in **each** of 2023H2, 2024 and 2025;
2. its 2025 breakeven alpha is at most P0's + 0.05 **and** at most E's + 0.05 (straddle: at most ST0's + 0.05);
3. short vol only, comparing each stand-alone structure account with P0's at F in 2025: at most 1 of the five centre-peaked accounts loses; neither twin account loses. "Loses" means total return strictly below P0's for that structure.

Requiring E as well as P0 (items 1 and 2) is my reading of "second control"; the margin and guard counts are mine. Results against P0 alone are printed. No trades in a period fails; an uncomputable comparison is `not_testable`.

**Multiplicity** (user, 2026-11-27). **Deciding verdicts come from passing sources only.** Per passing source: W, D, WD, N1 and EQ on two families, plus TF and ST, **12 verdicts**; so **12** if one source passed Stage A and **24** if both. An informational source adds up to **10** labelled results (no EQ), none a verdict. **No correction**, on top of Stage A's two uncorrected tries. They are strongly correlated, not independent tries, but chance passes are plausible, so the report lists all together. A deciding pass is a **proposal**: any board change is a separate user decision, with the DYN-SV chooser review.

**Periods used for selection** (repeated in the report): `tau` as in 6.4; N1/N2 fit on earlier exits with a fixed configuration; cutoffs, `kappa` and TF's median trail causally; E and EQ choose `k` without realised outcomes. **2024 is not clean** (features, grid and `tau` used earlier results). No feature set, grid value, configuration, baseline identity, `tau` or selection-model setting was **selected by scoring 2025** (baselines are section 5's; control arm E was recommended after its 2025 results were seen); only causal trailing statistics read earlier 2025 data. **2025 is not a clean test or holdout:** the Stage A gate reads it, and 2025 results shaped the design (EXP-188 and EXP-189 results shaped the arms). Only the forward period is independent.

### 6.10 Stage B failure semantics (R1-R6)

Planned requirements; no Stage B code exists yet.

| Case | Result |
| --- | --- |
| R1: no bound Stage A pass receipt (A1d: pinned by A1e, section 12), changed spec or no PLANNED row | refuse (`stage_a_not_passed`, `spec_hash_mismatch`, `planned_row_missing`) |
| R1: the F6 amendment is not in (6.11) | refuse `stage_b_amendment_pending` before any Stage B read; no output (K1) |
| R1 whole run: panel, folds, M0, quantile receipts, snapshot, F tables or pinned EXP-189 version do not bind; F's own R1 refusals | `EXPERIMENT_IDENTITY_CONFLICT` with `details.reason`; no partial report, nothing rebuilt or imputed |
| R1 per row: quantiles in burn-in, thin pool or cutoff history, missing fact | undetermined (6.2), counted by reason; never "no" |
| Thin `kappa` or TF history; `zero_median` in TF's `R`; `selection_burn_in` | that arm's row undetermined, counted |
| Entry: width declined, ladder too coarse, F status or guard, no feasible `k` | non-trade at P&L 0, counted; the event stays |
| Exit unusable after entry | never a non-trade: 6.1's flagged conservative or `exit_fair_mid` exit |
| A selection fit fails | that year, family and source: N1 and N2 `fit_failed`, no retry; verdict `not_testable`; other arms run |
| `G_PROD` artifacts absent | `not_available`; no verdict depends on it |
| R2 cost | one heavy job, `bounded_run`, quarter chunks; each quote row priced once per chunk; over section 7's memory limit refuses `RESOURCE_LIMIT_EXCEEDED`, no partial report |
| R3 | fixed seeds and orders; results do not depend on which arm asked first |
| R4 | `trade_all`, `selection`, `tau` and decision receipts: atomic, immutable, bound to inputs and `fvf_id`; replay is read-only; a changed input refuses |
| R5 | arm ids hash arm, source, family, configuration, spec and `fvf_id` |
| R6 causality | data dates only; fits and `tau` read exits dated before their cutoff; a month's decisions are written before its labels or exits are scored for it; trailing statistics use strictly earlier months |

Progress logging follows AGENTS.md.

### 6.11 Registration and Stage B limits

Under section 9's single `spec.yaml`, slice SB0 (done) added this section's fixed rules (arms, `tau` set and rule, features and configuration, fill pins, accounts, success rule) **before** the supervisor registers the **new PLANNED row** with the full spec hash. SB0 has two parts: part 1 writes every settled rule and sets `stage_b.status: pending_decisions`, which the guard refuses; part 2 records the decisions below; `settled` is set only once merged code implements the rules (section 9). A spec change after registration needs an amendment and another row. No agent writes `experiments/LEDGER.csv`; non-recorded runs use `--no-ledger`. A 50-ticker smoke records time and peak RSS before the full run and tunes nothing.

- The simulated exit is more optimistic than F's (F design section 11); width searches (E, EQ, `tau`) may favour that gap.
- Years before 2023 have no stored size or open interest, and unverified vol and rate coverage, so N1/N2's training mix changes by era. From A1d, 2021-2022 are such years.
- Candidates and E can also differ in residual pool, so their gap is not one effect.
- Correlated structures, 2024's `tau` from half a year, and one 2025 are weak evidence.

**Settled by the user, 2026-11-27** (SB0 part 2):

- **O1, 2025 `tau` objective:** compound the two period returns, with the disclosed limits (6.4).
- **O2, buildability fallback:** no retry (6.3).
- **O3, arms:** both enter; only a passing one decides (6.1, 6.9).
- **F6 amendment gate.** In EXP-189 under F every arm and period lost money, arm E the most; the user believes F is too harsh (both as the user reported on 2026-11-27, not re-derived here). **Stage B must not run until the F6 Stage B amendment (F recalibrated from real fills) is in.** Slice K1 enforces `stage_b_amendment_pending` (section 11); no merged code does yet. That amendment is written after EXP-189's results, and after Stage A's if Stage A has run, and must say so. As any change after registration, it needs another PLANNED row. A1b records its fill part and A1c completes it (section 12).
- **Settled by A1c:** Stage B's residual pools apply section 5's donor eligibility.
- Also settled: B0/B3 donors and the anchor disclosure (section 5); a late Y0 (section 9).

**Thin tails in Stage B** (my reading of 6.2's missing-fact rule): arms that read the full distribution (D, WD, LWD, EQ, ST; ST0 for B0) are undetermined on a thin-tail event; quantile-only arms keep it.

## 7. Failure semantics (R1-R6)

| Case | Result |
| --- | --- |
| R1 panel, folds, dictionary, M0 or M3 series do not bind | refuse `EXPERIMENT_IDENTITY_CONFLICT`; nothing rebuilt or imputed. A merely absent M3 year is B3 `not_testable` for that year |
| A fit fails | that fold's arm is `fit_failed`, no retry (for Q's walk, the whole year, and the walk stops: below). The walk's source is Q_raw (Q derives from it): its fits failing makes Stage A `not_testable`; a calibration failure affects Q only |
| Burn-in (except level-width, below), non-finite output | unscored (an abstention, not "no"), counted; leaves the paired population |
| Thin tail pool | CRPS only (section 4), counted per arm and year |
| Admitted in-period event with no qualified label | in settlement 4's denominator, never paired; counted per year |
| No year satisfies Y0's rule | refuse, `y0_none`: no fits, no report |
| B1 `pool_too_small`; B2 under 500 donors or invalid own `implied_move` | that baseline is unscored for the event, counted; its common-subset tables drop it (section 5) |
| B2 donor with null, zero, negative or non-finite `implied_move` | dropped from the pool and counted |
| Level-width burn-in or empty bin | no `L`, counted; leaves only the conditional tests (section 5, settlements 3 and 7) |
| `zero_median` | ratio undetermined, counted; quantiles stay valid |
| R2 cost | quarter or year chunks; over the memory limit below refuses `RESOURCE_LIMIT_EXCEEDED`, no partial report |
| R3, R4 | fixed seeds; receipts atomic, immutable, bound to inputs; a changed input refuses |
| R5 | arm ids hash the source, level set and configuration |
| R6 causality | fits, selection, calibration, tail, level-width and baseline pools use data available before the fold or month (B0 and B3 residual pools: section 5's stricter decision-date cut); a month's predictions are written before its labels are read |

**Memory limit** (user decision, 2026-11-26; the run's peak is not yet measured). One heavy process on a 13 GiB box, which must be wrapped whole in `experiments.memory_guard.rss_watchdog(8 * 2**30)`: its own VmRSS, sampled every 50 ms, above **8 GiB** raises `MemoryError`, which becomes `RESOURCE_LIMIT_EXCEEDED`. No partial report is published; complete fit receipts stay (R4). The outer `bounded_run --heavy --max-rss-gb 9` is a backstop above it whose kill gives no typed refusal, and sampling can overshoot. The watchdog's interrupt also takes effect only when Python regains control, so a long native call can run past 8 GiB. The real-data entry point (`experiments/size_quantile_run`) installs the watchdog; the library driver does not. There is no wall-clock limit. Receipt byte caps are separate. Raising the limit after registration needs an amendment.

**A failed quantile-fit year** (Q and Q_raw; arm S, whose failed year does not stop later ones, and Stage B's selection fits, 6.10, differ; user decision, 2026-11-26). One failed fit (any level or configuration) marks the whole year `fit_failed`. The Q walk runs years in order and **stops at the first such year**: later years are neither selected nor fitted, so no grid selection reads a failed year, and none is skipped or substituted. Stage A is then `not_testable`, even if that year precedes the judged periods. Only a `ValueError` from fitting is `fit_failed`: a memory-limit refusal is `RESOURCE_LIMIT_EXCEEDED` and publishes no receipt for that year. Each receipt is published whole or not at all; a rerun replays published ones, `fit_failed` included.

Progress logging follows AGENTS.md.

## 8. Limits

- Q refits yearly, production monthly; monthly calibration closes only part of that gap, and Q_raw closes none.
- Q trains on the v14 panel, M0 on production's history, so a result cannot separate model from data.
- B3 shows the effect of features and point model together, not of features alone.
- A Stage A pass need not move P&L (EXP-115).

## 9. Registration

One `spec.yaml` holds every fixed rule of **both parts**. Its PLANNED row, carrying the spec hash (supervisor registers), and a guard that cannot no-op come **before any fit on real data, and only after part 2 merges**, so no Stage B rule recorded here is chosen after seeing Stage A; the F6 amendment (6.11: F's recalibration and the Stage B residual-pool rule) may be written after it, and must then say so. Part 1 code slices may start earlier on fixtures. Stages: `fit` (receipts), `stage_a` (verdict receipt), `stage_b`. Contract lines land in the `ARCHITECTURE.md` files with the slices that change them.

**Order.** The guard refuses `stage_b_pending` until `stage_b.status` is `settled`: SB0 part 1 writes section 6's settled rules (`pending_decisions`), and part 2 records 6.11's decisions (none open before registration; A1c later settled the Stage B residual-pool rule). Then: PLANNED row, 50-ticker smoke (it fits real data), full run. **Code is aligned** (audited 2026-11-27; the list is `spec.yaml` `code_alignment`), so `status` is `settled`. Before the month, calibration, tail and `L` pools need both `label_end` + 1 day and the native availability date (#3111); B1, B2 and S's `z_q` pools cut on the native date. Registration is still the supervisor's PLANNED row.

**Y0 check** (user, 2026-11-27; changed by A1d). The runner refuses `windows_invalid`, before any artifact and for full and smoke runs alike, unless the computed Y0 equals `walk_forward.y0` (2021). **Before the PLANNED row the supervisor runs the Y0 report; if Y0 is not 2021, stop and return to the user, without registering.** The guard does not enforce this stop. The full runner needs the row first, so this is a separate `y0_report` call. **Registration stays before the smoke** (user decision, 2026-11-26), so the fit-before-row rule above stands, with no amendment. **Other real-data reads** (user decision, 2026-11-26)**:** before the row, a run may bind sealed records, count the panel and chains, print Y0 and check training-id parity (including the label reads these need), but may not fit a model on real data, or compute any arm's or baseline's score against realised moves (showing v14's stored metrics is allowed). Those label reads stay under section 3's no-holdout rule (shared admission first, admitted event keys only). They use event id, ticker and `label_end` and, for usable-label counts, whether a qualified `abs_move` exists; no move value is printed, aggregated or compared with a forecast.

## 10. Decisions (settled by the user, 2026-11-25)

"Default" is the rule proposed in #2869. Parameters marked "mine" in either part are judgement calls inside these decisions.

Rows record the decisions as taken. Section 6 defines their Stage B terms (F: 6.1; D11-D13, arm E and the twin filter TF: 6.3; D14: 6.4; N1-N3: 6.5) and gives the operative rule: N1's quantiles are its source's (Q_raw's are uncalibrated), and N3's "per arm" P&L is per geometry.

| # | Settled |
| --- | --- |
| D1 | 7 levels: p10, p25, p40, p50, p60, p75, p90. No separate mean model; M0's point forecast is a **feature in both selection models** (N1, N2) |
| D2 | Full v14 SIZE feature set on the sealed v14 panel. New baseline **B3** = best v14 point model on it (M3), own causal residual pool, separating "better features" from "better distribution" |
| D3, D4, D6, D8, D9, D12 | Defaults: per-level quantile HGB; refit per fold; sort; scaled empirical tails; the bar is B0; crush draws rank-coupled to historic pairs |
| D5 | v14's hyperparameter grid (model parameters only, not feature sets or targets), selected walk-forward on mean pinball; trim near v14's winners if too large (4 configurations: not trimmed) |
| D7 | Q and Q_raw both eligible in Stage A, both carried into Stage B; added multiplicity stated |
| D10 | Default rule; "more accurate" means lower mean pinball loss. The L comparison addresses #2871's sharpness gap, within the limit section 5 states |
| D11 | EXP-189 recommended its **arm E** (per event and structure, the width multiplier k in 0.5..3.0 maximising `exp_pnl_sim`). E is a **second** Stage B control beside production |
| D13 | Default twin filter; the band-width ratio is also a selection-model feature |
| D14 (changed) | Width quantile chosen **walk-forward** per family (centre-peaked, TWIN pair) from {p10, p25, p40, p50, p60, p75}: 2024 uses the best on 2023H2, 2025 the best on 2023H2-2024; every quantile printed per year |
| D15 | Default rule; the report states the periods used for any selection. **Revised by the user, 2026-11-26** (replaces "2025 is the clean test"): no feature set, grid value, configuration or baseline identity was selected by scoring 2025; it is not a clean test or holdout, since the Stage A gate reads it and 2025 results shaped the design |
| N1 | Learned **selection model per family** (one centre-peaked, one twin): HGB predicting each candidate trade's return under F, from calibrated quantiles, band-width ratios, option-implied move, entry cost, breakevens relative to spot and M0's forecast; top 20% by predicted return, trailing window; production widths; walk-forward on out-of-sample quantile features only. |
| N2 | Its control: the same model **without** quantile features. The gap is the value of the distribution |
| N3 | Trade-everything pricing: exits priced for every candidate, to train N1/N2 and to report "trade every event" P&L per arm |
| N4 | Quantile walk-forward reaches back to the earliest year with stored option chains, made precise by section 4's Y0 rule (coverage and training-history floors) |
| F | **Fair-value marks and spread-aware fills**, default for Stage B scoring, selection and the N1/N2 target; mid and harsh still reported. Per leg: Black-Scholes (American adjustment, rates, dividends or a documented approximation) at ORATS `smvVol` (not stored in `option_chains`; re-ingested from cached raw payloads), clamped to [bid, ask]; fill = fair value plus a concession rising with relative spread (and thin size or open interest where available); structure guard on fill-over-fair and on summed spreads over net debit. Form and constants pre-registered, not tuned; calibration from the user's real fills, if provided, stated. Experiment-side only. Missing `smvVol`: a per-expiry smooth smile. Motivation: EXP-105 diagnostics; EXP-133's no-arbitrage caveat |
| EQ | New Stage B arm: arm E simulated from the quantile distribution (below) |

**Arm EQ** (settled by the user, 2026-11-25). Per event and structure, take the `k` in arm E's grid {0.5, 0.67, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0} maximising expected P&L (`exp_pnl_sim`), with moves from the event's own calibrated quantile distribution (section 4's seven levels and tails; for Q_raw, its uncalibrated one), **not** M0 plus `ResidualPool`. Under D12 the pool's paired draws supply only move ranks and crush errors (my reading). F prices selection and scoring, for E and EQ alike. All else is arm E's, from EXP-189's design and amendments at a version Stage B's spec pins: buildability (no retry, 6.3), top-20% trailing selection (on EQ's own earlier scores), funding and accounts.

**EQ minus E**, on events both determine (drops counted), is the distribution's value for width choice, level and shape together. If both Q and Q_raw pass Stage A, EQ runs for each, both counted in the uncorrected multiplicity; if one passes, only for it (my reading). The Stage A gate is unchanged. Report per year and structure at F, mid and harsh, like other arms.

**2024 and 2025.** 2024 is **not** clean (features and grid used 2023-2024). None of EQ's width, selection or model parameters is selected by scoring 2025 (`k` uses no realised outcome). **2025 is not a clean test or holdout** (D15 as revised 2026-11-26): the Stage A gate reads it, 2025 results shaped the design, and E was recommended having seen it.

## 11. Split list (code slices; none starts until its part of this design merges)

Estimates: non-test code lines / test lines / doc words. Part 1:

| Slice | Scope | Size | After |
| --- | --- | --- | --- |
| Q1 | `spec.yaml` scaffold, guard, id check, both closure-hash tests, v14 grid and B3 binding | ~150 / ~150 / 60 | this PR |
| Q2 | Sealed panel, dictionary, label reader; admission; Y0 report; earlier folds and parity | ~170 / ~180 / 80 | Q1 |
| Q3a | Quantile fits, walk-forward selection, sort, receipts | ~150 / ~160 / 50 | Q2 |
| Q3b | Calibration and tails for Q and Q_raw | ~110 / ~140 / 30 | Q3a |
| Q3c | Arm S | ~80 / ~90 / 20 | Q3a |
| Q4a | B0, B1, B2 | ~140 / ~160 / 60 | Q2 |
| Q4b | B3: bind M3 predictions, pool, quantiles | ~90 / ~110 / 40 | Q4a |
| Q4c | B0/B3 donor eligibility through the Stage A driver and report (below) | ~80 / ~120 / 40 | #3087 (same files); before the PLANNED row |
| Q5a | Per-event and per-cell metrics: pinball, coverage, CRPS, crossing, `L`, cell scores | ~240 / ~220 / 60 | Q3b, Q4b (may start on fixtures) |
| Q5b | Arm tables, bootstraps, scored share, pass rule | ~280 / ~250 / 40 | Q5a |
| Q6 | Stage A driver, report, 50-ticker smoke with fit timing, runbook | ~130 / ~100 / 100 | Q5b |

**Q4c failure semantics and artifacts** (rule: section 5; a new owner). R1: after the pre-registration guard, bind the sealed panel and each target's decision date; a target without one refuses `EXPERIMENT_IDENTITY_CONFLICT` before any fit. A kept label without a valid availability date keeps the label reader's refusal. A pool left too small is a refused draw, counted. R2: stderr stage, progress, per-run count of donor rows removed. R3, R4: no new artifact; the report is still published whole or not at all, with a schema version bump, and its B0 label hash covers `available_as_of_date`. R5: arm ids unchanged. R6: data dates only. Tests compare against a hand-built donor set, including after-close and before-open targets and a donor available exactly on the decision date.

Part 2 was first merged as SB0 (the settled rules, done) and a layered list SB1-SB9b to be built after a Stage A pass. Amendment A1b (section 12) opens Stage B (route changed by A1d), and the list below **replaces SB1-SB9b**.

### Part 2: end-to-end slices (re-cut 2026-11-28)

**One slice cannot hold the walking skeleton** within about 149 production lines: it needs the pass receipt, rebuilt quantiles, fills, two arms and a report. So the real driver exists from **K1**, and each later K slice plugs one more stage into it and tests that stage through it. Until K5 the driver ends at the first unbuilt stage, refusing `stage_b_stage_not_built` with no report. The skeleton is complete at K5: **TF_s against P0 on TWIN-P**, both sources. TF is the simplest candidate (P0's trades filtered by a ratio of quantiles: no `QuantilePool`, no `tau`, no new pricing). It prints no verdict, since E and the success rule come later.

**Rules for every slice** (a row states only what it adds):

- **R1.** Whole-run input refusals are `EXPERIMENT_IDENTITY_CONFLICT`; the names here and in 6.10 (`stage_a_not_passed`, `planned_row_missing`, `stage_b_amendment_pending` and the rest) are its `details.reason`. Resource refusals, `input_too_large` included, are `RESOURCE_LIMIT_EXCEEDED`. Order: arguments; pre-registration guard; `stage_b_amendment_pending`; pass receipt (`stage_a_not_passed`); then each stage's inputs, bound before that stage reads data, in driver order. The pending refusal lifts only for an amendment entry that marks F6 complete and records the answers to section 12's questions (A0's key is `f6_complete`, section 12; K1 reads it). Per-row failures follow 6.10.
- **R2.** One process under `bounded_run`, bounded reads, quarter chunks. Out of memory or over the section 7 limit: `RESOURCE_LIMIT_EXCEEDED`. The report is written last, only on success. A late failure leaves earlier stages' complete artifacts and no partial file or report. Stderr: stage start and end, done/total with ETA, refusals and counts, RSS.
- **R3.** Fixed seeds and orders; results do not depend on which arm asked first.
- **R4.** Each artifact is atomic and immutable, with `schema_version`, `content_hash` and the hashes of what was loaded. Identical bytes replay; different bytes refuse `<artifact>_changed`.
- **R5.** Ids hash arm, source, family, configuration, spec, `fvf_id`, `constants_id` and variant. A changed bound input refuses.
- **R6.** Data dates only. A month's decisions are written before its exits are scored.
- **Tests** use hand-computed or independently stored expected values, never the code under test.

Production modules are new `experiments/size_quantile_stage_b_*.py` files; no `size_pnl_*` or `size_width_*` file changes. **Every artifact lives under the run's `--out-dir`, and the slice naming it owns its schema** (`stage_b_` + name + `.v1`). A later slice that changes a schema bumps its version. Sizes are estimates of added production lines; a slice that runs over is split before its first push.

**Test and doc estimates** (added test lines / added doc words; each table's `Lines` column below is production lines):

| Slices | Tests / doc words |
| --- | --- |
| A0, K1-K5 | A0 40 / 400; K1 150 / 40; K2 170 / 40; K3 170 / 40; K4 180 / 40; K5 150 / 100 |
| W1-W6 | W1 120 / 20; W2 170 / 40; W3 160 / 30; W4 170 / 40; W5 150 / 30; W6 180 / 40 |
| W7-W12 | W7 90 / 20; W8 120 / 30; W9 170 / 40; W10 140 / 30; W11 170 / 40; W12 160 / 30 |
| W13-W18 | W13 90 / 20; W14 120 / 30; W15 170 / 30; W16 170 / 30; W17 100 / 100; W18 80 / 30 |

**Before the skeleton's real-data smoke**

| Slice | Adds | R1 and other specifics | Stores | Lines | After |
| --- | --- | --- | --- | --- | --- |
| A0 | Spec only: answers to section 12's questions; marks F6 complete. Needs its own PLANNED row | no run; the guard refuses until the row exists | nothing | 0 | the user's answers |
| K1 | Driver CLI (`--sources-config`, `--stage-a-dir`, `--out-dir`, `--tickers`, `--no-ledger`) and the pass receipt binder | binds the amended report, the original report and run inputs by A1b's hashes and original spec hashes; returns each source's deciding flag and the label (A1d: section 12) | `run_inputs`: spec hash, the five pins, sources with deciding flags, label, tickers | ~120 | this PR |
| K2 | Calibrated quantiles and tail pools for **all** admitted events (Stage A stored paired events only), rebuilt from stored fit receipts and bound labels; nothing refit | `quantile_receipt_unbound`, `quantile_inputs_unbound` (hashes named by the pinned report), `quantile_rebuild_mismatch` if a rebuilt row differs from the pinned report's stored paired row. Oracle: those rows; tails: hand-built pools | `quantiles`: event id, source, year, status, seven levels, thin-tail flag; its receipt also binds the tail pools' hash | ~149; split receipt from rebuild if over | K1 |
| K3 | Model A adapter over EXP-189's merged seam (`size_width_f_select.open_run`, `size_width_f_quotes.FQuotes(model=)`, `size_width_a_fills`): TWIN-P entry, guard, exit, worst-case marking | A1b's model A load order, then the manifest and snapshot checks, all before a quote read. Entry coverage prints before any exit is read | `fill_inputs`: A1b's receipt bindings | ~149 | K1, A0 |
| K4 | P0 and TF_s decisions on TWIN-P: universe, M0, `ResidualPool` under question 1's rule, `exp_pnl_sim` on model A's debit, trailing cutoff, row statuses | per row 6.2 and 6.10; thin cutoff or `R` history and `zero_median` are counted undetermined | `decisions`: arm id, event id, structure, month, status, reason, score, cutoff, take, debit. `tf_ratio`: event id, source, `R`, median, P0's decision | ~149 | K2, K3, A0 |
| K5 | Exits after decisions, minimal report with POST-HOC and source labels and model A's causality limit (per arm and year: candidates, trades, declines, mean return at A, mid, harsh), 50-ticker `--no-ledger` smoke, runbook | the exit reader releases only rows dated before the cutoff asked for; smoke records time and peak RSS, tunes nothing | `outcomes`: arm id, event id, exit status, exit date, proceeds, return per view. `report` | ~140 | K4; A0's row registered |

**Widening.** Each slice adds its own module, one driver stage and its report section, with a test through the driver.

| Slice | Adds | R1 and other specifics | Stores | Lines | After |
| --- | --- | --- | --- | --- | --- |
| W1 | All seven short-vol structures, family units, straddle universe | an unknown structure refuses `plan_invalid` before quotes | the K4 and K5 schemas, more rows | ~100 | K5 |
| W2 | Paired populations and family and structure accounts at A, mid, harsh, each with its own costs (6.8) | drops counted by arm, reason, year; unfunded counted | `accounts`: set, view, arm id, period, date, event id, contracts, equity | ~149 | K5 |
| W3 | Control E on the EXP-189 version from question 2 | `exp189_unbound` before any E score; no feasible `k` is a non-trade | `decisions` gains `k` | ~149 | K5, A0 |
| W4 | `QuantilePool`, fast-path equivalence, arm D_s | fast path off by more than 1e-9 aborts the run; thin tail is undetermined | `decisions` | ~149 | K5 |
| W5 | W_s and LW_s at fixed p50, `kappa` | thin `kappa` history is undetermined | `kappa`: month, source, value, count | ~140 | K5 |
| W6 | `tau` sweep and walk-forward choice (6.4) | only exits before the scored year; none eligible gives p50; all six compared on shared rows | `tau`: family, source, tau, period, objective, trades, chosen | ~149 | W1, W2, W5 |
| W7 | WD_s, LWD_s | reuse W's `tau` | `decisions` | ~80 | W4, W6 |
| W8 | EQ_s | deciding sources only; no retry | `decisions` with `k` | ~100 | W3, W4 |
| W9 | Trade-everything pricing for every geometry, causal exit reader (6.5) | exits sit apart from entries | `trade_entry`, `trade_exit`: geometry, candidate, status, costs; exit date, proceeds | ~149 | W1; also covers W3, W5, W6 geometries as they land |
| W10 | N1/N2 feature table, out-of-sample quantiles only | a missing input leaves that feature NaN; both models share rows | `features`: candidate, year, both feature blocks, target | ~120 | W9 |
| W11 | Annual fits and N1_s, N2_s selection | `selection_burn_in`; `fit_failed`, no retry, verdict `not_testable` | `selection`: family, source, year, status, row ids; predictions in `decisions` | ~149 | W10 |
| W12 | ST_s, ST0, probability rows | missing implied move is undetermined; ST0 uses B0 from earlier predictions under question 1's rule | `st_probability`: event id, source or B0, `P`, implied move, move, decision. Fifths, Brier and base rate are computed at report time | ~140 | K5 |
| W13 | `G_PROD` re-score or `not_available` | absent artifacts never block | report field | ~80 | W12 |
| W14 | Fill diagnostics as raw leg and taken rows, in EXP-189 Amendment 2's columns; statistics at report time, none blocks | a missing column refuses `required_column` | `fill_legs`, `fill_taken` | ~120 | W1 |
| W15 | Breakeven alpha and bootstraps (6.8, 6.7) | uncomputable alpha is `not_testable`; no bootstrap is gated | report fields; seed and resamples recorded | ~149 | W2 |
| W16 | Success table and multiplicity over deciding sources (6.9) | `not_testable` for uncomputable comparisons; every verdict labelled POST-HOC | `verdicts`: candidate, family, source, rule results, status | ~140 | W3, W6-W8, W11, W12, W15 |
| W17 | Remaining 6.7 outputs, selection-period disclosure (with model A's fit-date causality limit), full-run runbook | report schema bump; whole report or none | `report` | ~100 | W13, W14, W16 |
| W18 | `--fill-variant spread050`, variant bindings, disagreement label | its own out-dir; another variant's receipts refuse | the same artifacts under variant `spread050` | ~60 | K5; a run only when A1b requires it |

**Parallel work.** K2 and K3 are independent modules (only their one driver line meets). After K5, W1, W2, W3, W4, W5, W12 and W18 can start together: K5 needs A0, so section 12's questions are all answered by then.

**Fill-model prerequisites** (checked on `main`, 2026-11-28, line numbers at `2143b3f54`; slices are `guides/fair_value_fill_design.md` section 12):

- **F4 complete:** `experiments/fair_value_constants.py:16` (concession), `experiments/fair_value_fills.py:103` (`leg_fills`), `:182` (`structure_entry`), `:200` (`structure_exit`); repaired quote `experiments/fair_value_legs.py:71`.
- **F7 complete:** `experiments/fair_value_carry.py:14` (`carry_rate`), `:25` (`dividend`), `:68` (`value`); `experiments/fair_value_legs.py:150` (`leg_values`, fallback flags to `:206`); bound columns and units `experiments/fair_value_inputs.py:33`, `:145`.
- **F5 incomplete:** `experiments/fair_value_run.py:27` has `fvf_id` and `:100` a pricing-only smoke that stores nothing (`experiments/README.md:126`). [#2944](https://github.com/yshewchuk/investment-validation/issues/2944) lists the gaps as its slices: **F5b** (structure smoke, entry-row coverage), **F5c** (stored leg tables, replay receipts), **F5d** (remaining section 8 diagnostics; its payoff-bound share is undefined for a general structure).

**Those gaps do not block a K or W slice.** Stage B uses EXP-189's merged seam, which binds inputs (`experiments/size_width_f_quotes.py:41`, `experiments/size_width_f_select.py:43`), applies model A (`experiments/size_width_a_fills.py:45`, `:63`) and counts leg coverage (`experiments/size_width_f_quotes.py:135`). Stage B's own needs are K3 (bindings, coverage first), W9 (receipts) and W14 (raw rows; the undefined share is not computed). F5b-F5d stay F-design work under #2944. This reading replaces SB1's "after F5" and is the owner's judgement.

## 12. Amendments and open questions

The text of each amendment is its entry in `spec.yaml`; this section indexes them. No earlier entry or original field is edited.

- **A1** (post-hoc, user, 2026-11-28): the scored-share floor is measured on events production can forecast. The registered Stage A result stays `not_testable` (`not_passed`); the amended verdict is `passed`.
- **A1b** (post-hoc, user, 2026-11-28): the amended pass **opens Stage B**; its results carry "POST-HOC (Amendment 1, scored-share floor)". It pins the amended report by content hash (`26bab08c…`, with the original report, run inputs and both spec hashes), still valid under A1's spec hash. Both sources pass, so both are deciding.
- **A1b's F6 fill part:** model A replaces F wherever F decides, following the user's choice for EXP-189 Amendment 2 and EXP-191; spread050 is its sensitivity. Section 6's F wording reads accordingly. Applying Amendment 2's rules to Stage B is the owner's judgement.

- **A1c** (post-hoc, user, 2026-11-28; slice A0): answers the four questions below and **completes F6**. The key is the entry's `f6_complete: true` with all four `answers`. `stage_b_amendment_pending` lifts only when exactly one entry has both; the guard (which needs A1c's PLANNED row) and the pass receipt still apply. K1 builds the refusal; no merged code runs Stage B. The key's form and the commit in answer 2 are the owner's judgement.

- **A1d** (post-hoc, user, 2026-11-30): Y0 = 2021 (section 4) and a **new Stage A run**, judged on the **original** 0.80 floor; A1's does **not** carry over. Its verdicts count; if neither source passes, Stage B stays closed. **Owner's inference:** Stage B probably does not open if shares stay below 0.80. It supersedes A1b's route into Stage B.
- **A1e** (after that run): pins it; until then Stage B refuses `stage_a_not_passed`.

**No question is open.** The answers below are A1c's:

1. **Residual pools: yes, all** of P0, W, LW, D, WD, LWD, E, EQ, and B0 for ST0 apply section 5's donor eligibility, in Stage B's own code; no EXP-188/189, `size_pnl_pool` or engine change. A pool then too small leaves the row undetermined, counted; a target without a decision date refuses. P0 and E therefore differ from the native replay and EXP-189's; the effect's size is not measured.
2. **E and EQ: re-pinned to the merged EXP-189 Amendment 2 version**, replacing the Amendment 1 pin: commit `2143b3f54` (the latest to touch the pinned modules when A1c was written), spec hash `f237f2c4…`, modules `size_width_*`, `fair_value_apply`, `fair_value_constants` and `size_pnl_shortvol`. Arm E's grid and other rules are unchanged; its pool gains answer 1's donor eligibility.
3. **spread050: unchanged** from A1b; it is required only if the primary run gives a deciding pass, and otherwise optional (reported as not run if skipped).
4. **Model A satisfies the gate's "F recalibrated from real fills";** no separate recalibration.

## 13. Widened run: EXP-192 (draft, post-hoc)

[`EXP-192`](../experiments/EXP-192_size_quantile_move_wide/spec.yaml) is a new id that widens **Stage A only** to the backfilled years ([widening design](experiment_widening_design.md), sections 5, 6 and 8, row P1; section 9 defaults Q5 and Q7). EXP-190, its spec and its results are unchanged. Stage B (section 6) is not widened.

For EXP-192 only, where sections 1-5 and 7-10 differ from its spec, the spec rules. v14 reads as the sealed, unrun v15 (pre-selection binding, so B3 is `not_testable`, `selection_absent`). The 2023H2-2025 periods read as `Y0`H2, then each year to 2025, from the spec's `windows` block. With `n` quarters, "8 of 10" reads `ceil(0.8 n)` and "5 of 10" reads `ceil(0.5 n)`. The scored-share floor is 0.64, not 0.80 (13.4). Amendments A1 and A1d are not carried.

**End-to-end path.** This part adds the spec, the input at the head of guard → runner → report, and makes the runner read the scored-share floor from `stage_a.min_scored_share` (a number above 0 and at most 1, else `windows_invalid`; EXP-190 keeps 0.80 and its outputs). The windowed code is already merged (W5, W6, W7, W9). Failure semantics are the spec's `failure_semantics` (R1-R6). Until `windows` and `preregistered_at` are filled, the runner refuses `windows_invalid` and a matching PLANNED row would refuse `preregistered_at_missing`. Without a row the guard refuses `planned_row_missing`, which stops the runner first.

**Stored artifacts** keep their schemas. W0a writes `coverage.json` (`widen_coverage.v1`) and W0b `tier4_oos.json` (`tier4_oos.v1`); the spec's `check_receipts` records both hashes, which no code reads. The runner writes `run_inputs.json` (`size_quantile_run_inputs.v2`, which stores the Y0 report as `y0`), `fits/`, `smoke_record.json` (`size_quantile_smoke.v1`) and `stage_a_report.json`. The pre-registration `y0_report.json` below is printed output, not a run artifact.

### 13.1 Checks

None of these has a result here. W0a's forecast and crush-label counts (#3443) and W0b's last stage (#3441) are merged.

**Dependency: the new tier-4 version (#3538, user 2026-12-05).** `production_hash` binds the `tier4_forecasts` version that #3538 rebuilds with the dist features from `price_history`, not the current sealed table. Merged code reads that table from the sealed search's own snapshot and refuses any other hash. So the sealed v15 panel and `CFG` must sit on a snapshot that holds the new version, or code must change; #3538 settles which. Steps 2-4 run on that snapshot, and this PR stays a draft until then.

Run the steps in this order, in the foreground, one heavy job at a time, never beside the nightly. `CFG` is the chain's v15 sources config (`config15.json`) and `OUT` a new directory. Steps 2-4 run from a clean worktree holding this spec.

1. **Chain.** The supervisor's `chain.sh`, with no arguments: every step through `seal`, no fits.
2. **W0a.**

```bash
python3 tools/bounded_run.py --heavy --cores 8 --max-rss-gb 6.5 -- \
  python3 -m experiments.widen_coverage --sources-config "$CFG" --out "$OUT/coverage.json"
```

3. **W0b.**

```bash
key() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$CFG" "$1"; }
python3 tools/bounded_run.py --heavy --cores 8 --max-rss-gb 6.5 -- \
  python3 -m experiments.tier4_oos_check --catalog "$(key catalog)" --store-root "$(key store_root)" \
  --snapshot-id "$(key snapshot_id)" --out "$OUT/tier4_oos.json"
sha256sum "$OUT/tier4_oos.json"
```

   W0b exits 0 on `pass`, 1 on `fail` and 2 when refused. If the table's contract lacks the model-id or fold-start columns, add `--legacy-tier4 FILE --legacy-tier4-sha256 HEX`, both pinned to the legacy table the new version was built beside.

4. **Y0 report** (a library call; it fits nothing). A refusal such as `y0_none` leaves an empty file and stops the order.

```bash
python3 tools/bounded_run.py --heavy --cores 8 --max-rss-gb 6.5 -- python3 -c '
import json, sys
from engine.v2.contracts import ArtifactRef
from engine.v2.foundation import from_document
from engine.v2.ops.experiments import experiment_spec_from_document
from experiments import size_pnl_sources as s
from experiments.size_quantile_prereg import load_spec
from experiments.size_quantile_sources import load_sealed_panel
from experiments.size_quantile_y0 import y0_report
cfg = s._config(sys.argv[1])
conn, store = s._open(cfg)
spec = experiment_spec_from_document(s._read_json(cfg["spec"], "input_unreadable"))
ref = from_document(ArtifactRef, s._read_json(cfg["plan_ref"], "input_unreadable"))
sealed = load_sealed_panel(conn, store, spec, ref, require_seal=True)
report = y0_report(sealed, load_spec(sys.argv[2])[0])
print(json.dumps({**report, "plan_id": sealed["plan"]["plan_id"], "panel_id": sealed["panel_id"],
                  "snapshot_id": sealed["snapshot"].snapshot_id}))
' "$CFG" experiments/EXP-192_size_quantile_move_wide/spec.yaml > "$OUT/y0_report.json"
```

**Stops.** Each goes to the user, with no PLANNED row: a W0a year 2016-2025 under 0.45 chain share; any W0b result other than `pass` (the receipt names `failed_years`); `y0_none`; or `Y0` after 2023. The guard checks none of the W0a, W0b or late-`Y0` stops.

### 13.2 Values to fill

| Spec field | Placeholder | Value from |
| --- | --- | --- |
| `pinned_inputs.snapshot_id`, `.crush_snapshot_id`, `.production_hash` | TBD-from-chain | the same keys of `$CFG` (`key NAME`, step 3); `production_hash` must be #3538's new table |
| `pinned_inputs.plan_id`, `.panel_id` | TBD-from-chain | step 4: `plan_id`, `panel_id` (its `snapshot_id` must equal `$CFG`'s) |
| `pinned_inputs.sealed_binding` | TBD-from-chain | step 4: `sealed_binding` |
| `windows.data_start`, `.emit_from` | TBD-from-chain | step 4 `y0`: `Y0-01-01`, `Y0-07-01` |
| `windows.periods`, `stage_a.periods` | TBD-from-chain | `Y0H2` (July 1 to January 1), then each calendar year `Y0+1`..2025; `stage_a` lists the names |
| `stage_a.quarters` | TBD-from-chain | `n = 2 + 4 * (2025 - Y0)` |
| `check_receipts.w0a_coverage_content_hash` | TBD-from-W0a | step 2: `content_hash` in `coverage.json` |
| `check_receipts.w0b_receipt_sha256` | TBD-from-W0b | step 3: the `sha256sum` line |
| late-label count in `stage_a.selection_period_disclosure` | TBD-from-W0b | the W0b command in 13.3: per forecast and year, the `late_train_rows` and `late_events` min-max ranges in `late_labels_by_year` |
| `preregistered_at` | TBD-at-leaving-draft | `date -u +%FT%T+00:00` in the final commit |

Quarter thresholds follow from `n`: `ceil(0.8 n)` and `ceil(0.5 n)`. Filling the values also replaces the draft assertions in `tests/v2/research/test_exp192_draft.py`.

### 13.3 Coverage and look-ahead results

Print the coverage rows with `jq '.years' "$OUT/coverage.json"` (step 2), the Y0 rows with `jq '.years' "$OUT/y0_report.json"` (step 4), and W0b with `jq '{status, row_checks, refit: (.refit | map_values({failed_years, late_labels_by_year}))}' "$OUT/tier4_oos.json"` (step 3).

| Year | W0a `events`, `chain_share` | W0a `forecast_share` | W0a `crush_label_share` | Y0 rule passes | W0b both forecasts |
| --- | --- | --- | --- | --- | --- |
| 2016 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2017 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2018 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2019 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2020 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2021 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2022 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2023 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2024 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |
| 2025 | TBD-from-W0a | TBD-from-W0a | TBD-from-W0a | TBD-from-chain | TBD-from-W0b |

W0b also covers 2015 stored rows (Q10 default).

### 13.4 User decisions and the open question

**2026-12-01**, before any widened numbers were seen: `chain_share_min` stays 0.45; the scored share keeps the **original denominator** (all admitted events); `selection_binding` stays `pre_selection`, and EXP-192 does not wait for the v15 search; the nightly is held while the full Stage A run needs the box.

**2026-12-05, post-hoc:** `min_scored_share` is **0.64**, lowered from 0.80 after the coverage evidence below was seen. EXP-190 keeps 0.80. The numbers are a supervisor measurement of the yearly B0-scorable share, which no code here reproduces.

| Year | Current sealed tier-4 | Upper-bound ceiling after #3538 |
| --- | --- | --- |
| 2016 | 0.590 | **0.636** (below 0.64) |
| 2017 | 0.630 | 0.694 |
| 2018 | 0.633 | 0.701 |
| 2019 | 0.644 | 0.712 |
| 2020 | 0.585 | **0.643** (marginal) |
| 2021 | 0.600 | 0.660 |
| 2022 | 0.636 | 0.699 |
| 2023 | 0.693 | 0.757 |
| 2024 | 0.708 | 0.778 |
| 2025 | 0.730 | 0.803 |

These are not the Stage A share, which is per period and arm (the first period is a second half-year) and also needs the arm's score. One scored period below 0.64 makes the arm `not_testable`. So if `Y0` is 2016, the verdict depends on 2016H2, in a year whose ceiling is under the floor; 2020 has 0.003 of room at its ceiling.

**Open (blocks leaving draft):** whether training labels printed after an early-month event's entry close stay an accepted look-ahead. The user decides once W0b produces counts.
