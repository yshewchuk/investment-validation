# Widening EXP-188 to EXP-191 to the backfilled years (design)

**Design only.** User decisions, 2026-11-28: widen all four, and **fully re-capture the research store** from the new v2 shadow snapshot (generation 106 in `/root/rebuild-ops`, `snap_edfda0239eb7feede2f5e06977fa8a57`; its import log records success), not a chain-only overlay. The size search is re-sealed as **v15**. v14, its closure, private store, `config7.json` and all registered results stay untouched. No SIZE search module or `experiments/size_panel.py` source closure is edited. Timings come from past logs; wider figures are extrapolations. Section 9 holds the questions; the text assumes their defaults.

## 1. Program order

1. **Capture** into a fresh private root and **seal** v15 (no fits).
2. **EXP-190 wide**: fresh post-hoc Stage A.
3. **EXP-189 Amendment 3**.
4. **v15 search** (EXP-188 widened) and report, then the EXP-188 re-score.
5. **EXP-191** on v15.

**Why seal and run are split.** EXP-190 loads a sealed SIZE plan and panel and refuses any snapshot but the registration's. EXP-188's source adapter, which EXP-189 reuses, binds the seal (`driver-seal`, written by `seal`) and refuses without the search's selection record (`selection_missing`), which only `run` produces. After a full re-capture only v15 can supply these; using v14 would be the rejected overlay. So steps 2 and 3 bind sealed, unrun v15 through a **pre-selection binding** (W2, W6): M0 only for EXP-189; EXP-190's baseline B3, a flag and never a gate, is `not_testable` (`selection_absent`). The spec declares the mode; it is never inferred from a missing record, and it never reads a selection. Readers open the catalog read-only. v15 later runs from the pinned worktree that sealed it.

### 1.1 Capture steps

Pattern: `v2mid2/copy_root.py` and `runner.sh`, then `v2full12`/`v2full14r`, in a new root and a worktree pinned at one commit. No v14 history, panel or receipt is reused.

| Step | Work | Past time and peak |
| --- | --- | --- |
| C1 | Back up catalog, copy snapshot closure, verify manifest hashes against generation 106, freeze scope head | 6 min for 252,792 objects; now larger, unmeasured. v14's root: 88 GB; 471 GB free |
| C2 | Computed-move bounds refresh | 3,703 s |
| C3 | Eligible history | 5.0 h at full size (mid-size 1.3 h); 2.1 GB |
| C4 | Qualified panel, training from 2010 | 9.5-10.8 h; about 3.3 GB |
| C5 | Coverage count and tier-4 check (sections 2, 3); fixes `Y_P` | unmeasured; a tier-4 full build was 21 min, about 4 GB |
| C6 | Rebuild `iv_crush_targets` on the new snapshot (required: labels join on event id, ticker, date, session) | 32 min; 2.0 GB |
| C7 | Re-ingest smoothed vol over backfilled raw bodies; new manifest and pins. First verify early-year bodies hold the needed fields | 88 min, 4.0 GB for 2023-25; wider unmeasured |
| C8 | v15 requests, resolve, preflight, register, verify, seal | 1.25 h, 1.4 h, then 5, 2, 6 min |

About 18-22 heavy hours. The legacy import skipped the optional native computed-moves capture: C2 reports the latest labelled session and stops if 2025 is incomplete. C1 also records object sizes; one over a reader's cap (256 MiB in EXP-188's readers, 512 MiB in EXP-190's Y0) needs W10 first.

### 1.2 What v15 holds fixed

Grid (129 candidates), blends, pair `extra_refits` (ids re-resolved after registration), `training_start` 2010-01-01, `labels_before` 2026-01-15, holdout month 2026-10, one worker. Changed: experiment id, snapshot, `inner_years = {"2025": [Y_P..2024]}`, `max_fits`, limits. v14's 48 h job and parent wall limits are too small. New wall and panel metadata limits are sealed values: the user approves them from preflight's measurements before registration, and none is enlarged afterwards. `Y_P` must be known before C8.

## 2. Year ranges, set by data coverage

The supervisor's count: put chains at entry **and** exit cover 67-76% of events in each of 2016-2025, none in 2015. Entry is the last pre-print close (AMC: event-day close; BMO: prior session), exit the first post-print close. The backfill is described as fetching E-1/E+1, so the count may define entry differently. C5 recounts with the experiments' `windows()` function, per year over admitted panel events: both chain keys; also both tier-4 forecasts; also a crush label. No outcome value is read.

**Rule.** `Y_P` is the earliest year from 2016 such that every year `Y_P..2025` has chain share at least 0.45 (EXP-190's registered floor). The joint share is printed but does not move `Y_P` (Q2). Expected `Y_P` = 2016, **unverified**: tier-4 covers roughly 60-75% of rows and some implied-move features start in 2017, so joint shares will be lower. v14 panel events per year: about 6,500 (2016), 7,800 (2018), 10,100 (2022), 10,800 (2025).

| Experiment | Data, tuning or selection | Scored periods |
| --- | --- | --- |
| EXP-188 / v15 | pools from `Y_P`; v15 inner folds `Y_P..2024` | inner `Y_P`H2-2024; outer 2025. Straddle: 2025 only |
| EXP-189 A3 | pools from `Y_P`; tune on `Y_P`H2-2024 | `Y_P`H2, each year `Y_P+1..2024`, 2025 (outer) |
| EXP-190 | `Y0` by its unchanged rule on v15 (chain floor, 3 training years) | `Y0`H2, each year `Y0+1..2025` (Q7) |
| EXP-191 | E, pools, tuning from `Y_P`; bias-correction M0 reads from `Y_P-1` | as EXP-189 |

`Y0` may differ from `Y_P`. EXP-191's `Q_raw` needs a fit for every year of E, so its window starts at the later of the two. Nothing in 2015 is scored. 2025 is not blind.

## 3. Are pre-2023 tier-4 forecasts out of sample?

M0 is the reference in EXP-188, 189 and 191, and underlies EXP-190's B0 bar. By code, `engine/data/features/tier4.py` is causal by folds: `fit_fold` trains only on events dated before the month's `fold_start`, monthly, from 2013, per producer. That is code reading, not a check of the stored rows (rebuilt 2026-11-28).

**Check (W0b, run in C5)** for `pred_abs_move` and `pred_iv_crush_30`, every year `Y_P-1..2025`:

1. Every non-null row has `fold_start` equal to its event month's first day and the expected model id. If the v2 table lacks these columns, read them from the pinned legacy tier-4 table and also require value equality with v2 on every key.
2. Independent oracle: for January and July of each year, a standalone fit (not `fit_fold`) takes panel rows dated strictly before `fold_start`, fits the registered recipe and seed, and compares that month's predictions. A difference above 1e-6 fails.

A failure stops the program for a user decision before registration; nothing refits or mixes sources. Passing proves **fit** causality only. Two look-aheads remain and are printed on every widened report: the champion's features and hyperparameters were chosen with later data, and a month's model may train on a label printed after the entry close of an early-month event (the check counts these).

## 4. Config changes and code changes

**Config or data only:** v15 request and run files; `config15.json` (catalog, store root, spec, plan ref, snapshot ids, production hash, gate files) and `expected.json`; crush snapshot; smoothed-vol manifest, file pins and the spec pins naming them; EXP-191's `Q_raw` fit hashes; the gate-inputs table for the new 2025 admitted list (the through-2024 gate fold stays pinned). EXP-190's `Y0` rule and floor are unchanged.

**Code.** The 2023-2025 literals block widening. Known sites, from a text search that does not prove completeness (each slice searches its own files):

- `size_pnl_driver` (`INNER`, `OUTER`, `WARMUP_START`, `INNER_EMIT_FROM`, `OUTER_YEAR`), `size_pnl_pool` (`COMMON_START`; label `common_2023` in `size_pnl_report`), `size_pnl_contrast` (`FULL_YEARS`), `size_pnl_synthetic`, `size_pnl_assemble` headings.
- `size_width_driver`, `_flex`, `_f_store`, `_band`, `_report`, `_success`, `_diag`; check `_sweep`, `_tuning`, `_fake`, `_errmodel`, `_f_views`, `_f_report_counts`.
- `size_quantile_folds` (`SEALED_YEARS` parity demands exactly 2023-2025, so v15 would refuse), `_b3`, `_binding`, `_calibration`, `_arm_tables`, `_stage_a`, `_run`, `_y0`.
- `size_mw_prepare`, `size_mw_success` (`REQUIRED_POSITIVE` becomes the latest period).

Production-gate modules (`size_pnl_gate_*`, `_gprod*`) keep 2025.

**Mechanism.** Each spec gains one `windows` block: `data_start`, `inner_end`, `emit_from`, `outer_year`, and ordered period labels with date bounds. Warm-up, full years and quarters are derived, never restated. One small new module parses it; it is not named `size_width_*` (which would change model A's hashed file set) and the panel closure does not import it. It uses standard-library dates and the existing spec loader, so no standard format is hand-rolled. A missing or inconsistent block refuses, with no fallback to the literals. Registered runs are reproduced from their pinned commits. Model A and other source-hash pins that move with edited files are re-pinned in the spec PRs.

## 5. What widening changes per experiment

- **EXP-188.** Same roster, pairs, marks, rules; pool starts at `Y_P`. "Every full year" now spans up to eight years, far stricter (Q8). M1-M3 are chosen on all inner years, so inner results are in-sample for selection. G_PROD was fitted through 2024, so H2 and H3 still rest on 2025. Synthetic T11 stays 2023-24.
- **EXP-189.** Same arms, grid, model A fills, tie and 300-trade rules; more tuning years; outer 2025. Condition (a) applies to each scored period; the 2-of-7 and breakeven conditions stay on 2025. Model A's fills postdate every period.
- **EXP-190.** Wider data changes each year's selected configuration and calibration history, so 2023H2-2025 numbers can move. The registered `Y0`=2023 report stays the registered one. "8 of 10" quarters becomes `ceil(0.8 n)`, "5 of 10" `ceil(0.5 n)`; interval rules unchanged. Stage B is not widened here.
- **EXP-191.** Unregistered, so its design and spec change first: windows, periods, "each of 2023H2, 2024 and 2025" becomes each scored period, "2025 above 0" stays, fit hashes, bias-correction read start. M3, E-log and N-log come from the finished v15. Its open Q10 is unchanged. Still post-hoc.

## 6. Registration and ledger

Every widened run is **post-hoc**: 2023-2025 results were seen first. Each report says so and prints the store change, section 3's caveats and the fill-date caveat. Registered results, rows and out-dirs stay.

- **v15** registers natively in its private catalog (`--no-ledger`, as v14).
- **EXP-188, EXP-189:** one amendment each (EXP-189's is Amendment 3), originals under `preregistered_original`, and one new PLANNED row each, so rows stay amendments plus one.
- **EXP-190:** a **new id** and spec file (next free, checked at authoring) with its own PLANNED row: the registered Stage B is open, and editing that spec would move the hash it must match (Q9).
- **EXP-191:** its first row, on the widened spec.

Order per experiment: merge run-path code; merge the spec PR (`windows`, pins, `preregistered_at`); the supervisor appends the row; 50-ticker `--no-ledger` smoke; full run in a fresh out-dir from that commit. Never register while a run from older code has stages left. No agent writes `LEDGER.csv`.

## 7. Heavy compute and the nightly

One heavy job at a time under `bounded_run --heavy`, never beside the nightly (00:15 ET). Runners refuse to start after 23:45 ET, which does not stop a running job.

| Run | Past | Wide estimate | Memory seen |
| --- | --- | --- | --- |
| EXP-190 Stage A | 2 h 44 min | 8-13 h | 5.8 GB, under an 8 GiB watchdog; raising it needs the user |
| EXP-189 A3 | 5.5 h inner, 2.5 h outer | 20-30 h | about 5 GB |
| v15 run | v14 39.5 h | `Y_P` 2016: about 127 h; 2018: 108 h | 8.8 GB; cap 12.5 GB plus 6 GB swap |
| v15 report | 5.7 h | about 15-20 h | 8.8 GB |
| EXP-188 re-score | 7.5 h inner, 4.8 h outer, 4.7 h T11 | 28-35 h, T11 unwidened | wider peak unmeasured |
| EXP-191 | 48 h ceiling | about 140 h; twice with `spread050` | about 5 GB per model |

The v15 estimate scales cumulative training rows per fold to the power 0.8, a supervisor judgement, not a measurement. It is the largest risk: 4.5-5.5 days in one process. A host reboot has killed v14 once; claimed trials cannot restart, so a late crash can cost the whole run under a fresh id. Q4 settles the nightly for v15. Any other job too long for the daytime gap also needs a user-approved nightly hold. New loops log stage start and end, done/total, rate, ETA, exclusions and RSS to stderr. Scratch goes under `/tmp`.

## 8. Slices

Each adds at most about 149 production lines; one that cannot is split. Tests use synthetic fixtures and **independent oracles** (hand-computed counts, dates, accounts, pass rows). Each windows slice runs a shifted window (such as 2018-2020, outer 2021) through its path, so a leftover literal fails.

Everything here is **planned**: refusals are each slice's acceptance criteria, tested by condition and outcome. W0a and W0b are new manual CLIs (`python -m experiments.widen_coverage`, `experiments.tier4_oos_check`); other slices sit on the existing experiment runners. None is a nightly path.

**Common failure semantics** for run-path slices. R1, in order: prereg guard, spec and `windows` (`INVALID_EXPERIMENT_SPEC`, `windows_invalid`), bounded run, config, identity binding, snapshot, tables, population. R2: a late failure publishes no summary or report; completed receipts stay. R3: no new randomness. R4: atomic receipts hash what was loaded, adding the windows block and v15 plan, panel and snapshot ids; changed input refuses. R5: model and arm id rules unchanged. R6: in every year a month's decisions are written before its labels are read; outer follows frozen tuning.

| Slice | Path added; extra failure semantics | After |
| --- | --- | --- |
| W0a | C5 coverage count. Refuses unbound snapshot, empty population, no `Y_P` (`y0_none`); one whole report or none; no randomness or outcome values | - |
| W0b | Tier-4 check. Refuses in order: missing columns or inputs, fold rows, v2 equality, refit; writes a fail receipt with counts, exits nonzero | - |
| W1 | Walking skeleton: windows module, `size_pnl_driver`, `_pool`; M0 inner and outer on shifted fixtures | - |
| W2 | Pre-selection M0 binding in `size_pnl_sources`/`_inputs`; a non-M0 arm refuses; seal still required | W1 |
| W3a | EXP-189 driver, flex, F store, tuning sites. Missing F pins for a window year refuse before quotes | W2 |
| W3b | EXP-189 report, success, band, diag. A missing period refuses the report, never drops | W3a |
| W4 | EXP-188 contrast, report, assemble, synthetic bounds, pool label | W2 |
| W5 | EXP-190 folds, run, Y0: sealed years from the plan, training-id parity kept (`fold_parity_mismatch`); spec-path option for the new id | - |
| W6 | EXP-190 B3 pre-selection in binding, B3, run: `selection_absent` only when declared | W5 |
| W7 | EXP-190 periods in calibration, arm tables, stage A; thresholds from spec; empty period `not_testable` | W6 |
| W8 | EXP-191 `size_mw_*` windows, with its owner; unbuilt slices should take periods now | W3a |
| W9 | Smoothed-vol year scope, only if its tool fixes years; no partial manifest | - |
| W10 | Object cap, only if C1 finds one too small; above the new cap `RESOURCE_LIMIT_EXCEEDED` | C1 |
| P1-P4 | Spec and design PRs: new EXP-190 id, EXP-189 A3, EXP-188, EXP-191; P1 adds the capture runbook | own code; C5 |

W0a, W0b, W1, W5 and W9 touch separate files and start in parallel. W2-W4 share the `size_pnl` path. P1-P4 text drafting can start early because spec files need CodeRabbit. W0a is needed at C5; W2, W5 and W6 before step 2. Contract lines in `experiments/ARCHITECTURE.md` land with W1, W2 and W5, word-neutral if it is at its ceiling.

| Stored artifact | Producer | Schema |
| --- | --- | --- |
| `capture_manifest.json` | C1, P1 runbook | `widen_capture.v1`: generation, snapshot and manifest hashes, object count, largest bytes per table, commit |
| `coverage.json` | W0a | `widen_coverage.v1`: per-year section 2 counts and shares, `Y_P`, snapshot and event-id hashes |
| `tier4_oos.json` | W0b | `tier4_oos.v1`: per producer-year row checks, sampled folds, max difference, late-label counts, input hashes, status |
| v15 plan, seal, panel, selection, trial arrays | C8, v15 run | existing search schemas |
| `config15.json`, `expected.json` | C8 | existing keys |
| crush snapshot, coverage | C6 | existing publication, plus per-year counts |
| smoothed-vol manifest, pins | C7 | existing manifest and `f_pins` shapes |
| receipts, decisions, reports | each run | existing; input receipts add `windows` |
| gate-inputs table | EXP-188 runbook, existing CLI | existing |
| wide `fit_YYYY.json` per year | EXP-190 new-id run | `size_quantile_fit.v1`, pinned by EXP-191 |

A diagnostic without a defined statistic is stored as raw rows and never blocks.

## 9. Questions for the user

Each is settled before the work in brackets starts.

1. **Order** [W2, W6]. Default: yours, with early seal and pre-selection binding. Alternative: run v15 first. That drops the mode and lets EXP-190 test B3 across years, but delays 190 and 189 by about 5-6 days.
2. **First year** [W0a, C8]. Default: the 0.45 chain share alone sets `Y_P`; joint share is reported. Alternative: add a joint floor, set before seeing it.
3. **v15 folds** [C8]. Default: every year `Y_P..2024` (about 108-127 h). Fewer folds save time but leave no EXP-188 or 191 model arms in skipped years; starting at 2018 saves about 19 h.
4. **Nightly** [v15 run]. Default: you approve a hold for run and report (about 5-6 days, stale board), then catch-up. Alternative: run both, breaking the one-heavy-job rule and risking memory loss of either. The run waits for your answer.
5. **M0 look-ahead** [P1-P4]. Default: accept pre-2023 M0 if section 3 passes, printing both caveats. Alternative: selection look-ahead disqualifies it, so 188, 189 and 191 are not widened.
6. **Decision day** [W0a]. Default: entry at the last pre-print close, as registered. D-1 pricing has far less chain coverage (supervisor: 14-36% for 2018-2023, none earlier) and would be a separate experiment after another backfill.
7. **EXP-190 breadth** [W7, P1]. Default: also widen scored periods with proportional thresholds, since `Y0` alone adds no scored evidence. Alternative (the supervisor plan's recommendation): `Y0` only, less code.
8. **Yearly sign rules** [P2-P4]. Default: keep "every scored period", stricter with more years. Alternative: a share of years, fixed before the runs.
9. **EXP-190 id** [W5, P1]. Default: new id. Alternative: amend EXP-190 after its registered Stage B is run or dropped.
10. **Left narrow** [W4, P3]. Default: straddle on 2025 only (earlier years need unapproved per-year gate refits); synthetic T11 on 2023-24 (a control; widening adds roughly 10 h).
11. **v15 settings** [C8]. Default: section 1.2's fixed values; you approve new sealed limits after preflight.
