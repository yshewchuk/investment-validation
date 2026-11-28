# Widening EXP-188 to EXP-191 to the backfilled years (design)

**Design only.** User decisions, 2026-11-28: widen all four, and **fully re-capture the research store**, not a chain-only overlay. The data is **final**: shadow generation 106 in `/root/rebuild-ops`, `snap_edfda0239eb7feede2f5e06977fa8a57`; no 2015-17 pull, no third rebuild. Years are **2016-2025**; 2015 is out of scope for now. The size search is re-sealed as **v15**. v14, its closure and private store, `config7.json` and registered results stay untouched, as do SIZE search modules and the `experiments/size_panel.py` source closure. Wider timings are extrapolations from past logs. The text assumes section 9's defaults.

## 1. Program order

1. **Capture:** two early runs before this design merges, then one chain that ends with v15 **sealed** (no fits).
2. **EXP-190 wide**: fresh post-hoc Stage A.
3. **EXP-189 Amendment 3**.
4. **v15 search** (EXP-188 widened) and report, then the EXP-188 re-score.
5. **EXP-191** on v15.

**Why seal and run are split.** EXP-190 loads a sealed SIZE plan and panel from the registration's own snapshot. EXP-188's source adapter, which EXP-189 reuses, binds the seal (`driver-seal`, written by `seal`) and refuses without a selection record (`selection_missing`), which only `run` produces. After a full re-capture only v15 can supply these. So steps 2 and 3 bind sealed, unrun v15 through a **pre-selection binding** (W2, W6): M0 only for EXP-189; EXP-190's baseline B3, a flag and never a gate, is `not_testable` (`selection_absent`). The spec declares this mode, which never reads a selection; a missing record never infers it. Readers open the catalog read-only. v15 later runs from the pinned worktree that sealed it.

### 1.1 Capture order (user decision)

Speed comes only from ordering. **Not allowed:** raised memory caps, parallel heavy steps, skipped or incremental steps, code optimisation. The pattern is `v2mid2/copy_root.py` and `runner.sh`, then `v2full12`/`v2full14r`; no v14 history, panel or receipt is reused. Capture scripts are supervisor tooling outside the repo.

**Early, before this design merges:**

- **E1, smoothed-vol re-import** (model A's fill inputs): `tools/orats_smoothed_vol.py` at a recorded commit, from raw ORATS bodies into a **new** `orats_smoothed_vol_v5`, with a new, empty work dir. It does not read the research store. It has no year option and reads every cached `hist/strikes` and `hist/cores` body; no fetch runs beside it. A nonzero exit pins nothing. v4 took 88 min (2.9 GB sampled tree peak, 6.5 GB cap) and already holds quotes for 2017-2026 and rates for 2007-2026. v5 must show both, with non-null required fields, for every month of 2016-2025, else E1 fails, nothing is pinned and the user is told (the chain does not read it). v5 started 2026-11-28 23:10Z (`/root/rebuild-logs/widen/reimport_v5.sh`); its raw cache includes 2016 quotes from that day's pull, still to be confirmed in the output. Its manifest sha lands in `reimport_v5.manifest.sha256`. v4 stays.
- **E2, new private root:** `copy_root` (catalog backup and snapshot closure), then create, pin, head and refs at generation 106, with matching manifest hashes. It never writes into `v2mid2/root`. The root is `super_size/v2wide3/root`. Generation 106's closure is 534 objects, 3.2 GB, plus a 10.1 GB catalog (v14's source: 252,792 objects), so E2 also checks every table v14's source held is present. `copy_root_v3.sh` is drafted; the set-up still needs `glue.py`, `params.json` with a new scope such as `frozen-v2wide3` (head refuses an existing one), the holdout-patch helper, a worktree and the event list below. The largest chain object is 467 MiB (W9).

**After merge, one chain:** a single script, steps back to back with no gaps, each under `bounded_run --heavy --max-rss-gb 6.5`. It stops at the first failure. Rerunning it skips `.done` steps and restarts **at the failed step** with unchanged inputs and caps. Exception: for a once-only step (bounds, history, panel, crush targets, register, seal) left `.started` without `.done`, the rerun aborts; the marker is removed only after diagnosis proves nothing was written, else a fresh root or id is needed. Past peaks are sampled process-tree maxima, mostly from full-size runs.

| Chain step, in order | Past time | Past peak |
| --- | --- | --- |
| manifest, bounds refresh | 3,703 s | 1.4 GB (mid-size only) |
| plan, choose (`event_ids.txt`, history limits) | unmeasured | unmeasured |
| limits, history | 5.0 h | 2.0 GB |
| panel, training from 2010 | 9.5-10.8 h | 3.2 GB |
| crush targets (required: labels join on event id, ticker, date, session) | 32 min | 2.0 GB (own report) |
| requests, resolve, requests, check | 1.25 h | 2.6 GB |
| preflight, register, verify, seal | 1.4 h; 5, 2, 6 min | 3.3, 3.9, 0.8, 4.2 GB |

About 20 hours. All past peaks fit 6.5 GB. The legacy import skipped the optional native computed-moves capture: bounds reports the latest labelled session and stops if 2025 is incomplete.

**`event_ids.txt`** is re-derived, never copied from v14 or hand-edited, by v14's `plan` rule on the **bounds child snapshot**, so it is a chain step: (1) the platform's `load_population` at holdout month 2026-10, which excludes holdouts; (2) events dated from 2010-01-01 to before 2026-01-01, less the tickers the manifest step dropped; (3) the ids `eligible_history.plan_targets` retains (grouped ticker embargo policy, lead 1, history from 2007-02-01). It records universe, retained-by-year and drop reasons, refuses any unaccounted event, and `choose` promotes the result once. The list covers training years too; 2016-2025 is its scored part. E2's create, pin, head and refs must not depend on it; if the drafted helper does, that is fixed before E2, not by reusing v14's list.

**What the early runs pin, and what binds it:**

- E1 records `smvvol_pins`: tool commit and version, `manifest.json` sha256 and units, and per-file sha256s (the `f_pins` shape, `{files, manifest_sha256}`). Spec PRs for model A runs (EXP-189 A3, EXP-191) point `reingest.path`, `tool_version`, `manifest_sha256` and `manifest_units` at v5 and pass the new pins as `--f-pins`, whose hashes receipts bind. The two prereg tests pinning v4 move with their specs. Registered specs and A1 blocks keep v4; widened runs read only v5. Deduping keeps the latest fetched body, so 2023-25 values may differ from v4; reports say so. P2 checks whether `fvf_id` depends on the re-import.
- E2 writes the source generation, snapshot id, manifest hash, frozen head, object count and commit to `capture_manifest.json`; the chain refuses a root whose frozen head differs. v15 does **not** register `snap_edfda...` itself: bounds publishes a child snapshot, which v15, `config15.snapshot_id` and `production_hash` name. Spec PRs bind it through the sealed v15 plan.

### 1.2 What v15 holds fixed

Grid (129 candidates), blends, pair `extra_refits` (ids re-resolved), `training_start` 2010-01-01, `labels_before` 2026-01-15, holdout month 2026-10, one worker. Changed: experiment id, snapshot, `inner_years = {"2025": [2016..2024]}`, `max_fits`, limits; v14's 48 h job and parent wall limits are too small. A chain without gaps cannot wait mid-way, so the user approves new wall and panel metadata limits **before it starts**. If a measurement, preflight's included, does not fit, the chain stops before the next step; no sealed limit is enlarged. These are not process memory caps.

## 2. Year ranges and data coverage

The window is fixed at 2016-2025. The supervisor counted put chains at entry **and** exit for 67-76% of events in each year, none in 2015. Entry is the last pre-print close (AMC: event day; BMO: prior session), exit the first post-print close. The backfill is described as fetching E-1/E+1, so the count may define entry differently.

**After the chain**, W0a recounts with the experiments' `windows()`, per year over admitted panel events: both chain keys; then also both tier-4 forecasts; then also a crush label. It reads no outcome and moves no window; a year with chain share below 0.45 (EXP-190's floor) goes to the user before any experiment row. Joint shares are **unmeasured** and lower.

| Experiment | Data, tuning or selection | Scored periods |
| --- | --- | --- |
| EXP-188 / v15 | pools from 2016; v15 inner folds 2016-2024 | inner 2016H2-2024; outer 2025. Straddle: 2025 only |
| EXP-189 A3 | pools from 2016; tune on 2016H2-2024 | 2016H2, each year 2017-2024, 2025 (outer) |
| EXP-190 | `Y0` by its unchanged rule on v15 (chain floor, 3 training years) | `Y0`H2, each year `Y0+1..2025` (Q5) |
| EXP-191 | E, pools, tuning from 2016; bias correction (Q10) | as EXP-189 |

EXP-191's `Q_raw` needs a fit for every year of E, so its window starts no earlier than `Y0`. 2025 is not blind.

## 3. Are pre-2023 tier-4 forecasts out of sample?

M0 is the reference in EXP-188, 189 and 191 and underlies EXP-190's B0. By code, `engine/data/features/tier4.py` is causal by monthly folds from 2013: `fit_fold` trains only on events before `fold_start`. That does not check the stored rows (rebuilt 2026-11-28).

**Check (W0b, after the chain)** for `pred_abs_move` and `pred_iv_crush_30`, every year 2016-2025, plus 2015 if Q10 allows:

1. Every non-null row has `fold_start` equal to its event month's first day and the expected model id. If the v2 table lacks these columns, read the pinned legacy tier-4 table and also require equality with v2 on every key.
2. Independent oracle: for each year's January and July, a standalone fit (not `fit_fold`) on panel rows dated before `fold_start`, with the registered recipe and seed, must match that month's predictions within 1e-6.

It does not hold the chain (v15's comparison reference is `size_v1_4_causal_refit`) but must pass before any experiment's PLANNED row. A failure goes to the user; nothing refits or mixes sources. Passing proves **fit** causality only. Every widened report prints two remaining look-aheads: the champion's features and hyperparameters were chosen with later data, and a month's model may train on a label printed after an early-month event's entry close (the check counts these).

## 4. Config changes and code changes

**Config or data only:** v15 request and run files, snapshot configs and pins, EXP-191's `Q_raw` fit hashes, and the gate-inputs table for the new 2025 admitted list (the through-2024 gate fold stays pinned).

**Code:** 2023-2025 literals. These sites come from a text search that does not prove completeness, so each slice searches its files:

- `size_pnl_driver`, `_pool`, `_contrast`, `_report`, `_synthetic`, `_assemble`.
- `size_width_driver`, `_flex`, `_f_store`, `_band`, `_report`, `_success`, `_diag`; check `_sweep`, `_tuning`, `_fake`, `_errmodel`, `_f_views`, `_f_report_counts`.
- `size_quantile_folds` (parity demands exactly 2023-2025 sealed folds, so v15 would refuse), `_b3`, `_binding`, `_calibration`, `_arm_tables`, `_stage_a`, `_run`, `_y0`.
- `size_mw_prepare`, `_success` (required-positive becomes the latest period).

Production-gate modules (`size_pnl_gate_*`, `_gprod*`) keep 2025.

**Mechanism.** Each spec gains one `windows` block: `data_start`, `inner_end`, `emit_from`, `outer_year`, and labelled period bounds. Warm-up, full years and quarters are derived. One new small module parses it with standard-library dates and the existing spec loader (no hand-rolled format). It is not named `size_width_*`, which would change model A's hashed file set, and the panel closure does not import it. A missing or inconsistent block refuses, with no fallback to the literals. Registered runs are reproduced from their pinned commits. Spec PRs re-pin source hashes that move.

## 5. What widening changes per experiment

Rosters, arms, grids, marks, fills and other rules are unchanged unless named here.

- **EXP-188.** "Every full year" now spans up to eight years, far stricter (Q6). M1-M3 are chosen on all inner years, so inner results are in-sample for selection. G_PROD was fitted through 2024, so H2 and H3 still rest on 2025.
- **EXP-189.** Condition (a) applies to each scored period; the 2-of-7 and breakeven conditions stay on 2025. Model A's fills postdate every period.
- **EXP-190.** Wider data changes selected configurations and calibration history, so 2023H2-2025 numbers can move; the `Y0`=2023 report stays registered. "8 of 10" quarters becomes `ceil(0.8 n)`, "5 of 10" `ceil(0.5 n)`. Stage B is not widened.
- **EXP-191.** Unregistered, so design and spec change first: periods, "each of 2023H2, 2024 and 2025" becomes each scored period ("2025 above 0" stays), fit hashes, bias-correction reads. M3, E-log and N-log come from the finished v15. Its own open Q10 (`Q_raw` order) is unchanged.

## 6. Registration and ledger

Every widened run is **post-hoc**, since 2023-2025 results were seen. Each report says so and prints the store change, section 3's caveats and the fill-date caveat. Registered results and rows stay.

- **v15** registers natively in its private catalog (`--no-ledger`, as v14).
- **EXP-188, EXP-189:** one amendment each (EXP-189's is Amendment 3), originals under `preregistered_original`, and one new PLANNED row each, so rows stay amendments plus one.
- **EXP-190:** a **new id** and spec file (next free) with its own PLANNED row: its registered Stage B is open, and editing that spec would move the hash it must match (Q7).
- **EXP-191:** its first row, on the widened spec.

Per experiment: merge run-path code, then the spec PR (`windows`, pins, `preregistered_at`); the supervisor appends the row; 50-ticker `--no-ledger` smoke; full run in a fresh out-dir from that commit. Never register while a run from older code has stages left. No agent writes `LEDGER.csv`.

## 7. Heavy compute and the nightly

One heavy job at a time under `bounded_run --heavy`, never beside the nightly (00:15 ET). Runners' refusal to start after 23:45 ET does not stop a running job. The chain does not fit between two nightlies (Q2).

| Run | Past | Wide estimate | Memory seen |
| --- | --- | --- | --- |
| EXP-190 Stage A | 2 h 44 min | 8-13 h | 5.8 GB, under an 8 GiB watchdog; raising it needs the user |
| EXP-189 A3 | 5.5 h inner, 2.5 h outer | 20-30 h | about 5 GB |
| v15 run | v14 39.5 h | about 127 h | v14 tree 10.6 GB plus 2.5 GB swap; cap 12.5 plus 6 GB |
| v15 report | 5.7 h | 15-20 h | v14 tree 8.5 GB |
| EXP-188 re-score | 7.5 h inner, 4.8 h outer, 4.7 h T11 | 28-35 h, T11 unwidened | wider unmeasured |
| EXP-191 | 48 h ceiling | about 140 h; double with `spread050` | about 5 GB per model |

The largest risk is v15: about 5.3 days in one process, estimated (a supervisor judgement, unmeasured) from cumulative training rows per fold to the power 0.8. v14's search exceeded 6.5 GB, the chain's cap, so the run needs v14's cap (Q9); wider stored predictions could exceed even that. Claimed trials cannot restart, so a late crash (a host reboot once killed v14 early) can lose the whole run to a fresh id. Other jobs too long for the daytime gap also need an approved hold. New loops log stage start and end, done/total, rate, ETA, exclusions and RSS to stderr. Scratch goes under `/tmp`.

## 8. Slices

Each adds at most about 149 production lines, else is split. Tests use synthetic fixtures and **independent oracles** (hand-computed counts, dates, accounts, pass rows). Each windows slice runs a shifted window (say 2018-2020, outer 2021) through its path, so a leftover literal fails.

Refusals are acceptance criteria for **planned** code. W0a and W0b are new manual CLIs (`experiments.widen_coverage`, `experiments.tier4_oos_check`); the rest use existing runners.

**Common failure semantics** for run-path slices. R1, in order: prereg guard, spec and `windows` (`INVALID_EXPERIMENT_SPEC`, `windows_invalid`), bounded run, config, identity binding, snapshot, tables, population. R2: a late failure publishes no summary or report; completed receipts stay. R3: no new randomness. R4: atomic receipts hash what was loaded, adding the windows block and v15 plan, panel and snapshot ids; changed input refuses. R5: model and arm id rules unchanged. R6: every year, a month's decisions are written before its labels are read; outer follows frozen tuning.

| Slice | Path added; extra failure semantics | After |
| --- | --- | --- |
| W0a | Coverage report. Refuses unbound snapshot or empty population; whole report or none; no randomness or outcomes | - |
| W0b | Tier-4 check. Refuses in order: missing columns or inputs, fold rows, v2 equality, refit; fail receipt with counts, nonzero exit | - |
| W1 | Walking skeleton: windows module, `size_pnl_driver`, `_pool`; M0 inner and outer on shifted fixtures | - |
| W2 | Pre-selection M0 binding in `size_pnl_sources`/`_inputs`; non-M0 arm refuses; seal still required | W1 |
| W3a | EXP-189 driver, flex, F store, tuning sites. A window year without F pins refuses before quotes | W2 |
| W3b | EXP-189 report, success, band, diag. A missing period refuses the report, never drops | W3a |
| W4 | EXP-188 contrast, report, assemble, synthetic bounds, pool label | W2 |
| W5 | EXP-190 folds, run, Y0: sealed years from the plan, training-id parity kept (`fold_parity_mismatch`); spec-path option for the new id | - |
| W6 | EXP-190 B3 pre-selection in binding, B3, run: `selection_absent` only when declared | W5 |
| W7 | EXP-190 periods in calibration, arm tables, stage A; thresholds from spec; empty period `not_testable` | W6 |
| W8 | EXP-191 `size_mw_*` windows, with its owner; unbuilt slices should take periods now | W3a |
| W9 | Check every chain or regime read cap against 467 MiB, raising any too small: 256 MiB in `size_pnl_tables` and `size_width_f_chains` (too small for that object), Y0's 512 MiB, and `_REGIME_MAX_OBJECT_BYTES` (64 MiB, `features/panel_row_inputs`). `size_pnl_tables`, `size_width_f_chains`, Y0 and `panel_row_inputs` are outside the panel closure; its own `magnitude_panel_daily` takes the cap as an argument and is not edited. These are decode caps, not process memory caps; above them `RESOURCE_LIMIT_EXCEEDED` | E2; before step 2 |
| P1-P4 | Spec and design PRs: new EXP-190 id, EXP-189 A3, EXP-188, EXP-191 | own code; chain, W0a, W0b |

No slice gates the chain. W0a, W0b, W1 and W5 start in parallel. Draft P1-P4 early, since spec files need CodeRabbit. Step 2 needs W2, W5 and W6. W1, W2 and W5 add `experiments/ARCHITECTURE.md` contract lines, word-neutral if it is at its ceiling.

| New or newly produced artifact | Producer | Schema |
| --- | --- | --- |
| `smvvol_pins` | E1 | section 1.1 |
| `capture_manifest.json` | E2 | `widen_capture.v1`: section 1.1 fields, largest bytes per table |
| step markers and logs | chain | `.started`/`.done`; exit, elapsed, peak |
| `coverage.json` | W0a | `widen_coverage.v1`: per-year section 2 counts, shares, snapshot and event-id hashes |
| `tier4_oos.json` | W0b | `tier4_oos.v1`: per producer-year row checks, sampled folds, max difference, late-label counts, input hashes, status |

Others keep existing schemas: from the chain, the crush snapshot (adding per-year counts), v15 plan, seal, panel, `config15.json` and `expected.json`; from the v15 run, selection and trial arrays; from each run, receipts (adding `windows`), decisions and reports; from EXP-188's runbook, the gate-inputs table; from the new-id EXP-190 run, the `fit_YYYY.json` EXP-191 pins. A diagnostic without a defined statistic is stored as raw rows and never blocks.

## 9. Questions for the user

Settled: data snapshot, years 2016-2025 (so v15 inner folds 2016-2024), capture order. Brackets name the work each question blocks.

1. **Order** [W2, W6]. Default: yours, with early seal and pre-selection binding. Alternative: v15 first, which drops that mode and lets EXP-190 test B3 across years, but delays 190 and 189 about 6 days.
2. **Nightly** [chain; v15 run]. Default: you approve a hold for the chain (about 1 day), later one for the v15 run and report (about 6 days, stale board), each with catch-up. Alternatives: pause the chain at nightlies, leaving gaps; or run both, breaking the one-heavy-job rule and risking memory loss of either.
3. **M0 look-ahead** [P1-P4]. Default: accept pre-2023 M0 if section 3 passes, printing both caveats. Alternative: selection look-ahead disqualifies it, so 188, 189 and 191 are not widened.
4. **Decision day** [W0a]. Default: entry at the last pre-print close, as registered. D-1 pricing has far less chain coverage (supervisor: 14-36% for 2018-2023, none earlier), so is a separate experiment after another backfill.
5. **EXP-190 breadth** [W7, P1]. Default: also widen scored periods, proportional thresholds, since `Y0` alone adds no scored evidence. Alternative (the supervisor plan's): `Y0` only, less code.
6. **Yearly sign rules** [P2-P4]. Default: keep "every scored period", stricter with more years. Alternative: a share of years, fixed before the runs.
7. **EXP-190 id** [W5, P1]. Default: new id. Alternative: amend EXP-190 after its Stage B is run or dropped.
8. **Left narrow** [W4, P3]. Default: straddle on 2025 only (earlier years need unapproved per-year gate refits); synthetic T11 on 2023-24 (a control; widening adds about 10 h).
9. **v15 limits** [chain start; v15 run]. Default: section 1.2's values; you approve new sealed limits before the chain; the run, which cannot fit 6.5 GB, keeps v14's 12.5 plus 6 GB swap cap, no higher.
10. **2015 reads** [W0b, P4]. EXP-191's bias correction uses M0 and labels from the 12 months before each month. Default: allow stored 2015 reads (no chains, nothing scored). Alternative: use only rows from 2016, with ratio 1 until it has 500.
