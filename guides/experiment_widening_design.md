# Widening EXP-188 to EXP-191 to the backfilled years (design)

**Design only.** User decisions, 2026-11-28: widen all four and **fully re-capture the research store**, not overlay chains. Data is **final**: shadow generation 106, `snap_edfda0239eb7feede2f5e06977fa8a57`; no 2015-17 pull or third rebuild. Years are **2016-2025**; 2015 is out of scope for now. The size search is re-sealed as **v15**. v14 (closure, store, `config7.json`), registered results, SIZE search modules and the `experiments/size_panel.py` source closure stay untouched. The text assumes section 9's defaults.

## 1. Program order

1. **Capture**, ending with v15 **sealed** (no fits).
2. **EXP-190 wide**: fresh post-hoc Stage A.
3. **EXP-189 Amendment 3**.
4. **v15 search** (EXP-188 widened) and report, then the EXP-188 re-score.
5. **EXP-191** on v15.

**Seal and run are split**: EXP-190 needs a sealed SIZE panel on its snapshot; EXP-189's source adapter (EXP-188's) binds the seal and refuses without the selection record `run` produces (`selection_missing`). So steps 2 and 3 use sealed, unrun v15 through a **pre-selection binding** (W2, W6): M0 only for EXP-189; EXP-190's baseline B3, a flag and never a gate, is `not_testable` (`selection_absent`). The spec declares the mode, which never reads a selection; a missing record never infers it. Readers open the catalog read-only. v15 later runs from the pinned worktree that sealed it.

### 1.1 Capture order (user decision)

Speed comes only from ordering. **Not allowed:** raised memory caps, parallel heavy steps, skipped or incremental steps, code optimisation. No v14 history, panel or receipt is reused. Capture scripts are supervisor tooling.

**Early, before this design merges:**

- **E1, smoothed-vol re-import** (model A's fill inputs): `tools/orats_smoothed_vol.py` at a recorded commit, from raw ORATS bodies into a **new** `orats_smoothed_vol_v5`, with a new work dir. It does not read the research store. With no year option, it reads every cached `hist/strikes` and `hist/cores` body; no fetch runs beside it. v5 must show quotes and rates, with non-null required fields, for every month of 2016-2025. A missing month or nonzero exit pins nothing and goes to the user (the chain does not read v5). It started 2026-11-28 23:10Z (`/root/rebuild-logs/widen/reimport_v5.sh`); its raw cache includes 2016 quotes pulled that day, still to be confirmed in the output. The manifest sha will be in `reimport_v5.manifest.sha256`. v4 (88 min, 2.9 GB; quotes from 2017) stays.
- **E2, new private root** (`super_size/v2wide3/root`, never `v2mid2/root`): `copy_root` (catalog backup and snapshot closure), then create, pin, head, refs at generation 106, with matching manifest hashes. The closure is 534 objects, 3.2 GB, plus a 10.1 GB catalog; v14's source had 252,792 objects, so E2 also checks that every table of v14's source is present. Beyond the drafted `copy_root_v3.sh` it needs `glue.py`, `params.json` with a new scope such as `frozen-v2wide3` (head refuses an existing one), the holdout-patch helper and a worktree. These steps must not need the new event list; a helper that does is fixed, never fed v14's list.

**After merge, one chain:** one script, no gaps, each step under `bounded_run --heavy --max-rss-gb 6.5`, stopping at the first failure. A rerun skips `.done` steps and restarts at the failed one with unchanged inputs and caps. But a once-only step (bounds, history, panel, crush targets, register, seal) left `.started` without `.done` aborts the rerun: remove the marker only after proving nothing was written, else use a fresh root or id. Past peaks are sampled process-tree maxima.

| Chain step, in order | Past time | Past peak |
| --- | --- | --- |
| manifest, bounds refresh | 3,703 s | 1.4 GB (mid-size only) |
| plan, choose (event list, history limits) | unmeasured | unmeasured |
| limits, history | 5.0 h | 2.0 GB |
| panel, training from 2010 | 9.5-10.8 h | 3.2 GB |
| crush targets (labels join on event id, ticker, date, session) | 32 min | 2.0 GB (own report) |
| requests, resolve, requests, check | 1.25 h | 2.6 GB |
| preflight, register, verify, seal | 1.4 h; 5, 2, 6 min | 3.3, 3.9, 0.8, 4.2 GB |

About 20 hours; past peaks fit 6.5 GB. Bounds reports the latest labelled session and stops if 2025 is incomplete (the legacy import skipped native computed-moves capture).

**`event_ids.txt`** is re-derived by v14's `plan` rule on the **bounds child snapshot**, never copied or hand-edited: the platform's `load_population` at holdout month 2026-10 (excluding holdouts); dates from 2010-01-01 to before 2026-01-01, less tickers the manifest step dropped; then the ids `eligible_history.plan_targets` retains (grouped ticker embargo, lead 1, history from 2007-02-01). Drops are recorded by reason, an unaccounted event refuses, and `choose` promotes once. It includes training years.

**What the early runs pin:**

- E1 records `smvvol_pins`: tool commit and version, `manifest.json` sha256 and units, per-file sha256s (`{files, manifest_sha256}`). Model A spec PRs (EXP-189 A3, EXP-191) point `reingest.path`, `tool_version`, `manifest_sha256`, `manifest_units` at v5 and pass these as `--f-pins`, whose hashes receipts bind; the two prereg tests pinning v4 move too. Registered specs and A1 blocks keep v4; widened runs read only v5. Latest-body dedup may change 2023-25 values, which reports say. P2 checks whether `fvf_id` depends on the re-import.
- E2 writes source generation, snapshot id, manifest hash, frozen head, object count and commit to `capture_manifest.json`; the chain refuses a different frozen head. v15 does **not** register `snap_edfda...`: it, `config15.snapshot_id` and `production_hash` name the child snapshot bounds publishes. Spec PRs bind that through the sealed plan.

### 1.2 What v15 holds fixed

Grid (129 candidates), blends, pair `extra_refits` (ids re-resolved), `training_start` 2010-01-01, `labels_before` 2026-01-15, holdout month 2026-10, one worker. Changed: experiment id, snapshot, `inner_years = {"2025": [2016..2024]}`, `max_fits`, limits (v14's 48 h job and parent wall limits are too small). The gapless chain cannot wait, so the user approves new wall and panel metadata limits (not memory caps) **before it starts**. A measurement that does not fit stops the chain before the next step; no sealed limit is enlarged.

## 2. Year ranges and data coverage

The supervisor counted put chains at entry **and** exit for 67-76% of events in each of 2016-2025, none in 2015. Entry is the last pre-print close (AMC: event day; BMO: prior session), exit the first post-print close. The backfill is described as fetching E-1/E+1, so the count may define entry differently. **After the chain**, W0a recounts with the experiments' `windows()`, per year over admitted panel events: both chain keys; then also both tier-4 forecasts; then also a crush label. It reads no outcome and moves no window; a year under 0.45 chain share (EXP-190's floor) goes to the user before any experiment row. Joint shares are lower and **unmeasured**.

| Experiment | Data, tuning or selection | Scored periods |
| --- | --- | --- |
| EXP-188 / v15 | pools from 2016; v15 inner folds 2016-2024 | inner 2016H2-2024; outer 2025; straddle 2025 only |
| EXP-189 A3 | pools from 2016; tune on 2016H2-2024 | 2016H2, each year 2017-2024, 2025 (outer) |
| EXP-190 | `Y0` by its unchanged rule on v15 (chain floor, 3 training years) | `Y0`H2, each year `Y0+1..2025` (Q5) |
| EXP-191 | E, pools, tuning from 2016; bias correction (Q10) | as EXP-189 |

EXP-191's `Q_raw` starts no earlier than `Y0` (it needs a fit per year). 2025 is not blind.

## 3. Are pre-2023 tier-4 forecasts out of sample?

All four experiments rest on M0. By code, `engine/data/features/tier4.py` is causal by monthly folds from 2013: `fit_fold` trains only on earlier events. That does not check stored rows (rebuilt 2026-11-28).

**Check (W0b, after the chain)** for `pred_abs_move` and `pred_iv_crush_30`, every year 2016-2025, plus 2015 if Q10 allows:

1. Every non-null row has `fold_start` equal to its event month's first day, and the expected model id. If v2 lacks these columns, read the pinned legacy tier-4 table and require equality with v2 on every key.
2. Independent oracle for **every monthly fold** holding a non-null row: a standalone fit (not `fit_fold`) on panel rows dated before `fold_start`, with the registered recipe and seed, must match all that month's predictions within 1e-6. No month is sampled. Time unmeasured (a full tier-4 build took 21 min); heavy, under the 6.5 GB cap.

It does not hold the chain but must pass before any experiment's PLANNED row. A failure goes to the user. Passing proves **fit** causality only. Every widened report prints two remaining look-aheads: the champion's features and hyperparameters were chosen with later data, and a month's model may train on a label printed after an early-month event's entry close (the check counts these).

## 4. Config changes and code changes

**Config or data only:** v15 request and run files, snapshot configs and pins, EXP-191's `Q_raw` fit hashes, and the gate-inputs table for the new 2025 admitted list (the through-2024 gate fold stays pinned).

**Code:** 2023-2025 literals in `size_pnl_*`, `size_width_*`, `size_quantile_*` (whose parity demands exactly 2023-2025 sealed folds, so v15 would refuse) and `size_mw_*` (required-positive becomes the latest period). Section 8 assigns them; text search may miss some, so each slice searches its files. Production-gate modules (`size_pnl_gate_*`, `_gprod*`) keep 2025.

**Mechanism.** Each spec gains a `windows` block (`data_start`, `inner_end`, `emit_from`, `outer_year`, period bounds), the rest derived. A new module parses it with standard-library dates and the existing spec loader; it is not named `size_width_*` (model A hashes that file set) or imported by the panel closure. A missing or inconsistent block refuses. Registered runs reproduce from pinned commits; spec PRs re-pin moved source hashes.

## 5. What widening changes per experiment

Rules are unchanged unless named here.

- **EXP-188.** "Every full year" spans up to eight years (Q6). M1-M3 are chosen on all inner years, so inner results are in-sample for selection. G_PROD was fitted through 2024, so H2 and H3 rest on 2025.
- **EXP-189.** Condition (a) applies to each scored period; the 2-of-7 and breakeven conditions stay on 2025. Model A's fills postdate every period.
- **EXP-190.** Selected configurations and calibration history change, so 2023H2-2025 numbers can move; the `Y0`=2023 report stays registered. "8 of 10" quarters becomes `ceil(0.8 n)`, "5 of 10" `ceil(0.5 n)`. Stage B is not widened.
- **EXP-191.** Unregistered, so design and spec change first: periods, "each of 2023H2, 2024 and 2025" becomes each scored period ("2025 above 0" stays), fit hashes, bias-correction reads. M3, E-log and N-log come from finished v15. Its own open Q10 (`Q_raw` order) is unchanged.

## 6. Registration and ledger

Every widened run is **post-hoc** (2023-2025 results were seen). Reports say so and print the store change, section 3's caveats and the fill-date caveat. Registered results and rows stay.

- **v15** registers natively in its private catalog (`--no-ledger`, as v14).
- **EXP-188, EXP-189:** one amendment each (EXP-189's is 3), originals under `preregistered_original`, one new PLANNED row each (rows stay amendments plus one).
- **EXP-190:** a **new id** and spec file with its own PLANNED row: editing the old spec would move the hash its open Stage B must match (Q7).
- **EXP-191:** its first row, on the widened spec.

Per experiment: run-path code, spec PR (`windows`, pins, `preregistered_at`), the supervisor's row, 50-ticker `--no-ledger` smoke, then the full run in a fresh out-dir from that commit. Never register while a run from older code has stages left. No agent writes `LEDGER.csv`.

## 7. Heavy compute and the nightly

One heavy job at a time under `bounded_run --heavy`, never beside the nightly (00:15 ET). The chain does not fit between two nightlies (Q2).

| Run | Past | Wide estimate | Memory seen |
| --- | --- | --- | --- |
| EXP-190 Stage A | 2 h 44 min | 8-13 h | 5.8 GB, under an 8 GiB watchdog; raising it needs the user |
| EXP-189 A3 | 5.5 h inner, 2.5 h outer | 20-30 h | about 5 GB |
| v15 run | v14 39.5 h | about 127 h | v14 tree 10.6 GB plus 2.5 GB swap; cap 12.5 plus 6 GB |
| v15 report | 5.7 h | 15-20 h | v14 tree 8.5 GB |
| EXP-188 re-score | 7.5 h inner, 4.8 h outer, 4.7 h T11 | 28-35 h, T11 unwidened | wider unmeasured |
| EXP-191 | 48 h ceiling | about 140 h; double with `spread050` | about 5 GB per model |

The largest risk is v15: about 5.3 days in one process (a supervisor scaling of training rows to the power 0.8, unmeasured). It needs v14's cap (Q9), which wider predictions could exceed; claimed trials cannot restart, so a late crash can cost the whole run. Other jobs too long for the daytime gap also need an approved nightly hold. Scratch goes under `/tmp`.

## 8. Slices

Each adds at most about 149 production lines. Tests use synthetic fixtures and **independent oracles** (hand-computed counts, dates, accounts, pass rows). Windows slices run a shifted window, so leftover literals fail. Refusals are acceptance criteria for **planned** code. W0a and W0b are new manual CLIs (`experiments.widen_coverage`, `experiments.tier4_oos_check`); others use existing runners.

**Common failure semantics** for run-path slices. R1, in order: prereg guard, spec and `windows` (`INVALID_EXPERIMENT_SPEC`, `windows_invalid`), bounded run, config, identity binding, snapshot, tables, population. R2: late failure publishes no summary or report; completed receipts stay. R3: no new randomness. R4: atomic receipts hash what was loaded, adding the windows block and v15 plan, panel and snapshot ids; changed input refuses. R5: model and arm id rules unchanged. R6: a month's decisions are written before its labels are read; outer follows frozen tuning.

**Logging:** each code slice's stderr gives stage start and end with elapsed time, RSS at stage boundaries, and its entry's items at a bounded cadence. Estimates are added code/test lines and doc words.

| Slice | Path added; extra failure semantics; stderr items | Code/test/doc | After |
| --- | --- | --- | --- |
| W0a | Coverage report. Refuses unbound snapshot or empty population; whole report or none; no randomness or outcomes. Log: years done/total, ETA, drops by reason | 110/130/20 | - |
| W0b | Tier-4 check. Refuses in order: columns or inputs, fold rows, v2 equality, refit; fail receipt, nonzero exit. Log: folds done/total, rate, ETA, failures | 140/170/20 | - |
| W1 | Walking skeleton: windows module, `size_pnl_driver`, `_pool`; M0 inner and outer. Log: window chosen, months done/total, ETA | 140/180/40 | - |
| W2 | Pre-selection M0 binding in `size_pnl_sources`/`_inputs`; non-M0 arm refuses; seal required. Log: binding mode, refusals | 90/130/30 | W1 |
| W3a | EXP-189 driver, flex, F store, tuning; a year lacking F pins refuses before quotes. Log: months and quote files done/total, ETA | 130/160/10 | W2 |
| W3b | EXP-189 report, success, band, diag; a missing period refuses, never drops. Log: periods, missing ones | 110/140/10 | W3a |
| W4 | EXP-188 contrast, report, assemble, synthetic bounds, pool label; missing period as W3b. Log: sections, `not_testable` reasons | 110/130/10 | W2 |
| W5 | EXP-190 folds, run, Y0: sealed years from plan, parity kept (`fold_parity_mismatch`); spec-path option. Log: Y0 years, folds | 100/130/30 | - |
| W6 | EXP-190 B3 pre-selection in binding, B3, run; `selection_absent` only when declared. Log: B3 mode, reason | 70/100/10 | W5 |
| W7 | EXP-190 periods in calibration, arm tables, stage A; spec thresholds; empty period `not_testable`. Log: periods done/total, ETA | 130/160/10 | W6 |
| W8 | EXP-191 `size_mw_*` windows, with its owner (unbuilt slices take periods now). Log: arms, months done/total, ETA | 90/130/20 | W3a |
| W9 | Chain or regime read caps against the 467 MiB largest object: raise any too small, such as 256 MiB in `size_pnl_tables` and `size_width_f_chains`; check Y0's 512 MiB and `features/panel_row_inputs`' 64 MiB. All are outside the panel closure; its `magnitude_panel_daily` takes the cap as argument, unedited. Decode caps only; above them `RESOURCE_LIMIT_EXCEEDED`. Log: partitions read, caps | 30/60/20 | before step 2 |
| P1 | EXP-190 new-id spec; no code, same registration refusals | 0/20/600 | W5-W7, checks |
| P2 | EXP-189 A3 design and spec, as P1 | 0/20/600 | W3b, checks |
| P3 | EXP-188 amendment, as P1 | 0/20/500 | W4, checks |
| P4 | EXP-191 design and spec, as P1 | 0/10/600 | W8, checks |

"Checks" are the chain, W0a and W0b. No slice gates the chain. Draft P1-P4 early; spec files need CodeRabbit. Step 2 needs W2, W5, W6, W9. W1, W2 and W5 add `experiments/ARCHITECTURE.md` contract lines, word-neutral if at its ceiling.

New artifacts: E1's `smvvol_pins` (section 1.1); E2's `capture_manifest.json` (`widen_capture.v1`: section 1.1 fields, largest bytes per table); the chain's step markers and logs (exit, elapsed, peak); W0a's `coverage.json` (`widen_coverage.v1`: per-year counts, shares, snapshot and event-id hashes); W0b's `tier4_oos.json` (`tier4_oos.v1`: row checks, per-fold differences, late-label counts, input hashes, status). Others keep existing schemas: the chain produces the event list, crush snapshot (adding per-year counts), v15 plan, seal, panel, `config15.json` and `expected.json`; v15 its selection and trial arrays; each run its receipts (adding `windows`), decisions and reports; EXP-188's runbook the gate-inputs table; the new-id EXP-190 run the `fit_YYYY.json` EXP-191 pins. Undefined diagnostics are stored as raw rows and never block.

## 9. Questions for the user

Settled: snapshot, years, capture order. Brackets name blocked work.

1. **Order** [W2, W6]. Default: yours. Alternative: v15 first: no pre-selection and B3 testable, but 190 and 189 wait about 6 days.
2. **Nightly** [chain; v15 run]. Default: you approve a hold for the chain (about 1 day), later one for v15 run and report (about 6 days, stale board), each with catch-up. Alternatives: pause the chain at nightlies, leaving gaps; or run both, breaking the one-heavy-job rule and risking memory loss of either.
3. **M0 look-ahead** [P1-P4]. Default: accept pre-2023 M0 if section 3 passes, printing both caveats. Alternative: selection look-ahead disqualifies it: 188, 189, 191 are not widened.
4. **Decision day** [W0a]. Default: entry at the last pre-print close, as registered. D-1 pricing has far less chain coverage (supervisor: 14-36% for 2018-2023, none earlier): a separate experiment after another backfill.
5. **EXP-190 breadth** [W7, P1]. Default: also widen scored periods with proportional thresholds, since `Y0` alone adds no scored evidence. Alternative (supervisor plan's): `Y0` only, less code.
6. **Yearly sign rules** [P2-P4]. Default: keep "every scored period", stricter with more years. Alternative: a share of years, fixed beforehand.
7. **EXP-190 id** [W5, P1]. Default: new id. Alternative: amend it after its Stage B is run or dropped.
8. **Left narrow** [W4, P3]. Default: straddle 2025 only (earlier years need unapproved per-year gate refits); synthetic T11 2023-24 (a control; widening adds about 10 h).
9. **v15 limits** [chain start; v15 run]. Default: section 1.2's values; you approve new sealed limits before the chain; the run keeps v14's 12.5 plus 6 GB swap cap, no higher.
10. **2015 reads** [W0b, P4]. EXP-191's bias correction uses M0 and labels from the prior 12 months. Default: allow stored 2015 reads (no chains, nothing scored). Alternative: only rows from 2016, ratio 1 until 500 exist.
