"""EXP-190 Q6b Stage A driver (caller size_quantile_run checks Y0). Q and Q_raw are judged against B0, with CRPS for
Q, Q_raw, B0 and the reported S, B1, B2, B3 (size_quantile_reported). Q4 option B: an in-period event with no label
stays in the denominator, unpaired. Not included: y0 check, B0 conditional value, unconditional width terciles.
Years unchecked vs Y0 (#2947). out_dir/fits, out_dir/stage_a_report.json; size_quantile_stage_a.v4: inputs, status,
reasons, arm_verdicts, fit_status, selection_period_disclosure, not_included, floor_report, arms, crps_exclusions,
unlabelled_in_period, reported, arm_s, headline_flags, crps_rows (in-period CRPS, seven frames), content_hash.
inputs.windows is the spec's windows block (stage_a_windows refuses unless it agrees with the periods and quarters)."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from engine.v2.foundation import content_hash, ensure_directory, fsync_directory
from engine.v2.ops.errors import fail
from engine.v2.research.progress import decision, stage
from experiments import size_pnl_inputs
from experiments.experiment_windows import REGISTERED, parse_windows
from experiments.size_pnl_contrast import RESAMPLES, SEED
from experiments.size_pnl_prereg import _read_bounded
from experiments.size_pnl_readers import read_labels, read_production
from experiments.size_quantile_arm_s import fit_arm_s
from experiments.size_quantile_arm_tables import MIN_SCORED_SHARE, period_quarters, required_quarters
from experiments.size_quantile_arm_verdict import judge_arm, stage_a_verdict
from experiments.size_quantile_b3 import b3_quantiles, bind_series
from experiments.size_quantile_baselines import band_quantiles, implied_quantiles, lead1_decision_dates, pool_quantiles
from experiments.size_quantile_binding import bind_b3
from experiments.size_quantile_calibration import (MIN_TAIL, QCOLS, calibrate, predictions_from_receipts,
                                                  score_crps)
from experiments.size_quantile_folds import annual_folds
from experiments.size_quantile_pool import SERIAL, admit
from experiments.size_quantile_prereg import SPEC_PATH, load_spec, require_preregistration
from experiments.size_quantile_reported import headline_flags, implied_table, reported_tables, s_frames
from experiments.size_quantile_sources import training_labels
from experiments.size_quantile_walk import fit_walk_forward

SCHEMA, REPORT, MAX_REPORT_BYTES = "size_quantile_stage_a.v4", "stage_a_report.json", 512 << 20
NOT_INCLUDED = ["y0_check", "b0_conditional_value", "unconditional_width_terciles"]
FIT_FAILED = {"status": "not_testable", "reasons": ["Q:fit_failed", "Q_raw:fit_failed"],
              "arms": {"Q": "not_testable", "Q_raw": "not_testable"}}
NOT_SCORED = dict(verdict=FIT_FAILED, results={}, floors=[], exclusions=[], labels_hash=None, b0_hash=None,
                  b1b2_hash=None, unlabelled=None, per_year={}, reported={}, arm_s={}, headline_flags=[], crps_rows=[])

def _refuse(reason, message):
    return fail("EXPERIMENT_IDENTITY_CONFLICT", f"{reason}: {message}", details={"reason": reason})

def _plain(value):
    return json.loads(json.dumps(value, default=lambda item: item.to_dict("records") if isinstance(item, pd.DataFrame)
                                 else item.tolist()), parse_constant=lambda _: None)

def stage_a_windows(spec):
    """The spec's Windows, refused (windows_invalid) unless its periods and stated quarters agree with Stage A and
    its stage_a.min_scored_share is a number above 0 and at most 1. The floor is the spec's, not the code's."""
    def bad(rule):
        return fail("INVALID_EXPERIMENT_SPEC", f"windows invalid: {rule}", details={"reason": "windows_invalid"})
    w = parse_windows(spec)
    y0 = int(w.emit_from[:4])
    want = [(f"{y0}H2", f"{y0}-07-01", f"{y0 + 1}-01-01")] + [(str(y), f"{y}-01-01", f"{y + 1}-01-01")
                                                              for y in range(y0 + 1, w.outer_year + 1)]
    if list(w.periods) != want:
        raise bad("periods must be the second half of Y0, then each calendar year up to outer_year")
    names, block = [n for n, _, _ in w.periods], spec.get("stage_a")
    block = block if isinstance(block, dict) else {}
    n = sum(len(qs) for qs in period_quarters(w).values())
    if block.get("periods") != names or type(block.get("quarters")) is not int or block["quarters"] != n:
        raise bad("stage_a periods and quarters must agree with the windows")
    floor = block.get("min_scored_share")
    if not (type(floor) in (int, float) and 0 < floor <= 1):
        raise bad("stage_a.min_scored_share must be a number above 0 and at most 1")
    if floor != MIN_SCORED_SHARE:
        decision("quantile windows", f"min_scored_share={floor} from the spec")
    accuracy, calibration = required_quarters(n)
    decision("quantile windows", f"periods={names} quarters={n} accuracy_quarters>={accuracy} "
             f"calibration_quarters>={calibration}")
    return w


def walk_start(spec, windows) -> int:
    """The walk-forward's first year: walk_forward.y0 when the spec pins it (A1d), else the emit_from year. A pinned
    value must be an int (not a bool) from 1900 to the emit_from year; refused windows_invalid otherwise."""
    first = int(windows.emit_from[:4])
    walk = spec.get("walk_forward")
    if isinstance(walk, dict) and "y0" in walk:
        value = walk["y0"]
        if not (type(value) is int and 1900 <= value <= first):
            raise fail("INVALID_EXPERIMENT_SPEC", f"windows invalid: walk_forward.y0 must be an int from 1900 to {first}",
                       details={"reason": "windows_invalid"})
        return value
    return first


def _in_period(sealed, targets, windows=REGISTERED):
    """Admitted event ids whose event date is in the windows (emit_from up to outer_end); ``targets`` is the target
    events indexed by event_id."""
    lo, hi = pd.Timestamp(windows.emit_from), pd.Timestamp(windows.outer_end)
    return [e["event_id"] for e in sealed["events"] if lo <= pd.Timestamp(targets.at[e["event_id"], "event_date"]) < hi]


def check_decision_dates(sealed, years, windows=REGISTERED):
    """Refuse (decision_date_invalid) before any fit or label read unless every event a fit or Stage A scoring can
    touch has a valid lead-1 decision date: every annual fold's evaluation event and every in-period event."""
    targets = pd.DataFrame(sealed["context"]["target_events"]).set_index("event_id")
    ids = {e for fold in annual_folds(sealed, years).values() for e in fold["evaluation_event_ids"]}
    ids |= set(_in_period(sealed, targets, windows))
    lead1_decision_dates(sealed["context"]["target_events"], sorted(ids))


def _score(sealed, walk, production, fetch, admitted, s_results, implied, b3, windows, pool, min_scored_share):
    """Step 5, after an all-ok walk and the arm S fits: admitted labels, calibration, CRPS, the verdicts and the
    reported tables. Returns a dict of the report's pieces."""
    predictions = predictions_from_receipts(walk)
    targets = pd.DataFrame(sealed["context"]["target_events"]).set_index("event_id")
    in_period = _in_period(sealed, targets, windows)
    ids = sorted(set(predictions.index) | set(in_period))
    with stage("stage A inputs"):
        moves = training_labels(sealed, [e["event_id"] for e in sealed["events"]], sealed["evaluation_labels_before"])
        frame = moves[moves["event_id"].astype(str).isin(ids)]
        y = pd.Series(frame["absolute_move_pct"].to_numpy(float), index=frame["event_id"].astype(str))
        available = pd.Series(frame["target_available_on"].to_numpy(object), index=frame["event_id"].astype(str))
        labels_hash = content_hash(sorted(_plain(frame[["event_id", "absolute_move_pct"]].values.tolist())))
        # B1/B2 donors need only the move label and its availability, so they never read crush (read_labels).
        donors = moves.rename(columns={"absolute_move_pct": "abs_move"})
        donors = donors.set_index(donors["event_id"].astype(str))
        b1b2_hash = content_hash(sorted(_plain([[str(e), float(a), str(t)] for e, a, t in
                                                zip(moves["event_id"], moves["absolute_move_pct"],
                                                    moves["target_available_on"])])))
    in_set = set(in_period)  # Q4 option B: an in-period event with no label stays in the denominator, never paired
    unlabelled = [e for e in ids if e not in in_set and not np.isfinite(y.get(e, np.nan))]  # outside the periods
    per_year = {str(yr): sum(pd.Timestamp(targets.at[e, "event_date"]).year == yr for e in in_period
                             if not np.isfinite(y.get(e, np.nan)))
                for yr in range(int(windows.emit_from[:4]), windows.outer_year + 1)}
    decision("quantile stage A", f"labels requested={len(ids)} qualified={len(frame)} in_period={len(in_period)} "
             f"unlabelled={len(unlabelled)} unlabelled_in_period={per_year}")
    m3 = b3["series"].reindex(ids).to_numpy(float) if b3["rule"] == "v14_mae_winner" else np.nan
    events = targets.loc[ids, ["event_date", "ticker", "label_end"]].assign(y=y.reindex(ids).to_numpy(float),
        available=available.reindex(ids).to_numpy(object),
        pred_move=production["frame"]["pred_move"].reindex(ids).to_numpy(float), m0=lambda d: d["pred_move"],
        m3=m3, implied_move=implied["implied_move"].reindex(ids).to_numpy(float))
    events["decision_date"] = lead1_decision_dates(sealed["context"]["target_events"], events.index)
    arms, pools, floors = calibrate(predictions, events)
    with stage("stage A CRPS and verdicts"):
        labels = read_labels(fetch, admitted)  # after the walk: predictions are written before outcomes are read
        b0_hash = content_hash(sorted(_plain(labels[["abs_move", "crush_pct_iv30", "available"]].reset_index()
                                             .values.tolist())))
        raw = pd.concat([pd.DataFrame(np.asarray(r["raw"]["{}x{}".format(*r["configuration"])], float),
                                      index=r["event_ids"], columns=QCOLS) for r in walk.values()])
        s_frame, s_raw, years = s_frames(s_results)
        frames = {"Q": arms["Q"], "Q_raw": arms["Q_raw"], "B0": pool_quantiles(production["frame"], labels, events),
                  "S": s_frame, "B1": band_quantiles(production["frame"], donors, events),
                  "B2": implied_quantiles(implied, donors, events),
                  "B3": b3_quantiles(production["frame"], labels, events, b3)}
        scored, exclusions, extra = score_crps(frames, events, pools, windows, pool)
        results = {}
        for arm in ("Q", "Q_raw"):
            arm_frame = scored[arm]
            ev = events.loc[arm_frame.index]
            ok = arm_frame["reason"].isna().to_numpy() & np.isfinite(ev["y"].to_numpy(float))
            # the later of label_end+1 and the native availability date
            ended = pd.to_datetime(ev["label_end"].to_numpy()[ok]) + pd.Timedelta(days=1)
            native_dates = pd.to_datetime(ev["available"].to_numpy()[ok])
            history = pd.DataFrame({"q50": arm_frame["q50"].to_numpy(float)[ok], "y": ev["y"].to_numpy(float)[ok],
                                    "label_available": np.maximum(ended.to_numpy(), native_dates.to_numpy())})
            results[arm] = judge_arm(arm, arm_frame, scored["B0"], events, history, raw=raw, windows=windows,
                                     min_scored_share=min_scored_share)
        verdict = stage_a_verdict(results["Q"], results["Q_raw"])
        reported = reported_tables(scored, scored["B0"], events, s_raw, windows, min_scored_share=min_scored_share)
        flags = headline_flags(results, scored, events)
        crps = pd.DataFrame({name: scored[name]["crps"] for name in frames}).reindex(in_period)
        crps_rows = [{"event_id": e, **row} for e, row in crps.to_dict("index").items()]
    return {"verdict": verdict, "results": results, "floors": [*floors.to_dict("records"), *extra],
            "exclusions": exclusions, "labels_hash": labels_hash, "b0_hash": b0_hash, "b1b2_hash": b1b2_hash,
            "unlabelled": unlabelled,
            "per_year": per_year, "reported": reported, "arm_s": years, "headline_flags": flags, "crps_rows": crps_rows}

def _publish(out_dir, body, name=REPORT, reason="stage_a_report_changed"):
    """Atomic and immutable (os.link never overwrites): identical existing bytes are a replay; returns the document."""
    data = json.dumps({**(plain := _plain(body)), "content_hash": content_hash(plain)}, sort_keys=True,
                      allow_nan=False).encode()
    ensure_directory(out_dir)
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, out_dir / name)
        except FileExistsError:
            try:
                if _read_bounded(out_dir / name, MAX_REPORT_BYTES).encode("utf-8") != data:
                    raise ValueError("report bytes differ")
            except (OSError, ValueError):
                raise _refuse(reason, f"{name} exists and does not match this run") from None
            decision("quantile stage A", f"replay: {name} holds identical bytes; file untouched")
        else:
            fsync_directory(out_dir)
            decision("quantile stage A", f"publish: wrote {name} ({len(data)} bytes)")
    finally:
        os.unlink(tmp)
    return json.loads(data)

def run_stage_a(sealed, years, admitted, fetch, out_dir, *, production_hash, table_hash, b3_read, b3_admit,
                spec_path=SPEC_PATH, ledger_path=None, run_log_path=None, experiments_dir=None, run_inputs_hash=None,
                bound_spec_hash=None, bound_b3_binding=None, pool=SERIAL):
    """Run Stage A and publish its report; returns the parsed document (schema in the module docstring)."""
    admit(pool)
    try:
        with stage("quantile stage A"):
            guard = require_preregistration(spec_path=spec_path, ledger_path=ledger_path,
                                            run_log_path=run_log_path, experiments_dir=experiments_dir)
            spec, digest = load_spec(spec_path)
            if digest != guard["spec_hash"] or bound_spec_hash not in (None, digest):
                raise _refuse("spec_changed", "the spec changed after its pre-registration check")
            windows = stage_a_windows(spec)
            mode = size_pnl_inputs.selection_binding(spec)
            if spec["distribution_tails"]["min_donors"] != MIN_TAIL:
                raise _refuse("stage_a_tails_mismatch", f"spec distribution_tails.min_donors is "
                              f"{spec['distribution_tails']['min_donors']} but the code's MIN_TAIL is {MIN_TAIL}")
            if not (isinstance(years, (list, tuple)) and all(isinstance(y, str) for y in years)
                    and {str(y) for y in range(int(windows.emit_from[:4]), windows.outer_year + 1)} <= set(years)
                    and years[-1] == str(windows.outer_year)):
                raise fail("INVALID_EXPERIMENT_SPEC", "years invalid", details={"reason": "stage_a_years_invalid"})
            check_decision_dates(sealed, years, windows)
            production = read_production(fetch, admitted, expected_hash=production_hash, table_hash=table_hash)
            binding = bind_b3(sealed["plan"], None if mode else b3_read("selection"), binding_mode=mode)
            b3 = {**bind_series(sealed["plan"], b3_read, binding, b3_admit), "rule": binding["rule"],
                  "m3_candidate_id": binding["m3_candidate_id"]}
            if bound_b3_binding not in (None, b3["binding"]):
                raise _refuse("stage_a_b3_changed", "the B3 binding differs from the one bound in run_inputs")
            implied, implied_hash = implied_table(sealed)
            walk = fit_walk_forward(sealed, spec, years, Path(out_dir) / "fits", pool=pool)
            scoring = all(receipt["status"] == "ok" for receipt in walk.values())
            decision("quantile stage A", "branch=scoring" if scoring else "branch=fit_failed: no arm scored")
            if scoring:
                s_results = fit_arm_s(sealed, spec, walk, Path(out_dir) / "fits")  # before any outcome read
                out = _score(sealed, walk, production, fetch, admitted, s_results, implied, b3, windows, pool,
                             spec["stage_a"]["min_scored_share"])
            else:
                s_results, out = {}, NOT_SCORED
            verdict, results, floors, exclusions = out["verdict"], out["results"], out["floors"], out["exclusions"]
            reported = out["reported"]
            if mode and "B3" in reported:  # B3 gates nothing; its reason leads the not_testable list
                b3_reasons = ["selection_absent", *reported["B3"]["not_testable_reasons"]]
                reported = {**reported, "B3": {**reported["B3"], "not_testable_reasons": b3_reasons}}
            inputs = {"sealed_binding": sealed["binding"], "spec_hash": guard["spec_hash"],
                      "preregistered_at": guard["preregistered_at"], "years": list(years), "windows": windows.block(),
                      "sklearn_version": sklearn.__version__, "production_binding": production["binding"],
                      "production_table_hash": production["table_hash"], "b0_labels_hash": out["b0_hash"],
                      "b1b2_labels_hash": out["b1b2_hash"],
                      "evaluation_labels_hash": out["labels_hash"], "unlabelled_outside_periods": out["unlabelled"],
                      "evaluation_labels_before": sealed["evaluation_labels_before"],
                      "fit_receipt_hashes": {year: r["content_hash"] for year, r in walk.items()},
                      "arm_s_receipt_hashes": {year: o["receipt"]["content_hash"] for year, o in s_results.items()},
                      "b2_implied_hash": implied_hash, "bootstrap": {"resamples": RESAMPLES, "seed": SEED},
                      "run_inputs_hash": run_inputs_hash,
                      "b3": {k: b3[k] for k in ("binding", "b3_candidate_id", "m3_candidate_id", "rule", "years",
                                                "series_hash")}}
            # stage_b_arms is deliberately not stored: which arms enter Stage B is an open decision (issue #3042).
            body = {"schema_version": SCHEMA, "inputs": inputs, "status": verdict["status"],
                    "reasons": verdict["reasons"], "arm_verdicts": verdict["arms"],
                    "fit_status": {year: r["status"] for year, r in walk.items()},
                    "selection_period_disclosure": spec["stage_a"]["selection_period_disclosure"],
                    "not_included": NOT_INCLUDED, "floor_report": floors,
                    "arms": {arm: {**{k: v for k, v in res.items() if k != "paired_ids"}, "conditional": {
                        **res["conditional"], "rows": res["conditional"]["rows"].rename_axis("event_id").reset_index()}}
                        for arm, res in results.items()},
                    "crps_exclusions": exclusions, "unlabelled_in_period": out["per_year"],
                    "reported": reported, "arm_s": out["arm_s"], "headline_flags": out["headline_flags"],
                    "crps_rows": out["crps_rows"]}
            document = _publish(Path(out_dir), body)
            decision("quantile stage A", f"final status={document['status']} reasons={document['reasons']}")
            return document
    except MemoryError:
        raise fail("RESOURCE_LIMIT_EXCEEDED", "stage A ran out of memory") from None
