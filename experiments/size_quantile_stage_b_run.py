"""EXP-190 Stage B driver, slice K3: `python -m experiments.size_quantile_stage_b_run --sources-config CFG
--stage-a-dir DIR --out-dir DIR [--tickers N] [--f-pins PINS] [--no-ledger]`. K1 (once F6 is complete) binds the pass
receipt and publishes stage_b_run_inputs.json; K2 rebuilds quantiles (stage_b_quantiles.json); K3 opens the model A
fill inputs (the shared sealed load and --f-pins, no quote) and publishes stage_b_fill_inputs.json; K3b runs the TWIN-P entry and
exit on those inputs (no artifact); K4b decides P0 and TF_s on TWIN-P and publishes stage_b_tf_ratio.json and
stage_b_decisions.json; K5 exits the taken set and publishes stage_b_outcomes.json, then stage_b_report.json.
After the argument and
pre-registration checks and before Stage A I/O, require_f6_complete refuses stage_b_amendment_pending unless the spec's
F6 amendment is complete and seals the A1b model A. One sealed-panel load (sealed_session) is shared by the quantile and
fill stages; the fill stage keeps the plan to the walk-forward years."""
import argparse
import json
import os
import resource
import sys
from pathlib import Path

from engine.v2.data.errors import DataError
from engine.v2.ops.errors import OpsError, fail
from engine.v2.research.progress import decision, stage
from experiments.memory_guard import rss_watchdog
from experiments.size_quantile_prereg import SPEC_PATH, load_spec, require_preregistration
# Private on purpose until #3198: reuse Stage A's one atomic publisher and typed refusal (a copy would diverge).
# Making them public means editing their provider module and its other importers, outside the K1 cleanup.
from experiments.size_quantile_stage_a import _publish, _refuse
from experiments.size_quantile_stage_b_decide import decide_twin_p
from experiments.size_quantile_stage_b_entry import enter_twin_p
from experiments.size_quantile_stage_b_exit import exit_twin_p
from experiments.size_quantile_stage_b_fills import open_fill_stage
from experiments.size_quantile_stage_b_quantiles import rebuild_quantiles, sealed_session
from experiments.size_quantile_stage_b_receipt import bind_pass_receipt
from experiments.size_quantile_stage_b_report import REPORT_NAME, exit_scope, score_and_report

CAP_BYTES = 8 * 2**30

F6_ANSWERS = ("residual_pools", "exp189_version", "spread050", "fill_gate")


def require_f6_complete(spec):
    """Design section 11 R1 and spec A1c: pending lifts only when exactly one amendments entry has f6_complete true
    with all four answers, and (A0 question 4) its fill_gate says model A, as pinned by the one A1b entry, satisfies
    'F recalibrated'. Spec only, no file read: K3 refuses an unbound constants file or fill table
    under its own reason."""
    try:
        entries = [a for a in spec["amendments"] if isinstance(a, dict)]
        (done,) = [a for a in entries if a.get("f6_complete") is True]
        (model,) = [a["f6_fill"]["model"] for a in entries if a.get("id") == "A1b"]
        answers = done["answers"]
        gate = answers["fill_gate"]
        sealed = (all(key in answers for key in F6_ANSWERS) and gate["answer"] == "yes"
                  and gate["model_a_satisfies_gate"] is True and model["id"] == "A"
                  and isinstance(model["constants_id"], str) and model["constants_id"] != ""
                  and gate["constants_id"] == model["constants_id"])
    except (KeyError, TypeError, ValueError, AttributeError):
        sealed = False
    if not sealed:
        raise _refuse("stage_b_amendment_pending",
                      "the spec lacks one complete F6 amendment whose fill gate seals the pinned model A")
    decision("stage B run", f"F6 complete: model A satisfies the fill gate, constants_id={model['constants_id']}")

def run(sources_config, stage_a_dir, out_dir, tickers=None, *, f_pins=None, cap_bytes=CAP_BYTES, **paths):
    try:
        with rss_watchdog(cap_bytes), stage("stage B run"):
            if tickers is not None and (type(tickers) is not int or tickers < 1):
                raise _refuse("tickers_invalid", "tickers must be None or an int of at least 1")
            out = Path(out_dir)
            if not next(p for p in (out, *out.parents) if os.path.lexists(p)).is_dir():
                raise _refuse("out_dir_not_directory", "nearest existing ancestor of out dir is not a directory")
            guard = require_preregistration(**paths)
            spec, digest = load_spec(paths.get("spec_path", SPEC_PATH))
            if digest != guard["spec_hash"]:
                raise _refuse("spec_changed", "the spec changed after its pre-registration check")
            require_f6_complete(spec)
            with stage("stage B pass receipt"):
                receipt = bind_pass_receipt(spec, stage_a_dir)
            body = {"schema_version": "stage_b_run_inputs.v1", "spec_hash": digest, "pins": receipt["pins"],
                    "sources": receipt["sources"], "label": receipt["label"], "tickers": tickers}
            try:
                record = _publish(out, body, "stage_b_run_inputs.json", "run_inputs_changed")
            except OSError:
                raise fail("WORKSPACE_REFUSED", "run_inputs_publish_failed: publishing stage_b_run_inputs.json did not complete",
                           details={"reason": "run_inputs_publish_failed"}) from None
            with sealed_session(sources_config) as load:
                with stage("stage B quantiles"):
                    quantiles = rebuild_quantiles(load, stage_a_dir, out, receipt["pins"], digest)
                # K3a fill inputs; K3b entry; K4 decisions; K5 exits, outcomes, report; then the sources are closed
                fill = open_fill_stage(spec, digest, record["content_hash"], load, f_pins, out,
                                       quantiles["document"]["inputs"]["fit_receipt_hashes"])
                try:
                    enter_twin_p(fill)
                    decisions = decide_twin_p(fill, quantiles, spec, digest, record["content_hash"], out)["decisions"]
                    scope = exit_scope(fill.sources.plan, decisions, spec, tickers)
                    # R6: the taken set comes from the stored decisions, so no exit is read before they are written
                    exits = exit_twin_p(fill, scope["taken"])
                    report = score_and_report(scope, exits, decisions, receipt, tickers, out)
                finally:
                    fill.close()
                decision("stage B run", f"complete: tickers={tickers} "
                         f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}MiB")
                return {"report": str(out / REPORT_NAME), "content_hash": report["content_hash"]}
    except MemoryError:
        raise fail("RESOURCE_LIMIT_EXCEEDED", "stage B ran out of memory") from None

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="EXP-190 Stage B driver (manual-only; no production caller).")
    for flag in ("--sources-config", "--stage-a-dir", "--out-dir"):
        parser.add_argument(flag, required=True)
    parser.add_argument("--tickers", type=int, default=None,
                        help="smoke: exit and report N tickers (smallest sha256 ranks); earlier stages use all")
    parser.add_argument("--f-pins", default=None, help="JSON with manifest_sha256 and files, the pinned F tables")
    parser.add_argument("--no-ledger", action="store_true", help="accepted no-op: this runner writes no ledger")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args.sources_config, args.stage_a_dir, args.out_dir, args.tickers, f_pins=args.f_pins)))
    except (OpsError, DataError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
