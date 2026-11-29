"""EXP-190 Stage B driver, slice K3: `python -m experiments.size_quantile_stage_b_run --sources-config CFG
--stage-a-dir DIR --out-dir DIR [--tickers N] [--f-pins PINS] [--no-ledger]`. K1 (once F6 is complete) binds the pass
receipt and publishes stage_b_run_inputs.json; K2 rebuilds quantiles (stage_b_quantiles.json); K3 opens the model A
fill inputs (sources_config and --f-pins, no quote) and publishes stage_b_fill_inputs.json; K3b runs the TWIN-P entry on
those inputs (no artifact); then refuses stage_b_stage_not_built; no report yet. Shipped, runs passing the argument and
pre-registration checks refuse stage_b_amendment_pending before Stage A I/O."""
import argparse
import os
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
from experiments.size_quantile_stage_b_entry import enter_twin_p
from experiments.size_quantile_stage_b_fills import open_fill_stage
from experiments.size_quantile_stage_b_quantiles import rebuild_quantiles
from experiments.size_quantile_stage_b_receipt import bind_pass_receipt

CAP_BYTES = 8 * 2**30

def require_f6_complete(spec):
    """Design section 11 says A0 fixes the F6 completion key; no merged spec fixes it yet (issue #3179 S7, #3183),
    so no key is read or invented: fail closed. The slice after A0 fixes the key and replaces this body."""
    raise _refuse("stage_b_amendment_pending", "the F6 Stage B amendment has not fixed its completion key")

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
            with stage("stage B quantiles"): rebuild_quantiles(sources_config, stage_a_dir, out, receipt["pins"], digest)
            # K3a: model A fill inputs; K3b: TWIN-P entry on them, then the sources are closed
            fill = open_fill_stage(spec, digest, record["content_hash"], sources_config, f_pins, out)
            try:
                enter_twin_p(fill)
            finally:
                fill.close()
            decision("stage B run", "published stage_b_run_inputs.json, stage_b_quantiles.json and "
                     "stage_b_fill_inputs.json; TWIN-P entry ran (no artifact); TWIN-P exit is not built; "
                     "the first unbuilt stage is K4 (decisions)")
            raise _refuse("stage_b_stage_not_built", "no report is written yet; the driver ends at the first unbuilt stage")
    except MemoryError:
        raise fail("RESOURCE_LIMIT_EXCEEDED", "stage B ran out of memory") from None

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="EXP-190 Stage B driver (manual-only; no production caller).")
    for flag in ("--sources-config", "--stage-a-dir", "--out-dir"):
        parser.add_argument(flag, required=True)
    parser.add_argument("--tickers", type=int, default=None, help="requested ticker count; recorded in run inputs, never narrows quantiles")
    parser.add_argument("--f-pins", default=None, help="JSON with manifest_sha256 and files, the pinned F tables")
    parser.add_argument("--no-ledger", action="store_true", help="accepted no-op: this runner writes no ledger")
    args = parser.parse_args(argv)
    try:
        run(args.sources_config, args.stage_a_dir, args.out_dir, args.tickers, f_pins=args.f_pins)
    except (OpsError, DataError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
