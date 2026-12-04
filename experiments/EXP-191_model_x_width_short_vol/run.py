#!/usr/bin/env python3
"""EXP-191 runner, slices S1a, S1b, S2 and S2b, manual-only (no production entrypoint calls it): the pre-registration guard, then the prepare, inner, outer and report stages; the inner and outer stages run one arm (M0, BC, M3, E-log, N-log or Q_raw). S2b: prepare reads Q_raw's pinned fit files from the --sources-config key exp190_fits_dir. #3425: --model all runs every arm of the stage (size_mw_workers), M0 first, with --workers N arm processes."""
import argparse
import contextlib
import json
import logging
import os
import re
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from engine.v2.data.errors import DataError  # noqa: E402
from engine.v2.ops.errors import OpsError, fail  # noqa: E402
from experiments import fair_value_inputs, fair_value_legs, size_mw_prereg, size_width_f_select  # noqa: E402
from experiments.size_pnl_shortvol import Refusal  # noqa: E402

shared = runpy.run_path(str(ROOT / "experiments/EXP-189_short_vol_width_tuning/run.py"))  # its main does not run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "inner", "outer", "report"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--expected", required=True, help="JSON with plan_id, registration_id, seal_id, panel_id")
    parser.add_argument("--sources", required=True, help="MODULE:FUNC, called with the parsed args, returns a Sources")
    parser.add_argument("--sources-config", default=None, help="JSON config read by the --sources factory")
    parser.add_argument("--no-ledger", action="store_true", required=True, help="required: every run uses --no-ledger")
    parser.add_argument("--model", default=None, help="inner and outer: the arm, one of M0, BC, M3, E-log, N-log, Q_raw, or all (every arm, M0 first)")
    parser.add_argument("--f-pins", default=None, help="inner and outer: the pinned F inputs JSON, with --f-quotes")
    parser.add_argument("--f-quotes", default=None, help="inner and outer: MODULE:FUNC returning (quote reader, snapshot id)")
    parser.add_argument("--fill-variant", default=None, help="inner and outer: the model A variant (needs --f-pins)")
    parser.add_argument("--workers", type=int, default=1, help="inner and outer with --model all: arm processes (default 1)")
    parser.add_argument("--worker-memory-bytes", type=int, default=None, help="needed when --workers > 1: memory bound of one arm process")
    parser.add_argument("--memory-cap-bytes", type=int, default=None, help="needed when --workers > 1: bytes of the run's memory cap left for all arms; workers x worker memory must fit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")  # F load and pricing progress to stderr (the default stream)
    try:
        out = sys.stdout  # the one JSON document of a --model all run goes here
        with contextlib.redirect_stdout(sys.stderr):  # library prints go to stderr; stdout is one JSON document
            receipt = size_mw_prereg.require_preregistration()  # refuses first, with or without --no-ledger
            from experiments import size_mw_arms  # the spec's windows refuse before the bounded check
            size_mw_arms.windows_of(receipt)
            print(json.dumps(receipt), file=sys.stderr)
            if args.stage != "report" and os.environ.get("BOUNDED_RUN_NESTED") != "1":  # report reads only bound receipts and files
                raise fail("RESOURCE_UNAVAILABLE", "run under tools/bounded_run.py --heavy", details={"reason": "not_bounded"})
            if args.model == "all" or args.workers != 1:
                if args.stage not in ("inner", "outer") or args.model != "all": raise fail("INVALID_EXPERIMENT_SPEC", "--model all and --workers > 1 go together, on the inner and outer stages only", details={"reason": "workers_need_all"})
                from experiments import size_mw_workers  # after the guard and the bounded check
                summary = size_mw_workers.run_arms(list(sys.argv[1:] if argv is None else argv), args.out_dir, workers=args.workers, worker_memory_bytes=args.worker_memory_bytes, memory_cap_bytes=args.memory_cap_bytes)
                print(json.dumps(summary), file=out)
                return 0
            if args.stage in ("inner", "outer"):
                from experiments import size_mw_inner  # after the guard and the bounded check
                size_mw_inner.check_model(args.model)
                if args.stage == "outer": from experiments import size_mw_outer  # lazy, after the same checks
            elif args.model is not None or args.f_pins is not None or args.f_quotes is not None or args.fill_variant is not None:
                raise fail("INVALID_EXPERIMENT_SPEC", "--model, --f-pins, --f-quotes and --fill-variant apply to the inner and outer stages only", details={"reason": "inner_only_flags"})
            args.expected_identities = expected = None if args.stage == "report" else shared["_read_json"](args.expected)
            if args.stage != "report" and not (isinstance(expected, dict) and {"plan_id", "registration_id", "seal_id", "panel_id"} <= set(expected)):
                raise fail("INVALID_EXPERIMENT_SPEC", "--expected must be a JSON object with plan_id, registration_id, seal_id, panel_id", details={"reason": "input_unreadable"})
            from experiments import size_mw_prepare, size_mw_qraw, size_pnl_driver  # after the gates
            with contextlib.nullcontext() if args.stage == "report" else size_mw_qraw.split_sources_config(args) as fits_dir:  # both factories see the config without exp190_fits_dir
                sources = None if args.stage == "report" else size_pnl_driver.check_sources(shared["_factory"](args.sources, args, "--sources", "sources_invalid"))
                if sources is not None and sources.expected != expected:
                    raise fail("EXPERIMENT_IDENTITY_CONFLICT", "--expected differs from the sources' expected identities", details={"reason": "expected_mismatch"})
                if (args.f_pins is None) != (args.f_quotes is None) or (args.fill_variant is not None and args.f_pins is None): raise fail("INVALID_EXPERIMENT_SPEC", "--f-pins and --f-quotes come together, and --fill-variant needs --f-pins", details={"reason": "f_inputs_incomplete"})
                f_inputs = None
                if args.f_pins is not None:
                    pair = shared["_factory"](args.f_quotes, args, "--f-quotes", "f_quotes_invalid")
                    if not (isinstance(pair, (tuple, list)) and len(pair) == 2 and callable(pair[0])): raise fail("INVALID_EXPERIMENT_SPEC", "--f-quotes must return (quote reader, snapshot id)", details={"reason": "f_quotes_invalid"})
                    f_inputs = size_width_f_select.FInputs(shared["_read_json"](args.f_pins), *pair, "primary" if args.fill_variant is None else args.fill_variant)
                if args.stage == "report":
                    from experiments import size_mw_report  # after the guard and the flag check; reads nothing of --expected or --sources
                    summary = size_mw_report.run(args.out_dir, prereg=lambda: receipt)
                elif args.stage == "prepare": summary = size_mw_prepare.run(sources, args.out_dir, prereg=lambda: receipt, fits_dir=fits_dir)
                else: summary = (size_mw_outer if args.stage == "outer" else size_mw_inner).run(sources, args.out_dir, model=args.model, f_inputs=f_inputs, prereg=lambda: receipt)
    except (OpsError, Refusal, DataError, fair_value_inputs.FairValueRefusal, fair_value_legs.FairValueRefusal) as exc:
        details = exc.problem.details if isinstance(exc, (OpsError, DataError)) else exc.details
        print(json.dumps({"refused": exc.code, "message": re.sub(r"(?<![\w.])/[^\s:'\"]+", "<path>", str(exc)), "reason": details.get("reason")}))
        return 2
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
