#!/usr/bin/env python3
"""EXP-191 runner, slice S1a: the pre-registration guard, then the prepare stage (inner, outer and report come later)."""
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
from experiments import fair_value_inputs, size_mw_prereg  # noqa: E402
from experiments.size_pnl_shortvol import Refusal  # noqa: E402

shared = runpy.run_path(str(ROOT / "experiments/EXP-189_short_vol_width_tuning/run.py"))  # its main does not run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare",))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--expected", required=True, help="JSON with plan_id, registration_id, seal_id, panel_id")
    parser.add_argument("--sources", required=True, help="MODULE:FUNC, called with the parsed args, returns a Sources")
    parser.add_argument("--sources-config", default=None, help="JSON config read by the --sources factory")
    parser.add_argument("--no-ledger", action="store_true", required=True, help="required: every run uses --no-ledger")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    try:
        with contextlib.redirect_stdout(sys.stderr):  # library prints go to stderr; stdout is one JSON document
            receipt = size_mw_prereg.require_preregistration()  # refuses first, with or without --no-ledger
            print(json.dumps(receipt), file=sys.stderr)
            if os.environ.get("BOUNDED_RUN_NESTED") != "1":
                raise fail("RESOURCE_UNAVAILABLE", "run under tools/bounded_run.py --heavy", details={"reason": "not_bounded"})
            expected = shared["_read_json"](args.expected)
            if not (isinstance(expected, dict) and {"plan_id", "registration_id", "seal_id", "panel_id"} <= set(expected)):
                raise fail("INVALID_EXPERIMENT_SPEC", "--expected must be a JSON object with plan_id, registration_id, seal_id, panel_id", details={"reason": "input_unreadable"})
            args.expected_identities = expected
            from experiments import size_mw_prepare, size_pnl_driver  # after the gates
            sources = size_pnl_driver.check_sources(shared["_factory"](args.sources, args, "--sources", "sources_invalid"))
            if sources.expected != expected:
                raise fail("EXPERIMENT_IDENTITY_CONFLICT", "--expected differs from the sources' expected identities", details={"reason": "expected_mismatch"})
            summary = size_mw_prepare.run(sources, args.out_dir, receipt)
    except (OpsError, Refusal, DataError, fair_value_inputs.FairValueRefusal) as exc:
        details = exc.problem.details if isinstance(exc, (OpsError, DataError)) else exc.details
        print(json.dumps({"refused": exc.code, "message": re.sub(r"(?<![\w.])/[^\s:'\"]+", "<path>", str(exc)), "reason": details.get("reason")}))
        return 2
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
