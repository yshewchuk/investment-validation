"""Pre-registration guard for EXP-190 (Stage A) and for a widened spec under its own new-id <id>_ directory. The spec
must be that registered <id>_/spec.yaml itself, not a copy elsewhere. Fail-closed: a receipt with spec_hash_checked True,
or OpsError. Refuses stage_b_pending before the ledger is read. Never writes
LEDGER.csv (no register function). Run with --check, optionally --spec-path SPEC.
"""
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import yaml

from engine.v2.ops.errors import OpsError
from experiments import lib
from experiments.size_pnl_prereg import _chronology, _read_bounded, _refuse

EXPERIMENT_ID = "EXP-190"
SPEC_PATH = Path(__file__).resolve().parent / "EXP-190_size_quantile_move" / "spec.yaml"


def load_spec(spec_path=SPEC_PATH):
    """Return ``(spec, hash)`` for a readable spec mapping whose id is EXP-190 or the id of its own <id>_ directory."""
    try:
        spec = yaml.safe_load(_read_bounded(spec_path, 1 << 20))
        if not isinstance(spec, dict):
            raise ValueError("spec did not parse to a mapping")
    except (OSError, ValueError, yaml.YAMLError):
        raise _refuse("spec_unreadable", "spec is missing, unparseable or not a mapping") from None
    spec_id, own_dir = spec.get("id"), Path(spec_path).resolve().parent.name
    if not (spec_id == EXPERIMENT_ID or (isinstance(spec_id, str) and re.fullmatch(r"EXP-[0-9]{3}", spec_id)
                                         and own_dir.startswith(f"{spec_id}_"))):
        raise _refuse("spec_id_mismatch",
                      f"spec id is not {EXPERIMENT_ID} or the id of the spec's own <id>_ directory")
    if not isinstance(spec.get("amendments", []), list):
        raise _refuse("spec_unreadable", "spec amendments is not a list")
    return spec, lib.spec_hash(spec)


def _may_claim(spec_file, experiment_id):
    """True unless an unparseable sibling spec is a readable regular file, at most 4 MiB and free of the id."""
    try:
        text = _read_bounded(spec_file, 4 << 20)
    except (OSError, ValueError):
        return True
    return experiment_id in text


def check_id_free(experiments_dir=None, experiment_id=EXPERIMENT_ID):
    """Refuse unless exactly one <id>_* directory exists and no other spec claims the id; return it."""
    base = Path(experiments_dir) if experiments_dir is not None else Path(__file__).resolve().parent
    dirs = [p for p in base.glob(f"{experiment_id}_*") if p.is_dir()]
    if len(dirs) != 1:
        raise _refuse("experiment_id_conflict", f"{len(dirs)} directories named {experiment_id}_* found, expected 1")
    for spec_file in base.glob("*/spec.yaml"):
        if spec_file.parent == dirs[0]:
            continue
        try:
            other = yaml.safe_load(_read_bounded(spec_file, 1 << 20))
        except (OSError, ValueError, yaml.YAMLError):
            if _may_claim(spec_file, experiment_id):
                raise _refuse("experiment_id_conflict",
                              f"{spec_file} is unreadable and may claim {experiment_id}") from None
            continue
        if isinstance(other, dict) and other.get("id") == experiment_id:
            raise _refuse("experiment_id_conflict", f"{spec_file} also carries id {experiment_id}")
    return dirs[0]


def _planned_hashes(ledger_path, experiment_id):
    """Spec hashes of every PLANNED row for the id in file order; a missing ledger gives []."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    try:
        text = _read_bounded(path, 16 << 20)
    except (OSError, ValueError):
        raise _refuse("ledger_malformed", "ledger is unreadable, not a regular file or larger than 16 MiB") from None
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if any(column not in (reader.fieldnames or []) for column in lib.LEDGER_COLUMNS):
        raise _refuse("ledger_malformed", "ledger header lacks a required column")
    try:
        return [row.get("spec_hash") for row in reader
                if row.get("id") == experiment_id and row.get("stage") == "planned"]
    except csv.Error:
        raise _refuse("ledger_malformed", "ledger is unreadable or malformed") from None


def require_preregistration(spec_path=SPEC_PATH, ledger_path=None, run_log_path=None, experiments_dir=None) -> dict:
    """Return a receipt that the spec is registered, or raise (order: spec, id, location, stage_b, then the ledger).
    Location: the spec must be the registered <id>_/spec.yaml in the experiments directory, else spec_location_mismatch.

    The ledger needs one PLANNED row per spec and per amendment, the last equal to the spec hash.
    """
    spec_path = Path(spec_path)
    ledger = lib.LEDGER_PATH if ledger_path is None else ledger_path
    run_log = None if run_log_path is None else Path(run_log_path)
    spec, digest = load_spec(spec_path)
    experiment_id = spec["id"]
    own = check_id_free(experiments_dir, experiment_id)
    if spec_path.resolve() != (own / "spec.yaml").resolve():
        raise _refuse("spec_location_mismatch", f"spec is not {own.name}/spec.yaml in the experiments directory")
    if run_log is None:
        run_log = own / "results" / "run_log.jsonl"
    stage_b = spec.get("stage_b")
    if not (isinstance(stage_b, dict) and stage_b.get("status") == "settled"):
        raise _refuse("stage_b_pending", "stage_b is not settled: part 2 has not merged")
    expected = len(spec.get("amendments", [])) + 1
    planned = _planned_hashes(ledger, experiment_id)
    if not planned:
        raise _refuse("planned_row_missing", f"no PLANNED row for {experiment_id} in the ledger")
    if len(planned) != expected:
        raise _refuse("planned_row_ambiguous", f"{len(planned)} PLANNED rows for {experiment_id}, "
                      f"expected {expected} (one per amendment plus the spec)")
    if planned[-1] != digest:
        raise _refuse("spec_hash_mismatch", "spec differs from its PLANNED row")
    prereg, first_ts = _chronology(spec, spec_path, run_log)
    return {"spec_hash": digest, "spec_hash_checked": True, "preregistered_at": str(prereg),
            "first_run_ts": None if first_ts is None else str(first_ts)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify EXP-190 pre-registration (read-only).")
    parser.add_argument("--check", action="store_true", required=True, help="verify and print the receipt as JSON")
    parser.add_argument("--spec-path", type=Path, default=SPEC_PATH, help="EXP-190 spec or a widened new-id spec")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(require_preregistration(spec_path=args.spec_path)))
    except OpsError as exc:
        print(f"refused: {exc.code} {exc.problem.message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
