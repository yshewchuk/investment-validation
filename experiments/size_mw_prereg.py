"""Pre-registration guard for EXP-191: fail-closed, selects model A only, never writes the ledger."""
import csv
import io
from pathlib import Path

import yaml

from engine.v2.models.frozen_state_io import read_bounded_state
from experiments import fair_value_inputs, lib, size_width_f_select
from experiments.size_pnl_prereg import _chronology, _refuse

EXPERIMENT_ID = "EXP-191"
SPEC_PATH = Path(__file__).resolve().parent / "EXP-191_model_x_width_short_vol" / "spec.yaml"


def _planned_hashes(ledger_path):
    """Spec hashes of the EXP-191 PLANNED rows in file order; a missing ledger gives []; a symlink is refused."""
    try:
        text = read_bounded_state(Path(ledger_path), 16 << 20, no_follow=True).decode("utf-8")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        rows, header = list(reader), reader.fieldnames or []
    except FileNotFoundError:
        return []
    except (OSError, ValueError, csv.Error):
        raise _refuse("ledger_malformed", "ledger is unreadable, not a regular file, over 16 MiB or malformed") from None
    if any(column not in header for column in lib.LEDGER_COLUMNS):
        raise _refuse("ledger_malformed", "ledger header lacks a required column")
    return [r.get("spec_hash") for r in rows if r.get("id") == EXPERIMENT_ID and r.get("stage") == "planned"]


def require_preregistration(spec_path=SPEC_PATH, ledger_path=None, run_log_path=None) -> dict:
    """Return a receipt when the spec is registered and selects model A; otherwise raise an OpsError."""
    spec_path = Path(spec_path)
    try:
        spec = yaml.safe_load(read_bounded_state(spec_path, 1 << 20, no_follow=True).decode("utf-8"))
        if not isinstance(spec, dict): raise ValueError("not a mapping")
    except (OSError, ValueError, yaml.YAMLError):
        raise _refuse("spec_unreadable", "spec is missing, unparseable or not a mapping") from None
    if spec.get("id") != EXPERIMENT_ID: raise _refuse("spec_id_mismatch", f"spec id is not {EXPERIMENT_ID}")
    if not isinstance(spec.get("amendments", []), list): raise _refuse("spec_unreadable", "spec amendments is not a list")
    block = spec.get("fill_model")
    if not isinstance(block, dict) or block.get("id") != "A": raise _refuse("fill_model_missing", "top-level fill_model must select model A")
    try:  # only this block reaches the selector, never an amendment of the real spec
        fill = size_width_f_select.fill_model({"amendments": [{"fill_model": block}]})
    except fair_value_inputs.FairValueRefusal as exc:
        raise _refuse(exc.details["reason"], "the spec's fill_model selection is refused") from None
    digest, planned, expected = lib.spec_hash(spec), _planned_hashes(lib.LEDGER_PATH if ledger_path is None else ledger_path), len(spec.get("amendments", [])) + 1
    if not planned: raise _refuse("planned_row_missing", f"no PLANNED row for {EXPERIMENT_ID} in the ledger")
    if len(planned) != expected: raise _refuse("planned_row_ambiguous", f"{len(planned)} PLANNED rows, expected {expected}")
    if planned[-1] != digest: raise _refuse("spec_hash_mismatch", "spec differs from its PLANNED row")
    prereg, first_ts = _chronology(spec, spec_path, spec_path.parent / "results" / "run_log.jsonl" if run_log_path is None else Path(run_log_path))
    return {"spec_hash": digest, "spec_hash_checked": True, "preregistered_at": str(prereg),
            "first_run_ts": None if first_ts is None else str(first_ts), "fill_model": fill, "periods": spec.get("periods"), "q_raw": spec.get("exp190_q_raw"), "windows": spec.get("windows")}
