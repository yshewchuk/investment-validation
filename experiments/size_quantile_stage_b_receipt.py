"""EXP-190 Stage B pass receipt (K1). Two paths, chosen by the spec. Without an A1d entry: binds the A1b pins to the stored
amended report, original report and run inputs, in that order, each bounded and content-hash checked. With an A1d
entry (A1d, A1e): _bind_rerun binds the one A1e entry's pins to the new Stage A run's stage_a_report.json (passed, its
first year equal to walk_forward.y0, a pass arm) and run_inputs.json (full mode); the A1b pass no longer opens Stage B.
Reads only these files. Both paths require
run_inputs.json to carry the same four-digit year strings as the pinned report's inputs.years (A1d path:
stage_a_report.json; A1b path: the original report)."""
import json
import re
from pathlib import Path

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError, fail
from engine.v2.research.progress import decision
from experiments.size_pnl_prereg import _read_bounded
from experiments.size_quantile_amendment import SCHEMA as AMENDMENT_SCHEMA
from experiments.size_quantile_stage_a import (MAX_REPORT_BYTES, REPORT, SCHEMA as REPORT_SCHEMA, _refuse, stage_a_windows,
                                               walk_start)

ARMS = ("Q", "Q_raw")
PIN_KEYS = ("amended_report_content_hash", "amendment_spec_hash", "original_report_content_hash",
            "run_inputs_content_hash", "original_spec_hash")

def _pins(spec):
    try:
        (entry,) = [a for a in spec.get("amendments", []) if isinstance(a, dict) and a.get("id") == "A1b"]
        pins = {key: entry["stage_b_opening"]["pass_receipt"][key] for key in PIN_KEYS}
        label = entry["stage_b_opening"]["label"]
        if (all(isinstance(value, str) for value in (*pins.values(), label))
                and re.fullmatch(r"[0-9a-f]{64}", pins["amendment_spec_hash"])):
            return pins, label
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        pass
    raise _refuse("stage_a_not_passed",
                  "spec has no single A1b entry with str pins (amendment_spec_hash 64 lowercase hex) and label")

def _has_a1d(spec):
    """True when the spec has an A1d entry; a malformed amendments value is left to the A1b path to refuse as before."""
    try:
        return any(isinstance(a, dict) and a.get("id") == "A1d" for a in spec.get("amendments", []))
    except (TypeError, AttributeError):
        return False

def _same_years(run_years, report_years):
    """True when both are the same non-empty list, in order, of four-digit year strings."""
    return (isinstance(run_years, list) and bool(run_years) and run_years == report_years
            and all(isinstance(year, str) and re.fullmatch(r"[0-9]{4}", year) for year in run_years))

def _load(path, name, schema, pinned):
    try:
        if path.is_file() and path.stat().st_size > MAX_REPORT_BYTES:
            raise fail("RESOURCE_LIMIT_EXCEEDED", f"input_too_large: {name}", details={"reason": "input_too_large"})
        doc = json.loads(_read_bounded(path, MAX_REPORT_BYTES))
        if (not isinstance(doc, dict) or doc.get("schema_version") != schema or doc.get("content_hash") != pinned
                or content_hash({k: v for k, v in doc.items() if k != "content_hash"}) != pinned):
            raise _refuse("stage_a_not_passed", f"{name} is not bound to its pinned content hash")
    except (OSError, ValueError, RecursionError, TypeError):
        raise _refuse("stage_a_not_passed", f"{name} is missing, unreadable, not JSON or not hashable") from None
    return doc

def _bind_rerun(spec, stage_a_dir) -> dict:
    """A1d path: the one A1e entry pins the new Stage A run; every failure refuses stage_a_not_passed, in order."""
    def refuse(message):
        return _refuse("stage_a_not_passed", message)
    amendments = spec.get("amendments", [])
    try:
        (entry,) = [a for a in amendments if isinstance(a, dict) and a.get("id") == "A1d"]
        label, y0 = entry["label"], spec["walk_forward"]["y0"]
    except (KeyError, TypeError, AttributeError, ValueError):
        raise refuse("spec has no single A1d entry with a label and walk_forward.y0") from None
    if not (isinstance(label, str) and label):
        raise refuse("the A1d entry needs a non-empty str label")
    try:
        walk_start(spec, stage_a_windows(spec))
    except (OpsError, KeyError, TypeError, AttributeError, ValueError, IndexError):
        raise refuse("walk_forward.y0 must be an int from 1900 to the emit_from year; the windows must be valid") from None
    found = [a for a in amendments if isinstance(a, dict) and a.get("id") == "A1e"]
    if not found:
        raise refuse("no A1e entry pins the new Stage A run yet; the A1b pass no longer opens Stage B")
    if len(found) > 1:
        raise refuse("more than one A1e entry pins a Stage A run")
    try:
        pins = found[0]["stage_a_pins"]
        report_hash, run_hash, spec_hash = pins["report_content_hash"], pins["run_inputs_content_hash"], pins["spec_hash"]
    except (KeyError, TypeError, AttributeError):
        raise refuse("the A1e entry needs a stage_a_pins mapping") from None
    if not all(isinstance(value, str) for value in (report_hash, run_hash, spec_hash)):
        raise refuse("the A1e stage_a_pins values must be str")
    if set(pins) != {"report_content_hash", "run_inputs_content_hash", "spec_hash"}:
        raise refuse("the A1e stage_a_pins must have exactly the three pin keys")
    if not re.fullmatch(r"[0-9a-f]{64}", spec_hash):
        raise refuse("the A1e spec_hash must be 64 lowercase hex characters")
    base = Path(stage_a_dir)
    report = _load(base / REPORT, REPORT, REPORT_SCHEMA, report_hash)
    inputs = report.get("inputs")
    if not isinstance(inputs, dict) or inputs.get("run_inputs_hash") != run_hash or inputs.get("spec_hash") != spec_hash:
        raise refuse(f"{REPORT} is not bound to the pinned run inputs and spec")
    years = inputs.get("years")
    if not (isinstance(years, list) and years and years[0] == str(y0)):
        raise refuse(f"{REPORT}'s first year is not walk_forward.y0 {y0}")
    arms = report.get("arm_verdicts")
    if report.get("status") != "passed" or not (isinstance(arms, dict) and set(arms) == set(ARMS)
                                                 and "pass" in arms.values()):
        raise refuse(f"{REPORT} is not passed, or no arm has verdict pass")
    run = _load(base / "run_inputs.json", "run_inputs.json", "size_quantile_run_inputs.v2", run_hash)
    if run.get("mode") != "full" or run.get("spec_hash") != spec_hash:
        raise refuse("run_inputs.json is not the full run of the pinned spec")
    if not _same_years(run.get("years"), years):
        raise refuse(f"run_inputs.json years differ from {REPORT}'s inputs.years, or are not four-digit year strings")
    deciding = {arm: arms[arm] == "pass" for arm in ARMS}
    decision("stage B receipt", f"deciding={[arm for arm in ARMS if deciding[arm]]} label={label} path=A1d")
    pins = {"original_report_content_hash": report_hash, "run_inputs_content_hash": run_hash,
            "original_spec_hash": spec_hash}
    return {"pins": pins, "sources": {arm: {"deciding": deciding[arm]} for arm in ARMS}, "label": label}

def bind_pass_receipt(spec, stage_a_dir) -> dict:
    """A spec with an A1d entry binds the A1e pins (_bind_rerun). Otherwise the A1b pins bind the three stored files in
    order. Any mismatch refuses stage_a_not_passed."""
    if _has_a1d(spec):
        return _bind_rerun(spec, stage_a_dir)
    pins, label = _pins(spec)
    base, spec_hash = Path(stage_a_dir), pins["original_spec_hash"]
    name = f"stage_a_report_amendment1_{pins['amendment_spec_hash'][:12]}.json"
    amended = _load(base / name, name, AMENDMENT_SCHEMA, pins["amended_report_content_hash"])
    inputs = {"report_content_hash": pins["original_report_content_hash"],
              "run_inputs_hash": pins["run_inputs_content_hash"],
              "original_spec_hash": spec_hash, "amendment_spec_hash": pins["amendment_spec_hash"]}
    arms = amended.get("arm_verdicts")
    if (amended.get("status") != "passed" or amended.get("label") != label or amended.get("inputs") != inputs
            or not (isinstance(arms, dict) and set(arms) == set(ARMS))):
        raise _refuse("stage_a_not_passed", f"{name} is not a passed amendment with the A1b label, inputs and arms")
    original = _load(base / REPORT, REPORT, REPORT_SCHEMA, pins["original_report_content_hash"])
    stored = original.get("inputs") if isinstance(original.get("inputs"), dict) else {}
    if stored.get("run_inputs_hash") != pins["run_inputs_content_hash"] or stored.get("spec_hash") != spec_hash:
        raise _refuse("stage_a_not_passed", f"{REPORT} is not bound to these run inputs and spec")
    run = _load(base / "run_inputs.json", "run_inputs.json", "size_quantile_run_inputs.v2",
                pins["run_inputs_content_hash"])
    if run.get("mode") != "full" or run.get("spec_hash") != spec_hash:
        raise _refuse("stage_a_not_passed", "run_inputs.json is not the full run of the original spec")
    if not _same_years(run.get("years"), stored.get("years")):
        raise _refuse("stage_a_not_passed",
                      f"run_inputs.json years differ from {REPORT}'s inputs.years, or are not four-digit year strings")
    deciding = {arm: arms[arm] == "pass" for arm in ARMS}
    decision("stage B receipt", f"deciding={[arm for arm in ARMS if deciding[arm]]} label={label}")
    return {"pins": pins, "sources": {arm: {"deciding": deciding[arm]} for arm in ARMS}, "label": label}
