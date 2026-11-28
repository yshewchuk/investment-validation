"""EXP-190 Stage B pass receipt (K1): binds the A1b pins to the stored amendment report, original report and run inputs,
in that order, each bounded and content-hash checked. Reads only these three files."""
import json
import re
from pathlib import Path

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import fail
from engine.v2.research.progress import decision
from experiments.size_pnl_prereg import _read_bounded
from experiments.size_quantile_amendment import SCHEMA as AMENDMENT_SCHEMA
from experiments.size_quantile_stage_a import MAX_REPORT_BYTES, REPORT, SCHEMA as REPORT_SCHEMA, _refuse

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

def bind_pass_receipt(spec, stage_a_dir) -> dict:
    """Bind the A1b pins to the three stored files in order; any mismatch refuses stage_a_not_passed."""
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
    deciding = {arm: arms[arm] == "pass" for arm in ARMS}
    decision("stage B receipt", f"deciding={[arm for arm in ARMS if deciding[arm]]} label={label}")
    return {"pins": pins, "sources": {arm: {"deciding": deciding[arm]} for arm in ARMS}, "label": label}
