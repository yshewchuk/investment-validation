"""EXP-191 guard tests: spec copies and tmp ledgers only. The real experiments/LEDGER.csv is never read."""
import csv
import json
from pathlib import Path

import pytest
import yaml

from engine.v2.ops.errors import OpsError
from experiments import lib, size_mw_prereg as guard

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "experiments" / "EXP-191_model_x_width_short_vol" / "spec.yaml"
STAMP = "2026-11-28T00:00:00Z"
CONSTANTS = "22e1bc6823ee05ffd3b08130c39f9b48a9c22364e0e256d7482bb4ecb19d67fb"
HEADER = ["id", "spec_hash", "date", "stage", "oos_mean_mid", "sharpe_trade", "promoted"]


@pytest.fixture(autouse=True)
def no_real_ledger(monkeypatch, tmp_path):
    """Default-path calls read a nonexistent tmp ledger, never experiments/LEDGER.csv."""
    monkeypatch.setattr(lib, "LEDGER_PATH", tmp_path / "absent" / "LEDGER.csv")


def _copy(tmp_path, stamp=True):
    """A copy of the real spec, with preregistered_at appended when ``stamp``. Returns (path, spec hash)."""
    text = REAL.read_text(encoding="utf-8") + (f'preregistered_at: "{STAMP}"\n' if stamp else "")
    path = tmp_path / "spec.yaml"
    path.write_text(text, encoding="utf-8")
    return path, lib.spec_hash(yaml.safe_load(text))


def _variant(tmp_path, edit):
    """The real spec as a dict, edited by ``edit``, stamped, and written. Returns (path, spec hash)."""
    spec = yaml.safe_load(REAL.read_text(encoding="utf-8"))
    edit(spec)
    spec["preregistered_at"] = STAMP
    text = yaml.safe_dump(spec, sort_keys=False)
    path = tmp_path / "spec.yaml"
    path.write_text(text, encoding="utf-8")
    return path, lib.spec_hash(yaml.safe_load(text))


def _ledger(tmp_path, *hashes, header=HEADER):
    """A tmp ledger with the given header and one PLANNED EXP-191 row per hash."""
    path = tmp_path / "LEDGER.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for digest in hashes:
            writer.writerow(["EXP-191", digest, "2026-11-28", "planned", "", "", "False"])
    return path


def _refused(**kwargs):
    with pytest.raises(OpsError) as caught:
        guard.require_preregistration(**kwargs)
    return caught.value.problem.details["reason"]


def test_registered_spec_passes_with_a_model_a_receipt(tmp_path):
    spec, digest = _copy(tmp_path)
    receipt = guard.require_preregistration(spec, _ledger(tmp_path, digest), tmp_path / "results" / "run_log.jsonl")
    assert receipt["spec_hash"] == digest and receipt["spec_hash_checked"] is True
    assert receipt["preregistered_at"].startswith("2026-11-28") and receipt["first_run_ts"] is None
    assert receipt["fill_model"]["id"] == "A" and receipt["fill_model"]["constants_id"] == CONSTANTS


def test_the_default_ledger_path_is_read_at_call_time(tmp_path, monkeypatch):
    spec, digest = _copy(tmp_path)
    monkeypatch.setattr(lib, "LEDGER_PATH", _ledger(tmp_path, digest))
    assert guard.require_preregistration(spec)["spec_hash"] == digest


def test_an_absent_fill_model_refuses(tmp_path):
    spec, digest = _variant(tmp_path, lambda s: s.pop("fill_model"))
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest)) == "fill_model_missing"


def test_fill_model_id_f_refuses_even_with_everything_else_valid(tmp_path):
    spec, digest = _variant(tmp_path, lambda s: s["fill_model"].update(id="F"))
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest)) == "fill_model_missing"


def test_a_fill_model_only_inside_amendments_refuses(tmp_path):
    def move(spec):
        spec["amendments"] = [{"fill_model": spec.pop("fill_model")}]
    spec, digest = _variant(tmp_path, move)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest, digest)) == "fill_model_missing"


def test_model_a_without_constants_id_is_refused_by_the_selector_rule(tmp_path):
    spec, digest = _variant(tmp_path, lambda s: s["fill_model"].pop("constants_id"))
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest)) == "fill_model_invalid"


def test_a_missing_ledger_refuses_planned_row_missing(tmp_path):
    spec, _ = _copy(tmp_path)
    assert _refused(spec_path=spec, ledger_path=tmp_path / "none.csv") == "planned_row_missing"


def test_a_header_only_ledger_refuses_planned_row_missing(tmp_path):
    spec, _ = _copy(tmp_path)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path)) == "planned_row_missing"


def test_two_planned_rows_for_a_one_row_spec_refuse_ambiguous(tmp_path):
    spec, digest = _copy(tmp_path)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest, digest)) == "planned_row_ambiguous"


def test_the_last_planned_row_must_equal_the_spec_hash(tmp_path):
    spec, _ = _copy(tmp_path)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, "0" * 64)) == "spec_hash_mismatch"


def test_a_ledger_without_a_required_column_is_malformed(tmp_path):
    spec, digest = _copy(tmp_path)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest, header=HEADER[:-1])) == "ledger_malformed"


def test_an_unset_preregistered_at_refuses_even_with_a_matching_row(tmp_path):
    spec, digest = _copy(tmp_path, stamp=False)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest)) == "preregistered_at_missing"


def test_a_stamp_after_the_first_run_refuses(tmp_path):
    spec, digest = _copy(tmp_path)
    log = tmp_path / "results" / "run_log.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"ts": "2026-11-01T00:00:00Z"}) + "\n", encoding="utf-8")
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest)) == "preregistered_after_run"


def test_the_real_unregistered_spec_refuses_on_an_empty_ledger(tmp_path):
    assert _refused(ledger_path=_ledger(tmp_path)) == "planned_row_missing"
