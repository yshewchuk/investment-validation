"""EXP-191 guard tests: spec copies and tmp ledgers only. The real experiments/LEDGER.csv is never read."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import pytest
import yaml

from engine.v2.ops.errors import OpsError
from experiments import lib, size_mw_prereg as guard

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "experiments" / "EXP-191_model_x_width_short_vol" / "spec.yaml"
STAMP = "2026-11-28T00:00:00Z"
CONSTANTS = "22e1bc6823ee05ffd3b08130c39f9b48a9c22364e0e256d7482bb4ecb19d67fb"
FVF = "735f3e6cb2fa65c303599152cfa6fead2d7950e9bcb367117d50ed25faffc0b7"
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
    """The reason of a guard refusal; every guard refusal carries EXPERIMENT_IDENTITY_CONFLICT."""
    with pytest.raises(OpsError) as caught:
        guard.require_preregistration(**kwargs)
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    return caught.value.problem.details["reason"]


def _oracle_hash(spec: dict):
    """The spec hash written out by hand: sha256 of the compact sorted JSON without id and preregistered_at."""
    doc = {k: v for k, v in spec.items() if k not in ("id", "preregistered_at")}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _rows(tmp_path, rows, header=HEADER):
    """A tmp ledger with one (id, spec_hash, stage) row per tuple, in the given order."""
    path = tmp_path / "LEDGER.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for ident, digest, stage in rows:
            writer.writerow([ident, digest, "2026-11-28", stage, "", "", "False"])
    return path


def _spec_file(tmp_path, text):
    path = tmp_path / "spec.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _listing(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir())


def _pad_to(path, size):
    """Append a YAML comment so the file is exactly ``size`` bytes; a comment changes neither the parsed spec nor its hash."""
    body = path.read_bytes()
    pad = size - len(body)
    assert pad >= 2 and body.endswith(b"\n")
    path.write_bytes(body + b"#" + b"x" * (pad - 2) + b"\n")
    assert path.stat().st_size == size
    return path


def _padded_ledger(tmp_path, digest, size):
    """A valid ledger of exactly ``size`` bytes: the planned row first, then 167 long EXP-188 outcome rows, then a final
    EXP-188 row whose oos_mean_mid field is zero-padded (every field stays under the csv 131072 limit)."""
    def render(pad):
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(HEADER)
        writer.writerow(["EXP-191", digest, "2026-11-28", "planned", "", "", "False"])
        for _ in range(167):
            writer.writerow(["EXP-188", "1" * 64, "2026-11-28", "outcome", "0" * 100000, "", "False"])
        writer.writerow(["EXP-188", "1" * 64, "2026-11-28", "outcome", "0" * pad, "", "False"])
        return buf.getvalue().encode("utf-8")
    pad = size - len(render(0))
    assert 0 <= pad <= 131072
    path = tmp_path / "LEDGER.csv"
    path.write_bytes(render(pad))
    assert path.stat().st_size == size
    return path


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


# ---- oracle, planned-row selection and the receipt ------------------------------

def test_the_spec_hash_equals_the_hand_written_oracle(tmp_path):
    spec, _ = _copy(tmp_path)
    oracle = _oracle_hash(yaml.safe_load(spec.read_text(encoding="utf-8")))
    assert guard.require_preregistration(spec, _ledger(tmp_path, oracle))["spec_hash"] == oracle


def test_other_ids_and_stages_do_not_affect_the_planned_row(tmp_path):
    spec, digest = _copy(tmp_path)
    ledger = _rows(tmp_path, [("EXP-191", digest, "planned"), ("EXP-188", "1" * 64, "planned"),
                              ("EXP-191", "2" * 64, "outcome")])
    assert guard.require_preregistration(spec, ledger)["spec_hash"] == digest


def test_a_matching_hash_on_another_id_or_stage_is_not_a_planned_row(tmp_path):
    spec, digest = _copy(tmp_path)
    assert _refused(spec_path=spec, ledger_path=_rows(tmp_path, [("EXP-188", digest, "planned")])) == "planned_row_missing"
    assert _refused(spec_path=spec, ledger_path=_rows(tmp_path, [("EXP-191", digest, "outcome")])) == "planned_row_missing"


def test_with_one_amendment_the_last_of_two_planned_rows_must_match(tmp_path):
    spec, digest = _variant(tmp_path, lambda s: s.update(amendments=[{"note": "x"}]))
    old = "3" * 64
    passing = _rows(tmp_path, [("EXP-191", old, "planned"), ("EXP-191", digest, "planned")])
    assert guard.require_preregistration(spec, passing)["spec_hash"] == digest
    assert _refused(spec_path=spec, ledger_path=_rows(tmp_path, [("EXP-191", digest, "planned"), ("EXP-191", old, "planned")])) == "spec_hash_mismatch"
    assert _refused(spec_path=spec, ledger_path=_rows(tmp_path, [("EXP-191", digest, "planned")])) == "planned_row_ambiguous"
    three = [("EXP-191", old, "planned"), ("EXP-191", old, "planned"), ("EXP-191", digest, "planned")]
    assert _refused(spec_path=spec, ledger_path=_rows(tmp_path, three)) == "planned_row_ambiguous"


def test_the_receipt_has_exactly_the_checked_fields(tmp_path):
    spec, digest = _copy(tmp_path)
    log = tmp_path / "results" / "run_log.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"ts": "2026-11-29T00:00:00Z"}) + "\n", encoding="utf-8")
    receipt = guard.require_preregistration(spec, _ledger(tmp_path, digest), log)
    assert set(receipt) == {"spec_hash", "spec_hash_checked", "preregistered_at", "first_run_ts", "fill_model", "periods", "q_raw", "windows"}
    assert receipt["periods"] == ["2023H2", "2024", "2025"]
    assert receipt["windows"] == yaml.safe_load(REAL.read_text(encoding="utf-8")).get("windows")  # the raw block, unvalidated: the spec has none yet, so None
    assert receipt["q_raw"] == yaml.safe_load(REAL.read_text(encoding="utf-8"))["exp190_q_raw"]  # the pins come from the hash-checked spec
    assert receipt["preregistered_at"] == "2026-11-28 00:00:00+00:00"
    assert receipt["first_run_ts"] == "2026-11-29 00:00:00+00:00"
    assert receipt["fill_model"] == yaml.safe_load(REAL.read_text(encoding="utf-8"))["fill_model"]
    assert {k: receipt["fill_model"][k] for k in ("id", "constants_id", "fvf_id")} == {"id": "A", "constants_id": CONSTANTS, "fvf_id": FVF}


def test_a_populated_windows_block_passes_through_unchanged(tmp_path):
    block = {"data_start": "2023-01-01", "emit_from": "2023-07-01", "inner_end": "2025-01-01", "outer_year": 2025,
             "periods": [{"name": "2023H2", "start": "2023-07-01", "end": "2024-01-01"},
                         {"name": "2024", "start": "2024-01-01", "end": "2025-01-01"},
                         {"name": "2025", "start": "2025-01-01", "end": "2026-01-01"}]}  # quoted string dates, hand-written
    spec, digest = _variant(tmp_path, lambda s: s.update(windows=block))
    receipt = guard.require_preregistration(spec, _ledger(tmp_path, digest))
    assert receipt["spec_hash"] == digest
    assert receipt["windows"] == block


def test_no_call_writes_the_ledger_or_creates_a_file(tmp_path):
    spec, digest = _copy(tmp_path)
    ledger = _ledger(tmp_path, digest)
    before = (ledger.read_bytes(), _listing(tmp_path))
    guard.require_preregistration(spec, ledger)
    assert (ledger.read_bytes(), _listing(tmp_path)) == before
    ledger = _ledger(tmp_path, "0" * 64)
    before = (ledger.read_bytes(), _listing(tmp_path))
    assert _refused(spec_path=spec, ledger_path=ledger) == "spec_hash_mismatch"
    assert (ledger.read_bytes(), _listing(tmp_path)) == before
    absent = tmp_path / "none.csv"
    assert _refused(spec_path=spec, ledger_path=absent) == "planned_row_missing"
    assert not absent.exists() and _listing(tmp_path) == before[1]


# ---- refusals of the spec file and its fields -----------------------------------

def test_a_missing_spec_file_is_unreadable(tmp_path):
    assert _refused(spec_path=tmp_path / "absent.yaml", ledger_path=_ledger(tmp_path, "0" * 64)) == "spec_unreadable"


def test_a_spec_one_byte_over_1_mib_is_unreadable(tmp_path):
    spec, digest = _copy(tmp_path)
    _pad_to(spec, (1 << 20) + 1)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest)) == "spec_unreadable"


def test_a_spec_of_exactly_1_mib_passes_with_the_same_hash(tmp_path):
    spec, digest = _copy(tmp_path)
    _pad_to(spec, 1 << 20)
    assert guard.require_preregistration(spec, _ledger(tmp_path, digest))["spec_hash"] == digest


def test_a_spec_fifo_is_unreadable_without_blocking(tmp_path):
    fifo = tmp_path / "spec.fifo"
    os.mkfifo(fifo)
    assert _refused(spec_path=fifo, ledger_path=_ledger(tmp_path, "0" * 64)) == "spec_unreadable"


@pytest.mark.parametrize("text", ["- 1\n- 2\n", "id: [unclosed\n"], ids=["list", "unparseable"])
def test_a_spec_that_is_not_a_yaml_mapping_is_unreadable(tmp_path, text):
    spec = _spec_file(tmp_path, text)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, "0" * 64)) == "spec_unreadable"


@pytest.mark.parametrize("edit, reason", [
    (lambda s: s.update(id="EXP-188"), "spec_id_mismatch"),
    (lambda s: s.update(amendments={"note": "x"}), "spec_unreadable"),
    (lambda s: s.update(amendments="x"), "spec_unreadable"),
    (lambda s: s.update(fill_model="A"), "fill_model_missing"),
    (lambda s: s["fill_model"].update(fvf_id="0" * 64), "fvf_id_mismatch"),
], ids=["id", "amendments_mapping", "amendments_string", "fill_model_string", "fvf_id"])
def test_a_spec_field_refusal_names_its_reason(tmp_path, edit, reason):
    spec, digest = _variant(tmp_path, edit)
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest)) == reason


def test_a_malformed_run_log_first_line_is_refused(tmp_path):
    spec, digest = _copy(tmp_path)
    log = tmp_path / "results" / "run_log.jsonl"
    log.parent.mkdir()
    log.write_text("not json\n", encoding="utf-8")
    assert _refused(spec_path=spec, ledger_path=_ledger(tmp_path, digest), run_log_path=log) == "run_log_malformed"


# ---- ledger refusals ------------------------------------------------------------

def test_a_ledger_that_is_a_directory_is_malformed(tmp_path):
    spec, _ = _copy(tmp_path)
    (tmp_path / "ledger_dir").mkdir()
    assert _refused(spec_path=spec, ledger_path=tmp_path / "ledger_dir") == "ledger_malformed"


def test_a_ledger_over_16_mib_is_malformed(tmp_path):
    spec, digest = _copy(tmp_path)
    ledger = _ledger(tmp_path, digest)
    os.truncate(ledger, (16 << 20) + 1)
    assert _refused(spec_path=spec, ledger_path=ledger) == "ledger_malformed"


def test_a_ledger_of_exactly_16_mib_passes_the_guard(tmp_path):
    spec, digest = _copy(tmp_path)
    ledger = _padded_ledger(tmp_path, digest, 16 << 20)
    assert guard.require_preregistration(spec, ledger)["spec_hash"] == digest


def test_a_ledger_that_is_not_utf8_is_malformed(tmp_path):
    spec, _ = _copy(tmp_path)
    ledger = tmp_path / "LEDGER.csv"
    ledger.write_bytes(b"id,spec_hash\n\xff\xfe\x80\n")
    assert _refused(spec_path=spec, ledger_path=ledger) == "ledger_malformed"


def test_a_symlinked_spec_is_unreadable(tmp_path):
    spec, digest = _copy(tmp_path)
    link = tmp_path / "link.yaml"
    link.symlink_to(spec)
    assert _refused(spec_path=link, ledger_path=_ledger(tmp_path, digest)) == "spec_unreadable"


def test_a_symlinked_ledger_is_malformed(tmp_path):
    spec, digest = _copy(tmp_path)
    link = tmp_path / "link.csv"
    link.symlink_to(_ledger(tmp_path, digest))
    assert _refused(spec_path=spec, ledger_path=link) == "ledger_malformed"


def test_a_dangling_ledger_symlink_is_malformed_not_empty(tmp_path):
    spec, _ = _copy(tmp_path)
    link = tmp_path / "link.csv"
    link.symlink_to(tmp_path / "gone.csv")
    assert _refused(spec_path=spec, ledger_path=link) == "ledger_malformed"


def test_a_fifo_ledger_is_refused_without_blocking(tmp_path):
    spec, _ = _copy(tmp_path)
    fifo = tmp_path / "ledger.fifo"
    os.mkfifo(fifo)
    assert _refused(spec_path=spec, ledger_path=fifo) == "ledger_malformed"
