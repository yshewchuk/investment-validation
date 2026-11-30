"""EXP-191 prepare: output-path refusals, directory durability, progress and coverage lines, and the run.py refusals
of inputs, sources and printed paths. Helpers and fixtures come from test_size_mw_prepare; nothing here reads data/."""
import json
import os
import re
from pathlib import Path

import pytest

from engine.v2.foundation import artifacts
from engine.v2.ops.errors import OpsError, fail
from experiments import size_mw_prepare as prepare, size_width_a_fills
from tests.v2.research.test_size_mw_prepare import (EXP, RECEIPT, RUN_MODULE, _argv, _expected_file, _no_load, _set_table,
                                                    _sha, _table, factory, isolated, passed_guard, sources)
from tests.v2.research.test_size_pnl_driver import PLAN_FRAME

OUT_KINDS = ["file", "below_file", "dangling", "receipts_file"]


def _invalid_out(tmp_path, kind):
    """An out dir that must be refused: a file, a path below a file, a dangling symlink, or a file named receipts."""
    if kind == "file":
        out = tmp_path / "out"
        out.write_text("x", encoding="utf-8")
    elif kind == "below_file":
        (tmp_path / "f").write_text("x", encoding="utf-8")
        out = tmp_path / "f" / "sub"
    elif kind == "dangling":
        out = tmp_path / "out"
        out.symlink_to(tmp_path / "missing")
    else:
        out = tmp_path / "out"
        out.mkdir()
        (out / "receipts").write_text("x", encoding="utf-8")
    return out


def _tree(root):
    """Every path under ``root``, symlinks listed and not followed, directories with a trailing slash."""
    return sorted(f"{p.relative_to(root)}/" if p.is_dir() and not p.is_symlink() else str(p.relative_to(root))
                  for p in root.rglob("*"))


# ---- out-dir refusals, before any load or write --------------------------------------

@pytest.mark.parametrize("kind", OUT_KINDS)
def test_an_invalid_out_dir_refuses_before_any_load_and_creates_nothing(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(prepare.driver, "_load", _no_load)
    out = _invalid_out(tmp_path, kind)
    before = _tree(tmp_path)
    with pytest.raises(OpsError) as caught:
        prepare.run(sources(), out, prereg=lambda: RECEIPT)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "out_dir_invalid"
    assert "--out-dir must be a directory or a new path under one" in caught.value.problem.message
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("kind", OUT_KINDS)
def test_an_invalid_out_dir_through_main_prints_one_refusal(tmp_path, capsys, passed_guard, factory, kind):
    argv = _argv(tmp_path, _expected_file(tmp_path))
    argv[argv.index("--out-dir") + 1] = str(_invalid_out(tmp_path, kind))
    code = RUN_MODULE.main(argv)
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2
    assert refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "out_dir_invalid"
    assert "--out-dir must be a directory or a new path under one" in refusal["message"]


def test_sources_are_checked_before_the_out_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare.driver, "_load", _no_load)
    out = _invalid_out(tmp_path, "file")
    with pytest.raises(OpsError) as caught:
        prepare.run(None, out, prereg=lambda: RECEIPT)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "sources_invalid"


# ---- valid out dirs ------------------------------------------------------------------

def test_an_out_dir_that_is_a_symlink_to_a_directory_is_accepted(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    prepare.run(sources(), link, prereg=lambda: RECEIPT)
    assert (real / "receipts" / "population.json").exists()


def test_a_nested_new_out_dir_is_created_with_its_receipt(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    out = tmp_path / "a" / "b" / "c"
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    assert (out / "population.parquet").exists() and (out / "receipts" / "population.json").exists()


def test_each_new_directory_and_its_parent_are_synced(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    synced, real = [], artifacts.fsync_directory

    def recorder(path):
        synced.append(Path(path))
        real(path)
    monkeypatch.setattr(artifacts, "fsync_directory", recorder)
    prepare.run(sources(), tmp_path / "a" / "b", prereg=lambda: RECEIPT)
    assert {tmp_path, tmp_path / "a", tmp_path / "a" / "b"} <= set(synced)


# ---- progress, coverage and the receipt's sources ------------------------------------

def test_the_loaded_progress_line_goes_to_stderr_and_stdout_stays_empty(tmp_path, monkeypatch, capsys):
    _set_table(monkeypatch, _table())
    prepare.run(sources(), tmp_path / "out", prereg=lambda: RECEIPT)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert re.search(r"(?m)^\[size_mw\] stage=prepare loaded rows=4 elapsed=\d+\.\ds rss=\d+MB$", captured.err)


def test_coverage_counts_admitted_and_common_separately_in_2025(tmp_path, monkeypatch, capsys):
    _set_table(monkeypatch, _table())  # the plan lacks E4 (2025), which is admitted but not common
    src = sources(plan_frame=PLAN_FRAME[PLAN_FRAME["event_id"] != "E4"])
    summary = prepare.run(src, tmp_path / "out", prereg=lambda: RECEIPT)
    assert summary["coverage"]["2025"] == {"admitted": 2, "common": 1, "own": {"M0": 1, "BC": 1, "M3": 1, "E-log": 1, "N-log": 1}, "lost_only": {"M0": 0, "BC": 0, "M3": 0, "E-log": 0, "N-log": 0}}
    assert "[size_mw] coverage 2025 admitted=2 common=1 excluded=1" in capsys.readouterr().err


def test_the_receipt_sources_hold_the_listed_files_with_their_hashes(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    body = json.loads((out / "receipts" / "population.json").read_text(encoding="utf-8"))
    listed = {*size_width_a_fills.SOURCE_FILES, "size_mw_prepare.py", "size_mw_prereg.py", "size_mw_success.py",
              "EXP-189_short_vol_width_tuning/run.py", "EXP-191_model_x_width_short_vol/run.py"}
    assert listed <= set(body["sources"])
    for name, digest in body["sources"].items():
        assert digest == _sha(EXP / name)
    assert set(body) == {"stage", "inputs", "fill_model", "coverage", "events", "population_sha256", "sources", "bias_ratio", "arms", "content_hash"}


# ---- run.py refusals of the parser and the inputs --------------------------------------

def test_a_missing_no_ledger_flag_exits_2(tmp_path):
    with pytest.raises(SystemExit) as caught:
        RUN_MODULE.main(_argv(tmp_path, _expected_file(tmp_path), no_ledger=False))
    assert caught.value.code == 2


def test_an_unknown_stage_exits_2(tmp_path):
    argv = _argv(tmp_path, _expected_file(tmp_path))
    argv[1] = "bogus"
    with pytest.raises(SystemExit) as caught:
        RUN_MODULE.main(argv)
    assert caught.value.code == 2


def _refusal(capsys, code_expected, argv):
    """Run main and return its one printed refusal, after checking the exit code."""
    code = RUN_MODULE.main(argv)
    refusal = json.loads(capsys.readouterr().out)
    assert code == code_expected
    return refusal


def test_a_missing_expected_file_is_input_unreadable(tmp_path, capsys, passed_guard, factory):
    refusal = _refusal(capsys, 2, _argv(tmp_path, tmp_path / "missing.json"))
    assert refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "input_unreadable"


def test_an_expected_file_that_is_not_json_is_input_unreadable(tmp_path, capsys, passed_guard, factory):
    path = tmp_path / "expected.json"
    path.write_text("not json", encoding="utf-8")
    refusal = _refusal(capsys, 2, _argv(tmp_path, path))
    assert refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "input_unreadable"


def test_an_expected_json_list_is_input_unreadable(tmp_path, capsys, passed_guard, factory):
    refusal = _refusal(capsys, 2, _argv(tmp_path, _expected_file(tmp_path, [1, 2])))
    assert refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "input_unreadable"


def test_an_expected_symlink_is_input_unreadable(tmp_path, capsys, passed_guard, factory):
    # EXP-189 _read_input opens with O_NOFOLLOW, so the symlink raises OSError, which _read_json maps to input_unreadable
    link = tmp_path / "expected_link.json"
    link.symlink_to(_expected_file(tmp_path))
    refusal = _refusal(capsys, 2, _argv(tmp_path, link))
    assert refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "input_unreadable"


def test_an_expected_fifo_is_input_not_regular_or_too_large(tmp_path, capsys, passed_guard, factory):
    fifo = tmp_path / "expected.fifo"
    os.mkfifo(fifo)
    refusal = _refusal(capsys, 2, _argv(tmp_path, fifo))
    assert refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "input_not_regular_or_too_large"


def test_an_unimportable_sources_module_is_sources_invalid(tmp_path, capsys, passed_guard):
    refusal = _refusal(capsys, 2, _argv(tmp_path, _expected_file(tmp_path), sources_spec="no_such_module_exp191:make"))
    assert refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "sources_invalid"


def test_a_printed_refusal_scrubs_the_absolute_paths(tmp_path, capsys, passed_guard, factory):
    secret = f"{tmp_path}/secret/file.json"

    def make(args):
        raise fail("INVALID_EXPERIMENT_SPEC", f"cannot open {secret} now", details={"reason": "x_reason"})
    factory["make"] = make
    refusal = _refusal(capsys, 2, _argv(tmp_path, _expected_file(tmp_path)))
    assert str(tmp_path) not in refusal["message"]
    assert "<path>" in refusal["message"] and refusal["message"].endswith("now")
    assert refusal["reason"] == "x_reason"
