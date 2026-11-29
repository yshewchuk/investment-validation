"""EXP-188 S9c: run.py --stage report hands the plan frame and the sources' admitted events to size_pnl_assemble.assemble.
The happy path stubs the assembler; the malformed-plan cases run the real assemble, where check_plan refuses first."""
import copy
import json
import sys
import types

import pandas as pd
import pytest

from experiments import experiment_windows, size_pnl_assemble, size_pnl_driver
from tests.v2.research.test_size_pnl_driver import (  # noqa: F401  (bounded and registered_spec are autouse fixtures)
    OK, PLAN_FRAME, _install_sources, _run_main, bounded, registered_spec, sources)
from tests.v2.research.test_size_pnl_driver_outer import _argv_for

LADDER = {"band": {"E1": 0.1, "E3": -0.2}}


def _stub_assemble(monkeypatch, calls):
    monkeypatch.setattr(size_pnl_assemble, "assemble",
                        lambda out_dir, plan, **kwargs: calls.append((out_dir, plan, kwargs)) or {"report": "r", "sections": 0, "rows": 0})


def _csv(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_run_py_report_stage_calls_assemble_with_the_plan_frame_and_admitted(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    calls = []
    _stub_assemble(monkeypatch, calls)
    src = sources()
    _install_sources(monkeypatch, src)
    assert run_py.main(_argv_for(tmp_path, "report")) == 0
    out_dir, plan, kwargs = calls[0]
    pd.testing.assert_frame_equal(plan, PLAN_FRAME)  # the plan frame itself: assemble derives the tickers and the binding from it
    assert kwargs.pop("admitted") is src.admitted  # check_plan runs inside assemble, on the sources' admitted events
    assert kwargs == {"expected": src.expected, "spec_hash": "SPEC", "snapshot": "snap-1", "stored_gate": None,
                      "accepted_gap": None, "ladder": None, "board_ledger": None,
                      "windows": experiment_windows.parse_windows({"windows": experiment_windows.REGISTERED.block()})}  # the requested identity; the spec's windows (the registered_spec fixture); no tickers or binding; no stored gate, gap, ladder or board ledger given
    assert json.loads(capsys.readouterr().out)["sections"] == 0


def test_run_py_report_stage_passes_a_valid_stored_gate_csv_to_assemble(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    path = _csv(tmp_path / "transactions.csv", "event_id,ret,other\nE1,0.1,x\nE3,-0.2,y\n")
    calls = []
    _stub_assemble(monkeypatch, calls)
    _install_sources(monkeypatch, sources())
    assert run_py.main(_argv_for(tmp_path, "report", "--stored-gate", path)) == 0
    assert calls[0][2]["stored_gate"] == {"selected": {"E1": 0.1, "E3": -0.2}}
    assert json.loads(capsys.readouterr().out)["sections"] == 0


def test_run_py_report_stage_refuses_a_stored_gate_csv_missing_a_column(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    path = _csv(tmp_path / "transactions.csv", "event_id,pnl\nE1,0.1\n")
    calls = []
    _stub_assemble(monkeypatch, calls)
    _install_sources(monkeypatch, sources())
    assert run_py.main(_argv_for(tmp_path, "report", "--stored-gate", path)) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "stored_gate_columns"
    assert calls == []


def test_run_py_report_stage_refuses_a_stored_gate_csv_with_a_nan_ret_before_assemble(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    path = _csv(tmp_path / "transactions.csv", "event_id,ret\nE1,0.1\nE2,\n")
    calls = []
    _stub_assemble(monkeypatch, calls)
    _install_sources(monkeypatch, sources())
    assert run_py.main(_argv_for(tmp_path, "report", "--stored-gate", path)) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "stored_gate_invalid"
    assert calls == []


def test_run_py_report_stage_refuses_an_empty_stored_gate_file_as_unreadable_before_assemble(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    path = _csv(tmp_path / "stored.csv", "")
    calls = []
    _stub_assemble(monkeypatch, calls)
    _install_sources(monkeypatch, sources())
    assert run_py.main(_argv_for(tmp_path, "report", "--stored-gate", path)) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "stored_gate_unreadable"
    assert calls == []


def test_run_py_report_stage_passes_accept_gate_gap_and_gate_ladder_to_assemble(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    ladder = tmp_path / "ladder.json"
    ladder.write_text(json.dumps(LADDER), encoding="utf-8")
    calls = []
    _stub_assemble(monkeypatch, calls)
    _install_sources(monkeypatch, sources())
    assert run_py.main(_argv_for(tmp_path, "report", "--accept-gate-gap", "named gap", "--gate-ladder", str(ladder))) == 0
    assert calls[0][2]["accepted_gap"] == "named gap"
    assert calls[0][2]["ladder"] == LADDER
    assert json.loads(capsys.readouterr().out)["sections"] == 0


def test_run_py_report_stage_refuses_a_gate_ladder_holding_null_before_assemble(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    ladder = tmp_path / "ladder.json"
    ladder.write_text("null", encoding="utf-8")
    calls = []
    _stub_assemble(monkeypatch, calls)
    _install_sources(monkeypatch, sources())
    assert run_py.main(_argv_for(tmp_path, "report", "--gate-ladder", str(ladder))) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "gate_ladder_invalid"
    assert calls == []


def test_run_py_refuses_accept_gate_gap_on_the_outer_stage_before_importing_sources(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    assert run_py.main(_argv_for(tmp_path, "outer", "--accept-gate-gap", "named gap")) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "accept_gate_gap_not_supported"


def test_run_py_refuses_gate_ladder_on_the_outer_stage_before_importing_sources(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    ladder = tmp_path / "ladder.json"
    ladder.write_text(json.dumps(LADDER), encoding="utf-8")
    assert run_py.main(_argv_for(tmp_path, "outer", "--gate-ladder", str(ladder))) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "gate_ladder_not_supported"


def test_run_py_refuses_a_stored_gate_on_the_outer_stage_before_importing_sources(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    path = _csv(tmp_path / "stored.csv", "event_id,ret\nE1,0.1\n")
    assert run_py.main(_argv_for(tmp_path, "outer", "--stored-gate", path)) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "stored_gate_not_supported"


def test_run_py_report_stage_refuses_event_ids_before_assemble(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    ids = tmp_path / "ids.json"
    ids.write_text('["E1"]', encoding="utf-8")
    calls = []
    monkeypatch.setattr(size_pnl_assemble, "assemble", lambda *args, **kwargs: calls.append(args) or {"report": "r", "sections": 0, "rows": 0})
    assert run_py.main(_argv_for(tmp_path, "report", "--event-ids", str(ids))) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "event_ids_not_supported"
    assert calls == []


def test_run_py_report_stage_refuses_malformed_plans_through_the_real_assemble(tmp_path, monkeypatch, capsys):
    # No stub: assemble runs check_plan on the sources' admitted events and the plan before it reads any receipt,
    # so each refusal below is check_plan's own reason, not a missing-receipt refusal.
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    malformed = {
        "missing_ticker_column": (PLAN_FRAME.drop(columns=["ticker"]), "plan_malformed"),
        "invalid_event_date": (PLAN_FRAME.assign(event_date="not a date"), "plan_malformed"),
        "numeric_ticker": (PLAN_FRAME.assign(ticker=1), "plan_malformed"),
        "duplicate_event_id": (pd.concat([PLAN_FRAME, PLAN_FRAME.iloc[:1]]), "duplicate_event_id"),
        "invalid_session": (PLAN_FRAME.assign(session="XYZ"), "plan_session_invalid"),
        "null_entry_date": (PLAN_FRAME.assign(entry_date=[pd.NaT, *PLAN_FRAME["entry_date"].iloc[1:]]), "plan_malformed"),
    }
    for name, (plan, reason) in malformed.items():
        _install_sources(monkeypatch, sources(plan_frame=plan))
        assert run_py.main(_argv_for(tmp_path, "report")) == 2, name
        printed = json.loads(capsys.readouterr().out)
        assert printed["refused"] == "EXPERIMENT_IDENTITY_CONFLICT", name
        assert printed["reason"] == reason, name
    assert not (tmp_path / "out" / "REPORT.md").exists()


# ---- inner and outer stages: the spec gate runs after the receipt and before the bounded check, any read, and the --sources factory ----


def _recording_factory(monkeypatch, calls):
    """Make the ``--sources`` spec FAKE a factory that records each call and returns valid sources."""
    module = types.ModuleType("exp188_fake_sources")
    module.make = lambda args: calls.append(args) or sources()
    monkeypatch.setitem(sys.modules, "exp188_fake_sources", module)


@pytest.mark.parametrize("stage", ["inner", "outer", "report"])
@pytest.mark.parametrize("spec", [{}, {"windows": {"data_start": "2023-01-01"}}], ids=["no-windows-key", "partial-windows-block"])
def test_run_py_refuses_a_bad_windows_block_before_the_bounded_check_and_the_sources_factory(tmp_path, monkeypatch, capsys, stage, spec):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    monkeypatch.setattr(run_py.size_pnl_prereg, "load_spec", lambda spec_path=None: (spec, "SPEC"))
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    calls = []
    _recording_factory(monkeypatch, calls)
    assert run_py.main(_argv_for(tmp_path, stage)) == 2
    printed = json.loads(capsys.readouterr().out)
    assert printed["refused"] == "INVALID_EXPERIMENT_SPEC" and printed["reason"] == "windows_invalid"
    assert calls == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("stage", ["inner", "outer", "report"])
def test_run_py_refuses_a_spec_that_differs_from_the_preregistered_one_before_the_sources_factory(tmp_path, monkeypatch, capsys, stage):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    monkeypatch.setattr(run_py.size_pnl_prereg, "load_spec", lambda spec_path=None: ({"windows": experiment_windows.REGISTERED.block()}, "OTHER"))
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    calls = []
    _recording_factory(monkeypatch, calls)
    assert run_py.main(_argv_for(tmp_path, stage)) == 2
    printed = json.loads(capsys.readouterr().out)
    assert printed["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and printed["reason"] == "spec_not_preregistered"
    assert calls == [] and not (tmp_path / "out").exists()


def test_run_py_report_stage_hands_the_hash_checked_spec_to_the_sources_factory(tmp_path, monkeypatch, capsys):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    spec = {"windows": experiment_windows.REGISTERED.block()}
    monkeypatch.setattr(run_py.size_pnl_prereg, "load_spec", lambda spec_path=None: (spec, "SPEC"))
    monkeypatch.setenv("BOUNDED_RUN_NESTED", "1")
    calls = []
    _recording_factory(monkeypatch, calls)
    assembled = []
    _stub_assemble(monkeypatch, assembled)
    assert run_py.main(_argv_for(tmp_path, "report")) == 0
    assert len(calls) == 1 and calls[0].experiment_spec == spec  # the report stage's factory sees the hash-checked spec
    assert assembled[0][2]["windows"] == experiment_windows.parse_windows(spec)  # and assemble receives the parsed windows
    assert json.loads(capsys.readouterr().out)["sections"] == 0


@pytest.mark.parametrize("stage", ["inner", "outer"])
@pytest.mark.parametrize("spec", [{"windows": experiment_windows.REGISTERED.block(), "selection_binding": "pre_selection"},
                                  {"windows": experiment_windows.REGISTERED.block()}],
                         ids=["pre-selection-binding", "windows-only"])
def test_run_py_hands_the_hash_checked_spec_to_the_sources_factory(tmp_path, monkeypatch, capsys, stage, spec):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    monkeypatch.setattr(run_py.size_pnl_prereg, "load_spec", lambda spec_path=None: (spec, "SPEC"))
    monkeypatch.setenv("BOUNDED_RUN_NESTED", "1")
    calls = []
    _recording_factory(monkeypatch, calls)
    runs = []
    monkeypatch.setattr(size_pnl_driver, "run", lambda *a, **k: runs.append((a, k)) or {"stage": stage})  # nothing is computed
    expected_spec = copy.deepcopy(spec)
    assert run_py.main(_argv_for(tmp_path, stage)) == 0
    assert len(calls) == 1
    assert calls[0].experiment_spec == expected_spec
    assert len(runs) == 1 and runs[0][0][1] == stage
    assert json.loads(capsys.readouterr().out) == {"stage": stage}
