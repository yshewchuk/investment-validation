"""EXP-191 prepare-stage tests on the EXP-188 synthetic sources, and the run.py gates.

Expected values are hand-written or hashed from the files; nothing here calls the code under test to make an oracle.
"""
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import experiment_windows, lib, size_mw_prepare as prepare, size_mw_prereg as guard, size_mw_qraw as qraw
from experiments import size_pnl_driver as base, size_pnl_readers as readers, size_pnl_receipts as receipts
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research.test_size_pnl_driver import EXPECTED, FACTS, PLAN_FRAME, sources

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments"
RUN = EXP / "EXP-191_model_x_width_short_vol" / "run.py"
FILL = {"id": "A", "constants_id": "22e1bc6823ee05ffd3b08130c39f9b48a9c22364e0e256d7482bb4ecb19d67fb",
        "fvf_id": "735f3e6cb2fa65c303599152cfa6fead2d7950e9bcb367117d50ed25faffc0b7"}
RECEIPT = {"spec_hash": "SPEC", "spec_hash_checked": True, "preregistered_at": "2026-11-28 00:00:00+00:00",
           "first_run_ts": None, "fill_model": FILL, "periods": ["2023H2", "2024", "2025"], "windows": experiment_windows.REGISTERED.block()}
# event id -> (event_date, M0 pred_move, M0 pred_crush): the hand-written oracle of the population
ROWS = {"E1": ("2023-06-10", 5.0, -12.0), "E2": ("2024-08-07", 6.0, -11.0),
        "E3": ("2025-01-15", 7.0, -10.0), "E4": ("2025-02-12", 8.0, -9.0)}
# the older tests' stand-in for the Q_raw fit files (the real loader is tested in test_size_mw_qraw): hand-written pins and forecasts
QPINS = {"fit_2023.json": "sha256:" + "1" * 64, "fit_2024.json": "sha256:" + "2" * 64, "fit_2025.json": "sha256:" + "3" * 64}
QRAW = {"E1": 4.0, "E2": 4.5, "E3": 5.0, "E4": 6.25}


def _load_run():
    spec = importlib.util.spec_from_file_location("exp191_run_under_test", RUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN_MODULE = _load_run()


REAL_PREPARE = base._prepare
OTHERS = {}  # arm -> function of the M0 table giving that arm's table; reset per test


def _with_arms(src, stage, ids=None, *admission):
    """The real _prepare, then a fake candidate model id-<arm> for each arm the roster lacks: its table is OTHERS[arm](M0's), else M0's."""
    roster, bound, production = REAL_PREPARE(src, stage, ids, *admission)
    m0 = next(m["model_id"] for m in roster["models"] if "M0" in m["roles"])
    models, tables = list(roster["models"]), dict(bound["tables"])
    for arm in ("M3", "E-log", "N-log"):
        if any(arm in m["roles"] for m in models): continue
        models.append({"model_id": f"id-{arm}", "roles": [arm], "kind": "candidate"})
        tables[f"id-{arm}"] = {**tables[m0], "table": OTHERS[arm](tables[m0]["table"]) if arm in OTHERS else tables[m0]["table"], "binding": {"model": arm}}
    return {**roster, "models": models}, {**bound, "tables": tables}, production


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Bounded, no real ledger, the outer bind is a pass-through, and the other arms are fakes that follow the M0 table (see OTHERS)."""
    monkeypatch.setenv("BOUNDED_RUN_NESTED", "1")
    monkeypatch.setattr(lib, "LEDGER_PATH", tmp_path / "absent" / "LEDGER.csv")
    monkeypatch.setattr(base.outer_inputs, "bind_outer", lambda plan, read, bound, roster, admit, **kw: bound)
    monkeypatch.setattr(sys.modules[__name__], "OTHERS", {})
    monkeypatch.setattr(base, "_prepare", _with_arms)
    monkeypatch.setattr(qraw, "pins", lambda receipt: dict(QPINS))  # the older tests' Q_raw stand-ins; test_size_mw_qraw uses the real ones
    monkeypatch.setattr(qraw, "load_fits", lambda fits_dir, pins: (dict(QPINS), list(QRAW.items())))


def _per_arm(n):
    return {"M0": n, "BC": n, "M3": n, "E-log": n, "N-log": n}  # BC's coverage is M0's


def _table(ids=tuple(ROWS), moved=None):
    """The M0 table over ``ids``, with pred_move replaced by ``moved`` where given."""
    moved = moved or {}
    return pd.DataFrame({"event_date": pd.to_datetime([ROWS[e][0] for e in ids]),
                         "pred_move": [moved.get(e, ROWS[e][1]) for e in ids],
                         "pred_crush": [ROWS[e][2] for e in ids]}, index=pd.Index(list(ids), name="event_id"))


def _set_table(monkeypatch, table):
    def tables(bound, roster, admitted, production, **kw):
        key = next(m["model_id"] for m in roster["models"] if "M0" in m["roles"])
        return {key: {"status": "ready", "table": table, "binding": {"model": "M0"}}}
    monkeypatch.setattr(readers, "model_tables", tables)


def _files(out):
    return {"population.parquet": (out / "population.parquet").read_bytes(),
            "receipts/population.json": (out / "receipts" / "population.json").read_bytes()}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- prepare.run -------------------------------------------------------------------

def test_the_population_receipt_and_logs_of_a_happy_run(tmp_path, monkeypatch, capsys):
    _set_table(monkeypatch, _table(ids=("E4", "E3", "E2", "E1")))  # reversed: the output is sorted by event_id
    out = tmp_path / "out"
    summary = prepare.run(sources(), out, prereg=lambda: RECEIPT)
    captured = capsys.readouterr()
    assert captured.out == ""
    frame = pd.read_parquet(out / "population.parquet")
    assert list(frame.columns) == ["event_id", "event_date", "f_M0", "f_BC", "f_M3", "f_E-log", "f_N-log", "f_Q_raw", "pred_crush"]
    assert frame["event_id"].tolist() == ["E1", "E2", "E3", "E4"]
    assert frame["event_date"].tolist() == list(pd.to_datetime(["2023-06-10", "2024-08-07", "2025-01-15", "2025-02-12"]))
    assert frame["f_M0"].tolist() == [5.0, 6.0, 7.0, 8.0]
    assert frame["f_BC"].tolist()[:3] == [5.0, 6.0, 7.0] and np.isnan(frame["f_BC"].iloc[3])  # default MIN_N: every month falls back to r = 1.0; E4 is after January 2025
    for arm in ("M3", "E-log", "N-log"): assert frame[f"f_{arm}"].tolist() == [5.0, 6.0, 7.0, 8.0]  # the fake arms copy M0's table
    assert frame["f_Q_raw"].tolist() == [4.0, 4.5, 5.0, 6.25]  # the stand-in fit values, by event_id
    assert frame["pred_crush"].tolist() == [-12.0, -11.0, -10.0, -9.0]
    coverage = {"2023": {"admitted": 1, "common": 1, "own": _per_arm(1), "lost_only": _per_arm(0)},
                "2024": {"admitted": 1, "common": 1, "own": _per_arm(1), "lost_only": _per_arm(0)},
                "2025": {"admitted": 2, "common": 2, "own": _per_arm(2), "lost_only": _per_arm(0)}}
    assert summary == {"stage": "prepare", "events": 4, "coverage": coverage}
    body = json.loads((out / "receipts" / "population.json").read_text(encoding="utf-8"))
    assert body["stage"] == "prepare" and body["events"] == 4 and body["coverage"] == coverage
    assert body["arms"]["M3"] == {"model_id": "id-M3", "run_as": "M3", "names": ["M3"], "bindings": {"inner": {"model": "M3"}, "outer": {"model": "M3"}}}
    assert body["arms"]["M0"]["run_as"] == "M0" and body["arms"]["M0"]["names"] == ["M0"]
    assert body["arms"]["BC"]["run_as"] == "BC" and body["arms"]["BC"]["names"] == ["BC"] and body["arms"]["BC"]["bindings"] == body["arms"]["M0"]["bindings"]
    assert body["bias_ratio"] == receipts.load_receipt(out / "receipts" / "bias_ratio.json")["content_hash"]
    assert body["fill_model"] == FILL and body["inputs"]["spec_hash"] == "SPEC"
    assert body["population_sha256"] == _sha(out / "population.parquet")
    assert body["sources"]["EXP-191_model_x_width_short_vol/run.py"] == _sha(RUN)
    assert body["sources"]["EXP-189_short_vol_width_tuning/run.py"] == _sha(EXP / "EXP-189_short_vol_width_tuning" / "run.py")
    assert body["sources"]["size_mw_prepare.py"] == _sha(EXP / "size_mw_prepare.py")
    assert body["sources"]["size_pnl_shortvol.py"] == _sha(EXP / "size_pnl_shortvol.py")
    for name in ("size_pnl_driver.py", "size_pnl_readers.py", "size_width_driver.py", "label_availability.py", "size_pnl_inputs.py"):
        assert body["sources"][name] == _sha(EXP / name)
    assert "[size_mw] stage=prepare start" in captured.err and "[size_mw] stage=prepare end" in captured.err
    assert "[size_mw] coverage 2025 admitted=2 common=2 excluded=0" in captured.err


def test_an_exact_rerun_succeeds_and_leaves_the_bytes_unchanged(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    before = _files(out)
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    assert _files(out) == before and not list(out.glob("*.tmp"))


def test_a_changed_forecast_refuses_report_input_changed_and_leaves_both_files(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    before = _files(out)
    _set_table(monkeypatch, _table(moved={"E2": 6.5}))
    with pytest.raises(Refusal) as caught:
        prepare.run(sources(), out, prereg=lambda: RECEIPT)
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details["reason"] == "report_input_changed"
    assert _files(out) == before and not list(out.glob("*.tmp"))


def test_a_receipt_only_change_refuses_population_changed_and_leaves_both_files(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    before = _files(out)
    with pytest.raises(Refusal) as caught:
        prepare.run(sources(), out, prereg=lambda: {**RECEIPT, "spec_hash": "OTHER"})
    assert caught.value.details["reason"] == "population_changed"
    assert _files(out) == before


def test_an_empty_population_refuses_and_writes_nothing(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    src = sources(facts=lambda ids: FACTS.reindex(list(ids)).assign(pre_iv30=np.nan))  # every event loses a fact
    out = tmp_path / "out"
    with pytest.raises(Refusal) as caught:
        prepare.run(src, out, prereg=lambda: RECEIPT)
    assert caught.value.details["reason"] == "empty_population"
    assert not out.exists()


def test_a_table_with_no_2025_forecast_refuses_outer_predictions_unbound(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table(ids=("E1", "E2")))
    OTHERS.update({arm: (lambda t: _table()) for arm in ("M3", "E-log", "N-log")})  # the other arms do have 2025 rows: only M0's common population lacks them
    out = tmp_path / "out"
    with pytest.raises(Refusal) as caught:
        prepare.run(sources(), out, prereg=lambda: RECEIPT)
    assert caught.value.details["reason"] == "outer_predictions_unbound"
    assert not out.exists()


def _reason(exc):
    return (exc.problem.details if isinstance(exc, OpsError) else exc.details)["reason"]


def test_a_planned_event_missing_from_the_plan_is_not_in_the_population(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())  # the M0 table has E1..E4; the plan has no E1
    src = sources(plan_frame=PLAN_FRAME[PLAN_FRAME["event_id"] != "E1"])
    out = tmp_path / "out"
    summary = prepare.run(src, out, prereg=lambda: RECEIPT)
    frame = pd.read_parquet(out / "population.parquet")
    assert frame["event_id"].tolist() == ["E2", "E3", "E4"]
    assert summary["coverage"]["2023"] == {"admitted": 1, "common": 0, "own": _per_arm(0), "lost_only": _per_arm(0)}
    body = json.loads((out / "receipts" / "population.json").read_text(encoding="utf-8"))
    assert body["coverage"]["2023"] == {"admitted": 1, "common": 0, "own": _per_arm(0), "lost_only": _per_arm(0)} and body["events"] == 3


def test_a_plan_without_a_2025_event_refuses_outer_predictions_unbound_and_writes_nothing(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())  # the M0 table has E3 and E4 (2025); the plan has neither
    src = sources(plan_frame=PLAN_FRAME[~PLAN_FRAME["event_id"].isin(["E3", "E4"])])
    out = tmp_path / "out"
    with pytest.raises((OpsError, Refusal)) as caught:
        prepare.run(src, out, prereg=lambda: RECEIPT)
    assert _reason(caught.value) == "outer_predictions_unbound"
    assert not out.exists()


def test_a_late_failure_leaves_no_population_receipt_and_no_tmp(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())

    def boom(*args, **kwargs):
        raise RuntimeError("late failure")
    out = tmp_path / "out"
    with monkeypatch.context() as m:
        m.setattr(base, "_receipt", boom)
        with pytest.raises(RuntimeError):
            prepare.run(sources(), out, prereg=lambda: RECEIPT)
    assert not (out / "receipts" / "population.json").exists()
    assert not list(out.rglob("*.tmp"))
    # design R2: the population file frozen before the failure stays, unbound (no receipt names it) and never reported
    assert (out / "population.parquet").exists()
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    assert (out / "receipts" / "population.json").exists()
    body = json.loads((out / "receipts" / "population.json").read_text(encoding="utf-8"))
    assert body["population_sha256"] == _sha(out / "population.parquet")


def _no_load(*args, **kwargs):
    raise AssertionError("the loaders must not run before the gates pass")


def test_the_default_guard_refuses_planned_row_missing_before_any_load_or_write(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare.driver, "_load", _no_load)
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        prepare.run(sources(), out)
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.problem.details["reason"] == "planned_row_missing"
    assert not out.exists()


def test_an_unbounded_run_refuses_not_bounded_before_any_load_or_write(tmp_path, monkeypatch):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    monkeypatch.setattr(prepare.driver, "_load", _no_load)
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        prepare.run(sources(), out, prereg=lambda: RECEIPT)
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "not_bounded"
    assert not out.exists()


def test_a_none_source_refuses_sources_invalid_before_any_load_or_write(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare.driver, "_load", _no_load)
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        prepare.run(None, out, prereg=lambda: RECEIPT)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "sources_invalid"
    assert not out.exists()


# ---- run.py gates -----------------------------------------------------------------

@pytest.fixture
def passed_guard(monkeypatch):
    monkeypatch.setattr(guard, "require_preregistration", lambda *a, **k: dict(RECEIPT))


@pytest.fixture
def factory(monkeypatch):
    """The importable module ``size_mw_test_sources``: its ``make(args)`` returns ``state["make"](args)``."""
    state = {"make": lambda args: sources()}
    module = types.ModuleType("size_mw_test_sources")
    module.make = lambda args: state["make"](args)
    monkeypatch.setitem(sys.modules, "size_mw_test_sources", module)
    return state


def _expected_file(tmp_path, body=EXPECTED):
    path = tmp_path / "expected.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _argv(tmp_path, expected, sources_spec="size_mw_test_sources:make", no_ledger=True):
    argv = ["--stage", "prepare", "--out-dir", str(tmp_path / "out"), "--expected", str(expected), "--sources", sources_spec]
    return argv + (["--no-ledger"] if no_ledger else [])


def test_the_guard_refuses_first_even_unbounded_with_a_missing_expected_file(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    code = RUN_MODULE.main(_argv(tmp_path, tmp_path / "missing.json", sources_spec="no_such_module_exp191:make"))
    assert code == 2
    refusal = json.loads(capsys.readouterr().out)
    assert refusal["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and refusal["reason"] == "planned_row_missing"


def test_not_bounded_refuses_before_the_sources_module_is_imported(tmp_path, monkeypatch, capsys, passed_guard):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    code = RUN_MODULE.main(_argv(tmp_path, _expected_file(tmp_path), sources_spec="never_imported_exp191:make"))
    assert code == 2 and json.loads(capsys.readouterr().out)["reason"] == "not_bounded"
    assert "never_imported_exp191" not in sys.modules


def test_an_expected_file_without_the_identities_refuses_input_unreadable(tmp_path, capsys, passed_guard, factory):
    code = RUN_MODULE.main(_argv(tmp_path, _expected_file(tmp_path, {"plan_id": "PLAN"})))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "input_unreadable"


def test_sources_expected_identities_must_match_the_expected_file(tmp_path, capsys, passed_guard, factory):
    factory["make"] = lambda args: sources(expected={**EXPECTED, "panel_id": "OTHER"})
    code = RUN_MODULE.main(_argv(tmp_path, _expected_file(tmp_path)))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and refusal["reason"] == "expected_mismatch"


def test_a_factory_that_returns_no_sources_refuses_sources_invalid(tmp_path, capsys, passed_guard, factory):
    factory["make"] = lambda args: None
    code = RUN_MODULE.main(_argv(tmp_path, _expected_file(tmp_path)))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["reason"] == "sources_invalid"


def test_the_full_prepare_through_main_prints_one_json_document(tmp_path, monkeypatch, capsys, passed_guard, factory):
    _set_table(monkeypatch, _table())
    code = RUN_MODULE.main(_argv(tmp_path, _expected_file(tmp_path)))
    captured = capsys.readouterr()
    assert code == 0
    summary = json.loads(captured.out)  # raises unless stdout is exactly one JSON document
    assert summary["stage"] == "prepare" and summary["events"] == 4
    assert (tmp_path / "out" / "receipts" / "population.json").exists()
    assert "[size_mw] stage=prepare start" in captured.err


def test_the_no_ledger_flag_is_required(tmp_path):
    with pytest.raises(SystemExit):
        RUN_MODULE.main(_argv(tmp_path, _expected_file(tmp_path), no_ledger=False))


def test_an_unshipped_stage_is_refused_by_the_parser(tmp_path):
    argv = _argv(tmp_path, _expected_file(tmp_path))
    argv[1] = "tune"  # prepare, inner, outer and report are shipped; tune is not a stage of run.py
    with pytest.raises(SystemExit) as caught:
        RUN_MODULE.main(argv)
    assert caught.value.code == 2
