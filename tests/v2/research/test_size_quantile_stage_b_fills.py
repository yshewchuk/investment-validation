"""EXP-190 Stage B slice K3a (experiments.size_quantile_stage_b_fills): the model A fill binding through the real
driver and the real open_run, the committed fill spec, and the load_sources wiring, on synthetic tables under tmp_path
(never data/). Expected values are literals or formulas written here, never from the code under test. Only
load_sources is stubbed in the driver tests; its collaborators are stubbed in the wiring test. Pricing is not built
(K3b)."""
import hashlib
import json
import os
import sqlite3
import types

import pandas as pd
import pytest

from engine import paths
from engine.v2.data.errors import DataError
from engine.v2.data.errors import fail as data_fail
from engine.v2.data.repository import Repository
from engine.v2.foundation import DocumentError, content_hash
from engine.v2.ops.errors import OpsError
from experiments import fair_value_inputs as fvi
from experiments import fair_value_legs as fvl
from experiments import fair_value_run as fvr
from experiments import (
    size_pnl_ladder,
    size_pnl_readers,
    size_pnl_sources,
    size_pnl_tables,
    size_width_a_fills,
    size_width_f_chains,
    size_width_f_select,
)
from experiments import size_quantile_prereg as prereg
from experiments import size_quantile_stage_b_fills as fills
from experiments import size_quantile_stage_b_quantiles as quantiles_module
from experiments import size_quantile_stage_b_run as run_module
from experiments.size_quantile_stage_b_quantiles import sealed_session
from tests.v2.research import test_size_quantile_stage_b_run as k1
from tests.v2.research import test_size_width_a_run as aa
from tests.v2.research import test_size_width_f_chains as fch
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as tfr
from tests.v2.research.test_size_quantile_stage_b_run import _reason, _refusal

CFG = k1.CFG
NAME = fills.NAME
BINDINGS = ["fill_model_id", "fvf_id", "reingest_manifest_sha256", "every_table_file_sha256", "quote_snapshot_id",
            "units", "rate_out_of_range", "rate_empty_row", "carry_dividend_mode"]
RECEIPT_KEYS = {*BINDINGS, "constants_id", "variant", "model_a_source_sha256"}
PLAN_ROWS = [["E1", "AAA", "2024-02-05", "2024-02-08"], ["E2", "BBB", "2024-02-05", "2024-02-08"],
             ["E3", "AAA", "2025-02-05", "2025-02-08"], ["E4", "BBB", "2025-02-05", "2025-02-08"]]
# The four PLAN_ROWS plus E5 (entered 2023-12-31, dated 2024-01-01: kept) and X2023 (dated 2023-12-31: excluded).
# X2010, X2019, X2022 and X2026 are dated outside the years.
WINDOW_PLAN = qt._plan(
    ("E1", "AAA", "2024-02-05", "2024-02-08"), ("E2", "BBB", "2024-02-05", "2024-02-08"),
    ("E3", "AAA", "2025-02-05", "2025-02-08"), ("E4", "BBB", "2025-02-05", "2025-02-08"),
    ("X2010", "AAA", "2010-02-05", "2010-02-08"), ("X2019", "BBB", "2019-02-05", "2019-02-08"),
    ("X2022", "AAA", "2022-02-05", "2022-02-08"), ("E5", "CCC", "2023-12-31", "2024-01-03"),
    ("X2023", "BBB", "2023-12-30", "2023-12-31"), ("X2026", "CCC", "2026-02-05", "2026-02-08"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spec_edit(pins, *, constants_id=aa.DOC["constants_id"], variant="primary", model_id="A", manifest=None,
               amend_fill=True, reingest=True, a1c=False):
    def edit(spec):
        spec["stage_b"]["fill_model"] = {
            "carry_dividend_mode": "f7_orats_borrow_discrete_dividend", "vol_scale": 0.01, "rate_scale": 0.01,
            "rate_rules": {"rate_out_of_range": "missing", "rate_empty_row": "rate_unknown"},
            "reingest": {"path": "root", "tool_version": "4", "manifest_sha256": manifest or pins["manifest_sha256"],
                         "manifest_units": qt.UNITS},
            "receipt_bindings": BINDINGS}
        if not reingest:
            del spec["stage_b"]["fill_model"]["reingest"]
        if amend_fill:
            spec["amendments"][0]["f6_fill"] = {"model": {"id": model_id, "constants_id": constants_id,
                                                          "fvf_id": fvr.fvf_id(), "variant": variant},
                                                "fit_disclosure": {"causality_limit": "limit (test)"}}
        if a1c:
            assert amend_fill, "an A1c answer seals the A1b model A fill pin, so it needs one"
            spec["amendments"].append(k1._a1c(constants_id))
    return edit


def _world(tmp_path, monkeypatch, frames=None, *, expected="snap-1", real_gate=False, **spec_kw):
    """Pinned tables under tmp_path/root, the constants file, a synthetic A1b f6_fill spec, load_sources stubbed.
    w.plan is what the stubbed load_sources returns, so a test can change it between driver runs. real_gate adds a
    sealed A1c entry and leaves require_f6_complete unstubbed; otherwise the gate is stubbed open."""
    frames = tfr._frames() if frames is None else frames
    root = tfr._tables(tmp_path, frames)
    pins = qt._pins(root)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    constants = aa._constants(tmp_path, monkeypatch)
    fx = k1._build(tmp_path, spec_edit=_spec_edit(pins, a1c=real_gate, **spec_kw))
    f_pins = tmp_path / "f_pins.json"
    f_pins.write_text(json.dumps(pins), encoding="utf-8")
    calls = []
    reader = qt._reader(qt._base(frames), calls)
    w = types.SimpleNamespace(fx=fx, root=root, pins=pins, f_pins=f_pins, constants=constants, calls=calls, closed=[],
                              opened=[], plan=tfr.PLAN, reader=reader, sealed="sealed-1", order=[], entered=[],
                              years={"2023": "a" * 64, "2024": "b" * 64, "2025": "c" * 64}, loads=[])

    def load_sources(config):
        w.opened.append(config)
        return types.SimpleNamespace(plan=w.plan, read_quotes=w.reader, snapshot_id="snap-1",
                                     expected_snapshot_id=expected, sealed_binding=w.sealed,
                                     close=lambda: w.closed.append(True))

    monkeypatch.setattr(fills, "load_sources", load_sources)
    if not real_gate:
        monkeypatch.setattr(run_module, "require_f6_complete", lambda spec: None)
    def rebuild(*a, **k):
        w.loads.append(a[0])
        w.order.append("rebuild_quantiles")
        return {"document": {"inputs": {"fit_receipt_hashes": w.years}}}

    monkeypatch.setattr(run_module, "rebuild_quantiles", rebuild)
    monkeypatch.setattr(run_module, "enter_twin_p", lambda fill: w.entered.append(fill))  # K3b has its own tests
    monkeypatch.setattr(run_module, "decide_twin_p", lambda *a, **k: {"decisions": None})  # K4 has its own tests
    monkeypatch.setattr(run_module, "exit_twin_p", lambda fill, ids: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "exit_scope", lambda *a: {"taken": []})  # K5 has its own tests
    monkeypatch.setattr(run_module, "score_and_report", lambda *a: {"content_hash": "fake"})  # K5 has its own tests
    return w


def _drive(w, out, pins):
    return run_module.run(CFG, w.fx["stage"], out, 50, f_pins=pins, **w.fx["paths"])


def test_the_driver_fill_stage_publishes_the_model_a_receipt_and_reads_no_quote(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    real_open_fill_stage = run_module.open_fill_stage

    def recording_open_fill_stage(*args, **kwargs):
        w.order.append("open_fill_stage")
        return real_open_fill_stage(*args, **kwargs)

    monkeypatch.setattr(run_module, "open_fill_stage", recording_open_fill_stage)
    out = tmp_path / "out"
    _drive(w, out, w.f_pins)
    assert w.order == ["rebuild_quantiles", "open_fill_stage"]
    assert len(w.loads) == 1 and w.opened == w.loads and w.opened[0] is w.loads[0] and callable(w.loads[0])
    assert sorted(p.name for p in out.iterdir()) == [NAME, "stage_b_run_inputs.json"]
    run_doc = json.loads((out / "stage_b_run_inputs.json").read_text(encoding="utf-8"))
    doc = json.loads((out / NAME).read_text(encoding="utf-8"))
    body = {k: v for k, v in doc.items() if k != "content_hash"}
    assert doc["content_hash"] == content_hash(body)
    assert body["schema_version"] == "stage_b_fill_inputs.v2" and body["spec_hash"] == w.fx["digest"]
    assert body["run_inputs_hash"] == run_doc["content_hash"]
    assert body["plan_hash"] == content_hash(PLAN_ROWS) and body["plan_events"] == 4
    assert body["plan_window"] == {"first_year": 2023, "last_year": 2025, "excluded_reason": "outside_walk_forward_years",
                                   "excluded_events": 0, "excluded_by_year": {}}
    assert body["sealed_binding"] == "sealed-1"
    assert set(body) == {"schema_version", "spec_hash", "run_inputs_hash", "plan_hash", "plan_events", "plan_window",
                         "sealed_binding", "fill_model", "constants_file_sha256"}
    assert body["constants_file_sha256"] == _sha(w.constants)
    fill = body["fill_model"]
    assert set(fill) == RECEIPT_KEYS
    assert fill["fill_model_id"] == "A" and fill["constants_id"] == aa.DOC["constants_id"]
    assert fill["variant"] == "primary"
    assert fill["fvf_id"] == fvr.fvf_id() and fill["quote_snapshot_id"] == "snap-1"
    assert fill["reingest_manifest_sha256"] == _sha(w.root / "manifest.json")
    assert fill["every_table_file_sha256"] == {rel: _sha(w.root / rel) for rel in w.pins["files"]}
    assert fill["model_a_source_sha256"] == {n: _sha(aa.EXPERIMENTS / n) for n in aa.A_SOURCES}
    assert w.calls == [] and w.closed == [True]


def test_the_plan_is_kept_to_the_walk_forward_years_by_event_date_before_any_quote_read(tmp_path, monkeypatch, capsys):
    w = _world(tmp_path, monkeypatch)
    w.plan, w.years = WINDOW_PLAN, {"2024": "a" * 64, "2025": "b" * 64}
    out = tmp_path / "out"
    _drive(w, out, w.f_pins)
    body = json.loads((out / NAME).read_text(encoding="utf-8"))
    assert body["plan_events"] == 5
    assert body["plan_hash"] == content_hash(PLAN_ROWS + [["E5", "CCC", "2023-12-31", "2024-01-03"]])
    assert body["plan_window"] == {"first_year": 2024, "last_year": 2025,
                                   "excluded_reason": "outside_walk_forward_years", "excluded_events": 5,
                                   "excluded_by_year": {"2010": 1, "2019": 1, "2022": 1, "2023": 1, "2026": 1}}
    lines = [line for line in capsys.readouterr().err.splitlines() if "stage B window" in line]
    assert lines == ["  [stage B window] years=2024..2025 kept=5 excluded=5 reason=outside_walk_forward_years "
                     "by_year={'2010': 1, '2019': 1, '2022': 1, '2023': 1, '2026': 1}"]
    assert [list(fill.sources.plan["event_id"]) for fill in w.entered] == [["E1", "E2", "E3", "E4", "E5"]]
    assert w.calls == []


def test_no_plan_event_dated_in_the_years_refuses_empty_population_and_reads_nothing(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    w.plan = qt._plan(("X2010", "AAA", "2010-02-05", "2010-02-08"), ("X2019", "BBB", "2019-02-05", "2019-02-08"))
    w.years = {"2024": "a" * 64, "2025": "b" * 64}
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(w, out, w.f_pins))
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT" and _reason(err) == "empty_population"
    assert (out / "stage_b_run_inputs.json").is_file() and not (out / NAME).exists()
    assert w.calls == [] and w.entered == [] and w.closed == [True]


def test_the_first_year_follows_the_years_given(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    w.plan, w.years = WINDOW_PLAN, {"2025": "c" * 64}
    out = tmp_path / "out"
    _drive(w, out, w.f_pins)
    body = json.loads((out / NAME).read_text(encoding="utf-8"))
    assert body["plan_events"] == 2
    assert body["plan_hash"] == content_hash([["E3", "AAA", "2025-02-05", "2025-02-08"],
                                              ["E4", "BBB", "2025-02-05", "2025-02-08"]])
    assert body["plan_window"] == {"first_year": 2025, "last_year": 2025,
                                   "excluded_reason": "outside_walk_forward_years", "excluded_events": 8,
                                   "excluded_by_year": {"2010": 1, "2019": 1, "2022": 1, "2023": 1, "2024": 3,
                                                        "2026": 1}}
    assert [list(fill.sources.plan["event_id"]) for fill in w.entered] == [["E3", "E4"]]


def test_a_replay_keeps_the_bytes_and_a_changed_plan_or_pinned_table_refuses(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    _drive(w, out, w.f_pins)
    first = (out / NAME).read_bytes()
    _drive(w, out, w.f_pins)
    assert (out / NAME).read_bytes() == first
    w.sealed = "sealed-2"
    assert _reason(_refusal(lambda: _drive(w, out, w.f_pins))) == "fill_inputs_changed"
    assert (out / NAME).read_bytes() == first and w.calls == []
    w.sealed = "sealed-1"
    moved = tfr.PLAN.copy()  # the same ids, one exit date moved by a day
    moved.loc[moved.index[0], "exit_date"] = pd.Timestamp(moved.iloc[0]["exit_date"]) + pd.Timedelta(days=1)
    w.plan = moved
    assert _reason(_refusal(lambda: _drive(w, out, w.f_pins))) == "fill_inputs_changed"
    assert (out / NAME).read_bytes() == first and w.calls == []
    w.plan = tfr.PLAN
    tfr._add_rate_file(w.root)  # one more pinned table that no event needs
    w.f_pins.write_text(json.dumps(qt._pins(w.root)), encoding="utf-8")
    assert _reason(_refusal(lambda: _drive(w, out, w.f_pins))) == "fill_inputs_changed"
    assert (out / NAME).read_bytes() == first and w.calls == []


CASES = [
    ("f_inputs_missing", "f_inputs_missing", "EXPERIMENT_IDENTITY_CONFLICT", False),
    ("pins_absent", "f_pins_unreadable", "EXPERIMENT_IDENTITY_CONFLICT", False),
    ("pins_not_json", "f_pins_unreadable", "EXPERIMENT_IDENTITY_CONFLICT", False),
    ("pins_too_large", "input_too_large", "RESOURCE_LIMIT_EXCEEDED", False),
    ("no_a1b_f6_fill", "fill_model_invalid", "EXPERIMENT_IDENTITY_CONFLICT", False),
    ("model_id_f", "fill_model_id", "EXPERIMENT_IDENTITY_CONFLICT", False),
    ("no_reingest", "fill_model_invalid", "EXPERIMENT_IDENTITY_CONFLICT", True),
    ("pins_list", "pins_invalid", "EXPERIMENT_IDENTITY_CONFLICT", True),
    ("constants_id", "constants_id_mismatch", "EXPERIMENT_IDENTITY_CONFLICT", True),
    ("variant", "variant_unknown", "EXPERIMENT_IDENTITY_CONFLICT", True),
    ("manifest", "manifest_binding", "EXPERIMENT_IDENTITY_CONFLICT", True),
    ("snapshot", "snapshot_binding", "EXPERIMENT_IDENTITY_CONFLICT", True),
]


@pytest.mark.parametrize("case, reason, code, opens", CASES, ids=[c[0] for c in CASES])
def test_each_fill_refusal_publishes_nothing_reads_no_quote_and_closes_what_it_opened(
        tmp_path, monkeypatch, case, reason, code, opens):
    kw = {"no_a1b_f6_fill": {"amend_fill": False}, "model_id_f": {"model_id": "F"}, "no_reingest": {"reingest": False},
          "constants_id": {"constants_id": "0" * 64}, "variant": {"variant": "x"},
          "manifest": {"manifest": "0" * 64}}.get(case, {})
    w = _world(tmp_path, monkeypatch, expected="snap-2" if case == "snapshot" else "snap-1", **kw)
    pins = {"f_inputs_missing": None, "pins_absent": tmp_path / "absent.json"}.get(case, w.f_pins)
    if case == "pins_not_json":
        w.f_pins.write_text("not json", encoding="utf-8")
    if case == "pins_list":
        w.f_pins.write_text("[]", encoding="utf-8")
    if case == "pins_too_large":
        monkeypatch.setattr(fills, "MAX_PINS_BYTES", 10)
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(w, out, pins))
    assert err.code == code and err.problem.details["reason"] == reason
    assert (out / "stage_b_run_inputs.json").is_file() and not (out / NAME).exists()
    assert w.calls == [] and len(w.opened) == (1 if opens else 0) and w.closed == ([True] if opens else [])


def test_a_bad_pins_file_is_refused_before_load_sources_runs(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    w.f_pins.write_text("not json", encoding="utf-8")

    def must_not_run(config):
        raise AssertionError("load_sources must not run after a bad pins file")

    monkeypatch.setattr(fills, "load_sources", must_not_run)
    assert _reason(_refusal(lambda: _drive(w, tmp_path / "out", w.f_pins))) == "f_pins_unreadable"


def test_a_bad_constants_id_outranks_a_bad_manifest(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, constants_id="0" * 64, manifest="0" * 64)
    assert _reason(_refusal(lambda: _drive(w, tmp_path / "out", w.f_pins))) == "constants_id_mismatch"


def test_the_real_f6_gate_opens_the_model_a_fill_stage(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, real_gate=True)
    out = tmp_path / "out"
    _drive(w, out, w.f_pins)
    assert (out / NAME).is_file()
    body = json.loads((out / NAME).read_text(encoding="utf-8"))
    fill = body["fill_model"]
    assert fill["fill_model_id"] == "A" and fill["constants_id"] == aa.DOC["constants_id"]
    assert body["constants_file_sha256"] == _sha(w.constants)
    assert w.calls == []


def _constants_absent(w):
    w.constants.unlink()


def _constants_content_changed(w):
    doc = json.loads(w.constants.read_text(encoding="utf-8"))
    doc["constants"]["SPREAD_SCALE"] = doc["constants"]["SPREAD_SCALE"] + 1.0  # unfitted: the rebuilt doc differs
    w.constants.write_text(json.dumps(doc), encoding="utf-8")


def _manifest_absent(w):
    (w.root / "manifest.json").unlink()


def _manifest_unsealed(w):
    path = w.root / "manifest.json"
    path.write_bytes(path.read_bytes() + b" ")


@pytest.mark.parametrize("damage, spec_kw, no_pins, reason, opened", [
    pytest.param(_constants_absent, {}, False, "constants_unreadable", 1, id="constants_file_absent"),
    pytest.param(_constants_content_changed, {}, False, "constants_invalid", 1, id="constants_content_changed"),
    pytest.param(None, {"constants_id": "0" * 64}, False, "constants_id_mismatch", 1,
                 id="sealed_constants_id_differs_from_the_file"),
    pytest.param(None, {}, True, "f_inputs_missing", 0, id="f_pins_not_passed"),
    pytest.param(_manifest_absent, {}, False, "manifest_binding", 1, id="manifest_absent"),
    pytest.param(_manifest_unsealed, {}, False, "manifest_binding", 1, id="manifest_unsealed"),
])
def test_the_real_gate_open_refuses_unsealed_model_a_inputs_and_publishes_nothing(
        tmp_path, monkeypatch, damage, spec_kw, no_pins, reason, opened):
    w = _world(tmp_path, monkeypatch, real_gate=True, **spec_kw)
    if damage is not None:
        damage(w)
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(w, out, None if no_pins else w.f_pins))
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT" and err.problem.details["reason"] == reason
    assert (out / "stage_b_run_inputs.json").is_file() and not (out / NAME).exists()
    assert w.calls == [] and len(w.opened) == opened and w.closed == ([True] if opened else [])


@pytest.mark.parametrize("error, code, reason", [
    (fvi.FairValueRefusal("input_too_large", "over the cap", code="RESOURCE_LIMIT_EXCEEDED"),
     "RESOURCE_LIMIT_EXCEEDED", "input_too_large"),
    (fvl.FairValueRefusal("f_quote_mismatch"), "EXPERIMENT_IDENTITY_CONFLICT", "f_quote_mismatch"),
    (sqlite3.OperationalError("database is locked"), "RESOURCE_UNAVAILABLE", "catalog_unavailable"),
], ids=["fair_value_inputs", "fair_value_legs", "sqlite"])
def test_a_load_sources_failure_surfaces_as_an_ops_error_with_its_code(tmp_path, monkeypatch, error, code, reason):
    w = _world(tmp_path, monkeypatch)

    def raise_it(config):
        w.opened.append(config)
        raise error

    monkeypatch.setattr(fills, "load_sources", raise_it)
    err = _refusal(lambda: _drive(w, tmp_path / "out", w.f_pins))
    assert err.code == code and (reason is None or err.problem.details["reason"] == reason)


def test_main_passes_f_pins_through_and_returns_1_for_a_load_sources_refusal(tmp_path, monkeypatch, capsys):
    w = _world(tmp_path, monkeypatch)
    monkeypatch.setattr(run_module, "require_preregistration", lambda **kw: {"spec_hash": w.fx["digest"]})
    monkeypatch.setattr(run_module, "load_spec", lambda *a, **k: prereg.load_spec(w.fx["paths"]["spec_path"]))

    def refuse(config):
        raise fvi.FairValueRefusal("input_too_large", "over the cap", code="RESOURCE_LIMIT_EXCEEDED")

    monkeypatch.setattr(fills, "load_sources", refuse)
    out = tmp_path / "out"
    argv = ["--sources-config", CFG, "--stage-a-dir", str(w.fx["stage"]), "--out-dir", str(out), "--tickers", "50",
            "--f-pins", str(w.f_pins), "--no-ledger"]
    assert run_module.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "RESOURCE_LIMIT_EXCEEDED" in captured.err
    assert (out / "stage_b_run_inputs.json").is_file() and not (out / NAME).exists()


@pytest.mark.parametrize("code", ["CONTRACT_MISMATCH", "RESULT_LIMIT_EXCEEDED", "OBJECT_CORRUPT", "INPUT_CHANGED"])
def test_a_data_error_from_load_sources_propagates_as_the_same_object(tmp_path, monkeypatch, code):
    w = _world(tmp_path, monkeypatch)
    error = data_fail(code, f"{code} from the data layer")

    def raise_it(config):
        w.opened.append(config)
        raise error

    monkeypatch.setattr(fills, "load_sources", raise_it)
    out = tmp_path / "out"
    with pytest.raises(DataError) as caught:
        _drive(w, out, w.f_pins)
    assert caught.value is error
    assert (out / "stage_b_run_inputs.json").is_file() and not (out / NAME).exists()
    assert len(w.opened) == 1 and w.calls == []


@pytest.mark.parametrize("code", ["CONTRACT_MISMATCH", "RESULT_LIMIT_EXCEEDED", "OBJECT_CORRUPT", "INPUT_CHANGED"])
def test_main_returns_1_and_names_a_data_error_code_on_stderr_with_empty_stdout(tmp_path, monkeypatch, capsys, code):
    w = _world(tmp_path, monkeypatch)
    monkeypatch.setattr(run_module, "require_preregistration", lambda **kw: {"spec_hash": w.fx["digest"]})
    monkeypatch.setattr(run_module, "load_spec", lambda *a, **k: prereg.load_spec(w.fx["paths"]["spec_path"]))

    def raise_it(config):
        raise data_fail(code, f"{code} from the data layer")

    monkeypatch.setattr(fills, "load_sources", raise_it)
    out = tmp_path / "out"
    argv = ["--sources-config", CFG, "--stage-a-dir", str(w.fx["stage"]), "--out-dir", str(out), "--tickers", "50",
            "--f-pins", str(w.f_pins), "--no-ledger"]
    assert run_module.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and code in captured.err
    assert not (out / NAME).exists()


def test_a_refused_source_document_is_an_invalid_spec_and_opens_no_catalog(monkeypatch):
    monkeypatch.setattr(size_pnl_sources, "_config", lambda path: {"spec": "s", "plan_ref": "r"})
    monkeypatch.setattr(size_pnl_sources, "_read_json", lambda path, reason: {})
    monkeypatch.setattr(quantiles_module, "experiment_spec_from_document", lambda doc: "SPEC")

    def refuse_document(cls, doc):
        raise DocumentError("BAD_TYPE", "$", "not a plan reference")

    def must_not_open(cfg):
        raise AssertionError("sources._open must not run after a refused source document")

    monkeypatch.setattr(quantiles_module, "from_document", refuse_document)
    monkeypatch.setattr(size_pnl_sources, "_open", must_not_open)

    def load_it():
        with sealed_session("cfg") as load:
            fills.load_sources(load)

    err = _refusal(load_it)
    assert err.code == "INVALID_EXPERIMENT_SPEC" and err.problem.details["reason"] == "input_unreadable"


@pytest.mark.parametrize("kind", ["symlink", "directory", "fifo", "nul_byte", "invalid_utf8"])
def test_an_unreadable_f_pins_path_is_refused_before_any_fill_input_is_read(tmp_path, monkeypatch, kind):
    w = _world(tmp_path, monkeypatch)
    if kind == "symlink":
        pins = tmp_path / "link.json"
        pins.symlink_to(w.f_pins)
    elif kind == "directory":
        pins = tmp_path / "pins_dir"
        pins.mkdir()
    elif kind == "fifo":
        pins = tmp_path / "pins.fifo"
        os.mkfifo(pins)
    elif kind == "nul_byte":
        pins = str(w.f_pins) + "\x00"
    else:
        pins = tmp_path / "bad_utf8.json"
        pins.write_bytes(b'{"manifest_sha256": "\xff"}')
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(w, out, pins))
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT" and err.problem.details["reason"] == "f_pins_unreadable"
    assert (out / "stage_b_run_inputs.json").is_file() and not (out / NAME).exists()
    assert w.opened == [] and w.calls == [] and w.closed == []


def test_the_committed_fill_spec_binds_model_a_and_passes_the_merged_seam():
    spec, _ = prereg.load_spec()
    fill, variant = fills.fill_spec(spec)
    assert variant == "primary"
    assert fill["id"] == "A"
    assert fill["constants_id"] == "22e1bc6823ee05ffd3b08130c39f9b48a9c22364e0e256d7482bb4ecb19d67fb"
    assert fill["fvf_id"] == "735f3e6cb2fa65c303599152cfa6fead2d7950e9bcb367117d50ed25faffc0b7"
    assert fill["carry_dividend_mode"] == "f7_orats_borrow_discrete_dividend"
    assert fill["rate_rules"] == {"rate_out_of_range": "missing", "rate_empty_row": "rate_unknown"}
    assert (fill["vol_scale"], fill["rate_scale"]) == (1.0, 0.01)
    assert fill["reingest"]["path"] == "data/experiment/orats_smoothed_vol_v4"
    assert fill["reingest"]["manifest_sha256"] == "17ecc75e84d2e261900eccc3ad79a1cbd065af2d58eabdfebfd49dd75001f75d"
    assert set(spec["stage_b"]["fill_model"]["receipt_bindings"]) == set(BINDINGS)
    size_width_f_select._validate(fill)
    size_width_a_fills.load(fill["constants_id"], "primary")


def test_load_sources_wires_the_sealed_snapshot_and_closes_the_catalog_on_a_failure(monkeypatch):
    closed = []
    conn = types.SimpleNamespace(close=lambda: closed.append("conn"))
    cfg = {"spec": "s", "plan_ref": "r", "snapshot_id": "snap-cfg", "crush_snapshot_id": "crush",
           "production_hash": "h"}
    # The session checks the panel's snapshot against cfg["snapshot_id"], so the sealed snapshot is the same id here.
    sealed_snap = types.SimpleNamespace(snapshot_id="snap-cfg")
    monkeypatch.setattr(size_pnl_sources, "_config", lambda path: cfg)
    monkeypatch.setattr(size_pnl_sources, "_read_json", lambda path, reason: {})
    monkeypatch.setattr(quantiles_module, "experiment_spec_from_document", lambda doc: "SPEC")
    monkeypatch.setattr(quantiles_module, "from_document", lambda cls, doc: "REF")
    monkeypatch.setattr(size_pnl_sources, "_open", lambda c: (conn, "STORE"))
    monkeypatch.setattr(size_pnl_sources, "_bound_snapshot", lambda c, sid: None)
    monkeypatch.setattr(size_pnl_sources, "_snapshot", lambda repo, sid: "CRUSH")
    targets = [{"event_id": "E1", "event_date": "2024-02-06", "forecasts": []}]
    monkeypatch.setattr(quantiles_module, "load_sealed_panel",
                        lambda c, store, spec, ref: {"repository": "REPO", "snapshot": sealed_snap, "rows": ["R"],
                                                     "as_of_month": "2025-01", "binding": "sealed-hash",
                                                     "context": {"target_events": targets}})
    monkeypatch.setattr(size_pnl_readers, "admit_events", lambda repo, snap, month, **kw: "ADMITTED")
    fetch, facts = object(), object()
    monkeypatch.setattr(size_pnl_tables, "tables",
                        lambda repo, snap, admitted, **kw: types.SimpleNamespace(plan_frame=tfr.PLAN, fetch=fetch,
                                                                                 facts=facts, table_hash="m0-table"))
    index_calls = []

    def index_for(repo, snap):
        index_calls.append((repo, snap))
        return lambda keys: ("INDEX", keys)

    monkeypatch.setattr(size_pnl_ladder, "default_load_index", index_for)
    chain_reads = {}

    def chain_reader(repo, snap, **kw):
        chain_reads["max_object_bytes"] = kw["max_object_bytes"]
        return "READ"

    monkeypatch.setattr(size_width_f_chains, "option_chain_reader", chain_reader)
    with sealed_session("cfg") as load:
        out = fills.load_sources(load)
        assert chain_reads["max_object_bytes"] == 805306368
        assert list(out.plan["event_id"]) == ["E1"] and out.read_quotes == "READ"
        assert out.snapshot_id == "snap-cfg" and out.expected_snapshot_id == "snap-cfg"
        assert out.crush_snapshot_id == "crush"
        assert out.sealed_binding == "sealed-hash"
        assert out.admitted == "ADMITTED" and out.fetch is fetch
        assert out.facts is facts and out.target_events is targets
        assert out.production_hash == "h" and out.production_table_hash == "m0-table"
        assert out.load_index(set()) == ("INDEX", set())
        assert len(index_calls) == 1 and index_calls[0][1] is sealed_snap
        assert isinstance(index_calls[0][0], fills._CappedScans) and index_calls[0][0]._repository == "REPO"
        assert "rows" not in load().sealed
        out.close()
        assert closed == ["conn"]

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(size_pnl_tables, "tables", boom)
    closed.clear()
    with pytest.raises(RuntimeError):
        with sealed_session("cfg") as load:
            fills.load_sources(load)
    assert set(closed) == {"conn"}  # the failure closes it, and the session closes it again: harmless


def _wire_plan(monkeypatch, plan, targets):
    """load_sources with the admitted plan frame ``plan`` and the sealed panel ``targets``, every collaborator faked.
    Returns the list that records the catalog close."""
    closed = []
    conn = types.SimpleNamespace(close=lambda: closed.append("conn"))
    cfg = {"spec": "s", "plan_ref": "r", "snapshot_id": "snap-cfg", "crush_snapshot_id": "crush",
           "production_hash": "h"}
    monkeypatch.setattr(size_pnl_sources, "_config", lambda path: cfg)
    monkeypatch.setattr(size_pnl_sources, "_read_json", lambda path, reason: {})
    monkeypatch.setattr(quantiles_module, "experiment_spec_from_document", lambda doc: "SPEC")
    monkeypatch.setattr(quantiles_module, "from_document", lambda cls, doc: "REF")
    monkeypatch.setattr(size_pnl_sources, "_open", lambda c: (conn, "STORE"))
    monkeypatch.setattr(size_pnl_sources, "_bound_snapshot", lambda c, sid: None)
    monkeypatch.setattr(size_pnl_sources, "_snapshot", lambda repo, sid: "CRUSH")
    snap = types.SimpleNamespace(snapshot_id="snap-cfg")
    monkeypatch.setattr(quantiles_module, "load_sealed_panel",
                        lambda c, store, spec, ref: {"repository": "REPO", "snapshot": snap, "as_of_month": "2025-01",
                                                     "binding": "sealed-hash", "context": {"target_events": targets}})
    monkeypatch.setattr(size_pnl_readers, "admit_events", lambda repo, snap, month, **kw: "ADMITTED")
    monkeypatch.setattr(size_pnl_tables, "tables", lambda repo, snap, admitted, **kw: types.SimpleNamespace(
        plan_frame=plan, fetch=None, facts=None, table_hash="m0-table"))
    monkeypatch.setattr(size_pnl_ladder, "default_load_index", lambda repo, snap: (lambda keys: None))
    monkeypatch.setattr(size_width_f_chains, "option_chain_reader", lambda repo, snap, **kw: "READ")
    return closed


# Plan: P2 and P4 are sealed-panel targets; P1, P3 and P5 are not (2023 once, 2024 twice). The panel also holds ZZ,
# which is not in the plan and adds nothing. Plan event dates are the entry day plus one (qt._plan).
PANEL_PLAN = qt._plan(("P1", "AAA", "2023-06-01", "2023-06-04"), ("P2", "BBB", "2024-02-05", "2024-02-08"),
                      ("P3", "CCC", "2024-03-05", "2024-03-08"), ("P4", "DDD", "2025-02-05", "2025-02-08"),
                      ("P5", "EEE", "2024-04-05", "2024-04-08"))
PANEL_TARGETS = [{"event_id": e, "event_date": "2000-01-01", "forecasts": []} for e in ("P2", "P4", "ZZ")]


def test_load_sources_keeps_only_the_plan_rows_that_are_sealed_panel_targets_and_logs_the_counts(monkeypatch, capsys):
    _wire_plan(monkeypatch, PANEL_PLAN, PANEL_TARGETS)
    with sealed_session("cfg") as load:
        out = fills.load_sources(load)
        assert list(out.plan.columns) == ["event_id", "ticker", "event_date", "session", "entry_date", "exit_date"]
        assert list(out.plan.index) == [0, 1]
        assert list(out.plan["event_id"]) == ["P2", "P4"] and list(out.plan["ticker"]) == ["BBB", "DDD"]
        assert list(out.plan["event_date"]) == [pd.Timestamp("2024-02-06"), pd.Timestamp("2025-02-06")]
        assert list(out.plan["entry_date"]) == [pd.Timestamp("2024-02-05"), pd.Timestamp("2025-02-05")]
        assert list(out.plan["exit_date"]) == [pd.Timestamp("2024-02-08"), pd.Timestamp("2025-02-08")]
        assert out.target_events is PANEL_TARGETS
        out.close()
    err = capsys.readouterr().err.splitlines()
    assert "  [stage B plan] plan=5 kept=2 excluded=3 by_year={2023: 1, 2024: 2}" in err


def test_load_sources_refuses_an_empty_panel_intersection_and_closes_the_catalog(monkeypatch):
    closed = _wire_plan(monkeypatch, PANEL_PLAN, [{"event_id": "ZZ", "event_date": "2000-01-01", "forecasts": []}])

    def load_it():
        with sealed_session("cfg") as load:
            fills.load_sources(load)

    err = _refusal(load_it)
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT" and err.problem.details["reason"] == "empty_population"
    assert set(closed) == {"conn"}  # the refusal and the session's close both name the one connection


def test_the_ladder_chain_loader_bounds_every_option_chains_scan_on_a_real_repository(tmp_path, monkeypatch):
    """The F fixture's committed option_chains partitions, read through a real Repository (no scan is stubbed)."""
    sid = fch._commit(tmp_path, {y: [fch._quoted_row(r) for r in rows] for y, rows in fch.PARTITIONS.items()})
    conn, store = size_pnl_sources._open(size_pnl_sources._config(fch._config(tmp_path, sid)))
    try:
        size_pnl_sources._bound_snapshot(conn, sid)
        repo = Repository(conn, store, pin_snapshots=True)
        snap = size_pnl_sources._snapshot(repo, sid)
        keys = {("BBB", pd.Timestamp("2023-03-01")), ("AAA", pd.Timestamp("2024-01-05"))}
        index = fills._chain_loader(repo, snap)(keys)
        assert len(index) == 2
        literal = {
            ("BBB", "2023-03-01"): [("2023-03-17", "C", 100.0), ("2023-03-17", "P", 105.0),
                                    ("2023-04-21", "C", 100.0)],
            ("AAA", "2024-01-05"): [("2024-01-19", "C", 100.0), ("2024-01-19", "P", 105.0),
                                    ("2024-02-16", "C", 100.0)],
        }
        for (ticker, obs), want in literal.items():
            frame = index.get(ticker, pd.Timestamp(obs))
            got = list(zip(pd.to_datetime(frame["expiry"]).dt.strftime("%Y-%m-%d"), frame["right"], frame["strike"]))
            assert sorted(got) == sorted(want)
        monkeypatch.setattr(size_width_f_chains, "MAX_OBJECT_BYTES", 1)
        with pytest.raises(OpsError) as exc:
            fills._chain_loader(repo, snap)(keys)
        assert exc.value.problem.code == "RESOURCE_LIMIT_EXCEEDED"
        assert exc.value.problem.details["reason"] == "decode_cap_exceeded"
    finally:
        conn.close()
