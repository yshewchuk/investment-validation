"""EXP-190 Stage B driver (experiments.size_quantile_stage_b_run) and pass receipt, driven through run() and main() on
synthetic stage-a dirs, specs and ledgers written here. Expected values are literals or hashes computed in this file
from its own bodies with foundation.content_hash. The synthetic spec digest comes from prereg.load_spec (an input,
not an expectation); no other expectation comes from the code under test."""
import copy
import errno
import json
import os
import shutil
from types import SimpleNamespace

import pytest
import yaml

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from experiments import lib
from experiments import size_quantile_prereg as prereg
from experiments import size_quantile_stage_a as stage_a_module
from experiments import size_quantile_stage_b_receipt as receipt_module
from experiments import size_quantile_stage_b_run as run_module

CFG = "unused-sources-config"
LABEL = "POST-HOC (test)"
STAMP = "2026-11-25T12:00:00+00:00"
ORIG = "a" * 64
AMEND = "cafe" * 16
AMENDED = "stage_a_report_amendment1_cafecafecafe.json"
RUN, REPORT = "run_inputs.json", "stage_a_report.json"
RUN_SCHEMA = "size_quantile_run_inputs.v2"
REPORT_SCHEMA = "size_quantile_stage_a.v4"
AMEND_SCHEMA = "size_quantile_stage_a_amendment.v1"
RUN_BODY = {"schema_version": RUN_SCHEMA, "mode": "full", "spec_hash": ORIG, "years": ["2023", "2024", "2025"]}
FILES = (RUN, REPORT, AMENDED)
# What a stubbed rebuild_quantiles returns: the fit receipt hashes by year, which the driver hands to the fill stage.
QUANTILES = {"document": {"inputs": {"fit_receipt_hashes": {"2023": "a" * 64, "2024": "b" * 64, "2025": "c" * 64}}}}


def _with(**kw):
    return lambda body: {**body, **kw}


def _inputs(**kw):
    return lambda body: {**body, "inputs": {**body["inputs"], **kw}}


def _write_doc(path, body):
    path.write_text(json.dumps({**body, "content_hash": content_hash(body)}, sort_keys=True), encoding="utf-8")


def _planned(digest):
    return {"id": "EXP-190", "spec_hash": digest, "date": "2026-11-25", "stage": "planned",
            "oos_mean_mid": "", "sharpe_trade": "", "promoted": "False"}


def _build(tmp, edits=None, spec_edit=None, amend=AMEND):
    """Synthetic stage-a dir, spec, ledger and experiments dir. ``edits`` maps run/orig/amended to a function of
    its body, applied before hashing, so each pin is the hash of the body written and each later body carries it.
    ``amend`` is the amendment spec pin; the amended file is named by its first twelve characters."""
    edits = edits or {}

    def fix(name, body):
        return edits[name](copy.deepcopy(body)) if name in edits else body

    stage_dir = tmp / "stage_a"
    stage_dir.mkdir()
    run = fix("run", RUN_BODY)
    run_hash = content_hash(run)
    orig = fix("orig", {"schema_version": REPORT_SCHEMA, "status": "not_passed", "reasons": ["Q:fit_failed"],
                        "arm_verdicts": {"Q": "not_testable", "Q_raw": "not_testable"},
                        "inputs": {"run_inputs_hash": run_hash, "spec_hash": ORIG, "years": ["2023", "2024", "2025"]}})
    orig_hash = content_hash(orig)
    amended = fix("amended", {"schema_version": AMEND_SCHEMA, "label": LABEL, "status": "passed",
                              "arm_verdicts": {"Q": "pass", "Q_raw": "pass"},
                              "inputs": {"report_content_hash": orig_hash, "run_inputs_hash": run_hash,
                                         "original_spec_hash": ORIG, "amendment_spec_hash": amend}})
    pins = {"amended_report_content_hash": content_hash(amended), "amendment_spec_hash": amend,
            "original_report_content_hash": orig_hash, "run_inputs_content_hash": run_hash,
            "original_spec_hash": ORIG}
    spec = {"id": "EXP-190", "preregistered_at": STAMP, "stage_b": {"status": "settled"},
            "amendments": [{"id": "A1b", "stage_b_opening": {"label": LABEL, "pass_receipt": pins}}]}
    if spec_edit:
        spec_edit(spec)
    _write_doc(stage_dir / RUN, run)
    _write_doc(stage_dir / REPORT, orig)
    _write_doc(stage_dir / f"stage_a_report_amendment1_{amend[:12]}.json", amended)
    exps = tmp / "exps"
    (exps / "EXP-190_x").mkdir(parents=True)
    spec_path = exps / "EXP-190_x" / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    digest = prereg.load_spec(spec_path)[1]
    ledger = tmp / "LEDGER.csv"
    lib.ledger_append([_planned("b" * 64) for _ in spec["amendments"]] + [_planned(digest)], path=ledger)
    paths = {"spec_path": spec_path, "ledger_path": ledger, "run_log_path": tmp / "run_log.jsonl",
             "experiments_dir": exps}
    return {"stage": stage_dir, "paths": paths, "digest": digest, "pins": pins}


def _committed(tmp):
    """Paths for the committed EXP-190 spec with a synthetic ledger: one PLANNED row per amendment plus the spec."""
    spec, digest = prereg.load_spec()
    ledger = tmp / "LEDGER.csv"
    lib.ledger_append([_planned("b" * 64) for _ in spec["amendments"]] + [_planned(digest)], path=ledger)
    return {"spec_path": prereg.SPEC_PATH, "ledger_path": ledger, "run_log_path": tmp / "run_log.jsonl",
            "experiments_dir": prereg.SPEC_PATH.parents[1]}


def _drive(fx, out, tickers=50):
    return run_module.run(CFG, fx["stage"], out, tickers, **fx["paths"])


def _refusal(call):
    with pytest.raises(OpsError) as exc:
        call()
    return exc.value


def _reason(err):
    reason = err.problem.details["reason"]
    if reason != "input_too_large":
        assert err.code == "EXPERIMENT_IDENTITY_CONFLICT"
    return reason


def _snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def _gate_open(monkeypatch):
    monkeypatch.setattr(run_module, "require_f6_complete", lambda spec: None)
    monkeypatch.setattr(run_module, "rebuild_quantiles", lambda *args, **kwargs: QUANTILES)
    monkeypatch.setattr(run_module, "open_fill_stage",
                        lambda *a, **k: SimpleNamespace(close=lambda: None, sources=SimpleNamespace(plan=None)))
    monkeypatch.setattr(run_module, "enter_twin_p", lambda fill: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "decide_twin_p", lambda *a, **k: {"decisions": None})  # K4 has its own tests
    monkeypatch.setattr(run_module, "exit_twin_p", lambda fill, ids: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "exit_scope", lambda *a: {"taken": []})  # K5 has its own tests
    monkeypatch.setattr(run_module, "score_and_report", lambda *a: {"content_hash": "fake"})  # K5 has its own tests


def _a1c(constants_id):
    """A1c as design section 12 records it: the four answers, with the fill gate's constants_id."""
    return {"id": "A1c", "f6_complete": True, "answers": {"residual_pools": "r", "exp189_version": "e",
            "spread050": "s", "fill_gate": {"answer": "yes", "model_a_satisfies_gate": True,
                                            "constants_id": constants_id}}}


def _seal(spec):
    """The A1b model A fill pin and one complete A1c entry whose gate names the same constants_id."""
    spec["amendments"][0]["f6_fill"] = {"model": {"id": "A", "constants_id": "c" * 64},
                                        "fit_disclosure": {"causality_limit": "limit (test)"}}
    spec["amendments"].append(_a1c("c" * 64))


def _seal_then(mutate):
    def edit(spec):
        _seal(spec)
        mutate(spec)
    return edit


def _permission_denied(*args, **kwargs):
    raise PermissionError("secret-detail")


def _pad(path, size):
    path.write_bytes(path.read_bytes() + b" " * (size - path.stat().st_size))


def _tamper(name, rehash):
    def go(stage):
        path = stage / name
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["tampered"] = True
        if rehash:
            doc["content_hash"] = content_hash({k: v for k, v in doc.items() if k != "content_hash"})
        path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    return go


def _as_directory(name):
    def go(stage):
        (stage / name).unlink()
        (stage / name).mkdir()
    return go


def _as_fifo(name):
    def go(stage):
        (stage / name).unlink()
        os.mkfifo(stage / name)
    return go


def _stored_hash_only(name):
    def go(stage):
        path = stage / name
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["content_hash"] = "0" * 64
        path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    return go


def _as_dangling_symlink(name):
    def go(stage):
        (stage / name).unlink()
        (stage / name).symlink_to(stage / "nonexistent")
    return go


def _as_symlink_to_other_content(name):
    def go(stage):
        (stage / name).rename(stage / f"other_{name}")
        _tamper(f"other_{name}", rehash=True)(stage)
        (stage / name).symlink_to(stage / f"other_{name}")
    return go


DAMAGE = {
    "absent": lambda name: lambda stage: (stage / name).unlink(),
    "not_json": lambda name: lambda stage: (stage / name).write_text("not json", encoding="utf-8"),
    "edited_without_rehash": lambda name: _tamper(name, rehash=False),
    "edited_and_rehashed": lambda name: _tamper(name, rehash=True),
    "replaced_by_directory": _as_directory,
    "replaced_by_fifo": _as_fifo,
    "stored_content_hash_only": _stored_hash_only,
    "replaced_by_dangling_symlink": _as_dangling_symlink,
    "replaced_by_symlink_to_other_content": _as_symlink_to_other_content,
}


# --------------------------------------------------------------------------
# happy path and the receipt's outputs
# --------------------------------------------------------------------------


def test_happy_path_publishes_only_the_run_inputs_then_completes(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    before = _snapshot(fx["stage"])
    ledger_before = fx["paths"]["ledger_path"].read_bytes()
    out = tmp_path / "out"
    assert _drive(fx, out)["report"] == str(out / "stage_b_report.json")
    assert sorted(p.name for p in out.iterdir()) == ["stage_b_run_inputs.json"]
    assert fx["paths"]["ledger_path"].read_bytes() == ledger_before
    doc = json.loads((out / "stage_b_run_inputs.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in doc.items() if k != "content_hash"}
    assert body == {
        "schema_version": "stage_b_run_inputs.v1", "spec_hash": fx["digest"], "pins": fx["pins"],
        "sources": {"Q": {"deciding": True}, "Q_raw": {"deciding": True}}, "label": LABEL, "tickers": 50,
    }
    assert doc["content_hash"] == content_hash(body)
    assert _snapshot(fx["stage"]) == before


@pytest.mark.parametrize("verdicts, sources", [
    ({"Q": "pass", "Q_raw": "fail"}, {"Q": {"deciding": True}, "Q_raw": {"deciding": False}}),
    ({"Q": "fail", "Q_raw": "pass"}, {"Q": {"deciding": False}, "Q_raw": {"deciding": True}}),
], ids=["q_raw_fails", "q_fails"])
def test_an_amended_fail_verdict_makes_that_source_not_deciding(tmp_path, monkeypatch, verdicts, sources):
    _gate_open(monkeypatch)
    fx = _build(tmp_path, edits={"amended": _with(arm_verdicts=verdicts)})
    out = tmp_path / "out"
    _drive(fx, out)
    doc = json.loads((out / "stage_b_run_inputs.json").read_text(encoding="utf-8"))
    assert doc["sources"] == sources


def test_replay_keeps_the_bytes_and_a_changed_tickers_value_refuses(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    stage_before = _snapshot(fx["stage"])
    ledger_before = fx["paths"]["ledger_path"].read_bytes()
    out = tmp_path / "out"
    _drive(fx, out)
    first = (out / "stage_b_run_inputs.json").read_bytes()
    _drive(fx, out)
    assert (out / "stage_b_run_inputs.json").read_bytes() == first
    assert _reason(_refusal(lambda: _drive(fx, out, tickers=51))) == "run_inputs_changed"
    assert (out / "stage_b_run_inputs.json").read_bytes() == first
    assert sorted(p.name for p in out.iterdir()) == ["stage_b_run_inputs.json"]
    assert _snapshot(fx["stage"]) == stage_before
    assert fx["paths"]["ledger_path"].read_bytes() == ledger_before


def test_a_publish_failure_is_a_typed_refusal_with_no_artifact(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    monkeypatch.setattr(os, "link", _permission_denied)
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert err.code == "WORKSPACE_REFUSED"
    assert err.problem.details["reason"] == "run_inputs_publish_failed"
    assert "secret-detail" not in str(err)
    assert list(out.iterdir()) == []


def test_a_failure_after_the_link_leaves_the_complete_file_and_replays_by_reason(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    out = tmp_path / "out"

    def enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, "secret-detail")

    with monkeypatch.context() as m:
        m.setattr(stage_a_module, "fsync_directory", enospc)
        err = _refusal(lambda: _drive(fx, out))
    assert err.code == "WORKSPACE_REFUSED"
    assert err.problem.details["reason"] == "run_inputs_publish_failed"
    assert "secret-detail" not in str(err)
    assert sorted(p.name for p in out.iterdir()) == ["stage_b_run_inputs.json"]
    kept = (out / "stage_b_run_inputs.json").read_bytes()
    doc = json.loads(kept.decode("utf-8"))
    body = {k: v for k, v in doc.items() if k != "content_hash"}
    assert doc["content_hash"] == content_hash(body)
    _drive(fx, out)
    assert (out / "stage_b_run_inputs.json").read_bytes() == kept


# --------------------------------------------------------------------------
# the F6 gate comes before the receipt; only a complete, sealed F6 amendment opens it
# --------------------------------------------------------------------------


def test_pending_gate_refuses_before_any_file_is_written(tmp_path):
    fx = _build(tmp_path)
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _drive(fx, out))) == "stage_b_amendment_pending"
    assert not out.exists()


def test_invented_completion_fields_do_not_open_the_gate(tmp_path):
    fx = _build(tmp_path, spec_edit=lambda s: s["stage_b"].update(f6_amendment={"complete": True}))
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _drive(fx, out))) == "stage_b_amendment_pending"
    assert not out.exists()


def test_pending_comes_before_the_receipt(tmp_path):
    fx = _build(tmp_path)
    shutil.rmtree(fx["stage"])
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _drive(fx, out))) == "stage_b_amendment_pending"
    assert not out.exists()


def test_the_committed_spec_passes_the_real_f6_gate_and_stops_at_the_pass_receipt(tmp_path, capsys):
    stage_dir = tmp_path / "stage_a"
    stage_dir.mkdir()
    out = tmp_path / "out"
    err = _refusal(lambda: run_module.run(CFG, stage_dir, out, 50, **_committed(tmp_path)))
    assert _reason(err) == "stage_a_not_passed"
    assert "A1e" in str(err)  # the A1d spec binds the new run's A1e pins, not the A1b pins
    assert not out.exists()
    assert "constants_id=22e1bc6823ee05ffd3b08130c39f9b48a9c22364e0e256d7482bb4ecb19d67fb" in capsys.readouterr().err


def test_a_sealed_f6_amendment_opens_the_real_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module, "rebuild_quantiles", lambda *args, **kwargs: QUANTILES)
    monkeypatch.setattr(run_module, "open_fill_stage",
                        lambda *a, **k: SimpleNamespace(close=lambda: None, sources=SimpleNamespace(plan=None)))
    monkeypatch.setattr(run_module, "enter_twin_p", lambda fill: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "decide_twin_p", lambda *a, **k: {"decisions": None})  # K4 has its own tests
    monkeypatch.setattr(run_module, "exit_twin_p", lambda fill, ids: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "exit_scope", lambda *a: {"taken": []})  # K5 has its own tests
    monkeypatch.setattr(run_module, "score_and_report", lambda *a: {"content_hash": "fake"})  # K5 has its own tests
    fx = _build(tmp_path, spec_edit=_seal)
    out = tmp_path / "out"
    _drive(fx, out)
    assert (out / "stage_b_run_inputs.json").is_file()


def test_the_f6_gate_ignores_a_non_mapping_amendment_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module, "rebuild_quantiles", lambda *args, **kwargs: QUANTILES)
    monkeypatch.setattr(run_module, "open_fill_stage",
                        lambda *a, **k: SimpleNamespace(close=lambda: None, sources=SimpleNamespace(plan=None)))
    monkeypatch.setattr(run_module, "enter_twin_p", lambda fill: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "decide_twin_p", lambda *a, **k: {"decisions": None})  # K4 has its own tests
    monkeypatch.setattr(run_module, "exit_twin_p", lambda fill, ids: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "exit_scope", lambda *a: {"taken": []})  # K5 has its own tests
    monkeypatch.setattr(run_module, "score_and_report", lambda *a: {"content_hash": "fake"})  # K5 has its own tests
    fx = _build(tmp_path, spec_edit=_seal_then(lambda s: s["amendments"].append("stray")))
    out = tmp_path / "out"
    _drive(fx, out)
    assert (out / "stage_b_run_inputs.json").is_file()


def _both_ids(value):
    def mutate(spec):
        spec["amendments"][0]["f6_fill"]["model"]["constants_id"] = value
        spec["amendments"][1]["answers"]["fill_gate"]["constants_id"] = value
    return mutate


def _second_complete(spec):
    spec["amendments"].append({**copy.deepcopy(spec["amendments"][1]), "id": "A1d"})


@pytest.mark.parametrize("mutate", [
    pytest.param(lambda s: s["amendments"][1].pop("f6_complete"), id="no_f6_complete_key"),
    pytest.param(lambda s: s["amendments"][1].update(f6_complete=False), id="f6_complete_false"),
    pytest.param(lambda s: s["amendments"][1].update(f6_complete="true"), id="f6_complete_string"),
    pytest.param(lambda s: s["amendments"][1].update(f6_complete=1), id="f6_complete_int"),
    pytest.param(_second_complete, id="two_complete_entries"),
    pytest.param(lambda s: s["amendments"][1]["answers"].pop("residual_pools"), id="missing_residual_pools"),
    pytest.param(lambda s: s["amendments"][1]["answers"].pop("exp189_version"), id="missing_exp189_version"),
    pytest.param(lambda s: s["amendments"][1]["answers"].pop("spread050"), id="missing_spread050"),
    pytest.param(lambda s: s["amendments"][1]["answers"].pop("fill_gate"), id="missing_fill_gate"),
    pytest.param(lambda s: s["amendments"][1].update(
        answers=["residual_pools", "exp189_version", "spread050", "fill_gate"]), id="answers_not_a_mapping"),
    pytest.param(lambda s: s["amendments"][1]["answers"].update(fill_gate="yes"), id="fill_gate_not_a_mapping"),
    pytest.param(lambda s: s["amendments"][1]["answers"]["fill_gate"].update(answer="no"), id="fill_gate_answer_no"),
    pytest.param(lambda s: s["amendments"][1]["answers"]["fill_gate"].update(model_a_satisfies_gate=False),
                 id="model_a_satisfies_gate_false"),
    pytest.param(lambda s: s["amendments"][1]["answers"]["fill_gate"].update(model_a_satisfies_gate="yes"),
                 id="model_a_satisfies_gate_string"),
    pytest.param(lambda s: s["amendments"][1]["answers"]["fill_gate"].pop("constants_id"),
                 id="gate_constants_id_absent"),
    pytest.param(lambda s: s["amendments"][1]["answers"]["fill_gate"].update(constants_id="d" * 64),
                 id="gate_constants_id_differs"),
    pytest.param(lambda s: s["amendments"][0]["f6_fill"]["model"].pop("constants_id"),
                 id="model_constants_id_absent"),
    pytest.param(_both_ids(""), id="both_constants_ids_empty"),
    pytest.param(_both_ids(None), id="both_constants_ids_null"),
    pytest.param(lambda s: s["amendments"][0]["f6_fill"]["model"].update(id="F"), id="model_id_f"),
    pytest.param(lambda s: s["amendments"][0].pop("f6_fill"), id="f6_fill_absent"),
    pytest.param(lambda s: s["amendments"][0]["f6_fill"].pop("model"), id="model_absent"),
    pytest.param(lambda s: s["amendments"][1]["answers"]["fill_gate"].update(model_a_satisfies_gate=1),
                 id="model_a_satisfies_gate_int"),
    pytest.param(lambda s: s["amendments"].append(copy.deepcopy(s["amendments"][0])), id="two_a1b_entries"),
    pytest.param(lambda s: s["amendments"].pop(0), id="no_a1b_entry"),
])
def test_an_incomplete_or_unsealed_f6_amendment_refuses_the_gate(tmp_path, mutate):
    fx = _build(tmp_path, spec_edit=_seal_then(mutate))
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert _reason(err) == "stage_b_amendment_pending"
    assert "the spec lacks one complete F6 amendment whose fill gate seals the pinned model A" in str(err)
    assert not out.exists()


def test_committed_spec_with_the_gate_open_and_an_empty_stage_a_dir_is_not_passed(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    stage_dir = tmp_path / "stage_a"
    stage_dir.mkdir()
    err = _refusal(lambda: run_module.run(CFG, stage_dir, tmp_path / "out", 50, **_committed(tmp_path)))
    assert _reason(err) == "stage_a_not_passed"
    assert "A1e" in str(err)


@pytest.mark.parametrize("edits", [
    pytest.param({"run": _with(years=["2023", "2024"])}, id="run_years_differ"),
    pytest.param({"run": lambda b: {k: v for k, v in b.items() if k != "years"}}, id="run_no_years_key"),
    pytest.param({"orig": lambda b: {**b, "inputs": {k: v for k, v in b["inputs"].items() if k != "years"}}},
                 id="orig_no_years_key"),
    pytest.param({"run": _with(years=[]), "orig": _inputs(years=[])}, id="both_empty"),
    pytest.param({"run": _with(years=["2023", "x"]), "orig": _inputs(years=["2023", "x"])}, id="both_non_year"),
])
def test_a1b_refuses_run_years_that_differ_from_the_original_report(tmp_path, monkeypatch, edits):
    _gate_open(monkeypatch)
    fx = _build(tmp_path, edits=edits)
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert _reason(err) == "stage_a_not_passed"
    assert (
        "run_inputs.json years differ from stage_a_report.json's inputs.years, "
        "or are not four-digit year strings"
    ) in str(err)
    assert not out.exists()


def test_an_a1b_only_spec_opens_the_amendment_file_named_by_its_a1b_pin(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)  # a spec without A1d: the A1b path
    (fx["stage"] / AMENDED).write_text("{}", encoding="utf-8")
    err = _refusal(lambda: _drive(fx, tmp_path / "out"))
    assert _reason(err) == "stage_a_not_passed"
    assert AMENDED in str(err)


# --------------------------------------------------------------------------
# argument, order and guard refusals
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tickers", [0, -1, True, "5", 1.5])
def test_tickers_are_checked_first_even_with_a_missing_ledger(tmp_path, tickers):
    paths = {**_committed(tmp_path), "ledger_path": tmp_path / "missing.csv"}
    err = _refusal(lambda: run_module.run(CFG, tmp_path / "stage_a", tmp_path / "out", tickers, **paths))
    assert _reason(err) == "tickers_invalid"


def test_tickers_none_publishes_null(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    out = tmp_path / "out"
    run_module.run(CFG, fx["stage"], out, None, **fx["paths"])
    doc = json.loads((out / "stage_b_run_inputs.json").read_text(encoding="utf-8"))
    assert doc["tickers"] is None


@pytest.mark.parametrize("leaf", ["", "child"])
def test_an_out_dir_under_a_file_is_refused_before_the_guard(tmp_path, leaf):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    out = blocker / leaf if leaf else blocker
    err = _refusal(lambda: run_module.run(CFG, tmp_path / "stage_a", out, 50, **_committed(tmp_path)))
    assert _reason(err) == "out_dir_not_directory"


def test_no_planned_row_is_refused_before_the_receipt_and_the_gate(tmp_path):
    paths = {**_committed(tmp_path), "ledger_path": tmp_path / "missing.csv"}
    err = _refusal(lambda: run_module.run(CFG, tmp_path / "no_stage_a", tmp_path / "out", None, **paths))
    assert _reason(err) == "planned_row_missing"


def test_a_spec_changed_after_its_check_is_refused(tmp_path, monkeypatch):
    fx = _build(tmp_path)
    monkeypatch.setattr(run_module, "require_preregistration", lambda **kw: {"spec_hash": "0" * 64})
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _drive(fx, out))) == "spec_changed"
    assert not out.exists()


def test_a_bad_ticker_count_is_checked_before_the_out_dir(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    err = _refusal(lambda: run_module.run(CFG, tmp_path / "stage_a", blocker / "child", 0, **_committed(tmp_path)))
    assert _reason(err) == "tickers_invalid"


@pytest.mark.parametrize("pair, expected", [
    pytest.param((AMENDED, REPORT), AMENDED, id="amended_before_report"),
    pytest.param((REPORT, RUN), REPORT, id="report_before_run"),
])
def test_the_first_damaged_file_in_receipt_order_is_named(tmp_path, monkeypatch, pair, expected):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    for name in pair:
        DAMAGE["not_json"](name)(fx["stage"])
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert _reason(err) == "stage_a_not_passed"
    assert f"stage_a_not_passed: {expected} " in str(err)
    assert not out.exists()


def test_spec_pins_are_checked_before_any_stored_file(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path, spec_edit=lambda s: s.update(amendments=[]))
    shutil.rmtree(fx["stage"])
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert _reason(err) == "stage_a_not_passed"
    assert "single A1b" in str(err)
    assert not out.exists()


# --------------------------------------------------------------------------
# the receipt: every refusal is stage_a_not_passed and writes nothing
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("damage", sorted(DAMAGE))
def test_a_damaged_stored_file_is_not_passed(tmp_path, monkeypatch, name, damage):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    DAMAGE[damage](name)(fx["stage"])
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert _reason(err) == "stage_a_not_passed"
    assert f"stage_a_not_passed: {name} " in str(err)
    assert not out.exists()


def test_an_uppercase_amendment_pin_is_not_passed(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    upper = "CAFE" * 16
    fx = _build(tmp_path, amend=upper)
    assert (fx["stage"] / "stage_a_report_amendment1_CAFECAFECAFE.json").is_file()
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _drive(fx, out))) == "stage_a_not_passed"
    assert not out.exists()


def test_deeply_nested_json_is_not_passed(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    (fx["stage"] / AMENDED).write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _drive(fx, out))) == "stage_a_not_passed"
    assert not out.exists()


@pytest.mark.parametrize("edits, spec_edit", [
    pytest.param({"amended": _with(schema_version=REPORT_SCHEMA)}, None, id="amended_wrong_schema"),
    pytest.param({"run": _with(schema_version="size_quantile_run_inputs.v1")}, None, id="run_wrong_schema"),
    pytest.param({"amended": _with(status="not_passed")}, None, id="amended_status_not_passed"),
    pytest.param({"amended": _with(label="POST-HOC (other)")}, None, id="amended_label_differs"),
    pytest.param({"amended": _inputs(report_content_hash="x")}, None, id="amended_input_report_hash"),
    pytest.param({"amended": _inputs(run_inputs_hash="x")}, None, id="amended_input_run_hash"),
    pytest.param({"amended": _inputs(original_spec_hash="x")}, None, id="amended_input_original_spec"),
    pytest.param({"amended": _inputs(amendment_spec_hash="x")}, None, id="amended_input_amendment_spec"),
    pytest.param({"amended": _with(arm_verdicts={"Q": "pass"})}, None, id="arm_verdicts_missing_q_raw"),
    pytest.param({"amended": _with(arm_verdicts={"Q": "pass", "Q_raw": "pass", "B0": "pass"})}, None,
                 id="arm_verdicts_extra_key"),
    pytest.param({"orig": _with(schema_version=AMEND_SCHEMA)}, None, id="original_wrong_schema"),
    pytest.param({"orig": _inputs(run_inputs_hash="x")}, None, id="original_run_inputs_hash"),
    pytest.param({"orig": _inputs(spec_hash="x")}, None, id="original_spec_hash"),
    pytest.param({"run": _with(mode="smoke")}, None, id="run_mode_smoke"),
    pytest.param({"run": _with(spec_hash="b" * 64)}, None, id="run_spec_hash"),
    pytest.param(None, lambda s: s.update(amendments=[]), id="no_a1b_entry"),
    pytest.param(None, lambda s: s["amendments"][0]["stage_b_opening"]["pass_receipt"].pop("run_inputs_content_hash"),
                 id="a1b_missing_a_pin"),
    pytest.param(None, lambda s: s["amendments"][0]["stage_b_opening"]["pass_receipt"].update(
        amendment_spec_hash="../x" * 11), id="a1b_amendment_pin_not_hex"),
])
def test_a_pinned_but_wrong_document_is_not_passed(tmp_path, monkeypatch, edits, spec_edit):
    _gate_open(monkeypatch)
    fx = _build(tmp_path, edits=edits, spec_edit=spec_edit)
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _drive(fx, out))) == "stage_a_not_passed"
    assert not out.exists()


# --------------------------------------------------------------------------
# resource limits
# --------------------------------------------------------------------------


def test_two_a1b_entries_are_not_passed(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path, spec_edit=lambda s: s["amendments"].append(copy.deepcopy(s["amendments"][0])))
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert _reason(err) == "stage_a_not_passed"
    assert "single A1b" in str(err)
    assert not out.exists()


# the A1d path: the new Stage A run, pinned by one A1e entry (bind_pass_receipt on the spec; no run is started)

RERUN_YEARS = ["2021", "2022", "2023", "2024", "2025"]
A1D_LABEL = "POST-HOC (Amendment A1d, Y0 = 2021)"


def _rerun_report(run_hash):
    return {"schema_version": REPORT_SCHEMA, "status": "passed", "reasons": [],
            "arm_verdicts": {"Q": "pass", "Q_raw": "fail"},
            "inputs": {"run_inputs_hash": run_hash, "spec_hash": ORIG, "years": RERUN_YEARS}}


def _rerun(tmp, *, report=lambda body: body, run=lambda body: body, spec_edit=None):
    """A stage-A dir holding the new run's report and run inputs, as their bodies are edited, and the committed spec
    with one A1e entry pinning them. The pins are the hashes of the bodies written, so a case edits one thing."""
    stage = tmp / "stage_a"
    stage.mkdir()
    run_body = run({**RUN_BODY, "years": RERUN_YEARS})
    run_hash = content_hash(run_body)
    report_body = report(_rerun_report(run_hash))
    _write_doc(stage / RUN, run_body)
    _write_doc(stage / REPORT, report_body)
    spec = copy.deepcopy(prereg.load_spec()[0])
    spec["amendments"].append({"id": "A1e", "stage_a_pins": {
        "report_content_hash": content_hash(report_body), "run_inputs_content_hash": run_hash, "spec_hash": ORIG}})
    if spec_edit is not None:
        spec_edit(spec)
    return stage, spec


def _second_a1e(spec):
    spec["amendments"].append(copy.deepcopy(spec["amendments"][-1]))


def _without_a1e(spec):
    spec["amendments"] = [a for a in spec["amendments"] if a["id"] != "A1e"]


def test_the_committed_spec_refuses_a_dir_that_satisfies_the_a1b_receipt_naming_a1e(tmp_path):
    fx = _build(tmp_path)  # a directory that would satisfy the old A1b receipt
    err = _refusal(lambda: receipt_module.bind_pass_receipt(prereg.load_spec()[0], fx["stage"]))
    assert _reason(err) == "stage_a_not_passed"
    assert "no A1e entry pins the new Stage A run yet" in str(err)


def test_no_a1e_entry_says_the_a1b_pass_no_longer_opens_stage_b(tmp_path):
    stage, spec = _rerun(tmp_path, spec_edit=_without_a1e)
    err = _refusal(lambda: receipt_module.bind_pass_receipt(spec, stage))
    assert _reason(err) == "stage_a_not_passed"
    assert "no A1e entry pins the new Stage A run yet" in str(err)
    assert "the A1b pass no longer opens Stage B" in str(err)


def test_a1e_binds_the_new_run_and_returns_its_literal_pins_flags_and_the_a1d_label(tmp_path):
    stage, spec = _rerun(tmp_path)
    run_hash = content_hash({**RUN_BODY, "years": RERUN_YEARS})
    report_hash = content_hash(_rerun_report(run_hash))
    assert receipt_module.bind_pass_receipt(spec, stage) == {
        "pins": {"original_report_content_hash": report_hash, "run_inputs_content_hash": run_hash,
                 "original_spec_hash": ORIG},
        "sources": {"Q": {"deciding": True}, "Q_raw": {"deciding": False}},
        "label": A1D_LABEL}


@pytest.mark.parametrize("kwargs, message", [
    pytest.param({"report": lambda b: {**b, "inputs": {**b["inputs"], "years": ["2023", "2024", "2025"]}}},
                 "first year is not walk_forward.y0 2021", id="pinned_run_starts_2023"),
    pytest.param({"report": lambda b: {**b, "status": "not_passed"}},
                 "is not passed, or no arm has verdict pass", id="status_not_passed"),
    pytest.param({"report": lambda b: {**b, "arm_verdicts": {"Q": "fail", "Q_raw": "fail"}}},
                 "is not passed, or no arm has verdict pass", id="no_arm_pass"),
    pytest.param({"run": lambda b: {**b, "mode": "smoke"}},
                 "run_inputs.json is not the full run of the pinned spec", id="run_mode_smoke"),
    pytest.param({"spec_edit": lambda s: s["amendments"][-1]["stage_a_pins"].update(spec_hash="b" * 64)},
                 "is not bound to the pinned run inputs and spec", id="spec_hash_mismatch"),
    pytest.param({"spec_edit": _second_a1e}, "more than one A1e entry pins a Stage A run", id="two_a1e_entries"),
    pytest.param({"spec_edit": lambda s: s["amendments"][-1].update(stage_a_pins="x")},
                 "the A1e entry needs a stage_a_pins mapping", id="pins_not_a_mapping"),
    pytest.param({"spec_edit": lambda s: s["amendments"][-1]["stage_a_pins"].pop("spec_hash")},
                 "the A1e entry needs a stage_a_pins mapping", id="pin_missing"),
    pytest.param({"spec_edit": lambda s: s["amendments"][-1]["stage_a_pins"].update(report_content_hash=1)},
                 "the A1e stage_a_pins values must be str", id="pin_not_a_str"),
    pytest.param({"spec_edit": lambda s: s["amendments"][-1]["stage_a_pins"].update(extra_pin="x")},
                 "the A1e stage_a_pins must have exactly the three pin keys", id="pin_extra_key"),
    pytest.param({"spec_edit": lambda s: s["amendments"][-1]["stage_a_pins"].update(spec_hash="A" * 64)},
                 "the A1e spec_hash must be 64 lowercase hex characters", id="spec_hash_not_lowercase_hex"),
    # only the report-to-run-inputs binding can refuse: the report's spec_hash is the pin and the run file is the pinned one
    pytest.param({"report": lambda b: {**b, "inputs": {**b["inputs"], "run_inputs_hash": "c" * 64}}},
                 "is not bound to the pinned run inputs and spec", id="report_run_inputs_hash_differs"),
    # only the run_inputs spec check can refuse: the report binds this altered run file and the spec pin
    pytest.param({"run": lambda b: {**b, "spec_hash": "d" * 64}},
                 "run_inputs.json is not the full run of the pinned spec", id="run_inputs_spec_hash_differs"),
])
def test_a_new_run_that_fails_the_a1e_binding_is_not_passed(tmp_path, kwargs, message):
    stage, spec = _rerun(tmp_path, **kwargs)
    err = _refusal(lambda: receipt_module.bind_pass_receipt(spec, stage))
    assert _reason(err) == "stage_a_not_passed"
    assert message in str(err)


@pytest.mark.parametrize("value", [2024, 1899, True, "2021"], ids=["after_emit_from", "before_1900", "bool", "str"])
def test_a_walk_forward_y0_that_is_not_a_valid_int_is_not_passed(tmp_path, value):
    stage, spec = _rerun(tmp_path, spec_edit=lambda s: s["walk_forward"].update(y0=value))
    err = _refusal(lambda: receipt_module.bind_pass_receipt(spec, stage))
    assert _reason(err) == "stage_a_not_passed"
    assert "walk_forward.y0 must be an int from 1900 to the emit_from year" in str(err)


def _rerun_fx(tmp, **kwargs):
    """_rerun's stage dir and spec, with the spec written as the registered EXP-190_x/spec.yaml and its ledger."""
    stage, spec = _rerun(tmp, **kwargs)
    exps = tmp / "exps"
    (exps / "EXP-190_x").mkdir(parents=True)
    spec_path = exps / "EXP-190_x" / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    digest = prereg.load_spec(spec_path)[1]
    ledger = tmp / "LEDGER.csv"
    lib.ledger_append([_planned("b" * 64) for _ in spec["amendments"]] + [_planned(digest)], path=ledger)
    paths = {"spec_path": spec_path, "ledger_path": ledger, "run_log_path": tmp / "run_log.jsonl",
             "experiments_dir": exps}
    return {"stage": stage, "paths": paths}


@pytest.mark.parametrize("kwargs", [
    pytest.param({"run": _with(years=["2023", "2024", "2025"])}, id="run_starts_2023"),
    pytest.param({"run": _with(years=["2021", "2022", "2023", "2024"])}, id="run_missing_last_year"),
    pytest.param({"run": _with(years=["2021", "2022", "2023", "2024", "2025", "2026"])}, id="run_extra_year"),
    pytest.param({"run": _with(years=["2021", "2023", "2022", "2024", "2025"])}, id="run_reordered"),
    pytest.param({"run": lambda b: {k: v for k, v in b.items() if k != "years"}}, id="run_no_years_key"),
    pytest.param({"run": _with(years=None)}, id="run_years_none"),
    pytest.param({"run": _with(years="2021")}, id="run_years_string"),
    pytest.param({"run": _with(years=[2021, 2022, 2023, 2024, 2025])}, id="run_years_ints"),
    pytest.param({"report": _inputs(years=["2021", "2022"])}, id="report_tail_differs"),
    pytest.param({"run": _with(years=["2021", 2022]), "report": _inputs(years=["2021", 2022])},
                 id="both_mixed_int"),
    pytest.param({"run": _with(years=["2021", "x"]), "report": _inputs(years=["2021", "x"])}, id="both_non_year"),
    pytest.param({"run": _with(years=["2021", None]), "report": _inputs(years=["2021", None])}, id="both_none"),
    pytest.param({"run": _with(years=["2021", "202"]), "report": _inputs(years=["2021", "202"])},
                 id="both_three_digits"),
    pytest.param({"run": _with(years=["2021", "20255"]), "report": _inputs(years=["2021", "20255"])},
                 id="both_five_digits"),
])
def test_driver_refuses_years_that_differ_between_run_inputs_and_report(tmp_path, kwargs):
    fx = _rerun_fx(tmp_path, **kwargs)
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert _reason(err) == "stage_a_not_passed"
    assert (
        "run_inputs.json years differ from stage_a_report.json's inputs.years, "
        "or are not four-digit year strings"
    ) in str(err)
    assert not out.exists()


@pytest.mark.parametrize("report", [
    pytest.param(lambda b: {**b, "inputs": {k: v for k, v in b["inputs"].items() if k != "years"}}, id="years_absent"),
    pytest.param(_inputs(years=None), id="years_none"),
    pytest.param(_inputs(years="2021"), id="years_string"),
    pytest.param(_inputs(years=[]), id="years_empty"),
])
def test_driver_refuses_a_report_with_missing_or_malformed_years(tmp_path, report):
    fx = _rerun_fx(tmp_path, report=report)
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert _reason(err) == "stage_a_not_passed"
    assert "first year is not walk_forward.y0 2021" in str(err)
    assert not out.exists()


def test_driver_accepts_matching_years_and_publishes_the_a1e_pins(tmp_path, monkeypatch):
    # the stages after the receipt are stubbed; the F6 gate and the receipt are the real ones
    monkeypatch.setattr(run_module, "rebuild_quantiles", lambda *args, **kwargs: QUANTILES)
    monkeypatch.setattr(run_module, "open_fill_stage",
                        lambda *a, **k: SimpleNamespace(close=lambda: None, sources=SimpleNamespace(plan=None)))
    monkeypatch.setattr(run_module, "enter_twin_p", lambda fill: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "decide_twin_p", lambda *a, **k: {"decisions": None})  # K4 has its own tests
    monkeypatch.setattr(run_module, "exit_twin_p", lambda fill, ids: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "exit_scope", lambda *a: {"taken": []})  # K5 has its own tests
    monkeypatch.setattr(run_module, "score_and_report", lambda *a: {"content_hash": "fake"})  # K5 has its own tests
    fx = _rerun_fx(tmp_path)
    out = tmp_path / "out"
    _drive(fx, out)
    doc = json.loads((out / "stage_b_run_inputs.json").read_text(encoding="utf-8"))
    run_hash = content_hash({**RUN_BODY, "years": RERUN_YEARS})
    assert doc["pins"] == {"original_report_content_hash": content_hash(_rerun_report(run_hash)),
                           "run_inputs_content_hash": run_hash, "original_spec_hash": ORIG}
    assert doc["sources"] == {"Q": {"deciding": True}, "Q_raw": {"deciding": False}}
    assert doc["label"] == A1D_LABEL


@pytest.mark.parametrize("name", FILES)
def test_a_stored_file_at_the_size_limit_passes_and_one_byte_more_is_a_resource_limit(tmp_path, monkeypatch, name):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)
    limit = max((fx["stage"] / f).stat().st_size for f in FILES) + 100
    monkeypatch.setattr(receipt_module, "MAX_REPORT_BYTES", limit)
    _pad(fx["stage"] / name, limit)
    _drive(fx, tmp_path / "out")
    _pad(fx["stage"] / name, limit + 1)
    out = tmp_path / "out_over"
    err = _refusal(lambda: _drive(fx, out))
    assert err.code == "RESOURCE_LIMIT_EXCEEDED"
    assert _reason(err) == "input_too_large"
    assert f"input_too_large: {name}" in str(err)
    assert not out.exists()


def test_memory_error_in_the_receipt_is_a_resource_limit_with_no_output(tmp_path, monkeypatch):
    _gate_open(monkeypatch)
    fx = _build(tmp_path)

    def boom(spec, stage_a_dir):
        raise MemoryError

    monkeypatch.setattr(run_module, "bind_pass_receipt", boom)
    out = tmp_path / "out"
    err = _refusal(lambda: _drive(fx, out))
    assert err.code == "RESOURCE_LIMIT_EXCEEDED"
    assert not out.exists()


# --------------------------------------------------------------------------
# main(): the CLI refuses with the reason on stderr and nothing on stdout
# --------------------------------------------------------------------------


def test_main_with_the_real_spec_passes_the_f6_gate_and_refuses_the_missing_receipt(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_module, "require_preregistration", lambda **kw: {"spec_hash": prereg.load_spec()[1]})
    stage_dir = tmp_path / "stage_a"
    stage_dir.mkdir()
    out = tmp_path / "out"
    argv = ["--sources-config", CFG, "--stage-a-dir", str(stage_dir), "--out-dir", str(out),
            "--tickers", "50", "--no-ledger"]
    assert run_module.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "refused: EXPERIMENT_IDENTITY_CONFLICT: stage_a_not_passed" in captured.err
    assert "stage_b_amendment_pending" not in captured.err
    assert not out.exists()


def test_main_refuses_a_pending_f6_amendment_with_the_reason_on_stderr(tmp_path, monkeypatch, capsys):
    fx = _build(tmp_path, spec_edit=_seal_then(lambda s: s["amendments"][1].update(f6_complete=False)))
    monkeypatch.setattr(run_module, "require_preregistration", lambda **kw: {"spec_hash": fx["digest"]})
    monkeypatch.setattr(run_module, "load_spec", lambda *a, **k: prereg.load_spec(fx["paths"]["spec_path"]))
    out = tmp_path / "out"
    argv = ["--sources-config", CFG, "--stage-a-dir", str(fx["stage"]), "--out-dir", str(out),
            "--tickers", "50", "--no-ledger"]
    assert run_module.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert ("refused: EXPERIMENT_IDENTITY_CONFLICT: stage_b_amendment_pending: "
            "the spec lacks one complete F6 amendment whose fill gate seals the pinned model A") in captured.err
    assert not out.exists()


@pytest.mark.parametrize("extra, tickers", [
    pytest.param(["--tickers", "7"], 7, id="tickers_given"),
    pytest.param([], None, id="tickers_omitted"),
])
def test_main_passes_the_arguments_positionally_to_run(monkeypatch, extra, tickers):
    calls = []
    monkeypatch.setattr(run_module, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    argv = ["--sources-config", "sources-a.yaml", "--stage-a-dir", "stage-dir-b", "--out-dir", "out-dir-c", *extra]
    assert run_module.main(argv) == 0
    assert calls == [(("sources-a.yaml", "stage-dir-b", "out-dir-c", tickers), {"f_pins": None})]


def test_main_refuses_a_publish_failure_with_the_reason_on_stderr(tmp_path, monkeypatch, capsys):
    _gate_open(monkeypatch)
    monkeypatch.setattr(run_module, "require_preregistration", lambda **kw: {"spec_hash": prereg.load_spec()[1]})
    monkeypatch.setattr(run_module, "bind_pass_receipt",
                        lambda spec, stage_a_dir: {"pins": {}, "sources": {}, "label": LABEL})
    monkeypatch.setattr(os, "link", _permission_denied)
    argv = ["--sources-config", CFG, "--stage-a-dir", str(tmp_path / "stage_a"), "--out-dir", str(tmp_path / "out"),
            "--tickers", "50"]
    assert run_module.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "refused: WORKSPACE_REFUSED: run_inputs_publish_failed" in captured.err
    assert "secret-detail" not in captured.err
