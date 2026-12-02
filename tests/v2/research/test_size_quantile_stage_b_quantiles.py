"""EXP-190 Stage B slice K2 (experiments.size_quantile_stage_b_quantiles), driven through run_module.run on a synthetic
stage-a dir with a fake sealed panel and label reader. Expected values are literals or hashes computed in this file from
its own data with foundation.content_hash; no code under test produces an expectation.

Hand-derived world: one fit year "2023" (levels 0.1..0.9). 600 donors dated 2023-03-15 with raw base [2,4,5,6,7,9,11];
40 donors y=1, 520 y=6, 40 y=16. July events j1, j2, j3 (2023-07-10) and "old" (2022-05-02, in no receipt). Every
donor's y minus its base is 6-base over the middle 520 donors, so Q's delta is 6-base and Q's July rows are
j1 = [6]*7, j2 = [7]*7, j3 = sort([-3,1,5,6,7,9,11] + [4,2,1,0,-1,-3,-5]) = [1,3,6,6,6,6,6]. The March donors have no
earlier donors, so their Q is calibration_burn_in and every March pool is thin. July's Q_raw pool: 40 lo donors give
(1-2)/(6-2) = -0.25, 40 hi donors give (16-11)/(11-6) = 1.0; Q has no July pool because the March donors have no Q."""
import json
import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace

import pandas as pd
import pytest

from engine.v2.data.errors import DataError
from engine.v2.data.errors import fail as data_fail
from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError, fail
from experiments import size_quantile_stage_b_fills as fills
from experiments import size_quantile_stage_b_quantiles as quantiles_module
from experiments import size_quantile_stage_b_run as run_module
from experiments.size_quantile_stage_b_quantiles import sealed_session
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research.test_size_quantile_stage_b_fills import wire_plan
from tests.v2.research.test_size_quantile_stage_b_run import _build, _reason, _refusal

CFG = "unused-sources-config"
FIT = "size_quantile_fit.v1"
BINDING, CUTOFF = "bind-test", "2026-01-01"
LEVELS = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
QCOLS = ["q10", "q25", "q40", "q50", "q60", "q75", "q90"]
DONORS = [f"d{i:03d}" for i in range(600)]
JULY = ["j1", "j2", "j3"]
EVENT_IDS = DONORS + JULY
RAW = [[2, 4, 5, 6, 7, 9, 11]] * 600 + [[4, 2, 5, 6, 7, 9, 11], [3, 5, 6, 7, 8, 10, 12], [-3, 1, 5, 6, 7, 9, 11]]
EVENTS = ([{"event_id": d, "event_date": "2023-03-15", "ticker": "TST", "label_end": "2023-03-16"} for d in DONORS]
          + [{"event_id": j, "event_date": "2023-07-10", "ticker": "TST", "label_end": "2023-07-11"} for j in JULY]
          + [{"event_id": "old", "event_date": "2022-05-02", "ticker": "TST", "label_end": "2022-05-03"}])
LABELS = {**{d: (y, "2023-03-17") for d, y in zip(DONORS, [1.0] * 40 + [6.0] * 520 + [16.0] * 40)},
          **{j: (6.0, "2023-07-12") for j in JULY}, "old": (6.0, "2022-05-04")}
# The stored paired rows of the original report: the hand-derived Q and Q_raw values of j1, j2, j3.
ROWS = {"Q": [("j1", [6] * 7), ("j2", [7] * 7), ("j3", [1, 3, 6, 6, 6, 6, 6])],
        "Q_raw": [("j1", [2, 4, 5, 6, 7, 9, 11]), ("j2", [3, 5, 6, 7, 8, 10, 12]), ("j3", [0, 1, 5, 6, 7, 9, 11])]}
EVAL_HASH = content_hash(sorted([e, LABELS[e][0]] for e in EVENT_IDS))
B1B2_HASH = content_hash(sorted([e, y, a] for e, (y, a) in LABELS.items()))
EVENTS_HASH = content_hash(sorted([e["event_id"], e["event_date"], e["label_end"]] for e in EVENTS))
TAIL_HASH = content_hash([["Q_raw", "2023-07", [-0.25] * 40, [1.0] * 40]])


def _fit(**edits):
    body = {"schema_version": FIT, "status": "ok", "levels": LEVELS, "configuration": [7, 300],
            "raw": {"7x300": RAW}, "event_ids": EVENT_IDS, **edits}
    return {**body, "content_hash": content_hash(body)}


def _arms(rows):
    return {s: {"conditional": {"rows": [{"event_id": e, **dict(zip(QCOLS, v))} for e, v in rows[s]]}} for s in rows}


def _orig_edit(arms, inputs):
    def edit(body):
        return {**body, "arms": arms, "inputs": {**body["inputs"], **inputs}}
    return edit


def _setup(tmp, monkeypatch, *, pinned=None, written=None, skip_fit=False, inputs=None, rows=ROWS,
           labels_edit=None, sealed_edit=None, session=True):
    """A stage dir from _build whose original report pins `pinned` while `written` is the file on disk; a fake sealed
    panel and label reader that record their calls; the F6 gate open and the quantile stage unstubbed. ``session``
    False leaves sealed_session real, for the tests that open the panel themselves."""
    pinned = _fit() if pinned is None else pinned
    written = pinned if written is None else written
    report_inputs = {"years": ["2023"], "fit_receipt_hashes": {"2023": pinned["content_hash"]},
                     "sealed_binding": BINDING, "evaluation_labels_before": CUTOFF, "evaluation_labels_hash": EVAL_HASH,
                     "b1b2_labels_hash": B1B2_HASH, **(inputs or {})}
    edits = {"run": lambda b: {**b, "years": report_inputs["years"]}, "orig": _orig_edit(_arms(rows), report_inputs)}
    fx = _build(tmp, edits=edits)
    if not skip_fit:
        (fx["stage"] / "fits").mkdir()
        (fx["stage"] / "fits" / "fit_2023.json").write_text(json.dumps(written, sort_keys=True), encoding="utf-8")
    sealed = {"binding": BINDING, "evaluation_labels_before": CUTOFF, "events": [dict(e) for e in EVENTS]}
    sealed["context"] = {"target_events": sealed["events"]}
    labels = dict(LABELS)
    if sealed_edit:
        sealed_edit(sealed)
    if labels_edit:
        labels_edit(labels)
    calls, opened = [], []

    @contextmanager
    def fake_session(sources_config):
        def load():
            if not opened:  # the panel opens on the first load(), as in the real session
                opened.append(sources_config)
                calls.append(("open", sources_config))
            return SimpleNamespace(sealed=sealed)
        yield load

    def fake_labels(sealed_arg, event_ids, labels_before):
        calls.append(("labels", labels_before))
        return pd.DataFrame([(e, *labels[e]) for e in event_ids],
                            columns=["event_id", "absolute_move_pct", "target_available_on"])

    monkeypatch.setattr(run_module, "require_f6_complete", lambda spec: None)
    if session:
        monkeypatch.setattr(quantiles_module, "sealed_session", fake_session)
        monkeypatch.setattr(run_module, "sealed_session", fake_session)
    monkeypatch.setattr(quantiles_module, "training_labels", fake_labels)
    monkeypatch.setattr(run_module, "open_fill_stage",
                        lambda *a, **k: SimpleNamespace(close=lambda: None, sources=SimpleNamespace(plan=None)))
    monkeypatch.setattr(run_module, "enter_twin_p", lambda fill: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "decide_twin_p", lambda *a, **k: {"decisions": None})  # K4 has its own tests
    monkeypatch.setattr(run_module, "exit_twin_p", lambda fill, ids: None)  # K3b has its own tests
    monkeypatch.setattr(run_module, "exit_scope", lambda *a: {"taken": []})  # K5 has its own tests
    monkeypatch.setattr(run_module, "score_and_report", lambda *a: {"content_hash": "fake"})  # K5 has its own tests
    return SimpleNamespace(fx=fx, calls=calls, sealed=sealed)


def _run(w, out):
    return run_module.run(CFG, w.fx["stage"], out, 50, **w.fx["paths"])


def _row(e, s, year, status, levels=None, thin=False):
    return {"event_id": e, "source": s, "year": year, "status": status, "levels": levels, "thin_tail": thin}


def _expected_rows():
    """Donors first, then j1..j3 and old, for Q and then Q_raw (the rows are sorted by event id within each source)."""
    q = [_row(d, "Q", 2023, "calibration_burn_in") for d in DONORS]
    q += [_row("j1", "Q", 2023, "ok", [6.0] * 7, True), _row("j2", "Q", 2023, "ok", [7.0] * 7, True),
          _row("j3", "Q", 2023, "ok", [1.0, 3.0, 6.0, 6.0, 6.0, 6.0, 6.0], True), _row("old", "Q", 2022, "no_fit_prediction")]
    raw = [_row(d, "Q_raw", 2023, "ok", [2.0, 4.0, 5.0, 6.0, 7.0, 9.0, 11.0], True) for d in DONORS]
    raw += [_row("j1", "Q_raw", 2023, "ok", [2.0, 4.0, 5.0, 6.0, 7.0, 9.0, 11.0]),
            _row("j2", "Q_raw", 2023, "ok", [3.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0]),
            _row("j3", "Q_raw", 2023, "ok", [0.0, 1.0, 5.0, 6.0, 7.0, 9.0, 11.0]),
            _row("old", "Q_raw", 2022, "no_fit_prediction")]
    return q + raw


def _with_row(source, event_id, values):
    return {**ROWS, source: [(e, values if e == event_id else v) for e, v in ROWS[source]]}


def _names(out):
    return sorted(p.name for p in out.iterdir())


# --------------------------------------------------------------------------
# happy path, replay and the artifact
# --------------------------------------------------------------------------


def test_happy_path_publishes_quantiles_after_run_inputs_then_completes(tmp_path, monkeypatch, capsys):
    w = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    _run(w, out)
    assert sorted(p.name for p in out.iterdir()) == ["stage_b_quantiles.json", "stage_b_run_inputs.json"]
    assert capsys.readouterr().out == ""
    doc = json.loads((out / "stage_b_quantiles.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in doc.items() if k != "content_hash"}
    assert doc["content_hash"] == content_hash(body)
    assert body["schema_version"] == "stage_b_quantiles.v1"
    assert body["spec_hash"] == w.fx["digest"]
    assert body["inputs"] == {
        "original_report_content_hash": w.fx["pins"]["original_report_content_hash"],
        "fit_receipt_hashes": {"2023": _fit()["content_hash"]}, "sealed_binding": BINDING,
        "evaluation_labels_before": CUTOFF, "evaluation_labels_hash": EVAL_HASH, "b1b2_labels_hash": B1B2_HASH,
        "events_hash": EVENTS_HASH,
    }
    assert body["level_columns"] == QCOLS
    assert body["tail_pools_hash"] == TAIL_HASH
    assert len(body["rows"]) == 2 * 604
    assert body["rows"] == _expected_rows()  # every field of every row, donors one by one
    assert sum(r["thin_tail"] for r in body["rows"]) == 3 + 600  # j1..j3 under Q; the 600 donors under Q_raw
    assert ("open", CFG) in w.calls


def test_rebuild_returns_the_document_and_the_q_raw_pool_it_published(tmp_path, monkeypatch):
    w = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    seen = {}
    real_rebuild = run_module.rebuild_quantiles

    def capturing_rebuild(*args, **kwargs):
        seen["result"] = real_rebuild(*args, **kwargs)
        return seen["result"]

    monkeypatch.setattr(run_module, "rebuild_quantiles", capturing_rebuild)
    _run(w, out)
    result = seen["result"]
    pools = result["pools"]
    assert list(pools) == [("Q_raw", pd.Timestamp("2023-07-01"))]
    lo, hi = pools[("Q_raw", pd.Timestamp("2023-07-01"))]
    assert lo.tolist() == [-0.25] * 40
    assert hi.tolist() == [1.0] * 40
    assert result["document"] == json.loads((out / "stage_b_quantiles.json").read_text(encoding="utf-8"))


def test_a_replay_keeps_the_bytes_and_a_changed_event_date_refuses(tmp_path, monkeypatch):
    w = _setup(tmp_path, monkeypatch)
    out = tmp_path / "out"
    two = ["stage_b_quantiles.json", "stage_b_run_inputs.json"]
    _run(w, out)
    first = (out / "stage_b_quantiles.json").read_bytes()
    inputs_first = (out / "stage_b_run_inputs.json").read_bytes()
    before = (out / "stage_b_quantiles.json").stat()
    _run(w, out)
    after = (out / "stage_b_quantiles.json").stat()
    assert (out / "stage_b_quantiles.json").read_bytes() == first
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert _names(out) == two
    assert (out / "stage_b_run_inputs.json").read_bytes() == inputs_first
    old = next(e for e in w.sealed["events"] if e["event_id"] == "old")
    old["event_date"] = "2022-05-03"
    assert _reason(_refusal(lambda: _run(w, out))) == "quantiles_changed"
    assert (out / "stage_b_quantiles.json").read_bytes() == first
    assert _names(out) == two
    assert (out / "stage_b_run_inputs.json").read_bytes() == inputs_first


# --------------------------------------------------------------------------
# quantile_receipt_unbound: nothing reads the sealed panel or the labels
# --------------------------------------------------------------------------


UNBOUND = [
    pytest.param({"skip_fit": True}, id="missing_receipt"),
    pytest.param({"written": _fit(raw={"7x300": [[9] * 7] * 603})}, id="edited_and_rehashed"),
    pytest.param({"inputs": {"years": ["2023", "2024"]}}, id="year_without_a_hash"),
    pytest.param({"pinned": _fit(status="fit_failed", raw={})}, id="fit_failed_with_pinned_hash"),
]


@pytest.mark.parametrize("kwargs", UNBOUND)
def test_a_receipt_that_does_not_bind_is_quantile_receipt_unbound(tmp_path, monkeypatch, kwargs):
    w = _setup(tmp_path, monkeypatch, **kwargs)
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _run(w, out))) == "quantile_receipt_unbound"
    assert w.calls == []
    assert _names(out) == ["stage_b_run_inputs.json"]


# --------------------------------------------------------------------------
# quantile_inputs_unbound: before any label read, then after it
# --------------------------------------------------------------------------


def test_a_different_sealed_binding_is_refused_before_any_label_read(tmp_path, monkeypatch):
    w = _setup(tmp_path, monkeypatch, sealed_edit=lambda s: s.update(binding="other"))
    out = tmp_path / "out"
    err = _refusal(lambda: _run(w, out))
    assert _reason(err) == "quantile_inputs_unbound" and "sealed_binding" in str(err)
    assert w.calls == [("open", CFG)]
    assert _names(out) == ["stage_b_run_inputs.json"]


def test_a_different_evaluation_cutoff_is_refused_before_any_label_read(tmp_path, monkeypatch):
    w = _setup(tmp_path, monkeypatch, sealed_edit=lambda s: s.update(evaluation_labels_before="2026-02-01"))
    out = tmp_path / "out"
    err = _refusal(lambda: _run(w, out))
    assert _reason(err) == "quantile_inputs_unbound" and "evaluation_labels_before" in str(err)
    assert w.calls == [("open", CFG)]
    assert _names(out) == ["stage_b_run_inputs.json"]


@pytest.mark.parametrize("labels_edit, names", [
    pytest.param(lambda L: L.__setitem__("d000", (2.0, "2023-03-17")), "evaluation_labels_hash", id="label_value"),
    pytest.param(lambda L: L.__setitem__("d001", (1.0, "2023-03-18")), "b1b2_labels_hash", id="donor_availability"),
    pytest.param(lambda L: L.__setitem__("old", (6.0, "2022-05-05")), "b1b2_labels_hash", id="old_availability"),
])
def test_a_changed_label_is_refused_after_the_read_with_no_artifact(tmp_path, monkeypatch, labels_edit, names):
    w = _setup(tmp_path, monkeypatch, labels_edit=labels_edit)
    out = tmp_path / "out"
    err = _refusal(lambda: _run(w, out))
    assert _reason(err) == "quantile_inputs_unbound" and names in str(err)
    assert any(c[0] == "labels" for c in w.calls)
    assert _names(out) == ["stage_b_run_inputs.json"]


def test_a_data_error_from_the_label_read_propagates_unchanged(tmp_path, monkeypatch):
    w = _setup(tmp_path, monkeypatch)
    boom = data_fail("HOLDOUT_ACCESS_DENIED", "synthetic label read refusal")

    def denied(sealed, event_ids, labels_before):
        raise boom

    monkeypatch.setattr(quantiles_module, "training_labels", denied)
    out = tmp_path / "out"
    with pytest.raises(DataError) as exc:
        _run(w, out)
    assert exc.value is boom
    assert _names(out) == ["stage_b_run_inputs.json"]


# --------------------------------------------------------------------------
# quantile_rebuild_mismatch: the stored rows against the rebuilt quantiles
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rows, first", [
    pytest.param(_with_row("Q", "j2", [7, 7, 7, 7 + 1e-9, 7, 7, 7]), "Q/j2", id="q_off_by_1e-9"),
    pytest.param(_with_row("Q_raw", "j1", [2 + 1e-9, 4, 5, 6, 7, 9, 11]), "Q_raw/j1", id="q_raw_off_by_1e-9"),
    pytest.param({**ROWS, "Q": ROWS["Q"] + [("old", [6] * 7)]}, "Q/old", id="row_with_no_rebuilt_quantiles"),
])
def test_a_stored_row_that_differs_is_rebuild_mismatch_with_no_artifact(tmp_path, monkeypatch, rows, first):
    w = _setup(tmp_path, monkeypatch, rows=rows)
    out = tmp_path / "out"
    err = _refusal(lambda: _run(w, out))
    assert _reason(err) == "quantile_rebuild_mismatch" and f"first {first}" in str(err)
    assert _names(out) == ["stage_b_run_inputs.json"]


@pytest.mark.parametrize("rows", [
    pytest.param({**ROWS, "Q": []}, id="empty_rows"),
    pytest.param({"Q": ROWS["Q"]}, id="missing_arm"),
])
def test_malformed_stored_rows_refuse_before_the_sealed_panel_is_opened(tmp_path, monkeypatch, rows):
    w = _setup(tmp_path, monkeypatch, rows=rows)
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: _run(w, out))) == "quantile_rebuild_mismatch"
    assert w.calls == []
    assert _names(out) == ["stage_b_run_inputs.json"]


# --------------------------------------------------------------------------
# resource limits
# --------------------------------------------------------------------------


def test_an_oversize_fit_receipt_is_a_resource_limit_with_no_artifact(tmp_path, monkeypatch):
    w = _setup(tmp_path, monkeypatch)
    real_load = quantiles_module._load

    def oversize_fit(path, name, schema, pinned):
        if name.startswith("fit_"):
            raise fail("RESOURCE_LIMIT_EXCEEDED", f"input_too_large: {name}", details={"reason": "input_too_large"})
        return real_load(path, name, schema, pinned)

    monkeypatch.setattr(quantiles_module, "_load", oversize_fit)
    out = tmp_path / "out"
    err = _refusal(lambda: _run(w, out))
    assert err.code == "RESOURCE_LIMIT_EXCEEDED" and _reason(err) == "input_too_large"
    assert w.calls == []
    assert _names(out) == ["stage_b_run_inputs.json"]


def test_memory_error_in_the_label_read_is_a_resource_limit_with_no_artifact(tmp_path, monkeypatch):
    w = _setup(tmp_path, monkeypatch)

    def out_of_memory(sealed, event_ids, labels_before):
        raise MemoryError

    monkeypatch.setattr(quantiles_module, "training_labels", out_of_memory)
    out = tmp_path / "out"
    assert _refusal(lambda: _run(w, out)).code == "RESOURCE_LIMIT_EXCEEDED"
    assert _names(out) == ["stage_b_run_inputs.json"]


# --------------------------------------------------------------------------
# sealed_session itself, with the catalog and the panel loader replaced
# --------------------------------------------------------------------------


class _Conn:
    closed = False

    def close(self):
        self.closed = True


def _patch_open(monkeypatch, conn, load, opens):
    monkeypatch.setattr(quantiles_module.sources, "_config", lambda path: {
        "spec": "spec.json", "plan_ref": "ref.json", "snapshot_id": "want", "store_root": "s", "catalog": "c"})

    def open_catalog(cfg):
        opens.append(cfg)
        return conn, object()

    monkeypatch.setattr(quantiles_module.sources, "_open", open_catalog)
    monkeypatch.setattr(quantiles_module.sources, "_read_json", lambda path, reason: {})
    monkeypatch.setattr(quantiles_module, "experiment_spec_from_document", lambda doc: "spec")
    monkeypatch.setattr(quantiles_module, "from_document", lambda cls, doc: "ref")
    monkeypatch.setattr(quantiles_module, "load_sealed_panel", load)


def test_sealed_session_opens_nothing_until_load_is_called(monkeypatch):
    conn, opens, panels = _Conn(), [], []
    _patch_open(monkeypatch, conn, lambda c, store, spec, ref: panels.append(c), opens)
    with quantiles_module.sealed_session(CFG):
        pass
    assert opens == [] and panels == [] and not conn.closed


def test_sealed_session_loads_the_panel_once_and_hands_every_call_the_same_namespace(monkeypatch):
    conn, opens, panels = _Conn(), [], []

    def load_panel(c, store, spec, ref):
        panels.append(c)
        return {"snapshot": SimpleNamespace(snapshot_id="want"), "binding": BINDING}

    _patch_open(monkeypatch, conn, load_panel, opens)
    with quantiles_module.sealed_session(CFG) as load:
        first, second = load(), load()
        assert first is second and first.conn is conn and first.cfg["snapshot_id"] == "want"
        assert first.sealed["binding"] == BINDING
        assert len(opens) == 1 and len(panels) == 1
    assert conn.closed


def test_sealed_session_refuses_a_snapshot_mismatch_and_closes_the_connection(monkeypatch):
    conn = _Conn()
    _patch_open(monkeypatch, conn, lambda c, store, spec, ref: {"snapshot": SimpleNamespace(snapshot_id="other")}, [])
    with pytest.raises(OpsError) as exc:
        with quantiles_module.sealed_session(CFG) as load:
            load()
    assert exc.value.code == "EXPERIMENT_IDENTITY_CONFLICT" and exc.value.problem.details["reason"] == "snapshot_mismatch"
    assert conn.closed


def test_sealed_session_maps_a_catalog_error_to_unavailable_and_closes_the_connection(monkeypatch):
    conn = _Conn()

    def broken(c, store, spec, ref):
        raise sqlite3.Error("catalog gone")

    _patch_open(monkeypatch, conn, broken, [])
    with pytest.raises(OpsError) as exc:
        with quantiles_module.sealed_session(CFG) as load:
            load()
    assert exc.value.code == "RESOURCE_UNAVAILABLE" and exc.value.problem.details["reason"] == "catalog_unavailable"
    assert conn.closed


# --------------------------------------------------------------------------
# one sealed load for the quantile stage and the fill inputs, through the real session, rebuild and load_sources
# --------------------------------------------------------------------------


def test_one_sealed_load_serves_the_quantile_stage_and_the_fill_inputs_and_frees_the_rows(tmp_path, monkeypatch):
    w = _setup(tmp_path, monkeypatch, session=False)
    closed = wire_plan(monkeypatch, qt._plan(("j1", "TST", "2023-07-09", "2023-07-12")), w.sealed["events"])
    loads = []

    def panel(conn, store, spec, ref):
        loads.append(conn)
        return {**w.sealed, "repository": "REPO", "snapshot": SimpleNamespace(snapshot_id="snap-cfg"),
                "as_of_month": "2025-01", "rows": ["R"]}

    monkeypatch.setattr(quantiles_module, "load_sealed_panel", panel)
    out = tmp_path / "out"
    out.mkdir()
    with sealed_session(CFG) as load:
        doc = quantiles_module.rebuild_quantiles(load, w.fx["stage"], out, w.fx["pins"], w.fx["digest"])
        src = fills.load_sources(load)
        assert "rows" not in load().sealed
        assert list(src.plan["event_id"]) == ["j1"]
        src.close()
    assert len(loads) == 1 and set(closed) == {"conn"}
    assert doc["document"]["inputs"]["sealed_binding"] == BINDING
