"""EXP-191 outer-stage tests (size_mw_outer, M0 at k = 1 under model A) and the run.py outer gates, on the synthetic world of the inner tests.
Synthetic only: tmp_path, no ledger, no data/. Expected values are hand-written or computed here from the quotes and the fill formulas
(through the A oracle of test_size_width_a_run); nothing here calls the code under test to make an oracle."""
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from experiments import size_mw_inner as inner, size_mw_outer as outer, size_pnl_driver as base, size_pnl_readers as readers, size_pnl_receipts as receipts
from experiments import size_width_f_select as sel
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as f_run
from tests.v2.research.test_size_mw_inner import _inner, _narrow, _prepare, _refused, _sha, _world
from tests.v2.research.test_size_mw_prepare import RUN_MODULE, _argv, _expected_file, factory, isolated, passed_guard  # noqa: F401
from tests.v2.research.test_size_width_a_run import _a_oracle
from tests.v2.research.test_size_width_f_run import _outer_chunk, _quote, _traded, m0, stubbed  # noqa: F401

FRONT = ["model_id", "book", "arm_or_rule", "structure", "event_id", "event_date", "status", "reason"]
# M0's roster model id: the content hash of its production candidate spec, computed here as an independent oracle
M0_ID = content_hash({"source": "production", "candidate_id": "size_v1_4", "target_transform": "none"})


@pytest.fixture(autouse=True)
def _narrow_grid(monkeypatch):
    _narrow(monkeypatch)


@pytest.fixture(autouse=True)
def pools(monkeypatch):
    """The pool is not under test here (the stubbed pricing ignores it): a recorder of each month's (rows, labels) arguments to build_pool."""
    calls = []
    monkeypatch.setattr(outer, "build_pool", lambda rows, labels, **kw: calls.append((rows.copy(), labels.copy())))
    return calls


def _outer(src, out, frames, pins, receipt, *, model="M0", calls=None, f=True):
    f_inputs = sel.FInputs(pins, qt._reader(qt._base(frames), calls), "snap-1", "primary") if f else None
    return outer.run(src, out, model=model, f_inputs=f_inputs, prereg=lambda: receipt)


def _inner_done(tmp_path, monkeypatch, m0):
    """The prepared population and the committed inner stage of every arm (M0 first): the outer stage's input."""
    _narrow(monkeypatch)
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    for arm in ("M0", "BC", "M3", "E-log", "N-log", "Q_raw"): _inner(src, out, frames, pins, receipt, model=arm)
    return frames, pins, src, out, receipt


def _no_outer_writes(out):
    mdir = out / "models" / "M0"
    assert not (mdir / "months").exists() and not (mdir / "scored" / "2025-02.parquet").exists()
    assert not (mdir / "receipts" / "inputs_outer.json").exists() and not (mdir / "receipts" / "outer_summary.json").exists()
    assert not (mdir / "e_choices" / "2025-02.parquet").exists() and not (mdir / "receipts" / "e_choices_outer.json").exists()


# ---- the happy run --------------------------------------------------------------------

def test_the_happy_run_freezes_scores_and_labels_the_2025_month_and_binds_its_summary(tmp_path, monkeypatch, capsys, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    capsys.readouterr()
    summary = _outer(src, out, frames, pins, receipt)
    captured = capsys.readouterr()
    assert captured.out == "" and "[size_mw] stage=outer end" in captured.err
    assert summary == {"stage": "outer", "model": "M0", "months": 1, "output_months": 1}
    mdir = out / "models" / "M0"
    body = receipts.load_receipt(mdir / "receipts" / "outer_summary.json")
    assert set(body["months"]) == {"2025-02"}  # the registered outer plan starts at 2024-07-01: the 2024 events are not in it
    month = body["months"]["2025-02"]
    assert month["output"] is True and month["label_cutoff"] == "2025-02-01"
    assert month["decisions_sha256"] == _sha(mdir / "months" / "2025-02.parquet")
    assert month["scored_sha256"] == _sha(mdir / "scored" / "2025-02.parquet")
    assert month["labels_sha256"] == _sha(mdir / "labels" / "2025-02.parquet")
    assert body["outer_period"] == "2025" and body["sources"]["size_mw_outer.py"] == _sha(Path(outer.__file__))
    assert body["inner_summary"] == receipts.load_receipt(mdir / "receipts" / "inner_summary.json")["content_hash"]
    assert body["report_inputs"] == receipts.load_receipt(mdir / "receipts" / "report_inputs_outer.json")["content_hash"]
    assert (mdir / "report_inputs" / "outer" / "legs_0000.parquet").is_file() and (mdir / "report_inputs" / "outer" / "taken_0000.parquet").is_file()
    legs = pd.read_parquet(mdir / "report_inputs" / "outer" / "legs_0000.parquet")
    assert len(legs) > 0 and (legs["variant"] == "primary").all() and (legs["constants_id"] == receipt["fill_model"]["constants_id"]).all()  # a model A store
    frozen = pd.read_parquet(mdir / "months" / "2025-02.parquet")
    assert list(frozen.columns[:len(FRONT)]) == FRONT and set(frozen["model_id"]) == {M0_ID} and set(frozen["book"]) == {"short_vol"}
    chunk, pos = _outer_chunk()
    scored = pd.read_parquet(mdir / "scored" / "2025-02.parquet")
    taken = scored[(scored["status"] == "taken") & (scored["width_arm"] == "1.0")]  # the P rule: k = 1 for every structure
    assert len(taken) >= 1 and set(taken["event_id"]) <= {"E3", "E4"}
    for rec in taken.to_dict("records"):
        traded = _traded(chunk, pos, str(rec["event_id"]), rec["structure"])
        debit, proceeds = _a_oracle(traded, chunk, "primary")
        assert rec["entry_cost"] == pytest.approx(debit, rel=1e-9, abs=1e-12)
        assert rec["exit_value"] == pytest.approx(proceeds, rel=1e-9, abs=1e-12)
        legs = [(float(chunk["strike"][leg["idx"]]), leg["side"] == "buy", float(leg["qty"])) for leg in traded]
        assert rec["entry_cost_mid"] == pytest.approx(sum(q * (1.0 if buy else -1.0) * _quote(k)[0] for k, buy, q in legs), rel=1e-9, abs=1e-12)
        assert rec["entry_cost_harsh"] == pytest.approx(sum(q * (_quote(k)[2] if buy else -_quote(k)[1]) for k, buy, q in legs), rel=1e-9, abs=1e-12)
    labelled = pd.read_parquet(mdir / "labels" / "2025-02.parquet")
    assert set(labelled["event_id"]) == {"E3", "E4"} and (labelled["abs_move"] == 4.0).all() and (labelled["crush"] == -10.0).all()
    assert (labelled["available_as_of_date"] == "2025-02-07").all()
    assert month["pool_rows"] == 2 and month["pool_ids"] == content_hash(["E1", "E2"]) and month["simulated_ids"] == content_hash(["E3", "E4"])
    inner_summary = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")
    assert body["stage"] == "outer" and body["model"] == "M0" and body["inputs_hash"] == inner_summary["inputs_hash"]
    assert body["fill_model"]["fill_model_id"] == "A"
    assert body["population_sha256"] == _sha(out / "population.parquet")
    assert body["population_receipt"] == receipts.load_receipt(out / "receipts" / "population.json")["content_hash"]
    assert body["outer_labels"] == content_hash([["E3", 4.0, -10.0, "2025-02-07"], ["E4", 4.0, -10.0, "2025-02-07"]])
    inputs_outer = receipts.load_receipt(mdir / "receipts" / "inputs_outer.json")
    assert inputs_outer["model"] == "M0" and inputs_outer["inner_summary"] == inner_summary["content_hash"] and inputs_outer["inputs_hash"] == body["inputs_hash"]
    frozen_taken = pd.read_parquet(mdir / "months" / "2025-02.parquet")
    frozen_taken = frozen_taken[(frozen_taken["status"] == "taken") & (frozen_taken["arm_or_rule"] == "1.0")]
    scored_taken = scored[(scored["status"] == "taken") & (scored["width_arm"] == "1.0")]
    assert set(zip(frozen_taken["event_id"].astype(str), frozen_taken["structure"])) == set(zip(scored_taken["event_id"].astype(str), scored_taken["structure"]))
    assert set(pd.read_parquet(mdir / "months" / "2025-02.parquet")["arm_or_rule"]) == {"1.0", "1.5", "E"}  # the frozen month holds every width arm of the narrow grid
    before = (mdir / "receipts" / "outer_summary.json").read_bytes()
    _outer(src, out, frames, pins, receipt)  # an equal rerun succeeds and replays the same bytes
    assert (mdir / "receipts" / "outer_summary.json").read_bytes() == before


def test_the_2025_pool_holds_only_the_rows_and_labels_before_its_cutoff(tmp_path, monkeypatch, m0, stubbed, pools):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    _outer(src, out, frames, pins, receipt)
    assert len(pools) == 1  # the 2025-02 month only: the outer plan window starts at 2024-07-01
    rows, printed = pools[0]  # C = 2025-02-01: the first entry is 2025-02-05, its session before is later than the month start
    assert sorted(rows.index.astype(str)) == ["E1", "E2"]
    assert sorted(printed.index.astype(str)) == ["E1", "E2"]  # E3 and E4 are dated and available after C


# ---- warm-up history ------------------------------------------------------------------

def test_a_2024_warm_up_month_is_history_only_and_the_gap_label_read_still_runs(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    real_window = base._window

    def _window_2024(stage, *args):
        # the outer plan now starts in 2024, so 2024-02 is warm-up history
        if stage == "outer":
            return ("2024-01-01", base.OUTER[1])
        return real_window(stage, *args)

    monkeypatch.setattr(base, "_window", _window_2024)
    windows, real_read = [], readers.read_labels

    def read_labels(fetch_, admitted, *, start=None, end=None, event_ids=None):
        windows.append((start, end))
        return real_read(fetch_, admitted, start=start, end=end, event_ids=event_ids)
    monkeypatch.setattr(readers, "read_labels", read_labels)
    summary = _outer(src, out, frames, pins, receipt)
    assert summary == {"stage": "outer", "model": "M0", "months": 2, "output_months": 1}
    mdir = out / "models" / "M0"
    body = receipts.load_receipt(mdir / "receipts" / "outer_summary.json")
    assert set(body["months"]) == {"2024-02", "2025-02"}
    warm = body["months"]["2024-02"]
    assert warm["output"] is False and warm["label_cutoff"] == "2024-02-01"
    assert not {"decisions_sha256", "scored_sha256", "labels_sha256"} & set(warm)
    assert not (mdir / "months" / "2024-02.parquet").exists()
    assert body["months"]["2025-02"]["output"] is True
    assert (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")) in windows  # the gap label read before 2025-02 still runs


# ---- R6 ordering ----------------------------------------------------------------------

def test_each_2025_label_read_comes_after_that_months_freeze_and_scored_file(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    mdir, seen, windows, real_fetch, real_read = out / "models" / "M0", [], [], src.fetch, readers.read_labels

    def fetch(columns, ids):
        if "abs_move" in columns and {"E3", "E4"} & set(ids):
            seen.append((mdir / "months" / "2025-02.parquet").exists() and (mdir / "scored" / "2025-02.parquet").exists())
        return real_fetch(columns, ids)

    def read_labels(fetch_, admitted, *, start=None, end=None, event_ids=None):
        windows.append((start, end))
        return real_read(fetch_, admitted, start=start, end=end, event_ids=event_ids)
    monkeypatch.setattr(readers, "read_labels", read_labels)
    _outer(dataclasses.replace(src, fetch=fetch), out, frames, pins, receipt)
    assert seen and all(seen)  # at least one E3/E4 label fetch, each after the freeze and the scored file
    assert (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")) in windows  # the gap read before the first output month ran too


def _with_march(frames_of):
    """``frames_of``'s listings plus AAA and BBB on E4's March 2025 entry and exit dates, under the 2025 expiry."""
    def frames():
        march = {(t, pd.Timestamp(d)): qt._listing(t, d, expiry=f_run.EXPIRY[2025], quotes=f_run.TIGHT)
                 for t in ("AAA", "BBB") for d in ("2025-03-05", "2025-03-08")}
        return {**frames_of(), **march}
    return frames


def test_two_2025_output_months_each_freeze_and_label_in_turn_with_their_own_pools(tmp_path, monkeypatch, request, stubbed, pools):
    """E4 moves to March 2025 (entry 2025-03-05, exit 2025-03-08, event 2025-03-06): the outer run has two output months."""
    plan = qt._plan(("E1", "AAA", "2024-02-05", "2024-02-08"), ("E2", "BBB", "2024-02-05", "2024-02-08"),
                    ("E3", "AAA", "2025-02-05", "2025-02-08"), ("E4", "BBB", "2025-03-05", "2025-03-08"))
    monkeypatch.setattr(f_run, "PLAN", plan)
    monkeypatch.setattr(f_run, "ADMITTED", readers.Admitted({"events": pd.DataFrame({"event_id": f_run.IDS, "event_date": plan["event_date"].to_numpy()}),
                                                             "excluded": {}}))
    monkeypatch.setattr(f_run, "LABELS", f_run.LABELS.assign(
        available_as_of_date=(plan["event_date"] + pd.Timedelta(days=1)).dt.date.astype(str).to_numpy()))
    monkeypatch.setattr(f_run, "_frames", _with_march(f_run._frames))
    m0 = request.getfixturevalue("m0")  # the M0 table reads PLAN when it is built: after the patch
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    mdir, seen, real_fetch = out / "models" / "M0", [], src.fetch

    def frozen():
        return {p: (mdir / "months" / f"{p}.parquet").exists() and (mdir / "scored" / f"{p}.parquet").exists() for p in ("2025-02", "2025-03")}

    def fetch(columns, ids):
        if "abs_move" in columns:
            seen.extend((eid, frozen()) for eid in sorted(set(ids) & {"E3", "E4"}))
        return real_fetch(columns, ids)
    summary = _outer(dataclasses.replace(src, fetch=fetch), out, frames, pins, receipt)
    assert summary == {"stage": "outer", "model": "M0", "months": 2, "output_months": 2}
    body = receipts.load_receipt(mdir / "receipts" / "outer_summary.json")
    assert set(body["months"]) == {"2025-02", "2025-03"}
    assert body["months"]["2025-02"]["label_cutoff"] == "2025-02-01" and body["months"]["2025-03"]["label_cutoff"] == "2025-03-01"
    for period in ("2025-02", "2025-03"):
        month = body["months"][period]
        assert month["output"] is True
        assert month["decisions_sha256"] == _sha(mdir / "months" / f"{period}.parquet")
        assert month["scored_sha256"] == _sha(mdir / "scored" / f"{period}.parquet")
        assert month["labels_sha256"] == _sha(mdir / "labels" / f"{period}.parquet")
    assert set(pd.read_parquet(mdir / "labels" / "2025-02.parquet")["event_id"]) == {"E3"}
    assert set(pd.read_parquet(mdir / "labels" / "2025-03.parquet")["event_id"]) == {"E4"}
    # R6 order: E3's label is read after the 2025-02 freeze and scored file, and before the 2025-03 month exists; E4's after 2025-03's.
    assert seen == [("E3", {"2025-02": True, "2025-03": False}), ("E4", {"2025-02": True, "2025-03": True})]
    assert len(pools) == 2  # the 2025-02 pool, then the 2025-03 pool
    rows, printed = pools[0]  # C = 2025-02-01
    assert sorted(rows.index.astype(str)) == ["E1", "E2"] and sorted(printed.index.astype(str)) == ["E1", "E2"]
    rows, printed = pools[1]  # C = 2025-03-01: E3 is dated and its label available before it; E4 is neither
    assert sorted(rows.index.astype(str)) == ["E1", "E2", "E3"] and sorted(printed.index.astype(str)) == ["E1", "E2", "E3"]


# ---- R2 and frozen months -------------------------------------------------------------

def test_a_late_failure_after_the_freeze_keeps_the_frozen_month_and_writes_no_summary(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    real_fetch = src.fetch

    def fetch(columns, ids):
        if "abs_move" in columns and {"E3", "E4"} & set(ids): raise RuntimeError("late failure")
        return real_fetch(columns, ids)
    with pytest.raises(RuntimeError):
        _outer(dataclasses.replace(src, fetch=fetch), out, frames, pins, receipt)
    mdir = out / "models" / "M0"
    assert (mdir / "months" / "2025-02.parquet").is_file()  # frozen before the failure: it stays, unbound
    assert not (mdir / "receipts" / "outer_summary.json").exists()


def test_a_planted_different_frozen_month_refuses_month_freeze_changed_and_keeps_its_bytes(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    _outer(src, out, frames, pins, receipt)
    mdir = out / "models" / "M0"
    (mdir / "receipts" / "outer_summary.json").unlink()  # a rerun reaches the freeze again
    planted = mdir / "months" / "2025-02.parquet"
    planted.write_bytes(b"a different month")
    before = planted.read_bytes()
    assert _refused("month_freeze_changed", lambda: _outer(src, out, frames, pins, receipt)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert planted.read_bytes() == before and not (mdir / "receipts" / "outer_summary.json").exists()


# ---- R1 refusals: each writes no outer file and reads no quote -------------------------

# periods differ from the block's names: windows_of refuses at the period-names check, before any outer-window rule
@pytest.mark.parametrize("periods", [None, [], "2025", [2025], ["2023H2"], ["2024"]],
                         ids=["none", "empty", "string", "int_item", "half_year_last", "wrong_year"])
def test_outer_periods_differ_from_the_block_names_refuse_windows_invalid(tmp_path, monkeypatch, m0, stubbed, periods):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    calls = []
    assert _refused("windows_invalid", lambda: _outer(src, out, frames, pins, {**receipt, "periods": periods}, calls=calls)).code == "INVALID_EXPERIMENT_SPEC"
    assert not out.exists() and calls == []


@pytest.mark.parametrize("model", ["bc", None])  # wrong case is unknown: "BC" is a real arm
def test_an_unknown_model_refuses_model_unknown_before_any_input(tmp_path, monkeypatch, m0, stubbed, model):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    calls = []
    assert _refused("model_unknown", lambda: _outer(src, out, frames, pins, receipt, model=model, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == [] and not (out / "models" / "M0" / "months").exists()
    _no_outer_writes(out)


def test_f_inputs_missing_refuses_before_any_quote_is_read(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    calls = []
    assert _refused("f_inputs_missing", lambda: _outer(src, out, frames, pins, receipt, calls=calls, f=False)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == []
    _no_outer_writes(out)


def test_a_missing_population_refuses_population_missing(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    calls = []
    assert _refused("population_missing", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert not (out / "models").exists() and calls == []


@pytest.mark.parametrize("column, value", [("pred_move", 7.5), ("pred_crush", -13.0)], ids=["pred_move", "pred_crush"])
def test_a_2025_forecast_changed_after_inner_refuses_population_changed(tmp_path, monkeypatch, m0, stubbed, column, value):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    m0.loc["E3", column] = value  # the 2025 forecast moves after prepare and inner: the inner cut would not see it
    calls = []
    assert _refused("population_changed", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == []
    _no_outer_writes(out)


def test_no_fill_model_selected_refuses_fill_model_missing_before_any_quote_is_read(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    monkeypatch.setattr(outer.select, "open_run", lambda *args, **kwargs: None)  # the spec selects no fill model
    calls = []
    assert _refused("fill_model_missing", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == []
    _no_outer_writes(out)


def test_a_spec_hash_changed_after_inner_refuses_population_changed_on_the_inputs(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)  # the loader's inputs hash binds spec_hash; the population does not
    calls = []
    exc = _refused("population_changed", lambda: _outer(src, out, frames, pins, {**receipt, "spec_hash": "OTHER"}, calls=calls))
    assert exc.code == "EXPERIMENT_IDENTITY_CONFLICT" and "M0 inputs differ" in str(exc)
    assert calls == []
    _no_outer_writes(out)


def test_a_prepare_without_an_inner_stage_refuses_inner_incomplete(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    calls = []
    assert _refused("inner_incomplete", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == [] and not (out / "models").exists()


def test_a_tampered_inner_summary_refuses_inner_incomplete(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    path = out / "models" / "M0" / "receipts" / "inner_summary.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"model": "M0"', '"model": "M9"', 1), encoding="utf-8")
    calls = []
    assert _refused("inner_incomplete", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == []
    _no_outer_writes(out)


def test_an_inner_run_under_another_variant_refuses_inner_incomplete(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    spread = sel.FInputs(pins, qt._reader(qt._base(frames), None), "snap-1", "spread050")
    inner.run(src, out, model="M0", f_inputs=spread, prereg=lambda: receipt)  # the inner ran under spread050
    calls = []
    assert _refused("inner_incomplete", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"  # the outer runs primary
    assert calls == []
    _no_outer_writes(out)


def _rewrite_inner(out, **changes):
    """A self-consistent inner_summary.json: its body with ``changes`` applied and its content_hash recomputed."""
    path = out / "models" / "M0" / "receipts" / "inner_summary.json"
    body = {k: v for k, v in receipts.load_receipt(path).items() if k != "content_hash"}
    path.unlink()  # write_receipt replays an existing receipt read-only, so the old file must go first
    receipts.write_receipt(path, {**body, **changes})


@pytest.mark.parametrize("changes", [{"stage": "outer"}, {"model": "BC"}, {"sources": {}}], ids=["stage_outer", "model_bc", "sources_empty"])
def test_a_self_consistent_inner_summary_of_another_stage_model_or_sources_refuses_inner_incomplete(tmp_path, monkeypatch, m0, stubbed, changes):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    _rewrite_inner(out, **changes)
    calls = []
    assert _refused("inner_incomplete", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == []
    _no_outer_writes(out)


def test_a_self_consistent_inner_summary_with_one_source_sha_changed_refuses_inner_incomplete(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    path = out / "models" / "M0" / "receipts" / "inner_summary.json"
    sources = receipts.load_receipt(path)["sources"]
    _rewrite_inner(out, sources={**sources, "size_mw_prepare.py": "0" * 64})
    calls = []
    assert _refused("inner_incomplete", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == []


def test_a_tampered_population_wins_over_a_missing_inner_summary(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    (out / "population.parquet").write_bytes(b"not the population")
    calls = []
    assert _refused("population_changed", lambda: _outer(src, out, frames, pins, receipt, calls=calls)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert calls == []


# ---- run.py outer gates ---------------------------------------------------------------

def _outer_argv(tmp_path, expected, *extra):
    argv = _argv(tmp_path, expected)
    argv[1] = "outer"
    return argv + list(extra)


def test_lowercase_bc_on_the_outer_stage_refuses_model_unknown_even_when_the_expected_file_is_absent(tmp_path, capsys, passed_guard):
    code = RUN_MODULE.main(_outer_argv(tmp_path, tmp_path / "missing.json", "--model", "bc"))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and refusal["reason"] == "model_unknown"


def test_run_py_outer_stage_reaches_the_outer_module_after_the_gates(tmp_path, capsys, passed_guard, factory, monkeypatch):
    reached = []
    monkeypatch.setattr(outer, "run", lambda src, out_dir, **kwargs: reached.append(kwargs) or {"stage": "outer"})
    code = RUN_MODULE.main(_outer_argv(tmp_path, _expected_file(tmp_path), "--model", "M0"))
    assert code == 0 and json.loads(capsys.readouterr().out) == {"stage": "outer"}
    assert reached and reached[0]["model"] == "M0" and reached[0]["f_inputs"] is None
