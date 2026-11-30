"""EXP-191 inner-stage tests (size_mw_inner, M0 at k = 1 under model A) and the run.py inner gates, on the synthetic world of the
F and A run tests. Synthetic only: tmp_path, no ledger, no data/.

Expected values are hand-written or computed in this file from the quotes and the fill formulas (through the A oracle of
test_size_width_a_run); nothing here calls the code under test to make an oracle."""
import hashlib
import json
import os

import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import size_mw_inner as inner, size_mw_prepare as prepare, size_mw_tuning, size_pnl_driver as base
from experiments import size_pnl_receipts as receipts
from experiments import size_width_f_select as sel
from experiments import size_width_f_store as fstore
from experiments import size_width_sweep
from experiments.fair_value_inputs import FairValueRefusal
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research.test_size_mw_prepare import RECEIPT, RUN_MODULE, _argv, _expected_file, factory, isolated, passed_guard  # noqa: F401
from tests.v2.research.test_size_width_a_run import _a_fill, _a_oracle, _constants
from tests.v2.research.test_size_width_f_run import PLAN, _frames, _quote, _setup, _traded, m0, stubbed  # noqa: F401


def _narrow(monkeypatch, ks=(1.0, 1.5)):
    """Narrow the width grid of the inner stage to ``ks`` (plus arm E): each full-grid inner stage costs about 30 s."""
    monkeypatch.setattr(size_mw_tuning, "new_sweep", lambda pricing: size_width_sweep.Sweep(ks=ks, pricing=pricing, ladder=True, choices=True))


@pytest.fixture(autouse=True)
def _narrow_grid(monkeypatch):
    _narrow(monkeypatch)


def _plan(*rows):
    return pd.DataFrame([{"event_id": e, "event_date": pd.Timestamp(d), "entry_date": pd.Timestamp(en)} for e, d, en in rows])


def _labels(rows):
    return pd.DataFrame({"abs_move": 4.0, "crush_pct_iv30": -10.0, "available": [a for _, a in rows]}, index=pd.Index([e for e, _ in rows], name="event_id"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _receipt(pins):
    return {**RECEIPT, "fill_model": _a_fill(pins)}


def _world(tmp_path, monkeypatch, m0):  # noqa: ARG001 (m0 supplies the M0 table the prepare stage reads)
    """The synthetic world with the model A constants written; nothing prepared yet."""
    frames, root, pins, src = _setup(tmp_path, monkeypatch)
    _constants(tmp_path, monkeypatch)
    return frames, pins, src, tmp_path / "out", _receipt(pins)


def _prepare(src, out, receipt):
    return prepare.run(src, out, prereg=lambda: receipt)


def _inner(src, out, frames, pins, receipt, *, model="M0", calls=None, f=True):
    f_inputs = sel.FInputs(pins, qt._reader(qt._base(frames), calls), "snap-1", "primary") if f else None
    return inner.run(src, out, model=model, f_inputs=f_inputs, prereg=lambda: receipt)


def _refused(reason, call):
    with pytest.raises((OpsError, Refusal, FairValueRefusal)) as caught:
        call()
    exc = caught.value
    assert (exc.problem.details if isinstance(exc, OpsError) else exc.details)["reason"] == reason
    return exc


def _chunk_2024():
    chunk = qt._chunk(_frames(), PLAN[PLAN["event_date"].dt.year == 2024])
    return chunk, {str(e): i for i, e in enumerate(chunk["event_id"])}


# ---- label_cutoff and the R6 pool -----------------------------------------------------

@pytest.mark.parametrize("rows, month, expect", [
    ([("A", "2024-02-06", "2024-02-05")], "2024-02", "2024-02-01"),  # the month start is earlier than the session before 02-05
    ([("A", "2024-01-03", "2024-01-02")], "2024-01", "2023-12-29"),  # 01-01 is a holiday: the session before 01-02 is 12-29
    ([("A", "2024-07-02", "2024-06-28"), ("B", "2024-07-09", "2024-07-08")], "2024-07", "2024-06-27"),  # first entry is the whole-plan minimum
    ([("A", "2024-01-17", "2024-01-16")], "2024-01", "2024-01-01"),  # an entry after a holiday: the month start is earlier
    ([("A", "2025-01-03", "2025-01-02")], "2025-01", "2024-12-31"),  # 01-01 is skipped: the session before 01-02 is 12-31
])
def test_label_cutoff_hand_cases(rows, month, expect):
    assert inner.label_cutoff(_plan(*rows), pd.Period(month, "M")) == pd.Timestamp(expect)


def test_r6_the_pool_keeps_only_rows_and_labels_dated_before_the_cutoff():
    plan = _plan(("E1", "2024-02-06", "2024-02-05"))  # C = 2024-02-01
    table = pd.DataFrame({"event_date": pd.to_datetime(["2024-01-31", "2024-02-01"]), "pred_move": 6.0, "pred_crush": -12.0}, index=pd.Index(["T1", "T2"], name="event_id"))
    labels = _labels([("L1", "2024-01-31"), ("L2", "2024-02-01"), ("L3", "2024-02-02")])
    cutoff, rows, printed = inner.pool_inputs(table, labels, plan, pd.Period("2024-02", "M"))
    assert cutoff == pd.Timestamp("2024-02-01")
    assert list(rows.index) == ["T1"] and list(printed.index) == ["L1"]


def test_r6_a_cutoff_before_the_month_start_excludes_its_own_day():
    plan = _plan(("E1", "2024-02-02", "2024-01-31"))  # first entry 01-31: C = the session before it, 2024-01-30
    table = pd.DataFrame({"event_date": pd.to_datetime(["2024-01-29", "2024-01-30"]), "pred_move": 6.0, "pred_crush": -12.0}, index=pd.Index(["T1", "T2"], name="event_id"))
    labels = _labels([("L1", "2024-01-29"), ("L2", "2024-01-30")])
    cutoff, rows, printed = inner.pool_inputs(table, labels, plan, pd.Period("2024-02", "M"))
    assert cutoff == pd.Timestamp("2024-01-30")
    assert list(rows.index) == ["T1", "T2"]  # table rows are cut at the month start, not at C
    assert list(printed.index) == ["L1"]  # labels are cut at C


# ---- the happy run --------------------------------------------------------------------

def test_the_happy_run_writes_the_month_files_and_a_bound_summary(tmp_path, monkeypatch, capsys, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    pools = []
    monkeypatch.setattr(inner, "build_pool", lambda rows, labels, **kw: pools.append((rows.copy(), labels.copy())))
    capsys.readouterr()
    summary = _inner(src, out, frames, pins, receipt)
    captured = capsys.readouterr()
    assert captured.out == "" and "C=2024-02-01" in captured.err
    assert summary == {"stage": "inner", "model": "M0", "months": 1, "output_months": 1}
    mdir = out / "models" / "M0"
    body = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")
    assert set(body["months"]) == {"2024-02"}
    month = body["months"]["2024-02"]
    assert month["label_cutoff"] == "2024-02-01" and month["output"] is True
    assert month["scored_sha256"] == _sha(mdir / "scored" / "2024-02.parquet")
    assert month["labels_sha256"] == _sha(mdir / "labels" / "2024-02.parquet")
    assert body["population_sha256"] == _sha(out / "population.parquet")
    assert len(pools) == 1 and len(pools[0][0]) == 0 and len(pools[0][1]) == 0  # E1 and E2 are dated 2024-02-06, after the cutoff: no M0 row before it; every fixture label is available after C
    inputs = receipts.load_receipt(mdir / "receipts" / "inputs_inner.json")
    assert inputs["fill_model"]["fill_model_id"] == "A" and inputs["fill_model"]["variant"] == "primary"
    scored = pd.read_parquet(mdir / "scored" / "2024-02.parquet")
    assert set(scored[scored["width_arm"] == "1.0"]["k"]) == {1.0} and set(scored["event_id"]) <= {"E1", "E2"}
    assert (scored["f_M0"] == 6.0).all() and (scored["implied_move"] == 5.0).all() and (scored["mcap_usd"] == 2e10).all()
    taken = scored[(scored["status"] == "taken") & (scored["width_arm"] == "1.0")]  # the P rule: k = 1 for every structure
    assert len(taken) >= 1
    chunk, pos = _chunk_2024()
    for rec in taken.to_dict("records"):
        traded = _traded(chunk, pos, str(rec["event_id"]), rec["structure"])
        debit, proceeds = _a_oracle(traded, chunk, "primary")
        assert rec["entry_cost"] == pytest.approx(debit, rel=1e-9, abs=1e-12)
        assert rec["exit_value"] == pytest.approx(proceeds, rel=1e-9, abs=1e-12)
        legs = [(float(chunk["strike"][leg["idx"]]), leg["side"] == "buy", float(leg["qty"])) for leg in traded]
        assert rec["entry_cost_mid"] == pytest.approx(sum(q * (1.0 if buy else -1.0) * _quote(k)[0] for k, buy, q in legs), rel=1e-9, abs=1e-12)
        assert rec["entry_cost_harsh"] == pytest.approx(sum(q * (_quote(k)[2] if buy else -_quote(k)[1]) for k, buy, q in legs), rel=1e-9, abs=1e-12)
    assert (mdir / "report_inputs" / "inner" / "legs_0000.parquet").is_file()
    assert (mdir / "report_inputs" / "inner" / "taken_0000.parquet").is_file()
    labelled = pd.read_parquet(mdir / "labels" / "2024-02.parquet")
    assert set(labelled["event_id"]) == {"E1", "E2"} and (labelled["abs_move"] == 4.0).all() and (labelled["crush"] == -10.0).all()
    before = (mdir / "receipts" / "inner_summary.json").read_bytes()
    _inner(src, out, frames, pins, receipt)  # an equal rerun succeeds and replays the same bytes
    assert (mdir / "receipts" / "inner_summary.json").read_bytes() == before


def test_the_inner_run_walks_the_ladder_once(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)  # _setup has patched the ladder by now
    _prepare(src, out, receipt)
    ladder, calls = base.ladder.ladder_chunks, []

    def counted(*args, **kwargs):
        calls.append(args)
        return ladder(*args, **kwargs)
    monkeypatch.setattr(base.ladder, "ladder_chunks", counted)
    _inner(src, out, frames, pins, receipt)
    assert len(calls) == 1  # the months are materialised once, not built twice


# ---- refusals: each leaves no models/ directory and reads no quote ---------------------

@pytest.mark.parametrize("model", ["bc", None])  # wrong case is unknown: "BC" is a real arm
def test_an_unknown_model_refuses_before_any_input(tmp_path, monkeypatch, m0, stubbed, model):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    calls = []
    assert _refused("model_unknown", lambda: _inner(src, out, frames, pins, receipt, model=model, calls=calls, f=False)).code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert not out.exists() and calls == []


def test_f_inputs_missing_refuses_before_the_population_is_read(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    calls = []
    _refused("f_inputs_missing", lambda: _inner(src, out, frames, pins, receipt, calls=calls, f=False))
    assert not out.exists() and calls == []


def test_a_missing_population_refuses_population_missing(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    calls = []
    _refused("population_missing", lambda: _inner(src, out, frames, pins, receipt, calls=calls))
    assert not (out / "models").exists() and calls == []


def test_a_source_file_missing_from_the_directory_refuses_population_changed(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)  # population.json names the real source files and bias_ratio.json's hash
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(inner, "HERE", empty)  # so every named source is missing
    calls = []
    _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, calls=calls))
    assert not (out / "models").exists() and calls == []


def _tamper_parquet(out, receipt, m0):  # noqa: ARG001
    (out / "population.parquet").write_bytes(b"not the population")
    return receipt


def _tamper_json(out, receipt, m0):  # noqa: ARG001
    path = out / "receipts" / "population.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"events": 4', '"events": 5'), encoding="utf-8")
    return receipt


def _other_fill(out, receipt, m0):  # noqa: ARG001
    return {**receipt, "fill_model": {**receipt["fill_model"], "note": "a different fill model"}}


def _moved_forecast(out, receipt, m0):  # noqa: ARG001
    m0.loc["E2", "pred_move"] = 6.5  # the M0 forecast changes after prepare
    return receipt


def _no_sources(out, receipt, m0):  # noqa: ARG001
    """A self-consistent population.json that lacks the "sources" key."""
    path = out / "receipts" / "population.json"
    body = {k: v for k, v in receipts.load_receipt(path).items() if k not in ("sources", "content_hash")}
    path.unlink()  # write_receipt replays an existing receipt read-only, so the old file must go first
    receipts.write_receipt(path, body)
    return receipt


def _with_sources(out, sources):
    """A self-consistent population.json whose "sources" is ``sources``; the rest is kept."""
    path = out / "receipts" / "population.json"
    body = {k: v for k, v in receipts.load_receipt(path).items() if k not in ("sources", "content_hash")}
    path.unlink()  # write_receipt replays an existing receipt read-only, so the old file must go first
    receipts.write_receipt(path, {**body, "sources": sources})


def _empty_sources(out, receipt, m0):  # noqa: ARG001
    _with_sources(out, {})
    return receipt


def _one_source_removed(out, receipt, m0):  # noqa: ARG001
    sources = receipts.load_receipt(out / "receipts" / "population.json")["sources"]
    _with_sources(out, {name: sha for name, sha in sources.items() if name != "size_pnl_driver.py"})
    return receipt


@pytest.mark.parametrize("mutate", [_tamper_parquet, _tamper_json, _other_fill, _moved_forecast, _no_sources, _empty_sources, _one_source_removed],
                         ids=["parquet_bytes", "json_edited", "fill_model_differs", "forecast_changed", "sources_key_missing", "sources_empty", "source_entry_removed"])
def test_a_changed_population_or_forecast_refuses_population_changed(tmp_path, monkeypatch, m0, stubbed, mutate):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    changed = mutate(out, receipt, m0)
    calls = []
    _refused("population_changed", lambda: _inner(src, out, frames, pins, changed, calls=calls))
    assert not (out / "models").exists() and calls == []


def test_an_oversized_population_parquet_refuses_population_changed_before_it_is_read(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)  # after prepare, so only the inner size check sees the lowered cap
    monkeypatch.setattr(inner.decisions, "MAX_DECISIONS_BYTES", 1)
    calls = []
    exc = _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, calls=calls))
    assert "MAX_DECISIONS_BYTES" in str(exc)  # the size check fired, not a later hash or parse
    assert not (out / "models").exists() and calls == []


def _rebind_population(out, parquet):
    """Point population.json at ``parquet``'s bytes: a self-consistent receipt, with the sources and fill model kept."""
    path = out / "receipts" / "population.json"
    body = {k: v for k, v in receipts.load_receipt(path).items() if k != "content_hash"}
    body["population_sha256"] = _sha(parquet)
    path.unlink()  # write_receipt replays an existing receipt read-only, so the old file must go first
    receipts.write_receipt(path, body)


def test_a_population_parquet_replaced_by_a_symlink_refuses_population_changed(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    copy = tmp_path / "copy.parquet"
    copy.write_bytes((out / "population.parquet").read_bytes())  # byte-identical to the prepared file
    (out / "population.parquet").unlink()
    (out / "population.parquet").symlink_to(copy)
    calls = []
    _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, calls=calls))
    assert not (out / "models").exists() and calls == []


def test_a_population_parquet_replaced_by_a_fifo_is_refused_as_missing_without_hanging(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    (out / "population.parquet").unlink()
    os.mkfifo(out / "population.parquet")  # an open for read would block; is_file() refuses it first
    calls = []
    _refused("population_missing", lambda: _inner(src, out, frames, pins, receipt, calls=calls))
    assert not (out / "models").exists() and calls == []


def test_a_parquet_that_does_not_match_its_sha_is_never_parsed(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    other = tmp_path / "other.parquet"
    pd.DataFrame({"event_id": ["E1"], "event_date": pd.Timestamp("2024-02-06"), "f_M0": 6.0, "pred_crush": -12.0}).to_parquet(other)
    (out / "population.parquet").write_bytes(other.read_bytes())  # a different, valid parquet

    def no_footer_read(*args, **kwargs):
        raise AssertionError("the parquet was parsed before its sha256 was bound")
    monkeypatch.setattr(inner.pq, "read_metadata", no_footer_read)
    calls = []
    _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, calls=calls))
    assert not (out / "models").exists() and calls == []


def test_a_parquet_with_more_rows_than_the_plan_is_refused_before_it_is_decoded(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    more = tmp_path / "more.parquet"
    pd.DataFrame({"event_id": [f"X{i}" for i in range(len(PLAN) + 1)], "event_date": pd.Timestamp("2024-02-06"), "f_M0": 6.0, "pred_crush": -12.0}).to_parquet(more)
    (out / "population.parquet").write_bytes(more.read_bytes())
    _rebind_population(out, more)  # population.json is self-consistent with the longer file

    def no_decode(*args, **kwargs):
        raise AssertionError("the table was decoded")
    monkeypatch.setattr(inner.pd, "read_parquet", no_decode)
    calls = []
    exc = _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, calls=calls))
    assert "rows" in str(exc)
    assert not (out / "models").exists() and calls == []


# ---- the late failure -----------------------------------------------------------------

def test_a_late_failure_leaves_no_inner_summary(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)

    def boom(*args, **kwargs):
        raise RuntimeError("late failure")
    monkeypatch.setattr(fstore.Store, "close", boom)
    with pytest.raises(RuntimeError):
        _inner(src, out, frames, pins, receipt)
    assert not (out / "models" / "M0" / "receipts" / "inner_summary.json").exists()


# ---- run.py inner gates ---------------------------------------------------------------

def _inner_argv(tmp_path, expected, *extra):
    argv = _argv(tmp_path, expected)
    argv[1] = "inner"
    return argv + list(extra)


def test_lowercase_bc_refuses_model_unknown_even_when_the_expected_file_is_absent(tmp_path, capsys, passed_guard):
    code = RUN_MODULE.main(_inner_argv(tmp_path, tmp_path / "missing.json", "--model", "bc"))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and refusal["reason"] == "model_unknown"


def test_f_pins_without_f_quotes_refuses_f_inputs_incomplete(tmp_path, capsys, passed_guard, factory):
    pins = tmp_path / "pins.json"
    pins.write_text("{}", encoding="utf-8")
    code = RUN_MODULE.main(_inner_argv(tmp_path, _expected_file(tmp_path), "--model", "M0", "--f-pins", str(pins)))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "f_inputs_incomplete"


@pytest.mark.parametrize("extra", [["--model", "M0"], ["--f-pins", "x.json"], ["--f-quotes", "m:f"], ["--fill-variant", "primary"]])
def test_an_inner_only_flag_on_prepare_refuses_before_the_expected_file_is_read(tmp_path, capsys, passed_guard, extra):
    code = RUN_MODULE.main(_argv(tmp_path, tmp_path / "missing.json") + extra)  # argv[1] stays "prepare"
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "inner_only_flags"
    assert not (tmp_path / "out").exists()
