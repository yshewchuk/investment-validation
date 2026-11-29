"""EXP-189 widening W3a: the windowed INNER stage on a SHIFTED window (data 2019-01-01, emit 2019-07-01, inner end 2021-01-01,
outer year 2021), entirely outside the registered 2023-2025 window. Fixtures are reused by import; every expected value is a
literal, a hand count, or a list written out here, never a call into the code under test."""
import copy
import json
import logging
import types

import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import experiment_windows as xw
from experiments import fair_value_inputs as fvi
from experiments import size_pnl_readers as readers
from experiments import size_pnl_receipts as receipts
from experiments import size_width_band as band
from experiments import size_width_driver as driver
from experiments import size_width_errmodel as errmodel
from experiments import size_width_f_quotes as wf
from experiments import size_width_f_select as sel
from experiments import size_width_f_store as st
from experiments import size_width_fake as fake
from experiments import size_width_flex as flex
from experiments import size_width_prereg
from experiments import size_width_pricing as seam
from experiments import size_width_sweep as sweep_mod
from experiments import size_width_tuning as tuning
from experiments.size_pnl_shortvol import NAMES, Refusal
from experiments.size_width_sizing import GRID
from experiments.size_width_sweep import Sweep
from tests.v2.research import test_size_pnl_driver as pnl
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as fr
from tests.v2.research import test_size_width_run as runmod
from tests.v2.research.test_size_width_driver import pricing, taking  # noqa: F401 (fixtures: every event declined; or every event taken at width 5.0)
from tests.v2.research.test_size_width_f_run import m0, stubbed  # noqa: F401 (fixtures: the F world's M0 table and stubs)
from tests.v2.research.test_size_width_f_store import Stub

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
OK = lambda: {"spec_hash": "SPEC", "spec_hash_checked": True}  # noqa: E731
SHIFTED = {"data_start": "2019-01-01", "emit_from": "2019-07-01", "inner_end": "2021-01-01", "outer_year": 2021,
           "periods": [{"name": "2019H2", "start": "2019-07-01", "end": "2020-01-01"},
                       {"name": "2020", "start": "2020-01-01", "end": "2021-01-01"},
                       {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}]}
SHIFTED_W = xw.parse_windows({"windows": SHIFTED})
REG_BLOCK = {"data_start": "2023-01-01", "emit_from": "2023-07-01", "inner_end": "2025-01-01", "outer_year": 2025,
             "periods": [{"name": "2023H2", "start": "2023-07-01", "end": "2024-01-01"},
                         {"name": "2024", "start": "2024-01-01", "end": "2025-01-01"},
                         {"name": "2025", "start": "2025-01-01", "end": "2026-01-01"}]}
GOOD_FAKE = {"L": 1.0, "b": 0.8, "s": 0.2, "mean_log_y": 1.0, "n": 300}
# the shifted world: two events, E1 in the burn-in (before 2019-07-01), E2 emitted; E3 and E4 would be 2021 (outer)
EVENTS = {"E1": "2019-06-10", "E2": "2020-08-07"}
IDS = list(EVENTS)
DATES = pd.to_datetime(list(EVENTS.values()))
ADMITTED = readers.Admitted({"events": pd.DataFrame({"event_id": IDS, "event_date": DATES}), "excluded": {}})
PLAN_FRAME = pd.DataFrame({"event_id": IDS, "ticker": "T", "event_date": DATES, "session": "AMC",
                           "entry_date": DATES - pd.Timedelta(days=1), "exit_date": DATES + pd.Timedelta(days=1)})
BASE = pd.DataFrame([{"event_id": e, "pred_abs_move": 5.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1, "abs_move": 4.0,
                      "crush_pct_iv30": -10.0, "available_as_of_date": (pd.Timestamp(d) + pd.Timedelta(days=1)).date().isoformat()}
                     for e, d in EVENTS.items()])
# the two-row plan of the F-pin oracle: entry and exit dates written out
PIN_PLAN = pd.DataFrame({"entry_date": pd.to_datetime(["2019-12-31", "2020-03-05"]), "exit_date": pd.to_datetime(["2020-01-02", "2020-03-06"])})
PIN_PATHS = ["quotes/year=2019/month=12.parquet", "quotes/year=2020/month=01.parquet", "quotes/year=2020/month=03.parquet",
             "rates/year=2019/month=12.parquet", "rates/year=2020/month=01.parquet", "rates/year=2020/month=02.parquet",
             "rates/year=2020/month=03.parquet"]
NEEDED = ["quotes/year=2024/month=02.parquet", "quotes/year=2024/month=03.parquet", "rates/year=2024/month=01.parquet",
          "rates/year=2024/month=02.parquet"]


@pytest.fixture(autouse=True)
def bounded(monkeypatch):
    monkeypatch.setenv("BOUNDED_RUN_NESTED", "1")


@pytest.fixture
def shifted_spec(monkeypatch):
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": copy.deepcopy(SHIFTED)}, "SPEC"))


@pytest.fixture
def registered_spec(monkeypatch):
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": copy.deepcopy(REG_BLOCK)}, "SPEC"))


@pytest.fixture
def shifted_m0(monkeypatch):
    table = pd.DataFrame({"event_date": DATES, "pred_move": 5.0, "pred_crush": -12.0}, index=pd.Index(IDS, name="event_id"))

    def tables(bound, roster, admitted, production, **kw):
        key = next(m["model_id"] for m in roster["models"] if "M0" in m["roles"])
        return {key: {"status": "ready", "table": table, "binding": {"model": "M0"}}}
    monkeypatch.setattr(readers, "model_tables", tables)


@pytest.fixture
def probe(monkeypatch, pricing):
    """Records every build_pool floor (the inner run's pools and the anchor's) and every label read window; both are otherwise real."""
    seen = types.SimpleNamespace(floors=[], reads=[])
    real_read = readers.read_labels

    def pool(table, labels, **kw):
        seen.floors.append(kw.get("floor"))
        return None

    def labels(fetch, admitted, **kw):
        seen.reads.append((kw["start"], kw["end"]))
        return real_read(fetch, admitted, **kw)
    monkeypatch.setattr(driver, "build_pool", pool)
    monkeypatch.setattr(fake, "build_pool", pool)
    monkeypatch.setattr(readers, "read_labels", labels)
    return seen


def _shifted_sources():
    return pnl.sources(admitted=ADMITTED, fetch=lambda columns, ids: BASE[BASE["event_id"].isin(list(ids))], plan_frame=PLAN_FRAME)


def _touching(touched):
    """The sources of a refusal test: every source function records its call, so an empty list proves none ran."""
    return pnl.sources(read=lambda slot: touched.append("read"), admit=lambda ids: touched.append("admit"),
                       fetch=lambda columns, ids: touched.append("fetch"), facts=lambda ids: touched.append("facts"),
                       load_index=lambda keys: touched.append("load_index"))


# ---- 1. labels --------------------------------------------------------------------

def test_the_labels_of_the_registered_and_the_shifted_blocks_are_literal():
    assert sweep_mod.tuning_label(xw.REGISTERED) == "2023H2-2024"
    assert sweep_mod.pooled_label(xw.REGISTERED) == "2023-24"
    assert sweep_mod.inner_names(xw.REGISTERED) == ["2023H2", "2024"]
    assert sweep_mod.tuning_label(SHIFTED_W) == "2019H2-2020"
    assert sweep_mod.pooled_label(SHIFTED_W) == "2019-20"
    assert sweep_mod.inner_names(SHIFTED_W) == ["2019H2", "2020"]
    assert sweep_mod.inner_span(SHIFTED_W) == (pd.Timestamp("2019-07-01"), pd.Timestamp("2021-01-01"))


# ---- 2. the real inner stage, end to end, on the shifted block ---------------------

def test_the_shifted_inner_run_writes_the_shifted_block_and_labels_every_output_end_to_end(
        tmp_path, capsys, monkeypatch, shifted_spec, shifted_m0, pricing, probe):
    pnl.use_chunks(monkeypatch, [("2019Q2", pnl.chunk("E1")), ("2020Q3", pnl.chunk("E2"))])
    out = tmp_path / "out"
    summary = driver.run(_shifted_sources(), "inner", out, event_ids=IDS, prereg=OK)
    assert summary["c_status"] == "smoke_no_fake" and summary["months"] == 2
    assert "window data_start=2019-01-01 emit_from=2019-07-01 inner_end=2021-01-01 outer_year=2021 periods=2019H2,2020,2021" in capsys.readouterr().err
    receipts_dir = out / "receipts"
    assert receipts.load_receipt(receipts_dir / "inputs_inner.json")["windows"] == SHIFTED
    inner = receipts.load_receipt(receipts_dir / "inner_summary.json")
    assert inner["smoke"] is True and inner["c_status"] == "smoke_no_fake"
    for label in ("production", "A", "B", "D", "E"):
        assert set(inner["results"][label]) == {"2019H2", "2020"}
        assert set(inner["stats"][label]) == {"2019H2", "2020"}
    used = {row["window"] for key in ("quantiles", "buckets", "declines") for row in inner["t8"][key]}
    assert used == {"2019-20"}
    assert receipts.load_receipt(receipts_dir / "tuning_band.json")["window"] == "2019H2-2020"
    for arm in "ABDE":
        assert receipts.load_receipt(receipts_dir / f"tuning_{arm}.json")["window"] == "2019H2-2020"
    assert sorted(p.name for p in (out / "e_choices").glob("*.parquet")) == ["2020-08.parquet"]  # the burn-in month writes nothing
    assert set(probe.reads) == {("2019-01-01", "2021-01-01")} and len(probe.reads) >= 1
    assert probe.floors and all(f == pd.Timestamp("2019-01-01") for f in probe.floors)


# ---- 3. tuning, fake and calibration on the shifted block -------------------------

def test_run_inner_on_the_shifted_block_labels_each_tuning_receipt_and_result(tmp_path):
    res = tuning.run_inner(Sweep(), tmp_path, "h1", SHIFTED_W)
    for arm in "ABDE":
        assert receipts.load_receipt(tmp_path / "receipts" / f"tuning_{arm}.json")["window"] == "2019H2-2020"
    assert set(res["results"]) == {"production", "A", "B", "D", "E"}
    assert all(set(periods) == {"2019H2", "2020"} for periods in res["results"].values())
    for arm in "ABD":
        assert tuning.frozen(tmp_path, arm, "h1", SHIFTED_W) == {n: 1.0 for n in NAMES}
    assert tuning.frozen(tmp_path, "E", "h1", SHIFTED_W) == {n: "E" for n in NAMES}
    with pytest.raises(Refusal) as caught:
        tuning.frozen(tmp_path, "A", "h1")
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details["reason"] == "tuning_receipt_changed"
    assert str(caught.value) == "tuning receipt A does not match EXP-189 arm A on the inner window"


def test_calibration_fits_only_the_rows_dated_in_the_shifted_inner_window(monkeypatch):
    ids = ["A", "B", "C", "D"]  # dates 2019-06-30 (out), 2019-07-01 (in), 2020-12-31 (in), 2021-01-01 (out)
    table = pd.DataFrame({"event_date": pd.to_datetime(["2019-06-30", "2019-07-01", "2020-12-31", "2021-01-01"]),
                          "pred_move": [4.0, 5.0, 6.0, 7.0]}, index=pd.Index(ids, name="event_id"))
    labels = pd.DataFrame({"abs_move": [3.0, 4.0, 5.0, 6.0]}, index=pd.Index(ids, name="event_id"))
    seen = {}

    def spy(model, pred, label, z):
        seen.update(pred=list(pred), label=list(label), z=z.shape)
        return {"ok": True}
    monkeypatch.setattr(errmodel, "calibrate", spy)
    assert fake.calibration(GOOD_FAKE, table, labels, 2, windows=SHIFTED_W) == {"ok": True}
    assert len(seen["pred"]) == 2 and seen["pred"] == [5.0, 6.0] and seen["label"] == [4.0, 5.0] and seen["z"] == (2, 2)


def test_run_fake_writes_the_shifted_window_label_into_tuning_c(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "FAKE_SIM_DRAWS", 200)
    seen = {"cal": [], "draws": []}

    def cal_stub(*a, **k):
        seen["cal"].append((a, k))
        return {"ok": True, "rmse_rel": 0.0, "mae_rel": 0.0}

    def draw_stub(*a, **k):
        seen["draws"].append(k)
        return {n: {k2: {"ret": 0.01, "se": 0.0, "trades": 150} for k2 in GRID} for n in NAMES}
    monkeypatch.setattr(fake, "calibration", cal_stub)
    monkeypatch.setattr(fake, "run_draw", draw_stub)
    res = fake.run_fake([("chunk", None, True)], None, None, GOOD_FAKE, {}, tmp_path, "h1", n=20, draws=200, windows=SHIFTED_W)
    assert res["status"] == "ok"
    # run_fake passes windows to calibration positionally (the fifth argument) and to each run_draw by keyword
    assert len(seen["cal"]) == 1
    cal_args, cal_kwargs = seen["cal"][0]
    assert len(cal_args) == 5 and cal_args[4] == SHIFTED_W and cal_kwargs == {}
    assert len(seen["draws"]) == 20 and all(k["windows"] == SHIFTED_W for k in seen["draws"])
    assert receipts.load_receipt(tmp_path / "receipts" / "tuning_C.json")["window"] == "2019H2-2020"


# ---- 4. outer refusal ------------------------------------------------------------

def test_the_outer_stage_refuses_shifted_windows_before_any_source_call_and_writes_nothing(tmp_path, monkeypatch, shifted_spec, capsys):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)  # the spec refusal comes before the bounded check
    touched, out = [], tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        driver.run(_touching(touched), "outer", out, prereg=OK)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "outer_windows_unsupported"
    assert caught.value.problem.message == "the outer stage covers the registered windows only until its widening lands"
    assert touched == [] and not out.exists()
    assert "outer_windows_unsupported" in capsys.readouterr().err


# ---- 5. spec refusals -------------------------------------------------------------

def test_an_old_shape_windows_block_refuses_windows_invalid_before_any_source_call(tmp_path, monkeypatch):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": {"inner_years": [2023, 2024], "outer_year": 2025}}, "SPEC"))
    touched, out = [], tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        driver.run(_touching(touched), "inner", out, prereg=OK)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"
    assert caught.value.problem.message == "windows invalid: rule 1: windows must have exactly data_start, emit_from, inner_end, outer_year, periods"
    assert touched == [] and not out.exists()


def test_a_spec_hash_that_differs_from_the_receipt_refuses_spec_not_preregistered(tmp_path, monkeypatch):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": copy.deepcopy(SHIFTED)}, "OTHER"))
    touched, out = [], tmp_path / "out"
    with pytest.raises(Refusal) as caught:
        driver.run(_touching(touched), "inner", out, prereg=OK)
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "spec_not_preregistered"
    assert str(caught.value) == "the spec differs from the preregistered one"
    assert touched == [] and not out.exists()


# ---- 6. F pins: the table paths of a hand-written plan, and the refusal before any read -----

def test_require_pins_lists_the_quote_and_rate_paths_of_a_two_row_plan_sorted():
    assert wf.require_pins(PIN_PLAN, {p: "sha" for p in PIN_PATHS}) == PIN_PATHS


def test_require_pins_without_any_2019_pin_refuses_table_absent_with_one_warning_record(caplog):
    caplog.set_level(logging.WARNING, logger="size_width_f_quotes")
    pinned = {p: "sha" for p in PIN_PATHS if "year=2019" not in p}
    with pytest.raises(fvi.FairValueRefusal) as caught:
        wf.require_pins(PIN_PLAN, pinned)
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details["reason"] == "table_absent" and caught.value.details["years"] == [2019]
    assert str(caught.value) == "EXPERIMENT_IDENTITY_CONFLICT table_absent: no F pin for tables the stage plan needs"
    assert caught.value.details["paths"] == ["quotes/year=2019/month=12.parquet", "rates/year=2019/month=12.parquet"]
    records = [r for r in caplog.records if r.name == "size_width_f_quotes" and r.levelno == logging.WARNING]
    assert [r.getMessage() for r in records] == ["[f_pins] refused: reason=table_absent years=[2019] missing=2"]


def test_an_f_inner_run_missing_its_2024_pins_refuses_in_require_pins_before_any_read_or_write(
        tmp_path, monkeypatch, registered_spec, m0, stubbed, caplog):
    caplog.set_level(logging.WARNING, logger="size_width_f_quotes")
    frames, root, pins, src = fr._setup(tmp_path, monkeypatch)
    dropped = {**pins, "files": {p: s for p, s in pins["files"].items() if "year=2024" not in p}}
    calls, out = [], tmp_path / "out"
    reader = qt._reader(qt._base(frames), calls)  # records every call; a refused run makes none
    with pytest.raises(fvi.FairValueRefusal) as caught:
        fr._f_run(src, out, "inner", fr._fill(pins), sel.FInputs(dropped, reader, "snap-1"))
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details["reason"] == "table_absent" and caught.value.details["years"] == [2024]
    assert str(caught.value) == "EXPERIMENT_IDENTITY_CONFLICT table_absent: no F pin for tables the stage plan needs"
    assert caught.value.details["paths"] == ["quotes/year=2024/month=02.parquet", "rates/year=2024/month=01.parquet",
                                             "rates/year=2024/month=02.parquet"]
    assert calls == [] and not out.exists()
    assert "[f_pins] refused: reason=table_absent years=[2024] missing=3" in [r.getMessage() for r in caplog.records if r.name == "size_width_f_quotes"]


# ---- 7. F store counts on the shifted block ------------------------------------------

def _rows(*rows):
    return pd.DataFrame(list(rows), columns=["event_id", "event_date", "reason"])


def test_count_sweep_on_the_shifted_block_counts_candidates_by_hand_for_2019_and_2020_only(tmp_path):
    sweep = types.SimpleNamespace(
        names=("CND-PS",), ks=(1.0, 1.5),
        scored={("CND-PS", 1.0): [_rows(("a1", "2019-06-15", "scored"), ("a2", "2019-09-10", "scored"), ("a3", "2020-03-01", "scored"),
                                        ("a4", "2020-07-20", "scored"), ("a5", "2021-02-01", "scored"))],
                ("CND-PS", 1.5): [_rows(("a3", "2020-03-01", "scored"), ("a4", "2020-07-20", "scored"))]},
        declined_frames={("CND-PS", 1.0): [_rows(("a2", "2019-09-10", "ladder_too_coarse"), ("a4", "2020-07-20", "f_no_fair_value"))],
                         ("CND-PS", 1.5): [_rows(("a3", "2020-03-01", None))]})
    store = st.Store(tmp_path, "inner", Stub({}), windows=SHIFTED_W)
    store.count_sweep("C", sweep)
    frame = store.arm_counts["C"][0]
    assert set(frame["year"]) == {2019, 2020}
    cands = frame[frame["metric"] == "candidates"]
    got = {(s, float(k), int(y), int(c)) for s, k, y, c in zip(cands["structure"], cands["k"], cands["year"], cands["count"])}
    assert got == {("CND-PS", 1.0, 2019, 1), ("CND-PS", 1.0, 2020, 2), ("CND-PS", 1.5, 2019, 0), ("CND-PS", 1.5, 2020, 2)}
    reasons = frame[frame["metric"] == "nontrade"]
    got = {(float(k), int(y), r, int(c)) for k, y, r, c in zip(reasons["k"], reasons["year"], reasons["reason"], reasons["count"])}
    assert got == {(1.0, 2019, "ladder_too_coarse", 1), (1.0, 2020, "f_no_fair_value", 1), (1.5, 2020, "none", 1)}


# ---- 8. logging: the quote files built so far, and the F progress suffix ---------------------

class _Quotes:
    """Builds two of NEEDED's quote files per chunk table, as a real FQuotes would record them in table_hashes."""

    def __init__(self):
        self.table_hashes, self.coverage, self._queue = {}, [], list(NEEDED)

    def table(self, chunk, *, exit=False):
        for path in self._queue[:2]:
            self.table_hashes[path] = "sha"
        del self._queue[:2]


def test_the_entry_coverage_log_counts_the_quote_files_built_so_far_with_an_eta(tmp_path, capsys, monkeypatch):
    # print_entry_coverage reads time.monotonic exactly twice before the first chunk's line: started (0.0), then that chunk's elapsed (10.0).
    # The second chunk's line reads it once more (20.0). Chunk 1: 2 of 4 files built, eta = 10 x (4 - 2) / 2 = 10s. Chunk 2: 4 of 4, eta = 0s.
    clock = iter([0.0, 10.0, 20.0])
    monkeypatch.setattr(st, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    store = st.Store(tmp_path, "inner", _Quotes())
    store.print_entry_coverage([object(), object()], NEEDED)
    lines = [line for line in capsys.readouterr().err.splitlines() if "entry chunk=" in line]
    assert len(lines) == 2
    assert "quote_files=2/4" in lines[0] and "quote_files=4/4" in lines[1]
    assert lines[0].endswith("quote_files=2/4 eta=10s")
    assert lines[1].endswith("quote_files=4/4 eta=0s")
    assert all("eta=" in line for line in lines)


def test_the_progress_suffix_counts_f_table_files_and_is_empty_without_them():
    # current pricing sets no "needed" key, so the suffix is empty
    assert driver._files(types.SimpleNamespace(pricing=seam.PRICING), {}) == ""
    # an F run: the table_hashes of two NEEDED files plus manifest.json count as two of four
    fake_pricing = types.SimpleNamespace(fills=types.SimpleNamespace(quotes=types.SimpleNamespace(
        table_hashes={NEEDED[0]: "h", NEEDED[1]: "h", "manifest.json": "h"})))
    assert driver._files(types.SimpleNamespace(pricing=fake_pricing), {"needed": NEEDED}) == " quote_files=2/4"


# ---- 9. the EXP-189 runner (run.py) on the spec -----------------------------------------

def test_run_py_refuses_an_old_shape_windows_block_before_the_sources_factory_even_unbounded(tmp_path, monkeypatch, capsys):
    run_py, calls = runmod._run_main(), []

    def make(args):
        calls.append(args)
        return pnl.sources()
    monkeypatch.setattr(size_width_prereg, "require_preregistration", OK)
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": {"inner_years": [2023, 2024], "outer_year": 2025}}, "SPEC"))
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    runmod._install(monkeypatch, make)
    assert run_py.main(runmod._argv(tmp_path, sources=runmod.FAKE)) == 2
    refused = json.loads(capsys.readouterr().out)
    assert refused["refused"] == "INVALID_EXPERIMENT_SPEC" and refused["reason"] == "windows_invalid"
    assert refused["message"] == "INVALID_EXPERIMENT_SPEC: windows invalid: rule 1: windows must have exactly data_start, emit_from, inner_end, outer_year, periods"
    assert calls == []


def test_run_py_hands_the_registered_spec_to_the_sources_factory(tmp_path, monkeypatch, capsys):
    run_py, calls = runmod._run_main(), []

    def make(args):
        calls.append(args)
        return pnl.sources()
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": copy.deepcopy(REG_BLOCK)}, "SPEC"))
    runmod._gates(monkeypatch)
    runmod._install(monkeypatch, make)
    monkeypatch.setattr(driver, "run", lambda src, stage, out_dir, **kw: {"stage": stage})
    assert run_py.main(runmod._argv(tmp_path, sources=runmod.FAKE)) == 0
    assert json.loads(capsys.readouterr().out) == {"stage": "inner"}
    assert len(calls) == 1 and calls[0].experiment_spec == {"windows": REG_BLOCK}


def test_run_py_refuses_a_spec_that_differs_from_the_preregistered_one_before_the_sources_factory(tmp_path, monkeypatch, capsys):
    run_py, calls = runmod._run_main(), []

    def make(args):
        calls.append(args)
        return pnl.sources()
    monkeypatch.setattr(size_width_prereg, "require_preregistration", OK)
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": copy.deepcopy(REG_BLOCK)}, "OTHER"))
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    runmod._install(monkeypatch, make)
    assert run_py.main(runmod._argv(tmp_path, sources=runmod.FAKE)) == 2
    refused = json.loads(capsys.readouterr().out)
    assert refused["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and refused["reason"] == "spec_not_preregistered"
    assert refused["message"] == "the spec differs from the preregistered one"
    assert calls == []


# ---- 8. literal value oracles on the shifted window: tuning on hand-injected rows, and the real inner run with trades -----

NAME = "CND-PS"
K2 = 1.5  # a literal GRID value: not 1.0, and not an edge (GRID min 0.5, max 3.0)


def _trade(eid, event_date, k, exit_mid):
    """A taken row: entry 10.0 per share on the event date, exit two days later at ``exit_mid``; 100,000 secured per contract.
    Every trade funds ONE contract (see the arithmetic in the test), so its dollar pnl is (exit_mid - 10.0) x 100."""
    entry = pd.Timestamp(event_date)
    pnl = (exit_mid - 10.0) * 100.0
    return {"event_id": eid, "event_date": entry, "structure": NAME, "k": k, "exp_pnl_sim": 0.01, "entry_date": entry,
            "exit_date": entry + pd.Timedelta(days=2), "entry_cost": 10.0, "exit_value": exit_mid, "exit_value_mid": exit_mid,
            "pnl_dollars": pnl, "pnl_dollars_mid": pnl, "secured_per_contract": 100000.0}


def test_tuning_on_hand_injected_rows_of_the_shifted_block_picks_k2_by_hand(tmp_path, monkeypatch):
    # HAND ORACLE. One contract per trade: headroom = 0.66 x 200,000 = 132,000; want = 0.25 x 132,000 / 100,000 = 0.33 < 1, so want = 1.
    #   k = 1.0, tuning window [2019-07-01, 2021-01-01): a1 +100 = (11 - 10) x 100; a2 +300 = (13 - 10) x 100; total 400 / 200,000 = 0.002.
    #     decoys d1 (2019-03-11, before emit_from) and d2 (2024-05-13, after inner_end) are not in the window.
    #   k = 1.5: b1 +500 = (15 - 10) x 100; b2 +500; total 1,000 / 200,000 = 0.005. Decoy d3 (2024-06-10, exit 0) is not in the window.
    #   quarters 2019Q3..2020Q4 of K2's account: 2019Q4 500/200,000 = 0.0025; 2020Q2 500/200,500 = 0.0024938; the other four 0.
    #     mean = 0.0049938 / 6 = 0.0008323; sample sd = sqrt(8.31259e-6 / 5) = 0.0012894; se = 0.0012894 / sqrt(6) = 0.0005264.
    #   pick: best 0.005; 0.005 - 0.000526 = 0.004474 > 0.002, so k = 1.0 is outside one standard error and only 1.5 is near the best.
    monkeypatch.setattr(tuning, "MIN_TRADES", 1)
    sweep = Sweep()
    sweep.taken[(NAME, 1.0)] = [pd.DataFrame([
        _trade("a1", "2019-09-10", 1.0, 11.0),    # in window, +100
        _trade("a2", "2020-05-11", 1.0, 13.0),    # in window, +300
        _trade("d1", "2019-03-11", 1.0, 500.0),   # decoy: before emit_from
        _trade("d2", "2024-05-13", 1.0, 500.0),   # decoy: registered window only
    ], columns=sweep_mod.TAKEN_COLS)]
    sweep.taken[(NAME, K2)] = [pd.DataFrame([
        _trade("b1", "2019-10-10", K2, 15.0),     # in window, +500
        _trade("b2", "2020-06-10", K2, 15.0),     # in window, +500
        _trade("d3", "2024-06-10", K2, 0.0),      # decoy: registered window only, would be -1,000
    ], columns=sweep_mod.TAKEN_COLS)]
    res = tuning.run_inner(sweep, tmp_path, "h1", SHIFTED_W)
    scores = res["tuned"]["B"][NAME]["scores"]
    assert res["tuned"]["B"][NAME]["k"] == K2
    assert scores[str(K2)]["ret"] == pytest.approx(0.005) and scores[str(K2)]["trades"] == 2
    assert scores["1.0"]["ret"] == pytest.approx(0.002) and scores["1.0"]["trades"] == 2
    assert scores[str(K2)]["se"] == pytest.approx(0.000526, abs=1e-6)
    prod, arm_b = res["results"]["production"], res["results"]["B"]
    assert prod["2019H2"]["account"]["total_return"] == pytest.approx(0.0005) and prod["2019H2"]["account"]["trades"] == 1  # +100 / 200,000
    assert prod["2020"]["account"]["total_return"] == pytest.approx(0.0015) and prod["2020"]["account"]["trades"] == 1      # +300 / 200,000
    assert arm_b["2019H2"]["account"]["total_return"] == pytest.approx(0.0025)  # K2's 2019-10-10 trade: +500 / 200,000
    assert arm_b["2020"]["account"]["total_return"] == pytest.approx(0.0025)    # K2's 2020-06-10 trade: +500 / 200,000
    assert tuning.frozen(tmp_path, "B", "h1", SHIFTED_W)[NAME] == K2


def _world3():
    """E1 (2019-06-10, burn-in), E3 (2019-09-10, 2019H2) and E2 (2020-08-07, 2020): every table of the shifted block, extended locally."""
    ids = list(W3_EVENTS)
    dates = pd.to_datetime(list(W3_EVENTS.values()))
    admitted = readers.Admitted({"events": pd.DataFrame({"event_id": ids, "event_date": dates}), "excluded": {}})
    plan = pd.DataFrame({"event_id": ids, "ticker": "T", "event_date": dates, "session": "AMC",
                         "entry_date": dates - pd.Timedelta(days=1), "exit_date": dates + pd.Timedelta(days=1)})
    base = pd.DataFrame([{"event_id": e, "pred_abs_move": 5.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1, "abs_move": 4.0,
                          "crush_pct_iv30": -10.0, "available_as_of_date": (pd.Timestamp(d) + pd.Timedelta(days=1)).date().isoformat()}
                         for e, d in W3_EVENTS.items()])
    facts = pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(ids, name="event_id"))
    table = pd.DataFrame({"event_date": dates, "pred_move": 5.0, "pred_crush": -12.0}, index=pd.Index(ids, name="event_id"))
    return admitted, plan, base, facts, table


W3_EVENTS = {"E1": "2019-06-10", "E3": "2019-09-10", "E2": "2020-08-07"}  # E1 is burn-in (before emit_from 2019-07-01)


def test_the_shifted_inner_run_with_taken_trades_counts_each_period_by_hand(tmp_path, monkeypatch, shifted_spec, taking):
    # HAND ORACLE, from the taking fixture: width 5.0 at k 1.0 is taken on every output event (entry 2.0, exit 3.0, secured 1,000 per contract);
    # E1 is burn-in and never taken. Per period one CND-PS trade (E3 in 2019H2, E2 in 2020), no other structure trades.
    # Sizing, each period from 200,000: headroom 0.66 x 200,000 = 132,000; want = 0.25 x 132,000 / 1,000 = 33 (allowed 132,000 / 1,000 = 132, so 33 binds).
    #   debit 33 x 2.0 x 100 = 6,600 out; proceeds 33 x 3.0 x 100 = 9,900 back; pnl 33 x 100 = 3,300; total_return 3,300 / 200,000 = 0.0165.
    # Stats: ladder returns are pnl_per_share / entry_cost = 1.0 / 2.0 = 0.5 at every alpha, so mid = alpha0 = 0.5 and every mean is
    #   positive, so the breakeven x is 0.0.
    admitted, plan, base, facts, table = _world3()

    def tables(bound, roster, admitted_, production, **kw):
        key = next(m["model_id"] for m in roster["models"] if "M0" in m["roles"])
        return {key: {"status": "ready", "table": table, "binding": {"model": "M0"}}}
    monkeypatch.setattr(readers, "model_tables", tables)
    src = pnl.sources(admitted=admitted, fetch=lambda columns, ids: base[base["event_id"].isin(list(ids))], plan_frame=plan,
                      facts=lambda ids: facts.reindex(list(ids)))
    pnl.use_chunks(monkeypatch, [("2019Q2", pnl.chunk("E1")), ("2019Q3", pnl.chunk("E3")), ("2020Q3", pnl.chunk("E2"))])
    out = tmp_path / "out"
    summary = driver.run(src, "inner", out, event_ids=list(W3_EVENTS), prereg=OK)
    assert summary["c_status"] == "smoke_no_fake" and summary["months"] == 3
    inner = receipts.load_receipt(out / "receipts" / "inner_summary.json")
    prod = inner["results"]["production"]
    assert set(prod) == {"2019H2", "2020"}
    for period in ("2019H2", "2020"):
        got = prod[period]
        assert got["account"]["trades"] == 1
        assert got["account"]["total_return"] == pytest.approx(0.0165)
        assert got["structures"][NAME]["trades"] == 1
        assert got["structures"][NAME]["total_return"] == pytest.approx(0.0165)
        assert all(got["structures"][n]["trades"] == 0 and got["structures"][n]["total_return"] == 0.0 for n in NAMES if n != NAME)
    for period in ("2019H2", "2020"):
        stat = inner["stats"]["production"][period]
        assert stat["trades"] == 1
        assert stat["mid"] == pytest.approx(0.5)
        assert stat["alpha0"] == pytest.approx(0.5)
        assert stat["x"] == pytest.approx(0.0)
    phi = inner["flex"]["production"]["phis"]["0.8"]  # PHIS = (0.80, 0.90, 0.95): the first key
    assert set(phi["accounts"]) == {"2019H2", "2020"}
    assert phi["accounts"]["2019H2"]["base"] == pytest.approx(0.0165)  # the no-fallback base at production factors: the same one trade
    assert phi["accounts"]["2020"]["base"] == pytest.approx(0.0165)


# ---- 9. value oracles for the anchor on the shifted window, and flex admission on the shifted summary ---------

def _one(eid):
    """One event of the shifted world as a month's events frame: width 5.0 (the taking fixture takes only a width of 5.0 at k 1.0)."""
    return pd.DataFrame({"event_id": [eid], "event_date": [pd.Timestamp(EVENTS[eid])], "pred_move": [5.0]})


def test_the_anchor_on_the_shifted_window_counts_the_inner_trade_by_hand_and_not_the_burn_in_trade(taking):
    # HAND ORACLE (the taking fixture): E1 (2019-06-10) and E2 (2020-08-07) have actual move 5.0, so the perfect forecast is width 5.0,
    #   taken only at k = 1.0 on CND-PS. Both are marked output here, so E1 is a taken row BEFORE the shifted inner span (starts 2019-07-01).
    #   Only E2 is counted: 1 trade. E2's trade: 33 contracts (target 0.25 x 0.66 x 200,000 = 33,000, over 1,000 secured each, below the 132 cap),
    #   debit 33 x 2.0 x 100 = 6,600, proceeds 33 x 3.0 x 100 = 9,900, pnl 3,300, return 3,300 / 200,000 = 0.0165.
    #   Quarters 2019Q3..2020Q4 (six): only 2020Q3 is nonzero (0.0165), so se = 0.0165 / 6 = 0.00275.
    table = pd.DataFrame({"event_date": DATES, "pred_move": 5.0, "pred_crush": -12.0}, index=pd.Index(IDS, name="event_id"))
    labels = pd.DataFrame({"abs_move": [5.0, 5.0], "available": ["2019-06-11", "2020-08-08"]}, index=pd.Index(IDS, name="event_id"))
    sessions = {"E1": (pd.Timestamp("2019-06-09"), pd.Timestamp("2019-06-11")), "E2": (pd.Timestamp("2020-08-06"), pd.Timestamp("2020-08-08"))}
    months = [("2019Q2", _one("E1"), True), ("2020Q3", _one("E2"), True)]
    res = fake.run_anchor(months, table, labels, sessions, pricing=seam.PRICING, windows=SHIFTED_W)
    cell = res[NAME][1.0]
    assert cell["trades"] == 1
    assert cell["ret"] == pytest.approx(0.0165)
    assert cell["se"] == pytest.approx(0.00275)
    # the same call on the registered windows: no shifted-world event lies in 2023H2-2024, so the cell is empty
    default = fake.run_anchor(months, table, labels, sessions, pricing=seam.PRICING)
    assert default[NAME][1.0]["trades"] == 0 and default[NAME][1.0]["ret"] == 0.0


def _outer_body(summary, years):
    """A hand-made outer body: the production set copies the inner choice (the summary's own choice) and all-ones factors; every account is a literal 0.0."""
    acc = {w: {"fallback": 0.0, "base": 0.0} for w in years}
    phis = {p: {"t9": [], "alpha": {"fallback": 0.0, "base": 0.0}, "accounts": acc} for p in ("0.8", "0.9", "0.95")}
    return {"t8": {"quantiles": [], "buckets": [], "declines": [], "deviation_unavailable": 0},
            "flex": {"recommendation": "no_change", "factors_label": "production", "adoption": {"adopt": False, "phi": None, "reason": "none"},
                     "sets": {"production": {"factors": {n: 1.0 for n in NAMES}, "choice": summary["flex"]["production"]["choice"], "phis": phis}}}}


def test_flex_admit_takes_the_shifted_windows_from_the_real_shifted_inner_summary(
        tmp_path, monkeypatch, shifted_spec, shifted_m0, pricing):
    pnl.use_chunks(monkeypatch, [("2019Q2", pnl.chunk("E1")), ("2020Q3", pnl.chunk("E2"))])
    out = tmp_path / "out"
    driver.run(_shifted_sources(), "inner", out, event_ids=IDS, prereg=OK)
    summary = receipts.load_receipt(out / "receipts" / "inner_summary.json")
    bands = band.frozen_bands(out, summary["inputs_hash"], "2019H2-2020")
    frozen = {"production": {n: 1.0 for n in NAMES}, **{label: summary["flex"][label]["factors"] for label in ("A", "B", "D")}}
    flex.admit(summary, bands, frozen, windows=SHIFTED_W)  # admits: the summary's accounts are keyed 2019H2 and 2020
    with pytest.raises(Refusal) as caught:
        flex.admit(summary, bands, frozen)  # registered windows look for 2023H2 and 2024 accounts, which are absent
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details["reason"] == "tuning_receipt_changed"
    assert str(caught.value) == "fallback summaries do not match the frozen receipts"
    flex.admit(summary, bands, frozen, outer_body=_outer_body(summary, ("2019H2", "2020", "2021")), windows=SHIFTED_W)  # SHIFTED_W's outer year is 2021
    with pytest.raises(Refusal) as caught:
        flex.admit(summary, bands, frozen, outer_body=_outer_body(summary, ("2019H2", "2021")), windows=SHIFTED_W)  # no 2020 account key
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details["reason"] == "tuning_receipt_changed"
    assert str(caught.value) == "fallback summaries do not match the frozen receipts"
    with pytest.raises(Refusal) as caught:
        flex.admit(summary, bands, frozen, outer_body=_outer_body(summary, ("2019H2", "2020", "2025")), windows=SHIFTED_W)  # registered outer key, no 2021
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert caught.value.details["reason"] == "tuning_receipt_changed"
    assert str(caught.value) == "fallback summaries do not match the frozen receipts"
