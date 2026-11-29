"""EXP-188 widening W1: the real ``driver.run`` walked inner then outer on a SHIFTED window (data 2019-01-01, emit 2019-07-01,
inner end 2021-01-01, outer year 2021), entirely outside the registered 2023-2025 window, so any leftover 2023/2024/2025
literal fails. The simulation and the scorers are stubbed as in test_size_pnl_driver*.py; the pool stub records every
``floor`` and each pool's row dates. Every expected value is a hand-written literal."""
import copy
import types

import numpy as np
import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from experiments import experiment_windows
from experiments import size_pnl_assemble as assemble_mod
from experiments import size_pnl_driver as driver
from experiments import size_pnl_inputs as inputs
from experiments import size_pnl_ladder as ladder
from experiments import size_pnl_readers as readers
from experiments import size_pnl_receipts as tuning
from experiments.size_pnl_shortvol import Refusal

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
SEAL = {"seal": "s"}
EVENTS = {"E1": "2019-06-10", "E2": "2020-08-07", "E3": "2021-01-15", "E4": "2021-02-12"}
PLAN = {"plan_id": "PLAN", "anchor": {"run_id": "REG"}, "horizons": [1, 5], "candidates": [], "selection": {"extra_refits": []}}
EXPECTED = {"plan_id": "PLAN", "registration_id": "REG", "seal_id": content_hash(SEAL), "panel_id": "P"}
OK = lambda: {"spec_hash": "SPEC", "spec_hash_checked": True}  # noqa: E731
EMPTY_MARKS = ["event_id", "entry_cost", "exit_value", "rung", "lots", "pnl_per_share", "pnl_dollars"]
SHIFTED = {"data_start": "2019-01-01", "emit_from": "2019-07-01", "inner_end": "2021-01-01", "outer_year": 2021,
           "periods": [{"name": "2019H2", "start": "2019-07-01", "end": "2020-01-01"},
                       {"name": "2020", "start": "2020-01-01", "end": "2021-01-01"},
                       {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}]}
# The month each build_pool call is made for, in call order: the inner run (chunk pass, then decisions pass), then the outer run.
# Inner chunk pass: chunk 1 builds _sims' 2019-06 pool, then _equivalence's 2019-06 pool (M0 is pending, first simulable E1);
# chunk 2 builds _sims' 2020-08 pool (M0 is no longer pending). Then the decisions pass builds 2019-06 and 2020-08.
INNER_MONTHS = ["2019-06-01", "2019-06-01", "2020-08-01", "2019-06-01", "2020-08-01"]
OUTER_MONTHS = ["2020-08-01", "2021-01-01", "2021-02-01"]


def _avail(event_iso):
    return (pd.Timestamp(event_iso) + pd.Timedelta(days=1)).date().isoformat()


BASE = pd.DataFrame([{"event_id": e, "pred_abs_move": 5.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1,
                      "abs_move": 4.0, "crush_pct_iv30": -10.0, "available_as_of_date": _avail(d)} for e, d in EVENTS.items()])
ADMITTED = readers.Admitted({"events": pd.DataFrame({"event_id": list(EVENTS), "event_date": pd.to_datetime(list(EVENTS.values()))}),
                             "excluded": {}})
DATES = pd.to_datetime(list(EVENTS.values()))
PLAN_FRAME = pd.DataFrame({"event_id": list(EVENTS), "ticker": "T", "event_date": DATES, "session": "AMC",
                           "entry_date": DATES - pd.Timedelta(days=1), "exit_date": DATES + pd.Timedelta(days=1)})
FACTS = pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(list(EVENTS), name="event_id"))


def sources(**over):
    def fetch(columns, ids):
        return BASE[BASE["event_id"].isin(list(ids))]

    base = dict(plan=PLAN, read=lambda slot: SEAL if slot == "driver-seal" else None,
                selection={"selections": []}, pair_candidates={}, blend_ids={}, expected=EXPECTED,
                panel_id="P", admit=lambda ids: {"admitted": sorted(ids), "dropped": []},
                admitted=ADMITTED, fetch=fetch, production_hash="H", production_table_hash="H",
                plan_frame=PLAN_FRAME, load_index=lambda keys: None,
                facts=lambda ids: FACTS.reindex(list(ids)), snapshot_id="snap-1", crush_table_hash="CTH")
    base.update(over)
    return driver.Sources(**base)


def chunk(*eids):
    """A minimal ladder chunk: the event ids and dte_exit are all the driver reads outside the simulator."""
    return {"event_id": np.array(eids, dtype=object), "dte_exit": np.full(len(eids), 9, dtype=np.int32)}


def use_chunks(monkeypatch, pairs):
    def fake(admitted, plan, load_index):
        yield from pairs
    monkeypatch.setattr(driver.ladder, "ladder_chunks", fake)


@pytest.fixture(autouse=True)
def bounded(monkeypatch):
    monkeypatch.setenv("BOUNDED_RUN_NESTED", "1")


@pytest.fixture
def probe(monkeypatch):
    """The stubs, plus recorders: every build_pool floor and rows' dates, every label read window, every outer_year the roster sees."""
    seen = types.SimpleNamespace(pools=[], reads=[], years=[])
    real_read, real_roster = readers.read_labels, inputs.resolve_roster

    def recording_pool(table, labels, *, floor=None):
        seen.pools.append({"floor": floor, "dates": sorted(str(pd.Timestamp(d).date()) for d in table["event_date"])})
        return None

    def recording_labels(fetch, admitted, *, start=None, end=None, event_ids=None):
        seen.reads.append((str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())))
        return real_read(fetch, admitted, start=start, end=end, event_ids=event_ids)

    def recording_roster(plan, selection, *, outer_year, **kw):
        seen.years.append(outer_year)
        return real_roster(plan, selection, outer_year=outer_year, **kw)

    def fake_scored(chunk_, events, sims, name, *, alpha=0.5):
        return pd.DataFrame({"event_id": events["event_id"].astype(str).to_numpy(), "event_date": events["event_date"].to_numpy(),
                             "structure": name, "status": "scored", "reason": "scored"})

    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: ({"windows": copy.deepcopy(SHIFTED)}, "SPEC"))
    monkeypatch.setattr(driver, "build_pool", recording_pool)
    monkeypatch.setattr(readers, "read_labels", recording_labels)
    monkeypatch.setattr(inputs, "resolve_roster", recording_roster)
    monkeypatch.setattr(driver.equivalence, "check_chunk", lambda *args, **kwargs: {"checked": 1, "skipped": 0, "max_abs_diff": 0.0})
    monkeypatch.setattr(driver.shortvol, "simulate", lambda chunk_, events, pool, **kw: {e: "sim" for e in events["event_id"]})
    monkeypatch.setattr(driver.shortvol, "score_events", fake_scored)
    monkeypatch.setattr(driver.shortvol, "decide", lambda scored: scored.assign(cutoff=np.nan))
    monkeypatch.setattr(driver.shortvol, "score", lambda chunk_, events, decisions, name, alpha, *, drop_unquoted=False, mid_marks=False, repriced=False: pd.DataFrame(columns=EMPTY_MARKS))
    monkeypatch.setattr(driver.straddle, "score", lambda chunk_, events, dec, alpha, **kw: pd.DataFrame(columns=EMPTY_MARKS))
    return seen


def _months(frame):
    return sorted({str(pd.Timestamp(d).to_period("M")) for d in frame["event_date"]})


def test_walking_skeleton_runs_inner_then_outer_on_the_shifted_window(tmp_path, monkeypatch, probe, capsys):
    use_chunks(monkeypatch, [("2019Q2", chunk("E1")), ("2020Q3", chunk("E2"))])
    inner = driver.run(sources(), "inner", tmp_path, prereg=OK)
    assert "window data_start=2019-01-01 emit_from=2019-07-01 inner_end=2021-01-01 outer_year=2021 periods=2019H2,2020,2021" in capsys.readouterr().err
    inputs_inner = tuning.load_receipt(tmp_path / "receipts" / "inputs_inner.json")
    m0 = next(m["model_id"] for m in inputs_inner["roster"]["models"] if m["kind"] == "production")
    assert inner["models"] == [m0]  # M0 is ready and scored in the inner stage
    assert inputs_inner["windows"] == SHIFTED
    assert tuning.load_receipt(tmp_path / "receipts" / "inner_decisions.json")["emit_from"] == "2019-07-01"
    inner_rows = pd.read_parquet(tmp_path / "decisions_inner.parquet")
    assert _months(inner_rows) == ["2020-08"]  # 2019-06 is warm-up history: no rows before emit_from
    assert set(inner_rows["model_id"]) == {m0}
    assert [p["floor"] for p in probe.pools] == ["2019-01-01"] * 5
    assert [p["dates"] for p in probe.pools] == [[], [], ["2019-06-10"], [], ["2019-06-10"]]
    assert all(d < month for p, month in zip(probe.pools, INNER_MONTHS) for d in p["dates"])
    assert probe.reads == [("2019-01-01", "2021-01-01")]
    assert probe.years == [2021]

    probe.pools.clear(), probe.reads.clear(), probe.years.clear()
    use_chunks(monkeypatch, [("2020Q3", chunk("E2")), ("2021Q1", chunk("E3", "E4"))])
    outer = driver.run(sources(), "outer", tmp_path, prereg=OK)
    assert outer["models"] == [m0]
    assert tuning.load_receipt(tmp_path / "receipts" / "inputs_outer.json")["windows"] == SHIFTED
    outer_rows = pd.read_parquet(tmp_path / "decisions.parquet")
    assert _months(outer_rows) == ["2021-01", "2021-02"]  # 2020-08 is warm-up history: no rows
    assert set(outer_rows["model_id"]) == {m0}
    assert [p["floor"] for p in probe.pools] == ["2019-01-01"] * 3
    assert [p["dates"] for p in probe.pools] == [["2019-06-10"], ["2019-06-10", "2020-08-07"], ["2019-06-10", "2020-08-07", "2021-01-15"]]
    assert all(d < month for p, month in zip(probe.pools, OUTER_MONTHS) for d in p["dates"])
    assert probe.reads == [("2019-01-01", "2021-01-01"), ("2021-01-01", "2021-02-01"), ("2021-02-01", "2021-03-01")]  # each month's labels, after its rows
    assert probe.years == [2021, 2021]  # the outer roster, and the inner re-bind in the outer preflight


def test_the_real_report_refuses_the_shifted_periods_it_cannot_cover_and_writes_no_report(tmp_path, monkeypatch, probe):
    # The report accepts only taken/not_taken/undetermined, so the published decisions carry a legal status here.
    monkeypatch.setattr(driver.shortvol, "decide", lambda scored: scored.assign(cutoff=np.nan, status="not_taken", reason="not_taken"))
    use_chunks(monkeypatch, [("2019Q2", chunk("E1")), ("2020Q3", chunk("E2"))])
    driver.run(sources(), "inner", tmp_path, prereg=OK)
    use_chunks(monkeypatch, [("2020Q3", chunk("E2")), ("2021Q1", chunk("E3", "E4"))])
    driver.run(sources(), "outer", tmp_path, prereg=OK)
    monkeypatch.setattr(ladder, "check_plan", lambda admitted, plan: None)  # plan admission is not under test here
    # By hand: the windows bind and the plan binds. E1 (2019-06-10) is warm-up history, before emit_from 2019-07-01, so it emits no row:
    # period 2019H2 has no short-vol row. E2 (2020-08-07) covers 2020 and E3, E4 (2021) cover 2021. So only 2019H2 is missing.
    with pytest.raises(Refusal) as caught:
        assemble_mod.assemble(tmp_path, PLAN_FRAME, admitted=None)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_period_missing"
    assert "period(s) 2019H2;" in str(caught.value)
    assert not (tmp_path / "REPORT.md").exists()


def test_the_walking_skeleton_end_to_end_writes_the_widened_report_with_every_period_covered(tmp_path, monkeypatch, probe):
    # The same stubs, but emit_from 2019-06-01 makes E1 (2019-06-10) emit a row in period 2019H2, so every period is covered.
    block = {"data_start": "2019-01-01", "emit_from": "2019-06-01", "inner_end": "2021-01-01", "outer_year": 2021,
             "periods": [{"name": "2019H2", "start": "2019-06-01", "end": "2020-01-01"},
                         {"name": "2020", "start": "2020-01-01", "end": "2021-01-01"},
                         {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}]}
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: ({"windows": copy.deepcopy(block)}, "SPEC"))
    monkeypatch.setattr(driver.shortvol, "decide", lambda scored: scored.assign(cutoff=np.nan, status="not_taken", reason="not_taken"))
    monkeypatch.setattr(ladder, "check_plan", lambda admitted, plan: None)  # plan admission is not under test here
    use_chunks(monkeypatch, [("2019Q2", chunk("E1")), ("2020Q3", chunk("E2"))])
    driver.run(sources(), "inner", tmp_path, prereg=OK)
    use_chunks(monkeypatch, [("2020Q3", chunk("E2")), ("2021Q1", chunk("E3", "E4"))])
    driver.run(sources(), "outer", tmp_path, prereg=OK)
    assemble_mod.assemble(tmp_path, PLAN_FRAME, admitted=None, windows=experiment_windows.parse_windows({"windows": block}))

    report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    for literal in ("### Widened run (post-hoc)", "snapshot snap-1", "plan_id PLAN", "panel_id P",
                    "Inner window (2019H2-2020), not the headline", "per-model pool from 2019", "(2020, 2021; 2019 partial)"):
        assert literal in report
    assert list(tmp_path.rglob("*.tmp")) == []


def test_a_spec_without_a_windows_key_refuses_before_any_source_call_or_write(tmp_path, monkeypatch):
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: ({}, "SPEC"))
    touched = []
    src = sources(read=lambda slot: touched.append(("read", slot)), fetch=lambda columns, ids: touched.append("fetch"),
                  admit=lambda ids: touched.append("admit"), load_index=lambda keys: touched.append("load_index"),
                  facts=lambda ids: touched.append("facts"))
    with pytest.raises(OpsError) as caught:
        driver.run(src, "inner", tmp_path / "out", prereg=OK)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"
    assert touched == [] and not (tmp_path / "out").exists()


def test_a_bad_windows_block_refuses_before_any_source_call_or_write_even_when_unbounded(tmp_path, monkeypatch, probe):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    touched = []
    src = sources(read=lambda slot: touched.append(("read", slot)), fetch=lambda columns, ids: touched.append("fetch"),
                  admit=lambda ids: touched.append("admit"), load_index=lambda keys: touched.append("load_index"),
                  facts=lambda ids: touched.append("facts"))
    bad = copy.deepcopy(SHIFTED)
    bad["inner_end"] = "2020-01-01"
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: ({"windows": bad}, "SPEC"))
    with pytest.raises(OpsError) as caught:
        driver.run(src, "inner", tmp_path / "out", prereg=OK)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"
    assert touched == [] and not (tmp_path / "out").exists()


def test_a_spec_hash_mismatch_refuses_before_the_bounded_check_and_any_source_call(tmp_path, monkeypatch, probe):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    touched = []
    src = sources(read=lambda slot: touched.append(("read", slot)), fetch=lambda columns, ids: touched.append("fetch"))
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: ({"windows": copy.deepcopy(SHIFTED)}, "OTHER"))
    with pytest.raises(Refusal) as caught:
        driver.run(src, "inner", tmp_path / "out", prereg=OK)
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "spec_not_preregistered"
    assert touched == [] and not (tmp_path / "out").exists()


def test_a_good_block_without_the_bounded_run_refuses_not_bounded(tmp_path, monkeypatch, probe):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    with pytest.raises(OpsError) as caught:
        driver.run(sources(), "inner", tmp_path, prereg=OK)
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "not_bounded"


def test_outer_under_a_changed_windows_block_refuses_the_inner_inputs_and_writes_no_outer_inputs(tmp_path, monkeypatch, probe):
    use_chunks(monkeypatch, [("2019Q2", chunk("E1")), ("2020Q3", chunk("E2"))])
    driver.run(sources(), "inner", tmp_path, prereg=OK)
    changed = copy.deepcopy(SHIFTED)
    changed["periods"][1]["name"] = "2020-renamed"
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: ({"windows": changed}, "SPEC"))
    use_chunks(monkeypatch, [("2020Q3", chunk("E2")), ("2021Q1", chunk("E3", "E4"))])
    with pytest.raises(Refusal) as caught:
        driver.run(sources(), "outer", tmp_path, prereg=OK)
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "inner_inputs_mismatch"
    assert not (tmp_path / "receipts" / "inputs_outer.json").exists()
