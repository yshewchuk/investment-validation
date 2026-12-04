"""EXP-188 pass A across worker processes. Byte identity of workers 1 and 2 with real pool, simulation and scoring (only the
store- and prereg-facing parts are stubbed, in the parent), the refusal round trip, admission, and the run.py gate."""
import importlib.util
import json
import sys
import types
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.pnl_sim import trailing_cutoff
from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError, fail
from experiments import experiment_windows, size_pnl_driver as driver, size_pnl_readers as readers, size_pnl_receipts as tuning
from experiments import size_pnl_ladder as lad, size_pnl_synthetic as synthetic, size_pnl_workers as workers
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research.test_size_pnl_shortvol import put_legs, quote, rec

RUN = Path(__file__).resolve().parents[3] / "experiments" / "EXP-188_size_decision_pnl_rescore" / "run.py"
CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
SEAL = {"seal": "s"}
OK = lambda: {"spec_hash": "SPEC", "spec_hash_checked": True}  # noqa: E731
PLAN = {"plan_id": "PLAN", "anchor": {"run_id": "REG"}, "horizons": [1, 5], "candidates": [], "selection": {"extra_refits": []}}
EXPECTED = {"plan_id": "PLAN", "registration_id": "REG", "seal_id": content_hash(SEAL), "panel_id": "P"}
FAN2 = workers.admit(2, 0.5, 1.0, 8.0)  # two workers, each 0.5 GiB, parent 1 GiB, enclosing cap 8 GiB

# 260 labelled history events (MIN_POOL is 250), then scored events: four in 2023Q4 and 2024Q1 (two tickers, two quarters), 110 in
# October and November 2024 (several days in each month; all within the six months before 2025-01, so they give the outer year's
# cutoffs a defined value), two outer-year events, and X1 (2025-01) whose ladder has a NaN spot, so it has no simulation (NO_SIM).
# Only the scored events get ladder chunks and are really simulated and scored; the history feeds every pool through the model
# tables and labels, and needs no chunk.
HIST = {f"H{k:03d}": pd.Timestamp("2023-01-02") + pd.Timedelta(days=k) for k in range(260)}
LATE = {f"M{k:03d}": ((pd.Timestamp("2024-10-01") if k < 55 else pd.Timestamp("2024-11-01")) + pd.Timedelta(days=(k % 55) // 3)).date().isoformat()
        for k in range(110)}  # 55 per month, three per day over days 1-19 of each month
SCORED = {"S1": "2023-10-10", "S2": "2023-10-24", "S3": "2024-01-16", "S4": "2024-01-30", **LATE, "O1": "2025-01-15", "O2": "2025-02-12",
          "X1": "2025-01-08"}
NO_SIM = {"X1"}
NAN = float("nan")
ALL = {**HIST, **{e: pd.Timestamp(d) for e, d in SCORED.items()}}
DATES = pd.to_datetime([ALL[e] for e in ALL])
TICKER = {e: ("T1" if n % 2 == 0 else "T2") for n, e in enumerate(ALL)}
ABS = {e: 3.0 + (n % 7) * 0.5 for n, e in enumerate(ALL)}
CRUSH = {e: -10.0 - (n % 5) for n, e in enumerate(ALL)}
ADMITTED = readers.Admitted({"events": pd.DataFrame({"event_id": list(ALL), "event_date": DATES}), "excluded": {}})
PLAN_FRAME = pd.DataFrame({"event_id": list(ALL), "ticker": [TICKER[e] for e in ALL], "event_date": DATES, "session": "AMC",
                           "entry_date": DATES - pd.Timedelta(days=1), "exit_date": DATES + pd.Timedelta(days=1)})
BASE = pd.DataFrame({"event_id": list(ALL), "pred_abs_move": 5.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1,
                     "abs_move": [ABS[e] for e in ALL], "crush_pct_iv30": [CRUSH[e] for e in ALL],
                     "available_as_of_date": [(ALL[e] + pd.Timedelta(days=1)).date().isoformat() for e in ALL]})
FACTS = pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(list(ALL), name="event_id"))
INNER = (pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01"))
OUTER_PLAN = (pd.Timestamp("2024-07-01"), pd.Timestamp("2026-01-01"))  # the outer stage's plan: six warm-up months, then the outer year
SYNTHETIC_SPEC = {"synthetic_arm": {"seed_tag": "sy2-test", "inner_years": [2023, 2024], "families": ["oracle", "median_noise", "shrinkage"],
                                    "spread_ladder": [0.6], "shrinkage_L": [1.0], "level_gap_min_s": 0.4},
                  "windows": experiment_windows.REGISTERED.block()}  # the arm block of test_size_pnl_driver_synthetic.py's SPEC


def sources(**over):
    def fetch(columns, ids):
        return BASE[BASE["event_id"].isin([str(e) for e in ids])]

    base = dict(plan=PLAN, read=lambda slot: SEAL if slot == "driver-seal" else None, selection={"selections": []}, pair_candidates={},
                blend_ids={}, expected=EXPECTED, panel_id="P", admit=lambda ids: {"admitted": sorted(ids), "dropped": []},
                admitted=ADMITTED, fetch=fetch, production_hash="H", production_table_hash="H", plan_frame=PLAN_FRAME,
                load_index=lambda keys: None, facts=lambda ids: FACTS.reindex(list(ids)), snapshot_id="snap-1", crush_table_hash="CTH")
    base.update(over)
    return driver.Sources(**base)


def _by_quarter(lo, hi, only=None):
    """Ladder chunks, one per calendar quarter, holding every scored event of [lo, hi); with `only`, just the scored ids in it. History
    events get no chunk: they feed the pools through the model tables and labels, so they are never simulated."""
    groups = {}
    for e in SCORED:
        d = ALL[e]
        if only is not None and e not in only: continue
        if lo <= d < hi: groups.setdefault(f"{d.year}Q{d.quarter}", []).append(e)
    return [(q, _quarter_chunk(ids)) for q, ids in sorted(groups.items())]


CHEAP = {"O1", "O2"}  # the 2025 events enter at half the quotes, so their debit is half and their simulated return clears the cutoff


def _cheap_quote(k):
    bid, ask = quote(k)
    return 0.5 * bid, 0.5 * ask


def _quarter_chunk(ids):
    """Real put ladders at spot 100, except a NO_SIM id: its spot is NaN, so shortvol.simulate returns None for it."""
    return lad._pack([rec(e, NAN if e in NO_SIM else 100.0, put_legs(entry=_cheap_quote if e in CHEAP else quote))
                      for e in sorted(ids)], {})


def use_chunks(monkeypatch, pairs):
    def fake(admitted, plan, load_index):
        yield from pairs
    monkeypatch.setattr(driver.ladder, "ladder_chunks", fake)


def _generate(admitted, labels, production, arm):
    """The SY1 generator is the model source: two predictors with different forecasts on the labelled events."""
    ids = labels.index.astype(str)
    dates = pd.to_datetime([ALL[e] for e in ids])
    out = {}
    for n, pred in enumerate(synthetic.predictors(arm), start=1):
        mid = synthetic.model_id(arm, pred)
        table = pd.DataFrame({"event_date": dates, "pred_move": labels["abs_move"].to_numpy(dtype=float) * (1.0 + 0.1 * n), "pred_crush": -12.0},
                             index=pd.Index(ids, name="event_id"))
        out[mid] = {"status": "ready", "source": "synthetic", "family": pred["family"], "params": pred["params"], "table": table,
                    "binding": content_hash({"model": mid}), "dropped": {}, "metrics": {"n": len(table), "rmse": float(n), "mae": 0.5 * n}}
    return out


@pytest.fixture(autouse=True)
def parent_stubs(monkeypatch):
    """Store- and prereg-facing only, in the parent: the bounded-run variable, the spec, the roster and the model tables. The
    ladder source is replaced per test; pool, simulation, scoring and the decisions are real, in the parent and in workers."""
    monkeypatch.setenv("BOUNDED_RUN_NESTED", "1")
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: ({"windows": experiment_windows.REGISTERED.block()}, "SPEC"))
    roster = {"models": [{"model_id": "prod", "kind": "production"}, {"model_id": "cand", "kind": "v14"}]}
    monkeypatch.setattr(driver.inputs, "resolve_roster", lambda *a, **kw: roster)
    monkeypatch.setattr(driver.inputs, "bind_models", lambda *a, **kw: {})

    def model_tables(bound, roster_, admitted, production, *, start, end, **kw):
        out = {}
        for mid, pred in (("prod", 5.0), ("cand", 6.5)):  # two ready models with different predictions
            keep = [e for e in ALL if pd.Timestamp(start) <= ALL[e] < pd.Timestamp(end)]
            table = pd.DataFrame({"event_date": [ALL[e] for e in keep], "pred_move": pred, "pred_crush": -12.0},
                                 index=pd.Index(keep, name="event_id"))
            out[mid] = {"status": "ready", "table": table, "binding": {"rows": len(keep)}}
        return out

    monkeypatch.setattr(readers, "model_tables", model_tables)


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# ---- (a) inner and outer: byte identity, serial against two workers ----------------------------------------------------

def test_inner_and_outer_trees_match_for_serial_and_two_workers(tmp_path, monkeypatch, capsys):
    trees, summaries, stderr = {}, {}, {}
    for name, fan in (("serial", workers.SERIAL), ("parallel", FAN2)):
        out = tmp_path / name
        use_chunks(monkeypatch, _by_quarter(*INNER))
        inner = driver.run(sources(), "inner", out, prereg=OK, fan=fan)
        stderr[name + "_inner"] = capsys.readouterr().err
        use_chunks(monkeypatch, _by_quarter(*OUTER_PLAN))
        outer = driver.run(sources(), "outer", out, prereg=OK, fan=fan)
        stderr[name + "_outer"] = capsys.readouterr().err
        summaries[name] = (inner, outer)
        trees[name] = _tree(out)
    assert summaries["serial"] == summaries["parallel"]
    assert sorted(trees["serial"]) == sorted(trees["parallel"])  # the same relative names
    assert trees["serial"] == trees["parallel"]  # and identical bytes: decisions, months, receipts
    # non-vacuity: the parallel pool really ran, the serial path did not, and rows were really scored
    assert "[pnl pass A" in stderr["parallel_outer"] and "[pnl pass A" not in stderr["serial_outer"]
    assert "[pnl pass A" not in stderr["serial_inner"]
    rows = pd.read_parquet(tmp_path / "serial" / "decisions.parquet")  # the outer stage's decisions, outer-year months only
    decided = rows["status"].isin(["taken", "not_taken"])  # Pass B had a defined cutoff for these rows
    assert decided.any() and set(rows["model_id"]) == {"prod", "cand"}
    assert np.isfinite(rows.loc[decided, "exp_pnl_sim"].astype(float)).all()
    assert np.isfinite(rows.loc[rows["status"] == "taken", "pnl_dollars"].astype(float)).any()
    assert np.isfinite(rows["entry_cost"].astype(float)).any()
    # the no-simulation event leaves both models' decisions, and the outer receipt counts it as scoreability-dropped
    for mid in ("prod", "cand"):
        assert "X1" not in set(rows.loc[rows["model_id"] == mid, "event_id"].astype(str))
    assert tuning.load_receipt(tmp_path / "serial" / "receipts" / "outer.json")["scoreability_dropped"] >= 1


# ---- (b) synthetic with replay: byte identity, serial against two workers -------------------------------------------

def test_synthetic_replay_trees_match_for_serial_and_two_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(synthetic, "generate", _generate)
    monkeypatch.setattr(driver.size_pnl_prereg, "load_spec", lambda spec_path=None: (SYNTHETIC_SPEC, "SPEC"))
    # The synthetic population keeps only events with a defined cutoff under every model and unit. At the production min_window of 100
    # those are late-2024 events alone (one quarter), which refuses as underclustered, so the decide cutoff uses min_window=1 here,
    # as test_size_pnl_driver_synthetic.py does. Scoring, decisions and the evaluation are otherwise the real code.
    monkeypatch.setattr(driver.shortvol, "trailing_cutoff", partial(trailing_cutoff, min_window=1))
    # min_window=1 does not need the 110 LATE events, so the chunks hold S1-S4 and six LATE ids (three from each LATE month): the test
    # stays fast, and it still runs real events from three quarters (2023Q4, 2024Q1, 2024Q4) through the pool.
    chunk_ids = {"S1", "S2", "S3", "S4", "M000", "M001", "M002", "M055", "M056", "M057"}
    results = {}
    for name, fan in (("serial", workers.SERIAL), ("parallel", FAN2)):
        use_chunks(monkeypatch, _by_quarter(*INNER, only=chunk_ids))
        results[name] = driver.run_synthetic(sources(), tmp_path / name, prereg=OK, replay=True, fan=fan)
    assert results["serial"] == results["parallel"]
    assert _tree(tmp_path / "serial") == _tree(tmp_path / "parallel")
    assert tuning.load_receipt(tmp_path / "serial" / "receipts" / "synthetic_replay.json")["equal"] is True


# ---- (c) refusals raised in a worker arrive as the serial class, with the same code, message and details -----------

def _refuse_odd(item, shared):  # module level: spawn workers import it by name
    if item % 2: raise Refusal(CONFLICT, f"item {item} refused", {"reason": "odd_item", "item": item})
    return item


def _problem_odd(item, shared):
    if item % 2: raise fail(CONFLICT, f"item {item} refused", details={"reason": "odd_item", "item": item})
    return item


def test_a_worker_refusal_arrives_with_the_serial_class_code_message_and_details():
    with pytest.raises(Refusal) as serial:
        workers.fan_out(workers.SERIAL, _refuse_odd, [0, 1, 2, 3], None, "pnl test")
    with pytest.raises(Refusal) as pooled:
        workers.fan_out(FAN2, _refuse_odd, [0, 1, 2, 3], None, "pnl test")  # item 1 is the earliest failure in order
    assert type(pooled.value) is Refusal
    assert (pooled.value.code, str(pooled.value), pooled.value.details) == (serial.value.code, str(serial.value), serial.value.details)
    assert pooled.value.details == {"reason": "odd_item", "item": 1}


def test_a_worker_ops_error_arrives_with_the_same_problem():
    with pytest.raises(OpsError) as serial:
        workers.fan_out(workers.SERIAL, _problem_odd, [0, 1, 2, 3], None, "pnl test")
    with pytest.raises(OpsError) as pooled:
        workers.fan_out(FAN2, _problem_odd, [0, 1, 2, 3], None, "pnl test")
    assert type(pooled.value) is OpsError
    assert pooled.value.problem == serial.value.problem
    assert str(pooled.value) == str(serial.value)


# ---- (d) admission --------------------------------------------------------------------------------------------------

def _reason(call):
    with pytest.raises(OpsError) as caught:
        call()
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    return caught.value.problem.details["reason"]


@pytest.mark.parametrize("count", [0, True, 1.5])
def test_admit_refuses_invalid_worker_counts(count):
    assert _reason(lambda: workers.admit(count, 0.5, 1.0, 8.0)) == "workers_invalid"


@pytest.mark.parametrize("memory", [(None, 1.0, 8.0), (0.5, 0.0, 8.0), (0.5, 1.0, float("nan")), (0.5, True, 8.0), (-1.0, 1.0, 8.0)])
def test_admit_refuses_missing_zero_or_nan_memory_with_two_workers(memory):
    assert _reason(lambda: workers.admit(2, *memory)) == "workers_invalid"


def test_admit_refuses_a_pool_over_the_enclosing_bound():
    assert _reason(lambda: workers.admit(2, 4.0, 1.0, 8.0)) == "workers_memory"  # 2 * 4 + 1 > 8


def test_admit_admits_an_exact_fit():
    fan = workers.admit(2, 0.5, 1.0, 2.0)  # 2 * 0.5 + 1.0 == 2.0 GiB
    assert fan == workers.FanOut(2, 1 << 29, (2 << 30) - (1 << 30))


def test_admit_one_worker_is_serial_whatever_the_memory():
    assert workers.admit(1, None, None, None) is workers.SERIAL
    assert workers.admit(1, 0.5, 1.0, 8.0) is workers.SERIAL


# ---- (e) run.py: the gate refuses before the factory, and the report stage refuses the worker setting ---------------

def _run_main():
    spec = importlib.util.spec_from_file_location("exp188_run_pn188", RUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _argv(tmp_path, *extra, stage="inner"):
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(EXPECTED), encoding="utf-8")
    return ["--stage", stage, "--out-dir", str(tmp_path / "out"), "--expected", str(expected), "--sources", "pn188_fake_sources:make",
            "--no-ledger", *extra]


@pytest.fixture
def factory_spy(monkeypatch):
    calls = []
    module = types.ModuleType("pn188_fake_sources")

    def make(args):
        calls.append(args)
        return sources()

    module.make = make
    monkeypatch.setitem(sys.modules, "pn188_fake_sources", module)
    return calls


def test_run_py_refuses_workers_without_memory_flags_before_the_factory(tmp_path, monkeypatch, capsys, factory_spy):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    assert run_py.main(_argv(tmp_path, "--workers", "2")) == 2
    refused = json.loads(capsys.readouterr().out)
    assert refused["refused"] == "INVALID_EXPERIMENT_SPEC" and refused["reason"] == "workers_invalid"
    assert factory_spy == [] and not (tmp_path / "out").exists()


def test_run_py_refuses_workers_on_the_report_stage(tmp_path, monkeypatch, capsys, factory_spy):
    run_py = _run_main()
    monkeypatch.setattr(run_py.size_pnl_prereg, "require_preregistration", OK)
    assert run_py.main(_argv(tmp_path, "--workers", "2", "--worker-memory-gb", "0.5", "--parent-memory-gb", "1.0", "--max-rss-gb", "8.0",
                             stage="report")) == 2
    refused = json.loads(capsys.readouterr().out)
    assert refused["refused"] == "INVALID_EXPERIMENT_SPEC" and refused["reason"] == "workers_not_supported"
    assert factory_spy == []
