"""EXP-190 widening W7: the spec's windows block drives the periods, the quarter rules, the CRPS window and the
Stage A and run checks. Synthetic fixtures only. The shifted window (Y0 2018, outer year 2021: periods 2018H2, 2019,
2020, 2021, 14 quarters, accuracy needs 12, calibration needs 7) makes a leftover 2023-2025 literal fail. Oracles are
literals."""
import numpy as np
import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import size_quantile_arm_tables as tables
from experiments import size_quantile_arm_verdict as verdict
from experiments import size_quantile_calibration as calibration
from experiments import size_quantile_run as run_mod
from experiments import size_quantile_stage_a as stage_a
from experiments.experiment_windows import REGISTERED, parse_windows
from tests.v2.research import test_size_quantile_run as runt
from tests.v2.research import test_size_quantile_stage_a as base

QCOLS = ["q10", "q25", "q40", "q50", "q60", "q75", "q90"]
TICKERS = ["AAA", "BBB", "CCC"]
R = 200  # resamples, small for speed
BOTH, NONE = (5, 3), (0, 0)  # (n11, n01) out of ten events: BOTH is B0's own mix, NONE covers worse than B0
SHAPES = {"11": [0.0, 0.5, 0.6, 0.8, 0.9, 1.5, 2.0],  # covers p25-p75 and p10-p90 of y = 1
          "01": [0.0, 1.1, 1.2, 1.3, 1.4, 1.5, 2.0],  # covers p10-p90 only
          "00": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}  # covers neither
SHIFT_BLOCK = {"data_start": "2018-01-01", "emit_from": "2018-07-01", "inner_end": "2021-01-01", "outer_year": 2021,
               "periods": [{"name": "2018H2", "start": "2018-07-01", "end": "2019-01-01"},
                           {"name": "2019", "start": "2019-01-01", "end": "2020-01-01"},
                           {"name": "2020", "start": "2020-01-01", "end": "2021-01-01"},
                           {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}]}
SHIFT = parse_windows({"windows": SHIFT_BLOCK})
SHIFT_PERIODS = ["2018H2", "2019", "2020", "2021"]
SHIFT_QUARTERS = ["2018Q3", "2018Q4", "2019Q1", "2019Q2", "2019Q3", "2019Q4", "2020Q1", "2020Q2", "2020Q3", "2020Q4",
                  "2021Q1", "2021Q2", "2021Q3", "2021Q4"]
SHIFT_2019 = ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]


def qframe(ids, q):
    """Seven QCOLS, indexed by ids, every row scored (reason None)."""
    out = pd.DataFrame(np.asarray(q, float).reshape(len(ids), 7), index=list(ids), columns=QCOLS)
    out["reason"] = None
    return out


def make(per_quarter=4, drop=()):
    """Admitted events in the shifted quarters, ``per_quarter`` each, tickers cycling; quarters in ``drop`` absent."""
    rows = []
    for qi, q in enumerate(SHIFT_QUARTERS):
        if q in drop:
            continue
        start = pd.Period(q, freq="Q").start_time
        for i in range(per_quarter):
            rows.append({"id": f"{q}-{i}", "event_date": start + pd.Timedelta(days=i),
                         "ticker": TICKERS[(qi + i) % 3], "y": 1.0 + 0.1 * i + 0.05 * qi, "m0": 1.5, "m3": 2.0})
    return pd.DataFrame(rows).set_index("id")


def quarter_of(events):
    return events["event_date"].dt.to_period("Q").astype(str).to_numpy()


def perfect(events, bad=()):
    """Arm = the realised move (zero pinball); B0 = move + 1. Quarters in ``bad`` get arm = B0 (a tie)."""
    y = events["y"].to_numpy(float)
    arm = np.repeat(y[:, None], 7, axis=1)
    b0 = arm + 1.0
    hit = np.array([q in bad for q in quarter_of(events)], dtype=bool)
    arm[hit] = b0[hit]
    return qframe(events.index, arm), qframe(events.index, b0)


def shape(events, types):
    """Ten events per quarter: the first n11 take shape "11", the next n01 take "01", the rest "00"."""
    code = {}
    for q in SHIFT_QUARTERS:
        n11, n01 = types[q]
        for i in range(10):
            code[f"{q}-{i}"] = "11" if i < n11 else ("01" if i < n11 + n01 else "00")
    return qframe(events.index, [SHAPES[code[i]] for i in events.index])


def acc_of(bad=(), drop=()):
    events = make(per_quarter=4, drop=drop)
    arm, b0 = perfect(events, bad=bad)
    return tables.evaluate_arm("S", arm, b0, events, resamples=R, windows=SHIFT)


def calib_shift(arm_spec):
    """Calibration block for y = 1 everywhere; arm_spec lists fourteen (n11, n01) pairs, one per shifted quarter."""
    events = make(per_quarter=10)
    events["y"] = 1.0
    arm = shape(events, dict(zip(SHIFT_QUARTERS, arm_spec)))
    b0 = shape(events, {q: BOTH for q in SHIFT_QUARTERS})
    return tables.evaluate_arm("S", arm, b0, events, resamples=R, windows=SHIFT)["calibration"]


# ---------- rules and the period map ----------

@pytest.mark.parametrize("n, want", [(6, (5, 3)), (10, (8, 5)), (13, (11, 7)), (14, (12, 7)), (34, (28, 17))])
def test_required_quarters_are_the_integer_ceilings(n, want):
    assert tables.required_quarters(n) == want


def test_the_rules_take_the_quarter_count_from_the_window():
    periods = {"2018H2": True, "2019": True, "2020": True, "2021": True}
    assert tables.accuracy_rule(periods, 12, (0.0, -1.0), (0.0, -1.0), quarters=14) is True
    assert tables.accuracy_rule(periods, 11, (0.0, -1.0), (0.0, -1.0), quarters=14) is False
    assert tables.calibration_rule({"p25_p75": 7, "p10_p90": 7}, quarters=14) is True
    assert tables.calibration_rule({"p25_p75": 6, "p10_p90": 7}, quarters=14) is False


def test_period_quarters_follow_the_window_and_the_module_constant_is_the_registered_one():
    assert tables.period_quarters(SHIFT) == {
        "2018H2": ("2018Q3", "2018Q4"),
        "2019": ("2019Q1", "2019Q2", "2019Q3", "2019Q4"),
        "2020": ("2020Q1", "2020Q2", "2020Q3", "2020Q4"),
        "2021": ("2021Q1", "2021Q2", "2021Q3", "2021Q4")}
    assert tables.PERIODS == {"2023H2": ("2023Q3", "2023Q4"), "2024": ("2024Q1", "2024Q2", "2024Q3", "2024Q4"),
                              "2025": ("2025Q1", "2025Q2", "2025Q3", "2025Q4")}
    assert tables.period_quarters(REGISTERED) == tables.PERIODS


# ---------- evaluate_arm on the shifted window ----------

def test_tables_and_share_rows_are_exactly_the_shifted_periods_and_fourteen_quarters():
    events = make(per_quarter=4)
    arm, b0 = perfect(events)
    res = tables.evaluate_arm("S", arm, b0, events, resamples=R, windows=SHIFT)
    assert res["share"]["period"].tolist() == SHIFT_PERIODS + ["pooled"]
    t = res["tables"]
    assert t[t["slice"] == "period"]["label"].tolist() == SHIFT_PERIODS
    assert t[t["slice"] == "quarter"]["label"].tolist() == SHIFT_QUARTERS
    assert res["status"] == "testable" and res["not_testable_reasons"] == []


@pytest.mark.parametrize("bad, passed, count", [
    (("2018Q3", "2020Q4"), True, 12),
    (("2018Q3", "2020Q4", "2021Q2"), False, 11),
])
def test_accuracy_needs_twelve_of_the_fourteen_shifted_quarters(bad, passed, count):
    acc = acc_of(bad)["accuracy"]
    assert acc["quarters_below"] == count and acc["passed"] is passed
    assert acc["periods_below"] == {"2018H2": True, "2019": True, "2020": True, "2021": True}


@pytest.mark.parametrize("arm_spec, passed, count", [
    ([BOTH] * 7 + [NONE] * 7, True, 7),
    ([BOTH] * 6 + [NONE] * 8, False, 6),
])
def test_calibration_needs_seven_of_the_fourteen_shifted_quarters(arm_spec, passed, count):
    cal = calib_shift(arm_spec)
    assert cal["quarters_no_worse"] == {"p25_p75": count, "p10_p90": count} and cal["passed"] is passed


def test_a_period_with_no_events_is_not_testable_and_both_rule_flags_are_none():
    res = acc_of(drop=SHIFT_2019)
    assert res["status"] == "not_testable" and res["not_testable_reasons"] == ["2019:period_no_paired_events"]
    assert res["accuracy"]["passed"] is None and res["calibration"]["passed"] is None


def test_judge_arm_lists_the_shifted_periods_and_flags_the_empty_one():
    events = make(per_quarter=4, drop=SHIFT_2019)
    arm, b0 = perfect(events)
    history = pd.DataFrame({"q50": np.full(600, 1.0), "y": np.linspace(0.5, 1.5, 600),
                            "label_available": pd.to_datetime(["2017-12-01"] * 600)})
    res = verdict.judge_arm("Q", arm, b0.assign(bucket=2.0), events, history, resamples=R, windows=SHIFT)
    assert res["conditional"]["periods"]["period"].tolist() == SHIFT_PERIODS
    assert "2019:period_no_paired_events" in res["not_testable_reasons"]
    assert "2019:no_usable_cell" in res["not_testable_reasons"]
    assert res["status"] == "not_testable" and res["verdict"] == "not_testable"


# ---------- CRPS window and in-period ----------

def test_score_crps_exclusion_years_and_the_in_period_dates_follow_the_shifted_window():
    ids = ["a", "b", "c", "d"]
    dates = ["2018-06-30", "2018-07-01", "2021-12-31", "2022-01-01"]  # out, in, in, out
    ends = ["2018-07-01", "2018-07-02", "2022-01-01", "2022-01-02"]
    events = pd.DataFrame({"event_date": dates, "ticker": ["AAA"] * 4, "y": [1.0] * 4, "label_end": ends,
                           "available": ends}, index=ids)
    frame = qframe(ids, np.tile([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1], (4, 1)))
    _, exclusions, _ = calibration.score_crps({"B0": frame}, events, {}, SHIFT)
    rows = [r for r in exclusions if r["arm"] == "B0"]
    assert [r["year"] for r in rows] == [2018, 2019, 2020, 2021]
    assert [r["scored"] for r in rows] == [1, 0, 0, 1]
    assert [r["crps_excluded"] for r in rows] == [1, 0, 0, 1]


def test_in_period_is_emit_from_up_to_outer_end_for_the_shifted_window():
    targets = pd.DataFrame({"event_date": ["2018-06-30", "2018-07-01", "2021-12-31", "2022-01-01"]},
                           index=["a", "b", "c", "d"])
    sealed = {"events": [{"event_id": e} for e in ["a", "b", "c", "d"]]}
    assert stage_a._in_period(sealed, targets, SHIFT) == ["b", "c"]
    assert stage_a._in_period(sealed, targets) == []  # the default is the registered window (2023H2..2025)


# ---------- stage_a_windows ----------

def _spec(windows=SHIFT_BLOCK, periods=SHIFT_PERIODS, quarters=14, share=0.80):
    return {"windows": windows, "stage_a": {"periods": periods, "quarters": quarters, "min_scored_share": share}}


def test_stage_a_windows_accepts_the_shifted_block():
    got = stage_a.stage_a_windows(_spec())
    assert got.outer_year == 2021
    assert got.block() == SHIFT_BLOCK
    assert got.emit_from == "2018-07-01"


def _renamed_h2():
    periods = [{**SHIFT_BLOCK["periods"][0], "name": "2018"}] + SHIFT_BLOCK["periods"][1:]
    return _spec(windows={**SHIFT_BLOCK, "periods": periods}, periods=["2018", "2019", "2020", "2021"])


def _merged():
    periods = [SHIFT_BLOCK["periods"][0],
               {"name": "2019-2020", "start": "2019-01-01", "end": "2021-01-01"}, SHIFT_BLOCK["periods"][3]]
    return _spec(windows={**SHIFT_BLOCK, "periods": periods}, periods=["2018H2", "2019-2020", "2021"])


def _without_windows():
    spec = _spec()
    del spec["windows"]
    return spec


REFUSALS = {
    "no_windows_block": _without_windows,
    "first_period_not_h2": _renamed_h2,
    "two_years_merged": _merged,
    "stage_a_periods_disagree": lambda: _spec(periods=["2018H2", "2019", "2020"]),
    "stage_a_quarters_disagree": lambda: _spec(quarters=13),
    "min_scored_share_zero": lambda: _spec(share=0),
    "min_scored_share_above_one": lambda: _spec(share=1.5),
    "min_scored_share_true": lambda: _spec(share=True),
    "min_scored_share_string": lambda: _spec(share="0.64"),
    "min_scored_share_none": lambda: _spec(share=None),
    "min_scored_share_nan": lambda: _spec(share=float("nan")),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_stage_a_windows_refuses_with_windows_invalid(case):
    with pytest.raises(OpsError) as exc:
        stage_a.stage_a_windows(REFUSALS[case]())
    assert base._refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "windows_invalid")


def test_stage_a_windows_accepts_a_floor_of_0_64_from_the_spec():
    got = stage_a.stage_a_windows(_spec(share=0.64))
    assert got.outer_year == 2021 and got.block() == SHIFT_BLOCK


# ---------- run: the windows check before any artifact ----------

@pytest.mark.parametrize("tickers", [None, 3])
def test_a_spec_without_windows_refuses_before_the_config_is_read_and_writes_nothing(monkeypatch, tmp_path, tickers):
    guard, out = base._guard(tmp_path, windows=None), tmp_path / "out"
    ledger = guard["ledger_path"].read_bytes()
    monkeypatch.setattr(run_mod.sources, "_config", runt._no_config)
    with pytest.raises(OpsError) as exc:
        run_mod.run("cfg.json", out, tickers, **runt._paths(guard))
    assert base._refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "windows_invalid")
    assert not out.exists() and guard["ledger_path"].read_bytes() == ledger


@pytest.mark.parametrize("tickers", [None, 3])
def test_a_computed_y0_other_than_the_emit_from_year_refuses_before_any_artifact_or_fit(monkeypatch, tmp_path, tickers):
    world, guard, out = runt._world(), base._guard(tmp_path), tmp_path / "out"  # registered: emit_from in 2023
    runt._env(monkeypatch, world, out)  # the y0 stub says 2022

    def no_fit(*_args, **_kwargs):
        raise AssertionError("no fit or stage A may run")
    monkeypatch.setattr(run_mod, "fit_walk_forward", no_fit)
    monkeypatch.setattr(run_mod, "run_stage_a", no_fit)
    with pytest.raises(OpsError) as exc:
        run_mod.run("cfg.json", out, tickers, **runt._paths(guard))
    assert base._refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "windows_invalid")
    assert "2022" in str(exc.value) and "2023" in str(exc.value)
    assert not out.exists()


def test_run_stage_a_refuses_a_spec_without_windows_before_any_fetch_or_fit(monkeypatch, tmp_path):
    world, guard, out = base._world(), base._guard(tmp_path, windows=None), tmp_path / "out"
    reads, fetched = base._spy(monkeypatch, world), []
    with pytest.raises(OpsError) as exc:
        base._run(world, out, guard, calls=fetched)
    assert base._refusal(exc) == ("INVALID_EXPERIMENT_SPEC", "windows_invalid")
    assert reads == [] and fetched == [] and not out.exists()


def test_a_non_registered_window_drives_the_periods_keys_shares_and_crps_years_end_to_end(monkeypatch, tmp_path):
    world = base._world()
    guard, out = base._guard(tmp_path, windows=base.WINDOWS_2022, quarters=14), tmp_path / "out"
    base._install(monkeypatch, world)
    doc = base._run(world, out, guard)
    assert doc["inputs"]["windows"] == base.WINDOWS_2022
    assert doc["unlabelled_in_period"] == {"2022": 0, "2023": 0, "2024": 0, "2025": 0}
    assert sorted(r["year"] for r in doc["crps_exclusions"] if r["arm"] == "Q") == [2022, 2023, 2024, 2025]
    periods = ["2022H2", "2023", "2024", "2025", "pooled"]
    for arm in ("Q", "Q_raw"):
        assert [r["period"] for r in doc["arms"][arm]["share"]] == periods
    for name in ("S", "B1", "B2", "B3"):
        assert [r["period"] for r in doc["reported"][name]["share"]] == periods
    # 150 events a month in 2022-2025: 900 in 2022H2 (July to December), 1800 in each calendar year
    assert {r["period"]: r["admitted"] for r in doc["arms"]["Q"]["share"]} == {
        "2022H2": 900, "2023": 1800, "2024": 1800, "2025": 1800, "pooled": 6300}


def test_the_spec_floor_of_0_64_reaches_the_report_through_the_driver(monkeypatch, tmp_path):
    world = base._world()
    # The first 252 of the 900 events in 2022H2 get no production row, so B0 has no forecast for them: 648 paired,
    # 648 / 900 = 0.72, which clears the 0.64 floor. At 0.80 this period would be below the floor. The arm scores all 900.
    in_2022h2 = sorted(e["id"] for e in world["events"] if "2022-07-01" <= e["date"] < "2023-01-01")
    lost = frozenset(in_2022h2[:252])
    base._install(monkeypatch, world)
    guard = base._guard(tmp_path / "floor0.64", windows=base.WINDOWS_2022, quarters=14, min_scored_share=0.64)
    doc = base._run(world, tmp_path / "floor0.64" / "out", guard, production_missing=lost)
    row = next(r for r in doc["arms"]["Q"]["share"] if r["period"] == "2022H2")
    assert (row["admitted"], row["paired"]) == (900, 648)
    assert row["share"] == pytest.approx(0.72)
    assert row["below_floor"] is False
    assert "2022H2:scored_share_below_floor" not in doc["arms"]["Q"]["not_testable_reasons"]
    # The same floor must reach the reported baseline tables, not only the arm.
    b1 = next(r for r in doc["reported"]["B1"]["share"] if r["period"] == "2022H2")
    assert (b1["admitted"], b1["paired"]) == (900, 648)
    assert b1["below_floor"] is False
    assert "2022H2:scored_share_below_floor" not in doc["reported"]["B1"]["not_testable_reasons"]
