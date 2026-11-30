"""EXP-191 BC tests (size_mw_bias, design 2.1): the monthly ratio on hand-written rows, the later and scaled forms, the spec block,
and the prepare and inner gates on the synthetic worlds of the prepare and inner tests. Expected values are hand-written or hashed
from hand-written lists; nothing here calls the code under test to make an oracle. Synthetic only: tmp_path, no ledger, no data/."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from experiments import experiment_windows, size_mw_bias as bias, size_mw_inner as inner, size_mw_prepare as prepare, size_mw_qraw as qraw, size_pnl_readers as readers, size_pnl_receipts as receipts
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as f_run
from tests.v2.research.test_size_mw_inner import _inner, _narrow, _prepare, _refused, _world  # noqa: F401
from tests.v2.research.test_size_mw_outer import _inner_done, _outer, _with_march, pools  # noqa: F401
from tests.v2.research.test_size_mw_prepare import QPINS, RECEIPT, _set_table, _table, isolated  # noqa: F401
from tests.v2.research.test_size_pnl_driver import sources
from tests.v2.research.test_size_width_f_run import m0, stubbed  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]
CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
SPEC = ROOT / "experiments" / "EXP-191_model_x_width_short_vol" / "spec.yaml"
MAR = pd.Period("2025-03", "M")
PLAN_MAR = pd.DataFrame({"event_date": pd.to_datetime(["2025-03-14"]), "entry_date": pd.to_datetime(["2025-03-14"])})  # C = 2025-03-01
RULE = {"design": "2.1", "read_from": "2022-01-01", "window_months": 12, "min_n": 500, "fallback_ratio": 1.0, "statistic": "sum(abs_move)/sum(f_M0)"}


def _prod(rows):
    """Production rows (event_id, event_date, pred_move) as the reader returns them."""
    return pd.DataFrame({"event_date": pd.to_datetime([d for _, d, _ in rows]), "pred_move": [float(f) for _, _, f in rows], "pred_crush": -10.0},
                        index=pd.Index([e for e, _, _ in rows], name="event_id"))


def _lab(rows):
    """Labels (event_id, abs_move, available) as the label reader returns them, with the printed columns."""
    return pd.DataFrame({"abs_move": [float(y) for _, y, _ in rows], "crush_pct_iv30": -10.0, "available": [a for _, _, a in rows]},
                        index=pd.Index([e for e, _, _ in rows], name="event_id"))


@pytest.fixture
def min_n_one(monkeypatch):
    monkeypatch.setattr(bias, "MIN_N", 1)


@pytest.fixture(autouse=True)
def _narrow_grid(monkeypatch):  # the width grid of the inner and outer stages is narrowed as in their modules (S3 runs all ten widths otherwise)
    _narrow(monkeypatch)


# ---- constants, model id, spec block ---------------------------------------------------

def test_the_constants_equal_the_spec_block_and_its_rows_text_names_the_read_start():
    block = yaml.safe_load(SPEC.read_text(encoding="utf-8"))["bias_correction"]
    assert bias.ARM == "BC" and bias.READ_FROM == "2022-01-01" and "2022-01-01" in block["rows"]
    assert bias.WINDOW_MONTHS == block["window_months"] == 12 and bias.MIN_N == block["min_n"] == 500
    assert bias.FALLBACK == block["fallback_ratio"] == 1.0 and block["clip"] is False


def test_model_id_is_the_hash_of_the_m0_id_and_the_hand_written_rule():
    m0_id = "sha256:" + "a" * 64
    expected = content_hash({"source": "bias_correction", "m0_model_id": m0_id, "rule": dict(RULE)})
    assert bias.model_id(m0_id) == expected
    assert bias.model_id(m0_id) != m0_id and bias.model_id(m0_id) != bias.model_id("sha256:" + "b" * 64)


# ---- the monthly ratio ------------------------------------------------------------------

def test_the_ratio_is_the_sum_of_labels_over_the_sum_of_forecasts_not_a_mean_of_ratios(min_n_one):
    prod = _prod([("A", "2024-04-01", 1.0), ("B", "2024-05-01", 10.0)])
    entry = bias.ratio(prod, _lab([("A", 2.0, "2024-04-02"), ("B", 5.0, "2024-05-02")]), PLAN_MAR, MAR)
    assert entry["n"] == 2 and entry["sum_y"] == 7.0 and entry["sum_f"] == 11.0
    assert entry["r"] == pytest.approx(7.0 / 11.0, rel=1e-12) and entry["r"] != pytest.approx(1.25)  # the mean of 2 and 0.5 is not the ratio
    assert entry["bias_fallback"] is False and entry["month"] == "2025-03" and entry["label_cutoff"] == "2025-03-01"
    assert entry["window_start"] == "2024-03-01" and entry["window_end"] == "2025-03-01"


def test_the_window_includes_s_minus_twelve_months_and_excludes_the_day_before_and_the_month_start(min_n_one):
    prod = _prod([("W0", "2024-02-29", 1.0), ("W1", "2024-03-01", 2.0), ("W2", "2025-02-28", 3.0), ("W3", "2025-03-01", 4.0)])
    lab = _lab([("W0", 100.0, "2024-03-01"), ("W1", 20.0, "2024-03-02"), ("W2", 30.0, "2025-02-28"), ("W3", 40.0, "2025-03-02")])
    entry = bias.ratio(prod, lab, PLAN_MAR, MAR)
    assert entry["n"] == 2 and entry["sum_y"] == 50.0 and entry["sum_f"] == 5.0 and entry["r"] == pytest.approx(10.0)


def test_the_window_is_clamped_to_the_read_start_so_a_month_before_it_is_empty_and_a_later_month_keeps_twelve(min_n_one):
    plan_mar22 = pd.DataFrame({"event_date": pd.to_datetime(["2022-03-14"]), "entry_date": pd.to_datetime(["2022-03-14"])})  # C = 2022-03-01
    entry = bias.ratio(_prod([("J", "2022-02-10", 2.0)]), _lab([("J", 3.0, "2022-02-11")]), plan_mar22, pd.Period("2022-03", "M"))
    assert entry["window_start"] == "2022-01-01" and entry["window_end"] == "2022-03-01" and entry["label_cutoff"] == "2022-03-01"
    assert entry["n"] == 1 and entry["sum_y"] == 3.0 and entry["sum_f"] == 2.0 and entry["r"] == pytest.approx(1.5) and entry["bias_fallback"] is False
    plan_jun21 = pd.DataFrame({"event_date": pd.to_datetime(["2021-06-14"]), "entry_date": pd.to_datetime(["2021-06-14"])})  # C = 2021-06-01
    before = bias.ratio(_prod([]).astype({"pred_move": float}), _lab([]).astype({"available": object}), plan_jun21, pd.Period("2021-06", "M"))
    assert before["window_start"] == before["window_end"] == "2021-06-01" and before["n"] == 0 and before["r"] == 1.0 and before["bias_fallback"] is True
    plan_mar23 = pd.DataFrame({"event_date": pd.to_datetime(["2023-03-14"]), "entry_date": pd.to_datetime(["2023-03-14"])})  # C = 2023-03-01
    later = bias.ratio(_prod([]).astype({"pred_move": float}), _lab([]).astype({"available": object}), plan_mar23, pd.Period("2023-03", "M"))
    assert later["window_start"] == "2022-03-01" and later["window_end"] == "2023-03-01"




def test_a_label_available_on_the_cutoff_is_excluded_and_the_day_before_is_included(min_n_one):
    prod = _prod([("X", "2025-02-20", 2.0), ("Y", "2025-02-21", 3.0)])
    entry = bias.ratio(prod, _lab([("X", 8.0, "2025-03-01"), ("Y", 6.0, "2025-02-28")]), PLAN_MAR, MAR)  # X is available on C = 2025-03-01
    assert entry["n"] == 1 and entry["sum_y"] == 6.0 and entry["sum_f"] == 3.0 and entry["r"] == pytest.approx(2.0)


def test_a_first_entry_early_in_the_month_moves_the_cutoff_before_the_month_start(min_n_one):
    plan = pd.DataFrame({"event_date": pd.to_datetime(["2025-03-03"]), "entry_date": pd.to_datetime(["2025-03-03"])})  # session before: Fri 2025-02-28
    prod = _prod([("Z", "2025-02-10", 4.0), ("Q", "2025-02-15", 4.0), ("E", "2025-02-20", 4.0)])
    entry = bias.ratio(prod, _lab([("Z", 2.0, "2025-02-27"), ("Q", 9.0, "2025-03-01"), ("E", 7.0, "2025-02-28")]), plan, MAR)
    assert entry["label_cutoff"] == "2025-02-28" and entry["n"] == 1 and entry["sum_y"] == 2.0 and entry["r"] == pytest.approx(0.5)


def test_zero_and_negative_forecasts_are_excluded(min_n_one):
    prod = _prod([("F0", "2025-02-01", 0.0), ("FN", "2025-02-02", -1.0), ("FP", "2025-02-03", 2.0)])
    entry = bias.ratio(prod, _lab([("F0", 9.0, "2025-02-02"), ("FN", 9.0, "2025-02-03"), ("FP", 3.0, "2025-02-04")]), PLAN_MAR, MAR)
    assert entry["n"] == 1 and entry["sum_y"] == 3.0 and entry["sum_f"] == 2.0 and entry["r"] == pytest.approx(1.5)


def test_a_ratio_above_one_is_not_clipped(min_n_one):
    entry = bias.ratio(_prod([("H", "2025-02-03", 1.0)]), _lab([("H", 3.0, "2025-02-04")]), PLAN_MAR, MAR)
    assert entry["r"] == pytest.approx(3.0) and entry["bias_fallback"] is False


def test_499_rows_fall_back_to_one_and_500_rows_give_the_hand_ratio():
    ids = [f"R{i:03d}" for i in range(501)]
    prod_rows = [(e, "2025-02-03", 2.0) for e in ids]
    lab_rows = [(e, 3.0, "2025-02-04") for e in ids]
    short = bias.ratio(_prod(prod_rows[:499]), _lab(lab_rows[:499]), PLAN_MAR, MAR)
    assert short["n"] == 499 and short["sum_y"] == 1497.0 and short["sum_f"] == 998.0
    assert short["bias_fallback"] is True and short["r"] == 1.0
    full = bias.ratio(_prod(prod_rows[:500]), _lab(lab_rows[:500]), PLAN_MAR, MAR)
    assert full["n"] == 500 and full["sum_y"] == 1500.0 and full["sum_f"] == 1000.0
    assert full["bias_fallback"] is False and full["r"] == pytest.approx(1.5)


def test_no_rows_is_a_fallback_whatever_min_n_is(min_n_one):
    entry = bias.ratio(_prod([]).astype({"pred_move": float}), _lab([]).astype({"available": object}), PLAN_MAR, MAR)
    assert entry["n"] == 0 and entry["sum_y"] == 0.0 and entry["sum_f"] == 0.0 and entry["r"] == 1.0 and entry["bias_fallback"] is True


def test_the_row_order_of_the_inputs_does_not_change_the_entry(min_n_one):
    rows = [("A", "2024-04-01", 1.0), ("B", "2024-05-01", 10.0)]
    lab = [("A", 2.0, "2024-04-02"), ("B", 5.0, "2024-05-02")]
    forward = bias.ratio(_prod(rows), _lab(lab), PLAN_MAR, MAR)
    backward = bias.ratio(_prod(rows[::-1]), _lab(lab[::-1]), PLAN_MAR, MAR)
    assert forward == backward


def test_one_changed_available_date_changes_the_rows_hash(min_n_one):
    rows = [("A", "2024-04-01", 1.0), ("B", "2024-05-01", 10.0)]
    base_entry = bias.ratio(_prod(rows), _lab([("A", 2.0, "2024-04-02"), ("B", 5.0, "2024-05-02")]), PLAN_MAR, MAR)
    moved = bias.ratio(_prod(rows), _lab([("A", 2.0, "2024-04-02"), ("B", 5.0, "2024-05-03")]), PLAN_MAR, MAR)
    assert base_entry["rows_sha256"] != moved["rows_sha256"] and base_entry["r"] == moved["r"]


def test_the_rows_hash_is_the_hash_of_the_hand_written_sorted_rows(min_n_one):
    entry = bias.ratio(_prod([("B", "2024-05-01", 10.0), ("A", "2024-04-01", 1.0)]), _lab([("B", 5.0, "2024-05-02"), ("A", 2.0, "2024-04-02")]), PLAN_MAR, MAR)
    expected = content_hash([["A", "2024-04-01", 1.0, 2.0, "2024-04-02"], ["B", "2024-05-01", 10.0, 5.0, "2024-05-02"]])
    assert entry["rows_sha256"] == expected


def test_bc_rows_are_the_readers_coverage_and_the_facts_rule_is_never_applied(monkeypatch, min_n_one):
    def no_facts(ids):
        raise AssertionError("BC applies no facts rule")
    e0 = pd.DataFrame({"event_id": ["E0"], "pred_abs_move": [3.0], "pred_iv_crush_30": [-12.0], "horizon_sessions": [1],
                       "abs_move": [4.0], "crush_pct_iv30": [-10.0], "available_as_of_date": ["2022-08-11"]})  # admitted 2022-08-10, not in the plan
    real = sources().fetch

    def fetch(columns, ids):
        return pd.concat([real(columns, ids), e0[e0["event_id"].isin(list(ids))]], ignore_index=True)
    admitted = readers.Admitted({"events": pd.DataFrame({"event_id": ["E0", "E1", "E2", "E3", "E4"],
                                                         "event_date": pd.to_datetime(["2022-08-10", "2023-06-10", "2024-08-07", "2025-01-15", "2025-02-12"])}),
                                 "excluded": {}})
    body, _labels = bias.fixed(sources(admitted=admitted, fetch=fetch, facts=no_facts), experiment_windows.REGISTERED)
    jun = body["months"]["2023-06"]  # window [2022-06-01, 2023-06-01) holds E0 alone; cutoff 2023-06-01
    assert jun["window_start"] == "2022-06-01" and jun["label_cutoff"] == "2023-06-01"
    assert jun["n"] == 1 and jun["sum_y"] == 4.0 and jun["sum_f"] == 3.0 and jun["r"] == pytest.approx(4.0 / 3.0) and jun["bias_fallback"] is False


# ---- later() and scale() -----------------------------------------------------------------

def test_later_computes_a_plan_month_the_caller_never_visits_and_skips_the_fixed_ones(min_n_one):
    plan = pd.DataFrame({"event_date": pd.to_datetime(["2025-01-10", "2025-02-10", "2025-03-10", "2025-04-10"]),
                         "entry_date": pd.to_datetime(["2025-01-12", "2025-02-12", "2025-03-14", "2025-04-14"])})
    prod = _prod([("P1", "2024-03-15", 2.0), ("P2", "2025-01-10", 4.0), ("P3", "2025-02-05", 1.0)])
    lab = _lab([("P1", 3.0, "2024-03-16"), ("P2", 2.0, "2025-01-11"), ("P3", 1.0, "2025-02-06")])
    entries = {"2025-01": {"month": "2025-01", "r": 0.25}}
    bias.later(entries, prod, lab, plan, 2025, MAR)  # the loop visits March only; February is still computed
    assert entries["2025-01"] == {"month": "2025-01", "r": 0.25}  # the fixed month is not recomputed
    assert entries["2025-02"]["r"] == pytest.approx(5.0 / 6.0) and entries["2025-02"]["n"] == 2  # P1 and P2 (P3 is dated in February)
    assert entries["2025-03"]["r"] == pytest.approx(6.0 / 7.0) and entries["2025-03"]["n"] == 3
    assert "2025-04" not in entries  # after the period


def test_scale_uses_each_rows_own_month_and_gives_nan_for_a_month_without_an_entry():
    frame = pd.DataFrame({"event_date": pd.to_datetime(["2025-01-10", "2025-03-05", "2025-04-02"]), "pred_move": [10.0, 20.0, 30.0], "pred_abs_move": [1.0, 2.0, 3.0]},
                         index=pd.Index(["a", "b", "c"], name="event_id"))
    out = bias.scale(frame, {"2025-01": {"r": 0.5}, "2025-03": {"r": 2.0}}, ("pred_move", "pred_abs_move"))
    assert out["pred_move"].tolist()[:2] == [5.0, 40.0] and np.isnan(out["pred_move"].iloc[2])
    assert out["pred_abs_move"].tolist()[:2] == [0.5, 4.0] and np.isnan(out["pred_abs_move"].iloc[2])
    assert frame["pred_move"].tolist() == [10.0, 20.0, 30.0]  # the input is not changed


# ---- prepare: the bias_ratio receipt, the scaled population, the label gate ----------------

def _reason(exc):
    return (exc.problem.details if isinstance(exc, OpsError) else exc.details)["reason"]


def test_prepare_writes_the_hand_ratios_and_scales_bc_per_month(tmp_path, monkeypatch, min_n_one):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    ratios = receipts.load_receipt(out / "receipts" / "bias_ratio.json")
    assert set(ratios["months"]) == {"2023-06", "2024-08", "2025-01"}  # the fixed months: plan months from 2023-01 through January 2025
    assert ratios["months"]["2023-06"]["n"] == 0 and ratios["months"]["2023-06"]["r"] == 1.0 and ratios["months"]["2023-06"]["bias_fallback"] is True
    assert ratios["months"]["2024-08"]["n"] == 0 and ratios["months"]["2024-08"]["r"] == 1.0
    jan = ratios["months"]["2025-01"]  # the window 2024-01-01..2025-01-01 holds E2 only: production 5.0 and label 4.0
    assert jan["n"] == 1 and jan["sum_y"] == 4.0 and jan["sum_f"] == 5.0 and jan["r"] == pytest.approx(0.8) and jan["bias_fallback"] is False
    assert jan["window_start"] == "2024-01-01" and jan["window_end"] == "2025-01-01" and jan["label_cutoff"] == "2025-01-01"
    assert jan["rows_sha256"] == content_hash([["E2", "2024-08-07", 5.0, 4.0, "2024-08-08"]])
    frame = pd.read_parquet(out / "population.parquet")
    assert frame["f_BC"].tolist()[:3] == pytest.approx([5.0, 6.0, 5.6]) and np.isnan(frame["f_BC"].iloc[3])  # r * f_M0 by own month; E4 is 2025-02
    body = json.loads((out / "receipts" / "population.json").read_text(encoding="utf-8"))
    assert body["bias_ratio"] == ratios["content_hash"]
    m0_id = body["arms"]["M0"]["model_id"]
    assert body["arms"]["BC"]["model_id"] == content_hash({"source": "bias_correction", "m0_model_id": m0_id, "rule": {**RULE, "min_n": 1}})  # MIN_N is 1 here
    assert body["arms"]["BC"]["bindings"] == body["arms"]["M0"]["bindings"]


def test_a_label_without_crush_pct_iv30_is_excluded_from_the_bc_window(tmp_path, monkeypatch, min_n_one):
    _set_table(monkeypatch, _table())
    real = sources()

    def fetch(columns, ids):  # E2 keeps its finite abs_move and loses its crush label, so the label reader drops it
        out = real.fetch(columns, ids).copy()
        out.loc[out["event_id"] == "E2", "crush_pct_iv30"] = np.nan
        return out

    out = tmp_path / "out"
    prepare.run(sources(fetch=fetch), out, prereg=lambda: RECEIPT)
    jan = receipts.load_receipt(out / "receipts" / "bias_ratio.json")["months"]["2025-01"]  # the window holds E2 only, and E2 has no usable label
    assert jan["n"] == 0 and jan["r"] == 1.0 and jan["bias_fallback"] is True


def test_prepare_with_the_real_min_n_falls_back_everywhere_and_publishes_one_for_bc(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    out = tmp_path / "out"
    prepare.run(sources(), out, prereg=lambda: RECEIPT)
    frame = pd.read_parquet(out / "population.parquet")
    assert frame["f_BC"].tolist()[:3] == [5.0, 6.0, 7.0]  # every month has under 500 rows: r = 1.0


def test_prepare_never_reads_an_abs_move_dated_in_2025(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    src = sources()
    asked = []

    def fetch(columns, ids):
        if "abs_move" in columns: asked.extend(str(i) for i in ids)
        return src.fetch(columns, ids)
    prepare.run(dataclasses.replace(src, fetch=fetch), tmp_path / "out", prereg=lambda: RECEIPT)
    assert asked and not {"E3", "E4"} & set(asked)


def test_a_bad_label_refuses_prepare_and_writes_nothing(tmp_path, monkeypatch):
    _set_table(monkeypatch, _table())
    src = sources()

    def fetch(columns, ids):
        out = src.fetch(columns, ids).copy()
        out.loc[out["event_id"] == "E2", "available_as_of_date"] = "2024-08-07"  # not strictly after its event date
        return out
    out = tmp_path / "out"
    with pytest.raises((OpsError, Refusal)) as caught:
        prepare.run(dataclasses.replace(src, fetch=fetch), out, prereg=lambda: RECEIPT)
    assert _reason(caught.value) == "label_availability_missing" and caught.value.code == CONFLICT
    assert not out.exists()


# ---- inner: the BC population's bias_ratio gate -------------------------------------------

def test_a_missing_bias_receipt_refuses_bc_population_missing_and_writes_nothing(tmp_path, monkeypatch, m0, stubbed):  # noqa: F811
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    (out / "receipts" / "bias_ratio.json").unlink()
    calls = []
    assert _refused("population_missing", lambda: _inner(src, out, frames, pins, receipt, model="BC", calls=calls)).code == CONFLICT
    assert not (out / "models").exists() and calls == []


def test_a_tampered_bias_receipt_refuses_bc_population_changed_and_writes_nothing(tmp_path, monkeypatch, m0, stubbed):  # noqa: F811
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    (out / "receipts" / "bias_ratio.json").write_text("{}", encoding="utf-8")  # no content_hash: unreadable
    calls = []
    assert _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, model="BC", calls=calls)).code == CONFLICT
    assert not (out / "models").exists() and calls == []


@pytest.mark.parametrize("model", ["M0", "BC"])
def test_a_self_consistent_bias_receipt_that_differs_refuses_population_changed_for_m0_and_bc(tmp_path, monkeypatch, m0, stubbed, model):  # noqa: F811
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    path = out / "receipts" / "bias_ratio.json"
    body = {k: v for k, v in receipts.load_receipt(path).items() if k != "content_hash"}
    month = sorted(body["months"])[0]
    assert body["months"][month]["r"] == 1.0  # every month of this world falls back to 1.0 at the real MIN_N
    body["months"][month]["r"] = 0.5  # a self-consistent receipt: its content_hash is recomputed, so only population.json can tell
    path.unlink()  # write_receipt replays an existing receipt read-only, so the old file must go first
    receipts.write_receipt(path, body)
    calls = []
    assert _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, model=model, calls=calls)).code == CONFLICT
    assert not (out / "models").exists() and calls == []


# ---- the driver: BC's inner and outer stages through the stage runs, on F worlds patched in the test ---------------------
# Hand numbers: M0 forecasts 6.0 and labels 4.0 on every event, production 6.0 (LABELS), each label available the day after its
# event; MIN_N is 1. A month's window is [month - 12 months, month); its label cutoff C is the month start in these worlds.

EXPIRY_DAYS = 39  # each planned event's listed expiry, 39 days after its entry, as the quote fixtures' expiries are


def _world_of(monkeypatch, plan_rows, extra=()):
    """The F world of test_size_width_f_run on the plan ``plan_rows`` (id, ticker, entry, exit), plus ``extra`` admitted events that
    no plan row uses (id, event_date, available). Quote listings cover each planned entry and exit. Patched before the world is
    built: the m0 fixture and the sources read PLAN, IDS, ADMITTED, LABELS, FACTS and _frames when they are built."""
    plan = qt._plan(*plan_rows)
    ids = list(plan["event_id"])
    all_ids = ids + [e for e, _d, _a in extra]
    dates = list(pd.to_datetime(plan["event_date"])) + [pd.Timestamp(d) for _e, d, _a in extra]
    available = [(d + pd.Timedelta(days=1)).date().isoformat() for d in dates[:len(ids)]] + [a for _e, _d, a in extra]
    labels = pd.DataFrame({"event_id": all_ids, "pred_abs_move": 6.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1, "abs_move": 4.0,
                           "crush_pct_iv30": -10.0, "available_as_of_date": available})
    listed = {}
    for row in plan.to_dict("records"):
        expiry = (row["entry_date"] + pd.Timedelta(days=EXPIRY_DAYS)).date().isoformat()
        listed[(row["ticker"], row["entry_date"])] = expiry
        listed[(row["ticker"], row["exit_date"])] = expiry

    def frames():
        return {(t, d): qt._listing(t, d.date().isoformat(), expiry=expiry, quotes=f_run.TIGHT) for (t, d), expiry in listed.items()}
    monkeypatch.setattr(f_run, "PLAN", plan)
    monkeypatch.setattr(f_run, "IDS", ids)
    monkeypatch.setattr(f_run, "ADMITTED", readers.Admitted({"events": pd.DataFrame({"event_id": all_ids, "event_date": pd.to_datetime(dates)}), "excluded": {}}))
    monkeypatch.setattr(f_run, "LABELS", labels)
    monkeypatch.setattr(f_run, "FACTS", pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(all_ids, name="event_id")))
    monkeypatch.setattr(f_run, "_frames", frames)
    # the Q_raw stub of the autouse fixture covers only the older tests' E1..E4: cover every id of this world with a finite value
    monkeypatch.setattr(qraw, "load_fits", lambda fits_dir, pins: (dict(QPINS), [(e, 4.0) for e in all_ids]))
    return plan


# Y (2024-01-10), E1 (2024-02-06), E2 (2024-03-05) are inner months; E3 and E4 are dated 2025-02-06 (the outer year).
INNER_PLAN = (("Y", "AAA", "2024-01-09", "2024-01-12"), ("E1", "BBB", "2024-02-05", "2024-02-08"), ("E2", "AAA", "2024-03-04", "2024-03-07"),
              ("E3", "AAA", "2025-02-05", "2025-02-08"), ("E4", "BBB", "2025-02-05", "2025-02-08"))


def test_bc_inner_pool_rows_carry_their_own_months_ratio_and_the_scored_file_holds_it(tmp_path, monkeypatch, request, stubbed, min_n_one):  # noqa: F811
    _world_of(monkeypatch, INNER_PLAN)
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, request.getfixturevalue("m0"))
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)  # M0 first: the reference BC is checked against
    real_build, captured = inner.build_pool, []

    def recording_build(rows, labels, **kw):  # records the pool's rows and labels, then calls the real build_pool (floor included)
        captured.append((rows.copy(), labels.copy()))
        return real_build(rows, labels, **kw)
    monkeypatch.setattr(inner, "build_pool", recording_build)
    summary = _inner(src, out, frames, pins, receipt, model="BC")
    assert summary == {"stage": "inner", "model": "BC", "months": 3, "output_months": 3}
    # r(2024-01) has no window rows: 1.0. r(2024-02) holds Y alone (sum_y 4, sum_f 6): 2/3. The pool of 2024-02 is [Y]; of 2024-03, [Y, E1].
    own_month_move = {"Y": 6.0 * 1.0, "E1": 6.0 * (4.0 / 6.0)}
    assert sorted(len(rows) for rows, _labels in captured) == [0, 1, 2]
    for rows, _labels in captured:
        for eid, move in zip(rows.index.astype(str), rows["pred_move"]):
            assert move == pytest.approx(own_month_move[eid], rel=1e-12)
    mdir = out / "models" / "BC"
    for month, eid, move in (("2024-01", "Y", 6.0), ("2024-02", "E1", 4.0), ("2024-03", "E2", 4.0)):
        scored = pd.read_parquet(mdir / "scored" / f"{month}.parquet")
        rows = scored[scored["event_id"].astype(str) == eid]
        assert not rows.empty and np.allclose(rows["f_BC"].to_numpy(float), move)
    body = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")
    m0_id = receipts.load_receipt(out / "receipts" / "population.json")["arms"]["M0"]["model_id"]
    assert body["model"] == "BC" and body["arms"] == ["BC"] and set(body["months"]) == {"2024-01", "2024-02", "2024-03"}
    assert body["model_id"] == content_hash({"source": "bias_correction", "m0_model_id": m0_id, "rule": {**RULE, "min_n": 1}})


def test_bc_inner_before_m0s_inner_refuses_reference_missing_and_writes_nothing(tmp_path, monkeypatch, m0, stubbed):  # noqa: F811
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    calls = []
    exc = _refused("reference_missing", lambda: _inner(src, out, frames, pins, receipt, model="BC", calls=calls))
    assert exc.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert not (out / "models").exists() and calls == []


W_PLAN = (("W", "AAA", "2023-06-09", "2023-06-12"), ("E1", "BBB", "2024-02-05", "2024-02-08"), ("E3", "AAA", "2025-02-05", "2025-02-08"))
E0 = ("E0", "2022-08-10")  # admitted, not planned: 2022 is before the inner window, so only BC reads its label


def test_a_label_only_bc_reads_refuses_bc_population_changed_and_m0_still_runs(tmp_path, monkeypatch, request, stubbed, min_n_one):  # noqa: F811
    _world_of(monkeypatch, W_PLAN, extra=[(*E0, "2022-08-11")])  # E0 falls in the window of 2023-06 alone: r = 4/6 there
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, request.getfixturevalue("m0"))
    _prepare(src, out, receipt)
    labels = f_run.LABELS
    monkeypatch.setattr(f_run, "LABELS", labels.assign(abs_move=labels["abs_move"].where(labels["event_id"] != "E0", 5.0)))  # E0 moves after prepare
    calls = []
    assert _refused("population_changed", lambda: _inner(src, out, frames, pins, receipt, model="BC", calls=calls)).code == CONFLICT
    assert calls == [] and not (out / "models").exists()
    assert _inner(src, out, frames, pins, receipt) == {"stage": "inner", "model": "M0", "months": 2, "output_months": 1}  # W (2023-06) is history


def test_a_2022_label_with_a_bad_date_refuses_prepare_label_availability_missing_and_writes_nothing(tmp_path, monkeypatch, request):  # noqa: F811
    _world_of(monkeypatch, W_PLAN, extra=[(*E0, "2022-08-10")])  # available on its own event day: not strictly after it
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, request.getfixturevalue("m0"))
    assert _refused("label_availability_missing", lambda: _prepare(src, out, receipt)).code == CONFLICT
    assert not out.exists()


def test_bc_outer_freezes_each_month_on_its_own_ratio_and_binds_the_bias_ratios(tmp_path, monkeypatch, request, stubbed, pools, min_n_one):  # noqa: F811
    plan = qt._plan(("E1", "AAA", "2024-02-05", "2024-02-08"), ("E2", "BBB", "2024-02-05", "2024-02-08"),
                    ("E3", "AAA", "2025-02-05", "2025-02-08"), ("E4", "BBB", "2025-03-05", "2025-03-08"))  # E4 in March 2025
    monkeypatch.setattr(f_run, "PLAN", plan)
    monkeypatch.setattr(f_run, "ADMITTED", readers.Admitted({"events": pd.DataFrame({"event_id": f_run.IDS, "event_date": plan["event_date"].to_numpy()}), "excluded": {}}))
    labels = f_run.LABELS.assign(available_as_of_date=(plan["event_date"] + pd.Timedelta(days=1)).dt.date.astype(str).to_numpy())
    monkeypatch.setattr(f_run, "LABELS", labels.assign(abs_move=labels["abs_move"].where(labels["event_id"] != "E3", 10.0)))  # E3's label is 10.0
    monkeypatch.setattr(f_run, "_frames", _with_march(f_run._frames))
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, request.getfixturevalue("m0"))
    mdir = out / "models"
    _outer(src, out, frames, pins, receipt)  # M0 first: the reference BC is checked against
    assert "bias_ratios" not in receipts.load_receipt(mdir / "M0" / "receipts" / "outer_summary.json")
    mark, seen, real_fetch = len(pools), [], src.fetch

    def fetch(columns, ids):
        if "abs_move" in columns and "E3" in ids: seen.append((mdir / "BC" / "months" / "2025-02.parquet").exists())
        return real_fetch(columns, ids)
    real_sim, fed = f_run._sim, []  # every event the stubbed simulate is handed during the BC outer run, with its forecasts

    def recording_sim(chunk_, events, pool, **kw):
        fed.extend(zip(events["event_id"].astype(str), events["pred_move"], events["pred_abs_move"]))
        return real_sim(chunk_, events, pool, **kw)
    monkeypatch.setattr(f_run, "_sim", recording_sim)
    summary = _outer(dataclasses.replace(src, fetch=fetch), out, frames, pins, receipt, model="BC")
    assert summary == {"stage": "outer", "model": "BC", "months": 2, "output_months": 2}
    assert seen and seen[0] is True  # E3's label is first read after the 2025-02 month is frozen
    fed_by_id = {e: (move, abs_move) for e, move, abs_move in fed}
    assert fed_by_id["E3"] == pytest.approx((4.0, 4.0)) and fed_by_id["E4"] == pytest.approx((10.0, 10.0))  # r(2025-02) = 2/3 and r(2025-03) = 5/3, each on M0's 6.0
    bc_pools = pools[mark:]  # the 2025-02 pool, then the 2025-03 pool
    assert len(bc_pools) == 2
    feb, mar = (dict(zip(rows.index.astype(str), rows["pred_move"])) for rows, _labels in bc_pools)
    assert feb == pytest.approx({"E1": 6.0, "E2": 6.0})  # 2024-02 has no window rows: r = 1.0
    assert mar == pytest.approx({"E1": 6.0, "E2": 6.0, "E3": 4.0})  # E3 is dated 2025-02: r(2025-02) = 2/3
    scored_feb = pd.read_parquet(mdir / "BC" / "scored" / "2025-02.parquet")
    scored_mar = pd.read_parquet(mdir / "BC" / "scored" / "2025-03.parquet")
    assert set(scored_feb["event_id"].astype(str)) == {"E3"} and set(scored_mar["event_id"].astype(str)) == {"E4"}
    assert np.allclose(scored_feb["f_BC"].to_numpy(float), 4.0) and np.allclose(scored_mar["f_BC"].to_numpy(float), 10.0)  # E4: r(2025-03) = 5/3
    body = receipts.load_receipt(mdir / "BC" / "receipts" / "outer_summary.json")
    ratios = body["bias_ratios"]
    assert set(ratios) == {"2025-02", "2025-03"}
    feb_r, mar_r = ratios["2025-02"], ratios["2025-03"]
    assert (feb_r["n"], feb_r["window_start"], feb_r["window_end"], feb_r["label_cutoff"]) == (2, "2024-02-01", "2025-02-01", "2025-02-01")
    assert feb_r["sum_y"] == pytest.approx(8.0) and feb_r["sum_f"] == pytest.approx(12.0) and feb_r["r"] == pytest.approx(8.0 / 12.0)
    assert (mar_r["n"], mar_r["window_start"], mar_r["window_end"], mar_r["label_cutoff"]) == (1, "2024-03-01", "2025-03-01", "2025-03-01")
    assert mar_r["sum_y"] == pytest.approx(10.0) and mar_r["sum_f"] == pytest.approx(6.0) and mar_r["r"] == pytest.approx(10.0 / 6.0)
    before = (mdir / "BC" / "receipts" / "outer_summary.json").read_bytes()
    _outer(src, out, frames, pins, receipt, model="BC")  # an equal rerun replays the same bytes
    assert (mdir / "BC" / "receipts" / "outer_summary.json").read_bytes() == before


def test_an_unplanned_event_in_a_month_with_no_plan_event_is_never_a_bc_pool_donor(tmp_path, monkeypatch, request, stubbed, pools, min_n_one):  # noqa: F811
    _world_of(monkeypatch, W_PLAN, extra=[("E0", "2023-03-10", "2023-03-11")])  # E0: admitted, unplanned, and 2023-03 has no plan event
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, request.getfixturevalue("m0"))
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)  # M0 first: the reference BC is checked against
    real_build, seen = inner.build_pool, []

    def recording_build(rows, labels, **kw):  # records the pool's rows and labels, then calls the real build_pool (floor included)
        seen.append((rows.copy(), labels.copy()))
        return real_build(rows, labels, **kw)
    monkeypatch.setattr(inner, "build_pool", recording_build)
    _inner(src, out, frames, pins, receipt, model="BC")
    bc_inner = list(seen)
    monkeypatch.setattr(inner, "build_pool", real_build)
    for arm in ("M3", "E-log", "N-log", "Q_raw"): _inner(src, out, frames, pins, receipt, model=arm)
    _outer(src, out, frames, pins, receipt)  # M0's outer: every arm's inner is present
    mark = len(pools)
    _outer(src, out, frames, pins, receipt, model="BC")
    bc_outer = pools[mark:]
    captured = [rows for rows, _labels in bc_inner + bc_outer]
    assert any(len(rows) > 0 for rows in captured)  # W's pool in 2024-02 and the 2025-02 pool hold planned events
    for rows in captured:
        assert "E0" not in set(rows.index.astype(str))
        assert np.isfinite(rows["pred_move"].to_numpy(float)).all()
    jun = receipts.load_receipt(out / "receipts" / "bias_ratio.json")["months"]["2023-06"]  # window [2022-06-01, 2023-06-01) holds E0 alone: 4.0 over 6.0
    assert jun["n"] == 1 and jun["sum_y"] == 4.0 and jun["sum_f"] == 6.0


# ---- the BC outer refusals: each writes no BC outer file and reads no extra quote ------------------

def _no_bc_outer_writes(out):
    mdir = out / "models" / "BC"
    assert not (mdir / "months").exists() and not (mdir / "scored" / "2025-02.parquet").exists()
    assert not (mdir / "receipts" / "inputs_outer.json").exists() and not (mdir / "receipts" / "outer_summary.json").exists()


def test_a_missing_bias_receipt_refuses_bc_outer_population_missing_and_writes_nothing(tmp_path, monkeypatch, m0, stubbed):  # noqa: F811
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    (out / "receipts" / "bias_ratio.json").unlink()
    calls = []
    assert _refused("population_missing", lambda: _outer(src, out, frames, pins, receipt, model="BC", calls=calls)).code == CONFLICT
    assert calls == []
    _no_bc_outer_writes(out)


def test_a_label_only_bc_reads_refuses_bc_outer_population_changed_and_writes_nothing(tmp_path, monkeypatch, request, stubbed, pools, min_n_one):  # noqa: F811
    plan = qt._plan(("E1", "AAA", "2024-02-05", "2024-02-08"), ("E2", "BBB", "2024-02-05", "2024-02-08"),
                    ("E3", "AAA", "2025-02-05", "2025-02-08"), ("E4", "BBB", "2025-03-05", "2025-03-08"))
    monkeypatch.setattr(f_run, "PLAN", plan)
    # E0: admitted, not planned, dated 2023-03-10 so it falls in the window of 2024-02 (2023-02-01..2024-02-01) only; BC is its only reader
    monkeypatch.setattr(f_run, "ADMITTED", readers.Admitted({"events": pd.DataFrame({"event_id": [*f_run.IDS, "E0"], "event_date": pd.to_datetime([*plan["event_date"], "2023-03-10"])}), "excluded": {}}))
    labels = f_run.LABELS.assign(available_as_of_date=(plan["event_date"] + pd.Timedelta(days=1)).dt.date.astype(str).to_numpy())
    e0 = labels.iloc[[0]].assign(event_id="E0", abs_move=4.0, available_as_of_date="2023-03-11")  # a copy of E1's row
    monkeypatch.setattr(f_run, "LABELS", pd.concat([labels, e0], ignore_index=True))
    monkeypatch.setattr(f_run, "_frames", _with_march(f_run._frames))
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, request.getfixturevalue("m0"))
    labels = f_run.LABELS  # after prepare and the five inners: E0's label moves
    monkeypatch.setattr(f_run, "LABELS", labels.assign(abs_move=labels["abs_move"].where(labels["event_id"] != "E0", 5.0)))
    calls = []
    assert _refused("population_changed", lambda: _outer(src, out, frames, pins, receipt, model="BC", calls=calls)).code == CONFLICT
    assert calls == []
    _no_bc_outer_writes(out)


def test_bc_outer_without_bc_inner_refuses_inner_incomplete_after_m0_outer_and_writes_nothing(tmp_path, monkeypatch, m0, stubbed):  # noqa: F811
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)  # all five inners
    _outer(src, out, frames, pins, receipt)  # M0's outer: the reference is present
    (out / "models" / "BC" / "receipts" / "inner_summary.json").unlink()  # BC's inner is now incomplete
    calls = []
    assert _refused("inner_incomplete", lambda: _outer(src, out, frames, pins, receipt, model="BC", calls=calls)).code == CONFLICT
    assert calls == []
    _no_bc_outer_writes(out)
