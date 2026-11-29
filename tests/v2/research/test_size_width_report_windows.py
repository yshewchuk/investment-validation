"""EXP-189 report on shifted windows (2019H2, 2020 inner; 2021 outer): synthetic receipts and rows only, no market data.
Every expected value below is a literal written out by hand; none is computed with the code under test."""
import json

import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from experiments import experiment_windows as xw
from experiments import size_pnl_receipts as receipts
from experiments import size_width_band as band
from experiments import size_width_diag as diag
from experiments import size_width_f_report_inputs as ri
from experiments import size_width_flex as flex
from experiments import size_width_report as report
from experiments.size_pnl_shortvol import NAMES, Refusal
from experiments.size_width_f_fills import ENTRY_REASONS
from experiments.size_width_sizing import GRID
from experiments.size_width_success import LADDER, success_table
from experiments.size_width_tuning import TWIN

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
IDENTITY = {"plan_id": "PLAN", "registration_id": "REG", "seal_id": "SEAL", "panel_id": "P"}
BASE, PASS, FAIL = 0.01, 0.02, 0.005
MODEL = {"L": -3.0, "b": 0.8, "s": 0.4, "n": 400, "mean_log_y": -3.2,
         "dropped": {"nonpositive_forecast": 0, "nonpositive_label": 1}, "skew": 0.1, "excess_kurtosis": 0.2}
CAL = {"ok": False, "reason": "fake_not_calibrated", "rmse_m0": 0.1, "rmse_fake": 0.1, "mae_m0": 0.05, "mae_fake": 0.05,
       "rmse_rel": 0.01, "mae_rel": -0.01}
DECLINED = {n: {**{str(k): 0.1 for k in GRID}, "E": 0.2} for n in NAMES}
ANCHOR = {n: {str(k): {"ret": 0.01, "se": 0.002, "trades": 400} for k in GRID} for n in NAMES}

SHIFTED = {"data_start": "2019-01-01", "emit_from": "2019-07-01", "inner_end": "2021-01-01", "outer_year": 2021,
           "periods": [{"name": "2019H2", "start": "2019-07-01", "end": "2020-01-01"},
                       {"name": "2020", "start": "2020-01-01", "end": "2021-01-01"},
                       {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}]}
SHIFTED_W = xw.parse_windows({"windows": SHIFTED})
BAD_BLOCK = {"data_start": "2019-01-01"}
# (windows block, outer period, inner periods, tuning window) of the shifted and of the registered receipts
SHIFT = (SHIFTED, "2021", ("2019H2", "2020"), "2019H2-2020")
REGISTERED_SETUP = (None, "2025", ("2023H2", "2024"), "2023H2-2024")
P3 = ("2021", "2019H2", "2020")


def _values(label, passing):
    """(total return, breakeven x) of one label: production is the base, passing arms beat it, the rest fail."""
    if label == "production":
        return BASE, 0.45
    if label in passing:
        return PASS, 0.40
    return FAIL, 0.60


def _eval(ret):
    """One period's evaluate: the account and every structure at ``ret``."""
    return {"account": {"total_return": ret, "trades": 400}, "structures": {n: {"total_return": ret, "trades": 50} for n in NAMES}}


def _scores(rets):
    return {str(k): {"ret": r, "se": 0.01, "trades": 1000, "not_scored": False} for k, r in zip(GRID, rets)}


def _unit(members, k, rets):
    return {"k": k, "flags": [], "members": list(members), "scores": _scores(rets)}


def _inputs(block):
    return {"stage": "inputs", "inputs_hash": "H", "scope": None, "identity": IDENTITY, **({"windows": block} if block is not None else {})}


def _write(out, setup=SHIFT, *, passing=(), outer_block="same", mutate=None, x=None):
    """Synthetic receipts for an arm-free-of-C run (c_status fake_not_calibrated) on ``setup``. ``outer_block`` is the windows block
    bound in inputs_outer ("same" for the setup's block, None for no key). ``x`` maps label -> {period: breakeven x}. ``mutate``
    gets the four result dicts (inner results, inner stats, outer results, outer stats) before they are written."""
    block, outer, inner, window = setup
    rec = out / "receipts"
    labels = ["production", "A", "B", "D", "E"]
    inner_r, inner_s, outer_r, outer_s = {}, {}, {}, {}
    for label in labels:
        ret, x0 = _values(label, passing)
        xs = {p: x0 for p in (*inner, outer)}
        xs.update((x or {}).get(label, {}))
        inner_r[label] = {p: _eval(ret) for p in inner}
        inner_s[label] = {p: {"trades": 400, "x": xs[p], "mid": ret, "alpha0": ret - 0.03} for p in inner}
        outer_r[label] = {outer: _eval(ret)}
        outer_s[label] = {outer: {"trades": 400, "x": xs[outer], "mid": ret, "alpha0": ret - 0.03}}
    if mutate is not None:
        mutate(inner_r, inner_s, outer_r, outer_s)
    body_in = _inputs(block)
    body_out = _inputs(block if outer_block == "same" else outer_block)
    receipts.write_receipt(rec / "inner_summary.json", {
        "stage": "inner", "inputs_hash": "H", "scope": None, "smoke": False, "c_status": "fake_not_calibrated",
        "model": MODEL, "calibration": CAL, "anchor": ANCHOR, "results": inner_r, "stats": inner_s, "declined": DECLINED,
        "inputs_inner": content_hash(body_in)})
    receipts.write_receipt(rec / "outer_summary.json", {
        "stage": "outer", "inputs_hash": "H", "scope": None, "smoke": False, "arms": ["A", "B", "D", "E"],
        "results": outer_r, "stats": outer_s, "declined": DECLINED, "inputs_outer": content_hash(body_out)})
    receipts.write_receipt(rec / "inputs_inner.json", body_in)
    receipts.write_receipt(rec / "inputs_outer.json", body_out)

    def tune(arm, body):
        receipts.write_receipt(rec / f"tuning_{arm}.json",
                               {"experiment": "EXP-189", "arm": arm, "inputs_hash": "H", "window": window, "body": body})

    rest = tuple(n for n in NAMES if n not in TWIN)
    flat = [BASE] * len(GRID)
    curve = {str(k): BASE for k in GRID}
    curve["E"] = BASE
    tune("A", {"all": _unit(NAMES, 0.75, flat)})
    tune("B", {n: _unit((n,), 1.0, flat) for n in NAMES})
    tune("D", {"T": _unit(TWIN, 1.25, flat), "C": _unit(rest, 1.0, flat)})
    tune("E", {n: {"k_share": {"0.75": 0.5, "1.25": 0.5}, "modal_share": 0.5, "same_k": False,
                   "candidates": 400, "no_feasible_k": 3, "curve": curve} for n in NAMES})


def _text(out):
    return (out / "REPORT.md").read_text(encoding="utf-8")


def _section(text, start):
    """The section that starts with ``start``, up to the next heading."""
    return text.split(start, 1)[1].split("\n### ")[0]


def _nothing_written(out):
    assert not (out / "REPORT.md").exists() and not (out / "proposed_rule.json").exists()


def _refused(out, reason, windows=None):
    with pytest.raises(Refusal) as caught:
        report.assemble(out, windows=windows)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == reason
    _nothing_written(out)


# ---- 1. the shifted report -------------------------------------------------------------------------------------------

def test_shifted_report_assembles_with_its_periods_in_order(tmp_path):
    _write(tmp_path, passing=("A",))
    assert report.assemble(tmp_path, windows=SHIFTED_W)["recommendation"] == "A"
    lines = _text(tmp_path).splitlines()
    rows = [next(i for i, line in enumerate(lines) if line.startswith(f"| A | {p} |")) for p in ("2021", "2019H2", "2020")]
    assert rows == sorted(rows)  # T5 lists the outer period first, then the inner periods in order
    assert "beats 2021 | beats 2019H2 | beats 2020" in _text(tmp_path)
    assert "Recommendation: arm A." in _text(tmp_path)


# ---- 2. the success rule reads the outer period for the breakeven margin and the structure guard ----------------------

def _period(ret, lost=0):
    """One period's evaluate for the success table: the account at ``ret``, the first ``lost`` structures at 99.0, the rest at 101.0."""
    structures = {n: {"total_return": 99.0 if i < lost else 101.0, "trades": 50} for i, n in enumerate(NAMES)}
    return {"account": {"total_return": ret, "trades": 400}, "structures": structures}


PROD3 = {p: {"account": {"total_return": 100.0, "trades": 400}, "structures": {n: {"total_return": 100.0, "trades": 50} for n in NAMES}}
         for p in P3}
BE_OUTER_FAILS = {"production": {"2021": 0.45, "2019H2": 0.45, "2020": 0.45}, "A": {"2021": 0.60, "2019H2": 0.40, "2020": 0.40}}
BE_INNER_FAILS = {"production": {"2021": 0.45, "2019H2": 0.45, "2020": 0.45}, "A": {"2021": 0.40, "2019H2": 0.60, "2020": 0.60}}


def test_breakeven_failing_only_in_the_outer_period_does_not_pass(tmp_path):
    _write(tmp_path, passing=("A",), x={"A": {"2021": 0.60}})
    assert report.assemble(tmp_path, windows=SHIFTED_W)["recommendation"] == "no_change"
    t7 = _text(tmp_path).split("### T7 success table")[1].splitlines()
    t7_a = next(line for line in t7 if line.startswith("| A |"))
    assert "breakeven_margin" in t7_a


def test_breakeven_failing_only_in_an_inner_period_still_passes(tmp_path):
    _write(tmp_path, passing=("A",), x={"A": {"2020": 0.60}})
    assert report.assemble(tmp_path, windows=SHIFTED_W)["recommendation"] == "A"


def test_success_table_breakeven_margin_reads_the_first_period_given():
    arm = {p: _period(110.0) for p in P3}
    row = success_table(PROD3, {"A": arm}, BE_OUTER_FAILS, periods=P3)["A"]
    assert row["beats"] == {"2021": True, "2019H2": True, "2020": True}
    assert row["breakeven"] == {"x": 0.6, "production": 0.45, "margin_ok": False}
    assert row["fails"] == ["breakeven_margin"] and row["passed"] is False
    row = success_table(PROD3, {"A": arm}, BE_INNER_FAILS, periods=P3)["A"]
    assert row["breakeven"]["margin_ok"] is True and row["fails"] == [] and row["passed"] is True


def test_structure_guard_reads_the_first_period_given():
    arm_inner_lost = {"2021": _period(110.0), "2019H2": _period(110.0), "2020": _period(110.0, lost=3)}
    row = success_table(PROD3, {"A": arm_inner_lost}, BE_INNER_FAILS, periods=P3)["A"]
    assert row["passed"] is True and row["lost_structures"] == 0
    arm_outer_lost = {"2021": _period(110.0, lost=3), "2019H2": _period(110.0), "2020": _period(110.0)}
    row = success_table(PROD3, {"A": arm_outer_lost}, BE_INNER_FAILS, periods=P3)["A"]
    assert row["fails"] == ["guard"] and row["lost_structures"] == 3 and row["passed"] is False


# ---- 3. a missing period refuses, naming the item, whichever section or summary it is in -----------------------------

def _missing_cases(setup):
    _block, outer, (first, last), _window = setup
    return [
        ("inner results A, last inner period", lambda ir, is_, orr, os_: ir["A"].pop(last), f"inner.results.A:{last}"),
        ("outer results A", lambda ir, is_, orr, os_: orr["A"].pop(outer), f"outer.results.A:{outer}"),
        ("inner stats B, first inner period", lambda ir, is_, orr, os_: is_["B"].pop(first), f"inner.stats.B:{first}"),
        ("outer stats production", lambda ir, is_, orr, os_: os_["production"].pop(outer), f"outer.stats.production:{outer}"),
        ("null inner result cell", lambda ir, is_, orr, os_: ir["A"].update({last: None}), f"inner.results.A:{last}"),
        ("extra inner period", lambda ir, is_, orr, os_: ir["A"].update({"2022": _eval(PASS)}), "inner.results.A:+2022"),
        ("extra inner stats period", lambda ir, is_, orr, os_: is_["A"].update({"2022": {"x": 0.4}}), "inner.stats.A:+2022"),
        ("extra outer stats period", lambda ir, is_, orr, os_: os_["A"].update({"2022": {"x": 0.4}}), "outer.stats.A:+2022"),
    ]


MISSING = [pytest.param(SHIFT, mutate, item, id=f"shifted-{name}") for name, mutate, item in _missing_cases(SHIFT)]
MISSING += [pytest.param(REGISTERED_SETUP, mutate, item, id=f"registered-{name}")
            for name, mutate, item in _missing_cases(REGISTERED_SETUP)]


@pytest.mark.parametrize("setup, mutate, item", MISSING)
def test_missing_or_extra_period_refuses_and_names_the_item(tmp_path, capsys, setup, mutate, item):
    _write(tmp_path, setup, mutate=mutate)
    with pytest.raises(Refusal) as caught:
        report.assemble(tmp_path)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_period_missing"
    assert item in caught.value.details["missing"]
    assert item in capsys.readouterr().err
    _nothing_written(tmp_path)


# ---- 4. the windows the receipts bind -------------------------------------------------------------------------------

def test_inputs_receipts_with_different_windows_refuse(tmp_path):
    _write(tmp_path, outer_block=None)  # inputs_inner binds the shifted block, inputs_outer binds none
    _refused(tmp_path, "tuning_receipt_changed")


@pytest.mark.parametrize("receipt", ["inputs_inner.json", "inputs_outer.json"])
def test_windows_key_present_in_one_inputs_receipt_only_refuses(tmp_path, receipt):
    _write(tmp_path, REGISTERED_SETUP)
    _mutate(tmp_path, receipt, lambda b: b.update(windows=None))
    with pytest.raises(Refusal) as caught:
        report.assemble(tmp_path)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "tuning_receipt_changed"
    assert "windows differ between the inputs receipts" in str(caught.value)
    _nothing_written(tmp_path)


def test_spec_windows_differing_from_the_receipts_refuse(tmp_path):
    _write(tmp_path)
    with pytest.raises(Refusal) as caught:
        report.assemble(tmp_path, windows=xw.REGISTERED)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.details["reason"] == "report_windows_mismatch"
    _nothing_written(tmp_path)


def test_invalid_windows_block_refuses_windows_invalid(tmp_path):
    _write(tmp_path, (BAD_BLOCK, "2021", ("2019H2", "2020"), "2019H2-2020"))
    with pytest.raises(OpsError) as caught:
        report.assemble(tmp_path)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"
    _nothing_written(tmp_path)


# ---- 6. D1 and D2 on the shifted windows ---------------------------------------------------------------------------

def _r(eid, event, exit_date, name, pnl, pnl_mid):
    """A taken row of arm 1.0 with entry costs 1.0 and the two P&L values given."""
    return {"event_id": eid, "event_date": pd.Timestamp(event), "exit_date": pd.Timestamp(exit_date), "structure": name, "arm": "1.0",
            "exp_pnl_sim": 0.01, "entry_cost": 1.0, "entry_cost_mid": 1.0, "exit_value": 1.0, "exit_value_mid": 1.0,
            "pnl_dollars": pnl, "pnl_dollars_mid": pnl_mid}


SHIFT_INNER = [_r("s1", "2019-08-01", "2019-08-20", "BFLY-P", 1.0, 2.0), _r("s2", "2019-09-01", "2019-09-20", "BFLY-P", 2.0, -1.0),
               _r("s3", "2019-10-01", "2019-10-20", "CTR5", -3.0, 1.0), _r("t1", "2020-03-01", "2020-03-20", "CTR5", 5.0, 0.0)]
SHIFT_OUTER = [_r("u1", "2021-05-01", "2021-05-20", "BFLY-P", 0.0, 0.0), _r("u2", "2021-06-01", "2021-06-20", "CTR5", 4.0, 4.0)]
# Hand counts, production (factor 1.0 everywhere). 2019H2: s1, s2, s3 (fill wins s1, s2; mid wins s1, s3).
# 2020: t1 (fill wins; mid does not, pnl_mid 0). 2021: u1 (no win either side), u2 (wins either side).
SHIFT_D1 = [
    "| production | 2021 | all | 2 | 50.00 | 50.00 |",
    "| production | 2021 | BFLY-P | 1 | 0.00 | 0.00 |",
    "| production | 2021 | CTR5 | 1 | 100.00 | 100.00 |",
    "| production | 2019H2 | all | 3 | 66.67 | 66.67 |",
    "| production | 2019H2 | BFLY-P | 2 | 100.00 | 50.00 |",
    "| production | 2019H2 | CTR5 | 1 | 0.00 | 100.00 |",
    "| production | 2020 | all | 1 | 100.00 | 0.00 |",
    "| production | 2020 | BFLY-P | 0 | n/a | n/a |",
    "| production | 2020 | CTR5 | 1 | 100.00 | 0.00 |",
]


def test_shifted_diag_rows_are_hand_counted_per_period_with_2019_to_2021_years(tmp_path):
    ri.write(tmp_path, "inner", "H", None, {"taken_0000": pd.DataFrame(SHIFT_INNER)})
    ri.write(tmp_path, "outer", "H", None, {"taken_0000": pd.DataFrame(SHIFT_OUTER)})
    lines = diag.section(tmp_path, {"inputs_hash": "H", "scope": None}, {"production": {n: 1.0 for n in NAMES}}, SHIFTED_W).splitlines()
    for line in SHIFT_D1:
        assert line in lines
    periods_in_order = [lines.index(f"| production | {p} | all | {n} | {f} | {m} |")
                        for p, n, f, m in (("2021", 2, "50.00", "50.00"), ("2019H2", 3, "66.67", "66.67"), ("2020", 1, "100.00", "0.00"))]
    assert periods_in_order == sorted(periods_in_order)  # the outer period first, then the inner periods in order
    assert "| arm | predicted vs realised | trades | pooled | within structure x year (event-weighted) | 2019 | 2020 | 2021 |" in lines


# ---- 7. flex.render names the account rows after the shifted windows -------------------------------------------------

PHIS_S = ("0.8", "0.9", "0.95")
ACC = {"fallback": 0.5, "base": 0.4}


def test_flex_render_names_the_account_rows_2019H2_2020_and_2021():
    bands = {n: {"primary": "B", "curves": {"B": {p: {"lo": 0.5, "hi": 1.0, "peak_k": 0.75, "flags": []} for p in PHIS_S}}} for n in NAMES}
    t8 = {"quantiles": [], "buckets": [], "declines": [], "deviation_unavailable": 0}
    factors = {n: 1.0 for n in NAMES}
    inner = {"t8": t8, "bands": bands, "flex": {"production": {"factors": factors, "choice": {"phi": 0.8, "flags": []},
             "phis": {p: {"recovery": {}, "accounts": {"2019H2": ACC, "2020": ACC}, "t9": [{"k": "x"}]} for p in PHIS_S}}}}
    outer_body = {"t8": t8, "flex": {"recommendation": "no_change", "factors_label": "production",
                  "sets": {"production": {"factors": factors, "choice": {"phi": 0.8, "flags": []},
                                          "phis": {p: {"t9": [{"k": "y"}], "accounts": {"2019H2": ACC, "2020": ACC, "2021": ACC},
                                                       "alpha": {"fallback": 0.1, "base": 0.1}} for p in PHIS_S}}},
                  "adoption": {"adopt": False, "phi": 0.8, "beats": False, "alpha_ok": True, "reason": None}}}
    text = flex.render(inner, outer_body, SHIFTED_W)
    lines = text.splitlines()
    for phi_row in ("| 0.8 | 2019H2 |", "| 0.8 | 2020 |", "| 0.8 | 2021 |"):
        assert any(line.startswith(phi_row) for line in lines)
    assert "| 2019-20 | x |" in text  # the inner t9 rows carry the pooled inner label
    assert "| 2021 | y |" in text  # the outer t9 rows carry the outer period name
    assert "Adoption: no (beats=False, alpha_ok=True, phi=0.8). Recommendation: no_change; factors_label: production." in text


# ---- 8. an end-to-end shifted F run -----------------------------------------------------------------------------------

F_FILL = {"fill_model_id": "F", "quotes": "synthetic"}
F_SHIFT = {"2019H2": 0.0, "2020": 0.001, "2021": 0.002}
F_STEP = {"F": 0.0, "mid": 0.001, "harsh": 0.002, "unknown0": 0.003, "unknown1": 0.004, "midfloor": 0.005}
F_ACCOUNT_VIEWS = ("F", "mid", "harsh")
F_VIEWS = (*F_ACCOUNT_VIEWS, "unknown0", "unknown1", "midfloor")
F_DIAG_ARMS = ("1.0", "0.75", "1.25", "E")
F_DIAG_EVENTS = {"inner": (("2019-08-01", "2019-08-20"), ("2020-02-01", "2020-02-20")), "outer": (("2021-05-01", "2021-05-20"),)}


def _mutate(out, name, fn):
    """Applies ``fn`` to receipt ``name``'s body and rewrites it; the summary that binds an inputs receipt gets the new digest."""
    rec = out / "receipts"
    body = _body(rec / name)
    fn(body)
    _rewrite(rec / name, body)
    if name in BOUND:
        summary, key = BOUND[name]
        bound = _body(rec / summary)
        bound[key] = content_hash(body)
        _rewrite(rec / summary, bound)


def _body(path):
    """A receipt's body: its JSON without content_hash."""
    return {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k != "content_hash"}


def _rewrite(path, body):
    """Replaces the receipt at ``path`` with ``body``, written as a fresh receipt."""
    path.unlink()
    receipts.write_receipt(path, body)


BOUND = {"inputs_inner.json": ("inner_summary.json", "inputs_inner"), "inputs_outer.json": ("outer_summary.json", "inputs_outer")}


def _shift_returns(results, periods):
    """Each label's primary return shifted by its period; each structure sits 0.0001 * index above it, so the rows are distinct."""
    for by in results.values():
        for p in periods:
            res = by[p]
            ret = res["account"]["total_return"] + F_SHIFT[p]
            res["account"]["total_return"] = ret
            for i, n in enumerate(NAMES):
                res["structures"][n]["total_return"] = ret + 0.0001 * i


def _f_views(results, periods):
    """Beside-F views in place: F equal to the deciding total_return, every other view F plus its step, mean_ret one 0.001 below."""
    def cell(entry, view):
        total = entry["total_return"] + F_STEP[view]
        return {"total_return": total, "mean_ret": total - 0.001, "wanted": entry["trades"]}
    for by in results.values():
        for p in periods:
            res = by[p]
            res["account"]["views"] = {v: cell(res["account"], v) for v in F_VIEWS}
            for n in NAMES:
                res["structures"][n]["views"] = {v: cell(res["structures"][n], v) for v in F_ACCOUNT_VIEWS}


def _f_counts(results, periods):
    """Non-trade and non-positive-debit counts in place: 2 of 10 candidates F-skipped (one each by two F reasons), E's any-k share 0.2,
    and one non-positive debit per alpha on every account."""
    for label, by in results.items():
        for p in periods:
            res = by[p]
            res["account"]["nonpositive_debit"] = {f"{a:.2f}": 1 for a in LADDER}
            for n in NAMES:
                nt = {"candidates": 10, "f_skipped": 2, "reasons": {ENTRY_REASONS[0]: 1, ENTRY_REASONS[4]: 1, "below_cutoff": 4},
                      "only_arm_f_skipped": 1, "only_production_f_skipped": 3}
                if label == "E":
                    nt["any_k_f_skipped_share"] = 0.2
                res["structures"][n]["nontrades"] = nt


def _f_diag_rows(stage):
    """The taken rows of one stage's part on the shifted windows: every structure x arm x event; exp_pnl_sim 0.01 for the first event, 0.02 for the second."""
    rows = []
    for i, (event, exit_date) in enumerate(F_DIAG_EVENTS[stage]):
        for arm in F_DIAG_ARMS:
            for name in NAMES:
                rows.append({"event_id": f"{stage}{i}", "event_date": pd.Timestamp(event), "exit_date": pd.Timestamp(exit_date),
                             "structure": name, "arm": arm, "exp_pnl_sim": 0.01 * (i + 1), "entry_cost": 1.0, "entry_cost_mid": 1.0,
                             "exit_value": 1.01, "exit_value_mid": 1.02, "pnl_dollars": 1.0, "pnl_dollars_mid": 2.0})
    return pd.DataFrame(rows)


def _f_diag(out):
    """The report inputs of the shifted F run: one taken part per stage, bound under inputs_hash "H" and scope None."""
    for stage in ("inner", "outer"):
        ri.write(out, stage, "H", None, {"taken_0000": _f_diag_rows(stage)})


def _shifted_f_run(out):
    """A synthetic F run on the shifted windows, as _f_run does on the registered ones: _write's receipts retuned per period (A's
    outer 2021 return set to 0.0437 first, so it prints as 4.57 at F fills and 4.67 at mid), the F binding in both inputs, beside-F
    views and non-trade counts in both summaries, and the stored taken parts."""
    def distinct(inner_r, inner_s, outer_r, outer_s):
        outer_r["A"]["2021"]["account"]["total_return"] = 0.0437
    _write(out, SHIFT, passing=("A",), mutate=distinct)
    for name in ("inputs_inner.json", "inputs_outer.json"):
        _mutate(out, name, lambda b: b.update(fill_model=F_FILL))
    _mutate(out, "inner_summary.json",
            lambda b: (_shift_returns(b["results"], ("2019H2", "2020")), _f_views(b["results"], ("2019H2", "2020")),
                       _f_counts(b["results"], ("2019H2", "2020"))))
    _mutate(out, "outer_summary.json",
            lambda b: (_shift_returns(b["results"], ("2021",)), _f_views(b["results"], ("2021",)), _f_counts(b["results"], ("2021",))))
    _f_diag(out)


def test_shifted_f_run_labels_the_tables_on_the_shifted_periods(tmp_path):
    _shifted_f_run(tmp_path)
    report.assemble(tmp_path, windows=SHIFTED_W)
    text = _text(tmp_path)
    assert "POST-HOC (Amendment 1, F fills)" in text
    assert "### T5 production versus arms ($200,000 account at F fills" in text

    t5 = _section(text, "### T5 production versus arms")
    for prefix in ("| A | 2021 |", "| A | 2019H2 |", "| A | 2020 |"):
        assert any(line.startswith(prefix) for line in t5.splitlines()), prefix
    t6 = _section(text, "### T6 per-structure stand-alone accounts")
    assert "| BFLY-P | 1.20 | 4.57 | 0.70 | 0.70 | 0.70 |" in t6
    mid = _section(text, "### T6 beside F: per-structure stand-alone accounts at mid ")
    assert "| BFLY-P | 1.30 | 4.67 | 0.80 | 0.80 | 0.80 |" in mid
    d1 = _section(text, "### D1 beside T5")
    for row in ("| A | 2019H2 | all | 7 | 100.00 | 100.00 |", "| A | 2020 | all | 7 | 100.00 | 100.00 |",
                "| A | 2021 | all | 7 | 100.00 | 100.00 |"):
        assert row in d1
    lines = text.splitlines()
    assert not any(line.startswith(p) for line in lines for p in ("| A | 2023H2 |", "| A | 2024 |", "| A | 2025 |"))


def test_shifted_f_run_with_a_period_missing_from_outer_results_refuses(tmp_path):
    _shifted_f_run(tmp_path)
    _mutate(tmp_path, "outer_summary.json", lambda b: b["results"]["A"].pop("2021"))
    with pytest.raises(Refusal) as caught:
        report.assemble(tmp_path, windows=SHIFTED_W)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "report_period_missing"
    assert "outer.results.A:2021" in caught.value.details["missing"]
    _nothing_written(tmp_path)


# ---- 9. an end-to-end shifted run with the flex sections ----------------------------------------------------------------

T8_EMPTY = {"quantiles": [], "buckets": [], "declines": [], "deviation_unavailable": 0}
FLEX_BANDS = {n: {"primary": "B", "curves": {"B": {p: {"lo": 0.5, "hi": 1.0, "peak_k": 0.75, "flags": []} for p in PHIS_S}}} for n in NAMES}


def _flex_factors():
    """The factors of labels production, A, B and D by hand: A 0.75 everywhere; B 1.0; D TWIN names 1.25 and the others 1.0."""
    return {"production": {n: 1.0 for n in NAMES}, "A": {n: 0.75 for n in NAMES}, "B": {n: 1.0 for n in NAMES},
            "D": {n: 1.25 if n in TWIN else 1.0 for n in NAMES}}


def _flex_inner():
    """The inner summary's bands, T8 and flex sections: each label's phi choice 0.8 and its accounts for the inner periods."""
    return {"bands": FLEX_BANDS, "t8": T8_EMPTY, "flex": {
        label: {"factors": factors, "choice": {"phi": 0.8, "flags": []},
                "phis": {p: {"recovery": {}, "accounts": {w: ACC for w in ("2019H2", "2020")}, "t9": [{"k": "x"}]} for p in PHIS_S}}
        for label, factors in _flex_factors().items()}}


def _flex_outer():
    """The outer summary's T8 and flex sections: the same factors and choices as the inner, accounts for the outer period too."""
    sets = {label: {"factors": factors, "choice": {"phi": 0.8, "flags": []},
                    "phis": {p: {"t9": [{"k": "y"}], "accounts": {w: ACC for w in ("2019H2", "2020", "2021")},
                                 "alpha": {"fallback": 0.1, "base": 0.1}} for p in PHIS_S}}
            for label, factors in _flex_factors().items()}
    return {"t8": T8_EMPTY, "flex": {"recommendation": "no_change", "factors_label": "production", "sets": sets,
                                      "adoption": {"adopt": False, "phi": 0.8, "beats": False, "alpha_ok": True, "reason": None}}}


def _flex_run(out, window="2019H2-2020"):
    """A synthetic run on the shifted windows with the flex sections: _write's receipts, the tuning_band receipt bound under "H" with
    ``window``, and the bands, T8 and flex sections in both summaries."""
    _write(out, SHIFT, passing=("A",))
    band.write_bands(out, FLEX_BANDS, "H", window)
    _mutate(out, "inner_summary.json", lambda b: b.update(_flex_inner()))
    _mutate(out, "outer_summary.json", lambda b: b.update(_flex_outer()))


def test_shifted_flex_run_names_the_account_rows_for_each_period(tmp_path):
    _flex_run(tmp_path)
    assert report.assemble(tmp_path, windows=SHIFTED_W)["recommendation"] == "A"
    text = _text(tmp_path)
    for row in ("| 0.8 | 2019H2 |", "| 0.8 | 2020 |", "| 0.8 | 2021 |"):
        assert row in text


def test_shifted_flex_run_with_the_registered_band_window_refuses(tmp_path):
    _flex_run(tmp_path, window="2023H2-2024")
    _refused(tmp_path, "tuning_receipt_changed", windows=SHIFTED_W)
