"""EXP-191 report tests (size_mw_report: the M0 table at k = 1, the bound stages of every model, the pass bar, proposed_rule.json), the run.py report
gates, and the end-to-end report of the synthetic world of the inner tests. Synthetic only: tmp_path, no ledger, no data/.

Expected values are hand-written, or computed in this file from the quotes, the model A fills and the sizing rule. Nothing here calls
size_mw_report, size_width_account or margin to make an expected value."""
import copy
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine.v2.ops.errors import OpsError
from experiments import experiment_windows, size_mw_prereg as guard, size_mw_report as report, size_pnl_decisions as decisions, size_pnl_receipts as receipts
from experiments.size_pnl_shortvol import NAMES, Refusal
from tests.v2.research.test_size_mw_inner import _chunk_2024
from tests.v2.research.test_size_mw_outer import _inner_done, _outer
from tests.v2.research.test_size_mw_prepare import FILL, RECEIPT, RUN_MODULE, _argv, _expected_file, isolated, passed_guard  # noqa: F401
from tests.v2.research.test_size_width_a_run import _a_oracle
from tests.v2.research.test_size_width_f_run import _quote, _traded, m0, stubbed  # noqa: F401

FILL_BINDING = {"fill_model_id": "A", "constants_id": FILL["constants_id"], "fvf_id": FILL["fvf_id"], "variant": "primary"}
HEADER = "| period | fill view | trades | funded | final equity $ | return % | max drawdown % |"
SEP = "|---|---|---|---|---|---|---|"
ROWS = ["| 2023H2 | model A | 2 | 2 | 199700.00 | -0.15 | -0.30 |", "| 2023H2 | mid | 2 | 2 | 199820.00 | -0.09 | -0.27 |",
        "| 2023H2 | harsh | 2 | 2 | 199220.00 | -0.39 | -0.43 |", "| 2024 | model A | 2 | 1 | 200500.00 | 0.25 | 0.00 |",
        "| 2024 | mid | 2 | 1 | 200520.00 | 0.26 | 0.00 |", "| 2024 | harsh | 2 | 1 | 200460.00 | 0.23 | 0.00 |"]
ARMS = ("M0", "BC", "M3", "E-log", "N-log", "Q_raw")
LABELS = ("P", "A", "B", "D", "E")
ALL_PERIODS = ("2023H2", "2024", "2025")
REF_ACCT = ((0.10, 0.20, -0.05), 0.01)   # (2023H2, 2024, 2025) account returns and the 2025 structures' return of (M0, P), the reference
FAIL_ACCT = ((-1.0, -1.0, -1.0), -1.0)   # every other cell by default: beaten everywhere
PASS_ACCT = ((0.30, 0.30, 0.05), 0.02)   # beats the reference in every period, positive, no structure lost
STATS_X = {"2023H2": 0.21, "2024": 0.23, "2025": 0.25}  # each period's breakeven x; 2025's is the default outer stat
GRID_KS = (0.5, 0.67, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
NOT_SCORED = {"ret": 0.0, "se": 0.0, "trades": 3, "not_scored": True}
E_CURVE = {**{str(k): None for k in GRID_KS}, "1.0": 0.125, "E": 0.25}
NONTRADES = {"candidates": 4, "f_skipped": 1, "reasons": {"quote": 2, "fill": 1}}
COVERAGE = {"2023": {"admitted": 10, "common": 9, "own": {"M0": 9, "BC": 9, "M3": 8, "E-log": 9, "N-log": 7}, "lost_only": {"M0": 0, "BC": 0, "M3": 1, "E-log": 0, "N-log": 2}},
            "2024": {"admitted": 12, "common": 11, "own": {"M0": 11, "BC": 11, "M3": 10, "E-log": 11, "N-log": 9}, "lost_only": {"M0": 0, "BC": 0, "M3": 1, "E-log": 0, "N-log": 2}},
            "2025": {"admitted": 14, "common": 13, "own": {"M0": 13, "BC": 13, "M3": 12, "E-log": 13, "N-log": 11}, "lost_only": {"M0": 0, "BC": 0, "M3": 1, "E-log": 0, "N-log": 2}}}
BIAS = {"stage": "bias_ratio", "months": {
    "2023-07": {"month": "2023-07", "window_start": "2022-07-01", "window_end": "2023-07-01", "label_cutoff": "2023-06-30", "n": 600, "sum_y": 12.5, "sum_f": 10.0, "r": 1.25, "bias_fallback": False, "rows_sha256": "R1"},
    "2025-01": {"month": "2025-01", "window_start": "2024-01-01", "window_end": "2025-01-01", "label_cutoff": "2024-12-31", "n": 0, "sum_y": 0.0, "sum_f": 0.0, "r": 1.0, "bias_fallback": True, "rows_sha256": "R2"}}}
BC_LATE = {"2025-02": {"month": "2025-02", "window_start": "2024-02-01", "window_end": "2025-02-01", "label_cutoff": "2025-01-31", "n": 520, "sum_y": 3.0, "sum_f": 4.0, "r": 0.75, "bias_fallback": False, "rows_sha256": "R3"}}
POST_HOC = "**POST-HOC (EXP-191, model A)**"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ts(d):
    return None if d is None else pd.Timestamp(d)


def _row(eid, structure, dates, secured, prices, status="taken", width_arm="1.0"):
    """One scored row: ``dates`` (event, entry, exit; None when declined), ``secured`` per contract, each view's (entry debit, exit value), and the width arm ("1.0" is the P rule)."""
    (pe, px), (me, mx), (he, hx) = prices
    return {"structure": structure, "event_id": eid, "event_date": _ts(dates[0]), "status": status, "width_arm": width_arm, "entry_date": _ts(dates[1]),
            "exit_date": _ts(dates[2]), "entry_cost": pe, "exit_value": px, "entry_cost_mid": me, "exit_value_mid": mx,
            "entry_cost_harsh": he, "exit_value_harsh": hx, "secured_per_contract": secured}


def _months():
    """The five output months of the report world: 2023-07, 2023-08 (2023H2), 2023-12 (a trade that exits in 2024), 2024-02, 2024-03."""
    t1 = _row("E1", NAMES[0], ("2023-07-05", "2023-07-05", "2023-07-20"), 10000, ((2.0, 3.0), (1.8, 3.0), (2.5, 2.8)))
    t2 = _row("E2", NAMES[0], ("2023-08-10", "2023-08-10", "2023-08-25"), 10000, ((4.0, 2.0), (3.8, 2.0), (4.5, 1.6)))
    dec = _row("E9", NAMES[0], ("2023-12-15", "2023-12-15", "2024-01-10"), 10000, ((1.0, 100.0),) * 3)  # huge P&L, in no period's account
    t3 = _row("E3", NAMES[1], ("2024-02-05", "2024-02-05", "2024-02-20"), 20000, ((2.0, 7.0), (1.8, 7.0), (2.2, 6.8)))
    declined = _row("E5", NAMES[2], ("2024-02-10", None, None), np.nan, ((np.nan, np.nan),) * 3, status="not_taken")
    t4 = _row("E4", NAMES[1], ("2024-03-04", "2024-03-04", "2024-03-20"), 200000, ((2.0, 3.0),) * 3)  # unfunded: 200,000 secured
    return {"2023-07": pd.DataFrame([t1]), "2023-08": pd.DataFrame([t2]), "2023-12": pd.DataFrame([dec]),
            "2024-02": pd.DataFrame([t3, declined]), "2024-03": pd.DataFrame([t4])}


def _frame(rows):
    return pd.DataFrame(rows)


def _outer_frame():
    """The 2025-02 outer scored file of a model by default: one taken P row."""
    return _frame([_row("F1", NAMES[0], ("2025-02-05", "2025-02-05", "2025-02-20"), 10000, ((1.0, 2.0),) * 3)])


def _acct(x, struct):
    """One label's account of one period: total_return ``x`` (mid x + 0.01, harsh x - 0.02, max drawdown -0.03), every structure at ``struct`` with NONTRADES."""
    return {"account": {"total_return": x, "trades": 1, "max_drawdown": -0.03, "views": {"mid": {"total_return": x + 0.01}, "harsh": {"total_return": x - 0.02}}},
            "structures": {n: {"total_return": struct, "trades": 1, "nontrades": NONTRADES} for n in NAMES}}


def _cells(model, over, periods):
    """(results, stats) of one model over ``periods``: every label holds FAIL_ACCT, (M0, P) holds REF_ACCT, and ``over`` (width -> acct) replaces labels."""
    results, stats = {}, {}
    for w in LABELS:
        rets, struct = over.get(w, REF_ACCT if (model, w) == ("M0", "P") else FAIL_ACCT)
        results[w] = {p: _acct(rets[ALL_PERIODS.index(p)], struct) for p in periods}
        stats[w] = {p: {"x": STATS_X[p]} for p in periods}
    return results, stats


def full_scores(over=None):
    """A score dict over every grid k: the flat cell (ret 0.10, se 0.05, 300 trades), k = 0.67 not scored, and ``over`` (str(k) -> cell) replacing cells."""
    flat = {str(k): {"ret": 0.1, "se": 0.05, "trades": 300, "not_scored": False} for k in GRID_KS}
    return {**flat, "0.67": NOT_SCORED, **(over or {})}


def m3_b():
    """M3's tuned B body, hand-written: BFLY-P at k 1.5 (ret 0.05, 0.20, 0.30 at k 0.75, 1.0, 1.5, se 0.05 each: flatness 2.0 at k 1.0); RAMP7 at k 1.0
    with k 1.0 not scored (flatness None); every other structure at k 1.0 on the flat curve."""
    cell = lambda ret: {"ret": ret, "se": 0.05, "trades": 300, "not_scored": False}
    body = {n: {"k": 1.0, "flags": [], "members": [n], "scores": full_scores()} for n in NAMES}
    body[NAMES[0]] = {"k": 1.5, "flags": [], "members": [NAMES[0]], "scores": full_scores({"0.75": cell(0.05), "1.0": cell(0.20), "1.5": cell(0.30)})}
    body[NAMES[4]]["scores"] = full_scores({"1.0": NOT_SCORED})
    return body


def _bodies(b=None, d=None):
    """A model's four tuning bodies: A (one unit), B (one unit per structure, ``b`` when given), D (two units, ``d`` when given), E (no tuning: a k share of 1.0 at k = 1.0, and the E curve)."""
    b_body = b or {n: {"k": 1.0, "flags": [], "members": [n], "scores": full_scores()} for n in NAMES}
    d_body = d or {"T": {"k": 1.0, "flags": [], "members": list(NAMES[:2]), "scores": full_scores()}, "C": {"k": 1.0, "flags": [], "members": list(NAMES[2:]), "scores": full_scores()}}
    e_body = {n: {"same_k": False, "k_share": {"1.0": 1.0}, "modal_share": 1.0, "candidates": 4, "no_feasible_k": 0, "curve": E_CURVE} for n in NAMES}
    return {"A": {"all": {"k": 1.0, "flags": [], "members": list(NAMES), "scores": full_scores()}}, "B": b_body, "D": d_body, "E": e_body}


def _build(out, months, over=None, b_bodies=None, d_bodies=None, shared=False, variant="primary", xs=None, outer=None, bias=None):
    """A bound out-dir of the six arms, each run as itself (M3 as M0 when ``shared``, with no models/M3 directory): population.json, every run model's
    tuning receipts, inner and outer summaries, the M0 inner's scored ``months`` (a False month is a burn-in month with no file), and each run model's
    2025-02 outer scored file (the one-taken-row default). ``over`` maps (model, width) to an account (FAIL_ACCT, or REF_ACCT for (M0, P), by default);
    ``b_bodies`` and ``d_bodies`` map a model to its B and D bodies; ``xs`` maps (model, width) to the 2025 breakeven x of its outer stats (0.25 by default)."""
    over, outer, fill = over or {}, outer or {}, {**FILL_BINDING, "variant": variant}
    out.mkdir(parents=True, exist_ok=True)
    (out / "population.parquet").write_bytes(b"population parquet, not read by the report")
    bias_receipt = receipts.write_receipt(out / "receipts" / "bias_ratio.json", BIAS if bias is None else bias)
    run_as = {m: m for m in ARMS}
    if shared: run_as["M3"] = "M0"
    arms = {m: {"model_id": f"id-{run_as[m]}", "run_as": run_as[m], "names": [a for a in ARMS if run_as[a] == run_as[m]]} for m in ARMS}
    pop = receipts.write_receipt(out / "receipts" / "population.json", {"stage": "prepare", "inputs": {"spec_hash": RECEIPT["spec_hash"]},
                                                                       "fill_model": FILL, "events": 4, "sources": {},
                                                                       "population_sha256": _sha(out / "population.parquet"), "arms": arms,
                                                                       "coverage": COVERAGE, "bias_ratio": bias_receipt["content_hash"]})
    record = {}
    for month, frame in months.items():
        if frame is False:
            record[month] = {"output": False}
            continue
        path = out / "models" / "M0" / "scored" / f"{month}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        record[month] = {"output": True, "scored_sha256": _sha(path)}
    for m in dict.fromkeys(run_as.values()):
        mdir, mine = out / "models" / m, {w: a for (mm, w), a in over.items() if mm == m}
        tunings = {arm: receipts.write_receipt(mdir / "receipts" / f"tuning_{arm}.json", {"experiment": "EXP-191", "model": m, "arm": arm, "inputs_hash": "I",
                                                                                       "window": "2023H2-2024", "body": body})["content_hash"]
                   for arm, body in _bodies((b_bodies or {}).get(m), (d_bodies or {}).get(m)).items()}
        results, stats = _cells(m, mine, ALL_PERIODS[:2])
        inner = receipts.write_receipt(mdir / "receipts" / "inner_summary.json", {"stage": "inner", "model": m, "inputs_hash": "I", "population_receipt": pop["content_hash"],
                                                                                 "population_sha256": pop["population_sha256"], "fill_model": fill, "model_id": arms[m]["model_id"],
                                                                                 "months": record if m == "M0" else {}, "sources": {}, "report_inputs": "R",
                                                                                 "tunings": tunings, "results": results, "stats": stats})
        outer_months = outer[m] if m in outer else {"2025-02": _outer_frame()}
        record_outer = {}
        for month, frame in outer_months.items():
            path = mdir / "scored" / f"{month}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
            record_outer[month] = {"output": True, "scored_sha256": _sha(path)}
        results, stats = _cells(m, mine, ("2025",))
        for (mm, w), x in (xs or {}).items():
            if mm == m: stats[w]["2025"]["x"] = x
        receipts.write_receipt(mdir / "receipts" / "outer_summary.json", {"stage": "outer", "model": m, "inputs_hash": "I", "population_receipt": pop["content_hash"],
                                                                         "population_sha256": pop["population_sha256"], "fill_model": fill, "model_id": arms[m]["model_id"],
                                                                         "inner_summary": inner["content_hash"], "tunings": tunings, "sources": {}, "report_inputs": "R",
                                                                         "months": record_outer, "results": results, "stats": stats, **({"bias_ratios": BC_LATE} if m == "BC" else {})})


def _out(tmp_path, months=None, **kw):
    out = tmp_path / "out"
    _build(out, _months() if months is None else months, **kw)
    return out


def _pop(out):
    return out / "receipts" / "population.json"


def _summary(out):
    return out / "models" / "M0" / "receipts" / "inner_summary.json"


def _outer_summary(out, m="M0"):
    return out / "models" / m / "receipts" / "outer_summary.json"


def _rewrite(path, **changes):
    """``path`` rewritten self-consistently: its body with ``changes`` and a fresh content_hash (write_receipt replays an existing receipt, so it goes first)."""
    body = {k: v for k, v in receipts.load_receipt(path).items() if k != "content_hash"}
    path.unlink()
    return receipts.write_receipt(path, {**body, **changes})


def _rewrite_m0(out, **changes):
    """M0's inner summary rewritten with ``changes`` (a fresh content_hash), and M0's outer summary rebound to it: its inner_summary and tunings."""
    inner = _rewrite(_summary(out), **changes)
    _rewrite(_outer_summary(out), inner_summary=inner["content_hash"], tunings=inner["tunings"])
    return inner


def _fill_everywhere(out, fill_model):
    """Every model's inner summary given ``fill_model``, each outer summary rebound to its inner: only the fill binding changes, so load_stages passes."""
    for m in ARMS:
        inner = _rewrite(out / "models" / m / "receipts" / "inner_summary.json", fill_model=fill_model)
        _rewrite(_outer_summary(out, m), fill_model=fill_model, inner_summary=inner["content_hash"], tunings=inner["tunings"])


def _edit_text(path, old, new):
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


def _m0_lines(text):
    """The table rows of the M0 P table: the lines starting with '|' between its heading and the pass section."""
    body = text.split("## Seven-structure $200,000 accounts, M0 at P", 1)[1].split("## Per-model tables", 1)[0]
    return [line for line in body.splitlines() if line.startswith("|")]


def _refused_as(out, reason, receipt=RECEIPT, text=None):
    with pytest.raises(Refusal) as caught:
        report.run(out, prereg=lambda: receipt)
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT" and caught.value.details["reason"] == reason
    assert text is None or text in str(caught.value)
    assert not (out / "REPORT.md").exists() and not (out / "proposed_rule.json").exists() and not list(out.glob("*.tmp"))


# ---- A. the report of a bound world ------------------------------------------------------

def test_the_report_writes_the_m0_table_the_pass_section_and_the_bound_text_and_a_rerun_is_identical(tmp_path, capsys):
    out = _out(tmp_path)
    (out / "models" / "M0" / "scored" / "2024-06.parquet").write_bytes(b"\x00 garbage, not parquet")  # unbound: never read
    capsys.readouterr()
    summary = report.run(out, prereg=lambda: RECEIPT)
    captured = capsys.readouterr()
    assert summary == {"stage": "report", "model": "M0", "months": 5, "periods": ["2023H2", "2024"], "recommendation": "no_change", "recommended_model": None}
    assert captured.out == ""
    assert "[size_mw] stage=report start" in captured.err and "[size_mw] stage=report end" in captured.err
    assert "[size_mw] report decision variant=primary output_months=5 unavailable=none" in captured.err
    assert "[size_mw] report verdict candidates=29 passed=0 recommendation=no_change variant=primary" in captured.err
    assert "size_mw report month 1/5" in captured.err and "size_mw report month 5/5" in captured.err and "eta=" in captured.err and "rss=" in captured.err
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert text.startswith("# EXP-191 report\n")
    pop_hash = receipts.load_receipt(_pop(out))["content_hash"]
    inner_hash = receipts.load_receipt(_summary(out))["content_hash"]
    assert f"Bound: spec hash SPEC, population receipt hash {pop_hash}, inner summary content_hash {inner_hash}." in text
    assert f"proposed_rule.json sha256 {hashlib.sha256((out / 'proposed_rule.json').read_bytes()).hexdigest()}" in text
    assert "Model A variant `primary`; structures " + ", ".join(NAMES) in text
    assert _m0_lines(text) == [HEADER, SEP, *ROWS]
    assert _head(text).count("| period |") == 1 and POST_HOC in text.splitlines()
    assert "2025: not in this table (it reads M0's inner stage only); per-model accounts, 2025 included, follow." in text
    assert "## Per-model tables" in text and "### Proposed width rule" in text
    assert "## Seven-structure $200,000 accounts, M0 at P" in text and "## Pass table and recommendation" in text
    assert str(out) not in text and not list(out.glob("*.tmp"))
    before, rule_before = (out / "REPORT.md").read_bytes(), (out / "proposed_rule.json").read_bytes()
    report.run(out, prereg=lambda: RECEIPT)
    assert (out / "REPORT.md").read_bytes() == before and (out / "proposed_rule.json").read_bytes() == rule_before and not list(out.glob("*.tmp"))


def test_a_summary_with_only_2024_months_marks_2023h2_unavailable_and_never_reads_a_burn_in_month(tmp_path, capsys):
    months = {"2023-07": False, "2024-02": _months()["2024-02"]}
    out = _out(tmp_path, months)
    (out / "models" / "M0" / "scored" / "2023-07.parquet").write_bytes(b"garbage")  # a burn-in month is never read
    summary = report.run(out, prereg=lambda: RECEIPT)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert summary == {"stage": "report", "model": "M0", "months": 1, "periods": ["2024"], "recommendation": "no_change", "recommended_model": None}
    assert "2023H2: not available (no bound output month)." in text and "| 2023H2 |" not in _head(text)
    assert _m0_lines(text) == [HEADER, SEP, "| 2024 | model A | 1 | 1 | 200500.00 | 0.25 | 0.00 |", "| 2024 | mid | 1 | 1 | 200520.00 | 0.26 | 0.00 |",
                               "| 2024 | harsh | 1 | 1 | 200460.00 | 0.23 | 0.00 |"]
    assert "2025: not in this table" in text


def test_a_bound_month_with_only_a_declined_row_has_no_rows_and_no_reportable_trade(tmp_path, capsys):
    months = _months()
    del months["2024-03"]
    months["2024-02"] = pd.DataFrame([_row("E5", NAMES[2], ("2024-02-10", None, None), np.nan, ((np.nan, np.nan),) * 3, status="not_taken")])
    out = _out(tmp_path, months)
    capsys.readouterr()
    summary = report.run(out, prereg=lambda: RECEIPT)
    captured = capsys.readouterr()
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert summary == {"stage": "report", "model": "M0", "months": 4, "periods": ["2023H2"], "recommendation": "no_change", "recommended_model": None}
    assert "[size_mw] report decision variant=primary output_months=4 unavailable=2024" in captured.err
    assert "2024: not available (no reportable trade in its bound months)." in text and "2024: not available (no bound output month)." not in text
    assert "| 2024 |" not in _head(text)
    assert _m0_lines(text) == [HEADER, SEP, *ROWS[:3]]


def test_a_bound_month_whose_only_trade_exits_on_the_window_end_has_no_reportable_trade(tmp_path):
    months = _months()
    months["2023-07"], months["2023-08"] = False, False
    months["2023-12"] = pd.DataFrame([_row("E6", NAMES[0], ("2023-12-20", "2023-12-20", "2024-01-01"), 10000, ((1.0, 2.0),) * 3)])
    out = _out(tmp_path, months)
    summary = report.run(out, prereg=lambda: RECEIPT)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert summary == {"stage": "report", "model": "M0", "months": 3, "periods": ["2024"], "recommendation": "no_change", "recommended_model": None}
    assert "2023H2: not available (no reportable trade in its bound months)." in text and "| 2023H2 |" not in _head(text)
    assert _m0_lines(text) == [HEADER, SEP, *ROWS[3:]]


def test_a_trade_exiting_on_the_window_end_is_excluded_and_one_exiting_the_day_before_is_counted(tmp_path):
    months = _months()
    months["2023-12"] = pd.DataFrame([
        _row("E7", NAMES[0], ("2023-12-20", "2023-12-20", "2023-12-31"), 10000, ((1.0, 2.0),) * 3),
        _row("E6", NAMES[0], ("2023-12-21", "2023-12-21", "2024-01-01"), 10000, ((1.0, 2.0),) * 3)])
    out = _out(tmp_path, months)
    report.run(out, prereg=lambda: RECEIPT)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    # hand count: 2023-07 E1, 2023-08 E2 and E7 (exits 2023-12-31) are in 2023H2; E6 exits on 2024-01-01 and is out
    assert [line.split("|")[3].strip() for line in text.splitlines() if line.startswith("| 2023H2 |")] == ["3", "3", "3"]


def _base_months():
    """The report world with 2024-03 unbound and 2024-02 holding only the declined row: 2024 has no P trade, and 2023H2 is ROWS[:3]."""
    months = _months()
    del months["2024-03"]
    months["2024-02"] = pd.DataFrame([_row("E5", NAMES[2], ("2024-02-10", None, None), np.nan, ((np.nan, np.nan),) * 3, status="not_taken")])
    return months


def _other_arms(months):
    """Other width arms of the events in the P rows, with very large P&L: a 0.5 row and an E row for E1 in 2023-07, and an E row for E5 in
    2024-02, where E5's only P row is declined. Every row of the two files carries k = 1.0, so a filter on k would take them in."""
    huge, e1, e5 = ((2.0, 1000.0), (1.8, 1000.0), (2.5, 1000.0)), ("2023-07-05", "2023-07-05", "2023-07-20"), ("2024-02-10", "2024-02-10", "2024-02-25")
    months["2023-07"] = pd.concat([months["2023-07"], _frame([_row("E1", NAMES[0], e1, 10000, huge, width_arm="0.5"),
                                                             _row("E1", NAMES[0], e1, 10000, huge, width_arm="E")])], ignore_index=True).assign(k=1.0)
    months["2024-02"] = pd.concat([months["2024-02"], _frame([_row("E5", NAMES[2], e5, 10000, huge, width_arm="E")])], ignore_index=True).assign(k=1.0)


def _report(out_dir, months):
    out = _out(out_dir, months)
    report.run(out, prereg=lambda: RECEIPT)
    return out, (out / "REPORT.md").read_text(encoding="utf-8")


def test_taken_rows_of_other_width_arms_never_enter_the_p_account(tmp_path):
    plain_out, plain = _report(tmp_path / "plain", _base_months())
    months = _base_months()
    _other_arms(months)
    arms_out, arms = _report(tmp_path / "arms", months)
    scored = pd.read_parquet(arms_out / "models" / "M0" / "scored" / "2023-07.parquet")
    assert set(scored.loc[scored["status"] == "taken", "width_arm"]) == {"1.0", "0.5", "E"}  # the other arms are really in the file
    def bound(line):
        return "population receipt hash" in line or line.startswith("proposed_rule.json sha256 ")  # the bound hashes: they differ between the runs
    lines = [line for line in arms.splitlines() if not bound(line)]
    assert lines == [line for line in plain.splitlines() if not bound(line)]  # equal but for the bound hashes lines
    assert _m0_lines(arms) == [HEADER, SEP, *ROWS[:3]]
    assert "2024: not available (no reportable trade in its bound months)." in arms


def test_a_bound_scored_file_without_width_arm_refuses_population_changed(tmp_path):
    out = _out(tmp_path)
    _scored(out, "2023-07", lambda path: _months()["2023-07"].drop(columns="width_arm").to_parquet(path, index=False))
    _refused_message(out, "lacks a needed column")


# ---- B. refusals: population_changed, and no REPORT.md or tmp file -------------------------

@pytest.mark.parametrize("drop_population", [False, True], ids=["population_present", "population_missing"])
def test_no_inner_summary_refuses_model_stage_missing_before_anything_else_is_read(tmp_path, monkeypatch, drop_population):
    out = _out(tmp_path)
    _summary(out).unlink()
    if drop_population:
        _pop(out).unlink()

    def no_read(*args, **kwargs):
        raise AssertionError("a scored file was read without an inner summary")
    monkeypatch.setattr(report.frozen_state_io, "read_hashed", no_read)
    _refused_as(out, "model_stage_missing", text="M0/inner")


@pytest.mark.parametrize("drop_population", [False, True], ids=["population_present", "population_missing"])
def test_no_m0_outer_summary_refuses_model_stage_missing_even_without_population(tmp_path, drop_population):
    out = _out(tmp_path)
    _outer_summary(out).unlink()
    if drop_population:
        _pop(out).unlink()
    with pytest.raises(Refusal) as caught:
        report.run(out, prereg=lambda: RECEIPT)
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT" and caught.value.details["reason"] == "model_stage_missing" and "M0/outer" in str(caught.value)
    assert not (out / "REPORT.md").exists() and not (out / "proposed_rule.json").exists()


def test_a_missing_run_model_stage_refuses_before_an_unreadable_m0_inner_summary_is_parsed(tmp_path):
    out = _out(tmp_path)
    (out / "models" / "BC" / "receipts" / "outer_summary.json").unlink()
    _summary(out).write_text("{not json", encoding="utf-8")  # M0's inner summary is unreadable: never parsed before the stage check
    _refused_as(out, "model_stage_missing", text="BC/outer")


def test_a_shifted_period_boundary_under_the_registered_names_refuses_windows_invalid(tmp_path):
    out = _out(tmp_path)
    block = copy.deepcopy(experiment_windows.REGISTERED.block())
    block["periods"][0]["end"], block["periods"][1]["start"] = "2023-12-01", "2023-12-01"  # the registered names, a moved boundary
    with pytest.raises(OpsError) as caught:
        report.run(out, prereg=lambda: {**RECEIPT, "windows": block})
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC" and caught.value.problem.details["reason"] == "windows_invalid"
    assert "the pass bar covers only the registered periods and their date boundaries (#3326)" in str(caught.value)
    assert not (out / "REPORT.md").exists() and not (out / "proposed_rule.json").exists()


@pytest.mark.parametrize("mutate, receipt, text", [
    pytest.param(lambda out: _pop(out).unlink(), None, "population.json is missing", id="population_missing"),
    pytest.param(lambda out: _edit_text(_pop(out), '"events": 4', '"events": 5'), None, "does not match its hash", id="population_edited"),
    pytest.param(lambda out: _rewrite(_pop(out), events=5), None, "(check population_receipt)", id="population_rewritten"),
    pytest.param(lambda out: _rewrite_m0(out, population_sha256="0" * 64), None, "(check population_sha256)", id="summary_population_sha256_differs"),
    pytest.param(lambda out: _edit_text(_summary(out), '"model": "M0"', '"model": "M1"'), None, "does not match its hash", id="summary_edited"),
    pytest.param(lambda out: _rewrite_m0(out, stage="prepare"), None, "(check stage)", id="summary_stage_wrong"),
    pytest.param(lambda out: _rewrite_m0(out, model="M1"), None, "(check model)", id="summary_model_wrong"),
    pytest.param(lambda out: None, {**RECEIPT, "spec_hash": "OTHER"}, "do not bind one M0 stage", id="spec_hash_differs"),
    pytest.param(lambda out: None, {**RECEIPT, "fill_model": {**FILL, "fvf_id": "0" * 64}}, "do not bind one M0 stage", id="guard_fill_differs"),
    pytest.param(lambda out: _fill_everywhere(out, {**FILL_BINDING, "fill_model_id": "F"}), None, "do not bind one M0 stage", id="binding_fill_model_id"),
    pytest.param(lambda out: _fill_everywhere(out, {**FILL_BINDING, "constants_id": "0" * 64}), None, "do not bind one M0 stage", id="binding_constants_id"),
    pytest.param(lambda out: _fill_everywhere(out, {**FILL_BINDING, "fvf_id": "1" * 64}), None, "do not bind one M0 stage", id="binding_fvf_id"),
    pytest.param(lambda out: _fill_everywhere(out, {**FILL_BINDING, "variant": "bogus"}), None, "do not bind one M0 stage", id="binding_variant"),
    pytest.param(lambda out: _rewrite_m0(out, months={**receipts.load_receipt(_summary(out))["months"], "2023-7": {"output": True, "scored_sha256": "0" * 64}}),
                 None, "not a YYYY-MM month", id="bad_month_key"),
    pytest.param(lambda out: (out / "models" / "M0" / "scored" / "2024-03.parquet").unlink(), None, "does not match its bound sha256", id="bound_scored_file_missing"),
])
def test_a_changed_binding_refuses_population_changed(tmp_path, mutate, receipt, text):
    out = _out(tmp_path)
    mutate(out)
    _refused_as(out, "population_changed", receipt or RECEIPT, text)


def test_a_scored_file_replaced_by_a_symlink_to_an_identical_copy_is_refused(tmp_path):
    out = _out(tmp_path)
    path = out / "models" / "M0" / "scored" / "2023-08.parquet"
    copy = tmp_path / "copy.parquet"
    copy.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(copy)
    _refused_as(out, "population_changed")


def test_a_scored_file_whose_bytes_changed_is_never_parsed(tmp_path, monkeypatch):
    out = _out(tmp_path)
    other = tmp_path / "other.parquet"
    _frame([_row("E8", NAMES[0], ("2023-08-11", "2023-08-11", "2023-08-26"), 10000, ((1.0, 2.0),) * 3)]).to_parquet(other, index=False)
    bad = other.read_bytes()
    (out / "models" / "M0" / "scored" / "2023-08.parquet").write_bytes(bad)  # the second bound file, with other bytes
    real, parsed = pq.ParquetFile, []

    def spy(source, *args, **kwargs):
        if source.getvalue() == bad:
            raise AssertionError("parsed a scored file whose sha256 does not match")
        parsed.append(source.getvalue())
        return real(source, *args, **kwargs)
    monkeypatch.setattr(report.pq, "ParquetFile", spy)
    _refused_message(out, "does not match its bound sha256")
    assert parsed, "the first, unchanged scored file was never parsed: the spy proves nothing"


def test_a_scored_file_whose_footer_exceeds_the_decoded_budget_is_refused_before_any_decode(tmp_path, monkeypatch):
    months = _months()
    months["2023-07"] = _frame([_row("E1", NAMES[0], ("2023-07-05", "2023-07-05", "2023-07-20"), 10000, ((2.0, 3.0),) * 3)]).assign(event_id="E" + "x" * 200000)
    out = _out(tmp_path, months)  # the first file in order: small on disk, large once decoded
    monkeypatch.setattr(report.diag, "MAX_DECODED_BYTES", 50_000)

    def no_decode(*args, **kwargs):
        raise AssertionError("a scored file was decoded past its footer budget")
    monkeypatch.setattr(pq.ParquetFile, "read", no_decode)
    _refused_message(out, "decoded size or row budget")


def test_a_scored_file_larger_than_the_cap_is_refused_and_writes_no_report(tmp_path, monkeypatch):
    out = _out(tmp_path)
    monkeypatch.setattr(decisions, "MAX_DECISIONS_BYTES", 1)
    with pytest.raises(Refusal) as caught:
        report.run(out, prereg=lambda: RECEIPT)
    assert caught.value.details["reason"] == "population_changed" and "larger than MAX_DECISIONS_BYTES" in str(caught.value)
    assert not (out / "REPORT.md").exists() and not (out / "proposed_rule.json").exists() and not list(out.glob("*.tmp"))


def _refused_message(out, text):
    with pytest.raises(Refusal) as caught:
        report.run(out, prereg=lambda: RECEIPT)
    assert caught.value.details["reason"] == "population_changed" and text in str(caught.value)
    assert not (out / "REPORT.md").exists() and not (out / "proposed_rule.json").exists() and not list(out.glob("*.tmp"))


def _scored(out, month, writer):
    """Rewrite one bound scored file with ``writer(path)``, and bind its new sha256 in the M0 inner summary. The refusals that use it come from the
    scored file itself, before any stage is loaded."""
    path = out / "models" / "M0" / "scored" / f"{month}.parquet"
    writer(path)
    months = {**receipts.load_receipt(_summary(out))["months"], month: {"output": True, "scored_sha256": _sha(path)}}
    _rewrite_m0(out, months=months)


def _delta(path, frame):
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, use_dictionary=False, column_encoding={"event_id": "DELTA_BYTE_ARRAY"})


def _listed(path, frame):
    frame.assign(event_id=pd.Series([["E1"]] * len(frame), index=frame.index)).to_parquet(path, index=False)


LONG = "E" + "x" * 10_000  # one event_id: a single dictionary entry on disk, 10,001 bytes for each row once expanded


def _long(month, n=100):
    """``n`` taken rows of LONG, all dated in ``month``: small encoded, large expanded."""
    return _frame([_row(LONG, NAMES[0], (f"{month}-05", f"{month}-05", f"{month}-20"), 10000, ((1.0, 2.0),) * 3) for _ in range(n)])


@pytest.mark.parametrize("writer", [_delta, _listed], ids=["delta_byte_array", "list_typed"])
def test_a_column_of_an_expanding_encoding_or_another_type_is_refused(tmp_path, writer):
    out = _out(tmp_path)
    _scored(out, "2023-07", lambda path: writer(path, _months()["2023-07"]))
    _refused_message(out, "another type or encoding")


def test_a_dictionary_column_that_expands_past_the_budget_is_refused_before_it_expands(tmp_path, monkeypatch):
    out = _out(tmp_path, {"2023-07": _long("2023-07")})
    footer = pq.read_metadata(out / "models" / "M0" / "scored" / "2023-07.parquet")
    encoded = sum(footer.row_group(i).column(j).total_uncompressed_size for i in range(footer.num_row_groups) for j in range(footer.num_columns))
    assert encoded < 500_000 < 100 * len(LONG)  # the footer fits the budget; the expansion does not
    monkeypatch.setattr(report.diag, "MAX_DECODED_BYTES", 500_000)
    reads, real = [], pq.ParquetFile.read

    def spy(self, *args, **kwargs):
        table = real(self, *args, **kwargs)
        reads.append(pa.types.is_dictionary(table.schema.field("event_id").type))
        return table
    monkeypatch.setattr(pq.ParquetFile, "read", spy)
    _refused_message(out, "decoded size or row budget")
    assert reads == [True]  # the only read kept event_id dictionary-encoded: nothing was expanded before the refusal


def test_the_row_budget_is_checked_across_files(tmp_path, monkeypatch):
    out = _out(tmp_path)  # six rows in five files, none of them over two
    monkeypatch.setattr(report.diag, "MAX_ROWS", 5)
    _refused_message(out, "decoded size or row budget")
    monkeypatch.setattr(report.diag, "MAX_ROWS", 6)
    assert report.run(out, prereg=lambda: RECEIPT)["months"] == 5


def test_the_decoded_byte_budget_accumulates_across_files(tmp_path, monkeypatch):
    monkeypatch.setattr(report.diag, "MAX_DECODED_BYTES", 800_000)
    one = _out(tmp_path / "one", {"2023-07": _long("2023-07", 50)})  # about 0.5 MB decoded: under the budget
    assert report.run(one, prereg=lambda: RECEIPT)["months"] == 1
    out = _out(tmp_path / "three", {m: _long(m, 50) for m in ("2023-07", "2023-08", "2023-09")})  # each under; about 1.5 MB together
    _refused_message(out, "decoded size or row budget")


def test_a_month_with_no_taken_rows_is_accepted_and_gives_no_rows(tmp_path):
    months = _months()
    del months["2024-03"]
    declined = _frame([_row("E5", NAMES[2], ("2024-02-10", None, None), np.nan, ((np.nan, np.nan),) * 3, status="not_taken")])
    months["2024-02"] = pd.concat([pd.DataFrame(columns=report.COLUMNS), declined], ignore_index=True)  # as inner builds a month with no taken rows
    out = _out(tmp_path, months)
    summary = report.run(out, prereg=lambda: RECEIPT)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert summary == {"stage": "report", "model": "M0", "months": 4, "periods": ["2023H2"], "recommendation": "no_change", "recommended_model": None}
    assert "| 2024 |" not in _head(text) and "2024: not available (no reportable trade in its bound months)." in text


def test_a_null_event_date_in_an_arrow_written_column_is_refused_as_dated_outside_its_month(tmp_path):
    months = _months()
    months["2024-02"] = months["2024-02"].assign(event_date=pd.Series([pd.Timestamp("2024-02-05"), None], dtype=pd.ArrowDtype(pa.timestamp("ns"))))
    _refused_message(_out(tmp_path, months), "dated outside its month")


def test_extra_columns_outside_columns_are_never_decoded(tmp_path, monkeypatch):
    months = _months()
    months["2024-02"] = months["2024-02"].assign(extra=pd.Series([[1, 2]] * 2))
    names, real = [], pq.ParquetFile.read

    def spy(self, *args, **kwargs):
        table = real(self, *args, **kwargs)
        names.append(table.column_names)
        return table
    monkeypatch.setattr(pq.ParquetFile, "read", spy)
    out = _out(tmp_path, months)
    assert report.run(out, prereg=lambda: RECEIPT)["months"] == 5
    assert names and all(n == report.COLUMNS for n in names)  # the extra list-typed column is never read


def _drop_harsh_exit(months):
    months["2024-02"] = months["2024-02"].drop(columns="exit_value_harsh")


def _nan_mid_entry(months):
    months["2023-08"] = months["2023-08"].assign(entry_cost_mid=np.nan)


def _null_exit(months):
    months["2023-07"] = months["2023-07"].assign(exit_date=None)


def _unknown_structure(months):
    months["2024-02"] = months["2024-02"].replace({NAMES[1]: "XX"})


def _taken_dated_outside(months):
    months["2024-02"].loc[0, "event_date"] = pd.Timestamp("2024-01-15")  # row 0 is the taken E3


def _declined_dated_outside(months):
    months["2024-02"].loc[1, "event_date"] = pd.Timestamp("2024-01-15")  # row 1 is the declined E5


def _null_event_date(months):
    months["2024-02"].loc[0, "event_date"] = pd.NaT


@pytest.mark.parametrize("edit, text", [
    pytest.param(_drop_harsh_exit, "lacks a needed column", id="missing_column"),
    pytest.param(_nan_mid_entry, "a non-finite money value", id="nan_money_on_a_taken_row"),
    pytest.param(_null_exit, "a taken row has a missing entry_date or exit_date", id="null_exit_date"),
    pytest.param(_unknown_structure, "a taken row has a structure outside NAMES", id="unknown_structure"),
    pytest.param(_taken_dated_outside, "has a row dated outside its month", id="taken_row_dated_outside_its_month"),
    pytest.param(_declined_dated_outside, "has a row dated outside its month", id="declined_row_dated_outside_its_month"),
    pytest.param(_null_event_date, "has a row dated outside its month", id="null_event_date"),
])
def test_a_bad_scored_row_refuses_population_changed(tmp_path, edit, text):
    months = _months()
    edit(months)
    _refused_as(_out(tmp_path, months), "population_changed", text=text)


@pytest.mark.parametrize("edit, text", [
    pytest.param(_nan_mid_entry, "a taken row has a non-finite money value", id="nan_money_on_a_taken_row"),
    pytest.param(_taken_dated_outside, "has a row dated outside its month", id="taken_row_dated_outside_its_month"),
])
def test_a_bad_scored_row_leaves_an_existing_report_byte_identical(tmp_path, edit, text):
    months = _months()
    edit(months)
    out = _out(tmp_path, months)
    (out / "REPORT.md").write_bytes(b"an earlier report\n")
    with pytest.raises(Refusal) as caught:
        report.run(out, prereg=lambda: RECEIPT)
    assert caught.value.details["reason"] == "population_changed" and text in str(caught.value)
    assert (out / "REPORT.md").read_bytes() == b"an earlier report\n" and not list(out.glob("*.tmp"))


def _text_date(months, month, col, value, row=0):
    """``months[month]`` with ``col`` written as a text column: each date as YYYY-MM-DD, a missing date as null, and row ``row`` holding ``value``."""
    frame = months[month].copy()
    dates = [d.strftime("%Y-%m-%d") if pd.notna(d) else None for d in frame[col]]
    dates[row] = value
    frame[col] = pd.Series(dates, index=frame.index, dtype=pd.ArrowDtype(pa.string()))
    months[month] = frame


@pytest.mark.parametrize("value", [None, ""], ids=["null", "blank"])
@pytest.mark.parametrize("placement", ["inside_a_window", "outside_every_window"])
@pytest.mark.parametrize("col", ["entry_date", "exit_date"])
def test_a_taken_row_with_a_missing_entry_or_exit_date_refuses_wherever_it_sits(tmp_path, col, placement, value):
    months = _months()
    months["2023-03"] = pd.DataFrame([_row("E10", NAMES[0], ("2023-03-05", "2023-03-05", "2023-03-20"), 10000, ((1.0, 2.0),) * 3)])
    month = "2023-07" if placement == "inside_a_window" else "2023-03"  # 2023-03 is in no report window
    _text_date(months, month, col, value)
    _refused_message(_out(tmp_path, months), "a taken row has a missing entry_date or exit_date")


def test_a_refusal_leaves_an_existing_report_byte_identical(tmp_path):
    out = _out(tmp_path)
    (out / "REPORT.md").write_bytes(b"an earlier report\n")
    (out / "proposed_rule.json").write_bytes(b"an earlier rule\n")
    with pytest.raises(Refusal) as caught:
        report.run(out, prereg=lambda: {**RECEIPT, "spec_hash": "OTHER"})
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT" and caught.value.details["reason"] == "population_changed"
    assert (out / "REPORT.md").read_bytes() == b"an earlier report\n" and (out / "proposed_rule.json").read_bytes() == b"an earlier rule\n" and not list(out.glob("*.tmp"))


def test_a_late_failure_at_the_report_replace_leaves_no_rule_and_an_earlier_report_byte_identical_and_no_tmp(tmp_path, monkeypatch):
    out = _out(tmp_path)
    (out / "REPORT.md").write_bytes(b"an earlier report\n")
    calls = []
    real_replace = report.os.replace

    def second_fails(src, dst, *args, **kwargs):
        calls.append(str(dst))
        if len(calls) == 2: raise OSError("late failure")
        return real_replace(src, dst, *args, **kwargs)
    monkeypatch.setattr(report.os, "replace", second_fails)
    with pytest.raises(OSError, match="late failure"):
        report.run(out, prereg=lambda: RECEIPT)
    assert calls[1].endswith("REPORT.md")
    assert not (out / "proposed_rule.json").exists() and (out / "REPORT.md").read_bytes() == b"an earlier report\n" and not list(out.glob("*.tmp"))


def test_a_failure_at_the_first_replace_leaves_both_earlier_files_byte_identical(tmp_path, monkeypatch):
    out = _out(tmp_path)
    (out / "REPORT.md").write_bytes(b"an earlier report\n")
    (out / "proposed_rule.json").write_bytes(b"an earlier rule\n")

    def first_fails(src, dst, *args, **kwargs):
        raise OSError("first failure")
    monkeypatch.setattr(report.os, "replace", first_fails)
    with pytest.raises(OSError, match="first failure"):
        report.run(out, prereg=lambda: RECEIPT)
    assert (out / "REPORT.md").read_bytes() == b"an earlier report\n" and (out / "proposed_rule.json").read_bytes() == b"an earlier rule\n"
    assert not list(out.glob("*.tmp"))


def test_a_rerun_gives_byte_identical_report_and_rule(tmp_path):
    out = _out(tmp_path)
    report.run(out, prereg=lambda: RECEIPT)
    first = ((out / "REPORT.md").read_bytes(), (out / "proposed_rule.json").read_bytes())
    report.run(out, prereg=lambda: RECEIPT)
    assert ((out / "REPORT.md").read_bytes(), (out / "proposed_rule.json").read_bytes()) == first


# ---- C. run.py: the report stage gates ------------------------------------------------------

def _report_argv(tmp_path, *extra):
    """The report argv with a missing --expected file and a sources module that does not exist: neither is read by the report stage."""
    argv = _argv(tmp_path, tmp_path / "missing.json", sources_spec="no_such_module_exp191:make")
    argv[1] = "report"
    return argv + list(extra)


def test_the_report_stage_succeeds_unbounded_without_expected_or_sources(tmp_path, monkeypatch, capsys, passed_guard):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    _out(tmp_path)
    code = RUN_MODULE.main(_report_argv(tmp_path))
    captured = capsys.readouterr()
    assert code == 0 and json.loads(captured.out) == {"stage": "report", "model": "M0", "months": 5, "periods": ["2023H2", "2024"],
                                                       "recommendation": "no_change", "recommended_model": None}


def test_the_guard_refuses_the_report_stage_first_on_an_empty_out_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("BOUNDED_RUN_NESTED", raising=False)
    code = RUN_MODULE.main(_report_argv(tmp_path))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and refusal["reason"] == "planned_row_missing"
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("extra", [["--model", "M0"], ["--f-pins", "x.json"], ["--f-quotes", "m:f"], ["--fill-variant", "primary"]])
def test_an_inner_only_flag_on_report_refuses_before_anything_is_read(tmp_path, capsys, passed_guard, extra):
    code = RUN_MODULE.main(_report_argv(tmp_path, *extra))
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "INVALID_EXPERIMENT_SPEC" and refusal["reason"] == "inner_only_flags"
    assert not (tmp_path / "out").exists()


def test_a_report_refusal_exits_two_with_its_reason(tmp_path, capsys, passed_guard):
    code = RUN_MODULE.main(_report_argv(tmp_path))  # no inner stage has run
    refusal = json.loads(capsys.readouterr().out)
    assert code == 2 and refusal["refused"] == "EXPERIMENT_IDENTITY_CONFLICT" and refusal["reason"] == "model_stage_missing"


# ---- D. end to end through the real stages and run.py ---------------------------------

def _walk(oracles):
    """The test's own account walk: every trade is open at once, equity stays at 200,000 while they are open, and trades are visited by
    secured cash, largest first. A trade funds floor(min(max(0.25 * headroom / secured, 1), headroom / secured)) contracts, with
    headroom = 0.66 * equity - open secured, when that is at least 1."""
    open_secured, funded = 0.0, []
    for o in sorted(oracles, key=lambda x: -x["secured"]):
        headroom = 0.66 * 200000.0 - open_secured
        contracts = math.floor(min(max(0.25 * headroom / o["secured"], 1.0), headroom / o["secured"]))
        if contracts >= 1:
            open_secured += contracts * o["secured"]
            funded.append((contracts, o))
    return funded


def test_the_report_of_the_synthetic_world_matches_the_account_oracle_and_binds_every_stage(tmp_path, monkeypatch, capsys, m0, stubbed):
    monkeypatch.setenv("BOUNDED_RUN_NESTED", "1")
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)  # prepare, then every arm's inner, M0 first
    for arm in ARMS: _outer(src, out, frames, pins, receipt, model=arm)  # every arm's outer, M0 first
    monkeypatch.setattr(guard, "require_preregistration", lambda *a, **k: receipt)
    capsys.readouterr()
    argv = _argv(tmp_path, _expected_file(tmp_path))
    argv[1] = "report"
    assert RUN_MODULE.main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["stage"] == "report" and result["model"] == "M0" and result["months"] == 1 and result["periods"] == ["2024"]
    scored = pd.read_parquet(out / "models" / "M0" / "scored" / "2024-02.parquet")
    arms = set(scored.loc[scored["status"] == "taken", "width_arm"])
    assert "E" in arms and arms - {"1.0"}  # the file holds taken rows of other width arms, E among them: the P filter is not vacuous
    taken = scored[(scored["status"] == "taken") & (scored["width_arm"] == "1.0")]
    chunk, pos = _chunk_2024()
    oracles = []
    for rec in taken.to_dict("records"):
        traded = _traded(chunk, pos, str(rec["event_id"]), rec["structure"])
        legs = [(float(chunk["strike"][leg["idx"]]), leg["side"] == "buy", float(leg["qty"])) for leg in traded]
        debit, proceeds = _a_oracle(traded, chunk, "primary")
        mid = sum(q * (1.0 if buy else -1.0) * _quote(k)[0] for k, buy, q in legs)  # the quotes are the same on entry and exit: mid exit = mid entry
        harsh_entry = sum(q * (_quote(k)[2] if buy else -_quote(k)[1]) for k, buy, q in legs)  # harsh opens at alpha 0: a buy at the ask, a sell at the bid
        harsh_exit = sum(q * (_quote(k)[1] if buy else -_quote(k)[2]) for k, buy, q in legs)  # harsh closes: a bought leg sells at the bid, a sold leg buys back at the ask
        oracles.append({"secured": sum(100.0 * q * k for k, buy, q in legs if not buy), "primary": (debit, proceeds), "mid": (mid, mid),
                        "harsh": (harsh_entry, harsh_exit)})
    assert oracles and all(o["secured"] > 0 for o in oracles)
    funded, rows = _walk(oracles), []
    for label, view in (("model A", "primary"), ("mid", "mid"), ("harsh", "harsh")):
        pnl = sum(c * 100.0 * (o[view][1] - o[view][0]) for c, o in funded)
        final = 200000.0 + pnl
        rows.append(f"| 2024 | {label} | {len(oracles)} | {len(funded)} | {final:.2f} | {100 * (final / 200000.0 - 1):.2f} | {100 * min(0.0, final / 200000.0 - 1):.2f} |")
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert _m0_lines(text) == [HEADER, SEP, *rows]
    assert "2023H2: not available (no bound output month)." in text
    assert "## Per-model tables" in text and "### Proposed width rule" in text
    # every stage of every model is bound: the six models' summary hashes in the rule are the files' own
    rule = json.loads((out / "proposed_rule.json").read_text(encoding="utf-8"))
    for m in ARMS:
        assert rule["bound"]["inner_summaries"][m] == receipts.load_receipt(out / "models" / m / "receipts" / "inner_summary.json")["content_hash"]
        assert rule["bound"]["outer_summaries"][m] == receipts.load_receipt(out / "models" / m / "receipts" / "outer_summary.json")["content_hash"]
    assert [(row["model"], row["width"]) for row in rule["pass_rows"]] == [
        ("M0", "A"), ("M0", "D"), ("M0", "B"), ("M0", "E"),
        ("BC", "P"), ("BC", "A"), ("BC", "D"), ("BC", "B"), ("BC", "E"),
        ("M3", "P"), ("M3", "A"), ("M3", "D"), ("M3", "B"), ("M3", "E"),
        ("E-log", "P"), ("E-log", "A"), ("E-log", "D"), ("E-log", "B"), ("E-log", "E"),
        ("N-log", "P"), ("N-log", "A"), ("N-log", "D"), ("N-log", "B"), ("N-log", "E"),
        ("Q_raw", "P"), ("Q_raw", "A"), ("Q_raw", "D"), ("Q_raw", "B"), ("Q_raw", "E")]
    # no candidate passes: the world has no 2023H2 output month, so every account returns exactly 0.0 there, and a candidate must STRICTLY
    # beat the reference's 0.0 (0.0 > 0.0 is false)
    assert rule["recommendation"] == "no_change" and rule["model"] is None and rule["model_id"] is None and rule["model_arms"] == [] and rule["rows"] == []
    assert rule["variant"] == "primary" and rule["deciding"] is True
    for row in rule["pass_rows"]:
        assert row["passed"] is False and row["beats"]["2023H2"] is False and row["positive"]["2023H2"] is False and "not_beat_2023H2" in row["fails"]
    assert result["recommendation"] == "no_change" and result["recommended_model"] is None


# ---- E. per-model tables, the rule's flatness and declined share, and the bias and views refusals (S6b part 1) -----------

def _sr(eid, structure, width, status, month="2025-02"):
    """A 2025 scored row at width arm ``width``: a taken row (debit 1.0, exit value 2.0 in each view), or a declined one (``status``, no prices)."""
    day = f"{month}-05"
    if status == "taken": return _row(eid, structure, (day, day, f"{month}-20"), 10000, ((1.0, 2.0),) * 3, width_arm=width)
    return _row(eid, structure, (day, None, None), np.nan, ((np.nan, np.nan),) * 3, status=status, width_arm=width)


DECLINED_M3 = {  # BFLY-P at k 1.5: 4 rows, 1 declined; BFLY-P5 at k 1.0: 6 rows, 4 declined; other widths and CTR5 (0.5 only) never count
    "2025-02": _frame([_sr("F1", NAMES[0], "1.5", "taken"), _sr("F2", NAMES[0], "1.5", "taken"), _sr("F3", NAMES[0], "1.5", "not_taken"),
                       _sr("F4", NAMES[0], "1.0", "taken"), _sr("F5", NAMES[0], "1.0", "taken"), _sr("F6", NAMES[0], "1.0", "taken"),
                       _sr("F7", NAMES[1], "1.0", "taken"), _sr("F8", NAMES[1], "1.0", "not_taken"), _sr("F9", NAMES[1], "1.0", "not_taken"), _sr("F10", NAMES[1], "1.0", "not_taken"),
                       _sr("F11", NAMES[3], "0.5", "not_taken"), _sr("F12", NAMES[3], "0.5", "not_taken")]),
    "2025-03": _frame([_sr("F13", NAMES[0], "1.5", "taken", "2025-03"), _sr("F14", NAMES[1], "1.0", "taken", "2025-03"), _sr("F15", NAMES[1], "1.0", "not_taken", "2025-03")]),
}


def _head(text):
    """The report before its per-model tables."""
    return text.split("## Per-model tables", 1)[0]


def _labels_above(text):
    """The non-blank line above the header row of every markdown table in ``text``."""
    lines = text.splitlines()
    return [lines[next(j for j in range(i - 2, -1, -1) if lines[j].strip())] for i, line in enumerate(lines) if line.startswith("|---")]


def test_the_per_model_tables_carry_the_hand_written_rows_and_a_post_hoc_line_above_every_table(tmp_path):
    out = _out(tmp_path)
    report.run(out, prereg=lambda: RECEIPT)
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    per = text.split("## Per-model tables", 1)[1].split("## Pass table and recommendation", 1)[0]
    rows = ["| 2023 | M0 | 10 | 9 | 9 | 0 |", "| 2025 | N-log | 14 | 11 | 13 | 2 |",  # coverage
            "| 2023-07 | 2022-07-01 | 2023-07-01 | 2023-06-30 | 600 | 12.500 | 10.000 | 1.2500 | False |",  # BC, fixed month
            "| 2025-02 | 2024-02-01 | 2025-02-01 | 2025-01-31 | 520 | 3.000 | 4.000 | 0.7500 | False |",  # BC, later outer month
            "| BFLY-P | 1.0 | 1.0 | 1.0 | k=1.0: 1.000 | 1.000 | False | 0 | 4 |",  # factors
            "| BFLY-P | 0.67 | n/a | n/a | 3 | n/a |", "| BFLY-P | 1.0 | 10.00 | 5.00 | 300 | 0.125 |", "| BFLY-P | E | - | - | - | 0.250 |",  # curves
            "| P | 2023H2 | 1 | 10.00 | 11.00 | 8.00 | -3.00 | 0.210 |", "| P | 2024 | 1 | 20.00 | 21.00 | 18.00 | -3.00 | 0.230 |",  # accounts
            "| P | 2025 | 1 | -5.00 | -4.00 | -7.00 | -3.00 | 0.250 |", "| A | 2023H2 | 1 | -100.00 | -99.00 | -102.00 | -3.00 | 0.210 |",
            "| P | 2023H2 | BFLY-P | 4 | 1 | fill=1; quote=2 |"]  # non-trades
    for row in rows: assert row in per.splitlines(), row
    assert "### M0: accounts at model A, mid and harsh (2025 NOT blind for widths or models)" in per
    labels = _labels_above(per)
    assert len(labels) == 26 and all(line == POST_HOC for line in labels)  # coverage, BC, and four tables for each of six models


def test_the_rule_rows_carry_each_structures_flatness_and_the_declined_share_of_the_recommended_model_at_its_k(tmp_path, capsys):
    out = _out(tmp_path, over={("M3", "B"): PASS_ACCT}, b_bodies={"M3": m3_b()},
               outer={"M0": {"2025-02": _frame([_sr("G1", NAMES[0], "1.5", "not_taken")])}, "M3": DECLINED_M3})  # M0's own file would give 1.0 for BFLY-P
    capsys.readouterr()
    summary = report.run(out, prereg=lambda: RECEIPT)
    assert summary["recommendation"] == "B" and summary["recommended_model"] == "M3"
    assert "[size_mw] report declined_share model=M3 width=B months=2" in capsys.readouterr().err
    rows = json.loads((out / "proposed_rule.json").read_text(encoding="utf-8"))["rows"]
    assert [(r["structure"], r["k"], r["divisor"]) for r in rows] == [
        ("BFLY-P", 1.5, "divisor / 1.5"), ("BFLY-P5", 1.0, "divisor / 1.0"), ("CND-PS", 1.0, "divisor / 1.0"), ("CTR5", 1.0, "divisor / 1.0"),
        ("RAMP7", 1.0, "divisor / 1.0"), ("TWIN-P", 1.0, "divisor / 1.0"), ("TWIN-P5", 1.0, "divisor / 1.0")]
    assert rows[0]["flatness_se"] == pytest.approx(2.0) and [r["flatness_se"] for r in rows[1:]] == [0.0, 0.0, 0.0, None, 0.0, 0.0]  # RAMP7: k 1.0 not scored
    assert rows[0]["declined_share"] == 0.25 and rows[1]["declined_share"] == pytest.approx(0.6667, abs=1e-4)  # 1 of 4, and 4 of 6 (per-month shares differ)
    assert all(r["declined_share"] is None for r in rows[2:])  # CTR5's rows are at 0.5, not at its k
    lines = (out / "REPORT.md").read_text(encoding="utf-8").splitlines()
    for line in ("| BFLY-P | 1.5 | divisor / 1.5 | 2.000 | 0.250 |", "| BFLY-P5 | 1.0 | divisor / 1.0 | 0.000 | 0.667 |", "| CND-PS | 1.0 | divisor / 1.0 | 0.000 | n/a |",
                 "| CTR5 | 1.0 | divisor / 1.0 | 0.000 | n/a |", "| RAMP7 | 1.0 | divisor / 1.0 | n/a | n/a |", "| TWIN-P | 1.0 | divisor / 1.0 | 0.000 | n/a |",
                 "| TWIN-P5 | 1.0 | divisor / 1.0 | 0.000 | n/a |"):
        assert line in lines, line


def test_an_e_or_no_change_recommendation_reads_no_outer_scored_file(tmp_path):
    for out, over in ((_out(tmp_path / "e", over={("M0", "E"): PASS_ACCT}), "E"), (_out(tmp_path / "none"), "no_change")):
        for m in ARMS: (out / "models" / m / "scored" / "2025-02.parquet").write_bytes(b"\x00 garbage, not parquet")  # never parsed
        summary = report.run(out, prereg=lambda: RECEIPT)
        assert summary["recommendation"] == over and json.loads((out / "proposed_rule.json").read_text(encoding="utf-8"))["rows"] == []


def test_a_changed_outer_file_of_the_recommended_model_refuses_population_changed(tmp_path):
    out = _out(tmp_path, over={("M3", "B"): PASS_ACCT}, b_bodies={"M3": m3_b()}, outer={"M3": DECLINED_M3})
    _frame([_sr("F1", NAMES[0], "1.5", "taken")]).to_parquet(out / "models" / "M3" / "scored" / "2025-02.parquet", index=False)
    _refused_as(out, "population_changed", text="scored file 2025-02 does not match its bound sha256")


def test_a_null_status_in_the_declined_share_read_refuses_population_changed(tmp_path):
    frame = _frame([_sr("N1", NAMES[0], "1.5", "taken")])
    frame["status"] = pd.Series([None], index=frame.index, dtype=pd.ArrowDtype(pa.string()))  # a null status, as text_date writes a null date
    bad = {"2025-02": frame}
    _refused_as(_out(tmp_path, over={("M3", "B"): PASS_ACCT}, b_bodies={"M3": m3_b()}, outer={"M3": bad}), "population_changed", text="has a null status")


def test_a_bound_outer_month_outside_2025_refuses_population_changed(tmp_path):
    late = {**DECLINED_M3, "2024-12": _frame([_sr("P1", NAMES[0], "1.5", "taken", "2024-12")])}
    _refused_as(_out(tmp_path, over={("M3", "B"): PASS_ACCT}, b_bodies={"M3": m3_b()}, outer={"M3": late}), "population_changed", text="is not a 2025 YYYY-MM month")


def test_a_missing_bias_ratio_refuses_population_changed_and_never_tuning_receipt_missing(tmp_path):
    out = _out(tmp_path)
    (out / "receipts" / "bias_ratio.json").unlink()
    _refused_as(out, "population_changed", text="bias_ratio.json does not bind this population")


def test_a_rewritten_bias_ratio_refuses_population_changed(tmp_path):
    out = _out(tmp_path)
    _rewrite(out / "receipts" / "bias_ratio.json", months={**BIAS["months"], "2023-07": {**BIAS["months"]["2023-07"], "r": 1.5}})
    _refused_as(out, "population_changed", text="bias_ratio.json does not bind this population")


def test_a_bc_outer_month_that_bias_ratio_also_holds_refuses_population_changed(tmp_path):
    out = _out(tmp_path)
    _rewrite(_outer_summary(out, "BC"), bias_ratios={"2025-01": BIAS["months"]["2025-01"]})
    _refused_as(out, "population_changed", text="both hold month 2025-01")


def test_a_summary_account_without_views_refuses_population_changed(tmp_path):
    out = _out(tmp_path)
    results = receipts.load_receipt(_summary(out))["results"]
    del results["P"]["2023H2"]["account"]["views"]
    _rewrite_m0(out, results=results)
    _refused_as(out, "population_changed", text="views")


def test_a_curve_width_that_the_b_scores_lack_refuses_population_changed_and_writes_nothing(tmp_path):
    body = m3_b()
    body[NAMES[3]]["scores"] = {k: v for k, v in body[NAMES[3]]["scores"].items() if k != "2.5"}  # M3's E curve of CTR5 still holds width 2.5
    _refused_as(_out(tmp_path, b_bodies={"M3": body}), "population_changed", text="curve and B score widths differ")
