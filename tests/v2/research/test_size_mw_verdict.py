"""EXP-191 S6a tests (size_mw_verdict through size_mw_report.run): the pass table, the recommendation, the proposed rule and the report's pass section,
on hand-built out-dirs whose every value is written here. Each case runs report.run and reads proposed_rule.json and REPORT.md back. Nothing here
calls the code under test to make an expected value: the rule rows are written here by hand.

The shared fixture (tests/v2/research/test_size_mw_report.py: _out, _build) writes every model's stages; the refusals rewrite its files."""
import copy
import json
import shutil

import pytest

from engine.v2.ops.errors import OpsError
from experiments import experiment_windows, size_mw_report as report, size_mw_success as mw, size_pnl_receipts as receipts
from experiments.size_mw_verdict import LABEL, LABEL_2025, QRAW_NOTE
from experiments.size_pnl_shortvol import NAMES, Refusal
from tests.v2.research.test_size_mw_prepare import RECEIPT
from tests.v2.research.test_size_mw_report import FILL_BINDING, PASS_ACCT, _out, _refused_as, _rewrite

ARMS = ("M0", "BC", "M3", "E-log", "N-log", "Q_raw")
RULE_SENTENCE = "The proposed width rule is in proposed_rule.json (its rows' flatness_se and declined_share, and the rule table, are added in slice S6b)."
DEFAULT_FAILS = ["not_beat_2025", "not_beat_2023H2", "not_beat_2024", "guard", "not_positive_2025", "positive_periods"]
REFERENCE_ROW = "| M0 | P | 10.00 | 10.00 | -5.00 | - | - | - | 0.250 | 0.250 | - | - | - | reference |"
FAILING_ROW = ("| M0 | A | -100.00 | -100.00 | -100.00 | False | False | False | 0.250 | 0.250 | 7 | False | "
               "not_beat_2025;not_beat_2023H2;not_beat_2024;guard;not_positive_2025;positive_periods | - |")


def _run(out):
    """report.run on ``out`` and the two files it wrote, read back: (summary, proposed rule, REPORT.md text)."""
    summary = report.run(out, prereg=lambda: RECEIPT)
    return summary, json.loads((out / "proposed_rule.json").read_text(encoding="utf-8")), (out / "REPORT.md").read_text(encoding="utf-8")


def _label_above_each_table(text):
    """The non-blank line above the header row of every markdown table in the report."""
    lines = text.splitlines()
    above = []
    for i, line in enumerate(lines):
        if line.startswith("|---"):
            j = i - 2
            while not lines[j].strip(): j -= 1
            above.append(lines[j])
    return above


def _pick(rule):
    """The passing candidates as 'model/width' strings, in the rule's pass_rows order."""
    return [f"{r['model']}/{r['width']}" for r in rule["pass_rows"] if r["passed"]]


def _m3_b():
    """M3's tuned B body, hand-written: NAMES[0] at k 1.5 (scores 0.10 at k 1.0 and 0.30 at k 1.5, each se 0.10), every other structure at k 1.0."""
    flat = {"1.0": {"ret": 0.1, "se": 0.05, "trades": 300, "not_scored": False}}
    peak = {"1.0": {"ret": 0.10, "se": 0.10, "trades": 300, "not_scored": False}, "1.5": {"ret": 0.30, "se": 0.10, "trades": 300, "not_scored": False}}
    return {n: {"k": 1.5 if n == NAMES[0] else 1.0, "flags": [], "members": [n], "scores": peak if n == NAMES[0] else flat} for n in NAMES}


# ---- the default world: nothing passes -------------------------------------------------------

def test_the_default_world_passes_nothing_and_writes_the_literal_rule_summary_and_report(tmp_path):
    out = _out(tmp_path)
    summary, rule, text = _run(out)
    assert summary == {"stage": "report", "model": "M0", "months": 5, "periods": ["2023H2", "2024"], "recommendation": "no_change", "recommended_model": None}
    assert {k: rule[k] for k in ("experiment", "label", "label_2025", "variant", "deciding", "model", "model_id", "model_arms", "recommendation", "rows")} == {
        "experiment": "EXP-191", "label": "POST-HOC (EXP-191, model A)", "label_2025": "2025 NOT blind for widths or models", "variant": "primary", "deciding": True,
        "model": None, "model_id": None, "model_arms": [], "recommendation": "no_change", "rows": []}
    assert [(r["model"], r["width"]) for r in rule["pass_rows"]] == list(mw.CANDIDATES) and len(rule["pass_rows"]) == 29
    assert rule["pass_rows"][0] == {"model": "M0", "width": "A", "beats": {"2023H2": False, "2024": False, "2025": False},
                                    "breakeven": {"x": 0.25, "production": 0.25, "margin_ok": True}, "lost_structures": 7, "guard_ok": False,
                                    "same_k": False, "passed": False, "fails": DEFAULT_FAILS,
                                    "positive": {"2023H2": False, "2024": False, "2025": False}, "positive_ok": False}
    assert all(r["passed"] is False and r["fails"] == DEFAULT_FAILS for r in rule["pass_rows"])
    pop_hash = receipts.load_receipt(out / "receipts" / "population.json")["content_hash"]
    stages = {m: {s: receipts.load_receipt(out / "models" / m / "receipts" / f"{s}_summary.json")["content_hash"] for s in ("inner", "outer")} for m in ARMS}
    assert rule["bound"] == {"spec_hash": "SPEC", "population_receipt": pop_hash, "fill_model": FILL_BINDING,
                             "inner_summaries": {m: stages[m]["inner"] for m in ARMS}, "outer_summaries": {m: stages[m]["outer"] for m in ARMS}}
    assert text.startswith("# EXP-191 report\n")
    assert REFERENCE_ROW in text and FAILING_ROW in text
    assert "Recommendation: no change." in text and f"**{LABEL}**. {LABEL_2025}." in text
    assert RULE_SENTENCE in text
    labels = _label_above_each_table(text)
    assert len(labels) == 2 and labels[0] == f"**{LABEL}**" and all(line.startswith(f"**{LABEL}**") for line in labels)
    q_raw = [line for line in text.splitlines() if line.startswith("| Q_raw |")]
    assert len(q_raw) == 5 and all(line.endswith(f"| {QRAW_NOTE} |") for line in q_raw)
    assert all(line.endswith("| - |") for line in text.splitlines() if line.startswith(("| BC |", "| M0 |")) and "reference" not in line)
    assert "Limits: no multiplicity correction over 29 candidates (24 before Q_raw); 2023H2 and 2024 are in-sample for A, B and D;" in text


# ---- passing candidates and the rule rows -----------------------------------------------------

def test_m3_b_and_q_raw_p_pass_so_m3_b_is_recommended_with_the_hand_counted_rows(tmp_path):
    out = _out(tmp_path, over={("M3", "B"): PASS_ACCT, ("Q_raw", "P"): PASS_ACCT}, b_bodies={"M3": _m3_b()})
    summary, rule, text = _run(out)
    assert summary == {"stage": "report", "model": "M0", "months": 5, "periods": ["2023H2", "2024"], "recommendation": "B", "recommended_model": "M3"}
    assert _pick(rule) == ["M3/B", "Q_raw/P"]  # Q10: Q_raw ranks last, so the earlier M3 wins
    assert rule["model"] == "M3" and rule["model_id"] == "id-M3" and rule["model_arms"] == ["M3"] and rule["recommendation"] == "B"
    rows = rule["rows"]
    assert [r["structure"] for r in rows] == list(NAMES)
    assert all(set(r) == {"structure", "k", "divisor"} for r in rows)  # flatness_se and declined_share are slice S6b's
    assert rows[0] == {"structure": NAMES[0], "k": 1.5, "divisor": "divisor / 1.5"}  # M3's hand-written B body: k 1.5 is non-default
    assert rows[1] == {"structure": NAMES[1], "k": 1.0, "divisor": "divisor / 1.0"}
    assert all(r["k"] == 1.0 and r["divisor"] == "divisor / 1.0" for r in rows[2:])
    assert "Recommendation: model M3 (M3), width B." in text
    assert RULE_SENTENCE in text
    assert "A candidate passes, so a spread050 run is required; any pass/fail or recommendation difference is reported as sensitive to wide-leg cost (compared by hand)." in text
    labels = _label_above_each_table(text)
    assert len(labels) == 2 and all(line.startswith(f"**{LABEL}**") for line in labels)


def test_only_q_raw_passing_at_p_recommends_p_with_k_one_everywhere(tmp_path):
    out = _out(tmp_path, over={("Q_raw", "P"): PASS_ACCT})
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "P" and summary["recommended_model"] == "Q_raw"
    assert rule["recommendation"] == "P" and rule["model"] == "Q_raw" and rule["model_arms"] == ["Q_raw"]
    assert _pick(rule) == ["Q_raw/P"]
    assert len(rule["rows"]) == 7 and all(r == {"structure": r["structure"], "k": 1.0, "divisor": "divisor / 1.0"} for r in rule["rows"])
    assert "Recommendation: model Q_raw (Q_raw), width P." in text and RULE_SENTENCE in text
    assert "A candidate passes, so a spread050 run is required" in text
    assert all(line.endswith(f"| {QRAW_NOTE} |") for line in text.splitlines() if line.startswith("| Q_raw |"))


def test_only_an_e_candidate_passing_recommends_e_with_no_rows(tmp_path):
    out = _out(tmp_path, over={("M0", "E"): PASS_ACCT})
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "E" and summary["recommended_model"] == "M0"
    assert rule["recommendation"] == "E" and rule["rows"] == [] and rule["model"] == "M0" and rule["rule"] == "pick k maximising exp_pnl_sim per event"
    assert "Recommendation: model M0 (M0), width E." in text and RULE_SENTENCE in text


def test_a_sensitivity_variant_with_a_passer_is_not_deciding_and_says_so(tmp_path):
    out = _out(tmp_path, over={("M0", "A"): PASS_ACCT}, variant="spread050")
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "A" and rule["variant"] == "spread050" and rule["deciding"] is False
    assert rule["bound"]["fill_model"]["variant"] == "spread050"
    assert "Variant spread050 is the sensitivity run: the verdict is read on the primary run; this recommendation is not the verdict." in text
    assert "spread050 run is required" not in text


def test_a_shared_run_takes_its_stages_from_the_run_model_and_writes_no_m3_directory(tmp_path):
    out = _out(tmp_path, over={("M0", "A"): PASS_ACCT}, shared=True)
    assert not (out / "models" / "M3").exists()
    summary, rule, text = _run(out)
    assert summary["recommended_model"] == "M0" and not (out / "models" / "M3").exists()
    rows = {(r["model"], r["width"]): r for r in rule["pass_rows"]}
    assert {k: v for k, v in rows[("M3", "A")].items() if k != "model"} == {k: v for k, v in rows[("M0", "A")].items() if k != "model"}
    assert rule["model_arms"] == ["M0", "M3"] and rule["model_id"] == "id-M0"
    assert "M3" not in rule["bound"]["inner_summaries"] and "Shared model runs: M3 runs as M0 (shared model_id)." in text


# ---- refusals: each names its own reason, and neither output exists afterwards ------------------

def test_another_models_outer_summary_missing_refuses_model_stage_missing_and_names_it(tmp_path):
    out = _out(tmp_path)
    (out / "models" / "N-log" / "receipts" / "outer_summary.json").unlink()
    with pytest.raises(Refusal) as caught:
        report.run(out, prereg=lambda: RECEIPT)
    assert caught.value.details["reason"] == "model_stage_missing" and "N-log/outer" in str(caught.value)
    assert not (out / "REPORT.md").exists() and not (out / "proposed_rule.json").exists() and not list(out.glob("*.tmp"))


@pytest.mark.parametrize("stage, change", [
    ("inner", lambda b: {"inputs_hash": "OTHER"}),
    ("inner", lambda b: {"fill_model": {**FILL_BINDING, "variant": "spread050"}}),
    ("inner", lambda b: {"population_receipt": "OTHER"}),
    ("inner", lambda b: {"model_id": "id-X"}),
    ("inner", lambda b: {"stats": {w: cell for w, cell in b["stats"].items() if w != "B"}}),
    ("outer", lambda b: {"inner_summary": "0" * 64}),
    ("outer", lambda b: {"tunings": {**b["tunings"], "A": "0" * 64}}),
    ("outer", lambda b: {"results": {w: {p: v for p, v in cell.items() if p != "2025"} for w, cell in b["results"].items()}}),
], ids=["inputs_hash", "fill_variant", "population_receipt", "model_id", "width_missing_from_stats", "outer_inner_summary",
        "outer_tunings", "period_missing_from_outer_results"])
def test_a_non_m0_stage_that_does_not_bind_refuses_population_changed(tmp_path, stage, change):
    out = _out(tmp_path)
    path = out / "models" / "BC" / "receipts" / f"{stage}_summary.json"
    _rewrite(path, **change(receipts.load_receipt(path)))
    _refused_as(out, "population_changed")


def test_a_tuning_receipt_remade_self_consistently_refuses_tuning_receipt_changed(tmp_path):
    out = _out(tmp_path)
    path = out / "models" / "M3" / "receipts" / "tuning_B.json"
    header = {k: v for k, v in receipts.load_receipt(path).items() if k not in ("content_hash", "body")}
    path.unlink()
    receipts.write_receipt(path, {**header, "body": {"all": {"k": 2.0, "flags": [], "members": [], "scores": {}}}})
    _refused_as(out, "tuning_receipt_changed")


def test_a_missing_tuning_receipt_keeps_its_own_reason(tmp_path):
    out = _out(tmp_path)
    (out / "models" / "Q_raw" / "receipts" / "tuning_D.json").unlink()
    _refused_as(out, "tuning_receipt_missing")


def test_the_report_succeeds_without_any_scored_directory_but_m0s_inner_files(tmp_path):
    """The report reads no outer scored file: with every model's scored directory gone except M0's inner month files, the rule is still written, with rows."""
    out = _out(tmp_path, over={("M3", "B"): PASS_ACCT}, b_bodies={"M3": _m3_b()})
    for m in ("BC", "M3", "E-log", "N-log", "Q_raw"): shutil.rmtree(out / "models" / m / "scored")
    (out / "models" / "M0" / "scored" / "2025-02.parquet").unlink()
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "B" and summary["recommended_model"] == "M3"
    assert _pick(rule) == ["M3/B"] and rule["rows"][0] == {"structure": NAMES[0], "k": 1.5, "divisor": "divisor / 1.5"}
    assert RULE_SENTENCE in text


def test_a_receipt_with_other_windows_periods_refuses_windows_invalid_before_anything_is_read(tmp_path, monkeypatch):
    block = copy.deepcopy(experiment_windows.REGISTERED.block())
    block["periods"][1]["name"] = "2024x"
    receipt = {**RECEIPT, "periods": ["2023H2", "2024x", "2025"], "windows": block}

    def no_read(*args, **kwargs):
        raise AssertionError("a receipt was read before the windows check")
    monkeypatch.setattr(receipts, "load_receipt", no_read)
    with pytest.raises(OpsError) as caught:
        report.run(tmp_path / "out", prereg=lambda: receipt)  # an out dir with no stage at all: the windows refusal comes first
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC" and caught.value.problem.details["reason"] == "windows_invalid"
    assert not (tmp_path / "out").exists()
