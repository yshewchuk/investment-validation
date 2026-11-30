"""EXP-191 S6a tests (size_mw_verdict through size_mw_report.run): the pass table, the recommendation, the proposed rule and the report's pass section,
on hand-built out-dirs whose every value is written here. Each case runs report.run and reads proposed_rule.json and REPORT.md back. Nothing here
calls the code under test to make an expected value: the rule rows, the candidates, the labels and the structures are written here by hand.

The shared fixture (tests/v2/research/test_size_mw_report.py: _out, _build) writes every model's stages; the refusals rewrite its files."""
import copy
import json
import shutil

import pytest

from engine.v2.ops.errors import OpsError
from experiments import experiment_windows, size_mw_report as report, size_pnl_receipts as receipts
from experiments.size_pnl_shortvol import NAMES, Refusal
from tests.v2.research.test_size_mw_prepare import RECEIPT
from tests.v2.research.test_size_mw_report import DECLINED_M3, FILL_BINDING, PASS_ACCT, _out, _refused_as, _rewrite, full_scores, m3_b

ARMS = ("M0", "BC", "M3", "E-log", "N-log", "Q_raw")
LABEL = "POST-HOC (EXP-191, model A)"
LABEL_2025 = "2025 NOT blind for widths or models"
QRAW_NOTE = "added post-hoc (2026-11-28); median below a mean forecast is likely (not measured): k = 1 widths may be narrower"
SEVEN = ("BFLY-P", "BFLY-P5", "CND-PS", "CTR5", "RAMP7", "TWIN-P", "TWIN-P5")
CANDIDATES = [("M0", "A"), ("M0", "D"), ("M0", "B"), ("M0", "E"),
              ("BC", "P"), ("BC", "A"), ("BC", "D"), ("BC", "B"), ("BC", "E"),
              ("M3", "P"), ("M3", "A"), ("M3", "D"), ("M3", "B"), ("M3", "E"),
              ("E-log", "P"), ("E-log", "A"), ("E-log", "D"), ("E-log", "B"), ("E-log", "E"),
              ("N-log", "P"), ("N-log", "A"), ("N-log", "D"), ("N-log", "B"), ("N-log", "E"),
              ("Q_raw", "P"), ("Q_raw", "A"), ("Q_raw", "D"), ("Q_raw", "B"), ("Q_raw", "E")]
RULE_SENTENCE = "The same rule is in proposed_rule.json."
DEFAULT_FAILS = ["not_beat_2025", "not_beat_2023H2", "not_beat_2024", "guard", "not_positive_2025", "positive_periods"]
REFERENCE_ROW = "| M0 | P | 10.00 | 20.00 | -5.00 | - | - | - | 0.250 | 0.250 | - | - | - | reference |"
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


def _unit(members, k):
    """A tuning unit: ``members`` at ``k``, with every grid score (flat, k = 0.67 not scored)."""
    return {"k": k, "flags": [], "members": list(members), "scores": full_scores()}


def _m3_b():
    """M3's tuned B body (report tests' m3_b): BFLY-P at k 1.5 with flatness 2.0, RAMP7's k 1.0 not scored, the other structures flat at k 1.0."""
    return m3_b()


def _assert_m3_b_rows(rows):
    """The rule rows of M3's B body (_m3_b): the seven structures in SEVEN order; BFLY-P at k 1.5 (flatness 2.0), the other six at k 1.0 (RAMP7's flatness None);
    no declined share, as M3's 2025 file holds no row at these widths."""
    assert [r["structure"] for r in rows] == list(SEVEN)
    assert all(set(r) == {"structure", "k", "divisor", "flatness_se", "declined_share"} for r in rows)
    assert rows[0]["k"] == 1.5 and rows[0]["divisor"] == "divisor / 1.5" and rows[0]["flatness_se"] == pytest.approx(2.0)  # k 1.5 is non-default
    assert [r["k"] for r in rows[1:]] == [1.0] * 6 and [r["divisor"] for r in rows[1:]] == ["divisor / 1.0"] * 6
    assert [r["flatness_se"] for r in rows[1:]] == [0.0, 0.0, 0.0, None, 0.0, 0.0]
    assert all(r["declined_share"] is None for r in rows)


# ---- the default world: nothing passes -------------------------------------------------------

def test_the_default_world_passes_nothing_and_writes_the_literal_rule_summary_and_report(tmp_path):
    out = _out(tmp_path)
    summary, rule, text = _run(out)
    assert summary == {"stage": "report", "model": "M0", "months": 5, "periods": ["2023H2", "2024"], "recommendation": "no_change", "recommended_model": None}
    assert {k: rule[k] for k in ("experiment", "label", "label_2025", "variant", "deciding", "model", "model_id", "model_arms", "recommendation", "rows")} == {
        "experiment": "EXP-191", "label": "POST-HOC (EXP-191, model A)", "label_2025": "2025 NOT blind for widths or models", "variant": "primary", "deciding": True,
        "model": None, "model_id": None, "model_arms": [], "recommendation": "no_change", "rows": []}
    assert [(r["model"], r["width"]) for r in rule["pass_rows"]] == CANDIDATES and len(rule["pass_rows"]) == 29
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
    assert len(labels) == 28 and all(line.startswith(f"**{LABEL}**") for line in labels)  # M0 table, 26 per-model tables, the pass table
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
    _assert_m3_b_rows(rule["rows"])
    assert "Recommendation: model M3 (M3), width B." in text
    assert RULE_SENTENCE in text
    assert "A candidate passes, so a spread050 run is required; any pass/fail or recommendation difference is reported as sensitive to wide-leg cost (compared by hand)." in text
    labels = _label_above_each_table(text)
    assert len(labels) == 29 and all(line.startswith(f"**{LABEL}**") for line in labels)  # as above, and the proposed rule's table


def test_a_planted_k_change_in_the_m3_b_rule_is_caught_by_the_row_check(tmp_path):
    out = _out(tmp_path, over={("M3", "B"): PASS_ACCT}, b_bodies={"M3": _m3_b()})
    _, rule, _ = _run(out)
    _assert_m3_b_rows(rule["rows"])  # the passing case: the rule as written
    rows = copy.deepcopy(rule["rows"])
    assert rows[0]["k"] == 1.5
    rows[0]["k"] = 1.0  # planted defect: BFLY-P's k changed from 1.5 to 1.0
    with pytest.raises(AssertionError):
        _assert_m3_b_rows(rows)


def test_only_q_raw_passing_at_p_recommends_p_with_k_one_everywhere(tmp_path):
    out = _out(tmp_path, over={("Q_raw", "P"): PASS_ACCT})
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "P" and summary["recommended_model"] == "Q_raw"
    assert rule["recommendation"] == "P" and rule["model"] == "Q_raw" and rule["model_arms"] == ["Q_raw"]
    assert _pick(rule) == ["Q_raw/P"]
    assert [r["structure"] for r in rule["rows"]] == list(SEVEN)
    # Q_raw's default 2025 file holds one taken BFLY-P row at width 1.0: its declined share is 0 of 1; the other structures have no row
    assert len(rule["rows"]) == 7 and rule["rows"][0] == {"structure": "BFLY-P", "k": 1.0, "divisor": "divisor / 1.0", "flatness_se": 0.0, "declined_share": 0.0}
    assert all(r == {"structure": s, "k": 1.0, "divisor": "divisor / 1.0", "flatness_se": 0.0, "declined_share": None} for r, s in zip(rule["rows"][1:], SEVEN[1:]))
    assert "Recommendation: model Q_raw (Q_raw), width P." in text and RULE_SENTENCE in text
    assert "A candidate passes, so a spread050 run is required" in text
    assert all(line.endswith(f"| {QRAW_NOTE} |") for line in text.splitlines() if line.startswith("| Q_raw |"))


def test_only_an_e_candidate_passing_recommends_e_with_no_rows(tmp_path):
    out = _out(tmp_path, over={("M0", "E"): PASS_ACCT})
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "E" and summary["recommended_model"] == "M0"
    assert rule["recommendation"] == "E" and rule["rows"] == [] and rule["model"] == "M0" and rule["rule"] == "pick k maximising exp_pnl_sim per event"
    assert "Recommendation: model M0 (M0), width E." in text and RULE_SENTENCE in text


def test_a_b_body_with_a_distinct_k_per_structure_gives_seven_distinct_rows(tmp_path):
    ks = (0.5, 0.67, 0.75, 1.0, 1.25, 1.5, 1.75)  # the grid, one value for each structure
    body = {n: _unit([n], k) for n, k in zip(SEVEN, ks)}
    out = _out(tmp_path, over={("M3", "B"): PASS_ACCT}, b_bodies={"M3": body})
    summary, rule, text = _run(out)
    assert summary == {"stage": "report", "model": "M0", "months": 5, "periods": ["2023H2", "2024"], "recommendation": "B", "recommended_model": "M3"}
    flat = {"flatness_se": 0.0, "declined_share": None}  # every unit's B curve is flat at k 1.0; M3's 2025 file has no row at these widths
    assert rule["rows"] == [
        {"structure": "BFLY-P", "k": 0.5, "divisor": "divisor / 0.5", **flat},
        {"structure": "BFLY-P5", "k": 0.67, "divisor": "divisor / 0.67", **flat},
        {"structure": "CND-PS", "k": 0.75, "divisor": "divisor / 0.75", **flat},
        {"structure": "CTR5", "k": 1.0, "divisor": "divisor / 1.0", **flat},
        {"structure": "RAMP7", "k": 1.25, "divisor": "divisor / 1.25", **flat},
        {"structure": "TWIN-P", "k": 1.5, "divisor": "divisor / 1.5", **flat},
        {"structure": "TWIN-P5", "k": 1.75, "divisor": "divisor / 1.75", **flat}]
    assert "Recommendation: model M3 (M3), width B." in text


def test_a_d_body_with_two_units_gives_each_unit_its_k_and_the_literal_rule(tmp_path):
    d = {"T": _unit(["TWIN-P", "TWIN-P5"], 1.5), "C": _unit(["BFLY-P", "BFLY-P5", "CND-PS", "CTR5", "RAMP7"], 0.75)}
    out = _out(tmp_path, over={("M3", "D"): PASS_ACCT}, d_bodies={"M3": d})
    summary, rule, text = _run(out)
    assert summary == {"stage": "report", "model": "M0", "months": 5, "periods": ["2023H2", "2024"], "recommendation": "D", "recommended_model": "M3"}
    assert rule["model"] == "M3" and rule["recommendation"] == "D" and _pick(rule) == ["M3/D"]
    flat = {"flatness_se": 0.0, "declined_share": None}  # the default B curves are flat; M3's 2025 file has no row at these widths
    assert rule["rows"] == [
        {"structure": "BFLY-P", "k": 0.75, "divisor": "divisor / 0.75", **flat},
        {"structure": "BFLY-P5", "k": 0.75, "divisor": "divisor / 0.75", **flat},
        {"structure": "CND-PS", "k": 0.75, "divisor": "divisor / 0.75", **flat},
        {"structure": "CTR5", "k": 0.75, "divisor": "divisor / 0.75", **flat},
        {"structure": "RAMP7", "k": 0.75, "divisor": "divisor / 0.75", **flat},
        {"structure": "TWIN-P", "k": 1.5, "divisor": "divisor / 1.5", **flat},
        {"structure": "TWIN-P5", "k": 1.5, "divisor": "divisor / 1.5", **flat}]
    assert "Recommendation: model M3 (M3), width D." in text


def test_the_pass_rows_and_the_table_read_each_breakeven_from_its_own_2025_stat(tmp_path):
    xs = {("M0", "P"): 0.30, ("M0", "A"): 0.33, ("BC", "A"): 0.40, ("M3", "B"): 0.20}  # the 2025 breakeven x of each, others 0.25
    out = _out(tmp_path, xs=xs)
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "no_change"
    rows = {(r["model"], r["width"]): r for r in rule["pass_rows"]}
    # the production breakeven is M0 at P's 2025 x (0.30); the margin is 0.05 over it
    assert rows[("M0", "A")]["breakeven"] == {"x": 0.33, "production": 0.30, "margin_ok": True}
    assert rows[("BC", "A")]["breakeven"] == {"x": 0.40, "production": 0.30, "margin_ok": False}
    assert rows[("M3", "B")]["breakeven"] == {"x": 0.20, "production": 0.30, "margin_ok": True}
    # the table's two breakeven columns: the row's own 2025 x, then the production x
    assert "| M0 | A | -100.00 | -100.00 | -100.00 | False | False | False | 0.330 | 0.300 | 7 | False | not_beat_2025;not_beat_2023H2;not_beat_2024;guard;not_positive_2025;positive_periods | - |" in text
    # the reference line: both breakeven columns are (M0, P)'s 2025 x, so they are equal here
    assert "| M0 | P | 10.00 | 20.00 | -5.00 | - | - | - | 0.300 | 0.300 | - | - | - | reference |" in text


def test_a_shared_run_takes_its_stages_from_the_run_model_and_writes_no_m3_directory(tmp_path):
    out = _out(tmp_path, over={("M0", "A"): PASS_ACCT}, shared=True)
    assert not (out / "models" / "M3").exists()
    summary, rule, text = _run(out)
    assert summary["recommended_model"] == "M0" and not (out / "models" / "M3").exists()
    rows = {(r["model"], r["width"]): r for r in rule["pass_rows"]}
    assert {k: v for k, v in rows[("M3", "A")].items() if k != "model"} == {k: v for k, v in rows[("M0", "A")].items() if k != "model"}
    assert rule["model_arms"] == ["M0", "M3"] and rule["model_id"] == "id-M0"
    assert "M3" not in rule["bound"]["inner_summaries"] and "Shared model runs: M3 runs as M0 (shared model_id)." in text


def test_a_sensitivity_variant_with_a_passer_is_not_deciding_and_says_so(tmp_path):
    out = _out(tmp_path, over={("M0", "A"): PASS_ACCT}, variant="spread050")
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "A" and rule["variant"] == "spread050" and rule["deciding"] is False
    assert rule["bound"]["fill_model"]["variant"] == "spread050"
    assert "Variant spread050 is the sensitivity run: the verdict is read on the primary run; this recommendation is not the verdict." in text
    assert "spread050 run is required" not in text


# ---- refusals: each names its own reason, and neither output exists afterwards ------------------

def test_another_models_outer_summary_missing_refuses_model_stage_missing_and_names_it(tmp_path):
    out = _out(tmp_path)
    (out / "models" / "N-log" / "receipts" / "outer_summary.json").unlink()
    with pytest.raises(Refusal) as caught:
        report.run(out, prereg=lambda: RECEIPT)
    assert caught.value.code == "EXPERIMENT_IDENTITY_CONFLICT" and caught.value.details["reason"] == "model_stage_missing" and "N-log/outer" in str(caught.value)
    assert not (out / "REPORT.md").exists() and not (out / "proposed_rule.json").exists() and not list(out.glob("*.tmp"))


@pytest.mark.parametrize("stage, change, check", [
    ("inner", lambda b: {"stage": "outer"}, "stage"),
    ("inner", lambda b: {"model": "M1"}, "model"),
    ("inner", lambda b: {"population_receipt": "OTHER"}, "population_receipt"),
    ("inner", lambda b: {"population_sha256": "0" * 64}, "population_sha256"),
    ("inner", lambda b: {"fill_model": {**FILL_BINDING, "variant": "spread050"}}, "fill_model"),
    ("inner", lambda b: {"inputs_hash": "OTHER"}, "inputs_hash"),
    ("inner", lambda b: {"model_id": "id-X"}, "model_id"),
    ("inner", lambda b: {"results": {w: cell for w, cell in b["results"].items() if w != "B"}}, "results labels"),
    ("inner", lambda b: {"results": {w: {p: v for p, v in cell.items() if p != "2024"} for w, cell in b["results"].items()}}, "results periods"),
    ("inner", lambda b: {"stats": {w: cell for w, cell in b["stats"].items() if w != "B"}}, "stats labels"),
    ("inner", lambda b: {"stats": {w: {p: v for p, v in cell.items() if p != "2024"} for w, cell in b["stats"].items()}}, "stats periods"),
    ("outer", lambda b: {"stage": "inner"}, "stage"),
    ("outer", lambda b: {"model": "M1"}, "model"),
    ("outer", lambda b: {"population_receipt": "OTHER"}, "population_receipt"),
    ("outer", lambda b: {"population_sha256": "0" * 64}, "population_sha256"),
    ("outer", lambda b: {"fill_model": {**FILL_BINDING, "variant": "spread050"}}, "fill_model"),
    ("outer", lambda b: {"inputs_hash": "OTHER"}, "inputs_hash"),
    ("outer", lambda b: {"model_id": "id-X"}, "model_id"),
    ("outer", lambda b: {"inner_summary": "0" * 64}, "inner_summary"),
    ("outer", lambda b: {"tunings": {**b["tunings"], "A": "0" * 64}}, "tunings"),
    ("outer", lambda b: {"results": {w: cell for w, cell in b["results"].items() if w != "B"}}, "results labels"),
    ("outer", lambda b: {"results": {w: {p: v for p, v in cell.items() if p != "2025"} for w, cell in b["results"].items()}}, "results periods"),
    ("outer", lambda b: {"stats": {w: cell for w, cell in b["stats"].items() if w != "B"}}, "stats labels"),
    ("outer", lambda b: {"stats": {w: {p: v for p, v in cell.items() if p != "2025"} for w, cell in b["stats"].items()}}, "stats periods"),
], ids=["inner-stage", "inner-model", "inner-population_receipt", "inner-population_sha256", "inner-fill_model", "inner-inputs_hash", "inner-model_id",
        "inner-results-labels", "inner-results-periods", "inner-stats-labels", "inner-stats-periods",
        "outer-stage", "outer-model", "outer-population_receipt", "outer-population_sha256", "outer-fill_model", "outer-inputs_hash", "outer-model_id",
        "outer-inner_summary", "outer-tunings", "outer-results-labels", "outer-results-periods", "outer-stats-labels", "outer-stats-periods"])
def test_a_non_m0_stage_that_does_not_bind_refuses_population_changed(tmp_path, stage, change, check):
    out = _out(tmp_path)
    path = out / "models" / "BC" / "receipts" / f"{stage}_summary.json"
    _rewrite(path, **change(receipts.load_receipt(path)))
    _refused_as(out, "population_changed", text=f"the {stage} summary of BC does not bind this population (check {check})")


def test_a_tuning_receipt_remade_self_consistently_refuses_tuning_receipt_changed(tmp_path):
    out = _out(tmp_path)
    path = out / "models" / "M3" / "receipts" / "tuning_B.json"
    header = {k: v for k, v in receipts.load_receipt(path).items() if k not in ("content_hash", "body")}
    path.unlink()
    receipts.write_receipt(path, {**header, "body": {"all": {"k": 2.0, "flags": [], "members": [], "scores": {}}}})
    _refused_as(out, "tuning_receipt_changed", text="tuning receipt B of M3 is not the one its inner summary binds")


def test_a_missing_tuning_receipt_keeps_its_own_reason(tmp_path):
    out = _out(tmp_path)
    (out / "models" / "Q_raw" / "receipts" / "tuning_D.json").unlink()
    _refused_as(out, "tuning_receipt_missing", text="tuning_D.json is missing")


def test_the_rule_reads_only_the_recommended_models_outer_files(tmp_path):
    """Only the recommended run model's 2025 files are read: with every other model's 2025 files gone and M0's 2025-02 file gone (its inner month files
    kept), the rule is still written, with M3's declined shares (BFLY-P 1 of 4; BFLY-P5 4 of 6)."""
    out = _out(tmp_path, over={("M3", "B"): PASS_ACCT}, b_bodies={"M3": _m3_b()}, outer={"M3": DECLINED_M3})
    for m in ("BC", "E-log", "N-log", "Q_raw"): shutil.rmtree(out / "models" / m / "scored")
    (out / "models" / "M0" / "scored" / "2025-02.parquet").unlink()
    summary, rule, text = _run(out)
    assert summary["recommendation"] == "B" and summary["recommended_model"] == "M3"
    assert _pick(rule) == ["M3/B"] and rule["rows"][0]["declined_share"] == 0.25
    assert rule["rows"][1]["declined_share"] == pytest.approx(0.6667, abs=1e-4)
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
    assert "the pass bar covers only the registered periods and their date boundaries (#3326)" in str(caught.value)
    assert not (tmp_path / "out").exists()
