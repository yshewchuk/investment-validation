"""EXP-190 Stage B slice K5 (experiments.size_quantile_stage_b_report): the outcomes and the report through the real
driver, the real decide_twin_p and the real exit, on the decide fixtures with the February AAA exit chain replaced;
then the exit reader, the causality limit, and the means and unvalued counts on hand-built scopes. Expected values are
literals or hand arithmetic written in this file, never computed by the code under test."""
import json

import pandas as pd
import pytest

from engine.v2.ops.errors import fail
from experiments import size_quantile_stage_b_exit as stage_b_exit
from experiments import size_quantile_stage_b_report as report
from experiments import size_quantile_stage_b_run as run_module
from tests.v2.research import test_size_quantile_stage_b_decide as sbd
from tests.v2.research import test_size_quantile_stage_b_exit as sbx
from tests.v2.research import test_size_quantile_stage_b_fills as sbf
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research.test_size_quantile_stage_b_run import _reason, _refusal, _snapshot

EXIT_DAY = "2024-02-08"
# Hand arithmetic: model A 6.0916 / 3.5284, mid 6.10 / 3.52, harsh 6.06 / 3.56.
RET_A = 6.0916 / 3.5284 - 1
RET_MID = 6.10 / 3.52 - 1
RET_HARSH = 6.06 / 3.56 - 1
VIEWS = {"A": (3.5284, 6.0916, RET_A), "mid": (3.52, 6.10, RET_MID), "harsh": (3.56, 6.06, RET_HARSH)}
EVENTS = sbd._history() + sbd.TARGETS
AAA_EVENTS = sum(1 for e in EVENTS if e[1] == "AAA")


def _world(tmp_path, monkeypatch, events=EVENTS):
    """The decide fixtures with the real exit, exit_scope and report put back. The February AAA exit chain is
    replaced so the exit prices differ from the entry prices."""
    frames = sbd._frames(events)
    frames[("AAA", pd.Timestamp(EXIT_DAY))] = sbx._exit_chain()[("AAA", pd.Timestamp(EXIT_DAY))].assign(dte=0)
    w = sbd._world(tmp_path, monkeypatch, events, frames=frames)
    monkeypatch.setattr(run_module, "exit_scope", report.exit_scope)
    monkeypatch.setattr(run_module, "exit_twin_p", stage_b_exit.exit_twin_p)
    monkeypatch.setattr(run_module, "score_and_report", report.score_and_report)
    return w


def _doc(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))


def _row_without(row, *keys):
    return {k: v for k, v in row.items() if k not in keys}


# ---------------------------------------------------------------------------
# a. walking skeleton: the files, the outcomes, the report and the returned dict
# ---------------------------------------------------------------------------


def test_the_walking_skeleton_publishes_the_outcomes_then_the_report(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    result = sbf._drive(w, out, w.f_pins)
    assert sorted(p.name for p in out.iterdir()) == sorted([
        "stage_b_run_inputs.json", sbf.NAME, "stage_b_tf_ratio.json", "stage_b_decisions.json",
        "stage_b_outcomes.json", "stage_b_report.json"])
    run_doc, fill_doc = _doc(out, "stage_b_run_inputs.json"), _doc(out, sbf.NAME)
    dec, outcomes = _doc(out, "stage_b_decisions.json"), _doc(out, "stage_b_outcomes.json")
    rep = _doc(out, "stage_b_report.json")
    assert result == {"report": str(out / "stage_b_report.json"), "content_hash": rep["content_hash"]}

    arm_of = {(d["arm"], d["source"]): a for a, d in dec["arms"].items()}
    p0, tf_q, tf_raw = arm_of[("P0", None)], arm_of[("TF", "Q")], arm_of[("TF", "Q_raw")]
    assert outcomes["schema_version"] == "stage_b_outcomes.v1"
    assert outcomes["smoke_tickers"] == ["AAA", "BBB", "CCC"]
    assert outcomes["inputs"]["decisions_hash"] == dec["content_hash"]
    assert outcomes["inputs"]["fill_inputs_hash"] == fill_doc["content_hash"]
    assert outcomes["inputs"]["run_inputs_hash"] == run_doc["content_hash"]
    assert len(outcomes["rows"]) == 2
    assert sorted(r["arm_id"] for r in outcomes["rows"]) == sorted([p0, tf_q])
    for row in outcomes["rows"]:
        assert row["event_id"] == "T_AAA"
        assert (row["exit_status"], row["exit_status_ladder"]) == ("rung1", "rung1")
        assert (row["exit_date"], row["exit_fair_mid"], row["exit_negative"]) == (EXIT_DAY, False, False)
        assert set(row["views"]) == {"A", "mid", "harsh", "unknown0", "unknown1", "midfloor"}
        for name, (debit, proceeds, ret) in VIEWS.items():
            view = row["views"][name]
            assert view["debit"] == pytest.approx(debit, abs=1e-9)
            assert view["proceeds"] == pytest.approx(proceeds, abs=1e-9)
            assert view["return"] == pytest.approx(ret, abs=1e-9)

    assert rep["schema_version"] == "stage_b_report.v1"
    assert rep["inputs"] == outcomes["inputs"]
    assert rep["outcomes_hash"] == outcomes["content_hash"]
    assert isinstance(rep["label"], str) and rep["label"] == run_doc["label"] != ""
    marked = [s for s, v in run_doc["sources"].items() if v["deciding"]]
    assert marked == ["Q", "Q_raw"]
    assert {s: rep["sources"][s]["role"] for s in marked} == {"Q": "deciding", "Q_raw": "deciding"}
    assert rep["causality_limit"] == "limit (test)"
    assert rep["verdict"].startswith("none:")
    assert rep["tickers"] == 50 and rep["exits_before"] == "2024-02-09"

    assert len(rep["rows"]) == 3
    by_key = {(r["arm"], r["source"]): r for r in rep["rows"]}
    p0_expected = {
        "arm_id": p0, "arm": "P0", "source": None, "role": "control", "year": "2024", "candidates": 135, "trades": 1,
        "declines": 33, "declines_by_reason": {"below_cutoff": 1, "universe_filter": 31, "width_declined": 1},
        "undetermined": 101, "undetermined_by_reason": {"forecast_missing": 1, "thin_history": 100},
        "unvalued": {"A": 0, "mid": 0, "harsh": 0}}
    assert _row_without(by_key[("P0", None)], "mean_return") == p0_expected
    assert by_key[("P0", None)]["mean_return"] == pytest.approx({"A": RET_A, "mid": RET_MID, "harsh": RET_HARSH},
                                                                abs=1e-9)
    tf_q_expected = {**p0_expected, "arm_id": tf_q, "arm": "TF", "source": "Q", "role": "deciding"}
    assert _row_without(by_key[("TF", "Q")], "mean_return") == tf_q_expected
    assert by_key[("TF", "Q")]["mean_return"] == pytest.approx({"A": RET_A, "mid": RET_MID, "harsh": RET_HARSH},
                                                               abs=1e-9)
    tf_raw_expected = {
        **p0_expected, "arm_id": tf_raw, "arm": "TF", "source": "Q_raw", "role": "deciding", "trades": 0,
        "declines": 34, "declines_by_reason": {"below_cutoff": 1, "r_above_median": 1, "universe_filter": 31,
                                               "width_declined": 1}}
    assert _row_without(by_key[("TF", "Q_raw")], "mean_return") == tf_raw_expected
    assert by_key[("TF", "Q_raw")]["mean_return"] == {"A": None, "mid": None, "harsh": None}


# ---------------------------------------------------------------------------
# b. replay; c. and d. a changed outcomes file or a changed report refuses by reason
# ---------------------------------------------------------------------------


def test_a_pre_window_plan_event_reaches_no_decision_outcome_chain_or_quote(tmp_path, monkeypatch, capsys):
    pre = ("P19", "CCC", "2019-01-08", "2019-01-11")  # dated 2019-01-09, before the walk-forward years 2023 to 2025
    w = _world(tmp_path, monkeypatch, EVENTS + [pre])
    out = tmp_path / "out"
    sbf._drive(w, out, w.f_pins)
    dec, outcomes = _doc(out, "stage_b_decisions.json"), _doc(out, "stage_b_outcomes.json")
    assert len(dec["rows"]) == 405  # three arms, each deciding the 135 in-window events
    assert sorted({r["event_id"] for r in dec["rows"]}) == sorted(e for e, *_ in EVENTS)
    assert sorted(r["event_id"] for r in outcomes["rows"]) == ["T_AAA", "T_AAA"]
    chain_keys = [key for keys in w.index_calls for key in keys]
    assert ("CCC", pd.Timestamp("2019-01-08")) not in chain_keys
    asked = [(c["ticker"], pd.Timestamp(c["obs_date"])) for batch in w.calls for _, c in batch.iterrows()]
    assert ("CCC", pd.Timestamp("2019-01-08")) not in asked
    # A literal in-window key from EVENTS (T_AAA's entry) is read, so the two "not requested" checks above are not vacuous.
    assert ("AAA", pd.Timestamp("2024-02-05")) in chain_keys
    assert ("AAA", pd.Timestamp("2024-02-05")) in asked
    # Label reads are not asserted: they are the full admitted history (the residual-pool donors), deliberately not narrowed.
    lines = [line for line in capsys.readouterr().err.splitlines() if "stage B window" in line]
    assert lines == ["  [stage B window] years=2023..2025 kept=135 excluded=1 reason=outside_walk_forward_years "
                     "by_year={'2019': 1}"]


def test_a_replay_into_the_same_out_dir_keeps_every_file_byte_for_byte(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    sbf._drive(w, out, w.f_pins)
    first = _snapshot(out)
    sbf._drive(w, out, w.f_pins)
    assert _snapshot(out) == first


def test_a_changed_outcomes_file_refuses_outcomes_changed_and_publishes_no_report(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    sbf._drive(w, out, w.f_pins)
    (out / "stage_b_report.json").unlink()
    (out / "stage_b_outcomes.json").write_text("{}", encoding="utf-8")
    err = _refusal(lambda: sbf._drive(w, out, w.f_pins))
    assert _reason(err) == "outcomes_changed"
    assert "stage_b_outcomes.json exists and does not match this run" in str(err)
    assert not (out / "stage_b_report.json").exists()
    assert (out / "stage_b_outcomes.json").read_text(encoding="utf-8") == "{}"


def test_a_changed_report_refuses_report_changed_and_keeps_the_outcomes_bytes(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    sbf._drive(w, out, w.f_pins)
    outcomes_before = (out / "stage_b_outcomes.json").read_bytes()
    (out / "stage_b_report.json").write_text("{}", encoding="utf-8")
    err = _refusal(lambda: sbf._drive(w, out, w.f_pins))
    assert _reason(err) == "report_changed"
    assert "stage_b_report.json exists and does not match this run" in str(err)
    assert (out / "stage_b_outcomes.json").read_bytes() == outcomes_before
    assert (out / "stage_b_report.json").read_text(encoding="utf-8") == "{}"


# ---------------------------------------------------------------------------
# e. a late exit failure; f. the exit runs after the decisions are stored and before any outcome
# ---------------------------------------------------------------------------


def test_a_late_exit_failure_keeps_the_decisions_and_publishes_no_outcome_or_report(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)

    def boom(fill, ids):
        raise fail("EXPERIMENT_IDENTITY_CONFLICT", "boom", details={"reason": "chain_unreadable"})

    monkeypatch.setattr(run_module, "exit_twin_p", boom)
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "chain_unreadable"
    assert (out / "stage_b_decisions.json").is_file()
    assert not (out / "stage_b_outcomes.json").exists() and not (out / "stage_b_report.json").exists()
    assert list(out.glob("*.tmp")) == []


def test_the_exit_runs_after_the_decisions_are_stored_and_before_any_outcome(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    real_exit = stage_b_exit.exit_twin_p
    seen = []

    def recording_exit(fill, ids):
        assert (out / "stage_b_decisions.json").is_file()
        assert not (out / "stage_b_outcomes.json").exists() and not (out / "stage_b_report.json").exists()
        seen.append(list(ids))
        return real_exit(fill, ids)

    monkeypatch.setattr(run_module, "exit_twin_p", recording_exit)
    sbf._drive(w, out, w.f_pins)
    assert seen == [["T_AAA"]]


# ---------------------------------------------------------------------------
# g. the smoke narrows the exits and the report, never the decisions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tickers, smoke, candidates", [
    pytest.param(1, ["AAA"], AAA_EVENTS, id="smoke_one_ticker"),
    pytest.param(None, None, 135, id="no_smoke"),
])
def test_the_smoke_narrows_the_exits_and_the_report_but_not_the_decisions(tmp_path, monkeypatch, tickers, smoke,
                                                                         candidates):
    assert AAA_EVENTS == 24 and len(EVENTS) == 135
    w = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    run_module.run(sbf.CFG, w.fx["stage"], out, tickers, f_pins=w.f_pins, **w.fx["paths"])
    dec, outcomes = _doc(out, "stage_b_decisions.json"), _doc(out, "stage_b_outcomes.json")
    rep = _doc(out, "stage_b_report.json")
    assert outcomes["smoke_tickers"] == smoke and rep["smoke_tickers"] == smoke and rep["tickers"] == tickers
    for arm_id in dec["arms"]:
        assert sum(1 for r in dec["rows"] if r["arm_id"] == arm_id) == 135
    assert all(row["candidates"] == candidates for row in rep["rows"])
    p0 = next(row for row in rep["rows"] if row["arm"] == "P0")
    assert p0["trades"] == 1


# ---------------------------------------------------------------------------
# h. the causality limit is read before any exit quote
# ---------------------------------------------------------------------------


def test_the_exit_scope_refuses_a_spec_without_model_a_causality_limit():
    plan = qt._plan(("E1", "AAA", "2024-02-05", EXIT_DAY))
    err = _refusal(lambda: report.exit_scope(plan, {"rows": []}, {"amendments": [{"id": "A1b"}]}, None))
    assert _reason(err) == "causality_limit_missing"
    assert "the spec lacks model A's causality limit in its A1b entry" in str(err)


# ---------------------------------------------------------------------------
# h2. the smoke rank rule: the smallest sha256 ranks of "<ticker>|exp190-smoke", not alphabetical
# ---------------------------------------------------------------------------


def test_the_smoke_keeps_the_three_smallest_sha256_ranks_in_rank_order():
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE")
    plan = qt._plan(*[(f"E{i + 1}", t, "2024-02-05", EXIT_DAY) for i, t in enumerate(tickers)])
    rows = [{"event_id": f"E{i + 1}", "status": "taken"} for i in range(5)]
    spec = {"amendments": [{"id": "A1b", "f6_fill": {"fit_disclosure": {"causality_limit": "limit (test)"}}}]}
    scope = report.exit_scope(plan, {"rows": rows}, spec, 3)
    assert scope["smoke_tickers"] == ["AAA", "BBB", "EEE"]
    assert scope["taken"] == ["E1", "E2", "E5"]
    assert [r["event_id"] for r in scope["rows"]] == ["E1", "E2", "E5"]


# ---------------------------------------------------------------------------
# i. the exit reader: strictly before the cutoff, and every date checked
# ---------------------------------------------------------------------------
ROWS_I = [{"exit_date": d} for d in ("2024-02-07", "2024-02-08", "2024-02-09")]


def test_the_exit_reader_releases_only_the_rows_strictly_before_the_cutoff():
    assert report.read_exits({"rows": ROWS_I}, "2024-02-08") == [ROWS_I[0]]


@pytest.mark.parametrize("cutoff", [None, "2024-2-8", "2024-02-30", "20240208"])
def test_a_malformed_cutoff_is_refused(cutoff):
    err = _refusal(lambda: report.read_exits({"rows": ROWS_I}, cutoff))
    assert _reason(err) == "outcomes_cutoff_invalid"
    assert "not a YYYY-MM-DD date" in str(err)


@pytest.mark.parametrize("bad", [None, "2024-13-01"])
def test_an_invalid_exit_date_is_refused_even_after_the_cutoff(bad):
    rows = [{"exit_date": "2024-02-07"}, {"exit_date": "2024-02-09"}, {"exit_date": bad}]
    err = _refusal(lambda: report.read_exits({"rows": rows}, "2024-02-08"))
    assert _reason(err) == "outcomes_exit_date_invalid"
    assert "not a YYYY-MM-DD date" in str(err)


# ---------------------------------------------------------------------------
# j. means and unvalued counts, on a hand-built scope of one arm (informational source)
# ---------------------------------------------------------------------------
ARMS = {"a1": {"arm": "TF", "source": "Q_raw"}}


def _decision_row(eid, status, month, reason=None):
    return {"arm_id": "a1", "event_id": eid, "structure": "TWIN-P", "month": month, "status": status, "reason": reason}


def _exit_row(eid, exit_date, views):
    """One exit row: ``views`` maps A, mid and harsh to (debit, proceeds); the unknown views copy A."""
    cols = {"A": ("entry_cost", "exit_value"), "mid": ("entry_cost_mid", "exit_value_mid"),
            "harsh": ("entry_cost_harsh", "exit_value_harsh"),
            **{v: (f"entry_cost_{v}", f"exit_value_{v}") for v in ("unknown0", "unknown1", "midfloor")}}
    row = {"event_id": eid, "rung": "rung1", "rung_ladder": "rung1", "exit_date": exit_date,
           "exit_fair_mid": False, "exit_negative": False}
    for name, (debit_col, proceeds_col) in cols.items():
        row[debit_col], row[proceeds_col] = views.get(name, views["A"])
    return row


EXITS_J = pd.DataFrame([
    _exit_row("E1", "2024-02-08", {"A": (2.0, 3.0), "mid": (2.0, 2.5), "harsh": (2.0, 2.2),
                                   "unknown0": (1.6, 2.4), "unknown1": (2.5, 2.0), "midfloor": (4.0, 5.0)}),
    _exit_row("E2", "2024-03-08", {"A": (4.0, 3.0), "mid": (4.0, 5.0), "harsh": (0.0, 3.0)}),
    _exit_row("E3", "2025-02-08", {"A": (2.0, -1.0), "mid": (1.0, 1.5), "harsh": (1.0, 0.5)}),
])


def test_the_means_and_the_unvalued_counts_use_only_the_defined_returns(tmp_path):
    rows = [_decision_row("E1", "taken", "2024-02"), _decision_row("E2", "taken", "2024-03"),
            _decision_row("E3", "taken", "2025-02"), _decision_row("E4", "non_trade", "2024-04", "below_cutoff"),
            _decision_row("E5", "undetermined", "2024-05", "thin_history")]
    decisions = {"inputs": {"spec_hash": "s", "run_inputs_hash": "r", "fill_inputs_hash": "f"}, "content_hash": "d",
                 "arms": ARMS}
    scope = {"rows": rows, "smoke_tickers": None, "causality_limit": "c", "exits_before": "2026-01-01"}
    receipt = {"label": "L", "sources": {"Q_raw": {"deciding": False}}}
    rep = report.score_and_report(scope, EXITS_J, decisions, receipt, None, tmp_path)
    by_year = {r["year"]: r for r in rep["rows"]}
    assert len(rep["rows"]) == 2 and set(by_year) == {"2024", "2025"}
    r24, r25 = by_year["2024"], by_year["2025"]
    for row in (r24, r25):
        assert (row["arm"], row["source"], row["role"]) == ("TF", "Q_raw", "informational")
    assert (r24["candidates"], r24["trades"], r24["declines"], r24["undetermined"]) == (4, 2, 1, 1)
    assert r24["declines_by_reason"] == {"below_cutoff": 1} and r24["undetermined_by_reason"] == {"thin_history": 1}
    # A: (0.5 + (-0.25)) / 2 = 0.125; mid: (0.25 + 0.25) / 2 = 0.25; harsh: trade 1 alone (trade 2 has a zero debit).
    assert r24["mean_return"] == pytest.approx({"A": 0.125, "mid": 0.25, "harsh": 0.1}, abs=1e-9)
    assert r24["unvalued"] == {"A": 0, "mid": 0, "harsh": 1}
    assert set(r24["mean_return"]) == {"A", "mid", "harsh"} and set(r24["unvalued"]) == {"A", "mid", "harsh"}
    assert (r25["candidates"], r25["trades"], r25["declines"], r25["undetermined"]) == (1, 1, 0, 0)
    # A: (-1.0 - 2.0) / 2.0 = -1.5 with the negative proceeds kept; mid: 0.5; harsh: -0.5.
    assert r25["mean_return"] == pytest.approx({"A": -1.5, "mid": 0.5, "harsh": -0.5}, abs=1e-9)
    assert r25["unvalued"] == {"A": 0, "mid": 0, "harsh": 0}
    assert set(r25["mean_return"]) == {"A", "mid", "harsh"} and set(r25["unvalued"]) == {"A", "mid", "harsh"}
    outcomes = _doc(tmp_path, "stage_b_outcomes.json")
    e1 = next(r for r in outcomes["rows"] if r["event_id"] == "E1")
    # The three sensitivity views carry their own literal debit and proceeds; the returns are hand arithmetic.
    assert e1["views"]["unknown0"] == {"debit": 1.6, "proceeds": 2.4, "return": pytest.approx(0.5, abs=1e-9)}
    assert e1["views"]["unknown1"] == {"debit": 2.5, "proceeds": 2.0, "return": pytest.approx(-0.2, abs=1e-9)}
    assert e1["views"]["midfloor"] == {"debit": 4.0, "proceeds": 5.0, "return": pytest.approx(0.25, abs=1e-9)}
    e2 = next(r for r in outcomes["rows"] if r["event_id"] == "E2")
    assert e2["views"]["harsh"] == {"debit": 0.0, "proceeds": 3.0, "return": None}


# ---------------------------------------------------------------------------
# k. the CLI passes its arguments to run and prints the dict run returns
# ---------------------------------------------------------------------------


def test_the_cli_passes_its_arguments_to_run_and_prints_the_returned_dict(monkeypatch, capsys):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return {"report": "R", "content_hash": "H"}

    monkeypatch.setattr(run_module, "run", fake_run)
    code = run_module.main(["--sources-config", "C", "--stage-a-dir", "S", "--out-dir", "O", "--tickers", "50",
                            "--f-pins", "P", "--no-ledger"])
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"report": "R", "content_hash": "H"}
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ("C", "S", "O", 50) and kwargs == {"f_pins": "P"}
