"""EXP-190 Stage B slice K4 (experiments.size_quantile_stage_b_decide), driven through run_module.run with the REAL
enter_twin_p, exit_twin_p (stubbed by the fills fixtures) and decide_twin_p, on synthetic chains, donors and quantile rows
written here (tmp_path only, never data/). Expected values are literals or the hand oracle below, never computed by the
code under test."""
import json

import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from engine.v2.ops.errors import fail
from experiments import size_pnl_readers as readers
from experiments import size_quantile_stage_b_decide as decide_mod
from experiments import size_quantile_stage_b_fills as fills
from experiments import size_quantile_stage_b_run as run_module
from tests.v2.research import test_size_quantile_stage_b_entry as sbe
from tests.v2.research import test_size_quantile_stage_b_fills as sbf
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research.test_size_quantile_stage_b_run import _reason, _refusal

JAN, FEB = ("2024-01-08", "2024-01-11"), ("2024-02-05", "2024-02-08")
EXIT_DAYS = {JAN[1], FEB[1]}
TWO = ("stage_b_tf_ratio.json", "stage_b_decisions.json")
SEVEN = [84.0, 92.0, 96.0, 100.0, 104.0, 108.0, 116.0]
HALF = {"AAA": 0.005, "BBB": 0.02, "CCC": 0.0005}
# Hand oracle: TWIN-P debit at model A is 3.52 + 0.21 * half * 8; every draw lands at 94 or 106, where the TWIN-P is
# worth 8.0, so the score is 8 / debit - 1.
DEBIT = {"AAA": 3.5284, "BBB": 3.5536, "CCC": 3.52084}
SCORE = {t: 8 / d - 1 for t, d in DEBIT.items()}
DONOR_DAY = "2023-12-15"
DEFAULT_DONORS = [(DONOR_DAY, 6.0)] * 300
TARGET_R = {"TA": (1.0, 0.2), "TH": (1.25, 0.3), "TB": (1.0, 0.2), "TC": (1.0, 0.2)}
TARGETS = [("TA", "AAA", *FEB), ("TH", "AAA", *FEB), ("TB", "BBB", *FEB), ("TC", "CCC", *FEB)]
# The walking skeleton's expected (status, reason, take) for each target, P0 and the TF arms.
P0_WANT = {"TA": ("taken", None, True), "TH": ("taken", None, True), "TB": ("non_trade", "below_cutoff", False),
           "TC": ("non_trade", "universe_filter", False)}
TF_WANT = {**P0_WANT, "TH": ("non_trade", "r_above_median", False)}


def _history(drop=()):
    """January history: 79 BBB and 21 AAA universe events, then 30 CCC events (mcap 1e9, outside the universe)."""
    names = [(f"B{i:02d}", "BBB") for i in range(79)] + [(f"A{i:02d}", "AAA") for i in range(21)]
    names += [(f"C{i:02d}", "CCC") for i in range(30)]
    return [(e, t, *JAN) for e, t in names if e not in drop]


def _frames(events):
    """Listed SEVEN chains of each event's ticker on its entry and exit dates; exit-date chains carry dte 0."""
    frames = {}
    for _, ticker, entry, exit_ in events:
        quotes = {(r, k): (qt._mid(k) - HALF[ticker], qt._mid(k) + HALF[ticker]) for k in SEVEN for r in ("P", "C")}
        for day in (entry, exit_):
            frame = qt._listing(ticker, day, expiry=qt.EXPIRY, strikes=SEVEN, quotes=quotes)
            frames[(ticker, pd.Timestamp(day))] = frame.assign(dte=0) if day in EXIT_DAYS else frame
    return frames


def _levels(r):
    return [0.0, 4.0 - 2 * r, 4.0, 4.0, 4.0, 4.0 + 2 * r, 9.0]


def _r_default(eid, source, rank):
    """Targets from TARGET_R; CCC history 9.0; universe history 0.2 (Q_raw), or 0.5 for the first 50 and 1.5 (Q)."""
    if eid.startswith("T"):
        return TARGET_R[eid][source == "Q_raw"]
    if eid.startswith("C"):
        return 9.0
    if source == "Q_raw":
        return 0.2
    return 0.5 if rank < 50 else 1.5


def _doc(events, over=None, sealed="sealed-1"):
    """The quantile document: one row per event and source; ``over`` maps (event, source) to a replacement row or None."""
    ids = [e for e, *_ in events]
    rank = {e: i for i, e in enumerate(x for x in ids if x[0] in "AB")}
    over, rows = over or {}, []
    for source in ("Q", "Q_raw"):
        for e in sorted(ids):
            if (e, source) in over:
                row = over[(e, source)]
            else:
                row = {"event_id": e, "source": source, "status": "ok", "levels": _levels(_r_default(e, source, rank.get(e)))}
            if row is not None:
                rows.append(row)
    return {"document": {"content_hash": "q" * 64, "inputs": {"sealed_binding": sealed}, "rows": rows}}


def _donor_frames(spec):
    """Donor events outside the plan, as (event frame, label rows) with predictions 6.0 / -12.0; ``spec`` is
    (available, abs_move) per donor."""
    ids = [f"D{i:03d}" for i in range(len(spec))]
    events = pd.DataFrame({"event_id": ids, "event_date": pd.Timestamp("2023-03-01")})
    labels = pd.DataFrame({"event_id": ids, "abs_move": [m for _, m in spec], "crush_pct_iv30": -12.0,
                           readers.AVAILABLE: [d for d, _ in spec]})
    return events, labels


def _world(tmp_path, monkeypatch, events, *, donors=DEFAULT_DONORS, over=None, facts=None, quantiles=None,
           sealed="sealed-1", bad_lead=(), facts_error=None):
    """The real driver over the fills fixtures. Facts: pre_iv30 30.0 and mcap 5e10, CCC and TC mcap 1e9, then ``facts``
    (event -> column overrides). Labels are donor labels only; the M0 fetch covers donors and plan events. ``bad_lead``
    events have a horizon-2 forecast instead of lead 1. The quantile document is ``quantiles`` (overrides for _doc)."""
    ids = [e for e, *_ in events]
    plan = qt._plan(*events)
    w = sbe._world_for(tmp_path, monkeypatch, _frames(events), plan, {e: 6.0 for e in ids})
    monkeypatch.setattr(run_module, "decide_twin_p", decide_mod.decide_twin_p)
    doc = _doc(events, quantiles, sealed)
    monkeypatch.setattr(run_module, "rebuild_quantiles", lambda *a, **k: doc)
    donor_events, w.labels = _donor_frames(donors)
    plan_rows = pd.DataFrame({"event_id": ids, "pred_abs_move": 6.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1})
    donor_rows = pd.DataFrame({"event_id": donor_events["event_id"], "pred_abs_move": 6.0, "pred_iv_crush_30": -12.0,
                               "horizon_sessions": 1})
    w.prod, w.label_reads = pd.concat([donor_rows, plan_rows], ignore_index=True), []
    overrides = {e: {"mcap_usd": 1e9} for e in ids if e.startswith("C") or e == "TC"}
    for e, row in (facts or {}).items():
        overrides.setdefault(e, {}).update(row)

    def fetch(columns, asked):
        if columns == readers.LABEL_FETCH:
            w.label_reads.append(list(asked))
        table = w.labels if columns == readers.LABEL_FETCH else w.prod
        return table[table["event_id"].isin(list(asked))].copy()

    def facts_of(asked):
        if facts_error is not None:
            raise facts_error
        return pd.DataFrame.from_dict({e: {"pre_iv30": 30.0, "mcap_usd": 5e10, **overrides.get(e, {})} for e in asked},
                                      orient="index")

    targets = [{"event_id": e, "event_date": (pd.Timestamp(en) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "forecasts": [{"horizon_sessions": 2 if e in bad_lead else 1, "source_session_ceiling": en}]}
               for e, _, en, _ in events]
    admitted = readers.Admitted({"events": pd.concat([donor_events, plan[["event_id", "event_date"]]], ignore_index=True),
                                 "excluded": {}})
    base = fills.load_sources

    def load_sources(config):
        src = base(config)
        src.admitted, src.fetch, src.facts, src.target_events = admitted, fetch, facts_of, targets
        src.production_hash = src.production_table_hash = "m0-hash"
        src.crush_snapshot_id = "crush-1"
        return src

    monkeypatch.setattr(fills, "load_sources", load_sources)
    return w


def _load(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))


def _cells(dec):
    """{(arm name, event_id): row} of a decisions document, arms named P0, TF_Q and TF_Q_raw."""
    names = {aid: "P0" if d["source"] is None else "TF_" + d["source"] for aid, d in dec["arms"].items()}
    return {(names[r["arm_id"]], r["event_id"]): r for r in dec["rows"]}


def _pick(cells, arm, eid):
    row = cells[(arm, eid)]
    return row["status"], row["reason"], row["take"]


# ---------------------------------------------------------------------------
# a. walking skeleton: the scores, the cutoff, the R median and every target's status in all three arms
# ---------------------------------------------------------------------------


def test_the_walking_skeleton_scores_every_arm_and_publishes_both_files(tmp_path, monkeypatch):
    events = _history() + TARGETS
    w = _world(tmp_path, monkeypatch, events)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert set(TWO) <= {p.name for p in out.iterdir()}
    tf, dec = _load(out, TWO[0]), _load(out, TWO[1])
    assert tf["schema_version"] == "stage_b_tf_ratio.v1" and dec["schema_version"] == "stage_b_decisions.v1"
    for doc in (tf, dec):
        assert doc["content_hash"] == content_hash({k: v for k, v in doc.items() if k != "content_hash"})
    assert dec["tf_ratio_hash"] == tf["content_hash"] and tf["inputs"] == dec["inputs"]
    inputs = dec["inputs"]
    assert inputs["quantiles_hash"] == "q" * 64 and inputs["m0_table_hash"] == "m0-hash"
    assert inputs["crush_snapshot_id"] == "crush-1" and inputs["sealed_binding"] == "sealed-1"
    assert inputs["fill_inputs_hash"] == _load(out, sbf.NAME)["content_hash"]
    assert inputs["run_inputs_hash"] == _load(out, "stage_b_run_inputs.json")["content_hash"]
    assert len(dec["arms"]) == 3 and {r["arm_id"] for r in dec["rows"]} == set(dec["arms"])
    assert len(dec["rows"]) == 3 * len(events)
    cells = _cells(dec)
    for e, ticker, *_ in TARGETS:
        assert _pick(cells, "P0", e) == P0_WANT[e]
        for arm in ("TF_Q", "TF_Q_raw"):
            assert _pick(cells, arm, e) == TF_WANT[e]
        for arm in ("P0", "TF_Q", "TF_Q_raw"):
            row = cells[(arm, e)]
            assert row["score"] == pytest.approx(SCORE[ticker], abs=1e-9)
            assert row["cutoff"] == pytest.approx(SCORE["AAA"], abs=1e-9)
            assert row["debit"] == pytest.approx(DEBIT[ticker], abs=1e-9)
    for e, *_ in _history():
        for arm in ("P0", "TF_Q", "TF_Q_raw"):
            assert _pick(cells, arm, e) == ("undetermined", "thin_history", None)
    rows = {(r["source"], r["event_id"]): r for r in tf["rows"]}
    assert len(tf["rows"]) == 2 * len(events)
    assert rows[("Q", "TA")]["r"] == pytest.approx(1.0) and rows[("Q", "TA")]["median"] == pytest.approx(1.0)
    assert rows[("Q_raw", "TA")]["r"] == pytest.approx(0.2) and rows[("Q_raw", "TA")]["median"] == pytest.approx(0.2)
    assert rows[("Q", "TH")]["r"] == pytest.approx(1.25) and rows[("Q", "TB")]["p0_status"] == "non_trade"
    assert rows[("Q", "TA")]["p0_status"] == "taken" and rows[("Q", "TA")]["p0_reason"] is None


# ---------------------------------------------------------------------------
# b. the cutoff needs 100 universe scores
# ---------------------------------------------------------------------------


def test_a_99_event_universe_history_is_thin_for_every_arm(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, _history(drop={"B00"}) + TARGETS)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    cells = _cells(_load(out, TWO[1]))
    for arm in ("P0", "TF_Q", "TF_Q_raw"):
        assert _pick(cells, arm, "TA") == ("undetermined", "thin_history", None)


# ---------------------------------------------------------------------------
# c. the TF arm without a usable R, and the R history under 100
# ---------------------------------------------------------------------------


TF_CASES = [
    pytest.param({("TA", "Q"): {"event_id": "TA", "source": "Q", "status": "ok",
                                "levels": [0.0, 4.0, 4.0, 0.0, 4.0, 4.0, 9.0]}}, "zero_median", id="zero_median"),
    pytest.param({("TA", "Q"): {"event_id": "TA", "source": "Q", "status": "calibration_burn_in", "levels": None}},
                 "quantile_calibration_burn_in", id="burn_in"),
    pytest.param({("TA", "Q"): None}, "quantiles_missing", id="no_row"),
]


@pytest.mark.parametrize("quantiles, reason", TF_CASES)
def test_a_tf_source_without_a_usable_r_is_undetermined_while_p0_takes(tmp_path, monkeypatch, quantiles, reason):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, quantiles=quantiles)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    cells = _cells(_load(out, TWO[1]))
    assert _pick(cells, "P0", "TA") == ("taken", None, True)
    assert _pick(cells, "TF_Q", "TA") == ("undetermined", reason, None)
    assert _pick(cells, "TF_Q_raw", "TA") == ("taken", None, True)


def test_fewer_than_100_usable_r_history_events_is_thin_r_history(tmp_path, monkeypatch):
    burn = {"event_id": "B00", "source": "Q", "status": "calibration_burn_in", "levels": None}
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, quantiles={("B00", "Q"): burn})
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    cells = _cells(_load(out, TWO[1]))
    assert _pick(cells, "P0", "TA") == ("taken", None, True)
    assert _pick(cells, "TF_Q", "TA") == ("undetermined", "thin_r_history", None)
    assert _pick(cells, "TF_Q_raw", "TA") == ("taken", None, True)


# ---------------------------------------------------------------------------
# d. undetermined wins over a P0 non_trade; e. P0 facts missing
# ---------------------------------------------------------------------------


def test_an_undetermined_tf_row_wins_over_a_p0_non_trade(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, quantiles={("TB", "Q"): None})
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    cells = _cells(_load(out, TWO[1]))
    assert _pick(cells, "P0", "TB") == ("non_trade", "below_cutoff", False)
    assert _pick(cells, "TF_Q", "TB") == ("undetermined", "quantiles_missing", None)


@pytest.mark.parametrize("column, reason", [("pre_iv30", "missing_pre_iv30"), ("mcap_usd", "missing_mcap")])
def test_a_missing_p0_fact_is_undetermined_in_every_arm(tmp_path, monkeypatch, column, reason):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, facts={"TA": {column: float("nan")}})
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    cells = _cells(_load(out, TWO[1]))
    for arm in ("P0", "TF_Q", "TF_Q_raw"):
        assert _pick(cells, arm, "TA") == ("undetermined", reason, None)


# ---------------------------------------------------------------------------
# f. donor eligibility: available on or before the decision date, never after
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("last_day, status, reason, score", [
    pytest.param("2024-02-05", "undetermined", "thin_history", SCORE["AAA"], id="available_on_the_decision_date"),
    pytest.param("2024-02-06", "undetermined", "thin_pool", None, id="available_the_day_after"),
])
def test_the_250th_donor_counts_only_when_available_on_the_decision_date(tmp_path, monkeypatch, last_day, status,
                                                                         reason, score):
    donors = [(DONOR_DAY, 6.0)] * 249 + [(last_day, 6.0)]
    w = _world(tmp_path, monkeypatch, TARGETS[:1], donors=donors)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    row = _cells(_load(out, TWO[1]))[("P0", "TA")]
    assert (row["status"], row["reason"]) == (status, reason)
    if score is None:
        assert row["score"] is None
    else:
        assert row["score"] == pytest.approx(score, abs=1e-9)


def test_donors_available_after_the_decision_date_do_not_move_the_score(tmp_path, monkeypatch):
    donors = DEFAULT_DONORS + [("2024-03-01", 60.0)] * 2
    w = _world(tmp_path, monkeypatch, TARGETS[:1], donors=donors)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    row = _cells(_load(out, TWO[1]))[("P0", "TA")]
    assert row["score"] == pytest.approx(SCORE["AAA"], abs=1e-9)


# ---------------------------------------------------------------------------
# g. refusals before any write; i. replay; j. a late failure
# ---------------------------------------------------------------------------


def test_a_target_without_one_lead_1_forecast_refuses_before_any_label_read(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, bad_lead={"TA"})
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "decision_date_invalid"
    assert not any((out / name).exists() for name in TWO)
    assert w.label_reads == []


def test_a_quantile_document_bound_to_another_panel_refuses_with_no_artifact(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, sealed="sealed-2")
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "sealed_binding_changed"
    assert not any((out / name).exists() for name in TWO)


def test_replay_keeps_the_bytes_and_a_changed_donor_label_refuses_tf_ratio_changed(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch, _history() + TARGETS)
    out = tmp_path / "out"
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    first = {name: (out / name).read_bytes() for name in TWO}
    assert sbe._drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert {name: (out / name).read_bytes() for name in TWO} == first
    w.labels.loc[w.labels["event_id"] == "D000", "abs_move"] = 6.5
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "tf_ratio_changed"
    assert {name: (out / name).read_bytes() for name in TWO} == first


def test_a_late_failure_publishes_neither_file_and_closes_the_sources(tmp_path, monkeypatch):
    boom = fail("EXPERIMENT_IDENTITY_CONFLICT", "x", details={"reason": "facts_boom"})
    w = _world(tmp_path, monkeypatch, _history() + TARGETS, facts_error=boom)
    out = tmp_path / "out"
    assert _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins))) == "facts_boom"
    assert not any((out / name).exists() for name in TWO)
    assert w.closed == [True]
