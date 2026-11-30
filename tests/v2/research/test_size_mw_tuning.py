"""EXP-191 S3 tests (size_mw_tuning, and the widths of the inner and outer stages): all 10 widths and arm E, the tuning receipts,
the R2 and R1 refusals and the R6 freeze, on the synthetic world of the inner and outer tests. Synthetic only: tmp_path, no ledger, no data/.

Expected values are literals, or computed here from the quotes: the A oracle of test_size_width_a_run, and the legs of
sv.resolve_priced at the prediction scaled by each row's k. Nothing here calls size_mw_tuning to make an oracle."""
import shutil
from pathlib import Path

import pandas as pd
import pytest

from engine.evaluate import breakeven_alpha_from_sweep
from engine.fills import FillModel
from experiments import size_mw_tuning, size_pnl_readers as readers, size_pnl_receipts as receipts, size_pnl_shortvol as sv, size_width_account as account, size_width_tuning as tuning
from experiments.size_width_success import LADDER
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research.test_size_mw_inner import _chunk_2024, _inner, _narrow, _prepare, _refused, _sha, _world
from tests.v2.research.test_size_mw_outer import _inner_done, _no_outer_writes, _outer
from tests.v2.research.test_size_mw_prepare import RUN_MODULE, _argv, _expected_file, factory, isolated, passed_guard  # noqa: F401
from tests.v2.research.test_size_width_a_run import _a_oracle
from tests.v2.research.test_size_width_f_run import _outer_chunk, _quote, m0, stubbed  # noqa: F401

WIDTHS = {"0.5", "0.67", "0.75", "1.0", "1.25", "1.5", "1.75", "2.0", "2.5", "3.0", "E"}
# Literals of the full population: 2 events x 7 structures x 11 width arms = 154 scored rows.
FULL_EVENTS = ("E1", "E2")
FULL_STRUCTURES = ("BFLY-P", "BFLY-P5", "CND-PS", "CTR5", "RAMP7", "TWIN-P", "TWIN-P5")  # engine.forecast_sizing.FORECAST_SIZED
FULL_ARMS = ("0.5", "0.67", "0.75", "1.0", "1.25", "1.5", "1.75", "2.0", "2.5", "3.0", "E")


def _legs_at(chunk, pos, eid, structure, k):
    """The traded legs of ``structure`` on event ``eid`` at the prediction scaled by ``k`` (strikes from resolve_priced; no mark)."""
    _priced, legs, reason = sv.resolve_priced(chunk, pos[eid], structure, qt.PRED * k, FillModel(0.5))
    assert reason is None, reason
    return [leg for leg in legs if leg["qty"] > 0]


def _argmax(cands):
    """The k of the highest (k, exp_pnl_sim) candidate; a tie goes to the k nearest 1, then the smaller k."""
    return min(cands, key=lambda c: (-c[1], abs(c[0] - 1.0), c[0]))[0]


def _inner_scored(tmp_path, monkeypatch, m0):
    """The prepared world and the committed inner stage of M0: returns its out directory."""
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    _inner(src, out, frames, pins, receipt)
    return frames, pins, src, out, receipt


# ---- the scored rows and the oracle ----------------------------------------------------

def test_the_inner_scored_rows_hold_every_width_arm_and_each_taken_row_matches_the_oracle_at_its_k(tmp_path, monkeypatch, m0, stubbed):
    _frames, _pins, _src, out, _receipt = _inner_scored(tmp_path, monkeypatch, m0)
    scored = pd.read_parquet(out / "models" / "M0" / "scored" / "2024-02.parquet")
    assert set(scored["width_arm"]) == WIDTHS
    assert not scored.duplicated(["structure", "event_id", "width_arm"]).any()
    population = {tuple(row) for row in scored[["event_id", "structure", "width_arm"]].astype(str).to_numpy().tolist()}
    assert population == {(e, s, a) for e in FULL_EVENTS for s in FULL_STRUCTURES for a in FULL_ARMS}  # the fixture's scored month is E1, E2
    assert len(scored) == 154
    grid = scored[scored["width_arm"] != "E"]
    assert (grid["k"] == grid["width_arm"].astype(float)).all()
    taken = scored[scored["status"] == "taken"]
    assert (taken["k"] != 1.0).any()  # at least one row is priced at a width other than 1
    chunk, pos = _chunk_2024()
    for rec in taken.to_dict("records"):
        debit, proceeds = _a_oracle(_legs_at(chunk, pos, str(rec["event_id"]), rec["structure"], float(rec["k"])), chunk, "primary")
        assert rec["entry_cost"] == pytest.approx(debit, rel=1e-9, abs=1e-12)
        assert rec["exit_value"] == pytest.approx(proceeds, rel=1e-9, abs=1e-12)


def test_each_e_row_carries_the_k_its_event_argmax_picks_over_the_grid(tmp_path, monkeypatch, m0, stubbed):
    _frames, _pins, _src, out, _receipt = _inner_scored(tmp_path, monkeypatch, m0)
    scored = pd.read_parquet(out / "models" / "M0" / "scored" / "2024-02.parquet")
    grid, e_rows = scored[scored["width_arm"] != "E"], scored[scored["width_arm"] == "E"]
    assert len(e_rows) == int((grid["width_arm"] == "1.0").sum())  # one E row per event and structure
    for rec in e_rows.to_dict("records"):
        mine = grid[(grid["structure"] == rec["structure"]) & (grid["event_id"].astype(str) == str(rec["event_id"]))]
        # The stub decides every scored grid row taken and leaves the rest undetermined, so the scored set is the taken set on this
        # fixture; the rule's "finite exp_pnl_sim" clause adds no row here. An event with no scored k keeps k nearest 1, i.e. 1.0.
        cands = [(float(r["k"]), float(r["exp_pnl_sim"])) for r in mine.to_dict("records") if r["status"] == "taken"]
        assert float(rec["k"]) == (_argmax(cands) if cands else 1.0)


# ---- the inner summary: tunings, e choices, the P account -------------------------------

def test_the_inner_summary_binds_the_tuning_receipts_the_e_choices_and_the_p_account(tmp_path, monkeypatch, m0, stubbed):
    _frames, _pins, _src, out, _receipt = _inner_scored(tmp_path, monkeypatch, m0)
    mdir = out / "models" / "M0"
    body = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")
    assert set(body["results"]) == {"P", "A", "B", "D", "E"} and all(set(v) == {"2023H2", "2024"} for v in body["results"].values())
    assert set(body["stats"]) == {"P", "A", "B", "D", "E"} and all(set(v) == {"2023H2", "2024"} for v in body["stats"].values())
    for arm in ("A", "B", "D", "E"):
        tuned = receipts.load_receipt(mdir / "receipts" / f"tuning_{arm}.json")
        assert tuned["experiment"] == "EXP-191" and tuned["model"] == "M0" and tuned["arm"] == arm
        assert body["tunings"][arm] == tuned["content_hash"]
    for arm in ("A", "B", "D"):  # 2 fixture events are below the 300-trade floor: every unit defaults to k 1
        units = receipts.load_receipt(mdir / "receipts" / f"tuning_{arm}.json")["body"]
        assert units and all(u["k"] == 1.0 and "k_defaulted" in u["flags"] for u in units.values())
    assert body["e_choices"] == receipts.load_receipt(mdir / "receipts" / "e_choices_inner.json")["content_hash"]
    assert body["months"]["2024-02"]["e_choices_sha256"] == _sha(mdir / "e_choices" / "2024-02.parquet")
    # P 2024: the account of the P taken rows (k = 1), rebuilt from the oracle's debit and proceeds; funding is the production
    # account's, so the expected value is its simulate_account over these rows (not a plain sum of P&L).
    scored = pd.read_parquet(mdir / "scored" / "2024-02.parquet")
    chunk, pos = _chunk_2024()
    rows = []
    for rec in scored[(scored["status"] == "taken") & (scored["width_arm"] == "1.0")].to_dict("records"):
        debit, proceeds = _a_oracle(_legs_at(chunk, pos, str(rec["event_id"]), rec["structure"], 1.0), chunk, "primary")
        rows.append({"entry_date": rec["entry_date"], "exit_date": rec["exit_date"], "entry_cost": debit, "exit_value": proceeds,
                     "secured_per_contract": rec["secured_per_contract"]})
    expected = account.simulate_account(pd.DataFrame(rows), "primary")["total_return"]
    assert body["results"]["P"]["2024"]["account"]["total_return"] == pytest.approx(expected, rel=1e-9, abs=1e-12)


# ---- a non-default tuned factor, and outer never tunes -------------------------------

def test_a_tuned_factor_reaches_the_receipt_and_the_outer_stage_uses_it_without_tuning(tmp_path, monkeypatch, m0, stubbed):
    monkeypatch.setattr(tuning, "MIN_TRADES", 1)

    def unit_score(rows, window):  # hand-written: the best account is at k = 1.5
        k = float(rows["k"].iloc[0]) if len(rows) else 1.0
        return {"ret": -abs(k - 1.5), "se": 0.0, "trades": int(len(rows))}
    monkeypatch.setattr(tuning, "unit_score", unit_score)
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    mdir = out / "models" / "M0"
    assert receipts.load_receipt(mdir / "receipts" / "tuning_A.json")["body"]["all"]["k"] == 1.5

    def no_tuning(*args, **kwargs): raise AssertionError("the outer stage must never tune")
    monkeypatch.setattr(tuning, "tune", no_tuning)
    monkeypatch.setattr(tuning, "unit_score", no_tuning)
    _outer(src, out, frames, pins, receipt)
    body = receipts.load_receipt(mdir / "receipts" / "outer_summary.json")
    scored = pd.read_parquet(mdir / "scored" / "2025-02.parquet")
    in_2025 = pd.to_datetime(scored["exit_date"]) < pd.Timestamp("2026-01-01")
    expected = int(((scored["status"] == "taken") & (scored["width_arm"] == "1.5") & in_2025).sum())
    assert expected > 0
    assert body["results"]["A"]["2025"]["account"]["trades"] == expected


# ---- every label, inner and outer, against a quote oracle (factors 1.0, 1.5 and each row's k) ----------

WIDTH_LABELS = ("P", "A", "B", "D", "E")
INNER_WINDOWS = {"2023H2": (pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01")),
                 "2024": (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"))}
OUTER_WINDOWS = {"2025": (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01"))}
ORACLE_COLS = ["structure", "event_id", "entry_date", "exit_date", "secured_per_contract", "entry_cost", "exit_value",
               "entry_cost_mid", "exit_value_mid", "entry_cost_harsh", "exit_value_harsh", "ladder"]
TOL = {"rel": 1e-9, "abs": 1e-9}


def _quote_book(traded, chunk, alpha):
    """(entry, exit) of the traded legs from the quotes at spread fraction ``alpha`` (0 = harsh, 0.5 = mid). A buy opens at
    ask - alpha*(ask - bid) and closes at bid + alpha*(ask - bid); a sell opens at bid + alpha*(ask - bid) and closes at
    ask - alpha*(ask - bid). Entry is the signed debit and exit the signed proceeds (a sell leg enters and exits with a minus)."""
    entry = exit_ = 0.0
    for leg in traded:
        _mid, bid, ask = _quote(float(chunk["strike"][leg["idx"]]))
        qty, spread = float(leg["qty"]), ask - bid
        if leg["side"] == "buy":
            entry += qty * (ask - alpha * spread)
            exit_ += qty * (bid + alpha * spread)
        else:
            entry -= qty * (bid + alpha * spread)
            exit_ -= qty * (ask - alpha * spread)
    return entry, exit_


def _priced(rows, chunk, pos):
    """The oracle frame of the selected scored ``rows``: each row priced from the quotes at its own k."""
    out = []
    for rec in rows:
        traded = _legs_at(chunk, pos, str(rec["event_id"]), rec["structure"], float(rec["k"]))
        debit, proceeds = _a_oracle(traded, chunk, "primary")
        mid_in, mid_out = _quote_book(traded, chunk, 0.5)
        harsh_in, harsh_out = _quote_book(traded, chunk, 0.0)
        out.append({"structure": rec["structure"], "event_id": str(rec["event_id"]), "entry_date": rec["entry_date"],
                    "exit_date": rec["exit_date"], "secured_per_contract": float(rec["secured_per_contract"]),
                    "entry_cost": debit, "exit_value": proceeds, "entry_cost_mid": mid_in, "exit_value_mid": mid_out,
                    "entry_cost_harsh": harsh_in, "exit_value_harsh": harsh_out,
                    "ladder": {a: _quote_book(traded, chunk, a) for a in LADDER}})
    return pd.DataFrame(out, columns=ORACLE_COLS)


def _selected(scored, arms, window):
    """The scored rows of one label in one stage's file: status taken, the label's width arm on each structure (``arms`` maps a
    structure to its arm), event dated in the window, exit before its end."""
    start, end = window
    event, exit_ = pd.to_datetime(scored["event_date"]), pd.to_datetime(scored["exit_date"])
    arm = scored["structure"].map(arms)
    keep = (scored["status"] == "taken") & (scored["width_arm"] == arm) & (event >= start) & (event < end) & (exit_ < end)
    return scored[keep].to_dict("records")


def _same(got, want):
    if want is None:
        assert got is None, got
    else:
        assert got == pytest.approx(want, **TOL), (got, want)


def _check_metrics(got, frame):
    """Every key simulate_account returns for ``frame``, priced as the primary view, is ``got``'s."""
    for key, value in account.simulate_account(frame, "primary").items():
        assert got[key] == pytest.approx(value, **TOL), key


def _ladder_means(frame):
    """{alpha: mean return} over the rows with a debit above zero at alpha, each return (exit - entry) / entry from the quotes; None when none."""
    means = {}
    for a in LADDER:
        rets = [(exit_ - entry) / entry for entry, exit_ in (book[a] for book in frame["ladder"]) if entry > 0]
        means[a] = sum(rets) / len(rets) if rets else None
    return means


def _breakeven(means):
    """size_width_success.breakeven_alpha, rebuilt on the test's own means: None when any mean is None or all are zero; else the
    crossing, or 0.0 / 1.0 when the curve does not cross zero."""
    if any(m is None for m in means.values()) or all(m == 0.0 for m in means.values()):
        return None
    found = breakeven_alpha_from_sweep({a: {"mean": m} for a, m in means.items()})
    if found is not None:
        return float(found)
    return 0.0 if min(means.values()) >= 0 else 1.0


def _check_cell(summary, label, w, frame):
    """One label's account, structures, views, and stats in one window against the oracle frame of its selected rows."""
    result, stat = summary["results"][label][w], summary["stats"][label][w]
    acct = result["account"]
    assert acct["trades"] == len(frame)
    _check_metrics(acct, frame)
    for name in FULL_STRUCTURES:
        mine = frame[frame["structure"] == name]
        assert result["structures"][name]["trades"] == len(mine)
        _check_metrics(result["structures"][name], mine)
    for view, entry_col, exit_col in (("mid", "entry_cost_mid", "exit_value_mid"), ("harsh", "entry_cost_harsh", "exit_value_harsh")):
        _check_metrics(acct["views"][view], frame.assign(entry_cost=frame[entry_col], exit_value=frame[exit_col]))
        _same(acct["views"][view]["mean_ret"], None if frame.empty else float((frame[exit_col] / frame[entry_col] - 1.0).mean()))
    means = _ladder_means(frame)
    assert stat["trades"] == len(frame)
    _same(stat["mid"], means[0.5])
    _same(stat["alpha0"], means[0.0])
    _same(stat["x"], _breakeven(means))


def _check_stage(summary, scored, chunk, pos, windows, label_arms):
    for w, window in windows.items():
        priced = {label: _priced(_selected(scored, label_arms[label], window), chunk, pos) for label in WIDTH_LABELS}
        for label in WIDTH_LABELS:
            _check_cell(summary, label, w, priced[label])
        if w in ("2024", "2025"):  # the windows that hold the fixture's events: some label trades, and A's rows are not P's
            assert any(summary["results"][label][w]["account"]["trades"] > 0 for label in WIDTH_LABELS)
            keys = {label: set(zip(priced[label]["event_id"], priced[label]["structure"], priced[label]["entry_cost"])) for label in ("A", "P")}
            assert keys["A"] and keys["P"] and keys["A"] != keys["P"]


def test_every_label_and_window_of_both_summaries_matches_the_quote_oracle_with_non_default_factors(tmp_path, monkeypatch, m0, stubbed):
    monkeypatch.setattr(tuning, "MIN_TRADES", 1)

    def unit_score(rows, window):  # hand-written: the best account is at k = 1.5
        k = float(rows["k"].iloc[0]) if len(rows) else 1.0
        return {"ret": -abs(k - 1.5), "se": 0.0, "trades": int(len(rows))}
    monkeypatch.setattr(tuning, "unit_score", unit_score)
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    _outer(src, out, frames, pins, receipt)
    mdir = out / "models" / "M0"
    inner_scored = pd.read_parquet(mdir / "scored" / "2024-02.parquet")
    outer_scored = pd.read_parquet(mdir / "scored" / "2025-02.parquet")
    # The expected factors, from the inner stage's scored rows alone: a unit is 1.5 when one of its structures has a taken 1.5 row
    # in [2023-07-01, 2025-01-01) (event_date inside, exit_date before the end), else 1.0. The receipts are not read for them.
    start, end = pd.Timestamp("2023-07-01"), pd.Timestamp("2025-01-01")
    event, exit_ = pd.to_datetime(inner_scored["event_date"]), pd.to_datetime(inner_scored["exit_date"])
    tuned_15 = (inner_scored["status"] == "taken") & (inner_scored["width_arm"] == "1.5") & (event >= start) & (event < end) & (exit_ < end)
    structures_at_15 = set(inner_scored.loc[tuned_15, "structure"])
    D_UNITS = {"T": ("TWIN-P", "TWIN-P5"), "C": ("BFLY-P", "BFLY-P5", "CND-PS", "CTR5", "RAMP7")}
    unit_of_d = {s: u for u, members in D_UNITS.items() for s in members}
    factor_a = 1.5 if any(s in structures_at_15 for s in FULL_STRUCTURES) else 1.0
    factor_b = {s: 1.5 if s in structures_at_15 else 1.0 for s in FULL_STRUCTURES}
    factor_d = {u: 1.5 if any(s in structures_at_15 for s in members) else 1.0 for u, members in D_UNITS.items()}
    # Non-vacuity: A's factor is 1.5 on all seven structures, and at least one B structure is 1.5.
    assert factor_a == 1.5 and any(factor_b[s] == 1.5 for s in FULL_STRUCTURES)
    # The tuning receipts carry exactly these factors, unit by unit.
    body_a = receipts.load_receipt(mdir / "receipts" / "tuning_A.json")["body"]
    assert body_a["all"]["k"] == factor_a
    body_b = receipts.load_receipt(mdir / "receipts" / "tuning_B.json")["body"]
    assert set(body_b) == set(FULL_STRUCTURES) and all(body_b[s]["k"] == factor_b[s] for s in FULL_STRUCTURES)
    body_d = receipts.load_receipt(mdir / "receipts" / "tuning_D.json")["body"]
    assert set(body_d) == {"T", "C"} and all(body_d[u]["k"] == factor_d[u] for u in D_UNITS)
    # Each label selects, on each structure, the width arm of its expected factor (P is 1.0, E is E).
    def arm_of(k): return "1.5" if k == 1.5 else "1.0"
    label_arms = {"P": {s: "1.0" for s in FULL_STRUCTURES},
                  "A": {s: arm_of(factor_a) for s in FULL_STRUCTURES},
                  "B": {s: arm_of(factor_b[s]) for s in FULL_STRUCTURES},
                  "D": {s: arm_of(factor_d[unit_of_d[s]]) for s in FULL_STRUCTURES},
                  "E": {s: "E" for s in FULL_STRUCTURES}}
    chunk_in, pos_in = _chunk_2024()
    chunk_out, pos_out = _outer_chunk()
    _check_stage(receipts.load_receipt(mdir / "receipts" / "inner_summary.json"), inner_scored, chunk_in, pos_in, INNER_WINDOWS, label_arms)
    _check_stage(receipts.load_receipt(mdir / "receipts" / "outer_summary.json"), outer_scored, chunk_out, pos_out, OUTER_WINDOWS, label_arms)


# ---- R2: a failed tuning writes no summary --------------------------------------------

def test_no_tuning_receipt_or_summary_is_written_when_e_summary_fails(tmp_path, monkeypatch, m0, stubbed):
    def boom(sweep, window=None): raise RuntimeError("e_summary failed")
    monkeypatch.setattr(tuning, "e_summary", boom)
    _narrow(monkeypatch)
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    with pytest.raises(RuntimeError, match="e_summary failed"):
        _inner(src, out, frames, pins, receipt)
    mdir = out / "models" / "M0"
    assert not (mdir / "receipts" / "inner_summary.json").exists()
    assert not list((mdir / "receipts").glob("tuning_*.json"))


def test_a_failed_tuning_write_leaves_no_inner_summary(tmp_path, monkeypatch, m0, stubbed):
    real_write = receipts.write_receipt

    def failing(path, body):
        if Path(path).name == "tuning_D.json": raise RuntimeError("write failed")
        return real_write(path, body)
    monkeypatch.setattr(receipts, "write_receipt", failing)
    _narrow(monkeypatch)
    frames, pins, src, out, receipt = _world(tmp_path, monkeypatch, m0)
    _prepare(src, out, receipt)
    with pytest.raises(RuntimeError, match="write failed"):
        _inner(src, out, frames, pins, receipt)
    assert not (out / "models" / "M0" / "receipts" / "inner_summary.json").exists()


# ---- R1: the outer stage refuses on the tuning receipts before any write --------------

def _drop_n_log_tuning_b(out):
    (out / "models" / "N-log" / "receipts" / "tuning_B.json").unlink()


def _edit_m0_tuning_a(out):
    path = out / "models" / "M0" / "receipts" / "tuning_A.json"
    path.write_text(path.read_text().replace('"k": 1.0', '"k": 2.0', 1), encoding="utf-8")  # a hand edit: the hash no longer matches


def _remake_m0_tuning_a(out):
    mdir = out / "models" / "M0"
    inputs_hash = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")["inputs_hash"]
    (mdir / "receipts" / "tuning_A.json").unlink()
    receipts.write_receipt(mdir / "receipts" / "tuning_A.json", {"experiment": "EXP-191", "model": "M0", "arm": "A", "inputs_hash": inputs_hash,
                                                                 "window": "2023H2-2024", "body": {"all": {"k": 2.0, "flags": [], "members": [], "scores": {}}}})


def _copy_m3_tuning_a(out):
    shutil.copyfile(out / "models" / "M3" / "receipts" / "tuning_A.json", out / "models" / "M0" / "receipts" / "tuning_A.json")


def _drop_n_log_summary_and_m0_tuning_a(out):
    (out / "models" / "N-log" / "receipts" / "inner_summary.json").unlink()
    (out / "models" / "M0" / "receipts" / "tuning_A.json").unlink()


@pytest.mark.parametrize("mutate, reason", [
    (_drop_n_log_tuning_b, "tuning_receipt_missing"),
    (_edit_m0_tuning_a, "tuning_receipt_unreadable"),
    (_remake_m0_tuning_a, "tuning_receipt_changed"),
    (_copy_m3_tuning_a, "tuning_receipt_changed"),
    (_drop_n_log_summary_and_m0_tuning_a, "inner_incomplete"),
], ids=["another_model_receipt_missing", "hand_edited", "self_consistent_remade", "copied_from_m3", "inner_incomplete_first"])
def test_the_outer_stage_refuses_on_the_tuning_receipts_before_any_outer_write(tmp_path, monkeypatch, m0, stubbed, mutate, reason):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    mutate(out)
    _refused(reason, lambda: _outer(src, out, frames, pins, receipt))
    _no_outer_writes(out)


# ---- R6: each 2025 month is frozen, with its scored file and e choices, before its labels are read ----------

def test_each_2025_label_read_follows_the_freeze_of_its_month_and_the_outer_summary_binds_the_width_stages(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src, out, receipt = _inner_done(tmp_path, monkeypatch, m0)
    mdir, seen, real_read = out / "models" / "M0", [], readers.read_labels

    def read_labels(fetch_, admitted, *, start=None, end=None, event_ids=None):
        if start is not None and pd.Timestamp(start).to_period("M") == pd.Period("2025-02", "M"):  # an output month with events
            seen.append(all((mdir / d / "2025-02.parquet").exists() for d in ("months", "scored", "e_choices")))
        return real_read(fetch_, admitted, start=start, end=end, event_ids=event_ids)
    monkeypatch.setattr(readers, "read_labels", read_labels)
    _outer(src, out, frames, pins, receipt)
    assert seen and all(seen)
    assert set(pd.read_parquet(mdir / "scored" / "2025-02.parquet")["width_arm"]) == {"1.0", "1.5", "E"}
    body = receipts.load_receipt(mdir / "receipts" / "outer_summary.json")
    inner_summary = receipts.load_receipt(mdir / "receipts" / "inner_summary.json")
    assert set(body["results"]) == {"P", "A", "B", "D", "E"} and all(set(v) == {"2025"} for v in body["results"].values())
    assert set(body["stats"]) == {"P", "A", "B", "D", "E"} and all(set(v) == {"2025"} for v in body["stats"].values())
    assert body["tunings"] == inner_summary["tunings"]
    assert body["e_choices"] == receipts.load_receipt(mdir / "receipts" / "e_choices_outer.json")["content_hash"]


# ---- the bodies argument is validated before any receipt is loaded ---------------------

@pytest.mark.parametrize("bad", ([], {"M0": {}}, "x"))
def test_frozen_refuses_a_non_dict_or_pre_filled_bodies_before_any_receipt_load(tmp_path, monkeypatch, bad):
    def no_load(*args, **kwargs): raise AssertionError("a receipt was loaded before the bodies check")
    monkeypatch.setattr(receipts, "load_receipt", no_load)
    with pytest.raises(ValueError, match="bodies must be None or an empty dict"):
        size_mw_tuning.frozen(tmp_path, {"M0": {}}, "M0", bad)
