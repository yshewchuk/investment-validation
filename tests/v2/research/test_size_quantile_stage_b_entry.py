"""EXP-190 Stage B slice K3b entry (experiments.size_quantile_stage_b_entry), driven through run_module.run with the REAL
enter_twin_p on synthetic chains, pinned tables and events written here (tmp_path only, never data/). The real ladder
and the real F reader run; only the load_sources collaborators are faked (admission, M0 fetch, chain index), and the
pinned tables come from the fills fixtures. Expected values are literals or formulas written here, never from the code
under test; the fixtures' own quote function (qt._mid) is test data."""
import json
import types

import numpy as np
import pandas as pd
import pytest

from experiments import fair_value_inputs as fvi
from experiments import size_pnl_readers as readers
from experiments import size_pnl_tables
from experiments import size_quantile_stage_b_entry as stage_b_entry
from experiments import size_quantile_stage_b_fills as fills
from experiments import size_quantile_stage_b_run as run_module
from tests.v2.research import test_size_quantile_stage_b_fills as sbf
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as tfr
from tests.v2.research.test_size_quantile_stage_b_run import _reason, _refusal

ENTRY, EXIT = "2024-02-05", "2024-02-08"
SEVEN = [84.0, 92.0, 96.0, 100.0, 104.0, 108.0, 116.0]
# The TWIN-P legs at spot 100 and width 4 (pred 6.0 / 1.5): buy 2x100, sell 104, sell 108, buy 116,
# sell 96, sell 92, buy 84.
LEGS = [(2.0, "buy", 100.0), (1.0, "sell", 104.0), (1.0, "sell", 108.0), (1.0, "buy", 116.0),
        (1.0, "sell", 96.0), (1.0, "sell", 92.0), (1.0, "buy", 84.0)]
TIGHT = {(r, k): (qt._mid(k) - 0.005, qt._mid(k) + 0.005) for k in SEVEN for r in ("P", "C")}
# Half-spread 0.6 on every quote. Debit at mid (qt._mid values): 2 - 1.16 - 1.64 + 3.56 - 1.16 - 1.64 + 3.56 = 3.52.
# Model A minus mid is 0.21 * 0.6 * 8 = 1.008 > 0.25 * 3.52 = 0.88, so model A's guard reason is f_fill_over_mid;
# the earlier not_a_debit check does not fire.
WIDE = {(r, k): (qt._mid(k) - 0.6, qt._mid(k) + 0.6) for k in SEVEN for r in ("P", "C")}
# A crossed put at the ATM strike: the ladder keeps it as NaN, and pricing refuses a NaN quote (ValueError).
CROSSED_ATM = {**TIGHT, ("P", 100.0): (1.05, 0.95)}
# Debit at mid is 3.52; the model A fills add 0.21 * 0.005 per contract on the 8 contracts: 3.52 + 0.0084.
EXPECTED_DEBIT = 3.5284


def _chains(dates, *, strikes=SEVEN, quotes=TIGHT, expiry=qt.EXPIRY):
    return {(t, pd.Timestamp(d)): qt._listing(t, d, expiry=expiry, strikes=strikes, quotes=quotes) for t, d in dates}


def _plan(*events):
    return qt._plan(*events)


def _expected_debit(quotes, legs=LEGS, c=0.21):
    """Model A debit: a buy pays mid + c * half, a sell receives mid - c * half, qty times price, sells negative."""
    total = 0.0
    for qty, side, k in legs:
        bid, ask = quotes[("P", k)]
        mid, half = (bid + ask) / 2, (ask - bid) / 2
        total += qty * (mid + c * half) if side == "buy" else -qty * (mid - c * half)
    return total


def _expected_rel(quotes, strikes=tuple(k for _, _, k in LEGS)):
    """Mean over the legs of (ask - bid) / mid."""
    values = [(quotes[("P", k)][1] - quotes[("P", k)][0]) / ((quotes[("P", k)][0] + quotes[("P", k)][1]) / 2)
              for k in strikes]
    return sum(values) / len(values)


def _world_for(tmp_path, monkeypatch, frames, plan, preds, *, fail_at=None, drop_pin=None, real_fetch=None):
    """The fills fixtures (pinned tables, constants, A1b spec, pins file) with load_sources faked to the chain index,
    the M0 fetch and the admission, and the real enter_twin_p wrapped so each returned frame is kept in w.out_frames.
    ``preds`` maps event id to the M0 pred_abs_move (a NaN value or a missing id is no forecast). ``fail_at`` makes the
    chain index raise on that call; ``drop_pin`` removes one table from the pins file. ``real_fetch``, when given,
    is the fetch load_sources hands the driver instead of the fake."""
    w = sbf._world(tmp_path, monkeypatch, frames)
    w.index_calls, w.fetched, w.out_frames = [], [], []
    pred_frame = pd.DataFrame({"event_id": list(preds), "pred_abs_move": [float(v) for v in preds.values()],
                               "pred_iv_crush_30": -12.0, "horizon_sessions": 1})
    admitted = readers.Admitted({"events": pd.DataFrame({"event_id": plan["event_id"].astype(str).to_numpy(),
                                                         "event_date": plan["event_date"].to_numpy()}),
                                 "excluded": {}})

    def fetch(columns, ids):
        w.order.append("fetch")
        w.fetched.append(columns)
        return pred_frame[pred_frame["event_id"].isin(list(ids))].copy()

    def load_index(keys):
        w.order.append("load_index")
        w.index_calls.append(set(keys))
        if len(w.index_calls) == fail_at:
            raise fvi.FairValueRefusal("chain_unreadable", "the quarter's chains cannot be read")
        return qt._Index({k: v for k, v in frames.items() if k in keys})

    def load_sources(config):
        w.opened.append(config)
        return types.SimpleNamespace(plan=plan, read_quotes=w.reader, snapshot_id="snap-1",
                                     expected_snapshot_id="snap-1", sealed_binding=w.sealed,
                                     close=lambda: w.closed.append(True), admitted=admitted, load_index=load_index,
                                     fetch=fetch if real_fetch is None else real_fetch)

    monkeypatch.setattr(fills, "load_sources", load_sources)
    real = stage_b_entry.enter_twin_p

    def capture(fill):
        frame = real(fill)
        w.out_frames.append(frame)
        return frame

    monkeypatch.setattr(run_module, "enter_twin_p", capture)
    if drop_pin is not None:
        pins = qt._pins(w.root)
        del pins["files"][drop_pin]
        w.f_pins.write_text(json.dumps(pins), encoding="utf-8")
    return w


def _drive_to_refusal(w, out):
    """The driver ends at stage_b_stage_not_built after the entry; returns the refusal's reason."""
    return _reason(_refusal(lambda: sbf._drive(w, out, w.f_pins)))


def _statuses(frame):
    return {r.event_id: (r.status, None if pd.isna(r.reason) else r.reason) for r in frame.itertuples()}


def _coverage_block(err):
    lines = err.split("\n")
    start = lines.index("[stage_b_entry] entry coverage")
    block = []
    for line in lines[start + 1:]:
        if not line or line.startswith((" ", "[")):
            break
        block.append(line)
    return block


# ---------------------------------------------------------------------------
# a. walking skeleton: one TWIN-P event at the model A fill
# ---------------------------------------------------------------------------


def test_the_walking_skeleton_enters_at_model_a_and_the_driver_still_refuses(tmp_path, monkeypatch):
    plan = _plan(("E1", "AAA", ENTRY, EXIT))
    w = _world_for(tmp_path, monkeypatch, _chains([("AAA", ENTRY), ("AAA", EXIT)]), plan, {"E1": 6.0})
    out = tmp_path / "out"
    assert _drive_to_refusal(w, out) == "stage_b_stage_not_built"
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    assert w.closed == [True]
    frame = w.out_frames[0]
    assert list(frame.columns) == stage_b_entry.ENTRY_COLS and len(frame) == 1
    row = frame.iloc[0]
    assert (row["event_id"], row["structure"], row["status"]) == ("E1", "TWIN-P", "entered")
    assert pd.isna(row["reason"])
    assert float(row["debit"]) == pytest.approx(EXPECTED_DEBIT, abs=1e-9)
    assert float(row["debit"]) == pytest.approx(_expected_debit(TIGHT), abs=1e-9)
    assert float(row["rel_spread"]) == pytest.approx(_expected_rel(TIGHT), abs=1e-12)
    assert w.fetched == [readers.PRODUCTION_COLUMNS]


# ---------------------------------------------------------------------------
# b. the row states and their reasons
# ---------------------------------------------------------------------------


def test_forecast_width_and_chain_states_in_one_ladder(tmp_path, monkeypatch):
    plan = _plan(("E1", "AAA", ENTRY, EXIT), ("E2", "BBB", ENTRY, EXIT), ("E3", "CCC", ENTRY, EXIT),
                 ("E4", "AAA", ENTRY, EXIT), ("E5", "BBB", ENTRY, EXIT), ("E6", "AAA", ENTRY, EXIT))
    frames = _chains([("AAA", ENTRY), ("AAA", EXIT), ("BBB", ENTRY), ("BBB", EXIT)])
    # E2 has no M0 row; E3 has no entry chain (not in the ladder); E4 at 0.5 gives width 0.0033, below the floor
    # 0.005; E5 at 30.0 gives width 0.2, above the ceiling 0.15; E6 is NaN.
    preds = {"E1": 6.0, "E3": 6.0, "E4": 0.5, "E5": 30.0, "E6": float("nan")}
    w = _world_for(tmp_path, monkeypatch, frames, plan, preds)
    assert _drive_to_refusal(w, tmp_path / "out") == "stage_b_stage_not_built"
    assert _statuses(w.out_frames[0]) == {
        "E1": ("entered", None), "E2": ("undetermined", "forecast_missing"),
        "E3": ("undetermined", "event_not_in_ladder"), "E4": ("non_trade", "width_declined"),
        "E5": ("non_trade", "width_declined"), "E6": ("undetermined", "forecast_missing")}
    frame = w.out_frames[0]
    assert frame.loc[frame["status"] != "entered", ["debit", "rel_spread"]].isna().all().all()


@pytest.mark.parametrize("strikes, quotes, status, reason", [
    pytest.param([k for k in SEVEN if k != 92.0], TIGHT, "undetermined", "structure_unresolved",
                 id="mirror_strike_92_not_listed"),
    pytest.param(SEVEN, CROSSED_ATM, "undetermined", "entry_quote_unusable", id="crossed_atm_put"),
    pytest.param(SEVEN, WIDE, "non_trade", "f_fill_over_mid", id="model_a_guard"),
])
def test_a_single_event_resolves_to_its_status(tmp_path, monkeypatch, strikes, quotes, status, reason):
    plan = _plan(("E1", "AAA", ENTRY, EXIT))
    w = _world_for(tmp_path, monkeypatch, _chains([("AAA", ENTRY), ("AAA", EXIT)], strikes=strikes, quotes=quotes),
                   plan, {"E1": 6.0})
    assert _drive_to_refusal(w, tmp_path / "out") == "stage_b_stage_not_built"
    assert _statuses(w.out_frames[0]) == {"E1": (status, reason)}


# ---------------------------------------------------------------------------
# c. exit independence: the exit-date quotes change nothing at entry
# ---------------------------------------------------------------------------


def test_the_exit_quotes_change_neither_the_entry_frame_nor_the_f_reads(tmp_path, monkeypatch):
    plan = _plan(("E1", "AAA", ENTRY, EXIT))
    base = _chains([("AAA", ENTRY), ("AAA", EXIT)])
    removed = {k: v for k, v in base.items() if k[1] != pd.Timestamp(EXIT)}
    wide_exit = qt._listing("AAA", EXIT, expiry=qt.EXPIRY, strikes=SEVEN, quotes=WIDE)
    changed = {**base, ("AAA", pd.Timestamp(EXIT)): wide_exit}
    entries = []
    for name, chains in (("base", base), ("removed", removed), ("changed", changed)):
        sub = tmp_path / name
        sub.mkdir()
        w = _world_for(sub, monkeypatch, chains, plan, {"E1": 6.0})
        assert _drive_to_refusal(w, sub / "out") == "stage_b_stage_not_built"
        exit_day = pd.Timestamp(EXIT)
        assert w.calls and not any((pd.to_datetime(c["obs_date"]) == exit_day).any() for c in w.calls)
        entries.append(w.out_frames[0])
    pd.testing.assert_frame_equal(entries[0], entries[1])
    pd.testing.assert_frame_equal(entries[0], entries[2])


# ---------------------------------------------------------------------------
# d. coverage is printed once; the M0 fetch precedes every chain read
# ---------------------------------------------------------------------------


def test_the_entry_coverage_prints_once_and_the_m0_fetch_precedes_the_chain_index(tmp_path, monkeypatch, capsys):
    plan = _plan(("E1", "AAA", ENTRY, EXIT))
    w = _world_for(tmp_path, monkeypatch, _chains([("AAA", ENTRY), ("AAA", EXIT)]), plan, {"E1": 6.0})
    assert _drive_to_refusal(w, tmp_path / "out") == "stage_b_stage_not_built"
    err = capsys.readouterr().err
    assert err.count("[stage_b_entry] entry coverage") == 1
    block = _coverage_block(err)
    assert block[0] == "point,year,chain_kind,metric,value,count"
    assert len(block) > 1 and all(line.startswith("entry,") for line in block[1:])
    assert w.order.index("fetch") < w.order.index("load_index")


# ---------------------------------------------------------------------------
# e. two quarters, and the plan row order changes nothing per event
# ---------------------------------------------------------------------------


def test_two_quarters_keep_their_rows_and_the_plan_row_order_changes_nothing(tmp_path, monkeypatch):
    preds = {eid: 6.0 for eid in tfr.IDS}
    runs = {}
    for name, plan in (("forward", tfr.PLAN), ("reversed", tfr.PLAN.iloc[::-1].reset_index(drop=True))):
        sub = tmp_path / name
        sub.mkdir()
        w = _world_for(sub, monkeypatch, tfr._frames(), plan, preds)
        assert _drive_to_refusal(w, sub / "out") == "stage_b_stage_not_built"
        assert len(w.index_calls) == 2
        runs[name] = w.out_frames[0]
    forward = runs["forward"]
    assert list(forward["event_id"]) == ["E1", "E2", "E3", "E4"]  # 2024Q1 first, then 2025Q1; sorted by event_id
    assert set(forward["status"]) == {"entered"}
    assert np.allclose(forward["debit"].astype(float), EXPECTED_DEBIT, rtol=0, atol=1e-9)

    def by_event(frame):
        return frame.sort_values("event_id").reset_index(drop=True)

    pd.testing.assert_frame_equal(by_event(forward), by_event(runs["reversed"]))


def test_each_entry_quarter_logs_its_stage_line_and_the_events_progress(tmp_path, monkeypatch, capsys):
    # Progress prints only every 30 s by default; min_interval=0 makes the events label observable in a fast test.
    real_progress = stage_b_entry.Progress
    monkeypatch.setattr(stage_b_entry, "Progress", lambda name, total: real_progress(name, total, min_interval=0))
    w = _world_for(tmp_path, monkeypatch, tfr._frames(), tfr.PLAN, {eid: 6.0 for eid in tfr.IDS})
    assert _drive_to_refusal(w, tmp_path / "out") == "stage_b_stage_not_built"
    err = capsys.readouterr().err
    assert "stage B TWIN-P entry quarter 2024Q1 1/2 events=2" in err
    assert "stage B TWIN-P entry quarter 2025Q1 2/2 events=2" in err
    assert "[stage B TWIN-P entry events]" in err


# ---------------------------------------------------------------------------
# f. late failures: a typed refusal, no entry artifact, sources closed, no coverage
# ---------------------------------------------------------------------------


def test_a_second_quarter_chain_failure_is_typed_and_publishes_no_entry(tmp_path, monkeypatch, capsys):
    w = _world_for(tmp_path, monkeypatch, tfr._frames(), tfr.PLAN, {eid: 6.0 for eid in tfr.IDS}, fail_at=2)
    out = tmp_path / "out"
    err = _refusal(lambda: sbf._drive(w, out, w.f_pins))
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT" and err.problem.details["reason"] == "chain_unreadable"
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    assert w.closed == [True] and w.out_frames == []
    assert "entry coverage" not in capsys.readouterr().err


def test_a_missing_f_table_pin_is_table_absent_after_the_fill_inputs_publish(tmp_path, monkeypatch, capsys):
    plan = _plan(("E1", "AAA", ENTRY, EXIT))
    w = _world_for(tmp_path, monkeypatch, _chains([("AAA", ENTRY), ("AAA", EXIT)]), plan, {"E1": 6.0},
                   drop_pin="quotes/year=2024/month=02.parquet")
    out = tmp_path / "out"
    err = _refusal(lambda: sbf._drive(w, out, w.f_pins))
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT" and err.problem.details["reason"] == "table_absent"
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    assert w.closed == [True] and w.out_frames == []
    assert "entry coverage" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# g. resolution succeeds but a leg's F status is not ok: a counted non-trade with the status's reason
# ---------------------------------------------------------------------------


def _blank_rate_row(monkeypatch, ticker, obs):
    """Pins the rates tables with the ticker's obs_date row present but empty (both rate columns NaN), before the
    manifest and the A1b spec are built from them. The row exists, so the lookup does not fall back to an earlier row."""
    real = tfr._tables

    def tables(tmp_path, frames):
        root = real(tmp_path, frames)
        for path in sorted((root / "rates").rglob("*.parquet")):
            frame = pd.read_parquet(path)
            hit = (frame["ticker"] == ticker) & (frame["obs_date"] == pd.Timestamp(obs))
            if hit.any():
                frame.loc[hit, ["iRate5wk", "iRateLt"]] = np.nan
                frame.to_parquet(path, index=False)
        return root
    monkeypatch.setattr(tfr, "_tables", tables)


# The expected status comes from design 6.1 ("a leg that is not ok ... is a counted non-trade").
def test_an_empty_rate_row_at_entry_is_a_counted_f_rate_unknown_non_trade(tmp_path, monkeypatch):
    _blank_rate_row(monkeypatch, "AAA", ENTRY)
    plan = _plan(("E1", "AAA", ENTRY, EXIT))
    w = _world_for(tmp_path, monkeypatch, _chains([("AAA", ENTRY), ("AAA", EXIT)]), plan, {"E1": 6.0})
    assert _drive_to_refusal(w, tmp_path / "out") == "stage_b_stage_not_built"
    assert _statuses(w.out_frames[0]) == {"E1": ("non_trade", "f_rate_unknown")}
    row = w.out_frames[0].iloc[0]
    assert pd.isna(row["debit"]) and pd.isna(row["rel_spread"])


# The expected status comes from design 6.1 ("a leg that is not ok ... is a counted non-trade").
def test_an_entry_chain_without_vol_input_is_a_counted_f_no_fair_value_non_trade(tmp_path, monkeypatch):
    plan = _plan(("E1", "AAA", ENTRY, EXIT))
    frames = _chains([("AAA", ENTRY), ("AAA", EXIT)])
    # No iv on the entry chain: no row fits a smile, so every entry leg has no vol and no fair value (the ladder keeps
    # its valid bid and ask).
    frames[("AAA", pd.Timestamp(ENTRY))] = frames[("AAA", pd.Timestamp(ENTRY))].assign(iv=np.nan)
    w = _world_for(tmp_path, monkeypatch, frames, plan, {"E1": 6.0})
    assert _drive_to_refusal(w, tmp_path / "out") == "stage_b_stage_not_built"
    assert _statuses(w.out_frames[0]) == {"E1": ("non_trade", "f_no_fair_value")}
    row = w.out_frames[0].iloc[0]
    assert pd.isna(row["debit"]) and pd.isna(row["rel_spread"])


# ---------------------------------------------------------------------------
# h. the REAL forecast adapter: size_pnl_tables.tables builds the fetch; only its table reads, calendar and label
#    reads are fakes, and nothing in the adapter is stubbed
# ---------------------------------------------------------------------------
FORECAST_HASH = "tier4-manifest-entry-test"
MAIN = types.SimpleNamespace(snapshot_id="snap-1", table_versions={
    "tier4_forecasts": types.SimpleNamespace(manifest_hash=FORECAST_HASH)})
CRUSH = types.SimpleNamespace(snapshot_id="crush-1", table_versions={
    "iv_crush_targets": types.SimpleNamespace(manifest_hash="iv-crush-entry-test")})
FORECAST_COLS = ["ticker", "event_date", "pred_abs_move", "pred_iv_crush_30"]


def _real_fetch(plan, forecast_rows):
    """The .fetch of a real size_pnl_tables.tables namespace over the plan's events and the given tier4_forecasts rows
    (ticker, event_date, pred_abs_move, pred_iv_crush_30). The fake reads return whole tables and apply the batch
    filter they are handed, as a scan does per batch; the adapter's own filtering and checks run unchanged."""
    events = plan[["event_id", "ticker", "event_date", "session"]].assign(date_conflict=False,
                                                                          event_cluster_id=plan["event_id"])
    tables_by_name = {"earnings_events": events, "tier4_forecasts": pd.DataFrame(forecast_rows, columns=FORECAST_COLS)}

    def read(repository, snapshot, table_name, columns, *, batch_filter=None, key_filter=(), max_object_bytes=None):
        frame = tables_by_name[table_name][list(columns)]
        return frame if batch_filter is None else batch_filter(frame)

    def no_labels(*args, **kwargs):
        raise AssertionError("the production fetch reads no label rows")

    cal = types.SimpleNamespace(last_pre_print=lambda day, sess: day,
                                first_post_print=lambda day, sess: day + pd.Timedelta(days=3))
    admitted = readers.Admitted({"events": events[["event_id", "event_date"]], "excluded": {}})
    no_records = types.SimpleNamespace(fragment_records=lambda snapshot, table_name: ())
    ns = size_pnl_tables.tables(no_records, MAIN, admitted, crush_snapshot=CRUSH, max_object_bytes=1 << 20,
                                expected_hash=FORECAST_HASH, read=read, label_rows=no_labels,
                                calendar=lambda repository, snapshot, *, max_object_bytes: cal)
    return ns.fetch


def test_the_real_adapter_leaves_an_event_without_the_production_pair_undetermined_and_the_run_goes_on(
        tmp_path, monkeypatch):
    # The adapter requires the production forecast pair: P0's exp_pnl_sim cannot score without the crush forecast, and
    # size_pnl_pool.put_means returns None. So E3 (a move but a NaN crush forecast) and E4 (a NaN move) are excluded
    # like E2 (no tier4_forecasts row). The driver is not aborted by them.
    forecasts = [("AAA", "2024-02-06", 6.0, -12.0),  # E1: both forecasts
                 ("AAA", "2025-02-06", 6.0, np.nan),  # E3: move only
                 ("BBB", "2025-02-06", np.nan, -12.0)]  # E4: NaN move
    w = _world_for(tmp_path, monkeypatch, tfr._frames(), tfr.PLAN, {}, real_fetch=_real_fetch(tfr.PLAN, forecasts))
    assert _drive_to_refusal(w, tmp_path / "out") == "stage_b_stage_not_built"
    assert _statuses(w.out_frames[0]) == {
        "E1": ("entered", None), "E2": ("undetermined", "forecast_missing"),
        "E3": ("undetermined", "forecast_missing"), "E4": ("undetermined", "forecast_missing")}
    entered = w.out_frames[0].set_index("event_id").loc["E1"]
    assert float(entered["debit"]) == pytest.approx(EXPECTED_DEBIT, abs=1e-9)


def test_the_real_adapter_with_no_event_holding_a_pair_refuses_the_run_as_empty_population(
        tmp_path, monkeypatch, capsys):
    forecasts = [("AAA", "2025-02-06", 6.0, np.nan), ("BBB", "2025-02-06", np.nan, -12.0)]  # no pair for any event
    w = _world_for(tmp_path, monkeypatch, tfr._frames(), tfr.PLAN, {}, real_fetch=_real_fetch(tfr.PLAN, forecasts))
    out = tmp_path / "out"
    err = _refusal(lambda: sbf._drive(w, out, w.f_pins))
    assert err.code == "EXPERIMENT_IDENTITY_CONFLICT" and err.problem.details["reason"] == "empty_population"
    assert sorted(p.name for p in out.iterdir()) == [sbf.NAME, "stage_b_run_inputs.json"]
    assert w.closed == [True] and w.out_frames == []
    assert "entry coverage" not in capsys.readouterr().err
