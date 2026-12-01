"""W0b tier-4 out-of-sample check, parts 1-2: end-to-end on a tiny real snapshot through Repository, with a synthetic registry and stub fits.

Expected values are hand-written literals or arithmetic on fixture values, never computed by the module under test.
"""
import dataclasses
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from engine.models.training import common, iv_crush, size_model
from engine.v2.data.query import ARROW_TYPES
from engine.v2.data.repository import Repository
from experiments import tier4_oos_check as tier4
from experiments import tier4_oos_late as late
from experiments import tier4_oos_legacy as legacy
from experiments import tier4_oos_refit as refit
from tests.data_scan_support import catalog_and_store, commit_tables, contract_for, contract_ref_for, publish_and_inspect

TABLE, PANEL, EARN, DAILY = "tier4_forecasts", "feature_panel", "earnings_events", "daily_market"
PRODUCERS = ("pred_abs_move", "pred_iv_crush_30")
PROV = [f"{p}_{s}" for p in PRODUCERS for s in ("model_id", "fold_start")]
YEARS = range(2015, 2026)
STUB_IDS = {"pred_abs_move": "stub_size", "pred_iv_crush_30": "stub_crush"}
GARBAGE_IDS = {"pred_abs_move": "garbage_v0", "pred_iv_crush_30": "garbage_v0"}
CLEAN_CHECKS = {
    "pred_abs_move": {"rows": 11, "bad_fold_start": 0, "bad_model_id": 0, "cutoff_not_before_event": 0, "failed_years": []},
    "pred_iv_crush_30": {"rows": 11, "bad_fold_start": 0, "bad_model_id": 0, "cutoff_not_before_event": 0, "failed_years": []},
}
FEATURE_NAMES = sorted(set(size_model.FEATURES) | set(iv_crush.FEATURES))
SIZE_F = list(size_model.FEATURES)
BASE, ONE_DAY = pd.Timestamp("2014-06-02"), timedelta(days=1)


def _counts(bad_start, bad_model, cutoff, years):
    return {"rows": 11, "bad_fold_start": bad_start, "bad_model_id": bad_model, "cutoff_not_before_event": cutoff,
            "failed_years": years}


def _stub_registry():
    return [
        {"id": "stub_size", "role": "size", "champion": True, "strategy": "*", "features": list(size_model.FEATURES),
         "target": size_model.TARGET, "seed": 11},
        {"id": "decoy_size", "role": "size", "champion": False, "strategy": "*"},
        {"id": "stub_crush", "role": "iv_crush", "champion": True, "strategy": "*", "features": list(iv_crush.FEATURES),
         "target": iv_crush.TARGET, "seed": 12},
        {"id": "decoy_crush", "role": "iv_crush", "champion": False, "strategy": "*"},
    ]


class _Mean:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


@pytest.fixture(autouse=True)
def models(monkeypatch):
    """Transparent stubs: each fit predicts the mean of its labels and records (X, y, seed)."""
    calls = {"size": [], "crush": []}

    def stub(key):
        def fit(X, y, seed):
            calls[key].append((np.asarray(X), np.asarray(y), seed))
            return _Mean(float(np.mean(y)))
        return fit

    monkeypatch.setattr(size_model, "fit", stub("size"))
    monkeypatch.setattr(iv_crush, "fit", stub("crush"))
    return calls


@pytest.fixture(autouse=True)
def stub_registry(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"models": _stub_registry()}))
    monkeypatch.setattr(tier4.registry, "REGISTRY_PATH", str(path))
    return path


def _pred(k, n=600):
    """Stored forecasts after k earlier stored events (label: size 100, crush +50) on n base events (size 4, crush -10; default 600)."""
    return {"pred_abs_move": (n * 4.0 + 100.0 * k) / (n + k), "pred_iv_crush_30": (n * -10.0 + 50.0 * k) / (n + k)}


def _event(year):
    return ("LATE", "2016-03-01") if year == 2016 else (f"EVT{year}", f"{year}-03-01")


def _forecast(ticker, day, pred, fold_start, model_ids=STUB_IDS):
    row = {"ticker": ticker, "event_date": pd.Timestamp(day)}
    for p in PRODUCERS:
        row[p] = pred[p] if isinstance(pred, dict) else pred
        row[f"{p}_model_id"] = model_ids[p]
        row[f"{p}_fold_start"] = fold_start
    return row


def _clean_rows(over=None, edge=False, n=600):
    """One stored forecast per year 2015..2025 on that year's March 1 event; `over` maps year to field overrides; n is the base count for _pred."""
    rows = []
    for year in YEARS:
        ticker, day = _event(year)
        row = _forecast(ticker, day, _pred(year - 2015 + int(edge and year >= 2020), n), pd.Timestamp(f"{year}-03-01"))
        row.update((over or {}).get(year, {}))
        rows.append(row)
    if edge:
        rows.append(_forecast("EDGE", "2019-06-01", _pred(5, n), pd.Timestamp("2019-06-01")))
    return rows


def _dummy(column):
    physical = ARROW_TYPES.get(column.physical_type, pa.string())
    if pa.types.is_timestamp(physical) or pa.types.is_date(physical):
        return datetime(2000, 1, 1)
    if pa.types.is_boolean(physical):
        return False
    if pa.types.is_string(physical):
        return "x"
    return 0.0 if pa.types.is_floating(physical) else 0


def _complete(contract, row):
    """Every contract column: the given value, else null when nullable, else a type-correct dummy."""
    return {c.name: row.get(c.name, None if c.nullable else _dummy(c)) for c in contract.columns}


def _panel(ticker, day, abs_move, **over):
    base = {f: 1.0 for f in FEATURE_NAMES}
    base.update(ticker=ticker, date=day, n_prior=10, abs_move=abs_move, or_implied=5.0, or_rvol30=20.0, mcap_log=1.0)
    return base | over


def _earnings(ticker, day, session):
    return dict(event_id=f"{ticker}-{day:%Y-%m-%d}", ticker=ticker, event_date=day, year=day.year, session=session,
                session_src="orats", annc_tod=None, src_orats=True, src_oquants=True, src_nasdaq=False, src_yfinance=False,
                date_agree=True, date_conflict=False, updated_at=None, event_cluster_id=None, claim_count=None, reconciliation=None)


def _daily(ticker, day, iv30):
    return dict(ticker=ticker, date=day, year=day.year, spot=100.0, iv10=30.0, iv30=iv30, exern_iv10=29.0, exern_iv30=31.0,
                implied_move=5.0, implied_reconstructed=False, rvol30=28.0, skew=1.1, contango=0.5, fwd90_30=33.0,
                fexern90_30=34.0, iee=0.2, mcap_usd=1e9, mcap_log=20.7, mcap_asof=day, mcap_age_days=0.0,
                src_spot="orats", src_iv="orats", src_mcap="orats")


def _world(stored, *, extra_panel=(), edits=None, skip=(), post_nan=(), n_base=600, extra_events=(), extra_daily=()):
    """Base: n_base events in 2014 (BMO, pre 100 / post 90 => crush -10; size 4; default 600). Each in-check stored row: AMC, pre 100 / post 150
    => crush +50; size label 100. `edits` maps ticker to panel overrides; `skip` drops a ticker's earnings and daily rows;
    `post_nan` nulls a ticker's post-print iv30. `extra_events` / `extra_daily` are appended as given (default none)."""
    panel, events, daily = [], [], []
    for i in range(n_base):
        ticker = f"B{i:03d}"
        over = {"or_implied": 0.0, "dist_ema": -3.0, "dist_high": -7.0} if i == 0 else {}
        panel.append(_panel(ticker, BASE, 4.0, mcap_log=float(i), **over))
        events.append(_earnings(ticker, BASE, "BMO"))
        daily += [_daily(ticker, BASE - ONE_DAY, 100.0), _daily(ticker, BASE, np.nan if ticker in post_nan else 90.0)]
    for row in stored:
        day, ticker = row["event_date"], row["ticker"]
        if pd.isna(row["pred_abs_move"]) or not 2015 <= day.year <= 2025:
            continue
        panel.append(_panel(ticker, day, 100.0) | (edits or {}).get(ticker, {}))
        if ticker not in skip:
            events.append(_earnings(ticker, day, "AMC"))
            daily += [_daily(ticker, day, 100.0), _daily(ticker, day + ONE_DAY, np.nan if ticker in post_nan else 150.0)]
    return panel + list(extra_panel), events + list(extra_events), daily + list(extra_daily)


def _publish(store, name, rows, by_year):
    contract = contract_for(name)
    ref = contract_ref_for(contract)
    groups = {}
    for row in rows:
        groups.setdefault(str(row["year"]) if by_year else "all", []).append(_complete(contract, row))
    fragments = []
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda r: tuple(r[c] for c in contract.primary_key))
        fragments.append(publish_and_inspect(store, contract, ref, ordered, key))
    return contract, fragments


def _snapshot(tmp_path, rows, *, extra_panel=(), edits=None, skip=(), drop=(), post_nan=(), n_base=600, extra_events=(), extra_daily=()):
    conn, clock, store = catalog_and_store(tmp_path)
    panel, events, daily = _world(rows, extra_panel=extra_panel, edits=edits, skip=skip, post_nan=post_nan, n_base=n_base,
                                  extra_events=extra_events, extra_daily=extra_daily)
    data = {TABLE: (rows, False), PANEL: (panel, False), EARN: (events, True), DAILY: (daily, True)}
    built = {name: _publish(store, name, *data[name]) for name in data if name not in drop}
    snap = commit_tables(conn, clock, {n: frags for n, (_, frags) in built.items()},
                         {n: contract for n, (contract, _) in built.items()}, receipt_id="w0b", store=store)
    conn.close()
    return snap


def _argv(tmp_path, snap):
    return ["--catalog", str(tmp_path / "catalog.sqlite"), "--store-root", str(tmp_path / "store"),
            "--snapshot-id", snap.snapshot_id, "--out", str(tmp_path / "tier4_oos.json")]


def _receipt(tmp_path):
    return json.loads((tmp_path / "tier4_oos.json").read_text())


def _strip(fold):
    return {k: v for k, v in fold.items() if k not in ("max_abs_diff", "late_labels")}


def test_clean_run_passes(tmp_path, capsys, stub_registry):
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"pass {tmp_path / 'tier4_oos.json'}"
    for stage in ("inputs", "fold_rows", "v2_equality", "refit"):
        assert f"[tier4_oos] stage {stage} start" in captured.err
        assert f"[tier4_oos] stage {stage} end" in captured.err
    assert "producers done 2/2" in captured.err
    assert "folds done 22/22" in captured.err
    assert "all stages passed" in captured.err
    doc = _receipt(tmp_path)
    assert doc["status"] == "pass" and doc["failure"] is None
    assert "stages_not_run" not in doc and doc["schema"] == "tier4_oos.v2"
    assert doc["v2_equality"] == {"status": "not_needed"} and doc["inputs"]["legacy_tier4"] is None
    assert doc["years"] == [2015, 2025]
    assert doc["row_checks"] == CLEAN_CHECKS
    assert doc["inputs"]["snapshot_id"] == snap.snapshot_id
    assert doc["inputs"]["table_manifest_hashes"] == {n: snap.table_versions[n].manifest_hash for n in (TABLE, PANEL, EARN, DAILY)}
    assert doc["inputs"]["registry_sha256"] == hashlib.sha256(stub_registry.read_bytes()).hexdigest()
    assert doc["inputs"]["champions"] == STUB_IDS
    assert doc["inputs"]["table_rows"] == 11
    assert doc["inputs"]["refit_rows"] == {PANEL: 611, EARN: 611, DAILY: 1222}
    shas = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (size_model, iv_crush, common, tier4, refit, late, legacy)}
    assert doc["inputs"]["module_sha256"] == shas
    for p in PRODUCERS:
        assert (doc["refit"][p]["rows"], doc["refit"][p]["mismatches"], doc["refit"][p]["failed_years"]) == (11, 0, [])
        assert len(doc["refit"][p]["folds"]) == 11


def test_refit_fold_records_and_seeds(tmp_path, models):
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 0
    size = _receipt(tmp_path)["refit"]["pred_abs_move"]["folds"]
    assert _strip(size[0]) == {"fold_start": "2015-03-01", "rows": 1, "train_rows": 600, "latest_train_date": "2014-06-02",
                               "no_features": 0, "mismatches": 0}
    assert _strip(size[1]) == {"fold_start": "2016-03-01", "rows": 1, "train_rows": 601, "latest_train_date": "2015-03-01",
                               "no_features": 0, "mismatches": 0}
    assert size[0]["max_abs_diff"] == pytest.approx(0.0, abs=1e-9)
    crush = _receipt(tmp_path)["refit"]["pred_iv_crush_30"]["folds"]
    assert _strip(crush[1]) == {"fold_start": "2016-03-01", "rows": 1, "train_rows": 601, "latest_train_date": "2015-03-01",
                                "no_features": 0, "mismatches": 0}
    assert models["size"][0][2] == 11 and models["size"][1][2] == 11
    assert models["crush"][0][2] == 12 and models["crush"][1][2] == 12
    X, y, _ = models["size"][1]
    assert X.shape == (601, len(SIZE_F)) and y[-1] == 100.0


def test_training_excludes_rows_dated_on_the_fold_start(tmp_path, models):
    extra = [_panel("ON17", pd.Timestamp("2017-03-01"), 40.0)]
    snap = _snapshot(tmp_path, _clean_rows(), extra_panel=extra)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert doc["failure"]["reason"] == "refit_mismatch"
    fold = doc["refit"]["pred_abs_move"]["folds"][2]
    assert _strip(fold) == {"fold_start": "2017-03-01", "rows": 1, "train_rows": 602, "latest_train_date": "2016-03-01",
                            "no_features": 0, "mismatches": 0}
    y = models["size"][2][1]
    assert 40.0 not in y
    assert y.mean() == pytest.approx((600 * 4.0 + 2 * 100.0) / 602)


@pytest.mark.parametrize("delta, code", [(2e-6, 1), (5e-7, 0)], ids=["2e-6_mismatch", "5e-7_clean"])
def test_small_offsets_on_two_producers(tmp_path, delta, code):
    over = {2018: {"pred_abs_move": _pred(3)["pred_abs_move"] + delta},
            2021: {"pred_iv_crush_30": _pred(6)["pred_iv_crush_30"] + delta}}
    snap = _snapshot(tmp_path, _clean_rows(over))
    assert tier4.main(_argv(tmp_path, snap)) == code
    doc = _receipt(tmp_path)
    if code == 1:
        assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("refit", "refit_mismatch")
        assert json.loads(doc["failure"]["detail"]) == {"pred_abs_move": [2018], "pred_iv_crush_30": [2021]}
    for p in PRODUCERS:
        assert len(doc["refit"][p]["folds"]) == 11
        assert doc["refit"][p]["mismatches"] == (1 if code == 1 else 0)


def test_positive_max_abs_diff_is_recorded(tmp_path):
    over = {2018: {"pred_abs_move": _pred(3)["pred_abs_move"] + 0.25}}
    snap = _snapshot(tmp_path, _clean_rows(over))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    fold = doc["refit"]["pred_abs_move"]["folds"][3]
    assert fold["fold_start"] == "2018-03-01"
    assert fold["mismatches"] == 1
    assert fold["max_abs_diff"] == pytest.approx(0.25)


def test_nan_panel_features_are_no_features_mismatch(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows(), edits={"EVT2025": {"mcap_log": np.nan}})
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("refit", "refit_mismatch")
    assert json.loads(doc["failure"]["detail"]) == {"pred_abs_move": [2025], "pred_iv_crush_30": [2025]}
    for p in PRODUCERS:
        last = doc["refit"][p]["folds"][-1]
        assert (last["no_features"], last["mismatches"], last["max_abs_diff"]) == (1, 1, None)


def test_missing_size_label_is_not_a_no_features_row(tmp_path):
    # The stored event's abs_move is missing, features complete: the row stays scorable, its label is simply not trained on.
    # 2025 is the last fold, so no later fold sees the missing label. Expected: 610 training rows (600 base + 2015-2024).
    snap = _snapshot(tmp_path, _clean_rows(), edits={"EVT2025": {"abs_move": np.nan}})
    assert tier4.main(_argv(tmp_path, snap)) == 0
    doc = _receipt(tmp_path)
    last = doc["refit"]["pred_abs_move"]["folds"][-1]
    assert _strip(last) == {"fold_start": "2025-03-01", "rows": 1, "train_rows": 610, "latest_train_date": "2024-03-01",
                            "no_features": 0, "mismatches": 0}
    assert last["max_abs_diff"] == pytest.approx(0.0, abs=1e-9)


def test_missing_daily_pair_is_crush_no_features(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows(), skip={"EVT2025"})
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert json.loads(doc["failure"]["detail"]) == {"pred_abs_move": [], "pred_iv_crush_30": [2025]}
    assert doc["refit"]["pred_abs_move"]["folds"][-1]["mismatches"] == 0
    last = doc["refit"]["pred_iv_crush_30"]["folds"][-1]
    assert (last["no_features"], last["mismatches"]) == (1, 1)


def test_crush_pair_without_post_label_is_not_no_features(tmp_path):
    # The 2025 pair exists but its post-print iv30 is NaN, so the crush target is NaN. The row stays scorable.
    # 2025 is the last fold, so no later fold sees the missing label. Expected: 610 training rows (600 base + 2015-2024).
    snap = _snapshot(tmp_path, _clean_rows(), post_nan={"EVT2025"})
    assert tier4.main(_argv(tmp_path, snap)) == 0
    doc = _receipt(tmp_path)
    last = doc["refit"]["pred_iv_crush_30"]["folds"][-1]
    assert _strip(last) == {"fold_start": "2025-03-01", "rows": 1, "train_rows": 610, "latest_train_date": "2024-03-01",
                            "no_features": 0, "mismatches": 0}
    assert doc["refit"]["pred_iv_crush_30"]["failed_years"] == []


def test_training_era_nan_size_label_is_excluded_not_mismatch(tmp_path, models):
    # A 2014 panel row with no stored forecast and NaN abs_move: features complete, so it is scorable but untrainable.
    extra = [_panel("NAN14", BASE, np.nan)]
    snap = _snapshot(tmp_path, _clean_rows(), extra_panel=extra)
    assert tier4.main(_argv(tmp_path, snap)) == 0
    first = _receipt(tmp_path)["refit"]["pred_abs_move"]["folds"][0]
    assert _strip(first) == {"fold_start": "2015-03-01", "rows": 1, "train_rows": 600, "latest_train_date": "2014-06-02",
                             "no_features": 0, "mismatches": 0}
    assert all(not np.isnan(y).any() for _, y, _ in models["size"])
    assert len(models["size"][0][1]) == 600


def test_base_nan_crush_label_drops_from_crush_training_only(tmp_path, models):
    # B005's post-print iv30 is NaN, so its crush label is NaN: 599 crush-trainable base rows, 600 size-trainable.
    # Later crush folds shift (their hand means no longer match the stored values), so only the 2015 fold and the y arrays are asserted here.
    snap = _snapshot(tmp_path, _clean_rows(), post_nan={"B005"})
    tier4.main(_argv(tmp_path, snap))
    doc = _receipt(tmp_path)
    crush_first = doc["refit"]["pred_iv_crush_30"]["folds"][0]
    assert _strip(crush_first) == {"fold_start": "2015-03-01", "rows": 1, "train_rows": 599, "latest_train_date": "2014-06-02",
                                   "no_features": 0, "mismatches": 0}
    size_first = doc["refit"]["pred_abs_move"]["folds"][0]
    assert _strip(size_first) == {"fold_start": "2015-03-01", "rows": 1, "train_rows": 600, "latest_train_date": "2014-06-02",
                                  "no_features": 0, "mismatches": 0}
    assert doc["refit"]["pred_abs_move"]["mismatches"] == 0
    assert all(not np.isnan(y).any() for _, y, _ in models["crush"])
    assert len(models["crush"][0][1]) == 599
    assert all(not np.isnan(y).any() for _, y, _ in models["size"])


def test_size_short_history_is_no_features_and_leaves_crush_alone(tmp_path):
    # size.prepare drops n_prior < 4, so the 2025 size row is not scorable. crush FEATURES include n_prior, but 3 is finite, so it stays scorable.
    snap = _snapshot(tmp_path, _clean_rows(), edits={"EVT2025": {"n_prior": 3}})
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("refit", "refit_mismatch")
    assert json.loads(doc["failure"]["detail"]) == {"pred_abs_move": [2025], "pred_iv_crush_30": []}
    size_last = doc["refit"]["pred_abs_move"]["folds"][-1]
    assert (size_last["rows"], size_last["no_features"], size_last["mismatches"]) == (1, 1, 1)
    crush_last = doc["refit"]["pred_iv_crush_30"]["folds"][-1]
    assert (crush_last["no_features"], crush_last["mismatches"]) == (0, 0)


def test_size_label_over_bounds_is_excluded_from_training(tmp_path, models):
    # BIG's abs_move 500 exceeds the size BOUNDS of 200 and LOW's -1 falls below them, so prepare nulls both targets and the 2015 fold trains on 600 rows only.
    extra = [_panel("BIG", BASE, 500.0), _panel("LOW", BASE, -1.0)]
    snap = _snapshot(tmp_path, _clean_rows(), extra_panel=extra)
    assert tier4.main(_argv(tmp_path, snap)) == 0
    first = _receipt(tmp_path)["refit"]["pred_abs_move"]["folds"][0]
    assert _strip(first) == {"fold_start": "2015-03-01", "rows": 1, "train_rows": 600, "latest_train_date": "2014-06-02",
                             "no_features": 0, "mismatches": 0}
    assert all(500.0 not in y for _, y, _ in models["size"])
    assert all(-1.0 not in y for _, y, _ in models["size"])
    first_y = models["size"][0][1]
    assert len(first_y) == 600 and (first_y == 4.0).all()


def test_fewer_than_min_rows_is_mismatch_without_fit(tmp_path, monkeypatch, models):
    monkeypatch.setattr(refit, "MIN_TRAIN_ROWS", 601)
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert doc["failure"]["reason"] == "refit_mismatch"
    for p in PRODUCERS:
        first = doc["refit"][p]["folds"][0]
        assert _strip(first) == {"fold_start": "2015-03-01", "rows": 1, "train_rows": 600, "latest_train_date": "2014-06-02",
                                 "no_features": 0, "mismatches": 1}
        assert first["max_abs_diff"] is None
        # Under the floor but still counted: its only training rows print in June 2014, long before the 2015-03-01 entry close.
        assert first["late_labels"] == {"late_train_rows_min": 0, "late_train_rows_max": 0, "late_events_min": 0, "late_events_max": 0,
                                        "events": 1, "events_unknown_session": 0, "events_no_entry_close": 0}
        assert len(doc["refit"][p]["folds"]) == 11 and doc["refit"][p]["failed_years"] == [2015]
    assert len(models["size"]) == 10 and len(models["crush"]) == 10


def test_multi_row_fold_aggregates(tmp_path):
    # TWO shares EVT2025's March 2025 fold; both stored size forecasts sit above the correct fold prediction (_pred(10): 10 earlier events).
    over = {2025: {"pred_abs_move": _pred(10)["pred_abs_move"] + 0.25}}
    two = _forecast("TWO", "2025-03-03", {"pred_abs_move": _pred(10)["pred_abs_move"] + 0.5, "pred_iv_crush_30": _pred(10)["pred_iv_crush_30"]},
                    pd.Timestamp("2025-03-01"))
    snap = _snapshot(tmp_path, _clean_rows(over) + [two])
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    size, crush = doc["refit"]["pred_abs_move"], doc["refit"]["pred_iv_crush_30"]
    last = size["folds"][-1]
    assert _strip(last) == {"fold_start": "2025-03-01", "rows": 2, "train_rows": 610, "latest_train_date": "2024-03-01",
                            "no_features": 0, "mismatches": 2}
    assert last["max_abs_diff"] == pytest.approx(0.5)
    assert (size["rows"], size["mismatches"], size["failed_years"]) == (12, 2, [2025])
    crush_last = crush["folds"][-1]
    assert (crush_last["rows"], crush_last["no_features"], crush_last["mismatches"]) == (2, 0, 0)


@pytest.mark.parametrize("n_base, code, mismatches, failed", [(500, 0, 0, []), (499, 1, 1, [2015])],
                         ids=["500_base_fits", "499_base_skips"])
def test_default_min_train_rows_floor(tmp_path, n_base, code, mismatches, failed):
    # Default floor (no monkeypatch). At 499 base rows the 2015 fold has too few rows to fit, so its stored value is a mismatch;
    # the 2016 fold then has 500 training rows (499 base + EVT2015) and fits cleanly.
    snap = _snapshot(tmp_path, _clean_rows(n=n_base), n_base=n_base)
    assert tier4.main(_argv(tmp_path, snap)) == code
    doc = _receipt(tmp_path)
    for p in PRODUCERS:
        first, second = doc["refit"][p]["folds"][0], doc["refit"][p]["folds"][1]
        assert _strip(first) == {"fold_start": "2015-03-01", "rows": 1, "train_rows": n_base, "latest_train_date": "2014-06-02",
                                 "no_features": 0, "mismatches": mismatches}
        assert _strip(second) == {"fold_start": "2016-03-01", "rows": 1, "train_rows": n_base + 1, "latest_train_date": "2015-03-01",
                                  "no_features": 0, "mismatches": 0}
        assert doc["refit"][p]["failed_years"] == failed


def test_exactly_min_train_rows_is_fitted(tmp_path, monkeypatch, models):
    monkeypatch.setattr(refit, "MIN_TRAIN_ROWS", 600)
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 0
    doc = _receipt(tmp_path)
    first = doc["refit"]["pred_abs_move"]["folds"][0]
    assert _strip(first) == {"fold_start": "2015-03-01", "rows": 1, "train_rows": 600, "latest_train_date": "2014-06-02",
                             "no_features": 0, "mismatches": 0}
    assert models["size"][0][0].shape == (600, len(SIZE_F))
    assert len(models["size"]) == 11 and len(models["crush"]) == 11
    assert doc["refit"]["pred_abs_move"]["failed_years"] == [] and doc["refit"]["pred_iv_crush_30"]["failed_years"] == []


def test_nan_prediction_is_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(size_model, "fit", lambda X, y, seed: _Mean(np.nan))
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    size = doc["refit"]["pred_abs_move"]
    assert size["failed_years"] == list(YEARS) and size["mismatches"] == 11
    assert all(f["max_abs_diff"] is None for f in size["folds"])
    assert doc["refit"]["pred_iv_crush_30"]["failed_years"] == []
    assert json.loads(doc["failure"]["detail"]) == {"pred_abs_move": list(YEARS), "pred_iv_crush_30": []}


def test_champion_feature_drift_refused_at_inputs(tmp_path, stub_registry):
    registry = _stub_registry()
    registry[0]["features"] = registry[0]["features"][:-1]
    stub_registry.write_text(json.dumps({"models": registry}))
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "champion_mismatch")
    assert doc["row_checks"] is None and doc["refit"] is None


def test_champion_target_drift_refused_at_inputs(tmp_path, stub_registry):
    registry = _stub_registry()
    registry[0]["target"] = "other"
    stub_registry.write_text(json.dumps({"models": registry}))
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "champion_mismatch")
    assert doc["row_checks"] is None and doc["refit"] is None


def test_missing_refit_table_refused_at_inputs(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows(), drop=(DAILY,))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"], doc["failure"]["detail"]) == ("inputs", "table_missing", DAILY)
    assert doc["inputs"]["refit_rows"] is None
    assert doc["row_checks"] is None and doc["refit"] is None


def test_refit_table_over_cap_refused_before_any_read(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setitem(refit.CAPS, DAILY, 10)

    def must_not_read(*args, **kwargs):
        raise AssertionError("refit table read before the cap check")

    monkeypatch.setattr(refit, "_scan_interval", must_not_read)
    monkeypatch.setattr(refit, "read_table", must_not_read)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"], doc["failure"]["detail"]) == (
        "inputs", "table_too_large", "1222 manifest rows exceed 10")
    assert doc["inputs"]["refit_rows"] is None


def test_dropped_feature_panel_row_is_incomplete_read(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    real = refit._scan_interval

    def drop_last(*args, **kwargs):
        frame = pd.concat(real(*args, **kwargs), ignore_index=True)
        return [frame.iloc[:-1]]

    monkeypatch.setattr(refit, "_scan_interval", drop_last)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "incomplete_read")
    assert doc["failure"]["detail"] == "feature_panel: read 610 of 611 manifest rows"
    assert doc["inputs"]["refit_rows"] == {}
    assert doc["row_checks"] is None and doc["refit"] is None


def test_dropped_earnings_row_is_incomplete_read(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    real = refit.read_table

    def drop_last_earnings(repo, snapshot, name, *args, **kwargs):
        frame = real(repo, snapshot, name, *args, **kwargs)
        return frame.iloc[:-1] if name == EARN else frame

    monkeypatch.setattr(refit, "read_table", drop_last_earnings)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "incomplete_read")
    assert doc["failure"]["detail"] == "earnings_events: read 610 of 611 manifest rows"
    assert doc["inputs"]["refit_rows"] == {PANEL: 611}
    assert doc["row_checks"] is None and doc["refit"] is None


def test_fold_rows_failure_stops_before_refit(tmp_path, models):
    snap = _snapshot(tmp_path, _clean_rows({2017: {"pred_abs_move_fold_start": pd.Timestamp("2017-01-01")}}))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("fold_rows", "fold_row_mismatch")
    assert doc["refit"] is None
    assert models["size"] == [] and models["crush"] == []


def test_panel_rows_reach_fit_in_ticker_date_order(tmp_path, monkeypatch, models):
    real = refit._scan_interval

    def reversed_scan(*args, **kwargs):
        return [pd.concat(real(*args, **kwargs), ignore_index=True).iloc[::-1]]

    monkeypatch.setattr(refit, "_scan_interval", reversed_scan)
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 0
    X = models["size"][0][0]
    assert np.array_equal(X[:, SIZE_F.index("mcap_log")], np.arange(600.0))


def test_derived_features_in_fit_inputs(tmp_path, models):
    snap = _snapshot(tmp_path, _clean_rows())
    assert tier4.main(_argv(tmp_path, snap)) == 0
    crush_F = list(iv_crush.FEATURES)

    def cell(X, features, mcap, column):
        # Row located by mcap_log (= i in _world); column located by the model's FEATURES index.
        return X[X[:, features.index("mcap_log")] == mcap, features.index(column)][0]

    # B000: or_implied 0, dist_ema -3, dist_high -7. B001: the _panel defaults (or_implied 5, dist_ema 1, dist_high 1).
    size_X, crush_X = models["size"][0][0], models["crush"][0][0]
    assert cell(size_X, SIZE_F, 0.0, "mcap_log") == 0.0
    assert cell(size_X, SIZE_F, 0.0, "has_implied_quote") == 0.0
    assert cell(size_X, SIZE_F, 0.0, "dist_ema") == -3.0
    assert cell(size_X, SIZE_F, 0.0, "abs_dist_ema") == 3.0
    assert cell(size_X, SIZE_F, 1.0, "has_implied_quote") == 1.0
    assert cell(size_X, SIZE_F, 1.0, "abs_dist_ema") == 1.0
    assert cell(crush_X, crush_F, 0.0, "has_implied_quote") == 0.0
    assert cell(crush_X, crush_F, 0.0, "abs_dist_ema") == 3.0
    assert cell(crush_X, crush_F, 0.0, "abs_dist_high") == 7.0
    assert cell(crush_X, crush_F, 1.0, "has_implied_quote") == 1.0
    assert cell(crush_X, crush_F, 1.0, "abs_dist_ema") == 1.0
    assert cell(crush_X, crush_F, 1.0, "abs_dist_high") == 1.0


def test_cutoff_equal_to_event_on_first_day_is_clean(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows(edge=True))
    assert tier4.main(_argv(tmp_path, snap)) == 0
    doc = _receipt(tmp_path)
    clean = {"rows": 12, "bad_fold_start": 0, "bad_model_id": 0, "cutoff_not_before_event": 0, "failed_years": []}
    assert doc["row_checks"] == {"pred_abs_move": clean, "pred_iv_crush_30": clean}
    # Folds ascend: 2015-03, 2016-03, 2017-03, 2018-03, 2019-03, then 2019-06 (the EDGE event on the 1st).
    assert _strip(doc["refit"]["pred_abs_move"]["folds"][5]) == {
        "fold_start": "2019-06-01", "rows": 1, "train_rows": 605, "latest_train_date": "2019-03-01", "no_features": 0, "mismatches": 0}


def test_rows_outside_the_check_are_not_counted(tmp_path):
    rows = _clean_rows() + [
        _forecast("FUT", "2026-03-01", 5.0, pd.Timestamp("2001-01-01"), GARBAGE_IDS),
        _forecast("NUL", "2020-06-01", np.nan, pd.Timestamp("2001-01-01"), GARBAGE_IDS),
    ]
    snap = _snapshot(tmp_path, rows)
    assert tier4.main(_argv(tmp_path, snap)) == 0
    assert _receipt(tmp_path)["row_checks"] == CLEAN_CHECKS


def test_provenance_mismatch_stops_at_fold_rows(tmp_path):
    over = {2017: {"pred_abs_move_fold_start": pd.Timestamp("2017-01-01")}}
    snap = _snapshot(tmp_path, _clean_rows(over))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("fold_rows", "fold_row_mismatch")
    assert doc["row_checks"] == {"pred_abs_move": _counts(1, 0, 0, [2017]), "pred_iv_crush_30": _counts(0, 0, 0, [])}


@pytest.mark.parametrize("over, expected", [
    ({2017: {"pred_abs_move_fold_start": None}},
     {"pred_abs_move": _counts(1, 0, 1, [2017]), "pred_iv_crush_30": _counts(0, 0, 0, [])}),
    ({2017: {"pred_abs_move_model_id": "other_v9"}},
     {"pred_abs_move": _counts(0, 1, 0, [2017]), "pred_iv_crush_30": _counts(0, 0, 0, [])}),
    ({2015: {"pred_iv_crush_30_fold_start": pd.Timestamp("2015-04-01")}},
     {"pred_abs_move": _counts(0, 0, 0, []), "pred_iv_crush_30": _counts(1, 0, 1, [2015])}),
    ({2018: {"pred_abs_move_fold_start": pd.Timestamp("2018-04-01")},
      2022: {"pred_abs_move_fold_start": pd.Timestamp("2023-01-01")}},
     {"pred_abs_move": _counts(2, 0, 2, [2018, 2022]), "pred_iv_crush_30": _counts(0, 0, 0, [])}),
], ids=["null_fold_start", "wrong_model_id", "bad_2015_row", "lookahead_two_years"])
def test_more_provenance_mismatches_stop_at_fold_rows(tmp_path, over, expected):
    snap = _snapshot(tmp_path, _clean_rows(over))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("fold_rows", "fold_row_mismatch")
    assert doc["row_checks"] == expected
    assert json.loads(doc["failure"]["detail"]) == expected


def test_dropped_row_is_incomplete_read(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    real = tier4._scan_interval

    def drop_last(*args, **kwargs):
        frame = pd.concat(real(*args, **kwargs), ignore_index=True)
        return [frame.iloc[:-1]]

    monkeypatch.setattr(tier4, "_scan_interval", drop_last)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "incomplete_read")
    assert doc["failure"]["detail"] == "read 10 of 11 manifest rows"
    assert doc["inputs"]["table_rows"] is None
    assert doc["row_checks"] is None


def test_contract_without_provenance_columns_refuses_at_inputs(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    real = Repository.table_contract

    def narrowed(self, snapshot, table):
        contract = real(self, snapshot, table)
        return dataclasses.replace(contract, columns=tuple(c for c in contract.columns if c.name not in PROV))

    monkeypatch.setattr(Repository, "table_contract", narrowed)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "column_missing")
    assert json.loads(doc["failure"]["detail"]) == PROV
    assert doc["row_checks"] is None


def test_refit_column_missing_refused_at_inputs(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    real = Repository.table_contract

    def narrowed(self, snapshot, table):
        contract = real(self, snapshot, table)
        if table != DAILY:
            return contract
        return dataclasses.replace(contract, columns=tuple(c for c in contract.columns if c.name != "iv10"))

    monkeypatch.setattr(Repository, "table_contract", narrowed)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"], doc["failure"]["detail"]) == ("inputs", "column_missing", '["iv10"]')
    assert doc["row_checks"] is None and doc["refit"] is None


def test_refit_duplicate_panel_key_refused_at_inputs(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    real = refit._scan_interval

    def repeat_second_over_first(*args, **kwargs):
        frame = pd.concat(real(*args, **kwargs), ignore_index=True)
        return [pd.concat([frame.iloc[[1]], frame.iloc[1:]], ignore_index=True)]

    monkeypatch.setattr(refit, "_scan_interval", repeat_second_over_first)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"], doc["failure"]["detail"]) == (
        "inputs", "duplicate_keys", "a feature_panel key repeats")
    assert doc["row_checks"] is None and doc["refit"] is None


def test_refit_object_cap_refused_at_inputs(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setattr(refit, "MAX_OBJECT_BYTES", 10)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "RESULT_LIMIT_EXCEEDED")
    assert doc["row_checks"] is None and doc["refit"] is None


def test_empty_year_is_refused_at_inputs(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows({2020: {"pred_abs_move": np.nan}}))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "empty_year")
    assert doc["row_checks"] is None


def test_two_champions_for_one_role_refused_at_inputs(tmp_path, stub_registry):
    snap = _snapshot(tmp_path, _clean_rows())
    extra = {"id": "extra_size", "role": "size", "champion": True, "strategy": "*"}
    stub_registry.write_text(json.dumps({"models": _stub_registry() + [extra]}))
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "champion_missing")


def test_stage_exception_writes_fail_receipt_and_no_temp_file(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())

    def boom(t4, champions, rec):
        raise RuntimeError("boom")

    monkeypatch.setattr(tier4, "_fold_rows", boom)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"], doc["failure"]["detail"]) == ("fold_rows", "RuntimeError", "boom")
    assert not any(p.suffix == ".tmp" for p in tmp_path.iterdir())


def test_existing_out_is_refused_and_untouched(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows())
    out = tmp_path / "tier4_oos.json"
    out.write_bytes(b"sentinel")
    assert tier4.main(_argv(tmp_path, snap)) == 2
    assert out.read_bytes() == b"sentinel"


def test_missing_out_directory_is_refused(tmp_path):
    snap = _snapshot(tmp_path, _clean_rows())
    argv = _argv(tmp_path, snap)
    argv[argv.index("--out") + 1] = str(tmp_path / "missing" / "tier4_oos.json")
    assert tier4.main(argv) == 2
    assert not (tmp_path / "missing").exists()


def test_publish_failure_leaves_nothing(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())

    def boom(src, dst):
        raise OSError("link refused")

    monkeypatch.setattr(tier4.os, "link", boom)
    with pytest.raises(OSError):
        tier4.main(_argv(tmp_path, snap))
    assert not (tmp_path / "tier4_oos.json").exists()
    assert not any(p.suffix == ".tmp" for p in tmp_path.iterdir())


def test_registry_over_cap_refused_at_inputs(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setattr(tier4, "MAX_REGISTRY_BYTES", 10)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "SIZE_LIMIT")
    assert doc["inputs"]["registry_sha256"] is None
    assert doc["row_checks"] is None


def test_module_source_over_cap_refused_at_inputs(tmp_path, monkeypatch, models):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setattr(tier4, "MAX_SOURCE_BYTES", 10)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "SIZE_LIMIT")
    assert doc["inputs"]["module_sha256"] is None
    assert doc["row_checks"] is None and doc["refit"] is None
    assert models["size"] == [] and models["crush"] == []


def test_producer_fold_months_are_its_own_event_months(tmp_path, capsys):
    extra = _forecast("ONE", "2020-07-01", {"pred_abs_move": 4.5, "pred_iv_crush_30": np.nan}, pd.Timestamp("2020-07-01"))
    snap = _snapshot(tmp_path, _clean_rows() + [extra])
    # Exit 1, by hand. ONE's own size fold (2020-07) trains on 606 rows, mean (2400 + 600) / 606 = 4.9505, against stored 4.5: mismatch.
    # ONE's size label (100) and crush label (pre 100 / post 150 => +50) enter every later fold, so each later stored clean value
    # (built on 2015-2020 only) mismatches: size 2021-2025, crush 2021-2025. Crush has no 2020-07 fold (its stored value is NaN).
    assert tier4.main(_argv(tmp_path, snap)) == 1
    assert "folds done 23/23" in capsys.readouterr().err
    doc = _receipt(tmp_path)
    size, crush = doc["refit"]["pred_abs_move"]["folds"], doc["refit"]["pred_iv_crush_30"]["folds"]
    assert len(size) == 12
    assert [f["rows"] for f in size if f["fold_start"] == "2020-07-01"] == [1]
    assert len(crush) == 11
    assert all(f["fold_start"] != "2020-07-01" for f in crush)
    assert doc["refit"]["pred_abs_move"]["failed_years"] == [2020, 2021, 2022, 2023, 2024, 2025]
    assert doc["refit"]["pred_iv_crush_30"]["failed_years"] == [2021, 2022, 2023, 2024, 2025]
    assert json.loads(doc["failure"]["detail"]) == {
        "pred_abs_move": [2020, 2021, 2022, 2023, 2024, 2025], "pred_iv_crush_30": [2021, 2022, 2023, 2024, 2025]}


def test_row_budget_refused_before_scan(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())

    def must_not_scan(*args, **kwargs):
        raise AssertionError("scan must not run")

    monkeypatch.setattr(tier4, "MAX_TABLE_ROWS", 10)
    monkeypatch.setattr(tier4, "_scan_interval", must_not_scan)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "table_too_large")
    assert doc["failure"]["detail"] == "11 manifest rows exceed 10"
    assert doc["inputs"]["table_rows"] is None
    assert doc["row_checks"] is None


def test_row_budget_at_cap_is_clean(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setattr(tier4, "MAX_TABLE_ROWS", 11)
    assert tier4.main(_argv(tmp_path, snap)) == 0


def test_object_cap_refused_through_repository(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, _clean_rows())
    monkeypatch.setattr(tier4, "MAX_OBJECT_BYTES", 10)
    assert tier4.main(_argv(tmp_path, snap)) == 1
    doc = _receipt(tmp_path)
    assert (doc["failure"]["stage"], doc["failure"]["reason"]) == ("inputs", "RESULT_LIMIT_EXCEEDED")
    assert doc["row_checks"] is None
