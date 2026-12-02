"""Tier-4 out-of-sample refit, part 2 of W0b: refits each champion per fold on rows dated strictly before fold_start, then compares stored forecasts.
Each fold trains only on rows dated before fold_start <= event date. Late-printing labels are counted as a caveat (tier4_oos_late), never a failure.
Imported by tier4_oos_check and tier4_oos_legacy."""
import json, sys, time

import numpy as np
import pandas as pd

from engine.models.training import iv_crush, size_model
from engine.models.training.common import SEED
from engine.v2.contracts.data import TimeInterval
from engine.v2.research._pricing import TradingCalendar
from engine.v2.research._scan import _scan_interval, read_table
from experiments.tier4_oos_late import bounds, by_year, crush_labels, fold_counts

YEARS, MIN_TRAIN_ROWS, TOLERANCE, MAX_OBJECT_BYTES = (2015, 2025), 500, 1e-6, 512 << 20
MODULES = {"pred_abs_move": size_model, "pred_iv_crush_30": iv_crush}
CAPS = {"feature_panel": 2_000_000, "earnings_events": 2_000_000, "daily_market": 40_000_000}
DERIVED = {"abs_dist_high", "abs_dist_ema", "has_implied_quote"}
PANEL = list(dict.fromkeys(["ticker", "date", "n_prior", "abs_move", *(f for m in MODULES.values() for f in m.FEATURES if f not in DERIVED)]))
COLUMNS = {"feature_panel": PANEL, "earnings_events": ["ticker", "event_date", "session"],
           "daily_market": ["ticker", "date", "iv10", "iv30", "exern_iv10", "exern_iv30"]}
WINDOW = TimeInterval(column="date", start_inclusive="1900-01-01", end_exclusive="2100-01-01")


class Failed(Exception):
    pass


def _log(msg):
    print(f"[tier4_oos] {msg}", file=sys.stderr)


def load_refit(repo, snap, rows, inputs):
    """Champion and snapshot checks, then the three reads. Returns (champion rows, panel, events, daily)."""
    for p, module in MODULES.items():
        row = rows[p]
        if tuple(row.get("features") or ()) != tuple(module.FEATURES) or row.get("target") != module.TARGET:
            raise Failed("champion_mismatch", f"{row.get('role')}: features or target differ from {module.__name__}")
    checked = {}
    for name, cols in COLUMNS.items():
        if name not in snap.table_versions:
            raise Failed("table_missing", name)
        contract = repo.table_contract(snap, name)
        if absent := [c for c in cols if c not in {x.name for x in contract.columns}]:
            raise Failed("column_missing", json.dumps(absent))
        expected = sum(r.row_count for r in repo.fragment_records(snap, name))
        if expected > CAPS[name]:
            raise Failed("table_too_large", f"{expected} manifest rows exceed {CAPS[name]}")
        inputs["table_manifest_hashes"][name] = snap.table_versions[name].manifest_hash
        checked[name] = (contract, expected)
    # Reads are whole-table on purpose: each fold trains on EVERY earlier panel row (most have no stored forecast), as the tier-4 build does. Row and object caps bound them.
    inputs["refit_rows"], frames = {}, {}
    for name, (contract, expected) in checked.items():
        started = time.monotonic()
        if name == "feature_panel":
            parts = _scan_interval(repo, snap, name, contract, COLUMNS[name], (), WINDOW, max_object_bytes=MAX_OBJECT_BYTES)
            frame = pd.concat(parts or [pd.DataFrame(columns=COLUMNS[name])], ignore_index=True)
        else:
            frame = read_table(repo, snap, name, COLUMNS[name], max_object_bytes=MAX_OBJECT_BYTES)
        _log(f"read {name}: {len(frame)} rows in {time.monotonic() - started:.1f} s")
        if len(frame) != expected:
            raise Failed("incomplete_read", f"{name}: read {len(frame)} of {expected} manifest rows")
        frames[name], inputs["refit_rows"][name] = frame, len(frame)
    panel = frames["feature_panel"].assign(ticker=lambda d: d["ticker"].astype(str), date=lambda d: pd.to_datetime(d["date"]))
    events = frames["earnings_events"].assign(ticker=lambda d: d["ticker"].astype(str), event_date=lambda d: pd.to_datetime(d["event_date"]))
    daily = frames["daily_market"].assign(ticker=lambda d: d["ticker"].astype(str), date=lambda d: pd.to_datetime(d["date"]))
    if panel.duplicated(["ticker", "date"]).any():
        raise Failed("duplicate_keys", "a feature_panel key repeats")
    num = {c: pd.to_numeric(panel[c], errors="coerce") for c in ("dist_high", "dist_ema", "or_implied")}
    panel = panel.assign(abs_dist_high=num["dist_high"].abs(), abs_dist_ema=num["dist_ema"].abs(), has_implied_quote=(num["or_implied"] > 0).astype(float))
    return rows, panel.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True), events, daily


def refit(t4, champions, rows, panel, events, daily, rec):
    cal, crush = TradingCalendar(daily["date"].dropna().unique()), crush_labels(events, daily)
    # size_model.prepare nulls abs_move outside its BOUNDS, so those labels fail the finite-target filter below and never reach fit().
    frames = {"pred_abs_move": size_model.prepare(panel),
              "pred_iv_crush_30": panel.merge(crush, left_on=["ticker", "date"], right_on=["ticker", "event_date"], how="inner").drop(columns=["event_date"])}
    stored = {p: t4[t4[p].notna() & t4["event_date"].dt.year.between(*YEARS)] for p in MODULES}
    months = {p: sorted(set(s["event_date"].dt.to_period("M"))) for p, s in stored.items()}
    total, done, failing, out = sum(len(v) for v in months.values()), 0, 0, {}
    started = last = time.monotonic()
    for p, module in MODULES.items():
        F, seed, frame = list(module.FEATURES), rows[p].get("seed") or SEED, frames[p]
        scorable = frame[np.isfinite(frame[F].to_numpy(dtype=float)).all(axis=1)]
        trainable = scorable[np.isfinite(pd.to_numeric(scorable[module.TARGET], errors="coerce").to_numpy())]
        matches = scorable.drop_duplicates(["ticker", "date"])[["ticker", "date", *F]]
        began = time.monotonic()
        if p == "pred_iv_crush_30":
            trainable = trainable.assign(print_lo=trainable["label_print"], print_hi=trainable["label_print"])
        else:
            lo, hi, _ = bounds(trainable[["ticker", "date"]].rename(columns={"date": "day"}), events, cal, "first_post_print")
            trainable = trainable.assign(print_lo=lo, print_hi=hi)
        _log(f"{p} label print dates for {len(trainable)} training rows in {time.monotonic() - began:.1f} s")
        e_lo, e_hi, e_unknown = bounds(stored[p][["ticker", "event_date"]].rename(columns={"event_date": "day"}), events, cal, "last_pre_print")
        folds, bad_years = [], set()
        for month in months[p]:
            start = month.to_timestamp()
            train = trainable[trainable["date"] < start]
            latest = train["date"].max() if len(train) else None
            if latest is not None and not latest < start:
                raise Failed("training_after_fold_start", f"{p}: trains through {latest:%Y-%m-%d} for fold {start:%Y-%m-%d}")
            fold = stored[p][stored[p]["event_date"].dt.to_period("M") == month]
            # The build predicts scorable rows only, so a stored forecast without a scorable row is a mismatch (#3219): missing features, or for crush no pre/post pair (inner join). A NaN label alone is not.
            m = fold.merge(matches, left_on=["ticker", "event_date"], right_on=["ticker", "date"], how="left")
            hit, diff = m["date"].notna().to_numpy(), np.full(len(m), np.nan)
            if len(train) >= MIN_TRAIN_ROWS and hit.any():
                model = module.fit(train[F].to_numpy(dtype=float), train[module.TARGET].to_numpy(dtype=float), seed)
                pred = np.asarray(model.predict(m.loc[hit, F].to_numpy(dtype=float)), dtype=float).ravel()
                diff[hit] = np.abs(pred - m.loc[hit, p].to_numpy(dtype=float))
            bad, finite = ~(diff <= TOLERANCE), diff[np.isfinite(diff)]
            bad_years |= {int(y) for y in m.loc[bad, "event_date"].dt.year}
            late = fold_counts(train["print_lo"], train["print_hi"], e_lo.loc[fold.index], e_hi.loc[fold.index], e_unknown.loc[fold.index])
            folds.append({"fold_start": f"{start:%Y-%m-%d}", "rows": len(m), "train_rows": len(train),
                          "latest_train_date": None if latest is None else f"{latest:%Y-%m-%d}", "no_features": int((~hit).sum()),
                          "mismatches": int(bad.sum()), "max_abs_diff": float(finite.max()) if finite.size else None, "late_labels": late})
            done += 1
            failing += bool(bad.any())
            now = time.monotonic()
            if done in (1, total) or now - last >= 30:
                last, rate = now, done / max(now - started, 1e-9)
                _log(f"folds done {done}/{total}, rate {rate:.3f}/s, ETA {(total - done) / rate:.0f} s, failures {failing}")
        years = by_year(folds)
        out[p] = {"folds": folds, "rows": sum(f["rows"] for f in folds), "mismatches": sum(f["mismatches"] for f in folds), "failed_years": sorted(bad_years),
                  "late_labels_by_year": years}
        late_years = [y for y in sorted(years) if years[y]["late_train_rows_max"] > 0]
        for y in late_years:
            r = years[y]
            _log(f"{p} late labels (caveat, not a failure) year {y}: train rows {r['late_train_rows_min']}..{r['late_train_rows_max']}, "
                 f"events {r['late_events_min']}..{r['late_events_max']}")
        if not late_years:
            _log(f"{p} late labels (caveat, not a failure): none")
    rec["refit"] = out
    for p, row in out.items():
        _log(f"{p} failed_years {row['failed_years']}")
    if any(row["failed_years"] for row in out.values()):
        raise Failed("refit_mismatch", json.dumps({p: row["failed_years"] for p, row in out.items()}, sort_keys=True))
