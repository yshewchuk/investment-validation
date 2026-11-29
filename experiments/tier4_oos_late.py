"""Late-printing label counts for tier-4 refit (W0b part 3): a caveat, never a failure. Bounds are (lo, hi) over session candidates; no known session = BMO and AMC."""
import pandas as pd

from engine.models.training import iv_crush
from engine.v2.research._pricing import AMC, BMO

FIELDS = ("late_train_rows_min", "late_train_rows_max", "late_events_min", "late_events_max", "events", "events_unknown_session", "events_no_entry_close")


def crush_labels(events, daily):
    """(ticker, event_date, TARGET, label_print): label_print is the post-print daily row the crush was computed from."""
    ev = events.dropna(subset=["session"]).sort_values(["ticker", "event_date"]).reset_index(drop=True)
    d = daily.sort_values(["ticker", "date"]).reset_index(drop=True)
    pre, post = iv_crush._anchor_rows(ev, d)
    out = ev.loc[pre >= 0, ["ticker", "event_date"]].reset_index(drop=True)
    return out.assign(**{iv_crush.TARGET: iv_crush.crush_frame(events, daily)[iv_crush.TARGET].to_numpy(), "label_print": d["date"].to_numpy()[post[pre >= 0]]})


def bounds(keys, events, cal, method):
    """(lo, hi, unknown) aligned to keys' index: earliest/latest cal.<method>(day, session) over each (ticker, day) row's candidate sessions."""
    known = {}
    for t, day, s in zip(events["ticker"], events["event_date"], events["session"].astype(str).str.strip().str.upper()):
        if s in (AMC, BMO):
            known.setdefault((t, pd.Timestamp(day).normalize()), set()).add(s)
    fallback, memo, lo, hi, unknown = (pd.NaT if method == "last_pre_print" else pd.Timestamp.max), {}, [], [], []
    for t, day in zip(keys["ticker"], keys["day"]):
        day = pd.Timestamp(day).normalize()
        found = known.get((t, day))
        for s in sorted(found or {AMC, BMO}):
            if (day, s) not in memo:
                try:
                    memo[(day, s)] = getattr(cal, method)(day, s)
                except KeyError:
                    memo[(day, s)] = fallback
        vals = [memo[(day, s)] for s in sorted(found or {AMC, BMO})]
        gap = any(pd.isna(v) for v in vals)
        lo.append(pd.NaT if gap else min(vals))
        hi.append(pd.NaT if gap else max(vals))
        unknown.append(found is None)
    return (pd.Series(lo, keys.index, dtype="datetime64[ns]"), pd.Series(hi, keys.index, dtype="datetime64[ns]"),
            pd.Series(unknown, keys.index, dtype=bool))


def fold_counts(print_lo, print_hi, entry_lo, entry_hi, unknown):
    """FIELDS counts for one fold. NaT and empty comparisons are False, so they count 0."""
    return {"late_train_rows_min": int((print_lo >= entry_hi.min()).sum()), "late_train_rows_max": int((print_hi >= entry_lo.min()).sum()),
            "late_events_min": int((entry_hi <= print_lo.max()).sum()), "late_events_max": int((entry_lo <= print_hi.max()).sum()),
            "events": len(entry_lo), "events_unknown_session": int(unknown.sum()), "events_no_entry_close": int((entry_lo.isna() | entry_hi.isna()).sum())}


def by_year(folds):
    """{year: sums of FIELDS over that year's folds, plus folds and folds_with_late (late_train_rows_max > 0)}."""
    out = {}
    for f in folds:
        rec = out.setdefault(f["fold_start"][:4], dict.fromkeys(FIELDS, 0) | {"folds": 0, "folds_with_late": 0})
        rec.update({k: rec[k] + f["late_labels"][k] for k in FIELDS})
        rec["folds"] += 1
        rec["folds_with_late"] += f["late_labels"]["late_train_rows_max"] > 0
    return out
