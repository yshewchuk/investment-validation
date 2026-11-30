"""EXP-191 S3 (design section 4): the width arms' tuning on the inner window, arm E's summary, their account tables and the outer stage's freeze. Manual-only: consumed by size_mw_inner and size_mw_outer.

Reuses EXP-189's tune, e_summary, factors and evaluate; no tuning rule of its own. Width labels: "P" (k = 1 for all seven structures), "A", "B", "D", "E".
``tune_inner`` computes every body first, then writes one tuning receipt per arm. ``frozen`` is the outer stage's R6 freeze: it loads each model's receipts once and keeps only the run's own factors."""
import sys
import time

from experiments import size_pnl_driver as base, size_pnl_receipts as receipts, size_width_driver as driver, size_width_sweep as sweep_mod, size_width_tuning as tuning
from experiments.size_pnl_shortvol import NAMES, Refusal

WIDTH_ARMS = ("A", "B", "D", "E")
_CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"


def new_sweep(pricing):
    """The width sweep on ``pricing``: the full 10-k grid and arm E, with the ladder and the per-event choices."""
    return sweep_mod.Sweep(pricing=pricing, ladder=True, choices=True)


def account_tables(sweep, by, names, windows):
    """(results, stats): {label: {window: evaluate}} and {label: {window: _stats}} for each label of ``by`` (label -> structure -> k or E) over the period names ``names`` of the spec's ``windows``."""
    t0, results, stats, spans = time.monotonic(), {}, {}, sweep_mod.period_spans(windows)
    print(f"[size_mw] account tables start labels={','.join(by)} windows={','.join(names)}", file=sys.stderr)
    for i, label in enumerate(by, 1):
        results[label] = {w: tuning.evaluate(sweep, by[label], spans[w]) for w in names}
        stats[label] = {w: driver._stats(sweep, by[label], spans[w]) for w in names}
        el = time.monotonic() - t0
        print(f"[size_mw] account tables {i}/{len(by)} labels elapsed={el:.1f}s eta={el / i * (len(by) - i):.1f}s", file=sys.stderr)
    print(f"[size_mw] account tables end elapsed={time.monotonic() - t0:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return results, stats


def with_p(factors):
    """``factors`` with the P rule added first: P (k = 1 for every structure) plus the given arms."""
    return {"P": {n: 1.0 for n in NAMES}, **factors}


def _decisions(body):
    """A compact log form of a tuned body: unit=k/flags per unit."""
    return " ".join(f"{u}=k{t['k']:g}/{','.join(t['flags']) or '-'}" for u, t in body.items())


def tune_inner(sweep, mdir, model, inputs_hash, windows):
    """Tunes A, B, D and summarises E on the inner window (the spec's inner_span), writes one tuning receipt per WIDTH_ARMS arm under ``mdir/receipts`` (only after every body and table is computed), logs the decisions.
    Returns {"tunings": {arm: content_hash}, "results", "stats"}."""
    print(f"[size_mw] tuning start model={model} rss={base._rss_mb():.0f}MB", file=sys.stderr)
    t0, span = time.monotonic(), sweep_mod.inner_span(windows)
    tuned = {a: tuning.tune(sweep, a, span) for a in ("A", "B", "D")}
    tuned["E"] = tuning.e_summary(sweep, span)
    factors = {a: tuning.factors(a, tuned[a]) for a in WIDTH_ARMS}
    results, stats = account_tables(sweep, with_p(factors), sweep_mod.inner_names(windows), windows)  # P, A, B, D, E: with_p adds P
    tunings = {a: receipts.write_receipt(mdir / "receipts" / f"tuning_{a}.json", {"experiment": "EXP-191", "model": model, "arm": a, "inputs_hash": inputs_hash, "window": sweep_mod.tuning_label(windows), "body": tuned[a]})["content_hash"] for a in WIDTH_ARMS}
    same = [n for n, s in tuned["E"].items() if s["same_k"]]
    print(f"[size_mw] tuning model={model} A={_decisions(tuned['A'])} B={_decisions(tuned['B'])} D={_decisions(tuned['D'])} E same_k={','.join(same) or '-'} elapsed={time.monotonic() - t0:.1f}s rss={base._rss_mb():.0f}MB", file=sys.stderr)
    return {"tunings": tunings, "results": results, "stats": stats}


def frozen(out, inners, model, bodies=None):
    """``with_p`` of ``model``'s width factors (P, A, B, D, E). Every model's tuning receipts (``inners``: run_as model -> its inner summary) are loaded once and must hash to the content hash
    their own inner summary binds, else tuning_receipt_changed. The inputs_hash is the same for every model, so only that bound hash tells a copied or re-made receipt apart. ``receipts.load_receipt`` itself refuses tuning_receipt_missing and tuning_receipt_unreadable. ``bodies``, a dict, is filled with {model: {arm: body}}."""
    if bodies is not None and (not isinstance(bodies, dict) or bodies): raise ValueError("bodies must be None or an empty dict")
    kept, count = {}, 0
    for m in inners:
        for arm in WIDTH_ARMS:
            r = receipts.load_receipt(out / "models" / m / "receipts" / f"tuning_{arm}.json")
            if r["content_hash"] != inners[m].get("tunings", {}).get(arm):
                raise Refusal(_CONFLICT, f"tuning receipt {arm} of {m} is not the one its inner summary binds", {"reason": "tuning_receipt_changed"})
            count += 1
            if bodies is not None: bodies.setdefault(m, {})[arm] = r["body"]
            if m == model: kept[arm] = tuning.factors(arm, r["body"])
    print(f"[size_mw] tuning receipts verified={count} models={len(inners)}", file=sys.stderr)
    return with_p(kept)
