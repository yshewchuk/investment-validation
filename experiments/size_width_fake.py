"""EXP-189 W3: seeded fake-forecast draws, tuning C and its receipt, the perfect-forecast anchor (design section 4)."""
import contextlib
import functools
import hashlib
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engine.pnl_sim import DRAWS
from engine.v2.foundation import content_hash
from engine.v2.ops.errors import fail
from experiments import experiment_windows, label_availability, size_width_f_store, size_width_workers
from experiments import size_pnl_receipts as receipts
from experiments import size_pnl_shortvol as sv
from experiments import size_width_errmodel as errmodel
from experiments.size_pnl_pool import build_pool
from experiments.size_pnl_shortvol import NAMES, Refusal
from experiments.size_width_sweep import Sweep, in_window, inner_span, tuning_label
from experiments import size_width_tuning as tuning
from experiments.size_width_tuning import MIN_TRADES, choose, unit_score

N_DRAWS, SEED_TAG = tuning.FAKE_DRAWS, tuning.FAKE_SEED_TAG
ANCHOR = "anchor"  # the pool item of the perfect-forecast anchor, after the draws (#3524)


def _say(msg):
    print(f"[width_fake] {msg}", file=sys.stderr)


def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def draw_seed(event_id, d):
    return int.from_bytes(hashlib.sha256(f"{event_id}|{SEED_TAG}|{d}".encode()).digest()[:8], "big")


def draw_z(event_ids, d):
    """One standard normal per event for draw ``d``; an event's z depends only on (event, draw)."""
    ids = list(event_ids)
    return np.array([np.random.default_rng(draw_seed(str(e), d)).standard_normal() for e in ids], dtype=float)


def z_matrix(event_ids, n=N_DRAWS):
    ids = list(event_ids)
    return np.array([draw_z(ids, d) for d in range(n)], dtype=float)


def fake_pred(model, event_ids, labels, d):
    """Fake forecasts of draw ``d`` indexed by str event id; NaN where the label is not finite and > 0 (never imputed)."""
    event_ids = list(event_ids)
    y = labels["abs_move"].reindex(event_ids).to_numpy(dtype=float)
    ok = np.isfinite(y) & (y > 0)
    fake = errmodel.fake_forecast(model, np.where(ok, y, 1.0), draw_z(event_ids, d))
    return pd.Series(np.where(ok, fake, np.nan), index=[str(e) for e in event_ids])


def _at(pred, ids):
    """Forecasts of ``pred`` at event ids as float64; an empty str Index.map keeps the str dtype under pandas 3, so no map here."""
    return pred.reindex(pd.Index(ids).astype(str)).to_numpy(dtype=float)


def _run(months, table, labels, pred, sessions, *, draws, names, pricing=sv, on_sweep=None, windows=experiment_windows.REGISTERED):
    """One full sweep on the forecast Series ``pred``: per calendar month, a pool of a model whose forecasts are ``pred``
    (crush stays M0's), built causally: rows with event_date before the month start, and labels whose ``available`` date
    is before the month start (the labels frame needs an ``available`` column, else a refusal). Then the unit score of
    every (structure, k) on the inner window."""
    names, span = tuple(names), inner_span(windows)  # months are iterated once here: a re-iterable Months is read a quarter at a time
    if "available" not in labels.columns:
        raise Refusal("EXPERIMENT_IDENTITY_CONFLICT", "labels need the available column", {"reason": "labels_availability_missing"})
    sweep = Sweep(names=names, pricing=pricing)
    for chunk, events, output in months:
        start = pd.to_datetime(events["event_date"]).dt.to_period("M").min().start_time
        t = table[pd.to_datetime(table["event_date"]) < start]
        printed = labels[label_availability.printed_before(labels["available"], start.date().isoformat())]
        pool = build_pool(t.assign(pred_move=_at(pred, t.index)), printed, floor=pd.Timestamp(windows.data_start))
        sweep.add_month(chunk, events.assign(pred_move=_at(pred, events["event_id"])), pool,
                        output=output, sessions=sessions, draws=draws)
    if on_sweep is not None: on_sweep(sweep)  # the caller reads the sweep's counts before it is dropped
    return {name: {k: unit_score(sweep.rows([(name, k)], span), span) for k in sweep.ks} for name in names}


def run_draw(months, table, labels, model, d, sessions, *, draws=DRAWS, names=NAMES, pricing=sv, on_sweep=None, windows=experiment_windows.REGISTERED):
    """Draw ``d`` of the seeded fake model: the sweep scores of that model's forecasts."""
    names = tuple(names)
    return _run(months, table, labels, fake_pred(model, table.index, labels, d), sessions, draws=draws, names=names, pricing=pricing, on_sweep=on_sweep, windows=windows)


def run_anchor(months, table, labels, sessions, *, draws=DRAWS, names=NAMES, pricing=sv, on_sweep=None, windows=experiment_windows.REGISTERED):
    """Perfect-forecast anchor: the forecast is the actual move (same gate, marks and exit). Descriptive only."""
    names = tuple(names)
    actual = labels["abs_move"].reindex(table.index).to_numpy(dtype=float)
    ok = np.isfinite(actual) & (actual > 0)
    pred = pd.Series(np.where(ok, actual, np.nan), index=[str(e) for e in table.index])
    return _run(months, table, labels, pred, sessions, draws=draws, names=names, pricing=pricing, on_sweep=on_sweep, windows=windows)


def pool_draws(per_draw):
    """{name: {k: {"ret": mean over draws, "se": sample sd / sqrt(N) (0.0 when N == 1), "trades": sum over draws}}}."""
    n = len(per_draw)
    out = {}
    for name in per_draw[0]:
        out[name] = {}
        for k in per_draw[0][name]:
            rets = np.array([d[name][k]["ret"] for d in per_draw], dtype=float)
            out[name][k] = {"ret": float(np.mean(rets)),
                            "se": float(np.std(rets, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
                            "trades": int(sum(d[name][k]["trades"] for d in per_draw))}
    return out


def tune_c(per_draw):
    """Tuning C: the argmax of the pooled draws per structure (W4's choose, MIN_TRADES), in arm B's body shape."""
    return {name: {**choose(scores), "members": [name],
                   "scores": {str(k): {**s, "not_scored": s["trades"] < MIN_TRADES} for k, s in scores.items()}}
            for name, scores in pool_draws(per_draw).items()}


def calibration(model, table, labels, n=N_DRAWS, windows=experiment_windows.REGISTERED):
    """M0's inner forecasts against their labels, checked with the seeded fake draws on the same rows."""
    inner = in_window(table, inner_span(windows))
    ids = inner.index
    label = labels["abs_move"].reindex(ids).to_numpy(dtype=float)
    return errmodel.calibrate(model, inner["pred_move"].to_numpy(dtype=float), label, z_matrix(ids, n))


def _write_tuning_c(out, body, inputs_hash, model, cal, n, sim_draws, window=tuning_label(experiment_windows.REGISTERED)):
    """Only run_fake calls this, with the calibration it computed for the same model."""
    if cal.get("ok") is not True:
        raise Refusal("EXPERIMENT_IDENTITY_CONFLICT", "tuning C refused: the fake forecast is not calibrated to M0",
                      {"reason": "fake_not_calibrated"})
    n = tuning.admit_draws(n)
    sim_draws = tuning.admit_sim_draws(sim_draws)
    if not tuning.fake_model_ok(model):
        raise Refusal("EXPERIMENT_IDENTITY_CONFLICT", "tuning C refused: the fake error model is malformed",
                      {"reason": "fake_model_invalid"})
    return receipts.write_receipt(Path(out) / "receipts" / "tuning_C.json", {
        "experiment": "EXP-189", "arm": "C", "inputs_hash": inputs_hash, "window": window, "body": body,
        "fake": {"N": n, "seed_tag": SEED_TAG, "model": model, "calibration": cal, "sim_draws": sim_draws}})


def _unit(months, d, pricing, *, table, labels, model, sessions, draws, on_sweep, count, count_anchor, windows):
    """One pool task: fake draw ``d``, or the anchor (``ANCHOR``); ``(scores, tally)`` with the sweep's A1.4 counts when wanted."""
    tally = []; tap = (lambda s: (on_sweep and on_sweep(s), tally.append(size_width_f_store.sweep_counts(s, windows)))) if (count_anchor if d == ANCHOR else count) else on_sweep
    if d == ANCHOR: return run_anchor(months, table, labels, sessions, draws=draws, pricing=pricing, on_sweep=tap, windows=windows), tally
    return run_draw(months, table, labels, model, d, sessions, draws=draws, pricing=pricing, on_sweep=tap, windows=windows), tally


def run_fake(months, table, labels, model, sessions, out, inputs_hash, *, n=N_DRAWS, draws=DRAWS,
             pricing=sv, on_sweep=None, windows=experiment_windows.REGISTERED, parallel=None,
             on_counts=None, anchor=False, on_anchor_counts=None, checkpoint=None):
    """Calibrate, else run draws 0..n-1, write the tuning_C receipt, then with ``anchor`` take it
    (a failure keeps the receipt). Returns {"status": "ok", "body", "calibration", "pooled"}, plus
    "anchor" with ``anchor``; or {"status": "fake_not_calibrated", "calibration"} (no items,
    no receipt).
    ``parallel`` {"workers", "worker_memory_bytes", "memory_cap_bytes"}: workers > 1 runs whole
    items in a pool; ``on_counts(frame)`` gets each draw's A1.4 counts in order; ``on_sweep`` needs
    workers <= 1. The anchor's counts go to ``on_anchor_counts`` after tuning_C.
    ``checkpoint(units)`` (a partial of size_width_resume.Units) gets the (name, key) units once
    calibrated: its restore() values are not computed again, and each computed value is saved."""
    pooled = size_width_workers.admit(parallel)
    if pooled and on_sweep is not None: raise fail("INVALID_EXPERIMENT_SPEC", "on_sweep cannot run in workers", details={"reason": "workers_on_sweep"})
    n = tuning.admit_draws(n)
    tuning.admit_sim_draws(draws)
    if not tuning.fake_model_ok(model):
        raise Refusal("EXPERIMENT_IDENTITY_CONFLICT", "tuning C refused: the fake error model is malformed",
                      {"reason": "fake_model_invalid"})
    if not hasattr(months, "__len__"):  # a one-shot iterable is materialised once; a re-iterable Months (has __len__) is used as passed
        months = list(months)
    if not months:
        raise Refusal("EXPERIMENT_IDENTITY_CONFLICT", "tuning C needs at least one month", {"reason": "months_empty"})
    started = time.time()
    _say(f"stage start n={n} draws={draws} rss={_rss():.0f}MiB")
    cal = calibration(model, table, labels, n, windows)
    _say(f"calibration ok={cal['ok']} rmse_rel={cal.get('rmse_rel', float('nan')):+.3f} mae_rel={cal.get('mae_rel', float('nan')):+.3f}")
    if not cal["ok"]:
        _say(f"stage end elapsed={time.time() - started:.1f}s status=fake_not_calibrated rss={_rss():.0f}MiB")
        return {"status": "fake_not_calibrated", "calibration": cal}
    items = [*range(n), ANCHOR] if anchor else list(range(n))
    per_draw, run = [], functools.partial(_unit, table=table, labels=labels, model=model, sessions=sessions, draws=draws, on_sweep=on_sweep, count=on_counts is not None, count_anchor=on_anchor_counts is not None, windows=windows)
    unit_log, done = None, []
    if checkpoint is not None:
        units = [(f"draw_{d:04d}", {"draw": d, "model": content_hash(model), "sim_draws": draws,
                                    "counts": on_counts is not None}) for d in range(n)]
        if anchor:
            units.append(("anchor", {"anchor": True, "sim_draws": draws,
                                     "counts": on_anchor_counts is not None}))
        unit_log = checkpoint(units)
        done = unit_log.restore()
    begun, rest = time.time(), items[len(done):]
    def take(i):  # item i in order: a restored value, else the next computed one (committed first)
        if i < len(done): return done[i]
        value = next(results)
        if unit_log is not None: unit_log.save(value)
        return value
    with contextlib.ExitStack() as stack:
        results = iter(())
        if rest:  # no pool and no scratch when every item is restored
            results = stack.enter_context(contextlib.closing(size_width_workers.swept(
                months, run, rest, pricing, parallel, "fake draws")))
        for d in range(n):
            scores, tally = take(d)
            per_draw.append(scores)
            for rows in tally: on_counts(rows)
            if d >= len(done):  # a draw computed in this run; restored draws get no progress line
                ran, elapsed = d + 1 - len(done), time.time() - begun
                eta = elapsed / ran * (n - d - 1)
                _say(f"draw {d + 1}/{n} elapsed={elapsed:.1f}s eta={eta:.1f}s "
                     f"rate={ran / max(elapsed, 1e-9) * 60:.1f}draws/min rss={_rss():.0f}MiB")
        body = tune_c(per_draw)
        _write_tuning_c(out, body, inputs_hash, model, cal, n, draws, window=tuning_label(windows))
        result = {"status": "ok", "body": body, "calibration": cal, "pooled": pool_draws(per_draw)}
        if anchor:  # after tuning_C is written (an anchor failure leaves it in place)
            anchor_scores, tally = take(n)
            for rows in tally: on_anchor_counts(rows)
            _say(f"anchor elapsed={time.time() - started:.1f}s rss={_rss():.0f}MiB")
            result["anchor"] = anchor_scores
    _say(f"stage end elapsed={time.time() - started:.1f}s status=ok rss={_rss():.0f}MiB")
    return result


def t4_markdown(scores):
    """T4 table of the anchor's account return in percent by structure and k; n/a where a cell is under MIN_TRADES."""
    ks = sorted({k for row in scores.values() for k in row})
    lines = ["### T4 anchor (perfect forecast, 2023-24, descriptive only)", "",
             "| structure | " + " | ".join(f"k={k:g}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
    for name, row in scores.items():
        cells = []
        for k in ks:
            s = row.get(k)
            cells.append("n/a" if s is None or s["trades"] < MIN_TRADES else f"{100 * s['ret']:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
