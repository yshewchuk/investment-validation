"""EXP-191 S6b part 1, design sections 6-7: coverage, BC ratios, factors and E's k shares, curves, accounts and non-trades from bound receipts; reads receipts/bias_ratio.json only; writes nothing; consumed by size_mw_report."""
import sys

from experiments import size_mw_arms as arms, size_mw_verdict as verdict, size_pnl_receipts as receipts, size_width_success as sws, size_width_tuning as tuning
from experiments.size_mw_inner import _refuse
from experiments.size_pnl_report import md_table
from experiments.size_pnl_shortvol import NAMES, Refusal

COVER_ARMS, Q_NOTE = [a for a in arms.ARMS if a != "Q_raw"], "Q_raw is not in the common-set intersection; prepare requires it to cover every common event."

def _v(x, kind="f"):
    """``x`` as a percent to 2 decimals (kind "pct"), to 4 (kind "r") or to 3 (kind "f"); n/a when None or not finite."""
    v = sws._num(x)
    if v is None: return "n/a"
    return f"{100 * v:.2f}" if kind == "pct" else f"{v:.4f}" if kind == "r" else sws._fmt(v)

def _block(heading, headers, rows, note=None):
    return "\n\n".join([heading, f"**{verdict.LABEL}**", md_table(headers, rows), *([note] if note else [])])

def _coverage(pop):
    rows = [[y, a, pop["coverage"][y]["admitted"], pop["coverage"][y]["own"][a], pop["coverage"][y]["common"], pop["coverage"][y]["lost_only"][a]] for y in sorted(pop["coverage"]) for a in COVER_ARMS]
    return _block(f"### Coverage by year ({verdict.LABEL_2025})", ["year", "arm", "admitted", "own", "common", "lost only"], rows, Q_NOTE)

def _bc(out, pop, stages):
    """BC's monthly ratios: bias_ratio.json (hash bound by population.json) and BC's outer-stage months; any refusal or mismatch is population_changed."""
    try:
        receipt = receipts.load_receipt(out / "receipts" / "bias_ratio.json")
        if receipt["content_hash"] != pop["bias_ratio"]: raise ValueError("its content_hash is not the one population.json binds")
    except (Refusal, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise _refuse("population_changed", f"bias_ratio.json does not bind this population: {exc}") from exc
    months = dict(receipt["months"])
    for m, entry in stages[pop["arms"]["BC"]["run_as"]]["outer"]["bias_ratios"].items():
        if m in months: raise _refuse("population_changed", f"bias_ratio.json and BC's outer stage both hold month {m}")
        months[m] = entry
    rows = [[e["month"], e["window_start"], e["window_end"], e["label_cutoff"], e["n"], _v(e["sum_y"]), _v(e["sum_f"]), _v(e["r"], "r"), e["bias_fallback"]] for _, e in sorted(months.items())]
    return _block(f"### BC ratios ({verdict.LABEL_2025})", ["month", "window start", "window end", "label cutoff", "n", "sum_y", "sum_f", "r", "bias fallback"], rows)

def _factors(m, bodies):
    b, fac = bodies[m], {a: tuning.factors(a, bodies[m][a]) for a in ("A", "B", "D")}
    rows = [[n, str(fac["A"][n]), str(fac["B"][n]), str(fac["D"][n]), "; ".join(f"k={k}: {_v(v)}" for k, v in sorted(b["E"][n]["k_share"].items(), key=lambda kv: float(kv[0]))) or "-",
             _v(b["E"][n]["modal_share"]), str(b["E"][n]["same_k"]), str(b["E"][n]["no_feasible_k"]), str(b["E"][n]["candidates"])] for n in NAMES]
    return _block(f"### {m}: factors and E's k shares (2023H2-2024 tuning)", ["structure", "A", "B", "D", "E k shares", "E modal share", "E same_k", "E no feasible k", "E candidates"], rows)

def _curves(m, bodies):
    rows = []
    for n in NAMES:
        curve, scores = bodies[m]["E"][n]["curve"], bodies[m]["B"][n]["scores"]
        if set(curve) - {"E"} != set(scores): raise ValueError(f"curve and B score widths differ for {n}")
        for k in (*sorted((k for k in curve if k != "E"), key=float), "E"):
            exp = _v(curve[k])
            if k == "E": rows.append([n, "E", "-", "-", "-", exp])
            else:
                cell = scores[k]
                ok = not cell["not_scored"]
                rows.append([n, k, _v(cell["ret"], "pct") if ok else "n/a", _v(cell["se"], "pct") if ok else "n/a", cell["trades"], exp])
    return _block(f"### {m}: curves (2023H2-2024; B account return per structure and k)", ["structure", "k", "B return %", "B se %", "B trades", "E-curve exp_pnl_sim"], rows)

def _merged(stages, m, w):
    """(results, stats) of width label ``w`` of model ``m``: its inner and outer cells, by period."""
    s = stages[m]
    return {**s["inner"]["results"][w], **s["outer"]["results"][w]}, {**s["inner"]["stats"][w], **s["outer"]["stats"][w]}

def _accounts(m, stages):
    rows = []
    for w in verdict.LABELS:
        results, stats = _merged(stages, m, w)
        for p in verdict.ORDER:
            a = results[p]["account"]
            rows.append([w, p, a["trades"], _v(a["total_return"], "pct"), _v(a["views"]["mid"]["total_return"], "pct"), _v(a["views"]["harsh"]["total_return"], "pct"), _v(a["max_drawdown"], "pct"), _v(stats[p]["x"])])
    return _block(f"### {m}: accounts at model A, mid and harsh ({verdict.LABEL_2025})", ["width", "period", "trades", "return % model A", "return % mid", "return % harsh", "max drawdown % model A", "breakeven alpha"], rows)

def _nontrades(m, stages):
    rows = []
    for w in verdict.LABELS:
        results, _ = _merged(stages, m, w)
        for p in verdict.ORDER:
            for n in NAMES:
                nt = results[p]["structures"][n]["nontrades"]
                rows.append([w, p, n, nt["candidates"], nt["f_skipped"], "; ".join(f"{r}={c}" for r, c in sorted(nt["reasons"].items())) or "-"])
    return _block(f"### {m}: non-trades ({verdict.LABEL_2025})", ["width", "period", "structure", "candidates", "model A skips", "reasons"], rows)

def markdown(out, pop, stages, bodies):
    """The per-model tables ("## Per-model tables" first), from the bound receipts and the stages and bodies the report bound; writes nothing."""
    models = verdict.run_models(pop)
    blocks = ["## Per-model tables", _coverage(pop), _bc(out, pop, stages)]
    for i, m in enumerate(models, start=1):
        blocks += [f"## Model {m} ({', '.join(pop['arms'][m]['names'])})", _factors(m, bodies), _curves(m, bodies), _accounts(m, stages), _nontrades(m, stages)]
        print(f"[size_mw] report tables model={m} done={i}/{len(models)}", file=sys.stderr)
    return "\n\n".join(blocks)
