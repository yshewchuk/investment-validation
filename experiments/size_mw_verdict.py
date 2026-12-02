"""EXP-191 S6a, design sections 5-6: binds every model's inner and outer summary, builds the pass table, recommendation and proposed rule from them and the tuning bodies size_mw_tuning.frozen bound; writes nothing."""
from experiments import size_mw_arms as arms, size_mw_success as mw, size_pnl_receipts as receipts, size_width_report as width_report, size_width_success as sws, size_width_sweep as sweep, size_width_tuning as tuning
from experiments.size_mw_inner import _refuse
from experiments.size_pnl_report import md_table
from experiments.size_pnl_shortvol import NAMES

LABEL, LABEL_2025, ORDER, LABELS = "POST-HOC (EXP-191, model A)", "2025 NOT blind for widths or models", ("2023H2", "2024", "2025"), ("P", "A", "B", "D", "E")
QRAW_NOTE = "added post-hoc (2026-11-28); median below a mean forecast is likely (not measured): k = 1 widths may be narrower"
FLATNESS_NOTE = ("flatness_se is (best - return at k = 1.0) / se on arm B's per-structure 2023H2-2024 curve, whichever width is recommended; it is not measured at the proposed k. "
                 "declined_share is the 2025 share of the structure's candidate rows not taken at its k.")
LIMITS = ("Limits: no multiplicity correction over 29 candidates (24 before Q_raw); 2023H2 and 2024 are in-sample for A, B and D; 2025 selects the recommendation, which biases its return upward. "
          "Order among passers: M0, BC, M3, E-log, N-log, Q_raw, then P, A, D, B, E. Mid and harsh never decide. A recommendation only informs a separate board decision; a model change also needs EXP-188's chooser and gate follow-up.")

def run_models(pop):
    """The distinct run_as models in ARMS order; population_changed for a missing arm or a run_as outside ARMS."""
    try: runs = [pop["arms"][x]["run_as"] for x in arms.ARMS]
    except (KeyError, TypeError) as exc: raise _refuse("population_changed", "population.json does not name every arm's run_as") from exc
    if any(m not in arms.ARMS for m in runs): raise _refuse("population_changed", "population.json names a run_as model outside ARMS")
    return list(dict.fromkeys(runs))

def _checks(body, stage, m, pop, ref, windows, inner):
    """The name of the first check the ``stage`` summary of model ``m`` fails, or None: this population, the M0 fill and inputs, model_id, and exactly the labels and periods the pass bar reads."""
    want = sweep.inner_names(windows) if stage == "inner" else [windows.periods[-1][0]]
    checks = [("stage", body.get("stage") == stage), ("model", body.get("model") == m), ("population_receipt", body.get("population_receipt") == pop["content_hash"]),
              ("population_sha256", body.get("population_sha256") == pop["population_sha256"]), ("fill_model", body.get("fill_model") == ref["fill_model"]),
              ("inputs_hash", body.get("inputs_hash") == ref["inputs_hash"]), ("model_id", body.get("model_id") == pop["arms"][m]["model_id"])]
    if stage == "outer": checks += [("inner_summary", body.get("inner_summary") == inner["content_hash"]), ("tunings", body.get("tunings") == inner["tunings"])]
    for key in ("results", "stats"):
        cells = body.get(key)
        checks += [(f"{key} labels", isinstance(cells, dict) and set(cells) == set(LABELS)), (f"{key} periods", isinstance(cells, dict) and all(isinstance(cells.get(w), dict) and set(cells[w]) == set(want) for w in LABELS))]
    return next((name for name, ok in checks if not ok), None)

def load_stages(out, pop, reference, windows):
    """{model: {"inner": s, "outer": s}} per run model, each stage loaded once and bound by ``_checks``; population_changed names the failing check."""
    stages = {}
    for m in run_models(pop):
        inner = reference if m == "M0" else receipts.load_receipt(out / "models" / m / "receipts" / "inner_summary.json")
        outer = receipts.load_receipt(out / "models" / m / "receipts" / "outer_summary.json")
        for stage, body in (("inner", inner), ("outer", outer)):
            failed = _checks(body, stage, m, pop, reference, windows, inner)
            if failed is not None: raise _refuse("population_changed", f"the {stage} summary of {m} does not bind this population (check {failed})")
        stages[m] = {"inner": inner, "outer": outer}
    return stages

def decide(pop, stages, bodies):
    """(table, rec, results, breakevens): the pass table, the recommended (model, width) or None, and each arm's results and breakevens from its run model."""
    results, breakevens, e_summaries = {}, {}, {}
    for x in arms.ARMS:
        m = pop["arms"][x]["run_as"]
        inner, outer = stages[m]["inner"], stages[m]["outer"]
        results[x] = {w: {**inner["results"][w], **outer["results"][w]} for w in mw.WIDTH_ORDER}
        breakevens[x] = {w: {p: cell.get("x") for p, cell in {**inner["stats"][w], **outer["stats"][w]}.items()} for w in mw.WIDTH_ORDER}
        e_summaries[x] = bodies[m]["E"]
    table = mw.pass_table(results, breakevens, e_summaries)
    return table, mw.recommend(table), results, breakevens

def factors(pop, bodies, rec):
    """structure -> k of the recommended width ``rec`` (model, width in P, A, B, D): 1.0 for every structure at P, else the run model's tuned factors."""
    return {n: 1.0 for n in NAMES} if rec[1] == "P" else tuning.factors(rec[1], bodies[pop["arms"][rec[0]]["run_as"]][rec[1]])

def width_rule(pop, bodies, rec, declined):
    """The board rule: no change or E's rule (no rows), else divisor rows with arm B's flatness_se (k = 1.0) and the 2025 declined share."""
    if rec is None or rec[1] == "E": return sws.board_rule(None if rec is None else "E", None, {}, {})
    run, w, fac = pop["arms"][rec[0]]["run_as"], rec[1], factors(pop, bodies, rec)
    return {"recommendation": w, "rows": [{"structure": n, "k": fac[n], "divisor": f"divisor / {fac[n]}", "flatness_se": width_report._flatness(bodies[run]["B"][n]["scores"])[1], "declined_share": declined[n]} for n in NAMES]}

def proposed(pop, stages, bodies, table, rec, variant, receipt, fill, declined):
    """The proposed rule (JSON-safe): the verdict, the width rule, each candidate's pass row in CANDIDATES order, and the bound hashes."""
    model = None if rec is None else rec[0]
    bound = {"spec_hash": receipt["spec_hash"], "population_receipt": pop["content_hash"], "fill_model": fill, "inner_summaries": {m: s["inner"]["content_hash"] for m, s in stages.items()}, "outer_summaries": {m: s["outer"]["content_hash"] for m, s in stages.items()}}
    return {"experiment": "EXP-191", "label": LABEL, "label_2025": LABEL_2025, "variant": variant, "deciding": variant == "primary", "model": model, "model_id": None if model is None else pop["arms"][model]["model_id"],
            "model_arms": [] if model is None else pop["arms"][model]["names"], **width_rule(pop, bodies, rec, declined), "pass_rows": [{"model": m, "width": w, **table[(m, w)]} for m, w in mw.CANDIDATES], "bound": bound}

def markdown(pop, table, rec, variant, results, breakevens, rule):
    """The pass section: shared runs, the pass table under its label, the recommendation, the variant or spread050 line, the limits, and the proposed width rule."""
    def ret(m, w, p):
        v = sws._num(sws._get(results[m][w], p, "account", "total_return"))
        return "n/a" if v is None else f"{100 * v:.2f}"
    def fmt(v): return sws._fmt(sws._num(v))
    base = breakevens["M0"]["P"].get("2025")
    head = ["model", "width", *(f"return % {p}" for p in ORDER), *(f"beats {p}" for p in ORDER), "breakeven 2025", "breakeven R", "lost structures", "passed", "fails", "note"]
    rows = [["M0", "P", *(ret("M0", "P", p) for p in ORDER), "-", "-", "-", fmt(base), fmt(base), "-", "-", "-", "reference"]]
    for m, w in mw.CANDIDATES:
        row = table[(m, w)]
        rows.append([m, w, *(ret(m, w, p) for p in ORDER), *(row["beats"][p] for p in ORDER), fmt(row["breakeven"]["x"]), fmt(row["breakeven"]["production"]), row["lost_structures"], row["passed"], ";".join(row["fails"]) or "-", QRAW_NOTE if m == "Q_raw" else "-"])
    shared = [f"{x} runs as {pop['arms'][x]['run_as']} (shared model_id)" for x in arms.ARMS if pop["arms"][x]["run_as"] != x]
    parts = ["## Pass table and recommendation"] + (["Shared model runs: " + "; ".join(shared) + "."] if shared else [])
    parts += ["### Pass bar against R = (M0, P), model A ($200,000 accounts; 2025 NOT blind for widths or models)", f"**{LABEL}**. {LABEL_2025}.", md_table(head, rows)]
    parts.append(f"Recommendation: model {rec[0]} ({', '.join(pop['arms'][rec[0]]['names'])}), width {rec[1]}." if rec else "Recommendation: no change.")
    if variant != "primary": parts.append(f"Variant {variant} is the sensitivity run: the verdict is read on the primary run; this recommendation is not the verdict.")
    elif any(row["passed"] for row in table.values()): parts.append("A candidate passes, so a spread050 run is required; any pass/fail or recommendation difference is reported as sensitive to wide-leg cost (compared by hand).")
    parts.append(LIMITS)
    parts += ["### Proposed width rule", f"**{LABEL}**. {LABEL_2025}."]
    if rule["rows"]: parts += [md_table(sws.RULE_HEADERS, [[r["structure"], str(r["k"]), r["divisor"], fmt(r["flatness_se"]), fmt(r["declined_share"])] for r in rule["rows"]]), FLATNESS_NOTE]
    elif rule["recommendation"] == "E": parts.append(rule["rule"])
    else: parts.append("No change recommended.")
    parts.append("The same rule is in proposed_rule.json.")
    return "\n\n".join(parts)
