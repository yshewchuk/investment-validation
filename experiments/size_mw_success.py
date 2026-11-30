"""EXP-191 S5: the pure pass bar and recommendation order for the model x width candidates.

Input shapes: ``results[model][width]`` is None or ``{period: {"account": {"total_return": x}, "structures":
{name: {"total_return": x}}}}`` over the full grid; ``breakevens[model][width][period]`` is a breakeven alpha or
None; ``e_summaries[model]`` is None or ``{name: {"same_k": bool}}``. EXP-191 design section 5
(guides/size_model_width_design.md) is the rule. Pure: no I/O, no logging, no randomness, no mutation of inputs.
"""
import numbers

from experiments import size_width_success as sws
from experiments.size_pnl_shortvol import NAMES

MODEL_ORDER = ("M0", "BC", "M3", "E-log", "N-log", "Q_raw")  # Q_raw last (user, Q10, 2026-11-30)
WIDTH_ORDER = ("P", "A", "D", "B", "E")   # NOT sws.PREFERENCE (no arm C here)
REFERENCE = ("M0", "P")
MIN_POSITIVE = 2
REQUIRED_POSITIVE = ("2025",)
CANDIDATES = tuple((m, w) for m in MODEL_ORDER for w in WIDTH_ORDER if (m, w) != REFERENCE)


def _dict(value, path):
    """``value`` if it is a dict, else ValueError naming ``path``."""
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a dict, got {type(value).__name__}")
    return value


def _keys(mapping, allowed, path, exact=False):
    """ValueError naming ``path`` if ``mapping`` has keys outside ``allowed`` or, when ``exact``, lacks some."""
    extra = set(mapping) - set(allowed)
    if extra:
        raise ValueError(f"{path} has unknown keys {sorted(map(str, extra))}")
    if exact and set(mapping) != set(allowed):
        raise ValueError(f"{path} must have exactly the keys {sorted(map(str, allowed))}")


def _number(value, path):
    """``value`` as a finite float, None when None or not finite (missing); ValueError for a bool or a non-real."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{path} must be a real number, got {value!r}")
    return sws._num(value)


def _check_cell(cell, path):
    """ValueError for any malformed present value in one results cell; missing values are left to the rule."""
    if cell is None:
        return
    _dict(cell, path)
    for p in sws.PERIODS:
        period = cell.get(p)
        if period is None:
            continue
        ppath = f"{path}[{p!r}]"
        _dict(period, ppath)
        if period.get("account") is not None:
            account = _dict(period["account"], f"{ppath}['account']")
            _number(account.get("total_return"), f"{ppath}['account']['total_return']")
        if period.get("structures") is not None:
            structures = _dict(period["structures"], f"{ppath}['structures']")
            for n in NAMES:
                if structures.get(n) is not None:
                    spath = f"{ppath}['structures'][{n!r}]"
                    _number(_dict(structures[n], spath).get("total_return"), f"{spath}['total_return']")


def _check_inputs(results, breakevens, e_summaries):
    """ValueError for any malformed present input, checking results, then breakevens, then e_summaries."""
    _keys(_dict(results, "results"), MODEL_ORDER, "results", exact=True)
    for m in MODEL_ORDER:
        widths = _dict(results[m], f"results[{m!r}]")
        _keys(widths, WIDTH_ORDER, f"results[{m!r}]", exact=True)
        for w in WIDTH_ORDER:
            _check_cell(widths[w], f"results[{m!r}][{w!r}]")
    _keys(_dict(breakevens, "breakevens"), MODEL_ORDER, "breakevens")
    for m, by_width in breakevens.items():
        if by_width is None:
            continue
        _keys(_dict(by_width, f"breakevens[{m!r}]"), WIDTH_ORDER, f"breakevens[{m!r}]")
        for w, by_period in by_width.items():
            if by_period is not None:
                bpath = f"breakevens[{m!r}][{w!r}]"
                for p in sws.PERIODS:
                    _number(_dict(by_period, bpath).get(p), f"{bpath}[{p!r}]")
    _keys(_dict(e_summaries, "e_summaries"), MODEL_ORDER, "e_summaries")
    for m, summary in e_summaries.items():
        if summary is None:
            continue
        mpath = f"e_summaries[{m!r}]"
        _dict(summary, mpath)
        for n in NAMES:
            if summary.get(n) is not None:
                epath = f"{mpath}[{n!r}]"
                same_k = _dict(summary[n], epath).get("same_k")
                if same_k is not None and not isinstance(same_k, bool):
                    raise ValueError(f"{epath}['same_k'] must be a bool, got {same_k!r}")


def _positive(cell, period):
    """True when ``cell``'s account total_return in ``period`` is a finite real number strictly above 0."""
    x = sws._num(sws._get(cell, period, "account", "total_return"))
    return x is not None and x > 0


def pass_table(results, breakevens, e_summaries):
    """{(model, width): row} over CANDIDATES: the sws success row plus the positive-return checks; ValueError if malformed."""
    _check_inputs(results, breakevens, e_summaries)
    reference = results["M0"]["P"]
    production = reference if reference is not None else {}
    success = {}
    for m in MODEL_ORDER:
        arms = {w: results[m][w] for w in WIDTH_ORDER if (m, w) != REFERENCE}
        model_be = breakevens.get(m) or {}
        be = {w: model_be.get(w) for w in arms}
        be["production"] = (breakevens.get("M0") or {}).get("P")
        success[m] = sws.success_table(production, arms, be, e_summaries.get(m))
    table = {}
    for m, w in CANDIDATES:
        row = success[m][w]
        positive = {p: _positive(results[m][w], p) for p in sws.PERIODS}
        n_positive = sum(positive.values())
        positive_ok = n_positive >= MIN_POSITIVE and all(positive[p] for p in REQUIRED_POSITIVE)
        fails = list(row["fails"])
        if not positive["2025"]:
            fails.append("not_positive_2025")
        if n_positive < MIN_POSITIVE:
            fails.append("positive_periods")
        table[(m, w)] = {**row, "positive": positive, "positive_ok": positive_ok,
                         "passed": row["passed"] and positive_ok, "fails": fails}
    return table


def recommend(table):
    """The first candidate in CANDIDATES order whose row passed, or None (no change); ValueError unless all rows are valid."""
    if not isinstance(table, dict) or set(table) != set(CANDIDATES):
        raise ValueError("table must be a dict with exactly the candidate keys")
    for key in CANDIDATES:
        row = table[key]
        if not isinstance(row, dict) or not isinstance(row.get("passed"), bool):
            raise ValueError(f"row for {key} must be a dict with a bool 'passed'")
    return next((key for key in CANDIDATES if table[key]["passed"]), None)
