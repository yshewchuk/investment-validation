"""EXP-191 model arms: the four stored arms (M0, M3, E-log, N-log), each bound to its roster model; BC (design 2.1), M0's table scaled by its monthly ratio, bound to M0's roster entry under bias.model_id; and Q_raw (size_mw_qraw), bound to its pinned fit files. Manual-only: consumed by size_mw_prepare/inner/outer/run.py."""
import re

import pandas as pd

from engine.v2.ops.errors import fail
from experiments import size_mw_bias as bias, size_mw_qraw as qraw, size_pnl_driver as base

STORED = ("M0", "M3", "E-log", "N-log")  # the EXP-188 roster roles with stored predictions, bound by the roster: they define the common set E
ARMS = ("M0", "BC", "M3", "E-log", "N-log", qraw.ARM)  # design order; BC's table and binding are M0's, Q_raw's come from the population
_CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"

def outer_window(receipt):
    """The outer year from the spec's periods (the last item, four digits) when (Y-01-01, (Y+1)-01-01) is the shared loader's OUTER; else windows_invalid."""
    periods = receipt.get("periods")
    year = periods[-1] if isinstance(periods, list) and periods and isinstance(periods[-1], str) else ""
    if not (re.fullmatch(r"[0-9]{4}", year) and (f"{year}-01-01", f"{int(year) + 1}-01-01") == tuple(base.OUTER)):
        raise fail("INVALID_EXPERIMENT_SPEC", "the spec's periods must end with the outer year, whose window must be the shared loader's", details={"reason": "windows_invalid"})
    return year

def _model_id(roster, arm):
    mid = next((m["model_id"] for m in roster["models"] if arm in m["roles"]), None)
    if mid is None: raise fail(_CONFLICT, f"{arm} is not in the resolved roster", details={"reason": "model_unresolved"})
    return mid

def bind(src, year):
    """Each arm's model, run name, bindings (inner and outer) and outer table, in ARMS order. The stored arms resolve and check first; an arm whose outer or inner inputs are not ready, or (not M0) has no ``year`` forecast, refuses model_inputs_missing. BC's model is bias.model_id(M0's id), its bindings and table are M0's."""
    roster, bound, _ = base._prepare(src, "outer", None)
    _, inner_bound, _ = base._prepare(src, "inner", None)
    ids = {arm: _model_id(roster, arm) for arm in STORED}
    for arm in STORED:
        entry, inner_entry = bound["tables"].get(ids[arm]), inner_bound["tables"].get(ids[arm])
        bad = next((e or {} for e in (entry, inner_entry) if e is None or e["status"] != "ready"), None)
        if bad is not None: raise fail(_CONFLICT, f"{arm} model inputs are not ready: {bad.get('reason', bad.get('status', 'missing'))}", details={"reason": "model_inputs_missing"})
        dates = pd.to_datetime(entry["table"]["event_date"])
        if arm != "M0" and not ((dates >= pd.Timestamp(f"{year}-01-01")) & (dates < pd.Timestamp(f"{year + 1}-01-01"))).any(): raise fail(_CONFLICT, f"{arm} has no {year} forecast", details={"reason": "model_inputs_missing"})
    ids["BC"] = bias.model_id(ids["M0"])
    group = {arm: [a for a in ids if ids[a] == ids[arm]] for arm in ids}
    out = {arm: {"model_id": ids[arm], "run_as": group[arm][0], "names": group[arm], "bindings": {"inner": inner_bound["tables"][ids[arm]]["binding"], "outer": bound["tables"][ids[arm]]["binding"]}, "table": bound["tables"][ids[arm]]["table"]} for arm in STORED}
    out["BC"] = {"model_id": ids["BC"], "run_as": "BC", "names": ["BC"], "bindings": out["M0"]["bindings"], "table": out["M0"]["table"]}
    return {arm: out[arm] for arm in ARMS if arm in out}

def stage_table(src, stage, pop, arm, m0_table, stored, receipt):
    """The arm's (table, binding) in ``stage``; BC resolves M0's roster entry and its id is bias.model_id(M0's id), its table M0's (``m0_table``, unscaled: the caller scales BC). population_changed when the arm's model, inputs or binding differ from the prepared population's; M0's binding is checked like every arm's. Q_raw has no roster model: its forecasts are the population's own f_Q_raw (``stored``), its pins the receipt's."""
    if arm == qraw.ARM:
        pins = qraw.pins(receipt)
        if pop["arms"][arm]["model_id"] != qraw.model_id(pins) or pop["arms"][arm]["bindings"][stage] != qraw.binding(pins): raise base.Refusal(_CONFLICT, f"{arm} inputs differ from the prepared population's", {"reason": "population_changed"})
        return qraw.table(m0_table, stored), qraw.binding(pins)
    roster, bound, _ = base._prepare(src, stage, None)
    mid = bias.model_id(_model_id(roster, "M0")) if arm == "BC" else _model_id(roster, arm)
    entry = bound["tables"].get(_model_id(roster, "M0") if arm == "BC" else mid)
    if mid != pop["arms"][arm]["model_id"] or entry is None or entry["status"] != "ready" or entry["binding"] != pop["arms"][arm]["bindings"][stage]: raise base.Refusal(_CONFLICT, f"{arm} inputs differ from the prepared population's", {"reason": "population_changed"})
    return (m0_table if arm in ("M0", "BC") else entry["table"]), entry["binding"]
