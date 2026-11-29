"""EXP-188 widening W1: the study windows the SIZE P&L driver reads from the spec's ``windows`` block. Pure.
The registered values are for callers not yet widened and the synthetic arm (left narrow); ``size_pnl_driver.run`` and EXP-191's ``size_mw_arms.windows_of`` never fall back to them."""
from dataclasses import dataclass
from datetime import date

from engine.v2.ops.errors import fail

_KEYS, _PERIOD_KEYS = {"data_start", "emit_from", "inner_end", "outer_year", "periods"}, {"name", "start", "end"}
def _bad(rule): return fail("INVALID_EXPERIMENT_SPEC", f"windows invalid: {rule}", details={"reason": "windows_invalid"})


def _date(value):
    """A ``str`` in exact YYYY-MM-DD form on the first of a month (a YAML date object or '20190101' refuses)."""
    try: day = date.fromisoformat(value) if isinstance(value, str) else None
    except ValueError: day = None
    if day is None or day.isoformat() != value or day.day != 1: raise _bad("rule 2: dates must be YYYY-MM-DD strings on the first of a month")
    return value


@dataclass(frozen=True)
class Windows:
    data_start: str
    emit_from: str
    inner_end: str
    outer_year: int
    periods: tuple  # (name, start, end) strings, contiguous from emit_from to the outer year's end
    outer_end = property(lambda self: f"{self.outer_year + 1}-01-01")
    inner = property(lambda self: (self.data_start, self.inner_end))
    outer = property(lambda self: (self.inner_end, self.outer_end))
    warmup_start = property(lambda self: f"{self.outer_year - 1}-07-01")  # six months before inner_end
    full_years = property(lambda self: tuple(range(int(self.emit_from[:4]) + (0 if self.emit_from.endswith("-01-01") else 1), self.outer_year + 1)))  # calendar years wholly in [emit_from, outer_end)

    def block(self):
        """A fresh JSON-safe dict equal to the parsed spec block (what receipts store)."""
        return {"data_start": self.data_start, "emit_from": self.emit_from, "inner_end": self.inner_end, "outer_year": self.outer_year,
                "periods": [{"name": n, "start": s, "end": e} for n, s, e in self.periods]}


def parse_windows(spec):
    """The ``Windows`` of ``spec["windows"]``; a failed rule raises INVALID_EXPERIMENT_SPEC (reason windows_invalid)."""
    if not isinstance(spec, dict) or not isinstance(spec.get("windows"), dict): raise _bad("rule 1: the spec has no windows object")
    block = spec["windows"]
    if set(block) != _KEYS: raise _bad("rule 1: windows must have exactly data_start, emit_from, inner_end, outer_year, periods")
    data_start, emit_from, inner_end = (_date(block[k]) for k in ("data_start", "emit_from", "inner_end"))  # rule 2
    year = block["outer_year"]
    if type(year) is not int or not 1900 <= year <= 2200: raise _bad("rule 3: outer_year must be an int from 1900 to 2200")
    if inner_end != f"{year}-01-01": raise _bad("rule 4: inner_end must be January 1 of outer_year")
    if not data_start < emit_from < inner_end or data_start > f"{year - 1}-07-01": raise _bad("rule 5: data_start < emit_from < inner_end, and data_start <= warmup_start")
    periods = block["periods"]
    if not isinstance(periods, list) or not periods: raise _bad("rule 6: periods must be a non-empty list")
    rows = []
    for item in periods:
        if not isinstance(item, dict) or set(item) != _PERIOD_KEYS: raise _bad("rule 6: each period must have exactly name, start, end")
        if not isinstance(item["name"], str) or not item["name"] or item["name"] in [r[0] for r in rows]: raise _bad("rule 6: period names must be non-empty and unique")
        start, end = _date(item["start"]), _date(item["end"])
        if not start < end: raise _bad("rule 6: each period must start before it ends")
        rows.append((item["name"], start, end))
    if rows[0][1] != emit_from or any(cur[1] != prev[2] for prev, cur in zip(rows, rows[1:])): raise _bad("rule 7: periods must be contiguous from emit_from")
    if rows[-1][1:] != (inner_end, f"{year + 1}-01-01"): raise _bad("rule 7: the last period must be exactly the outer year")
    return Windows(data_start, emit_from, inner_end, year, tuple(rows))


REGISTERED = parse_windows({"windows": {"data_start": "2023-01-01", "emit_from": "2023-07-01", "inner_end": "2025-01-01", "outer_year": 2025,
                                        "periods": [{"name": "2023H2", "start": "2023-07-01", "end": "2024-01-01"},
                                                    {"name": "2024", "start": "2024-01-01", "end": "2025-01-01"},
                                                    {"name": "2025", "start": "2025-01-01", "end": "2026-01-01"}]}})
