"""EXP-189 report diagnostics D1 and D2 (synthetic receipts and rows only, no market data).

Every expected value below is written out by hand from the literal rows; none is computed with size_width_diag."""
import hashlib
import math
import shutil
from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments import size_pnl_shortvol as sv
from experiments import size_width_diag as diag
from experiments import size_width_f_fills as ff
from experiments import size_width_f_report_inputs as ri
from experiments import size_width_pricing as seam
from experiments import size_width_report as report
from experiments.size_pnl_pool import build_pool
from experiments.size_pnl_shortvol import NAMES
from test_size_width_a_report import _a_run
from test_size_width_f_report import _body, _diag_rows, _f_run, _refused, _rewrite, _text, redo_diag
from test_size_width_report import _write
from tests.v2.research.test_size_pnl_shortvol import _tables, chunk_of, events_for
from tests.v2.research.test_size_width_f_fills import EVENTS as F_EVENTS, _tight_frames
from tests.v2.research.test_size_width_f_quotes import DEFAULT_PLAN, _setup
from tests.v2.research.test_size_width_sweep import DRAW, NAME, _two_months

FACTORS = {"production": {n: 1.0 for n in NAMES}}


def _row(eid, event, exit_date, name, exp, xv, xvm, pnl, pnlm, arm="1.0"):
    """A taken row with entry_cost and entry_cost_mid both 1.0, so the realised fill return is exit_value - 1."""
    return {"event_id": eid, "event_date": pd.Timestamp(event), "exit_date": pd.Timestamp(exit_date), "structure": name, "arm": arm,
            "exp_pnl_sim": exp, "entry_cost": 1.0, "entry_cost_mid": 1.0, "exit_value": xv, "exit_value_mid": xvm,
            "pnl_dollars": pnl, "pnl_dollars_mid": pnlm}


# Inner stage (2023H2 and 2024) and outer stage (2025). The rows a label must not take are in: arm "0.75", a fallback arm, and row a4,
# which exits on 2024-01-05, after the 2023H2 window (so it is in no period).
INNER = [
    _row("a1", "2023-08-01", "2023-08-20", "BFLY-P", 0.01, 1.01, 1.02, 1.0, 2.0),
    _row("a2", "2023-09-01", "2023-09-20", "BFLY-P", 0.02, 1.02, 1.03, 2.0, 3.0),
    _row("a3", "2023-10-01", "2023-10-20", "BFLY-P", 0.03, 1.03, 0.98, 3.0, -2.0),
    _row("b1", "2023-08-05", "2023-08-25", "CTR5", 0.01, 1.05, 1.00, 5.0, 0.0),
    _row("b2", "2023-11-05", "2023-11-25", "CTR5", 0.04, 0.97, 1.10, -3.0, 10.0),
    _row("a4", "2023-12-20", "2024-01-05", "BFLY-P", 0.05, 1.00, 1.00, 0.0, 0.0),
    _row("c1", "2024-02-10", "2024-02-28", "CTR5", 0.05, 1.02, 0.99, 2.0, -1.0),
    _row("a1", "2023-08-01", "2023-08-20", "BFLY-P", 0.02, 1.09, 1.09, 9.0, 9.0, arm="0.75"),
    _row("a1", "2023-08-01", "2023-08-20", "BFLY-P", 0.02, 1.09, 1.09, 9.0, 9.0, arm="fallback phi=0.1 factors=BFLY-P=1.0"),
]
OUTER = [_row("d1", "2025-05-01", "2025-05-20", "BFLY-P", 0.04, 1.00, 1.00, 0.0, 0.0)]

# D1, production. Trades: 2023H2 has a1, a2, a3, b1, b2 (a4 is out); 2024 has c1; 2025 has d1.
# Fill wins (pnl > 0): 2023H2 4 of 5, 2024 1 of 1, 2025 0 of 1. Mid wins (pnl_mid > 0): 2023H2 3 of 5, 2024 0 of 1, 2025 0 of 1.
D1_HEADER = "| arm | period | structure | trades | win % at F fills | win % at mid |"
D1_LINES = [
    "| production | 2025 | all | 1 | 0.00 | 0.00 |",
    "| production | 2025 | BFLY-P | 1 | 0.00 | 0.00 |",
    "| production | 2025 | BFLY-P5 | 0 | n/a | n/a |",
    "| production | 2025 | CND-PS | 0 | n/a | n/a |",
    "| production | 2025 | CTR5 | 0 | n/a | n/a |",
    "| production | 2025 | RAMP7 | 0 | n/a | n/a |",
    "| production | 2025 | TWIN-P | 0 | n/a | n/a |",
    "| production | 2025 | TWIN-P5 | 0 | n/a | n/a |",
    "| production | 2023H2 | all | 5 | 80.00 | 60.00 |",
    "| production | 2023H2 | BFLY-P | 3 | 100.00 | 66.67 |",
    "| production | 2023H2 | BFLY-P5 | 0 | n/a | n/a |",
    "| production | 2023H2 | CND-PS | 0 | n/a | n/a |",
    "| production | 2023H2 | CTR5 | 2 | 50.00 | 50.00 |",
    "| production | 2023H2 | RAMP7 | 0 | n/a | n/a |",
    "| production | 2023H2 | TWIN-P | 0 | n/a | n/a |",
    "| production | 2023H2 | TWIN-P5 | 0 | n/a | n/a |",
    "| production | 2024 | all | 1 | 100.00 | 0.00 |",
    "| production | 2024 | BFLY-P | 0 | n/a | n/a |",
    "| production | 2024 | BFLY-P5 | 0 | n/a | n/a |",
    "| production | 2024 | CND-PS | 0 | n/a | n/a |",
    "| production | 2024 | CTR5 | 1 | 100.00 | 0.00 |",
    "| production | 2024 | RAMP7 | 0 | n/a | n/a |",
    "| production | 2024 | TWIN-P | 0 | n/a | n/a |",
    "| production | 2024 | TWIN-P5 | 0 | n/a | n/a |",
]

# D2 over the seven pooled production rows (a1-a3, b1, b2, c1, d1). Fill returns: .01 .02 .03 .05 -.03 .02 0.00; mid returns:
# .02 .03 -.02 0.00 .10 -.01 0.00; predictions .01 .02 .03 .01 .04 .05 .04 (predicted mid = predicted fill, both costs 1.0).
# Pooled Spearman: F -11.5 / sqrt(27 x 27.5) = -0.422; mid -5.5 / sqrt(27 x 27.5) = -0.202.
# Within structure x year: (BFLY-P, 2023) has 3 rows, rho +1 at fill and -0.5 at mid; (CTR5, 2023) has 2 rows, rho -1 at fill and +1 at mid;
# the one-row cells are undefined and drop out. Fill: (3 x 1 + 2 x -1) / 5 = 0.200; mid: (3 x -0.5 + 2 x 1) / 5 = 0.100.
# 2023 (5 rows): fill -4.5 / sqrt(95) = -0.462, mid 3.5 / sqrt(95) = 0.359. 2024 and 2025 have one row each: n/a.
D2_HEADER = "| arm | predicted vs realised | trades | pooled | within structure x year (event-weighted) | 2023 | 2024 | 2025 |"
D2_LINES = [
    "| production | mid vs mid | 7 | -0.202 | 0.100 | 0.359 | n/a | n/a |",
    "| production | mid vs F | 7 | -0.422 | 0.200 | -0.462 | n/a | n/a |",
    "| production | F vs F | 7 | -0.422 | 0.200 | -0.462 | n/a | n/a |",
]

# Quintiles by predicted return: bins {a1, b1} (.01), {a2} (.02), {a3} (.03), {b2, d1} (.04), {c1} (.05); realised means in %.
QUINTILE_HEADER = "| arm | predicted vs realised | quintile | trades | mean predicted % | mean realised % |"
QUINTILE_LINES = [
    "| production | mid vs mid | 1 | 2 | 1.00 | 1.00 |",
    "| production | mid vs mid | 2 | 1 | 2.00 | 3.00 |",
    "| production | mid vs mid | 3 | 1 | 3.00 | -2.00 |",
    "| production | mid vs mid | 4 | 2 | 4.00 | 5.00 |",
    "| production | mid vs mid | 5 | 1 | 5.00 | -1.00 |",
    "| production | mid vs F | 1 | 2 | 1.00 | 3.00 |",
    "| production | mid vs F | 2 | 1 | 2.00 | 2.00 |",
    "| production | mid vs F | 3 | 1 | 3.00 | 3.00 |",
    "| production | mid vs F | 4 | 2 | 4.00 | -1.50 |",
    "| production | mid vs F | 5 | 1 | 5.00 | 2.00 |",
    "| production | F vs F | 1 | 2 | 1.00 | 3.00 |",
    "| production | F vs F | 2 | 1 | 2.00 | 2.00 |",
    "| production | F vs F | 3 | 1 | 3.00 | 3.00 |",
    "| production | F vs F | 4 | 2 | 4.00 | -1.50 |",
    "| production | F vs F | 5 | 1 | 5.00 | 2.00 |",
]


def _write_parts(out, inner, outer):
    """Taken parts of both stages under ``out``, bound to inputs_hash H and scope None."""
    ri.write(out, "inner", "H", None, {"taken_0000": pd.DataFrame(inner)})
    ri.write(out, "outer", "H", None, {"taken_0000": pd.DataFrame(outer)})


def _section(out):
    return diag.section(out, {"inputs_hash": "H", "scope": None}, FACTORS)


def test_d1_table_is_the_literal_win_rates(tmp_path):
    _write_parts(tmp_path, INNER, OUTER)
    lines = _section(tmp_path).splitlines()
    assert D1_HEADER in lines
    for line in D1_LINES:
        assert line in lines


def test_d2_table_is_the_literal_rank_checks(tmp_path):
    _write_parts(tmp_path, INNER, OUTER)
    lines = _section(tmp_path).splitlines()
    assert D2_HEADER in lines
    for line in D2_LINES:
        assert line in lines


def test_quintile_table_is_the_literal_quintile_means(tmp_path):
    _write_parts(tmp_path, INNER, OUTER)
    lines = _section(tmp_path).splitlines()
    assert QUINTILE_HEADER in lines
    for line in QUINTILE_LINES:
        assert line in lines


def test_fewer_than_five_pooled_rows_emit_no_quintiles(tmp_path):
    _write_parts(tmp_path, INNER[:3], OUTER)  # four pair rows: a1, a2, a3 and d1
    assert _section(tmp_path).splitlines()[-1] == "(no rows)"


def test_no_taken_parts_give_empty_tables_with_n_a(tmp_path):
    ri.write(tmp_path, "inner", "H", None, {"exit_flags": pd.DataFrame({"x": [1]})})
    ri.write(tmp_path, "outer", "H", None, {"exit_flags": pd.DataFrame({"x": [1]})})
    lines = _section(tmp_path).splitlines()
    assert "| production | 2025 | all | 0 | n/a | n/a |" in lines
    assert "| production | mid vs mid | 0 | n/a | n/a | n/a | n/a | n/a |" in lines
    assert lines[-1] == "(no rows)"


# Section headings as the report prints them (typed out here, not imported from size_width_diag).
D1_HEAD = "### D1 beside T5: win rate by arm, period and structure"
D2_HEAD = "### D2 beside T5: prediction rank check at fixed width"
Q_HEAD = "### D2 beside T5: predicted quintiles"


def _data_lines(text, head):
    """The data lines of the table under ``head`` (its header and separator dropped)."""
    after_head = text.split(head, 1)[1]
    table_onward = after_head.split("\n\n", 1)[1]
    table = table_onward.split("\n\n", 1)[0]
    return table.splitlines()[2:]


def test_fixture_tables_are_exactly_the_literal_rows(tmp_path):
    _write_parts(tmp_path, INNER, OUTER)
    text = _section(tmp_path)
    assert _data_lines(text, D1_HEAD) == D1_LINES
    assert _data_lines(text, D2_HEAD) == D2_LINES
    assert _data_lines(text, Q_HEAD) == QUINTILE_LINES


def _only_inner(out, rows):
    """The taken rows as the inner part; the outer stage has no taken part (an exit_flags table, as in the no-taken test)."""
    ri.write(out, "inner", "H", None, {"taken_0000": pd.DataFrame(rows)})
    ri.write(out, "outer", "H", None, {"exit_flags": pd.DataFrame({"x": [1]})})


def _two_four(i, exp, xv, **over):
    """A 2024 BFLY-P row (event 2024-02-0i, exit 2024-02-20) with entry costs 1.0 and fill and mid exit both xv; ``over`` replaces fields."""
    return {**_row(f"q{i}", f"2024-02-0{i}", "2024-02-20", "BFLY-P", exp, xv, xv, 0.0, 0.0), **over}


def test_constant_predictions_give_n_a_and_no_quintiles(tmp_path):
    _only_inner(tmp_path, [_two_four(i, 0.02, xv) for i, xv in enumerate((1.01, 1.02, 0.99, 1.03, 0.98), 1)])
    lines = _section(tmp_path).splitlines()
    for pair in ("mid vs mid", "mid vs F", "F vs F"):
        assert f"| production | {pair} | 5 | n/a | n/a | n/a | n/a | n/a |" in lines
    assert lines[-1] == "(no rows)"


FIVE_DISTINCT = [_two_four(i, 0.01 * i, xv) for i, xv in enumerate((1.02, 0.98, 1.01, 1.05, 0.96), 1)]


def test_five_distinct_predictions_give_five_quintile_rows_per_pair(tmp_path):
    _only_inner(tmp_path, FIVE_DISTINCT)
    lines = _section(tmp_path).splitlines()
    for pair in ("mid vs mid", "mid vs F", "F vs F"):
        for line in ("| production | {} | 1 | 1 | 1.00 | 2.00 |", "| production | {} | 2 | 1 | 2.00 | -2.00 |",
                     "| production | {} | 3 | 1 | 3.00 | 1.00 |", "| production | {} | 4 | 1 | 4.00 | 5.00 |",
                     "| production | {} | 5 | 1 | 5.00 | -4.00 |"):
            assert line.format(pair) in lines


def test_four_distinct_predictions_give_no_quintile_rows(tmp_path):
    _only_inner(tmp_path, FIVE_DISTINCT[:4])
    assert _section(tmp_path).splitlines()[-1] == "(no rows)"


def test_a_row_without_a_mid_debit_is_left_out_of_the_mid_pairs(tmp_path):
    _only_inner(tmp_path, [_two_four(1, 0.01, 1.02), _two_four(2, 0.02, 0.98), _two_four(3, 0.03, 1.01, entry_cost_mid=0.0)])
    lines = _section(tmp_path).splitlines()
    assert any(line.startswith("| production | mid vs mid | 2 | ") for line in lines)
    assert any(line.startswith("| production | mid vs F | 2 | ") for line in lines)
    assert any(line.startswith("| production | F vs F | 3 | ") for line in lines)


def test_mid_predictions_rank_differently_from_fill_predictions(tmp_path):
    # Hand derivation, 2024 BFLY-P rows, entry_cost_mid 1.0: pred_fill = exp; pred_mid = (exp + 1) * entry_cost / 1.0 - 1;
    # real_fill = exit_value / entry_cost - 1.
    # A: exp 0.10, cost 1.0, exit 1.30 -> pred_mid 0.10, real 0.30. B: exp 0.00, cost 1.5, exit 1.35 -> pred_mid 0.50, real -0.10.
    # C: exp 0.20, cost 1.0, exit 1.05 -> pred_mid 0.20, real 0.05.
    # Ranks (A, B, C): pred_fill (2, 1, 3); pred_mid (1, 3, 2); real_fill (3, 1, 2).
    # F vs F: rank gaps (-1, 0, 1), sum of squares 2, rho = 1 - 6 x 2 / (3 x 8) = 0.5.
    # mid vs F: rank gaps (-2, 2, 0), sum of squares 8, rho = 1 - 6 x 8 / 24 = -1.
    _only_inner(tmp_path, [_two_four(1, 0.10, 1.30), _two_four(2, 0.00, 1.35, entry_cost=1.5), _two_four(3, 0.20, 1.05)])
    lines = _section(tmp_path).splitlines()
    assert "| production | mid vs F | 3 | -1.000 | -1.000 | n/a | -1.000 | n/a |" in lines
    assert "| production | F vs F | 3 | 0.500 | 0.500 | n/a | 0.500 | n/a |" in lines


def test_predicted_mid_is_the_exit_value_over_the_mid_debit():
    frame = pd.DataFrame([
        {"structure": "BFLY-P", "event_date": pd.Timestamp("2024-05-01"), "exp_pnl_sim": 0.25, "entry_cost": 1.0, "entry_cost_mid": 0.8,
         "exit_value": 1.1, "exit_value_mid": 0.9, "exit_date": pd.Timestamp("2024-05-20")},
        {"structure": "BFLY-P", "event_date": pd.Timestamp("2024-05-01"), "exp_pnl_sim": 0.25, "entry_cost": 1.0, "entry_cost_mid": 0.0,
         "exit_value": 1.1, "exit_value_mid": 0.9, "exit_date": pd.Timestamp("2024-05-20")}])
    got = diag._pairs(frame)
    assert got["pred_fill"].iloc[0] == pytest.approx(0.25)
    assert got["pred_mid"].iloc[0] == pytest.approx(0.5625)  # (0.25 + 1) * 1.0 / 0.8 - 1
    assert got["real_fill"].iloc[0] == pytest.approx(0.1)
    assert got["real_mid"].iloc[0] == pytest.approx(0.125)  # 0.9 / 0.8 - 1
    assert math.isnan(got["pred_mid"].iloc[1]) and math.isnan(got["real_mid"].iloc[1])  # no mid debit: undefined


# ---- refusals, each through assemble: nothing is written -------------------------------------------------------------

def _part(out, stage):
    return next((out / "report_inputs" / stage).glob("taken_*.parquet"))


def _missing_exp(out):
    redo_diag(out, {"inner": _diag_rows("inner").drop(columns="exp_pnl_sim")})


def _changed_bytes(out):
    part = _part(out, "inner")
    part.write_bytes(part.read_bytes() + b"0")


def _missing_part(out):
    _part(out, "inner").unlink()


def _no_receipt(out):
    (out / "receipts" / "report_inputs_inner.json").unlink()


def _other_inputs_hash(out):
    path = out / "receipts" / "report_inputs_inner.json"
    body = _body(path)
    body["inputs_hash"] = "OTHER"
    _rewrite(path, body)


def _duplicate_row(out):
    inner = _diag_rows("inner")
    redo_diag(out, {"inner": pd.concat([inner, inner.iloc[[0]]], ignore_index=True)})


def _nan_exp(out):
    inner = _diag_rows("inner")
    inner.loc[0, "exp_pnl_sim"] = float("nan")
    redo_diag(out, {"inner": inner})


def _other_stage(out):
    path = out / "receipts" / "report_inputs_inner.json"
    body = _body(path)
    body["stage"] = "outer"
    _rewrite(path, body)


def _other_scope(out):
    path = out / "receipts" / "report_inputs_inner.json"
    body = _body(path)
    body["scope"] = "OTHER"
    _rewrite(path, body)


def _symlinked_part(out):
    part = _part(out, "inner")
    target = out / "moved.parquet"
    target.write_bytes(part.read_bytes())
    part.unlink()
    part.symlink_to(target)


def _not_parquet_with_its_digest(out):
    data = b"not a parquet table"
    part = _part(out, "inner")
    part.write_bytes(data)
    path = out / "receipts" / "report_inputs_inner.json"
    body = _body(path)
    body["tables"][part.stem]["sha256"] = hashlib.sha256(data).hexdigest()
    _rewrite(path, body)


REFUSALS = [
    ("missing exp_pnl_sim", _missing_exp, "diag_columns_missing"),
    ("part bytes changed", _changed_bytes, "report_input_changed"),
    ("part missing", _missing_part, "report_input_changed"),
    ("receipt missing", _no_receipt, "tuning_receipt_missing"),
    ("receipt bound to another inputs_hash", _other_inputs_hash, "tuning_receipt_changed"),
    ("receipt bound to another stage", _other_stage, "tuning_receipt_changed"),
    ("receipt bound to another scope", _other_scope, "tuning_receipt_changed"),
    ("part is a symlink", _symlinked_part, "report_input_changed"),
    ("part not parquet but digest matches", _not_parquet_with_its_digest, "report_input_changed"),
    ("duplicate row", _duplicate_row, "diag_rows_invalid"),
    ("NaN exp_pnl_sim", _nan_exp, "diag_rows_invalid"),
]


@pytest.mark.parametrize("mutate, reason", [(c[1], c[2]) for c in REFUSALS], ids=[c[0] for c in REFUSALS])
def test_diagnostic_refusals_write_nothing(tmp_path, mutate, reason):
    _f_run(tmp_path)
    mutate(tmp_path)
    _refused(tmp_path, reason)


def test_decoded_byte_cap_refuses_before_any_decode(tmp_path, monkeypatch):
    _f_run(tmp_path)
    monkeypatch.setattr(diag, "MAX_DECODED_BYTES", 1)  # every part's REQUIRED columns exceed 1 byte

    def no_decode(self, *args, **kwargs):
        raise AssertionError("a part was decoded past the byte cap")

    monkeypatch.setattr(pq.ParquetFile, "read", no_decode)
    _refused(tmp_path, "report_input_too_large")


def test_row_budget_is_aggregate_over_both_stages(tmp_path, monkeypatch):
    _f_run(tmp_path)
    # Inner stage: 2 events x 4 arms x 7 structures = 56 rows; outer: 1 x 4 x 7 = 28. Each alone is within 60; together they are 84.
    monkeypatch.setattr(diag, "MAX_ROWS", 60)
    _refused(tmp_path, "report_input_too_large")


def test_nested_required_columns_refuse_before_any_decode(tmp_path, monkeypatch):
    _f_run(tmp_path)
    rows = _diag_rows("inner")
    rows["event_id"] = rows["event_id"].map(lambda e: [e])  # a list column: its leaf path is event_id.list.element
    rows["arm"] = rows["arm"].map(lambda a: {"label": a})  # a struct column
    redo_diag(tmp_path, {"inner": rows})  # correctly receipted

    def no_decode(self, *args, **kwargs):
        raise AssertionError("a part was decoded with nested required columns")

    monkeypatch.setattr(pq.ParquetFile, "read", no_decode)
    _refused(tmp_path, "report_input_changed")


def _own_inner(out, name, values):
    """The inner taken part with REQUIRED column ``name`` replaced by ``values``, written by pyarrow as it is and correctly receipted."""
    table = pa.Table.from_pandas(_diag_rows("inner"), preserve_index=False)
    table = table.set_column(table.schema.get_field_index(name), name, values)
    shutil.rmtree(out / "report_inputs")
    for stage in ("inner", "outer"):
        (out / "receipts" / f"report_inputs_{stage}.json").unlink()
    part = out / "report_inputs" / "inner" / "taken_0000.parquet"
    part.parent.mkdir(parents=True)
    pq.write_table(table, part)  # dictionary encoding on, as pyarrow writes it by default
    data = part.read_bytes()
    ri.write(out, "inner", "H", None, {"exit_flags": pd.DataFrame({"x": [1]})},
             parts={"taken_0000": {"sha256": hashlib.sha256(data).hexdigest(), "rows": len(table), "bytes": len(data)}})
    ri.write(out, "outer", "H", None, {"taken_0000": _diag_rows("outer")})


def _no_decode_at_all(self, *args, **kwargs):
    raise AssertionError("a part was decoded with a REQUIRED column outside the type allowlist")


# Each REQUIRED column of the diagnostics read is outside the allowlist: fixed_size_binary, a numeric dictionary, a decimal.
OUTSIDE_ALLOWLIST = [
    ("fixed_size_binary", "arm", lambda rows: pa.array([a.encode().ljust(64, b"\0") for a in rows["arm"]], pa.binary(64))),
    # pyarrow reads a stored numeric dictionary back as a plain numeric column (parquet keeps arrow dictionary type only for binary-like values), so it is fixed width (<= 8 bytes, bounded by MAX_ROWS) and allowed.
    ("decimal", "entry_cost", lambda rows: pa.array([Decimal(f"{v:.4f}") for v in rows["entry_cost"]], pa.decimal128(12, 4))),
]


@pytest.mark.parametrize("name, values", [(c[1], c[2]) for c in OUTSIDE_ALLOWLIST], ids=[c[0] for c in OUTSIDE_ALLOWLIST])
def test_column_types_outside_the_allowlist_refuse_before_any_decode(tmp_path, monkeypatch, name, values):
    _f_run(tmp_path)
    _own_inner(tmp_path, name, values(_diag_rows("inner")))  # correctly receipted
    monkeypatch.setattr(pq.ParquetFile, "read", _no_decode_at_all)
    _refused(tmp_path, "report_input_changed")


def test_expanded_dictionary_size_refuses_report_input_too_large(tmp_path, monkeypatch):
    # The arm column repeats one 10000-byte value: dictionary-encoded, so its encoded size is one value; expanded it is 56 values.
    _f_run(tmp_path)
    rows = _diag_rows("inner")
    rows["arm"] = "a" * 10_000
    redo_diag(tmp_path, {"inner": rows})  # correctly receipted
    cap = 40_000
    md = pq.ParquetFile(_part(tmp_path, "inner")).metadata
    required = [md.row_group(i).column(j) for i in range(md.num_row_groups) for j in range(md.num_columns)
                if md.row_group(i).column(j).path_in_schema in diag.REQUIRED]
    arm = [c for c in required if c.path_in_schema == "arm"]
    assert sum(c.total_uncompressed_size for c in required) < cap  # the encoded size is under the cap
    assert any("DICTIONARY" in e for c in arm for e in c.encodings)  # the arm column is dictionary-encoded
    assert md.num_rows * 10_000 > cap  # the expanded arm size is over it
    monkeypatch.setattr(diag, "MAX_DECODED_BYTES", cap)
    # Not proven here that nothing is expanded: pyarrow.Table cannot have to_pandas monkeypatched (a built-in type).
    _refused(tmp_path, "report_input_too_large")


def test_delta_byte_array_part_refuses_report_input_changed(tmp_path):
    _f_run(tmp_path)
    shutil.rmtree(tmp_path / "report_inputs")
    for stage in ("inner", "outer"):
        (tmp_path / "receipts" / f"report_inputs_{stage}.json").unlink()
    rows = _diag_rows("inner")
    part = tmp_path / "report_inputs" / "inner" / "taken_0000.parquet"
    part.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(rows, preserve_index=False), part, use_dictionary=False,
                   column_encoding={"event_id": "DELTA_BYTE_ARRAY"})
    data = part.read_bytes()  # correctly receipted: the digest, bytes and rows of the part as written
    ri.write(tmp_path, "inner", "H", None, {"exit_flags": pd.DataFrame({"x": [1]})},
             parts={"taken_0000": {"sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows), "bytes": len(data)}})
    ri.write(tmp_path, "outer", "H", None, {"taken_0000": _diag_rows("outer")})
    _refused(tmp_path, "report_input_changed")


# ---- the report -----------------------------------------------------------------------------------------------------

def test_an_f_run_report_carries_d1_and_d2(tmp_path):
    _f_run(tmp_path)
    report.assemble(tmp_path)
    text = _text(tmp_path)
    assert "### D1 beside T5: win rate by arm, period and structure" in text
    assert "| arm | period | structure | trades | win % at F fills | win % at mid |" in text
    assert "### D2 beside T5: prediction rank check at fixed width" in text
    assert "### D2 beside T5: predicted quintiles" in text


def test_a_model_a_report_renames_f_in_the_diagnostics(tmp_path):
    _a_run(tmp_path)
    report.assemble(tmp_path)
    text = _text(tmp_path)
    assert "| arm | period | structure | trades | win % at model A fills | win % at mid |" in text
    assert "win % at F fills" not in text and "mid vs model A" in text


def test_a_current_run_report_has_no_diagnostics(tmp_path):
    _write(tmp_path, passing=("A",))
    report.assemble(tmp_path)
    text = _text(tmp_path)
    assert "### D1" not in text and "### D2" not in text


# ---- identity: the simulated exit value does not depend on the fill ----------------------------------------------------

def test_simulated_exit_value_does_not_depend_on_the_fill():
    pool = build_pool(*_tables(), floor=None)
    chunk, prior, cur, _sessions = _two_months()
    sims = sv.simulate(chunk, cur, pool, draws=DRAW)
    half = sv.score_events(chunk, cur, sims, NAME, alpha=0.5).set_index("event_id")
    zero = sv.score_events(chunk, cur, sims, NAME, alpha=0.0).set_index("event_id")
    both = half.index[(half["status"] == "scored") & (zero["status"] == "scored")]
    assert len(both) > 0
    h, z = half.loc[both], zero.loc[both]
    assert (h["entry_cost"] != z["entry_cost"]).all()  # the fills differ
    np.testing.assert_allclose(((h["exp_pnl_sim"] + 1) * h["entry_cost"]).to_numpy(dtype=float),
                               ((z["exp_pnl_sim"] + 1) * z["entry_cost"]).to_numpy(dtype=float), rtol=1e-12)


def test_hand_built_exit_value_is_fill_independent():
    # Hand derivation, CND-PS at PRED 6 on chunk_of's ladder: spot 100, mid(K) = 1 + 0.01 (K-100)^2, bid/ask = mid -/+ 0.1.
    # Width is 6 / 100 / 2 = 0.03 of spot, so the legs (one contract each) are up1 SELL 103, dn1 SELL 97, up2 BUY 106,
    # dn2 BUY 94; the atm reference leg has quantity 0 and is not traded.
    # Degenerate draw: terminal spot 100 (zero move) and no time value left, so each put is its intrinsic max(K - 100, 0):
    # 94 -> 0, 97 -> 0, 103 -> 3, 106 -> 6.
    # Exit value: the long 106 is sold for +6, the long 94 for +0, the short 103 is bought back for -3, the short 97 for -0:
    # 6 + 0 - 3 - 0 = 3.0.
    # Entry at alpha 0.5 (mids): 2 x 1.36 - 2 x 1.09 = 0.54. At alpha 0.0 (buy at ask, sell at bid): 2 x 1.46 - 2 x 0.99 = 0.94.
    chunk, events = chunk_of(("A", {})), events_for("A")
    grid = np.arange(80.0, 121.0)
    sims = {"A": (grid, np.maximum(grid - 100.0, 0.0))}
    for alpha, cost in ((0.5, 0.54), (0.0, 0.94)):
        row = sv.score_events(chunk, events, sims, NAME, alpha=alpha).iloc[0]
        assert row["status"] == "scored"
        assert row["entry_cost"] == pytest.approx(cost)
        assert (row["exp_pnl_sim"] + 1) * row["entry_cost"] == pytest.approx(3.0, rel=1e-12)


def test_hand_built_exit_value_under_the_f_copy(tmp_path):
    # The same degenerate draw on the F pricing copy: the F fixtures' E0 is CND-PS at PRED 6 and spot 100. Its legs are the four
    # strikes derived in test_hand_built_exit_value_is_fill_independent (94, 97, 103, 106); the sims grid here is 60 to 140, which
    # covers them, so the exit value is the one derived there.
    # Only the entry debit is the F one (fair-value fills, the same at every alpha); the exit value stays 3.0.
    fq, chunk = _setup(tmp_path, _tight_frames(), DEFAULT_PLAN)
    events = F_EVENTS.iloc[[0]]
    grid = np.arange(60.0, 141.0)
    sims = {"E0": (grid, np.maximum(grid - 100.0, 0.0))}
    copy = seam.load(fills=ff.FFills(fq))
    for alpha in (0.5, 0.0):
        row = copy.score_events(chunk, events, sims, NAME, alpha=alpha).iloc[0]
        assert row["status"] == "scored"
        assert (row["exp_pnl_sim"] + 1) * row["entry_cost"] == pytest.approx(3.0, rel=1e-12)


# ---- D1 with two labels: A (BFLY-P at arm "0.75", CTR5 at "1.0") and E (every structure at arm "E") -----------------------

A_FACTORS = {**{n: 1.0 for n in NAMES}, "BFLY-P": 0.75}
E_FACTORS = {n: "E" for n in NAMES}
E_ROWS = [  # arm "E" rows, added to a local copy of INNER
    _row("e1", "2023-09-05", "2023-09-25", "BFLY-P", 0.04, 1.04, 1.05, 4.0, -1.0, arm="E"),
    _row("e2", "2024-01-10", "2024-01-25", "CTR5", 0.02, 0.98, 1.01, -2.0, 1.0, arm="E"),
    _row("e3", "2025-06-01", "2025-06-20", "BFLY-P", 0.03, 1.03, 1.02, 1.0, 1.0, arm="E"),
]
# Label A, by hand: BFLY-P takes only a1's arm "0.75" row (fill 9.0, mid 9.0); CTR5 takes b1 (5.0, 0.0), b2 (-3.0, 10.0) in 2023H2
# and c1 (2.0, -1.0) in 2024; d1 (BFLY-P, arm 1.0) and a2, a3, a4 (BFLY-P, arm 1.0) are not taken.
A_LINES = [
    "| A | 2025 | all | 0 | n/a | n/a |",
    "| A | 2025 | BFLY-P | 0 | n/a | n/a |",
    "| A | 2023H2 | all | 3 | 66.67 | 66.67 |",
    "| A | 2023H2 | BFLY-P | 1 | 100.00 | 100.00 |",
    "| A | 2023H2 | CTR5 | 2 | 50.00 | 50.00 |",
    "| A | 2024 | all | 1 | 100.00 | 0.00 |",
    "| A | 2024 | BFLY-P | 0 | n/a | n/a |",
    "| A | 2024 | CTR5 | 1 | 100.00 | 0.00 |",
]
# Label E, by hand: only the three arm "E" rows. e1 (4.0, -1.0) in 2023H2 for BFLY-P; e2 (-2.0, 1.0) in 2024 for CTR5;
# e3 (1.0, 1.0) in 2025 for BFLY-P. d1 (arm 1.0) and a1's arm "0.75" row are not taken.
E_LINES = [
    "| E | 2023H2 | all | 1 | 100.00 | 0.00 |",
    "| E | 2023H2 | BFLY-P | 1 | 100.00 | 0.00 |",
    "| E | 2024 | all | 1 | 0.00 | 100.00 |",
    "| E | 2024 | CTR5 | 1 | 0.00 | 100.00 |",
    "| E | 2025 | all | 1 | 100.00 | 100.00 |",
    "| E | 2025 | BFLY-P | 1 | 100.00 | 100.00 |",
]


def test_d1_labels_take_their_own_arm_and_e_takes_only_e_rows(tmp_path):
    _write_parts(tmp_path, INNER + E_ROWS, OUTER)
    text = diag.section(tmp_path, {"inputs_hash": "H", "scope": None}, {"A": A_FACTORS, "E": E_FACTORS})
    lines = text.splitlines()
    for line in A_LINES + E_LINES:
        assert line in lines
    assert "| A | 2023H2 | BFLY-P | 3 | 100.00 | 66.67 |" not in lines  # what the arm 1.0 BFLY-P rows would give
    after_d1 = text.split(diag.D2_HEAD, 1)[1]  # the D2 and quintile tables
    assert [line for line in after_d1.splitlines() if line.startswith("| E |")] == []


def test_report_gives_each_label_its_own_factors(tmp_path, monkeypatch):
    # Hand-derived from the F run's tuning bodies: production is 1.0 everywhere; A is every structure at 0.75; B is every structure
    # alone at 1.0; D is TWIN-P and TWIN-P5 at 1.25 and the rest at 1.0; E is "E" everywhere. C is not a diagnostic label.
    seen = {}

    def capture(out, inner, labels_factors, windows):
        seen.update(labels_factors)
        return ""

    monkeypatch.setattr(diag, "section", capture)
    _f_run(tmp_path)
    report.assemble(tmp_path)
    assert seen == {
        "production": {"BFLY-P": 1.0, "BFLY-P5": 1.0, "CND-PS": 1.0, "CTR5": 1.0, "RAMP7": 1.0, "TWIN-P": 1.0, "TWIN-P5": 1.0},
        "A": {"BFLY-P": 0.75, "BFLY-P5": 0.75, "CND-PS": 0.75, "CTR5": 0.75, "RAMP7": 0.75, "TWIN-P": 0.75, "TWIN-P5": 0.75},
        "B": {"BFLY-P": 1.0, "BFLY-P5": 1.0, "CND-PS": 1.0, "CTR5": 1.0, "RAMP7": 1.0, "TWIN-P": 1.0, "TWIN-P5": 1.0},
        "D": {"BFLY-P": 1.0, "BFLY-P5": 1.0, "CND-PS": 1.0, "CTR5": 1.0, "RAMP7": 1.0, "TWIN-P": 1.25, "TWIN-P5": 1.25},
        "E": {"BFLY-P": "E", "BFLY-P5": "E", "CND-PS": "E", "CTR5": "E", "RAMP7": "E", "TWIN-P": "E", "TWIN-P5": "E"},
    }
