"""EXP-188 widening W1: the windows block parser. Every expected value is a hand-written literal, never computed by the module."""
import copy
import datetime

import pytest

from engine.v2.ops.errors import OpsError
from experiments import experiment_windows as ew

SHIFTED = {"data_start": "2019-01-01", "emit_from": "2019-07-01", "inner_end": "2021-01-01", "outer_year": 2021,
           "periods": [{"name": "2019H2", "start": "2019-07-01", "end": "2020-01-01"},
                       {"name": "2020", "start": "2020-01-01", "end": "2021-01-01"},
                       {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}]}


def _spec(edit):
    """A copy of the shifted spec with ``edit(block)`` applied to its windows block."""
    spec = {"windows": copy.deepcopy(SHIFTED)}
    edit(spec["windows"])
    return spec


def test_shifted_block_yields_the_literal_windows():
    windows = ew.parse_windows({"windows": SHIFTED})
    assert windows.inner == ("2019-01-01", "2021-01-01")
    assert windows.outer == ("2021-01-01", "2022-01-01")
    assert windows.warmup_start == "2020-07-01"
    assert windows.outer_end == "2022-01-01"
    assert windows.block() == SHIFTED


def test_block_is_a_fresh_json_safe_dict_that_round_trips():
    windows = ew.parse_windows({"windows": SHIFTED})
    first = windows.block()
    first["periods"].append({"name": "x", "start": "1", "end": "2"})
    assert windows.block() == SHIFTED  # the returned dict does not alias the stored periods
    assert ew.parse_windows({"windows": windows.block()}) == windows


def test_registered_windows_are_the_2023_to_2025_literals():
    assert ew.REGISTERED.inner == ("2023-01-01", "2025-01-01")
    assert ew.REGISTERED.outer == ("2025-01-01", "2026-01-01")
    assert ew.REGISTERED.warmup_start == "2024-07-01"
    assert ew.REGISTERED.emit_from == "2023-07-01"
    assert ew.REGISTERED.outer_year == 2025


def _drop_block(spec):
    del spec["windows"]


def _extra_key(block):
    block["extra"] = 1


def _missing_key(block):
    del block["periods"]


def _unquoted_date(block):
    block["data_start"] = datetime.date(2019, 1, 1)


def _compact_date(block):
    block["data_start"] = "20190101"


def _day_not_one(block):
    block["emit_from"] = "2019-07-02"


def _bool_year(block):
    block["outer_year"] = True


def _inner_end_mismatch(block):
    block["inner_end"] = "2020-01-01"


def _emit_equal_to_data_start(block):
    block["emit_from"] = "2019-01-01"


def _emit_at_inner_end(block):
    block["emit_from"] = "2021-01-01"


def _data_start_after_warmup(block):
    block["data_start"] = "2020-08-01"  # after warmup_start 2020-07-01, so rule 5 fails; emit_from and periods stay contiguous
    block["emit_from"] = "2020-09-01"
    block["periods"] = [{"name": "2020Sep-Dec", "start": "2020-09-01", "end": "2021-01-01"},
                        {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"}]


def _year_out_of_range(block):
    block["outer_year"] = 2201  # above 2200, so rule 3 fails; every other field is consistent with 2201
    block["data_start"] = "2199-01-01"
    block["emit_from"] = "2199-07-01"
    block["inner_end"] = "2201-01-01"
    block["periods"] = [{"name": "2199H2-2200", "start": "2199-07-01", "end": "2201-01-01"},
                        {"name": "2201", "start": "2201-01-01", "end": "2202-01-01"}]


def _empty_periods(block):
    block["periods"] = []


def _duplicate_name(block):
    block["periods"][1]["name"] = "2019H2"


def _gap(block):
    block["periods"][1]["start"] = "2020-02-01"


def _overlap(block):
    block["periods"][1]["start"] = "2019-12-01"


def _wrong_first_start(block):
    block["periods"][0]["start"] = "2019-08-01"


def _wrong_last_end(block):
    block["periods"][2]["end"] = "2021-12-01"


def _last_period_not_the_outer_year(block):
    block["periods"] = [{"name": "2019H2-2020H1", "start": "2019-07-01", "end": "2020-07-01"},
                        {"name": "2020H2-2021", "start": "2020-07-01", "end": "2022-01-01"}]


def _non_dict_period(block):
    block["periods"][0] = "2019H2"


REFUSALS = [
    ("windows-missing", _drop_block),
    ("windows-extra-key", _extra_key),
    ("windows-missing-key", _missing_key),
    ("unquoted-date-object", _unquoted_date),
    ("compact-date", _compact_date),
    ("day-not-one", _day_not_one),
    ("bool-outer-year", _bool_year),
    ("year-out-of-range", _year_out_of_range),
    ("inner-end-mismatch", _inner_end_mismatch),
    ("emit-from-equal-data-start", _emit_equal_to_data_start),
    ("emit-from-at-inner-end", _emit_at_inner_end),
    ("data-start-after-warmup", _data_start_after_warmup),
    ("empty-periods", _empty_periods),
    ("duplicate-period-name", _duplicate_name),
    ("period-gap", _gap),
    ("period-overlap", _overlap),
    ("wrong-first-start", _wrong_first_start),
    ("wrong-last-end", _wrong_last_end),
    ("last-period-not-outer-year", _last_period_not_the_outer_year),
    ("non-dict-period", _non_dict_period),
]


@pytest.mark.parametrize("edit", [case[1] for case in REFUSALS], ids=[case[0] for case in REFUSALS])
def test_every_failed_rule_refuses_as_windows_invalid(edit):
    if edit is _drop_block:
        spec = {}
    else:
        spec = _spec(edit)
    with pytest.raises(OpsError) as caught:
        ew.parse_windows(spec)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"


@pytest.mark.parametrize("spec", [{"windows": []}, {"windows": "2019"}, None, []], ids=["list", "string", "none", "bare-list"])
def test_a_spec_or_windows_that_is_not_an_object_refuses(spec):
    with pytest.raises(OpsError) as caught:
        ew.parse_windows(spec)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"


@pytest.mark.parametrize("edit", [_bool_year, _year_out_of_range], ids=["bool-outer-year", "year-out-of-range"])
def test_outer_year_outside_the_int_range_fails_rule_3(edit):
    with pytest.raises(OpsError) as caught:
        ew.parse_windows(_spec(edit))
    assert "rule 3" in str(caught.value)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"


def test_data_start_after_warmup_fails_rule_5():
    with pytest.raises(OpsError) as caught:
        ew.parse_windows(_spec(_data_start_after_warmup))
    assert "rule 5" in str(caught.value)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"
