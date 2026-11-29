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


def _period_start_equals_end(block):
    block["periods"][0]["end"] = "2019-07-01"  # the first period is empty; every other field stays valid


def _period_start_after_end(block):
    block["periods"][0]["end"] = "2019-06-01"  # the first period ends before it starts


def _empty_period_name(block):
    block["periods"][0]["name"] = ""


def _non_string_period_name(block):
    block["periods"][0]["name"] = 2019


def _bad_period_start_date(block):
    block["periods"][1]["start"] = "2020-01-02"  # not the first of a month; period 0 is untouched and valid


def _bad_period_end_date(block):
    block["periods"][1]["end"] = "2021-02-30"  # not a real date


def _year_1899(block):
    block["outer_year"] = 1899  # below 1900, so rule 3 fails; every other field is consistent with 1899
    block["data_start"] = "1898-01-01"
    block["emit_from"] = "1898-07-01"
    block["inner_end"] = "1899-01-01"
    block["periods"] = [{"name": "1898H2", "start": "1898-07-01", "end": "1899-01-01"},
                        {"name": "1899", "start": "1899-01-01", "end": "1900-01-01"}]


# (case id, edit, the one rule the edit violates). Each edit leaves every earlier rule satisfied, so the named rule is the first to fire.
REFUSALS = [
    ("windows-missing", _drop_block, 1),
    ("windows-extra-key", _extra_key, 1),
    ("windows-missing-key", _missing_key, 1),
    ("unquoted-date-object", _unquoted_date, 2),
    ("compact-date", _compact_date, 2),
    ("day-not-one", _day_not_one, 2),
    ("bool-outer-year", _bool_year, 3),
    ("year-out-of-range", _year_out_of_range, 3),
    ("inner-end-mismatch", _inner_end_mismatch, 4),
    ("emit-from-equal-data-start", _emit_equal_to_data_start, 5),
    ("emit-from-at-inner-end", _emit_at_inner_end, 5),
    ("data-start-after-warmup", _data_start_after_warmup, 5),
    ("empty-periods", _empty_periods, 6),
    ("duplicate-period-name", _duplicate_name, 6),
    ("non-dict-period", _non_dict_period, 6),
    ("period-gap", _gap, 7),
    ("period-overlap", _overlap, 7),
    ("wrong-first-start", _wrong_first_start, 7),
    ("wrong-last-end", _wrong_last_end, 7),
    ("last-period-not-outer-year", _last_period_not_the_outer_year, 7),
    ("period-start-equals-end", _period_start_equals_end, 6),
    ("period-start-after-end", _period_start_after_end, 6),
    ("empty-period-name", _empty_period_name, 6),
    ("non-string-period-name", _non_string_period_name, 6),
    ("bad-period-start-date", _bad_period_start_date, 2),
    ("bad-period-end-date", _bad_period_end_date, 2),
    ("outer-year-1899", _year_1899, 3),
]


@pytest.mark.parametrize("edit, rule", [(case[1], case[2]) for case in REFUSALS], ids=[case[0] for case in REFUSALS])
def test_every_failed_rule_refuses_as_windows_invalid(edit, rule):
    if edit is _drop_block:
        spec = {}
    else:
        spec = _spec(edit)
    with pytest.raises(OpsError) as caught:
        ew.parse_windows(spec)
    assert f"rule {rule}:" in str(caught.value)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"


@pytest.mark.parametrize("spec", [{"windows": []}, {"windows": "2019"}, None, []], ids=["list", "string", "none", "bare-list"])
def test_a_spec_or_windows_that_is_not_an_object_refuses(spec):
    with pytest.raises(OpsError) as caught:
        ew.parse_windows(spec)
    assert "rule 1:" in str(caught.value)
    assert caught.value.code == "INVALID_EXPERIMENT_SPEC"
    assert caught.value.problem.details["reason"] == "windows_invalid"
