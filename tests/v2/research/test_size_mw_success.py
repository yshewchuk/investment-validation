"""EXP-191 S5: the pure pass bar and recommendation order, on hand-built full-grid fixtures and hand-written oracles."""
import copy
import re
from pathlib import Path

import pytest
import yaml

from experiments import size_mw_success as mw
from experiments import size_width_success as sws

MODELS = ["M0", "BC", "M3", "E-log", "N-log", "Q_raw"]
WIDTHS = ["P", "A", "D", "B", "E"]
PERIODS = ["2023H2", "2024", "2025"]
STRUCTS = ["TWIN-P", "TWIN-P5", "CND-PS", "BFLY-P", "BFLY-P5", "RAMP7", "CTR5"]
EXPECTED_KEYS = [("M0", "A"), ("M0", "D"), ("M0", "B"), ("M0", "E"),
                 ("BC", "P"), ("BC", "A"), ("BC", "D"), ("BC", "B"), ("BC", "E"),
                 ("M3", "P"), ("M3", "A"), ("M3", "D"), ("M3", "B"), ("M3", "E"),
                 ("E-log", "P"), ("E-log", "A"), ("E-log", "D"), ("E-log", "B"), ("E-log", "E"),
                 ("N-log", "P"), ("N-log", "A"), ("N-log", "D"), ("N-log", "B"), ("N-log", "E"),
                 ("Q_raw", "P"), ("Q_raw", "A"), ("Q_raw", "D"), ("Q_raw", "B"), ("Q_raw", "E")]
SPEC = Path(__file__).resolve().parents[3] / "experiments" / "EXP-191_model_x_width_short_vol" / "spec.yaml"

REF_ACCT = (0.10, 0.10, -0.05)   # account returns for (2023H2, 2024, 2025) of the reference (M0, P)
PASS_ACCT = (0.20, 0.20, 0.05)   # hand-written passing candidate: beats the reference in all three periods
FAIL_ACCT = (-1.0, -1.0, -1.0)


def _cell(acct, struct):
    """A cell with account returns ``acct`` for (2023H2, 2024, 2025) and every structure at ``struct`` in each period."""
    return {p: {"account": {"total_return": x, "trades": 100},
                "structures": {n: {"total_return": struct} for n in STRUCTS}}
            for p, x in zip(PERIODS, acct)}


def _passing():
    """Passing candidate: account 0.20/0.20/0.05 beats 0.10/0.10/-0.05; 2025 structures 0.02 beat 0.01 (none lost)."""
    return _cell(PASS_ACCT, 0.02)


def _results(over=None):
    """Full grid: every cell failing (-1.0 everywhere) except the reference (M0, P), then ``over`` applied."""
    grid = {m: {w: _cell(FAIL_ACCT, -1.0) for w in WIDTHS} for m in MODELS}
    grid["M0"]["P"] = _cell(REF_ACCT, 0.01)
    for (m, w), cell in (over or {}).items():
        grid[m][w] = cell
    return grid


def _breakevens():
    """2025 breakeven 0.25 for every model and width (the reference's 0.25 included)."""
    return {m: {w: {"2025": 0.25} for w in WIDTHS} for m in MODELS}


def _summary(same_k=False):
    """A complete E summary over the seven structures, same_k set for all of them."""
    return {n: {"same_k": same_k} for n in STRUCTS}


def _e_all():
    """A complete not-same_k E summary for every model."""
    return {m: _summary(False) for m in MODELS}


def _all_passing():
    """Every candidate cell passing (the reference is left to the default)."""
    return {(m, w): _passing() for m in MODELS for w in WIDTHS if (m, w) != ("M0", "P")}


def _table():
    """The default pass table: every candidate failing."""
    return mw.pass_table(_results(), _breakevens(), {})


# --- passing, and the period checks ---

def test_passing_cell_passes_and_is_recommended():
    table = mw.pass_table(_results({("M0", "A"): _passing()}), _breakevens(), {})
    row = table[("M0", "A")]
    assert row["passed"] is True
    assert row["fails"] == []
    assert row["positive"] == {"2023H2": True, "2024": True, "2025": True}
    assert row["positive_ok"] is True
    assert mw.recommend(table) == ("M0", "A")


@pytest.mark.parametrize("early", [{"2023H2": None, "2024": None},
                                   {"2023H2": float("nan"), "2024": float("nan")},
                                   {}],
                         ids=["none", "nan", "absent"])
def test_missing_early_breakevens_do_not_raise(early):
    # only the 2025 breakeven is read by the rule; the 2023H2/2024 entries are validated but may be missing
    be = {m: {w: {"2025": 0.25, **early} for w in WIDTHS} for m in MODELS}
    row = mw.pass_table(_results({("M0", "A"): _passing()}), be, {})[("M0", "A")]
    assert row["passed"] is True
    assert row["fails"] == []


@pytest.mark.parametrize("ret_2025", [0.0, -0.01])
def test_non_positive_2025_fails_even_though_it_beats_reference(ret_2025):
    # reference 2025 is -0.05, so 0.0 and -0.01 both beat it; 2023H2 and 2024 are positive
    table = mw.pass_table(_results({("M0", "A"): _cell((0.20, 0.20, ret_2025), 0.02)}), _breakevens(), {})
    row = table[("M0", "A")]
    assert row["passed"] is False
    assert row["positive_ok"] is False
    assert row["fails"] == ["not_positive_2025"]
    assert mw.recommend(table) is None


def test_one_negative_early_period_above_reference_passes():
    # reference lowered to -0.5 in 2023H2 and 2024; candidate -0.1 beats it, 2024 and 2025 positive
    over = {("M0", "P"): _cell((-0.5, -0.5, -0.05), 0.01), ("M0", "A"): _cell((-0.1, 0.20, 0.05), 0.02)}
    row = mw.pass_table(_results(over), _breakevens(), {})[("M0", "A")]
    assert row["passed"] is True
    assert row["positive_ok"] is True
    assert row["fails"] == []


def test_two_negative_early_periods_fail_positive_periods():
    # candidate -0.1 and -0.1 beat the lowered reference (-0.5); only 2025 is positive
    over = {("M0", "P"): _cell((-0.5, -0.5, -0.05), 0.01), ("M0", "A"): _cell((-0.1, -0.1, 0.05), 0.02)}
    row = mw.pass_table(_results(over), _breakevens(), {})[("M0", "A")]
    assert row["passed"] is False
    assert row["positive_ok"] is False
    assert row["fails"] == ["positive_periods"]


def _set_2025(value):
    """A mutator that sets the candidate's 2025 account total_return to ``value``."""
    def mutate(cell):
        cell["2025"]["account"]["total_return"] = value
    return mutate


@pytest.mark.parametrize("mutate", [_set_2025(None), _set_2025(float("nan")), _set_2025(float("inf")),
                                    lambda c: c["2025"].pop("account"), lambda c: c.pop("2025")],
                         ids=["none", "nan", "inf", "account_absent", "period_absent"])
def test_missing_or_non_finite_2025_return_fails(mutate):
    cell = _passing()
    mutate(cell)
    row = mw.pass_table(_results({("M0", "A"): cell}), _breakevens(), {})[("M0", "A")]
    assert row["positive"]["2025"] is False
    assert "missing_2025" in row["fails"]
    assert "not_positive_2025" in row["fails"]
    assert row["passed"] is False


def test_whole_candidate_cell_none_fails():
    row = mw.pass_table(_results({("M0", "A"): None}), _breakevens(), {})[("M0", "A")]
    assert row["passed"] is False
    assert row["positive"] == {"2023H2": False, "2024": False, "2025": False}
    assert "missing_2025" in row["fails"]


def test_reference_cell_none_fails_every_candidate():
    over = _all_passing()
    over[("M0", "P")] = None
    table = mw.pass_table(_results(over), _breakevens(), _e_all())
    assert not any(row["passed"] for row in table.values())
    assert mw.recommend(table) is None


# --- tie, breakeven, guard, E ---

def test_tie_with_reference_in_one_period_fails():
    # 2024 equals the reference's 0.10, which is not a strict beat
    row = mw.pass_table(_results({("M0", "A"): _cell((0.20, 0.10, 0.05), 0.02)}), _breakevens(), {})[("M0", "A")]
    assert row["fails"] == ["not_beat_2024"]
    assert row["passed"] is False
    assert row["positive_ok"] is True


def test_breakeven_exactly_at_margin_passes():
    # reference 0.25 + margin 0.05 = 0.30
    be = _breakevens()
    be["M0"]["A"] = {"2025": 0.30}
    row = mw.pass_table(_results({("M0", "A"): _passing()}), be, {})[("M0", "A")]
    assert row["passed"] is True
    assert row["fails"] == []


def test_breakeven_over_margin_fails():
    # 0.31 is above 0.30
    be = _breakevens()
    be["M0"]["A"] = {"2025": 0.31}
    row = mw.pass_table(_results({("M0", "A"): _passing()}), be, {})[("M0", "A")]
    assert row["passed"] is False
    assert row["fails"] == ["breakeven_margin"]


def test_candidate_breakeven_absent_fails():
    be = _breakevens()
    del be["M0"]["A"]
    row = mw.pass_table(_results({("M0", "A"): _passing()}), be, {})[("M0", "A")]
    assert row["fails"] == ["breakeven_not_available"]
    assert row["passed"] is False


def test_reference_breakeven_absent_fails():
    be = _breakevens()
    del be["M0"]["P"]
    row = mw.pass_table(_results({("M0", "A"): _passing()}), be, {})[("M0", "A")]
    assert row["fails"] == ["breakeven_not_available"]
    assert row["passed"] is False


@pytest.mark.parametrize("lost, passed", [(2, True), (3, False)])
def test_structure_guard_allows_two_lost_in_2025(lost, passed):
    cell = _passing()
    for n in STRUCTS[:lost]:
        cell["2025"]["structures"][n]["total_return"] = 0.0   # below the reference's 0.01
    row = mw.pass_table(_results({("M0", "A"): cell}), _breakevens(), {})[("M0", "A")]
    assert row["passed"] is passed
    assert row["fails"] == ([] if passed else ["guard"])


def _miss_structure(cell, i):
    """Make STRUCTS[i] missing in 2025: total_return None (i=0), entry removed (i=1), or total_return NaN (i=2)."""
    structs = cell["2025"]["structures"]
    if i == 0:
        structs[STRUCTS[0]]["total_return"] = None
    elif i == 1:
        del structs[STRUCTS[1]]
    else:
        structs[STRUCTS[2]]["total_return"] = float("nan")


@pytest.mark.parametrize("n, passed", [(2, True), (3, False)])
def test_missing_2025_structures_count_as_lost(n, passed):
    # EXP-189 rule: a missing 2025 structure return counts as a loss
    cell = _passing()
    for i in range(n):
        _miss_structure(cell, i)
    row = mw.pass_table(_results({("M0", "A"): cell}), _breakevens(), {})[("M0", "A")]
    assert row["lost_structures"] == n
    assert row["passed"] is passed
    assert row["fails"] == ([] if passed else ["guard"])


def test_e_with_one_same_k_structure_fails():
    summary = {n: {"same_k": n == "TWIN-P"} for n in STRUCTS}
    row = mw.pass_table(_results({("M0", "E"): _passing()}), _breakevens(), {"M0": summary})[("M0", "E")]
    assert row["fails"] == ["same_k"]
    assert row["passed"] is False


def test_e_with_complete_not_same_k_summary_passes():
    row = mw.pass_table(_results({("M0", "E"): _passing()}), _breakevens(), {"M0": _summary(False)})[("M0", "E")]
    assert row["passed"] is True


def test_e_without_summary_fails():
    row = mw.pass_table(_results({("M0", "E"): _passing()}), _breakevens(), {})[("M0", "E")]
    assert row["fails"] == ["e_summary_missing"]
    assert row["passed"] is False


def test_same_k_summary_does_not_affect_model_a():
    over = {("M0", "A"): _passing(), ("M0", "E"): _passing()}
    table = mw.pass_table(_results(over), _breakevens(), {"M0": _summary(True)})
    assert table[("M0", "A")]["passed"] is True
    assert table[("M0", "A")]["fails"] == []
    assert table[("M0", "E")]["fails"] == ["same_k"]


# --- keys and order ---

def test_table_keys_are_the_29_candidates_in_order():
    table = mw.pass_table(_results(), _breakevens(), {})
    assert list(table) == EXPECTED_KEYS and len(table) == 29
    assert ("M0", "P") not in table


def test_constants_are_the_literal_orders():
    assert mw.MODEL_ORDER == ("M0", "BC", "M3", "E-log", "N-log", "Q_raw")
    assert mw.WIDTH_ORDER == ("P", "A", "D", "B", "E")
    assert mw.REFERENCE == ("M0", "P")


def test_all_passing_recommends_first_candidate():
    table = mw.pass_table(_results(_all_passing()), _breakevens(), _e_all())
    assert mw.recommend(table) == ("M0", "A")


def test_model_order_beats_width_order():
    # ("M0", "E") comes before ("BC", "P") because the model is compared first
    over = {("M0", "E"): _passing(), ("BC", "P"): _passing()}
    table = mw.pass_table(_results(over), _breakevens(), {"M0": _summary(False)})
    assert mw.recommend(table) == ("M0", "E")


def test_within_model_d_beats_b_and_p_beats_a():
    table = mw.pass_table(_results({("M0", "D"): _passing(), ("M0", "B"): _passing()}), _breakevens(), {})
    assert mw.recommend(table) == ("M0", "D")
    table = mw.pass_table(_results({("BC", "A"): _passing(), ("BC", "P"): _passing()}), _breakevens(), {})
    assert mw.recommend(table) == ("BC", "P")


def test_later_model_does_not_beat_earlier_even_with_larger_return():
    big = _cell((9.0, 9.0, 9.0), 9.0)
    table = mw.pass_table(_results({("M3", "A"): _passing(), ("E-log", "A"): _cell((5.0, 5.0, 5.0), 5.0),
                                    ("N-log", "A"): big}), _breakevens(), {})
    assert mw.recommend(table) == ("M3", "A")
    table = mw.pass_table(_results({("E-log", "A"): _passing(), ("N-log", "A"): big}), _breakevens(), {})
    assert mw.recommend(table) == ("E-log", "A")


def test_recommend_ignores_insertion_order():
    table = mw.pass_table(_results({("BC", "A"): _passing(), ("N-log", "D"): _passing()}), _breakevens(), {})
    reversed_table = dict(reversed(list(table.items())))
    assert mw.recommend(table) == ("BC", "A")
    assert mw.recommend(reversed_table) == ("BC", "A")


def test_none_passing_recommends_no_change():
    assert mw.recommend(_table()) is None


# --- R1: malformed inputs for pass_table ---

def _edit(fn, target="results"):
    """(results, breakevens, e_summaries) from fresh defaults, with ``fn`` applied to the ``target`` argument."""
    args = {"results": _results(), "breakevens": _breakevens(), "e_summaries": {}}
    fn(args[target])
    return args["results"], args["breakevens"], args["e_summaries"]


BAD_INPUTS = [
    ("results None", (None, _breakevens(), {})),
    ("breakevens list", (_results(), [], {})),
    ("e_summaries str", (_results(), _breakevens(), "x")),
    ("results missing a model", _edit(lambda r: r.pop("BC"))),
    ("results extra model", _edit(lambda r: r.update(Q={w: None for w in WIDTHS}))),
    ("results missing a width", _edit(lambda r: r["M3"].pop("D"))),
    ("results extra width", _edit(lambda r: r["M3"].update(C=None))),
    ("cell = 5", _edit(lambda r: r["BC"].update(A=5))),
    ("period = 'x'", _edit(lambda r: r["BC"]["A"].update({"2025": "x"}))),
    ("account = []", _edit(lambda r: r["BC"]["A"]["2025"].update(account=[]))),
    ("account total_return '0.1'",
     _edit(lambda r: r["BC"]["A"]["2025"]["account"].update(total_return="0.1"))),
    ("account total_return True",
     _edit(lambda r: r["BC"]["A"]["2025"]["account"].update(total_return=True))),
    ("structure total_return 'x'",
     _edit(lambda r: r["BC"]["A"]["2025"]["structures"]["TWIN-P"].update(total_return="x"))),
    ("unknown breakevens model", _edit(lambda b: b.update(Q={}), "breakevens")),
    ("unknown breakevens width", _edit(lambda b: b["M0"].update(C={"2025": 0.25}), "breakevens")),
    ("breakeven 2025 '0.2'", _edit(lambda b: b["BC"]["A"].update({"2025": "0.2"}), "breakevens")),
    ("breakeven 2024 'bad'", _edit(lambda b: b["BC"]["A"].update({"2024": "bad"}), "breakevens")),
    ("breakeven 2023H2 []", _edit(lambda b: b["BC"]["A"].update({"2023H2": []}), "breakevens")),
    ("breakeven 2023H2 True", _edit(lambda b: b["BC"]["A"].update({"2023H2": True}), "breakevens")),
    ("unknown e_summaries model", _edit(lambda e: e.update(Q={}), "e_summaries")),
    ("e_summaries entry 3", _edit(lambda e: e.update(M0=3), "e_summaries")),
    ("same_k 'False'", _edit(lambda e: e.update(M0={"TWIN-P": {"same_k": "False"}}), "e_summaries")),
    ("last model Q_raw malformed",
     _edit(lambda r: r["Q_raw"]["E"]["2025"]["account"].update(total_return=True))),
]


@pytest.mark.parametrize("args", [case[1] for case in BAD_INPUTS], ids=[case[0] for case in BAD_INPUTS])
def test_malformed_input_raises_value_error(args):
    with pytest.raises(ValueError):
        mw.pass_table(*args)


# --- R1: malformed tables for recommend ---

def test_recommend_rejects_non_dict():
    with pytest.raises(ValueError):
        mw.recommend([])


def test_recommend_rejects_removed_row():
    table = _table()
    del table[("M0", "A")]
    with pytest.raises(ValueError):
        mw.recommend(table)


def test_recommend_rejects_extra_key():
    table = _table()
    table[("M0", "P")] = {"passed": False}
    with pytest.raises(ValueError):
        mw.recommend(table)


def test_recommend_rejects_row_without_bool_passed():
    table = _table()
    table[("N-log", "E")] = {"passed": 1}
    with pytest.raises(ValueError):
        mw.recommend(table)


def test_recommend_checks_every_row_before_choosing():
    # ("M0", "A") passes, but a later malformed row must still raise: a partial table never recommends
    table = mw.pass_table(_results(_all_passing()), _breakevens(), _e_all())
    table[("N-log", "E")] = {}
    with pytest.raises(ValueError):
        mw.recommend(table)


# --- spec and purity ---

def test_constants_match_spec_yaml():
    bar = yaml.safe_load(SPEC.read_text())["pass_bar"]
    assert bar["relative"]["max_breakeven_margin_2025"] == sws.MARGIN
    assert bar["relative"]["max_structures_lost_2025"] == sws.MAX_LOST
    assert set(bar["relative"]["beats_reference_in"]) == set(sws.PERIODS)
    assert bar["absolute"]["min_periods"] == mw.MIN_POSITIVE
    assert bar["absolute"]["required_periods"] == list(mw.REQUIRED_POSITIVE)
    assert bar["absolute"]["return_strictly_above"] == 0
    assert yaml.safe_load(SPEC.read_text())["recommendation"]["width_order"] == list(mw.WIDTH_ORDER)


def test_inputs_are_not_mutated():
    results, breakevens, e_summaries = _results(_all_passing()), _breakevens(), _e_all()
    before = copy.deepcopy((results, breakevens, e_summaries))
    table = mw.pass_table(results, breakevens, e_summaries)
    mw.recommend(table)
    assert (results, breakevens, e_summaries) == before


# --- polish: unknown keys, guard tie, per-model routing, last candidate ---

def test_renamed_2025_key_with_trailing_space_fails_closed():
    cell = _passing()
    cell["2025 "] = cell.pop("2025")
    row = mw.pass_table(_results({("M0", "A"): cell}), _breakevens(), {})[("M0", "A")]
    assert row["positive"]["2025"] is False
    assert row["passed"] is False
    assert "missing_2025" in row["fails"]
    assert "not_positive_2025" in row["fails"]


def test_extra_unknown_period_key_is_ignored():
    cell = _passing()
    cell["2022"] = "junk"
    row = mw.pass_table(_results({("M0", "A"): cell}), _breakevens(), {})[("M0", "A")]
    assert row["passed"] is True
    assert row["fails"] == []


def test_structure_equal_to_reference_is_not_lost():
    # all seven 2025 structures at 0.01, equal to the reference's 0.01: a tie is not a loss
    cell = _passing()
    for n in STRUCTS:
        cell["2025"]["structures"][n]["total_return"] = 0.01
    row = mw.pass_table(_results({("M0", "A"): cell}), _breakevens(), {})[("M0", "A")]
    assert row["lost_structures"] == 0
    assert row["passed"] is True


def test_e_summary_routes_per_model():
    over = {("M0", "E"): _passing(), ("BC", "E"): _passing()}
    table = mw.pass_table(_results(over), _breakevens(), {"M0": _summary(True), "BC": _summary(False)})
    assert table[("M0", "E")]["fails"] == ["same_k"]
    assert table[("BC", "E")]["passed"] is True
    table = mw.pass_table(_results(over), _breakevens(), {"M0": _summary(False), "BC": _summary(True)})
    assert table[("M0", "E")]["passed"] is True
    assert table[("BC", "E")]["fails"] == ["same_k"]


def test_breakeven_routes_per_model():
    be = _breakevens()
    be["M3"]["A"] = {"2025": 0.31}
    table = mw.pass_table(_results({("M3", "A"): _passing(), ("BC", "A"): _passing()}), be, {})
    assert table[("M3", "A")]["fails"] == ["breakeven_margin"]
    assert table[("BC", "A")]["passed"] is True


def test_reference_breakeven_taken_only_from_m0_p():
    # the reference breakeven is 0.25 from (M0, P); BC's own P breakeven of 0.90 must not be used
    be = _breakevens()
    be["M0"]["P"] = {"2025": 0.25}
    be["BC"]["P"] = {"2025": 0.90}
    be["BC"]["A"] = {"2025": 0.31}
    table = mw.pass_table(_results({("BC", "A"): _passing()}), be, {})
    assert table[("BC", "A")]["fails"] == ["breakeven_margin"]
    assert table[("BC", "A")]["passed"] is False


def test_only_e_log_d_passes_in_table():
    table = mw.pass_table(_results({("E-log", "D"): _passing()}), _breakevens(), {})
    assert [k for k, r in table.items() if r["passed"]] == [("E-log", "D")]


def test_last_candidate_alone_is_recommended():
    table = mw.pass_table(_results({("Q_raw", "E"): _passing()}), _breakevens(), {"Q_raw": _summary(False)})
    assert mw.recommend(table) == ("Q_raw", "E")


def test_q_raw_ranks_after_every_other_model_even_at_a_preferred_width():
    # Q10 (2026-11-30): Q_raw is last. A passing Q_raw at P (the first width) loses to a passing N-log at E (the last width).
    table = mw.pass_table(_results({("Q_raw", "P"): _passing(), ("N-log", "E"): _passing()}), _breakevens(), {"N-log": _summary(False)})
    assert mw.recommend(table) == ("N-log", "E")


def test_only_q_raw_passing_recommends_q_raw_at_p():
    table = mw.pass_table(_results({("Q_raw", "P"): _passing(), ("Q_raw", "A"): _passing()}), _breakevens(), {})
    assert mw.recommend(table) == ("Q_raw", "P")


def test_model_order_is_the_full_spec_yaml_list():
    assert list(mw.MODEL_ORDER) == yaml.safe_load(SPEC.read_text())["recommendation"]["model_order"]


# --- missing structure returns: a missing reference return counts as lost (EXP-189 rule) ---

@pytest.mark.parametrize("n, passed", [(2, True), (3, False)])
def test_missing_reference_structures_count_as_lost(n, passed):
    results = _results({("M0", "A"): _passing()})
    for i in range(n):
        _miss_structure(results["M0"]["P"], i)
    row = mw.pass_table(results, _breakevens(), {})[("M0", "A")]
    assert row["lost_structures"] == n
    assert row["passed"] is passed
    assert row["fails"] == ([] if passed else ["guard"])


@pytest.mark.parametrize("side", ["candidate", "reference"])
@pytest.mark.parametrize("how", ["none", "absent"])
def test_absent_structure_map_on_either_side_loses_all_seven(side, how):
    results = _results({("M0", "A"): _passing()})
    cell = results["M0"]["A"] if side == "candidate" else results["M0"]["P"]
    if how == "none":
        cell["2025"]["structures"] = None
    else:
        del cell["2025"]["structures"]
    row = mw.pass_table(results, _breakevens(), {})[("M0", "A")]
    assert row["lost_structures"] == 7
    assert "guard" in row["fails"] and row["passed"] is False


# --- explicit None along the input path: accepted, and the row fails closed ---

def test_a_none_period_fails_closed_on_missing_2025():
    results = _results({("M0", "A"): _passing()})
    results["M0"]["A"]["2025"] = None
    row = mw.pass_table(results, _breakevens(), {})[("M0", "A")]
    assert row["passed"] is False
    assert sorted(row["fails"]) == ["guard", "missing_2025", "not_positive_2025"]


def test_a_none_account_fails_closed_on_missing_2025():
    results = _results({("M0", "A"): _passing()})
    results["M0"]["A"]["2025"]["account"] = None
    row = mw.pass_table(results, _breakevens(), {})[("M0", "A")]
    assert row["passed"] is False
    assert sorted(row["fails"]) == ["missing_2025", "not_positive_2025"]
    assert row["lost_structures"] == 0


def test_one_none_structure_entry_counts_as_one_lost_structure():
    results = _results({("M0", "A"): _passing()})
    results["M0"]["A"]["2025"]["structures"]["TWIN-P"] = None
    row = mw.pass_table(results, _breakevens(), {})[("M0", "A")]
    assert row["lost_structures"] == 1
    assert row["passed"] is True and row["fails"] == []


@pytest.mark.parametrize("hole", [lambda b: b.__setitem__("BC", None), lambda b: b["BC"].__setitem__("A", None)],
                         ids=["model_none", "cell_none"])
def test_a_none_breakeven_is_not_available_for_that_arm_only(hole):
    breakevens = _breakevens()
    hole(breakevens)
    table = mw.pass_table(_results({("BC", "A"): _passing(), ("M0", "A"): _passing()}), breakevens, {})
    assert table[("BC", "A")]["fails"] == ["breakeven_not_available"]
    assert table[("BC", "A")]["passed"] is False
    assert table[("M0", "A")]["passed"] is True


def test_a_none_e_summary_for_the_model_fails_the_e_candidate():
    row = mw.pass_table(_results({("M0", "E"): _passing()}), _breakevens(), {"M0": None})[("M0", "E")]
    assert row["fails"] == ["e_summary_missing"] and row["passed"] is False


def test_a_none_structure_in_an_e_summary_fails_the_e_candidate():
    summary = _summary(False)
    summary["TWIN-P"] = None
    row = mw.pass_table(_results({("M0", "E"): _passing()}), _breakevens(), {"M0": summary})[("M0", "E")]
    assert row["fails"] == ["e_summary_missing"] and row["passed"] is False


# --- ValueError messages name the offending path ---

@pytest.mark.parametrize("args, fragment", [
    ((None, _breakevens(), {}), "results must be a dict"),
    (_edit(lambda r: r["M3"].pop("D")), "results['M3'] must have exactly the keys"),
    (_edit(lambda r: r["BC"]["A"]["2025"]["account"].update(total_return=True)),
     "results['BC']['A']['2025']['account']['total_return'] must be a real number"),
    (_edit(lambda b: b["BC"]["A"].update({"2025": "0.2"}), "breakevens"), "breakevens['BC']['A']['2025'] must be a real number"),
    (_edit(lambda e: e.update(M0={"TWIN-P": {"same_k": "False"}}), "e_summaries"),
     "e_summaries['M0']['TWIN-P']['same_k'] must be a bool"),
    (_edit(lambda e: e.update(M0=3), "e_summaries"), "e_summaries['M0'] must be a dict"),
], ids=["results_none", "missing_width", "bool_total_return", "string_breakeven", "non_bool_same_k", "e_summary_int"])
def test_malformed_input_message_names_the_path(args, fragment):
    with pytest.raises(ValueError, match=re.escape(fragment)):
        mw.pass_table(*args)


def test_inputs_are_checked_results_first_then_breakevens_then_e_summaries():
    with pytest.raises(ValueError, match=r"^results must be a dict"):
        mw.pass_table(None, [], "x")
    with pytest.raises(ValueError, match=r"^breakevens must be a dict"):
        mw.pass_table(_results(), [], "x")


@pytest.mark.parametrize("bad, fragment", [
    ([], "table must be a dict"),
    (None, "table must be a dict"),
], ids=["list", "none"])
def test_recommend_rejects_a_non_dict_table(bad, fragment):
    with pytest.raises(ValueError, match=re.escape(fragment)):
        mw.recommend(bad)


def test_recommend_names_the_missing_candidate_key():
    table = _table()
    del table[("M0", "A")]
    with pytest.raises(ValueError, match="exactly the candidate keys"):
        mw.recommend(table)


def test_recommend_names_the_row_without_a_bool_passed():
    table = _table()
    table[("N-log", "E")] = {"passed": 1}
    with pytest.raises(ValueError, match=re.escape("row for ('N-log', 'E') must be a dict with a bool 'passed'")):
        mw.recommend(table)


# --- model-local accounts and structures: a mix-up across models fails these ---

@pytest.mark.parametrize("failing", [("M0", "A"), ("BC", "A")])
def test_the_structure_guard_is_applied_per_model(failing):
    passing = ("BC", "A") if failing == ("M0", "A") else ("M0", "A")
    bad = _passing()
    for n in STRUCTS[:3]:
        bad["2025"]["structures"][n]["total_return"] = 0.0
    table = mw.pass_table(_results({failing: bad, passing: _passing()}), _breakevens(), {})
    assert table[failing]["lost_structures"] == 3
    assert table[failing]["fails"] == ["guard"] and table[failing]["passed"] is False
    assert table[passing]["lost_structures"] == 0
    assert table[passing]["fails"] == [] and table[passing]["passed"] is True


@pytest.mark.parametrize("failing", [("M0", "A"), ("BC", "A")])
def test_the_account_return_is_compared_per_model(failing):
    passing = ("BC", "A") if failing == ("M0", "A") else ("M0", "A")
    bad = _cell((0.20, -0.5, 0.05), 0.02)   # 2024 account -0.5 does not beat the reference's 0.10
    table = mw.pass_table(_results({failing: bad, passing: _passing()}), _breakevens(), {})
    assert table[failing]["beats"]["2024"] is False
    assert table[failing]["fails"] == ["not_beat_2024"] and table[failing]["passed"] is False
    assert table[passing]["beats"] == {"2023H2": True, "2024": True, "2025": True}
    assert table[passing]["passed"] is True


# --- purity: no shared state, no mutation, no output ---

def test_two_identical_calls_return_equal_tables():
    first = mw.pass_table(_results(_all_passing()), _breakevens(), _e_all())
    second = mw.pass_table(_results(_all_passing()), _breakevens(), _e_all())
    assert first == second
    for table in (first, second):
        assert list(table) == EXPECTED_KEYS
        assert all(row["passed"] is True and row["fails"] == [] for row in table.values())
        assert mw.recommend(table) == ("M0", "A")


def test_mutating_a_returned_row_changes_no_later_result():
    results, breakevens, e_summaries = _results({("M0", "A"): _passing()}), _breakevens(), {}
    before = copy.deepcopy((results, breakevens, e_summaries))
    table = mw.pass_table(results, breakevens, e_summaries)
    table[("M0", "A")]["fails"].append("junk")
    table[("M0", "A")]["positive"]["2025"] = False
    table[("M0", "A")]["beats"]["2024"] = False
    assert (results, breakevens, e_summaries) == before
    fresh = mw.pass_table(results, breakevens, e_summaries)
    assert fresh[("M0", "A")]["fails"] == [] and fresh[("M0", "A")]["passed"] is True
    assert fresh[("M0", "A")]["positive"]["2025"] is True and fresh[("M0", "A")]["beats"]["2024"] is True


def test_recommend_does_not_mutate_the_table():
    table = mw.pass_table(_results(_all_passing()), _breakevens(), _e_all())
    before = copy.deepcopy(table)
    assert mw.recommend(table) == ("M0", "A")
    assert table == before


def test_pass_table_and_recommend_write_nothing(capsys):
    table = mw.pass_table(_results(_all_passing()), _breakevens(), _e_all())
    mw.recommend(table)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
