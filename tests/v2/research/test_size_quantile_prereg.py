from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest
import yaml

from engine.v2.models.frozen_state_io import read_bounded_state
from engine.v2.ops.errors import OpsError
from experiments import lib, size_quantile_prereg
from experiments.size_quantile_prereg import check_id_free, load_spec
from experiments.size_quantile_stage_a import stage_a_windows

REAL_SPEC = size_quantile_prereg.SPEC_PATH
STAMP = "2026-11-25T12:00:00+00:00"


def _write_spec(case, *, settled=True, drop_stage_b=False, **changes):
    """Re-dump the real EXP-190 spec.yaml into ``case``: stage_b status set explicitly (settled, or pending_decisions
    when settled=False) and a stamp unless told otherwise."""
    spec = yaml.safe_load(read_bounded_state(REAL_SPEC, 1 << 20).decode("utf-8"))
    spec["stage_b"] = {**spec["stage_b"], "status": "settled" if settled else "pending_decisions"}
    if settled:
        spec["preregistered_at"] = STAMP
    if drop_stage_b:
        spec.pop("stage_b")
    spec["amendments"] = []
    spec.update(changes)
    path = case / "spec.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    return path


def _digest(spec_path):
    spec = yaml.safe_load(read_bounded_state(Path(spec_path), 1 << 20).decode("utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"spec at {spec_path} did not parse to a mapping")
    return lib.spec_hash(spec)


def _planned_row(digest, **overrides):
    row = {
        "id": "EXP-190",
        "spec_hash": digest,
        "date": "2026-11-25",
        "stage": "planned",
        "oos_mean_mid": "",
        "sharpe_trade": "",
        "promoted": "False",
    }
    row.update(overrides)
    return row


def _write_ledger(path, rows):
    lib.ledger_append(rows, path=path)
    return path


def _run_log_path(case):
    return case / "results" / "run_log.jsonl"


def _check(case, spec_path, ledger_path, experiments_dir=None):
    """The guard with the run log under ``case``; the experiments dir defaults to the one holding the spec."""
    experiments_dir = Path(spec_path).parents[1] if experiments_dir is None else experiments_dir
    return size_quantile_prereg.require_preregistration(
        spec_path=spec_path, ledger_path=ledger_path, run_log_path=_run_log_path(case),
        experiments_dir=experiments_dir)


def _own_experiments(case):
    """A tmp experiments dir holding exactly one EXP-190_* directory."""
    exps = case / "exps"
    (exps / "EXP-190_x").mkdir(parents=True, exist_ok=True)
    return exps


def _own_dir(case):
    """The registered location of the EXP-190 spec under a tmp case: exps/EXP-190_x/spec.yaml."""
    return _own_experiments(case) / "EXP-190_x"


def _real_ledger(path):
    """A ledger with the five PLANNED rows the real spec needs: the original, A1, A1b, A1c, and the spec itself."""
    spec = yaml.safe_load(read_bounded_state(REAL_SPEC, 1 << 20).decode("utf-8"))
    digests = [lib.spec_hash({**spec, "amendments": spec["amendments"][:n]}) for n in range(len(spec["amendments"]) + 1)]
    return _write_ledger(path, [_planned_row(digest) for digest in digests])


def refusal(callable_):
    try:
        callable_()
    except OpsError as exc:
        assert exc.code == "EXPERIMENT_IDENTITY_CONFLICT"
        return exc.problem.details["reason"]
    raise AssertionError("expected an OpsError refusal, got a normal return")


# --------------------------------------------------------------------------
# require_preregistration: refusals and the receipt (settled tmp spec)
# --------------------------------------------------------------------------


def test_missing_ledger_file_is_planned_row_missing(tmp_path):
    spec = _write_spec(_own_dir(tmp_path))
    ledger = tmp_path / "LEDGER.csv"
    assert refusal(lambda: _check(tmp_path, spec, ledger)) == "planned_row_missing"


def test_planned_row_of_the_right_hash_gives_a_checked_receipt(tmp_path):
    spec = _write_spec(_own_dir(tmp_path))
    digest = _digest(spec)
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(digest)])
    receipt = _check(tmp_path, spec, ledger)
    assert receipt["spec_hash_checked"] is True
    assert receipt["spec_hash"] == digest


def test_wrong_hash_is_spec_hash_mismatch(tmp_path):
    spec = _write_spec(_own_dir(tmp_path))
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row("0" * 64)])
    assert refusal(lambda: _check(tmp_path, spec, ledger)) == "spec_hash_mismatch"


def test_two_planned_rows_are_ambiguous(tmp_path):
    spec = _write_spec(_own_dir(tmp_path))
    digest = _digest(spec)
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(digest), _planned_row(digest)])
    assert refusal(lambda: _check(tmp_path, spec, ledger)) == "planned_row_ambiguous"


def test_planned_row_for_another_id_only_is_planned_row_missing(tmp_path):
    spec = _write_spec(_own_dir(tmp_path))
    digest = _digest(spec)
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(digest, id="EXP-189")])
    assert refusal(lambda: _check(tmp_path, spec, ledger)) == "planned_row_missing"


def test_declared_amendment_needs_two_planned_rows(tmp_path):
    spec = _write_spec(_own_dir(tmp_path), amendments=["a"])
    digest = _digest(spec)
    exps = _own_experiments(tmp_path)
    one = _write_ledger(tmp_path / "ONE.csv", [_planned_row(digest)])
    assert refusal(lambda: _check(tmp_path, spec, one, exps)) == "planned_row_ambiguous"
    two = _write_ledger(tmp_path / "TWO.csv", [_planned_row(digest), _planned_row(digest)])
    assert _check(tmp_path, spec, two, exps)["spec_hash_checked"] is True


def test_spec_id_changed_to_exp_189_is_spec_id_mismatch(tmp_path):
    spec = _write_spec(_own_dir(tmp_path), id="EXP-189")
    ledger = tmp_path / "LEDGER.csv"
    assert refusal(lambda: _check(tmp_path, spec, ledger)) == "spec_id_mismatch"


def test_null_preregistered_at_is_preregistered_at_missing(tmp_path):
    spec = _write_spec(_own_dir(tmp_path), preregistered_at=None)
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec))])
    assert refusal(lambda: _check(tmp_path, spec, ledger, _own_experiments(tmp_path))) == "preregistered_at_missing"


def test_unparseable_spec_is_spec_unreadable(tmp_path):
    spec = tmp_path / "spec.yaml"
    spec.write_text("id: [unclosed\n")
    assert refusal(lambda: _check(tmp_path, spec, tmp_path / "LEDGER.csv")) == "spec_unreadable"


def test_guard_never_writes_the_ledger_or_registers(tmp_path):
    spec = _write_spec(_own_dir(tmp_path))
    ledger = tmp_path / "LEDGER.csv"
    assert refusal(lambda: _check(tmp_path, spec, ledger)) == "planned_row_missing"
    assert not ledger.exists()
    assert not hasattr(size_quantile_prereg, "register_planned")


def test_successful_check_leaves_the_ledger_bytes_unchanged(tmp_path):
    spec = _write_spec(_own_dir(tmp_path))
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec))])
    before = ledger.read_bytes()
    receipt = _check(tmp_path, spec, ledger, _own_experiments(tmp_path))
    assert receipt["spec_hash_checked"] is True
    assert ledger.read_bytes() == before


# --------------------------------------------------------------------------
# stage_b gate: refuses before the ledger is read
# --------------------------------------------------------------------------


def test_pending_stage_b_refuses_even_with_a_matching_planned_row(tmp_path):
    spec = _write_spec(_own_dir(tmp_path), settled=False)
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec))])
    before = ledger.read_bytes()
    assert refusal(lambda: _check(tmp_path, spec, ledger, _own_experiments(tmp_path))) == "stage_b_pending"
    assert ledger.read_bytes() == before


def test_missing_stage_b_refuses_even_with_a_matching_planned_row(tmp_path):
    spec = _write_spec(_own_dir(tmp_path), drop_stage_b=True)
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec))])
    assert refusal(lambda: _check(tmp_path, spec, ledger, _own_experiments(tmp_path))) == "stage_b_pending"


def test_non_dict_stage_b_refuses_even_with_a_matching_planned_row(tmp_path):
    spec = _write_spec(_own_dir(tmp_path), stage_b="settled")
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec))])
    assert refusal(lambda: _check(tmp_path, spec, ledger, _own_experiments(tmp_path))) == "stage_b_pending"


def test_real_spec_with_a_planned_row_passes_stage_b_and_the_stamp_check(tmp_path):
    # one PLANNED row per amendment plus one: the original spec, then A1, A1b, A1c, then the real spec (with A1d)
    spec = yaml.safe_load(read_bounded_state(REAL_SPEC, 1 << 20).decode("utf-8"))
    original = lib.spec_hash({**spec, "amendments": []})
    with_a1 = lib.spec_hash({**spec, "amendments": spec["amendments"][:1]})
    with_a1b = lib.spec_hash({**spec, "amendments": spec["amendments"][:2]})
    with_a1c = lib.spec_hash({**spec, "amendments": spec["amendments"][:3]})
    ledger = _write_ledger(tmp_path / "LEDGER.csv",
                           [_planned_row(original), _planned_row(with_a1), _planned_row(with_a1b),
                            _planned_row(with_a1c), _planned_row(_digest(REAL_SPEC))])
    receipt = _check(tmp_path, REAL_SPEC, ledger)
    assert receipt["spec_hash_checked"] is True
    assert receipt["spec_hash"] == _digest(REAL_SPEC)
    assert receipt["preregistered_at"] == "2026-11-27 22:03:00+00:00"
    assert receipt["first_run_ts"] is None


def test_real_spec_with_only_four_planned_rows_refuses_planned_row_ambiguous(tmp_path):
    spec = yaml.safe_load(read_bounded_state(REAL_SPEC, 1 << 20).decode("utf-8"))
    original = lib.spec_hash({**spec, "amendments": []})
    with_a1 = lib.spec_hash({**spec, "amendments": spec["amendments"][:1]})
    with_a1b = lib.spec_hash({**spec, "amendments": spec["amendments"][:2]})
    with_a1c = lib.spec_hash({**spec, "amendments": spec["amendments"][:3]})
    ledger = _write_ledger(tmp_path / "LEDGER.csv",
                           [_planned_row(original), _planned_row(with_a1), _planned_row(with_a1b),
                            _planned_row(with_a1c)])
    assert refusal(lambda: _check(tmp_path, REAL_SPEC, ledger)) == "planned_row_ambiguous"


@pytest.mark.parametrize("ledger_text", [None, ",".join(lib.LEDGER_COLUMNS) + "\n"])  # missing file, or header only
def test_real_spec_with_an_empty_ledger_refuses_planned_row_missing(tmp_path, ledger_text):
    ledger = tmp_path / "LEDGER.csv"
    if ledger_text is not None:
        ledger.write_text(ledger_text, encoding="utf-8")
    assert refusal(lambda: _check(tmp_path, REAL_SPEC, ledger)) == "planned_row_missing"


# --------------------------------------------------------------------------
# check_id_free
# --------------------------------------------------------------------------


def _make_experiment(base, name, spec_id):
    case = base / name
    case.mkdir(parents=True)
    (case / "spec.yaml").write_text(yaml.safe_dump({"id": spec_id}))
    return case


def test_check_id_free_returns_the_single_exp_190_dir(tmp_path):
    own = _make_experiment(tmp_path, "EXP-190_x", "EXP-190")
    assert check_id_free(tmp_path) == own


def test_check_id_free_refuses_a_second_exp_190_dir(tmp_path):
    _make_experiment(tmp_path, "EXP-190_x", "EXP-190")
    (tmp_path / "EXP-190_y").mkdir()
    assert refusal(lambda: check_id_free(tmp_path)) == "experiment_id_conflict"


def test_check_id_free_refuses_another_spec_claiming_exp_190(tmp_path):
    _make_experiment(tmp_path, "EXP-190_x", "EXP-190")
    _make_experiment(tmp_path, "EXP-191_z", "EXP-190")
    assert refusal(lambda: check_id_free(tmp_path)) == "experiment_id_conflict"


def test_check_id_free_refuses_when_no_exp_190_dir_exists(tmp_path):
    assert refusal(lambda: check_id_free(tmp_path)) == "experiment_id_conflict"


def test_check_id_free_on_the_real_repo_returns_the_exp_190_dir():
    assert check_id_free().name.startswith("EXP-190_")


def test_check_id_free_refuses_malformed_sibling_that_mentions_exp_190(tmp_path):
    _make_experiment(tmp_path, "EXP-190_x", "EXP-190")
    sibling = tmp_path / "EXP-191_z"
    sibling.mkdir()
    (sibling / "spec.yaml").write_text("id: EXP-190\n: [unclosed")
    assert refusal(lambda: check_id_free(tmp_path)) == "experiment_id_conflict"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_check_id_free_refuses_a_fifo_spec_without_hanging(tmp_path):
    _make_experiment(tmp_path, "EXP-190_x", "EXP-190")
    sibling = tmp_path / "EXP-191_z"
    sibling.mkdir()
    os.mkfifo(sibling / "spec.yaml")
    assert refusal(lambda: check_id_free(tmp_path)) == "experiment_id_conflict"


# --------------------------------------------------------------------------
# the real spec
# --------------------------------------------------------------------------


def test_real_spec_has_the_design_levels_grid_and_settled_stage_b():
    spec, digest = load_spec()
    assert spec["id"] == "EXP-190"
    assert digest == _digest(REAL_SPEC)
    assert spec["levels"] == [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
    assert spec["grid"]["axes"] == {"max_leaf_nodes": [7, 15], "min_samples_leaf": [300, 1000]}
    assert spec["grid"]["fixed"] == {
        "learning_rate": 0.03, "l2_regularization": 10.0, "max_iter": 3000, "early_stopping": True,
        "validation_fraction": 0.1, "n_iter_no_change": 10, "tol": 1.0e-07, "random_state": 0,
    }
    product = {(a, b) for a in spec["grid"]["axes"]["max_leaf_nodes"]
               for b in spec["grid"]["axes"]["min_samples_leaf"]}
    assert len(product) == 4
    assert spec["stage_b"]["status"] == "settled"
    assert spec["stage_b"]["open_decisions"] == {}
    assert spec["preregistered_at"] == "2026-11-27T22:03:00+00:00"


# --------------------------------------------------------------------------
# stage_b and Stage A terms of the real spec (literals, not production modules)
# --------------------------------------------------------------------------

FVF_ID = "735f3e6cb2fa65c303599152cfa6fead2d7950e9bcb367117d50ed25faffc0b7"
MANIFEST_SHA = "17ecc75e84d2e261900eccc3ad79a1cbd065af2d58eabdfebfd49dd75001f75d"
ARMS = {"P0", "E", "W", "LW", "D", "WD", "LWD", "TF", "EQ", "N1", "N2", "ST", "ST0"}
TAUS = ["p10", "p25", "p40", "p50", "p60", "p75"]
CONTROLS = {
    "W": ["P0", "E", "LW"], "D": ["P0", "E"], "EQ": ["P0", "E"], "TF": ["P0", "E"],
    "WD": ["P0", "E", "LWD"], "N1": ["P0", "E", "N2"], "ST": ["ST0"],
}
BOTH = ["centre_peaked", "twin"]


def test_fill_model_is_pinned_to_fvf_literals():
    fill = load_spec()[0]["stage_b"]["fill_model"]
    assert fill["id"] == "F"
    assert fill["fvf_id"] == FVF_ID
    assert fill["carry_dividend_mode"] == "f7_orats_borrow_discrete_dividend"
    assert fill["reingest"]["manifest_sha256"] == MANIFEST_SHA
    assert fill["rate_rules"] == {"rate_out_of_range": "missing", "rate_empty_row": "rate_unknown"}
    assert fill["vol_scale"] == 1.0
    assert fill["rate_scale"] == 0.01
    assert fill["reingest"]["tool_version"] == "4"


def test_arms_taus_and_universe_literals():
    spec = load_spec()[0]
    assert set(spec["stage_b"]["arms"]) == ARMS
    assert spec["stage_b"]["tau"]["set"] == TAUS
    assert spec["stage_b"]["universe"]["centre_peaked"] == ["CND-PS", "BFLY-P", "BFLY-P5", "RAMP7", "CTR5"]
    assert spec["stage_b"]["universe"]["twin"] == ["TWIN-P", "TWIN-P5"]
    assert "10e9" in spec["stage_b"]["universe"]["short_vol_terms"]
    assert "0.25" in spec["stage_b"]["universe"]["short_vol_terms"]
    assert "1e9" in spec["stage_b"]["universe"]["straddle"]


def test_success_rules_partition_the_arms():
    success = load_spec()[0]["stage_b"]["success"]
    assert success["controls"] == CONTROLS
    assert success["judged"] == {
        "W": ["centre_peaked", "twin"],
        "D": ["centre_peaked", "twin"],
        "WD": ["centre_peaked", "twin"],
        "N1": ["centre_peaked", "twin"],
        "EQ": ["centre_peaked", "twin"],
        "TF": ["twin"],
        "ST": ["straddle"],
    }
    assert set(success["judged"]) == set(success["controls"])
    never = set(success["never_candidates"])
    assert never.isdisjoint(success["judged"])
    assert set(success["judged"]) | never == ARMS


def test_selection_and_account_settings_are_literal():
    stage_b = load_spec()[0]["stage_b"]
    assert stage_b["selection_models"]["configuration"] == {
        "loss": "squared_error", "max_leaf_nodes": 7, "min_samples_leaf": 300, "learning_rate": 0.03,
        "l2_regularization": 10.0, "max_iter": 300, "early_stopping": False, "random_state": 0, "tuning": "none",
    }
    assert stage_b["accounts"]["policy"] == {
        "start_equity": 200000, "cap": 0.66, "target_share": 0.25, "expensive_first": True,
    }


def test_spec_hash_covers_stage_b_fill_and_controls():
    spec = load_spec()[0]
    base = lib.spec_hash(spec)
    changed = copy.deepcopy(spec)
    changed["stage_b"]["fill_model"]["fvf_id"] = "0" * 64
    assert lib.spec_hash(changed) != base
    changed = copy.deepcopy(spec)
    changed["stage_b"]["success"]["controls"]["W"] = ["P0", "E"]
    assert lib.spec_hash(changed) != base


def test_stage_a_terms_are_not_changed_by_stage_b():
    spec = load_spec()[0]
    assert set(spec["stage_a"]["settlements"]) == {"status"} | {f"s{i}" for i in range(1, 10)}
    assert "publishes no receipt for that year" in spec["failure_semantics"]["fit_failed"]
    assert "Q_raw" in spec["failure_semantics"]["fit_failed"]
    assert "50-ticker smoke" in spec["real_data_order"]
    assert "admitted event keys only" in spec["real_data_order"]
    assert spec["real_data_order"].index("PLANNED row") < spec["real_data_order"].index("50-ticker smoke")


def test_real_spec_records_the_2026_11_26_decisions():
    spec = load_spec()[0]
    assert spec["distribution_tails"]["min_donors"] == 30
    assert "CRPS ONLY" in spec["distribution_tails"]["rule"]
    assert "thin tail pool," not in spec["failure_semantics"]["abstention"]
    for term in ("y0_none", "POPULATION_COLLAPSED", "training_labels"):
        assert term in spec["walk_forward"]["y0_rule"]
    assert "y0_none" in spec["failure_semantics"]["R1"]
    assert "never paired or scored" in spec["stage_a"]["settlements"]["s4"]
    assert "unsorted fit outputs" in spec["stage_a"]["settlements"]["s9"]
    assert "its own common subset" in spec["stage_a"]["flags"]


def test_real_spec_chain_share_min_is_the_user_lowered_0_30_with_disclosure():
    walk_forward = load_spec()[0]["walk_forward"]
    assert walk_forward["chain_share_min"] == 0.30
    assert walk_forward["chain_share_min_disclosure"] == (
        "chain_share_min lowered from 0.50 (a judgement value set before coverage was counted) to 0.45 by the user "
        "on 2026-11-27, before registration, after the Y0 coverage count (2023 at 47.7%). No outcome or score was "
        "read. The gap is a capture-scope limit: ORATS holds 47 of 50 sampled missing chains, and a chain backfill "
        "is planned separately. Lowered again, from 0.45 to 0.30, by the user on 2026-11-30 (issue 3410, option D; "
        "amendment A1d), AFTER Stage A's original and amended results were seen."
    )


def test_real_spec_walk_starts_in_2021_and_its_windows_block_is_the_stage_a_periods():
    spec = load_spec()[0]
    assert spec["walk_forward"]["y0"] == 2021
    assert stage_a_windows(spec).block() == {
        "data_start": "2023-01-01", "emit_from": "2023-07-01", "inner_end": "2025-01-01", "outer_year": 2025,
        "periods": [{"name": "2023H2", "start": "2023-07-01", "end": "2024-01-01"},
                    {"name": "2024", "start": "2024-01-01", "end": "2025-01-01"},
                    {"name": "2025", "start": "2025-01-01", "end": "2026-01-01"}]}


def test_real_spec_records_the_2026_11_27_decisions():
    spec = load_spec()[0]
    stage_a = spec["stage_a"]
    stage_b = spec["stage_b"]
    donor = spec["baselines"]["donor_eligibility"]
    assert "available_as_of_date is on or before the target's lead-1 decision date" in donor
    assert "experiments/size_pnl_pool.py, engine/pnl_sim.py and EXP-188/189 files do not change" in donor
    assert "donor_eligibility" in spec["baselines"]["B0"]["rule"]
    assert "native full-history" not in spec["baselines"]["B0"]["rule"]
    assert "donor_eligibility" in spec["baselines"]["B3"]["rule"]
    assert "stage_a_years_invalid" in spec["walk_forward"]["y0_late"]
    assert "return to the user" in spec["walk_forward"]["y0_late"]
    assert "Both Q and Q_raw then enter Stage B" in stage_a["verdict"]
    assert "Disclosed, not fixed" in stage_a["anchor_disclosure"]
    assert "Annual folds are cut at the earlier of 1 January" in stage_a["anchor_disclosure"]
    assert spec["code_alignment"].startswith("met")
    assert "the guard does not enforce this stop" in spec["walk_forward"]["y0_late"]
    assert "informational only" in stage_b["arm_roles"]
    assert "never count toward Stage B's success verdict or any adoption" in stage_b["arm_roles"]
    assert "EQ runs only for a passing source" in stage_b["arm_roles"]
    assert "12 if one passed Stage A and 24 if both" in stage_b["success"]["multiplicity"]
    assert "No retry or other buildability fallback" in stage_b["exp189"]["arm_e"]
    assert "must not run until the F6 Stage B amendment" in stage_b["f6_amendment"]["gate"]
    assert "stage_b_amendment_pending" in stage_b["f6_amendment"]["gate"]
    assert set(stage_b["f6_amendment"]["open_until_then"]) == {"residual_pools"}
    assert "stage_b_amendment_pending" in stage_b["failure_semantics"]["R1"]
    aggregation = stage_b["tau"]["aggregation"]
    assert "objective = (1 + r_2023H2) * (1 + r_2024) - 1" in aggregation
    assert "must exit before 2025" in aggregation
    assert "a period with no trades returns 0" in aggregation
    assert "if either 1 + r <= 0 the objective is -1" in aggregation
    assert "100-trade minimum (over the whole window) and the tie rules are unchanged" in aggregation
    assert "capital tied up across the period boundary" in aggregation
    assert "whole-contract re-rounding" in aggregation
    assert "combined by tau.aggregation" in stage_b["tau"]["windows"]["2025"]
    raw = read_bounded_state(REAL_SPEC, 1 << 20).decode("utf-8")
    assert "open_decisions.stage_b_arms" not in raw
    assert "open_decisions.buildability_fallback" not in raw
    assert "open_decisions.tau_window_aggregation" not in raw


# --------------------------------------------------------------------------
# a widened new-id spec (EXP-192) under its own <id>_ directory
# --------------------------------------------------------------------------


def _widened(base, dirname="EXP-192_x", spec_id="EXP-192"):
    """A settled copy of the EXP-190 spec with its id changed, at base/<dirname>/spec.yaml."""
    case = base / dirname
    case.mkdir(parents=True)
    return _write_spec(case, id=spec_id)


def test_a_new_id_spec_in_its_own_directory_passes_with_its_own_planned_row(tmp_path):
    exps = tmp_path / "exps"
    spec = _widened(exps)
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec), id="EXP-192")])
    receipt = _check(tmp_path, spec, ledger, exps)
    assert receipt["spec_hash_checked"] is True
    assert receipt["spec_hash"] == _digest(spec)


def test_a_new_id_spec_with_only_an_exp_190_planned_row_is_planned_row_missing(tmp_path):
    exps = tmp_path / "exps"
    spec = _widened(exps)
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec))])
    assert refusal(lambda: _check(tmp_path, spec, ledger, exps)) == "planned_row_missing"


def test_an_exp_190_spec_ignores_an_exp_192_planned_row(tmp_path):
    spec = _write_spec(_own_dir(tmp_path))
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec), id="EXP-192")])
    assert refusal(lambda: _check(tmp_path, spec, ledger, _own_experiments(tmp_path))) == "planned_row_missing"


def test_the_same_spec_outside_an_id_directory_is_spec_id_mismatch(tmp_path):
    spec = _widened(tmp_path / "exps")
    other = tmp_path / "other"
    other.mkdir()
    copied = other / "spec.yaml"
    copied.write_text(spec.read_text(encoding="utf-8"), encoding="utf-8")
    assert refusal(lambda: _check(tmp_path, copied, tmp_path / "LEDGER.csv")) == "spec_id_mismatch"


def test_a_second_directory_for_the_new_id_is_experiment_id_conflict(tmp_path):
    exps = tmp_path / "exps"
    spec = _widened(exps)
    (exps / "EXP-192_y").mkdir()
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec), id="EXP-192")])
    assert refusal(lambda: _check(tmp_path, spec, ledger, exps)) == "experiment_id_conflict"


def test_a_sibling_spec_claiming_the_new_id_is_experiment_id_conflict(tmp_path):
    exps = tmp_path / "exps"
    spec = _widened(exps)
    sibling = exps / "EXP-191_z"
    sibling.mkdir()
    (sibling / "spec.yaml").write_text(yaml.safe_dump({"id": "EXP-192"}))
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec), id="EXP-192")])
    assert refusal(lambda: _check(tmp_path, spec, ledger, exps)) == "experiment_id_conflict"


def test_main_check_forwards_the_spec_path(monkeypatch, tmp_path):
    recorded = []
    monkeypatch.setattr(size_quantile_prereg, "require_preregistration",
                        lambda **kwargs: recorded.append(kwargs) or {"spec_hash_checked": True})
    spec = tmp_path / "EXP-192_x" / "spec.yaml"
    assert size_quantile_prereg.main(["--check", "--spec-path", str(spec)]) == 0
    assert recorded == [{"spec_path": spec}]


def test_main_check_without_the_option_uses_the_registered_spec(monkeypatch):
    recorded = []
    monkeypatch.setattr(size_quantile_prereg, "require_preregistration",
                        lambda **kwargs: recorded.append(kwargs) or {"spec_hash_checked": True})
    assert size_quantile_prereg.main(["--check"]) == 0
    assert recorded == [{"spec_path": REAL_SPEC}]


# --------------------------------------------------------------------------
# near-miss ids and an unparseable sibling
# --------------------------------------------------------------------------


@pytest.mark.parametrize("spec_id", ["EXP-19", "EXP-1920", "exp-192", "EXP-192 ", "EXP-19A", 192],
                         ids=["two_digits", "four_digits", "lowercase", "trailing_space", "letter_suffix", "int"])
def test_near_miss_spec_ids_in_their_own_directory_refuse_spec_id_mismatch(tmp_path, spec_id):
    case = tmp_path / f"{spec_id}_x"
    case.mkdir()
    spec = _write_spec(case, id=spec_id)
    assert refusal(lambda: load_spec(spec)) == "spec_id_mismatch"


def test_unparseable_sibling_that_mentions_the_new_id_refuses(tmp_path):
    exps = tmp_path / "exps"
    (exps / "EXP-192_x").mkdir(parents=True)
    sibling = exps / "EXP-191_z"
    sibling.mkdir()
    (sibling / "spec.yaml").write_text("id: EXP-192\n: [unclosed")
    assert refusal(lambda: check_id_free(exps, "EXP-192")) == "experiment_id_conflict"


def test_unparseable_sibling_that_mentions_only_exp_190_does_not_refuse_the_new_id(tmp_path):
    exps = tmp_path / "exps"
    own = exps / "EXP-192_x"
    own.mkdir(parents=True)
    sibling = exps / "EXP-191_z"
    sibling.mkdir()
    (sibling / "spec.yaml").write_text("id: EXP-190\n: [unclosed")
    assert check_id_free(exps, "EXP-192") == own


# --------------------------------------------------------------------------
# the guarded spec must be the registered file, not a copy (spec_location_mismatch)
# --------------------------------------------------------------------------


def test_a_byte_identical_copy_outside_the_experiments_dir_is_spec_location_mismatch(tmp_path):
    # the copy's PLANNED hash matches the ledger's last row; only its location is wrong
    exps = _own_experiments(tmp_path)
    copied = tmp_path / "copy" / "spec.yaml"
    copied.parent.mkdir()
    copied.write_bytes(REAL_SPEC.read_bytes())
    ledger = _real_ledger(tmp_path / "LEDGER.csv")
    assert refusal(lambda: _check(tmp_path, copied, ledger, exps)) == "spec_location_mismatch"


def test_a_copy_in_a_second_exp_190_directory_under_another_parent_is_spec_location_mismatch(tmp_path):
    exps = _own_experiments(tmp_path)
    copied = tmp_path / "other" / "EXP-190_x" / "spec.yaml"
    copied.parent.mkdir(parents=True)
    copied.write_bytes(REAL_SPEC.read_bytes())
    ledger = _real_ledger(tmp_path / "LEDGER.csv")
    assert refusal(lambda: _check(tmp_path, copied, ledger, exps)) == "spec_location_mismatch"


def test_registered_location_passes_then_an_earlier_run_log_refuses_preregistered_after_run(tmp_path):
    exps = _own_experiments(tmp_path)
    spec = _write_spec(_own_dir(tmp_path))
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec))])
    receipt = size_quantile_prereg.require_preregistration(spec_path=spec, ledger_path=ledger, experiments_dir=exps)
    assert receipt["spec_hash_checked"] is True and receipt["first_run_ts"] is None
    run_log = spec.parent / "results" / "run_log.jsonl"
    run_log.parent.mkdir()
    run_log.write_text('{"ts": "2026-11-25T11:00:00+00:00"}\n', encoding="utf-8")  # one hour before STAMP
    assert refusal(lambda: size_quantile_prereg.require_preregistration(
        spec_path=spec, ledger_path=ledger, experiments_dir=exps)) == "preregistered_after_run"


def test_a_copy_of_the_new_id_outside_its_directory_is_spec_location_mismatch(tmp_path):
    exps = tmp_path / "exps"
    spec = _widened(exps)
    copied = tmp_path / "copy" / "EXP-192_y" / "spec.yaml"
    copied.parent.mkdir(parents=True)
    copied.write_bytes(spec.read_bytes())
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec), id="EXP-192")])
    assert refusal(lambda: _check(tmp_path, copied, ledger, exps)) == "spec_location_mismatch"


def test_a_symlink_to_the_registered_spec_takes_the_default_run_log_from_its_registered_directory(tmp_path):
    exps = _own_experiments(tmp_path)
    spec = _write_spec(_own_dir(tmp_path))
    ledger = _write_ledger(tmp_path / "LEDGER.csv", [_planned_row(_digest(spec))])
    run_log = spec.parent / "results" / "run_log.jsonl"
    run_log.parent.mkdir()
    run_log.write_text('{"ts": "2026-11-25T11:00:00+00:00"}\n', encoding="utf-8")  # one hour before STAMP
    link = tmp_path / "link" / "spec.yaml"
    link.parent.mkdir()
    link.symlink_to(spec)
    assert refusal(lambda: size_quantile_prereg.require_preregistration(
        spec_path=link, ledger_path=ledger, experiments_dir=exps)) == "preregistered_after_run"
