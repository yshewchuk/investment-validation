"""EXP-192 is a draft: it cannot run or register while its check values are TBD. Replace these assertions when the values are filled."""
from __future__ import annotations

import copy
import csv
from pathlib import Path

from engine.v2.ops.errors import OpsError
from experiments import lib
from experiments.size_quantile_prereg import load_spec, require_preregistration
from experiments.size_quantile_stage_a import stage_a_windows

SPEC = Path(__file__).resolve().parents[3] / "experiments" / "EXP-192_size_quantile_move_wide" / "spec.yaml"
# The periods for Y0 = 2016 as literals: 2016H2, then each calendar year 2017 to 2025 (38 quarters in all).
PERIODS_Y0_2016 = [
    {"name": "2016H2", "start": "2016-07-01", "end": "2017-01-01"},
    {"name": "2017", "start": "2017-01-01", "end": "2018-01-01"},
    {"name": "2018", "start": "2018-01-01", "end": "2019-01-01"},
    {"name": "2019", "start": "2019-01-01", "end": "2020-01-01"},
    {"name": "2020", "start": "2020-01-01", "end": "2021-01-01"},
    {"name": "2021", "start": "2021-01-01", "end": "2022-01-01"},
    {"name": "2022", "start": "2022-01-01", "end": "2023-01-01"},
    {"name": "2023", "start": "2023-01-01", "end": "2024-01-01"},
    {"name": "2024", "start": "2024-01-01", "end": "2025-01-01"},
    {"name": "2025", "start": "2025-01-01", "end": "2026-01-01"},
]


def _refusal(callable_):
    try:
        callable_()
    except OpsError as exc:
        return exc.problem.details["reason"]
    raise AssertionError("expected an OpsError refusal, got a normal return")


def test_exp192_draft_refuses_until_its_check_values_are_filled(tmp_path):
    spec, digest = load_spec(SPEC)
    assert spec["id"] == "EXP-192"
    assert spec["amendments"] == []
    assert _refusal(lambda: stage_a_windows(spec)) == "windows_invalid"
    absent = tmp_path / "absent.csv"
    assert _refusal(lambda: require_preregistration(spec_path=SPEC, ledger_path=absent)) == "planned_row_missing"
    ledger = tmp_path / "LEDGER.csv"
    with ledger.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=lib.LEDGER_COLUMNS)
        writer.writeheader()
        writer.writerow({**{column: "" for column in lib.LEDGER_COLUMNS},
                         "id": "EXP-192", "spec_hash": digest, "stage": "planned"})
    assert _refusal(lambda: require_preregistration(spec_path=SPEC, ledger_path=ledger)) == "preregistered_at_missing"


def test_exp192_carries_the_0_64_floor_and_only_the_late_labels_question():
    spec, _ = load_spec(SPEC)
    assert spec["stage_a"]["min_scored_share"] == 0.64
    assert set(spec["open_questions"]) == {"late_labels"}


def test_exp192_windows_with_y0_2016_are_accepted_with_the_floor_from_the_spec():
    spec, _ = load_spec(SPEC)
    filled = copy.deepcopy(spec)
    filled["windows"].update(data_start="2016-01-01", emit_from="2016-07-01", periods=PERIODS_Y0_2016)
    filled["stage_a"]["periods"] = [p["name"] for p in PERIODS_Y0_2016]
    filled["stage_a"]["quarters"] = 38
    windows = stage_a_windows(filled)
    assert windows.outer_year == 2025
    assert filled["stage_a"]["min_scored_share"] == 0.64
