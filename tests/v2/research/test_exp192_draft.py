"""EXP-192 is a draft: it cannot run or register while its check values are TBD. Replace these assertions when the values are filled."""
from __future__ import annotations

import csv
from pathlib import Path

from engine.v2.ops.errors import OpsError
from experiments import lib
from experiments.size_quantile_prereg import load_spec, require_preregistration
from experiments.size_quantile_stage_a import stage_a_windows

SPEC = Path(__file__).resolve().parents[3] / "experiments" / "EXP-192_size_quantile_move_wide" / "spec.yaml"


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
