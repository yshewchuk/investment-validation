"""EXP-190 Q6a: the Stage A tests that each run the driver themselves (split from test_size_quantile_stage_a.py for
CI shard time, #791); helpers and oracles live in that file."""
import json

import numpy as np
import pandas as pd
import pytest

from engine.v2.foundation import content_hash
from experiments import size_quantile_stage_a as stage_a
from tests.v2.research.test_size_quantile_stage_a import (
    B3_ADMIT,
    B3_READ,
    REPORT,
    _b3,
    _guard,
    _install,
    _label_fetches,
    _next_day,
    _patch_b3,
    _run,
    _world,
)


def test_history_is_the_arms_own_scored_out_of_sample_rows(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    _install(monkeypatch, world)
    judged, real_judge = {}, stage_a.judge_arm

    def recording(*args, **kwargs):
        judged[args[0]] = args[4].copy()
        return real_judge(*args, **kwargs)
    monkeypatch.setattr(stage_a, "judge_arm", recording)
    _run(world, out, guard)

    # Q3: a thin tail keeps its quantiles, so every window event is a scored Q_raw row and the history is all of them.
    window = [e for e in world["events"] if "2022-01-01" <= e["date"] <= "2025-12-31"]
    history = judged["Q_raw"]
    assert len(history) == len(window)
    got_pairs = sorted(zip(history["q50"].tolist(), history["y"].tolist()))
    want_pairs = sorted((max(world["mu"][e["id"]], 0.0), world["y"][e["id"]]) for e in window)
    np.testing.assert_allclose(np.array(got_pairs), np.array(want_pairs))
    got_available = sorted(pd.to_datetime(history["label_available"]))
    want_available = sorted(pd.Timestamp(e["date"]) + pd.Timedelta(days=2) for e in window)
    assert got_available == want_available


def test_calibrate_gets_each_labels_native_availability_not_the_label_end_proxy(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    # The 2022-06-05 event's label is printed on 2022-06-20, not on its label_end + 1 day (2022-06-07).
    late = next(e["id"] for e in world["events"] if e["date"] == "2022-06-05")
    _install(monkeypatch, world, later={late: "2022-06-20"})
    seen, real_calibrate = {}, stage_a.calibrate

    def spy(predictions, events):
        seen["events"] = events.copy()
        return real_calibrate(predictions, events)
    monkeypatch.setattr(stage_a, "calibrate", spy)
    _run(world, out, guard)

    events = seen["events"]
    finite = [e for e in events.index if np.isfinite(events.at[e, "y"])]
    assert late in finite and len(finite) > 1
    for event_id in finite:
        want = "2022-06-20" if event_id == late else _next_day(world, event_id)
        assert events.at[event_id, "available"] == want
    proxy = (pd.Timestamp(events.at[late, "label_end"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert events.at[late, "available"] == "2022-06-20" and proxy == "2022-06-07"


def test_level_width_history_carries_the_later_native_availability(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    _install(monkeypatch, world)
    delayed = next(e["id"] for e in world["events"] if e["date"] == "2024-03-05")
    read = stage_a.training_labels  # the fake reader; only stage A's own label read is delayed

    def delayed_native(sealed, event_ids, labels_before):
        frame = read(sealed, event_ids, labels_before).copy()
        frame.loc[frame["event_id"] == delayed, "target_available_on"] = "2024-09-01"
        return frame
    monkeypatch.setattr(stage_a, "training_labels", delayed_native)
    judged, real_judge = {}, stage_a.judge_arm

    def recording(*args, **kwargs):
        judged[args[0]] = args[4].copy()
        return real_judge(*args, **kwargs)
    monkeypatch.setattr(stage_a, "judge_arm", recording)
    _run(world, out, guard)

    # label_end + 1 is 2024-03-07 for the delayed event; its native date 2024-09-01 is later, so it wins. Others unchanged.
    window = [e for e in world["events"] if "2022-01-01" <= e["date"] <= "2025-12-31"]
    want = [pd.Timestamp(e["date"]) + pd.Timedelta(days=2) for e in window if e["id"] != delayed]
    want.append(pd.Timestamp("2024-09-01"))
    assert sorted(pd.to_datetime(judged["Q_raw"]["label_available"])) == sorted(want)


def test_the_binders_receive_the_sealed_plan_the_reader_the_binding_and_the_admit(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    _install(monkeypatch, world)
    calls = []
    _patch_b3(monkeypatch, _b3(world), calls)
    _run(world, out, guard)
    assert [call[0] for call in calls] == ["bind_b3", "bind_series"]
    _, plan, selection, binding = calls[0]
    assert plan is world["sealed"]["plan"] and selection == B3_READ("selection") == "SELECTION"
    _, bound_plan, read, bound, admit = calls[1]
    assert bound_plan is world["sealed"]["plan"]
    assert read is B3_READ and admit is B3_ADMIT
    assert bound is binding


def test_production_is_read_before_fits_and_labels_only_after_every_fit(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    _install(monkeypatch, world)
    fetched = []
    _run(world, out, guard, calls=fetched)
    production = [call for call in fetched if "pred_abs_move" in call["columns"]]
    assert len(production) == 1 and not production[0]["fits"]
    labels = _label_fetches(fetched)
    assert labels and all(call["fits"] for call in labels)  # every walk fit is written before any outcome is read
    assert fetched.index(production[0]) < fetched.index(labels[0])


def test_late_failure_leaves_no_report_and_no_temp_file(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    _install(monkeypatch, world)

    def late(*_args):
        raise RuntimeError("late failure")
    monkeypatch.setattr(stage_a, "stage_a_verdict", late)
    with pytest.raises(RuntimeError):
        _run(world, out, guard)
    assert not (out / REPORT).exists() and not list(out.glob("*.tmp"))
    assert (out / "fits" / "fit_2025.json").exists()


def test_unlabelled_event_outside_the_periods_is_recorded_not_refused(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    omitted = next(e["id"] for e in world["events"] if e["date"].startswith("2022"))
    _install(monkeypatch, world, omit=(omitted,))
    doc = _run(world, out, guard)
    assert doc["inputs"]["unlabelled_outside_periods"] == [omitted]
    assert json.loads((out / REPORT).read_text(encoding="utf-8")) == doc


def test_arm_s_fits_before_any_evaluation_label_read_or_b0_label_fetch(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    order, fetched, marks = [], [], []

    def logged_read(sealed, event_ids, labels_before):
        if labels_before == "2026-02-01":
            order.append("evaluation_labels")
        return pd.DataFrame({"event_id": list(event_ids), "absolute_move_pct": [world["y"][e] for e in event_ids],
                             "target_available_on": [_next_day(world, e) for e in event_ids]})
    _install(monkeypatch, world, read=logged_read)
    real = stage_a.fit_arm_s

    def logged_fit(*args, **kwargs):
        order.append("arm_s")
        marks.append(len(fetched))
        return real(*args, **kwargs)
    monkeypatch.setattr(stage_a, "fit_arm_s", logged_fit)
    _run(world, out, guard, calls=fetched)
    assert order.index("arm_s") < order.index("evaluation_labels")
    labels = _label_fetches(fetched)
    assert labels and fetched.index(labels[0]) >= marks[0]


def test_unbound_b3_year_is_not_testable_and_the_report_still_publishes(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    _install(monkeypatch, world)
    doc = _run(world, out, guard, monkeypatch=monkeypatch,
               b3=_b3(world, years={"2023": "bound", "2024": "missing", "2025": "bound"}))
    assert json.loads((out / REPORT).read_text(encoding="utf-8")) == doc
    table = doc["reported"]["B3"]
    assert table["status"] == "not_testable"
    assert [d["n"] for d in table["drops"] if d["year"] == 2024 and d["arm_reason"] == "not_testable"] == [1800]
    pooled = next(t for t in table["tables"] if t["slice"] == "pooled")
    assert pooled["n"] == 2700  # 2023 H2 and 2025 only
    bound = [r for r in doc["arms"]["Q"]["conditional"]["rows"] if r["quarter"][:4] in ("2023", "2025")]
    flag = next(f for f in doc["headline_flags"] if f["arm"] == "Q" and f["baseline"] == "B3")
    assert flag["n"] == len(bound)
    assert doc["inputs"]["b3"]["years"] == {"2023": "bound", "2024": "missing", "2025": "bound"}


def test_b3_with_every_year_unbound_and_an_empty_series_still_publishes(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    _install(monkeypatch, world)
    empty = pd.Series([], dtype=float, index=pd.Index([], name="event_id"))
    b3 = {**_b3(world), "years": {"2023": "missing", "2024": "missing", "2025": "missing"}, "series": empty,
          "series_hash": content_hash([])}
    doc = _run(world, out, guard, b3=b3, monkeypatch=monkeypatch)
    assert json.loads((out / REPORT).read_text(encoding="utf-8")) == doc
    assert doc["reported"]["B3"]["status"] == "not_testable"
    pooled = next(t for t in doc["reported"]["B3"]["tables"] if t["slice"] == "pooled")
    assert pooled["n"] == 0
    flag = next(f for f in doc["headline_flags"] if f["arm"] == "Q" and f["baseline"] == "B3")
    assert flag["n"] == 0 and flag["lost"] is None and flag["arm_mean_pinball"] is None  # NaN is null in JSON


def test_lowest_inner_rule_leaves_the_q_m3_column_empty(monkeypatch, tmp_path):
    world, guard, out = _world(), _guard(tmp_path), tmp_path / "out"
    _install(monkeypatch, world)
    doc = _run(world, out, guard, b3={**_b3(world), "rule": "lowest_inner_mae_hmosxlp"}, monkeypatch=monkeypatch)
    row = next(t for t in doc["arms"]["Q"]["tables"] if t["slice"] == "pooled")
    assert row["n_m3"] == 0 and row["mae_m3"] is None
