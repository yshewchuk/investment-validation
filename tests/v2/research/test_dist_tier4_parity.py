"""experiments/dist_tier4_parity.py on a real v2 catalog, compared with the legacy oracle.

The stored table is the oracle copy (or a perturbed copy). The oracle is rebuilt with a small
MIN_RESIDUALS (``interval_world``) so the interval columns are filled. The pass and planted-defect
cases run the real build. The perturbation, refusal and stdout cases monkeypatch the build to
return one cached real build, so their binding names the shadow snapshot rather than the scope
under test.
"""

import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engine import paths
from engine.data import store
from engine.data.features import tier4
from engine.features import clear_panel_caches, load_panel
from engine.models import registry
from engine.v2.data import errors
from engine.v2.foundation import ArtifactStore
from experiments import dist_tier4_parity as tool
from tests.data_scan_support import commit_tables, contract_for
from tests.v2.research.test_dist_tier4_inputs import (  # noqa: F401
    _build,
    _checkpoint,
    _publish,
    _repository,
    calendar_csv,
)
from tests.v2.research.test_dist_tier4_inputs import world as base_world  # noqa: F401

_SCOPES = itertools.count()
FOUR_TABLES = ("feature_panel", "earnings_events", "daily_market", "tier4_forecasts")
INTERVALS = ("p10", "p90", "sd", "resid_n")


@pytest.fixture(scope="module")
def interval_world(base_world):  # noqa: F811
    """``world`` with the oracle rebuilt at MIN_RESIDUALS=20, so the interval columns are filled.

    The patch stays in force for the whole module: the real build must use the same threshold.
    """
    patches = pytest.MonkeyPatch()
    try:
        patches.setattr(tier4, "MIN_RESIDUALS", 20)
        clear_panel_caches()
        tier4.clear_prepared_frames()
        legacy = load_panel(base_world.base / "panel.parquet")
        oracle = tier4.normalize(
            tier4.build_forecasts(legacy, tier3_snapshot=base_world.panel_sha, log=lambda _m: None)
        )
        tier4.clear_prepared_frames()
        yield SimpleNamespace(**{**vars(base_world), "oracle": oracle})
    finally:
        tier4.clear_prepared_frames()
        patches.undo()


def _commit(world, frame):
    """Commit the three inputs plus a tier4_forecasts fragment of ``frame`` under a new scope."""
    name = f"parity-{next(_SCOPES)}"
    fragment = _publish(ArtifactStore(world.root), "tier4_forecasts", frame)
    records = {**world.records, "tier4_forecasts": fragment}
    commit_tables(
        world.conn,
        world.clock,
        records,
        {n: contract_for(n) for n in records},
        scope=name,
        receipt_id=f"r-{name}",
        attempt_id=f"att-{name}",
    )
    _checkpoint(world.conn)
    return name


@pytest.fixture(scope="module")
def built(interval_world):
    """One real build of the inputs, cached for the cases that must not rebuild."""
    return _build(interval_world)


def _cached(monkeypatch, built):
    frame, binding = built
    monkeypatch.setattr(tool.inputs, "build", lambda *_a, **_k: (frame.copy(), dict(binding)))


def _no_build(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("the build ran before a refusal")

    monkeypatch.setattr(tool.inputs, "build", refuse)


def _argv(root, out, scope):
    return ["--store-root", str(root), "--out", str(out), "--scope", scope]


def _receipt(out):
    return json.loads((out / "receipt.json").read_text())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refused(capsys, argv, code="CONTRACT_MISMATCH"):
    assert tool.main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err.splitlines()[-1])
    assert payload["refused"] == code
    assert payload["message"]
    return payload


def _missing_tier3():
    """The label a null tier3_snapshot reads back as: the contract decides (null, or "UNK")."""
    (column,) = [c for c in contract_for("tier4_forecasts").columns if c.name == "tier3_snapshot"]
    return "null" if column.nullable else "UNK"


def test_a_clean_copy_passes_and_publishes_three_artifacts(
    interval_world, tmp_path, monkeypatch, capsys
):
    scope = _commit(interval_world, interval_world.oracle)
    before = (interval_world.root / "catalog.sqlite").read_bytes()

    def no_legacy_read(*_a, **_k):
        raise AssertionError("the legacy store was read")

    monkeypatch.setattr(store, "read_table", no_legacy_read)
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == _receipt(out)
    assert (interval_world.root / "catalog.sqlite").read_bytes() == before

    built_frame = pd.read_parquet(out / "tier4_forecasts.parquet")
    pd.testing.assert_frame_equal(tier4.normalize(built_frame), interval_world.oracle)
    assert receipt["registry_sha256"] == _sha(Path(registry.REGISTRY_PATH))
    assert receipt["calendar_sha256"] == _sha(Path(paths.GSPC_DAILY))
    for producer in tier4.PRODUCES:
        assert receipt["built_forecasts"][producer] > 0, producer
        (model,) = interval_world.oracle[f"{producer}_model_id"].dropna().unique()
        assert receipt["models"][producer] == model
        for suffix in INTERVALS:
            column = f"{producer}_{suffix}"
            assert interval_world.oracle[column].notna().any(), column
    diffs = pd.read_parquet(out / "diffs.parquet")
    assert diffs.empty
    assert list(diffs.columns) == ["ticker", "event_date", "column", "built", "stored"]
    assert receipt["built_sha256"] == _sha(out / "tier4_forecasts.parquet")
    assert receipt["diffs_sha256"] == _sha(out / "diffs.parquet")
    versions = _repository(interval_world).resolve_pinned(scope).table_versions
    assert receipt["table_manifest_hashes"] == {n: versions[n].manifest_hash for n in FOUR_TABLES}
    expected_tier3 = {interval_world.panel_sha: len(interval_world.oracle)}
    assert receipt["stored_tier3_snapshot_rows"] == expected_tier3
    assert receipt["diff_rows"] == {}
    assert receipt["verdict"] == "pass"
    assert receipt["built_forecasts"] == {
        p: int(interval_world.oracle[p].notna().sum()) for p in tier4.PRODUCES
    }
    n = len(interval_world.oracle)
    assert receipt["rows"] == {"built": n, "stored": n}
    assert receipt["schema_version"] == "dist_tier4_parity.v1"
    assert receipt["scope"] == scope
    assert receipt["tolerance"] == 1e-6
    assert receipt["snapshot_id"] == _repository(interval_world).resolve_pinned(scope).snapshot_id
    assert receipt["panel_object_sha256"] == interval_world.panel_sha
    assert not list(tmp_path.glob("*.partial-*"))


def test_changed_tier3_snapshot_values_still_pass_and_are_counted(
    interval_world, tmp_path, monkeypatch, built, capsys
):
    frame = interval_world.oracle.copy()
    tags = [
        "other" if i < 3 else None if i < 6 else v for i, v in enumerate(frame["tier3_snapshot"])
    ]
    frame["tier3_snapshot"] = pd.Series(tags, index=frame.index, dtype="string")
    scope = _commit(interval_world, frame)
    _cached(monkeypatch, built)
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == 0
    receipt = _receipt(out)
    assert receipt["stored_tier3_snapshot_rows"] == {
        "other": 3, _missing_tier3(): 3, interval_world.panel_sha: len(interval_world.oracle) - 6}
    assert receipt["verdict"] == "pass"
    assert pd.read_parquet(out / "diffs.parquet").empty


def test_an_empty_build_is_a_fail(interval_world, tmp_path, monkeypatch, built, capsys):
    scope = _commit(interval_world, interval_world.oracle)
    _, binding = built
    empty = interval_world.oracle.iloc[0:0].copy()
    monkeypatch.setattr(tool.inputs, "build", lambda *_a, **_k: (empty.copy(), dict(binding)))
    monkeypatch.setattr(tool.inputs, "read_stored", lambda *_a, **_k: empty.copy())
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == 1
    receipt = _receipt(out)
    assert receipt["verdict"] == "fail"
    assert pd.read_parquet(out / "diffs.parquet").empty


@pytest.mark.parametrize(("delta", "code"), [(5e-7, 0), (2e-6, 1)])
def test_a_float_cell_passes_within_tolerance_and_fails_beyond(
    interval_world, tmp_path, monkeypatch, built, delta, code
):
    column = tier4.FORECAST_COLUMNS[0]
    frame = interval_world.oracle.copy()
    row = frame[column].first_valid_index()
    frame.loc[row, column] += delta
    scope = _commit(interval_world, frame)
    _cached(monkeypatch, built)
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == code
    receipt = _receipt(out)
    assert receipt["verdict"] == ("pass" if code == 0 else "fail")
    assert receipt["diff_rows"].get(column, 0) == code
    diffs = pd.read_parquet(out / "diffs.parquet")
    assert len(diffs) == code
    if code:
        oracle_row = interval_world.oracle.loc[row]
        diff = diffs.iloc[0]
        assert diff["column"] == column
        assert diff["ticker"] == oracle_row["ticker"]
        assert diff["event_date"] == oracle_row["event_date"]
        assert float(diff["built"]) == pytest.approx(oracle_row[column], rel=1e-12)
        assert float(diff["stored"]) == pytest.approx(oracle_row[column] + delta, rel=1e-12)


def _exact_mutations():
    producer = tier4.PRODUCES[0]
    return {
        "resid_n": (f"{producer}_resid_n", lambda v: v + 1),
        "model_id": (f"{producer}_model_id", lambda v: "other-model"),
        "fold_start": (f"{producer}_fold_start", lambda v: v + pd.Timedelta(days=1)),
        "point_to_null": (producer, lambda v: np.nan),
    }


@pytest.mark.parametrize("case", ["resid_n", "model_id", "fold_start", "point_to_null"])
def test_an_exact_column_cell_mismatch_fails_with_exactly_that_cell(
    interval_world, tmp_path, monkeypatch, built, case
):
    column, change = _exact_mutations()[case]
    frame = interval_world.oracle.copy()
    row = frame[column].first_valid_index()
    frame.loc[row, column] = change(frame.loc[row, column])
    scope = _commit(interval_world, frame)
    _cached(monkeypatch, built)
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == 1
    diffs = pd.read_parquet(out / "diffs.parquet")
    assert len(diffs) == 1
    oracle_row = interval_world.oracle.loc[row]
    diff = diffs.iloc[0]
    assert diff["column"] == column
    assert diff["ticker"] == oracle_row["ticker"]
    assert diff["event_date"] == oracle_row["event_date"]
    expected_built = oracle_row[column]
    expected_stored = change(expected_built)
    if case == "point_to_null":
        assert float(diff["built"]) == pytest.approx(expected_built, rel=1e-12)
        assert pd.isna(diff["stored"])
    elif case == "resid_n":
        assert int(float(diff["built"])) == int(expected_built)
        assert int(float(diff["stored"])) == int(expected_stored)
    elif case == "model_id":
        assert diff["built"] == expected_built
        assert diff["stored"] == expected_stored
    else:
        assert pd.Timestamp(diff["built"]) == pd.Timestamp(expected_built)
        assert pd.Timestamp(diff["stored"]) == pd.Timestamp(expected_stored)
    assert _receipt(out)["diff_rows"] == {column: 1}


def test_a_stored_row_removed_is_a_one_sided_key(interval_world, tmp_path, monkeypatch, built):
    frame = interval_world.oracle.iloc[1:].reset_index(drop=True)
    scope = _commit(interval_world, frame)
    _cached(monkeypatch, built)
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == 1
    diffs = pd.read_parquet(out / "diffs.parquet")
    assert len(diffs) == 1
    removed = interval_world.oracle.iloc[0]
    assert diffs.iloc[0]["column"] == "__key__"
    assert (diffs.iloc[0]["built"], diffs.iloc[0]["stored"]) == ("present", "missing")
    assert diffs.iloc[0]["ticker"] == removed["ticker"]
    assert diffs.iloc[0]["event_date"] == removed["event_date"]
    assert _receipt(out)["diff_rows"] == {"__key__": 1}


def test_an_extra_stored_row_is_a_one_sided_key(interval_world, tmp_path, monkeypatch, built):
    extra = interval_world.oracle.iloc[[0]].copy()
    extra["event_date"] = extra["event_date"] + pd.Timedelta(days=1)
    frame = pd.concat([interval_world.oracle, extra], ignore_index=True)
    scope = _commit(interval_world, frame)
    _cached(monkeypatch, built)
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == 1
    diffs = pd.read_parquet(out / "diffs.parquet")
    assert len(diffs) == 1
    assert diffs.iloc[0]["column"] == "__key__"
    assert (diffs.iloc[0]["built"], diffs.iloc[0]["stored"]) == ("missing", "present")
    added = interval_world.oracle.iloc[0]
    assert diffs.iloc[0]["ticker"] == added["ticker"]
    assert diffs.iloc[0]["event_date"] == added["event_date"] + pd.Timedelta(days=1)
    assert _receipt(out)["diff_rows"] == {"__key__": 1}


def test_a_real_build_with_a_shifted_p10_fails_on_that_column(interval_world, tmp_path):
    column = f"{tier4.PRODUCES[0]}_p10"
    frame = interval_world.oracle.copy()
    frame[column] = frame[column] + 1e-3
    scope = _commit(interval_world, frame)
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == 1
    receipt = _receipt(out)
    assert receipt["verdict"] == "fail"
    assert receipt["diff_rows"][column] == int(interval_world.oracle[column].notna().sum())


def test_an_existing_out_is_refused_and_left_untouched(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    empty = tmp_path / "store"
    empty.mkdir()
    payload = _refused(capsys, _argv(empty, out, "shadow"))
    assert payload["details"] == {"reason": "out_exists"}
    assert (out / "keep.txt").read_text() == "mine"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "store"]


def test_a_missing_out_parent_is_refused(interval_world, tmp_path, monkeypatch, capsys):
    _no_build(monkeypatch)
    argv = _argv(interval_world.root, tmp_path / "absent" / "out", "shadow")
    payload = _refused(capsys, argv)
    assert payload["details"] == {"reason": "out_parent_missing"}
    assert not (tmp_path / "absent").exists()


def test_a_store_without_a_catalog_is_refused_and_not_created(tmp_path, capsys):
    store_root = tmp_path / "store"
    store_root.mkdir()
    out = tmp_path / "out"
    payload = _refused(capsys, _argv(store_root, out, "shadow"))
    assert payload["details"] == {"reason": "catalog_missing"}
    assert not (store_root / "catalog.sqlite").exists()
    assert not out.exists()


def test_an_unknown_scope_is_refused(interval_world, tmp_path, monkeypatch, capsys):
    _no_build(monkeypatch)
    argv = _argv(interval_world.root, tmp_path / "out", "no-such-scope")
    _refused(capsys, argv, code="SNAPSHOT_NOT_READY")
    assert not (tmp_path / "out").exists()


def test_a_snapshot_without_tier4_is_refused_before_any_read(
    interval_world, tmp_path, monkeypatch, capsys
):
    _no_build(monkeypatch)
    payload = _refused(capsys, _argv(interval_world.root, tmp_path / "out", "shadow"))
    assert payload["details"] == {"reason": "table_missing"}
    assert not list(tmp_path.glob("*.partial-*"))


def test_a_stored_column_the_contract_lacks_is_refused(
    interval_world, tmp_path, monkeypatch, capsys
):
    scope = _commit(interval_world, interval_world.oracle)
    cap, cols = tool.inputs.SPEC[tool.inputs.STORED]
    extra = (cap, [*cols, "no_such_column"])
    monkeypatch.setitem(tool.inputs.SPEC, tool.inputs.STORED, extra)
    _no_build(monkeypatch)
    payload = _refused(capsys, _argv(interval_world.root, tmp_path / "out", scope))
    assert payload["details"] == {"reason": "column_missing"}


def test_a_stored_table_over_the_row_cap_is_refused(
    interval_world, tmp_path, monkeypatch, capsys
):
    scope = _commit(interval_world, interval_world.oracle)
    _, cols = tool.inputs.SPEC[tool.inputs.STORED]
    monkeypatch.setitem(tool.inputs.SPEC, tool.inputs.STORED, (1, cols))
    _no_build(monkeypatch)
    payload = _refused(capsys, _argv(interval_world.root, tmp_path / "out", scope))
    assert payload["details"] == {"reason": "table_too_large"}


def test_a_short_stored_read_is_refused(interval_world, tmp_path, monkeypatch, capsys):
    scope = _commit(interval_world, interval_world.oracle)
    short = interval_world.oracle.iloc[:-1]
    monkeypatch.setattr(tool.inputs, "_scan_interval", lambda *_a, **_k: [short])
    _no_build(monkeypatch)
    payload = _refused(capsys, _argv(interval_world.root, tmp_path / "out", scope))
    assert payload["details"] == {"reason": "incomplete_read"}


def test_a_repeated_stored_key_is_refused(interval_world, tmp_path, monkeypatch, capsys):
    scope = _commit(interval_world, interval_world.oracle)
    repeated = pd.concat(
        [interval_world.oracle.iloc[:-1], interval_world.oracle.iloc[[0]]], ignore_index=True
    )
    monkeypatch.setattr(tool.inputs, "_scan_interval", lambda *_a, **_k: [repeated])
    _no_build(monkeypatch)
    payload = _refused(capsys, _argv(interval_world.root, tmp_path / "out", scope))
    assert payload["details"] == {"reason": "duplicate_keys"}


def test_a_tier4_error_from_the_build_is_refused(interval_world, tmp_path, monkeypatch, capsys):
    scope = _commit(interval_world, interval_world.oracle)

    def fail(*_a, **_k):
        raise tier4.Tier4Error("forced")

    monkeypatch.setattr(tool.inputs, "build", fail)
    argv = _argv(interval_world.root, tmp_path / "out", scope)
    payload = _refused(capsys, argv, code="tier4_build")
    assert payload == {"refused": "tier4_build", "message": "forced", "details": {}}


def test_a_build_refusal_passes_through(interval_world, tmp_path, monkeypatch, capsys):
    scope = _commit(interval_world, interval_world.oracle)

    def refuse(*_a, **_k):
        raise errors.fail(
            "CONTRACT_MISMATCH", "registry gone", details={"reason": "registry_unreadable"}
        )

    monkeypatch.setattr(tool.inputs, "build", refuse)
    argv = _argv(interval_world.root, tmp_path / "out", scope)
    payload = _refused(capsys, argv, code="CONTRACT_MISMATCH")
    assert payload["details"] == {"reason": "registry_unreadable"}


def test_a_failed_second_write_publishes_nothing(interval_world, tmp_path, monkeypatch, built):
    scope = _commit(interval_world, interval_world.oracle)
    _cached(monkeypatch, built)
    real = pd.DataFrame.to_parquet

    def fail_diffs(self, path, *args, **kwargs):
        if str(path).endswith("diffs.parquet"):
            raise OSError("disk full")
        return real(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_diffs)
    out = tmp_path / "out"
    with pytest.raises(OSError, match="disk full"):
        tool.main(_argv(interval_world.root, out, scope))
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial-*"))


def test_prints_from_the_build_stay_off_stdout(
    interval_world, tmp_path, monkeypatch, built, capsys
):
    scope = _commit(interval_world, interval_world.oracle)
    frame, binding = built

    def chatty(*_a, **_k):
        print("[train] fitting")
        return frame.copy(), dict(binding)

    monkeypatch.setattr(tool.inputs, "build", chatty)
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, out, scope)) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == _receipt(out)
    assert "[train] fitting" in captured.err
