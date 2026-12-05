"""experiments/dist_tier4_publish.py on the real fill chain, and on the real build of
interval_world.

The fast cases run the real fill chain with the build stubbed. The end-to-end case runs the real
build and checks the published table against the legacy builder's oracle.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import paths
from engine.data.features import tier4
from engine.models import registry
from engine.v2.foundation import ArtifactStore
from engine.v2.ops import schema as ops_schema
from experiments import dist_tier4_inputs as inputs
from experiments import dist_tier4_publish as tool
from tests.data_scan_support import (
    commit_tables,
    contract_for,
    contract_ref_for,
    publish_and_inspect,
)
from tests.v2.integration.test_dist_fill_store import (  # noqa: F401
    SECURITIES,
    _checkpoint,
    _heads_by_scope,
    _insert_seal,
    _partials,
    _write_seal_file,
)
from tests.v2.research.test_dist_tier4_child import (  # noqa: F401
    _child,
    _fill,
    _frame,
    chain,
)
from tests.v2.research.test_dist_tier4_inputs import (  # noqa: F401
    _publish,
    _repository,
    calendar_csv,
)
from tests.v2.research.test_dist_tier4_inputs import world as base_world  # noqa: F401
from tests.v2.research.test_dist_tier4_parity import (  # noqa: F401
    interval_world,
)

OMITTED = "tier4_forecasts"
PRODUCERS = list(tier4.PRODUCES)
PRODUCER, LOST = PRODUCERS[0], PRODUCERS[1]
INVALID_FILL = {
    "not_json": lambda fill: "{not json",
    "a_list": lambda fill: "[]",
    "wrong_schema": lambda fill: {**fill, "schema_version": "dist_fill_publish.v0"},
    "missing_key": lambda fill: {k: v for k, v in fill.items() if k != "import_receipt_id"},
    "non_string_key": lambda fill: {**fill, "import_receipt_id": 7},
    "source_scope_mismatch": lambda fill: {**fill, "source_scope": "elsewhere"},
    "publish_scope_is_scope": lambda fill: {**fill, "publish_scope": "shadow"},
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _argv(root, report, out, *extra):
    return ["--store-root", str(root), "--fill-report", str(report), "--out", str(out), *extra]


def _report(path, body):
    """A fill report directory whose receipt.json is ``body`` (a dict, or the text itself)."""
    path.mkdir(parents=True)
    (path / "receipt.json").write_text(body if isinstance(body, str) else json.dumps(body))
    return path


def _refused(capsys, argv, code, reason=None):
    assert tool.main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err.splitlines()[-1])
    assert payload["refused"] == code
    if reason is not None:
        assert payload["details"] == {"reason": reason}
    return payload


def _no_build(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("the build ran before a refusal")

    monkeypatch.setattr(tool.inputs, "build", refuse)


def _stub(monkeypatch, build_frame=None):
    """The build prints and returns a frame (default _frame())."""
    def fake_build(*_a, **_k):
        print("[fake] fitting")
        return (_frame() if build_frame is None else build_frame), {"snapshot_id": "fake"}

    monkeypatch.setattr(tool.inputs, "build", fake_build)


def _untouched(chain, tmp_path):  # noqa: F811
    assert _heads_by_scope(chain.root) == chain.heads
    assert not _partials(tmp_path)


def _changed_parent(oracle):
    """The stored table: the oracle with planted changes, so the published table differs from it."""
    frame = oracle.copy()
    filled = [i for i in oracle.index if pd.notna(oracle.loc[i, PRODUCER])]
    nulled, dropped = filled[:3], [oracle.index[-1], oracle.index[-2]]
    assert not set(nulled) & set(dropped)
    frame.loc[nulled, PRODUCER] = np.nan
    free = [i for i in oracle.index if pd.isna(oracle.loc[i, LOST]) and i not in nulled + dropped]
    if free:
        frame.loc[free[0], LOST] = 0.25
    frame = frame.drop(index=dropped)
    if not free:
        extra = oracle.iloc[[0]].copy()
        extra["event_date"] = extra["event_date"] + pd.Timedelta(days=1)
        extra[LOST] = 0.25
        frame = pd.concat([frame, extra], ignore_index=True)
    return frame.reset_index(drop=True)


def _assert_oracle(actual, oracle):
    """Exact columns (keys, model ids, fold starts, residual counts, nulls); forecasts to 1e-6."""
    keys = ["ticker", "event_date"]
    forecasts = list(tier4.FORECAST_COLUMNS)
    exact = [c for c in tier4.COLUMNS if c not in forecasts and c != "tier3_snapshot"]
    actual = actual.sort_values(keys, kind="stable").reset_index(drop=True)
    expected = oracle.sort_values(keys, kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[exact], expected[exact])
    pd.testing.assert_frame_equal(actual[forecasts], expected[forecasts],
                                  check_exact=False, rtol=0, atol=1e-6)


def _fill_report(world, scope, tmp_path):
    """A fill child of ``scope``'s head on ``scope``-fill, and the fill report that names it."""
    publish, receipt_id = f"{scope}-fill", f"r-child-{scope}"
    _child(world.conn, ArtifactStore(world.root), scope, publish, receipt_id)
    _checkpoint(world.conn)
    repo = _repository(world)
    child = repo.resolve_full_pinned(publish)
    panel_hash = child.snapshot.table_versions["feature_panel"].manifest_hash
    fill = {"schema_version": "dist_fill_publish.v1", "source_scope": scope,
            "source_snapshot_id": repo.resolve_pinned(scope).snapshot_id,
            "publish_scope": publish, "child_snapshot_id": child.snapshot.snapshot_id,
            "child_feature_panel_manifest_hash": panel_hash, "import_receipt_id": receipt_id}
    return _report(tmp_path / f"fill-{scope}", fill), fill


def _commit_with_securities(world, frame, name):
    """Commit the three inputs, one unique ``securities`` row, and a tier4_forecasts fragment of
    ``frame`` under a new scope. No other scope of this world carries ``securities``, so the fill
    child of this scope cannot resolve to an existing snapshot."""
    store = ArtifactStore(world.root)
    contract = contract_for("securities")
    security = publish_and_inspect(
        store, contract, contract_ref_for(contract),
        [{**SECURITIES, "ticker": "ZZSEC", "mcap_usd": 2.5e9}], "2024")
    records = {**world.records, "securities": [security],
               "tier4_forecasts": _publish(store, "tier4_forecasts", frame)}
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


def _expected_rows(parent, oracle):
    """Plain Python: key -> (in_parent, in_child, before flags, after flags), sorted by key."""
    def sides(frame):
        return {
            (row["ticker"], pd.Timestamp(row["event_date"])): [
                bool(pd.notna(row[p])) for p in PRODUCERS
            ]
            for row in frame.to_dict("records")
        }

    before, after = sides(parent), sides(oracle)
    empty = [False] * len(PRODUCERS)
    expected = {}
    for key in sorted(set(before) | set(after)):
        expected[key] = (
            key in before, key in after, before.get(key, empty), after.get(key, empty)
        )
    return expected


def _expected_years(expected):
    """Plain Python: the per-year counts of ``_expected_rows``."""
    years = {}
    for (_ticker, date), (in_p, in_c, before, after) in expected.items():
        entry = years.setdefault(str(date.year), {"rows_before": 0, "rows_after": 0})
        entry["rows_before"] += int(in_p)
        entry["rows_after"] += int(in_c)
        for i, p in enumerate(PRODUCERS):
            stats = entry.setdefault(p, {"before": 0, "after": 0, "new": 0, "lost": 0})
            stats["before"] += int(before[i])
            stats["after"] += int(after[i])
            stats["new"] += int(after[i] and not before[i])
            stats["lost"] += int(before[i] and not after[i])
    return years


def test_the_real_build_publishes_the_oracle_and_the_receipt(
    interval_world,  # noqa: F811
    tmp_path,
    capsys,
):
    oracle = interval_world.oracle.reset_index(drop=True)
    parent = _changed_parent(oracle)
    scope = _commit_with_securities(interval_world, parent, "publish-securities")
    report, fill = _fill_report(interval_world, scope, tmp_path)
    repo = _repository(interval_world)
    fill_child = repo.resolve_full(fill["child_snapshot_id"]).snapshot
    assert fill_child.parent_snapshot_id == repo.resolve_pinned(scope).snapshot_id
    out = tmp_path / "out"
    assert tool.main(_argv(interval_world.root, report, out, "--scope", scope)) == 0
    text = (out / "receipt.json").read_text()
    assert capsys.readouterr().out == text
    receipt = json.loads(text)
    names = ["forecast_rows.parquet", "receipt.json", "tier4_forecasts.parquet"]
    assert sorted(p.name for p in out.iterdir()) == names

    repo = _repository(interval_world)
    child_id = receipt["child_snapshot_id"]
    assert _heads_by_scope(interval_world.root)[scope][0] == child_id
    child = repo.resolve_full(child_id)
    _assert_oracle(inputs.read_stored(repo, child.snapshot), oracle)
    parent_id = fill["source_snapshot_id"]
    parent_snapshot = repo.resolve_full(parent_id).snapshot
    with pytest.raises(AssertionError):
        _assert_oracle(inputs.read_stored(repo, parent_snapshot), oracle)
    assert receipt["production_hash"] == child.snapshot.table_versions[OMITTED].manifest_hash
    parent_tier4 = parent_snapshot.table_versions[OMITTED]
    assert receipt["parent_tier4_manifest_hash"] == parent_tier4.manifest_hash
    assert receipt["tier4_parquet_sha256"] == _sha(out / "tier4_forecasts.parquet")
    assert receipt["fill_receipt_sha256"] == _sha(report / "receipt.json")
    assert receipt["scope"] == scope and receipt["source_snapshot_id"] == parent_id
    assert receipt["publish_scope"] == fill["publish_scope"]
    assert receipt["schema_version"] == "dist_tier4_publish.v1"
    assert receipt["snapshot_id"] == fill["child_snapshot_id"]
    assert receipt["table_manifest_hashes"] == {
        name: fill_child.table_versions[name].manifest_hash
        for name in ("feature_panel", "earnings_events", "daily_market")
    }
    assert receipt["registry_sha256"] == _sha(Path(registry.REGISTRY_PATH))
    assert receipt["calendar_sha256"] == _sha(Path(paths.GSPC_DAILY))
    (panel,) = interval_world.records["feature_panel"]
    assert receipt["panel_object_sha256"] == panel.object_ref.content_hash.removeprefix("sha256:")
    assert not list(tmp_path.glob("*.partial-*"))

    expected = _expected_rows(parent, oracle)
    years = _expected_years(expected)
    assert receipt["forecast_years"] == years
    assert receipt["forecast_rows_sha256"] == _sha(out / "forecast_rows.parquet")
    rows_file = pd.read_parquet(out / "forecast_rows.parquet")
    flags = [f"{p}_{side}" for side in ("before", "after") for p in PRODUCERS]
    assert set(rows_file.columns) == {"ticker", "event_date", "in_parent", "in_child", *flags}
    assert all(rows_file[c].dtype == bool for c in ["in_parent", "in_child", *flags])
    records = rows_file.to_dict("records")
    assert [(r["ticker"], pd.Timestamp(r["event_date"])) for r in records] == list(expected)
    for rec, (in_p, in_c, before, after) in zip(records, expected.values()):
        assert (rec["in_parent"], rec["in_child"]) == (in_p, in_c)
        assert [rec[f"{p}_before"] for p in PRODUCERS] == before
        assert [rec[f"{p}_after"] for p in PRODUCERS] == after
    assert sum(y[PRODUCER]["new"] for y in years.values()) >= 3
    assert sum(y[LOST]["lost"] for y in years.values()) >= 1
    moved = sum(y["rows_after"] - y["rows_before"] for y in years.values())
    assert moved != 0 or any(not v[0] for v in expected.values())

    again = tmp_path / "again"
    assert tool.main(_argv(interval_world.root, report, again, "--scope", scope)) == 0
    assert capsys.readouterr().out == text
    assert (again / "receipt.json").read_text() == text
    assert _heads_by_scope(interval_world.root)[scope][0] == child_id


def test_the_fake_build_publishes_a_child_on_the_shadow_head(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _stub(monkeypatch)
    out = tmp_path / "out"
    assert tool.main(_argv(chain.root, chain.report, out)) == 0
    text = (out / "receipt.json").read_text()
    captured = capsys.readouterr()
    assert captured.out == text
    assert "[fake] fitting" in captured.err
    names = ["forecast_rows.parquet", "receipt.json", "tier4_forecasts.parquet"]
    assert sorted(p.name for p in out.iterdir()) == names
    receipt = json.loads(text)
    child_id, generation = _heads_by_scope(chain.root)["shadow"]
    assert receipt["child_snapshot_id"] == child_id
    assert generation == chain.heads["shadow"][1] + 1
    assert _heads_by_scope(chain.root)["distfill"] == chain.heads["distfill"]
    fill = _fill(chain)
    assert receipt["source_snapshot_id"] == fill["source_snapshot_id"]
    assert receipt["publish_scope"] == "distfill" and receipt["scope"] == "shadow"
    assert receipt["schema_version"] == "dist_tier4_publish.v1"
    assert receipt["snapshot_id"] == "fake"
    assert receipt["fill_receipt_sha256"] == _sha(chain.report / "receipt.json")
    assert receipt["tier4_parquet_sha256"] == _sha(out / "tier4_forecasts.parquet")
    assert receipt["forecast_rows_sha256"] == _sha(out / "forecast_rows.parquet")
    years = receipt["forecast_years"]
    assert years
    assert sum(entry["rows_after"] for entry in years.values()) == 2
    assert not _partials(chain.tmp)


def test_an_existing_out_is_refused_and_left_untouched(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    _refused(capsys, _argv(chain.root, chain.report, out), "CONTRACT_MISMATCH", "out_exists")
    assert (out / "keep.txt").read_text() == "mine"
    _untouched(chain, tmp_path)


def test_an_existing_out_is_refused_before_the_fill_report_is_read(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    argv = _argv(chain.root, tmp_path / "absent", out)
    _refused(capsys, argv, "CONTRACT_MISMATCH", "out_exists")
    assert _heads_by_scope(chain.root) == chain.heads


def test_a_missing_out_parent_is_refused(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    out = tmp_path / "absent" / "out"
    _refused(
        capsys, _argv(chain.root, chain.report, out), "CONTRACT_MISMATCH", "out_parent_missing"
    )
    assert not (tmp_path / "absent").exists()
    _untouched(chain, tmp_path)


def test_a_store_without_a_catalog_is_refused_and_not_created(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    store = tmp_path / "bare"
    store.mkdir()
    out = tmp_path / "out"
    _refused(capsys, _argv(store, chain.report, out), "CONTRACT_MISMATCH", "catalog_missing")
    assert not (store / "catalog.sqlite").exists()
    assert not out.exists()


def test_a_missing_fill_report_is_refused(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    out = tmp_path / "out"
    argv = _argv(chain.root, tmp_path / "nofill", out)
    _refused(capsys, argv, "CONTRACT_MISMATCH", "fill_receipt_unreadable")
    assert not out.exists()
    _untouched(chain, tmp_path)


@pytest.mark.parametrize("case", sorted(INVALID_FILL))
def test_an_invalid_fill_receipt_is_refused_before_the_build(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
    case,
):
    _no_build(monkeypatch)
    report = _report(tmp_path / case, INVALID_FILL[case](_fill(chain)))
    out = tmp_path / "out"
    _refused(capsys, _argv(chain.root, report, out), "CONTRACT_MISMATCH", "fill_receipt_invalid")
    assert not out.exists()
    _untouched(chain, tmp_path)


def test_a_sealed_store_is_refused_before_the_build(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    _write_seal_file(chain.root, "seal/sealed.json")
    _insert_seal(chain.conn, "seal", json.dumps({"storage_key": "seal/sealed.json"}))
    _checkpoint(chain.conn)
    out = tmp_path / "out"
    _refused(capsys, _argv(chain.root, chain.report, out), "SNAPSHOT_CONFLICT", "store_sealed")
    assert not out.exists()
    _untouched(chain, tmp_path)


def test_a_sealed_store_in_another_slot_is_refused_before_the_build(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    _write_seal_file(chain.root, "trial-1/sealed.json")
    _insert_seal(chain.conn, "trial-1", json.dumps({"storage_key": "trial-1/sealed.json"}))
    _checkpoint(chain.conn)
    out = tmp_path / "out"
    _refused(capsys, _argv(chain.root, chain.report, out), "SNAPSHOT_CONFLICT", "store_sealed")
    assert not out.exists()
    _untouched(chain, tmp_path)


def test_an_incompatible_catalog_is_refused_before_the_build(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    # Edit the recorded checksum of an applied ops migration: require_current refuses it.
    chain.conn.execute(
        "UPDATE schema_versions SET checksum = 'edited' WHERE owner = ? AND version = 1",
        (ops_schema.OWNER,),
    )
    _checkpoint(chain.conn)
    out = tmp_path / "out"
    assert tool.main(_argv(chain.root, chain.report, out)) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err.splitlines()[-1])
    assert payload == {
        "refused": "INTEGRITY_FAILED",
        "message": f"{ops_schema.OWNER} migration differs from the one applied",
        "details": {"reason": "checksum_mismatch", "owner": ops_schema.OWNER, "version": 1},
    }
    assert not out.exists()
    _untouched(chain, tmp_path)


def test_a_stale_fill_report_is_refused(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    stale = _report(tmp_path / "stale", {**_fill(chain), "child_snapshot_id": "snap-other"})
    out = tmp_path / "out"
    _refused(capsys, _argv(chain.root, stale, out), "CONTRACT_MISMATCH", "fill_child_mismatch")
    assert not out.exists()
    _untouched(chain, tmp_path)


def test_a_tier4_error_from_the_build_is_refused(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _stub(monkeypatch)

    def fail(*_a, **_k):
        raise tier4.Tier4Error("forced")

    monkeypatch.setattr(tool.inputs, "build", fail)
    out = tmp_path / "out"
    payload = _refused(capsys, _argv(chain.root, chain.report, out), "tier4_build")
    assert payload == {"refused": "tier4_build", "message": "forced", "details": {}}
    assert not out.exists()
    _untouched(chain, tmp_path)


def test_an_empty_build_is_refused_and_publishes_nothing(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    empty = _frame()
    for p in PRODUCERS:
        empty[p] = np.nan
    _stub(monkeypatch, build_frame=empty)
    out = tmp_path / "out"
    _refused(capsys, _argv(chain.root, chain.report, out), "CONTRACT_MISMATCH", "empty_build")
    assert not out.exists()
    _untouched(chain, tmp_path)


def test_a_failed_final_rename_leaves_no_out_and_a_rerun_reuses_the_child(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _stub(monkeypatch)
    real_rename, failed = os.rename, []

    def fail_final(src, dst):
        if Path(dst) == tmp_path / "out" and not failed:
            failed.append(dst)
            raise OSError("injected rename failure")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", fail_final)
    out = tmp_path / "out"
    with pytest.raises(OSError, match="injected"):
        tool.main(_argv(chain.root, chain.report, out))
    assert not out.exists()
    assert not _partials(tmp_path)
    child_id, generation = _heads_by_scope(chain.root)["shadow"]
    assert child_id != chain.heads["shadow"][0]
    assert generation == chain.heads["shadow"][1] + 1

    again = tmp_path / "again"
    assert tool.main(_argv(chain.root, chain.report, again)) == 0
    assert json.loads((again / "receipt.json").read_text())["child_snapshot_id"] == child_id
    assert _heads_by_scope(chain.root)["shadow"] == (child_id, generation)
    assert not _partials(tmp_path)


def test_a_head_that_is_not_the_published_child_is_refused(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _stub(monkeypatch)
    real_commit = tool.child.commit

    def other_child(*args, **kwargs):
        return {**real_commit(*args, **kwargs), "child_snapshot_id": "snap-other"}

    monkeypatch.setattr(tool.child, "commit", other_child)
    out = tmp_path / "out"
    _refused(capsys, _argv(chain.root, chain.report, out), "SNAPSHOT_CONFLICT", "head_moved")
    assert not out.exists()
    assert not _partials(tmp_path)
    assert _heads_by_scope(chain.root)["shadow"][0] != chain.heads["shadow"][0]


ZERO_COUNTS = {"before": 0, "after": 0, "new": 0, "lost": 0}


def _forecasts(rows):
    """A frame of ``(ticker, date, {producer: value})`` rows with every producer column."""
    records = [
        {"ticker": t, "event_date": pd.Timestamp(d), **{p: np.nan for p in PRODUCERS}, **vals}
        for t, d, vals in rows
    ]
    return pd.DataFrame(records).astype({"event_date": "datetime64[us]"})


def test_forecast_counts_compares_two_tables_by_key_and_year():
    stored = _forecasts([
        ("AAA", "2024-01-05", {PRODUCER: 1.0}),
        ("AAA", "2024-02-05", {}),
        ("BBB", "2025-03-05", {LOST: 0.5}),
        ("BBB", "2025-04-05", {PRODUCER: 3.0}),
    ])
    built = _forecasts([
        ("AAA", "2024-01-05", {PRODUCER: 1.0}),
        ("AAA", "2024-02-05", {PRODUCER: 2.0}),
        ("BBB", "2025-03-05", {}),
        ("CCC", "2025-06-05", {PRODUCER: 4.0}),
    ])
    rows, years = tool.forecast_counts(stored, built)
    assert years == {
        "2024": {
            "rows_before": 2,
            "rows_after": 2,
            PRODUCER: {"before": 1, "after": 2, "new": 1, "lost": 0},
            LOST: ZERO_COUNTS,
            **{p: ZERO_COUNTS for p in PRODUCERS[2:]},
        },
        "2025": {
            "rows_before": 2,
            "rows_after": 2,
            PRODUCER: {"before": 1, "after": 1, "new": 1, "lost": 1},
            LOST: {"before": 1, "after": 0, "new": 0, "lost": 1},
            **{p: ZERO_COUNTS for p in PRODUCERS[2:]},
        },
    }
    assert rows["ticker"].tolist() == ["AAA", "AAA", "BBB", "BBB", "CCC"]
    dates = ["2024-01-05", "2024-02-05", "2025-03-05", "2025-04-05", "2025-06-05"]
    assert list(rows["event_date"]) == [pd.Timestamp(d) for d in dates]
    assert rows["in_parent"].tolist() == [True, True, True, True, False]
    assert rows["in_child"].tolist() == [True, True, True, False, True]
    assert rows[f"{PRODUCER}_before"].tolist() == [True, False, False, True, False]
    assert rows[f"{PRODUCER}_after"].tolist() == [True, True, False, False, True]
    assert rows[f"{LOST}_before"].tolist() == [False, False, True, False, False]
    assert rows[f"{LOST}_after"].tolist() == [False, False, False, False, False]
    for p in PRODUCERS[2:]:
        assert not rows[f"{p}_before"].any() and not rows[f"{p}_after"].any()


def test_a_failed_counts_write_leaves_the_head_untouched(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    _stub(monkeypatch)
    real_to_parquet = pd.DataFrame.to_parquet

    def fail_counts(self, path, *args, **kwargs):
        if Path(path).name == "forecast_rows.parquet":
            raise OSError("injected counts failure")
        return real_to_parquet(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_counts)
    out = tmp_path / "out"
    with pytest.raises(OSError, match="injected counts failure"):
        tool.main(_argv(chain.root, chain.report, out))
    assert not out.exists()
    _untouched(chain, tmp_path)


def test_a_refused_parent_read_is_refused_before_the_build(
    chain,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _no_build(monkeypatch)
    seen = []

    def refuse_read(_repository, snapshot):
        seen.append(snapshot.snapshot_id)
        raise tool.inputs._refuse("duplicate_keys", "forced")

    monkeypatch.setattr(tool.inputs, "read_stored", refuse_read)
    out = tmp_path / "out"
    argv = _argv(chain.root, chain.report, out)
    payload = _refused(capsys, argv, "CONTRACT_MISMATCH", "duplicate_keys")
    assert payload["message"] == "forced"
    assert seen == [_fill(chain)["source_snapshot_id"]]
    assert not out.exists()
    _untouched(chain, tmp_path)
