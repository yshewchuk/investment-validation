"""W0a part 2 end to end: a real catalog, real committed snapshots and the real readers, through `wc.main`.

Only run's config, the native registration, the sealed panel and the panel id are stubbed. The calendar (from
daily_market), the chain keys, the tier-4 presence read, the crush scan and the label reader are the real ones.
"""
import datetime as dt
import json
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa

from engine.v2.data.iv_crush_table import IV_CRUSH_CONTRACT
from engine.v2.data.query import ARROW_TYPES
from engine.v2.data.repository import Repository
from engine.v2.foundation import content_hash, to_document
from engine.v2.research.event_target_store import publish_event_targets
from experiments import widen_coverage as wc
from tests.data_scan_support import catalog_and_store, commit_tables, contract_for, contract_ref_for, publish_and_inspect
from tests.test_v2_research_chain_read_cap import _rows

# (event_id, ticker, day, chains, forecast, crush). Every event is an AMC print on a trading day, so its chain keys are
# (ticker, day) and (ticker, next trading day) when chains is "both". forecast: ok | absent | null. crush: ok | session |
# flag | nofrag | skipped (the outcome the crush context or label check gives for that event).
CASES = [
    ("e1", "AA", "2019-03-12", "none", "ok", "ok"),
    ("e2", "BB", "2019-03-13", "both", "absent", "ok"),
    ("e3", "CC", "2019-03-14", "both", "null", "ok"),
    ("e4", "DD", "2019-03-15", "both", "ok", "session"),
    ("e5", "EE", "2019-03-18", "both", "ok", "flag"),
    ("e6", "FF", "2019-03-19", "both", "ok", "nofrag"),
    ("e7", "GG", "2019-03-20", "both", "ok", "skipped"),
    ("e8", "HH", "2019-03-21", "both", "ok", "ok"),
    ("e9", "II", "2020-03-10", "both", "ok", "ok"),
    ("e10", "JJ", "2019-03-22", "none", "ok", "ok"),  # no chains, but forecast and crush are fine: nesting
]
EVENTS = contract_for("earnings_events")
EVENT_IDS = sorted(c[0] for c in CASES)
DAYS = pd.bdate_range("2015-12-01", "2026-06-30")
PROVENANCE = {"producer": "synthetic-test", "source_publication": "unverified"}


def _dummy(column):
    physical = ARROW_TYPES.get(column.physical_type, pa.string())
    if pa.types.is_timestamp(physical) or pa.types.is_date(physical):
        return dt.datetime(2000, 1, 1)
    if pa.types.is_boolean(physical):
        return False
    if pa.types.is_string(physical):
        return "x"
    return 0.0 if pa.types.is_floating(physical) else 0


def _complete(contract, row):
    """Every contract column: the given value, else null when nullable, else a type-correct dummy."""
    return {c.name: row.get(c.name, None if c.nullable else _dummy(c)) for c in contract.columns}


def _as_day(column, stamp):
    """A non-null day value of the column's own type: a datetime for timestamp/date columns, else ISO text."""
    physical = ARROW_TYPES.get(column.physical_type, pa.string())
    if pa.types.is_timestamp(physical) or pa.types.is_date(physical):
        return stamp.to_pydatetime()
    return stamp.date().isoformat()


def _target(ticker, stamp, *, skipped):
    """An iv_crush_targets row. event_date is ISO text (the primary key). crush_pct_iv30 and available_as_of_date are
    null exactly when skipped; skip_reason is null exactly when not skipped."""
    by_name = {c.name: c for c in IV_CRUSH_CONTRACT.columns}
    return _complete(IV_CRUSH_CONTRACT, {
        "ticker": ticker, "event_date": stamp.date().isoformat(), "skipped": skipped,
        "crush_pct_iv30": None if skipped else -5.0,
        "available_as_of_date": None if skipped else _as_day(by_name["available_as_of_date"], stamp),
        "skip_reason": "synthetic skip" if skipped else None})


def _fragments(store, name, groups, *, complete):
    """A (contract, records) pair: one real fragment per partition key, rows in primary-key order."""
    contract = contract_for(name)
    ref = contract_ref_for(contract)
    records = []
    for key, rows in groups.items():
        ordered = [_complete(contract, r) for r in rows] if complete else list(rows)
        ordered.sort(key=lambda r: tuple(r[c] for c in contract.primary_key))
        records.append(publish_and_inspect(store, contract, ref, ordered, key))
    return contract, records


def _world(tmp_path):
    """The main snapshot (option_chains, daily_market, tier4_forecasts) and the crush snapshot in the same catalog."""
    conn, clock, store = catalog_and_store(tmp_path)
    chains, daily, forecasts, events, targets = {}, {}, [], [], []
    for eid, ticker, day, chain, forecast, crush in CASES:
        stamp = pd.Timestamp(day)
        if chain == "both":
            after = DAYS[DAYS.get_loc(stamp) + 1]
            chains.setdefault(stamp.year, []).extend([(ticker, stamp, 100.0), (ticker, after, 101.0)])
        if forecast != "absent":
            forecasts.append({"ticker": ticker, "event_date": stamp, "pred_abs_move": None if forecast == "null" else 4.0,
                              "pred_iv_crush_30": -1.0})
        events.append(_complete(EVENTS, {
            "event_id": eid, "ticker": ticker, "event_date": stamp, "year": stamp.year,
            "session": "BMO" if crush == "session" else "AMC", "date_conflict": crush == "flag",
            "event_cluster_id": None}))
        if crush != "nofrag":
            targets.append(_target(ticker, stamp, skipped=crush == "skipped"))
    for day in DAYS:
        daily.setdefault(day.year, []).append({"ticker": "CAL", "date": day, "year": day.year})
    tables = {
        "option_chains": _fragments(store, "option_chains", {str(y): _rows(y, e) for y, e in chains.items()},
                                    complete=False),
        "daily_market": _fragments(store, "daily_market", {str(y): rows for y, rows in daily.items()}, complete=True),
        "tier4_forecasts": _fragments(store, "tier4_forecasts", {"all": forecasts}, complete=True),
    }
    main = commit_tables(conn, clock, {n: recs for n, (_, recs) in tables.items()},
                         {n: contract for n, (contract, _) in tables.items()}, receipt_id="w0a-main", store=store)
    crush = publish_event_targets(Repository(conn, store), source_snapshot=main, provenance=PROVENANCE,
                                  events_contract=EVENTS, events=events,
                                  target_contract=IV_CRUSH_CONTRACT, targets=targets, max_rows=1000,
                                  max_object_bytes=10 ** 7, max_total_bytes=10 ** 8)
    conn.close()
    return main, crush


def _zero(year):
    return {"year": year, "events": 0, "no_window": {"session": 0, "no_entry_close": 0, "no_exit_close": 0},
            "with_chains": 0, "no_chains": 0, "chain_share": None, "forecast_missing": 0, "with_forecasts": 0,
            "forecast_share": None, "crush_context_conflict": 0, "crush_label_missing": 0, "crush_label_skipped": 0,
            "with_crush_label": 0, "crush_label_share": None}


# 2019: nine events. e1 and e10 have no chains; e2 and e3 have no forecast; e4 and e5 fail the crush context;
# e6 has no crush fragment; e7 is skipped; e8 is counted. 2020: e9 is counted.
Y2019 = {"year": "2019", "events": 9, "no_window": {"session": 0, "no_entry_close": 0, "no_exit_close": 0},
         "with_chains": 7, "no_chains": 2, "chain_share": 7 / 9, "forecast_missing": 2, "with_forecasts": 5,
         "forecast_share": 5 / 9, "crush_context_conflict": 2, "crush_label_missing": 1, "crush_label_skipped": 1,
         "with_crush_label": 1, "crush_label_share": 1 / 9}
Y2020 = {"year": "2020", "events": 1, "no_window": {"session": 0, "no_entry_close": 0, "no_exit_close": 0},
         "with_chains": 1, "no_chains": 0, "chain_share": 1.0, "forecast_missing": 0, "with_forecasts": 1,
         "forecast_share": 1.0, "crush_context_conflict": 0, "crush_label_missing": 0, "crush_label_skipped": 0,
         "with_crush_label": 1, "crush_label_share": 1.0}
EXPECTED_YEARS = [_zero("2016"), _zero("2017"), _zero("2018"), Y2019, Y2020] + [_zero(str(y)) for y in range(2021, 2026)]


def test_the_real_store_counts_every_outcome_once_through_main(tmp_path, monkeypatch, capsys):
    main, crush = _world(tmp_path)
    seen_scans = []
    original_scan = Repository.scan

    def spy(self, query, *args, **kwargs):
        if kwargs.get("table_name") == "iv_crush_targets":
            seen_scans.append(tuple(query.columns))
        return original_scan(self, query, *args, **kwargs)

    def load_sealed(conn, store, spec, ref, *, max_object_bytes, workers):
        repository = Repository(conn, store)
        return {"repository": repository, "snapshot": repository.resolve(main.snapshot_id), "binding": "bind-e2e",
                "plan": {"plan_id": "plan-e2e"}, "excluded_events": 0,
                "events": [{"event_id": eid, "ticker": t, "event_date": day, "session": "AMC"}
                           for eid, t, day, *_ in CASES]}

    cfg = {"catalog": str(tmp_path / "catalog.sqlite"), "store_root": str(tmp_path / "store"), "spec": "spec.json",
           "plan_ref": "ref.json", "snapshot_id": main.snapshot_id, "crush_snapshot_id": crush.snapshot_id,
           "production_hash": main.table_versions["tier4_forecasts"].manifest_hash}
    monkeypatch.setattr(Repository, "scan", spy)
    monkeypatch.setattr(wc, "_config", lambda path: cfg)
    monkeypatch.setattr(wc, "_read_json", lambda path, reason: {})
    monkeypatch.setattr(wc, "experiment_spec_from_document", lambda doc: "SPEC")
    monkeypatch.setattr(wc, "from_document", lambda cls, doc: "REF")
    monkeypatch.setattr(wc, "read_native_registration",
                        lambda conn, store, spec: SimpleNamespace(document={"snapshot": to_document(main)}))
    monkeypatch.setattr(wc, "load_sealed_panel", load_sealed)
    monkeypatch.setattr(wc, "derive_panel_id", lambda plan: "panel-e2e")

    out = tmp_path / "coverage.json"
    code = wc.main(["--sources-config", "config.json", "--out", str(out)])
    captured = capsys.readouterr()

    assert code == 0
    doc = json.loads(out.read_bytes())
    assert json.loads(captured.out) == {"content_hash": doc["content_hash"],
                                        "years_below_floor": ["2016", "2017", "2018", "2021", "2022", "2023", "2024",
                                                              "2025"]}
    assert doc["content_hash"] == content_hash({k: v for k, v in doc.items() if k != "content_hash"})
    assert doc["stages"] == ["chain_keys", "tier4_forecasts", "crush_label"]
    assert doc["years"] == EXPECTED_YEARS
    assert doc["dropped"] == {"not_admitted": 0, "outside_years": 0}
    assert doc["inputs"] == {
        "plan_id": "plan-e2e", "panel_id": "panel-e2e", "sealed_binding": "bind-e2e",
        "snapshot_id": main.snapshot_id, "snapshot_hash": content_hash(to_document(main)),
        "production_table_hash": main.table_versions["tier4_forecasts"].manifest_hash,
        "event_ids_hash": content_hash(EVENT_IDS), "crush_snapshot_id": crush.snapshot_id,
        "crush_snapshot_hash": content_hash(to_document(crush)),
        "crush_targets_table_hash": crush.table_versions["iv_crush_targets"].manifest_hash,
        "crush_events_table_hash": crush.table_versions["earnings_events"].manifest_hash}
    assert "widen coverage tier4" in captured.err and "widen coverage crush label" in captured.err
    assert seen_scans and set(seen_scans) == {("ticker", "event_date", "skipped")}
