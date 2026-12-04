"""W0a part 1 coverage report: synthetic fixtures only (no data/, no store). Expected values are hand-written literals."""
import json
import os
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from engine.v2.data.errors import DataError, fail as data_fail
from engine.v2.data.repository import Repository
from engine.v2.foundation import content_hash
from engine.v2.ops.errors import OpsError
from engine.v2.research._pricing import TradingCalendar
from experiments import widen_coverage as wc
from tests.test_v2_research_chain_read_cap import _commit_chains, _rows

CAP = 805306368  # 768 MiB, hand-written
EXCLUDED = 5  # the sealed panel's excluded_events
# (event_id, ticker, event_date, session, entry, exit, chain). Entry/exit are the hand-written calendar dates for the
# event's own session: AMC = (day, next weekday); BMO = (previous weekday, day). None means the calendar has no close.
# chain: "both", "entry", "exit" (the key present) or "none".
CHAIN_ROWS = [
    ("e15a", "T15a", "2015-06-10", "AMC", None, None, "none"),
    ("e19a", "T19a", "2019-03-12", "AMC", "2019-03-12", "2019-03-13", "both"),
    ("e19b", "T19b", "2019-04-10", "BMO", "2019-04-09", "2019-04-10", "both"),
    ("e19c", "T19c", "2019-06-13", "AMC", "2019-06-13", "2019-06-14", "exit"),
    ("e19d", "T19d", "2019-09-17", "XX", None, None, "none"),
    ("e20a", "T20a", "2020-03-10", "AMC", "2020-03-10", "2020-03-11", "both"),
    ("e20b", "T20b", "2020-05-13", "BMO", "2020-05-12", "2020-05-13", "both"),
    ("e20c", "T20c", "2020-07-08", "AMC", "2020-07-08", "2020-07-09", "both"),
    ("e20d", "T20d", "2020-05-13", "BMO", "2020-05-12", "2020-05-13", "both"),
    ("e21a", "T21a", "2021-02-09", "AMC", "2021-02-09", "2021-02-10", "both"),
    ("e21b", "T21b", "2021-05-11", "BMO", "2021-05-10", "2021-05-11", "both"),
    ("e21c", "T21c", "2021-08-10", "AMC", "2021-08-10", "2021-08-11", "both"),
    ("e21d", "T21d", "2021-10-13", "AMC", "2021-10-13", "2021-10-14", "both"),
    ("e22a", "T22a", "2022-03-15", "BMO", "2022-03-14", "2022-03-15", "both"),
    ("e22b", "T22b", "2022-07-12", "AMC", "2022-07-12", "2022-07-13", "none"),
    ("e22c", "T22c", "2022-10-18", "XX", None, None, "none"),
    ("e23a", "T23a", "2023-02-14", "AMC", "2023-02-14", "2023-02-15", "both"),
    ("e23b", "T23b", "2023-04-12", "BMO", "2023-04-11", "2023-04-12", "both"),
    ("e23c", "T23c", "2023-06-15", "AMC", "2023-06-15", "2023-06-16", "both"),
    ("e24a", "T24a", "2024-03-12", "BMO", "2024-03-11", "2024-03-12", "both"),
    ("e24b", "T24b", "2024-08-14", "AMC", "2024-08-14", "2024-08-15", "both"),
    ("e25a", "T25a", "2025-02-11", "AMC", "2025-02-11", "2025-02-12", "both"),
    ("e25b", "T25b", "2025-05-14", "BMO", "2025-05-13", "2025-05-14", "none"),
    ("e26a", "T26a", "2026-02-10", "AMC", "2026-02-10", "2026-02-11", "none"),
]


def _filler():
    """2017: twenty AMC events on consecutive March weekdays; the first nine have both chain keys (share 0.45)."""
    days = pd.bdate_range("2017-03-01", periods=21)
    return [(f"f17-{i:02d}", f"F{i:02d}", days[i].date().isoformat(), "AMC", days[i].date().isoformat(),
             days[i + 1].date().isoformat(), "both" if i < 9 else "none") for i in range(20)]


ROWS = CHAIN_ROWS + _filler()
CAL = TradingCalendar(pd.bdate_range("2015-12-01", "2026-06-30"))
MAIN = SimpleNamespace(snapshot_id="main", table_versions={"tier4_forecasts": SimpleNamespace(manifest_hash="prod-hash")})


CRUSH = SimpleNamespace(snapshot_id="crush", table_versions={
    "iv_crush_targets": SimpleNamespace(manifest_hash="crush-targets-hash"),
    "earnings_events": SimpleNamespace(manifest_hash="crush-events-hash")})


def _row(year, events, drops, with_chains, no_chains, share):
    """A hand-written expected row: drops are (session, no_entry_close, no_exit_close). In these fakes every event with
    both chain keys also has forecasts and a counted crush label, so the joint counts equal the chain counts."""
    return {"year": year, "events": events, "no_window": dict(zip(wc.NO_WINDOW, drops)),
            "with_chains": with_chains, "no_chains": no_chains, "chain_share": share,
            "forecast_missing": 0, "with_forecasts": with_chains, "forecast_share": share,
            "crush_context_conflict": 0, "crush_label_missing": 0, "crush_label_skipped": 0,
            "with_crush_label": with_chains, "crush_label_share": share}


HAPPY = [
    _row("2016", 0, (0, 0, 0), 0, 0, None),
    _row("2017", 20, (0, 0, 0), 9, 11, 0.45),
    _row("2018", 0, (0, 0, 0), 0, 0, None),
    _row("2019", 4, (1, 0, 0), 2, 1, 0.5),
    _row("2020", 4, (0, 0, 0), 4, 0, 1.0),
    _row("2021", 4, (0, 0, 0), 4, 0, 1.0),
    _row("2022", 3, (1, 0, 0), 1, 1, 1 / 3),
    _row("2023", 3, (0, 0, 0), 3, 0, 1.0),
    _row("2024", 2, (0, 0, 0), 2, 0, 1.0),
    _row("2025", 2, (0, 0, 0), 1, 1, 0.5),
]
# Truncated calendar: it starts on a BMO day (no entry close) and ends on an AMC day (no exit close).
TRUNC_CAL = TradingCalendar(pd.bdate_range("2021-02-08", "2021-10-13"))
TRUNC_ROWS = [
    ("t1", "TA", "2021-06-10", "AMC", "2021-06-10", "2021-06-11", "both"),
    ("t2", "TB", "2021-02-08", "BMO", None, None, "none"),
    ("t3", "TC", "2021-10-13", "AMC", None, None, "none"),
    ("t4", "TD", "2021-03-02", "XX", None, None, "none"),
    ("t5", "TE", "2021-04-07", "AMC", "2021-04-07", "2021-04-08", "none"),
]
MONTH_ROWS = [
    ("m19b", "T19b", "2019-04-10", "BMO", "2019-04-09", "2019-04-10", "both"),
    ("m19c", "T19c", "2019-06-13", "AMC", "2019-06-13", "2019-06-14", "both"),
    ("m20x", "T20x", "2020-01-31", "AMC", "2020-01-31", "2020-02-03", "both"),
]


def _present(rows):
    """The (ticker, date) chain keys the fake option-chain store holds, from each row's hand-written windows."""
    keys = set()
    for _, ticker, _, _, entry, exit_, chain in rows:
        if entry and chain in ("both", "entry"):
            keys.add((ticker, pd.Timestamp(entry)))
        if exit_ and chain in ("both", "exit"):
            keys.add((ticker, pd.Timestamp(exit_)))
    return keys


class FakeRepo:
    """The sealed repository as `_RecordMemo` sees it: one iv_crush_targets fragment per target key."""

    def __init__(self, fakes):
        self.fakes = fakes

    def fragment_records(self, snapshot, table_name):
        assert table_name == "iv_crush_targets"
        return [SimpleNamespace(partition_key=t, time_min=d) for t, d in sorted(self.fakes.crush_targets)]


class Fakes:
    """Recording stand-ins for the calendar, chain-store and read collaborators of `coverage`, and the sealed panel.
    By default every event has a tier-4 row, a crush earnings row and a crush target; tests alter these lists."""

    def __init__(self, rows=ROWS, *, cal=CAL, chain_error=None):
        self.rows, self.cal, self.chain_error = rows, cal, chain_error
        self.present = _present(rows)
        self.calendar_calls, self.chain_calls, self.read_calls, self.label_calls = [], [], [], []
        self.tier4_error, self.dupe_labels = None, False
        days = [(r[0], r[1], pd.Timestamp(r[2]), r[3]) for r in rows]
        self.tier4 = [{"ticker": t, "event_date": d, "pred_abs_move": 1.0, "pred_iv_crush_30": -1.0}
                      for _, t, d, _ in days]
        self.crush_events = [{"event_id": e, "ticker": t, "event_date": d, "session": s, "date_conflict": False,
                              "event_cluster_id": None} for e, t, d, s in days]
        self.crush_targets = {(t, d.date().isoformat()) for _, t, d, _ in days}
        self.skipped = set()
        self.repo = FakeRepo(self)

    def sealed(self):
        return {"repository": self.repo, "snapshot": MAIN, "binding": "bind-w0a", "plan": {"plan_id": "plan-w0a"},
                "excluded_events": EXCLUDED,
                "events": [{"event_id": r[0], "ticker": r[1], "event_date": r[2], "session": r[3]} for r in self.rows]}

    def readers(self):
        return {"calendar": self.calendar, "chain_keys": self.chain_keys, "read": self.read, "labels": self.labels}

    def read(self, repository, snapshot, table, columns, *, key_filter=(), batch_filter=None, max_object_bytes=None):
        self.read_calls.append(table)
        assert max_object_bytes == 1 << 28  # the Stage A cap, MAX_OBJECT_BYTES
        if table == "tier4_forecasts":
            if self.tier4_error is not None:
                raise self.tier4_error
            frame = pd.DataFrame(self.tier4, columns=list(columns))
        else:
            assert table == "earnings_events"
            frame = pd.DataFrame(self.crush_events, columns=list(columns))
        return batch_filter(frame) if batch_filter else frame

    def labels(self, repository, snapshot, table, columns, want, *, max_object_bytes):
        self.label_calls.extend(want["event_id"])
        rows = [{"ticker": t, "event_date": d, "skipped": (t, d.date().isoformat()) in self.skipped}
                for t, d in zip(want["ticker"], want["event_date"])]
        return rows * 2 if self.dupe_labels else rows

    def calendar(self, repository, snapshot, *, max_object_bytes):
        self.calendar_calls.append(max_object_bytes)
        return self.cal

    def chain_keys(self, repository, snapshot, keys, *, max_object_bytes):
        self.chain_calls.append((list(keys), max_object_bytes))
        if self.chain_error is not None:
            raise self.chain_error
        return {k for k in keys if k in self.present}


def test_happy_path_matches_the_hand_written_years():
    fakes = Fakes()
    out = wc.coverage(fakes.sealed(), crush_snapshot=CRUSH, **fakes.readers())
    assert out["years"] == HAPPY
    assert out["years_below_floor"] == ["2016", "2018", "2022"]
    assert out["dropped"] == {"not_admitted": 5, "outside_years": 2}
    assert len(out["event_ids"]) == 42
    assert fakes.calendar_calls == [CAP]
    assert {cap for _, cap in fakes.chain_calls} == {CAP}
    assert fakes.read_calls == ["tier4_forecasts", "earnings_events"]  # one forecast read, one crush scan
    assert len(fakes.label_calls) == 26  # one label read: the events with both chain keys (9+2+4+4+1+3+2+1)


def test_the_chain_keys_calls_are_one_per_key_month_within_each_event_year():
    fakes = Fakes(rows=MONTH_ROWS)
    wc.coverage(fakes.sealed(), crush_snapshot=CRUSH, **fakes.readers())
    assert fakes.chain_calls == [
        ([("T19b", pd.Timestamp("2019-04-09")), ("T19b", pd.Timestamp("2019-04-10"))], CAP),
        ([("T19c", pd.Timestamp("2019-06-13")), ("T19c", pd.Timestamp("2019-06-14"))], CAP),
        ([("T20x", pd.Timestamp("2020-01-31"))], CAP),
        ([("T20x", pd.Timestamp("2020-02-03"))], CAP),
    ]


def test_truncated_calendar_produces_no_entry_close_no_exit_close_and_session_drops():
    fakes = Fakes(rows=TRUNC_ROWS, cal=TRUNC_CAL)
    out = wc.coverage(fakes.sealed(), crush_snapshot=CRUSH, **fakes.readers())
    assert [r["events"] for r in out["years"]] == [0, 0, 0, 0, 0, 5, 0, 0, 0, 0]
    assert out["years"][5] == _row("2021", 5, (1, 1, 1), 1, 1, 0.2)
    assert out["years_below_floor"] == ["2016", "2017", "2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025"]
    assert out["dropped"] == {"not_admitted": 5, "outside_years": 0}


def test_empty_population_refuses_before_any_calendar_or_chain_read():
    fakes = Fakes(rows=[r for r in ROWS if r[2][:4] in ("2015", "2026")])
    with pytest.raises(DataError) as exc:
        wc.coverage(fakes.sealed(), crush_snapshot=CRUSH, **fakes.readers())
    assert exc.value.problem.code == "POPULATION_COLLAPSED"
    assert exc.value.problem.retryable is False
    assert fakes.calendar_calls == [] and fakes.chain_calls == [] and fakes.read_calls == []


def test_an_existing_output_is_refused_before_anything_is_read(tmp_path, monkeypatch):
    out = tmp_path / "coverage.json"
    out.write_bytes(b"previous")
    reads = []
    monkeypatch.setattr(wc, "_config", lambda path: reads.append(path))
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(out))
    assert exc.value.problem.code == "INVALID_EXPERIMENT_SPEC"
    assert exc.value.problem.details == {"reason": "output_exists"}
    assert exc.value.problem.retryable is False
    assert out.read_bytes() == b"previous"
    assert reads == []


def test_a_missing_output_directory_is_refused_before_anything_is_read(tmp_path, monkeypatch):
    reads = []
    monkeypatch.setattr(wc, "_config", lambda path: reads.append(path))
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "absent" / "coverage.json"))
    assert exc.value.problem.code == "INVALID_EXPERIMENT_SPEC"
    assert exc.value.problem.details == {"reason": "output_dir_missing"}
    assert exc.value.problem.retryable is False
    assert reads == []


CFG = {"catalog": "catalog.db", "store_root": "store", "spec": "spec.json", "plan_ref": "ref.json",
       "snapshot_id": "main", "crush_snapshot_id": "crush", "production_hash": "prod-hash"}


class _Conn:
    closed = False

    def close(self):
        self.closed = True


def _world(monkeypatch, fakes, *, crush=CRUSH, **cfg_changes):
    """Patch run's collaborators on the module. Returns the record of opened connections and panel loads."""
    seen = {"conns": [], "loads": 0, "workers": []}
    cfg = {**CFG, **cfg_changes}
    snapshots = {"main": MAIN, "crush": crush}

    def open_catalog(_cfg):
        seen["conns"].append(_Conn())
        return seen["conns"][-1], "store"

    def load_sealed(conn, store, spec, ref, *, max_object_bytes, workers):
        seen["loads"] += 1
        seen["workers"].append(workers)
        return {**fakes.sealed(), "rows": ["dropped by the report"]}

    monkeypatch.setattr(wc, "_config", lambda path: cfg)
    monkeypatch.setattr(wc, "_read_json", lambda path, reason: {})
    monkeypatch.setattr(wc, "experiment_spec_from_document", lambda doc: "SPEC")
    monkeypatch.setattr(wc, "from_document", lambda cls, doc: "REF")
    monkeypatch.setattr(wc, "_open", open_catalog)
    monkeypatch.setattr(wc, "read_native_registration",
                        lambda conn, store, spec: SimpleNamespace(document={"snapshot": {"snapshot_id": "main"}}))
    monkeypatch.setattr(wc, "Repository", lambda conn, store, pin_snapshots: "repository")
    monkeypatch.setattr(wc, "_bound_snapshot", lambda conn, snapshot_id: None)
    monkeypatch.setattr(wc, "_snapshot", lambda repository, snapshot_id: snapshots[snapshot_id])
    monkeypatch.setattr(wc, "to_document", lambda snapshot: {"snapshot_id": snapshot.snapshot_id})
    monkeypatch.setattr(wc, "load_sealed_panel", load_sealed)
    monkeypatch.setattr(wc, "derive_panel_id", lambda plan: "panel-w0a")
    return seen


def test_a_wrong_snapshot_id_refuses_before_the_sealed_panel_loads(monkeypatch, tmp_path):
    fakes = Fakes()
    seen = _world(monkeypatch, fakes, snapshot_id="other")
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert exc.value.problem.details == {"reason": "snapshot_mismatch"}
    assert exc.value.problem.retryable is False
    assert seen["loads"] == 0 and seen["conns"][0].closed


def test_a_wrong_production_hash_refuses_before_the_sealed_panel_loads(monkeypatch, tmp_path):
    fakes = Fakes()
    seen = _world(monkeypatch, fakes, production_hash="other-hash")
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert exc.value.problem.details == {"reason": "production_hash_mismatch"}
    assert exc.value.problem.retryable is False
    assert seen["loads"] == 0 and seen["conns"][0].closed


def test_a_memory_error_in_the_chain_reads_is_a_resource_refusal_with_no_output_and_a_closed_catalog(
        monkeypatch, tmp_path):
    fakes = Fakes(chain_error=MemoryError())
    seen = _world(monkeypatch, fakes)
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "RESOURCE_LIMIT_EXCEEDED"
    assert exc.value.problem.retryable is False
    assert os.listdir(tmp_path) == []
    assert seen["conns"][0].closed


def test_a_decode_cap_refusal_from_the_chain_reads_is_a_resource_refusal_with_no_output_and_a_closed_catalog(
        monkeypatch, tmp_path):
    fakes = Fakes(chain_error=data_fail("RESULT_LIMIT_EXCEEDED", "object exceeds max_object_bytes"))
    seen = _world(monkeypatch, fakes)
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "RESOURCE_LIMIT_EXCEEDED"
    assert exc.value.problem.details == {"reason": "decode_cap_exceeded", "max_object_bytes": 805306368}
    assert exc.value.problem.retryable is False
    assert os.listdir(tmp_path) == []
    assert seen["conns"][0].closed


def test_a_catalog_read_error_after_connect_is_a_retryable_unavailable_refusal_with_no_output_and_a_closed_catalog(
        monkeypatch, tmp_path):
    fakes = Fakes()
    seen = _world(monkeypatch, fakes)

    def registration_fails(conn, store, spec):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(wc, "read_native_registration", registration_fails)
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "RESOURCE_UNAVAILABLE"
    assert exc.value.problem.details == {"reason": "catalog_unavailable"}
    assert exc.value.problem.retryable is True
    assert os.listdir(tmp_path) == []
    assert seen["loads"] == 0
    assert len(seen["conns"]) == 1 and seen["conns"][0].closed


def test_a_successful_run_publishes_a_self_consistent_report_that_repeats_byte_for_byte(monkeypatch, tmp_path):
    fakes = Fakes()
    seen = _world(monkeypatch, fakes)
    first, second = tmp_path / "coverage.json", tmp_path / "again.json"
    doc = wc.run("config.json", str(first), **fakes.readers())
    wc.run("config.json", str(second), **fakes.readers())
    assert first.read_bytes() == second.read_bytes()
    loaded = json.loads(first.read_bytes())
    assert loaded == doc
    assert loaded["schema_version"] == "widen_coverage.v1"
    assert loaded["stages"] == ["chain_keys", "tier4_forecasts", "crush_label"]
    assert set(loaded["inputs"]) == {"plan_id", "panel_id", "sealed_binding", "snapshot_id", "snapshot_hash",
                                     "production_table_hash", "event_ids_hash", "crush_snapshot_id",
                                     "crush_snapshot_hash", "crush_targets_table_hash", "crush_events_table_hash"}
    assert loaded["inputs"]["crush_snapshot_id"] == "crush"
    assert loaded["inputs"]["crush_snapshot_hash"] == content_hash({"snapshot_id": "crush"})
    assert loaded["inputs"]["crush_targets_table_hash"] == "crush-targets-hash"
    assert loaded["inputs"]["crush_events_table_hash"] == "crush-events-hash"
    assert loaded["inputs"]["plan_id"] == "plan-w0a"
    assert loaded["inputs"]["panel_id"] == "panel-w0a"
    assert loaded["inputs"]["sealed_binding"] == "bind-w0a"
    assert loaded["inputs"]["snapshot_id"] == "main"
    assert loaded["inputs"]["production_table_hash"] == "prod-hash"
    assert loaded["inputs"]["snapshot_hash"] == content_hash({"snapshot_id": "main"})
    event_ids = sorted(r[0] for r in ROWS if 2016 <= int(r[2][:4]) <= 2025)
    assert loaded["inputs"]["event_ids_hash"] == content_hash(event_ids)
    assert loaded["chain_share_floor"] == 0.45
    assert loaded["dropped"] == {"not_admitted": 5, "outside_years": 2}
    assert loaded["years"] == HAPPY
    assert loaded["years_below_floor"] == ["2016", "2018", "2022"]
    assert loaded["content_hash"] == content_hash({k: v for k, v in loaded.items() if k != "content_hash"})
    assert not [name for name in os.listdir(tmp_path) if name.endswith(".tmp")]
    assert len(seen["conns"]) == 2 and all(conn.closed for conn in seen["conns"])


def test_a_successful_run_forwards_workers_to_the_sealed_panel_load(monkeypatch, tmp_path):
    fakes = Fakes()
    seen = _world(monkeypatch, fakes)
    wc.run("config.json", str(tmp_path / "coverage.json"), workers=3, **fakes.readers())
    assert seen["workers"] == [3]
    assert seen["loads"] == 1


def test_a_pinned_snapshot_document_that_differs_refuses_before_the_sealed_panel_loads(monkeypatch, tmp_path):
    fakes = Fakes()
    seen = _world(monkeypatch, fakes)
    monkeypatch.setattr(wc, "to_document", lambda snapshot: {"snapshot_id": "main", "extra": "differs"})
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert exc.value.problem.details == {"reason": "snapshot_mismatch"}
    assert exc.value.problem.retryable is False
    assert seen["loads"] == 0 and seen["conns"][0].closed
    assert os.listdir(tmp_path) == []


def test_a_data_error_from_the_run_is_a_stderr_refusal_with_no_stdout(monkeypatch, capsys):
    def refuse(config, out, **readers):
        raise data_fail("POPULATION_COLLAPSED", "x")

    monkeypatch.setattr(wc, "run", refuse)
    assert wc.main(["--sources-config", "c.json", "--out", "o.json"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[widen coverage] refused POPULATION_COLLAPSED" in captured.err.splitlines()


def test_main_refuses_with_a_stderr_line_and_no_stdout(tmp_path, capsys):
    code = wc.main(["--sources-config", str(tmp_path / "missing.json"), "--out", str(tmp_path / "coverage.json")])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "[widen coverage] refused INVALID_EXPERIMENT_SPEC sources_config_invalid" in captured.err
    assert not os.path.exists(tmp_path / "coverage.json")


def test_main_prints_one_summary_line_on_success(monkeypatch, capsys):
    doc = {"content_hash": "sha256:abc", "years_below_floor": ["2016"], "years": []}
    monkeypatch.setattr(wc, "run", lambda config, out, **readers: doc)
    assert wc.main(["--sources-config", "c.json", "--out", "o.json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"content_hash": "sha256:abc", "years_below_floor": ["2016"]}


def test_the_real_chain_reader_drives_the_per_year_counts(tmp_path):
    # A real committed option_chains snapshot with 2019 rows only: w19a has both its keys (entry 2019-03-12,
    # exit 2019-03-13), w19b only its entry key (2019-04-09), w19c neither.
    conn, store, snap = _commit_chains(tmp_path, {"2019": _rows(2019, [
        ("TW1", "2019-03-12", 100), ("TW1", "2019-03-13", 101), ("TW2", "2019-04-09", 100)])})
    try:
        sealed = {"repository": Repository(conn, store), "snapshot": snap, "excluded_events": 0,
                  "events": [{"event_id": "w19a", "ticker": "TW1", "event_date": "2019-03-12", "session": "AMC"},
                             {"event_id": "w19b", "ticker": "TW2", "event_date": "2019-04-10", "session": "BMO"},
                             {"event_id": "w19c", "ticker": "TW3", "event_date": "2019-06-13", "session": "AMC"}]}
        no_forecasts = lambda repository, snapshot, table, columns, **kwargs: pd.DataFrame(  # noqa: E731
            columns=["ticker", "event_date", "pred_abs_move", "pred_iv_crush_30"])
        out = wc.coverage(sealed, crush_snapshot=CRUSH, read=no_forecasts,
                          calendar=lambda repository, snapshot, *, max_object_bytes: CAL)
    finally:
        conn.close()
    row = next(r for r in out["years"] if r["year"] == "2019")
    assert row["events"] == 3
    assert row["no_window"] == {"session": 0, "no_entry_close": 0, "no_exit_close": 0}
    assert row["with_chains"] == 1
    assert row["no_chains"] == 2
    assert row["chain_share"] == 1 / 3


# Nine 2019 AMC events on consecutive trading days; each name says which outcome it exercises.
JOINT_ROWS = [
    ("j-none", "JA", "2019-03-11", "AMC", "2019-03-11", "2019-03-12", "none"),
    ("j-absent", "JB", "2019-03-12", "AMC", "2019-03-12", "2019-03-13", "both"),
    ("j-null", "JC", "2019-03-13", "AMC", "2019-03-13", "2019-03-14", "both"),
    ("j-session", "JD", "2019-03-14", "AMC", "2019-03-14", "2019-03-15", "both"),
    ("j-flag", "JE", "2019-03-15", "AMC", "2019-03-15", "2019-03-18", "both"),
    ("j-nofrag", "JF", "2019-03-18", "AMC", "2019-03-18", "2019-03-19", "both"),
    ("j-skip", "JG", "2019-03-19", "AMC", "2019-03-19", "2019-03-20", "both"),
    ("j-ok1", "JH", "2019-03-20", "AMC", "2019-03-20", "2019-03-21", "both"),
    ("j-ok2", "JI", "2019-03-21", "AMC", "2019-03-21", "2019-03-22", "both"),
]


def test_each_joint_outcome_is_counted_once_with_hand_written_counts():
    fakes = Fakes(rows=JOINT_ROWS)
    fakes.tier4 = [r for r in fakes.tier4 if r["ticker"] != "JB"]  # JB: no forecast row
    for r in fakes.tier4:
        if r["ticker"] == "JC":
            r["pred_abs_move"] = None  # JC: a null forecast
    for r in fakes.crush_events:
        r["session"] = "BMO" if r["ticker"] == "JD" else r["session"]  # JD: session differs
        r["date_conflict"] = r["ticker"] == "JE"  # JE: flagged for a date conflict
    fakes.crush_targets -= {("JF", "2019-03-18")}  # JF: no crush fragment
    fakes.skipped = {("JG", "2019-03-19")}  # JG: skipped label
    out = wc.coverage(fakes.sealed(), crush_snapshot=CRUSH, **fakes.readers())
    row = next(r for r in out["years"] if r["year"] == "2019")
    assert row == {"year": "2019", "events": 9, "no_window": {"session": 0, "no_entry_close": 0, "no_exit_close": 0},
                   "with_chains": 8, "no_chains": 1, "chain_share": 8 / 9,
                   "forecast_missing": 2, "with_forecasts": 6, "forecast_share": 6 / 9,
                   "crush_context_conflict": 2, "crush_label_missing": 1, "crush_label_skipped": 1,
                   "with_crush_label": 2, "crush_label_share": 2 / 9}
    assert sorted(fakes.label_calls) == ["j-ok1", "j-ok2", "j-skip"]


def test_no_tier4_survivor_means_no_crush_scan_and_no_label_read():
    fakes = Fakes()
    fakes.tier4 = []
    out = wc.coverage(fakes.sealed(), crush_snapshot=CRUSH, **fakes.readers())
    assert fakes.read_calls == ["tier4_forecasts"]
    assert fakes.label_calls == []
    assert [r["forecast_missing"] for r in out["years"]] == [0, 9, 0, 2, 4, 4, 1, 3, 2, 1]
    assert [r["with_crush_label"] for r in out["years"]] == [0] * 10


def test_no_chain_candidate_means_no_forecast_read_at_all():
    fakes = Fakes(rows=[("x1", "XA", "2019-03-12", "AMC", None, None, "none")])
    out = wc.coverage(fakes.sealed(), crush_snapshot=CRUSH, **fakes.readers())
    assert fakes.read_calls == []
    assert [r["no_chains"] for r in out["years"]] == [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]


def test_a_crush_snapshot_without_iv_crush_targets_refuses_before_the_sealed_panel_loads(monkeypatch, tmp_path):
    fakes = Fakes()
    no_targets = SimpleNamespace(snapshot_id="crush", table_versions={"earnings_events": CRUSH.table_versions["earnings_events"]})
    seen = _world(monkeypatch, fakes, crush=no_targets)
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert exc.value.problem.details == {"reason": "crush_snapshot_invalid"}
    assert seen["loads"] == 0 and seen["conns"][0].closed
    assert os.listdir(tmp_path) == []


def test_a_crush_snapshot_without_earnings_events_refuses_before_the_sealed_panel_loads(monkeypatch, tmp_path):
    fakes = Fakes()
    no_events = SimpleNamespace(snapshot_id="crush", table_versions={"iv_crush_targets": CRUSH.table_versions["iv_crush_targets"]})
    seen = _world(monkeypatch, fakes, crush=no_events)
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert exc.value.problem.details == {"reason": "source_table_missing"}
    assert seen["loads"] == 0 and seen["conns"][0].closed
    assert os.listdir(tmp_path) == []


E19A = 1  # index in ROWS of e19a (2019, both chain keys): a candidate, so its forecast row is validated


def _repeat_forecast(fakes):
    fakes.tier4.append(dict(fakes.tier4[E19A]))


def _flt_max_forecast(fakes):
    fakes.tier4[E19A]["pred_abs_move"] = 3.4e38


def _text_forecast(fakes):
    fakes.tier4[E19A]["pred_iv_crush_30"] = "abc"


@pytest.mark.parametrize("mutate", [_repeat_forecast, _flt_max_forecast, _text_forecast])
def test_a_bad_forecast_table_refuses_as_a_source_value_with_no_output(monkeypatch, tmp_path, mutate):
    fakes = Fakes()
    mutate(fakes)
    seen = _world(monkeypatch, fakes)
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert exc.value.problem.details == {"reason": "source_value_invalid"}
    assert os.listdir(tmp_path) == [] and seen["conns"][0].closed


def test_repeated_label_rows_refuse_as_a_source_value_with_no_output(monkeypatch, tmp_path):
    fakes = Fakes()
    fakes.dupe_labels = True
    _world(monkeypatch, fakes)
    with pytest.raises(OpsError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.problem.code == "EXPERIMENT_IDENTITY_CONFLICT"
    assert exc.value.problem.details == {"reason": "source_value_invalid"}
    assert os.listdir(tmp_path) == []


def test_a_result_limit_from_the_forecast_read_propagates_and_publishes_nothing(monkeypatch, tmp_path):
    fakes = Fakes()
    fakes.tier4_error = data_fail("RESULT_LIMIT_EXCEEDED", "object exceeds max_object_bytes")
    seen = _world(monkeypatch, fakes)
    with pytest.raises(DataError) as exc:
        wc.run("config.json", str(tmp_path / "coverage.json"), **fakes.readers())
    assert exc.value.code == "RESULT_LIMIT_EXCEEDED"
    assert os.listdir(tmp_path) == [] and seen["conns"][0].closed
