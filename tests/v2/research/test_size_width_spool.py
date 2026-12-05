"""EXP-189 #3467 slice 1: the per-quarter scratch spool (experiments/size_width_spool.py) and FQuotes' current-key retention.

Synthetic F world with four quarters: 2023Q3, 2024Q1 and 2024Q3 in the inner window, 2025Q1 in the outer year; one event each (AAA, AAA, BBB, AAA).
The byte and read tests compare the real run with the old in-memory behaviour, installed by monkeypatch (Months as a list, Spool as the
same object for the whole run, and the sweep histories FrameLog / RecordLog as plain lists that keep every month in memory): that is the
oracle, so no value here comes from the code under test.
"""
import gc
import tempfile
import weakref

import numpy as np
import pandas as pd
import pytest

from engine import paths
from engine.v2.ops.errors import OpsError
from experiments import size_pnl_driver as base
from experiments import size_pnl_readers as readers
from experiments import size_width_driver as driver
from experiments import size_width_fake as fake
from experiments import size_width_f_select as sel
from experiments import size_width_history
from experiments import size_width_spool as spool_mod
from tests.v2.research import test_size_pnl_driver as pnl
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as fr
from tests.v2.research.test_size_width_f_run import bounded, registered_windows, stubbed  # noqa: F401 (autouse and stub fixtures)

# (event_id, ticker, entry, exit): one event per quarter. Each expiry is 39 days after its entry, as the quote fixtures' expiry.
EVENTS = (("E1", "AAA", "2023-08-07", "2023-08-10"),
          ("E3", "AAA", "2024-02-05", "2024-02-08"),
          ("E5", "BBB", "2024-08-05", "2024-08-08"),
          ("E7", "AAA", "2025-02-05", "2025-02-08"))
PLAN = qt._plan(*EVENTS)
IDS = list(PLAN["event_id"])
EXPIRY_OF_ENTRY = {"2023-08-07": "2023-09-15", "2024-02-05": "2024-03-15", "2024-08-05": "2024-09-13", "2025-02-05": "2025-03-16"}
EXPIRY = {d: EXPIRY_OF_ENTRY[en] for _e, _t, en, _x in EVENTS for d in (en, _x)}  # by every entry and exit date
LABELS = pd.DataFrame({"event_id": IDS, "pred_abs_move": 6.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1, "abs_move": 4.0,
                       "crush_pct_iv30": -10.0,
                       "available_as_of_date": (PLAN["event_date"] + pd.Timedelta(days=1)).dt.date.astype(str).to_numpy()})
FACTS = pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(IDS, name="event_id"))
ADMITTED = readers.Admitted({"events": pd.DataFrame({"event_id": IDS, "event_date": PLAN["event_date"].to_numpy()}), "excluded": {}})


def _frames():
    """Tight listed chains for AAA and BBB on every entry and exit date, of that date's expiry."""
    return {(t, pd.Timestamp(d)): qt._listing(t, d, expiry=EXPIRY[d], quotes=fr.TIGHT) for _e, t, en, ex in EVENTS for d in (en, ex)}


def _sources():
    def fetch(columns, ids):
        return LABELS[LABELS["event_id"].isin(list(ids))].copy()
    return pnl.sources(admitted=ADMITTED, fetch=fetch, plan_frame=PLAN, facts=lambda ids: FACTS.reindex(list(ids)))


def _world(tmp_path, monkeypatch):
    """Pinned tables under tmp_path/root, the paths root, the four-quarter ladder and the sources: (frames, pins, sources)."""
    frames = _frames()
    root = fr._tables(tmp_path, frames)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(base.ladder, "ladder_chunks", fr._chunks(frames))
    return frames, qt._pins(root), _sources()


@pytest.fixture
def m0(monkeypatch):
    """The M0 table (width 6.0, crush -12.0) for the four events: the only ready model."""
    table = pd.DataFrame({"event_date": PLAN["event_date"].to_numpy(), "pred_move": 6.0, "pred_crush": -12.0},
                         index=pd.Index(IDS, name="event_id"))

    def tables(bound, roster, admitted, production, **kw):
        key = next(m["model_id"] for m in roster["models"] if "M0" in m["roles"])
        return {key: {"status": "ready", "table": table, "binding": {"model": "M0"}}}
    monkeypatch.setattr(readers, "model_tables", tables)
    return table


def _stage(src, out, stage, pins, frames, calls):
    """One F stage of the synthetic world; the quote reader appends each of its reads to ``calls``."""
    inputs = sel.FInputs(pins, qt._reader(qt._base(frames), calls), "snap-1")
    return driver.run(src, stage, out, event_ids=IDS, prereg=lambda: fr._receipt(fr._fill(pins)), f_inputs=inputs)


def _both_stages(src, out, pins, frames, calls):
    for stage in ("inner", "outer"):
        _stage(src, out, stage, pins, frames, calls)


class _List(list):
    """The old materialised months: a plain list, which holds nothing in scratch."""
    bytes = 0


class _InMemorySpool:
    """The old ``_built`` semantics: put keeps the object itself and get hands the same object back; nothing is written."""
    bytes = 0

    def put(self, obj):
        return obj

    def get(self, token):
        return token


class _InMemoryFrames(list):
    """The old sweep history: every month's frame kept in a plain list; ``recent`` hands back all of them, as before the trailing window."""
    def __init__(self, spool):
        super().__init__()

    def recent(self, since):
        return self


class _InMemoryRecords(list):
    """The old per-row history: a plain list of the dicts."""
    def __init__(self, spool):
        super().__init__()

    def spooled(self):
        return len(self)  # the mark rows_from takes: a plain list's rows are all in memory, so the mark is the row count

    def rows_from(self, mark):
        return self[mark:]


def _reference_run(monkeypatch, src, out, pins, frames, calls):
    with monkeypatch.context() as m:
        m.setattr(spool_mod, "Months", _List)
        m.setattr(spool_mod, "Spool", _InMemorySpool)
        m.setattr(size_width_history, "FrameLog", _InMemoryFrames)
        m.setattr(size_width_history, "RecordLog", _InMemoryRecords)
        _both_stages(src, out, pins, frames, calls)


def _tree(out):
    """Every file under ``out`` outside ``resume/``, by relative path, with its bytes: checkpoint files are internal state, not outputs."""
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*")
            if p.is_file() and p.relative_to(out).parts[0] != "resume"}


def test_the_spooled_run_writes_the_same_bytes_and_reads_the_same_requests_as_the_in_memory_reference(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src = _world(tmp_path, monkeypatch)
    real, ref = tmp_path / "real", tmp_path / "ref"
    real_calls, ref_calls = [], []
    _both_stages(src, real, pins, frames, real_calls)
    _reference_run(monkeypatch, src, ref, pins, frames, ref_calls)
    got, want = _tree(real), _tree(ref)
    assert set(got) == set(want)
    names = set(got)
    assert "receipts/inner_summary.json" in names and "receipts/outer_summary.json" in names
    assert any(n.startswith("report_inputs/") and n.split("/")[-1].startswith("taken_") for n in names)
    assert any(n.startswith("e_choices/") and n.endswith(".parquet") for n in names)
    assert sorted(n for n in names if got[n] != want[n]) == []
    requests = [tuple(map(tuple, c.astype(str).to_numpy().tolist())) for c in real_calls]
    reference_requests = [tuple(map(tuple, c.astype(str).to_numpy().tolist())) for c in ref_calls]
    assert requests
    assert requests == reference_requests


def _events_of(name):
    return pd.DataFrame({"event_id": [name]})


def _chunk_of(v):
    return {"x": np.full(4, float(v)), "tag": v}


def test_months_yield_each_quarters_chunk_once_and_re_iterate():
    chunks = [_chunk_of(v) for v in (1, 2, 3)]
    quarter, flags = [0, 0, 1, 1, 2, 2], [False, True, True, True, False, True]
    months = spool_mod.Months((chunks[q], _events_of(f"m{i}"), flags[i]) for i, q in enumerate(quarter))
    assert len(months) == 6
    for _ in range(2):  # every iteration reads the same months
        got = list(months)
        assert [output for _c, _e, output in got] == flags
        assert [e["event_id"].iloc[0] for _c, e, _o in got] == [f"m{i}" for i in range(6)]
        for (chunk, _e, _o), q in zip(got, quarter):
            assert chunk["tag"] == chunks[q]["tag"] and np.array_equal(chunk["x"], chunks[q]["x"])
        assert got[0][0] is got[1][0] and got[2][0] is got[3][0] and got[4][0] is got[5][0]
        assert got[1][0] is not got[2][0]


def test_the_first_quarter_chunk_is_released_once_the_third_quarter_is_yielded():
    def source():  # fresh arrays, held by this generator only
        for q in range(3):
            chunk = _chunk_of(q)
            for j in range(2):
                yield chunk, _events_of(f"q{q}m{j}"), True
    months = spool_mod.Months(source())
    for i, (chunk, _events, _output) in enumerate(months):
        if i == 0:
            first = weakref.ref(chunk["x"])
        if i == 4:  # the third quarter's first month
            break
    gc.collect()
    assert first() is None


def test_the_constructor_keeps_no_reference_to_the_input_chunks():
    arr = np.arange(4.0)
    ref = weakref.ref(arr)
    months = spool_mod.Months(iter([({"x": arr}, _events_of("m0"), True)]))
    del arr
    gc.collect()
    assert ref() is None and len(months) == 1


def test_fquotes_keeps_only_the_current_chunks_frames_and_reloads_the_rest_from_scratch(tmp_path):
    frames, calls = qt._frames(), []
    fq, _ = qt._setup(tmp_path, frames, qt.DEFAULT_PLAN, calls=calls)
    a = qt._chunk(frames, qt._plan(("E0", "AAA", qt.ENTRY, qt.EXIT)))
    b = qt._chunk(frames, qt._plan(("E1", "BBB", qt.ENTRY, qt.EXIT)))
    expected = fq.table(a).copy()
    ref = weakref.ref(fq._tables["entry"])
    fq.table(a, exit=True)
    assert set(fq._tables) == {"entry", "exit"}
    fq.table(b)  # the next quarter: A's frames leave memory
    assert set(fq._tables) == {"entry"}
    gc.collect()
    assert ref() is None
    pd.testing.assert_frame_equal(fq.table(a), expected)  # reloaded from scratch
    assert len(calls) == 3  # A entry, A exit, B entry: A's entry is not read again


def test_a_scratch_file_that_cannot_be_created_refuses_the_inner_stage(tmp_path, monkeypatch, m0, stubbed):
    frames, pins, src = _world(tmp_path, monkeypatch)

    def no_scratch(*args, **kwargs):
        raise OSError("no scratch file")
    monkeypatch.setattr(tempfile, "TemporaryFile", no_scratch)
    out = tmp_path / "out"
    with pytest.raises(OpsError) as caught:
        _stage(src, out, "inner", pins, frames, [])
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "scratch_unavailable"
    assert not (out / "receipts" / "inner_summary.json").exists()


def test_a_read_past_the_end_of_the_spool_refuses():
    spool = spool_mod.Spool()
    spool.put({"a": 1})
    with pytest.raises(OpsError) as caught:
        spool.get(spool.bytes)  # a token at the end: no record starts there, so the read is truncated
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "scratch_unavailable"


def test_the_fake_draw_pass_releases_each_quarters_chunk_before_the_third_is_yielded(monkeypatch):
    record = {"refs": [], "first_dead": None}

    class StubSweep:
        ks = (1.0,)

        def __init__(self, names, pricing):
            pass

        def add_month(self, chunk, events, pool, **kw):
            record["refs"].append(weakref.ref(chunk["x"]))
            if len(record["refs"]) == 3:
                gc.collect()
                record["first_dead"] = record["refs"][0]() is None

        def rows(self, pairs, window):
            return pd.DataFrame()

    monkeypatch.setattr(fake, "Sweep", StubSweep)
    monkeypatch.setattr(fake, "build_pool", lambda *a, **kw: None)
    monkeypatch.setattr(fake, "unit_score", lambda *a, **kw: {})

    quarters = (("E1", "2023-08-07"), ("E3", "2024-02-05"), ("E5", "2024-08-05"))

    def source():  # fresh arrays per quarter, held by this generator only
        for q, (eid, d) in enumerate(quarters):
            events = pd.DataFrame({"event_id": [eid], "event_date": [pd.Timestamp(d)]})
            yield {"x": np.full(4, float(q))}, events, True

    months = spool_mod.Months(source())
    ids = [e for e, _d in quarters]
    table = pd.DataFrame({"event_date": [pd.Timestamp(d) for _e, d in quarters], "pred_move": 6.0},
                         index=pd.Index(ids, name="event_id"))
    labels = pd.DataFrame({"available": [(pd.Timestamp(d) - pd.Timedelta(days=1)).date().isoformat() for _e, d in quarters],
                           "abs_move": 4.0}, index=pd.Index(ids, name="event_id"))
    pred = pd.Series(6.0, index=ids, dtype=float)

    fake._run(months, table, labels, pred, {}, draws=1, names=("CND-PS",))

    assert len(record["refs"]) == 3
    assert record["first_dead"] is True
