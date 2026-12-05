"""EXP-189 #3572 slice 2: the inner pricing pass resumes for F runs (size_width_resume with a size_width_f_store). The oracle is the uninterrupted
serial F run, never the restore code itself. The world has four events in three quarters: E0 (2023Q3), E1 and E2 (2024Q1: E1 on 2024-02,
E2 on 2024-03, so they share one quarter chunk), E3 (2024Q3). Simulate and decide are stubbed as in test_size_width_f_run: every scored row is taken.

One test runs the whole F inner stage (driver.run) against the oracle. Every other test runs only the inner pricing pass (_pricing_pass), which is driver._inner's pass with the same loaded inputs, months, store, checkpoint and loop, and never runs tuning, anchor or flex."""
import contextlib
import functools
import itertools
from pathlib import Path

import pandas as pd
import pytest

from engine import paths
from experiments import experiment_windows
from experiments import size_pnl_driver as base
from experiments import size_pnl_inputs as pnl_inputs
from experiments import size_pnl_readers as readers
from experiments import size_pnl_receipts as receipts
from experiments import size_width_choices as choices
from experiments import size_width_deviation as deviation
from experiments import size_width_driver as driver
from experiments import size_width_f_quotes as wf
from experiments import size_width_f_select as sel
from experiments import size_width_f_store as size_width_store
from experiments import size_width_prereg
from experiments import size_width_resume as resume
from experiments import size_width_spool
from experiments import size_width_workers as workers_mod
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research import test_size_pnl_driver as pnl
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as fr
from tests.v2.research import test_size_width_workers as wk
from tests.v2.research.test_size_width_f_run import bounded, registered_windows, stubbed  # noqa: F401 (autouse and stub fixtures)

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
EVENTS = (("E0", "AAA", "2023-08-07", "2023-08-10"), ("E1", "AAA", "2024-02-05", "2024-02-08"),
          ("E2", "BBB", "2024-03-05", "2024-03-08"), ("E3", "AAA", "2024-08-05", "2024-08-08"))
EXPIRY_OF_ENTRY = {"2023-08-07": "2023-09-15", "2024-02-05": "2024-03-15", "2024-03-05": "2024-04-12", "2024-08-05": "2024-09-13"}
EXPIRY = {d: EXPIRY_OF_ENTRY[en] for _e, _t, en, _x in EVENTS for d in (en, _x)}  # by every entry and exit date
PLAN = qt._plan(*EVENTS)
IDS = list(PLAN["event_id"])
MONTHS = 4  # one pricing month per event
PERIODS = ["2023-08", "2024-02", "2024-03", "2024-08"]
LABELS = pd.DataFrame({"event_id": IDS, "pred_abs_move": 6.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1, "abs_move": 4.0,
                       "crush_pct_iv30": -10.0,
                       "available_as_of_date": (PLAN["event_date"] + pd.Timedelta(days=1)).dt.date.astype(str).to_numpy()})
FACTS = pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(IDS, name="event_id"))
ADMITTED = readers.Admitted({"events": pd.DataFrame({"event_id": IDS, "event_date": PLAN["event_date"].to_numpy()}), "excluded": {}})


@pytest.fixture
def m0(monkeypatch):
    """The M0 table (width 6.0, crush -12.0) for the four events: the only ready model."""
    table = pd.DataFrame({"event_date": PLAN["event_date"].to_numpy(), "pred_move": 6.0, "pred_crush": -12.0}, index=pd.Index(IDS, name="event_id"))

    def tables(bound, roster, admitted, production, **kw):
        key = next(m["model_id"] for m in roster["models"] if "M0" in m["roles"])
        return {key: {"status": "ready", "table": table, "binding": {"model": "M0"}}}
    monkeypatch.setattr(readers, "model_tables", tables)


def _frames():
    """Tight listed chains for each event's entry and exit dates, of that event's expiry."""
    return {(t, pd.Timestamp(d)): qt._listing(t, d, expiry=EXPIRY[d], quotes=fr.TIGHT) for _e, t, en, ex in EVENTS for d in (en, ex)}


def _sources():
    def fetch(columns, ids):
        return LABELS[LABELS["event_id"].isin(list(ids))].copy()
    return pnl.sources(admitted=ADMITTED, fetch=fetch, plan_frame=PLAN, facts=lambda ids: FACTS.reindex(list(ids)))


def _world(tmp_path, monkeypatch):
    """Pinned tables under tmp_path/root, the paths root, the quarter ladder and the sources: (frames, pins, sources)."""
    frames = _frames()
    root = fr._tables(tmp_path, frames)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(base.ladder, "ladder_chunks", fr._chunks(frames))
    return frames, qt._pins(root), _sources()


def _run(world, out):
    """The F inner stage of the synthetic world (the whole driver, tuning included) into ``out``."""
    frames, pins, src = world
    inputs = sel.FInputs(pins, qt._reader(qt._base(frames)), "snap-1")
    return driver.run(src, "inner", out, event_ids=IDS, prereg=lambda: fr._receipt(fr._fill(pins)), f_inputs=inputs)


def _pricing_pass(world, out, parallel=None, after_restore=None):
    """driver._inner's pricing pass on the F world, with no tuning, anchor or flex: the inputs and the real F pricing (open_run) as driver.run
    builds them, then the same months, store, checkpoint and loop. ``after_restore(sweep, months)``, when given, runs right after the restore.
    A later pass then builds each chunk's exit table, as the anchor and flex passes do, and the store closes. Returns the sweep."""
    frames, pins, src = world
    receipt = fr._receipt(fr._fill(pins))
    spec, _digest = size_width_prereg.load_spec()
    windows, binding = experiment_windows.parse_windows(spec), pnl_inputs.selection_binding(spec)
    ids = base._smoke(src, IDS)
    inputs = sel.FInputs(pins, qt._reader(qt._base(frames)), "snap-1")
    f = sel.open_run(receipt["fill_model"], inputs, src.plan_frame, src.snapshot_id)
    loaded = driver._load(src, "inner", ids, receipt, f, windows, binding)
    loaded["needed"] = wf.require_pins(loaded["plan"], f.binding["every_table_file_sha256"])
    table, labels = loaded["table"], loaded["labels"]
    months = size_width_spool.Months(driver._months(src, loaded["plan"], base._restrict(table, ids), loaded["facts_all"], loaded["exits"],
                                                    pd.Timestamp(windows.emit_from)))
    out.mkdir(parents=True, exist_ok=True)
    sweep = deviation.DeviationSweep(ladder=True, pricing=f.pricing, choices=True)
    sweep.store = size_width_store.open_store(out, "inner", sweep.pricing, windows)
    sweep.store.print_entry_coverage((c for c, _e, _o in months), loaded["needed"])
    checkpoint = resume.Checkpoint(out, sweep, loaded["inputs"], base._scope(ids))
    done, persisted = checkpoint.restore(months)
    if after_restore: after_restore(sweep, months)
    pool_for = functools.partial(driver._pool, table, labels, windows=windows)
    with contextlib.closing(workers_mod.scored(itertools.islice(months, done, None), sweep, pool_for, parallel, "inner pricing")) as ready_months:
        for chunk, events, output, ready in ready_months:
            sweep.add_month(chunk, events, None if ready else pool_for(driver._period(events).start_time), output=output,
                            sessions=loaded["sessions"], **ready)
            sweep.store.flush(chunk)
            if output: persisted.append(choices.write_month(out, driver._period(events), sweep.fresh_choices))
            checkpoint.save(events, output)
    quotes = sweep.pricing.fills.quotes
    for chunk, _events, _output in months:  # a later pass reads every chunk's exit table, restored chunks included
        quotes.table(chunk)
        quotes.table(chunk, exit=True)
    sweep.store.close(loaded["inputs_hash"], base._scope(ids))
    choices.write_receipt(out, "inner", loaded["inputs_hash"], base._scope(ids), persisted)
    return sweep


def _tree(out):
    """Every file under ``out`` outside resume/, by relative path, with its bytes."""
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file() and p.relative_to(out).parts[0] != "resume"}


_ORACLE = {}  # filled once per module by _oracle: {"tree": the oracle's bytes by relative path, "sweep": its sweep state}


def _oracle(world, tmp_path_factory):
    """The uninterrupted workers=1 pricing pass on the F world, run by the first test that needs it into its own tmp_path_factory directory.
    It is never restored from a checkpoint."""
    if not _ORACLE:
        out = tmp_path_factory.mktemp("oracle")
        sweep = _pricing_pass(world, out)
        _ORACLE.update(tree=_tree(out), sweep=sweep)
    return _ORACLE


def _count(monkeypatch):
    """Records the period of every DeviationSweep.add_month: the pricing pass only (the later passes run a plain Sweep)."""
    seen, real = [], deviation.DeviationSweep.add_month

    def counting(self, chunk, events, pool, **kw):
        seen.append(str(events["event_date"].dt.to_period("M").iloc[0]))
        return real(self, chunk, events, pool, **kw)
    monkeypatch.setattr(deviation.DeviationSweep, "add_month", counting)
    return seen


def _stopped(monkeypatch, k, run):
    """``run`` stopped once month k is committed: the k-th Checkpoint.save raises KeyboardInterrupt after it has saved."""
    real, saved = resume.Checkpoint.save, []

    def save(self, events, output):
        real(self, events, output)
        saved.append(output)
        if len(saved) == k: raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(resume.Checkpoint, "save", save)
        with pytest.raises(KeyboardInterrupt): run()


def _same_sweep(got, want):
    """The pricing pass's sweep state: priced and declined counts, the deviation rows, and the scored, taken and declined logs (key order too)."""
    assert want.priced > 0 and got.priced == want.priced
    assert got.declined == want.declined and got.unavailable == want.unavailable
    pd.testing.assert_frame_equal(pd.DataFrame(list(got.deviation)), pd.DataFrame(list(want.deviation)))
    for attr in ("scored", "taken", "declined_frames"):
        got_log, want_log = getattr(got, attr), getattr(want, attr)
        assert list(got_log) == list(want_log)
        for key in want_log:
            pd.testing.assert_frame_equal(wk._stack(got_log[key]), wk._stack(want_log[key]))


# ---- driver test (the whole F inner stage) ---------------------------------------------------------

def test_a_driver_rerun_after_a_mid_quarter_stop_writes_the_uninterrupted_bytes_and_holds_the_exit_coverage(tmp_path, monkeypatch, m0, stubbed, capsys):
    world, seen = _world(tmp_path, monkeypatch), _count(monkeypatch)
    a, b = tmp_path / "a", tmp_path / "b"
    summary = _run(world, a)  # the oracle
    oracle = list(seen)
    assert summary["months"] == MONTHS and oracle == PERIODS
    inner = a / "report_inputs" / "inner"  # the oracle tree holds the exit coverage and the legs and taken parts
    assert (pd.read_parquet(inner / "coverage.parquet")["point"] == "exit").any()
    names = [p.name for p in inner.iterdir()]
    assert any(n.startswith("legs_") for n in names) and any(n.startswith("taken_") for n in names)
    # the stop: month 2's receipt write fails after its state and its report-input parts are published (months 0 and 1 are committed)
    real_write = receipts.write_receipt

    def fail_on_month(path, body):
        if Path(path).name == "month_0002.json": raise RuntimeError("stopped before the receipt")
        return real_write(path, body)
    with monkeypatch.context() as m:
        m.setattr(receipts, "write_receipt", fail_on_month)
        with pytest.raises(RuntimeError): _run(world, b)
    before = len(seen)
    capsys.readouterr()
    _run(world, b)
    err = capsys.readouterr().err
    assert "restored 2/4 months" in err  # mid-quarter: E2 is still to come in the 2024Q1 chunk
    assert seen[before:] == oracle[2:]  # only the remaining months are computed in the pricing pass
    assert _tree(b) == _tree(a)


# ---- pricing pass only: a rerun after every month is committed writes the oracle's bytes ----------

def test_a_pricing_rerun_after_all_months_are_restored_writes_the_oracle_bytes(tmp_path, tmp_path_factory, monkeypatch, m0, stubbed, capsys):
    world, seen, b = _world(tmp_path, monkeypatch), _count(monkeypatch), tmp_path / "b"
    oracle = _oracle(world, tmp_path_factory)
    _stopped(monkeypatch, MONTHS, lambda: _pricing_pass(world, b))  # all four months are committed

    def exit_held(sweep, months):  # straight after the restore: the 2024Q1 chunk's exit coverage is held, and its exit table is not built
        quotes = sweep.pricing.fills.quotes
        chunk = next(c for c, _e, _o in months if "E2" in [str(e) for e in c["event_id"]])  # the 2024Q1 chunk holds E1 and E2
        quotes.table(chunk)
        assert quotes.has_exit() and (quotes._key, "exit") not in quotes._built
    before = len(seen)
    capsys.readouterr()
    sweep = _pricing_pass(world, b, after_restore=exit_held)
    err = capsys.readouterr().err
    assert f"restored {MONTHS}/{MONTHS} months" in err
    assert seen[before:] == []  # no pricing month is computed
    assert _tree(b) == oracle["tree"]
    _same_sweep(sweep, oracle["sweep"])


def test_a_mid_quarter_pricing_resume_with_two_workers_writes_the_serial_bytes(tmp_path, tmp_path_factory, monkeypatch, m0, stubbed, capsys):
    monkeypatch.setattr(workers_mod, "_init", wk._stubbed_worker_init)
    world, b = _world(tmp_path, monkeypatch), tmp_path / "b"
    oracle = _oracle(world, tmp_path_factory)
    _stopped(monkeypatch, 2, lambda: _pricing_pass(world, b))
    capsys.readouterr()
    sweep = _pricing_pass(world, b, parallel=wk.PARALLEL)
    err = capsys.readouterr().err
    assert "restored 2/4 months" in err and "failed in a worker" not in err
    assert _tree(b) == oracle["tree"]
    _same_sweep(sweep, oracle["sweep"])


# ---- the oracle bites: an exit coverage a restored month holds must be counted on restore ---------

def test_the_oracle_bites_a_restored_exit_coverage_that_is_not_counted(tmp_path, tmp_path_factory, monkeypatch, m0, stubbed):
    world, b = _world(tmp_path, monkeypatch), tmp_path / "b"
    oracle = _oracle(world, tmp_path_factory)
    _stopped(monkeypatch, 2, lambda: _pricing_pass(world, b))  # E1 committed: its exit table covers the 2024Q1 chunk, which E2 still needs
    with monkeypatch.context() as m:
        m.setattr(wf.FQuotes, "replay", lambda self, state: self.coverage.extend(state["coverage"]))  # the broken replay: counted is not updated
        _pricing_pass(world, b)
    coverage = "report_inputs/inner/coverage.parquet"
    assert _tree(b)[coverage] != oracle["tree"][coverage]


# ---- a restored part that is deleted or altered refuses before any month -------------------------

@pytest.mark.parametrize("damage", ["deleted", "altered"])
def test_a_restored_part_that_is_damaged_refuses_before_any_month(tmp_path, monkeypatch, m0, stubbed, damage):
    world, out, seen = _world(tmp_path, monkeypatch), tmp_path / "out", _count(monkeypatch)
    _stopped(monkeypatch, 2, lambda: _pricing_pass(world, out))
    part = sorted((out / "report_inputs" / "inner").glob("*_????.parquet"))[0]  # published by a restored month
    if damage == "deleted":
        part.unlink()
    else:  # the same size, other bytes
        data = bytearray(part.read_bytes())
        data[len(data) // 2] ^= 0xFF
        part.write_bytes(bytes(data))
    before = len(seen)
    with pytest.raises(Refusal) as caught:
        _pricing_pass(world, out)
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "resume_state_invalid"
    assert part.stem in str(caught.value)  # the message names the part
    assert len(seen) == before  # no pricing month is computed
    assert not (out / "receipts" / "report_inputs_inner.json").exists()
