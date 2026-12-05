"""EXP-189 inner stage resume (#3473, slice 1). The oracle is the uninterrupted serial run, never the restore code itself.
The driver tests use their own five-event schedule: the EVENTS of test_size_pnl_driver span only two inner months, and the resume
oracle needs months with history behind them. The pricing seam is stubbed as in test_size_width_driver, except that decide
takes a row only when the history it is given spans two event dates."""
import functools
import pickle
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from engine.v2.ops.errors import OpsError
from experiments import size_pnl_readers as readers
from experiments import size_pnl_receipts as receipts
from experiments import size_width_deviation as deviation
from experiments import size_width_driver as driver
from experiments import size_width_f_select as sel
from experiments import size_width_fake as fake
from experiments import size_width_pricing
from experiments import size_width_resume as resume
from experiments import size_width_workers as workers_mod
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research import test_size_pnl_driver as pnl
from tests.v2.research import test_size_width_f_quotes as qt
from tests.v2.research import test_size_width_f_run as fr
from tests.v2.research import test_size_width_workers as wk
from tests.v2.research.test_size_width_driver import NAME, _m0_key, _scores
from tests.v2.research.test_size_width_f_run import bounded, registered_windows, stubbed  # noqa: F401 (autouse and stub fixtures)
from tests.v2.research.test_size_width_spool import IDS as SPOOL_IDS, _world, m0  # noqa: F401 (m0 is a fixture)

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
SCHEDULE = {"E1": "2023-06-10", "E2": "2023-09-12", "E3": "2023-11-08", "E4": "2024-02-07", "E5": "2024-08-07"}  # E1 is burn-in (before 2023-07-01)
IDS = list(SCHEDULE)
MONTHS = len(IDS)  # one inner month per event
DATES = pd.to_datetime(list(SCHEDULE.values()))
PLAN = pd.DataFrame({"event_id": IDS, "ticker": "T", "event_date": DATES, "session": "AMC",
                     "entry_date": DATES - pd.Timedelta(days=1), "exit_date": DATES + pd.Timedelta(days=1)})
FACTS = pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(IDS, name="event_id"))
LABELS = pd.DataFrame({"event_id": IDS, "pred_abs_move": 5.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1, "abs_move": 4.0,
                       "crush_pct_iv30": -10.0,
                       "available_as_of_date": [(pd.Timestamp(d) + pd.Timedelta(days=1)).date().isoformat() for d in SCHEDULE.values()]})
ADMITTED = readers.Admitted({"events": pd.DataFrame({"event_id": IDS, "event_date": DATES}), "excluded": {}})
INPUTS = {"stage": "inputs", "inputs_hash": "H"}


@pytest.fixture
def m0s(monkeypatch):
    """The M0 table (width 5.0, crush -12.0) for the schedule's events: the only ready model."""
    table = pd.DataFrame({"event_date": DATES.to_numpy(), "pred_move": 5.0, "pred_crush": -12.0}, index=pd.Index(IDS, name="event_id"))

    def tables(bound, roster, admitted, production, **kw):
        return {_m0_key(roster): {"status": "ready", "table": table, "binding": {"model": "M0"}}}
    monkeypatch.setattr(readers, "model_tables", tables)


@pytest.fixture
def history(monkeypatch):
    """Every event is simulated and scored. decide takes a CND-PS row of width 5.0 (k = 1.0) only when the history it is given holds rows of
    two event dates, so each month's decisions depend on the earlier months within the trailing window. No account is walked."""
    def decide(scored):
        two_dates = pd.to_datetime(scored["event_date"]).nunique() >= 2
        hit = [two_dates and s == NAME and w == 5.0 for s, w in zip(scored["structure"], scored["width"])]
        return scored.assign(status=["taken" if h else "undetermined" for h in hit], reason=[None if h else "thin_history" for h in hit],
                             alpha=[0.5 if h else None for h in hit])

    def score(chunk_, events, decisions, name, alpha, *, drop_unquoted=False, mid_marks=False, repriced=False):
        ids = [str(e) for e in decisions["event_id"]]
        n = len(ids)
        return pd.DataFrame({"event_id": pd.Series(ids, dtype=object), "structure": [name] * n, "entry_cost": [2.0] * n, "exit_value": [3.0] * n,
                             "pnl_dollars": [100.0] * n, "pnl_per_share": [1.0] * n, "lots": [1] * n})

    def secured(chunk_, events, decisions, name):
        ids = [str(e) for e in decisions["event_id"]]
        return pd.DataFrame({"event_id": pd.Series(ids, dtype=object), "secured_per_contract": [1000.0] * len(ids)})

    monkeypatch.setattr(driver.PRICING, "simulate", lambda chunk_, events, pool, **kw: {str(e): "sim" for e in events["event_id"]})
    monkeypatch.setattr(driver.PRICING, "score_events", lambda chunk_, events, sims, name, *, alpha=0.5: _scores(events, name))
    monkeypatch.setattr(driver.PRICING, "decide", decide)
    monkeypatch.setattr(driver.PRICING, "score", score)
    monkeypatch.setattr(driver.PRICING, "secured", secured)
    monkeypatch.setattr(driver.PRICING, "resolve", lambda chunk_, i, name, pred: (None, "structure_unresolved"))
    monkeypatch.setattr(driver, "build_pool", lambda table, labels, **kw: None)
    monkeypatch.setattr(fake, "build_pool", lambda table, labels, **kw: None)


def _use(monkeypatch):
    pnl.use_chunks(monkeypatch, [("2023Q2", pnl.chunk("E1")), ("2023Q3", pnl.chunk("E2")), ("2023Q4", pnl.chunk("E3")),
                                 ("2024Q1", pnl.chunk("E4")), ("2024Q3", pnl.chunk("E5"))])


def _sources():
    def fetch(columns, ids):
        return LABELS[LABELS["event_id"].isin(list(ids))].copy()
    return pnl.sources(admitted=ADMITTED, fetch=fetch, plan_frame=PLAN, facts=lambda ids: FACTS.reindex(list(ids)))


def _inner(src, out):
    return driver.run(src, "inner", out, event_ids=IDS, prereg=pnl.OK)


def _tree(out):
    """Every file under ``out`` outside resume/, by relative path, with its bytes."""
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file() and p.relative_to(out).parts[0] != "resume"}


def _state_file(out, i):
    return out / "resume" / "inner_pricing" / f"month_{i:04d}.pkl"


def _count(monkeypatch):
    """Records the month of every DeviationSweep.add_month: the pricing pass only (the later passes run a FallbackSweep, a plain Sweep)."""
    seen, real = [], deviation.DeviationSweep.add_month

    def counting(self, chunk, events, pool, **kw):
        seen.append(str(events["event_date"].dt.to_period("M").iloc[0]))
        return real(self, chunk, events, pool, **kw)

    monkeypatch.setattr(deviation.DeviationSweep, "add_month", counting)
    return seen


def _stopped(monkeypatch, src, out, k):
    """The inner stage into ``out``, stopped once month k is committed: the k-th Checkpoint.save raises KeyboardInterrupt after it has saved."""
    real, saved = resume.Checkpoint.save, []

    def save(self, events, output):
        real(self, events, output)
        saved.append(output)
        if len(saved) == k: raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(resume.Checkpoint, "save", save)
        with pytest.raises(KeyboardInterrupt): _inner(src, out)


def _guard_unpickle(monkeypatch, refused):
    """resume's pickle is a stand-in whose loads fails on the refused bytes: a state must fail its hash check before it is unpickled."""
    real = pickle.loads

    def loads(data):
        assert data != refused, "a refused resume state was unpickled"
        return real(data)
    monkeypatch.setattr(resume, "pickle", SimpleNamespace(dumps=pickle.dumps, loads=loads, HIGHEST_PROTOCOL=pickle.HIGHEST_PROTOCOL))


def _refused(src, out, reason, seen):
    """The rerun refuses ``reason`` before it computes any month (no pricing add_month since this call) and writes no stage summary."""
    before = len(seen)
    with pytest.raises(Refusal) as caught:
        _inner(src, out)
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == reason
    assert len(seen) == before
    assert not (out / "receipts" / "inner_summary.json").exists()


# ---- driver oracle: a rerun after k committed months writes the uninterrupted bytes --------------

@pytest.mark.parametrize("k", [1, MONTHS])
def test_a_rerun_after_k_committed_months_writes_the_uninterrupted_bytes(tmp_path, monkeypatch, m0s, history, capsys, k):
    _use(monkeypatch)
    src, seen = _sources(), _count(monkeypatch)
    a, b = tmp_path / "a", tmp_path / "b"
    summary = _inner(src, a)  # the oracle: the uninterrupted serial run
    oracle = list(seen)
    assert summary["months"] == MONTHS and len(oracle) == MONTHS
    _stopped(monkeypatch, src, b, k)
    before = len(seen)
    capsys.readouterr()
    _inner(src, b)
    err = capsys.readouterr().err
    assert f"restored {k}/{MONTHS} months" in err
    assert seen[before:] == oracle[k:]  # only the remaining months are simulated in the pricing pass
    assert _tree(b) == _tree(a)


# ---- the oracle bites: a month's decision depends on the months before it --------------------------

def test_the_oracle_bites_a_month_decides_on_its_earlier_months(tmp_path, monkeypatch, m0s, history):
    _use(monkeypatch)
    out = tmp_path / "a"
    _inner(_sources(), out)
    rows = pd.read_parquet(out / "e_choices" / "2023-09.parquet")  # E2 is taken only because E1 is in its history
    assert (rows["status"] == "taken").any()


def test_dropping_the_restored_history_changes_the_outputs(tmp_path, monkeypatch, m0s, history):
    _use(monkeypatch)
    src, a, b = _sources(), tmp_path / "a", tmp_path / "b"
    _inner(src, a)
    _stopped(monkeypatch, src, b, 1)  # only E1 (burn-in) is committed
    with monkeypatch.context() as m:
        m.setattr(resume.Checkpoint, "_apply", lambda self, state: None)  # the broken restore: the committed history is not replayed
        _inner(src, b)
    assert _tree(b) != _tree(a)


# ---- a month stopped before its receipt is recomputed --------------------------------------------

@pytest.mark.parametrize("mode", ["receipt_raises", "receipt_deleted"])
def test_a_month_stopped_before_its_receipt_is_recomputed_to_the_same_tree(tmp_path, monkeypatch, m0s, history, mode):
    _use(monkeypatch)
    src, a, b = _sources(), tmp_path / "a", tmp_path / "b"
    _inner(src, a)
    if mode == "receipt_raises":  # the third month's state is written, then its receipt write fails
        real_write = receipts.write_receipt

        def fail_on_month(path, body):
            if Path(path).name == "month_0002.json": raise RuntimeError("stopped before the receipt")
            return real_write(path, body)
        with monkeypatch.context() as m:
            m.setattr(receipts, "write_receipt", fail_on_month)
            with pytest.raises(RuntimeError): _inner(src, b)
    else:  # the last month's receipt is gone and its state file is kept
        _inner(src, b)
        (b / "resume" / "inner_pricing" / f"month_{MONTHS - 1:04d}.json").unlink()
    _inner(src, b)
    assert _tree(b) == _tree(a)


# ---- workers=2 oracle on the real current pricing --------------------------------------------------

def _dev_sweep():
    return deviation.DeviationSweep(ks=(1.0,), names=("CND-PS",), pricing=size_width_pricing.PRICING)


def _feed(sweep, months, parallel, checkpoint=None):
    """The pricing pass as the driver runs it: scored (in workers when ``parallel``), add_month, then the checkpoint's save."""
    pool_for = functools.partial(wk._pool, 7)
    for chunk, events, output, ready in workers_mod.scored(months, sweep, pool_for, parallel, "test pricing"):
        sweep.add_month(chunk, events, None if ready else pool_for(wk._start(events)), output=output, sessions={}, **ready)
        if checkpoint is not None: checkpoint.save(events, output)


def test_a_restored_pricing_pass_with_two_workers_gives_the_serial_sweep(tmp_path):
    months, out = wk._months(), tmp_path / "out"
    serial = _dev_sweep()
    _feed(serial, months, None)
    first = _dev_sweep()
    _feed(first, months[:2], None, resume.Checkpoint(out, first, INPUTS, None))
    second = _dev_sweep()
    done, _persisted = resume.Checkpoint(out, second, INPUTS, None).restore(months)
    assert done == 2
    _feed(second, months[done:], wk.PARALLEL)
    assert serial.priced > 0 and second.priced == serial.priced
    assert second.declined == serial.declined and second.unavailable == serial.unavailable
    pd.testing.assert_frame_equal(pd.DataFrame(list(second.deviation)), pd.DataFrame(list(serial.deviation)))
    for attr in ("scored", "taken", "declined_frames"):
        got, want = getattr(second, attr), getattr(serial, attr)
        assert list(got) == list(want)  # the key order is rebuilt too
        for key in want:
            pd.testing.assert_frame_equal(wk._stack(got[key]), wk._stack(want[key]))


# ---- refusals: no new month is computed and no summary is written ------------------------------------

def test_changed_code_refuses_resume_binding_changed(tmp_path, monkeypatch, m0s, history):
    _use(monkeypatch)
    src, out, seen = _sources(), tmp_path / "out", _count(monkeypatch)
    _stopped(monkeypatch, src, out, 2)
    monkeypatch.setattr(resume, "code_hash", lambda: "changed")
    _refused(src, out, "resume_binding_changed", seen)


def test_a_truncated_state_refuses_resume_state_invalid_before_unpickling(tmp_path, monkeypatch, m0s, history):
    _use(monkeypatch)
    src, out, seen = _sources(), tmp_path / "out", _count(monkeypatch)
    _stopped(monkeypatch, src, out, 2)
    pkl = _state_file(out, 1)
    pkl.write_bytes(pkl.read_bytes()[:-1])
    _guard_unpickle(monkeypatch, pkl.read_bytes())
    _refused(src, out, "resume_state_invalid", seen)


def test_an_altered_state_refuses_resume_state_invalid_before_unpickling(tmp_path, monkeypatch, m0s, history):
    _use(monkeypatch)
    src, out, seen = _sources(), tmp_path / "out", _count(monkeypatch)
    _stopped(monkeypatch, src, out, 2)
    pkl = _state_file(out, 1)
    data = bytearray(pkl.read_bytes())
    data[len(data) // 2] ^= 0xFF  # the same size, other bytes
    pkl.write_bytes(bytes(data))
    _guard_unpickle(monkeypatch, bytes(data))
    _refused(src, out, "resume_state_invalid", seen)


def test_a_gap_in_the_committed_months_refuses_resume_state_invalid(tmp_path, monkeypatch, m0s, history):
    _use(monkeypatch)
    src, out, seen = _sources(), tmp_path / "out", _count(monkeypatch)
    _stopped(monkeypatch, src, out, 2)
    (out / "resume" / "inner_pricing" / "month_0000.json").unlink()
    _guard_unpickle(monkeypatch, None)
    _refused(src, out, "resume_state_invalid", seen)


def test_a_symlinked_state_refuses_resume_state_invalid_before_unpickling(tmp_path, monkeypatch, m0s, history):
    _use(monkeypatch)
    src, out, seen = _sources(), tmp_path / "out", _count(monkeypatch)
    _stopped(monkeypatch, src, out, 2)
    pkl, target = _state_file(out, 1), tmp_path / "target.pkl"
    target.write_bytes(pkl.read_bytes())
    pkl.unlink()
    pkl.symlink_to(target)
    _guard_unpickle(monkeypatch, target.read_bytes())
    _refused(src, out, "resume_state_invalid", seen)


# ---- F runs and unwritable state ----------------------------------------------------------------------

def test_an_f_inner_run_writes_nothing_under_resume(tmp_path, monkeypatch, m0, stubbed, capsys):
    frames, pins, src = _world(tmp_path, monkeypatch)
    out = tmp_path / "out"
    inputs = sel.FInputs(pins, qt._reader(qt._base(frames), []), "snap-1")
    driver.run(src, "inner", out, event_ids=SPOOL_IDS, prereg=lambda: fr._receipt(fr._fill(pins)), f_inputs=inputs)
    assert not (out / "resume").exists()
    assert "resume: not available for an F run (#3572)" in capsys.readouterr().err


def test_a_resume_path_that_is_a_regular_file_refuses_resume_state_unwritable(tmp_path, monkeypatch, m0s, history):
    _use(monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / "resume").write_text("not a directory", encoding="utf-8")
    with pytest.raises(OpsError) as caught:
        _inner(_sources(), out)
    assert caught.value.code == "RESOURCE_UNAVAILABLE"
    assert caught.value.problem.details["reason"] == "resume_state_unwritable"
    assert not (out / "receipts" / "inner_summary.json").exists()


# ---- code_hash: bounded, regular, no-follow sources ----------------------------------------------

def _root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "experiments").mkdir(parents=True)
    (root / "engine").mkdir()
    monkeypatch.setattr(resume, "ROOT", root)
    return root


def test_code_hash_hashes_a_small_tree_and_changes_with_the_bytes(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    (root / "experiments" / "a.py").write_text("x = 1\n")
    (root / "engine" / "b.py").write_text("y = 2\n")
    before = resume.code_hash()
    assert before
    (root / "engine" / "b.py").write_text("y = 3\n")
    assert resume.code_hash() != before


def test_code_hash_refuses_a_source_over_the_cap(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    monkeypatch.setattr(resume, "MAX_SOURCE_BYTES", 8)
    (root / "experiments" / "a.py").write_bytes(b"x" * 8)
    assert resume.code_hash()  # exactly the cap is admitted
    (root / "experiments" / "a.py").write_bytes(b"x" * 9)
    with pytest.raises(Refusal) as caught: resume.code_hash()
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "resume_source_invalid"


def test_code_hash_refuses_a_symlinked_source(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    target = tmp_path / "target.py"
    target.write_text("x = 1\n")
    (root / "engine" / "link.py").symlink_to(target)
    with pytest.raises(Refusal) as caught: resume.code_hash()
    assert caught.value.code == CONFLICT and caught.value.details["reason"] == "resume_source_invalid"
    assert isinstance(caught.value.__cause__, OSError)
