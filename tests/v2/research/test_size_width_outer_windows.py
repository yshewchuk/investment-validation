"""EXP-189 #3279: the windowed OUTER stage on a SHIFTED window, and the registered window unchanged. Every expected value is a literal or a hand count."""
import hashlib

import pandas as pd
import pytest

from experiments import experiment_windows as xw
from experiments import size_pnl_readers as readers
from experiments import size_pnl_receipts as receipts
from experiments import size_width_driver as driver
from experiments import size_width_fake as fake
from experiments import size_width_prereg
from experiments.size_pnl_shortvol import Refusal
from tests.v2.research import test_size_pnl_driver as pnl
from tests.v2.research.test_size_width_driver import m0, pricing, taking  # noqa: F401 (fixtures: the registered M0 table; every event taken at width 5.0)
from tests.v2.research.test_size_width_windows import OK, bounded, shifted_spec  # noqa: F401 (fixtures: the autouse bound flag and the shifted spec)

CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
GOLDEN_OUTER_SHA256 = "9d3642d4b1a94f0f8923d8c1df7d5f2992ea0f8c3624d7e292e5eb00777b2a65"  # measured on e47d13336 (the pre-change commit)

# the shifted world: E1 is burn-in (2019-06-10, before emit_from 2019-07-01), E2 is emitted (2020), E3 and E4 are the outer year 2021
EVENTS4 = {"E1": "2019-06-10", "E2": "2020-08-07", "E3": "2021-02-09", "E4": "2021-03-11"}
IDS4 = list(EVENTS4)
DATES4 = pd.to_datetime(list(EVENTS4.values()))
ADMITTED4 = readers.Admitted({"events": pd.DataFrame({"event_id": IDS4, "event_date": DATES4}), "excluded": {}})
PLAN4 = pd.DataFrame({"event_id": IDS4, "ticker": "T", "event_date": DATES4, "session": "AMC",
                      "entry_date": DATES4 - pd.Timedelta(days=1), "exit_date": DATES4 + pd.Timedelta(days=1)})
BASE4 = pd.DataFrame([{"event_id": e, "pred_abs_move": 5.0, "pred_iv_crush_30": -12.0, "horizon_sessions": 1, "abs_move": 4.0,
                       "crush_pct_iv30": -10.0, "available_as_of_date": (pd.Timestamp(d) + pd.Timedelta(days=1)).date().isoformat()}
                      for e, d in EVENTS4.items()])
FACTS4 = pd.DataFrame({"pre_iv30": 40.0, "mcap_usd": 2e10, "implied_move": 5.0}, index=pd.Index(IDS4, name="event_id"))
TABLE4 = pd.DataFrame({"event_date": DATES4, "pred_move": 5.0, "pred_crush": -12.0}, index=pd.Index(IDS4, name="event_id"))


def _m0_tables(table):
    """A model_tables stand-in: the M0 table is the only ready model, keyed by the roster's M0 model id."""
    def tables(bound, roster, admitted, production, **kw):
        key = next(m["model_id"] for m in roster["models"] if "M0" in m["roles"])
        return {key: {"status": "ready", "table": table, "binding": {"model": "M0"}}}
    return tables


@pytest.fixture
def shifted_m0(monkeypatch):
    monkeypatch.setattr(readers, "model_tables", _m0_tables(TABLE4))


def _sources(**over):
    base = dict(admitted=ADMITTED4, fetch=lambda columns, ids: BASE4[BASE4["event_id"].isin(list(ids))],
                plan_frame=PLAN4, facts=lambda ids: FACTS4.reindex(list(ids)))
    base.update(over)
    return pnl.sources(**base)


def _registered_tables():
    """The registered world's M0 table: E1..E4 of test_size_pnl_driver (2023, 2024, 2025, 2025)."""
    ids = list(pnl.EVENTS)
    table = pd.DataFrame({"event_date": pd.to_datetime([pnl.EVENTS[e] for e in ids]), "pred_move": 5.0, "pred_crush": -12.0},
                         index=pd.Index(ids, name="event_id"))
    return _m0_tables(table)


# ---- 1. the shifted outer run names the outer period everywhere -----------------------------

def test_the_shifted_outer_run_names_the_outer_period_everywhere(tmp_path, capsys, monkeypatch, shifted_spec, shifted_m0, taking):
    out = tmp_path / "out"
    pnl.use_chunks(monkeypatch, [("2019Q2", pnl.chunk("E1")), ("2020Q3", pnl.chunk("E2"))])
    driver.run(_sources(), "inner", out, event_ids=IDS4, prereg=OK)
    pnl.use_chunks(monkeypatch, [("2020Q3", pnl.chunk("E2")), ("2021Q1", pnl.chunk("E3", "E4"))])
    driver.run(_sources(), "outer", out, event_ids=IDS4, prereg=OK)
    err = capsys.readouterr().err
    assert "window data_start=2019-01-01" in err and "outer_windows_unsupported" not in err
    outer = receipts.load_receipt(out / "receipts" / "outer_summary.json")
    assert outer["arms"] == ["A", "B", "D", "E"]
    assert set(outer["results"]) == {"production", "A", "B", "D", "E"}
    for label in ("production", "A", "B", "D", "E"):
        assert set(outer["results"][label]) == {"2021"}
        assert set(outer["stats"][label]) == {"2021"}
    assert outer["results"]["production"]["2021"]["account"]["trades"] == 2  # E3 and E4, both taken at width 5.0
    used = {row["window"] for key in ("quantiles", "buckets", "declines") for row in outer["t8"][key]}
    assert used == {"2021"}
    assert set(outer["flex"]["sets"]["production"]["phis"]["0.9"]["accounts"]) == {"2019H2", "2020", "2021"}
    assert isinstance(outer["flex"]["adoption"], dict) and "adopt" in outer["flex"]["adoption"]
    assert "labels_2021" in outer and "labels_2025" not in outer  # the key names the spec's outer year
    # the burn-in month writes nothing; E2 (inner, 2020-08) and E3, E4 (outer, 2021-02 and 2021-03) each write one month file
    assert sorted(p.name for p in (out / "e_choices").glob("*.parquet")) == ["2020-08.parquet", "2021-02.parquet", "2021-03.parquet"]
    assert receipts.load_receipt(out / "receipts" / "tuning_band.json")["window"] == "2019H2-2020"


# ---- 2. the pool floor and the outer read start come from the windows ------------------------

def test_the_shifted_outer_run_reads_the_pool_floor_and_the_outer_start_from_the_windows(tmp_path, monkeypatch, shifted_spec, shifted_m0, taking):
    floors, reads = [], []
    real_read = readers.read_labels

    def pool(table, labels, **kw):
        floors.append(pd.Timestamp(kw.get("floor")))
        return None

    def labels(fetch, admitted, **kw):
        reads.append((pd.Timestamp(kw["start"]), pd.Timestamp(kw["end"])))
        return real_read(fetch, admitted, **kw)
    monkeypatch.setattr(driver, "build_pool", pool)
    monkeypatch.setattr(fake, "build_pool", pool)
    monkeypatch.setattr(readers, "read_labels", labels)
    out = tmp_path / "out"
    pnl.use_chunks(monkeypatch, [("2019Q2", pnl.chunk("E1")), ("2020Q3", pnl.chunk("E2"))])
    driver.run(_sources(), "inner", out, event_ids=IDS4, prereg=OK)
    inner_reads = list(reads)
    pnl.use_chunks(monkeypatch, [("2020Q3", pnl.chunk("E2")), ("2021Q1", pnl.chunk("E3", "E4"))])
    driver.run(_sources(), "outer", out, event_ids=IDS4, prereg=OK)
    outer_reads = reads[len(inner_reads):]
    # every pool of both stages, the inner's and the outer's, is floored at the shifted data start
    assert floors and all(f == pd.Timestamp("2019-01-01") for f in floors)
    # the month of E3 (2021-02) is frozen, then its labels are read: (2021-02-01, 2021-03-01)
    assert (pd.Timestamp("2021-02-01"), pd.Timestamp("2021-03-01")) in outer_reads
    # the outer reads start at 2021-01-01 or later, except the stage's own load of the inner window (2019-01-01, 2021-01-01)
    early = [r for r in outer_reads if r[0] < pd.Timestamp("2021-01-01")]
    assert early and all(r == (pd.Timestamp("2019-01-01"), pd.Timestamp("2021-01-01")) for r in early)


# ---- 3. an outer run without the shifted inner receipts refuses before any write -------------

def test_a_shifted_outer_without_the_shifted_inner_receipts_refuses_before_any_write(tmp_path, shifted_spec, shifted_m0):
    out = tmp_path / "fresh"
    with pytest.raises(Refusal) as caught:
        driver.run(_sources(), "outer", out, prereg=OK)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "tuning_receipt_missing"
    assert not (out / "receipts" / "inputs_outer.json").exists()
    assert not (out / "receipts" / "outer_summary.json").exists()


# ---- 4. a registered outer against the shifted inner's receipts refuses on the inputs hash ---

def test_a_shifted_inner_summary_with_a_registered_outer_refuses_tuning_receipt_changed(tmp_path, monkeypatch, shifted_spec, shifted_m0, pricing):
    out = tmp_path / "out"
    pnl.use_chunks(monkeypatch, [("2019Q2", pnl.chunk("E1")), ("2020Q3", pnl.chunk("E2"))])
    driver.run(_sources(), "inner", out, event_ids=IDS4, prereg=OK)
    # the registered outer on the registered world, against the shifted inner's out dir: the spec and the M0 table switch here
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": xw.REGISTERED.block()}, "SPEC"))
    monkeypatch.setattr(readers, "model_tables", _registered_tables())
    with pytest.raises(Refusal) as caught:
        driver.run(pnl.sources(), "outer", out, prereg=OK)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "tuning_receipt_changed"
    assert not (out / "receipts" / "inputs_outer.json").exists()
    assert not (out / "receipts" / "outer_summary.json").exists()


# ---- 5. the registered outer run is byte-identical to the pre-widening receipt ----------------

def test_the_registered_outer_run_is_byte_identical_to_the_pre_widening_receipt(tmp_path, m0, taking, monkeypatch):
    monkeypatch.setattr(size_width_prereg, "load_spec", lambda spec_path=None: ({"windows": xw.REGISTERED.block()}, "SPEC"))
    out, ids = tmp_path / "out", ["E1", "E2", "E3", "E4"]
    pnl.use_chunks(monkeypatch, [("2023Q3", pnl.chunk("E1")), ("2024Q3", pnl.chunk("E2"))])
    driver.run(pnl.sources(), "inner", out, event_ids=ids, prereg=OK)
    pnl.use_chunks(monkeypatch, [("2024Q3", pnl.chunk("E2")), ("2025Q1", pnl.chunk("E3", "E4"))])
    driver.run(pnl.sources(), "outer", out, event_ids=ids, prereg=OK)
    digest = hashlib.sha256((out / "receipts" / "outer_summary.json").read_bytes()).hexdigest()
    assert digest == GOLDEN_OUTER_SHA256
