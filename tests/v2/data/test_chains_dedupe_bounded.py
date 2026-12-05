"""option_chains finalize: bounded-memory dedupe, byte identity, staged rebuild."""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine import paths

TABLE = "option_chains"
PK = ["ticker", "obs_date", "expiry", "strike", "right"]


@pytest.fixture
def store(tmp_root):
    from engine.data import store as store_mod

    importlib.reload(store_mod)
    return store_mod


def chains(n_tickers=30, years=(2023, 2024), *, bid=1.0, uneven=True, per_ticker=3) -> pd.DataFrame:
    """Uneven ticker sizes; even tickers have all-null liquidity fields."""
    rows = []
    for t in range(n_tickers):
        sparse = t % 2 == 0
        for year in years:
            for d in range((t % 7 + 1) if uneven else per_ticker):
                rows.append(
                    {
                        "ticker": f"T{t:04d}",
                        "obs_date": pd.Timestamp(f"{year}-05-01") + pd.Timedelta(days=d),
                        "year": year,
                        "expiry": pd.Timestamp(f"{year}-06-21"),
                        "dte": 30 + d,
                        "strike": 100.0 + t,
                        "right": "C",
                        "bid": bid + d,
                        "ask": bid + d + 0.5,
                        "volume": np.nan if sparse else float(d),
                        "bid_size": np.nan if sparse else 10.0 + d,
                        "chain_kind": None if sparse else "std",
                        "quote_repaired": [None, True, False][(t + d) % 3],
                    }
                )
    return pd.DataFrame(rows)


def big_frame(n_tickers=1100, n_strikes=1000) -> pd.DataFrame:
    """One year of ``n_tickers * n_strikes`` unique rows, built vectorised."""
    t = np.repeat(np.arange(n_tickers), n_strikes)
    k = np.tile(np.arange(n_strikes), n_tickers)
    sparse = t % 2 == 0
    return pd.DataFrame(
        {
            "ticker": [f"T{x:04d}" for x in t],
            "obs_date": pd.Timestamp("2024-05-01"),
            "year": 2024,
            "expiry": pd.Timestamp("2024-06-21"),
            "dte": 30,
            "strike": 100.0 + k,
            "right": "C",
            "bid": 1.0 + k * 0.01,
            "ask": 1.5 + k * 0.01,
            "volume": np.where(sparse, np.nan, (k % 50) * 1.0),
            "bid_size": np.where(sparse, np.nan, 10.0),
            "chain_kind": np.where(sparse, None, "std"),
            "quote_repaired": np.array([None, True, False], dtype=object)[t % 3],
        }
    )


def _year_dir(year: int) -> Path:
    return paths.curated_table(TABLE) / f"year={year}"


def _oracle_bytes(parts, bucket_count, out: Path, row_group_size=None) -> bytes:
    """Independent reference: concat, dedupe, sort, split by ticker, one write per group."""
    frame = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    frame = frame.drop_duplicates(subset=PK, keep="first").sort_values(PK, kind="stable")
    tickers = sorted(frame["ticker"].unique())
    groups = np.array_split(np.array(tickers, dtype=object), min(bucket_count, len(tickers)))
    kwargs = {} if row_group_size is None else {"row_group_size": row_group_size}
    writer, schema = None, None
    for group in groups:
        sub = frame[frame["ticker"].isin(list(group))]
        table = pa.Table.from_pandas(
            sub.reset_index(drop=True), schema=schema, preserve_index=False
        )
        if writer is None:
            schema = table.schema
            writer = pq.ParquetWriter(out, schema)
        writer.write_table(table, **kwargs)
    writer.close()
    return out.read_bytes()


def _assert_matches_oracle(
    store, frames, bucket_count, tmp_path, *, row_group_size=None, max_buffered=7
):
    with store.PartitionedWriter(TABLE, max_buffered_rows=max_buffered) as w:
        for frame in frames:
            w.add(frame)
        w.flush()
        years = w.years
        expected = {
            y: _oracle_bytes(
                store._partition_files(_year_dir(y)),
                bucket_count,
                tmp_path / f"oracle-{y}.parquet",
                row_group_size,
            )
            for y in years
        }
        w.finalize(dedupe=True, bucket_count=bucket_count)
    for y in years:
        assert (_year_dir(y) / store._part_name(0)).read_bytes() == expected[y]


def _snapshot() -> dict:
    root = paths.curated_table(TABLE)
    if not root.exists():
        return {}
    files = sorted(p for p in root.rglob("*") if p.is_file())
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in files}


def _sidecars() -> tuple[Path, Path]:
    root = paths.curated_table(TABLE)
    return root.with_name(f".{TABLE}.staging"), root.with_name(f".{TABLE}.previous")


def _write_table(store, frame, *, staged=False) -> None:
    with store.PartitionedWriter(TABLE, staged=staged) as w:
        w.add(frame)
        w.finalize()


def _assert_no_sidecars_or_tmp() -> None:
    staging, previous = _sidecars()
    assert not staging.exists()
    assert not previous.exists()
    assert not list(paths.curated_table(TABLE).parent.rglob("*.tmp"))


class TestByteIdentity:
    @pytest.mark.parametrize("bucket_count", [1, 3, 16])
    def test_small_chunks_match_the_oracle(self, store, tmp_path, monkeypatch, bucket_count):
        monkeypatch.setattr(store, "DEDUPE_CHUNK_ROWS", 50)
        _assert_matches_oracle(store, [chains(), chains(bid=-1.0)], bucket_count, tmp_path)

    def test_row_groups_split_at_the_real_cap(self, store, tmp_path):
        _assert_matches_oracle(store, [big_frame()], 1, tmp_path, max_buffered=10**9)
        final = _year_dir(2024) / store._part_name(0)
        assert pq.ParquetFile(final).metadata.num_row_groups == 2

    def test_row_group_cap_is_honoured_when_small(self, store, tmp_path, monkeypatch):
        monkeypatch.setattr(store, "ROW_GROUP_ROWS", 64)
        monkeypatch.setattr(store, "DEDUPE_CHUNK_ROWS", 50)
        frames = [
            chains(n_tickers=40, years=(2024,)),
            chains(n_tickers=40, years=(2024,), bid=-1.0),
        ]
        _assert_matches_oracle(store, frames, 3, tmp_path, row_group_size=64)
        final = _year_dir(2024) / store._part_name(0)
        assert pq.ParquetFile(final).metadata.num_row_groups > 2


class TestBoundedMemory:
    def test_largest_deduplicated_frame_stays_within_the_chunk(self, store, monkeypatch):
        monkeypatch.setattr(store, "DEDUPE_CHUNK_ROWS", 100)
        real = pd.DataFrame.drop_duplicates
        sizes: list[int] = []

        def spy(self, *args, **kwargs):
            sizes.append(len(self))
            return real(self, *args, **kwargs)

        largest = {}
        for n_tickers in (40, 160):
            frame = chains(n_tickers, years=(2024,), uneven=False, per_ticker=3)
            assert len(frame) > 100  # the year alone is bigger than one chunk
            sizes.clear()
            with store.PartitionedWriter(TABLE) as w:
                w.add(frame)
                monkeypatch.setattr(pd.DataFrame, "drop_duplicates", spy)
                try:
                    w.finalize(dedupe=True, bucket_count=4)
                finally:
                    monkeypatch.setattr(pd.DataFrame, "drop_duplicates", real)
            assert sizes
            largest[n_tickers] = max(sizes)
        assert largest[40] <= 100
        assert largest[160] <= 100

    def test_loaded_frames_stay_bounded_as_the_table_grows(self, store, monkeypatch):
        monkeypatch.setattr(store, "DEDUPE_CHUNK_ROWS", 50)
        cap, batch_rows = 200, 90
        real_read = store._read_part
        real_dedupe = pd.DataFrame.drop_duplicates

        def run(n_batches):
            loaded: list[int] = []
            dedupe_in: list[int] = []

            def spy_read(path, columns):
                frame = real_read(path, columns)
                if columns is None:
                    loaded.append(len(frame))
                return frame

            def spy_dedupe(self, *args, **kwargs):
                dedupe_in.append(len(self))
                return real_dedupe(self, *args, **kwargs)

            with store.PartitionedWriter(TABLE, max_buffered_rows=cap) as w:
                for b in range(n_batches):
                    frame = chains(n_tickers=9, years=(2024,), uneven=False, per_ticker=10)
                    assert len(frame) == batch_rows
                    frame["ticker"] = frame["ticker"] + f"-{b:04d}"  # new tickers each batch
                    w.add(frame)
                monkeypatch.setattr(store, "_read_part", spy_read)
                monkeypatch.setattr(pd.DataFrame, "drop_duplicates", spy_dedupe)
                try:
                    w.finalize(dedupe=True, bucket_count=4)
                finally:
                    monkeypatch.setattr(pd.DataFrame, "drop_duplicates", real_dedupe)
                    monkeypatch.setattr(store, "_read_part", real_read)
            return loaded, dedupe_in

        for n_batches in (5, 20):  # N and 4N batches: the table grows, the bound must not
            loaded, dedupe_in = run(n_batches)
            assert max(loaded) > 50  # whole parts exceed the chunk cap: the case is exercised
            assert max(loaded) <= cap + batch_rows
            assert dedupe_in
            assert max(dedupe_in) <= 50


class TestStagedRebuild:
    def test_interrupted_before_finalize_keeps_the_previous_table(self, store):
        _write_table(store, chains(years=(2022, 2023)))
        before = _snapshot()
        with pytest.raises(RuntimeError):
            with store.PartitionedWriter(TABLE, staged=True, max_buffered_rows=5) as w:
                w.add(chains(years=(2024,), bid=5.0))
                w.flush()
                raise RuntimeError("interrupted")
        assert _snapshot() == before
        _assert_no_sidecars_or_tmp()

    def test_failure_inside_dedupe_keeps_the_previous_table(self, store, monkeypatch):
        _write_table(store, chains(years=(2022, 2023)))
        before = _snapshot()

        def boom(self, *args, **kwargs):
            raise OSError("injected write failure")

        monkeypatch.setattr(pq.ParquetWriter, "write_table", boom)
        with pytest.raises(OSError):
            with store.PartitionedWriter(TABLE, staged=True) as w:
                w.add(chains(years=(2024,), bid=5.0))
                w.finalize(dedupe=True)
        monkeypatch.undo()
        assert _snapshot() == before
        _assert_no_sidecars_or_tmp()

    def test_keyboard_interrupt_keeps_the_previous_table(self, store):
        _write_table(store, chains(years=(2022, 2023)))
        before = _snapshot()
        with pytest.raises(KeyboardInterrupt):
            with store.PartitionedWriter(TABLE, staged=True) as w:
                w.add(chains(years=(2024,), bid=5.0))
                w.flush()
                raise KeyboardInterrupt
        assert _snapshot() == before
        _assert_no_sidecars_or_tmp()

    def test_success_replaces_the_table_and_matches_an_unstaged_build(self, store):
        new = chains(years=(2024,), bid=5.0)
        _write_table(store, new)
        reference = _snapshot()
        _write_table(store, chains(years=(2022, 2023)))
        with store.PartitionedWriter(TABLE, staged=True) as w:
            w.add(new)
            w.finalize()
        assert _snapshot() == reference
        assert store.table_years(TABLE) == [2024]
        _assert_no_sidecars_or_tmp()

    def test_kill_between_renames_is_recovered_by_the_next_staged_writer(self, store):
        _write_table(store, chains(years=(2022, 2023)))
        before = _snapshot()
        root = paths.curated_table(TABLE)
        staging, previous = _sidecars()
        os.rename(root, previous)
        staging.mkdir()
        (staging / "junk").write_bytes(b"x")
        writer = store.PartitionedWriter(TABLE, staged=True)
        assert writer.staged
        assert _snapshot() == before
        _assert_no_sidecars_or_tmp()

    def test_failed_second_rename_puts_the_previous_table_back(self, store, monkeypatch):
        _write_table(store, chains(years=(2022, 2023)))
        before = _snapshot()
        real_rename = os.rename

        def flaky(src, dst):
            if Path(src).name == f".{TABLE}.staging":
                raise OSError("injected rename failure")
            real_rename(src, dst)

        monkeypatch.setattr(store.os, "rename", flaky)
        with pytest.raises(OSError):
            with store.PartitionedWriter(TABLE, staged=True) as w:
                w.add(chains(years=(2024,), bid=5.0))
        monkeypatch.undo()
        assert _snapshot() == before
        _assert_no_sidecars_or_tmp()

    def test_staged_requires_replace_and_leaves_the_table_alone(self, store):
        _write_table(store, chains(years=(2022, 2023)))
        before = _snapshot()
        with pytest.raises(ValueError):
            store.PartitionedWriter(TABLE, staged=True, replace=False)
        assert _snapshot() == before
        _assert_no_sidecars_or_tmp()


class TestProgressLogging:
    def test_progress_goes_to_stderr_only(self, store, capsys):
        with store.PartitionedWriter(TABLE) as w:
            w.add(chains(years=(2023, 2024)))
            w.flush()
            capsys.readouterr()
            w.finalize(dedupe=True)
            out, err = capsys.readouterr()
        assert out == ""
        assert "[dedupe] option_chains: start" in err
        assert "[dedupe] option_chains: year=2023 done (1/2)" in err
