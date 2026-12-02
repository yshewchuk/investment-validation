"""W0b part 3b: the legacy tier-4 fallback. The pinned legacy tier4_forecasts.parquet is what fold_rows checks in the fallback, and v2_equality
checks its keys and every non-key v2 column against v2 (the absent provenance columns have no v2 counterpart). Imported by tier4_oos_check; never imports it."""
import hashlib, io, json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from engine.v2.models.frozen_state_io import BoundedStateReadError, read_bounded_state
from experiments.tier4_oos_refit import Failed, _log

MAX_LEGACY_BYTES = 256 << 20
MAX_LEGACY_DECODED_BYTES = 512 << 20
BATCH_ROWS = 1024


def load_legacy(path, pinned_sha256, required, key, max_rows, record):
    """Read and hash the bytes once, then parse those same bytes. Fills record: sha256 once read, rows once decoded."""
    try:
        raw = read_bounded_state(Path(path), MAX_LEGACY_BYTES)
    except BoundedStateReadError as exc:
        raise Failed("legacy_too_large" if exc.code == "SIZE_LIMIT" else "legacy_unreadable", str(exc)) from None
    except OSError as exc:
        raise Failed("legacy_unreadable", type(exc).__name__) from None
    record["sha256"] = hashlib.sha256(raw).hexdigest()
    if record["sha256"] != pinned_sha256.lower():
        raise Failed("legacy_hash_mismatch", f"sha256 {record['sha256']} is not the pinned value")
    try:
        pf = pq.ParquetFile(io.BytesIO(raw))
    except Exception as exc:
        raise Failed("legacy_unreadable", f"not parquet: {type(exc).__name__}") from None
    if missing := [c for c in required if c not in pf.schema_arrow.names]:
        raise Failed("legacy_column_missing", json.dumps(missing))
    if pf.metadata.num_rows > max_rows:
        raise Failed("legacy_too_large", f"{pf.metadata.num_rows} rows exceed {max_rows}")
    expanded = sum(pf.metadata.row_group(i).total_byte_size for i in range(pf.metadata.num_row_groups))
    if expanded > MAX_LEGACY_DECODED_BYTES:
        raise Failed("legacy_too_large", f"footer says {expanded} uncompressed bytes, cap {MAX_LEGACY_DECODED_BYTES}")
    # The footer check alone does not bound dictionary-encoded values, so the streamed running total is the real decode budget.
    try:
        batches, decoded = [], 0
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=list(required)):
            decoded += batch.nbytes
            if decoded > MAX_LEGACY_DECODED_BYTES:
                raise Failed("legacy_too_large", f"decoded bytes exceed {MAX_LEGACY_DECODED_BYTES}")
            batches.append(batch)
        table = pa.Table.from_batches(batches) if batches else pf.schema_arrow.empty_table()
        frame = table.select(list(required)).to_pandas(ignore_metadata=True)
        frame = frame.assign(ticker=frame["ticker"].astype(str), event_date=pd.to_datetime(frame["event_date"]).dt.normalize())
    except Failed:
        raise
    except Exception as exc:
        raise Failed("legacy_unreadable", f"decode: {type(exc).__name__}") from None
    record["rows"] = len(frame)
    if frame.duplicated(key).any():
        raise Failed("legacy_duplicate_keys", "a legacy key repeats")
    _log(f"legacy tier4: {len(frame)} rows, sha256 matches the pin")
    return frame


def v2_equality(v2, legacy, key, rec):
    if legacy is None:
        rec["v2_equality"] = {"status": "not_needed"}
        _log("v2_equality not needed: v2 has every provenance column")
        return
    left, right = v2.set_index(key), legacy.set_index(key)
    shared = left.index.intersection(right.index)
    only_v2, only_legacy = len(left.index.difference(right.index)), len(right.index.difference(left.index))
    left, right = left.loc[shared], right.loc[shared]
    mismatches = {}
    for col in left.columns:
        a, b = left[col].to_numpy(dtype=object), right[col].to_numpy(dtype=object)
        na, nb = pd.isna(a), pd.isna(b)
        same, both = na & nb, ~na & ~nb
        same[both] = np.asarray(a[both] == b[both], dtype=bool)
        if n := int((~same).sum()):
            mismatches[col] = n
    bad = only_v2 > 0 or only_legacy > 0 or bool(mismatches)
    rec["v2_equality"] = {"status": "mismatch" if bad else "equal", "keys_compared": len(shared), "keys_only_v2": only_v2,
                          "keys_only_legacy": only_legacy, "columns_compared": len(left.columns), "mismatches": mismatches}
    _log(f"v2_equality: {len(shared)} keys compared, {only_v2} only in v2, {only_legacy} only in legacy, "
         f"{len(left.columns)} columns compared, {len(mismatches)} with mismatches")
    if bad:
        raise Failed("v2_mismatch", json.dumps({"keys_only_v2": only_v2, "keys_only_legacy": only_legacy, "mismatches": mismatches}, sort_keys=True))
