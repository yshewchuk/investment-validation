"""``price_history`` capture — advancing the Tier-2 ``price_history`` catalog
table (design confirmed 2026-09-14; SEND-BACK 2026-09-14: "it isn't a Tier-2
table... no private ``_insert_*`` bypass and no separate ops-root SQLite
registry"). See ``engine.v2.data.price_history``'s module docstring for the
pure diff/as-of logic this orchestrates, and ``engine.v2.data.price_history_table``
for the registered ``TableContract``.

**Storage.** Every price_history fragment is a whole-ticker rewrite,
published through the shared operations ``ArtifactStore`` (``ops_root``, the
same store every other catalog object lives in) and committed through the
public ``catalog.commit_snapshot`` -- no private ``_insert_*`` call, no
separate sqlite file. See ``engine.v2.data.price_history_table``'s module
docstring for why one fragment always covers a whole ticker's history rather
than being appended to byte-for-byte: the catalog's non-overlapping-fragment
invariant cannot accept a later fragment that corrects an already-past date.

**Cadence (SEND-BACK requirement 1).** :func:`capture` always resolves
price_history's OWN newest dataset version first
(``Repository.latest_dataset_version`` -- a version chain kept independent of
any snapshot, since a capture run's cadence has nothing to do with the
nightly snapshot cadence), rewrites only the tickers this run's diff
touched, and then commits ONE NEW SNAPSHOT under ``scope`` that carries
every OTHER table's dataset version forward UNCHANGED (``Repository.
resolve_full`` on ``scope``'s current head -- proof, not a re-scan: every
byte of a committed snapshot is reconstructable from catalog SQL rows alone,
and ``catalog.py``'s ``_insert_contract``/``_insert_object``/
``_insert_fragment``/``_insert_dataset_version`` are idempotent no-ops on an
identical payload) alongside the fresh price_history version. A run that
changes nothing therefore commits a snapshot identical to the current head,
which ``commit_snapshot`` itself resolves as a no-op (no head CAS). The
derived-file reference pins (``engine.v2.data.reference_catalog``) are
copied forward from the base generation's own receipt into the new one, in
the same transaction, so a plan resolving the new head still finds them.

**Honest attempt identity, not a borrowed fence (SEND-BACK 2026-09-14 item
4).** This module used to reuse the BASE generation's ``attempt_id``/
``fence`` verbatim in its own receipt -- a fence bypass: two different
receipts sharing one attempt_id falsely claims this commit happened as part
of that older, real job attempt. :func:`capture` now (a) holds
``engine.v2.ops.recovery.SupervisorLock`` on ``root/supervisor.lock`` for
the whole run, refusing ``RESOURCE_UNAVAILABLE`` typed if a running
supervisor holds it -- the identical pattern ``engine.v2.ops.
ledger_history_import.import_history`` uses for the same reason (a running
supervisor is already the sole legitimate writer of this catalog) -- and (b)
mints its OWN ``attempt_id``/``fence`` for ``_commit_generation``'s
``commit_snapshot`` call, deterministic from this run's own ``receipt_id``
(see :func:`_commit_generation`), never borrowed from ``old_receipt``.
``data_import_receipts.attempt_id``/``fence`` (``engine/v2/data/schema.py``,
``CREATE TABLE data_import_receipts``) carry no foreign key -- unlike
``attempts.attempt_id`` -- so ``commit_snapshot`` itself accepts a freshly
minted, self-describing identity with no need to fabricate a real
``attempts``/``jobs``/``supervisor_epochs`` row (``engine/v2/ops/schema.py``
migration v7's real FK chain, which only a genuine scheduler-submitted job
attempt can honestly satisfy). ``fence_check`` stays a caller-injected
no-op: real concurrency safety here is ``commit_snapshot``'s own head
compare-and-swap (``expected_head_snapshot_id``/``expected_head_generation``,
unchanged), not a job fence this non-supervised commit was never issued.

**Receipt lineage closes the ``attempt_input_bindings`` gap (schema v8).**
``engine.v2.ops.generation_binding.accepted_generation_refs`` resolves a
barrier-only stage's accepted legacy read-set by looking up
``attempt_input_bindings`` (FK'd to ``attempts.attempt_id``,
``engine/v2/ops/schema.py``) for the pinned generation receipt's OWN
``attempt_id``. The base generation's real, scheduler-issued attempt
legitimately carries a ``legacy_manifest.json`` binding there; this module's
newly-minted, honest attempt_id never will (inserting one would need the
exact fabricated-or-real-job-submission ``attempts`` row this module
deliberately does not create) -- so a snapshot-mode plan whose
``pin_snapshot_inputs`` resolves its generation-pinned receipt to a
price_history-only capture's own receipt would, on that lookup alone, find
no manifest binding at all. A capture never changes the legacy input
manifest, though -- it only adds ``price_history`` and carries every other
table's dataset version forward unchanged (see "Cadence" above) -- so its
accepted legacy read-set IS its base generation's, by construction.
:func:`_commit_generation` records that fact once, inside its own commit
transaction, as a ``data_receipt_lineage`` row
(``engine.v2.ops.generation_binding.record_price_history_lineage``, called
from :func:`_commit_generation`'s ``record_references`` callback with
``base_receipt_id=old_receipt_id``); ``accepted_generation_refs`` follows
that row to the base receipt (and repeats, bounded and cycle-safe, for a
chain of captures) whenever a receipt's own attempt carries no binding. See
``generation_binding.py``'s module docstring, "Receipt lineage" section, for
the full walk.

**Multi-retrieval capture (2026-09-14 addition).** The planned
``live=True`` re-downloader (``engine/data/fetch.py:104-113``, the same
dated-cache-key pattern ``engine/data/pulls/computed_moves.py:140-152``
already uses) makes each day's Tier-1 ``yfinance``/``history`` fetch its own
cache entry -- ``params`` stays ``{"ticker", "period": "max"}`` on every one
(the ``date.today()`` component lives only in the opaque cache key, per
``engine/data/fetch.py``'s ``cache_key``/``CachedEntry.meta``, which never
records it), so :func:`_tier1_retrievals` collects EVERY matching entry per
ticker rather than the single last-iterated one, and :func:`capture` walks
them in ascending ``fetched_at`` order (ties on the retrieved body's own
hash) -- re-observing the exact SAME retrieval (matching ``source_hash`` AND
``retrieved_at``, e.g. re-capturing an already-captured cached body) is a
no-op, and one older than the ticker's latest already-observed
``retrieved_at`` is refused exactly as a legitimate backdated capture would
be, whether that ordering violation comes from a single run or across two.
A later retrieval whose bytes happen to match an OLDER retrieval's (a
reversion back to a prior value) is never treated as that no-op: it is
diffed against the ticker's latest stored state and, if that state differs
(2026-09-15 fix -- external review: a corrected-then-reverted value was
silently discarded as ``duplicate_source_hash`` because only ``source_hash``
was compared, not ``retrieved_at`` too), recorded as new version rows under
its own ``retrieved_at`` (see :func:`_capture_ticker`).

**px capture is not exclusive of Tier-1 (SEND-BACK 2026-09-14 fix).** A
ticker with a px file used to capture ONLY the px entry, silently dropping
every Tier-1 retrieval for the 2,934 of 2,975 tickers that have one --
meaning no future ``ops price-refresh`` dated re-download would ever reach
the table for almost every ticker. Legacy px precedence is a READ rule
(the legacy scorer's own read behaviour, a known fact -- see ``price_history.
py``'s module comment; the v2 read side applies no source_kind-specific
rule at all, see :func:`engine.v2.data.price_history.resolve_pool`), never a
capture rule: :func:`capture` now merges the px entry (if any) with EVERY
Tier-1 entry into one ascending-``retrieved_at`` capture order per ticker,
with anti-backdating across all of them (see :func:`_capture_ticker`).

**Contract bump on the first real capture's parsing defect (2026-09-15).**
``price_history_table.PRICE_HISTORY_CONTRACT.contract_id`` moved
``price_history.v1`` -> ``price_history.v2`` alongside the
``read_tier1_body`` fix (see ``engine.v2.data.price_download_sources``'s
module docstring for the defect itself). ``Repository.latest_dataset_version``
is already keyed by ``contract_id`` (``repository.py``), so a bumped contract
gives every ticker a fresh dataset-version chain for free: :func:`_capture`'s
``prior_by_ticker`` resolves empty under the new contract_id, and every
retrieval is captured as ``added`` rather than a no-op, with no separate
"re-capture" code path. That alone was not enough, though: the no-op/
anti-backdating check (:func:`_prior_attempts`) reads ``data_price_captures``
by ``ticker`` only, unscoped by contract -- and a retrieval's ``source_hash``
is a hash of its raw bytes, unaffected by a PARSER change, so an unscoped
check would see the OLD contract's ``added``/``duplicate_source_hash`` rows
for the identical bytes and refuse to recapture under the fix. Schema v9
adds a ``contract_id`` column to ``data_price_captures`` (default
``'price_history.v1'`` for pre-migration rows, the literal true value they
were captured under); :func:`_prior_attempts`/:func:`_insert_price_captures`
read/write it as ``PRICE_HISTORY_CONTRACT.contract_id`` (the current
constant), so no-op/anti-backdating history is scoped to the active
contract's own chain, per-ticker. ``_commit_generation`` needed no change:
its "replace whatever `price_history` manifest the head snapshot carries"
step (keyed by TABLE NAME) and its "carry every OTHER contract's records
forward unchanged" step (keyed by contract_id, so it also, harmlessly and
idempotently, re-inserts the OLD contract's already-catalogued price_history
fragment rows alongside the new ones -- never referenced by the new dataset
version's own manifest) already compose correctly for a table whose contract
changed between generations. The OLD snapshot is never touched: it still
resolves through its own, unchanged ``price_history.v1`` dataset version.

**Bar finality (#1491).** A Tier-1 bar dated D is stored only when its
retrieval's own ``fetched_at`` is strictly after D's 16:00 America/New_York
close plus the coverage buffer; a bar fetched before that is an unfinished
session and is omitted from the stored rows. Omitting the bar is not itself a
refusal, but a filtered retrieval that thereby omits an already-stored live
date is refused by the existing omitted-date rule (``price_history.diff_retrieval``).
The raw cache is never rewritten, and an unreadable ``fetched_at`` refuses that
retrieval as ``CONTRACT_MISMATCH``. A missing metadata stamp is refused the same
way: the file-mtime fallback is used only for ordering and never decides finality.
"""
from __future__ import annotations

import hashlib
import io
import os
import sqlite3
import stat
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from engine.v2.contracts import ObjectRef, TableContractRef
from engine.v2.data import catalog as data_catalog
from engine.v2.data import manifests, objects, price_history, reference_catalog
from engine.v2.data import price_download_sources as sources
from engine.v2.data.errors import DataError
from engine.v2.data.errors import fail as data_fail
from engine.v2.data.price_history_table import (
    PRICE_HISTORY_CONTRACT,
    PRICE_HISTORY_TABLE_NAME,
    REGIME_TICKER,
)
from engine.v2.data.repository import Repository
from engine.v2.foundation import ArtifactStore, Clock, SystemClock, content_hash
from engine.v2.ops.errors import fail
from engine.v2.ops.generation_binding import record_price_history_lineage
from engine.v2.ops.legacy_adapter import iter_raw_fetch_cache
from engine.v2.ops.recovery import SupervisorLock

__all__ = ["FRAGMENT_COLUMNS", "capture"]

FRAGMENT_COLUMNS = ("ticker", "date", "close_adj", "close_raw", "high_raw", "retrieved_at",
                   "deleted", "source_kind", "source_hash", "capture_id")

_ARROW_SCHEMA = pa.schema([
    ("ticker", pa.string()), ("date", pa.string()), ("close_adj", pa.float64()),
    ("close_raw", pa.float64()), ("high_raw", pa.float64()), ("retrieved_at", pa.string()),
    ("deleted", pa.bool_()), ("source_kind", pa.string()), ("source_hash", pa.string()),
    ("capture_id", pa.string()),
])

_SUCCESS_OUTCOMES = ("added", "no_change", "duplicate_source_hash")
_PRICE_HISTORY_CONTRACT_REF = TableContractRef(contract_id=PRICE_HISTORY_CONTRACT.contract_id,
                                               definition_hash=PRICE_HISTORY_CONTRACT.definition_hash)


# --------------------------------------------------------------------------
# scanning the three legacy sources (read-only)
# --------------------------------------------------------------------------


def _px_retrievals(source_root: Path) -> dict[str, dict]:
    return {entry["ticker"]: entry for entry in _scan_legacy_px_tree(source_root)}


def _scan_legacy_px_tree(source_root: Path) -> list[dict]:
    directory = Path(source_root) / "earnings_predictions" / "data" / "raw" / "yfinance"
    if not directory.is_dir() or directory.is_symlink():
        return []
    out = []
    for path in sorted(directory.glob("px_*.csv")):
        if not path.is_file() or path.is_symlink():
            continue
        info = path.stat()
        out.append({"ticker": path.stem[len("px_"):], "path": path, "byte_size": info.st_size,
                    "mtime": info.st_mtime})
    return out


_GSPC_RELPATH = ("earnings_predictions", "data", "raw", "polygon", "gspc_daily.csv")

#: Hard ceiling on the one ``gspc_daily.csv`` a capture will read: the file is
#: history-appended nightly (~500 rows/year, tens of KB), so anything over
#: 32 MiB is not the expected series and is refused before its bytes are read.
_GSPC_MAX_BYTES = 32 * 1024 * 1024


def _gspc_retrievals(source_root: Path) -> dict[str, dict]:
    """The one legacy ``gspc_daily.csv`` (the same yfinance-sourced series
    ``engine.data.features.panel._gspc_series`` reads for the regime features,
    refreshed nightly by ``legacy_adapter._refresh_gspc``), scanned as the
    ``REGIME_TICKER``'s price_history retrieval. Skipped -- never an error --
    when the file is missing, not a regular file, or a symlink; the required-
    ticker check in :func:`capture` is what refuses its absence for a nightly
    capture."""
    path = Path(source_root).joinpath(*_GSPC_RELPATH)
    if not path.is_file() or path.is_symlink():
        return {}
    info = path.stat()
    return {REGIME_TICKER: {"ticker": REGIME_TICKER, "path": path,
                            "byte_size": info.st_size, "mtime": info.st_mtime}}


_GSPC_FRAME_COLUMNS = ("date", "close_adj", "close_raw", "high_raw")


def _live_prior_rows(stored: pd.DataFrame) -> pd.DataFrame | None:
    """The prior stored version's LIVE (non-tombstoned) latest-state rows in
    the retrieval columns, or None when nothing usable is stored -- the
    ``prior_live`` left-extension input of a ``legacy_gspc_csv`` entry (see
    :func:`_parse_gspc`'s reconciliation note and :func:`_capture_outcome`).
    """
    if not len(stored):
        return None
    current = price_history.latest_state(stored)
    live = current[~current["deleted"].astype(bool)]
    return live[list(_GSPC_FRAME_COLUMNS)] if len(live) else None


def _iso_from_epoch(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _tier1_retrievals(source_root: Path) -> dict[str, list[dict]]:
    """Every not-yet-superseded Tier-1 ``history``/``period=max`` retrieval
    per ticker, ascending by ``fetched_at`` (ties on the retrieved body's own
    sha256) -- see the module docstring's "multi-retrieval capture" note.
    Undated and ``live=True``-dated cache entries are indistinguishable by
    ``params`` alone (``engine/data/fetch.py``'s ``cache_key`` never stores
    the day component in ``meta``), which is exactly why every matching
    entry is collected here rather than the single last-iterated one.
    """
    by_ticker: dict[str, list[dict]] = {}
    for entry in iter_raw_fetch_cache(source_root, "yfinance"):
        if entry.endpoint != "history" or entry.params.get("period") != "max":
            continue
        ticker = entry.params.get("ticker")
        if not ticker:
            continue
        fetched_at = entry.meta.get("fetched_at") or _iso_from_epoch(entry.path.stat().st_mtime)
        by_ticker.setdefault(ticker, []).append(
            {"ticker": ticker, "entry": entry, "fetched_at": fetched_at})
    for items in by_ticker.values():
        items.sort(key=lambda item: (item["fetched_at"],
                                     hashlib.sha256(item["entry"].body()).hexdigest()))
    return by_ticker


def _stringify_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """``date`` as a plain ``YYYY-MM-DD`` string -- the one shape every
    downstream piece (``price_history.diff_retrieval``/``as_of_view``, the
    parquet fragment's ``pa.string()`` column) assumes."""
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out


def _parse_px(entry: dict) -> tuple[pd.DataFrame, bytes, str]:
    raw = entry["path"].read_bytes()
    frame = _stringify_dates(sources.read_legacy_px_csv(entry["path"]))
    retrieved_at = _iso_from_epoch(entry["mtime"])
    return frame, raw, retrieved_at


#: The legacy ``gspc_daily.csv`` data-row layout after its three header lines
#: (``Price/Ticker/Date`` rows 0-2: Adj Close, Close, High, Low, Open, Volume),
#: exactly the positional read of ``engine.data.features.panel._gspc_series``.
_GSPC_POSITIONAL_COLUMNS = ("date", "adj", "close", "high", "low", "open", "volume")


def _parse_gspc(entry: dict) -> tuple[pd.DataFrame, bytes, str]:
    """One ``gspc_daily.csv`` into the normalized ``(date, close_adj,
    close_raw, high_raw)`` frame. ``^GSPC`` carries no dividend adjustment
    (index closes are never adjusted), so ``close_adj`` and ``close_raw`` are
    both the file's Close -- the same series the legacy regime features read.
    A row whose Close OR High is not numeric coerces to NaN and is dropped:
    price_history.v3 nulls ``high_raw``/``close_raw`` only on a tombstone, so
    neither value may be stored null. A malformed file raises here and fails
    this ticker's capture exactly as a malformed px csv does (see
    :func:`_parse_and_order_entries`).

    The file is opened once (``O_RDONLY | O_NOFOLLOW | O_NONBLOCK``: ``NOFOLLOW``
    refuses a symlink swapped in after the discovery check; ``NONBLOCK`` does not
    refuse a FIFO swapped in there, it only keeps that open from stalling, and
    the ``S_ISREG`` check on the same fd then refuses the FIFO -- a refusal, never
    a silent skip), its type, size and mtime taken from that same fd's
    ``fstat``, and its bytes read once: a non-regular file or a ``st_size`` over
    :data:`_GSPC_MAX_BYTES` raises BEFORE any byte is read (the same error
    path as a malformed csv), and the read itself is capped -- at most
    ``_GSPC_MAX_BYTES + 1`` bytes are taken and more than the cap raises too
    (the file grew between ``fstat`` and read). Hash, ``retrieved_at`` and
    parsed rows all describe exactly those bytes -- ``retrieved_at`` comes
    from this read's mtime, never the discovery-time mtime the entry was
    listed with (the file may have been refreshed between the two)."""
    fd = os.open(entry["path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"gspc_daily.csv is not a regular file "
                             f"(mode {oct(info.st_mode)})")
        if info.st_size > _GSPC_MAX_BYTES:
            raise ValueError(f"gspc_daily.csv is {info.st_size} bytes, over the "
                             f"{_GSPC_MAX_BYTES}-byte capture cap")
        handle = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise
    with handle:
        raw = handle.read(_GSPC_MAX_BYTES + 1)
    if len(raw) > _GSPC_MAX_BYTES:
        raise ValueError(f"gspc_daily.csv read back {len(raw)} bytes, over the "
                         f"{_GSPC_MAX_BYTES}-byte capture cap")
    retrieved_at = _iso_from_epoch(info.st_mtime)
    frame = pd.read_csv(io.BytesIO(raw), skiprows=3, header=None,
                        float_precision="round_trip")
    frame.columns = _GSPC_POSITIONAL_COLUMNS[: frame.shape[1]]
    close = pd.to_numeric(frame["close"], errors="coerce")
    dates = pd.to_datetime(frame["date"], errors="coerce")
    out = pd.DataFrame({"date": dates,
                        "close_adj": close,
                        "close_raw": close,
                        "high_raw": pd.to_numeric(frame["high"], errors="coerce")})
    out = out.dropna(subset=["date", "close_raw", "high_raw"]).sort_values("date")
    frame = _stringify_dates(out)
    # Reconciliation (gate round 7 #1333): ``entry["prior_live"]`` carries
    # the live prior-stored rows (see :func:`_live_prior_rows`). The nightly
    # refresher cuts the CSV at 2006 while an earlier full-history capture
    # may have stored pre-CSV rows the current Tier-1 cache no longer
    # covers, and ``diff_retrieval`` would refuse the shorter CSV as a
    # partial retrieval of them -- so rows strictly predating the CSV's
    # first date are carried into its frame. They equal the prior state by
    # construction, so they produce no new version rows and the CSV's own
    # dates keep describing the CSV bytes (hash, ``retrieved_at``). An
    # empty parsed frame extends nothing and still refuses as partial.
    prior = entry.get("prior_live")
    if prior is not None and len(frame):
        earlier = prior[prior["date"] < frame["date"].min()]
        if len(earlier):
            frame = pd.concat([earlier, frame], ignore_index=True)
    return frame, raw, retrieved_at


def _tier1_meta_bytes(entry) -> bytes:
    import json
    return json.dumps(entry.meta, sort_keys=True).encode("utf-8")


#: The regular 16:00 ET close plus the 30-minute coverage buffer. Same rule as
#: the refresh planner's coverage test (engine/data/pulls/price_refresh.py
#: ``_regular_market_close`` + ``COVERAGE_CLOSE_BUFFER``), restated here rather
#: than widening the legacy adapter's declared imports. No early-close rules:
#: half days stay conservative. Comparing New York wall-clock times carries DST.
_FINAL_CLOSE_WALL_TIME = pd.Timedelta(hours=16, minutes=30)


def _last_final_bar_date(stamp: pd.Timestamp) -> str:
    """Latest bar date (YYYY-MM-DD) whose session close is final at tz-aware ``stamp``."""
    local = stamp.tz_convert("America/New_York").tz_localize(None)
    day = local.normalize()
    if local <= day + _FINAL_CLOSE_WALL_TIME:
        day -= pd.Timedelta(days=1)
    return day.strftime("%Y-%m-%d")


def _parse_tier1(entry: dict) -> tuple[pd.DataFrame, bytes, str]:
    """One Tier-1 body into the normalized frame, keeping only bars whose
    session close was final at this retrieval's ``fetched_at`` (#1491; see the
    module docstring). Finality is judged ONLY from the raw cache metadata's
    own ``fetched_at``: the file-mtime fallback used for ordering in
    :func:`_tier1_retrievals` never decides finality, so a missing, empty or
    unreadable stamp refuses the retrieval as ``CONTRACT_MISMATCH`` (checked
    after the body parse). The number omitted is stored in
    ``entry["unfinal_bars"]``. The returned bytes and ``retrieved_at`` are the
    raw body's and the stamp exactly as cached."""
    body = entry["entry"].body()
    meta_bytes = _tier1_meta_bytes(entry["entry"])
    # ``read_tier1_body`` now parses real close_raw/high_raw values (Close/
    # High) alongside close_adj (Adj Close) -- fixed 2026-09-15; this used to
    # force both to NaN here, which was itself part of the defect (see
    # ``price_download_sources``'s module docstring).
    frame = sources.read_tier1_body(body)
    frame = _stringify_dates(frame)
    retrieved_at = entry["fetched_at"]
    meta_stamp = entry["entry"].meta.get("fetched_at")
    try:
        stamp = pd.Timestamp(meta_stamp) if isinstance(meta_stamp, str) else pd.NaT
    except (ValueError, TypeError, OverflowError):
        stamp = pd.NaT
    if pd.isna(stamp):
        raise data_fail("CONTRACT_MISMATCH",
                        "Tier-1 retrieval has no readable fetched_at; "
                        "bar finality cannot be established")
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    final = frame["date"] <= _last_final_bar_date(stamp)
    entry["unfinal_bars"] = int((~final).sum())
    frame = frame[final]
    combined = body + b"\x00" + meta_bytes
    return frame, combined, retrieved_at


_OVERLAP_COLUMNS = ("close_adj", "close_raw", "high_raw")


def _column_overlap(px_values: pd.Series, tier1_values: pd.Series) -> dict:
    """Row-aligned, already-merged, already-dropna'd pair of series for one
    column: count of dates where they differ (more than float noise, an
    epsilon well under the 2e-6 relative float-representation slack measured
    on real data) and the max relative difference, magnitudes only -- never
    the values themselves (see the module's real-data dry-run notes).
    """
    diff = (px_values - tier1_values).abs()
    denom = px_values.abs().where(px_values.abs() > 0, tier1_values.abs())
    denom = denom.where(denom > 0, 1.0)
    relative = diff / denom
    differing = relative > 1e-9
    return {"differing_dates": int(differing.sum()),
           "max_relative_diff": float(relative.max()) if len(relative) else 0.0}


def _overlap_disagreement(px_entry: dict, tier1_entry: dict) -> dict:
    """Per-column disagreement between the px series and the LATEST Tier-1
    retrieval, for the dry-run report: for each of close_adj/close_raw/
    high_raw, the count of differing dates and the max relative difference
    (2026-09-15 fix -- the prior version only ever compared close_adj, and
    did so against a Tier-1 frame whose close_raw/high_raw were always NaN,
    so ``overlapping_tickers_with_disagreement`` silently reported 0 for
    columns it never actually compared).

    Both frames are re-dated through :func:`_stringify_dates` before the
    merge, the same normalization every stored row goes through: real Tier-1
    bodies carry a tz-aware midnight (``yfinance``'s own exchange-local
    timestamp), and ``read_tier1_body``'s ``utc=True`` conversion shifts that
    to a non-midnight UTC time-of-day (e.g. ``05:00:00`` for EST) that never
    equals px's plain calendar date on a raw ``date``-column merge -- a merge
    on the un-normalized columns silently finds ZERO overlapping dates for
    every ticker (caught on the real-data dry run, 2026-09-15: every column
    reported 0/0 across 2,814 overlapping tickers, which is what a broken
    join looks like, not what "the fix worked" looks like).
    """
    px_frame = _stringify_dates(sources.read_legacy_px_csv(px_entry["path"]))
    tier1_frame = _stringify_dates(sources.read_tier1_body(tier1_entry["entry"].body()))
    out = {}
    for column in _OVERLAP_COLUMNS:
        left = px_frame[["date", column]].dropna()
        right = tier1_frame[["date", column]].dropna()
        merged = left.merge(right, on="date", suffixes=("_px", "_tier1"))
        if merged.empty:
            out[column] = {"differing_dates": 0, "max_relative_diff": 0.0}
            continue
        out[column] = _column_overlap(merged[f"{column}_px"], merged[f"{column}_tier1"])
    return out


# --------------------------------------------------------------------------
# reading a ticker's current stored rows straight off its fragment object
# (no snapshot resolution needed: price_history's own version chain is
# independent of any snapshot -- see the module docstring)
# --------------------------------------------------------------------------


def _read_fragment_rows(store: ArtifactStore, record) -> pd.DataFrame:
    columns = [c for c in FRAGMENT_COLUMNS if c != "ticker"]
    if record is None:
        return pd.DataFrame(columns=columns)
    path = objects.verify_object_path(store, record.object_ref)
    table = pq.read_table(path, columns=list(FRAGMENT_COLUMNS))
    if table.num_rows == 0:
        return pd.DataFrame(columns=columns)
    return table.to_pandas().drop(columns=["ticker"])


def _has_live_rows(rows: pd.DataFrame) -> bool:
    """True iff ``rows`` has at least one date whose latest version is not
    tombstoned -- a stored fragment may still hold tombstones written before
    ``diff_retrieval`` started refusing omissions instead (issue #719), so a
    non-empty frame is not by itself a usable ticker."""
    return bool(len(rows)) and bool((~price_history.latest_state(rows)["deleted"].astype(bool)).any())


def _write_ticker_fragment(store: ArtifactStore, ticker: str, rows: pd.DataFrame, *,
                           request_hash: str):
    ordered = rows.sort_values(["date", "retrieved_at"]).reset_index(drop=True).copy()
    ordered.insert(0, "ticker", ticker)
    table = pa.Table.from_pandas(ordered[list(FRAGMENT_COLUMNS)], schema=_ARROW_SCHEMA,
                                 preserve_index=False)
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf)
    raw = buf.getvalue().to_pybytes()
    ref = store.publish_bytes(raw, schema_ref=objects.PARQUET_FRAGMENT_SCHEMA_REF)
    object_ref = ObjectRef(kind="parquet_fragment", object_id=ref.artifact_id,
                           content_hash=ref.content_hash, byte_size=ref.byte_size)
    inspection = objects.inspect_fragment(store, object_ref, PRICE_HISTORY_CONTRACT,
                                          _PRICE_HISTORY_CONTRACT_REF, ticker)
    return manifests.fragment_record(inspection, _PRICE_HISTORY_CONTRACT_REF, input_receipt_refs=(),
                                     import_request_hash=request_hash)


# --------------------------------------------------------------------------
# capture log (data_price_captures, schema v7) -- read prior attempts across
# every past receipt; new attempts are staged in memory and inserted only
# inside the generation commit's own transaction (record_references), since
# schema v7's own trigger requires the referencing receipt to already be
# 'committed'.
# --------------------------------------------------------------------------


def _prior_attempts(conn: sqlite3.Connection, ticker: str) -> list[dict]:
    """Every past capture attempt for ``ticker``, scoped to the CURRENT
    ``PRICE_HISTORY_CONTRACT.contract_id`` (schema v9 ``contract_id`` column,
    2026-09-15). A contract bump therefore starts every ticker's no-op/
    anti-backdating history fresh: without this scope, a fixed parser could
    never recapture a ticker whose retrieval bytes (and so ``source_hash``)
    are unchanged from an earlier, wrongly-parsed contract version -- exactly
    the defect that motivated the bump (see ``price_history_table.py``'s
    module docstring).
    """
    rows = conn.execute(
        "SELECT source_hash, retrieved_at, outcome FROM data_price_captures WHERE ticker = ? "
        "AND contract_id = ? ORDER BY created_at",
        (ticker, PRICE_HISTORY_CONTRACT.contract_id)).fetchall()
    return [{"source_hash": r["source_hash"], "retrieved_at": r["retrieved_at"],
            "outcome": r["outcome"]} for r in rows]


def _capture_id(ticker: str, source_hash: str, retrieved_at: str) -> str:
    """Deterministic, stable ``capture_id`` embedded in a price_history row on
    an ``added`` outcome -- a function of the retrieval's own identity only
    (never ``created_at``/wall-clock), so a row's provenance stamp never
    depends on which run happened to add it.
    """
    return "capture_" + content_hash(
        {"ticker": ticker, "source_hash": source_hash, "retrieved_at": retrieved_at}
    ).removeprefix("sha256:")[:32]


def _audit_capture_id(receipt_id: str, capture_id: str, outcome: str) -> str:
    """The ``data_price_captures`` primary key -- distinct from the row-level
    ``capture_id`` above so that a *repeated* attempt at the same retrieval
    (a later run's ``duplicate_source_hash``/``refused_backdate`` no-op) never
    collides with an earlier run's audit row for the same retrieval: it is
    scoped to the actually-assigned ``receipt_id`` of the commit that logs it,
    which is unique per commit (``_commit_generation``'s ``request_hash``
    always embeds the base snapshot the run started from, which advances
    every time the scope's head moves).
    """
    return "capture_" + content_hash(
        {"receipt_id": receipt_id, "capture_id": capture_id, "outcome": outcome}
    ).removeprefix("sha256:")[:32]


def _attempt(capture_id: str, ticker: str, source_kind: str, source_hash: str, retrieved_at: str,
            outcome: str, rows_added: int, rows_tombstoned: int, created_at: str) -> dict:
    return {"capture_id": capture_id, "ticker": ticker, "source_kind": source_kind,
           "source_hash": source_hash, "retrieved_at": retrieved_at, "outcome": outcome,
           "rows_added": rows_added, "rows_tombstoned": rows_tombstoned, "created_at": created_at}


# --------------------------------------------------------------------------
# one ticker's whole capture run: every not-yet-captured entry, in order
# --------------------------------------------------------------------------


@dataclass
class _TickerOutcome:
    results: list
    attempts: list
    stored: pd.DataFrame
    changed: bool


def _parse_and_order_entries(ticker: str, entries: list[tuple[str, dict]],
                             results: list[dict]) -> list[dict]:
    """Parse every entry up front and sort ascending by ``(retrieved_at,
    source_hash)`` -- only after parsing does a retrieved_at exist to sort
    by, which is what makes ``_capture_ticker``'s single-pass, ascending-
    order processing loop possible. A malformed source (e.g. a zero-byte px
    csv, real-data dry-run 2026-09-14) appends its own ``error`` result to
    ``results`` in place and is otherwise skipped -- never a reason to abort
    the whole ticker or run.
    """
    parsed: list[dict] = []
    for source_kind, entry in entries:
        try:
            if source_kind == "legacy_px_csv":
                frame, raw, retrieved_at = _parse_px(entry)
            elif source_kind == "legacy_gspc_csv":
                frame, raw, retrieved_at = _parse_gspc(entry)
            else:
                frame, raw, retrieved_at = _parse_tier1(entry)
        except Exception as exc:  # noqa: BLE001 -- see the docstring above.
            results.append({"ticker": ticker, "outcome": "error",
                           "error": getattr(exc, "code", type(exc).__name__)})
            continue
        source_hash = hashlib.sha256(raw).hexdigest()
        parsed.append({"source_kind": source_kind, "frame": frame, "raw": raw,
                       "retrieved_at": retrieved_at, "source_hash": source_hash})
    parsed.sort(key=lambda item: (item["retrieved_at"], item["source_hash"]))
    return parsed


def _capture_ticker(conn: sqlite3.Connection, ticker: str, entries: list[tuple[str, dict]], *,
                    stored: pd.DataFrame, created_at: str) -> _TickerOutcome:
    """Capture EVERY entry (px, undated Tier-1, every dated Tier-1) as its
    OWN retrieval, in ascending ``retrieved_at`` order (ties on the retrieved
    body's own sha256, see :func:`_parse_and_order_entries`), with
    anti-backdating across all of them together -- never
    px-precedence-at-capture-time (SEND-BACK 2026-09-14: "Legacy px
    precedence is a READ rule, not a capture rule" -- there is no
    source_kind-specific rule on the v2 read side either, per the user's
    2026-09-14 decision; ``price_history.resolve_pool`` picks the single
    latest-at-or-before-cutoff retrieval of ANY source).

    ``duplicate_source_hash`` means the SAME retrieval only -- matching
    ``source_hash`` AND matching ``retrieved_at`` (e.g. re-running a capture
    against an unchanged cache entry) -- kept idempotent: no new rows, no
    change to stored state. A retrieval whose bytes match an OLDER, different
    ``retrieved_at`` (a legitimate reversion) is never a duplicate: it is
    diffed via :func:`price_history.diff_retrieval` against the ticker's
    CURRENT latest stored state (2026-09-15 fix; see module docstring).
    """
    run_log = _prior_attempts(conn, ticker)
    results: list[dict] = []
    attempts: list[dict] = []
    changed = False

    def _record(attempt: dict) -> None:
        run_log.append(attempt)
        attempts.append(attempt)

    parsed = _parse_and_order_entries(ticker, entries, results)

    for item in parsed:
        source_kind, frame, raw = item["source_kind"], item["frame"], item["raw"]
        retrieved_at, source_hash = item["retrieved_at"], item["source_hash"]
        capture_id = _capture_id(ticker, source_hash, retrieved_at)
        if any(a["source_hash"] == source_hash and a["retrieved_at"] == retrieved_at
               and a["outcome"] in _SUCCESS_OUTCOMES for a in run_log):
            _record(_attempt(capture_id, ticker, source_kind, source_hash, retrieved_at,
                             "duplicate_source_hash", 0, 0, created_at))
            results.append({"ticker": ticker, "outcome": "duplicate_source_hash", "rows_added": 0,
                           "rows_tombstoned": 0})
            continue
        successful_ats = [a["retrieved_at"] for a in run_log if a["outcome"] in _SUCCESS_OUTCOMES]
        try:
            price_history.check_not_backdated(successful_ats, retrieved_at)
        except DataError:
            _record(_attempt(capture_id, ticker, source_kind, source_hash, retrieved_at,
                             "refused_backdate", 0, 0, created_at))
            results.append({"ticker": ticker, "outcome": "error", "error": "INPUT_CHANGED"})
            continue
        try:
            new_rows = price_history.diff_retrieval(
                stored, frame, retrieved_at=retrieved_at, source_kind=source_kind,
                source_hash=source_hash, capture_id=capture_id)
        except DataError as exc:
            _record(_attempt(capture_id, ticker, source_kind, source_hash, retrieved_at,
                             "refused_partial", 0, 0, created_at))
            result = {"ticker": ticker, "outcome": "error",
                      "error": getattr(exc, "code", type(exc).__name__)}
            details = dict(getattr(exc.problem, "details", None) or {})
            if details:
                result["details"] = details
            results.append(result)
            continue
        if new_rows.empty:
            _record(_attempt(capture_id, ticker, source_kind, source_hash, retrieved_at,
                             "no_change", 0, 0, created_at))
            results.append({"ticker": ticker, "outcome": "no_change", "rows_added": 0,
                           "rows_tombstoned": 0})
            continue
        added = int((~new_rows["deleted"]).sum())
        tombstoned = int(new_rows["deleted"].sum())
        stored = pd.concat([stored, new_rows], ignore_index=True)
        changed = True
        _record(_attempt(capture_id, ticker, source_kind, source_hash, retrieved_at, "added",
                         added, tombstoned, created_at))
        results.append({"ticker": ticker, "outcome": "added", "rows_added": added,
                        "rows_tombstoned": tombstoned,
                        "estimated_compressed_bytes": len(raw)})
    return _TickerOutcome(results=results, attempts=attempts, stored=stored, changed=changed)


# --------------------------------------------------------------------------
# generation commit: reuse the other tables' dataset versions unchanged,
# add price_history's fresh one, copy the reference-input pins forward
# --------------------------------------------------------------------------


def _copy_reference_inputs(conn: sqlite3.Connection, *, old_receipt_id: str, new_receipt_id: str) -> None:
    inputs = reference_catalog.reference_inputs_for_receipt(conn, receipt_id=old_receipt_id)
    reference_catalog.insert_reference_inputs(conn, new_receipt_id, inputs)


def _insert_price_captures(conn: sqlite3.Connection, receipt_id: str, attempts: list[dict]) -> None:
    for a in attempts:
        audit_id = _audit_capture_id(receipt_id, a["capture_id"], a["outcome"])
        conn.execute(
            "INSERT INTO data_price_captures (capture_id, receipt_id, ticker, source_kind, "
            "source_hash, retrieved_at, outcome, rows_added, rows_tombstoned, created_at, "
            "contract_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (audit_id, receipt_id, a["ticker"], a["source_kind"], a["source_hash"],
             a["retrieved_at"], a["outcome"], a["rows_added"], a["rows_tombstoned"],
             a["created_at"], PRICE_HISTORY_CONTRACT.contract_id))


def _commit_generation(conn: sqlite3.Connection, store: ArtifactStore, scope: str, *,
                       prior_manifest, updated_records: dict, attempts: list[dict],
                       clock: Clock, expected_snapshot_id: str | None = None):
    """Commit captured fragments against the fenced head and preserve its references."""
    head = _check_expected_head(conn, scope, expected_snapshot_id)
    if head is None:
        raise fail("SNAPSHOT_NOT_READY",
                  "scope has no existing head snapshot to add price_history to",
                  details={"scope": scope})
    old_snapshot_id, old_generation = head["snapshot_id"], head["generation"]
    old_receipt_id = reference_catalog.committed_receipt_for_snapshot(
        conn, scope=scope, snapshot_id=old_snapshot_id)
    if old_receipt_id is None:
        raise fail("SNAPSHOT_NOT_READY", "scope's head snapshot has no committed import receipt",
                  details={"scope": scope, "snapshot_id": old_snapshot_id})

    repository = Repository(conn, store)
    resolved = repository.resolve_full(old_snapshot_id)

    ph_records = tuple(sorted(updated_records.values(), key=lambda r: r.partition_key))
    ph_parent = prior_manifest.dataset_version_ref.dataset_version_id if prior_manifest else None
    ph_manifest = manifests.dataset_manifest(
        _PRICE_HISTORY_CONTRACT_REF, ph_records, knowledge_mode="reconstructed",
        coverage_receipt_refs=(), availability_evidence_refs=(),
        parent_dataset_version_id=ph_parent)

    table_manifests = {name: m for name, m in resolved.table_manifests.items()
                       if name != PRICE_HISTORY_TABLE_NAME}
    table_manifests[PRICE_HISTORY_TABLE_NAME] = ph_manifest
    new_snapshot = manifests.snapshot_ref(
        table_manifests, calendar_version=resolved.snapshot.calendar_version,
        source_priority_version=resolved.snapshot.source_priority_version,
        finality_receipt_refs=resolved.snapshot.finality_receipt_refs,
        parent_snapshot_id=old_snapshot_id)

    other_records = tuple(r for r in resolved.records
                          if r.table_contract_ref.contract_id != PRICE_HISTORY_CONTRACT.contract_id)
    all_records = other_records + ph_records
    contracts = {c.contract_id: c for c in resolved.contracts}
    contracts[PRICE_HISTORY_CONTRACT.contract_id] = PRICE_HISTORY_CONTRACT
    all_objects = tuple({r.object_ref.object_id: r.object_ref for r in all_records}.values())

    request_hash = content_hash(
        {"kind": "price_history_generation", "scope": scope, "base_snapshot_id": old_snapshot_id,
         "price_history_dataset_version_id": ph_manifest.dataset_version_ref.dataset_version_id,
         "result_manifest_hash": new_snapshot.manifest_hash})
    receipt_id = "receipt_ph_" + request_hash.removeprefix("sha256:")[:32]
    # SEND-BACK 2026-09-14 item 4: this commit's OWN honest identity, never
    # borrowed from ``old_receipt`` -- see the module docstring's "Honest
    # attempt identity" section for why ``data_import_receipts.attempt_id``/
    # ``fence`` can accept this (no FK, unlike ``attempts.attempt_id``).
    attempt_id = "attempt_ph_" + content_hash(
        {"kind": "price_history_generation_attempt", "receipt_id": receipt_id}
    ).removeprefix("sha256:")[:32]
    fence = 1

    def _record_references(c: sqlite3.Connection, rid: str) -> None:
        _copy_reference_inputs(c, old_receipt_id=old_receipt_id, new_receipt_id=rid)
        _insert_price_captures(c, rid, attempts)
        record_price_history_lineage(c, receipt_id=rid, base_receipt_id=old_receipt_id)

    return data_catalog.commit_snapshot(
        conn, scope=scope, request_hash=request_hash, contracts=tuple(contracts.values()),
        objects=all_objects, records=all_records, manifests=tuple(table_manifests.values()),
        snapshot=new_snapshot, expected_head_snapshot_id=old_snapshot_id,
        expected_head_generation=old_generation, receipt_id=receipt_id,
        attempt_id=attempt_id, fence=fence,
        fence_check=lambda c: None, clock=clock, store=store,
        record_references=_record_references, audit_partitions=False)


# --------------------------------------------------------------------------
# capture — the ops-CLI-facing orchestrator
# --------------------------------------------------------------------------


def capture(conn: sqlite3.Connection, store: ArtifactStore, source_root: Path, *, scope: str,
           root: Path, dry_run: bool = False, clock: Clock | None = None,
           required_tickers: Iterable[str] = (), expected_snapshot_id: str | None = None) -> dict:
    """Read the legacy sources (read-only), capture EVERY not-yet-captured
    retrieval per ticker as its own row-version event -- the px file (if any),
    the ``gspc_daily.csv`` regime file for ``REGIME_TICKER`` (if present; a
    discovered ``^GSPC`` Tier-1 retrieval supersedes it; with none the CSV
    frame is left-extended from the prior stored history, see
    :func:`_capture_outcome`) AND every dated/undated Tier-1 ``history``
    entry, merged into one
    ascending-``retrieved_at`` order (px precedence is a read-time policy,
    never a capture-time exclusion -- see the module docstring) -- and,
    unless ``dry_run``, commit one new snapshot generation under ``scope``
    carrying every other table's dataset version forward unchanged alongside
    price_history's fresh one. Never touches ``source_root``'s bytes.
    ``required_tickers`` refuse ``SOURCE_NOT_FOUND``, before writing any
    fragment, when neither the source (with at least one live (non-tombstoned)
    row) nor the prior dataset version holds them.
    ``expected_snapshot_id`` optionally fences the scope's head both before
    source processing and before generation commit; a changed head refuses
    ``INPUT_CHANGED`` without adopting an unrelated base.

    ``root`` (SEND-BACK 2026-09-14 item 4) is the operations root holding
    ``supervisor.lock`` -- held for the whole run, exactly as
    ``engine.v2.ops.ledger_history_import.import_history`` holds it, refusing
    ``RESOURCE_UNAVAILABLE`` typed if a running supervisor already owns this
    catalog rather than racing it. See the module docstring's "Honest attempt
    identity" section for what this buys (and does not buy) beyond the
    lock itself.
    """
    lock = SupervisorLock(Path(root) / "supervisor.lock")
    if not lock.acquire():
        raise fail("RESOURCE_UNAVAILABLE", "a running supervisor holds this catalog",
                   details={"resource": "supervisor.lock"})
    try:
        _check_expected_head(conn, scope, expected_snapshot_id)
        return _capture(conn, store, source_root, scope=scope, dry_run=dry_run, clock=clock,
                        required_tickers=required_tickers, expected_snapshot_id=expected_snapshot_id)
    finally:
        lock.release()


def _check_expected_head(conn, scope: str, expected_snapshot_id: str | None):
    """Read the current head and refuse an explicitly mismatched snapshot."""
    head = conn.execute("SELECT snapshot_id, generation FROM data_snapshot_heads WHERE scope = ?",
                        (scope,)).fetchone()
    if expected_snapshot_id is not None and (
            head is None or head["snapshot_id"] != expected_snapshot_id):
        raise fail("INPUT_CHANGED", "the shadow snapshot head moved since it was verified")
    return head


def _usable_tickers(required_tickers: frozenset[str], listed: list[str],
                    prior_by_ticker: dict, store: ArtifactStore,
                    stored_by_ticker: dict) -> set[str]:
    """The required tickers with at least one live row either in this run's
    captured state or in the prior dataset version."""
    if not required_tickers:
        return set()
    usable = {t for t in required_tickers & set(listed) if _has_live_rows(stored_by_ticker[t])}
    for ticker in required_tickers - set(listed):
        record = prior_by_ticker.get(ticker)
        if record is not None and _has_live_rows(_read_fragment_rows(store, record)):
            usable.add(ticker)
    return usable


def _log_unfinal(tier1: dict) -> None:
    """Aggregate stderr summary of Tier-1 bars omitted as unfinished sessions (#1491)."""
    omitted = {t: sum(e.get("unfinal_bars", 0) for e in items) for t, items in tier1.items()}
    if sum(omitted.values()):
        print(f"[price-history] omitted {sum(omitted.values())} unfinished-session bars from "
              f"Tier-1 retrievals of {sum(1 for n in omitted.values() if n)} tickers", file=sys.stderr)


def _capture(conn: sqlite3.Connection, store: ArtifactStore, source_root: Path, *, scope: str,
            dry_run: bool, clock: Clock | None, required_tickers: Iterable[str],
            expected_snapshot_id: str | None = None) -> dict:
    """Read rooted price sources, check required history, and capture one generation."""
    required = frozenset(required_tickers)
    clock = clock or SystemClock()
    source_root = Path(source_root)
    px = _px_retrievals(source_root)
    gspc = _gspc_retrievals(source_root)
    tier1 = _tier1_retrievals(source_root)
    tickers = sorted(set(px) | set(gspc) | set(tier1))
    created_at = clock.now().isoformat()

    repository = Repository(conn, store)
    prior_manifest, prior_records = repository.latest_dataset_version(PRICE_HISTORY_CONTRACT.contract_id)
    prior_by_ticker = {r.partition_key: r for r in prior_records}
    updated_records = dict(prior_by_ticker)

    results: list[dict] = []
    all_attempts: list[dict] = []
    disagreements: dict[str, dict] = {}

    def _capture_outcome(ticker: str) -> _TickerOutcome:
        # gspc/Tier-1 reconciliation (gate round 7 #1333, see _parse_gspc):
        # the refresher caches its own full ``period=max`` fetch, which
        # ``_tier1_retrievals`` discovers for ``^GSPC``. A Tier-1 entry
        # supersedes the CSV (the same fetch, a superset of its 2006+ cut),
        # so the CSV is not added as a retrieval; with none the CSV is the
        # only source and carries ``prior_live`` to left-extend it out of
        # the prior stored history, so a healthy refresh is never refused
        # as a partial retrieval.
        stored = _read_fragment_rows(store, prior_by_ticker.get(ticker))
        entries: list[tuple[str, dict]] = []
        if ticker in px:
            entries.append(("legacy_px_csv", px[ticker]))
        if ticker in gspc and not tier1.get(ticker):
            entries.append(("legacy_gspc_csv",
                            {**gspc[ticker], "prior_live": _live_prior_rows(stored)}))
        entries.extend(("tier1_fetch", e) for e in tier1.get(ticker, []))
        return _capture_ticker(conn, ticker, entries, stored=stored, created_at=created_at)

    precomputed = {t: _capture_outcome(t) for t in tickers if t in required}
    stored_by_ticker: dict[str, pd.DataFrame] = {t: o.stored for t, o in precomputed.items()}
    usable = _usable_tickers(required, tickers, prior_by_ticker, store, stored_by_ticker)
    missing = sorted(required - usable)
    if missing:
        raise fail("SOURCE_NOT_FOUND", "price_history source lacks a usable required ticker",
                   details={"tickers": missing})

    for ticker in tickers:
        outcome = precomputed.pop(ticker, None)
        if outcome is None:
            outcome = _capture_outcome(ticker)
        results.extend(outcome.results)
        all_attempts.extend(outcome.attempts)
        if outcome.changed and not dry_run:
            request_hash = content_hash(
                {"kind": "price_history_fragment", "ticker": ticker, "created_at": created_at})
            updated_records[ticker] = _write_ticker_fragment(
                store, ticker, outcome.stored, request_hash=request_hash)
        if ticker in px and ticker in tier1:
            try:
                disagreements[ticker] = _overlap_disagreement(px[ticker], tier1[ticker][-1])
            except Exception:  # noqa: BLE001 -- best-effort reporting only.
                pass
    _log_unfinal(tier1)

    report = _summarize(results, disagreements, dry_run=dry_run)
    if dry_run:
        return report
    receipt = _commit_generation(conn, store, scope, prior_manifest=prior_manifest,
                                 updated_records=updated_records, attempts=all_attempts, clock=clock,
                                 expected_snapshot_id=expected_snapshot_id)
    report["receipt_id"] = receipt.receipt_id
    report["result_snapshot_id"] = receipt.resulting_head_snapshot_id
    return report


def _aggregate_overlap(disagreements: dict) -> dict:
    """Per-column totals across every overlapping ticker: differing-date
    count summed, max relative difference taken as the max of maxes --
    magnitudes only, never a price value (2026-09-15 fix, see
    :func:`_overlap_disagreement`)."""
    out = {}
    for column in _OVERLAP_COLUMNS:
        per_ticker = [v[column] for v in disagreements.values()]
        out[column] = {
            "differing_dates": sum(p["differing_dates"] for p in per_ticker),
            "max_relative_diff": max((p["max_relative_diff"] for p in per_ticker), default=0.0),
        }
    return out


def _summarize(results: list[dict], disagreements: dict, *, dry_run: bool) -> dict:
    by_outcome: dict[str, int] = {}
    tickers_seen = set()
    failed_tickers = set()
    rows_added = rows_tombstoned = estimated_bytes = 0
    failures: list[dict] = []
    for r in results:
        by_outcome[r["outcome"]] = by_outcome.get(r["outcome"], 0) + 1
        tickers_seen.add(r["ticker"])
        rows_added += r.get("rows_added", 0)
        rows_tombstoned += r.get("rows_tombstoned", 0)
        estimated_bytes += r.get("estimated_compressed_bytes", 0)
        if r["outcome"] == "error":
            failed_tickers.add(r["ticker"])
            failure = {"ticker": r["ticker"], "error": r.get("error")}
            if r.get("details"):
                failure["details"] = r["details"]
            failures.append(failure)
    failures.sort(key=lambda failure: failure["ticker"])
    return {"schema_version": "price_history_capture_report.v1.0", "dry_run": dry_run,
           "tickers_seen": len(tickers_seen), "by_outcome": by_outcome, "rows_added": rows_added,
           "rows_tombstoned": rows_tombstoned, "estimated_compressed_bytes": estimated_bytes,
           "failed_tickers": len(failed_tickers), "failures": failures,
           "overlapping_tickers": len(disagreements),
           "overlap_by_column": _aggregate_overlap(disagreements)}
