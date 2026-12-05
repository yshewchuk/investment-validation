# `engine/v2/data`

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for this component's contracts,
inputs/outputs, dependencies and invariants.

## Ownership

Implements the **Ingestion — fetch receipts, normalization, coverage, finality, source revisions** row of the §4 owner table of
[system rearchitecture](../../../guides/system_rearchitecture.md), at layer
**1** of §4.1.

Replaces (§4.4): `data/sources/`, `data/normalize/`, `data/pulls/`, `store.py`, `fetch.py`, `throttle.py`, `finality.py`, `rebuild.py`, `calendar sourcing from calendar.py`.

## Responsibilities

- Fetch receipts and raw object retention.
- Normalization into versioned datasets with declared contracts.
- Coverage watermarks, finality and source revisions.
- Atomic snapshot commit, per §5.5.

## Non-responsibilities

- **Compute a trading verdict** — `engine/v2/scoring` does it instead.
- **Change a champion** — `engine/v2/models/training` does it instead.

`_bounded_catalog` is an internal scalar-only pre-transfer prerequisite, not a
public factory or snapshot verifier.
`_bounded_catalog_transfer` consumes those probes in the same borrowed read
transaction, then caps decoded UTF-8 TEXT before strict native JSON decoding.
Its ordered column maps are private intermediate payloads, not authenticated
snapshots; native identity reconstruction and bounded factory admission are
separate steps. Neither helper opens objects or provides source coverage.

## Public interface

The names other packages may import. Everything else is internal regardless of
underscore convention, and an import of a name absent from this list fails
`checks/package_readmes.py`.

`query.ScanPopulation` and `query.plan_scan_population(...)` expose the shared
membership-bound planner. `Repository.scan_population_bound(...)` returns the
candidate-row bound for one pinned snapshot and selection without opening bytes.
`Repository.pins_snapshots` (read-only property) reports whether the instance was opened with `pin_snapshots=True`. With `pin_snapshots=True`, scan and bound planning share the partition index;
all fragment key bounds are validated before that index is first cached.
`query.decode_predicates(key_filter)` shares strict predicate decoding between
the planner and indexed selection, including duplicate-column refusal.
`query.fragment_key_bounds(record, contract)` validates full-key metadata before
pruning on every planning path and returns comparable endpoints, or `None` for
unknown/null-bearing ranges. Stored unpadded low-year timestamp bounds are accepted only
when the shared formatter exactly reproduces their spelling; stored identities stay unchanged.
`query.parse_time_bound(value)` parses a date or
timestamp to a naive UTC datetime, refusing `CONTRACT_MISMATCH` on invalid input.

| Module | Names |
|---|---|
| `bounded_snapshot` | `open_bounded_snapshot`, `BoundedSnapshot` — factory-owned bounded catalog admission, detached metadata getters and selected-table native scan/population-bound within a context lifetime; mandatory object cap, one active iterator, no production caller. |
| `confirmed_event_metadata` | `classify_metadata` — pure tuple of native per-row confirmation reasons; validates supplied metadata without sorting, collapsing, prices, source admission or population eligibility. |
| `iv_crush` | `build_rows`, `MAX_GAP_DAYS` — pure bounded single-ticker signed IV30 targets with pre/post anchors, next-day modeled availability, explicit skips and input hashes. No source verification, store access or experiment admission. |
| `iv_crush_table` | `IV_CRUSH_CONTRACT`, `IV_CRUSH_TABLE_NAME` — native `iv_crush_targets.v2` definition; explicit skipped rows and caller-declared source identity, with no publication/finality claim. |
| `massive_daily` | `CONTRACT`, `TABLE`, `NORMALIZER`, `normalize_rows`, `build_candidate` — strict explicit-basis daily OHLCV reconstruction from verified pinned pages; native immutable fragment/manifest construction, with atomic publication owned by ops. |
| `massive_actions` | `CONTRACTS`, `NORMALIZER`, `normalize_rows` — provider-reported split/dividend reconstruction with original page provenance. |
| `massive_refresh` | `build_candidate` — bounded parent-bound interval replacement, preserving unrelated native membership. |
| `documents` | `loads_document`, `decode_document`, `reject_duplicate_keys` — strict decoding of `engine.v2.contracts.data` documents, beyond what `engine.v2.foundation.typed` can express from annotations alone. A `TimeInterval`/`FragmentRecord` time bound accepts three mutually exclusive kinds — date, offset-required RFC 3339 timestamp, or the offset-less `naive_timestamp` `time_formats` recognizes — and refuses a mix of kinds or an out-of-order pair. |
| `time_formats` | `NAIVE_TIMESTAMP_FORMAT`, `NAIVE_TIMESTAMP_RE`, `format_naive_timestamp`, `is_naive_timestamp` — the one offset-less timestamp wire form (`objects.py` writes it for a legacy `datetime64[ns]`/`datetime64[us]` observation column with no UTC offset to trust; `documents.py` recognizes it back) so the two cannot drift apart. Stdlib only. |
| `manifests` | `table_contract_hash` — a `TableContract`'s `definition_hash` (phase-2 guide §5.1). `fragment_record`, `fragment_ref`, `dataset_manifest`, `snapshot_ref` — build a `FragmentRecord`/`DatasetManifest`/`SnapshotRef` with content-derived `frag_`/`dsv_`/`snap_` ids and a separate `manifest_hash` that additionally covers provenance/parent/evidence (phase-2 guide §5.2). `verify_fragment_record`, `verify_dataset_manifest`, `verify_snapshot_ref` — recompute every identity field and raise `MANIFEST_CORRUPT` on any mismatch. `fragment_identity_payload`, `dataset_version_identity_payload`, `snapshot_identity_payload` — the canonical pre-hash payload each id is derived from, exported for their own permutation tests (mirrors `objects.logical_partition_hash`). |
| `legacy_adapter` | `legacy_table_schemas`, `legacy_panel_columns`, `legacy_tier4_columns`, `legacy_tier4_key_columns`, `legacy_source_priority`, `read_legacy_part`, `coerce_legacy`, `materialize`, and the reference-input path accessors `legacy_calendar_path`, `legacy_registry_path`, `legacy_structures_path`, `legacy_models_dir`, `legacy_tier4_serving_dir`, `legacy_chooser_pool_path`, `legacy_snapshot_path`, `legacy_data_dir` (each relative to `engine.paths.ROOT`) — this is the package's ONLY module importing legacy code (phase-2 guide §4); every other name in the package reaches a legacy fact only through these thin accessors, never a legacy `engine.*` symbol directly. `materialize(repository, store, request, dest_root)` (P2-6, §9.1) writes one `LegacyMaterializationRequest`'s private, read-only legacy file layout and validates every file before locking it down (rewritten parts and single files are compared row-for-row through bounded pyarrow batches, curated tables also pass `coerce_legacy`, byte-copied files are re-opened with `read_legacy_part`) — the package's only other legacy-touching operation besides the mapping build. |
| `legacy_mapping` | `build_legacy_mapping`, `LegacyMappingError` — the versioned `legacy_table_mapping.v2.0` document, its major bump matching the breaking `TableContract` v2.0 it embeds — mapping the six Tier-2 tables, the feature panel, and Tier-4 forecasts to `TableContract`s, plus the separately pinned (non-queryable) legacy `SNAPSHOT` compatibility metadata. Legacy-free: every legacy fact it needs comes from `legacy_adapter`'s thin accessors. Its reviewed per-column facts live in `legacy_annotations.json` beside it. |
| `legacy_materialization` | `build_materialization_request`, `read_plan_complete`, `materialize_tree`, `LEGACY_SCORE_READ_PLAN_V1`, `format_pinned_ref`, `parse_pinned_ref`, `scanned_batches`, `materialized_batches` — legacy-free snapshot-to-legacy materialization planning and writing (P2-6, §9.1-§9.2): turns a pinned `SnapshotRef` plus a score scope into a `LegacyMaterializationRequest` (one bounded `DataQuery` per legacy-read table, every registry/model/calendar input a verified `"path::content_hash"` pinned ref), then writes the private tree `legacy_adapter.materialize` validates and locks down. `scanned_batches` and `materialized_batches` are the bounded (8,192-row) batch sources its post-write row validation compares. |
| `reference_inputs` | `LEGACY_REFERENCE_INPUTS_V1`, `DATA_DIR`, `LEGACY_SNAPSHOT_PATH`, `TIER4_SERVING_DIR`, `kind_for_path`, `resolve_reference_files`, `manifest_pins`, `publish_reference_inputs` — the separately pinned compatibility inputs of guide §14 (calendar CSV, model registry, structure champions, champion artifacts, Tier-4 serving caches for the imported panel hash, chooser analog pool, legacy SNAPSHOT), every path taken from a `legacy_adapter` accessor. `resolve_reference_files` enumerates them for `import_snapshot.plan_import` (refusing `INPUT_CHANGED` for a missing file, `CONTRACT_MISMATCH` for a bad registry/artifact, `TIER4_CACHE_STALE` for a champion Tier-4 model with no cache); `publish_reference_inputs` publishes them for the import coordinator. Its docstring carries the write survey of the legacy scoring path. |
| `reference_catalog` | `ReferenceInput`, `REFERENCE_KINDS`, `CALENDAR_KIND`, `LEGACY_SNAPSHOT_KIND`, `REFERENCE_OBJECT_KIND`, `insert_reference_inputs`, `reference_inputs_for_snapshot`, `pinned_materialization_refs` — `data_import_reference_inputs` (schema v5) rows, one per pinned reference file per import receipt, never part of snapshot identity. Snapshot planning reads the newest committed receipt's rows for the pinned snapshot (`SNAPSHOT_NOT_READY` when there are none) and turns them into a materialization request's pinned refs. Legacy-free. |
| `schema` | `OWNER`, `MIGRATIONS` — the data-owner catalog schema (phase-2 guide §6) as plain `(version, name, statements)` tuples, never `engine.v2.ops.migrations.Migration` objects. `engine/v2/ops/bootstrap.py` is the only consumer: it wraps these into `Migration`s and applies them as migration owner `"data"`, colocated in the same SQLite file as the `ops`/`ledger` owners (phase-2 guide §3.3). This module never imports `engine.v2.ops`. |
| `generic_incremental` | `GenericTableCandidate`, `build_generic_table_candidate`, `commit_generic_table_candidate`, `decode_row`, `load_generic_revisions`, `table_contract`, `table_records`, `replace_manifest`, `replace_records`, `sort_value`, `ARROW_TYPES` — durable candidate building for the non-daily EOD table families: the same immutable-object, manifest and atomic-head protocol as `daily_market`, with the shared `ARROW_TYPES` physical-type map the streaming writer also uses — defined once in `query` (including `date32`) and re-exported here. |
| `incremental_tables` | `GenericRevision`, `GenericMerge`, `logical_key_for_row`, `revision_hash`, `merge_table_rows`, `validate_columns` — pure incremental merge primitives shared by the EOD table families. |
| `generic_streaming` | `StreamingTableWriter`, `ROW_GROUP_ROWS` — an additive whole-table writer for producers whose output cannot be held in memory: it stages bounded row batches into one parquet fragment as fixed-size row groups and `finish()` returns a `GenericTableCandidate` for the unchanged `commit_generic_table_candidate`. |
| `objects` | `publish_legacy_file`, `inspect_fragment`, `FragmentInspection`, `verify_object_path`, `read_verified_bytes`, `validate_max_object_bytes` — publish one legacy Parquet file as an immutable, content-addressed object via `foundation.ArtifactStore` (never a rename, symlink or hard link), then stream it in bounded Arrow batches into a fragment candidate: row count, primary-key and time bounds, byte hash, and a streaming `logical_rows.v1` content hash, validated against a `TableContract`. No catalog insert (phase-2 guide §7.2); `manifests.fragment_record` (P2-2c) turns a `FragmentInspection` into a content-identified `FragmentRecord`. `verify_object_path` (P2-4) verifies one `ObjectRef` against the store and returns its path — the shared unbounded-byte verification path. `verify_object_path` alone owns the stat cache: its first open re-hashes in full; its repeat opens skip the re-hash only while the file's stat tuple is unchanged, and any drift forces a full verify. `read_verified_bytes(store, object_ref, *, max_bytes)` returns freshly verified bounded bytes and never uses that cache. `validate_max_object_bytes` owns positive-built-in-integer admission shared by both bounded-read boundaries. |
| `catalog` | `commit_snapshot`, `record_failed_import`, `move_head` — atomic snapshot commit (phase-2 guide §7.3, P2-3). `commit_snapshot` re-verifies every manifest and the row-sum/key-overlap invariants outside its one `BEGIN IMMEDIATE` transaction, inserts every immutable row idempotently (an existing id is accepted only if its full canonical payload matches, else `IDENTITY_CONFLICT`), then compare-and-swaps the scope's head — `SNAPSHOT_CONFLICT` on a lost race, never last-writer-wins. It cannot import `engine.v2.ops`, so it takes a `fence_check` callable and a catalog-side `fault` hook instead of calling `ops.lifecycle.verify_fence`/`ops.catalog.transaction` directly; `engine/v2/ops/snapshots.py::commit_snapshot_for_attempt` supplies the real fence. `record_failed_import` persists a failed/conflict receipt in its own transaction without ever moving a head. `move_head` is rollback's one primitive (§10): a bare compare-and-swap to a previously committed snapshot. |
| `read_counters` | `ReadCounters`, `clock` — per-`Repository` observational read counters (`ReadCounters.add(table, **amounts)`, `snapshot()` plain dict) and the monotonic clock their `seconds` use; a counting error never alters or fails a scan. |
| `query` | `decode_predicates`, `validate_query`, `fragment_may_match`, `row_matches`, `compile_row_matcher`, `compile_batch_matcher`, `order_key`, `fragment_key_bounds`, `parse_time_bound`, `arrow_type_for`, `null_array_for`, `ARROW_TYPES` — pure `DataQuery` validation against a `TableContract` (known/filterable columns, the v1 full-primary-key order, limits within contract caps — phase-2 guide §5.3, §8.2 step 3), conservative fragment pruning (§8.2 step 5: only ever proves a fragment cannot match, via partition key, leading primary-key bounds, or time bounds), and both a row-level and a vectorized Arrow-batch form of the same predicate matching. `compile_row_matcher(contract, query)` precomputes a query's `key_filter`/`time_interval` normalization once and returns a closure for repeated per-row calls over one scan — same semantics as calling `row_matches` per row, O(predicate values) instead of O(rows × values); `row_matches` itself delegates to it. `compile_batch_matcher(contract, query)` vectorizes ONLY `key_filter` equality/set-membership on a `string`/`int64`/timestamp column directly on a decoded Arrow batch (`pyarrow.compute.is_in`) and returns a boolean mask, or `None` — for any `time_interval`, any predicate on a `bool`/`float64` column (`is_in`'s bit-pattern comparison makes `-0.0` miss a `0` value_set entry the row path's `==` would match), or values unrepresentable in a column's declared Arrow type — in which case callers fall back to `compile_row_matcher`, including when an already-compiled mask raises on a particular fragment at evaluation time. No I/O (P2-4). `ARROW_TYPES` (including `date32`) is defined once in `query` and re-exported by `generic_incremental`. |
| `events` | `get_event`, `map_row`, `security_id_for_ticker`, `TABLE_NAME` — the versioned `legacy_event_mapping.v1` mapping from an `earnings_events` row to an `EarningsEvent` (phase-2 guide §5.4, §8.3). `get_event` drives one bounded `Repository.scan` by exact `event_id`, verifies the row's calendar revision, refuses zero/duplicate rows, and detects an `event_cluster_id` conflict against sibling rows sharing the same ticker (P2-4). |
| `eod_inventory` | `EODDataset`, `CURRENT_EOD_INVENTORY`, `inventory_by_name`, `inventory_document`, `validate_inventory` — the complete eight-dataset EOD read inventory and its pure completeness checks for incremental planning. |
| `event_revisions` | `EventRevision`, `event_revision_candidate`, `resolve_event_identity`, `apply_event_revision` — stable event-id resolution for date and BMO/AMC corrections; date-only or ambiguous mappings are refused. |
| `chains` | `get_chain`, `map_row`, `contract_id_for`, `exact_decimal_string`, `QUOTE_POLICY_REF`, `TABLE_NAME` — the versioned `legacy_stored_quote.v1` mapping from `option_chains` rows to a `ChainSnapshot` (phase-2 guide §5.4, §8.3). Excludes post-ceiling observations, retains an unusable quote with a null and reason, refuses a cross-security row or an unmapped ticker, and keeps expected/supported/returned contract populations separate (P2-4). |
| `repository` | `Repository`, `ResolvedSnapshot`, `Repository.read_counters` (a `read_counters.ReadCounters`: per-instance, observational per-table scan/fragment/row/byte/second counts; `snapshot()` returns a plain dict) — `Repository(conn, store=None)`. `resolve(snapshot_id)` rebuilds a `SnapshotRef` entirely from catalog rows, in one read-only transaction, never from `data_snapshot_heads` (phase-2 guide §8.1, P2-3): it feeds reconstructed rows back through `manifests.fragment_record`/`.dataset_manifest`/`.snapshot_ref` — the same builders `catalog.commit_snapshot` used — and compares the freshly recomputed id/`manifest_hash` against the catalog's own primary key at every level; a mismatch is `MANIFEST_CORRUPT` (this package's judgement call in place of the guide prose's `INTEGRITY_FAILED` — §11 has no such code), an unknown snapshot id is `SNAPSHOT_NOT_FOUND`. `resolve_full(snapshot_id)` returns a `ResolvedSnapshot` (contracts, objects, records and per-table manifests, plus the `SnapshotRef` itself) reconstructed the same way — the mechanism a caller uses to carry every OTHER table's dataset version forward unchanged into a new snapshot commit without re-scanning anything, since every one of these rows is already content-addressed and `catalog._insert_*` accepts an identical payload for an existing id as a no-op (direct production callers: data `incremental` and `Repository.resolve_full_pinned`; ops `price_history_store`, `computed_moves_store`, `forward_calendar_store`, `source_availability` and `stores.massive.snapshot`; research `_trades_publish`; integration verification also calls it from `checks/phase3b_real.py`). `latest_dataset_version(contract_id)` finds a table's newest `data_dataset_versions` row independent of any snapshot's own cadence — for a table like `price_history` whose version chain advances on its own schedule. `scan(query, *, table_name, max_object_bytes=None)` (P2-4, needs `store`) is a bounded Arrow scan over one table's pinned fragments per §8.2's nine ordered steps: validates via `query.validate_query`, prunes via `query.plan_scan_population`, opens only surviving objects through `objects.verify_object_path` by default or bounded immutable buffers when the byte cap is supplied, and merges each fragment's already-sorted rows into one global primary-key order with a streaming `heapq.merge` (never a sort of the whole result) — never a convenience `read_table()`, always batches. `get_event(event_ref, snapshot_ref)`/`get_chain(query, snapshot_ref)`/`get_price_series(query, snapshot_ref)`/`get_close(ticker, date, observation_ceiling, snapshot_ref)` delegate to `events`/`chains`/`price_history_query`. `explain_dependencies(query, *, table_name=None, snapshot_ref=None)` (§5.5) plans the exact snapshot, dataset versions, fragments, columns, predicates, and estimated/maximum rows for a `DataQuery` (with `table_name`) or a `ChainQuery` (with an explicit pinned `SnapshotRef`); a chain query without that pin is refused `UNSUPPORTED_CONTRACT`. |
| `errors` | `DataError` — the `Problem` envelope for refusals created through `errors.fail`; each `Problem` is built only from `contracts.data.DATA_FAILURE_CODES` (category and retryability come from that table, never guessed at a call site). Strict document decoding can instead raise a `DocumentError` directly, without conversion to `DataError`. `DataError` messages are intended to omit legacy filesystem paths and row values, but this is not fully enforced. |
| `price_download_sources` | `NORMALIZED_COLUMNS`, `read_legacy_px_csv`, `read_tier1_body`, `normalize_px_csv`, `normalize_tier1_body` — read-only parsing of the two legacy yfinance price sources into one normalized frame shape. `read_legacy_px_csv` reuses `panel.add_runup_features`'s own read expression verbatim (panel.py:533); `read_tier1_body` reimplements (root-parametrized, unlike the legacy function) `panel._yf_history_from_tier1`'s parse (panel.py:444-474), pinned to byte-for-byte parse equality against it by a test. Enumerating which files/cache entries exist is ops-layer work (`engine.v2.ops.price_history_store`, needs `legacy_adapter.iter_raw_fetch_cache`) — this module only parses bytes/paths already in hand. |
| `price_history` | `CLOSE_ADJ_RTOL`, `PRICE_HISTORY_VALUE_COLUMNS`, `check_not_backdated`, `latest_state`, `diff_retrieval`, `as_of_view` — the pure diff/as-of logic for the bitemporal `price_history` Tier-2 dataset (`ticker, date, close_adj, close_raw, high_raw, retrieved_at, deleted, source_kind, source_hash, capture_id`; design confirmed 2026-09-14, SEND-BACK 2026-09-14: a real `TableContract`, not a private registry — see `price_history_table`). `diff_retrieval` appends a version row only for a new date, a changed value (`close_raw`/`high_raw` exact, NaN equal to NaN; `close_adj` beyond `CLOSE_ADJ_RTOL`=1e-5 relative), and never emits a tombstone; refuses `CONTRACT_MISMATCH` on a retrieval that starts later than, or omits any date of, the ticker's live stored history (a partial window or gap). `as_of_view` reconstructs one ticker's series at a cutoff, the branch chosen once for the whole ticker, never per date. `engine.v2.ops.price_history_store` is where captures are actually diffed, published as whole-ticker fragments and committed. |
| `price_history_table` | `PRICE_HISTORY_CONTRACT`, `PRICE_HISTORY_TABLE_NAME`, `CALENDAR_TICKER` (`SPY`, the native nightly's calendar series), `REGIME_TICKER` (`^GSPC`, the close source of the nine `spy_*` panel regime features), `REQUIRED_CAPTURE_TICKERS` (both of them — required by the CLI and the nightly capture, which refuse `SOURCE_NOT_FOUND` when a required ticker is absent from both the sources and the prior dataset version; a lower-level capture of an arbitrary ticker set is not bound by this) — the registered `TableContract` for `price_history` (primary key `ticker, date, retrieved_at`; partitioned `("ticker",)`). One fragment always covers a whole ticker's history, never a byte-level append: `manifests`'s non-overlapping-fragment invariant is checked within a partition, and a later retrieval can correct an already-past date, which a byte-appended fragment could never do without violating that ordering. |
| `price_history_query` | `get_price_series`, `get_close` — a typed read over one ticker's `price_history` versions (`PriceQuery` in, a `PriceSeriesRow` tuple out), modeled on `chains.get_chain`. Takes a `Repository`/`SnapshotRef` and drives a bounded `Repository.scan` over the pinned `price_history` dataset version, exactly like `get_event`/`get_chain` — also exposed as `Repository.get_price_series`/`Repository.get_close`; ops calendar staging calls `get_price_series` directly with the same repository/snapshot inputs. Refuses `QUERY_NOT_BOUNDED` if `session_date` is after `observation_ceiling`, `CONTRACT_MISMATCH` if the snapshot has no `price_history` table or the ticker has no stored history at all. |
| `computed_moves` | `MIN_SCOREABLE`, `MAX_GAP_CALENDAR_DAYS`, `NativeTradingCalendar`, `build_event_rows`, `build_rows`, `build_ticker`, `classify_event_reasons`, `native_trading_calendar`, `projected_trading_days`, `session_move`, `us_market_holidays` — pure computed-move math (spec S4B Change 2), moved verbatim from `engine.data.pulls.computed_moves` (the untouched legacy pull stays the source of record). `build_rows` keeps `build_ticker`'s realised-move computation byte-for-byte and, since `computed_moves.v4`, adds the `event_history` columns (`event_ordinal`, `admitted`, as-of `implied_move_pct`, `mean_prior_or_implied`, `n_prior_implied`; no `quarter_ordinal`): one row dict per event, matching `computed_moves_table`'s columns, including one row per skipped event (`skipped=True`, `realized_move_pct=None`) so a skip stays visible rather than only counted (`build_rows` still returns `[]` for a ticker with fewer than `ADMISSION_EVENTS` computable events). `build_event_rows` (issue #966, `computed_moves.v5`) is the same math over every considered event (one row per distinct event date; `[]` only for an empty event list): confirmed rows are `build_rows`' rows plus `not_computed_reason`, and the events v4 dropped plus the two ticker-level refusals are no-outcome rows carrying their reason; `classify_event_reasons` holds that reason rule alone so the capture path can reuse it. Layer 1: no `engine.v2.ops` and no legacy `engine.*` import. |
| `event_history` | `SequencedEvent`, `event_sequence`, `AsofSeries`, `strict_prior_mean` — pure event-history primitives (design #651): per-ticker event ordinal with a declared warm-up, a last-eligible-row-strictly-before lookup with a mandatory `on_missing`, and strict-prior aggregates. Data dates only; no I/O. |
| `computed_moves_table` | `COMPUTED_MOVES_CONTRACT`, `COMPUTED_MOVES_TABLE_NAME`, `COMPUTED_MOVES_V5_CONTRACT` (v4 plus `not_computed_reason`, issue #966; six v4 descriptors are rewritten for v5 row semantics, the v4 contract is unchanged) — the registered `TableContract` for `computed_moves` (spec S4B Change 1; primary key `ticker, event_date`; partitioned `("ticker",)`, whole-partition rewrites with one fragment per event in new captures; old snapshots may have whole-ticker fragments). Not built by `legacy_mapping.py`: the legacy pull has no Tier-2 table backing it, so this module builds both contracts directly via `manifests.table_contract_hash`. |

<!-- public-interface: CLOSE_ADJ_RTOL, reject_duplicate_keys, loads_document, decode_document, table_contract_hash, fragment_record, fragment_ref, dataset_manifest, snapshot_ref, verify_fragment_record, verify_dataset_manifest, verify_snapshot_ref, fragment_identity_payload, dataset_version_identity_payload, snapshot_identity_payload, build_legacy_mapping, LegacyMappingError, OWNER, MIGRATIONS, ReadCounters, clock, publish_legacy_file, inspect_fragment, FragmentInspection, verify_object_path, read_verified_bytes, validate_max_object_bytes, commit_snapshot, record_failed_import, move_head, decode_predicates, validate_query, fragment_may_match, row_matches, compile_row_matcher, compile_batch_matcher, order_key, fragment_key_bounds, parse_time_bound, arrow_type_for, null_array_for, ARROW_TYPES, get_event, map_row, security_id_for_ticker, TABLE_NAME, EODDataset, CURRENT_EOD_INVENTORY, inventory_by_name, inventory_document, validate_inventory, EventRevision, event_revision_candidate, resolve_event_identity, apply_event_revision, get_chain, contract_id_for, exact_decimal_string, QUOTE_POLICY_REF, Repository, ResolvedSnapshot, DataError, MIN_SCOREABLE, MAX_GAP_CALENDAR_DAYS, NativeTradingCalendar, build_event_rows, build_rows, build_ticker, classify_event_reasons, confirmed_event_metadata.classify_metadata, native_trading_calendar, projected_trading_days, session_move, us_market_holidays, COMPUTED_MOVES_CONTRACT, COMPUTED_MOVES_TABLE_NAME, COMPUTED_MOVES_V5_CONTRACT, NORMALIZED_COLUMNS, read_legacy_px_csv, read_tier1_body, normalize_px_csv, normalize_tier1_body, PRICE_HISTORY_VALUE_COLUMNS, check_not_backdated, latest_state, diff_retrieval, as_of_view, get_price_series, get_close, ScanPopulation, plan_scan_population, scanned_batches, materialized_batches, SequencedEvent, event_sequence, AsofSeries, strict_prior_mean, table_contract, table_records, replace_manifest, replace_records, sort_value, validate_columns, StreamingTableWriter, ROW_GROUP_ROWS, GenericTableCandidate, build_generic_table_candidate, commit_generic_table_candidate, decode_row, load_generic_revisions, GenericRevision, GenericMerge, logical_key_for_row, revision_hash, merge_table_rows -->

## Consumers

Which packages import this one, and for what. Checked against the import graph:
a claimed consumer that does not import, or an omitted one that does, is a
failure rather than a stale sentence.

`engine.v2.ops` imports `schema.OWNER`/`schema.MIGRATIONS` in `bootstrap.py` to
apply the data-owner catalog schema after the ops/ledger owners (phase-2 guide
§3.3, §4), and — since P2-3 — `catalog.commit_snapshot`/`repository.Repository`
in `ops/snapshots.py` to supply the real Phase 1 fence and to publish a
resolved head as a pinned artifact (phase-2 guide §7.3, §8.1).

`engine.v2.serving` imports `repository.Repository` (P3-1b,
`serving/projections.py`) — layer 1 is below serving's own layer 7, so this
is an ordinary downward import, never the reverse. The serving-side
`(ticker, event_date) -> EventRef` resolver is built entirely on
`Repository.scan`, never a raw parquet read.

`engine.v2.research` — research tools reading pinned snapshots (Phase 6 slice 6).

SIZE manifest admission also reads `earnings_events` by ticker from its pinned workspace snapshot to validate explicit Tier-1 history exclusions.

`experiments/v2_runup_exits.py` and `experiments/v2_magnitude_search_run.py` consume `Repository`, typed errors and
`documents.reject_duplicate_keys`, the public stdlib JSON object-pairs hook
shared with `loads_document`; duplicate names raise `DocumentError` without I/O.
`experiments/size_prep_inputs.py` consumes `Repository` and `computed_move_bounds.TABLE` to check that a no-op refresh head already carries source bounds.
`experiments/magnitude_search_plan.py` is a bounded `computed_move_bounds` reader for fold label availability: it probes the native catalog under fixed caps before resolve, then queries only planned `(ticker, event_date)` keys; absent keys seal `label_bounds_missing`, present null post-close dates seal `label_bounds_unavailable`, and malformed non-null dates refuse identity.
`experiments/registered_runup.py` consumes typed data refusals; `experiments/v2_runup_study.py` also consumes `Repository` and the duplicate-key hook for registered RUNUP admission.
`experiments/distribution_trials.py` consumes `errors.DataError` to normalize retryable failures after a single-use claim; preclaim, read-only replay and nonretryable data failures preserve their native policy.

`engine.v2.features` reads one pinned ticker/date window through `Repository`
for the session-only daily-state input adapter; its `dist_fill_inputs` reads each
uncovered ticker's full pinned `price_history` series under a required byte cap.

`engine.v2.models.training` reads pinned D14 dataset inputs and typed refusals.

`engine.v2.evaluation` reuses the public typed error envelope for pure premium-settlement refusals; it does not read data.

<!-- consumers: engine.v2.ops, engine.v2.serving, engine.v2.research, engine.v2.features, engine.v2.models, engine.v2.models.training, engine.v2.evaluation -->

## Usage

```python
from engine.v2.contracts import EventRef
from engine.v2.data import decode_document, loads_document
from engine.v2.foundation import to_document, canonical_json

ref = EventRef(event_id="evt_1", calendar_revision="cal.v1")
assert decode_document(EventRef, to_document(ref)) == ref
assert loads_document(EventRef, canonical_json(to_document(ref))) == ref
```

## Testing

Tier 0 (`component_contracts.md` §15.3): seconds, from frozen fixtures, no
panel load, no network, no fitting. Fixtures live in the private
`fixtures/tier0/` corpus (`checks/tier0_corpus.py`), never in this repo — they
carry licensed quotes.

A negative control here looks like: corrupt one field of a frozen record, run
the comparator, and assert it names **this package's stage** and that field
path — not that "a row is red". A check that has never failed is not known to
work.

Private bounded-catalog prerequisites now include pure native identity reconstruction
from transferred metadata. The bounded factory exposes detached metadata and
selected-table native scans. Synthetic lifetime tests poison later SQL; see the
[component contract](ARCHITECTURE.md#bounded-catalog-prerequisites-internal-no-production-caller).

## Source-date metadata for experiments

<!-- public-interface: computed_move_bounds.CONTRACT, computed_move_bounds.TABLE, computed_move_bounds.source_bounds, source_session_indices -->

`computed_move_bounds.CONTRACT` defines the optional metadata-only sibling of native
computed moves. Actual pre/post source dates bind exact outcome objects; null means
unavailable, not permission to guess dates. Existing outcome contracts are unchanged.
`ops.computed_move_bounds_store` consumes `source_bounds` and the contract/table;
research admission consumes the same contract/table. `computed_moves.source_session_indices`
is the shared native bracket calculation used by source bounds and realized moves.
`source_bounds` requires BMO/AMC and a canonical ISO day representable in native
nanosecond dates; invalid scalars refuse with `CONTRACT_MISMATCH`. Its sorted native
date array is caller-validated once, not rescanned or hashed for each event.
