# Port of the fork changes onto upstream main

Working notes for the semantic port of FORK-2, FORK-4, FORK-17 and three small
predecessor commits from `cleanroom/fork-17` (063a21de, base 129c40f8) onto upstream
main c65588c2. This file is a resume aid; it is not meant to go upstream.

Compiled and tested in the P1 round (2026-12-01, `ac234946`, `eb2b47c9`); see "P1 results".
The ported code compiled as written; the `// PORT-CHECK:` markers stay for review.

## Source revisions

| Item | Fork commits | Scope |
|---|---|---|
| FORK-1 | 7da382b9 | carried as upstream #3251 cherry-pick 6b0d98a4 (drop when #3251 merges) |
| FORK-2 | 5997266c, 99815278 | `ColumnarWriter::record_dictionary_column` |
| FORK-4 | 90f9cb25, d9514a0f, ba2b6ac0 | public `ColumnarSerializer`, `ScratchBudget`, `DictionaryValues` |
| FORK-17 | 262c99d1, b0eb1513, 00adb16c, e6d15fec, 063a21de | `sstable::BudgetedBlockStream`, `Writer::finish_block`, `ColumnarFooter`, `BaseDirectoryStream`, appending serializer |
| predecessor | 3e2d4f49/cea09399 | `StoreReader::get_block_byte_range`, `get_all_block_byte_ranges` |
| predecessor | dc3ac3fa/90ddfe99 | `pub mod iterable` in tantivy-columnar |
| predecessor | 4b6d7d49/ffe408f4 | sstable streamer: no panic on a failed block read |

## What upstream changed underneath (129c40f8..c65588c2)

- `ColumnarWriter::serialize(num_docs, old_to_new_row_ids, wrt)`: a row remapping
  argument was restored (index sorting). All callers pass `None` or a mapping.
- Plain codec (#3179, #3266, #3298): `StrColumnCodec::{Dictionary, Plain}`; the column
  key's last byte is `column_key_code(type, codec)` (plain sets `0x10`); a columnar with a
  plain column gets footer version V3, otherwise V2 (`CURRENT_VERSION`). `DynamicColumn`
  has `PlainBytes`/`PlainStr` under the `plain_codec` feature; `DynamicColumnHandle` has a
  `codec` field. `format_version::footer()` is test-only; `footer_for_version` replaces it.
- sstable: the index moved to `sstable/src/index/{mod,v2,v3}.rs`; `SSTableIndexBuilder`
  is unchanged in behavior. The streamer was rewritten (automaton block pruning,
  `KeyTracking`, `DeltaKeyComparator`). **The data-block byte format, the 20-byte footer
  and `DeltaWriter::flush_block` are unchanged**, which is what the FORK-17 decoder and
  the serializer's reservation bounds depend on.
- zstd 0.13 -> 0.14 (zstd-safe 8, zstd-sys 2.2 / libzstd 1.6.0).
- `BlockwiseLinearCodec::serialize` no longer copies its block buffer (the fork made the
  same fix independently).

## Invariants per item

### FORK-2 `ColumnarWriter::record_dictionary_column`
1. The bytes written equal those `record_str` / `record_bytes` produce for the same
   rows (V2, dictionary codec), including pruning dictionary values no row refers to.
2. No per-row hashing, comparing or copying; the writer keeps the caller's
   `row_ordinals` and the dictionary only.
3. `InvalidInput`, recording nothing: type not Str/Bytes, non-UTF-8 value in a Str
   column, values not strictly increasing, `>= u32::MAX` values, ordinal out of range.
4. `serialize` returns `InvalidInput` when `row_ordinals` is longer than the row count,
   or when the same (name, type) is recorded twice by any method.
5. Never emits the plain codec or V3 on its own.

### FORK-4 public `ColumnarSerializer`
1. Byte parity: for the same data, a column written by `write_u64_column`,
   `write_u128_column`, `write_dictionary_column` or `write_existing_column` is
   byte-identical to the one `ColumnarWriter::serialize` writes; so is the whole file.
2. Never emits V3 or a plain key code. A plain-encoded input column is refused loudly.
3. No row operations or expanded values are retained; only directory metadata survives
   a column call.
4. Every data-proportional allocation is reserved through `ScratchBudget::reserve`
   before it is made, attributed with `enter`/`exit`, and released after its storage is
   freed, on success and on every error path. `Reservation` releases in `Drop`.
5. Rejected input errors (`InvalidInput`) allocate nothing.
6. Columns arrive in strictly increasing `(name, type code)` order; one `num_rows` for
   the whole file; a failed write poisons the serializer.
7. `serialize_optional_index` is two-replay and materializes neither row ids nor block
   metadata; its bytes are unchanged.
8. `output_finished` is called exactly once per column (success or failure, in `Drop`)
   and once for the directory + footer.

### FORK-17 budgeted decoding and appending
1. `BudgetedBlockStream` never reads the sstable index; reads blocks front to back.
2. Every allocation sized by the input is reserved before it is made: decompression
   buffer (zstd frame bound), ranges (count checked against bytes left), key (block
   length; old + new while growing), zstd static DCtx (once, on the first compressed
   block).
3. Refusal allocates nothing; errors are allocation-free `io::ErrorKind` values.
4. The whole reservation is released exactly once: at end, at failure, or in `Drop`.
   Buffers are freed before the release.
5. Never panics on hostile bytes. After an error every later `advance` errs.
6. `BaseDirectoryStream` validates each entry (key ends `\0` + known key code, range
   within the column data) before exposing it; charges under
   `ScratchOwner::BaseDirectory`; its 128-byte handle reservation outlives the handle.
7. Appending serializer: the base's column data is never read; base entries are merged
   in key order as they come due, never collected; a duplicate (name, type) is refused;
   the directory reservation covers one block per entry; offsets are checked against
   `u64`; any failure poisons.
8. `Writer::finish_block` ends the current block so a `RangeSSTable` range chain may
   restart; a no-op on an empty block.

## Decisions taken

### Plain codec / V3
- The immediate serializer only calls `start_serialize_column`, which is
  `start_serialize_column_with_codec(.., Dictionary)`, so `has_plain_column` stays false
  and the footer is V2. `start_serialize_column_with_codec` stays `pub(crate)`: the plain
  codec is reachable only from `ColumnarWriter::serialize`.
- `write_existing_column` given `DynamicColumn::PlainBytes` / `PlainStr` returns
  `InvalidInput` ("plain-encoded column"). It does not transcode plain to dictionary.
- `check_order` compares `(name, ColumnType::to_code())`, which equals the dictionary key
  code, so ordering matches the writer's `(name, column_key_code)` order for every column
  this serializer can write.
- `ColumnarSerializer::try_new_appending` refuses a base whose footer is not
  `CURRENT_VERSION` (V2), so a V3 base is refused with `InvalidData`.
- `BaseDirectoryStream` (a reader) accepts V1/V2/V3. It parses the key code with
  `parse_column_key_code`; a plain key code in a base whose version does not allow it
  (`!Version::allows_plain_codec()`) is `InvalidData`, mirroring `ColumnarReader`. It
  exposes `codec()` and passes the codec into the `DynamicColumnHandle`.
  **API addition:** `BaseDirectoryStream::codec() -> StrColumnCodec`.
- `record_dictionary_column` always writes the dictionary codec. A name already recorded
  through `record_str` / `record_bytes` / `record_column_type` / `set_str_column_codec`
  with the same type is refused at `serialize`, whichever codec that column has.

### Row remapping (`old_to_new_row_ids`)
- `ColumnarWriter::serialize` with `Some(mapping)` and at least one dictionary column
  returns `InvalidInput`. Supporting it needs a per-row inverse permutation; left out to
  keep the change minimal. `sort_order` does not see dictionary columns (returns an empty
  order, as for an unknown field). Open question for upstream review.

### Reservation mapping (FORK-17, and FORK-4's sstable bounds)
- Decoder side: `BudgetedBlockStream` is self-contained and does not use the rewritten
  index or streamer. The block format it parses is unchanged, so its four reserved
  components (decompressed, key, ranges, context) map one to one. Ported as-is.
- Writer side (`scratch::sstable_bound*`): the bounds cover `DeltaWriter` blocks,
  `SSTableIndexBuilder::blocks` (one `BlockMeta` + key per block) and the FST builder
  at `serialize`. All three are unchanged upstream, so the formulas carry over.
- Reading an existing dictionary (`write_existing_column` on Str/Bytes): an
  always-match full-range stream still reads the whole dictionary slice in one
  `read_bytes` and decodes block by block through `DeltaReader`; the new streamer adds a
  one-element `states` Vec of a zero-sized state and a key buffer bounded by the longest
  key. The reservation (`2048 + 2 * encoded`, plus `sstable_bound(decoded, 0, terms)`)
  still covers it.
- zstd: `ZSTD_estimateDCtxSize`, `ZSTD_initStaticDCtx`, `ZSTD_estimateCCtxSize`,
  `ZSTD_decompressBound` exist in zstd-sys 2.2 with `experimental` (already enabled).
  libzstd went 1.5.7 -> 1.6.0: the context-size test must be re-run.

## API surface the cleanroom uses

Kept: `ColumnarSerializer::{try_new, try_new_appending, write_u64_column,
write_u128_column, write_dictionary_column, write_existing_column, finalize,
NULL_ORDINAL}`, `DictionaryValues`, `ScratchBudget`, `ScratchOwner`,
`ColumnarWriter::{record_dictionary_column, NULL_ORDINAL}`, `BaseDirectoryStream`,
`ColumnarFooter`, `column_index::{SerializableColumnIndex, SerializableOptionalIndex,
SerializableMultivalueIndex}`, `iterable::Iterable`, `sstable::{BudgetedBlockStream,
DecodeBudget, zstd_compression_context_num_bytes}`, `sstable::Writer::{finish_block,
new_unbuffered}`, `Dictionary::uncompressed_block_bytes_upper_bound`,
`StoreReader::{get_block_byte_range, get_all_block_byte_ranges}`.

Changed for the cleanroom (all from upstream, none from the port):
- `ColumnarWriter::serialize(num_docs, None, &mut wrt)`: new second argument.
- `DynamicColumn` has two more variants under `plain_codec` (default feature of
  `tantivy`): exhaustive matches in the cleanroom need arms.
- `ColumnBlockAccessor` moved out of `tantivy-columnar` (upstream #3112).

Added by the port: `BaseDirectoryStream::codec()`.

## Status

See the bottom section "Progress log"; it is updated with every commit.

## PORT-CHECK list

(filled in as the port proceeds)

FORK-2:
- `columnar/src/columnar/writer/mod.rs` `validate_dictionary_columns`: `ArenaHashMap::get::<StrOrBytesColumnWriter>`
  needs `StrOrBytesColumnWriter: Copy + 'static` (it is read with `read` elsewhere, so it should be).
- `columnar/tests/dictionary_column.rs`: the allocation-counting test
  `the_cost_per_row_is_one_ordinal` has thresholds measured at 129c40f8; re-measure.
  The test file sets a `#[global_allocator]`; `columnar/tests/` did not exist upstream.
- `the_columnar_keeps_the_version_without_plain_columns` reads the version from the last
  8 bytes (version LE u32, then 4 magic bytes).

FORK-4:
- `columnar/src/columnar/writer/serializer.rs`: `ColumnarSerializer::new` keeps upstream's
  preallocated directory writer for `ColumnarWriter`; only `try_new` uses
  `sstable::Writer::new_unbuffered` (the fork used it for both). `finalize` partially
  moves `self.sstable_range` and then borrows `self.wrt` in a closure: compiled in the
  fork, same shape here. `ColumnSerializer` now implements `Drop`; `finalize(mut self)`
  only sets flags.
- `ColumnSerializer::finalize` no longer clears `prepare_key_buffer` (`check_order`
  compares the next column with it; `prepare_key` clears before use).
- `start_serialize_column`, `start_serialize_column_with_codec` narrowed from `pub` to
  `pub(crate)` now that the type is public (the fork did the same for the former). If
  upstream wants them public, `has_plain_column` handling is already correct, but the
  `check_order`/`poisoned` protocol is bypassed.
- `columnar/src/columnar/writer/streaming.rs` is the fork file plus the plain arms in
  `write_existing_column`. It relies on `ColumnIndex::{has_value, value_row_ids}`,
  `Column::num_docs`, `ColumnValues::iter`, `BytesColumn::{ords, num_terms, dictionary,
  num_rows}`, `Streamer::{advance, key, term_ord}`: all still present upstream by grep.
- `columnar/src/column_index/optional_index/mod.rs`: `serialize_optional_index` replaced
  whole; `SerializedBlockMeta { num_non_null_rows: count }` infers `u32` for `count`.
  Check for now-unused imports.
- `columnar/src/column_values/u128_based/mod.rs`:
  `serialize_column_values_u128_with_budget` uses `U128Header { .. }.serialize(output)`
  (needs `BinarySerializable` in scope; it is imported).
- `sstable/src/dictionary.rs` `uncompressed_block_bytes_upper_bound`:
  `zstd::bulk::Decompressor::upper_bound` under zstd 0.14 (same call `block_reader.rs` makes).
- `columnar/tests/streaming_allocations.rs`: every numeric threshold was measured on the
  fork base. Upstream allocation changes (zstd 0.14, rand in non-dev deps, estimator
  changes in `bitpacked.rs`/`blockwise_linear.rs`) can move them. A failure here must be
  root-caused (is an allocation unreserved?) before a threshold is touched.
- `columnar/tests/streaming_serializer.rs`: `a_plain_encoded_source_column_is_refused`
  only compiles with `--features plain_codec` (not a default feature of
  `tantivy-columnar`; it is a default feature of `tantivy`). Run the columnar tests both
  with and without it, and with and without `zstd-compression`.
- Blockwise-linear and linear estimators no longer preallocate 512 values (fork change,
  kept so a short column stays inside `reserve_column`'s bound). Behavior-neutral; perf
  on the indexing path should be re-benchmarked by upstream's `bench_column_values_*`.

FORK-17 sstable:
- `sstable/src/budgeted.rs` is the fork file unchanged. It calls
  `zstd::zstd_safe::decompress_bound`, and `zstd_sys::{ZSTD_estimateDCtxSize,
  ZSTD_initStaticDCtx, ZSTD_decompressDCtx, ZSTD_isError}` under zstd 0.14 /
  zstd-safe 8 / zstd-sys 2.2: present by grep of the registry sources, signatures not
  compiled. `decompress_bound`'s return type may differ between zstd-safe 7 and 8
  (`Result<u64, ErrorCode>` assumed).
- `sstable/src/delta.rs` test `test_block_compression_context_stays_within_its_estimate`:
  `Compressor::context_mut().sizeof()` (marked in code). libzstd is 1.6.0 now: the
  estimate must still dominate; if the test fails, the reservation in
  `scratch::with_compression` is too small, which is an accounting bug, not a test bug.
- `sstable/tests/budgeted_stream.rs` is the fork file unchanged: allocation-count
  thresholds and the static DCtx size were measured against libzstd 1.5.7.
  `sstable/tests/` did not exist upstream. It uses `common` and `zstd` (optional dep)
  from an integration test.
- `Writer::finish_block` + `add_flushed_block`: written against upstream's `Writer`
  fields (unchanged names).

FORK-17 columnar:
- `columnar/src/columnar/base_directory.rs`: `parse_column_key_code` imported through
  `super::` (`pub(crate) use` in `columnar/mod.rs`); `Version::allows_plain_codec`.
  `DynamicColumnHandle` is built with the new `codec` field.
- `columnar/src/columnar/footer.rs`: fork file unchanged; its unit test uses the
  test-only `format_version::footer()`.
- `columnar/src/columnar/writer/serializer.rs`: `VERSION_FOOTER_NUM_BYTES` replaces
  `footer().len()` in the tail-length check; `debug_assert_eq!(base.codec(), Dictionary)`
  in `insert_base_entries_from`.
- `columnar/src/scratch.rs` is the fork's final file unchanged. Its FST stack bound
  quotes tantivy-fst 0.5 internals (64-byte unfinished nodes, initial capacity 64):
  upstream still pins `tantivy-fst = "0.5"`, re-check the minor version in Cargo.lock.
- `columnar/tests/appending_serializer.rs`, `base_directory_stream.rs`,
  `support/mod.rs`: fork files plus the plain/V3 tests and the `describe` arms. Their
  allocation thresholds were measured on the fork base.
- `src/fastfield/appending_tests.rs`: fork file with `set_fast(None)` replaced by
  `set_fast_no_tokenizer()`. It leans on tantivy internals upstream reworked since
  (`SegmentComponent`/plugin segment components, `Directory`, `AggContextParams`,
  `searchable_segment_metas`, `relative_path`): each was grepped and still exists, none
  compiled. If it resists, it is a test of the composed `.fast` file only; the columnar
  tests cover the serializer itself.

## Progress log

- [x] notes written
- [x] FORK-2 (source + `columnar/tests/dictionary_column.rs`), uncompiled
- [x] FORK-4 source, uncompiled
- [x] FORK-4 tests (`columnar/tests/streaming_serializer.rs`, `streaming_allocations.rs`, optional index oracle test), uncompiled
- [x] FORK-17 sstable source + tests (152eb803), uncompiled
- [x] FORK-17 columnar source + tests, uncompiled
- [x] predecessor: `pub mod iterable` (d9384a75)
- [x] predecessor: store block byte ranges (5919d870)
- [x] predecessor: streamer panic fix (9816cf1a). Upstream had NOT fixed it: the rewritten
  `Streamer::advance_delta_reader` still unwrapped `DeltaReader::advance`. Fixed the same
  way as the fork (`unwrap_or(false)`): the stream ends. Review risk: an I/O or
  decompression error is swallowed as end-of-stream; upstream may prefer a fallible
  `advance`. The async/sync block loading itself already returns `io::Result`.

## P1 results

Rust 1.100.1 stable (nightly rustfmt). Code head `eb2b47c9`.
- `cargo check`: sstable (all features), columnar with each of {none, `plain_codec`,
  `zstd-compression`, both}, workspace `--all-targets`: clean. Fixes: two test warnings
  (`compressed_block` gated on `zstd-compression`) and nightly fmt (`ac234946`).
  `--all-features` on the workspace stops only at the nightly-only `unstable` bench feature.
- sstable `--all-features`: 76 passed (incl. `test_block_compression_context_stays_within_its_estimate`
  and the budgeted static-DCtx tests under libzstd 1.6.0); default: 65 passed.
- columnar, all four feature sets: every target passes (lib 216 / 268 with `plain_codec`,
  `appending_serializer` 20, `base_directory_stream` 15/16, `dictionary_column` 10/11,
  `streaming_allocations` 1, `streaming_serializer` 10/11, incl. the plain-column refusal).
  Byte-parity tests unmodified and green. One test changed (`eb2b47c9`):
  `footer_refuses_malformed_input` probed version 3 as unknown; V3 is known since #3179,
  so the probe is 4.
- No allocation threshold changed.
- `tantivy` with the core's features (`--no-default-features`, `lz4-compression,mmap,quickwit,zstd-compression`):
  1409 passed; 2 doctests fail only because they need the `stemmer` feature (upstream,
  unrelated). Workspace with defaults: 2263 passed, 0 failed.
- FORK-1 `test_phrase_under_must_not_does_not_panic_on_seek_danger` passes in debug, and
  fails (the `seek_danger` debug assert) with the scorer change reverted.
- FORK-34 `dictionary_length_tests` pass at `u32::MAX` and `u32::MAX + 1`.
- `fastfield::appending_tests` passes.
- Format constants: `INDEX_FORMAT_VERSION` 7 (oldest 4), columnar `CURRENT_VERSION` V2,
  `SSTABLE_VERSION` 3.

## Where to resume

All items are ported as code; nothing is compiled. Next steps, in order:

1. `cargo check -p tantivy-sstable --all-features --tests`, then
   `-p tantivy-columnar` with and without `plain_codec` / `zstd-compression`, then the
   workspace. Fix compile errors guided by the PORT-CHECK list. Keep fixes in the commit
   of the item they belong to (fixup commits are fine until the branch is reviewed).
2. `cargo +nightly fmt` (upstream formats with nightly rustfmt; the ported files were
   formatted for the fork base and edited by hand since).
3. Run `cargo test -p tantivy-sstable --all-features` and `-p tantivy-columnar` (both
   feature sets). Byte-parity tests (`streaming_serializer.rs`, `dictionary_column.rs`,
   `appending_serializer.rs`, the optional-index oracle test) must pass unmodified: a
   failure is a real format divergence. Allocation tests may need thresholds
   re-measured, but only after the cause is understood (see invariants FORK-4.4,
   FORK-17.2).
4. Re-verify the zstd context estimates against libzstd 1.6.0 (two tests named above).
5. Run `cargo test -p tantivy fastfield::appending_tests`.
6. Cleanroom side (not started, not in this branch): `ColumnarWriter::serialize` gained
   an argument; `DynamicColumn` gained variants; `ColumnBlockAccessor` moved; decide
   whether the cleanroom needs `BaseDirectoryStream::codec()`; update
   `docs/decisions/fork-contributions.md` rows FORK-1/2/4/17 once this branch is pinned.

## Open questions

- Row remapping with `record_dictionary_column`: refused today. Support it (permute
  `row_ordinals` at serialize) or keep refusing?
- Streamer panic fix: swallow the error as end-of-stream (ported as in the fork) or make
  `Streamer::advance` report it? Upstream may ask for the latter.
- `ColumnarSerializer::try_new_appending` refuses a V3 base. Appending to a base with
  plain columns would need the output footer to be V3 and the plain key codes carried
  through `insert_base_entries_from`; both are small, but nothing needs it yet.
- `start_serialize_column*` narrowed to `pub(crate)`.
- The reader side of `write_existing_column` on Str/Bytes decompresses dictionary blocks
  through the stock `BlockReader` (zstd `Decompressor::new()` allocates its context
  outside the Rust allocator). The reservation covers it only through the compression
  context allowance in `sstable_bound`; unchanged from the fork, worth a reviewer's eye.

## FORK-1 (added by the coordinator)
FORK-1 is carried as a cherry-pick of upstream PR quickwit-oss/tantivy#3251 (df3c80e4, `-x`), because #3251 is still open and the P1 exit criterion requires the debug `seek_danger` regression to pass on the chosen head. Drop this commit when #3251 merges and the pin moves past it.

## FORK-34 (to implement in the P1 compile round)
Make the merge dictionary-column length check (`> u32::MAX`, upstream #3169) a function and unit-test it at `u32::MAX` and `u32::MAX + 1` in `merge_dict_column.rs`. P1 exit criterion (docs/decisions/upstream-update.md).

## Slice 59 warmup-pool accounting (owner rulings WARMUP-POOL-ACCOUNTING, REGEX-BUDGET, WARMUP-DESCRIPTOR-BOUND)

- FORK-20: `tantivy-fst` comes from `indextables/tantivy-fst` branch `cleanroom/regex-budget`
  (`607d4048`, the published 0.5.0 source plus `Regex::with_budget`), by git revision in
  `Cargo.toml` and `sstable/Cargo.toml`. Embedders that also depend on crates.io `tantivy-fst`
  route it to the same revision with `[patch.crates-io]`.
- FORK-39: `warm_postings_automaton` hands posting-range descriptors through a bounded channel
  (`POSTING_RANGE_CHANNEL_CAPACITY`, 64; storage `POSTING_RANGE_CHANNEL_BYTES`) whose send parks
  the walking thread while the channel is full and fails once the receiver is gone; the
  dictionary reader allocates its block list once at the selected block count
  (`Dictionary::num_blocks`, `BLOCK_ENTRY_BYTES`, re-exported as
  `tantivy::termdict::BLOCK_ENTRY_BYTES`). `Dictionary::block_entry_count` and
  `InvertedIndexReader::warm_postings_automaton_block_entries` report, from the block index
  alone, the entries a walk keeps (its downloading pass with holes merged plus its enumerating
  pass), so an embedder charges `entries * BLOCK_ENTRY_BYTES + POSTING_RANGE_CHANNEL_BYTES`
  before the walk reads anything. Tests: `descriptor_channel_tests`,
  `dictionary::block_list_tests`.
