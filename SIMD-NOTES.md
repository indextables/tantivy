# SIMD item 2: merge postings remap, block fast path

Branch `cleanroom/simd-2-merge-postings-remap`, off `cleanroom/upstream-main-rebase`
(`f82f2bc0`: upstream tantivy `c65588c2` plus the indextables fork patches).
Tracks indextables issue #403, item 2. This file is a working note for the fork; it is
not meant to go upstream.

## Where the code is now

The issue surveyed `src/indexer/merger.rs` (~436-460) at an older pin. On this base the
postings merge moved into the inverted-index segment plugin:
`src/index/inverted_index_plugin.rs`, `write_postings_for_field` (called from
`write_postings_merge`, called from the plugin's `merge`). `merger.rs` only builds the
`SegmentDocIdMapping` (`get_doc_id_from_concatenated_data`: `Stacked` or
`StackedWithDeletes`; `generate_doc_id_mapping_with_sort_by_field`: `Shuffled`).

Before this change, for a stacked merge (`doc_id_mapping.is_trivial()`), every posting
of every term went through:
`next_mapped_doc` (an `Option<DocId>` lookup in a per-segment `Vec<Option<DocId>>`) ->
`positions_buffer.clear()` / `positions()` -> `DeltaComputer::compute_delta` ->
`FieldSerializer::write_doc` -> `PostingsSerializer::write_doc` (append, `is_full` check)
-> `SegmentPostings::advance`.

## What changed

1. `src/index/inverted_index_plugin.rs`
   - `offset_of_segment_map`: per field, per source segment, returns `Some(base)` if the
     segment's map is exactly `map[i] == Some(base + i)` for every `i` (the segment is
     stacked without deletes), `None` otherwise. It is derived from the actual mapping,
     not from `has_deletes()` flags, so a custom alive set or any future mapping type
     cannot make it wrong; it is only consulted when the mapping is trivial (stacked).
   - `write_offset_postings`: for a segment with an offset and a field whose serializer
     has no positions (`IndexRecordOption::Basic` or `WithFreqs`), writes whole decoded
     blocks from the block cursor: docs as `doc + base`, freqs copied (or `0` when the
     term has no freqs, as the per-doc loop writes). All other cases (segment with
     deletes, `Shuffled` mapping, field with positions) keep the per-doc loop unchanged.
2. `src/postings/serializer.rs`
   - `PostingsSerializer::write_docs_with_offset` and
     `FieldSerializer::write_docs_with_offset` (+ `FieldSerializer::has_positions`):
     bulk forms of `write_doc`. They fill the 128-doc `Block` in chunks
     (`Block::extend_with_offset`) and call the same `write_block` when it is full, so
     block encoding, skip data and block-max (BlockWAND) metadata are produced by the
     unchanged code from the same values.
3. `src/postings/doc_offset.rs`: `add_offset(dst, src, offset)`, the block remap kernel.
   A portable loop the compiler vectorizes with the baseline SIMD of the target (SSE2 on
   x86_64, NEON on aarch64). No `unsafe`, no runtime detection (see "SIMD dispatch").
4. `benches/merge_segments.rs`: `build_index_with_record_option` and six doc-only /
   freq-only scenarios plus a positions control; `MERGE_BENCH_REMAP_ONLY=1` runs only
   those.

No public API removed; `PostingsSerializer::write_docs_with_offset`,
`FieldSerializer::write_docs_with_offset` and `FieldSerializer::has_positions` are new
`pub` methods on already-public types. No new dependencies. No format change.

## Invariants

1. Bit-exact output: for every term, the sequence of `(doc, term_freq)` pushed into the
   `PostingsSerializer` block is identical to the per-doc loop's, and blocks are flushed
   at the same points, so `.idx`, `.term`, `.pos` and every other file are byte-identical.
2. The fast path applies only when (a) the mapping is stacked, (b) the segment's map is
   a pure offset, (c) the field has no positions serializer. Otherwise nothing changes.
3. The fast path stops exactly where the per-doc loop does: at the first `TERMINATED`
   doc or at the end of a partial (last) block. Docs and freqs are read from the same
   decoder outputs (`docs()` / `freqs()` are prefixes of the arrays `doc(i)` /
   `freq(i)` index). If a block's decoded freqs are shorter than its docs, the block is
   written per doc through `freq(i)`, as the per-doc loop does.
4. `base + doc` cannot overflow: `offset_of_segment_map` checks `base + i` fits for every
   `i < max_doc`, and the block's last (largest) doc is asserted `< max_doc` (the per-doc
   path panics on an out-of-range doc too, by indexing the map).
5. Malformed (unsorted) postings are out of scope: on such input the two paths may differ
   only in whether they panic; on valid segments the output is identical.

## Write (indexing) path

Nothing to change. Without index sorting the recorders write the doc ids they decode
directly; with index sorting `DocIdMapping` is a permutation, not an offset, so there is
no plain-offset case to accelerate.

## SIMD dispatch

The brief asked for runtime dispatch with a scalar fallback. An AVX2 kernel
(`#[target_feature(enable = "avx2")]`, `_mm256_add_epi32` on unaligned 8-lane chunks,
scalar tail, `is_x86_feature_detected!` dispatch) was implemented, property-tested and
measured, then removed because it was slower. Microbenchmark, one 128-doc block per
call, `rustc -O`, this environment (Intel Xeon @ 2.10GHz, AVX2/AVX-512 present, VM):

| kernel | ns / block |
|---|---|
| portable loop (baseline SSE2 auto-vectorized) | 10.3 - 11.8 |
| AVX2 intrinsics, runtime dispatch | 16.9 - 17.4 |
| AVX2 intrinsics, called directly | 17.0 - 17.6 |
| portable loop under `target_feature(avx2)` (auto-vectorized AVX2) | 16.0 - 16.5 |

At merge level the kernel is a small fraction of the work (about 37k blocks for 4.8M
postings: ~0.3 ms out of 8-40 ms either way). The speed-up comes from removing the
per-doc work (map lookup, `Option` branch, per-doc call chain), not from lane width.
The owner may want to repeat the microbenchmark on the workstation; if AVX2 wins there,
the removed kernel is in this branch's history (commit "merge: block remap fast path",
`src/postings/doc_offset.rs`) and can be restored behind the same `add_offset` signature.

## Test evidence

New tests (all pass):
- `postings::doc_offset::tests`: `edge_cases` (empty, single element, lengths around 8,
  16, 128, 256, offsets 0 / 1 / `i32::MAX` / `u32::MAX` with wrap-around),
  `length_mismatch_panics`, proptest `add_offset_matches_reference` (random lengths
  0..300, random and extreme offsets).
- `postings::serializer::tests`: proptest `bulk_offset_write_is_byte_identical`
  (512 cases): random sorted doc lists (0, 1, 127, 128, 129, 256, 257 or 0..600 docs;
  gaps 1, 2, up to 1000, up to 2^20), random term freqs including large ones, random
  offsets, random chunking of the bulk calls (including empty chunks), all three
  `IndexRecordOption`s, freqs recorded or not, with and without a fieldnorm reader
  (block-max scores); compares the closed term's bytes (skip data + blocks + vint tail)
  of bulk vs per-doc writes. `bulk_offset_write_near_u32_max`: last doc at
  `TERMINATED - 1`.
- `index::inverted_index_plugin::block_remap_tests`: builds real indexes with a doc-only
  field, a freq-only field, a positions field (`TEXT`) and an indexed u64, using a small
  vocabulary with non-ASCII words (`été`, `日本`, `straße`) so terms span several
  128-doc blocks; merges the same segments twice (block path, then per-doc path forced
  by a test-only thread-local switch) and compares `.idx`, `.pos`, `.term`,
  `.fieldnorm`, `.fast` and `.store` byte for byte.
  - `block_remap_matches_per_doc_on_fixed_cases`: single segments of 1, 127, 128, 129,
    256, 257, 700 docs; stacked segments including an empty one; mixed segments with and
    without deletes (`StackedWithDeletes`, where segments without deletes still take the
    block path); a fully deleted segment; all segments with deletes. A test-only counter
    asserts the block path was taken (or not) so the comparison is not vacuous.
  - proptest `block_remap_matches_per_doc` (24 cases): 1-4 random segments of 0, 1,
    127, 128, 129 or 0..400 docs of 0-5 words, each with no deletes or deletes of every
    k-th doc.
  - `offset_of_segment_map_detects_offsets`: offset, gap, swap, empty, `u32::MAX` base,
    overflow.

Suites, all on this branch with stable 1.97.0 (x86_64):
- `cargo test -p tantivy` (default features): lib 1373 passed, 0 failed, 8 ignored;
  doctests 53 passed, 2 ignored.
- `cargo test -p tantivy --lib --no-default-features --features
  lz4-compression,mmap,quickwit,zstd-compression` (the fork's core features): 1366
  passed, 0 failed, 8 ignored.
- `cargo test -p tantivy --features failpoints --test failpoints`: 5 passed (includes the
  `FieldSerializer::close_term` fail point).
- `cargo +nightly fmt`: applied. `cargo clippy -p tantivy --all-targets`: no new
  warnings (the remaining ones are pre-existing: `columnar` blockwise_linear derivable
  `Default`, `benches/agg_bench.rs` `drop` of a non-`Drop` value).
- Other workspace crates are untouched by this change and were not re-run.

## Bench (indicative only)

Measured in this cloud container (4 vCPU Xeon @ 2.10GHz VM, shared); run-to-run noise
is large (up to +-50% on identical code). These numbers are indicative only; the real
A/B happens on the owner's workstation.

`MERGE_BENCH_REMAP_ONLY=1 cargo bench --bench merge_segments`: whole merge
(`merge_filtered_segments`, no deletes, output discarded except fieldnorms), 12
tokens/doc. Medians in ms. "before" = base `f82f2bc0` source with the new bench file
(two runs); "after" = this branch (two runs with the since-removed AVX2 kernel, one run
with the final portable kernel; the kernel difference is below the noise at this level).

| scenario | before (ms) | after (ms) | speed-up range | final vs before #2 |
|---|---|---|---|---|
| Basic, 8 seg x 50k docs, vocab 8 | 34.88 / 31.10 | 7.55 / 13.30 / 9.87 | 2.3x - 4.6x | 3.2x |
| Basic, 16 seg x 100k docs, vocab 8 | 157.76 / 141.13 | 41.68 / 43.15 / 44.01 | 3.2x - 3.8x | 3.2x |
| Basic, 8 seg x 50k docs, vocab 1000 | 99.62 / 102.72 | 18.20 / 23.50 / 19.52 | 4.2x - 5.6x | 5.3x |
| WithFreqs, 8 seg x 50k docs, vocab 8 | 44.99 / 43.66 | 18.72 / 20.91 / 34.46 | 1.3x - 2.4x | 1.3x |
| WithFreqs, 16 seg x 100k docs, vocab 8 | 206.62 / 195.35 | 84.02 / 89.35 / 91.52 | 2.1x - 2.5x | 2.1x |
| WithFreqs, 8 seg x 50k docs, vocab 1000 | 142.84 / 126.58 | 33.07 / 34.54 / 40.49 | 3.1x - 4.3x | 3.1x |
| WithFreqsAndPositions (control), 8 x 50k, vocab 8 | 132.38 / 139.94 | 132.56 / 140.85 / 140.10 | 0.9x - 1.1x | 1.0x |

The issue estimated 1.5-3x on doc-only and freq-only fields; the measured whole-merge
gains are in or above that range, and the positions control is flat as expected.
Freq-only gains less than doc-only because `write_block` still computes block-max
scores per doc from fieldnorms on both paths.

## Draft fork-contributions row

| Item | Branch / commits | Upstreamable | Summary |
|---|---|---|---|
| FORK-41 | `cleanroom/simd-2-merge-postings-remap` | yes | Merge: block fast path for remapping postings of stacked segments without deletes (doc ids are `base + doc`) on fields without positions; bulk `write_docs_with_offset` on the postings serializer. Byte-identical output (property-tested against the per-doc path at kernel, serializer and whole-merge level). Indicative 2-5x on whole merges of doc-only / freq-only fields; positions fields unchanged. No unsafe, no new dependencies. |

## Open questions

- AVX2 was slower than the baseline auto-vectorized loop here. Coordinator: the AVX2,
  AVX-512 and NEON re-check is queued for the workstation's #385 timing run (commit
  `22ddd65`, `MERGE_BENCH_REMAP_ONLY=1 cargo bench --bench merge_segments`, base
  `f82f2bc0` against this branch). The portable loop stays on the branch until then.
- Positions fields keep the per-doc path. A block path for them would need bulk position
  copying (positions are delta-encoded per doc and read through `PositionReader`);
  separate item.
- `merged_doc_id_map` (`Vec<Option<DocId>>` of `max_doc` per segment) and the new
  offset check are rebuilt per field. They depend only on the mapping and could be built
  once per merge; left as is to keep the change minimal. Coordinator: follow-up FORK-46,
  in a separate session based on this branch.
- MSRV (resolved by the coordinator): the target is tantivy's own `rust-version = "1.91"`,
  and `Cargo.toml` stays unchanged. The 1.99 in the brief is the indextables workspace
  MSRV; 1.100.1 is only the toolchain P1 was built with. This change builds on stable
  1.97.0 and uses no language or library feature newer than 1.91. It was not compiled
  with a 1.91 toolchain.
- The test-only switch is a thread-local read in `use_block_remap` under `cfg(test)`;
  upstream may prefer another way to force the per-doc path in tests.
- aarch64: `cargo clippy -p tantivy --lib --target aarch64-unknown-linux-gnu
  --no-default-features --features mmap,lz4-compression` is clean. The default features
  (zstd-sys) and the test targets (a C dev-dependency) need a cross C compiler this
  container lacks, so aarch64 tests were not run.
