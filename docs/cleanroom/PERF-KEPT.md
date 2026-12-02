# Kept performance changes (`cleanroom/perf-kept-a95`)

Branch `cleanroom/perf-kept-a95`: the commits of `cleanroom/perf-kept` (built on
`be559806b`), cherry-picked through `cleanroom/perf-kept-274` (on `274fed2c`) onto
`a957161b`, the head of `cleanroom/upstream-main-rebase` that the cleanroom's Slice 59
pins. It
carries the tantivy performance changes that were verified on the owner's workstation
with paired, interleaved, pinned A/B runs, and nothing else. Cloud timings were not
used as evidence.

Every change here is portable Rust: no AVX2/AVX-512 intrinsics, no runtime CPU
dispatch, no new `unsafe`, no format change and no new dependency. The working notes
of the source branches (`SIMD-NOTES.md`, `MERGE-MAP-NOTES.md`,
`MERGE-POSITIONS-NOTES.md`) are not carried, so the code stays upstreamable.

## Changes

### Merge speedups: FORK-41, FORK-46, FORK-47

Source: `cleanroom/merge-positions-block` at `d7279a249`, which merges
`cleanroom/simd-2-merge-postings-remap` (FORK-41) and `cleanroom/merge-docid-map-once`
(FORK-46). Code taken from the source branch without the notes files.

| Item | Source commits | What it does |
|---|---|---|
| FORK-41 | `22ddd655`, `f87940061` | Block remap fast path for stacked segments without deletes: whole decoded 128-doc blocks are remapped by a constant offset (`src/postings/doc_offset.rs`) and written with `FieldSerializer::write_docs_with_offset`. Fields without positions. |
| FORK-46 | `722fbb1b`, `05d85a83` | The merged doc id map is built once per merge instead of once per field. |
| FORK-47 | `40e803ea`, `12db7b43` | Block path for fields with positions: each block's stored position deltas are read in one `PositionReader::read` and written with `write_docs_with_offset_and_positions`. |

Dropped: the AVX2 kernel of `doc_offset` (removed in `f87940061`). The portable loop is
the only path; the compiler vectorizes it with the baseline SIMD of the target.

Tests: the merge proptests in `src/index/inverted_index_plugin.rs`,
`src/postings/serializer.rs` and `src/postings/doc_offset.rs` (block path against the
per-doc path, byte for byte), and the cross-revision digest tool
`tests/merge_output_digest.rs` (`#[ignore]`, run with `MERGE_DIGEST_OUT` on two
revisions and `diff -r`). Bench: `benches/merge_segments.rs`.

Workstation evidence:

- FORK-47: positions-field merges 4.2-5.5x faster; CPU -30%; the unique-terms
  controls are NOISE; no case slower.
- FORK-41: doc-only and freq-only merges 2.2-3.8x faster; task-clock 46.5 s -> 28.2 s.
  On its own it was 1.5% slower on the positions control; FORK-47 replaces that path.
- FORK-46: stacked merges 17-21% faster, sorted merge 3.4% faster; instructions -16%.

### SIMD-1, portable only: block-wise u64 column encoding

Source: `cleanroom/simd-1-columnar-encode`, commit `521e1f635`.

Stats collection, linear and blockwise-linear fitting and bitpacking of u64 fast-field
columns work on blocks of values instead of one value at a time
(`columnar/src/column_values/u64_based/`, `columnar/src/iterable.rs`,
`bitpacker/src/bitpacker.rs`). Scalar reference implementations
(`scalar_reference.rs`) and parity tests (`parity_tests.rs`) check that the output is
the same. Bench: `columnar/benches/bench_serialize_u64.rs`.

Dropped: the AVX-512F/AVX2 runtime dispatch of the min/max kernel (the
`is_x86_feature_detected!` checks, the two `#[target_feature]` variants and the
`unsafe` calls to them, in the kernel and in its test), and the `portable-min-max`
bench feature of `b84558065` that switched the dispatch off. The portable kernel,
which that feature selected, is the only path. The workstation A/B showed the portable
arm captures all of the end-to-end gain; the dispatch added nothing end to end.

Workstation evidence: serialization and columnar merge 2.4-5.4x faster; end to end a
GAIN on the fast-field-only build (0.963), NOISE on the other builds.

### FORK-43 only: BMP `is_alphanumeric` memo in `SimpleTokenizer`

Source: `cleanroom/fork-43-only-arm`, commit `ed4e3b849` (a measurement arm on
`f82f2bc0`), with the tests of `9a3b0c522`.

`SimpleTokenizer` stays char-based. Its `char::is_alphanumeric` calls go through the
`alnum_cache` module: one bit per code point U+0000..=U+FFFF (8 KiB static), filled
lazily 64 code points at a time by calling `char::is_alphanumeric`, so it answers
exactly what std answers. Chars above U+FFFF call std directly. The fill is lock-free
(bits stored, then the chunk's `FILLED` bit set with `Release`; readers `Acquire`).

Tests, from `9a3b0c522` adapted to the char-based tokenizer: the cache against
`char::is_alphanumeric` for every char (fill pass and cached pass); concurrent fill
from four threads; the tokenizer against a reference stream that calls
`char::is_alphanumeric` directly (edge cases, every BMP char plus a sample above,
proptests on mixed, ASCII, arbitrary and long texts). The ASCII block classification
tests of `9a3b0c522` are not carried, since that code is not. Bench:
`simple-tokenize-alice` and `simple-tokenize-non-ascii` in `benches/analyzer.rs`.

Dropped: FORK-42, the SWAR / 64-byte ASCII fast path (`c96d607f7`, `58c47fcd7`). It made
non-ASCII tokenizing 24% slower. The "MEASUREMENT ARM" comment of `ed4e3b849` is
removed.

Workstation evidence: tokenizer on non-ASCII text 5.7x faster, on English 0.82-0.88x
(time ratio); NOISE end to end.

## Merge memory

FORK-46 builds the merged doc id map (`MergedDocIdMap`) once per merge: one
`Option<DocId>` per source doc, as before, kept for the whole postings merge instead of
per field. FORK-41 adds `segment_offsets`, one `Option<DocId>` (8 bytes) per source
segment. Both are built with the first indexed field, so they are allocated for every
merge with at least one indexed field, shuffled (sorted-index) merges included, and not
for a merge of a schema without indexed fields (fast fields only). `segment_offsets`
grows with merge fan-in; a merge memory reservation should count it.

## Review fixes (round 1)

- FORK-47: the per-doc loop sums a block's preceding term frequencies in a `u32`, the
  block path counted in `u64`. A block whose last doc starts at 2^32 or later (for
  example 64 docs at frequency 2^26 and one more) would have read different positions.
  The block path is now taken only when every doc start fits in a `u32`; otherwise the
  block goes per doc with the per-doc loop's own arithmetic.
- SIMD-1: the columnar merge now decodes bitpacked columns with
  `BitUnpacker::get_range`, whose `usize` bit cursor reached 2^32 after the last value
  of a 512 MiB payload and panicked on 32-bit targets with overflow checks. The cursor
  is a `u64` (checked on `i686-unknown-linux-gnu`).
- SIMD-1, intentional divergence on 32-bit targets: with a bitpacked payload over
  512 MiB, the base's scalar `BitUnpacker::get` wraps its `usize` bit offset (in release)
  and reads the wrong value, for example the first value at row 2^26 of a 2^26 + 1 value
  64-bit column. This branch's `get_range` reads the correct value, so its merges differ
  from the base's in that case only. Restoring parity would mean reproducing a wrong
  read, so it is not done; upstream should know this is a fix. 64-bit targets are
  unaffected.
- SIMD-1: the default `Iterable::try_for_each_block` staged `[T; 1024]` on the stack for
  any `T`. It now stages only when that takes at most 16 KiB and hands larger values out
  one at a time.
- Digest test: merge-time filters were looked up by the doc at physical position 0,
  which index sorting changes, so sorted cases could lose their filter on both
  revisions. Filters are now keyed by committed segment id and checked.

## Excluded

- SIMD-4 (`cleanroom/simd-4-block-max`).
- SIMD-5 (`cleanroom/simd-5-sstable-prefix`).
- FORK-42 (ASCII fast path of `SimpleTokenizer`).
- Every AVX2/AVX-512 kernel and runtime CPU dispatch from the source branches.
