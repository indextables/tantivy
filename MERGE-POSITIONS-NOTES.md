# Merge: block path for fields with positions (FORK-47)

Branch `cleanroom/merge-positions-block`, off `cleanroom/simd-2-merge-postings-remap`
(`d62399f`, FORK-41), with `cleanroom/merge-docid-map-once` (FORK-46, `40ed917`)
merged in (no rebase). This file is a working note for the fork; it is not meant to go
upstream.

## Problem

FORK-41 added a block path to the stacked merge (`write_offset_postings` in
`src/index/inverted_index_plugin.rs`). It writes whole decoded 128-doc blocks for a
source segment without deletes, but only for fields without positions. Fields with
positions (the default `TEXT`, `WithFreqsAndPositions`) kept the per-doc loop:
`next_mapped_doc` -> `postings.positions()` -> `DeltaComputer::compute_delta` ->
`write_doc`. Positions are about 80% of such a merge. The per-doc loop:

- finds each doc's read offset by re-summing the freqs of every earlier doc in the block;
- turns the stored deltas into absolute positions, which `DeltaComputer` turns straight
  back into the same deltas;
- pays the full per-doc call chain.

## What changed

- `src/index/inverted_index_plugin.rs`
  - `can_write_offset_postings`: the block path now also takes a field with positions,
    when the term has no freqs (then no positions are written, as in the per-doc loop)
    or the postings carry a position reader. A field with positions and freqs but no
    position reader keeps the per-doc path.
  - `write_offset_postings`: for a field with positions, `write_block_with_positions`
    reads each block's `sum(freqs)` stored deltas in one `PositionReader::read` at
    `block_cursor.position_offset()`, and writes docs, freqs and deltas in one call.
    A block above `MAX_POSITIONS_PER_READ` (16,384) positions is read in chunks of whole
    docs; a single doc above the cap is read alone, as the per-doc path does. The
    malformed-block fallback (freqs shorter than docs) reads per doc through the same
    offsets as the per-doc loop.
- `src/postings/serializer.rs`: `FieldSerializer::write_docs_with_offset_and_positions`,
  the bulk form of `write_doc` for any field. The FORK-41 `write_docs_with_offset` is
  unchanged.
- `src/postings/segment_postings.rs`: `pub(crate) fn block_cursor_and_position_reader`.
- `benches/merge_segments.rs`: `MERGE_BENCH_POSITIONS_ONLY=1` runs the positions group
  (three positions cases, plus the all-unique-terms case for positions, doc-only and
  freq-only fields). `MERGE_BENCH_POSITIONS_ONLY=unique` runs only the unique-terms
  positions case.

No format change, no `unsafe`, no new dependencies. Segments with deletes and shuffled
(sorted-index) merges keep the per-doc path, as in FORK-41.

## Invariants

1. Byte-identical `.pos`, `.idx`, `.term` (including `TermInfo.positions_range`) and
   every other file.
   - For doc `i` of a block, the per-doc loop reads `freq(i)` stored deltas at
     `position_offset() + sum(freqs[..i])`. It cumulative-sums them into absolute
     positions, and `DeltaComputer` subtracts them back, so it writes the stored deltas.
   - The deltas it writes for a block are therefore the block's `sum(freqs)` stored deltas
     starting at `position_offset()`, which is exactly what the block path reads.
   - `PositionSerializer::write_positions_delta` only appends to a 128-value buffer and
     flushes it when full. Its output, and `written_bytes()` at `new_term` / `close_term`,
     depend only on the concatenated delta stream, not on how it is split into calls.
   - The postings stream is FORK-41's `write_docs_with_offset`, already proven
     byte-identical. The skip data's `total_term_freq` comes from the same freqs.
2. The bulk method checks that `position_deltas.len() == sum(term_freqs)`, as
   `write_doc` checks it per doc.
3. Memory: the reused positions buffer holds at most
   `max(MAX_POSITIONS_PER_READ, largest single tf)` values. The per-doc path holds one
   doc's positions.
4. Malformed input (positions stream shorter than the freqs say) is out of scope, as in
   FORK-41 invariant 5: both paths panic, possibly at different docs.

## The unique-terms case (coordinator requirement: not slower)

The assessment prototype measured 14–19% slower on 8 x 50k docs with every term unique
(one doc per term). This implementation does not reproduce that. Medians (s), run
interleaved from two saved binaries, base (`c369041`, FORK-41 + FORK-46) vs this branch:

| run | before | after |
|---|---|---|
| full positions group, round 1 | 2.761 | 2.893 |
| full positions group, round 2 | 2.732 | 2.691 |
| unique only, 4 alternating rounds | 2.789 / 2.852 / 2.924 / 2.752 | 2.830 / 2.808 / 2.815 / 2.771 |
| mean of 6 | 2.802 | 2.801 |

Why there is nothing to remove: for a one-doc posting list the block path does the same
work as the per-doc path, one `PositionReader::read` and one positions write per doc. It
adds only a few slice checks and skips the absolute/delta round trip. The prototype's
code was discarded, so the cause of its 14–19% cannot be pinned down; its own baseline
spread (2.74–2.84 s) and the per-run spread seen here (2.56–3.51 s ranges) are
comparable in size. No sparse-block fallback was added, because no regression was
measured and an untested threshold would be one more path to prove byte-identical.

## Test evidence

New tests, all passing:

- `postings::serializer::tests::bulk_write_with_positions_is_byte_identical`
  (proptest, 256 cases).
  - Input: 1–3 terms of 0–300 docs; tf mostly 1–3, sometimes up to 299; random deltas;
    random offsets; bulk chunk sizes 1, 128 or random.
  - Varies all three record options, and freqs recorded or not.
  - Compares the term dictionary, postings and positions bytes of bulk vs per-doc
    `write_doc`.
- `index::inverted_index_plugin::positions_block_tests`: whole merges done twice (block
  path, then per-doc path forced by the test-only switch), comparing `.idx`, `.pos`,
  `.term`, `.fieldnorm`, `.fast` and `.store` byte for byte.
  - Schema: doc-only, freq-only, positions (`TEXT`), raw-tokenized positions, a JSON
    `TEXT` field, an indexed and fast u64 id, and a fast sort key.
  - Words include non-ASCII (`été`, `日本`, `straße`).
  - `positions_block_boundaries`: per-block position counts below, at and above 128,
    including positions ending exactly on a 128 boundary (128 x tf 1, 64 x tf 2).
  - `positions_read_in_chunks_for_long_docs`: docs above `MAX_POSITIONS_PER_READ`
    (read alone) and a block whose total is above it.
  - `positions_with_deletes_and_empty_segments`: mixed deleted and clean segments, an
    empty segment, a fully deleted segment; all-deleted inputs use the per-doc path only.
  - `positions_with_sorted_index`: disjunct sorted segments (stacked, block path taken);
    interleaved keys ascending and descending (shuffled, per-doc only).
  - Proptest `positions_block_path_matches_per_doc` (24 cases): 1–4 random segments of
    0, 1, 64, 128, 129 or 0–299 docs, some with long repeated-word docs, random deletes,
    and sort None / Asc / Desc.
  - A call counter asserts whether the block path ran, so no comparison is vacuous.
- Mutation check: adding 1 to one delta in the single-read path fails 7 merge tests
  (FORK-41's `block_remap_tests` now cover positions too). The same change in the
  chunked path fails `positions_read_in_chunks_for_long_docs`. Both mutations were
  reverted.

Suites on this branch (stable 1.97.0, x86_64):

- `cargo test -p tantivy` (default features): lib 1381 passed, 0 failed, 8 ignored;
  doctests 53 passed, 2 ignored. The `merge_output_digest` integration test (FORK-46) is
  ignored by design.
- `cargo test -p tantivy --lib --no-default-features --features
  lz4-compression,mmap,quickwit,zstd-compression`: 1374 passed, 0 failed, 8 ignored.
- `cargo test -p tantivy --features failpoints --test failpoints`: 5 passed.
- Formatting and lint:
  - `cargo +nightly fmt` applied.
  - `cargo clippy -p tantivy --all-targets`: no new warnings (only the pre-existing
    `columnar` and `agg_bench` ones).
  - aarch64 `cargo clippy -p tantivy --lib --no-default-features --features
    mmap,lz4-compression`: no new warnings.
  - `cargo +1.91 check -p tantivy --all-targets` (MSRV 1.91): clean.

## Bench (indicative only)

Measured in this cloud container (4 vCPU shared Xeon VM, run-to-run noise up to ±50%);
the real A/B happens on the owner's workstation. Command:
`MERGE_BENCH_POSITIONS_ONLY=1 cargo bench --bench merge_segments`. Each run is a whole
merge (`merge_filtered_segments`, no deletes, 8 segments). Medians in ms, two rounds
each, base `c369041` (FORK-41 + FORK-46) vs this branch.

| scenario | before (ms) | after (ms) | speed-up range |
|---|---|---|---|
| positions, 50k docs/seg, 12 tokens, vocab 8 | 127.9 / 145.5 | 26.6 / 25.4 | 4.8x – 5.7x |
| positions, 50k docs/seg, 12 tokens, vocab 1000 | 256.9 / 264.2 | 46.7 / 43.0 | 5.5x – 6.1x |
| positions, 20k docs/seg, 100 tokens, vocab 5000 | 668.5 / 704.1 | 146.4 / 138.7 | 4.6x – 5.1x |
| positions, 50k docs/seg, 8 tokens, all terms unique | 2761 / 2732 | 2893 / 2691 | ~1.0x (mean of 6: 2802 vs 2801) |
| doc-only, all terms unique (control) | 1731 / 1664 | 1717 / 1698 | ~1.0x |
| freq-only, all terms unique (control) | 2587 / 2323 | 2479 / 2378 | ~1.0x |

## Draft fork-contributions row

| Item | Branch | Upstreamable | Summary |
|---|---|---|---|
| FORK-47 | `cleanroom/merge-positions-block` | yes | Merge: extend the stacked-merge block path (FORK-41) to fields with positions. Each 128-doc block's stored position deltas are read in one `PositionReader::read` and written in one call, skipping the per-doc absolute/delta round trip. Byte-identical output, property-tested against the per-doc path at serializer and whole-merge level (deletes, sorted index, JSON, mixed record options, empty segments, long docs). Indicative 4.6–6.1x on whole merges of positions fields; the unique-terms case is unchanged. No unsafe, no new dependencies. Depends on FORK-41: proposed upstream only after FORK-41 is accepted (coordinator ruling). Merges FORK-46. Merge gated on workstation verification of the speed-up. |

## Decisions

- Upstream order (coordinator): FORK-47 follows FORK-41 and is proposed only after
  FORK-41 is accepted. It builds on FORK-41's `write_offset_postings` and
  `write_docs_with_offset`.
- `MAX_POSITIONS_PER_READ` (16,384 values, 64 KiB) stays as is (coordinator). Any value
  gives identical bytes; only peak buffer size and the number of reads change.
- Owner rule: no fork performance change merges until its speed-up is verified on the
  workstation with paired, interleaved, pinned runs. The FORK-41, FORK-46 and FORK-47
  merge A/Bs are queued there; a change that does not verify is dropped. The numbers in
  this file are indicative only until then.
