# Merge: build the merged doc id map once per merge

Branch `cleanroom/merge-docid-map-once`, off `cleanroom/simd-2-merge-postings-remap`
(`c56f0ffc`). Follow-up to indextables issue #403, SIMD item 2 (see `SIMD-NOTES.md`, open
question 3). This file is a working note for the fork; it is not meant to go upstream.

## Problem

In the postings merge (`src/index/inverted_index_plugin.rs`), `write_postings_for_field`
built, for every indexed field:

- `merged_doc_id_map: Vec<Vec<Option<DocId>>>`: one `Vec<Option<DocId>>` of `max_doc`
  entries per source segment (8 bytes per source doc), filled from
  `doc_id_mapping.iter_old_doc_addrs()`: O(total docs) time and allocation;
- `segment_offsets`: the block remap path's per-segment offset check
  (`offset_of_segment_map`), another O(total docs) pass (stacked mappings only).

Both depend only on the `SegmentDocIdMapping`, which is the same for every field. At 16
segments x 100k docs that is ~12.8 MB allocated, filled and scanned per indexed field.

## What changed

`src/index/inverted_index_plugin.rs` only:

- New private `struct MergedDocIdMap { per_segment, segment_offsets }` with
  `MergedDocIdMap::new(readers, doc_id_mapping)`: the same code as before, moved out of
  `write_postings_for_field` unchanged (same fill loop, same `use_block_remap` gate, same
  `offset_of_segment_map`).
- `write_postings_merge` holds an `Option<MergedDocIdMap>` and builds it lazily, on the
  first indexed field (`merged_doc_id_map_for_field`), so a schema without indexed fields
  still builds nothing. Every field gets `&MergedDocIdMap`; the shuffled path's
  `PostingsMerger::new` borrows `per_segment` as before (its signature is unchanged).
- `write_postings_for_field` takes `&MergedDocIdMap` instead of building it. The rest of
  the function is unchanged.
- Test-only (`cfg(test)`, thread-local like the existing `FORCE_PER_DOC_REMAP`):
  `with_map_per_field` drops the cached map before every field (the former behavior),
  and `take_merged_map_builds` counts builds.

No public API change, no format change, no new `unsafe`, no new dependencies.

Also added: `tests/merge_output_digest.rs` (ignored cross-revision tool, below) and
many-indexed-fields scenarios in `benches/merge_segments.rs`
(`MERGE_BENCH_MANY_FIELDS_ONLY=1` runs only those).

## Invariants

1. Bit-exact output: the map and offsets handed to each field are equal, element for
   element, to what the field built itself before (same inputs, same deterministic code);
   the map is never mutated after construction (shared by `&`).
2. `per_segment.len() == readers.len()` and `per_segment[s].len() == readers[s].max_doc()`
   (debug-asserted on the first); `segment_offsets.len() == readers.len()`.
3. `segment_offsets[s]` is `Some` only when the mapping is stacked (`is_trivial()`) and
   the segment's map is a pure offset; it is `None` for every segment of a shuffled
   (sorted) mapping, exactly as before.
4. Field order, error propagation and early returns are unchanged. The only reordering:
   the map is now built before the first indexed field opens its term streams instead of
   after; neither step has side effects on the output.
5. Memory: the map now lives for the whole postings merge instead of one field at a time.
   It was already the size of one map at any instant, so the peak is unchanged (measured,
   below); total bytes allocated drop by `(indexed fields - 1) x 8 x sum(max_doc)`.

## Test evidence

New tests:

- `index::inverted_index_plugin::merged_doc_id_map_tests` (in-tree):
  - schema with five indexed fields of different kinds (`Basic` text, `WithFreqs` text,
    `TEXT` with positions, indexed u64 `id`, indexed + fast u64 `sort`) and a stored-only
    field; small vocabulary with non-ASCII words so terms span several 128-doc blocks;
  - each case is merged four ways: map once (new), map per field (former behavior), and
    both again with the block remap forced off; `.idx`, `.pos`, `.term`, `.fieldnorm`,
    `.fast` and `.store` compared byte for byte; the build counter must be 1 for "map
    once" and 5 (one per indexed field) for "map per field", so the comparison is not
    vacuous;
  - `map_once_matches_per_field_on_fixed_cases`: unsorted and sorted; block-boundary sizes;
    writer deletes; merge-time alive sets that remove some docs or all docs of a segment
    (an empty segment in the merge); a segment fully deleted by the writer;
  - proptest `map_once_matches_per_field` (32 cases): 1-5 segments of 0, 1, 127, 128, 129
    or 0..400 docs with random words and sort keys; each segment unfiltered, with writer
    deletes (every k-th doc) or with a merge-time filter (k = 1 empties it); sorted or not.
  - Mutation check: corrupting the per-field map in the test-only rebuild mode makes both
    tests fail.
- `tests/merge_output_digest.rs` (`#[ignore]`, public API only): seeded random segment
  sets (1-6 segments of 0-700 docs; 8 fields, 7 indexed: `Basic`, `WithFreqs`, `TEXT`,
  u64, i64, sort u64, JSON text; writer deletes; merge-time filters incl. emptying;
  ascending/descending index sort) merged with `merge_filtered_segments`; every merged
  file written to `$MERGE_DIGEST_OUT/case_<n>/`. Run on the base `c56f0ffc` (the file
  copied into a worktree) and on this branch, 2000 seeds each:
  2000 cases, 1851 non-empty merges of 5093 source segments; 593 sorted, 1227 with writer
  deletes, 764 with a merge-time filter, 233 with a segment emptied by the filter.
  `diff -r` of the two output trees: **identical** (also identical at 300 seeds; two runs
  on the same revision are identical, so the dump is deterministic).

Suites (stable 1.97.0, x86_64, this container):

- `cargo test -p tantivy` (default features): lib 1375 passed, 0 failed, 8 ignored (base:
  1373 + the 2 new tests); `merge_output_digest` 1 ignored (by design); doctests 53
  passed, 2 ignored.
- `cargo test -p tantivy --lib --no-default-features --features
  lz4-compression,mmap,quickwit,zstd-compression` (the fork's core features): 1368
  passed, 0 failed, 8 ignored.
- `cargo test -p tantivy --features failpoints --test failpoints`: 5 passed.
- `cargo +nightly fmt`: applied. `cargo clippy -p tantivy --all-targets`: no new warnings
  (the two remaining are pre-existing: `columnar` blockwise_linear derivable `Default`,
  `benches/agg_bench.rs` `drop` of a non-`Drop` value).
- MSRV: `cargo +1.91 check -p tantivy --all-targets` (1.91.1) builds clean.
- Other workspace crates are untouched and were not re-run.

During the first full-suite run the new proptest failed on a harness bug, not a merge
difference: a segment whose writer deletes (every k-th doc, k > 1) happened to remove all
its docs is dropped by the index, and the test's per-segment bookkeeping only expected
that for k = 1. Fixed in the test; 400 proptest cases then passed.

## Bench (indicative only)

Measured in this cloud container (4 vCPU Xeon @ 2.10GHz VM, shared); run-to-run noise is
large. Indicative only; the real A/B belongs on the owner's workstation.

`MERGE_BENCH_MANY_FIELDS_ONLY=1 cargo bench --bench merge_segments`: whole merge
(`merge_filtered_segments`, no deletes, output discarded except fieldnorms) of 16 segments
x 100k docs, one token per field from a vocabulary of 4. "before" = base `c56f0ffc` with
this branch's bench file; runs interleaved before/after/before/after. Medians; "Memory" is
binggan's peak allocation during one merge.

| scenario | before (ms) | after (ms) | change | peak before / after |
|---|---|---|---|---|
| Basic, 16 fields | 239.0 / 238.5 | 193.5 / 190.9 | -19.5% | 78.4 MB / 78.4 MB |
| Basic, 32 fields | 413.7 / 396.2 | 303.5 / 302.5 | -25.2% | 129.7 MB / 129.7 MB |
| WithFreqs, 16 fields | 306.6 / 314.2 | 262.8 / 252.7 | -17.0% | 78.4 MB / 78.4 MB |
| sorted Basic, 16 fields (shuffled path) | 1331.7 / 1294.6 | 1339.6 / 1316.3 | ~0 (noise) | 78.4 MB / 78.4 MB |

("change" compares the means of the two medians.) The saving is ~3 ms per avoided
rebuild at 1.6M source docs (~45 ms for 16 fields, ~100 ms for 32), close to the cost of
filling and scanning 12.8 MB. On the sorted merge it is the same absolute amount but
below the noise of a 1.3 s merge dominated by the per-doc heap merge.

Peak allocation is unchanged, as expected: before, each field's map was freed before the
next one was allocated, so one map was live at a time either way. What drops is the total
allocated: (fields - 1) x 12.8 MB, i.e. ~192 MB less over a 16-field merge and ~397 MB
over a 32-field one (derived, not measured: binggan reports peak only, and a counting
allocator would need an `unsafe impl GlobalAlloc`, which this change avoids).

## Draft fork-contributions row

| Item | Branch / commits | Upstreamable | Summary |
|---|---|---|---|
| FORK-46 | `cleanroom/merge-docid-map-once` | yes | Merge: build the old-to-new doc id map (`Vec<Option<DocId>>` per source segment) and the block remap offset check once per merge instead of once per indexed field; shared read-only by every field and the shuffled path's `PostingsMerger`. Byte-identical output (in-tree proptest map-once vs per-field rebuild across deletes, empty segments, index sorting, five indexed fields; 2000-seed cross-revision dump identical). Indicative -17 to -25% whole-merge time on 16-32 indexed fields x 1.6M docs; peak memory unchanged; total allocation down by (fields - 1) x 8 bytes x source docs. No unsafe, no new dependencies, no API or format change. |

For upstream the change stands on its own: the per-field rebuild predates the fork; only
`segment_offsets` (from the block remap item) would be dropped from `MergedDocIdMap` if
this goes up without SIMD item 2.

## Open questions

Status 2026-12-01: the owner approved every recommended option below (keep the test-only
switch on the fork and drop it upstream; keep `merge_output_digest` on the fork only; map
shrinking is a separate item; sorted merges need no action; re-bench on the workstation).

1. Test-only switch. `with_map_per_field` is a `cfg(test)` thread-local, like the block
   remap's `FORCE_PER_DOC_REMAP`. Recommended: keep it for the fork, and for upstream
   drop both switches and keep only the cross-revision digest evidence (the change is a
   pure hoist). Alternative: a `#[doc(hidden)]` merge option, which touches API.
2. `tests/merge_output_digest.rs`. Recommended: keep it on the fork as an ignored tool;
   it is cheap and reusable for any future merge change. Leave it out of an upstream PR.
3. Peak memory. Unchanged here because one map was already live at a time. A further
   step would shrink the map itself: `Option<DocId>` is 8 bytes; a `u32` with a sentinel
   (`TERMINATED`, never a valid new doc id) halves it, and stacked segments without
   deletes need no map at all (the offset suffices). Recommended: a separate item, since
   it changes `next_mapped_doc` / `PostingsMerger` and needs its own bit-exact proof.
4. Sorted merges see no measurable gain (dominated by the per-doc heap merge); no action
   proposed.
5. Bench numbers come from a shared 4-vCPU VM; repeat on the workstation before quoting.
