# SIMD item 4: block-max per 128-doc block

Branch `cleanroom/simd-4-block-max`, base `cleanroom/upstream-main-rebase` at `f82f2bc0`
(upstream tantivy `c65588c2` plus the fork patches; see `PORT-NOTES.md`). Item 4 of
indextables issue #403. Not meant to go upstream as a file; the code commit is.

## What changed

`PostingsSerializer::write_block` (`src/postings/serializer.rs`) writes, for each full block of
128 documents of a term with frequencies, the block-WAND pair `(fieldnorm_id, term_freq)` of the
document with the largest BM25 term-frequency factor
`tf_factor = tf / (tf + norm[fieldnorm_id])`. Both the indexing path
(`postings_writer` -> `recorder` -> `FieldSerializer::write_doc`) and the merge path
(`index/inverted_index_plugin.rs` -> `FieldSerializer::write_doc`) reach it, so one change
covers both.

Before: an `Iterator::max_by` fold whose comparator called `tf_factor` on both sides, so each
block computed ~254 `tf_factor`s (254 `f32` divisions) on a serial comparison chain.

After (`src/postings/block_max.rs`):

- `FieldNormReader::fieldnorm_ids(doc_ids, out)` (new, `pub(crate)`) reads the block's
  fieldnorm ids, with the reader variant matched once per block instead of once per doc.
- `last_max_position` computes **one `tf_factor` per document** and keeps, per lane, the maximum
  and the last position holding it (update on `>=`), plus a NaN flag:
  - **AVX2** kernel (runtime `is_x86_feature_detected!("avx2")`): 8 lanes, norms gathered with
    `_mm256_i32gather_ps` from the 256-entry table, `>=` blend of maxima and positions;
  - **portable** kernel (any target, used on aarch64 and on x86_64 without AVX2): 8 independent
    lane accumulators written as branch-free selects so LLVM can vectorize them.
- Lanes are merged by (greatest maximum, then greatest position).
- If any factor is NaN, `block_wand_max_reference` (the old fold, kept verbatim) is replayed.
- `Bm25Weight::tf_norm_cache()` (new, `pub(crate)`) exposes the existing 256-entry norm table.

Commits:
- `bfe9c17` Fix the unstable bench build (`rand::distributions` -> `rand::distr`, rand 0.9).
  Pre-existing breakage on the base; needed to run the in-crate `#[bench]`es. Upstreamable on its
  own.
- `4c5bfb9` the block-max change, its tests and its micro bench.
- the commit adding this file: a write-path bench (`postings::serializer::bench`) and these notes.

No new dependency. New `unsafe`: only inside `block_max::avx2` (unaligned loads/stores, the gather)
and the one call into it; each block has a `SAFETY` comment.

## Invariants (why the output is byte-identical)

1. **Same winner.** `max_by` replaces the running candidate unless it compares `Greater` than the
   next element. Without NaN, `partial_cmp` is a total preorder (`-0.0 == 0.0`), so the fold
   returns the *last* element equal to the maximum. A lane updating on `>=` ends on its last
   position holding its maximum; the last position of the global maximum is the greatest position
   among the lanes whose maximum equals the global one. Ties between distinct
   `(fieldnorm_id, term_freq)` pairs therefore resolve to the same document as before.
2. **Same factors, bit for bit.** Every kernel evaluates the same IEEE-754 expression as
   `Bm25Weight::tf_factor`: `tf as f32` (round to nearest), one add, one divide, no FMA, no
   reassociation. AVX2 converts `u32 -> f32` as `hi * 65536 + lo` (exact halves, exact product,
   a single rounding in the add), which equals `as f32` for every `u32`, including `>= 2^31` where
   a signed `cvtepi32_ps` would be wrong. LLVM auto-vectorization of the portable kernel never
   changes IEEE results (no fast-math).
3. **NaN.** NaN factors (reachable when `avg_fieldnorm == 0`: `norm[0] = 0/0`) make the old
   comparator non-transitive; any NaN in the block sends the block to the verbatim old fold.
4. **Infinities / negative norms / all-equal blocks** need nothing special: comparisons and `==`
   behave as in the fold (covered by tests with `avg_fieldnorm` in {0, -0, subnormal, MIN_POSITIVE,
   1e30, MAX, +inf, negative, NaN, arbitrary bits}).
5. **Panics.** An out-of-range doc id still panics (array-backed reader) or not (constant reader)
   exactly as before. New asserts: `doc_ids.len() == term_freqs.len()` and `len <= 128`, both true
   by construction in `write_block`. Empty blocks return `None` as the fold did (`write_block`
   never passes one).
6. Partial (vint-encoded) tail blocks never had block-max data; unchanged.

## Test evidence

New tests (all in `tantivy` lib):
- `postings::block_max::tests`
  - `proptest_block_wand_max_general` / `_ties` / `_full_blocks` (2,000 cases each): random block
    lengths 0..=128, fieldnorm ids (small domain, any `u8`, {0,1,127,128,254,255}), term freqs
    (small, any `u32`, and {0, 1, 2, 2^24-1, 2^24, 2^24+1, 2^24+3, 2^31-1, 2^31, 2^31+1,
    u32::MAX-1, u32::MAX}), `avg_fieldnorm` (normal, special values above, any bits). Each case
    compares `block_wand_max` and every kernel (`Auto`, `Scalar`, `Avx2`) with the reference fold.
  - Deterministic: `empty_block`; `every_length_with_the_maximum_at_every_position` (all 1..=128
    lengths x positions); `all_equal_picks_the_last_document`; `distinct_pairs_with_the_same_factor`
    (avg = +inf: every fieldnorm id ties); `nan_factors_replay_the_reference` (NaN at first,
    middle, last position, every length); `extreme_term_freqs`; `constant_fieldnorm_reader`.
- `postings::serializer::tests::proptest_postings_bytes_match_reference_block_max` (500 cases):
  serializes a whole term (1..=1000 docs, so several full blocks plus a vint tail) twice, once with
  the reference fold and once with the new path, in `WithFreqs` and `WithFreqsAndPositions`, and
  asserts the output bytes (doc ids, tfs, skip data with block-max) are identical. (A `#[cfg(test)]`
  field on `PostingsSerializer` selects the reference fold.)
- Non-ASCII input is not relevant: the inputs are integers and floats.

Mutation checks (each applied alone, each made the new tests fail, then reverted):
signed `cvtepi32_ps` instead of the exact unsigned conversion; AVX2 `>` instead of `>=`;
portable `>` instead of `>=`; lane merge preferring the first tie; AVX2 ignoring NaN.

Suites (this environment: 4 vCPU Intel Xeon @ 2.1 GHz with AVX2/AVX-512, Linux x86_64):
- `cargo test --workspace` (stable 1.97.0): **2274 passed, 0 failed, 10 ignored**. This branch adds
  10 tests; the P1 report gave 2263 at `eb2b47c9` (a different head and toolchain), so that
  count is not an exact baseline.
- aarch64 (`--target aarch64-unknown-linux-gnu`, run under `qemu-aarch64`, portable kernel):
  `cargo test --lib -- block_max serializer::tests term_scorer block_wand`: **26 passed, 0 failed**
  (2 ignored, pre-existing).
- `cargo +1.91 check --lib --tests` (the `rust-version` in `Cargo.toml` is 1.91): clean.
  `cargo +1.99 check --lib --tests` and `cargo +1.99 test --lib -- block_max serializer::tests`
  (Rust 1.99.1, the MSRV named in the task): clean, 12 passed. Nothing used needs more than 1.91
  (`#[target_feature]` on an `unsafe fn`, safe `std::arch` value intrinsics inside it).
- `cargo clippy --all-targets`: the same 2 warnings as on the base (both pre-existing, in
  `tantivy-columnar` and `benches/agg_bench.rs`); none in touched files.
  `cargo +nightly clippy --lib --tests --features unstable`: nothing in touched files.
- `cargo +nightly fmt`: applied.

Observed, unrelated, not changed: with positions, `write_block` sums a block's term frequencies
into a `u32` (`sum_freq`), which overflows (debug panic) when a block's tfs sum past `u32::MAX`.
Unreachable in practice (positions bound tf); the serializer proptest clamps tfs to 2^24 in that
mode. The coordinator is opening an indextables issue; filing upstream is the owner's call.

Repro (base and branch alike; run in a debug build, e.g. as a test in `src/postings/serializer.rs`):

```rust
let reader = FieldNormReader::for_test_from_ids(vec![10u8; 128]);
let mut s = PostingsSerializer::new(10.0, IndexRecordOption::WithFreqsAndPositions, Some(reader));
s.new_term(128, true);
for doc in 0..128u32 {
    s.write_doc(doc, 1 << 25); // 128 * 2^25 = 2^32 > u32::MAX
}
// panics in write_block: "attempt to add with overflow" (the `.sum()` of term_freqs);
// a release build wraps silently and writes a wrong total_term_freq into the skip data.
```

## Bench numbers (indicative only)

Measured in this cloud container (shared, noisy VM; 4 vCPU Xeon @ 2.1 GHz). Indicative only;
the real A/B belongs on the owner's workstation.

### Micro: one full block (`cargo +nightly bench --features unstable --lib -- block_wand_max`)

In-crate `#[bench]`es (`postings::block_max::bench`), fixture: 128 sorted random docs out of a
100k-doc segment, fieldnorm ids 5..60, Zipf-ish tfs. `reference` is the old code path (the
"before"), `auto` is what `write_block` now calls (fieldnorm lookups included in both).
The two `kernel_*` rows exclude the fieldnorm lookups.

| bench | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| `bench_block_wand_max_reference` (before) | 272 ns | 271 ns | 269 ns |
| `bench_block_wand_max_auto` (after, AVX2 picked) | 131 ns | 130 ns | 130 ns |
| `bench_block_wand_max_kernel_avx2` (no fieldnorm lookups) | 74 ns | 75 ns | 75 ns |
| `bench_block_wand_max_kernel_scalar` (portable, no fieldnorm lookups) | 116 ns | 116 ns | 118 ns |

About 2.1x on the block-max step itself. Earlier designs that did not make the cut (the same
bench): store all scores then reverse-scan for the maximum (AVX2 kernel 150 ns, auto 219 ns);
scalar norm loads instead of the AVX2 gather (auto 250 ns); portable kernel with one running max
(290 ns, slower than the reference).

Write path, same binary, `postings::serializer::bench` (one term in every 4th doc of a 1M-doc
segment, `WithFreqs`: 2048 full blocks per iteration; the reference fold is selected by the
`#[cfg(test)]` switch):

| bench | run 1 | run 2 |
|---|---:|---:|
| `bench_serialize_term_block_max_reference` (before) | 1.66 ms | 1.58 ms |
| `bench_serialize_term_block_max` (after) | 1.27 ms | 1.22 ms |

About -23% on serializing a frequent term's postings (~180 ns per block).

### End to end: `cargo bench --bench merge_segments` (binggan, median of the bench's runs)

Base `f82f2bc` vs branch, same machine, release. Runs 1-2 in order base, branch; runs 3-4 in order
branch, base, pinned with `taskset -c 2`.

Median per merge (8 scenarios: 4 unsorted then 4 sorted; `seg x docs/seg, vocab`):

| scenario | base r1 | base r2 | base r3* | base r4* | branch r1 | branch r2 | branch r3* | branch r4* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 x 50k, vocab 8 | 167 ms | 161 ms | 164 ms | 175 ms | 165 ms | 166 ms | 174 ms | 163 ms |
| 16 x 50k, vocab 8 | 320 ms | 332 ms | 334 ms | 339 ms | 327 ms | 354 ms | 389 ms | 333 ms |
| 16 x 100k, vocab 8 | 676 ms | 676 ms | 661 ms | 670 ms | 718 ms | 705 ms | 714 ms | 715 ms |
| 8 x 50k, vocab 3.2M | 3.28 s | 3.25 s | 3.43 s | 3.21 s | 3.20 s | 3.42 s | 3.36 s | 3.32 s |
| sorted 8 x 50k, vocab 8 | 340 ms | 353 ms | 352 ms | 340 ms | 349 ms | 357 ms | 342 ms | 341 ms |
| sorted 16 x 50k, vocab 8 | 701 ms | 728 ms | 782 ms | 732 ms | 768 ms | 747 ms | 748 ms | 729 ms |
| sorted 16 x 100k, vocab 8 | 1.46 s | 1.46 s | 1.62 s | 1.45 s | 1.48 s | 1.61 s | 1.52 s | 1.50 s |
| sorted 8 x 50k, vocab 3.2M | 3.53 s | 3.62 s | 3.92 s | 3.55 s | 3.54 s | 3.70 s | 3.65 s | 3.63 s |

\* pinned to one core; a `cargo +1.99 check` overlapped the start of branch r3.

Expected effect: with vocab 8 every term hits nearly every doc, so 16 x 100k writes ~100k full
blocks; at ~0.15-0.2 us saved per block that is ~15-20 ms of ~670 ms (2-3%), below this machine's
run-to-run noise. Most scenarios are flat. **16 x 100k unsorted came out ~6% slower on the branch
in all four runs.** To check whether that is the algorithm, the same scenario alone was rebuilt
(a local, uncommitted copy of `benches/merge_segments.rs` with only that scenario) for three
binaries and run interleaved:

| binary | r1 | r2 | r3 |
|---|---:|---:|---:|
| base `f82f2bc` | 677 ms | 670 ms | 698 ms |
| branch `4c5bfb9` | 662 ms | 644 ms | 672 ms |
| branch with `write_block` forced to the old fold | 732 ms | 722 ms | 695 ms |

Here the branch is 2-5% faster than the base and faster than itself with the old fold. So the
gap in the full-bench binary is most likely code-layout or build sensitivity of that binary, not
the block-max computation. It needs the workstation A/B to settle (ideally with `perf stat`
instruction counts, not available here).

## Fork-contributions rows (for the indextables repo)

The bench-build fix is listed on its own: upstream may want it as a separate trivial PR.

| ID | Upstreamable | Summary |
|---|---|---|
| FORK-44 | yes | Postings serializer: block-max (block-WAND) metadata computed with one `tf_factor` per doc and a lane-wise max/last-position (AVX2 with runtime detection, portable 8-lane fallback; NaN falls back to the original fold). Byte-identical skip data, proven by proptests against the original fold. Commits `4c5bfb9` (change, tests, micro bench) and `09b99bb` (write-path bench, notes). Branch `cleanroom/simd-4-block-max`. |
| FORK-44 (separate commit) | yes | `bfe9c17`: fix the `unstable` bench build after rand 0.9 (`rand::distributions` -> `rand::distr`, one line in `src/termdict/fst_termdict/merger.rs`). Candidate for its own trivial upstream PR. |

## Coordinator decisions (2026-12-01, on `09b99bb8`)

1. **Accepted as is**, pending the workstation A/B. The coordinator queued `merge_segments` (the
   16 x 100k unsorted scenario interleaved, plus the full run) and the serializer bench
   (`postings::serializer::bench`), with `perf stat`.
2. **aarch64:** keep the portable kernel. NEON only as a follow-up, and only if a real ARM run
   shows the portable path matters.
3. **MSRV:** keep `rust-version = "1.91"`, unchanged.
4. **`sum_freq` overflow:** nothing goes upstream without the owner's approval. The coordinator
   opens an indextables issue; repro above under test evidence.
5. **`#[cfg(test)]` seam** on `PostingsSerializer`: fine.
6. **FORK-44**, with the `rand::distr` bench fix listed as its own commit (table above).

## Open questions (as raised before the decisions; see above for how each was settled)

1. **End-to-end effect.** The block-max step is ~2.1x faster, and serializing a frequent term is
   ~23% faster, but merges and indexing are dominated by other work; the end-to-end gain here is
   within noise. One full-bench scenario (16 x 100k unsorted merge) was consistently ~6% slower,
   and that did not reproduce in a single-scenario build (see above). Please A/B `merge_segments`
   and `index-bench` on the workstation, preferably with `perf stat`.
2. **NEON.** aarch64 uses the portable kernel (8 independent lanes, branch-free selects, left to
   LLVM's auto-vectorizer). It was tested under qemu for correctness only, not timed. An explicit
   NEON kernel (`vcvtq_f32_u32` is an exact unsigned conversion, `vdivq_f32` is IEEE) is a small
   follow-up if the workstation numbers on ARM justify it.
3. **AVX-512.** Not used. 16 lanes would halve the vector loop again, but the remaining cost is
   mostly the per-doc fieldnorm byte lookups, so the gain would be small.
4. **MSRV.** The task names 1.99; `Cargo.toml` says `rust-version = "1.91"`. Both build and the
   new tests pass on both; `rust-version` was not touched.
5. **`sum_freq` overflow** with positions (pre-existing, described under test evidence): file
   upstream separately?
6. **Test-only switch.** `PostingsSerializer` gained a `#[cfg(test)]` field to select the
   reference fold for the byte-for-byte proptest and the write-path bench. Upstream may prefer a
   different seam (e.g. a generic parameter); the production struct layout is unchanged.
