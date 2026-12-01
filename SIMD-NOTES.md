# SIMD sub-branch, item 1: block-wise u64 column encoding

Branch `cleanroom/simd-1-columnar-encode`, off `cleanroom/upstream-main-rebase` (f82f2bc0:
upstream tantivy c65588c2 plus the fork patches, see PORT-NOTES.md). Item 1 of indextables
issue #403. This file is a resume aid and review note; it is not meant to go upstream.

**On-disk format: unchanged.** Every byte written is the same as before; the change is only in
how the values are read, inspected and packed.

## What changed

Before, `serialize_u64_based_column_values` (columnar/src/column_values/u64_based/mod.rs) did,
for every value: one `next()` on a `Box<dyn Iterator>`, `StatsCollector::collect` (min, max,
and a gcd update with a `DividerU64` remainder check), one dynamic `collect` per candidate
estimator, and in the second pass another boxed `next()` and a `BitPacker::write`, which called
`write_all` on a `&mut dyn Write` for every completed 64-bit word. On a merge, each `next()` was
itself a dynamic `get_val` on the source segment's column (twice: one per pass). The blockwise
linear codec also trained each 512-value block's line through `Line::train(&dyn ColumnValues)`,
which walks the block three times through boxed `get_val` iterators (`iter().next()`,
`iter().nth(n - 1)` one step at a time, then the fit), in the estimator and again in the encoder.

Now:

| Piece | Change | Where |
|---|---|---|
| Value source | New default method `Iterable::try_for_each_block(&self, sink: &mut dyn FnMut(&[T]) -> io::Result<()>)`. The default fills a 1024-value stack buffer from `boxed_iter` (no allocation). Slices hand themselves over whole; `Arc<dyn ColumnValues<RowId>>` uses `get_range`. | `columnar/src/iterable.rs` |
| Merge source | `MergedColumnValues::try_for_each_block`: stacked order = one `get_range` per 1024 values per segment; shuffled order = consecutive rows of the same segment with contiguous value ranges are coalesced into runs, one `get_range` per run. `BlockFiller` packs runs into full 1024-value blocks. | `columnar/src/column_values/merge.rs`, `iterable.rs` |
| Serializer | Both passes go block by block: one dynamic call per block per estimator. `T -> u64` mapping is done block-wise (`MappedToU64`). | `u64_based/mod.rs` |
| Stats | `StatsCollector::collect_block`: min/max with the vectorized kernel; the gcd loop runs only while the gcd is above 1 (it stops at the first value that brings it to 1, so arbitrary data pays for a few values only). | `u64_based/stats_collector.rs` |
| min/max kernel | Portable 8-lane loop, compiled three times on x86_64 (baseline, `avx2`, `avx512f` which has native `vpminuq`/`vpmaxuq`) and picked at run time with `is_x86_feature_detected!`; the baseline build is the always-correct scalar fallback. aarch64 uses the portable loop (NEON is baseline; LLVM vectorizes it). | `u64_based/min_max.rs` (new) |
| Estimators | `ColumnCodecEstimator::collect_block` (default: loop on `collect`) and `serialize_blocks` (default: `serialize` over `boxed_iter`), both new default trait methods. Overridden by the three codecs: blockwise-linear fills its 512 buffer with `extend_from_slice`; linear runs a tight deviation loop once the line is trained; bitpacked ignores values. | `bitpacked.rs`, `linear.rs`, `blockwise_linear.rs` |
| Encoders | The iterator `serialize` and the block `serialize_blocks` of each codec share one block encoder. Values are transformed into a stack buffer (`(v - min) / gcd`, skipping the division when gcd is 1; or the offset from the line) and packed with `BitPacker::write_batch`. Blockwise-linear: the per-block bit width is `compute_num_bits(max)` (same as the max of `compute_num_bits`, the function being monotonic). | same |
| Line fit | `Line::train_from_slice(&[u64])`: calls the same `train_from` with the same arguments as `Line::train` did, without the dynamic iterators. `Line::train` is now test-only (it is the reference). | `u64_based/line.rs` |
| Bit-packer | `BitPacker::write_batch(&mut self, vals: &[u64], num_bits, output)`: the exact arithmetic of `write`, per value, but completed words go to a 2 KiB stack buffer and reach `output` in one `write_all` per 256 values. Scalar (bit-packing at an arbitrary running bit offset has a serial dependency; the gain is the removed per-word dynamic `write_all`). `BitPacker::write` is unchanged. | `bitpacker/src/bitpacker.rs` |
| Bench | `columnar/benches/bench_serialize_u64.rs` (binggan, public API only, so the same file measures the base). | new |

Public API additions (all additive, no signature changed): `Iterable::try_for_each_block`,
`iterable::ITERABLE_BLOCK_LEN`, `ColumnCodecEstimator::{collect_block, serialize_blocks}`,
`StatsCollector::collect_block`, `BitPacker::{write_batch, BATCH_LEN}`. `StatsCollector::collect`
became `#[cfg(test)]`: it was not reachable from outside the crate (rustc reported it dead once
the serializer stopped calling it).

## Invariants

1. **Bit-exact**: for any value sequence, `serialize_u64_based_column_values` writes the bytes the
   previous scalar path wrote, for every codec set, every `MonotonicallyMappableToU64` type and
   every source. Each codec's `serialize` and `serialize_blocks`, and the public
   `BlockwiseLinearCodec::serialize`, write the same bytes as before.
2. `try_for_each_block` yields exactly the `boxed_iter` sequence, in order; block boundaries are
   arbitrary and must not influence the output (they do not: every block-wise state update is
   the per-value one, in the same order).
3. `collect_block` on any split of a sequence leaves an estimator / stats collector in the same
   state as `collect` on each value (checked through `stats()` and `estimate()`).
4. `write_batch` on any split equals `write` per value, including the packer's state between
   calls and values wider than `num_bits` (which `write` does not mask either).
5. Runtime dispatch only picks a variant the CPU supports; all variants compute the same
   result; the portable variant is always available.
6. No new heap allocation: the new buffers are on the stack (1024 x u64 per buffer, at most four
   live at once, about 34 KiB in the worst case, plus 2 KiB in `write_batch`). Allocations that
   existed are unchanged in size (blockwise-linear's block buffer and block metadata), and the
   `VecColumn` round-trips around `Line::train` are gone. FORK-4's allocation-count tests pass
   unmodified.
7. Overflow/panic behaviour is the old one: `val - min_value` is still a plain subtraction,
   `num_rows` still a plain `+=`, too few values for blockwise-linear still panics on the
   same assert, extra values are still ignored by blockwise-linear.

New `unsafe`: three `unsafe { ... }` calls to `#[target_feature]` functions in `min_max.rs` (one
in the dispatcher per feature, two in its test), each behind the matching
`is_x86_feature_detected!` check and with a `// SAFETY:` comment. Nothing else. No new
dependency.

## Test evidence

Oracle: `columnar/src/column_values/u64_based/scalar_reference.rs` (test-only) is the previous
serializer: per-value boxed iterator, `StatsCollector::collect`, per-value dyn estimator
`collect`, and each codec's previous serialize body (`serialize_scalar_reference` in
`bitpacked.rs`, `linear.rs`, `blockwise_linear.rs`), copied verbatim from f82f2bc0 (checked
line by line, whitespace-normalised, with a script). While a test holds a
`ScalarReferenceGuard` (thread-local), `serialize_u64_based_column_values` routes to the oracle,
so whole columnars can be produced both ways.

`columnar/src/column_values/u64_based/parity_tests.rs` (proptest):
- `test_parity_u64` (400 cases): value shapes empty, single, random, all-equal, gcd > 1 (gcd up
  to 10^12, bases anywhere), `[u64::MAX - w, u64::MAX]`, `{0, 1, 2^63, u64::MAX}` mixes,
  linear-with-noise, small ranges; lengths clustered around 512, 1024 and 1536 and up to 3100;
  8 codec sets (each codec, pairs, all three, two orders for the tie-break); three sources each
  (slice, iterator-only with the default block method, arbitrary splits incl. empty blocks).
- `test_parity_mapped_types` (400): the same through `i64`, `f64`, `DateTime`, `bool`, `u32`,
  and `Arc<dyn ColumnValues<u32>>` (the multivalued index's start offsets).
- `test_parity_codec_entry_points` (400): stats and estimators via `collect_block` (any split) =
  via `collect`; `serialize`, `serialize_blocks`, `BlockwiseLinearCodec::serialize` = oracle.
- `test_parity_edge_cases`: fixed cases (empty, `[0]`, `[MAX]`, `[0, MAX]`, 1025 x MAX, 512/513
  equal values, near-MAX descending gcd 3, gcd 10^9, alternating 0/MAX, ...) x every codec set x
  split patterns at 0/511/512/513/1023/1024/1025.
- `test_parity_columnar_writer` (48): random columnars of 1..700 rows with 1-3 columns of type
  u64/i64/f64/bool/DateTime, **full, optional (nullable) and multivalued**, through
  `ColumnarWriter::serialize`, also with a row remapping: whole files identical.
- `test_parity_merge` (48): 1-3 such columnars merged with `merge_columnar`, **stacked and
  shuffled** (rows dropped, segments interleaved in runs of 1-40), with numerical type coercion
  between segments: whole merged files identical.
- `line::tests::test_train_from_slice_matches_train`, `min_max::tests::*` (every variant the CPU
  can run vs `iter().min()/max()`), `bitpacker::test::test_write_batch_*` (all 65 widths, lengths
  around 256, prefixes leaving the packer mid-word, 2000 random cases with random splits).

The tests were checked to have teeth: three injected faults (blockwise bit width off, merge run
coalescing non-contiguous ranges, gcd skipping part of each block) each made the suite fail
(6, 1 and 4 failing tests respectively).

### Suite results (2026-12-01, this environment: 4 vCPU Xeon @ 2.1 GHz with AVX2 and AVX-512F, rustc/cargo 1.97.0 stable, nightly rustfmt)

- `cargo test -p tantivy-columnar -p tantivy-bitpacker -p tantivy` (x86_64): **1783 passed, 0
  failed, 10 ignored**. tantivy lib 1365 passed (8 ignored), tantivy doctests 53 (2 ignored),
  tantivy-columnar lib 277 (with `plain_codec`, which the workspace enables through tantivy),
  `appending_serializer` 20, `base_directory_stream` 16, `dictionary_column` 11,
  `streaming_allocations` 1, `streaming_serializer` 11, columnar doctests 3, tantivy-bitpacker
  26. The FORK-4/FORK-17 byte-parity and allocation-count tests pass **unmodified**.
- `cargo test -p tantivy-columnar --all-features`: every target passes (same counts).
- aarch64 (`aarch64-unknown-linux-gnu`): `cargo check --all-targets` clean for both crates;
  lib tests run under qemu-user 8.2.2: tantivy-columnar 225 passed (default features),
  tantivy-bitpacker 27 passed (incl. the NEON/SVE filter tests and the new `write_batch` tests).
  **Caveat:** the bitpacker test binary intermittently dies with SIGSEGV under qemu when its
  tests run multi-threaded (base f82f2bc0 also does: 1/60 runs; this branch: about 5/50 in an
  alternating A/B). Never single-threaded (0/30), never with only the `filter_vec` tests or
  only the others (0/40 each), and also with SVE disabled (`-cpu max,sve=off`, 1/40). With gdb
  on qemu's gdbstub (`handle SIGSEGV stop`), the crashing run never delivered a SIGSEGV to the
  guest: the gdb connection just closed, i.e. **qemu itself crashed**. A memory fault in the
  program would be delivered to the guest. The bitpacker change contains no `unsafe`. Worth
  confirming on real aarch64 hardware (see open questions).
- MSRV: `cargo +1.91 check -p tantivy-columnar -p tantivy-bitpacker --all-targets` clean
  (`rust-version` in Cargo.toml is 1.91; nothing newer than 1.89 features is used:
  `avx512f` target feature and let chains, both stable before 1.91).
- `cargo clippy -p tantivy-columnar -p tantivy-bitpacker --all-targets`: the same three
  warnings as on the base (derivable `Default` for `BlockwiseLinearEstimator`, two in
  pre-existing integration tests); none new. `cargo +nightly fmt` applied.

## Bench numbers (indicative only)

Measured in this cloud container (4 shared vCPUs, noisy neighbours possible), **indicative
only**: the real A/B is on the owner's workstation. `columnar/benches/bench_serialize_u64.rs`
(binggan), the same source file built at f82f2bc0 ("before") and at this branch ("after"),
release profile, the two binaries run alternately three times each; the table is the median of
the three per-run medians. Write path: `serialize_u64_based_column_values` on 1M values in a
slice. Merge path: `merge_columnar` of two 500k-row columnars with one dense numerical column
(the whole merge, including the column index and directory, not only the values).

| Case | before | after | speedup |
|---|---:|---:|---:|
| random u64, Bitpacked+BlockwiseLinear (the column codec set) | 17.58 ms | 4.65 ms | 3.78x |
| random u64, all three codecs | 20.73 ms | 5.46 ms | 3.80x |
| small range (1000..2000), Bitpacked+BlockwiseLinear | 15.27 ms | 4.36 ms | 3.50x |
| small range, all three codecs | 18.12 ms | 5.30 ms | 3.42x |
| timestamps s->ns (gcd 10^9), Bitpacked+BlockwiseLinear | 24.42 ms | 9.34 ms | 2.61x |
| timestamps (gcd 10^9), all three codecs | 26.50 ms | 10.21 ms | 2.59x |
| monotonic with noise, Bitpacked+BlockwiseLinear | 23.57 ms | 6.13 ms | 3.84x |
| monotonic with noise, all three codecs | 24.40 ms | 7.15 ms | 3.41x |
| merge, stacked, u64 | 34.87 ms | 10.62 ms | 3.28x |
| merge, stacked, i64 | 34.50 ms | 10.44 ms | 3.30x |
| merge, shuffled (runs of 1-63 rows), u64 | 37.58 ms | 20.18 ms | 1.86x |
| merge, shuffled, i64 | 37.04 ms | 20.22 ms | 1.83x |

Within the 3-8x estimate for the stage on everything but gcd > 1 columns (the gcd must be
checked on every value while it stays above 1, and every value divided by it) and shuffled
merges (where the row mapping, the column index merge and short `get_range` runs dominate).

Where the time went, from two intermediate measurements: the block-wise passes, block-wise
estimators and `write_batch` alone gave about 2-2.7x; replacing `Line::train(&dyn
ColumnValues)` by `Line::train_from_slice` took it to about 3.5x.

**The AVX2/AVX-512 min/max dispatch is not measurable end to end.** With the dispatch forced to
the portable kernel (same build otherwise), two alternating runs gave random u64 4.50/5.18 ms
(dispatched) vs 4.56/6.66 ms (portable), small range 4.63/4.90 vs 4.48/4.71, timestamps
9.04/9.66 vs 9.78/10.65: noise. The gain comes from batching and removing per-value dynamic
dispatch; min/max is a small part of the stage once the rest is block-wise.

## Draft fork-contributions row (for the indextables repo)

| Item | Upstreamable | Summary |
|---|---|---|
| FORK-n (SIMD-1, issue #403 item 1) | upstreamable: yes | Block-wise u64 column encoding in tantivy-columnar/tantivy-bitpacker: `Iterable::try_for_each_block` (merge sources decode with `get_range`, shuffled merges coalesce contiguous runs), block-wise stats with runtime-dispatched (AVX-512F/AVX2/portable) min/max and gcd only while > 1, block-wise estimators, slice-based line fit, batched `BitPacker::write_batch`. Bit-exact on-disk output (proptested against a verbatim copy of the scalar path, incl. whole writer and merge outputs); additive API only; no new dependency. Indicatively ~3.5x on serialization and ~3x on stacked numeric merges. |

## Open questions

1. **Keep the runtime dispatch?** It is correct and tested, but buys nothing measurable here
   (see above), and it is the only new `unsafe` (three call sites). Dropping it leaves the
   portable kernel, which LLVM vectorizes at the baseline target anyway. It may matter more on
   the owner's workstation or after the other items of #403; decide after the A/B there.
2. **aarch64 on hardware.** Only `cargo check` and qemu-user runs here. The intermittent qemu
   crash (above) also happens on the base, and gdb shows the emulator, not the guest, crashing;
   still, run `cargo test -p tantivy-bitpacker` on a real aarch64 machine (e.g. Graviton or
   Apple silicon) before calling it settled.
3. **Shuffled merges** gain 1.8x only. The values side now uses one `get_range` per contiguous
   run, but the run detection still visits every row address and the index merge is untouched.
   A shuffled order made of long runs (the index-sorting case) gets more; short interleavings
   get less. Out of scope for item 1.
4. **i64/f64/DateTime sources in merges**: `MonotonicMappingColumn` deliberately does not
   implement `get_range` (its comment cites a regression), so for mapped types each block is
   still decoded with statically dispatched `get_val` calls inside the wrapper (one dynamic
   call per block, not per value). Stacked i64 merges reach the same speedup as u64 here, so
   this was left alone.
5. **Stack use**: up to about 34 KiB of stack buffers on the serialization path (four 8 KiB
   blocks plus 2 KiB). Fine for normal threads; flag it if the indexer runs on small custom
   stacks. Smaller blocks (e.g. 256) would trade that for more dynamic calls.
6. The bench is binggan (like the other columnar benches), not criterion.
7. The working-tree toolchain here is 1.97.0 (PORT-NOTES P1 used 1.100.1); the task named MSRV
   1.99 while `Cargo.toml` says `rust-version = "1.91"`; 1.91 was checked as the stricter bound.
