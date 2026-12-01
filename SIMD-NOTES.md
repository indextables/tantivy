# SIMD item 5: sstable `common_prefix_len`, word at a time

Branch `cleanroom/simd-5-sstable-prefix`, base `cleanroom/upstream-main-rebase` f82f2bc0
(upstream c65588c2 + fork patches). Item 5 of indextables issue #403. Working notes; not
meant to go upstream as a file.

## What changed

- `sstable/src/common_prefix.rs` (new): `common_prefix_len` compares 8 bytes at a time.
  The two little-endian words are XORed; the first differing byte is
  `trailing_zeros(xor) / 8`. A tail of 1..=7 bytes is covered by one final *overlapping*
  8-byte word ending at `min(len)` (the bytes before it are already known equal, so its first
  differing byte is the answer). Inputs shorter than 8 bytes use the same scheme with 4-byte
  words (4..=7 bytes) and a byte loop (0..=3 bytes).
  The original iterator loop is kept verbatim as `common_prefix_len_scalar`, the reference
  for tests and benches.
- `sstable/src/lib.rs`: the old function body is replaced by
  `pub(crate) use self::common_prefix::common_prefix_len;`. Every caller is unchanged:
  - write path: `Writer::insert_key` (`keep_len` vs the previous key; every key of every
    term dictionary written or merged goes through it),
  - index: `find_shorter_str_in_between` (block separator keys),
  - read path: `DeltaKeyComparator::compare_across_blocks`, `block_match_automaton`.
- `sstable/benches/common_prefix_bench.rs` (new) + `[[bench]]` entry.
- Tests: property tests and an exhaustive small-length test in `common_prefix.rs`; a golden
  byte-parity test for the write and merge paths in `lib.rs`.

No `unsafe`, no new dependency, no target-specific code: the function is the same safe Rust
on every architecture (aarch64 included; `u64::trailing_zeros` is `rbit`+`clz` there), so
there is nothing to dispatch and no fallback that could diverge. `from_le_bytes` makes the
byte order explicit, so the result is also independent of the target's endianness.

### Why no SSE2/AVX2/NEON

16- and 32-byte variants were written and measured in this environment (throwaway bench,
not committed): SSE2 `_mm_cmpeq_epi8` + `movemask` (baseline on x86_64), and AVX2 behind
`is_x86_feature_detected!("avx2")` falling back to SSE2 then to the word loop. Per call,
1024 random pairs, common prefix of N bytes then 1..8 more bytes:

| prefix N | scalar (old) | u64 word | SSE2 | AVX2 (dispatched) |
|---:|---:|---:|---:|---:|
| 0 | 2.8 ns | 3.5 ns | 4.4 ns | 5.7 ns |
| 3 | 6.0 ns | 3.0 ns | 8.2 ns | 6.0 ns |
| 7 | 10.0 ns | 2.5 ns | 2.6 ns | 6.2 ns |
| 12 | 13.9 ns | 3.2 ns | 2.9 ns | 5.0 ns |
| 24 | 20.9 ns | 5.1 ns | 4.3 ns | 6.7 ns |
| 48 | 39.0 ns | 7.2 ns | 6.8 ns | 7.3 ns |
| 128 | 96.7 ns | 13.7 ns | 11.2 ns | 10.1 ns |
| 512 | 410 ns | 49.3 ns | 37.6 ns | 26.7 ns |

(Indicative only: shared 4-vCPU cloud VM, Xeon @ 2.10 GHz, no AVX-512 used; run-to-run
noise up to ~2x on the scalar rows.)

The word loop already removes most of the cost. SSE2 wins only ~15-20% from ~24 shared
bytes up, AVX2 only beyond ~128 bytes, and both lose on the short prefixes that dominate
term dictionaries (sorted terms mostly share < 16 bytes with their predecessor). They would
also need `unsafe` loads, a dispatch check per call and a NEON twin for aarch64. Not worth
it for this function; revisit only if a workload with very long shared prefixes (> 128 B)
shows `common_prefix_len` in a profile.

## Invariants

1. `common_prefix_len(a, b) == common_prefix_len_scalar(a, b)` for all byte strings, in
   both argument orders. Hence every `keep_len` the writer emits, every index separator key,
   and every comparator decision are unchanged: the on-disk sstable bytes are bit-identical.
2. Never reads past `min(a.len(), b.len())`; all accesses are bounds-checked safe slices
   (the overlapping word starts at `len - 8 >= 0`).
3. No allocation, no `unsafe`, no CPU-feature dependence.

## Test evidence

- `common_prefix::tests` (new):
  - `test_common_prefix_len_exhaustive_small`: every length pair 0..=40 x 0..=40, every
    mismatch position, mismatching byte pairs (0x00,0xFF), (0x41,0x42), (0x7F,0xFF),
    (0xFE,0xFF), plus a second later mismatch; equal-prefix and proper-prefix cases.
  - `test_common_prefix_len_edges`: empty/empty, empty/non-empty, single byte, all-0xFF,
    1024 zero bytes, 4096 bytes differing in the last byte, UTF-8 (Latin and CJK).
  - proptests, 10 000 cases each: random pairs (0..64 B), pairs sharing a random prefix
    (0..80 B + 0..24 B tails), a {0x00,0xFF} alphabet, arbitrary Unicode strings, and
    unaligned start offsets 0..8.
- `test::test_write_and_merge_output_unchanged` (new): 40 000 deterministic keys
  (prefix lengths 0..300, bytes 0x00/0x7F/0xC3 0xA9/0xFF and random) written as a
  `Dictionary<MonotonicU64SSTable>` and as a `VoidSSTable`, plus a merge of two sstables;
  length + FNV-1a of all three outputs must equal digests recorded with the original
  function (recorded by aliasing `common_prefix_len_scalar`, the verbatim original body, into
  the crate on this branch). Separate digests with and without `zstd-compression`.
- Existing `test_common_prefix_len`, `test_long_key_diff`, comparator and merge tests pass.

### Results (2026-12-01, rustc 1.97.0 stable, rustfmt nightly 2026-11-30)

- `cargo test -p tantivy-sstable --all-features`: 84 passed (lib 54, budgeted_stream 27,
  sstable_test 2, doc 1); P1 had 76, +8 new tests.
- `cargo test -p tantivy-sstable`: 73 passed (53 + 17 + 2 + 1); P1 had 65, +8.
- `cargo test -p tantivy-columnar`: 275 passed (lib 216, appending 20, base_directory 15,
  dictionary_column 10, streaming_allocations 1, streaming_serializer 10, doc 3).
- `cargo test -p tantivy-columnar --all-features`: 330 passed (lib 268, 20, 16, 11, 1, 11, doc 3).
- `cargo test -p tantivy`: lib 1365 passed / 8 ignored; doc 53 passed / 2 ignored. 0 failures.
- `cargo +nightly fmt --all --check`: clean.
- `cargo clippy -p tantivy-sstable --all-targets --all-features`: one warning, the same
  pre-existing `stream_bench` `let...else` warning as on the base; nothing new.
- `cargo check -p tantivy-sstable --lib --target aarch64-unknown-linux-gnu`: clean. The
  `zstd-compression` feature and the criterion dev-dependency need a C cross compiler, which
  this container lacks, so those could not be cross-checked here; the new code is not
  target-specific, and the aarch64 tests were not run (no qemu).

## Bench

`cargo bench -p tantivy-sstable --bench common_prefix_bench`:

- `common_prefix_len/{scalar,word}/prefix_N`: the function alone (same run, same inputs).
- `common_prefix_len/{scalar,word}/consecutive_{terms,paths}`: over consecutive keys of a
  sorted 100k-key set (term-like words; URL-like paths with long shared prefixes).
- `sstable_write/{terms,paths}`: building a `Dictionary<MonotonicU64SSTable>` from those
  keys, end to end. "Before" = this branch with the original function aliased back in.

Indicative only (shared 4-vCPU cloud VM, Intel Xeon @ 2.10 GHz, rustc 1.97.0, default
features, criterion median). The real A/B is on the owner's workstation.

Function alone, same run (time per 1024 pairs / per 100k consecutive keys):

| input | scalar (old) | word (new) | speedup |
|---|---:|---:|---:|
| prefix_0 | 2.47 us | 2.64 us | 0.94x |
| prefix_3 | 3.71 us | 2.61 us | 1.4x |
| prefix_7 | 5.63 us | 2.66 us | 2.1x |
| prefix_12 | 8.03 us | 3.01 us | 2.7x |
| prefix_24 | 14.16 us | 4.49 us | 3.2x |
| prefix_48 | 26.72 us | 7.37 us | 3.6x |
| prefix_128 | 61.59 us | 15.05 us | 4.1x |
| consecutive_terms | 1.616 ms | 1.353 ms | 1.2x |
| consecutive_paths | 4.486 ms | 2.290 ms | 2.0x |

`prefix_0` (keys differing at their first byte, rare between consecutive sorted keys) is
~0.15 ns per call slower: the word path checks lengths before the first compare. An early
first-byte check was tried and measured neutral, so it was left out.

End to end, `sstable_write` (100k keys into `Dictionary<MonotonicU64SSTable>`), three
alternating before/after rounds:

| keys | before (old) | after (new) | change |
|---|---|---|---:|
| terms | 4.97 / 4.93 / 5.03 ms | 4.58 / 5.35 / 4.62 ms | ~ -3% (within noise) |
| paths | 7.12 / 6.85 / 6.79 ms | 4.88 / 4.60 / 4.84 ms | ~ -30% |

Short term-like keys: the prefix compare is a small part of `insert` and the change is in
the noise. Keys with long shared prefixes (paths, URLs, ids, JSON-path terms): the
dictionary build is about 30% faster.

## Draft fork-contributions row (indextables `docs/decisions/fork-contributions.md`)

| ID | Item | Upstreamable | Summary |
|---|---|---|---|
| FORK-n | sstable `common_prefix_len` word-at-a-time (issue #403 item 5) | yes | Compare 8 bytes at a time (XOR + `trailing_zeros`, overlapping last word) in the sstable writer's/index's/comparator's longest-common-prefix helper. Safe portable Rust, no dispatch, no deps; bit-identical output (proptests vs the original loop + golden write/merge digests). Indicative: ~3-7x on the function for prefixes >= 7 B, ~30% faster dictionary build for long-shared-prefix keys, neutral for short terms. |

## Open questions

- MSRV: the task says 1.99, the workspace declares `rust-version = "1.91"` and this
  environment has rustc 1.97.0 stable (PORT-NOTES P1 used 1.100.1). The change uses only
  long-stable APIs (`u64::from_le_bytes`, `trailing_zeros`, slice `try_into`), so it builds
  on all of them.
- Whether to also take an AVX2 path for > 128-byte shared prefixes (see table); not done.
