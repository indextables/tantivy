# SIMD-3: SimpleTokenizer ASCII fast path

Item 3 of indextables issue #403 (SIMD sub-branch). Branch
`cleanroom/simd-3-simple-tokenizer-ascii`, based on `cleanroom/upstream-main-rebase`
(`f82f2bc0`: upstream tantivy `c65588c2` plus the fork patches, see `PORT-NOTES.md`).
Like `PORT-NOTES.md`, this file is a working note and is not meant to go upstream.

## Commits and fork rows

| FORK | what | commits |
|---|---|---|
| FORK-42 | ASCII fast path (block classification, SWAR) | `c96d607f` + `58c47fc5`. `c96d607f` also contained an SSE2 kernel and the `is_alphanumeric` cache; `58c47fc5` removes both, so FORK-42 is the diff `f82f2bc0..58c47fc5` (squash for upstream). |
| FORK-43 | `is_alphanumeric` cache for the BMP | the commit after `58c47fc5` ("SimpleTokenizer: memoize char::is_alphanumeric ..."), self-contained: the cache module, its two call-site/doc lines and its two tests. |

Coordinator decisions applied (2026-12-01): SWAR only, no `unsafe`; MSRV reported against
tantivy's own `rust-version` 1.91 (the 1.99 in the brief is the indextables workspace
MSRV); no AVX2/NEON; qemu aarch64 is a correctness check only.

## What changed

Only `src/tokenizer/simple_tokenizer.rs` and `benches/analyzer.rs`. `SimpleTokenizer`
is the base of the built-in `default` and `en_stem` analyzers, so it runs on the write
path for every text field using them (and on the query side: query parser, snippets).
The merge path does not re-tokenize (postings are copied/remapped), so it is unaffected.

`SimpleTokenStream` used to walk `text.char_indices()` and call `char::is_alphanumeric`
on every char. It now keeps a byte offset and finds token boundaries in two steps:

1. **ASCII, 64 bytes at a time.** `AsciiBlock::load` classifies the 64 bytes starting at
   the current offset into two `u64` masks, `alnum` (byte is ASCII alphanumeric) and
   `non_ascii` (byte `>= 0x80`). The start of the next token is the lowest set bit of
   `alnum | non_ascii` at or after the offset, its end the lowest set bit of `!alnum`;
   both are a shift and a `trailing_zeros`. The block is reused across tokens until the
   offset leaves it, so one classification serves ~10 tokens of English text. The last
   partial block is copied into a zero-padded 64-byte buffer (`0` is ASCII, not
   alphanumeric, and any stop found past the end is clamped to `text.len()`).
2. **Non-ASCII, per char.** When the stop bit is a non-ASCII byte, the stream decodes
   chars from there (`text[pos..].chars()`) and classifies each with
   `char::is_alphanumeric` (through the FORK-43 cache at the branch head) until it meets a char of the other class (that is the
   boundary) or an ASCII char (back to step 1).

Each char is classified once, as in the old stream: the search for a token's end starts
after its first char, and the next search starts after the terminating char (both known
from the previous step; their length comes from the UTF-8 leading byte).

Classification (`mod classify`): `classify` is SWAR ("SIMD within a register"), 8 bytes
per `u64` with carry-free byte range checks and a multiply-gather of the high bits, in
safe code, on every target. No target-specific intrinsics, so no runtime CPU dispatch and
no `unsafe` anywhere in the change. `classify_scalar` (a byte loop over
`u8::is_ascii_alphanumeric`) is the test reference. An SSE2 kernel was tried (in
`c96d607f`) and dropped: ~10% faster on the scan alone, which is a small share of the
time, for two `unsafe` blocks.

## FORK-43: `is_alphanumeric` cache

`alnum_cache::is_alphanumeric(c)` replaces `c.is_alphanumeric()` in the char path. It
stores the answer as one bit per code point U+0000..=U+FFFF (8 KiB of static
`AtomicU64`s plus a 128-byte "filled" bitmap), filled lazily 64 code points at a time
**by calling `char::is_alphanumeric`**; above U+FFFF it calls `char::is_alphanumeric`
directly.

- Why: `char::is_alphanumeric` costs 40-75 ns for common non-ASCII chars (`’` 74 ns,
  `—` 60 ns, `Ж` 42 ns, `é` 18 ns, `東` 7 ns, standalone loop here) because it searches
  two Unicode tables. `benches/alice.txt` has 3,255 such chars, which make up about a
  third of the old tokenizer's time on it, and on non-Latin text it is most of the time.
- Exactness: no table is baked into the source. Every bit comes from the
  `char::is_alphanumeric` linked into the binary, so the cache follows the toolchain's
  Unicode version. A test checks all 1,112,064 chars against std, twice (filling pass,
  cached pass).
- Concurrency: a chunk's bits are stored (`Relaxed`) before its `FILLED` bit is set
  (`Release`); readers load `FILLED` with `Acquire`. Filling is a pure function of the
  chunk index, so concurrent fills store the same value. Tested with 4 threads filling
  in different orders.
- Cost: 8 KiB + 128 B of process-wide static memory; the first lookup in a 64-code-point
  chunk costs 64 std calls (a few microseconds).
- Independent of FORK-42: the same module drops into the old char-based tokenizer (the
  "cache only" column below was built that way), so upstream can take it alone.

## Invariants

1. For every `&str`, the sequence of `advance()` results and the full `Token` after each
   call (`text`, `offset_from`, `offset_to`, `position`, `position_length`) is identical to
   the old char-based stream, including calls after the end (`position` keeps
   incrementing with `wrapping_add`, `text` is cleared).
2. A token is a maximal run of chars with `char::is_alphanumeric() == true`, as before.
   For ASCII bytes this equals `u8::is_ascii_alphanumeric`.
3. `offset` is always a char boundary: the block scan only stops on ASCII bytes or on
   the first byte of a non-ASCII char, and the char path advances by `len_utf8`.
4. No allocation added; `SimpleTokenStream` grows by 24 bytes (`AsciiBlock`).
   FORK-43 adds 8 KiB + 128 B of static memory.
5. On-disk output: the tokenizer is the only thing that changed, and by (1) it emits the
   same tokens, offsets and positions, so postings, positions, term dictionaries, doc
   store and fast fields are bit-identical. Merge does not tokenize.

## Test evidence

New tests in `src/tokenizer/simple_tokenizer.rs` (`mod tests`). The old implementation is
kept verbatim in the tests as `ReferenceTokenStream`; comparisons are on the full trace
described in invariant 1, and the trace helpers assert progress, so a stream that stops
advancing fails instead of looping.

| test | what |
|---|---|
| `test_simple_tokenizer` | existing test, unchanged |
| `test_edge_cases_match_reference` | empty, single char, single non-ASCII, NBSP, em dash, combining accent, superscript digits, Roman numeral, Arabic-Indic digits, CJK, Cyrillic, NUL/DEL/0x80, emoji, the ASCII bytes around the letter/digit ranges (`@[`{/:`), a 1000-byte token, a long gap |
| `test_every_char_matches_reference` | every `char` up to U+FFFF and every 97th above, alone and as `ab{c}cd {c}` |
| `test_reused_tokenizer_matches_reference` | one `SimpleTokenizer` reused over several texts |
| `test_classify_kernels_exhaustive_bytes` | every byte value at every one of the 64 positions, over three fills (`a`, space, `0xC3`), against the scalar reference |
| `proptest_mixed_text_matches_reference` | 2000 cases, 0..300 chars weighted over ASCII letters/digits, ASCII separators and controls, non-ASCII letters/digits/numerics, non-ASCII separators, any `char` |
| `proptest_long_text_matches_reference` | 2000 cases, runs of 1..80 repeated chars: long tokens and gaps spanning several blocks |
| `proptest_ascii_text_matches_reference` | 2000 cases, `[\x00-\x7f]{0,100}` |
| `proptest_any_string_matches_reference` | 2000 cases, `any::<String>()` |
| `proptest_classify_kernels` | 2000 random 64-byte blocks (32 random bytes at a random shift) |
| `test_alnum_cache_matches_std_for_every_char` (FORK-43) | all 1,112,064 chars, twice (filling pass, cached pass) |
| `test_alnum_cache_concurrent_fill` (FORK-43) | 4 threads filling the BMP cache in different orders |

Mutation check (on `c96d607f`, each mutant applied alone, then reverted): SWAR digit
bound `'9' + 2`, SSE2 digit range `'0'..='8'`, block skip `end() + 1`, a spurious "is
ASCII" stop, cache bit index `i ^ 1` and the cache returning `false` above the BMP each
make several of the tests above fail.

## Bench numbers (indicative only)

`benches/analyzer.rs` gains `simple-tokenize-alice` (the bare tokenizer on
`benches/alice.txt`: 174 KB of English, 30,731 tokens, 3,255 non-ASCII chars, mostly
curly quotes) and `simple-tokenize-non-ascii` (~174 KB of French, Russian, Japanese and
German).

Measured in this cloud container (4 vCPU "Intel Xeon Processor @ 2.10GHz", shared and
noisy). Separate `cargo bench` runs drifted by up to +-30% between runs here, so the
numbers below come from criterion bench binaries built for each variant and run
**interleaved**, 3 rounds; the table shows the median of the 3 means. **Indicative only;
the real A/B is on the owner's workstation.**

| bench | base `f82f2bc0` | FORK-42 alone | FORK-43 alone (old tokenizer + cache) | FORK-42 + FORK-43 (branch head) |
|---|---|---|---|---|
| `simple-tokenize-alice` | 1.066 ms | 0.918 ms (1.16x) | 0.942 ms (1.13x) | 0.693 ms (1.54x) |
| `simple-tokenize-non-ascii` | 1.635 ms | 1.883 ms (**0.87x, slower**) | 0.309 ms (5.3x) | 0.401 ms (4.1x) |
| `default-tokenize-alice` (+ `RemoveLongFilter` + `LowerCaser`) | 1.316 ms | 1.395 ms (0.94x, noisy: 1.31-1.48) | 1.217 ms (1.08x) | 1.148 ms (1.15x) |
| `dynamic-tokenize-alice` (same filters, boxed) | 1.903 ms | 1.768 ms (1.08x) | 1.659 ms (1.15x) | 1.584 ms (1.20x) |

Reading:

- Neither part reaches the 2-4x estimate on English. Together they give ~1.5x on the
  bare tokenizer and ~1.15x on the `default` analyzer, where `LowerCaser` and the filter
  chain now take most of the time.
- Most of the old tokenizer's time is not the ASCII scan but `char::is_alphanumeric` on
  non-ASCII chars, which FORK-43 fixes. FORK-42 alone still calls std once per non-ASCII
  char and adds overhead from switching between the block scan and the char loop, so on
  its own it is **slower on non-ASCII text** (0.87x).
- On non-ASCII text, FORK-42 also costs ~25% on top of FORK-43 (0.401 vs 0.309 ms).
  On English, FORK-42 adds 1.36x on top of FORK-43 (0.942 to 0.693 ms).
- A FORK-42 variant that, once it meets a non-ASCII char, finishes the run char by char
  was measured the same way: 1.25x English / 0.73x non-ASCII alone, and no better than
  the kept variant with the cache. Not kept.
- Earlier, non-interleaved runs of `c96d607f` (SSE2 + cache) gave 1.69x / 4.4x; separate
  runs here drift by up to +-30%, so prefer the interleaved table.

## Results

At the branch head (FORK-42 + FORK-43), in this container, stable 1.97.0 unless noted.

| check | result |
|---|---|
| `cargo test -p tantivy` (lib unit tests) | ok: 1376 passed, 0 failed, 8 ignored |
| `cargo test -p tantivy` (doc tests) | ok: 53 passed, 0 failed, 2 ignored |
| `cargo test -p tantivy --features failpoints --test failpoints` | ok: 5 passed |
| `cargo test --lib tokenizer::simple`, debug and `--release` | ok: 12 passed in each |
| MSRV: `cargo +1.91 check --lib --tests` and `cargo +1.91 test --lib tokenizer::simple` (tantivy `rust-version` 1.91) | ok, no warnings; 12 passed |
| `cargo test --target aarch64-unknown-linux-gnu --lib tokenizer` under `qemu-aarch64` | ok: 70 passed |
| `cargo clippy --all-targets` (x86_64) and `cargo clippy --lib --tests` (aarch64) | no warnings in the changed files; the existing ones elsewhere (`columnar` derivable impl, `bitpacker` `SVE` name on aarch64, `benches/agg_bench.rs` drop) are unchanged |
| `cargo +nightly fmt` | applied, clean |
| `unsafe` in the change | none |
| On-disk check: alice.txt line by line plus 400 non-ASCII docs, one `TEXT \| STORED` field (`default`) and one `en_stem` field with positions, single-threaded writer, one commit; built at base `f82f2bc0` and at the branch head | `.idx`, `.pos`, `.term`, `.store`, `.fieldnorm`, `.fast`: identical length and hash (`meta.json` / lock files skipped: they hold UUIDs) |

Not run separately: the other workspace crates (`columnar`, `sstable`, `stacker`, ...),
which do not depend on the tokenizer.

At `58c47fc5` (FORK-42 alone): `cargo test --lib tokenizer::simple` 10 passed; clippy
has no warnings in the changed files; fmt clean.

## Draft fork-contributions rows (for the indextables repo)

| id | item | upstreamable | summary |
|---|---|---|---|
| FORK-42 | SimpleTokenizer ASCII fast path (#403 SIMD-3) | yes | `SimpleTokenStream` classifies text 64 bytes at a time into ASCII-alnum / non-ASCII bitmasks (safe SWAR, no `unsafe`, all targets) and finds token boundaries with `trailing_zeros`; non-ASCII chars keep the char-based path. Tokens, offsets and positions identical to the old stream (proptests against the old implementation, exhaustive per-byte and per-char tests). Indicative: 1.16x on English alone, 0.87x on non-Latin text alone; 1.36x on English on top of FORK-43. |
| FORK-43 | SimpleTokenizer: memoized `char::is_alphanumeric` for the BMP (#403 SIMD-3) | yes | 8 KiB static bitmap of `char::is_alphanumeric` for U+0000..=U+FFFF, filled lazily from std itself (exact by construction, follows the toolchain's Unicode version; checked for every char; lock-free fill with Release/Acquire). Removes the 40-75 ns table search per non-ASCII char. Indicative: 5.3x on non-Latin text and 1.13x on English alone; with FORK-42, 4.1x and 1.54x. Independent of FORK-42. |

## Coordinator decisions (2026-12-01, on `9a3b0c52`)

- FORK-43 (the `is_alphanumeric` cache) goes upstream first, as its own PR.
- FORK-42 is never proposed on its own: alone it slows non-Latin text.
- The workstation A/B decides FORK-42: FORK-42 + FORK-43 against FORK-43 alone, on both
  corpora (`simple-tokenize-alice`, `simple-tokenize-non-ascii`). FORK-42 is kept only if
  it wins on English without slowing non-ASCII text beyond noise, or if a variant
  recovers the non-ASCII cost.
- No squashed branch for now; squash when an upstream PR is approved.
- Bench method: separate `cargo bench` runs in the cloud container drifted by up to
  +-30%; compare variants with per-variant binaries run interleaved.
