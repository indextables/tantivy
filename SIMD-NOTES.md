# SIMD-3: SimpleTokenizer ASCII fast path

Item 3 of indextables issue #403 (SIMD sub-branch). Branch
`cleanroom/simd-3-simple-tokenizer-ascii`, based on `cleanroom/upstream-main-rebase`
(`f82f2bc0`: upstream tantivy `c65588c2` plus the fork patches, see `PORT-NOTES.md`).
Like `PORT-NOTES.md`, this file is a working note and is not meant to go upstream.

## Commits and fork rows

| FORK | what | commits |
|---|---|---|
| FORK-42 | ASCII fast path (block classification, SWAR) | `c96d607f` + the "SWAR only, split out the cache" commit after it. `c96d607f` also contained an SSE2 kernel and the `is_alphanumeric` cache; the second commit removes both, so FORK-42 is the diff `f82f2bc0..<that commit>` (squash for upstream). |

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
   `char::is_alphanumeric` until it meets a char of the other class (that is the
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

Mutation check (on `c96d607f`, each mutant applied alone, then reverted): SWAR digit
bound `'9' + 2`, SSE2 digit range `'0'..='8'`, block skip `end() + 1` and a spurious "is
ASCII" stop each make several of the tests above fail.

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

| bench | base `f82f2bc0` | FORK-42 | speedup |
|---|---|---|---|
| `simple-tokenize-alice` | 1.066 ms | 0.918 ms | 1.16x |
| `simple-tokenize-non-ascii` | 1.635 ms | 1.883 ms | **0.87x (slower)** |
| `default-tokenize-alice` (+ `RemoveLongFilter` + `LowerCaser`) | 1.316 ms | 1.395 ms | 0.94x (noisy: 1.31-1.48) |
| `dynamic-tokenize-alice` (same filters, boxed) | 1.903 ms | 1.768 ms | 1.08x |

On its own, FORK-42 falls well short of the 2-4x estimate, and it is slower on
non-ASCII text. Most of the old tokenizer's time is not the ASCII scan but
`char::is_alphanumeric` on non-ASCII chars. It searches two Unicode tables and costs
40-75 ns for common punctuation (`’` 74 ns, `—` 60 ns, `Ж` 42 ns in a standalone loop);
the fast path still calls it once per non-ASCII char, plus some switching overhead
between the block scan and the char loop. A variant that, once it meets a non-ASCII
char, finishes the run char by char was faster on English (1.25x) but slower still on
non-ASCII (0.73x), so it was not kept.

## Results (FORK-42 state)

| check | result |
|---|---|
| `cargo test --lib tokenizer::simple` | ok: 10 passed |
| `cargo clippy --all-targets` | no warnings in the changed files |
| `cargo +nightly fmt` | applied, clean |

The full suite, MSRV, aarch64 and on-disk checks were run on the branch head (below or
in the next commit's notes); `c96d607f`'s results (1376 lib tests, 53 doc tests, 5
failpoints, aarch64 qemu 70 tokenizer tests, byte-identical index files) were for the
SSE2 + cache version.

## Draft fork-contributions row (for the indextables repo)

| id | item | upstreamable | summary |
|---|---|---|---|
| FORK-42 | SimpleTokenizer ASCII fast path (#403 SIMD-3) | yes | `SimpleTokenStream` classifies text 64 bytes at a time into ASCII-alnum / non-ASCII bitmasks (safe SWAR, no `unsafe`, all targets) and finds token boundaries with `trailing_zeros`; non-ASCII chars keep the char-based path. Tokens, offsets and positions identical to the old stream (proptests against the old implementation, exhaustive per-byte and per-char tests). Indicative: 1.16x on English, 0.87x on non-Latin text when used alone. |
