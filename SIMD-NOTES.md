# SIMD-3: SimpleTokenizer ASCII fast path

Item 3 of indextables issue #403 (SIMD sub-branch). Branch
`cleanroom/simd-3-simple-tokenizer-ascii`, based on `cleanroom/upstream-main-rebase`
(`f82f2bc0`: upstream tantivy `c65588c2` plus the fork patches, see `PORT-NOTES.md`).
Like `PORT-NOTES.md`, this file is a working note and is not meant to go upstream.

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
   `alnum_cache::is_alphanumeric` until it meets a char of the other class (that is the
   boundary) or an ASCII char (back to step 1).

Classification kernels (`mod classify`), all returning `(alnum, non_ascii)`:

| kernel | where | unsafe |
|---|---|---|
| `classify_sse2`: 4 x 16-byte loads, signed range compares, `movemask` | x86_64 (`cfg(target_feature = "sse2")`) | 1 call into a `#[target_feature(enable = "sse2")]` fn, 1 `_mm_loadu_si128`; each with a `SAFETY` comment |
| `classify_swar`: 8 x `u64`, carry-free byte range checks, multiply-gather of the high bits | every other target, aarch64 included | none |
| `classify_scalar`: byte loop, `u8::is_ascii_alphanumeric` | tests only (the reference) | none |

`alnum_cache` memoizes `char::is_alphanumeric` for U+0000..=U+FFFF as one bit per code
point (8 KiB of static `AtomicU64`s), filled lazily 64 code points at a time **by calling
`char::is_alphanumeric`**; above U+FFFF it calls `char::is_alphanumeric` directly. This
was not in the original brief; it is here because profiling showed that
`char::is_alphanumeric` costs 40-75 ns for common punctuation (`’` 74 ns, `—` 60 ns,
`Ж` 42 ns, measured in a standalone loop here) because it searches two Unicode tables,
and `benches/alice.txt` alone has 3,255 such chars: roughly a third of the old
tokenizer's time, which an ASCII-only fast path cannot touch.

### Dispatch

SSE2 is part of the x86_64 baseline (every x86_64 CPU has it; `target_feature = "sse2"`
is on for every x86_64 target rustc ships), so the SSE2 kernel is selected at compile time
and can never execute an unsupported instruction; no `is_x86_feature_detected!` is
needed. AVX2 was not added: classification is a small share of the time (a 64-byte block
serves ~10 tokens; the per-token work dominates), and SWAR is within ~10% of SSE2 in the
prototype, so a wider kernel would not pay for a runtime check. aarch64 uses SWAR (no
NEON: `movemask` has no direct NEON equivalent and SWAR is already close). If
`target_feature = "sse2"` were ever off on x86_64, SWAR is used there too.

## Invariants

1. For every `&str`, the sequence of `advance()` results and the full `Token` after each
   call (`text`, `offset_from`, `offset_to`, `position`, `position_length`) is identical to
   the old char-based stream, including calls after the end (`position` keeps
   incrementing with `wrapping_add`, `text` is cleared).
2. A token is a maximal run of chars with `char::is_alphanumeric() == true`, as before.
   For ASCII bytes this equals `u8::is_ascii_alphanumeric`; for non-ASCII chars,
   `alnum_cache::is_alphanumeric(c) == c.is_alphanumeric()` for every `char`, and it is
   derived from the same std function at run time, so it follows whatever Unicode
   version the toolchain links (no table is baked into the source).
3. `offset` is always a char boundary: the block scan only stops on ASCII bytes or on
   the first byte of a non-ASCII char, and the char path advances by `len_utf8`.
4. The cache is race-free: a chunk's bits are stored (`Relaxed`) before its `FILLED`
   bit is set (`Release`); readers load `FILLED` with `Acquire`. Filling is a pure
   function of the chunk index, so concurrent fills store the same value.
5. No allocation added; `SimpleTokenStream` grows by 24 bytes (`AsciiBlock`). Static
   memory: 8 KiB + 128 B.
6. On-disk output: the tokenizer is the only thing that changed, and by (1) it emits the
   same tokens, offsets and positions, so postings, positions, term dictionaries, doc
   store and fast fields are bit-identical. Merge does not tokenize.

## Test evidence

New tests in `src/tokenizer/simple_tokenizer.rs` (`mod tests`). The old implementation is
kept verbatim in the tests as `ReferenceTokenStream`; comparisons are on the full trace
described in invariant 1.

| test | what |
|---|---|
| `test_simple_tokenizer` | existing test, unchanged |
| `test_edge_cases_match_reference` | empty, single char, single non-ASCII, NBSP, em dash, combining accent, superscript digits, Roman numeral, Arabic-Indic digits, CJK, Cyrillic, NUL/DEL/0x80, emoji, the ASCII bytes around the letter/digit ranges (`@[`{/:`), a 1000-byte token, a long gap |
| `test_every_char_matches_reference` | every `char` up to U+FFFF and every 97th above, alone and as `ab{c}cd {c}` |
| `test_reused_tokenizer_matches_reference` | one `SimpleTokenizer` reused over several texts |
| `test_classify_kernels_exhaustive_bytes` | every byte value at every one of the 64 positions, over three fills (`a`, space, `0xC3`): SWAR and the dispatched kernel against the scalar reference |
| `test_alnum_cache_matches_std_for_every_char` | all 1,112,064 chars, twice (filling pass, cached pass) |
| `test_alnum_cache_concurrent_fill` | 4 threads filling the BMP cache in different orders |
| `proptest_mixed_text_matches_reference` | 2000 cases, 0..300 chars weighted over ASCII letters/digits, ASCII separators and controls, non-ASCII letters/digits/numerics, non-ASCII separators, any `char` |
| `proptest_long_text_matches_reference` | 2000 cases, runs of 1..80 repeated chars: long tokens and gaps spanning several blocks |
| `proptest_ascii_text_matches_reference` | 2000 cases, `[\x00-\x7f]{0,100}` |
| `proptest_any_string_matches_reference` | 2000 cases, `any::<String>()` |
| `proptest_classify_kernels` | 2000 random 64-byte blocks (32 random bytes at a random shift) |

Mutation check (each mutant applied alone, then reverted): SSE2 digit range `'0'..='8'`,
SWAR digit bound `'9' + 2`, cache bit index `i ^ 1`, block skip `end() + 1`, cache
returning `false` above the BMP, and a spurious "is ASCII" stop all make several of the
tests above fail. The trace helpers assert progress, so a stream that stops advancing
fails instead of looping.

Suite results: see "Results" below.

## Bench numbers (indicative only)

`cargo bench --bench analyzer` (criterion, 200 samples), measured in this cloud container
(4 vCPU "Intel Xeon Processor @ 2.10GHz", shared, noisy), `before` = base `f82f2bc0` with
the extended bench, `after` = this branch. **Indicative only; the real A/B is on the
owner's workstation.**

| bench | before | after | change |
|---|---|---|---|
| `simple-tokenize-alice` (new; 174 KB English, 30,731 tokens, 3,255 non-ASCII chars) | 1.045 ms | 0.620 ms | -40.7% (1.69x) |
| `simple-tokenize-non-ascii` (new; French/Russian/Japanese/German, ~174 KB) | 1.777 ms | 0.402 ms | -76.7% (4.4x) |
| `default-tokenize-alice` (`default` analyzer: + `RemoveLongFilter` + `LowerCaser`) | 1.366 ms | 1.039 ms | -24.0% |
| `dynamic-tokenize-alice` (same filters, boxed) | 1.629 ms | 1.496 ms | -8.2% |

The 2-4x estimate holds for the tokenizer itself only partly on ASCII: the scan is now
~250 us of the 620 us; the rest is per-token work that did not change (copying the token
text into `Token::text`, the `advance` call). In the analyzers, `LowerCaser` and the
filter chain now dominate.

Prototype breakdown (standalone harness, scan only, no token copy, alice): old char loop
~950 us; ASCII-only fast path without the cache ~700 us (SWAR) / ~690 us (SSE2), with
per-call 16-byte scans; 64-byte blocks without the cache ~490 us; with the cache 265 us
(SWAR) / 245 us (SSE2); the same text with non-ASCII replaced by ASCII 195 us.

## Results

All in this container, toolchain stable 1.97.0 unless noted.

| check | result |
|---|---|
| `cargo test -p tantivy` (lib unit tests) | ok: 1376 passed, 0 failed, 8 ignored |
| `cargo test -p tantivy` (doc tests) | ok: 53 passed, 0 failed, 2 ignored |
| `cargo test -p tantivy --features failpoints --test failpoints` | ok: 5 passed |
| `cargo test --lib tokenizer::simple` (the 12 tests above), debug and `--release` | ok: 12 passed in each |
| `cargo test --target aarch64-unknown-linux-gnu --lib tokenizer` under `qemu-aarch64` (SWAR dispatch path) | ok: 70 passed |
| `cargo check --target aarch64-unknown-linux-gnu --lib --tests --benches` | ok, no warnings |
| `cargo +1.91 check --lib --tests` (declared `rust-version`) | ok, no warnings |
| `cargo clippy --all-targets` (x86_64) and `cargo clippy --lib --tests` (aarch64) | no warnings in the changed files; the existing ones elsewhere (`columnar` derivable impl, `bitpacker` `SVE` name on aarch64, `benches/agg_bench.rs` drop) are unchanged |
| `cargo +nightly fmt` | applied, clean |
| On-disk check: alice.txt line by line plus 400 non-ASCII docs, one `TEXT \| STORED` field (`default`) and one `en_stem` field with positions, single-threaded writer, one commit; built at base `f82f2bc0` and on this branch | `.idx`, `.pos`, `.term`, `.store`, `.fieldnorm`, `.fast`: identical length and hash (`meta.json` / lock files skipped: they hold UUIDs) |

Not changed and therefore not run separately: the other workspace crates (`columnar`,
`sstable`, `stacker`, ...), which do not depend on the tokenizer.

## Draft fork-contributions row (for the indextables repo)

| id | item | upstreamable | summary |
|---|---|---|---|
| FORK-n | SimpleTokenizer ASCII fast path (#403 SIMD-3) | yes | `SimpleTokenStream` classifies text 64 bytes at a time into alnum / non-ASCII bitmasks (SSE2 on x86_64, safe SWAR elsewhere) and finds token boundaries with `trailing_zeros`; non-ASCII chars go through a lazily filled BMP bitmap of `char::is_alphanumeric`. Tokens, offsets and positions identical to the char-based stream (proptests against the old implementation, exhaustive per-byte and per-char tests). Indicative: 1.7x on English, 4.4x on non-Latin text, -24% for the `default` analyzer. |

## Open questions

- MSRV: the brief says 1.99, `Cargo.toml` declares `rust-version = "1.91"`. The change
  uses nothing newer than 1.87 (safe `#[target_feature]` fns, `[const { .. }; N]`
  array repeat 1.79, `iter::repeat_n` 1.82 in tests) and was built with 1.91.
- `alnum_cache` is beyond the strict ASCII brief. It is exact by construction but adds
  8 KiB of process-wide static state; upstream may prefer it as a separate PR, or a
  smaller cache (e.g. U+0000..=U+2FFF).
- The SSE2 kernel buys ~10% over SWAR in the prototype for two `unsafe` blocks; dropping
  it (SWAR everywhere, zero `unsafe`) is a reasonable upstream simplification.
- Not measured on aarch64 (cross-checked only).
