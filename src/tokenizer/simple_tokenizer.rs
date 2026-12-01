use super::{Token, TokenStream, Tokenizer};

/// Tokenize the text by splitting on whitespaces and punctuation.
///
/// A token is a maximal run of chars for which [`char::is_alphanumeric`] is true.
#[derive(Clone, Default)]
pub struct SimpleTokenizer {
    token: Token,
}

/// TokenStream produced by the `SimpleTokenizer`.
pub struct SimpleTokenStream<'a> {
    text: &'a str,
    /// Byte offset where the next search starts. Always a char boundary of `text`.
    offset: usize,
    /// Classification of the 64 bytes of `text` around `offset`.
    block: AsciiBlock,
    token: &'a mut Token,
}

impl Tokenizer for SimpleTokenizer {
    type TokenStream<'a> = SimpleTokenStream<'a>;
    fn token_stream<'a>(&'a mut self, text: &'a str) -> SimpleTokenStream<'a> {
        self.token.reset();
        SimpleTokenStream {
            text,
            offset: 0,
            block: AsciiBlock::EMPTY,
            token: &mut self.token,
        }
    }
}

impl SimpleTokenStream<'_> {
    /// Returns the offset of the first char at or after `pos` for which
    /// `is_alphanumeric() != ALNUM`, or `text.len()` if there is none.
    ///
    /// `pos` must be a char boundary; the result is one too.
    ///
    /// ASCII bytes are classified 64 at a time by [`AsciiBlock`] and skipped with bit
    /// operations. A non-ASCII char is decoded and classified by
    /// [`alnum_cache::is_alphanumeric`], which equals `char::is_alphanumeric`. For an
    /// ASCII char, `char::is_alphanumeric` and `u8::is_ascii_alphanumeric` agree.
    #[inline]
    fn skip_while<const ALNUM: bool>(&mut self, mut pos: usize) -> usize {
        let text = self.text;
        loop {
            if pos >= text.len() {
                return text.len();
            }
            if !self.block.contains(pos) {
                self.block = AsciiBlock::load(text.as_bytes(), pos);
            }
            let Some(stop) = self.block.find_stop::<ALNUM>(pos) else {
                pos = self.block.end();
                continue;
            };
            // Bytes past the end of the text are classified as ASCII non-alphanumeric.
            if stop >= text.len() {
                return text.len();
            }
            if self.block.is_ascii(stop) {
                return stop;
            }
            // `stop` is the first byte of a non-ASCII char: everything skipped so far
            // was whole ASCII bytes or whole chars.
            pos = stop;
            for c in text[pos..].chars() {
                if c.is_ascii() {
                    break;
                }
                if alnum_cache::is_alphanumeric(c) != ALNUM {
                    return pos;
                }
                pos += c.len_utf8();
            }
        }
    }
}

impl TokenStream for SimpleTokenStream<'_> {
    fn advance(&mut self) -> bool {
        self.token.text.clear();
        self.token.position = self.token.position.wrapping_add(1);
        let offset_from = self.skip_while::<false>(self.offset);
        if offset_from == self.text.len() {
            self.offset = offset_from;
            return false;
        }
        let offset_to = self.skip_while::<true>(offset_from);
        self.offset = offset_to;
        self.token.offset_from = offset_from;
        self.token.offset_to = offset_to;
        self.token.text.push_str(&self.text[offset_from..offset_to]);
        true
    }

    fn token(&self) -> &Token {
        self.token
    }

    fn token_mut(&mut self) -> &mut Token {
        self.token
    }
}

/// Classification of 64 consecutive bytes `base..base + 64` of a text: bit `i` of a mask
/// describes byte `base + i`. Bytes past the end of the text read as `0` (ASCII, not
/// alphanumeric).
#[derive(Clone, Copy)]
struct AsciiBlock {
    base: usize,
    /// Bit set iff the byte is ASCII alphanumeric.
    alnum: u64,
    /// Bit set iff the byte is not ASCII (`>= 0x80`).
    non_ascii: u64,
}

impl AsciiBlock {
    /// A block that contains no offset of any text: `pos.wrapping_sub(base)` is
    /// `pos + 64` for every `pos <= isize::MAX`, the bound on a `str`'s length.
    const EMPTY: AsciiBlock = AsciiBlock {
        base: usize::MAX - 63,
        alnum: 0,
        non_ascii: 0,
    };

    #[inline]
    fn load(bytes: &[u8], base: usize) -> AsciiBlock {
        let (alnum, non_ascii) = match bytes.get(base..base + 64) {
            Some(chunk) => classify::classify(chunk.try_into().unwrap()),
            None => {
                let rest = &bytes[base..];
                let mut padded = [0u8; 64];
                padded[..rest.len()].copy_from_slice(rest);
                classify::classify(&padded)
            }
        };
        AsciiBlock {
            base,
            alnum,
            non_ascii,
        }
    }

    #[inline]
    fn contains(&self, pos: usize) -> bool {
        pos.wrapping_sub(self.base) < 64
    }

    #[inline]
    fn end(&self) -> usize {
        self.base + 64
    }

    /// The first offset in `pos..self.end()` holding a non-ASCII byte or an ASCII byte
    /// whose `is_ascii_alphanumeric()` differs from `ALNUM`. `pos` must be in the block.
    #[inline]
    fn find_stop<const ALNUM: bool>(&self, pos: usize) -> Option<usize> {
        let stops = if ALNUM {
            // Non-ASCII bytes are not in `alnum`, so they are stops.
            !self.alnum
        } else {
            self.alnum | self.non_ascii
        };
        let stops = stops >> (pos - self.base);
        (stops != 0).then(|| pos + stops.trailing_zeros() as usize)
    }

    /// `pos` must be in the block.
    #[inline]
    fn is_ascii(&self, pos: usize) -> bool {
        (self.non_ascii >> (pos - self.base)) & 1 == 0
    }
}

/// `classify(block) -> (alnum, non_ascii)`: bit `i` of `alnum` is set iff `block[i]` is
/// ASCII alphanumeric, bit `i` of `non_ascii` iff `block[i] >= 0x80`.
///
/// Dispatch: on x86_64, SSE2 is part of the target's baseline (every x86_64 CPU has
/// it), so the SSE2 kernel is selected at compile time by `target_feature = "sse2"`
/// and cannot execute an unsupported instruction. Everywhere else (aarch64 included)
/// the SWAR kernel, 8 bytes per `u64` in safe code, is used. Both are tested against
/// [`classify_scalar`](classify::classify_scalar).
mod classify {
    /// Byte-at-a-time reference implementation.
    #[cfg(test)]
    pub(super) fn classify_scalar(block: &[u8; 64]) -> (u64, u64) {
        let mut alnum = 0u64;
        let mut non_ascii = 0u64;
        for (i, &byte) in block.iter().enumerate() {
            alnum |= u64::from(byte.is_ascii_alphanumeric()) << i;
            non_ascii |= u64::from(!byte.is_ascii()) << i;
        }
        (alnum, non_ascii)
    }

    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;

    /// High bit of each byte of `x` set iff that byte is `>= lo`.
    /// Every byte of `x` must be `<= 0x7f`, and `lo` in `1..=0x80`: then no byte sum
    /// exceeds `0xff`, so no carry crosses into the next byte.
    #[inline(always)]
    fn ge(x: u64, lo: u8) -> u64 {
        x.wrapping_add(LO * u64::from(0x80 - lo)) & HI
    }

    /// High bit of each byte of `word` set iff that byte is ASCII alphanumeric.
    #[inline(always)]
    fn alnum_high_bits(word: u64) -> u64 {
        let x = word & !HI;
        // Letters fold onto 'a'..='z' with `| 0x20`; no other ASCII byte lands there.
        let folded = x | (LO * 0x20);
        let letter = ge(folded, b'a') & !ge(folded, b'z' + 1);
        let digit = ge(x, b'0') & !ge(x, b'9' + 1);
        // `x` dropped the high bit; drop the bytes that had it.
        (letter | digit) & !word
    }

    /// Gathers the high bit of byte `i` of `high_bits` into bit `i` (`i < 8`).
    /// Multiplying the byte-LSBs by the constant puts bit `8i` at `56 + i` without
    /// carries: every other product term lands below bit 56 on its own bit or above 63.
    #[inline(always)]
    fn gather_high_bits(high_bits: u64) -> u64 {
        ((high_bits >> 7) & LO).wrapping_mul(0x0102_0408_1020_4080) >> 56
    }

    /// 8 bytes per `u64`, in safe code.
    #[inline]
    #[cfg_attr(all(target_arch = "x86_64", target_feature = "sse2"), allow(dead_code))]
    pub(super) fn classify_swar(block: &[u8; 64]) -> (u64, u64) {
        let mut alnum = 0u64;
        let mut non_ascii = 0u64;
        for (i, chunk) in block.chunks_exact(8).enumerate() {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            alnum |= gather_high_bits(alnum_high_bits(word)) << (8 * i);
            non_ascii |= gather_high_bits(word & HI) << (8 * i);
        }
        (alnum, non_ascii)
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    pub(super) use classify_swar as classify;
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub(super) use sse2::classify_sse2 as classify;

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    mod sse2 {
        use std::arch::x86_64::{
            __m128i, _mm_and_si128, _mm_cmpgt_epi8, _mm_cmplt_epi8, _mm_loadu_si128,
            _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8,
        };

        /// 16 bytes per SSE2 register.
        #[inline]
        pub(in super::super) fn classify_sse2(block: &[u8; 64]) -> (u64, u64) {
            // SAFETY: this module only exists under `cfg(target_feature = "sse2")`, so
            // every CPU this binary can run on has SSE2.
            unsafe { classify_sse2_impl(block) }
        }

        /// Lanes set where the byte of `v`, read as `i8`, is in `lo..=hi`.
        /// `lo` and `hi` must be in `1..=0x7e`. The compares are signed: a non-ASCII
        /// byte is negative, so it is below every such bound and never in range.
        #[inline]
        #[target_feature(enable = "sse2")]
        fn in_range(v: __m128i, lo: u8, hi: u8) -> __m128i {
            _mm_and_si128(
                _mm_cmpgt_epi8(v, _mm_set1_epi8(lo as i8 - 1)),
                _mm_cmplt_epi8(v, _mm_set1_epi8(hi as i8 + 1)),
            )
        }

        #[inline]
        #[target_feature(enable = "sse2")]
        fn classify_sse2_impl(block: &[u8; 64]) -> (u64, u64) {
            let mut alnum = 0u64;
            let mut non_ascii = 0u64;
            for (i, chunk) in block.chunks_exact(16).enumerate() {
                // SAFETY: `chunk` is 16 readable bytes and `_mm_loadu_si128` has no
                // alignment requirement.
                let v = unsafe { _mm_loadu_si128(chunk.as_ptr() as *const __m128i) };
                // Letters fold onto 'a'..='z' with `| 0x20`. A non-ASCII byte keeps
                // its high bit through the fold, so it stays negative.
                let folded = _mm_or_si128(v, _mm_set1_epi8(0x20));
                let is_alnum = _mm_or_si128(in_range(folded, b'a', b'z'), in_range(v, b'0', b'9'));
                // `_mm_movemask_epi8` gathers the high bit of each byte; the `u16`
                // cast drops the (zero) upper bits of the `i32`.
                alnum |= u64::from(_mm_movemask_epi8(is_alnum) as u16) << (16 * i);
                non_ascii |= u64::from(_mm_movemask_epi8(v) as u16) << (16 * i);
            }
            (alnum, non_ascii)
        }
    }
}

/// `char::is_alphanumeric` for non-ASCII chars, memoized for the Basic Multilingual
/// Plane.
///
/// `char::is_alphanumeric` searches two Unicode tables; for common punctuation such as
/// `’` or `—` that costs tens of nanoseconds per char, more than the rest of the
/// tokenizer per token. This cache stores the answer as one bit per code point
/// U+0000..=U+FFFF (8 KiB), filled lazily 64 code points at a time *by calling
/// `char::is_alphanumeric`*, so it returns exactly what the standard library linked into
/// this binary returns. Chars above U+FFFF call `char::is_alphanumeric` directly.
///
/// Concurrency: filling is idempotent (a pure function of the chunk), so two threads
/// filling the same chunk store the same value. A chunk's bits are stored before its
/// `FILLED` flag is set with `Release`; a reader that sees the flag with `Acquire` sees
/// the bits.
mod alnum_cache {
    use std::sync::atomic::{AtomicU64, Ordering};

    const CHUNKS: usize = 0x1_0000 / 64;
    static BITS: [AtomicU64; CHUNKS] = [const { AtomicU64::new(0) }; CHUNKS];
    static FILLED: [AtomicU64; CHUNKS / 64] = [const { AtomicU64::new(0) }; CHUNKS / 64];

    #[inline]
    pub(super) fn is_alphanumeric(c: char) -> bool {
        let code = c as u32;
        if code >= 0x1_0000 {
            return c.is_alphanumeric();
        }
        let chunk = (code / 64) as usize;
        let filled = (FILLED[chunk / 64].load(Ordering::Acquire) >> (chunk % 64)) & 1 != 0;
        let bits = if filled {
            BITS[chunk].load(Ordering::Relaxed)
        } else {
            fill(chunk)
        };
        (bits >> (code % 64)) & 1 != 0
    }

    #[cold]
    #[inline(never)]
    fn fill(chunk: usize) -> u64 {
        let mut bits = 0u64;
        for i in 0..64u32 {
            // Surrogates (U+D800..=U+DFFF) are not chars; they are never looked up.
            if char::from_u32(chunk as u32 * 64 + i).is_some_and(char::is_alphanumeric) {
                bits |= 1 << i;
            }
        }
        BITS[chunk].store(bits, Ordering::Relaxed);
        FILLED[chunk / 64].fetch_or(1 << (chunk % 64), Ordering::Release);
        bits
    }
}

#[cfg(test)]
mod tests {
    use std::str::CharIndices;

    use proptest::prelude::*;

    use super::{alnum_cache, classify};
    use crate::tokenizer::tests::assert_token;
    use crate::tokenizer::{SimpleTokenizer, TextAnalyzer, Token, TokenStream, Tokenizer};

    #[test]
    fn test_simple_tokenizer() {
        let tokens = token_stream_helper("Hello, happy tax payer!");
        assert_eq!(tokens.len(), 4);
        assert_token(&tokens[0], 0, "Hello", 0, 5);
        assert_token(&tokens[1], 1, "happy", 7, 12);
        assert_token(&tokens[2], 2, "tax", 13, 16);
        assert_token(&tokens[3], 3, "payer", 17, 22);
    }

    fn token_stream_helper(text: &str) -> Vec<Token> {
        let mut a = TextAnalyzer::from(SimpleTokenizer::default());
        let mut token_stream = a.token_stream(text);
        let mut tokens: Vec<Token> = vec![];
        let mut add_token = |token: &Token| {
            tokens.push(token.clone());
        };
        token_stream.process(&mut add_token);
        tokens
    }

    /// The char-based implementation this file had before the ASCII fast path, kept
    /// verbatim as the reference.
    struct ReferenceTokenStream<'a> {
        text: &'a str,
        chars: CharIndices<'a>,
        token: Token,
    }

    impl<'a> ReferenceTokenStream<'a> {
        fn new(text: &'a str) -> Self {
            let mut token = Token::default();
            token.reset();
            ReferenceTokenStream {
                text,
                chars: text.char_indices(),
                token,
            }
        }

        fn search_token_end(&mut self) -> usize {
            (&mut self.chars)
                .filter(|(_, c)| !c.is_alphanumeric())
                .map(|(offset, _)| offset)
                .next()
                .unwrap_or(self.text.len())
        }

        fn advance(&mut self) -> bool {
            self.token.text.clear();
            self.token.position = self.token.position.wrapping_add(1);
            while let Some((offset_from, c)) = self.chars.next() {
                if c.is_alphanumeric() {
                    let offset_to = self.search_token_end();
                    self.token.offset_from = offset_from;
                    self.token.offset_to = offset_to;
                    self.token.text.push_str(&self.text[offset_from..offset_to]);
                    return true;
                }
            }
            false
        }
    }

    /// Every `advance` result and the full token state after it, including two calls
    /// past the end (the position keeps counting there).
    fn trace_new(text: &str) -> Vec<(bool, Token)> {
        let mut tokenizer = SimpleTokenizer::default();
        let mut stream = tokenizer.token_stream(text);
        let mut trace = vec![(true, stream.token().clone())];
        let mut past_end = 0;
        while past_end < 2 {
            // A text of n bytes has at most n tokens; fail instead of looping forever.
            assert!(trace.len() <= text.len() + 3, "no progress on {text:?}");
            let advanced = stream.advance();
            trace.push((advanced, stream.token().clone()));
            past_end += usize::from(!advanced);
        }
        trace
    }

    fn trace_reference(text: &str) -> Vec<(bool, Token)> {
        let mut stream = ReferenceTokenStream::new(text);
        let mut trace = vec![(true, stream.token.clone())];
        let mut past_end = 0;
        while past_end < 2 {
            // A text of n bytes has at most n tokens; fail instead of looping forever.
            assert!(trace.len() <= text.len() + 3, "no progress on {text:?}");
            let advanced = stream.advance();
            trace.push((advanced, stream.token.clone()));
            past_end += usize::from(!advanced);
        }
        trace
    }

    fn assert_same_as_reference(text: &str) {
        assert_eq!(trace_new(text), trace_reference(text), "text: {text:?}");
    }

    /// Reusing one tokenizer across texts must not leak state between streams.
    #[test]
    fn test_reused_tokenizer_matches_reference() {
        let mut tokenizer = SimpleTokenizer::default();
        for text in ["héllo wörld 42", "", "a", "...", "x y z"] {
            let mut stream = tokenizer.token_stream(text);
            let mut reference = ReferenceTokenStream::new(text);
            loop {
                let advanced = stream.advance();
                assert_eq!(advanced, reference.advance());
                assert_eq!(stream.token(), &reference.token);
                if !advanced {
                    break;
                }
            }
        }
    }

    #[test]
    fn test_edge_cases_match_reference() {
        let long_word = "a".repeat(1000);
        let long_gap = format!("{}x{}", " ".repeat(77), "-".repeat(33));
        for text in [
            "",
            "a",
            " ",
            "é",
            "\u{a0}",
            "aé",
            "éa",
            "a\u{a0}b",
            "a—b",
            "ab, cd",
            "0123456789abcdefABCDEF",
            "x².y³ ½ Ⅻ",
            "١٢٣ hello ٤٥٦",
            "東京都は日本の首都",
            "Москва — столица",
            "e\u{301}cole",
            "\u{0}a\u{7f}b\u{80}c",
            "a\u{1F600}b",
            "@[`{/:",
            "AZaz09",
            long_word.as_str(),
            long_gap.as_str(),
        ] {
            assert_same_as_reference(text);
        }
    }

    /// Every byte value at every position of a block, over three fills.
    #[test]
    fn test_classify_kernels_exhaustive_bytes() {
        for fill in [b'a', b' ', 0xC3] {
            for pos in 0..64 {
                for byte in 0..=255u8 {
                    let mut block = [fill; 64];
                    block[pos] = byte;
                    check_kernels(&block);
                }
            }
        }
    }

    fn check_kernels(block: &[u8; 64]) {
        let expected = classify::classify_scalar(block);
        assert_eq!(classify::classify_swar(block), expected, "{block:?}");
        assert_eq!(classify::classify(block), expected, "{block:?}");
    }

    #[test]
    fn test_alnum_cache_matches_std_for_every_char() {
        // Run twice: the first pass fills the cache, the second reads it.
        for _ in 0..2 {
            for c in (0..=0x10FFFFu32).filter_map(char::from_u32) {
                assert_eq!(
                    alnum_cache::is_alphanumeric(c),
                    c.is_alphanumeric(),
                    "{c:?}"
                );
            }
        }
    }

    #[test]
    fn test_alnum_cache_concurrent_fill() {
        let threads: Vec<_> = (0..4)
            .map(|t| {
                std::thread::spawn(move || {
                    // Different threads walk the planes in different orders.
                    for code in (0..0x1_0000u32).map(|i| (i * 7919 + t * 4099) % 0x1_0000) {
                        if let Some(c) = char::from_u32(code) {
                            assert_eq!(alnum_cache::is_alphanumeric(c), c.is_alphanumeric());
                        }
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
    }

    /// Every char up to U+FFFF and a sample above, alone and between ASCII letters.
    #[test]
    fn test_every_char_matches_reference() {
        let chars = (0..=0xFFFFu32)
            .chain((0x10000..=0x10FFFF).step_by(97))
            .filter_map(char::from_u32);
        for c in chars {
            assert_same_as_reference(&format!("{c}"));
            assert_same_as_reference(&format!("ab{c}cd {c}"));
        }
    }

    /// Chars that exercise each class: ASCII alnum, ASCII separators, non-ASCII alnum
    /// (letters, digits, other numerics), non-ASCII separators, and multi-byte widths.
    fn mixed_char() -> impl Strategy<Value = char> {
        prop_oneof![
            8 => prop::char::range('a', 'z'),
            2 => prop::char::range('A', 'Z'),
            2 => prop::char::range('0', '9'),
            4 => prop::sample::select(vec![' ', ' ', ',', '.', '-', '\n', '\t', '\'', '_', '\0', '\u{7f}', '@', '[', '`', '{']),
            2 => prop::sample::select(vec!['é', 'ß', 'Ж', 'ω', '東', '١', '²', 'Ⅻ', '\u{10400}']),
            1 => prop::sample::select(vec!['\u{a0}', '—', '€', '\u{301}', '\u{1F600}', '\u{3000}']),
            1 => any::<char>(),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        #[test]
        fn proptest_mixed_text_matches_reference(
            chars in prop::collection::vec(mixed_char(), 0..300)
        ) {
            let text: String = chars.into_iter().collect();
            prop_assert_eq!(trace_new(&text), trace_reference(&text));
        }

        #[test]
        fn proptest_ascii_text_matches_reference(text in "[\\x00-\\x7f]{0,100}") {
            prop_assert_eq!(trace_new(&text), trace_reference(&text));
        }

        #[test]
        fn proptest_any_string_matches_reference(text in any::<String>()) {
            prop_assert_eq!(trace_new(&text), trace_reference(&text));
        }

        #[test]
        fn proptest_classify_kernels(bytes in prop::array::uniform32(any::<u8>()), shift in 0usize..32) {
            let mut block = [0u8; 64];
            block[shift..shift + 32].copy_from_slice(&bytes);
            check_kernels(&block);
        }

        /// Texts long enough to span several 64-byte blocks, with long tokens and gaps.
        #[test]
        fn proptest_long_text_matches_reference(
            runs in prop::collection::vec((mixed_char(), 1usize..80), 0..20)
        ) {
            let text: String = runs.into_iter().flat_map(|(c, n)| std::iter::repeat_n(c, n)).collect();
            prop_assert_eq!(trace_new(&text), trace_reference(&text));
        }
    }
}
