use std::str::CharIndices;

use super::{Token, TokenStream, Tokenizer};

/// Tokenize the text by splitting on whitespaces and punctuation.
#[derive(Clone, Default)]
pub struct SimpleTokenizer {
    token: Token,
}

/// TokenStream produced by the `SimpleTokenizer`.
pub struct SimpleTokenStream<'a> {
    text: &'a str,
    chars: CharIndices<'a>,
    token: &'a mut Token,
}

impl Tokenizer for SimpleTokenizer {
    type TokenStream<'a> = SimpleTokenStream<'a>;
    fn token_stream<'a>(&'a mut self, text: &'a str) -> SimpleTokenStream<'a> {
        self.token.reset();
        SimpleTokenStream {
            text,
            chars: text.char_indices(),
            token: &mut self.token,
        }
    }
}

impl SimpleTokenStream<'_> {
    // search for the end of the current token.
    fn search_token_end(&mut self) -> usize {
        (&mut self.chars)
            .filter(|(_, c)| !alnum_cache::is_alphanumeric(*c))
            .map(|(offset, _)| offset)
            .next()
            .unwrap_or(self.text.len())
    }
}

impl TokenStream for SimpleTokenStream<'_> {
    fn advance(&mut self) -> bool {
        self.token.text.clear();
        self.token.position = self.token.position.wrapping_add(1);
        while let Some((offset_from, c)) = self.chars.next() {
            if alnum_cache::is_alphanumeric(c) {
                let offset_to = self.search_token_end();
                self.token.offset_from = offset_from;
                self.token.offset_to = offset_to;
                self.token.text.push_str(&self.text[offset_from..offset_to]);
                return true;
            }
        }
        false
    }

    fn token(&self) -> &Token {
        self.token
    }

    fn token_mut(&mut self) -> &mut Token {
        self.token
    }
}

// MEASUREMENT ARM (post-campaign simd3): FORK-43 cache module from 9a3b0c52 on the base tokenizer.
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
    use crate::tokenizer::tests::assert_token;
    use crate::tokenizer::{SimpleTokenizer, TextAnalyzer, Token};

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
}
