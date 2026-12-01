//! Longest common prefix of two byte strings.
//!
//! This is on the hot path of every sstable write (`Writer::insert_key` computes the shared
//! prefix with the previous key for every key, which is how term dictionaries are built and
//! merged) and of the block-level key comparisons done while streaming.
//!
//! The implementation compares 8 bytes at a time: the two words are XORed and the index of
//! the first differing byte is `trailing_zeros / 8` of the little-endian XOR. A final,
//! overlapping word covers the tail, so no byte-by-byte loop runs once the shorter input is at
//! least 8 bytes long. Shorter inputs use the same trick with 4-byte words, then single bytes.
//!
//! The result is exactly the one of [`common_prefix_len_scalar`] (the original
//! implementation, kept as the reference) for every input; this is checked by property tests.
//!
//! It is plain, portable Rust (no `unsafe`, no target-specific code), so it is the same on
//! every architecture, including aarch64. 16/32-byte SIMD variants (SSE2, and AVX2 with runtime
//! detection) were measured: they were slower on the short shared prefixes typical of term
//! dictionaries and only pulled ahead beyond ~24 (SSE2) or ~128 (AVX2) shared bytes.
//!
//! This file has no dependency on the rest of the crate so that the benchmark can include it
//! directly (`#[path]`) without making the function public.

/// Reference implementation: the original byte-at-a-time loop.
#[inline]
#[allow(dead_code)] // Used by tests and benches only.
pub(crate) fn common_prefix_len_scalar(left: &[u8], right: &[u8]) -> usize {
    left.iter()
        .cloned()
        .zip(right.iter().cloned())
        .take_while(|(left, right)| left == right)
        .count()
}

/// Reads the 8 bytes at `pos` as a little-endian word. `pos + 8 <= bytes.len()` must hold.
#[inline(always)]
fn read_u64_le(bytes: &[u8], pos: usize) -> u64 {
    let word: [u8; 8] = bytes[pos..pos + 8].try_into().unwrap();
    u64::from_le_bytes(word)
}

/// Reads the 4 bytes at `pos` as a little-endian word. `pos + 4 <= bytes.len()` must hold.
#[inline(always)]
fn read_u32_le(bytes: &[u8], pos: usize) -> u32 {
    let word: [u8; 4] = bytes[pos..pos + 4].try_into().unwrap();
    u32::from_le_bytes(word)
}

/// Given two byte strings, returns the length of their longest common prefix.
///
/// Word-at-a-time; returns the same value as [`common_prefix_len_scalar`] for all inputs.
#[inline]
pub(crate) fn common_prefix_len(left: &[u8], right: &[u8]) -> usize {
    let len = left.len().min(right.len());
    // Reslicing to the same length lets the compiler drop the bound checks below.
    let left = &left[..len];
    let right = &right[..len];

    if len >= 8 {
        let mut pos = 0;
        while pos + 8 <= len {
            let diff = read_u64_le(left, pos) ^ read_u64_le(right, pos);
            if diff != 0 {
                // In a little-endian word the first byte is the least significant one.
                return pos + (diff.trailing_zeros() / 8) as usize;
            }
            pos += 8;
        }
        if pos == len {
            return len;
        }
        // Tail of 1..=7 bytes: compare the last 8 bytes. The bytes before `pos` are known to
        // be equal, so the first differing byte of this overlapping word is the first
        // differing byte at or after `pos`.
        let last = len - 8;
        let diff = read_u64_le(left, last) ^ read_u64_le(right, last);
        if diff != 0 {
            return last + (diff.trailing_zeros() / 8) as usize;
        }
        return len;
    }

    if len >= 4 {
        // 4..=7 bytes: two (possibly overlapping) 4-byte words.
        let diff = read_u32_le(left, 0) ^ read_u32_le(right, 0);
        if diff != 0 {
            return (diff.trailing_zeros() / 8) as usize;
        }
        let last = len - 4;
        let diff = read_u32_le(left, last) ^ read_u32_le(right, last);
        if diff != 0 {
            return last + (diff.trailing_zeros() / 8) as usize;
        }
        return len;
    }

    // 0..=3 bytes.
    let mut pos = 0;
    while pos < len && left[pos] == right[pos] {
        pos += 1;
    }
    pos
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{common_prefix_len, common_prefix_len_scalar};

    fn check(left: &[u8], right: &[u8]) {
        let expected = common_prefix_len_scalar(left, right);
        assert_eq!(
            common_prefix_len(left, right),
            expected,
            "{left:?} {right:?}"
        );
        assert_eq!(
            common_prefix_len(right, left),
            expected,
            "{right:?} {left:?}"
        );
    }

    #[test]
    fn test_common_prefix_len_exhaustive_small() {
        // Every length pair up to 40 bytes (crossing the 4- and 8-byte boundaries several
        // times), every mismatch position, with both bytes extreme (0x00 vs 0xFF) and adjacent
        // (differing in the lowest or the highest bit only).
        let pairs: [(u8, u8); 4] = [(0x00, 0xFF), (0x41, 0x42), (0x7F, 0xFF), (0xFE, 0xFF)];
        for left_len in 0..=40usize {
            let base: Vec<u8> = (0..left_len as u32).map(|i| (i * 37 % 251) as u8).collect();
            for right_len in 0..=40usize {
                let mut right: Vec<u8> = (0..right_len as u32)
                    .map(|i| (i * 37 % 251) as u8)
                    .collect();
                check(&base, &right);
                for pos in 0..left_len.min(right_len) {
                    for &(a, b) in &pairs {
                        let mut left = base.clone();
                        left[pos] = a;
                        right[pos] = b;
                        check(&left, &right);
                        // Also a second mismatch later on: only the first counts.
                        if pos + 3 < left_len.min(right_len) {
                            left[pos + 3] ^= 0x80;
                            check(&left, &right);
                        }
                    }
                    right[pos] = base[pos];
                }
            }
        }
    }

    #[test]
    fn test_common_prefix_len_edges() {
        check(b"", b"");
        check(b"", b"a");
        check(b"a", b"a");
        check(&[0xFF; 1], &[0xFF; 1]);
        check(&[0xFF; 64], &[0xFF; 64]);
        check(&[0xFF; 64], &[0xFF; 65]);
        check(&[0u8; 1024], &[0u8; 1024]);
        check(
            "héllo wörld ünïcode".as_bytes(),
            "héllo wörld ünïcodé".as_bytes(),
        );
        check("日本語のテキスト".as_bytes(), "日本語のテキト".as_bytes());
        // Differ only at the very last byte of a long key.
        let mut long = vec![7u8; 4096];
        let long2 = long.clone();
        long[4095] = 8;
        check(&long, &long2);
    }

    /// Two byte strings sharing a random prefix, so that long common prefixes are common.
    fn prefixed_pair() -> impl Strategy<Value = (Vec<u8>, Vec<u8>)> {
        (
            proptest::collection::vec(any::<u8>(), 0..80),
            proptest::collection::vec(any::<u8>(), 0..24),
            proptest::collection::vec(any::<u8>(), 0..24),
        )
            .prop_map(|(prefix, mut a, mut b)| {
                let mut left = prefix.clone();
                left.append(&mut a);
                let mut right = prefix;
                right.append(&mut b);
                (left, right)
            })
    }

    /// Strings over a two-letter alphabet: equal bytes are frequent at every position.
    fn small_alphabet() -> impl Strategy<Value = Vec<u8>> {
        proptest::collection::vec(prop_oneof![Just(0u8), Just(0xFFu8)], 0..40)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(10_000))]

        #[test]
        fn proptest_common_prefix_len_random(
            left in proptest::collection::vec(any::<u8>(), 0..64),
            right in proptest::collection::vec(any::<u8>(), 0..64),
        ) {
            check(&left, &right);
        }

        #[test]
        fn proptest_common_prefix_len_shared_prefix((left, right) in prefixed_pair()) {
            check(&left, &right);
        }

        #[test]
        fn proptest_common_prefix_len_small_alphabet(
            left in small_alphabet(),
            right in small_alphabet(),
        ) {
            check(&left, &right);
        }

        #[test]
        fn proptest_common_prefix_len_unicode(left in ".{0,24}", right in ".{0,24}") {
            check(left.as_bytes(), right.as_bytes());
            let joined = format!("{left}{right}");
            check(joined.as_bytes(), left.as_bytes());
        }

        #[test]
        fn proptest_common_prefix_len_offsets(
            (left, right) in prefixed_pair(),
            skip_left in 0usize..8,
            skip_right in 0usize..8,
        ) {
            // Unaligned starting addresses.
            let left = &left[skip_left.min(left.len())..];
            let right = &right[skip_right.min(right.len())..];
            check(left, right);
        }
    }
}
