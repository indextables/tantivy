//! Adds a constant to a run of doc ids.
//!
//! Used by the merge fast path: when a source segment is stacked into the merged segment
//! without deletes, its doc ids map to the merged doc ids by a plain offset
//! (`new = old + base`), so a whole decoded block can be remapped at once.
//!
//! The kernel is chosen at runtime: AVX2 on x86_64 when the CPU has it, otherwise a
//! scalar loop (which the compiler auto-vectorizes with the baseline SSE2 / NEON).
//! All variants compute `dst[i] = src[i].wrapping_add(offset)` and are bit-identical.

use crate::DocId;

/// Writes `src[i].wrapping_add(offset)` into `dst[i]` for every `i`.
///
/// # Panics
///
/// Panics if `dst` and `src` do not have the same length.
#[inline]
pub(crate) fn add_offset(dst: &mut [DocId], src: &[DocId], offset: DocId) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: `add_offset_avx2` only requires the `avx2` target feature, whose
            // presence on the running CPU was just checked.
            unsafe { add_offset_avx2(dst, src, offset) };
            return;
        }
    }
    add_offset_scalar(dst, src, offset);
}

/// Portable kernel; always correct. The reference the other kernels are tested against.
#[inline]
pub(crate) fn add_offset_scalar(dst: &mut [DocId], src: &[DocId], offset: DocId) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s.wrapping_add(offset);
    }
}

/// AVX2 kernel: eight lanes per `vpaddd`, scalar tail.
///
/// Uses only safe intrinsics on unaligned loads/stores of in-bounds chunks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) fn add_offset_avx2(dst: &mut [DocId], src: &[DocId], offset: DocId) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_set1_epi32, _mm256_storeu_si256,
    };
    const LANES: usize = 8;
    debug_assert_eq!(dst.len(), src.len());
    let len = dst.len().min(src.len());
    let (dst, src) = (&mut dst[..len], &src[..len]);
    let offset_v = _mm256_set1_epi32(offset as i32);
    let mut dst_chunks = dst.chunks_exact_mut(LANES);
    let mut src_chunks = src.chunks_exact(LANES);
    for (d, s) in (&mut dst_chunks).zip(&mut src_chunks) {
        // SAFETY: `s` and `d` are exactly 8 `u32`s (32 bytes) long, so the unaligned
        // 256-bit load and store stay in bounds; `loadu`/`storeu` have no alignment
        // requirement. The `avx2` feature is enabled on this function.
        unsafe {
            let v = _mm256_loadu_si256(s.as_ptr() as *const __m256i);
            _mm256_storeu_si256(
                d.as_mut_ptr() as *mut __m256i,
                _mm256_add_epi32(v, offset_v),
            );
        }
    }
    add_offset_scalar(dst_chunks.into_remainder(), src_chunks.remainder(), offset);
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn reference(src: &[DocId], offset: DocId) -> Vec<DocId> {
        src.iter().map(|&s| s.wrapping_add(offset)).collect()
    }

    fn check_all_kernels(src: &[DocId], offset: DocId) {
        let expected = reference(src, offset);
        let mut dst = vec![0xDEAD_BEEF; src.len()];
        add_offset_scalar(&mut dst, src, offset);
        assert_eq!(dst, expected);
        let mut dst = vec![0xDEAD_BEEF; src.len()];
        add_offset(&mut dst, src, offset);
        assert_eq!(dst, expected);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut dst = vec![0xDEAD_BEEF; src.len()];
            // SAFETY: avx2 availability checked above.
            unsafe { add_offset_avx2(&mut dst, src, offset) };
            assert_eq!(dst, expected);
        }
    }

    #[test]
    fn edge_cases() {
        check_all_kernels(&[], 0);
        check_all_kernels(&[], u32::MAX);
        check_all_kernels(&[0], 0);
        check_all_kernels(&[u32::MAX], 1);
        check_all_kernels(&[u32::MAX - 1], 1);
        for len in [1, 7, 8, 9, 15, 16, 17, 127, 128, 129, 255, 256, 257] {
            let src: Vec<DocId> = (0..len as u32).collect();
            check_all_kernels(&src, 0);
            check_all_kernels(&src, 1);
            check_all_kernels(&src, u32::MAX);
            check_all_kernels(&src, i32::MAX as u32);
            let src: Vec<DocId> = (0..len as u32).map(|i| u32::MAX - i).collect();
            check_all_kernels(&src, 12345);
        }
    }

    #[test]
    #[should_panic]
    fn length_mismatch_panics() {
        let mut dst = [0u32; 3];
        add_offset(&mut dst, &[1, 2], 1);
    }

    proptest! {
        #[test]
        fn kernels_match_reference(
            src in proptest::collection::vec(any::<u32>(), 0..300),
            offset in prop_oneof![Just(0u32), Just(u32::MAX), any::<u32>()],
        ) {
            check_all_kernels(&src, offset);
        }
    }
}
