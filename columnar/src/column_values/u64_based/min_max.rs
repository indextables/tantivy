//! `(min, max)` of a slice of `u64`, with runtime CPU dispatch.
//!
//! The kernel is one portable function written over fixed-width lane arrays, so that LLVM
//! vectorizes it. It is compiled three times on x86_64: for the baseline target (SSE2, the
//! scalar fallback), with AVX2, and with AVX-512F (which has a native unsigned 64-bit
//! min/max, `vpminuq`/`vpmaxuq`). The best variant the running CPU supports is picked at
//! call time with `is_x86_feature_detected!`. On aarch64, NEON is part of the baseline, so the
//! portable function is used as is. Every variant computes the same mathematical result.
//!
//! The `portable-min-max` feature (benchmarking only) always uses the portable function.

/// Returns `(min, max)` of `vals`, or `None` if `vals` is empty.
#[inline]
pub(crate) fn min_max_u64(vals: &[u64]) -> Option<(u64, u64)> {
    if vals.is_empty() {
        return None;
    }
    Some(dispatch(vals))
}

#[cfg(all(target_arch = "x86_64", not(feature = "portable-min-max")))]
#[inline]
fn dispatch(vals: &[u64]) -> (u64, u64) {
    // Short slices are not worth the feature check.
    if vals.len() >= 64 {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU supports AVX-512F, checked just above; that is the only
            // requirement of a `#[target_feature(enable = "avx512f")]` function.
            return unsafe { min_max_avx512(vals) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2, checked just above; that is the only requirement
            // of a `#[target_feature(enable = "avx2")]` function.
            return unsafe { min_max_avx2(vals) };
        }
    }
    min_max_portable(vals)
}

#[cfg(any(not(target_arch = "x86_64"), feature = "portable-min-max"))]
#[inline]
fn dispatch(vals: &[u64]) -> (u64, u64) {
    min_max_portable(vals)
}

#[cfg(target_arch = "x86_64")]
// Unused outside tests when `portable-min-max` disables the dispatch.
#[cfg_attr(feature = "portable-min-max", allow(dead_code))]
#[target_feature(enable = "avx2")]
fn min_max_avx2(vals: &[u64]) -> (u64, u64) {
    min_max_portable(vals)
}

#[cfg(target_arch = "x86_64")]
// Unused outside tests when `portable-min-max` disables the dispatch.
#[cfg_attr(feature = "portable-min-max", allow(dead_code))]
#[target_feature(enable = "avx512f")]
fn min_max_avx512(vals: &[u64]) -> (u64, u64) {
    min_max_portable(vals)
}

/// The scalar fallback, and the body of every dispatched variant.
///
/// Returns `(u64::MAX, 0)` for an empty slice.
#[inline(always)]
pub(crate) fn min_max_portable(vals: &[u64]) -> (u64, u64) {
    const LANES: usize = 8;
    let (chunks, remainder) = vals.as_chunks::<LANES>();
    let mut mins = [u64::MAX; LANES];
    let mut maxs = [u64::MIN; LANES];
    for chunk in chunks {
        for lane in 0..LANES {
            mins[lane] = mins[lane].min(chunk[lane]);
            maxs[lane] = maxs[lane].max(chunk[lane]);
        }
    }
    let mut min = u64::MAX;
    let mut max = u64::MIN;
    for lane in 0..LANES {
        min = min.min(mins[lane]);
        max = max.max(maxs[lane]);
    }
    for &val in remainder {
        min = min.min(val);
        max = max.max(val);
    }
    (min, max)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn reference(vals: &[u64]) -> Option<(u64, u64)> {
        Some((*vals.iter().min()?, *vals.iter().max()?))
    }

    #[test]
    fn test_min_max_edges() {
        assert_eq!(min_max_u64(&[]), None);
        assert_eq!(min_max_u64(&[7]), Some((7, 7)));
        assert_eq!(min_max_u64(&[u64::MAX, 0]), Some((0, u64::MAX)));
        let mut vals = vec![5u64; 200];
        assert_eq!(min_max_u64(&vals), Some((5, 5)));
        vals[199] = u64::MAX;
        vals[3] = 1 << 63;
        assert_eq!(min_max_u64(&vals), Some((5, u64::MAX)));
        vals[100] = 0;
        assert_eq!(min_max_u64(&vals), Some((0, u64::MAX)));
    }

    /// Every variant this CPU can run must agree with the reference.
    #[cfg(target_arch = "x86_64")]
    fn check_all_variants(vals: &[u64]) {
        let expected = reference(vals).unwrap_or((u64::MAX, 0));
        assert_eq!(min_max_portable(vals), expected);
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was checked just above.
            assert_eq!(unsafe { min_max_avx2(vals) }, expected);
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support was checked just above.
            assert_eq!(unsafe { min_max_avx512(vals) }, expected);
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn check_all_variants(vals: &[u64]) {
        let expected = reference(vals).unwrap_or((u64::MAX, 0));
        assert_eq!(min_max_portable(vals), expected);
    }

    proptest! {
        #[test]
        fn test_min_max_proptest(
            vals in proptest::collection::vec(
                prop_oneof![any::<u64>(), Just(0u64), Just(u64::MAX), Just(1u64 << 63)],
                0..300,
            )
        ) {
            prop_assert_eq!(min_max_u64(&vals), reference(&vals));
            check_all_variants(&vals);
        }
    }
}
