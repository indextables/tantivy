//! Block-max ("block-WAND") metadata of one postings block.
//!
//! For every full block of [`COMPRESSION_BLOCK_SIZE`] documents, the skip list
//! records the `(fieldnorm_id, term_freq)` pair of the document with the
//! highest BM25 term-frequency factor
//! `tf_factor = tf / (tf + norm[fieldnorm_id])`. Block-WAND later uses it as an
//! upper bound for the block.
//!
//! [`block_wand_max_reference`] is the original definition: an
//! `Iterator::max_by` fold that recomputes `tf_factor` twice per comparison.
//! [`block_wand_max`] computes the same pair:
//!
//! 1. it computes one `tf_factor` per document (8 lanes with AVX2 when the CPU has it, chosen at
//!    runtime; otherwise a portable kernel), and tracks per lane the maximum and the last position
//!    holding it, plus whether any factor is NaN;
//! 2. if a factor is NaN, it returns the reference fold's answer (NaN makes the fold's comparator
//!    non-transitive, so the fold is replayed as is);
//! 3. otherwise it merges the lanes (greatest maximum, then greatest position) and returns the pair
//!    of the *last* document whose factor equals the maximum.
//!
//! Why step 3 equals the fold: `max_by` keeps the running candidate only when
//! it compares `Greater` than the next element, otherwise the next element
//! becomes the candidate. Without NaN, `partial_cmp` is a total preorder (with
//! `-0.0 == 0.0`), so the fold ends on the last element equal to the maximum.
//! A lane updates on `>=`, so it ends on its last position holding its
//! maximum; the last position of the overall maximum is the greatest such
//! position among the lanes whose maximum equals it.
//!
//! Each factor is computed with the same IEEE-754 operations in the same order
//! as [`Bm25Weight::tf_factor`] (`u32 -> f32` rounding to nearest, one add, one
//! divide, no fused operations), so every factor is bit-identical to the one
//! the fold compares, and the block-max bytes written to the skip list are
//! identical.

use std::cmp::Ordering;

use crate::fieldnorm::FieldNormReader;
use crate::postings::compression::COMPRESSION_BLOCK_SIZE;
use crate::query::Bm25Weight;
use crate::{DocId, Score};

/// The original block-max computation, kept verbatim as the reference
/// behaviour (and as the fallback when a factor is NaN).
///
/// Returns `None` for an empty block.
pub(crate) fn block_wand_max_reference(
    doc_ids: &[DocId],
    term_freqs: &[u32],
    fieldnorm_reader: &FieldNormReader,
    bm25_weight: &Bm25Weight,
) -> Option<(u8, u32)> {
    let docs = doc_ids.iter().cloned();
    let term_freqs = term_freqs.iter().cloned();
    let fieldnorms = docs.map(|doc| fieldnorm_reader.fieldnorm_id(doc));
    fieldnorms.zip(term_freqs).max_by(
        |(left_fieldnorm_id, left_term_freq), (right_fieldnorm_id, right_term_freq)| {
            let left_score = bm25_weight.tf_factor(*left_fieldnorm_id, *left_term_freq);
            let right_score = bm25_weight.tf_factor(*right_fieldnorm_id, *right_term_freq);
            left_score
                .partial_cmp(&right_score)
                .unwrap_or(Ordering::Equal)
        },
    )
}

/// The `(fieldnorm_id, term_freq)` pair the skip list stores for a block.
///
/// Same result as [`block_wand_max_reference`] for every input, including
/// ties (the last tied document wins) and NaN factors.
///
/// Returns `None` for an empty block.
///
/// # Panics
///
/// If `doc_ids` and `term_freqs` have different lengths, if the block is longer
/// than [`COMPRESSION_BLOCK_SIZE`], or if a doc id is out of the fieldnorm
/// reader's range.
pub(crate) fn block_wand_max(
    doc_ids: &[DocId],
    term_freqs: &[u32],
    fieldnorm_reader: &FieldNormReader,
    bm25_weight: &Bm25Weight,
) -> Option<(u8, u32)> {
    assert_eq!(doc_ids.len(), term_freqs.len());
    assert!(doc_ids.len() <= COMPRESSION_BLOCK_SIZE);
    let mut fieldnorm_ids_buffer = [0u8; COMPRESSION_BLOCK_SIZE];
    let fieldnorm_ids = &mut fieldnorm_ids_buffer[..doc_ids.len()];
    fieldnorm_reader.fieldnorm_ids(doc_ids, fieldnorm_ids);
    match last_max_position(
        fieldnorm_ids,
        term_freqs,
        bm25_weight.tf_norm_cache(),
        Kernel::Auto,
    ) {
        MaxPosition::Empty => None,
        MaxPosition::At(position) => Some((fieldnorm_ids[position], term_freqs[position])),
        MaxPosition::HasNaN => {
            block_wand_max_reference(doc_ids, term_freqs, fieldnorm_reader, bm25_weight)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// Only `Auto` is used outside tests and benches; the others force a kernel.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Kernel {
    /// The best kernel this CPU supports (runtime detection).
    Auto,
    /// Plain Rust, any target.
    Scalar,
    /// AVX2. Only used if the CPU supports it; falls back to `Scalar` otherwise.
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaxPosition {
    Empty,
    /// Some factor is NaN: the caller must use the reference fold.
    HasNaN,
    /// The position of the last factor equal to the maximum factor.
    At(usize),
}

/// Computes every `tf_factor` once and finds the last position holding the
/// maximum (see the module documentation).
pub(crate) fn last_max_position(
    fieldnorm_ids: &[u8],
    term_freqs: &[u32],
    norm_cache: &[Score; 256],
    kernel: Kernel,
) -> MaxPosition {
    assert_eq!(fieldnorm_ids.len(), term_freqs.len());
    assert!(fieldnorm_ids.len() <= COMPRESSION_BLOCK_SIZE);
    if fieldnorm_ids.is_empty() {
        return MaxPosition::Empty;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(kernel, Kernel::Auto | Kernel::Avx2) && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was just checked at runtime.
            return unsafe { avx2::last_max_position(fieldnorm_ids, term_freqs, norm_cache) };
        }
    }
    let _ = kernel;
    last_max_position_scalar(fieldnorm_ids, term_freqs, norm_cache)
}

/// The same expression as `Bm25Weight::tf_factor`.
#[inline(always)]
fn tf_factor(norm_cache: &[Score; 256], fieldnorm_id: u8, term_freq: u32) -> Score {
    let term_freq = term_freq as Score;
    term_freq / (term_freq + norm_cache[fieldnorm_id as usize])
}

/// Running `(maximum, last position of the maximum)` of a strided subset of
/// the scores (a lane). Updating on `>=` keeps the last position among equal
/// scores; `>=` treats -0.0 and 0.0 as equal, as `partial_cmp` does.
#[derive(Clone, Copy)]
struct LaneMax {
    max: Score,
    position: usize,
}

impl LaneMax {
    /// Merges lane results: the greatest maximum, and among lanes holding it,
    /// the greatest position. This is the last position of the overall
    /// maximum, provided no score is NaN.
    fn merge(self, other: LaneMax) -> LaneMax {
        if other.max > self.max || (other.max == self.max && other.position > self.position) {
            other
        } else {
            self
        }
    }
}

/// Lanes of independent accumulators in the portable kernel.
const SCALAR_LANES: usize = 8;

/// Portable kernel. The `SCALAR_LANES` independent accumulators break the
/// loop-carried dependency on the running maximum.
fn last_max_position_scalar(
    fieldnorm_ids: &[u8],
    term_freqs: &[u32],
    norm_cache: &[Score; 256],
) -> MaxPosition {
    let len = fieldnorm_ids.len();
    // Separate arrays and branch-free selects, so the lanes can be vectorized.
    let mut lane_maxes = [Score::NEG_INFINITY; SCALAR_LANES];
    let mut lane_positions = [0u32; SCALAR_LANES];
    let mut lane_nans = [false; SCALAR_LANES];
    let num_chunks = len / SCALAR_LANES;
    for chunk in 0..num_chunks {
        let start = chunk * SCALAR_LANES;
        let ids = &fieldnorm_ids[start..start + SCALAR_LANES];
        let tfs = &term_freqs[start..start + SCALAR_LANES];
        for lane in 0..SCALAR_LANES {
            let factor = tf_factor(norm_cache, ids[lane], tfs[lane]);
            lane_nans[lane] |= factor.is_nan();
            let take = factor >= lane_maxes[lane];
            lane_maxes[lane] = if take { factor } else { lane_maxes[lane] };
            lane_positions[lane] = if take {
                (start + lane) as u32
            } else {
                lane_positions[lane]
            };
        }
    }
    let mut has_nan = lane_nans.iter().any(|&nan| nan);
    let lanes = lane_maxes
        .into_iter()
        .zip(lane_positions)
        .map(|(max, position)| LaneMax {
            max,
            position: position as usize,
        });
    let mut best: Option<LaneMax> = None;
    if num_chunks > 0 {
        // Every lane saw at least one score.
        best = lanes.reduce(LaneMax::merge);
    }
    for position in num_chunks * SCALAR_LANES..len {
        let factor = tf_factor(norm_cache, fieldnorm_ids[position], term_freqs[position]);
        has_nan |= factor.is_nan();
        let candidate = LaneMax {
            max: factor,
            position,
        };
        best = Some(best.map_or(candidate, |best| best.merge(candidate)));
    }
    if has_nan {
        return MaxPosition::HasNaN;
    }
    MaxPosition::At(best.expect("the block is not empty").position)
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{tf_factor, LaneMax, MaxPosition};
    use crate::Score;

    const LANES: usize = 8;

    /// AVX2 version of `last_max_position_scalar`. Every lane computes exactly
    /// the scalar expression:
    /// - the norm is gathered from the same table;
    /// - `u32 -> f32` is split as `hi * 65536 + lo` with `hi, lo < 2^16`: both halves convert
    ///   exactly, the product is exact, so the single rounding of the add is the round-to-nearest
    ///   of the exact value, i.e. what `as f32` returns (also for `tf >= 2^31`, which a signed
    ///   `cvtepi32_ps` would get wrong);
    /// - `tf / (tf + norm)` uses one `add` and one `div` (no FMA), both correctly rounded.
    ///
    /// Lane `j` keeps the maximum of positions `j, j + 8, ...` and, through the
    /// `>=` blend, the last such position holding it.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn last_max_position(
        fieldnorm_ids: &[u8],
        term_freqs: &[u32],
        norm_cache: &[Score; 256],
    ) -> MaxPosition {
        let len = fieldnorm_ids.len();
        assert_eq!(len, term_freqs.len());
        // Positions fit in an `i32` lane.
        assert!(len <= i32::MAX as usize);
        let num_chunks = len / LANES;

        let low_16_bits = _mm256_set1_epi32(0xFFFF);
        let two_pow_16 = _mm256_set1_ps(65536.0);
        let lane_step = _mm256_set1_epi32(LANES as i32);
        let mut positions = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut max_acc = _mm256_set1_ps(Score::NEG_INFINITY);
        let mut position_acc = _mm256_setzero_si256();
        let mut nan_acc = _mm256_setzero_ps();
        for chunk in 0..num_chunks {
            let start = chunk * LANES;
            // SAFETY: `start + LANES <= len` and both slices have length `len`, so the 8-byte
            // and 32-byte unaligned loads are in bounds.
            let (ids, tfs) = unsafe {
                (
                    _mm_loadl_epi64(fieldnorm_ids.as_ptr().add(start) as *const __m128i),
                    _mm256_loadu_si256(term_freqs.as_ptr().add(start) as *const __m256i),
                )
            };
            let indexes = _mm256_cvtepu8_epi32(ids);
            // SAFETY: every index is a zero-extended `u8`, so `< 256 == norm_cache.len()`; the
            // scale 4 is `size_of::<f32>()`.
            let norm = unsafe { _mm256_i32gather_ps::<4>(norm_cache.as_ptr(), indexes) };
            let tf_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32::<16>(tfs));
            let tf_lo = _mm256_cvtepi32_ps(_mm256_and_si256(tfs, low_16_bits));
            let tf = _mm256_add_ps(_mm256_mul_ps(tf_hi, two_pow_16), tf_lo);
            let score = _mm256_div_ps(tf, _mm256_add_ps(tf, norm));
            nan_acc = _mm256_or_ps(nan_acc, _mm256_cmp_ps::<_CMP_UNORD_Q>(score, score));
            // Ordered `>=`: false when either side is NaN (the result is then discarded).
            let take = _mm256_cmp_ps::<_CMP_GE_OQ>(score, max_acc);
            max_acc = _mm256_blendv_ps(max_acc, score, take);
            position_acc = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(position_acc),
                _mm256_castsi256_ps(positions),
                take,
            ));
            positions = _mm256_add_epi32(positions, lane_step);
        }
        let mut has_nan = _mm256_movemask_ps(nan_acc) != 0;
        let mut best: Option<LaneMax> = None;
        if num_chunks > 0 {
            let mut lane_maxes = [0.0 as Score; LANES];
            let mut lane_positions = [0i32; LANES];
            // SAFETY: both arrays hold exactly 8 four-byte values.
            unsafe {
                _mm256_storeu_ps(lane_maxes.as_mut_ptr(), max_acc);
                _mm256_storeu_si256(lane_positions.as_mut_ptr() as *mut __m256i, position_acc);
            }
            best = lane_maxes
                .into_iter()
                .zip(lane_positions)
                .map(|(max, position)| LaneMax {
                    max,
                    position: position as usize,
                })
                .reduce(LaneMax::merge);
        }
        for position in num_chunks * LANES..len {
            let factor = tf_factor(norm_cache, fieldnorm_ids[position], term_freqs[position]);
            has_nan |= factor.is_nan();
            let candidate = LaneMax {
                max: factor,
                position,
            };
            best = Some(best.map_or(candidate, |best| best.merge(candidate)));
        }
        if has_nan {
            return MaxPosition::HasNaN;
        }
        MaxPosition::At(best.expect("the block is not empty").position)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn reader_and_docs(fieldnorm_ids: &[u8]) -> (FieldNormReader, Vec<DocId>) {
        let reader = FieldNormReader::for_test_from_ids(fieldnorm_ids.to_vec());
        let doc_ids = (0..fieldnorm_ids.len() as DocId).collect();
        (reader, doc_ids)
    }

    #[cfg(target_arch = "x86_64")]
    fn kernels() -> Vec<Kernel> {
        vec![Kernel::Auto, Kernel::Scalar, Kernel::Avx2]
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn kernels() -> Vec<Kernel> {
        vec![Kernel::Auto, Kernel::Scalar]
    }

    /// Every kernel, and the public entry point, agree with the reference fold.
    fn check(fieldnorm_ids: &[u8], term_freqs: &[u32], avg_fieldnorm: Score) {
        let bm25 = Bm25Weight::for_one_term_without_explain(10, 1_000, avg_fieldnorm);
        let (reader, doc_ids) = reader_and_docs(fieldnorm_ids);
        let expected = block_wand_max_reference(&doc_ids, term_freqs, &reader, &bm25);
        let actual = block_wand_max(&doc_ids, term_freqs, &reader, &bm25);
        assert_eq!(actual, expected, "avg_fieldnorm={avg_fieldnorm:?}");
        for kernel in kernels() {
            match last_max_position(fieldnorm_ids, term_freqs, bm25.tf_norm_cache(), kernel) {
                MaxPosition::Empty => assert_eq!(expected, None),
                MaxPosition::HasNaN => {
                    assert!(fieldnorm_ids
                        .iter()
                        .zip(term_freqs)
                        .any(|(&id, &tf)| bm25.tf_factor(id, tf).is_nan()));
                }
                MaxPosition::At(position) => {
                    assert_eq!(
                        Some((fieldnorm_ids[position], term_freqs[position])),
                        expected,
                        "kernel={kernel:?} avg_fieldnorm={avg_fieldnorm:?}"
                    );
                }
            }
        }
    }

    const EDGE_TERM_FREQS: [u32; 12] = [
        0,
        1,
        2,
        (1 << 24) - 1,
        1 << 24,
        (1 << 24) + 1,
        (1 << 24) + 3,
        i32::MAX as u32,
        1 << 31,
        (1 << 31) + 1,
        u32::MAX - 1,
        u32::MAX,
    ];

    fn term_freq_strategy() -> impl Strategy<Value = u32> {
        prop_oneof![
            4 => 1u32..=8,
            2 => 1u32..=1_000,
            2 => any::<u32>(),
            1 => proptest::sample::select(&EDGE_TERM_FREQS[..]),
        ]
    }

    fn fieldnorm_id_strategy() -> impl Strategy<Value = u8> {
        prop_oneof![
            2 => 0u8..=4,
            2 => any::<u8>(),
            1 => proptest::sample::select(&[0u8, 1, 127, 128, 254, 255][..]),
        ]
    }

    fn avg_fieldnorm_strategy() -> impl Strategy<Value = Score> {
        prop_oneof![
            4 => 0.5f32..1_000.0,
            1 => proptest::sample::select(&[
                0.0, -0.0, 1.0, 1e-45, f32::MIN_POSITIVE, 1e-30, 1e30, f32::MAX,
                f32::INFINITY, -1.0, -1000.0, f32::NAN,
            ][..]),
            1 => any::<f32>(),
        ]
    }

    /// Blocks drawn from a tiny domain, so that ties are frequent.
    fn tie_heavy_block() -> impl Strategy<Value = (Vec<u8>, Vec<u32>)> {
        (0..=COMPRESSION_BLOCK_SIZE).prop_flat_map(|len| {
            (
                proptest::collection::vec(0u8..=2, len),
                proptest::collection::vec(1u32..=3, len),
            )
        })
    }

    fn general_block() -> impl Strategy<Value = (Vec<u8>, Vec<u32>)> {
        (0..=COMPRESSION_BLOCK_SIZE).prop_flat_map(|len| {
            (
                proptest::collection::vec(fieldnorm_id_strategy(), len),
                proptest::collection::vec(term_freq_strategy(), len),
            )
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2_000))]

        #[test]
        fn proptest_block_wand_max_general(
            (fieldnorm_ids, term_freqs) in general_block(),
            avg_fieldnorm in avg_fieldnorm_strategy(),
        ) {
            check(&fieldnorm_ids, &term_freqs, avg_fieldnorm);
        }

        #[test]
        fn proptest_block_wand_max_ties(
            (fieldnorm_ids, term_freqs) in tie_heavy_block(),
            avg_fieldnorm in avg_fieldnorm_strategy(),
        ) {
            check(&fieldnorm_ids, &term_freqs, avg_fieldnorm);
        }

        #[test]
        fn proptest_block_wand_max_full_blocks(
            fieldnorm_ids in proptest::collection::vec(fieldnorm_id_strategy(), COMPRESSION_BLOCK_SIZE),
            term_freqs in proptest::collection::vec(term_freq_strategy(), COMPRESSION_BLOCK_SIZE),
            avg_fieldnorm in avg_fieldnorm_strategy(),
        ) {
            check(&fieldnorm_ids, &term_freqs, avg_fieldnorm);
        }
    }

    #[test]
    fn empty_block() {
        check(&[], &[], 10.0);
    }

    #[test]
    fn every_length_with_the_maximum_at_every_position() {
        for len in 1..=COMPRESSION_BLOCK_SIZE {
            for position in 0..len {
                let fieldnorm_ids = vec![10u8; len];
                let mut term_freqs = vec![1u32; len];
                term_freqs[position] = 2;
                check(&fieldnorm_ids, &term_freqs, 10.0);
            }
        }
    }

    #[test]
    fn all_equal_picks_the_last_document() {
        // Same factor, different pairs: the reference keeps the last one.
        for len in 1..=COMPRESSION_BLOCK_SIZE {
            let fieldnorm_ids: Vec<u8> = (0..len).map(|i| (i % 7) as u8).collect();
            let term_freqs = vec![0u32; len];
            check(&fieldnorm_ids, &term_freqs, 10.0);
            let (reader, doc_ids) = reader_and_docs(&fieldnorm_ids);
            let bm25 = Bm25Weight::for_one_term_without_explain(10, 1_000, 10.0);
            assert_eq!(
                block_wand_max(&doc_ids, &term_freqs, &reader, &bm25),
                Some((((len - 1) % 7) as u8, 0))
            );
        }
    }

    #[test]
    fn distinct_pairs_with_the_same_factor() {
        // With avg_fieldnorm = +inf every norm is K1 * (1 - B) (all fieldnorm ids tie);
        // the last document must win.
        let fieldnorm_ids: Vec<u8> = (0..=255u8).cycle().take(COMPRESSION_BLOCK_SIZE).collect();
        let term_freqs = vec![5u32; COMPRESSION_BLOCK_SIZE];
        check(&fieldnorm_ids, &term_freqs, f32::INFINITY);
    }

    #[test]
    fn nan_factors_replay_the_reference() {
        // avg_fieldnorm = 0 makes norm[0] = NaN (0 / 0) and the other norms +inf.
        for len in 1..=COMPRESSION_BLOCK_SIZE {
            for nan_position in [0, len / 2, len - 1] {
                let mut fieldnorm_ids = vec![3u8; len];
                fieldnorm_ids[nan_position] = 0;
                let term_freqs: Vec<u32> = (0..len as u32).map(|i| i % 5).collect();
                check(&fieldnorm_ids, &term_freqs, 0.0);
            }
        }
    }

    #[test]
    fn extreme_term_freqs() {
        for &tf in &EDGE_TERM_FREQS {
            for len in [1, 7, 8, 9, 127, 128] {
                let fieldnorm_ids = vec![42u8; len];
                let mut term_freqs = vec![1u32; len];
                term_freqs[len / 2] = tf;
                check(&fieldnorm_ids, &term_freqs, 7.5);
                check(&fieldnorm_ids, &vec![tf; len], 7.5);
            }
        }
    }

    #[test]
    fn constant_fieldnorm_reader() {
        let bm25 = Bm25Weight::for_one_term_without_explain(3, 100, 12.0);
        let reader = FieldNormReader::constant(100, 17);
        let doc_ids: Vec<DocId> = (0..COMPRESSION_BLOCK_SIZE as DocId).collect();
        let term_freqs: Vec<u32> = (0..COMPRESSION_BLOCK_SIZE as u32).map(|i| i % 9).collect();
        assert_eq!(
            block_wand_max(&doc_ids, &term_freqs, &reader, &bm25),
            block_wand_max_reference(&doc_ids, &term_freqs, &reader, &bm25),
        );
    }
}

#[cfg(all(test, feature = "unstable"))]
mod bench {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use test::{black_box, Bencher};

    use super::*;

    /// A full block over a 100k-doc segment: sorted doc ids, Zipf-ish term
    /// frequencies, fieldnorm ids spread like short-to-medium text fields.
    fn fixture() -> (FieldNormReader, Vec<DocId>, Vec<u32>, Bm25Weight) {
        let mut rng = StdRng::seed_from_u64(403);
        let num_docs = 100_000u32;
        let fieldnorm_ids: Vec<u8> = (0..num_docs).map(|_| rng.random_range(5u8..60)).collect();
        let reader = FieldNormReader::for_test_from_ids(fieldnorm_ids);
        let mut doc_ids: Vec<DocId> = (0..COMPRESSION_BLOCK_SIZE)
            .map(|_| rng.random_range(0..num_docs))
            .collect();
        doc_ids.sort_unstable();
        let term_freqs: Vec<u32> = (0..COMPRESSION_BLOCK_SIZE)
            .map(|_| {
                let r: f64 = rng.random();
                (1.0 / (r * r + 0.05)) as u32
            })
            .collect();
        let bm25 = Bm25Weight::for_one_term_without_explain(5_000, num_docs as u64, 25.0);
        (reader, doc_ids, term_freqs, bm25)
    }

    #[bench]
    fn bench_block_wand_max_reference(b: &mut Bencher) {
        let (reader, doc_ids, term_freqs, bm25) = fixture();
        b.iter(|| {
            block_wand_max_reference(black_box(&doc_ids), black_box(&term_freqs), &reader, &bm25)
        });
    }

    #[bench]
    fn bench_block_wand_max_auto(b: &mut Bencher) {
        let (reader, doc_ids, term_freqs, bm25) = fixture();
        b.iter(|| block_wand_max(black_box(&doc_ids), black_box(&term_freqs), &reader, &bm25));
    }

    fn bench_kernel(b: &mut Bencher, kernel: Kernel) {
        let (reader, doc_ids, term_freqs, bm25) = fixture();
        let mut fieldnorm_ids = vec![0u8; doc_ids.len()];
        reader.fieldnorm_ids(&doc_ids, &mut fieldnorm_ids);
        b.iter(|| {
            last_max_position(
                black_box(&fieldnorm_ids),
                black_box(&term_freqs),
                bm25.tf_norm_cache(),
                kernel,
            )
        });
    }

    #[bench]
    fn bench_block_wand_max_kernel_scalar(b: &mut Bencher) {
        bench_kernel(b, Kernel::Scalar);
    }

    #[cfg(target_arch = "x86_64")]
    #[bench]
    fn bench_block_wand_max_kernel_avx2(b: &mut Bencher) {
        bench_kernel(b, Kernel::Avx2);
    }
}
