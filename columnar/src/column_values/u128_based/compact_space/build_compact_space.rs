use std::collections::BTreeSet;
use std::iter;
use std::ops::RangeInclusive;

use itertools::Itertools;

use super::blank_range::BlankRange;
use super::{CompactSpace, RangeMapping};

/// A blank between two neighbouring values, as its first and last value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Blank {
    start: u128,
    end: u128,
}

impl Blank {
    fn size(&self) -> u128 {
        self.end - self.start + 1
    }
}

/// The blanks of the sorted values, yielded largest first in the order in which
/// `std::collections::BinaryHeap<BlankRange>` yields them when they are pushed in the order of
/// the values: blanks of equal size leave in the same order, which decides the blanks a compact
/// space takes and so the bytes of the column.
///
/// The blanks stand in one array allocated once. The heap is its front; a blank that is popped
/// moves into the place the heap gives up, so the popped blanks are the back of the array, the
/// first popped last. `std`'s heap grows by doubling and keeps its capacity while it is
/// drained, and the popped blanks went into two more vectors.
struct BlankHeap {
    blanks: Vec<Blank>,
    /// The blanks `[..len]` are the heap.
    len: usize,
}

impl BlankHeap {
    fn from_sorted_values(values_sorted: &BTreeSet<u128>) -> BlankHeap {
        let blanks_of = || {
            values_sorted
                .iter()
                .copied()
                .tuple_windows()
                .filter_map(|(first, second)| {
                    // Correctness Overflow: the values are deduped and sorted (BTreeSet
                    // property), that means there's always space between two values.
                    let blank_range: BlankRange = (first + 1..=second - 1).try_into().ok()?;
                    let range = blank_range.blank_range();
                    Some(Blank {
                        start: *range.start(),
                        end: *range.end(),
                    })
                })
        };
        let mut heap = BlankHeap {
            blanks: Vec::with_capacity(blanks_of().count()),
            len: 0,
        };
        for blank in blanks_of() {
            heap.blanks.push(blank);
            heap.len += 1;
            heap.sift_up(heap.len - 1);
        }
        heap
    }

    fn sift_up(&mut self, mut pos: usize) {
        let blank = self.blanks[pos];
        while pos > 0 {
            let parent = (pos - 1) / 2;
            if blank.size() <= self.blanks[parent].size() {
                break;
            }
            self.blanks[pos] = self.blanks[parent];
            pos = parent;
        }
        self.blanks[pos] = blank;
    }

    /// Takes the largest blank out of the heap. It stays at `self.blanks[self.len]`.
    fn pop(&mut self) -> Option<Blank> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let end = self.len;
        let last = self.blanks[end];
        if end == 0 {
            return Some(last);
        }
        let largest = self.blanks[0];
        // The last blank goes down from the root to a leaf along the larger children, then up
        // to its place.
        let mut pos = 0;
        let mut child = 1;
        while child <= end.saturating_sub(2) {
            if self.blanks[child].size() <= self.blanks[child + 1].size() {
                child += 1;
            }
            self.blanks[pos] = self.blanks[child];
            pos = child;
            child = 2 * pos + 1;
        }
        if child == end - 1 {
            self.blanks[pos] = self.blanks[child];
            pos = child;
        }
        self.blanks[pos] = last;
        self.sift_up(pos);
        self.blanks[end] = largest;
        Some(largest)
    }

    /// The blanks popped so far, but for the `kept` popped last.
    fn popped_before_the_last(&self, kept: usize) -> &[Blank] {
        &self.blanks[self.len + kept..]
    }
}

fn num_bits(val: u128) -> u8 {
    (128u32 - val.leading_zeros()) as u8
}

/// Will collect blanks and add them to compact space if more bits are saved than cost from
/// metadata.
pub fn get_compact_space(
    values_deduped_sorted: &BTreeSet<u128>,
    total_num_values: u32,
    cost_per_blank: usize,
) -> CompactSpace {
    let mut compact_space_builder = CompactSpaceBuilder::new();
    if values_deduped_sorted.is_empty() {
        return compact_space_builder.finish();
    }

    // We start by space that's limited to min_value..=max_value
    // Replace after stabilization of https://github.com/rust-lang/rust/issues/62924
    let min_value = values_deduped_sorted.iter().next().copied().unwrap_or(0);
    let max_value = values_deduped_sorted.iter().last().copied().unwrap_or(0);

    let mut blanks = BlankHeap::from_sorted_values(values_deduped_sorted);

    // +1 for null, in case min and max covers the whole space, we are off by one.
    let mut amplitude_compact_space = (max_value - min_value).saturating_add(1);
    if min_value != 0 {
        compact_space_builder.add_blanks(iter::once(0..=min_value - 1));
    }
    if max_value != u128::MAX {
        compact_space_builder.add_blanks(iter::once(max_value + 1..=u128::MAX));
    }

    let mut amplitude_bits: u8 = num_bits(amplitude_compact_space);

    // The blanks popped and not taken yet: their number and the sum of their sizes.
    let mut num_staged_blanks = 0usize;
    let mut staged_blanks_sum = 0u128;

    // We will stage blanks until they reduce the compact space by at least 1 bit and then flush
    // them if the metadata cost is lower than the total number of saved bits.
    // Binary heap to process the gaps by their size
    while let Some(blank) = blanks.pop() {
        num_staged_blanks += 1;
        staged_blanks_sum += blank.size();

        let amplitude_new_compact_space = amplitude_compact_space - staged_blanks_sum;
        let amplitude_new_bits = num_bits(amplitude_new_compact_space);

        if amplitude_bits == amplitude_new_bits {
            continue;
        }
        let saved_bits = (amplitude_bits - amplitude_new_bits) as usize * total_num_values as usize;
        // TODO: Maybe calculate exact cost of blanks and run this more expensive computation only,
        // when amplitude_new_bits changes
        let cost = num_staged_blanks * cost_per_blank;

        // We want to end up with a compact space that fits into 32 bits.
        // In order to deal with pathological cases, we force the algorithm to keep
        // refining the compact space the amplitude bits is lower than 32.
        //
        // The worst case scenario happens for a large number of u128s regularly
        // spread over the full u128 space.
        //
        // This change will force the algorithm to degenerate into dictionary encoding.
        if amplitude_bits <= 32 && cost >= saved_bits {
            // Continue here, since although we walk over the blanks by size,
            // we can potentially save a lot at the last bits, which are smaller blanks
            //
            // E.g. if the first range reduces the compact space by 1000 from 2000 to 1000, which
            // saves 11-10=1 bit and the next range reduces the compact space by 950 to
            // 50, which saves 10-6=4 bit
            continue;
        }

        amplitude_compact_space = amplitude_new_compact_space;
        amplitude_bits = amplitude_new_bits;
        num_staged_blanks = 0;
        staged_blanks_sum = 0;
    }

    assert!(amplitude_bits <= 32);

    // special case, when we don't collected any blanks because:
    // * the data is empty (early exit)
    // * the algorithm did decide it's not worth the cost, which can be the case for single values
    //
    // We drain one collected blank unconditionally, so the empty case is reserved for empty
    // data, and therefore empty compact_space means the data is empty and no data is covered
    // (conversely to all data) and we can assign null to it.
    let mut taken = blanks.popped_before_the_last(num_staged_blanks);
    if compact_space_builder.is_empty() && taken.is_empty() {
        // The blank staged first is the one popped first, which stands last.
        taken = &blanks.blanks[blanks.blanks.len().saturating_sub(1)..];
    }
    compact_space_builder.add_blanks(taken.iter().map(|blank| blank.start..=blank.end));
    drop(blanks);

    let compact_space = compact_space_builder.finish();
    if max_value - min_value != u128::MAX {
        debug_assert_eq!(
            compact_space.amplitude_compact_space(),
            amplitude_compact_space
        );
    }
    compact_space
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct CompactSpaceBuilder {
    blanks: Vec<RangeInclusive<u128>>,
}

impl CompactSpaceBuilder {
    /// Creates a new compact space builder which will initially cover the whole space.
    fn new() -> Self {
        Self { blanks: Vec::new() }
    }

    /// Assumes that repeated add_blank calls don't overlap and are not adjacent,
    /// e.g. [3..=5, 5..=10] is not allowed
    ///
    /// Both of those assumptions are true when blanks are produced from sorted values.
    fn add_blanks(&mut self, blank: impl Iterator<Item = RangeInclusive<u128>>) {
        self.blanks.extend(blank);
    }

    fn is_empty(&self) -> bool {
        self.blanks.is_empty()
    }

    /// Convert blanks to covered space and assign null value
    fn finish(mut self) -> CompactSpace {
        // sort by start. ranges are not allowed to overlap
        self.blanks.sort_unstable_by_key(|blank| *blank.start());

        let mut covered_space = Vec::with_capacity(self.blanks.len());

        // beginning of the blanks
        if let Some(first_blank_start) = self.blanks.first().map(RangeInclusive::start)
            && *first_blank_start != 0
        {
            covered_space.push(0..=first_blank_start - 1);
        }

        // Between the blanks
        let between_blanks = self.blanks.iter().tuple_windows().map(|(left, right)| {
            assert!(
                left.end() < right.start(),
                "overlapping or adjacent ranges detected"
            );
            *left.end() + 1..=*right.start() - 1
        });
        covered_space.extend(between_blanks);

        // end of the blanks
        if let Some(last_blank_end) = self.blanks.last().map(RangeInclusive::end)
            && *last_blank_end != u128::MAX
        {
            covered_space.push(last_blank_end + 1..=u128::MAX);
        }

        if covered_space.is_empty() {
            covered_space.push(0..=0); // empty data case
        };

        let mut compact_start: u32 = 1; // 0 is reserved for `null`
        let mut ranges_mapping: Vec<RangeMapping> = Vec::with_capacity(covered_space.len());
        for cov in covered_space {
            let range_mapping = super::RangeMapping {
                value_range: cov,
                compact_start,
            };
            let covered_range_len = range_mapping.range_length();
            ranges_mapping.push(range_mapping);
            compact_start += covered_range_len;
        }
        // println!("num ranges {}", ranges_mapping.len());
        CompactSpace { ranges_mapping }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BinaryHeap;

    use super::*;
    use crate::column_values::u128_based::compact_space::COST_PER_BLANK_IN_BITS;

    #[test]
    fn test_binary_heap_pop_order() {
        let mut blanks: BinaryHeap<BlankRange> = BinaryHeap::new();
        blanks.push((0..=10).try_into().unwrap());
        blanks.push((100..=200).try_into().unwrap());
        blanks.push((100..=110).try_into().unwrap());
        assert_eq!(blanks.pop().unwrap().blank_size(), 101);
        assert_eq!(blanks.pop().unwrap().blank_size(), 11);
    }

    #[test]
    fn test_worst_case_scenario() {
        let vals: BTreeSet<u128> = (0..8).map(|i| i * ((1u128 << 34) / 8)).collect();
        let compact_space = get_compact_space(&vals, vals.len() as u32, COST_PER_BLANK_IN_BITS);
        assert!(compact_space.amplitude_compact_space() < u32::MAX as u128);
    }

    /// The blanks leave the heap in the order of `std`'s heap, blanks of equal size included.
    #[test]
    fn the_blank_heap_pops_in_the_order_of_the_std_heap() {
        let mut random = 0x2545_f491_4f6c_dd1du64;
        for num_values in [0usize, 1, 2, 3, 4, 5, 8, 17, 100, 1_000, 20_000] {
            for distinct_sizes in [1u64, 2, 3, 7, 1 << 40] {
                let mut values = BTreeSet::new();
                let mut value = 0u128;
                for _ in 0..num_values {
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    // Steps of 1 and 2 leave no blank, many steps are equal.
                    value += u128::from(1 + random % distinct_sizes) * (1 + u128::from(random >> 63));
                    values.insert(value);
                }
                let mut expected: BinaryHeap<BlankRange> = BinaryHeap::new();
                for (first, second) in values.iter().copied().tuple_windows() {
                    if let Ok(blank) = BlankRange::try_from(first + 1..=second - 1) {
                        expected.push(blank);
                    }
                }
                let mut heap = BlankHeap::from_sorted_values(&values);
                assert_eq!(heap.blanks.len(), expected.len());
                assert_eq!(heap.blanks.capacity(), expected.len());
                let mut popped = Vec::new();
                while let Some(expected) = expected.pop() {
                    let blank = heap.pop().unwrap();
                    assert_eq!(blank.start..=blank.end, expected.blank_range(), "{num_values} {distinct_sizes}");
                    popped.push(blank);
                }
                assert!(heap.pop().is_none());
                popped.reverse();
                assert_eq!(heap.popped_before_the_last(0), &popped[..]);
                assert_eq!(heap.popped_before_the_last(popped.len().min(3)), &popped[popped.len().min(3)..]);
            }
        }
    }
}
