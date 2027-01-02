use std::ops::Range;

use common::{BitSet, OwnedBytes, ReadOnlyBitSet, TinySet};

use crate::{ColumnarReader, RowAddr, RowId};

pub struct StackMergeOrder {
    // This does not start at 0. The first row is the number of
    // rows in the first columnar.
    cumulated_row_ids: Vec<RowId>,
    pub(crate) filtered: Option<StackWithDeletes>,
}

impl StackMergeOrder {
    #[cfg(test)]
    pub fn stack_for_test(num_rows_per_columnar: &[u32]) -> StackMergeOrder {
        let mut cumulated_row_ids: Vec<RowId> = Vec::with_capacity(num_rows_per_columnar.len());
        let mut cumulated_row_id = 0;
        for &num_rows in num_rows_per_columnar {
            cumulated_row_id += num_rows;
            cumulated_row_ids.push(cumulated_row_id);
        }
        StackMergeOrder {
            cumulated_row_ids,
            filtered: None,
        }
    }

    pub fn stack(columnars: &[&ColumnarReader]) -> StackMergeOrder {
        let mut cumulated_row_ids: Vec<RowId> = Vec::with_capacity(columnars.len());
        let mut cumulated_row_id = 0;
        for columnar in columnars {
            cumulated_row_id += columnar.num_docs();
            cumulated_row_ids.push(cumulated_row_id);
        }
        StackMergeOrder {
            cumulated_row_ids,
            filtered: None,
        }
    }

    pub fn num_rows(&self) -> RowId {
        self.cumulated_row_ids.last().copied().unwrap_or(0)
    }

    pub fn offset(&self, columnar_id: usize) -> RowId {
        if columnar_id == 0 {
            return 0;
        }
        self.cumulated_row_ids[columnar_id - 1]
    }

    pub fn columnar_range(&self, columnar_id: usize) -> Range<RowId> {
        self.offset(columnar_id)..self.offset(columnar_id + 1)
    }
}

pub enum MergeRowOrder {
    /// Columnar tables are simply stacked one above the other.
    /// If the i-th columnar_readers has n_rows_i rows, then
    /// in the resulting columnar,
    /// rows [r0..n_row_0) contains the row of `columnar_readers[0]`, in ordder
    /// rows [n_row_0..n_row_0 + n_row_1 contains the row of `columnar_readers[1]`, in order.
    /// ..
    /// No documents is deleted.
    Stack(StackMergeOrder),
    /// Some more complex mapping, that may interleaves rows from the different readers and
    /// drop rows, or do both.
    Shuffled(ShuffleMergeOrder),
}

impl From<StackMergeOrder> for MergeRowOrder {
    fn from(stack_merge_order: StackMergeOrder) -> MergeRowOrder {
        MergeRowOrder::Stack(stack_merge_order)
    }
}

impl From<ShuffleMergeOrder> for MergeRowOrder {
    fn from(shuffle_merge_order: ShuffleMergeOrder) -> MergeRowOrder {
        MergeRowOrder::Shuffled(shuffle_merge_order)
    }
}

impl MergeRowOrder {
    pub fn num_rows(&self) -> RowId {
        match self {
            MergeRowOrder::Stack(stack_row_order) => stack_row_order.num_rows(),
            MergeRowOrder::Shuffled(complex_mapping) => complex_mapping.num_rows(),
        }
    }
    pub(crate) fn alive_bitsets(&self) -> &[Option<ReadOnlyBitSet>] {
        match self {
            Self::Stack(order) => &order.filtered.as_ref().expect("filtered stack").alive,
            Self::Shuffled(order) => &order.alive_bitsets,
        }
    }
}

pub struct ShuffleMergeOrder {
    pub new_row_id_to_old_row_id: Vec<RowAddr>,
    pub alive_bitsets: Vec<Option<ReadOnlyBitSet>>,
}

impl ShuffleMergeOrder {
    pub fn for_test(
        segment_num_rows: &[RowId],
        new_row_id_to_old_row_id: Vec<RowAddr>,
    ) -> ShuffleMergeOrder {
        let mut alive_bitsets: Vec<BitSet> = segment_num_rows
            .iter()
            .map(|&num_rows| BitSet::with_max_value(num_rows))
            .collect();
        for &RowAddr {
            segment_ord,
            row_id,
        } in &new_row_id_to_old_row_id
        {
            alive_bitsets[segment_ord as usize].insert(row_id);
        }
        let alive_bitsets: Vec<Option<ReadOnlyBitSet>> = alive_bitsets
            .into_iter()
            .map(|alive_bitset| {
                let mut buffer = Vec::new();
                alive_bitset.serialize(&mut buffer).unwrap();
                let data = OwnedBytes::new(buffer);
                Some(ReadOnlyBitSet::open(data))
            })
            .collect();
        ShuffleMergeOrder {
            new_row_id_to_old_row_id,
            alive_bitsets,
        }
    }

    pub fn num_rows(&self) -> RowId {
        self.new_row_id_to_old_row_id.len() as RowId
    }

    pub fn iter_new_to_old_row_addrs(&self) -> impl Iterator<Item = RowAddr> + '_ {
        self.new_row_id_to_old_row_id.iter().copied()
    }
}

pub(crate) struct StackWithDeletes {
    pub(crate) max_rows: Vec<RowId>,
    pub(crate) alive: Vec<Option<ReadOnlyBitSet>>,
}

impl StackMergeOrder {
    pub(crate) fn with_deletes(max_rows: Vec<RowId>, alive: Vec<Option<ReadOnlyBitSet>>) -> Self {
        assert_eq!(max_rows.len(), alive.len());
        let mut total = 0;
        let cumulated_row_ids = max_rows
            .iter()
            .zip(&alive)
            .map(|(&max, bits)| {
                total += bits.as_ref().map_or(max, |bits| bits.len() as RowId);
                total
            })
            .collect();
        Self {
            cumulated_row_ids,
            filtered: Some(StackWithDeletes { max_rows, alive }),
        }
    }
}

pub(crate) struct SegmentWords<'a> {
    max: u32,
    next: u32,
    alive: Option<&'a ReadOnlyBitSet>,
}

impl<'a> SegmentWords<'a> {
    pub(crate) fn new(max: u32, alive: Option<&'a ReadOnlyBitSet>) -> Self {
        Self {
            max,
            next: 0,
            alive,
        }
    }
}

impl Iterator for SegmentWords<'_> {
    type Item = (u32, TinySet);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.max {
            return None;
        }
        let base = self.next;
        self.next = self.next.saturating_add(64);
        let mut word = self
            .alive
            .map_or(TinySet::full(), |bits| bits.tinyset(base / 64));
        if self.max - base < 64 {
            word = word.intersect(TinySet::range_lower(self.max - base));
        }
        Some((base, word))
    }
}

pub(crate) struct SegmentLiveRows<'a> {
    words: SegmentWords<'a>,
    word: TinySet,
    base: u32,
}

impl<'a> SegmentLiveRows<'a> {
    pub(crate) fn new(max: RowId, alive: Option<&'a ReadOnlyBitSet>) -> Self {
        Self {
            words: SegmentWords::new(max, alive),
            word: TinySet::empty(),
            base: 0,
        }
    }
}

impl Iterator for SegmentLiveRows<'_> {
    type Item = RowId;

    #[inline(always)]
    fn next(&mut self) -> Option<RowId> {
        loop {
            if let Some(bit) = self.word.pop_lowest() {
                return Some(self.base + bit);
            }
            (self.base, self.word) = self.words.next()?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtered_stack_matches_live_rows_across_segment_and_word_boundaries() {
        let mut alive = BitSet::with_max_value(130);
        for row in [0, 63, 64, 129] {
            alive.insert(row);
        }
        let mut bytes = Vec::new();
        alive.serialize(&mut bytes).unwrap();
        let live = ReadOnlyBitSet::open(OwnedBytes::new(bytes));
        let mut bytes = Vec::new();
        BitSet::with_max_value(1).serialize(&mut bytes).unwrap();
        let dead = ReadOnlyBitSet::open(OwnedBytes::new(bytes));
        let order = StackMergeOrder::with_deletes(
            vec![0, 130, 1, 3],
            vec![None, Some(live), Some(dead), None],
        );
        assert_eq!(order.num_rows(), 7);
        let stack = order.filtered.as_ref().unwrap();
        let rows = stack
            .max_rows
            .iter()
            .zip(&stack.alive)
            .enumerate()
            .flat_map(|(ord, (&max, bits))| {
                SegmentLiveRows::new(max, bits.as_ref()).map(move |row| (ord, row))
            });
        assert_eq!(
            rows.collect::<Vec<_>>(),
            [(1, 0), (1, 63), (1, 64), (1, 129), (3, 0), (3, 1), (3, 2)]
        );
    }
}
