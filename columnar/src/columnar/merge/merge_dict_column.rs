use std::io::{self, Write};

use common::{BitSet, CountingWriter, ReadOnlyBitSet};
use sstable::{SSTable, Streamer, TermOrdinal, VoidSSTable};

use super::term_merger::{TermMerger, TermsWithSegmentOrd};
use crate::column::serialize_column_mappable_to_u64;
use crate::column_index::SerializableColumnIndex;
use crate::iterable::Iterable;
use crate::{BytesColumn, MergeRowOrder, ShuffleMergeOrder};

/// The length of a merged dictionary as the `u32` the column records after it.
///
/// A dictionary longer than `u32::MAX` bytes cannot be recorded: it is refused rather than
/// narrowed, since a narrowed length makes the column unreadable.
fn dictionary_num_bytes_u32(written_bytes: u64) -> io::Result<u32> {
    u32::try_from(written_bytes).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "merged dictionary size exceeds u32::MAX bytes",
        )
    })
}

// Serialize [Dictionary, Column, dictionary num bytes U32::LE]
// Column: [Column Index, Column Values, column index num bytes U32::LE]
pub fn merge_bytes_or_str_column(
    column_index: SerializableColumnIndex<'_>,
    bytes_columns: &[Option<BytesColumn>],
    merge_row_order: &MergeRowOrder,
    output: &mut impl Write,
) -> io::Result<()> {
    // Serialize dict and generate mapping for values
    let mut output = CountingWriter::wrap(output);
    // TODO !!! Remove useless terms.
    let term_ord_mapping = serialize_merged_dict(bytes_columns, merge_row_order, &mut output)?;
    let dictionary_num_bytes = dictionary_num_bytes_u32(output.written_bytes())?;
    let output = output.finish();
    let remapped_term_ordinals_values = RemappedTermOrdinalsValues {
        bytes_columns,
        term_ord_mapping: &term_ord_mapping,
        merge_row_order,
    };
    serialize_column_mappable_to_u64(column_index, &remapped_term_ordinals_values, output)?;
    output.write_all(&dictionary_num_bytes.to_le_bytes())?;
    Ok(())
}

/// Computes a per-segment mapping from old term ordinal to merged term ordinal.
///
/// Performs a streaming k-way merge of per-segment term dictionaries (SSTable-backed) to build
/// a unified ordering. For each segment, the output is a `Vec<TermOrdinal>` where index `i`
/// holds the merged global ordinal corresponding to segment-local ordinal `i`.
///
/// This is used by index sorting to compare terms from different segments without materializing
/// term bytes in memory — only ordinals are compared.
#[doc(hidden)]
pub fn compute_merged_term_ord_mapping(
    bytes_columns: &[BytesColumn],
) -> io::Result<Vec<Vec<TermOrdinal>>> {
    let bytes_columns_opt: Vec<Option<BytesColumn>> =
        bytes_columns.iter().cloned().map(Some).collect();
    let term_ord_mapping =
        merge_dict_and_compute_term_ord_mapping(&bytes_columns_opt, |_| true, |_| Ok(()))?;
    Ok(term_ord_mapping.into_per_segment_new_term_ordinals())
}

struct RemappedTermOrdinalsValues<'a> {
    bytes_columns: &'a [Option<BytesColumn>],
    term_ord_mapping: &'a TermOrdinalMapping,
    merge_row_order: &'a MergeRowOrder,
}

impl Iterable for RemappedTermOrdinalsValues<'_> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        match self.merge_row_order {
            MergeRowOrder::Stack(order) if order.filtered.is_none() => self.boxed_iter_stacked(),
            MergeRowOrder::Stack(order) => {
                let stack = order.filtered.as_ref().expect("filtered stack");
                Box::new(
                    self.bytes_columns
                        .iter()
                        .zip(&stack.max_rows)
                        .zip(&stack.alive)
                        .enumerate()
                        .filter_map(move |(ordinal, ((column, &max), alive))| {
                            Some((
                                column.as_ref()?,
                                max,
                                alive,
                                self.term_ord_mapping.get_segment(ordinal as u32),
                            ))
                        })
                        .flat_map(|(column, max, alive, mapping)| {
                            super::SegmentLiveRows::new(max, alive.as_ref()).flat_map(move |row| {
                                column.term_ords(row).map(|ord| mapping.get(ord))
                            })
                        }),
                )
            }
            MergeRowOrder::Shuffled(order) => self.boxed_iter_shuffled(order),
        }
    }
}

impl RemappedTermOrdinalsValues<'_> {
    fn boxed_iter_stacked(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        let iter = self
            .bytes_columns
            .iter()
            .enumerate()
            .flat_map(|(seg_ord, bytes_column_opt)| {
                let bytes_column = bytes_column_opt.as_ref()?;
                Some((seg_ord, bytes_column))
            })
            .flat_map(move |(seg_ord, bytes_column)| {
                let term_ord_after_merge_mapping =
                    self.term_ord_mapping.get_segment(seg_ord as u32);
                bytes_column
                    .ords()
                    .values
                    .iter()
                    .map(move |term_ord| term_ord_after_merge_mapping.get(term_ord))
            });
        Box::new(iter)
    }

    fn boxed_iter_shuffled<'a>(
        &'a self,
        order: &'a ShuffleMergeOrder,
    ) -> Box<dyn Iterator<Item = u64> + 'a> {
        Box::new(order.iter_new_to_old_row_addrs().flat_map(move |old_addr| {
            let segment_ord = self.term_ord_mapping.get_segment(old_addr.segment_ord);
            self.bytes_columns[old_addr.segment_ord as usize]
                .as_ref()
                .into_iter()
                .flat_map(move |bytes_column| {
                    bytes_column
                        .term_ords(old_addr.row_id)
                        .map(|old_term_ord: u64| segment_ord.get(old_term_ord))
                })
        }))
    }
}

fn compute_term_bitset(column: &BytesColumn, row_bitset: &ReadOnlyBitSet) -> BitSet {
    let num_terms = column.dictionary().num_terms();
    let mut term_bitset = BitSet::with_max_value(num_terms as u32);
    for row_id in row_bitset.iter() {
        for term_ord in column.term_ord_column.values_for_doc(row_id) {
            term_bitset.insert(term_ord as u32);
        }
    }
    term_bitset
}

fn is_term_present(bitsets: &[Option<BitSet>], term_merger: &TermMerger) -> bool {
    for (segment_ord, from_term_ord) in term_merger.matching_segments() {
        if let Some(bitset) = bitsets[segment_ord].as_ref() {
            if bitset.contains(from_term_ord as u32) {
                return true;
            }
        } else {
            return true;
        }
    }
    false
}

fn merge_dict_and_compute_term_ord_mapping(
    bytes_columns: &[Option<BytesColumn>],
    mut should_keep_term: impl FnMut(&TermMerger) -> bool,
    mut emit_term: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<TermOrdinalMapping> {
    let mut term_ord_mapping = TermOrdinalMapping::default();

    let mut field_term_streams = Vec::with_capacity(bytes_columns.len());
    for (segment_ord, column_opt) in bytes_columns.iter().enumerate() {
        if let Some(column) = column_opt {
            term_ord_mapping.add_segment(column.dictionary.num_terms());
            let terms: Streamer<VoidSSTable> = column.dictionary.stream()?;
            field_term_streams.push(TermsWithSegmentOrd { terms, segment_ord });
        } else {
            term_ord_mapping.add_segment(0);
            field_term_streams.push(TermsWithSegmentOrd {
                terms: Streamer::empty(),
                segment_ord,
            });
        }
    }

    let mut merged_terms = TermMerger::new(field_term_streams);
    let mut current_term_ord = 0;
    while merged_terms.advance() {
        if !should_keep_term(&merged_terms) {
            continue;
        }
        emit_term(merged_terms.key())?;
        for (segment_ord, from_term_ord) in merged_terms.matching_segments() {
            term_ord_mapping.register_from_to(segment_ord, from_term_ord, current_term_ord);
        }
        current_term_ord += 1;
    }

    Ok(term_ord_mapping)
}

fn serialize_merged_dict(
    bytes_columns: &[Option<BytesColumn>],
    merge_row_order: &MergeRowOrder,
    output: &mut impl Write,
) -> io::Result<TermOrdinalMapping> {
    let mut sstable_builder = sstable::VoidSSTable::writer(output);
    let term_ord_mapping = match merge_row_order {
        MergeRowOrder::Stack(order) if order.filtered.is_none() => {
            merge_dict_and_compute_term_ord_mapping(
                bytes_columns,
                |_| true,
                |term_bytes| sstable_builder.insert(term_bytes, &()),
            )?
        }
        MergeRowOrder::Stack(_) | MergeRowOrder::Shuffled(_) => {
            let alive_bitsets = merge_row_order.alive_bitsets();
            assert_eq!(alive_bitsets.len(), bytes_columns.len());
            let mut term_bitsets: Vec<Option<BitSet>> = Vec::with_capacity(bytes_columns.len());
            for (alive_bitset_opt, bytes_column_opt) in
                alive_bitsets.iter().zip(bytes_columns.iter())
            {
                match (alive_bitset_opt, bytes_column_opt) {
                    (Some(alive_bitset), Some(bytes_column)) => {
                        let term_bitset = compute_term_bitset(bytes_column, alive_bitset);
                        term_bitsets.push(Some(term_bitset));
                    }
                    _ => {
                        term_bitsets.push(None);
                    }
                }
            }
            merge_dict_and_compute_term_ord_mapping(
                bytes_columns,
                |merged_terms| is_term_present(&term_bitsets[..], merged_terms),
                |term_bytes| sstable_builder.insert(term_bytes, &()),
            )?
        }
    };
    sstable_builder.finish()?;
    Ok(term_ord_mapping)
}

/// The new term ordinal of each term of each segment.
#[derive(Default, Debug)]
struct TermOrdinalMapping {
    per_segment_new_term_ordinals: Vec<SegmentTermOrdinals>,
}

impl TermOrdinalMapping {
    fn add_segment(&mut self, max_term_ord: usize) {
        self.per_segment_new_term_ordinals
            .push(SegmentTermOrdinals::with_num_terms(max_term_ord));
    }

    /// Records the new ordinal of a term. The terms of a segment are registered in the order of
    /// their old ordinals, as the merge of the dictionaries yields them.
    fn register_from_to(&mut self, segment_ord: usize, from_ord: TermOrdinal, to_ord: TermOrdinal) {
        self.per_segment_new_term_ordinals[segment_ord].register(from_ord, to_ord);
    }

    fn get_segment(&self, segment_ord: u32) -> &SegmentTermOrdinals {
        &self.per_segment_new_term_ordinals[segment_ord as usize]
    }

    fn into_per_segment_new_term_ordinals(self) -> Vec<Vec<TermOrdinal>> {
        self.per_segment_new_term_ordinals
            .into_iter()
            .map(SegmentTermOrdinals::into_vec)
            .collect()
    }
}

/// A dictionary of at most this many terms keeps one `u64` per term: the table is small and a
/// lookup is one read.
const DENSE_MAX_TERMS: usize = 4096;
/// The number of terms whose new ordinals are packed with one bit width.
const PACKED_BLOCK_LEN: usize = 128;

/// The new term ordinals of one segment's terms.
///
/// The new ordinals of a segment's terms increase with the old ones, so the new ordinals of
/// neighbouring terms are close. A large dictionary therefore keeps, for each block of
/// [`PACKED_BLOCK_LEN`] terms, the least new ordinal and the distance of each term from it in as
/// many bits as the block's largest distance takes, instead of eight bytes per term. A term that
/// no live row holds is never registered and never looked up; its place holds the ordinal
/// registered before it.
#[derive(Debug)]
enum SegmentTermOrdinals {
    Dense(Vec<TermOrdinal>),
    Packed(PackedTermOrdinals),
}

#[derive(Debug, Default)]
struct PackedTermOrdinals {
    num_terms: usize,
    blocks: Vec<PackedBlock>,
    bits: Vec<u64>,
    num_bits: u64,
    /// The new ordinals of the block that is not full yet.
    open: Vec<TermOrdinal>,
    last: TermOrdinal,
}

#[derive(Debug, Clone, Copy)]
struct PackedBlock {
    base: TermOrdinal,
    first_bit: u64,
    num_bits_per_term: u8,
}

impl SegmentTermOrdinals {
    fn with_num_terms(num_terms: usize) -> SegmentTermOrdinals {
        if num_terms <= DENSE_MAX_TERMS {
            SegmentTermOrdinals::Dense(vec![TermOrdinal::default(); num_terms])
        } else {
            SegmentTermOrdinals::Packed(PackedTermOrdinals {
                num_terms,
                open: Vec::with_capacity(PACKED_BLOCK_LEN),
                ..PackedTermOrdinals::default()
            })
        }
    }

    fn register(&mut self, from_ord: TermOrdinal, to_ord: TermOrdinal) {
        match self {
            SegmentTermOrdinals::Dense(ordinals) => ordinals[from_ord as usize] = to_ord,
            SegmentTermOrdinals::Packed(packed) => packed.register(from_ord, to_ord),
        }
    }

    /// The new ordinal of the term `from_ord`, which was registered.
    #[inline]
    fn get(&self, from_ord: TermOrdinal) -> TermOrdinal {
        match self {
            SegmentTermOrdinals::Dense(ordinals) => ordinals[from_ord as usize],
            SegmentTermOrdinals::Packed(packed) => packed.get(from_ord),
        }
    }

    fn into_vec(self) -> Vec<TermOrdinal> {
        match self {
            SegmentTermOrdinals::Dense(ordinals) => ordinals,
            SegmentTermOrdinals::Packed(packed) => (0..packed.num_terms as u64)
                .map(|from_ord| packed.get(from_ord))
                .collect(),
        }
    }
}

impl PackedTermOrdinals {
    fn num_registered(&self) -> usize {
        self.blocks.len() * PACKED_BLOCK_LEN + self.open.len()
    }

    fn register(&mut self, from_ord: TermOrdinal, to_ord: TermOrdinal) {
        let from_ord = from_ord as usize;
        assert!(
            self.num_registered() <= from_ord && from_ord < self.num_terms,
            "the terms of a segment are registered once, in the order of their ordinals"
        );
        while self.num_registered() < from_ord {
            self.push(self.last);
        }
        self.push(to_ord);
    }

    fn push(&mut self, to_ord: TermOrdinal) {
        self.last = to_ord;
        self.open.push(to_ord);
        if self.open.len() < PACKED_BLOCK_LEN {
            return;
        }
        let base = self.open.iter().copied().min().unwrap_or(0);
        let largest = self.open.iter().copied().max().unwrap_or(0) - base;
        let num_bits_per_term = (u64::BITS - largest.leading_zeros()) as u8;
        self.blocks.push(PackedBlock {
            base,
            first_bit: self.num_bits,
            num_bits_per_term,
        });
        if num_bits_per_term > 0 {
            let end = self.num_bits + PACKED_BLOCK_LEN as u64 * u64::from(num_bits_per_term);
            self.bits.resize(end.div_ceil(64) as usize, 0);
            for to_ord in &self.open {
                let distance = to_ord - base;
                let (word, shift) = ((self.num_bits / 64) as usize, self.num_bits % 64);
                self.bits[word] |= distance << shift;
                if shift + u64::from(num_bits_per_term) > 64 {
                    self.bits[word + 1] |= distance >> (64 - shift);
                }
                self.num_bits += u64::from(num_bits_per_term);
            }
        }
        self.open.clear();
    }

    #[inline]
    fn get(&self, from_ord: TermOrdinal) -> TermOrdinal {
        let (block, in_block) = (
            from_ord as usize / PACKED_BLOCK_LEN,
            from_ord as usize % PACKED_BLOCK_LEN,
        );
        let Some(block) = self.blocks.get(block) else {
            return self.open.get(in_block).copied().unwrap_or(self.last);
        };
        let width = u64::from(block.num_bits_per_term);
        if width == 0 {
            return block.base;
        }
        let first_bit = block.first_bit + in_block as u64 * width;
        let (word, shift) = ((first_bit / 64) as usize, first_bit % 64);
        let mut distance = self.bits[word] >> shift;
        if shift + width > 64 {
            distance |= self.bits[word + 1] << (64 - shift);
        }
        if width < 64 {
            distance &= (1u64 << width) - 1;
        }
        block.base + distance
    }
}

#[cfg(test)]
mod term_ordinal_mapping_tests {
    use super::{DENSE_MAX_TERMS, PACKED_BLOCK_LEN, SegmentTermOrdinals, TermOrdinalMapping};

    /// A packed segment gives back what was registered, for every width of a block, with terms
    /// that were left out, and for the block that is not full.
    #[test]
    fn a_packed_segment_returns_each_registered_ordinal() {
        for (num_terms, step, skip) in [
            (DENSE_MAX_TERMS + 1, 1u64, 0usize),
            (DENSE_MAX_TERMS + 1, 0, 0),
            (3 * DENSE_MAX_TERMS + 77, 3, 5),
            (2 * DENSE_MAX_TERMS, 1 << 33, 0),
            (
                2 * DENSE_MAX_TERMS,
                u64::MAX / (2 * DENSE_MAX_TERMS as u64),
                7,
            ),
            (DENSE_MAX_TERMS + PACKED_BLOCK_LEN, 1_000_003, 2),
        ] {
            let mut mapping = TermOrdinalMapping::default();
            mapping.add_segment(num_terms);
            assert!(matches!(
                mapping.get_segment(0),
                SegmentTermOrdinals::Packed(_)
            ));
            let mut expected = Vec::new();
            let mut random = 0x9e37_79b9_7f4a_7c15u64;
            for from_ord in 0..num_terms as u64 {
                random = random
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if skip > 0 && (random >> 33) as usize % skip == 0 {
                    continue;
                }
                // Some ordinals repeat, some jump.
                let to_ord = from_ord * step + (random >> 40) % (step + 1);
                mapping.register_from_to(0, from_ord, to_ord);
                expected.push((from_ord, to_ord));
            }
            for &(from_ord, to_ord) in &expected {
                assert_eq!(
                    mapping.get_segment(0).get(from_ord),
                    to_ord,
                    "{num_terms} {step} {skip}"
                );
            }
            let dense = mapping.into_per_segment_new_term_ordinals().remove(0);
            assert_eq!(dense.len(), num_terms);
            for (from_ord, to_ord) in expected {
                assert_eq!(dense[from_ord as usize], to_ord);
            }
        }
    }

    #[test]
    fn a_small_segment_stays_dense() {
        let mut mapping = TermOrdinalMapping::default();
        mapping.add_segment(DENSE_MAX_TERMS);
        mapping.add_segment(0);
        mapping.register_from_to(0, 7, 9);
        assert!(matches!(
            mapping.get_segment(0),
            SegmentTermOrdinals::Dense(_)
        ));
        assert_eq!(mapping.get_segment(0).get(7), 9);
    }

    /// One bit width per block: terms that are neighbours in the merged dictionary take about a
    /// byte each, an eighth of a `u64`.
    #[test]
    fn a_packed_segment_of_close_ordinals_takes_about_a_byte_per_term() {
        let num_terms = 1_000_000;
        let mut mapping = TermOrdinalMapping::default();
        mapping.add_segment(num_terms);
        for from_ord in 0..num_terms as u64 {
            mapping.register_from_to(0, from_ord, 2 * from_ord + from_ord % 2);
        }
        let SegmentTermOrdinals::Packed(packed) = mapping.get_segment(0) else {
            panic!("packed")
        };
        let bytes = packed.bits.len() * 8 + packed.blocks.len() * 24;
        assert!(
            bytes < num_terms * 5 / 4,
            "{bytes} bytes for {num_terms} terms"
        );
    }
}

#[cfg(test)]
mod dictionary_length_tests {
    use super::dictionary_num_bytes_u32;

    #[test]
    fn a_dictionary_of_u32_max_bytes_is_recorded() {
        assert_eq!(
            dictionary_num_bytes_u32(u64::from(u32::MAX)).unwrap(),
            u32::MAX
        );
        assert_eq!(dictionary_num_bytes_u32(0).unwrap(), 0);
    }

    #[test]
    fn a_dictionary_longer_than_u32_max_bytes_is_refused() {
        let err = dictionary_num_bytes_u32(u64::from(u32::MAX) + 1).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(dictionary_num_bytes_u32(u64::MAX).is_err());
    }
}
