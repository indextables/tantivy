use std::io;
use std::ops::Range;

use crate::column_index::SerializableColumnIndex;
use crate::column_index::multivalued_index::{MultiValueIndex, SerializableMultivalueIndex};
use crate::column_index::serialize::SerializableOptionalIndex;
use crate::iterable::{ITERABLE_BLOCK_LEN, Iterable};
use crate::{Cardinality, ColumnIndex, RowId, StackMergeOrder};

/// Simple case:
/// The new mapping just consists in stacking the different column indexes.
///
/// There are no sort nor deletes involved.
pub fn merge_column_index_stacked<'a>(
    columns: &'a [ColumnIndex],
    cardinality_after_merge: Cardinality,
    stack_merge_order: &'a StackMergeOrder,
) -> SerializableColumnIndex<'a> {
    match cardinality_after_merge {
        Cardinality::Full => SerializableColumnIndex::Full,
        Cardinality::Optional => SerializableColumnIndex::Optional(SerializableOptionalIndex {
            non_null_row_ids: Box::new(StackedOptionalIndex {
                columns,
                stack_merge_order,
            }),
            num_rows: stack_merge_order.num_rows(),
        }),
        Cardinality::Multivalued => {
            let serializable_multivalue_index =
                make_serializable_multivalued_index(columns, stack_merge_order);
            SerializableColumnIndex::Multivalued(serializable_multivalue_index)
        }
    }
}

struct StackedDocIdsWithValues<'a> {
    column_indexes: &'a [ColumnIndex],
    stack_merge_order: &'a StackMergeOrder,
}

impl Iterable<u32> for StackedDocIdsWithValues<'_> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = u32> + '_> {
        Box::new((0..self.column_indexes.len()).flat_map(|i| {
            let column_index = &self.column_indexes[i];
            let doc_range = self.stack_merge_order.columnar_range(i);
            get_doc_ids_with_values(column_index, doc_range)
        }))
    }
}

fn get_doc_ids_with_values<'a>(
    column_index: &'a ColumnIndex,
    doc_range: Range<u32>,
) -> Box<dyn Iterator<Item = u32> + 'a> {
    match column_index {
        ColumnIndex::Empty { .. } => Box::new(0..0),
        ColumnIndex::Full => Box::new(doc_range),
        ColumnIndex::Optional(optional_index) => Box::new(
            optional_index
                .iter_non_null_docs()
                .map(move |row| row + doc_range.start),
        ),
        ColumnIndex::Multivalued(multivalued_index) => match multivalued_index {
            MultiValueIndex::MultiValueIndexV1(multivalued_index) => {
                Box::new((0..multivalued_index.num_docs()).filter_map(move |docid| {
                    let range = multivalued_index.range(docid);
                    if range.is_empty() {
                        None
                    } else {
                        Some(docid + doc_range.start)
                    }
                }))
            }
            MultiValueIndex::MultiValueIndexV2(multivalued_index) => Box::new(
                multivalued_index
                    .optional_index
                    .iter_non_null_docs()
                    .map(move |row| row + doc_range.start),
            ),
        },
    }
}

fn stack_doc_ids_with_values<'a>(
    column_indexes: &'a [ColumnIndex],
    stack_merge_order: &'a StackMergeOrder,
) -> SerializableOptionalIndex<'a> {
    let num_rows = stack_merge_order.num_rows();
    SerializableOptionalIndex {
        non_null_row_ids: Box::new(StackedDocIdsWithValues {
            column_indexes,
            stack_merge_order,
        }),
        num_rows,
    }
}

struct StackedStartOffsets<'a> {
    column_indexes: &'a [ColumnIndex],
    stack_merge_order: &'a StackMergeOrder,
}

fn get_num_values_iterator<'a>(
    column_index: &'a ColumnIndex,
    num_docs: u32,
) -> Box<dyn Iterator<Item = u32> + 'a> {
    match column_index {
        ColumnIndex::Empty { .. } => Box::new(std::iter::empty()),
        ColumnIndex::Full => Box::new(std::iter::repeat_n(1u32, num_docs as usize)),
        ColumnIndex::Optional(optional_index) => Box::new(std::iter::repeat_n(
            1u32,
            optional_index.num_non_nulls() as usize,
        )),
        ColumnIndex::Multivalued(multivalued_index) => Box::new(
            multivalued_index
                .get_start_index_column()
                .iter()
                .scan(0u32, |previous_start_offset, current_start_offset| {
                    let num_vals = current_start_offset - *previous_start_offset;
                    *previous_start_offset = current_start_offset;
                    Some(num_vals)
                })
                .skip(1)
                // The offsets of format 1 have an entry for each row, those of a merged column
                // one for each row with a value.
                .filter(|&num_vals| num_vals > 0),
        ),
    }
}

impl Iterable<u32> for StackedStartOffsets<'_> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = u32> + '_> {
        let num_values_it = (0..self.column_indexes.len()).flat_map(|columnar_id| {
            let num_docs = self.stack_merge_order.columnar_range(columnar_id).len() as u32;
            let column_index = &self.column_indexes[columnar_id];
            get_num_values_iterator(column_index, num_docs)
        });
        Box::new(std::iter::once(0u32).chain(num_values_it.into_iter().scan(
            0u32,
            |cumulated, el| {
                *cumulated += el;
                Some(*cumulated)
            },
        )))
    }

    fn try_for_each_block(&self, sink: &mut dyn FnMut(&[u32]) -> io::Result<()>) -> io::Result<()> {
        // A source column's offsets are already cumulative. Decode and rebase the
        // column in blocks; full and optional columns add exactly one per stored value.
        let mut buffer = [0; ITERABLE_BLOCK_LEN];
        let mut total = 0u32;
        sink(&[total])?;
        for (segment, index) in self.column_indexes.iter().enumerate() {
            let (count, offsets) = match index {
                ColumnIndex::Empty { .. } => continue,
                ColumnIndex::Full => (
                    self.stack_merge_order.columnar_range(segment).len() as u32,
                    None,
                ),
                ColumnIndex::Optional(index) => (index.num_non_nulls(), None),
                ColumnIndex::Multivalued(MultiValueIndex::MultiValueIndexV1(_)) => {
                    // Format 1 has an offset for each row, rows without a value included.
                    let counts = get_num_values_iterator(index, 0);
                    let mut len = 0;
                    for num_vals in counts {
                        total += num_vals;
                        buffer[len] = total;
                        len += 1;
                        if len == ITERABLE_BLOCK_LEN {
                            sink(&buffer)?;
                            len = 0;
                        }
                    }
                    if len > 0 {
                        sink(&buffer[..len])?;
                    }
                    continue;
                }
                ColumnIndex::Multivalued(index) => {
                    let offsets = index.get_start_index_column();
                    (offsets.num_vals() - 1, Some((offsets, offsets.get_val(0))))
                }
            };
            for start in (0..count).step_by(ITERABLE_BLOCK_LEN) {
                let len = (count - start).min(ITERABLE_BLOCK_LEN as u32) as usize;
                let batch = &mut buffer[..len];
                if let Some((offsets, first)) = offsets {
                    offsets.get_range(u64::from(start) + 1, batch);
                    for offset in batch.iter_mut() {
                        *offset = total + (*offset - first);
                    }
                } else {
                    for (pos, offset) in batch.iter_mut().enumerate() {
                        *offset = total + start + pos as u32 + 1;
                    }
                }
                sink(batch)?;
            }
            total += offsets.map_or(count, |(offsets, first)| offsets.get_val(count) - first);
        }
        Ok(())
    }
}

fn stack_start_offsets<'a>(
    column_indexes: &'a [ColumnIndex],
    stack_merge_order: &'a StackMergeOrder,
) -> Box<dyn Iterable<u32> + 'a> {
    Box::new(StackedStartOffsets {
        column_indexes,
        stack_merge_order,
    })
}

fn make_serializable_multivalued_index<'a>(
    columns: &'a [ColumnIndex],
    stack_merge_order: &'a StackMergeOrder,
) -> SerializableMultivalueIndex<'a> {
    SerializableMultivalueIndex {
        doc_ids_with_values: stack_doc_ids_with_values(columns, stack_merge_order),
        start_offsets: stack_start_offsets(columns, stack_merge_order),
    }
}

struct StackedOptionalIndex<'a> {
    columns: &'a [ColumnIndex],
    stack_merge_order: &'a StackMergeOrder,
}

impl<'a> Iterable<RowId> for StackedOptionalIndex<'a> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = RowId> + 'a> {
        Box::new(
            self.columns
                .iter()
                .enumerate()
                .flat_map(|(columnar_id, column_index_opt)| {
                    let columnar_row_range = self.stack_merge_order.columnar_range(columnar_id);
                    let rows_it: Box<dyn Iterator<Item = RowId>> = match column_index_opt {
                        ColumnIndex::Full => Box::new(columnar_row_range),
                        ColumnIndex::Optional(optional_index) => Box::new(
                            optional_index
                                .iter_non_null_docs()
                                .map(move |row_id: RowId| columnar_row_range.start + row_id),
                        ),
                        ColumnIndex::Multivalued(_) => {
                            panic!("No multivalued index is allowed when stacking column index");
                        }
                        ColumnIndex::Empty { .. } => Box::new(std::iter::empty()),
                    };
                    rows_it
                }),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::column_index::OptionalIndex;
    use crate::column_index::multivalued_index::MultiValueIndexV1;
    use crate::column_values::VecColumn;

    #[test]
    fn stacked_offset_blocks_match_scalar_for_legacy_and_current_columns() {
        let indexes = [
            ColumnIndex::Full,
            OptionalIndex::for_test(4, &[0, 3]).into(),
            MultiValueIndex::MultiValueIndexV1(MultiValueIndexV1 {
                start_index_column: Arc::new(VecColumn::from(vec![0, 0, 2])),
            })
            .into(),
            MultiValueIndex::for_test(&[0, 2, 2, 5]).into(),
            ColumnIndex::Empty { num_docs: 1 },
        ];
        let order = StackMergeOrder::stack_for_test(&[ITERABLE_BLOCK_LEN as u32 + 1, 4, 2, 3, 1]);
        let offsets = StackedStartOffsets {
            column_indexes: &indexes,
            stack_merge_order: &order,
        };
        let mut blocks = Vec::new();
        offsets
            .try_for_each_block(&mut |block| {
                blocks.extend_from_slice(block);
                Ok(())
            })
            .unwrap();
        assert!(blocks.iter().copied().eq(offsets.boxed_iter()));
        // One offset for each row with a value: the rows without one of a format 1 column have none.
        let with_values = stack_doc_ids_with_values(&indexes, &order);
        assert_eq!(blocks.len(), with_values.non_null_row_ids.boxed_iter().count() + 1);
        assert_eq!(blocks[blocks.len() - 4..], [blocks[blocks.len() - 4], blocks[blocks.len() - 4] + 2, blocks[blocks.len() - 4] + 4, blocks[blocks.len() - 4] + 7]);
    }
}
