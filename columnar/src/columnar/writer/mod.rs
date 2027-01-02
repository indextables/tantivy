mod column_operation;
mod column_writers;
mod serializer;
mod streaming;
mod value_index;

use std::collections::HashSet;
use std::io;
use std::net::Ipv6Addr;

use column_operation::ColumnOperation;
pub(crate) use column_writers::CompatibleNumericalTypes;
use common::CountingWriter;
use common::json_path_writer::JSON_END_OF_PATH;
pub use serializer::ColumnarSerializer;
use sstable::SSTable;
use stacker::{Addr, ArenaHashMap, ExpUnrolledLinkedList, MemoryArena};
pub use streaming::DictionaryValues;

use crate::column_index::{SerializableColumnIndex, SerializableOptionalIndex};
use crate::column_values::{MonotonicallyMappableToU64, MonotonicallyMappableToU128};
use crate::columnar::column_type::{ColumnType, StrColumnCodec, column_key_code};
use crate::columnar::writer::column_operation::PlainValueSpan;
use crate::columnar::writer::column_writers::{
    ColumnWriter, NumericalColumnWriter, StrOrBytesColumnWriter, StrOrBytesValues,
};
use crate::columnar::writer::value_index::{IndexBuilder, PreallocatedIndexBuilders};
use crate::dictionary::{DictionaryBuilder, TermIdMapping, UnorderedId};
use crate::iterable::Iterable;
use crate::value::{Coerce, NumericalType, NumericalValue};
use crate::{Cardinality, RowId};

/// This is a set of buffers that are used to temporarily write the values into before passing them
/// to the fast field codecs.
#[derive(Default)]
struct SpareBuffers {
    value_index_builders: PreallocatedIndexBuilders,
    u64_values: Vec<u64>,
    ip_addr_values: Vec<Ipv6Addr>,
    #[cfg(feature = "plain_codec")]
    plain_value_spans: Vec<PlainValueSpan>,
}

/// Makes it possible to create a new columnar.
///
/// ```rust
/// use tantivy_columnar::ColumnarWriter;
///
/// let mut columnar_writer = ColumnarWriter::default();
/// columnar_writer.record_str(0u32 /* doc id */, "product_name", "Red backpack");
/// columnar_writer.record_numerical(0u32 /* doc id */, "price", 10u64);
/// columnar_writer.record_str(1u32 /* doc id */, "product_name", "Apple");
/// columnar_writer.record_numerical(0u32 /* doc id */, "price", 10.5f64); //< uh oh we ended up mixing integer and floats.
/// let mut wrt: Vec<u8> =  Vec::new();
/// columnar_writer.serialize(2u32, None, &mut wrt).unwrap();
/// ```
#[derive(Default)]
pub struct ColumnarWriter {
    numerical_field_hash_map: ArenaHashMap,
    datetime_field_hash_map: ArenaHashMap,
    bool_field_hash_map: ArenaHashMap,
    ip_addr_field_hash_map: ArenaHashMap,
    bytes_field_hash_map: ArenaHashMap,
    str_field_hash_map: ArenaHashMap,
    generated_tie_breaker_columns: HashSet<Vec<u8>>,
    arena: MemoryArena,
    // Dictionaries used to store dictionary-encoded values.
    dictionaries: Vec<DictionaryBuilder>,
    // `Str` and `Bytes` columns recorded whole, from a sorted dictionary and row ordinals.
    dictionary_columns: Vec<DictionaryColumn>,
    buffers: SpareBuffers,
    // The largest number of values recorded in one column.
    most_values: u32,
}

/// A `Str` or `Bytes` column recorded with [`ColumnarWriter::record_dictionary_column`].
struct DictionaryColumn {
    column_name: Vec<u8>,
    column_type: ColumnType,
    // The dictionary values, concatenated in order, and the end offset of each.
    value_bytes: Vec<u8>,
    value_ends: Vec<usize>,
    // For each row, the ordinal of its value in the dictionary, or `NULL_ORDINAL`.
    row_ordinals: Vec<u32>,
}

impl DictionaryColumn {
    fn value(&self, ord: usize) -> &[u8] {
        let start = if ord == 0 {
            0
        } else {
            self.value_ends[ord - 1]
        };
        &self.value_bytes[start..self.value_ends[ord]]
    }

    fn mem_usage(&self) -> usize {
        self.column_name.capacity()
            + self.value_bytes.capacity()
            + self.value_ends.capacity() * std::mem::size_of::<usize>()
            + self.row_ordinals.capacity() * std::mem::size_of::<u32>()
    }
}

/// Where `ColumnarWriter::serialize` finds the data of a column.
#[derive(Clone, Copy)]
enum ColumnSource {
    // A column writer, at this address in the hash map of its type.
    Recorded(Addr),
    // A column of `ColumnarWriter::dictionary_columns`, at this index.
    Dictionary(usize),
}

impl ColumnarWriter {
    /// The ordinal standing for a row without a value in
    /// [`ColumnarWriter::record_dictionary_column`].
    pub const NULL_ORDINAL: u32 = u32::MAX;

    /// The largest number of values one column recorded value by value holds so far.
    /// [`ColumnarWriter::serialize`] gathers one such column at a time as `u64`, in a vector of
    /// exactly this many: 8 bytes a value beside [`ColumnarWriter::mem_usage`], held from the
    /// call until the writer is dropped. A column recorded whole with
    /// [`ColumnarWriter::record_dictionary_column`] is written from its ordinals and does not
    /// count.
    pub fn most_values_in_a_column(&self) -> usize {
        self.most_values as usize
    }

    pub fn mem_usage(&self) -> usize {
        self.arena.mem_usage()
            + self.numerical_field_hash_map.mem_usage()
            + self.bool_field_hash_map.mem_usage()
            + self.bytes_field_hash_map.mem_usage()
            + self.str_field_hash_map.mem_usage()
            + self.ip_addr_field_hash_map.mem_usage()
            + self.datetime_field_hash_map.mem_usage()
            + self
                .dictionaries
                .iter()
                .map(|dict| dict.mem_usage())
                .sum::<usize>()
            + self.dictionary_columns.capacity() * std::mem::size_of::<DictionaryColumn>()
            + self
                .dictionary_columns
                .iter()
                .map(|column| column.mem_usage())
                .sum::<usize>()
    }

    /// Returns the list of doc ids from 0..num_docs sorted by the `sort_field`
    /// column.
    ///
    /// If the column is multivalued, use the first value for scoring.
    /// If no value is associated to a specific row, the document is assigned
    /// the lowest possible score.
    ///
    /// The sort applied is stable.
    ///
    /// The sort_field has to be a schema field (not a json path): we rely on the fact that
    /// all values have the same numerical type in `collect_numerical_sort_order`.
    pub fn sort_order(&self, sort_field: &str, num_docs: RowId, reversed: bool) -> Vec<u32> {
        let sort_field_bytes = sort_field.as_bytes();
        let mut symbols_buffer = Vec::new();
        if let Some(numerical_col_writer) = self
            .numerical_field_hash_map
            .get::<NumericalColumnWriter>(sort_field_bytes)
        {
            return collect_numerical_sort_order(
                numerical_col_writer.operation_iterator(&self.arena, None, &mut symbols_buffer),
                num_docs,
                reversed,
            );
        }
        // Datetime columns store a plain `ColumnWriter` (not a `NumericalColumnWriter`), with
        // `NumericalValue::I64` values.
        if let Some(datetime_col_writer) = self
            .datetime_field_hash_map
            .get::<ColumnWriter>(sort_field_bytes)
        {
            return collect_numerical_sort_order(
                datetime_col_writer.operation_iterator::<NumericalValue>(
                    &self.arena,
                    None,
                    &mut symbols_buffer,
                ),
                num_docs,
                reversed,
            );
        }
        let str_or_bytes_column_opt = self
            .str_field_hash_map
            .get::<StrOrBytesColumnWriter>(sort_field_bytes)
            .or_else(|| {
                self.bytes_field_hash_map
                    .get::<StrOrBytesColumnWriter>(sort_field_bytes)
            });
        let Some(str_or_bytes_column) = str_or_bytes_column_opt else {
            return Vec::new();
        };
        match str_or_bytes_column.values {
            StrOrBytesValues::Dictionary { dictionary_id } => {
                let dictionary_builder = &self.dictionaries[dictionary_id as usize];
                let term_id_mapping = dictionary_builder.build_term_id_mapping(&self.arena);
                collect_sort_order_from_ops(
                    str_or_bytes_column.dictionary_operation_iterator(
                        &self.arena,
                        None,
                        &mut symbols_buffer,
                    ),
                    num_docs,
                    reversed,
                    |uid| Some(term_id_mapping.to_ord(uid).0),
                    None,
                    |a, b| a.cmp(b),
                )
            }
            StrOrBytesValues::Plain {
                value_bytes,
                num_bytes,
            } => {
                // Values are sorted by bytes. This copies the bytes of the column.
                let mut all_value_bytes: Vec<u8> = Vec::with_capacity(num_bytes as usize);
                value_bytes.read_to_end(&self.arena, &mut all_value_bytes);
                collect_sort_order_from_ops(
                    str_or_bytes_column.plain_operation_iterator(
                        &self.arena,
                        None,
                        &mut symbols_buffer,
                    ),
                    num_docs,
                    reversed,
                    |span| Some(plain_value_bytes(&all_value_bytes, span)),
                    None,
                    |a, b| a.cmp(b),
                )
            }
        }
    }

    /// Records a column type. This is useful to bypass the coercion process,
    /// makes sure the empty is present in the resulting columnar, or set
    /// the `sort_values_within_row`.
    ///
    /// `sort_values_within_row` is only allowed for `Bytes` or `Str` columns.
    pub fn record_column_type(
        &mut self,
        column_name: &str,
        column_type: ColumnType,
        sort_values_within_row: bool,
    ) {
        if sort_values_within_row {
            assert!(
                column_type == ColumnType::Bytes || column_type == ColumnType::Str,
                "sort_values_within_row is only allowed for Bytes and Str columns",
            );
        }
        match column_type {
            ColumnType::Str | ColumnType::Bytes => {
                self.mutate_or_create_str_or_bytes_column(
                    column_name,
                    column_type,
                    |column_writer| column_writer.sort_values_within_row = sort_values_within_row,
                );
            }
            ColumnType::Bool => {
                self.bool_field_hash_map.mutate_or_create(
                    column_name.as_bytes(),
                    |column_opt: Option<ColumnWriter>| column_opt.unwrap_or_default(),
                );
            }
            ColumnType::DateTime => {
                self.datetime_field_hash_map.mutate_or_create(
                    column_name.as_bytes(),
                    |column_opt: Option<ColumnWriter>| column_opt.unwrap_or_default(),
                );
            }
            ColumnType::I64 | ColumnType::F64 | ColumnType::U64 => {
                let numerical_type = column_type.numerical_type().unwrap();
                self.numerical_field_hash_map.mutate_or_create(
                    column_name.as_bytes(),
                    |column_opt: Option<NumericalColumnWriter>| {
                        let mut column: NumericalColumnWriter = column_opt.unwrap_or_default();
                        column.force_numerical_type(numerical_type);
                        column
                    },
                );
            }
            ColumnType::IpAddr => self.ip_addr_field_hash_map.mutate_or_create(
                column_name.as_bytes(),
                |column_opt: Option<ColumnWriter>| column_opt.unwrap_or_default(),
            ),
        }
    }

    /// Sets the codec of a `Str` or `Bytes` column, creating the column if it does not exist.
    ///
    /// Columns are dictionary encoded by default. Values of dictionary encoded columns are
    /// deduplicated while indexing. Values of plain columns are not: each value is appended to
    /// the memory arena.
    ///
    /// Contract: the codec must be set before any value is recorded in the column. Setting the
    /// codec twice keeps the last one.
    ///
    /// Switching an existing column to the plain codec leaves its (empty) dictionary unused:
    /// call this before `record_column_type` to avoid allocating it.
    ///
    /// Panics if `column_type` is not `Str` or `Bytes`, if the column already has values with
    /// another codec, or if `codec` is `Plain` and the `plain_codec` feature is disabled.
    pub fn set_str_column_codec(
        &mut self,
        column_name: &str,
        column_type: ColumnType,
        codec: StrColumnCodec,
    ) {
        assert!(
            matches!(column_type, ColumnType::Str | ColumnType::Bytes),
            "a codec can only be set on str and bytes columns"
        );
        #[cfg(not(feature = "plain_codec"))]
        assert!(
            codec != StrColumnCodec::Plain,
            "the plain codec requires the `plain_codec` feature"
        );
        let (hash_map, dictionaries) = (
            if column_type == ColumnType::Str {
                &mut self.str_field_hash_map
            } else {
                &mut self.bytes_field_hash_map
            },
            &mut self.dictionaries,
        );
        hash_map.mutate_or_create(
            column_name.as_bytes(),
            |column_opt: Option<StrOrBytesColumnWriter>| {
                if let Some(column_writer) = column_opt {
                    if column_writer.codec() == codec {
                        return column_writer;
                    }
                    assert!(
                        column_writer.is_empty(),
                        "the codec of a column must be set before values are recorded"
                    );
                }
                let values = match codec {
                    StrColumnCodec::Dictionary => {
                        let dictionary_id = dictionaries.len() as u32;
                        dictionaries.push(DictionaryBuilder::default());
                        StrOrBytesValues::Dictionary { dictionary_id }
                    }
                    StrColumnCodec::Plain => StrOrBytesValues::Plain {
                        value_bytes: ExpUnrolledLinkedList::default(),
                        num_bytes: 0,
                    },
                };
                let mut column_writer = StrOrBytesColumnWriter::with_values(values);
                if let Some(previous_column_writer) = column_opt {
                    column_writer.sort_values_within_row =
                        previous_column_writer.sort_values_within_row;
                }
                column_writer
            },
        );
    }

    /// Applies `mutate` to the `Str` or `Bytes` column writer, creating it if it does not exist.
    ///
    /// Precondition: `column_type` is `Str` or `Bytes`.
    fn mutate_or_create_str_or_bytes_column(
        &mut self,
        column_name: &str,
        column_type: ColumnType,
        mut mutate: impl FnMut(&mut StrOrBytesColumnWriter),
    ) {
        let (hash_map, dictionaries) = (
            if column_type == ColumnType::Str {
                &mut self.str_field_hash_map
            } else {
                &mut self.bytes_field_hash_map
            },
            &mut self.dictionaries,
        );
        hash_map.mutate_or_create(
            column_name.as_bytes(),
            |column_opt: Option<StrOrBytesColumnWriter>| {
                let mut column_writer = if let Some(column_writer) = column_opt {
                    column_writer
                } else {
                    let dictionary_id = dictionaries.len() as u32;
                    dictionaries.push(DictionaryBuilder::default());
                    StrOrBytesColumnWriter::with_dictionary_id(dictionary_id)
                };
                mutate(&mut column_writer);
                column_writer
            },
        );
    }

    /// Registers a full `i64` column whose values are generated when this writer is serialized.
    pub fn record_tie_breaker_column(&mut self, column_name: &str) {
        self.record_column_type(column_name, ColumnType::I64, false);
        self.generated_tie_breaker_columns
            .insert(column_name.as_bytes().to_vec());
    }

    pub fn record_numerical<T: Into<NumericalValue> + Copy>(
        &mut self,
        doc: RowId,
        column_name: &str,
        numerical_value: T,
    ) {
        let (hash_map, arena) = (&mut self.numerical_field_hash_map, &mut self.arena);
        let mut num_values = 0u32;
        hash_map.mutate_or_create(
            column_name.as_bytes(),
            |column_opt: Option<NumericalColumnWriter>| {
                let mut column: NumericalColumnWriter = column_opt.unwrap_or_default();
                column.record_numerical_value(doc, numerical_value.into(), arena);
                num_values = column.num_values();
                column
            },
        );
        self.most_values = self.most_values.max(num_values);
    }

    pub fn record_ip_addr(&mut self, doc: RowId, column_name: &str, ip_addr: Ipv6Addr) {
        let (hash_map, arena) = (&mut self.ip_addr_field_hash_map, &mut self.arena);
        let mut num_values = 0u32;
        hash_map.mutate_or_create(
            column_name.as_bytes(),
            |column_opt: Option<ColumnWriter>| {
                let mut column: ColumnWriter = column_opt.unwrap_or_default();
                column.record(doc, ip_addr, arena);
                num_values = column.num_values();
                column
            },
        );
        self.most_values = self.most_values.max(num_values);
    }

    pub fn record_bool(&mut self, doc: RowId, column_name: &str, val: bool) {
        let (hash_map, arena) = (&mut self.bool_field_hash_map, &mut self.arena);
        let mut num_values = 0u32;
        hash_map.mutate_or_create(
            column_name.as_bytes(),
            |column_opt: Option<ColumnWriter>| {
                let mut column: ColumnWriter = column_opt.unwrap_or_default();
                column.record(doc, val, arena);
                num_values = column.num_values();
                column
            },
        );
        self.most_values = self.most_values.max(num_values);
    }

    pub fn record_datetime(&mut self, doc: RowId, column_name: &str, datetime: common::DateTime) {
        let (hash_map, arena) = (&mut self.datetime_field_hash_map, &mut self.arena);
        let mut num_values = 0u32;
        hash_map.mutate_or_create(
            column_name.as_bytes(),
            |column_opt: Option<ColumnWriter>| {
                let mut column: ColumnWriter = column_opt.unwrap_or_default();
                column.record(
                    doc,
                    NumericalValue::I64(datetime.into_timestamp_nanos()),
                    arena,
                );
                num_values = column.num_values();
                column
            },
        );
        self.most_values = self.most_values.max(num_values);
    }

    pub fn record_str(&mut self, doc: RowId, column_name: &str, value: &str) {
        let (hash_map, arena, dictionaries) = (
            &mut self.str_field_hash_map,
            &mut self.arena,
            &mut self.dictionaries,
        );
        let mut num_values = 0u32;
        hash_map.mutate_or_create(
            column_name.as_bytes(),
            |column_opt: Option<StrOrBytesColumnWriter>| {
                let mut column: StrOrBytesColumnWriter = column_opt.unwrap_or_else(|| {
                    // Each column has its own dictionary
                    let dictionary_id = dictionaries.len() as u32;
                    dictionaries.push(DictionaryBuilder::default());
                    StrOrBytesColumnWriter::with_dictionary_id(dictionary_id)
                });
                column.record_bytes(doc, value.as_bytes(), dictionaries, arena);
                num_values = column.column_writer.num_values();
                column
            },
        );
        self.most_values = self.most_values.max(num_values);
    }

    pub fn record_bytes(&mut self, doc: RowId, column_name: &str, value: &[u8]) {
        let (hash_map, arena, dictionaries) = (
            &mut self.bytes_field_hash_map,
            &mut self.arena,
            &mut self.dictionaries,
        );
        let mut num_values = 0u32;
        hash_map.mutate_or_create(
            column_name.as_bytes(),
            |column_opt: Option<StrOrBytesColumnWriter>| {
                let mut column: StrOrBytesColumnWriter = column_opt.unwrap_or_else(|| {
                    // Each column has its own dictionary
                    let dictionary_id = dictionaries.len() as u32;
                    dictionaries.push(DictionaryBuilder::default());
                    StrOrBytesColumnWriter::with_dictionary_id(dictionary_id)
                });
                column.record_bytes(doc, value, dictionaries, arena);
                num_values = column.column_writer.num_values();
                column
            },
        );
        self.most_values = self.most_values.max(num_values);
    }

    /// Records a whole `Str` or `Bytes` column at once, from its dictionary of values and the
    /// dictionary ordinal of each row's value.
    ///
    /// `sorted_values` must be strictly increasing in byte order. `row_ordinals[row]` is the
    /// ordinal in `sorted_values` of the value of row `row`, or [`Self::NULL_ORDINAL`] if the row
    /// has no value. Rows past the end of `row_ordinals` have no value. Each row has at most one
    /// value.
    ///
    /// Unlike [`Self::record_str`] and [`Self::record_bytes`], this does not hash, compare or
    /// copy any value per row: the writer holds the caller's `row_ordinals` (4 bytes per row) and
    /// the dictionary, and serializing adds no per-row buffer (only the per-block metadata of the
    /// optional index and of the column value codecs). The column is dictionary encoded
    /// ([`StrColumnCodec::Dictionary`]), and its serialized form is identical to the one obtained
    /// by recording the same values row by row with `record_str` (for `ColumnType::Str`) or
    /// `record_bytes` (for `ColumnType::Bytes`). In particular, a dictionary value that no row
    /// refers to is left out of the serialized column.
    ///
    /// Returns an `InvalidInput` error, and records nothing, if `column_type` is neither `Str`
    /// nor `Bytes`, if a value of a `Str` column is not valid UTF-8, if `sorted_values` is not
    /// strictly increasing or holds `u32::MAX` values or more, or if an ordinal is neither
    /// `NULL_ORDINAL` nor smaller than the number of values.
    ///
    /// [`Self::serialize`] returns an `InvalidInput` error if `row_ordinals` is longer than the
    /// number of rows, if a column of the same name and type is also recorded by this method,
    /// `record_str`, `record_bytes`, `record_column_type` or `set_str_column_codec`, or if it is
    /// asked to remap row ids: a column recorded by this method is not reordered. Such a column
    /// is also not a sort field for [`Self::sort_order`].
    ///
    /// ```rust
    /// use tantivy_columnar::{ColumnType, ColumnarWriter};
    ///
    /// let mut columnar_writer = ColumnarWriter::default();
    /// columnar_writer
    ///     .record_dictionary_column(
    ///         "color",
    ///         ColumnType::Str,
    ///         ["blue", "red"],
    ///         vec![1, 0, ColumnarWriter::NULL_ORDINAL, 1],
    ///     )
    ///     .unwrap();
    /// let mut wrt: Vec<u8> = Vec::new();
    /// columnar_writer.serialize(4u32, None, &mut wrt).unwrap();
    /// ```
    pub fn record_dictionary_column<V: AsRef<[u8]>>(
        &mut self,
        column_name: &str,
        column_type: ColumnType,
        sorted_values: impl IntoIterator<Item = V>,
        row_ordinals: Vec<u32>,
    ) -> io::Result<()> {
        if column_type != ColumnType::Str && column_type != ColumnType::Bytes {
            return Err(invalid_input(format!(
                "dictionary column `{column_name}` must be of type Str or Bytes, not \
                 {column_type:?}"
            )));
        }
        let mut value_bytes: Vec<u8> = Vec::new();
        let mut value_ends: Vec<usize> = Vec::new();
        let mut previous_start = 0;
        for value in sorted_values {
            let value = value.as_ref();
            let start = value_bytes.len();
            if column_type == ColumnType::Str && std::str::from_utf8(value).is_err() {
                return Err(invalid_input(format!(
                    "dictionary column `{column_name}`: the value at ordinal {} is not valid UTF-8",
                    value_ends.len()
                )));
            }
            if !value_ends.is_empty() && value <= &value_bytes[previous_start..start] {
                return Err(invalid_input(format!(
                    "dictionary column `{column_name}`: the values are not strictly increasing at \
                     ordinal {}",
                    value_ends.len()
                )));
            }
            value_bytes.extend_from_slice(value);
            value_ends.push(value_bytes.len());
            previous_start = start;
        }
        let num_values = value_ends.len();
        if num_values >= Self::NULL_ORDINAL as usize {
            return Err(invalid_input(format!(
                "dictionary column `{column_name}` has {num_values} values; at most {} are allowed",
                Self::NULL_ORDINAL - 1
            )));
        }
        if let Some(row) = row_ordinals
            .iter()
            .position(|&ord| ord != Self::NULL_ORDINAL && ord as usize >= num_values)
        {
            return Err(invalid_input(format!(
                "dictionary column `{column_name}`: row {row} has ordinal {}, but the dictionary \
                 has {num_values} values",
                row_ordinals[row]
            )));
        }
        self.dictionary_columns.push(DictionaryColumn {
            column_name: column_name.as_bytes().to_vec(),
            column_type,
            value_bytes,
            value_ends,
            row_ordinals,
        });
        Ok(())
    }

    /// Checks the columns recorded with [`Self::record_dictionary_column`] against the rows and
    /// the other columns of this writer.
    fn validate_dictionary_columns(
        &self,
        num_docs: RowId,
        old_to_new_row_ids: Option<&[RowId]>,
    ) -> io::Result<()> {
        if self.dictionary_columns.is_empty() {
            return Ok(());
        }
        if old_to_new_row_ids.is_some() {
            return Err(invalid_input(
                "a column recorded with `record_dictionary_column` cannot be serialized with a \
                 row id mapping"
                    .to_string(),
            ));
        }
        for (index, column) in self.dictionary_columns.iter().enumerate() {
            if column.row_ordinals.len() > num_docs as usize {
                return Err(invalid_input(format!(
                    "dictionary column `{}` has {} row ordinals, more than the {num_docs} rows",
                    String::from_utf8_lossy(&column.column_name),
                    column.row_ordinals.len()
                )));
            }
            // A `Str` or `Bytes` column of this name recorded row by row, whatever its codec.
            let hash_map = if column.column_type == ColumnType::Str {
                &self.str_field_hash_map
            } else {
                &self.bytes_field_hash_map
            };
            let is_recorded_by_row = hash_map
                .get::<StrOrBytesColumnWriter>(&column.column_name)
                .is_some();
            let is_recorded_twice = self.dictionary_columns[..index].iter().any(|other| {
                other.column_type == column.column_type && other.column_name == column.column_name
            });
            if is_recorded_by_row || is_recorded_twice {
                return Err(invalid_input(format!(
                    "column `{}` of type {:?} is recorded twice",
                    String::from_utf8_lossy(&column.column_name),
                    column.column_type
                )));
            }
        }
        Ok(())
    }

    pub fn serialize(
        &mut self,
        num_docs: RowId,
        old_to_new_row_ids: Option<&[RowId]>,
        wrt: &mut dyn io::Write,
    ) -> io::Result<()> {
        self.validate_dictionary_columns(num_docs, old_to_new_row_ids)?;
        let mut serializer = ColumnarSerializer::new(wrt);
        // One allocation of the largest column's size, not a vector that doubles: growing it
        // held the old and the new vector at once, up to 24 bytes a value.
        let most_values = self.most_values_in_a_column();
        if self.buffers.u64_values.capacity() < most_values {
            self.buffers.u64_values = Vec::new();
            self.buffers.u64_values.reserve_exact(most_values);
        }

        let mut columns: Vec<(&[u8], ColumnType, StrColumnCodec, ColumnSource)> = self
            .numerical_field_hash_map
            .iter()
            .map(|(column_name, addr)| {
                let numerical_column_writer: NumericalColumnWriter =
                    self.numerical_field_hash_map.read(addr);
                let column_type = numerical_column_writer.numerical_type().into();
                (
                    column_name,
                    column_type,
                    StrColumnCodec::Dictionary,
                    ColumnSource::Recorded(addr),
                )
            })
            .collect();
        columns.extend(self.bytes_field_hash_map.iter().map(|(column_name, addr)| {
            let column_writer: StrOrBytesColumnWriter = self.bytes_field_hash_map.read(addr);
            (
                column_name,
                ColumnType::Bytes,
                column_writer.codec(),
                ColumnSource::Recorded(addr),
            )
        }));
        columns.extend(self.str_field_hash_map.iter().map(|(column_name, addr)| {
            let column_writer: StrOrBytesColumnWriter = self.str_field_hash_map.read(addr);
            (
                column_name,
                ColumnType::Str,
                column_writer.codec(),
                ColumnSource::Recorded(addr),
            )
        }));
        for (hash_map, column_type) in [
            (&self.bool_field_hash_map, ColumnType::Bool),
            (&self.ip_addr_field_hash_map, ColumnType::IpAddr),
            (&self.datetime_field_hash_map, ColumnType::DateTime),
        ] {
            columns.extend(hash_map.iter().map(|(column_name, addr)| {
                (
                    column_name,
                    column_type,
                    StrColumnCodec::Dictionary,
                    ColumnSource::Recorded(addr),
                )
            }));
        }
        columns.extend(
            self.dictionary_columns
                .iter()
                .enumerate()
                .map(|(index, column)| {
                    (
                        &column.column_name[..],
                        column.column_type,
                        StrColumnCodec::Dictionary,
                        ColumnSource::Dictionary(index),
                    )
                }),
        );
        // The serializer requires the columns in the order of their keys. The key code of
        // plain columns does not follow the order of the column types.
        columns.sort_unstable_by_key(|(column_name, column_type, codec, _)| {
            (*column_name, column_key_code(*column_type, *codec))
        });
        let (arena, buffers, dictionaries) = (&self.arena, &mut self.buffers, &self.dictionaries);
        let mut symbol_byte_buffer: Vec<u8> = Vec::new();
        for (column_name, column_type, codec, source) in columns {
            if column_name.contains(&JSON_END_OF_PATH) {
                // Tantivy uses b'0' as a separator for nested fields in JSON.
                // Column names with a b'0' are not simply ignored by the columnar (and the inverted
                // index).
                continue;
            }
            let addr = match source {
                ColumnSource::Recorded(addr) => addr,
                ColumnSource::Dictionary(index) => {
                    let mut column_serializer =
                        serializer.start_serialize_column(column_name, column_type);
                    serialize_dictionary_column(
                        &self.dictionary_columns[index],
                        num_docs,
                        &mut column_serializer,
                    )?;
                    column_serializer.finalize()?;
                    continue;
                }
            };
            match column_type {
                ColumnType::Bool => {
                    let column_writer: ColumnWriter = self.bool_field_hash_map.read(addr);
                    let cardinality = column_writer.get_cardinality(num_docs);
                    let mut column_serializer =
                        serializer.start_serialize_column(column_name, column_type);
                    serialize_bool_column(
                        cardinality,
                        num_docs,
                        column_writer.operation_iterator(
                            arena,
                            old_to_new_row_ids,
                            &mut symbol_byte_buffer,
                        ),
                        buffers,
                        &mut column_serializer,
                    )?;
                    column_serializer.finalize()?;
                }
                ColumnType::IpAddr => {
                    let column_writer: ColumnWriter = self.ip_addr_field_hash_map.read(addr);
                    let cardinality = column_writer.get_cardinality(num_docs);
                    let mut column_serializer =
                        serializer.start_serialize_column(column_name, ColumnType::IpAddr);
                    serialize_ip_addr_column(
                        cardinality,
                        num_docs,
                        column_writer.operation_iterator(
                            arena,
                            old_to_new_row_ids,
                            &mut symbol_byte_buffer,
                        ),
                        buffers,
                        &mut column_serializer,
                    )?;
                    column_serializer.finalize()?;
                }
                ColumnType::Bytes | ColumnType::Str => {
                    let str_or_bytes_column_writer: StrOrBytesColumnWriter =
                        if column_type == ColumnType::Bytes {
                            self.bytes_field_hash_map.read(addr)
                        } else {
                            self.str_field_hash_map.read(addr)
                        };
                    let cardinality = str_or_bytes_column_writer
                        .column_writer
                        .get_cardinality(num_docs);
                    let mut column_serializer = serializer.start_serialize_column_with_codec(
                        column_name,
                        column_type,
                        codec,
                    );
                    match str_or_bytes_column_writer.values {
                        StrOrBytesValues::Dictionary { dictionary_id } => {
                            serialize_bytes_or_str_column(
                                cardinality,
                                num_docs,
                                str_or_bytes_column_writer.sort_values_within_row,
                                &dictionaries[dictionary_id as usize],
                                str_or_bytes_column_writer.dictionary_operation_iterator(
                                    arena,
                                    old_to_new_row_ids,
                                    &mut symbol_byte_buffer,
                                ),
                                buffers,
                                &self.arena,
                                &mut column_serializer,
                            )?;
                        }
                        #[cfg(feature = "plain_codec")]
                        StrOrBytesValues::Plain {
                            value_bytes,
                            num_bytes,
                        } => {
                            serialize_plain_bytes_or_str_column(
                                cardinality,
                                num_docs,
                                str_or_bytes_column_writer.sort_values_within_row,
                                old_to_new_row_ids.is_some(),
                                &value_bytes,
                                num_bytes,
                                str_or_bytes_column_writer.plain_operation_iterator(
                                    arena,
                                    old_to_new_row_ids,
                                    &mut symbol_byte_buffer,
                                ),
                                buffers,
                                &self.arena,
                                &mut column_serializer,
                            )?;
                        }
                        #[cfg(not(feature = "plain_codec"))]
                        StrOrBytesValues::Plain { .. } => {
                            unreachable!(
                                "`set_str_column_codec` rejects the plain codec without the \
                                 `plain_codec` feature"
                            )
                        }
                    }
                    column_serializer.finalize()?;
                }
                ColumnType::F64 | ColumnType::I64 | ColumnType::U64 => {
                    let mut column_serializer =
                        serializer.start_serialize_column(column_name, column_type);
                    if self.generated_tie_breaker_columns.contains(column_name) {
                        crate::column::serialize_generated_tie_breaker_column(
                            num_docs,
                            &mut column_serializer,
                        )?;
                    } else {
                        let numerical_column_writer: NumericalColumnWriter =
                            self.numerical_field_hash_map.read(addr);
                        let cardinality = numerical_column_writer.cardinality(num_docs);
                        let numerical_type = column_type.numerical_type().unwrap();
                        serialize_numerical_column(
                            cardinality,
                            num_docs,
                            numerical_type,
                            numerical_column_writer.operation_iterator(
                                arena,
                                old_to_new_row_ids,
                                &mut symbol_byte_buffer,
                            ),
                            buffers,
                            &mut column_serializer,
                        )?;
                    }
                    column_serializer.finalize()?;
                }
                ColumnType::DateTime => {
                    let column_writer: ColumnWriter = self.datetime_field_hash_map.read(addr);
                    let cardinality = column_writer.get_cardinality(num_docs);
                    let mut column_serializer =
                        serializer.start_serialize_column(column_name, ColumnType::DateTime);
                    serialize_numerical_column(
                        cardinality,
                        num_docs,
                        NumericalType::I64,
                        column_writer.operation_iterator(
                            arena,
                            old_to_new_row_ids,
                            &mut symbol_byte_buffer,
                        ),
                        buffers,
                        &mut column_serializer,
                    )?;
                    column_serializer.finalize()?;
                }
            };
        }
        serializer.finalize(num_docs)?;
        Ok(())
    }
}

/// Returns the sort order of a numerical or datetime column, given its operations.
///
/// # Hidden contract
///
/// For this to make sense, all numerical value emitted have to be of the same type.
fn collect_numerical_sort_order(
    ops: impl Iterator<Item = ColumnOperation<NumericalValue>>,
    num_docs: RowId,
    reversed: bool,
) -> Vec<u32> {
    collect_sort_order_from_ops(
        ops,
        num_docs,
        reversed,
        |numerical_value| {
            Some(match numerical_value {
                NumericalValue::U64(val_u64) => val_u64.to_u64(),
                NumericalValue::I64(val_i64) => val_i64.to_u64(),
                NumericalValue::F64(val_f64) => val_f64.to_u64(),
            })
        },
        // None for missing values. Option<u64> sorts None < Some(_),
        // placing nulls before non-null values.
        None,
        |a, b| a.cmp(b),
    )
}

/// Shared sorting pattern for both numeric and Str/Bytes sort fields.
///
/// Iterates column operations, fills gaps for missing docs with `default_key`, converts each value
/// to a sort key via `value_to_key`, then sorts by the key using `cmp_keys`. Returns the doc ids
/// in sorted order.
fn collect_sort_order_from_ops<V, K: Clone>(
    ops: impl Iterator<Item = ColumnOperation<V>>,
    num_docs: RowId,
    reversed: bool,
    value_to_key: impl Fn(V) -> K,
    default_key: K,
    cmp_keys: impl Fn(&K, &K) -> std::cmp::Ordering,
) -> Vec<u32> {
    let mut doc_sort_keys: Vec<(K, RowId)> = Vec::with_capacity(num_docs as usize);
    let mut start_doc_check_fill: RowId = 0;
    let mut current_doc_opt: Option<RowId> = None;

    for op in ops {
        match op {
            ColumnOperation::NewDoc(doc) => {
                current_doc_opt = Some(doc);
            }
            ColumnOperation::Value(val) => {
                if let Some(current_doc) = current_doc_opt {
                    // Fill gaps since the last doc with the default key.
                    doc_sort_keys.extend(
                        (start_doc_check_fill..current_doc).map(|doc| (default_key.clone(), doc)),
                    );
                    start_doc_check_fill = current_doc + 1;
                    // For multivalued fields, only the first value is used.
                    current_doc_opt = None;

                    doc_sort_keys.push((value_to_key(val), current_doc));
                }
            }
        }
    }
    // Fill remaining docs at the tail.
    doc_sort_keys.extend((start_doc_check_fill..num_docs).map(|doc| (default_key.clone(), doc)));

    doc_sort_keys.sort_by(|(left_key, _), (right_key, _)| {
        let cmp = cmp_keys(left_key, right_key);
        if reversed { cmp.reverse() } else { cmp }
    });
    doc_sort_keys
        .into_iter()
        .map(|(_sort_key, doc)| doc)
        .collect()
}

// Serialize [Dictionary, Column, dictionary num bytes U32::LE]
// Column: [Column Index, Column Values, column index num bytes U32::LE]
#[expect(clippy::too_many_arguments)]
fn serialize_bytes_or_str_column(
    cardinality: Cardinality,
    num_docs: RowId,
    sort_values_within_row: bool,
    dictionary_builder: &DictionaryBuilder,
    operation_it: impl Iterator<Item = ColumnOperation<UnorderedId>>,
    buffers: &mut SpareBuffers,
    arena: &MemoryArena,
    wrt: impl io::Write,
) -> io::Result<()> {
    let SpareBuffers {
        value_index_builders,
        u64_values,
        ..
    } = buffers;
    let mut counting_writer = CountingWriter::wrap(wrt);
    let term_id_mapping: TermIdMapping =
        dictionary_builder.serialize(arena, &mut counting_writer)?;
    let dictionary_num_bytes: u32 = counting_writer.written_bytes() as u32;
    let mut wrt = counting_writer.finish();
    let operation_iterator = operation_it.map(|symbol: ColumnOperation<UnorderedId>| {
        // We map unordered ids to ordered ids.
        match symbol {
            ColumnOperation::Value(unordered_id) => {
                let ordered_id = term_id_mapping.to_ord(unordered_id);
                ColumnOperation::Value(ordered_id.0 as u64)
            }
            ColumnOperation::NewDoc(doc) => ColumnOperation::NewDoc(doc),
        }
    });
    send_to_serialize_column_mappable_to_u64(
        operation_iterator,
        cardinality,
        num_docs,
        sort_values_within_row,
        value_index_builders,
        u64_values,
        &mut wrt,
    )?;
    wrt.write_all(&dictionary_num_bytes.to_le_bytes()[..])?;
    Ok(())
}

fn invalid_input(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// The rows of a dictionary column that have a value.
struct NonNullRows<'a>(&'a [u32]);

impl Iterable<RowId> for NonNullRows<'_> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = RowId> + '_> {
        Box::new(
            self.0
                .iter()
                .enumerate()
                .filter(|(_, ord)| **ord != ColumnarWriter::NULL_ORDINAL)
                .map(|(row, _)| row as RowId),
        )
    }
}

/// The serialized-dictionary ordinal of the value of each row of a dictionary column that has
/// a value.
struct SerializedOrdinals<'a> {
    row_ordinals: &'a [u32],
    serialized_ord: &'a [u32],
}

impl Iterable<u64> for SerializedOrdinals<'_> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        Box::new(
            self.row_ordinals
                .iter()
                .filter(|ord| **ord != ColumnarWriter::NULL_ORDINAL)
                .map(|ord| self.serialized_ord[*ord as usize] as u64),
        )
    }
}

// Serializes a column recorded with `record_dictionary_column` in the layout of
// `serialize_bytes_or_str_column`.
fn serialize_dictionary_column(
    column: &DictionaryColumn,
    num_rows: RowId,
    wrt: impl io::Write,
) -> io::Result<()> {
    const UNREFERENCED: u32 = ColumnarWriter::NULL_ORDINAL;
    // Maps each dictionary ordinal to the ordinal of its value in the serialized dictionary,
    // which holds only the values some row refers to.
    let mut serialized_ord: Vec<u32> = vec![UNREFERENCED; column.value_ends.len()];
    let mut num_non_null_rows: usize = 0;
    for &ord in &column.row_ordinals {
        if ord != ColumnarWriter::NULL_ORDINAL {
            serialized_ord[ord as usize] = 0;
            num_non_null_rows += 1;
        }
    }
    let mut counting_writer = CountingWriter::wrap(wrt);
    let mut sstable_builder = sstable::VoidSSTable::writer(&mut counting_writer);
    let mut next_ord: u32 = 0;
    for (ord, slot) in serialized_ord.iter_mut().enumerate() {
        if *slot != UNREFERENCED {
            sstable_builder.insert(column.value(ord), &())?;
            *slot = next_ord;
            next_ord += 1;
        }
    }
    sstable_builder.finish()?;
    let dictionary_num_bytes: u32 = counting_writer.written_bytes() as u32;
    let mut wrt = counting_writer.finish();
    let column_index = if num_non_null_rows == num_rows as usize {
        SerializableColumnIndex::Full
    } else {
        SerializableColumnIndex::Optional(SerializableOptionalIndex {
            non_null_row_ids: Box::new(NonNullRows(&column.row_ordinals)),
            num_rows,
        })
    };
    let values = SerializedOrdinals {
        row_ordinals: &column.row_ordinals,
        serialized_ord: &serialized_ord,
    };
    crate::column::serialize_column_mappable_to_u64(column_index, &values, &mut wrt)?;
    wrt.write_all(&dictionary_num_bytes.to_le_bytes()[..])?;
    Ok(())
}

/// Returns the bytes of the plain value `span`.
///
/// Precondition: `all_value_bytes` holds all of the value bytes of the column of `span`.
fn plain_value_bytes(all_value_bytes: &[u8], span: PlainValueSpan) -> &[u8] {
    let start = span.start as usize;
    &all_value_bytes[start..start + span.len as usize]
}

/// Serializes a plain-encoded `Str` or `Bytes` column with the `PlainColumnSerializer`.
///
/// `value_bytes` holds the `num_bytes` bytes of the values, in record order. If
/// `sort_values_within_row` is set, the values of a row are sorted by bytes.
///
/// Without doc remapping and without sorting, the values are streamed from the arena. Otherwise,
/// the value bytes are first copied in a buffer for random access.
#[cfg(feature = "plain_codec")]
#[expect(clippy::too_many_arguments)]
fn serialize_plain_bytes_or_str_column(
    cardinality: Cardinality,
    num_docs: RowId,
    sort_values_within_row: bool,
    is_remapped: bool,
    value_bytes: &ExpUnrolledLinkedList,
    num_bytes: u64,
    operation_it: impl Iterator<Item = ColumnOperation<PlainValueSpan>>,
    buffers: &mut SpareBuffers,
    arena: &MemoryArena,
    wrt: impl io::Write,
) -> io::Result<()> {
    let SpareBuffers {
        value_index_builders,
        plain_value_spans,
        ..
    } = buffers;
    plain_value_spans.clear();
    let column_index = build_serializable_column_index(
        operation_it,
        cardinality,
        num_docs,
        value_index_builders,
        plain_value_spans,
    );
    let mut plain_serializer = crate::column::PlainColumnSerializer::new(wrt);
    let multivalued_index_opt = match &column_index {
        SerializableColumnIndex::Multivalued(multivalued_index) if sort_values_within_row => {
            Some(multivalued_index)
        }
        _ => None,
    };
    if !is_remapped && multivalued_index_opt.is_none() {
        // The spans are contiguous and in record order: the values are streamed.
        let mut value_chunks = value_bytes.iter_chunks(arena);
        let mut num_bytes_read: u64 = 0;
        for span in plain_value_spans.iter() {
            debug_assert_eq!(span.start, num_bytes_read);
            let len = span.len as usize;
            plain_serializer.add_value_with(len, |block_bytes| {
                value_chunks.read_exact_into(len, block_bytes)
            })?;
            num_bytes_read += span.len as u64;
        }
        debug_assert_eq!(num_bytes_read, num_bytes);
        return plain_serializer.finish(column_index);
    }
    let mut all_value_bytes: Vec<u8> = Vec::with_capacity(num_bytes as usize);
    value_bytes.read_to_end(arena, &mut all_value_bytes);
    if let Some(multivalued_index) = multivalued_index_opt {
        let mut start_index: usize = 0;
        for end_index in multivalued_index.start_offsets.boxed_iter() {
            let end_index = end_index as usize;
            plain_value_spans[start_index..end_index].sort_unstable_by(|left, right| {
                plain_value_bytes(&all_value_bytes, *left)
                    .cmp(plain_value_bytes(&all_value_bytes, *right))
            });
            start_index = end_index;
        }
    }
    for span in plain_value_spans.iter() {
        plain_serializer.add_value(plain_value_bytes(&all_value_bytes, *span))?;
    }
    plain_serializer.finish(column_index)
}

fn serialize_numerical_column(
    cardinality: Cardinality,
    num_docs: RowId,
    numerical_type: NumericalType,
    op_iterator: impl Iterator<Item = ColumnOperation<NumericalValue>>,
    buffers: &mut SpareBuffers,
    wrt: &mut impl io::Write,
) -> io::Result<()> {
    let SpareBuffers {
        value_index_builders,
        u64_values,
        ..
    } = buffers;
    match numerical_type {
        NumericalType::I64 => {
            send_to_serialize_column_mappable_to_u64(
                coerce_numerical_symbol::<i64>(op_iterator),
                cardinality,
                num_docs,
                false,
                value_index_builders,
                u64_values,
                wrt,
            )?;
        }
        NumericalType::U64 => {
            send_to_serialize_column_mappable_to_u64(
                coerce_numerical_symbol::<u64>(op_iterator),
                cardinality,
                num_docs,
                false,
                value_index_builders,
                u64_values,
                wrt,
            )?;
        }
        NumericalType::F64 => {
            send_to_serialize_column_mappable_to_u64(
                coerce_numerical_symbol::<f64>(op_iterator),
                cardinality,
                num_docs,
                false,
                value_index_builders,
                u64_values,
                wrt,
            )?;
        }
    };
    Ok(())
}

fn serialize_bool_column(
    cardinality: Cardinality,
    num_docs: RowId,
    column_operations_it: impl Iterator<Item = ColumnOperation<bool>>,
    buffers: &mut SpareBuffers,
    wrt: &mut impl io::Write,
) -> io::Result<()> {
    let SpareBuffers {
        value_index_builders,
        u64_values,
        ..
    } = buffers;
    send_to_serialize_column_mappable_to_u64(
        column_operations_it.map(|bool_column_operation| match bool_column_operation {
            ColumnOperation::NewDoc(doc) => ColumnOperation::NewDoc(doc),
            ColumnOperation::Value(bool_val) => ColumnOperation::Value(bool_val.to_u64()),
        }),
        cardinality,
        num_docs,
        false,
        value_index_builders,
        u64_values,
        wrt,
    )?;
    Ok(())
}

fn serialize_ip_addr_column(
    cardinality: Cardinality,
    num_docs: RowId,
    column_operations_it: impl Iterator<Item = ColumnOperation<Ipv6Addr>>,
    buffers: &mut SpareBuffers,
    wrt: &mut impl io::Write,
) -> io::Result<()> {
    let SpareBuffers {
        value_index_builders,
        ip_addr_values,
        ..
    } = buffers;
    send_to_serialize_column_mappable_to_u128(
        column_operations_it,
        cardinality,
        num_docs,
        value_index_builders,
        ip_addr_values,
        wrt,
    )?;
    Ok(())
}

fn send_to_serialize_column_mappable_to_u128<
    T: Copy + Ord + std::fmt::Debug + Send + Sync + MonotonicallyMappableToU128 + PartialOrd,
>(
    op_iterator: impl Iterator<Item = ColumnOperation<T>>,
    cardinality: Cardinality,
    num_rows: RowId,
    value_index_builders: &mut PreallocatedIndexBuilders,
    values: &mut Vec<T>,
    mut wrt: impl io::Write,
) -> io::Result<()> {
    values.clear();
    let serializable_column_index = build_serializable_column_index(
        op_iterator,
        cardinality,
        num_rows,
        value_index_builders,
        values,
    );
    crate::column::serialize_column_mappable_to_u128(
        serializable_column_index,
        &&values[..],
        &mut wrt,
    )?;
    Ok(())
}

fn send_to_serialize_column_mappable_to_u64(
    op_iterator: impl Iterator<Item = ColumnOperation<u64>>,
    cardinality: Cardinality,
    num_rows: RowId,
    sort_values_within_row: bool,
    value_index_builders: &mut PreallocatedIndexBuilders,
    values: &mut Vec<u64>,
    mut wrt: impl io::Write,
) -> io::Result<()> {
    values.clear();
    let serializable_column_index = build_serializable_column_index(
        op_iterator,
        cardinality,
        num_rows,
        value_index_builders,
        values,
    );
    if sort_values_within_row
        && let SerializableColumnIndex::Multivalued(multivalued_index) = &serializable_column_index
    {
        sort_values_within_row_in_place(multivalued_index.start_offsets.boxed_iter(), values);
    }
    crate::column::serialize_column_mappable_to_u64(
        serializable_column_index,
        &&values[..],
        &mut wrt,
    )?;
    Ok(())
}

/// Consumes the operations: values are appended to `values`, and the returned column index maps
/// rows to them.
///
/// Contract: `cardinality` is the cardinality of the column described by `op_iterator`.
fn build_serializable_column_index<'a, T: Ord>(
    op_iterator: impl Iterator<Item = ColumnOperation<T>>,
    cardinality: Cardinality,
    num_rows: RowId,
    value_index_builders: &'a mut PreallocatedIndexBuilders,
    values: &mut Vec<T>,
) -> SerializableColumnIndex<'a> {
    match cardinality {
        Cardinality::Full => {
            consume_operation_iterator(
                op_iterator,
                value_index_builders.borrow_required_index_builder(),
                values,
            );
            SerializableColumnIndex::Full
        }
        Cardinality::Optional => {
            let optional_index_builder = value_index_builders.borrow_optional_index_builder();
            consume_operation_iterator(op_iterator, optional_index_builder, values);
            let optional_index = optional_index_builder.finish(num_rows);
            SerializableColumnIndex::Optional(SerializableOptionalIndex {
                non_null_row_ids: Box::new(optional_index),
                num_rows,
            })
        }
        Cardinality::Multivalued => {
            let multivalued_index_builder = value_index_builders.borrow_multivalued_index_builder();
            consume_operation_iterator(op_iterator, multivalued_index_builder, values);
            SerializableColumnIndex::Multivalued(multivalued_index_builder.finish(num_rows))
        }
    }
}

fn sort_values_within_row_in_place(
    multivalued_index: impl Iterator<Item = RowId>,
    values: &mut [u64],
) {
    let mut start_index: usize = 0;
    for end_index in multivalued_index {
        let end_index = end_index as usize;
        values[start_index..end_index].sort_unstable();
        start_index = end_index;
    }
}

fn coerce_numerical_symbol<T>(
    operation_iterator: impl Iterator<Item = ColumnOperation<NumericalValue>>,
) -> impl Iterator<Item = ColumnOperation<u64>>
where T: Coerce + MonotonicallyMappableToU64 {
    operation_iterator.map(|symbol| match symbol {
        ColumnOperation::NewDoc(doc) => ColumnOperation::NewDoc(doc),
        ColumnOperation::Value(numerical_value) => {
            ColumnOperation::Value(T::coerce(numerical_value).to_u64())
        }
    })
}

fn consume_operation_iterator<T: Ord, TIndexBuilder: IndexBuilder>(
    operation_iterator: impl Iterator<Item = ColumnOperation<T>>,
    index_builder: &mut TIndexBuilder,
    values: &mut Vec<T>,
) {
    for symbol in operation_iterator {
        match symbol {
            ColumnOperation::NewDoc(doc) => {
                index_builder.record_row(doc);
            }
            ColumnOperation::Value(value) => {
                index_builder.record_value();
                values.push(value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use stacker::MemoryArena;

    use crate::columnar::writer::column_operation::ColumnOperation;
    use crate::{Cardinality, NumericalValue};

    #[test]
    fn test_values_are_gathered_in_one_allocation_of_the_largest_column() {
        let mut writer = crate::ColumnarWriter::default();
        for row in 0..1_000u32 {
            writer.record_bool(row, "flag", row % 2 == 0);
            for value in 0..3u64 {
                writer.record_numerical(row, "numbers", value);
            }
            writer.record_str(row, "word", if row % 3 == 0 { "a" } else { "b" });
        }
        writer.record_str(1_000, "word", "c");
        assert_eq!(writer.most_values_in_a_column(), 3_000);
        let mut out = Vec::new();
        writer.serialize(1_001, None, &mut out).unwrap();
        assert_eq!(writer.buffers.u64_values.capacity(), 3_000);
        let reader = crate::ColumnarReader::open(out).unwrap();
        assert_eq!(reader.num_docs(), 1_001);
        assert_eq!(reader.num_columns(), 3);
    }

    #[test]
    fn test_column_writer_required_simple() {
        let mut arena = MemoryArena::default();
        let mut column_writer = super::ColumnWriter::default();
        column_writer.record(0u32, NumericalValue::from(14i64), &mut arena);
        column_writer.record(1u32, NumericalValue::from(15i64), &mut arena);
        column_writer.record(2u32, NumericalValue::from(-16i64), &mut arena);
        assert_eq!(column_writer.get_cardinality(3), Cardinality::Full);
        let mut buffer = Vec::new();
        let symbols: Vec<ColumnOperation<NumericalValue>> = column_writer
            .operation_iterator(&arena, None, &mut buffer)
            .collect();
        assert_eq!(symbols.len(), 6);
        assert!(matches!(symbols[0], ColumnOperation::NewDoc(0u32)));
        assert!(matches!(
            symbols[1],
            ColumnOperation::Value(NumericalValue::I64(14i64))
        ));
        assert!(matches!(symbols[2], ColumnOperation::NewDoc(1u32)));
        assert!(matches!(
            symbols[3],
            ColumnOperation::Value(NumericalValue::I64(15i64))
        ));
        assert!(matches!(symbols[4], ColumnOperation::NewDoc(2u32)));
        assert!(matches!(
            symbols[5],
            ColumnOperation::Value(NumericalValue::I64(-16i64))
        ));
    }

    #[test]
    fn test_column_writer_optional_cardinality_missing_first() {
        let mut arena = MemoryArena::default();
        let mut column_writer = super::ColumnWriter::default();
        column_writer.record(1u32, NumericalValue::from(15i64), &mut arena);
        column_writer.record(2u32, NumericalValue::from(-16i64), &mut arena);
        assert_eq!(column_writer.get_cardinality(3), Cardinality::Optional);
        let mut buffer = Vec::new();
        let symbols: Vec<ColumnOperation<NumericalValue>> = column_writer
            .operation_iterator(&arena, None, &mut buffer)
            .collect();
        assert_eq!(symbols.len(), 4);
        assert!(matches!(symbols[0], ColumnOperation::NewDoc(1u32)));
        assert!(matches!(
            symbols[1],
            ColumnOperation::Value(NumericalValue::I64(15i64))
        ));
        assert!(matches!(symbols[2], ColumnOperation::NewDoc(2u32)));
        assert!(matches!(
            symbols[3],
            ColumnOperation::Value(NumericalValue::I64(-16i64))
        ));
    }

    #[test]
    fn test_column_writer_optional_cardinality_missing_last() {
        let mut arena = MemoryArena::default();
        let mut column_writer = super::ColumnWriter::default();
        column_writer.record(0u32, NumericalValue::from(15i64), &mut arena);
        assert_eq!(column_writer.get_cardinality(2), Cardinality::Optional);
        let mut buffer = Vec::new();
        let symbols: Vec<ColumnOperation<NumericalValue>> = column_writer
            .operation_iterator(&arena, None, &mut buffer)
            .collect();
        assert_eq!(symbols.len(), 2);
        assert!(matches!(symbols[0], ColumnOperation::NewDoc(0u32)));
        assert!(matches!(
            symbols[1],
            ColumnOperation::Value(NumericalValue::I64(15i64))
        ));
    }

    #[test]
    fn test_column_writer_multivalued() {
        let mut arena = MemoryArena::default();
        let mut column_writer = super::ColumnWriter::default();
        column_writer.record(0u32, NumericalValue::from(16i64), &mut arena);
        column_writer.record(0u32, NumericalValue::from(17i64), &mut arena);
        assert_eq!(column_writer.get_cardinality(1), Cardinality::Multivalued);
        let mut buffer = Vec::new();
        let symbols: Vec<ColumnOperation<NumericalValue>> = column_writer
            .operation_iterator(&arena, None, &mut buffer)
            .collect();
        assert_eq!(symbols.len(), 3);
        assert!(matches!(symbols[0], ColumnOperation::NewDoc(0u32)));
        assert!(matches!(
            symbols[1],
            ColumnOperation::Value(NumericalValue::I64(16i64))
        ));
        assert!(matches!(
            symbols[2],
            ColumnOperation::Value(NumericalValue::I64(17i64))
        ));
    }

    #[cfg(feature = "plain_codec")]
    mod plain {
        use crate::{
            ColumnType, ColumnarReader, DynamicColumn, PlainBytesColumn, RowId, StrColumnCodec,
        };

        fn serialize_and_open(
            columnar_writer: &mut crate::ColumnarWriter,
            num_docs: RowId,
            old_to_new_row_ids: Option<&[RowId]>,
        ) -> ColumnarReader {
            let mut buffer: Vec<u8> = Vec::new();
            columnar_writer
                .serialize(num_docs, old_to_new_row_ids, &mut buffer)
                .unwrap();
            ColumnarReader::open(buffer).unwrap()
        }

        fn open_single_column(columnar: &ColumnarReader, column_name: &str) -> DynamicColumn {
            let handles = columnar.read_columns(column_name).unwrap();
            assert_eq!(handles.len(), 1);
            handles[0].open().unwrap()
        }

        fn values_per_doc(column: &PlainBytesColumn, num_docs: u32) -> Vec<Vec<Vec<u8>>> {
            let mut reader = column.reader();
            let mut values_per_doc: Vec<Vec<Vec<u8>>> = Vec::with_capacity(num_docs as usize);
            for doc in 0..num_docs {
                let mut doc_values: Vec<Vec<u8>> = Vec::new();
                reader
                    .for_each_value(doc, |value| doc_values.push(value.to_vec()))
                    .unwrap();
                values_per_doc.push(doc_values);
            }
            values_per_doc
        }

        fn to_bytes(values_per_doc: &[&[&str]]) -> Vec<Vec<Vec<u8>>> {
            values_per_doc
                .iter()
                .map(|doc_values| {
                    doc_values
                        .iter()
                        .map(|value| value.as_bytes().to_vec())
                        .collect()
                })
                .collect()
        }

        #[test]
        fn test_plain_str_column() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("text", ColumnType::Str, StrColumnCodec::Plain);
            columnar_writer.record_str(0, "text", "hello");
            columnar_writer.record_str(0, "text", "world");
            columnar_writer.record_str(2, "text", "hello");
            columnar_writer.record_str(3, "text", "");
            let columnar = serialize_and_open(&mut columnar_writer, 4, None);
            let DynamicColumn::PlainStr(plain_str_column) = open_single_column(&columnar, "text")
            else {
                panic!("expected a plain str column");
            };
            let plain_bytes_column = PlainBytesColumn::from(plain_str_column);
            assert_eq!(plain_bytes_column.num_values(), 4);
            assert_eq!(
                values_per_doc(&plain_bytes_column, 4),
                to_bytes(&[&["hello", "world"], &[], &["hello"], &[""]])
            );
        }

        #[test]
        fn test_plain_bytes_column_optional() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("bytes", ColumnType::Bytes, StrColumnCodec::Plain);
            columnar_writer.record_bytes(1, "bytes", b"b");
            columnar_writer.record_bytes(2, "bytes", b"a");
            let columnar = serialize_and_open(&mut columnar_writer, 3, None);
            let DynamicColumn::PlainBytes(plain_bytes_column) =
                open_single_column(&columnar, "bytes")
            else {
                panic!("expected a plain bytes column");
            };
            assert_eq!(
                plain_bytes_column.get_cardinality(),
                crate::Cardinality::Optional
            );
            assert_eq!(
                values_per_doc(&plain_bytes_column, 3),
                to_bytes(&[&[], &["b"], &["a"]])
            );
        }

        #[test]
        fn test_plain_column_with_doc_remapping() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("text", ColumnType::Str, StrColumnCodec::Plain);
            columnar_writer.record_str(0, "text", "doc0");
            columnar_writer.record_str(1, "text", "doc1");
            columnar_writer.record_str(2, "text", "doc2");
            let old_to_new_row_ids: Vec<RowId> = vec![2, 0, 1];
            let columnar = serialize_and_open(&mut columnar_writer, 3, Some(&old_to_new_row_ids));
            let DynamicColumn::PlainStr(plain_str_column) = open_single_column(&columnar, "text")
            else {
                panic!("expected a plain str column");
            };
            assert_eq!(
                values_per_doc(&PlainBytesColumn::from(plain_str_column), 3),
                to_bytes(&[&["doc1"], &["doc2"], &["doc0"]])
            );
        }

        #[test]
        fn test_plain_column_sort_values_within_row() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.record_column_type("text", ColumnType::Str, true);
            columnar_writer.set_str_column_codec("text", ColumnType::Str, StrColumnCodec::Plain);
            for value in ["c", "a", "b"] {
                columnar_writer.record_str(0, "text", value);
            }
            columnar_writer.record_str(1, "text", "z");
            columnar_writer.record_str(1, "text", "y");
            let columnar = serialize_and_open(&mut columnar_writer, 2, None);
            let DynamicColumn::PlainStr(plain_str_column) = open_single_column(&columnar, "text")
            else {
                panic!("expected a plain str column");
            };
            assert_eq!(
                values_per_doc(&PlainBytesColumn::from(plain_str_column), 2),
                to_bytes(&[&["a", "b", "c"], &["y", "z"]])
            );
        }

        #[test]
        fn test_plain_column_key_order() {
            // The key code of a plain bytes column (0x13) is greater than the key code of a
            // dictionary str column (0x04), although `Bytes < Str`.
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("field", ColumnType::Bytes, StrColumnCodec::Plain);
            columnar_writer.record_bytes(0, "field", b"bytes");
            columnar_writer.record_str(0, "field", "str");
            columnar_writer.record_numerical(0, "field", 1u64);
            let columnar = serialize_and_open(&mut columnar_writer, 1, None);
            let mut codecs: Vec<(ColumnType, Option<StrColumnCodec>)> = columnar
                .read_columns("field")
                .unwrap()
                .iter()
                .map(|handle| (handle.column_type(), handle.str_codec()))
                .collect();
            codecs.sort_by_key(|(column_type, _)| *column_type);
            assert_eq!(
                codecs,
                vec![
                    (ColumnType::I64, None),
                    (ColumnType::Bytes, Some(StrColumnCodec::Plain)),
                    (ColumnType::Str, Some(StrColumnCodec::Dictionary)),
                ]
            );
        }

        #[test]
        fn test_plain_column_large_values() {
            // Larger than a memory arena page (1 MiB) and than an `ExpUnrolledLinkedList` block.
            let large_value: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("bytes", ColumnType::Bytes, StrColumnCodec::Plain);
            columnar_writer.record_bytes(0, "bytes", b"small");
            columnar_writer.record_bytes(1, "bytes", &large_value);
            columnar_writer.record_bytes(1, "bytes", b"");
            columnar_writer.record_bytes(2, "bytes", b"small2");
            let columnar = serialize_and_open(&mut columnar_writer, 3, None);
            let DynamicColumn::PlainBytes(plain_bytes_column) =
                open_single_column(&columnar, "bytes")
            else {
                panic!("expected a plain bytes column");
            };
            assert_eq!(
                values_per_doc(&plain_bytes_column, 3),
                vec![
                    vec![b"small".to_vec()],
                    vec![large_value, Vec::new()],
                    vec![b"small2".to_vec()],
                ]
            );
        }

        #[test]
        fn test_plain_column_values_are_not_deduplicated() {
            let value: Vec<u8> = vec![b'x'; 1_000];
            let num_docs: u32 = 3_000;
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("bytes", ColumnType::Bytes, StrColumnCodec::Plain);
            for doc in 0..num_docs {
                columnar_writer.record_bytes(doc, "bytes", &value);
            }
            // Each value is stored in the memory arena.
            assert!(columnar_writer.mem_usage() >= num_docs as usize * value.len());
            let columnar = serialize_and_open(&mut columnar_writer, num_docs, None);
            let DynamicColumn::PlainBytes(plain_bytes_column) =
                open_single_column(&columnar, "bytes")
            else {
                panic!("expected a plain bytes column");
            };
            assert_eq!(plain_bytes_column.num_values(), num_docs);
            assert_eq!(
                values_per_doc(&plain_bytes_column, num_docs),
                vec![vec![value]; num_docs as usize]
            );
        }

        #[test]
        fn test_plain_columns_interleaved() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("left", ColumnType::Str, StrColumnCodec::Plain);
            columnar_writer.set_str_column_codec("right", ColumnType::Str, StrColumnCodec::Plain);
            for doc in 0..100u32 {
                columnar_writer.record_str(doc, "left", &format!("left{doc}"));
                columnar_writer.record_str(doc, "right", &format!("right{doc}"));
            }
            let columnar = serialize_and_open(&mut columnar_writer, 100, None);
            for column_name in ["left", "right"] {
                let DynamicColumn::PlainStr(plain_str_column) =
                    open_single_column(&columnar, column_name)
                else {
                    panic!("expected a plain str column");
                };
                let expected: Vec<Vec<Vec<u8>>> = (0..100u32)
                    .map(|doc| vec![format!("{column_name}{doc}").into_bytes()])
                    .collect();
                assert_eq!(
                    values_per_doc(&PlainBytesColumn::from(plain_str_column), 100),
                    expected
                );
            }
        }

        #[test]
        fn test_plain_column_sort_order() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("text", ColumnType::Str, StrColumnCodec::Plain);
            columnar_writer.record_str(0, "text", "b");
            columnar_writer.record_str(2, "text", "a");
            columnar_writer.record_str(3, "text", "c");
            // Only the first value of a doc is used.
            columnar_writer.record_str(3, "text", "0");
            assert_eq!(
                columnar_writer.sort_order("text", 4, false),
                vec![1, 2, 0, 3]
            );
            assert_eq!(
                columnar_writer.sort_order("text", 4, true),
                vec![3, 0, 2, 1]
            );
        }

        #[test]
        fn test_set_str_column_codec_switch_before_values() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.record_column_type("text", ColumnType::Str, true);
            columnar_writer.set_str_column_codec("text", ColumnType::Str, StrColumnCodec::Plain);
            columnar_writer.set_str_column_codec("text", ColumnType::Str, StrColumnCodec::Plain);
            columnar_writer.record_str(0, "text", "b");
            columnar_writer.record_str(0, "text", "a");
            let columnar = serialize_and_open(&mut columnar_writer, 1, None);
            let DynamicColumn::PlainStr(plain_str_column) = open_single_column(&columnar, "text")
            else {
                panic!("expected a plain str column");
            };
            // `sort_values_within_row` is kept when the codec changes.
            assert_eq!(
                values_per_doc(&PlainBytesColumn::from(plain_str_column), 1),
                to_bytes(&[&["a", "b"]])
            );
        }

        #[test]
        #[should_panic(expected = "the codec of a column must be set before values are recorded")]
        fn test_set_str_column_codec_after_values_panics() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.record_str(0, "text", "a");
            columnar_writer.set_str_column_codec("text", ColumnType::Str, StrColumnCodec::Plain);
        }

        #[test]
        #[should_panic(expected = "a codec can only be set on str and bytes columns")]
        fn test_set_str_column_codec_numerical_panics() {
            let mut columnar_writer = crate::ColumnarWriter::default();
            columnar_writer.set_str_column_codec("num", ColumnType::U64, StrColumnCodec::Plain);
        }
    }
}
