//! Immediate serialization from replayable sources. No row operations are recorded.
//!
//! Every column written here is dictionary encoded or numerical: the plain codec
//! (`StrColumnCodec::Plain`) is never written, so the columnar is never marked as holding plain
//! columns. A plain-encoded column given as a source is refused.
use std::io::{self, Write};
use std::net::Ipv6Addr;

use common::CountingWriter;

use super::serializer::ColumnarSerializer;
use crate::column_index::{
    SerializableColumnIndex, SerializableMultivalueIndex, SerializableOptionalIndex,
};
use crate::iterable::Iterable;
use crate::{
    BytesColumn, ColumnIndex, ColumnType, ColumnValues, DateTime, DynamicColumn,
    HasAssociatedColumnType, MonotonicallyMappableToU64, MonotonicallyMappableToU128, RowId,
};

/// A borrowed dictionary of already converted values. String and byte dictionaries must
/// be strictly increasing in byte order. Numeric dictionaries need not be sorted or unique.
#[derive(Clone, Copy, Debug)]
pub enum DictionaryValues<'a> {
    Bool(&'a [bool]),
    I64(&'a [i64]),
    U64(&'a [u64]),
    F64(&'a [f64]),
    DateTime(&'a [DateTime]),
    IpAddr(&'a [Ipv6Addr]),
    Str(&'a [&'a str]),
    Bytes(&'a [&'a [u8]]),
}

impl<'a> DictionaryValues<'a> {
    fn len(self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::DateTime(v) => v.len(),
            Self::IpAddr(v) => v.len(),
            Self::Str(v) => v.len(),
            Self::Bytes(v) => v.len(),
        }
    }
    fn bytes(self, ord: usize) -> &'a [u8] {
        match self {
            Self::Str(v) => v[ord].as_bytes(),
            Self::Bytes(v) => v[ord],
            _ => unreachable!(),
        }
    }
}

pub(crate) fn invalid(_precondition: &'static str) -> io::Error {
    // Keep rejected-input errors allocation-free, including when the budget is exhausted.
    // The precondition at each call site documents which public contract was violated.
    io::ErrorKind::InvalidInput.into()
}

/// Adapt a repeatable iterator factory without collecting its results.
pub(crate) struct Replay<F, I>(F, std::marker::PhantomData<I>);
fn replay<F: Fn() -> I, I>(factory: F) -> Replay<F, I> {
    Replay(factory, std::marker::PhantomData)
}
impl<T, I: Iterator<Item = T>, F: Fn() -> I> Iterable<T> for Replay<F, I> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = T> + '_> {
        Box::new((self.0)())
    }
}

impl<W: Write> ColumnarSerializer<W> {
    /// The null key shared with `ColumnarWriter::NULL_ORDINAL`.
    pub const NULL_ORDINAL: u32 = u32::MAX;

    /// Write a typed column immediately using the ordinary writer's codec selection.
    /// `values` and every index source must return the same sequence on every replay.
    /// Optional row IDs must be strictly increasing, in range, and match the number of values.
    /// Multivalued offsets start at zero, are strictly increasing, and include the final
    /// value count; there is one interval per nonempty row.
    pub fn write_u64_column<T: MonotonicallyMappableToU64 + HasAssociatedColumnType>(
        &mut self,
        name: &str,
        index: SerializableColumnIndex<'_>,
        values: &dyn Iterable<T>,
    ) -> io::Result<()> {
        self.write_u64_typed(name, T::column_type(), index, values)
    }

    fn write_u64_typed<T: MonotonicallyMappableToU64>(
        &mut self,
        name: &str,
        ty: ColumnType,
        index: SerializableColumnIndex<'_>,
        values: &dyn Iterable<T>,
    ) -> io::Result<()> {
        let _validation = self.reserve_validation()?;
        let _validation_scope = _validation.enter();
        if matches!(ty, ColumnType::Str | ColumnType::Bytes | ColumnType::IpAddr) {
            return Err(invalid("associated type is not u64-mapped"));
        }
        self.check_order(name, ty)?;
        let count = validate_index(&index, values.boxed_iter().count())?;
        self.check_num_rows(index_num_rows(&index, count))?;
        let index = canonical_index(index, count);
        let _scratch = self.reserve_column(count)?;
        let _scope = _scratch.enter();
        let mut output = self.start_serialize_column(name.as_bytes(), ty);
        crate::column::serialize_column_mappable_to_u64(index, values, &mut output)?;
        output.finalize()
    }

    /// Write a replayable IP column without staging its expanded values.
    /// The compact-space codec retains only a distinct-value compression table.
    pub fn write_u128_column<T: MonotonicallyMappableToU128 + HasAssociatedColumnType>(
        &mut self,
        name: &str,
        index: SerializableColumnIndex<'_>,
        values: &dyn Iterable<T>,
    ) -> io::Result<()> {
        let _validation = self.reserve_validation()?;
        let _validation_scope = _validation.enter();
        if T::column_type() != ColumnType::IpAddr {
            return Err(invalid("associated type is not u128-mapped"));
        }
        self.check_order(name, T::column_type())?;
        let count = validate_index(&index, values.boxed_iter().count())?;
        self.check_num_rows(index_num_rows(&index, count))?;
        let index = canonical_index(index, count);
        let _scratch = self.reserve_column(count)?;
        let _scope = _scratch.enter();
        let scratch = self.scratch.clone();
        let mut output = self.start_serialize_column(name.as_bytes(), T::column_type());
        let index_len = crate::column_index::serialize_column_index(index, &mut output)?;
        crate::column_values::serialize_column_values_u128_with_budget(
            values,
            scratch,
            &mut output,
        )?;
        output.write_all(&index_len.to_le_bytes())?;
        output.finalize()
    }

    /// Write at most one dictionary value per row. Keys must contain exactly `num_rows`
    /// entries, each either a dictionary ordinal or `NULL_ORDINAL`. Unused string/byte
    /// entries are omitted, matching `ColumnarWriter`. No source values are hashed or
    /// converted per row and no row buffer is retained on return.
    pub fn write_dictionary_column(
        &mut self,
        name: &str,
        values: DictionaryValues<'_>,
        ordinals: &dyn Iterable<u32>,
        num_rows: RowId,
    ) -> io::Result<()> {
        let _validation = self.reserve_validation()?;
        let _validation_scope = _validation.enter();
        self.check_num_rows(num_rows)?;
        if values.len() >= Self::NULL_ORDINAL as usize {
            return Err(invalid("dictionary has too many entries"));
        }
        let mut rows = 0u64;
        let mut non_null = 0usize;
        for ord in ordinals.boxed_iter() {
            rows += 1;
            if rows > num_rows as u64 {
                return Err(invalid("dictionary key count exceeds num_rows"));
            }
            if ord != Self::NULL_ORDINAL {
                if ord as usize >= values.len() {
                    return Err(invalid("dictionary ordinal out of range"));
                }
                non_null += 1;
            }
        }
        if rows != num_rows as u64 {
            return Err(invalid("dictionary key count differs from num_rows"));
        }
        let index = if non_null == num_rows as usize {
            SerializableColumnIndex::Full
        } else {
            SerializableColumnIndex::Optional(SerializableOptionalIndex {
                num_rows,
                non_null_row_ids: Box::new(replay(|| {
                    ordinals
                        .boxed_iter()
                        .enumerate()
                        .filter_map(|(row, ord)| (ord != Self::NULL_ORDINAL).then_some(row as u32))
                })),
            })
        };
        macro_rules! numeric {
            ($dict:expr, $method:ident) => {{
                let dict = $dict;
                let vals = replay(|| {
                    ordinals
                        .boxed_iter()
                        .filter(|&ord| ord != Self::NULL_ORDINAL)
                        .map(|ord| dict[ord as usize])
                });
                self.$method(name, index, &vals)
            }};
        }
        match values {
            DictionaryValues::Bool(v) => numeric!(v, write_u64_column),
            DictionaryValues::I64(v) => numeric!(v, write_u64_column),
            DictionaryValues::U64(v) => numeric!(v, write_u64_column),
            DictionaryValues::F64(v) => numeric!(v, write_u64_column),
            DictionaryValues::DateTime(v) => numeric!(v, write_u64_column),
            DictionaryValues::IpAddr(v) => numeric!(v, write_u128_column),
            DictionaryValues::Str(_) | DictionaryValues::Bytes(_) => {
                let ty = if matches!(values, DictionaryValues::Str(_)) {
                    ColumnType::Str
                } else {
                    ColumnType::Bytes
                };
                for ord in 1..values.len() {
                    if values.bytes(ord - 1) >= values.bytes(ord) {
                        return Err(invalid("dictionary must be sorted and unique"));
                    }
                }
                let _validation = self.reserve_validation()?;
                let _validation_scope = _validation.enter();
                self.check_order(name, ty)?;
                let dictionary_bytes = (0..values.len()).try_fold(0usize, |sum, i| {
                    crate::scratch::checked_bound(sum, values.bytes(i).len(), 1)
                })?;
                let max_term_len = (0..values.len())
                    .map(|i| values.bytes(i).len())
                    .max()
                    .unwrap_or(0);
                let _scratch = self.reserve_column(non_null)?;
                let _dictionary =
                    self.reserve_dictionary(dictionary_bytes, max_term_len, values.len())?;
                let dictionary_scope = _dictionary.enter();
                let mut mapping = vec![Self::NULL_ORDINAL; values.len()];
                for ord in ordinals
                    .boxed_iter()
                    .filter(|&ord| ord != Self::NULL_ORDINAL)
                {
                    mapping[ord as usize] = 0;
                }
                let mut output = self.start_serialize_column(name.as_bytes(), ty);
                let mut counted = CountingWriter::wrap(&mut output);
                let mut dictionary =
                    sstable::Writer::<_, sstable::value::VoidValueWriter>::new_unbuffered(
                        &mut counted,
                    );
                let mut next = 0u32;
                for (ord, mapped) in mapping.iter_mut().enumerate() {
                    if *mapped != Self::NULL_ORDINAL {
                        dictionary.insert(values.bytes(ord), &())?;
                        *mapped = next;
                        next += 1;
                    }
                }
                dictionary.finish()?;
                let len = counted.written_bytes() as u32;
                drop(dictionary_scope);
                let _scope = _scratch.enter();
                let vals = replay(|| {
                    ordinals
                        .boxed_iter()
                        .filter(|&ord| ord != Self::NULL_ORDINAL)
                        .map(|ord| mapping[ord as usize] as u64)
                });
                crate::column::serialize_column_mappable_to_u64(index, &vals, &mut output)?;
                output.write_all(&len.to_le_bytes())?;
                output.finalize()
            }
        }
    }

    /// Re-encode a native column with the same codecs as the ordinary writer's copy path.
    /// Values within multivalued rows keep their order. Even older native index formats
    /// are rebuilt as the current format, without a row-ID or offset vector.
    ///
    /// A plain-encoded `Str` or `Bytes` column is refused with an `InvalidInput` error: this
    /// serializer writes dictionary encoded columns only, and does not build a dictionary from
    /// plain values.
    pub fn write_existing_column(&mut self, name: &str, column: &DynamicColumn) -> io::Result<()> {
        let _validation = self.reserve_validation()?;
        let _validation_scope = _validation.enter();
        macro_rules! numeric {
            ($col:expr, $method:ident) => {{
                let col = $col;
                let vals = replay(|| col.values.iter());
                self.$method(name, existing_index(&col.index, col.num_docs()), &vals)
            }};
        }
        match column {
            DynamicColumn::Bool(c) => numeric!(c, write_u64_column),
            DynamicColumn::I64(c) => numeric!(c, write_u64_column),
            DynamicColumn::U64(c) => numeric!(c, write_u64_column),
            DynamicColumn::F64(c) => numeric!(c, write_u64_column),
            DynamicColumn::DateTime(c) => numeric!(c, write_u64_column),
            DynamicColumn::IpAddr(c) => numeric!(c, write_u128_column),
            DynamicColumn::Bytes(c) => self.write_existing_bytes(name, ColumnType::Bytes, c),
            DynamicColumn::Str(c) => self.write_existing_bytes(name, ColumnType::Str, c),
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainBytes(_) | DynamicColumn::PlainStr(_) => {
                Err(invalid("plain-encoded columns are not supported"))
            }
        }
    }

    fn write_existing_bytes(
        &mut self,
        name: &str,
        ty: ColumnType,
        col: &BytesColumn,
    ) -> io::Result<()> {
        let _validation = self.reserve_validation()?;
        let _validation_scope = _validation.enter();
        self.check_order(name, ty)?;
        let _scratch = self.reserve_column(col.ords().values.num_vals() as usize)?;
        let mut _dictionary = self.reserve_dictionary(0, 0, col.num_terms())?;
        let dictionary_scope = _dictionary.enter();
        self.check_num_rows(col.num_rows())?;
        let encoded_bytes = col.dictionary().num_bytes().get_bytes() as usize;
        _dictionary.grow_by(crate::scratch::checked_bound(2048, encoded_bytes, 2)?)?;
        let decoded_bytes = col.dictionary().uncompressed_block_bytes_upper_bound()?;
        // Reserve the encoded source, decoder blocks and largest possible reconstructed
        // key before opening a stream. Count decoded key lengths on a preflight replay;
        // multiplying the block bound by the term count would over-reserve quadratically.
        // Reading builds no index: no key is inserted into an FST.
        _dictionary.grow_by(crate::scratch::sstable_bound(
            decoded_bytes,
            0,
            col.num_terms(),
        )?)?;
        let mut preflight = col.dictionary().stream()?;
        let mut key_bytes = 0usize;
        let mut max_key_len = 0usize;
        while preflight.advance() {
            if ty == ColumnType::Str {
                std::str::from_utf8(preflight.key())
                    .map_err(|_| invalid("invalid UTF-8 string dictionary key"))?;
            }
            key_bytes = crate::scratch::checked_bound(key_bytes, preflight.key().len(), 1)?;
            max_key_len = max_key_len.max(preflight.key().len());
        }
        drop(preflight);
        _dictionary.grow_by(crate::scratch::sstable_bound(
            key_bytes,
            max_key_len,
            col.num_terms(),
        )?)?;
        // Native dictionaries can contain unreferenced terms. Prune them just as record_bytes
        // would, and map ordinals without collecting the expanded rows.
        let mut mapping = vec![u64::MAX; col.num_terms()];
        for ord in col.ords().values.iter() {
            mapping[ord as usize] = 0;
        }
        let mut output = self.start_serialize_column(name.as_bytes(), ty);
        let mut counted = CountingWriter::wrap(&mut output);
        let mut dictionary =
            sstable::Writer::<_, sstable::value::VoidValueWriter>::new_unbuffered(&mut counted);
        let mut stream = col.dictionary().stream()?;
        let mut next = 0;
        while stream.advance() {
            let ord = stream.term_ord() as usize;
            if mapping[ord] != u64::MAX {
                dictionary.insert(stream.key(), &())?;
                mapping[ord] = next;
                next += 1;
            }
        }
        dictionary.finish()?;
        let len = counted.written_bytes() as u32;
        drop(dictionary_scope);
        let _scope = _scratch.enter();
        let vals = replay(|| col.ords().values.iter().map(|ord| mapping[ord as usize]));
        crate::column::serialize_column_mappable_to_u64(
            canonical_index(
                existing_index(&col.ords().index, col.num_rows()),
                col.ords().values.num_vals() as usize,
            ),
            &vals,
            &mut output,
        )?;
        output.write_all(&len.to_le_bytes())?;
        output.finalize()
    }
}

fn validate_index(index: &SerializableColumnIndex<'_>, count: usize) -> io::Result<usize> {
    if count > u32::MAX as usize {
        return Err(invalid("too many column values"));
    }
    let (rows, expected) = match index {
        SerializableColumnIndex::Full => return Ok(count),
        SerializableColumnIndex::Optional(rows) => (rows, count),
        SerializableColumnIndex::Multivalued(idx) => {
            let mut offsets = idx.start_offsets.boxed_iter();
            if offsets.next() != Some(0) {
                return Err(invalid("offsets must start at zero"));
            }
            let mut prev = 0;
            let mut intervals = 0;
            for offset in offsets {
                if offset <= prev {
                    return Err(invalid("nonempty-row offsets must increase"));
                }
                prev = offset;
                intervals += 1;
            }
            if prev as usize != count {
                return Err(invalid("final offset differs from value count"));
            }
            (&idx.doc_ids_with_values, intervals)
        }
    };
    let mut prev = None;
    let mut seen = 0;
    for row in rows.non_null_row_ids.boxed_iter() {
        if row >= rows.num_rows || prev.is_some_and(|p| p >= row) {
            return Err(invalid("invalid non-null row IDs"));
        }
        prev = Some(row);
        seen += 1;
    }
    if seen != expected {
        return Err(invalid("index and value counts differ"));
    }
    Ok(count)
}

fn existing_index(index: &ColumnIndex, num_rows: u32) -> SerializableColumnIndex<'_> {
    match index {
        ColumnIndex::Full | ColumnIndex::Empty { num_docs: 0 } => SerializableColumnIndex::Full,
        ColumnIndex::Empty { .. } | ColumnIndex::Optional(_) => {
            SerializableColumnIndex::Optional(SerializableOptionalIndex {
                num_rows,
                non_null_row_ids: Box::new(replay(move || {
                    (0..num_rows).filter(|&r| index.has_value(r))
                })),
            })
        }
        ColumnIndex::Multivalued(_) => {
            SerializableColumnIndex::Multivalued(SerializableMultivalueIndex {
                doc_ids_with_values: SerializableOptionalIndex {
                    num_rows,
                    non_null_row_ids: Box::new(replay(move || {
                        (0..num_rows).filter(|&r| index.has_value(r))
                    })),
                },
                start_offsets: Box::new(replay(move || {
                    std::iter::once(0).chain((0..num_rows).filter_map(|r| {
                        let range = index.value_row_ids(r);
                        (!range.is_empty()).then_some(range.end)
                    }))
                })),
            })
        }
    }
}

fn index_num_rows(index: &SerializableColumnIndex<'_>, count: usize) -> u32 {
    match index {
        SerializableColumnIndex::Full => count as u32,
        SerializableColumnIndex::Optional(idx) => idx.num_rows,
        SerializableColumnIndex::Multivalued(idx) => idx.doc_ids_with_values.num_rows,
    }
}

fn canonical_index(
    index: SerializableColumnIndex<'_>,
    count: usize,
) -> SerializableColumnIndex<'_> {
    match index {
        SerializableColumnIndex::Optional(ref idx) if idx.num_rows as usize == count => {
            SerializableColumnIndex::Full
        }
        SerializableColumnIndex::Multivalued(idx)
            if idx
                .doc_ids_with_values
                .non_null_row_ids
                .boxed_iter()
                .count()
                == count =>
        {
            if idx.doc_ids_with_values.num_rows as usize == count {
                SerializableColumnIndex::Full
            } else {
                SerializableColumnIndex::Optional(idx.doc_ids_with_values)
            }
        }
        index => index,
    }
}
