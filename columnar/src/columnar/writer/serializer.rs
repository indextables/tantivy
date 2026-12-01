use std::io;
use std::io::Write;
use std::sync::Arc;

use common::json_path_writer::JSON_END_OF_PATH;
use common::{BinarySerializable, CountingWriter};
use sstable::RangeSSTable;
use sstable::value::RangeValueWriter;

use crate::RowId;
use crate::columnar::format_version::{CURRENT_VERSION, PLAIN_CODEC_VERSION, footer_for_version};
use crate::columnar::{ColumnType, StrColumnCodec, column_key_code};
use crate::scratch::{Reservation, ScratchBudget, ScratchOwner, checked_bound, sstable_bound};

/// Serializes the columns of a columnar.
///
/// Contract: columns must be serialized in the order of their keys (`column_name \0 key_code`,
/// see `column_key_code`). The column sstable stores the byte ranges of the columns as a
/// partition of the column data, in key order.
///
/// # Writing columns one at a time
///
/// A serializer created with [`ColumnarSerializer::try_new`] writes each column immediately
/// from borrowed, replayable sources (`write_u64_column`, `write_u128_column`,
/// `write_dictionary_column`, `write_existing_column`). Unlike [`crate::ColumnarWriter`], it
/// retains neither row operations nor expanded values. A caller-supplied [`ScratchBudget`]
/// acquires capacity before each codec or dictionary allocation and attributes the actual
/// allocation scopes. Only directory metadata survives a successful column call. After an I/O
/// error, discard the incomplete output.
///
/// The output is byte-identical to what [`crate::ColumnarWriter`] writes for the same data.
/// Columns written this way are never plain encoded ([`StrColumnCodec::Plain`]), so the
/// columnar keeps the version it had before the plain codec existed.
///
/// ```
/// use std::{io, sync::{Arc, atomic::{AtomicUsize, Ordering}}};
/// use tantivy_columnar::{ColumnarSerializer, DictionaryValues, ScratchBudget, ScratchOwner};
///
/// struct Budget(AtomicUsize);
/// impl ScratchBudget for Budget {
///     fn reserve(&self, _: u64, _: ScratchOwner, bytes: usize) -> io::Result<()> {
///         self.0.fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| left.checked_sub(bytes))
///             .map(|_| ()).map_err(|_| io::ErrorKind::OutOfMemory.into())
///     }
///     fn release(&self, _: u64, _: ScratchOwner, bytes: usize) {
///         self.0.fetch_add(bytes, Ordering::Release);
///     }
/// }
/// let budget = Arc::new(Budget(AtomicUsize::new(32_768)));
/// let keys = [1, ColumnarSerializer::<io::Sink>::NULL_ORDINAL, 0];
/// let mut serializer = ColumnarSerializer::try_new(io::sink(), budget)?;
/// serializer.write_dictionary_column("price", DictionaryValues::I64(&[10, 20]), &&keys[..], 3)?;
/// serializer.finalize(3)?;
/// # Ok::<(), io::Error>(())
/// ```
pub struct ColumnarSerializer<W: io::Write> {
    wrt: CountingWriter<W>,
    sstable_range: sstable::Writer<Vec<u8>, RangeValueWriter>,
    prepare_key_buffer: Vec<u8>,
    /// True if at least one column uses the plain codec.
    has_plain_column: bool,
    pub(super) scratch: Option<Arc<dyn ScratchBudget>>,
    // Keep this after the storage it covers: fields drop in declaration order, and the
    // directory's storage above must be freed before its reservation is released.
    directory_reservation: Reservation,
    directory_key_bytes: usize,
    directory_entries: usize,
    /// A column was started and not finalized, or a write failed.
    poisoned: bool,
    expected_num_rows: Option<u32>,
}

/// Returns a key consisting of the concatenation of the key and the column key code.
fn prepare_key(key: &[u8], column_type: ColumnType, codec: StrColumnCodec, buffer: &mut Vec<u8>) {
    buffer.clear();
    buffer.extend_from_slice(key);
    buffer.push(JSON_END_OF_PATH);
    buffer.push(column_key_code(column_type, codec));
}

impl<W: io::Write> ColumnarSerializer<W> {
    pub(crate) fn new(wrt: W) -> ColumnarSerializer<W> {
        let sstable_range: sstable::Writer<Vec<u8>, RangeValueWriter> =
            sstable::Dictionary::<RangeSSTable>::builder(Vec::with_capacity(100_000)).unwrap();
        Self::with_directory(wrt, sstable_range, None)
    }

    fn with_directory(
        wrt: W,
        sstable_range: sstable::Writer<Vec<u8>, RangeValueWriter>,
        scratch: Option<Arc<dyn ScratchBudget>>,
    ) -> ColumnarSerializer<W> {
        ColumnarSerializer {
            wrt: CountingWriter::wrap(wrt),
            sstable_range,
            prepare_key_buffer: Vec::new(),
            has_plain_column: false,
            directory_reservation: Reservation::new(scratch.clone(), ScratchOwner::Directory),
            scratch,
            directory_key_bytes: 0,
            directory_entries: 0,
            poisoned: false,
            expected_num_rows: None,
        }
    }

    /// Creates a serializer that writes columns one at a time, under the caller's reservation
    /// ledger. Construction allocates no scratch: the directory is built without preallocated
    /// buffers. Columns must arrive in strictly increasing `(name, type)` order. A failed write
    /// invalidates the output; drop the serializer.
    pub fn try_new(wrt: W, scratch: Arc<dyn ScratchBudget>) -> io::Result<Self> {
        let sstable_range: sstable::Writer<Vec<u8>, RangeValueWriter> =
            sstable::Writer::new_unbuffered(Vec::new());
        Ok(Self::with_directory(wrt, sstable_range, Some(scratch)))
    }

    pub(super) fn check_num_rows(&mut self, num_rows: u32) -> io::Result<()> {
        if self
            .expected_num_rows
            .is_some_and(|expected| expected != num_rows)
        {
            return Err(super::streaming::invalid("columns disagree on num_rows"));
        }
        self.expected_num_rows = Some(num_rows);
        Ok(())
    }

    /// Checks that the column `(name, ty)` comes after the previous one, and reserves its
    /// directory entry.
    ///
    /// The columns written one at a time are never plain encoded: their key code is the code
    /// of their type, and comparing `(name, type code)` is comparing keys.
    pub(super) fn check_order(&mut self, name: &str, ty: ColumnType) -> io::Result<()> {
        if self.poisoned {
            return Err(super::streaming::invalid(
                "serializer has an unfinished column",
            ));
        }
        if name.as_bytes().contains(&JSON_END_OF_PATH) {
            return Err(super::streaming::invalid(
                "column name contains the directory separator",
            ));
        }
        if !self.prepare_key_buffer.is_empty() {
            let prev_name = &self.prepare_key_buffer[..self.prepare_key_buffer.len() - 2];
            let prev_code = *self.prepare_key_buffer.last().unwrap();
            let code = column_key_code(ty, StrColumnCodec::Dictionary);
            if (name.as_bytes(), code) <= (prev_name, prev_code) {
                return Err(super::streaming::invalid(
                    "columns must be in strictly increasing (name, type) order",
                ));
            }
        }
        let bytes = checked_bound(self.directory_key_bytes, name.len() + 2, 1)?;
        self.directory_reservation
            .grow(sstable_bound(bytes, self.directory_entries + 1)?)?;
        self.directory_key_bytes = bytes;
        self.directory_entries += 1;
        Ok(())
    }

    pub(super) fn reserve_validation(&self) -> io::Result<Reservation> {
        let mut reservation = Reservation::new(self.scratch.clone(), ScratchOwner::Column);
        reservation.grow(1024)?;
        Ok(reservation)
    }

    pub(super) fn reserve_column(&self, count: usize) -> io::Result<Reservation> {
        let mut reservation = Reservation::new(self.scratch.clone(), ScratchOwner::Column);
        // The codec estimators hold at most 512 values, and blockwise encoding retains one
        // small descriptor per block. Iterator boxes are included in the fixed metadata.
        let bound = checked_bound(1024 + count.min(512) * 32, count.div_ceil(512), 128)?;
        reservation.grow(bound)?;
        Ok(reservation)
    }

    pub(super) fn reserve_dictionary(
        &self,
        key_bytes: usize,
        entries: usize,
    ) -> io::Result<Reservation> {
        let mut reservation = Reservation::new(self.scratch.clone(), ScratchOwner::DistinctValues);
        let bound = checked_bound(sstable_bound(key_bytes, entries)?, entries, 8)?;
        reservation.grow(bound)?;
        Ok(reservation)
    }

    /// Creates a ColumnSerializer for a dictionary encoded or a non-text column.
    pub(crate) fn start_serialize_column<'a>(
        &'a mut self,
        column_name: &[u8],
        column_type: ColumnType,
    ) -> ColumnSerializer<'a, W> {
        self.start_serialize_column_with_codec(column_name, column_type, StrColumnCodec::Dictionary)
    }

    /// Creates a ColumnSerializer.
    ///
    /// Precondition: `codec` is `Dictionary` unless `column_type` is `Str` or `Bytes`.
    pub(crate) fn start_serialize_column_with_codec<'a>(
        &'a mut self,
        column_name: &[u8],
        column_type: ColumnType,
        codec: StrColumnCodec,
    ) -> ColumnSerializer<'a, W> {
        #[cfg(not(feature = "plain_codec"))]
        assert!(
            codec != StrColumnCodec::Plain,
            "writing a plain-encoded column requires the `plain_codec` feature"
        );
        // The key buffer may grow: it belongs to the directory.
        let _scope = self.directory_reservation.enter();
        self.poisoned = true;
        let start_offset = self.wrt.written_bytes();
        prepare_key(
            column_name,
            column_type,
            codec,
            &mut self.prepare_key_buffer,
        );
        self.has_plain_column |= codec == StrColumnCodec::Plain;
        ColumnSerializer {
            columnar_serializer: self,
            start_offset,
            output_id: crate::scratch::next_id(),
            finished: false,
        }
    }

    /// Writes the column directory and the footer, then flushes the sink.
    ///
    /// Returns an `InvalidInput` error if a column was started and not finished, or if
    /// `num_rows` is not the number of rows of the columns written one at a time.
    pub fn finalize(mut self, num_rows: RowId) -> io::Result<()> {
        if self.poisoned {
            return Err(super::streaming::invalid(
                "serializer has an unfinished column",
            ));
        }
        self.check_num_rows(num_rows)?;
        self.directory_reservation.grow(sstable_bound(
            self.directory_key_bytes,
            self.directory_entries,
        )?)?;
        let _scope = self.directory_reservation.enter();
        let sstable_bytes: Vec<u8> = self.sstable_range.finish()?;
        let sstable_num_bytes: u64 = sstable_bytes.len() as u64;
        // Columnars without plain columns keep the version they had before the plain codec
        // existed, so that older readers can still open them.
        let version = if self.has_plain_column {
            PLAIN_CODEC_VERSION
        } else {
            CURRENT_VERSION
        };
        let output_id = crate::scratch::next_id();
        let _output_scope = crate::scratch::output_scope(&self.scratch, output_id);
        let start = self.wrt.written_bytes();
        let result = (|| {
            self.wrt.write_all(&sstable_bytes)?;
            self.wrt.write_all(&sstable_num_bytes.to_le_bytes()[..])?;
            num_rows.serialize(&mut self.wrt)?;
            self.wrt.write_all(&footer_for_version(version))?;
            self.wrt.flush()
        })();
        if let Some(budget) = &self.scratch {
            budget.output_finished(output_id, start..self.wrt.written_bytes(), result.is_ok());
        }
        result
    }
}

pub struct ColumnSerializer<'a, W: io::Write> {
    columnar_serializer: &'a mut ColumnarSerializer<W>,
    start_offset: u64,
    output_id: u64,
    finished: bool,
}

impl<W: io::Write> ColumnSerializer<'_, W> {
    pub fn finalize(mut self) -> io::Result<()> {
        let end_offset: u64 = self.columnar_serializer.wrt.written_bytes();
        let byte_range = self.start_offset..end_offset;
        let _scope = self.columnar_serializer.directory_reservation.enter();
        self.columnar_serializer.sstable_range.insert(
            &self.columnar_serializer.prepare_key_buffer[..],
            &byte_range,
        )?;
        // The key stays in the buffer: `check_order` compares the next column with it.
        self.columnar_serializer.poisoned = false;
        self.finished = true;
        Ok(())
    }
}

impl<W: io::Write> io::Write for ColumnSerializer<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _scope =
            crate::scratch::output_scope(&self.columnar_serializer.scratch, self.output_id);
        self.columnar_serializer.wrt.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        let _scope =
            crate::scratch::output_scope(&self.columnar_serializer.scratch, self.output_id);
        self.columnar_serializer.wrt.flush()
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        let _scope =
            crate::scratch::output_scope(&self.columnar_serializer.scratch, self.output_id);
        self.columnar_serializer.wrt.write_all(buf)
    }
}

impl<W: io::Write> Drop for ColumnSerializer<'_, W> {
    fn drop(&mut self) {
        if let Some(budget) = &self.columnar_serializer.scratch {
            budget.output_finished(
                self.output_id,
                self.start_offset..self.columnar_serializer.wrt.written_bytes(),
                self.finished,
            );
        }
    }
}
