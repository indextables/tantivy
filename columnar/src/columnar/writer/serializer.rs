use std::io;
use std::io::Write;
use std::sync::Arc;

use common::json_path_writer::JSON_END_OF_PATH;
use common::{BinarySerializable, CountingWriter};
use sstable::value::RangeValueWriter;

use crate::scratch::{Reservation, ScratchBudget, ScratchOwner, checked_bound, sstable_bound};
use crate::RowId;
use crate::columnar::ColumnType;

/// Serializes sorted columns immediately from borrowed, replayable sources.
///
/// Unlike [`crate::ColumnarWriter`], this writer does not retain row operations or expanded
/// values. A caller-supplied [`ScratchBudget`] acquires capacity before codec/dictionary
/// allocation and attributes actual allocation scopes. Only directory metadata survives
/// a successful column call. After an I/O error, discard the incomplete output.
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
    pub(super) scratch: Option<Arc<dyn ScratchBudget>>,
    // Keep this last: its storage owners above must be dropped before the reservation.
    directory_reservation: Reservation,
    directory_key_bytes: usize,
    directory_entries: usize,
    poisoned: bool,
    expected_num_rows: Option<u32>,
}

/// Returns a key consisting of the concatenation of the key and the column_type_and_cardinality
/// code.
fn prepare_key(key: &[u8], column_type: ColumnType, buffer: &mut Vec<u8>) {
    buffer.clear();
    buffer.extend_from_slice(key);
    buffer.push(JSON_END_OF_PATH);
    buffer.push(column_type.to_code());
}

impl<W: io::Write> ColumnarSerializer<W> {
    pub(crate) fn new(wrt: W) -> ColumnarSerializer<W> {
        let sstable_range: sstable::Writer<Vec<u8>, RangeValueWriter> =
            sstable::Writer::new_unbuffered(Vec::new());
        ColumnarSerializer {
            wrt: CountingWriter::wrap(wrt),
            sstable_range,
            prepare_key_buffer: Vec::new(),
            scratch: None,
            directory_reservation: Reservation::new(None, ScratchOwner::Directory),
            directory_key_bytes: 0,
            directory_entries: 0,
            poisoned: false,
            expected_num_rows: None,
        }
    }

    /// Create an immediate serializer with a shared caller reservation ledger.
    /// Construction allocates no scratch. Columns must arrive in strictly increasing
    /// `(name, type)` order. A failed write invalidates the output; drop the serializer.
    pub fn try_new(wrt: W, scratch: Arc<dyn ScratchBudget>) -> io::Result<Self> {
        let mut serializer = Self::new(wrt);
        serializer.directory_reservation =
            Reservation::new(Some(scratch.clone()), ScratchOwner::Directory);
        serializer.scratch = Some(scratch);
        Ok(serializer)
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
            let prev_type = *self.prepare_key_buffer.last().unwrap();
            if (name.as_bytes(), ty.to_code()) <= (prev_name, prev_type) {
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
        // Existing estimators hold at most 512 values, and blockwise encoding retains one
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

    /// Creates a ColumnSerializer.
    pub(crate) fn start_serialize_column<'a>(
        &'a mut self,
        column_name: &[u8],
        column_type: ColumnType,
    ) -> ColumnSerializer<'a, W> {
        let _scope = self.directory_reservation.enter();
        self.poisoned = true;
        let start_offset = self.wrt.written_bytes();
        prepare_key(column_name, column_type, &mut self.prepare_key_buffer);
        ColumnSerializer {
            columnar_serializer: self,
            start_offset,
            output_id: crate::scratch::next_id(),
            finished: false,
        }
    }

    /// Finish the directory and footer, then flush the sink. Consumes all scratch.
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
        let output_id = crate::scratch::next_id();
        let _output_scope = crate::scratch::output_scope(&self.scratch, output_id);
        let start = self.wrt.written_bytes();
        let result = (|| {
            self.wrt.write_all(&sstable_bytes)?;
            self.wrt.write_all(&sstable_num_bytes.to_le_bytes())?;
            num_rows.serialize(&mut self.wrt)?;
            self.wrt
                .write_all(&super::super::format_version::footer())?;
            self.wrt.flush()
        })();
        if let Some(budget) = &self.scratch {
            budget.output_finished(output_id, start..self.wrt.written_bytes(), result.is_ok());
        }
        result?;
        Ok(())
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

impl<W: Write> Drop for ColumnSerializer<'_, W> {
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
