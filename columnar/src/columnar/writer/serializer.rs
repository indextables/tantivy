use std::cmp::Ordering;
use std::io::Write;
use std::ops::Range;
use std::sync::Arc;
use std::{io, mem};

use common::json_path_writer::JSON_END_OF_PATH;
use common::{BinarySerializable, CountingWriter, OwnedBytes};
use sstable::RangeSSTable;
use sstable::value::RangeValueWriter;

use crate::RowId;
use crate::columnar::format_version::{
    CURRENT_VERSION, PLAIN_CODEC_VERSION, VERSION_FOOTER_NUM_BYTES, footer_for_version,
};
use crate::columnar::{
    BaseDirectoryStream, ColumnType, ColumnarFooter, StrColumnCodec, column_key_code,
};
use crate::scratch::{
    Reservation, ScratchBudget, ScratchOwner, checked_bound, sstable_bound,
    sstable_bound_block_per_entry,
};

// A malformed base or an offset past `u64`: the input, not the caller, is at fault.
fn invalid_data() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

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
    /// When appending, the base directory entries not yet merged into the directory.
    base: Option<BaseDirectoryStream>,
    /// Whether `base` is positioned on an entry not yet merged.
    base_pending: bool,
    appending: bool,
    /// Where the output starts in the combined file: the base's column data length.
    column_data_offset: u64,
    /// The end of the last range inserted in the directory.
    last_range_end: Option<u64>,
    // Keep this after the storage it covers: fields drop in declaration order, and the
    // directory's storage above must be freed before its reservation is released.
    directory_reservation: Reservation,
    directory_key_bytes: usize,
    directory_max_key_len: usize,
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
            base: None,
            base_pending: false,
            appending: false,
            column_data_offset: 0,
            last_range_end: None,
            directory_reservation: Reservation::new(scratch.clone(), ScratchOwner::Directory),
            scratch,
            directory_key_bytes: 0,
            directory_max_key_len: 0,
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

    /// Creates a serializer whose output continues an existing columnar file, the base,
    /// without copying the base's column data.
    ///
    /// `base_footer`, `base_column_data_num_bytes` and `base_directory` describe the base:
    /// its footer, the length of its column data, and its directory bytes. The columns
    /// written are placed at offsets starting at `base_column_data_num_bytes`. At
    /// [`finalize`](Self::finalize), the directory written lists every base column under its
    /// original key and byte range, merged in key order with the columns written, so that the
    /// base's column data followed by the output is a columnar file whose columns are the
    /// union. Every `write_*` operation is available, with the same ordering rules; a column
    /// whose `(name, type)` the base already lists is refused.
    ///
    /// The base directory is untrusted: it is decoded once, one block at a time, through a
    /// [`BaseDirectoryStream`] whose allocations are reserved under
    /// [`ScratchOwner::BaseDirectory`], and its entries are merged as their keys come due,
    /// never collected. The base's column data is never read. Because base and new ranges
    /// interleave, the directory may end a block before any entry; its reservation covers a
    /// block per entry.
    ///
    /// Refuses with `InvalidData` a `base_directory` whose length is not the one the footer
    /// records, and a base of another format version than [`CURRENT_VERSION`]: an older base,
    /// and a base holding plain-encoded columns, whose version the output could not keep
    /// (rewrite those with [`BaseDirectoryStream::column_handle`] and `write_existing_column`
    /// instead). A malformed base entry, a column offset past `u64::MAX`, or any failed write
    /// poisons the serializer: discard its output.
    pub fn try_new_appending(
        wrt: W,
        scratch: Arc<dyn ScratchBudget>,
        base_footer: &ColumnarFooter,
        base_column_data_num_bytes: u64,
        base_directory: OwnedBytes,
    ) -> io::Result<Self> {
        if base_footer.format_version() != CURRENT_VERSION {
            return Err(invalid_data());
        }
        let base = BaseDirectoryStream::new(
            base_footer,
            base_column_data_num_bytes,
            base_directory,
            scratch.clone(),
        )?;
        let mut serializer = Self::try_new(wrt, scratch)?;
        serializer.base = Some(base);
        serializer.appending = true;
        serializer.column_data_offset = base_column_data_num_bytes;
        serializer.expected_num_rows = Some(base_footer.num_rows());
        Ok(serializer)
    }

    fn directory_bound(
        &self,
        key_bytes: usize,
        max_key_len: usize,
        entries: usize,
    ) -> io::Result<usize> {
        if self.appending {
            sstable_bound_block_per_entry(key_bytes, max_key_len, entries)
        } else {
            sstable_bound(key_bytes, max_key_len, entries)
        }
    }

    /// Reserves the directory for one more entry whose key is `key_len` bytes.
    fn grow_directory(&mut self, key_len: usize) -> io::Result<()> {
        let key_bytes = checked_bound(self.directory_key_bytes, key_len, 1)?;
        let max_key_len = self.directory_max_key_len.max(key_len);
        let entries = checked_bound(self.directory_entries, 1, 1)?;
        self.directory_reservation.grow(self.directory_bound(
            key_bytes,
            max_key_len,
            entries,
        )?)?;
        self.directory_key_bytes = key_bytes;
        self.directory_max_key_len = max_key_len;
        self.directory_entries = entries;
        Ok(())
    }

    /// Merges into the directory every base entry whose key precedes `before`, a new
    /// column's `(name, key code)`, or every remaining entry for `None`.
    fn insert_base_entries(&mut self, before: Option<(&[u8], u8)>) -> io::Result<()> {
        let Some(mut base) = self.base.take() else {
            return Ok(());
        };
        let _scope = self.directory_reservation.enter();
        match self.insert_base_entries_from(&mut base, before) {
            Ok(true) => {
                self.base = Some(base);
                Ok(())
            }
            // The base is exhausted: dropping it releases its reservation.
            Ok(false) => Ok(()),
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    /// Returns whether base entries remain.
    fn insert_base_entries_from(
        &mut self,
        base: &mut BaseDirectoryStream,
        before: Option<(&[u8], u8)>,
    ) -> io::Result<bool> {
        loop {
            if !self.base_pending {
                if !base.advance()? {
                    return Ok(false);
                }
                // The base is of the version written here, which has no plain-encoded
                // column: `BaseDirectoryStream` refuses a plain key code in such a base.
                debug_assert_eq!(base.codec(), StrColumnCodec::Dictionary);
                self.base_pending = true;
            }
            if let Some((name, code)) = before {
                let suffix = [JSON_END_OF_PATH, code];
                match base.key_bytes().iter().cmp(name.iter().chain(&suffix)) {
                    Ordering::Less => {}
                    Ordering::Equal => {
                        return Err(super::streaming::invalid(
                            "the base already lists this (name, type)",
                        ));
                    }
                    Ordering::Greater => return Ok(true),
                }
            }
            self.grow_directory(base.key_bytes().len())?;
            insert_directory_entry(
                &mut self.sstable_range,
                &mut self.last_range_end,
                base.key_bytes(),
                base.range(),
            )?;
            self.base_pending = false;
        }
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
        if self.appending {
            // Base entries merged past the previous column cannot be unmerged: a failure from
            // here until the column is written invalidates the output.
            self.poisoned = true;
            let code = column_key_code(ty, StrColumnCodec::Dictionary);
            self.insert_base_entries(Some((name.as_bytes(), code)))?;
        }
        self.grow_directory(checked_bound(name.len(), 2, 1)?)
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
        max_key_len: usize,
        entries: usize,
    ) -> io::Result<Reservation> {
        let mut reservation = Reservation::new(self.scratch.clone(), ScratchOwner::DistinctValues);
        let bound = checked_bound(sstable_bound(key_bytes, max_key_len, entries)?, entries, 8)?;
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
        self.insert_base_entries(None)?;
        self.directory_reservation.grow(self.directory_bound(
            self.directory_key_bytes,
            self.directory_max_key_len,
            self.directory_entries,
        )?)?;
        let start = self
            .column_data_offset
            .checked_add(self.wrt.written_bytes())
            .ok_or_else(invalid_data)?;
        let _scope = self.directory_reservation.enter();
        let sstable_bytes: Vec<u8> = self.sstable_range.finish()?;
        let sstable_num_bytes: u64 = sstable_bytes.len() as u64;
        // The directory, its length, the row count and the footer must all end within `u64`
        // in the combined file: check before writing any of them.
        let tail_num_bytes = sstable_num_bytes
            .checked_add(
                (mem::size_of::<u64>() + mem::size_of::<RowId>() + VERSION_FOOTER_NUM_BYTES) as u64,
            )
            .ok_or_else(invalid_data)?;
        let end = start.checked_add(tail_num_bytes).ok_or_else(invalid_data)?;
        // Columnars without plain columns keep the version they had before the plain codec
        // existed, so that older readers can still open them.
        let version = if self.has_plain_column {
            PLAIN_CODEC_VERSION
        } else {
            CURRENT_VERSION
        };
        let output_id = crate::scratch::next_id();
        let _output_scope = crate::scratch::output_scope(&self.scratch, output_id);
        let result = (|| {
            self.wrt.write_all(&sstable_bytes)?;
            self.wrt.write_all(&sstable_num_bytes.to_le_bytes()[..])?;
            num_rows.serialize(&mut self.wrt)?;
            self.wrt.write_all(&footer_for_version(version))?;
            self.wrt.flush()
        })();
        // On a failed write, only what was written: within the checked extent.
        let end = if result.is_ok() {
            end
        } else {
            self.column_data_offset + self.wrt.written_bytes()
        };
        if let Some(budget) = &self.scratch {
            budget.output_finished(output_id, start..end, result.is_ok());
        }
        result
    }
}

/// Inserts a directory entry, first ending the current block when the entry's range does not
/// continue the previous one: a block's ranges are encoded as one chain.
fn insert_directory_entry(
    directory: &mut sstable::Writer<Vec<u8>, RangeValueWriter>,
    last_range_end: &mut Option<u64>,
    key: &[u8],
    range: Range<u64>,
) -> io::Result<()> {
    if *last_range_end != Some(range.start) {
        directory.finish_block()?;
    }
    directory.insert(key, &range)?;
    *last_range_end = Some(range.end);
    Ok(())
}

pub struct ColumnSerializer<'a, W: io::Write> {
    columnar_serializer: &'a mut ColumnarSerializer<W>,
    start_offset: u64,
    output_id: u64,
    finished: bool,
}

impl<W: io::Write> ColumnSerializer<'_, W> {
    pub fn finalize(mut self) -> io::Result<()> {
        let serializer = &mut *self.columnar_serializer;
        let offset = serializer.column_data_offset;
        // Offsets in the combined file; the serializer stays poisoned on overflow.
        let start = offset.checked_add(self.start_offset);
        let end = offset.checked_add(serializer.wrt.written_bytes());
        let (Some(start), Some(end)) = (start, end) else {
            return Err(invalid_data());
        };
        let _scope = serializer.directory_reservation.enter();
        insert_directory_entry(
            &mut serializer.sstable_range,
            &mut serializer.last_range_end,
            &serializer.prepare_key_buffer[..],
            start..end,
        )?;
        // The key stays in the buffer: `check_order` compares the next column with it.
        serializer.poisoned = false;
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
        let serializer = &self.columnar_serializer;
        if let Some(budget) = &serializer.scratch {
            let offset = serializer.column_data_offset;
            let range = offset.saturating_add(self.start_offset)
                ..offset.saturating_add(serializer.wrt.written_bytes());
            budget.output_finished(self.output_id, range, self.finished);
        }
    }
}
