use std::io;
use std::ops::Range;
use std::sync::Arc;

use common::file_slice::FileSlice;
use common::json_path_writer::JSON_END_OF_PATH;
use common::{HasLen, OwnedBytes};
use sstable::{BudgetedBlockStream, DecodeBudget, RangeSSTable};

use super::footer::ColumnarFooter;
use super::{StrColumnCodec, parse_column_key_code};
use crate::dynamic_column::DynamicColumnHandle;
use crate::scratch::{Reservation, ScratchBudget, ScratchOwner};
use crate::{ColumnType, Version};

fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

/// Admits the directory decoder's allocations under one `ScratchOwner::BaseDirectory`
/// reservation.
struct BaseDirectoryBudget {
    scratch: Arc<dyn ScratchBudget>,
    id: u64,
}
impl DecodeBudget for BaseDirectoryBudget {
    fn reserve(&self, bytes: usize) -> io::Result<()> {
        self.scratch
            .reserve(self.id, ScratchOwner::BaseDirectory, bytes)
    }
    fn release(&self, bytes: usize) {
        self.scratch
            .release(self.id, ScratchOwner::BaseDirectory, bytes)
    }
}

// The decoder's budget handle, allocated once per stream.
const HANDLE_NUM_BYTES: usize = 128;

/// Streams the validated entries of an untrusted columnar file's directory.
///
/// The directory is decoded once, block by block, through a [`BudgetedBlockStream`] whose
/// allocations are reserved from a [`ScratchBudget`] under [`ScratchOwner::BaseDirectory`];
/// its sstable index is never read. Each entry is validated before it is exposed: its key must
/// end in `\0` and a known column key code, and its byte range must lie within the column
/// data. Keys out of order or repeated, overflowing ranges and blocks that cannot be decoded
/// within the budget are refused by the inner stream. Refusals are `InvalidData`, except a
/// budget refusal, which is returned as the budget's error. After an error every later
/// [`advance`](Self::advance) errs. Never panics.
///
/// Any known format version is accepted: [`column_handle`](Self::column_handle) opens a
/// column at the version the footer records. A plain-encoded column
/// ([`StrColumnCodec::Plain`]) is listed with its [`codec`](Self::codec) when the version
/// allows the plain codec, and is refused as `InvalidData` otherwise, as
/// [`ColumnarReader`](crate::ColumnarReader) does.
pub struct BaseDirectoryStream {
    stream: BudgetedBlockStream<RangeSSTable>,
    budget: Arc<BaseDirectoryBudget>,
    column_data_num_bytes: u64,
    format_version: Version,
    column_type: ColumnType,
    codec: StrColumnCodec,
    range: Range<u64>,
    failed: bool,
    // Keep this last: the budget handle above is freed before its reservation is released.
    _handle: Reservation,
}

impl BaseDirectoryStream {
    /// Opens the directory `base_directory` of a columnar file whose footer is `base_footer`
    /// and whose column data is `base_column_data_num_bytes` long. Refuses with
    /// `InvalidData` a directory whose length is not the one the footer records.
    pub fn new(
        base_footer: &ColumnarFooter,
        base_column_data_num_bytes: u64,
        base_directory: OwnedBytes,
        scratch: Arc<dyn ScratchBudget>,
    ) -> io::Result<Self> {
        if base_directory.len() as u64 != base_footer.directory_num_bytes() {
            return Err(invalid());
        }
        let mut handle = Reservation::new(Some(scratch.clone()), ScratchOwner::BaseDirectory);
        handle.grow(HANDLE_NUM_BYTES)?;
        let budget = {
            let _scope = handle.enter();
            Arc::new(BaseDirectoryBudget {
                scratch,
                id: crate::scratch::next_id(),
            })
        };
        let stream = BudgetedBlockStream::<RangeSSTable>::new(base_directory, budget.clone())?;
        Ok(BaseDirectoryStream {
            stream,
            budget,
            column_data_num_bytes: base_column_data_num_bytes,
            format_version: base_footer.format_version(),
            column_type: ColumnType::U64,
            codec: StrColumnCodec::Dictionary,
            range: 0..0,
            failed: false,
            _handle: handle,
        })
    }

    /// Advances to the next entry and validates it. Returns `false` after the last entry.
    pub fn advance(&mut self) -> io::Result<bool> {
        if self.failed {
            return Err(invalid());
        }
        let result = self.advance_inner();
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn advance_inner(&mut self) -> io::Result<bool> {
        let advanced = {
            let budget = &self.budget;
            budget.scratch.enter(budget.id, ScratchOwner::BaseDirectory);
            let advanced = self.stream.advance();
            budget.scratch.exit(budget.id, ScratchOwner::BaseDirectory);
            advanced?
        };
        if !advanced {
            return Ok(false);
        }
        let key = self.stream.key();
        let [.., separator, code] = key else {
            return Err(invalid());
        };
        if *separator != JSON_END_OF_PATH {
            return Err(invalid());
        }
        let (column_type, codec) = parse_column_key_code(*code).map_err(|_| invalid())?;
        if codec == StrColumnCodec::Plain && !self.format_version.allows_plain_codec() {
            return Err(invalid());
        }
        let range = self.stream.value().clone();
        if range.end < range.start || range.end > self.column_data_num_bytes {
            return Err(invalid());
        }
        self.column_type = column_type;
        self.codec = codec;
        self.range = range;
        Ok(true)
    }

    /// The current entry's key: the column name, `\0`, then the key code, which is the type
    /// code with one more bit set for a plain-encoded column.
    pub fn key_bytes(&self) -> &[u8] {
        self.stream.key()
    }

    /// The current entry's column type.
    pub fn column_type(&self) -> ColumnType {
        self.column_type
    }

    /// The current entry's codec: always `Dictionary` for columns other than `Str` and `Bytes`.
    pub fn codec(&self) -> StrColumnCodec {
        self.codec
    }

    /// The current entry's byte range within the column data.
    pub fn range(&self) -> Range<u64> {
        self.range.clone()
    }

    /// The current entry's column name. Refuses a name that is not valid UTF-8 with
    /// `InvalidData`.
    pub fn column_name(&self) -> io::Result<&str> {
        let key = self.stream.key();
        let name = &key[..key.len().saturating_sub(2)];
        std::str::from_utf8(name).map_err(|_| invalid())
    }

    /// The current entry's column, as a handle over `base_column_data` sliced to
    /// [`range`](Self::range), at the format version the footer records. Refuses with
    /// `InvalidData` column data whose length is not the base's. Reads no bytes: opening the
    /// handle reads and decodes the column.
    pub fn column_handle(&self, base_column_data: FileSlice) -> io::Result<DynamicColumnHandle> {
        if base_column_data.len() as u64 != self.column_data_num_bytes {
            return Err(invalid());
        }
        // Both ends are within the column data, whose length is a `usize`.
        let range = self.range.start as usize..self.range.end as usize;
        Ok(DynamicColumnHandle {
            file_slice: base_column_data.slice(range),
            column_type: self.column_type,
            codec: self.codec,
            format_version: self.format_version,
        })
    }
}
