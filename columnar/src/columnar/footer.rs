use std::io;

use super::format_version::{self, VERSION_FOOTER_NUM_BYTES, Version};
use crate::RowId;

fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

/// The footer ending a columnar file: the length of the column directory before it, the
/// number of rows, and the format version.
///
/// A columnar file is its column data, then the directory (an sstable mapping each
/// `name\0type` key to its column's byte range within the column data), then this footer.
/// Parsing is checked: the bytes may come from an untrusted file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ColumnarFooter {
    directory_num_bytes: u64,
    num_rows: RowId,
    format_version: Version,
}

impl ColumnarFooter {
    /// The footer's length in bytes.
    pub const NUM_BYTES: usize = 8 + 4 + VERSION_FOOTER_NUM_BYTES;
    /// The shortest valid directory: an sstable's own footer.
    pub const MIN_DIRECTORY_NUM_BYTES: u64 = 20;

    /// Parses exactly [`Self::NUM_BYTES`] bytes. Refuses another length, and a version
    /// footer that does not name a known columnar version, with `InvalidData`.
    pub fn parse(bytes: &[u8]) -> io::Result<ColumnarFooter> {
        let bytes: &[u8; Self::NUM_BYTES] = bytes.try_into().map_err(|_| invalid())?;
        let directory_num_bytes = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let num_rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let format_version = format_version::parse_footer(bytes[12..].try_into().unwrap())
            .map_err(|_| invalid())?;
        Ok(ColumnarFooter {
            directory_num_bytes,
            num_rows,
            format_version,
        })
    }

    /// The directory's length, as recorded.
    pub fn directory_num_bytes(&self) -> u64 {
        self.directory_num_bytes
    }

    /// The number of rows, as recorded.
    pub fn num_rows(&self) -> RowId {
        self.num_rows
    }

    /// The columnar format version, as recorded.
    pub fn format_version(&self) -> Version {
        self.format_version
    }

    /// The length of the column data of a columnar file `body_num_bytes` long (for a
    /// tantivy file, its length without tantivy's own footer).
    ///
    /// Refuses with `InvalidData` a body shorter than the footer, a directory shorter than
    /// [`Self::MIN_DIRECTORY_NUM_BYTES`] or longer than the bytes before the footer, and a
    /// column data length that does not fit in `usize`.
    pub fn column_data_num_bytes(&self, body_num_bytes: u64) -> io::Result<u64> {
        let before_footer = body_num_bytes
            .checked_sub(Self::NUM_BYTES as u64)
            .ok_or_else(invalid)?;
        if self.directory_num_bytes < Self::MIN_DIRECTORY_NUM_BYTES {
            return Err(invalid());
        }
        let column_data_num_bytes = before_footer
            .checked_sub(self.directory_num_bytes)
            .ok_or_else(invalid)?;
        usize::try_from(column_data_num_bytes).map_err(|_| invalid())?;
        Ok(column_data_num_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CURRENT_VERSION;

    #[test]
    fn test_parse_written_footer() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&42u64.to_le_bytes());
        bytes.extend_from_slice(&7u32.to_le_bytes());
        bytes.extend_from_slice(&format_version::footer());
        let footer = ColumnarFooter::parse(&bytes).unwrap();
        assert_eq!(footer.directory_num_bytes(), 42);
        assert_eq!(footer.num_rows(), 7);
        assert_eq!(footer.format_version(), CURRENT_VERSION);
        assert_eq!(footer.column_data_num_bytes(100).unwrap(), 38);
    }
}
