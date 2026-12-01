//! `ColumnarFooter` and `BaseDirectoryStream`: reading an untrusted columnar file's
//! directory under a budget, and opening its columns at any known format version.
mod support;

use std::io;
use std::ops::Range;
use std::sync::Arc;

use common::OwnedBytes;
use common::file_slice::FileSlice;
use support::*;
use tantivy_columnar::{
    BaseDirectoryStream, CURRENT_VERSION, ColumnType, ColumnarFooter, ColumnarSerializer,
    ColumnarWriter, ScratchOwner, Version,
};

fn assert_invalid<T>(result: io::Result<T>) {
    match result {
        Ok(_) => panic!("expected InvalidData"),
        Err(error) => assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error:?}"),
    }
}

fn sample_columnar(num_columns: usize, name_len: usize) -> Vec<u8> {
    let mut writer = ColumnarWriter::default();
    for c in 0..num_columns {
        // Neighbouring names share a short prefix only, so keys stay long once
        // delta-encoded.
        let name = format!("{c:03}{}", "n".repeat(name_len));
        for row in 0..4u32 {
            if !(row as usize + c).is_multiple_of(3) {
                writer.record_numerical(row, &name, (row as u64) * 10 + c as u64);
            }
        }
    }
    writer.record_str(1, "text", "hello");
    writer.record_str(3, "text", "world");
    writer.record_bool(0, "flag", true);
    let mut bytes = Vec::new();
    writer.serialize(4, None, &mut bytes).unwrap();
    bytes
}

/// A directory entry: key, column type and range.
type Entry = (Vec<u8>, ColumnType, Range<u64>);

fn footer_of(bytes: &[u8]) -> ColumnarFooter {
    ColumnarFooter::parse(&bytes[bytes.len() - ColumnarFooter::NUM_BYTES..]).unwrap()
}

/// Streams a columnar file's directory: each entry's key, type and range.
fn stream_entries(bytes: &[u8], budget: Arc<TrackedBudget>) -> io::Result<Vec<Entry>> {
    let parts = split_columnar(bytes);
    let footer = footer_of(bytes);
    let mut stream = BaseDirectoryStream::new(
        &footer,
        parts.column_data.len() as u64,
        OwnedBytes::new(parts.directory),
        budget,
    )?;
    let mut entries = Vec::new();
    while stream.advance()? {
        entries.push((
            stream.key_bytes().to_vec(),
            stream.column_type(),
            stream.range(),
        ));
    }
    Ok(entries)
}

// --- ColumnarFooter ---

#[test]
fn footer_parses_the_recorded_fields() {
    let bytes = sample_columnar(5, 3);
    let parts = split_columnar(&bytes);
    let footer = footer_of(&bytes);
    assert_eq!(ColumnarFooter::NUM_BYTES, 20);
    assert_eq!(footer.directory_num_bytes(), parts.directory.len() as u64);
    assert_eq!(footer.num_rows(), 4);
    assert_eq!(footer.format_version(), CURRENT_VERSION);
    assert_eq!(
        footer.column_data_num_bytes(bytes.len() as u64).unwrap(),
        parts.column_data.len() as u64
    );
    let v1 = ColumnarFooter::parse(&columnar_footer(30, 7, 1)).unwrap();
    assert_eq!(v1.format_version(), Version::V1);
}

#[test]
fn footer_refuses_malformed_input() {
    for len in [0, 19, 21] {
        assert_invalid(ColumnarFooter::parse(&vec![0u8; len]));
    }
    // V1..=V3 are known (V3: plain codec, upstream #3179); 4 is the first unknown version.
    for version in [0u32, 4, u32::MAX] {
        assert_invalid(ColumnarFooter::parse(&columnar_footer(20, 1, version)));
    }
    let mut bad_magic = columnar_footer(20, 1, 2);
    bad_magic[19] ^= 1;
    assert_invalid(ColumnarFooter::parse(&bad_magic));
}

#[test]
fn footer_checks_lengths_against_the_body() {
    let body = 100u64;
    let footer =
        |directory_len: u64| ColumnarFooter::parse(&columnar_footer(directory_len, 1, 2)).unwrap();
    for short_body in [0, 1, 19] {
        assert_invalid(footer(20).column_data_num_bytes(short_body));
    }
    for directory_len in [0, 19] {
        assert_invalid(footer(directory_len).column_data_num_bytes(body));
    }
    // A directory reaching into the columnar footer, or past the file.
    for directory_len in (body - 20 + 1)..=body {
        assert_invalid(footer(directory_len).column_data_num_bytes(body));
    }
    for directory_len in [body + 1, 1 << 40, u64::MAX] {
        assert_invalid(footer(directory_len).column_data_num_bytes(body));
    }
    assert_eq!(footer(20).column_data_num_bytes(body).unwrap(), 60);
    assert_eq!(footer(80).column_data_num_bytes(body).unwrap(), 0);
    assert_eq!(footer(20).column_data_num_bytes(40).unwrap(), 0);
}

// --- BaseDirectoryStream ---

#[test]
fn stream_yields_the_directory_entries() {
    let bytes = sample_columnar(40, 120);
    let parts = split_columnar(&bytes);
    let expected: Vec<_> = directory_entries(&parts.directory);
    assert!(directory_blocks(&parts.directory).len() >= 2);
    let budget = Arc::new(TrackedBudget::unlimited());
    let entries = stream_entries(&bytes, budget.clone()).unwrap();
    assert_eq!(entries.len(), expected.len());
    for ((key, column_type, range), (expected_key, expected_range)) in entries.iter().zip(&expected)
    {
        assert_eq!(key, expected_key);
        assert_eq!(range, expected_range);
        assert_eq!(column_type.to_code(), *expected_key.last().unwrap());
    }
    assert!(budget.peak(ScratchOwner::BaseDirectory) > 0);
    assert_eq!(budget.total_held(), 0);
}

#[test]
fn column_handles_open_the_columns_the_reader_opens() {
    let bytes = sample_columnar(10, 2);
    let parts = split_columnar(&bytes);
    let footer = footer_of(&bytes);
    let column_data = FileSlice::from(parts.column_data.clone());
    let mut stream = BaseDirectoryStream::new(
        &footer,
        parts.column_data.len() as u64,
        OwnedBytes::new(parts.directory.clone()),
        Arc::new(TrackedBudget::unlimited()),
    )
    .unwrap();
    let mut described = Vec::new();
    while stream.advance().unwrap() {
        let handle = stream.column_handle(column_data.clone()).unwrap();
        described.push((stream.column_name().unwrap().to_string(), describe(&handle)));
    }
    assert_eq!(described, describe_all(&bytes));
}

/// A columnar file with a hand-built directory.
fn columnar_with_directory(column_data_len: usize, entries: &[(Vec<u8>, Range<u64>)]) -> Vec<u8> {
    assemble_columnar(&vec![0u8; column_data_len], &directory_of(entries, 1), 3, 2)
}

#[test]
fn stream_refuses_malformed_keys_and_ranges() {
    let budget = Arc::new(TrackedBudget::unlimited());
    let malformed = [
        // No type code.
        vec![(b"a".to_vec(), 0..1)],
        vec![(b"ab".to_vec(), 0..1)],
        vec![(b"\0".to_vec(), 0..1)],
        // An unknown type code.
        vec![(b"a\0\x08".to_vec(), 0..1)],
        vec![(b"a\0\xff".to_vec(), 0..1)],
        // A range past the column data.
        vec![(key_of("a", ColumnType::U64), 5..11)],
        vec![
            (key_of("a", ColumnType::U64), 0..4),
            (key_of("b", ColumnType::U64), 20..u64::MAX),
        ],
    ];
    for entries in malformed {
        assert_invalid(stream_entries(
            &columnar_with_directory(10, &entries),
            budget.clone(),
        ));
    }
    let valid = vec![
        (key_of("a", ColumnType::U64), 0..4),
        (key_of("b", ColumnType::Str), 2..10),
        (key_of("c", ColumnType::Bool), 10..10),
    ];
    assert_eq!(
        stream_entries(&columnar_with_directory(10, &valid), budget.clone())
            .unwrap()
            .len(),
        3
    );
    assert_eq!(budget.total_held(), 0);
}

#[test]
fn stream_refuses_a_directory_of_the_wrong_length() {
    let bytes = sample_columnar(3, 2);
    let parts = split_columnar(&bytes);
    let footer = footer_of(&bytes);
    for directory in [
        parts.directory[1..].to_vec(),
        [parts.directory.clone(), vec![0]].concat(),
    ] {
        assert_invalid(BaseDirectoryStream::new(
            &footer,
            parts.column_data.len() as u64,
            OwnedBytes::new(directory),
            Arc::new(TrackedBudget::unlimited()),
        ));
    }
}

#[test]
fn column_name_refuses_non_utf8_names() {
    let bytes = columnar_with_directory(4, &[(b"\xff\xfe\0\x01".to_vec(), 0..4)]);
    let parts = split_columnar(&bytes);
    let mut stream = BaseDirectoryStream::new(
        &footer_of(&bytes),
        4,
        OwnedBytes::new(parts.directory),
        Arc::new(TrackedBudget::unlimited()),
    )
    .unwrap();
    assert!(stream.advance().unwrap());
    assert_eq!(stream.key_bytes(), b"\xff\xfe\0\x01");
    assert_eq!(stream.column_type(), ColumnType::U64);
    assert_invalid(stream.column_name());
}

#[test]
fn column_handle_refuses_column_data_of_the_wrong_length() {
    let bytes = sample_columnar(3, 2);
    let parts = split_columnar(&bytes);
    let n = parts.column_data.len();
    let mut stream = BaseDirectoryStream::new(
        &footer_of(&bytes),
        n as u64,
        OwnedBytes::new(parts.directory),
        Arc::new(TrackedBudget::unlimited()),
    )
    .unwrap();
    assert!(stream.advance().unwrap());
    assert_invalid(stream.column_handle(FileSlice::from(vec![0u8; n - 1])));
    assert_invalid(stream.column_handle(FileSlice::from(vec![0u8; n + 1])));
    assert!(
        stream
            .column_handle(FileSlice::from(parts.column_data))
            .is_ok()
    );
}

#[test]
fn stream_reserves_one_block_and_releases_it() {
    // Directories of the same block shape, one with twice the blocks.
    let small = sample_columnar(60, 150);
    let large = sample_columnar(120, 150);
    let small_blocks = directory_blocks(&split_columnar(&small).directory).len();
    let large_blocks = directory_blocks(&split_columnar(&large).directory).len();
    assert!(small_blocks >= 2 && large_blocks > small_blocks);
    let small_budget = Arc::new(TrackedBudget::unlimited());
    let large_budget = Arc::new(TrackedBudget::unlimited());
    stream_entries(&small, small_budget.clone()).unwrap();
    stream_entries(&large, large_budget.clone()).unwrap();
    let peak = large_budget.peak(ScratchOwner::BaseDirectory);
    assert!(
        peak <= small_budget.peak(ScratchOwner::BaseDirectory) * 2,
        "{peak}"
    );
    // A block's decoded state: its bytes, a key at most twice its length and its ranges,
    // plus a small fixed handle and, for compressed blocks, the decompression context.
    #[cfg(feature = "zstd-compression")]
    let context =
        sstable::BudgetedBlockStream::<sstable::RangeSSTable>::decompression_context_num_bytes();
    #[cfg(not(feature = "zstd-compression"))]
    let context = 0;
    let bound = directory_block_sizes(&split_columnar(&large).directory)
        .into_iter()
        .map(|(len, ranges)| 3 * len + 16 * ranges)
        .max()
        .unwrap()
        + 1024
        + context;
    assert!(peak <= bound, "{peak} > {bound}");
    assert_eq!(large_budget.total_held(), 0);
}

#[test]
fn stream_allocations_stay_within_their_reservation() {
    let bytes = sample_columnar(80, 150);
    let parts = split_columnar(&bytes);
    let footer = footer_of(&bytes);
    let budget = Arc::new(TrackedBudget::unlimited());
    let directory = OwnedBytes::new(parts.directory.clone());
    let column_data_len = parts.column_data.len() as u64;
    let measured = measure(true, || {
        let mut stream =
            BaseDirectoryStream::new(&footer, column_data_len, directory, budget.clone()).unwrap();
        let mut count = 0;
        while stream.advance().unwrap() {
            count += 1;
        }
        count
    });
    assert_eq!(measured.result, directory_entries(&parts.directory).len());
    assert_eq!(budget.total_held(), 0);
}

// --- Older format versions ---

fn v1_columnar() -> Vec<u8> {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/compat_tests_data/v1.columnar"
    ))
    .unwrap()
}

/// The v1 compatibility file with its directory's data blocks under a version-2 sstable
/// footer and `index` as the sstable index.
fn v1_with_v2_directory(data_blocks: impl FnOnce(Vec<u8>) -> Vec<u8>, index: Vec<u8>) -> Vec<u8> {
    let bytes = v1_columnar();
    let parts = split_columnar(&bytes);
    assert_eq!(&parts.footer[12..16], &1u32.to_le_bytes());
    let n = parts.directory.len();
    let index_offset =
        u64::from_le_bytes(parts.directory[n - 20..n - 12].try_into().unwrap()) as usize;
    let num_terms = &parts.directory[n - 12..n - 4];
    let data = data_blocks(parts.directory[..index_offset].to_vec());
    let mut directory = data.clone();
    directory.extend_from_slice(&index);
    directory.extend_from_slice(&(data.len() as u64).to_le_bytes());
    directory.extend_from_slice(num_terms);
    directory.extend_from_slice(&2u32.to_le_bytes());
    let num_rows = u32::from_le_bytes(parts.footer[8..12].try_into().unwrap());
    assemble_columnar(&parts.column_data, &directory, num_rows, 1)
}

/// A compressed sstable block whose zstd frame declares a 1 GiB content size.
fn gigabyte_block() -> Vec<u8> {
    let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0b1010_0000];
    frame.extend_from_slice(&(1u32 << 30).to_le_bytes());
    frame.extend_from_slice(&[1 | (1 << 3), 0, 0, b'x']);
    let mut block = (frame.len() as u32 + 1).to_le_bytes().to_vec();
    block.push(1);
    block.extend_from_slice(&frame);
    block
}

/// A block whose range count claims 2^40 entries in a few bytes.
fn huge_count_block() -> Vec<u8> {
    let content = [0x80, 0x80, 0x80, 0x80, 0x80, 0x20, 0, 1, 2];
    let mut block = (content.len() as u32 + 1).to_le_bytes().to_vec();
    block.push(0);
    block.extend_from_slice(&content);
    block
}

/// Rewrites a columnar file into one file of the current version, taking its columns from
/// the directory stream and copying each with `write_existing_column`.
fn rewrite(
    bytes: &[u8],
    directory_budget: Arc<TrackedBudget>,
    output: &mut Vec<u8>,
) -> io::Result<()> {
    let n = bytes.len() as u64;
    let footer = ColumnarFooter::parse(&bytes[bytes.len() - 20..])?;
    let column_data_len = footer.column_data_num_bytes(n)?;
    let column_data = FileSlice::from(bytes[..column_data_len as usize].to_vec());
    let directory = OwnedBytes::new(bytes[column_data_len as usize..bytes.len() - 20].to_vec());
    let mut stream =
        BaseDirectoryStream::new(&footer, column_data_len, directory, directory_budget)?;
    let mut serializer = ColumnarSerializer::try_new(output, Arc::new(TrackedBudget::unlimited()))?;
    while stream.advance()? {
        let column = stream.column_handle(column_data.clone())?.open()?;
        serializer.write_existing_column(stream.column_name()?, &column)?;
    }
    serializer.finalize(footer.num_rows())
}

#[test]
fn older_version_rewrite_reads_every_column_identically() {
    let original = v1_columnar();
    let bytes = v1_with_v2_directory(|data| data, Vec::new());
    let mut output = Vec::new();
    rewrite(&bytes, Arc::new(TrackedBudget::unlimited()), &mut output).unwrap();
    assert_eq!(
        &output[output.len() - 8..output.len() - 4],
        &2u32.to_le_bytes()
    );
    assert_eq!(describe_all(&output), describe_all(&original));
}

#[test]
fn older_version_rewrite_never_reads_the_index() {
    let original = v1_columnar();
    let bytes = v1_with_v2_directory(|data| data, [gigabyte_block(), vec![0; 16]].concat());
    let budget = Arc::new(TrackedBudget::with_limits(&[(
        ScratchOwner::BaseDirectory,
        4096,
    )]));
    let mut output = Vec::with_capacity(4 << 20);
    let measured = measure(false, || rewrite(&bytes, budget.clone(), &mut output));
    measured.result.unwrap();
    assert!(
        measured.largest <= KIB_64,
        "allocated {} bytes",
        measured.largest
    );
    assert_eq!(describe_all(&output), describe_all(&original));
    assert_eq!(budget.total_held(), 0);
}

#[test]
fn older_version_rewrite_refuses_impossible_data_blocks_before_allocating() {
    let mut cases = vec![(huge_count_block(), io::ErrorKind::InvalidData)];
    if cfg!(feature = "zstd-compression") {
        cases.push((gigabyte_block(), io::ErrorKind::OutOfMemory));
    }
    for (bad_block, kind) in cases {
        let bytes = v1_with_v2_directory(|data| [bad_block.clone(), data].concat(), Vec::new());
        let budget = Arc::new(TrackedBudget::with_limits(&[(
            ScratchOwner::BaseDirectory,
            4096,
        )]));
        let mut output = Vec::with_capacity(1 << 20);
        let measured = measure(false, || rewrite(&bytes, budget.clone(), &mut output));
        assert_eq!(measured.result.unwrap_err().kind(), kind);
        assert!(
            measured.largest <= KIB_64,
            "allocated {} bytes",
            measured.largest
        );
        assert_eq!(budget.total_held(), 0);
    }
}

// --- Plain-encoded columns ---

/// The key of a plain-encoded column: the type code with the plain codec bit set.
fn plain_key_of(name: &str, column_type: ColumnType) -> Vec<u8> {
    let mut key = key_of(name, column_type);
    *key.last_mut().unwrap() |= 0x10;
    key
}

/// A columnar file of format version `version` with a hand-built directory.
fn columnar_of_version(version: u32, entries: &[(Vec<u8>, Range<u64>)]) -> Vec<u8> {
    assemble_columnar(&[0u8; 10], &directory_of(entries, 1), 3, version)
}

#[test]
fn stream_lists_plain_columns_only_where_the_version_allows_them() {
    use tantivy_columnar::StrColumnCodec;

    let entries = vec![
        (key_of("a", ColumnType::Str), 0..4),
        (plain_key_of("a", ColumnType::Str), 4..6),
        (plain_key_of("b", ColumnType::Bytes), 6..10),
    ];
    // Version 3 allows the plain codec: each entry is listed with its codec.
    let bytes = columnar_of_version(3, &entries);
    let parts = split_columnar(&bytes);
    let footer = footer_of(&bytes);
    assert_eq!(footer.format_version(), Version::V3);
    let mut stream = BaseDirectoryStream::new(
        &footer,
        parts.column_data.len() as u64,
        OwnedBytes::new(parts.directory),
        Arc::new(TrackedBudget::unlimited()),
    )
    .unwrap();
    let mut listed = Vec::new();
    while stream.advance().unwrap() {
        listed.push((
            stream.column_name().unwrap().to_string(),
            stream.column_type(),
            stream.codec(),
        ));
    }
    assert_eq!(
        listed,
        vec![
            ("a".to_string(), ColumnType::Str, StrColumnCodec::Dictionary),
            ("a".to_string(), ColumnType::Str, StrColumnCodec::Plain),
            ("b".to_string(), ColumnType::Bytes, StrColumnCodec::Plain),
        ]
    );
    // Earlier versions have no plain codec: the key code is refused.
    for version in [1, 2] {
        assert_invalid(stream_entries(
            &columnar_of_version(version, &entries),
            Arc::new(TrackedBudget::unlimited()),
        ));
    }
    // The plain codec bit is only valid on `Str` and `Bytes`.
    assert_invalid(stream_entries(
        &columnar_of_version(3, &[(plain_key_of("a", ColumnType::U64), 0..4)]),
        Arc::new(TrackedBudget::unlimited()),
    ));
}

// The handle of a plain-encoded column carries its codec: it opens as the column the reader
// opens.
#[cfg(feature = "plain_codec")]
#[test]
fn column_handles_open_plain_columns() {
    use tantivy_columnar::{ColumnarReader, DynamicColumn, StrColumnCodec};

    let mut writer = ColumnarWriter::default();
    writer.set_str_column_codec("p", ColumnType::Str, StrColumnCodec::Plain);
    writer.record_str(0, "p", "hello");
    writer.record_str(2, "p", "world");
    writer.record_numerical(1, "n", 7u64);
    let mut bytes = Vec::new();
    writer.serialize(3, None, &mut bytes).unwrap();
    let parts = split_columnar(&bytes);
    let footer = footer_of(&bytes);
    assert_eq!(footer.format_version(), Version::V3);
    let column_data = FileSlice::from(parts.column_data.clone());
    let budget = Arc::new(TrackedBudget::unlimited());
    let mut stream = BaseDirectoryStream::new(
        &footer,
        parts.column_data.len() as u64,
        OwnedBytes::new(parts.directory),
        budget.clone(),
    )
    .unwrap();
    let mut described = Vec::new();
    while stream.advance().unwrap() {
        let handle = stream.column_handle(column_data.clone()).unwrap();
        if stream.codec() == StrColumnCodec::Plain {
            assert!(matches!(handle.open().unwrap(), DynamicColumn::PlainStr(_)));
        }
        described.push((stream.column_name().unwrap().to_string(), describe(&handle)));
    }
    drop(stream);
    assert_eq!(budget.total_held(), 0);
    let reader = ColumnarReader::open(bytes).unwrap();
    let expected: Vec<(String, String)> = reader
        .list_columns()
        .unwrap()
        .into_iter()
        .map(|(name, handle)| (name, describe(&handle)))
        .collect();
    assert_eq!(described, expected);
}
