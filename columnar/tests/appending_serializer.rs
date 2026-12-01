//! `ColumnarSerializer::try_new_appending`: new columns written after an existing columnar
//! file's column data, with one directory listing the base's columns and the new ones.
mod support;

use std::io;
use std::net::Ipv6Addr;
use std::ops::Range;
use std::sync::Arc;

use common::OwnedBytes;
use common::file_slice::FileSlice;
use support::*;
use tantivy_columnar::{
    ColumnType, ColumnarFooter, ColumnarReader, ColumnarSerializer, ColumnarWriter, DateTime,
    DictionaryValues, DynamicColumn, ScratchBudget, ScratchOwner,
};

const ROWS: u32 = 7;

#[derive(Clone, Copy, Debug)]
enum Card {
    Full,
    Optional,
    Multi,
}
const CARDS: [Card; 3] = [Card::Full, Card::Optional, Card::Multi];
const TYPES: [ColumnType; 8] = [
    ColumnType::Bool,
    ColumnType::I64,
    ColumnType::U64,
    ColumnType::F64,
    ColumnType::DateTime,
    ColumnType::IpAddr,
    ColumnType::Str,
    ColumnType::Bytes,
];

/// A column spec: name, type, cardinality and a salt varying its values.
type Spec = (String, ColumnType, Card, u64);

fn record(writer: &mut ColumnarWriter, (name, ty, card, salt): &Spec) {
    writer.record_column_type(name, *ty, false);
    for row in 0..ROWS {
        let count = match card {
            Card::Full => 1,
            Card::Optional => u64::from(row % 3 != 0),
            Card::Multi => u64::from(row % 3),
        };
        for k in 0..count {
            let v = u64::from(row) * 7 + k * 3 + salt;
            match ty {
                ColumnType::Bool => writer.record_bool(row, name, v % 2 == 0),
                ColumnType::I64 => writer.record_numerical(row, name, v as i64 - 50),
                ColumnType::U64 => writer.record_numerical(row, name, v),
                ColumnType::F64 => writer.record_numerical(row, name, v as f64 * 0.5),
                ColumnType::DateTime => {
                    writer.record_datetime(row, name, DateTime::from_timestamp_secs(v as i64))
                }
                ColumnType::IpAddr => writer.record_ip_addr(row, name, Ipv6Addr::from(v as u128)),
                ColumnType::Str => writer.record_str(row, name, &format!("s{v}")),
                ColumnType::Bytes => writer.record_bytes(row, name, format!("b{v}").as_bytes()),
            }
        }
    }
}

fn columnar(specs: &[Spec], num_rows: u32) -> Vec<u8> {
    let mut writer = ColumnarWriter::default();
    for spec in specs {
        record(&mut writer, spec);
    }
    let mut bytes = Vec::new();
    writer.serialize(num_rows, None, &mut bytes).unwrap();
    bytes
}

/// The columns of `bytes` named in `names`, opened, in directory order.
fn open_columns(bytes: &[u8], names: &[&str]) -> Vec<(String, DynamicColumn)> {
    let reader = ColumnarReader::open(FileSlice::from(bytes.to_vec())).unwrap();
    reader
        .list_columns()
        .unwrap()
        .into_iter()
        .filter(|(name, _)| names.contains(&name.as_str()))
        .map(|(name, handle)| (name, handle.open().unwrap()))
        .collect()
}

struct Appended {
    combined: Vec<u8>,
    output: Vec<u8>,
}

/// Appends `columns` to `base`, returning the combined file (the base's column data then the
/// output).
fn append(
    base: &[u8],
    columns: &[(String, DynamicColumn)],
    budget: Arc<dyn ScratchBudget>,
) -> io::Result<Appended> {
    let parts = split_columnar(base);
    let footer = ColumnarFooter::parse(&parts.footer)?;
    let mut output = Vec::new();
    let mut serializer = ColumnarSerializer::try_new_appending(
        &mut output,
        budget,
        &footer,
        parts.column_data.len() as u64,
        OwnedBytes::new(parts.directory),
    )?;
    for (name, column) in columns {
        serializer.write_existing_column(name, column)?;
    }
    serializer.finalize(footer.num_rows())?;
    let mut combined = parts.column_data;
    combined.extend_from_slice(&output);
    Ok(Appended { combined, output })
}

/// Splits specs into a base file, the reference file holding every column, and the new
/// columns opened from the reference.
fn scenario(
    base_specs: &[Spec],
    new_specs: &[Spec],
) -> (Vec<u8>, Vec<u8>, Vec<(String, DynamicColumn)>) {
    let base = columnar(base_specs, ROWS);
    let all: Vec<Spec> = base_specs.iter().chain(new_specs).cloned().collect();
    let reference = columnar(&all, ROWS);
    let new_names: Vec<&str> = new_specs.iter().map(|s| s.0.as_str()).collect();
    let mut new_columns = open_columns(&reference, &new_names);
    // A name can be in both sets under different types: keep only the new types.
    new_columns.retain(|(name, column)| {
        new_specs
            .iter()
            .any(|(n, ty, ..)| n == name && *ty == column.column_type())
    });
    assert_eq!(new_columns.len(), new_specs.len());
    (base, reference, new_columns)
}

fn spec(name: &str, ty: ColumnType, card: Card, salt: u64) -> Spec {
    (name.to_string(), ty, card, salt)
}

/// The base entries of a merged directory keep their key bytes and ranges.
fn assert_base_entries_kept(base: &[u8], output: &[u8]) {
    let base_entries = directory_entries(&split_columnar(base).directory);
    let merged = directory_entries(&split_columnar(output).directory);
    for entry in &base_entries {
        assert!(
            merged.contains(entry),
            "{entry:?} missing from the merged directory"
        );
    }
}

// --- Reading the combined file ---

#[test]
fn every_type_and_cardinality_appends_and_reads_back() {
    let mut base_specs = Vec::new();
    let mut new_specs = Vec::new();
    let mut salt = 0;
    for ty in TYPES {
        for card in CARDS {
            salt += 1;
            base_specs.push(spec(&format!("{ty:?}_{card:?}_a"), ty, card, salt));
            new_specs.push(spec(&format!("{ty:?}_{card:?}_b"), ty, card, salt + 100));
        }
    }
    let (base, reference, new_columns) = scenario(&base_specs, &new_specs);
    let budget = Arc::new(TrackedBudget::unlimited());
    let appended = append(&base, &new_columns, budget.clone()).unwrap();
    assert_eq!(describe_all(&appended.combined), describe_all(&reference));
    let reader = ColumnarReader::open(FileSlice::from(appended.combined.clone())).unwrap();
    assert_eq!(reader.num_docs(), ROWS);
    let names: Vec<String> = reader
        .list_columns()
        .unwrap()
        .into_iter()
        .map(|c| c.0)
        .collect();
    let mut sorted = names.clone();
    sorted.sort();
    assert_eq!(names, sorted);
    assert_eq!(names.len(), 48);
    assert_base_entries_kept(&base, &appended.output);
    assert_eq!(budget.total_held(), 0);
    assert!(budget.peak(ScratchOwner::BaseDirectory) > 0);
}

#[test]
fn new_keys_before_between_and_after_base_keys() {
    let base_specs = vec![
        spec("dup", ColumnType::U64, Card::Full, 1),
        spec("json\u{1}a", ColumnType::I64, Card::Optional, 2),
        spec("json\u{1}c", ColumnType::Str, Card::Multi, 3),
        spec("m", ColumnType::F64, Card::Full, 4),
        spec("p", ColumnType::U64, Card::Full, 5),
        spec("pab", ColumnType::U64, Card::Full, 6),
    ];
    let new_specs = vec![
        spec("a", ColumnType::Bool, Card::Full, 10),
        spec("dup", ColumnType::Str, Card::Full, 11),
        spec("dup", ColumnType::Bool, Card::Full, 12),
        spec("json", ColumnType::U64, Card::Full, 13),
        spec("json\u{1}a\u{1}b", ColumnType::U64, Card::Optional, 14),
        spec("json\u{1}b", ColumnType::Bytes, Card::Full, 15),
        spec("pa", ColumnType::U64, Card::Multi, 16),
        spec("pabc", ColumnType::IpAddr, Card::Full, 17),
        spec("zz", ColumnType::DateTime, Card::Optional, 18),
    ];
    let (base, reference, new_columns) = scenario(&base_specs, &new_specs);
    let appended = append(&base, &new_columns, Arc::new(TrackedBudget::unlimited())).unwrap();
    assert_eq!(describe_all(&appended.combined), describe_all(&reference));
    assert_base_entries_kept(&base, &appended.output);
}

/// A base whose directory spans at least three blocks, with a new key before the first,
/// between every adjacent pair and after the last.
/// A long name sharing only a short prefix with its neighbours, so that keys stay long
/// once delta-encoded.
fn base_name(i: u64) -> String {
    format!("{i:03}{}", "x".repeat(150))
}

fn alternating_scenario() -> (Vec<u8>, Vec<u8>, Vec<(String, DynamicColumn)>) {
    let base_specs: Vec<Spec> = (0..120)
        .map(|i| spec(&base_name(i), ColumnType::U64, Card::Full, i))
        .collect();
    let mut new_specs: Vec<Spec> = vec![spec("!", ColumnType::U64, Card::Optional, 1000)];
    new_specs.extend((0..120).map(|i| {
        spec(
            &format!("{}y", base_name(i)),
            ColumnType::I64,
            Card::Multi,
            2000 + i,
        )
    }));
    let (base, reference, new_columns) = scenario(&base_specs, &new_specs);
    assert!(directory_blocks(&split_columnar(&base).directory).len() >= 3);
    (base, reference, new_columns)
}

#[test]
fn alternating_keys_across_blocks_break_the_chain_only_between_blocks() {
    let (base, reference, new_columns) = alternating_scenario();
    let appended = append(&base, &new_columns, Arc::new(TrackedBudget::unlimited())).unwrap();
    assert_eq!(describe_all(&appended.combined), describe_all(&reference));
    assert_base_entries_kept(&base, &appended.output);
    let directory = split_columnar(&appended.output).directory;
    let blocks = directory_blocks(&directory);
    let entries = directory_entries(&directory);
    // Each block decodes to a chain; together the blocks hold every entry's range.
    let decoded: Vec<Range<u64>> = blocks.iter().flatten().cloned().collect();
    let expected: Vec<Range<u64>> = entries.iter().map(|(_, range)| range.clone()).collect();
    assert_eq!(decoded, expected);
    // Base and new entries alternate, so every entry starts a new chain.
    assert_eq!(blocks.len(), entries.len());
}

#[test]
fn a_block_per_entry_fits_the_directory_reservation() {
    let (base, _, new_columns) = alternating_scenario();
    let unlimited = Arc::new(TrackedBudget::unlimited());
    append(&base, &new_columns, unlimited.clone()).unwrap();
    let bound = unlimited.peak(ScratchOwner::Directory);
    let parts = split_columnar(&base);
    let footer = ColumnarFooter::parse(&parts.footer).unwrap();
    let budget = Arc::new(TrackedBudget::with_limits(&[(
        ScratchOwner::Directory,
        bound,
    )]));
    let mut output = Vec::with_capacity(4 << 20);
    let column_data_len = parts.column_data.len() as u64;
    let directory = OwnedBytes::new(parts.directory);
    let measured = measure(true, || {
        let mut serializer = ColumnarSerializer::try_new_appending(
            &mut output,
            budget.clone(),
            &footer,
            column_data_len,
            directory,
        )?;
        for (name, column) in &new_columns {
            serializer.write_existing_column(name, column)?;
        }
        serializer.finalize(ROWS)
    });
    measured.result.unwrap();
    assert_eq!(budget.total_held(), 0);
}

#[test]
fn a_base_whose_chain_already_breaks_keeps_its_ranges() {
    // Blocks of two entries: a gap, then an overlap, between blocks.
    let base_entries = vec![
        (key_of("a", ColumnType::U64), 0..10),
        (key_of("b", ColumnType::U64), 10..20),
        (key_of("c", ColumnType::U64), 5..8),
        (key_of("d", ColumnType::U64), 8..9),
        (key_of("e", ColumnType::U64), 30..40),
        (key_of("f", ColumnType::U64), 40..40),
    ];
    let base = assemble_columnar(&[7u8; 40], &directory_of(&base_entries, 2), ROWS, 2);
    let new_specs = vec![
        spec("aa", ColumnType::U64, Card::Full, 1),
        spec("cc", ColumnType::Str, Card::Optional, 2),
        spec("z", ColumnType::Bool, Card::Multi, 3),
    ];
    let reference = columnar(&new_specs, ROWS);
    let new_columns = open_columns(&reference, &["aa", "cc", "z"]);
    let appended = append(&base, &new_columns, Arc::new(TrackedBudget::unlimited())).unwrap();
    let merged = directory_entries(&split_columnar(&appended.output).directory);
    let keys: Vec<Vec<u8>> = merged.iter().map(|(key, _)| key.clone()).collect();
    let mut expected_keys: Vec<Vec<u8>> = base_entries.iter().map(|(key, _)| key.clone()).collect();
    expected_keys.extend([
        key_of("aa", ColumnType::U64),
        key_of("cc", ColumnType::Str),
        key_of("z", ColumnType::Bool),
    ]);
    expected_keys.sort();
    assert_eq!(keys, expected_keys);
    assert_base_entries_kept(&base, &appended.output);
    // The new columns read as written.
    let reader = ColumnarReader::open(FileSlice::from(appended.combined)).unwrap();
    for (name, _) in &new_columns {
        let handles = reader.read_columns(name).unwrap();
        let expected = ColumnarReader::open(FileSlice::from(reference.clone()))
            .unwrap()
            .read_columns(name)
            .unwrap();
        assert_eq!(describe(&handles[0]), describe(&expected[0]));
    }
}

#[test]
fn an_empty_base_and_an_empty_append() {
    let specs = vec![
        spec("a", ColumnType::U64, Card::Full, 1),
        spec("b", ColumnType::Str, Card::Optional, 2),
    ];
    // Nothing appended: the combined file lists exactly the base's columns.
    let base = columnar(&specs, ROWS);
    let appended = append(&base, &[], Arc::new(TrackedBudget::unlimited())).unwrap();
    assert_eq!(describe_all(&appended.combined), describe_all(&base));
    assert_eq!(
        directory_entries(&split_columnar(&appended.output).directory),
        directory_entries(&split_columnar(&base).directory)
    );
    // An empty base: the combined file lists exactly the new columns.
    let empty = columnar(&[], ROWS);
    let reference = columnar(&specs, ROWS);
    let new_columns = open_columns(&reference, &["a", "b"]);
    let appended = append(&empty, &new_columns, Arc::new(TrackedBudget::unlimited())).unwrap();
    assert_eq!(describe_all(&appended.combined), describe_all(&reference));
    // Both empty.
    let appended = append(&empty, &[], Arc::new(TrackedBudget::unlimited())).unwrap();
    assert!(describe_all(&appended.combined).is_empty());
}

// --- Offsets and accounting ---

#[test]
fn output_ranges_are_offsets_in_the_combined_file() {
    let (base, _, new_columns) = scenario(
        &[spec("a", ColumnType::U64, Card::Full, 1)],
        &[
            spec("b", ColumnType::U64, Card::Full, 2),
            spec("c", ColumnType::Str, Card::Full, 3),
        ],
    );
    let base_len = split_columnar(&base).column_data.len() as u64;
    let budget = Arc::new(TrackedBudget::unlimited());
    let appended = append(&base, &new_columns, budget.clone()).unwrap();
    let outputs = budget.outputs();
    assert_eq!(outputs.len(), 3);
    let mut next = base_len;
    for (range, success) in &outputs {
        assert!(success);
        assert_eq!(range.start, next);
        next = range.end;
    }
    assert_eq!(next, appended.combined.len() as u64);
}

#[test]
fn appending_allocations_stay_within_their_reservations() {
    let (base, _, new_columns) = alternating_scenario();
    let parts = split_columnar(&base);
    let footer = ColumnarFooter::parse(&parts.footer).unwrap();
    let budget = Arc::new(TrackedBudget::unlimited());
    let mut output = Vec::with_capacity(4 << 20);
    let column_data_len = parts.column_data.len() as u64;
    let directory = OwnedBytes::new(parts.directory);
    let measured = measure(true, || {
        let mut serializer = ColumnarSerializer::try_new_appending(
            &mut output,
            budget.clone(),
            &footer,
            column_data_len,
            directory,
        )?;
        for (name, column) in &new_columns {
            serializer.write_existing_column(name, column)?;
        }
        serializer.finalize(ROWS)
    });
    measured.result.unwrap();
    assert_eq!(budget.total_held(), 0);
}

#[test]
fn a_directory_refusal_leaves_the_ledger_unchanged() {
    let (base, _, new_columns) = alternating_scenario();
    for limit in [0, 64, 1024] {
        let budget = Arc::new(TrackedBudget::with_limits(&[(
            ScratchOwner::Directory,
            limit,
        )]));
        let error = append(&base, &new_columns, budget.clone()).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(budget.total_held(), 0);
    }
}

#[test]
fn the_base_directory_reservation_is_released_on_finish_and_failure() {
    let (base, _, new_columns) = alternating_scenario();
    let parts = split_columnar(&base);
    let footer = ColumnarFooter::parse(&parts.footer).unwrap();
    let budget = Arc::new(TrackedBudget::unlimited());
    let mut output = Vec::new();
    let mut serializer = ColumnarSerializer::try_new_appending(
        &mut output,
        budget.clone(),
        &footer,
        parts.column_data.len() as u64,
        OwnedBytes::new(parts.directory.clone()),
    )
    .unwrap();
    serializer
        .write_existing_column(&new_columns[1].0, &new_columns[1].1)
        .unwrap();
    assert!(
        budget.held(ScratchOwner::BaseDirectory) > 0,
        "the stream is mid-directory"
    );
    // A key the base already lists fails the serializer and releases the stream.
    let base_name = base_name(5);
    let base_column = &open_columns(&base, &[&base_name])[0].1;
    assert!(
        serializer
            .write_existing_column(&base_name, base_column)
            .is_err()
    );
    assert_eq!(budget.held(ScratchOwner::BaseDirectory), 0);
    drop(serializer);
    assert_eq!(budget.total_held(), 0);
    // Finishing releases it too.
    let appended = append(&base, &new_columns, budget.clone()).unwrap();
    assert!(!appended.output.is_empty());
    assert_eq!(budget.total_held(), 0);
}

// --- Refusals ---

fn assert_kind<T>(result: io::Result<T>, kind: io::ErrorKind) {
    match result {
        Ok(_) => panic!("expected {kind:?}"),
        Err(error) => assert_eq!(error.kind(), kind, "{error:?}"),
    }
}

fn one_new_column(name: &str, ty: ColumnType) -> (String, DynamicColumn) {
    let reference = columnar(&[spec(name, ty, Card::Full, 1)], ROWS);
    open_columns(&reference, &[name]).remove(0)
}

#[test]
fn a_repeated_key_poisons_the_serializer() {
    let base = columnar(&[spec("a", ColumnType::U64, Card::Full, 1)], ROWS);
    let parts = split_columnar(&base);
    let footer = ColumnarFooter::parse(&parts.footer).unwrap();
    let mut output = Vec::new();
    let mut serializer = ColumnarSerializer::try_new_appending(
        &mut output,
        Arc::new(TrackedBudget::unlimited()),
        &footer,
        parts.column_data.len() as u64,
        OwnedBytes::new(parts.directory),
    )
    .unwrap();
    let (name, column) = one_new_column("a", ColumnType::U64);
    assert!(serializer.write_existing_column(&name, &column).is_err());
    let (name, column) = one_new_column("b", ColumnType::U64);
    assert!(serializer.write_existing_column(&name, &column).is_err());
    assert!(serializer.finalize(ROWS).is_err());
}

#[test]
fn finalize_refuses_another_row_count() {
    let base = columnar(&[spec("a", ColumnType::U64, Card::Full, 1)], ROWS);
    let parts = split_columnar(&base);
    let footer = ColumnarFooter::parse(&parts.footer).unwrap();
    for num_rows in [0, ROWS - 1, ROWS + 1] {
        let mut output = Vec::new();
        let serializer = ColumnarSerializer::try_new_appending(
            &mut output,
            Arc::new(TrackedBudget::unlimited()),
            &footer,
            parts.column_data.len() as u64,
            OwnedBytes::new(parts.directory.clone()),
        )
        .unwrap();
        assert!(serializer.finalize(num_rows).is_err());
    }
}

#[test]
fn construction_refuses_another_version_or_directory_length() {
    let base = columnar(&[spec("a", ColumnType::U64, Card::Full, 1)], ROWS);
    let parts = split_columnar(&base);
    let len = parts.directory.len() as u64;
    let v1 = ColumnarFooter::parse(&columnar_footer(len, ROWS, 1)).unwrap();
    let v2 = ColumnarFooter::parse(&columnar_footer(len, ROWS, 2)).unwrap();
    // The version of a columnar holding plain-encoded columns.
    let v3 = ColumnarFooter::parse(&columnar_footer(len, ROWS, 3)).unwrap();
    let attempt = |footer: &ColumnarFooter, directory: Vec<u8>| {
        ColumnarSerializer::try_new_appending(
            Vec::new(),
            Arc::new(TrackedBudget::unlimited()),
            footer,
            parts.column_data.len() as u64,
            OwnedBytes::new(directory),
        )
        .map(|_| ())
    };
    assert_kind(
        attempt(&v1, parts.directory.clone()),
        io::ErrorKind::InvalidData,
    );
    assert_kind(
        attempt(&v3, parts.directory.clone()),
        io::ErrorKind::InvalidData,
    );
    assert_kind(
        attempt(&v2, parts.directory[1..].to_vec()),
        io::ErrorKind::InvalidData,
    );
    assert_kind(
        attempt(&v2, [parts.directory.clone(), vec![0]].concat()),
        io::ErrorKind::InvalidData,
    );
    attempt(&v2, parts.directory.clone()).unwrap();
}

/// Appends a column after every base key to a hand-built base, and finalizes.
fn append_to_directory(directory: Vec<u8>, column_data_len: usize) -> io::Result<()> {
    let base = assemble_columnar(&vec![0u8; column_data_len], &directory, ROWS, 2);
    let (name, column) = one_new_column("\u{7f}last", ColumnType::U64);
    append(
        &base,
        &[(name, column)],
        Arc::new(TrackedBudget::unlimited()),
    )
    .map(|_| ())
}

/// A directory of hand-encoded uncompressed blocks: `(offsets, keys)` each.
fn raw_directory(blocks: &[(&[u64], &[&[u8]])]) -> Vec<u8> {
    fn vint(mut value: u64, out: &mut Vec<u8>) {
        loop {
            let byte = (value & 127) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 128);
        }
    }
    let mut out = Vec::new();
    for (offsets, keys) in blocks {
        let mut content = Vec::new();
        vint(offsets.len() as u64, &mut content);
        let mut prev = 0u64;
        for &offset in offsets.iter() {
            vint(offset.wrapping_sub(prev), &mut content);
            prev = offset;
        }
        for key in keys.iter() {
            content.push(1);
            vint(0, &mut content);
            vint(key.len() as u64, &mut content);
            content.extend_from_slice(key);
        }
        out.extend_from_slice(&(content.len() as u32 + 1).to_le_bytes());
        out.push(0);
        out.extend_from_slice(&content);
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let index_offset = out.len() as u64;
    out.extend_from_slice(&index_offset.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out
}

#[test]
fn malformed_base_entries_are_refused_without_panicking() {
    let u64_key = |name: &str| key_of(name, ColumnType::U64);
    let refused: Vec<(&str, Vec<u8>)> = vec![
        (
            "range past the column data",
            directory_of(&[(u64_key("a"), 0..11)], 1),
        ),
        (
            "range overflowing u64",
            raw_directory(&[(&[u64::MAX - 1, 4], &[b"a\0\x01"])]),
        ),
        (
            "keys out of order",
            raw_directory(&[(&[0, 1], &[b"b\0\x01"]), (&[1, 2], &[b"a\0\x01"])]),
        ),
        (
            "a repeated key",
            raw_directory(&[(&[0, 1], &[b"a\0\x01"]), (&[1, 2], &[b"a\0\x01"])]),
        ),
        (
            "a key without a type code",
            directory_of(&[(b"a".to_vec(), 0..1)], 1),
        ),
        (
            "a key with an unknown type code",
            directory_of(&[(b"a\0\x09".to_vec(), 0..1)], 1),
        ),
    ];
    for (case, directory) in refused {
        let error = append_to_directory(directory, 10)
            .err()
            .unwrap_or_else(|| panic!("{case}"));
        assert_eq!(
            error.kind(),
            io::ErrorKind::InvalidData,
            "{case}: {error:?}"
        );
    }
    // A range ending before it starts cannot be encoded: ranges are a chain of offsets
    // whose deltas are unsigned, and overflow is refused above.
    append_to_directory(directory_of(&[(u64_key("a"), 3..10)], 1), 10).unwrap();
}

#[test]
fn an_overflowing_offset_is_refused() {
    let directory = directory_of(&[], 1);
    let footer = ColumnarFooter::parse(&columnar_footer(directory.len() as u64, ROWS, 2)).unwrap();
    let (name, column) = one_new_column("a", ColumnType::U64);
    let mut serializer = ColumnarSerializer::try_new_appending(
        Vec::new(),
        Arc::new(TrackedBudget::unlimited()),
        &footer,
        u64::MAX - 1,
        OwnedBytes::new(directory),
    )
    .unwrap();
    assert_kind(
        serializer.write_existing_column(&name, &column),
        io::ErrorKind::InvalidData,
    );
    assert!(serializer.finalize(ROWS).is_err());
}

// --- Budget denial before allocation ---

fn bomb_directory(first_block: Vec<u8>) -> Vec<u8> {
    let mut out = first_block;
    out.extend_from_slice(&0u32.to_le_bytes());
    let index_offset = out.len() as u64;
    out.extend_from_slice(&index_offset.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out
}

#[cfg(feature = "zstd-compression")]
fn compressed_block(frame: &[u8]) -> Vec<u8> {
    let mut block = (frame.len() as u32 + 1).to_le_bytes().to_vec();
    block.push(1);
    block.extend_from_slice(frame);
    block
}

#[test]
fn impossible_base_blocks_are_refused_before_allocation() {
    let mut huge_count = vec![0x80, 0x80, 0x80, 0x80, 0x80, 0x20, 0, 1, 2];
    huge_count.splice(0..0, [10u8, 0, 0, 0, 0]);
    #[allow(unused_mut)]
    let mut cases = vec![(bomb_directory(huge_count), io::ErrorKind::InvalidData)];
    #[cfg(feature = "zstd-compression")]
    {
        // A frame declaring 1 GiB in a few bytes.
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0b1010_0000];
        frame.extend_from_slice(&(1u32 << 30).to_le_bytes());
        frame.extend_from_slice(&[1 | (1 << 3), 0, 0, b'x']);
        cases.push((
            bomb_directory(compressed_block(&frame)),
            io::ErrorKind::OutOfMemory,
        ));
        // A frame without a content size whose computed bound exceeds the budget: a 128 KiB
        // window and five RLE blocks of 128 KiB each, in a few bytes.
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0, 0x38];
        for last in [0u32, 0, 0, 0, 1] {
            let header = last | (1 << 1) | ((128 * 1024) << 3);
            frame.extend_from_slice(&header.to_le_bytes()[..3]);
            frame.push(b'x');
        }
        cases.push((
            bomb_directory(compressed_block(&frame)),
            io::ErrorKind::OutOfMemory,
        ));
        // A frame decoding past its declared size.
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0b1010_0000];
        frame.extend_from_slice(&2u32.to_le_bytes());
        frame.extend_from_slice(&[1 | (8 << 3), 0, 0]);
        frame.extend_from_slice(&[2, 0, 9, 1, 0, 3, b'a', 0]);
        cases.push((
            bomb_directory(compressed_block(&frame)),
            io::ErrorKind::InvalidData,
        ));
    }
    // A compressed block also reserves and allocates the decompression context.
    #[cfg(feature = "zstd-compression")]
    let context =
        sstable::BudgetedBlockStream::<sstable::RangeSSTable>::decompression_context_num_bytes();
    #[cfg(not(feature = "zstd-compression"))]
    let context = 0;
    let (name, column) = one_new_column("z", ColumnType::U64);
    for (directory, kind) in cases {
        let base = assemble_columnar(&[0u8; 16], &directory, ROWS, 2);
        let budget = Arc::new(TrackedBudget::with_limits(&[(
            ScratchOwner::BaseDirectory,
            16 * 1024 + context,
        )]));
        let columns = [(name.clone(), column.clone())];
        let measured = measure(false, || append(&base, &columns, budget.clone()));
        assert_kind(measured.result, kind);
        assert!(
            measured.largest <= KIB_64.max(context),
            "allocated {} bytes",
            measured.largest
        );
        assert_eq!(budget.held(ScratchOwner::BaseDirectory), 0);
        assert_eq!(budget.total_held(), 0);
    }
}

#[test]
fn a_directory_and_footer_ending_past_u64_are_refused() {
    let directory = directory_of(&[], 1);
    let footer = ColumnarFooter::parse(&columnar_footer(directory.len() as u64, ROWS, 2)).unwrap();
    let finalize_at = |base_len: u64| {
        let budget = Arc::new(TrackedBudget::unlimited());
        let mut output = Vec::new();
        let serializer = ColumnarSerializer::try_new_appending(
            &mut output,
            budget.clone(),
            &footer,
            base_len,
            OwnedBytes::new(directory.clone()),
        )
        .unwrap();
        let result = serializer.finalize(ROWS);
        assert_eq!(budget.total_held(), 0);
        (result, output, budget.outputs())
    };
    let (result, output, _) = finalize_at(0);
    result.unwrap();
    let len = output.len() as u64;
    // The output may end exactly at `u64::MAX`.
    let (result, output, outputs) = finalize_at(u64::MAX - len);
    result.unwrap();
    assert_eq!(output.len() as u64, len);
    assert_eq!(outputs, vec![(u64::MAX - len..u64::MAX, true)]);
    for base_len in [u64::MAX - len + 1, u64::MAX - 1, u64::MAX] {
        let (result, output, outputs) = finalize_at(base_len);
        assert_kind(result, io::ErrorKind::InvalidData);
        assert!(output.is_empty(), "nothing is written");
        assert!(outputs.is_empty(), "no output range is reported");
    }
}

// --- Long keys ---

/// Key lengths around the doublings of the FST builder's unfinished-node stack, which holds a
/// node per byte of the key it is adding plus one, from a capacity of 64; then a 1 MiB name.
const LONG_KEY_LENS: [usize; 8] = [63, 64, 65, 65_535, 65_536, 65_537, 131_072, (1 << 20) + 2];

/// A column name whose directory key (the name, `\0`, the type code) is `key_len` bytes.
fn name_of_key_len(letter: char, key_len: usize) -> String {
    std::iter::repeat_n(letter, key_len - 2).collect()
}

/// Runs `f` on a serializer writing into a presized output, with every allocation checked
/// against its owner's reservation. Returns the output.
fn covered(f: impl FnOnce(&mut Vec<u8>, Arc<TrackedBudget>) -> io::Result<()>) -> Vec<u8> {
    let budget = Arc::new(TrackedBudget::unlimited());
    let mut output = Vec::with_capacity(32 << 20);
    let measured = measure(true, || f(&mut output, budget.clone()));
    measured.result.unwrap();
    assert_eq!(budget.total_held(), 0);
    output
}

#[test]
fn a_long_appended_name_fits_the_directory_reservation() {
    // The base's column ends before its column data does: the appended column breaks the
    // chain, so the directory has two blocks and builds an FST over their last keys.
    let base = columnar(&[spec("a", ColumnType::U64, Card::Full, 1)], ROWS);
    let parts = split_columnar(&base);
    let column_data = [parts.column_data.clone(), vec![0; 16]].concat();
    let base = assemble_columnar(&column_data, &parts.directory, ROWS, 2);
    let parts = split_columnar(&base);
    let footer = ColumnarFooter::parse(&parts.footer).unwrap();
    // The writer stores names of at most 65,535 bytes: the column is written under the long
    // name directly.
    let column = one_new_column("x", ColumnType::U64).1;
    for key_len in LONG_KEY_LENS {
        let name = name_of_key_len('b', key_len);
        let directory = OwnedBytes::new(parts.directory.clone());
        let output = covered(|output, budget| {
            let mut serializer = ColumnarSerializer::try_new_appending(
                output,
                budget,
                &footer,
                column_data.len() as u64,
                directory,
            )?;
            serializer.write_existing_column(&name, &column)?;
            serializer.finalize(ROWS)
        });
        let keys: Vec<usize> = directory_entries(&split_columnar(&output).directory)
            .iter()
            .map(|(key, _)| key.len())
            .collect();
        assert_eq!(keys, vec![3, key_len], "{key_len}");
        assert_eq!(
            directory_blocks(&split_columnar(&output).directory).len(),
            2
        );
    }
}

#[test]
fn a_long_name_fits_the_directory_reservation() {
    // The first key overflows its block, so the long key starts a second one.
    let first = name_of_key_len('a', 5_000);
    let column = one_new_column("x", ColumnType::U64).1;
    for key_len in LONG_KEY_LENS {
        let name = name_of_key_len('b', key_len);
        let output = covered(|output, budget| {
            let mut serializer = ColumnarSerializer::try_new(output, budget)?;
            serializer.write_existing_column(&first, &column)?;
            serializer.write_existing_column(&name, &column)?;
            serializer.finalize(ROWS)
        });
        let directory = split_columnar(&output).directory;
        assert_eq!(directory_entries(&directory).len(), 2);
        assert_eq!(directory_blocks(&directory).len(), 2, "{key_len}");
    }
}

#[test]
fn a_long_dictionary_term_fits_the_dictionary_reservation() {
    // The first term overflows its block, so the long term starts a second one.
    let first = vec![b'a'; 5_000];
    let ordinals: Vec<u32> = (0..ROWS).map(|row| row % 2).collect();
    for term_len in LONG_KEY_LENS {
        let term = vec![b'b'; term_len];
        let terms: [&[u8]; 2] = [&first, &term];
        let output = covered(|output, budget| {
            let mut serializer = ColumnarSerializer::try_new(output, budget)?;
            serializer.write_dictionary_column(
                "d",
                DictionaryValues::Bytes(&terms),
                &&ordinals[..],
                ROWS,
            )?;
            serializer.finalize(ROWS)
        });
        let reader = ColumnarReader::open(FileSlice::from(output)).unwrap();
        let column = reader.read_columns("d").unwrap()[0].open().unwrap();
        let DynamicColumn::Bytes(column) = column else {
            panic!("a bytes column")
        };
        let mut read = Vec::new();
        column.ord_to_bytes(1, &mut read).unwrap();
        assert_eq!(read.len(), term_len);
    }
}
