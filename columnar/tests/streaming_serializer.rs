use std::io;
use std::net::Ipv6Addr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tantivy_columnar::column_index::{
    SerializableColumnIndex, SerializableMultivalueIndex, SerializableOptionalIndex,
};
use tantivy_columnar::{
    ColumnType, ColumnarReader, ColumnarSerializer, ColumnarWriter, DateTime, DictionaryValues,
    DynamicColumn, ScratchBudget, ScratchOwner, StrColumn,
};

#[derive(Default)]
struct Budget {
    live: AtomicUsize,
}
impl ScratchBudget for Budget {
    fn reserve(&self, _: u64, _: ScratchOwner, bytes: usize) -> io::Result<()> {
        self.live.fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }
    fn release(&self, _: u64, _: ScratchOwner, bytes: usize) {
        self.live.fetch_sub(bytes, Ordering::Relaxed);
    }
}

fn ty(values: DictionaryValues<'_>) -> ColumnType {
    match values {
        DictionaryValues::Bool(_) => ColumnType::Bool,
        DictionaryValues::I64(_) => ColumnType::I64,
        DictionaryValues::U64(_) => ColumnType::U64,
        DictionaryValues::F64(_) => ColumnType::F64,
        DictionaryValues::DateTime(_) => ColumnType::DateTime,
        DictionaryValues::IpAddr(_) => ColumnType::IpAddr,
        DictionaryValues::Str(_) => ColumnType::Str,
        DictionaryValues::Bytes(_) => ColumnType::Bytes,
    }
}
fn record(
    writer: &mut ColumnarWriter,
    row: u32,
    name: &str,
    values: DictionaryValues<'_>,
    ord: usize,
) {
    match values {
        DictionaryValues::Bool(v) => writer.record_bool(row, name, v[ord]),
        DictionaryValues::I64(v) => writer.record_numerical(row, name, v[ord]),
        DictionaryValues::U64(v) => writer.record_numerical(row, name, v[ord]),
        DictionaryValues::F64(v) => writer.record_numerical(row, name, v[ord]),
        DictionaryValues::DateTime(v) => writer.record_datetime(row, name, v[ord]),
        DictionaryValues::IpAddr(v) => writer.record_ip_addr(row, name, v[ord]),
        DictionaryValues::Str(v) => writer.record_str(row, name, v[ord]),
        DictionaryValues::Bytes(v) => writer.record_bytes(row, name, v[ord]),
    }
}
fn oracle(name: &str, values: DictionaryValues<'_>, keys: &[u32]) -> Vec<u8> {
    let mut writer = ColumnarWriter::default();
    writer.record_column_type(name, ty(values), false);
    for (row, &ord) in keys.iter().enumerate() {
        if ord != u32::MAX {
            record(&mut writer, row as u32, name, values, ord as usize);
        }
    }
    let mut bytes = Vec::new();
    writer
        .serialize(keys.len() as u32, None, &mut bytes)
        .unwrap();
    bytes
}
fn check_dictionary(values: DictionaryValues<'_>, keys: &[u32]) {
    let expected = oracle("field", values, keys);
    let budget = Arc::new(Budget::default());
    let mut actual = Vec::new();
    let mut serializer = ColumnarSerializer::try_new(&mut actual, budget.clone()).unwrap();
    serializer
        .write_dictionary_column("field", values, &keys, keys.len() as u32)
        .unwrap();
    serializer.finalize(keys.len() as u32).unwrap();
    assert_eq!(budget.live.load(Ordering::Relaxed), 0);
    assert_eq!(
        actual,
        expected,
        "dictionary {:?}, {} rows",
        ty(values),
        keys.len()
    );
    check_existing(&expected, keys.len() as u32);
}
#[test]
fn existing_str_rejects_invalid_utf8_before_emitting_column() {
    let expected = oracle("field", DictionaryValues::Bytes(&[b"\xff"]), &[0]);
    // The same dictionary remains valid when copied as Bytes.
    check_existing(&expected, 1);
    let reader = ColumnarReader::open(expected).unwrap();
    let column = reader.list_columns().unwrap()[0].1.open().unwrap();
    let DynamicColumn::Bytes(bytes) = column else {
        panic!("expected a Bytes column");
    };
    let column = DynamicColumn::Str(StrColumn::wrap(bytes));
    let mut output = Vec::new();
    let mut serializer =
        ColumnarSerializer::try_new(&mut output, Arc::new(Budget::default())).unwrap();
    let result = serializer.write_existing_column("field", &column);
    drop(serializer);
    assert!(result.is_err(), "invalid UTF-8 must be rejected");
    assert!(output.is_empty(), "rejection must precede column emission");
}

fn check_existing(expected: &[u8], rows: u32) {
    let reader = ColumnarReader::open(expected.to_vec()).unwrap();
    let mut actual = Vec::new();
    let mut serializer =
        ColumnarSerializer::try_new(&mut actual, Arc::new(Budget::default())).unwrap();
    for (name, handle) in reader.list_columns().unwrap() {
        serializer
            .write_existing_column(&name, &handle.open().unwrap())
            .unwrap();
    }
    serializer.finalize(rows).unwrap();
    assert_eq!(actual, expected, "native column copy, {rows} rows");
}

#[test]
fn dictionary_every_type_cardinality_and_edges() {
    let dates = [
        DateTime::from_timestamp_nanos(-19),
        DateTime::from_timestamp_nanos(0),
        DateTime::from_timestamp_nanos(i64::MAX),
    ];
    let ips = [
        Ipv6Addr::LOCALHOST,
        Ipv6Addr::from(u128::MAX),
        Ipv6Addr::UNSPECIFIED,
    ];
    let dictionaries = [
        DictionaryValues::Bool(&[false, true, false]),
        DictionaryValues::I64(&[i64::MIN, 0, i64::MAX]),
        DictionaryValues::U64(&[0, 1, u64::MAX]),
        DictionaryValues::F64(&[-0.0, 0.0, f64::NAN]),
        DictionaryValues::DateTime(&dates),
        DictionaryValues::IpAddr(&ips),
        DictionaryValues::Str(&["", "a", "unused"]),
        DictionaryValues::Bytes(&[b"", b"\0\xff", b"unused"]),
    ];
    for values in dictionaries {
        for keys in [
            vec![],
            vec![0],
            vec![u32::MAX],
            vec![2],
            vec![0, 1, 2, 0],
            vec![u32::MAX; 17],
            vec![1, u32::MAX, 0, 1, u32::MAX],
            (0..1025).map(|i| i % 3).collect(),
        ] {
            check_dictionary(values, &keys);
        }
    }
    for values in [
        DictionaryValues::Bool(&[]),
        DictionaryValues::I64(&[]),
        DictionaryValues::U64(&[]),
        DictionaryValues::F64(&[]),
        DictionaryValues::DateTime(&[]),
        DictionaryValues::IpAddr(&[]),
        DictionaryValues::Str(&[]),
        DictionaryValues::Bytes(&[]),
    ] {
        check_dictionary(values, &[]);
        check_dictionary(values, &[u32::MAX; 3]);
    }
    check_dictionary(
        DictionaryValues::F64(&[
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::from_bits(0xfff8000000000001),
        ]),
        &[0, 1, 2],
    );
    check_dictionary(DictionaryValues::Str(&["0", "a", "b", "z"]), &[1, 2]);
    check_dictionary(DictionaryValues::Str(&["a", "b"]), &[0, 1]);
    check_dictionary(DictionaryValues::U64(&[10, 20]), &[0, 1]);
    check_dictionary(DictionaryValues::U64(&[20, 99, 10]), &[2, 0]);
    // Different source dictionaries and unused entries must have identical canonical output.
    assert_eq!(
        oracle("field", DictionaryValues::Str(&["a", "b"]), &[0, 1]),
        oracle(
            "field",
            DictionaryValues::Str(&["0", "a", "b", "z"]),
            &[1, 2]
        )
    );
}

fn index<'a>(
    rows: &'a [u32],
    offsets: &'a [u32],
    num_rows: u32,
    cardinality: usize,
) -> SerializableColumnIndex<'a> {
    match cardinality {
        0 => SerializableColumnIndex::Full,
        1 => SerializableColumnIndex::Optional(SerializableOptionalIndex {
            num_rows,
            non_null_row_ids: Box::new(rows),
        }),
        _ => SerializableColumnIndex::Multivalued(SerializableMultivalueIndex {
            doc_ids_with_values: SerializableOptionalIndex {
                num_rows,
                non_null_row_ids: Box::new(rows),
            },
            start_offsets: Box::new(offsets),
        }),
    }
}

#[test]
fn typed_replay_and_native_every_cardinality() {
    let dates = [
        DateTime::from_timestamp_nanos(-1),
        DateTime::from_timestamp_nanos(9),
        DateTime::from_timestamp_nanos(200),
    ];
    let ips = [
        Ipv6Addr::LOCALHOST,
        Ipv6Addr::from(10u128),
        Ipv6Addr::from(u128::MAX),
    ];
    let dictionaries = [
        DictionaryValues::Bool(&[false, true, false]),
        DictionaryValues::I64(&[-12, 0, 77]),
        DictionaryValues::U64(&[0, 777, u64::MAX]),
        DictionaryValues::F64(&[-0.0, f64::NAN, 0.0]),
        DictionaryValues::DateTime(&dates),
        DictionaryValues::IpAddr(&ips),
        DictionaryValues::Str(&["", "a", "z"]),
        DictionaryValues::Bytes(&[b"", b"a", b"z"]),
    ];
    for values in dictionaries {
        for cardinality in 0..3 {
            let rows: Vec<u32> = if cardinality == 0 {
                vec![0, 1, 2]
            } else {
                vec![1, 3]
            };
            let offsets: Vec<u32> = if cardinality == 2 {
                vec![0, 2, 3]
            } else {
                (0..=rows.len() as u32).collect()
            };
            let num_rows = if cardinality == 0 { 3 } else { 5 };
            let mut writer = ColumnarWriter::default();
            writer.record_column_type("field", ty(values), false);
            for (i, &row) in rows.iter().enumerate() {
                for ord in offsets[i]..offsets[i + 1] {
                    record(&mut writer, row, "field", values, ord as usize);
                }
            }
            let mut expected = Vec::new();
            writer.serialize(num_rows, None, &mut expected).unwrap();
            check_existing(&expected, num_rows);
            let mut actual = Vec::new();
            let mut serializer =
                ColumnarSerializer::try_new(&mut actual, Arc::new(Budget::default())).unwrap();
            let idx = index(&rows, &offsets, num_rows, cardinality);
            let len = *offsets.last().unwrap() as usize;
            macro_rules! typed {
                ($v:expr, $method:ident) => {
                    serializer.$method("field", idx, &&$v[..len]).unwrap()
                };
            }
            match values {
                DictionaryValues::Bool(v) => typed!(v, write_u64_column),
                DictionaryValues::I64(v) => typed!(v, write_u64_column),
                DictionaryValues::U64(v) => typed!(v, write_u64_column),
                DictionaryValues::F64(v) => typed!(v, write_u64_column),
                DictionaryValues::DateTime(v) => typed!(v, write_u64_column),
                DictionaryValues::IpAddr(v) => typed!(v, write_u128_column),
                _ => continue,
            }
            serializer.finalize(num_rows).unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn mixed_sorted_columns_and_codec_boundaries() {
    for count in [0u32, 1, 511, 512, 513, 4096, 65_537] {
        let mut writer = ColumnarWriter::default();
        let fields = [
            ("a", DictionaryValues::I64(&[-1, 10][..])),
            ("a", DictionaryValues::Str(&["a", "b"][..])),
            ("z", DictionaryValues::Bool(&[true, false][..])),
        ];
        let keys: Vec<u32> = (0..count)
            .map(|i| if i % 11 == 0 { u32::MAX } else { i % 2 })
            .collect();
        let mut output = Vec::new();
        let mut serializer =
            ColumnarSerializer::try_new(&mut output, Arc::new(Budget::default())).unwrap();
        for (name, values) in fields {
            writer.record_column_type(name, ty(values), false);
            for (row, &key) in keys.iter().enumerate() {
                if key != u32::MAX {
                    record(&mut writer, row as u32, name, values, key as usize);
                }
            }
            serializer
                .write_dictionary_column(name, values, &&keys[..], count)
                .unwrap();
        }
        // Linear data force the blockwise candidate to win at sufficiently large sizes.
        writer.record_column_type("zz", ColumnType::U64, false);
        for row in 0..count {
            writer.record_numerical(row, "zz", row as u64);
        }
        serializer
            .write_u64_column("zz", SerializableColumnIndex::Full, &(0..count as u64))
            .unwrap();
        serializer.finalize(count).unwrap();
        let mut expected = Vec::new();
        writer.serialize(count, None, &mut expected).unwrap();
        assert_eq!(output, expected, "mixed set: {count}");
        check_existing(&expected, count);
    }
}

#[test]
fn validation_errors_and_failed_sink() {
    let budget = Arc::new(Budget::default());
    let mut serializer = ColumnarSerializer::try_new(io::sink(), budget.clone()).unwrap();
    assert!(
        serializer
            .write_dictionary_column("a", DictionaryValues::U64(&[1]), &&[1][..], 1)
            .is_err()
    );
    assert!(
        serializer
            .write_dictionary_column("a", DictionaryValues::Str(&["b", "a"]), &&[0][..], 1)
            .is_err()
    );
    assert!(
        serializer
            .write_dictionary_column("a", DictionaryValues::U64(&[1]), &&[0][..], 2)
            .is_err()
    );
    serializer
        .write_u64_column("a", SerializableColumnIndex::Full, &&[1u64][..])
        .unwrap();
    assert!(
        serializer
            .write_u64_column("a", SerializableColumnIndex::Full, &&[1u64][..])
            .is_err()
    );
    assert!(
        serializer
            .write_u64_column("0", SerializableColumnIndex::Full, &&[1u64][..])
            .is_err()
    );
    drop(serializer);
    assert_eq!(budget.live.load(Ordering::Relaxed), 0);
    struct Fail;
    impl io::Write for Fail {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut serializer = ColumnarSerializer::try_new(Fail, budget.clone()).unwrap();
    assert!(
        serializer
            .write_u64_column("a", SerializableColumnIndex::Full, &&[1u64][..])
            .is_err()
    );
    assert!(serializer.finalize(1).is_err());
    assert_eq!(budget.live.load(Ordering::Relaxed), 0);
}

#[test]
fn large_dictionaries_and_directory() {
    let strings: Vec<String> = (0..1200)
        .map(|i| format!("{i:08}-{}", "x".repeat(64)))
        .collect();
    let borrowed: Vec<&str> = strings.iter().map(String::as_str).collect();
    let keys: Vec<u32> = (0..1200)
        .map(|i| if i % 13 == 0 { u32::MAX } else { i })
        .collect();
    check_dictionary(DictionaryValues::Str(&borrowed), &keys);
    let ips: Vec<Ipv6Addr> = (0..1200)
        .map(|i| Ipv6Addr::from((i as u128) << 100))
        .collect();
    check_dictionary(DictionaryValues::IpAddr(&ips), &keys);
    let mut writer = ColumnarWriter::default();
    let mut output = Vec::new();
    let mut serializer =
        ColumnarSerializer::try_new(&mut output, Arc::new(Budget::default())).unwrap();
    for i in 0..700 {
        let name = format!("field_{i:08}_{}", "z".repeat(32));
        writer.record_bool(0, &name, true);
        serializer
            .write_u64_column(&name, SerializableColumnIndex::Full, &&[true][..])
            .unwrap();
    }
    serializer.finalize(1).unwrap();
    let mut expected = Vec::new();
    writer.serialize(1, None, &mut expected).unwrap();
    assert_eq!(output, expected);
    check_existing(&expected, 1);
}

#[test]
fn index_validation_and_canonical_cardinality() {
    let values = DictionaryValues::U64(&[2, 3]);
    let expected = oracle("a", values, &[0, 1]);
    for idx in [index(&[0, 1], &[], 2, 1), index(&[0, 1], &[0, 1, 2], 2, 2)] {
        let mut output = Vec::new();
        let mut serializer =
            ColumnarSerializer::try_new(&mut output, Arc::new(Budget::default())).unwrap();
        serializer
            .write_u64_column("a", idx, &&[2u64, 3][..])
            .unwrap();
        serializer.finalize(2).unwrap();
        assert_eq!(output, expected);
    }
    for idx in [
        index(&[1, 0], &[], 2, 1),
        index(&[0, 2], &[], 2, 1),
        index(&[0], &[], 2, 1),
        index(&[0, 1], &[1, 2, 3], 2, 2),
        index(&[0, 1], &[0, 0, 2], 2, 2),
        index(&[0, 1], &[0, 1, 3], 2, 2),
    ] {
        let mut serializer =
            ColumnarSerializer::try_new(io::sink(), Arc::new(Budget::default())).unwrap();
        assert!(
            serializer
                .write_u64_column("a", idx, &&[2u64, 3][..])
                .is_err()
        );
    }
    let mut serializer =
        ColumnarSerializer::try_new(io::sink(), Arc::new(Budget::default())).unwrap();
    serializer
        .write_u64_column("a", SerializableColumnIndex::Full, &&[2u64, 3][..])
        .unwrap();
    assert!(serializer.finalize(3).is_err());
}

#[test]
fn empty_files_and_unsorted_multivalued_native_columns() {
    for rows in [0, 1, 17] {
        let mut expected = Vec::new();
        ColumnarWriter::default()
            .serialize(rows, None, &mut expected)
            .unwrap();
        let mut actual = Vec::new();
        ColumnarSerializer::try_new(&mut actual, Arc::new(Budget::default()))
            .unwrap()
            .finalize(rows)
            .unwrap();
        assert_eq!(actual, expected);
    }
    for values in [
        DictionaryValues::Str(&["a", "b", "z"]),
        DictionaryValues::Bytes(&[b"a", b"b", b"z"]),
        DictionaryValues::I64(&[-1, 2, 9]),
    ] {
        let mut writer = ColumnarWriter::default();
        writer.record_column_type("a", ty(values), false);
        for ord in [2, 0, 2] {
            record(&mut writer, 0, "a", values, ord);
        }
        for ord in [1, 0] {
            record(&mut writer, 2, "a", values, ord);
        }
        let mut expected = Vec::new();
        writer.serialize(4, None, &mut expected).unwrap();
        check_existing(&expected, 4);
    }
}

#[test]
fn completed_output_ranges_are_separate_from_scratch() {
    struct Events {
        budget: Budget,
        next: AtomicUsize,
        ranges: std::sync::Mutex<[Option<(std::ops::Range<u64>, bool)>; 4]>,
    }
    impl ScratchBudget for Events {
        fn reserve(&self, id: u64, owner: ScratchOwner, bytes: usize) -> io::Result<()> {
            self.budget.reserve(id, owner, bytes)
        }
        fn release(&self, id: u64, owner: ScratchOwner, bytes: usize) {
            self.budget.release(id, owner, bytes);
        }
        fn output_finished(&self, _: u64, range: std::ops::Range<u64>, success: bool) {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            self.ranges.lock().unwrap()[index] = Some((range, success));
        }
    }
    let budget = Arc::new(Events {
        budget: Budget::default(),
        next: AtomicUsize::new(0),
        ranges: std::sync::Mutex::new(std::array::from_fn(|_| None)),
    });
    let mut bytes = Vec::new();
    let mut serializer = ColumnarSerializer::try_new(&mut bytes, budget.clone()).unwrap();
    serializer
        .write_u64_column("a", SerializableColumnIndex::Full, &&[true][..])
        .unwrap();
    serializer
        .write_u64_column("b", SerializableColumnIndex::Full, &&[17u64][..])
        .unwrap();
    serializer.finalize(1).unwrap();
    assert_eq!(budget.next.load(Ordering::Relaxed), 3);
    let events = budget.ranges.lock().unwrap();
    let mut start = 0;
    for (range, success) in events.iter().flatten() {
        assert!(*success);
        assert_eq!(range.start, start);
        start = range.end;
    }
    assert_eq!(start, bytes.len() as u64);
    assert_eq!(budget.budget.live.load(Ordering::Relaxed), 0);
}

/// The format version of a columnar file: the first 4 bytes of its 8-byte version footer.
fn format_version(columnar: &[u8]) -> u32 {
    let footer = &columnar[columnar.len() - 8..];
    u32::from_le_bytes(footer[..4].try_into().unwrap())
}

#[test]
fn the_output_keeps_the_version_without_plain_columns() {
    let mut bytes = Vec::new();
    let mut serializer =
        ColumnarSerializer::try_new(&mut bytes, Arc::new(Budget::default())).unwrap();
    serializer
        .write_dictionary_column(
            "a",
            DictionaryValues::Bytes(&[b"x", b"y"]),
            &&[1u32, 0][..],
            2,
        )
        .unwrap();
    serializer
        .write_dictionary_column("a", DictionaryValues::Str(&["x", "y"]), &&[1u32, 0][..], 2)
        .unwrap();
    serializer
        .write_u64_column("b", SerializableColumnIndex::Full, &&[17u64, 4][..])
        .unwrap();
    serializer.finalize(2).unwrap();
    assert_eq!(format_version(&bytes), 2);
    // No key carries the plain codec flag: every column opens as a dictionary encoded or
    // numerical column.
    let reader = ColumnarReader::open(bytes).unwrap();
    let columns = reader.list_columns().unwrap();
    assert_eq!(columns.len(), 3);
    for (_, handle) in columns {
        assert!(matches!(
            handle.open().unwrap(),
            DynamicColumn::Bytes(_) | DynamicColumn::Str(_) | DynamicColumn::U64(_)
        ));
    }
}

// A plain-encoded column has no dictionary to copy: it is refused before anything is written,
// and the serializer never marks its output as holding plain columns.
#[cfg(feature = "plain_codec")]
#[test]
fn a_plain_encoded_source_column_is_refused() {
    use tantivy_columnar::StrColumnCodec;

    for column_type in [ColumnType::Str, ColumnType::Bytes] {
        let mut writer = ColumnarWriter::default();
        writer.set_str_column_codec("a", column_type, StrColumnCodec::Plain);
        if column_type == ColumnType::Str {
            writer.record_str(0, "a", "x");
        } else {
            writer.record_bytes(0, "a", b"x");
        }
        let mut source = Vec::new();
        writer.serialize(1, None, &mut source).unwrap();
        assert_eq!(format_version(&source), 3);
        let reader = ColumnarReader::open(source).unwrap();
        let column = reader.list_columns().unwrap()[0].1.open().unwrap();
        assert!(matches!(
            column,
            DynamicColumn::PlainStr(_) | DynamicColumn::PlainBytes(_)
        ));

        let budget = Arc::new(Budget::default());
        let mut output = Vec::new();
        let mut serializer = ColumnarSerializer::try_new(&mut output, budget.clone()).unwrap();
        let error = serializer.write_existing_column("a", &column).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        // The refusal leaves the serializer usable and its output a version 2 columnar.
        serializer
            .write_u64_column("b", SerializableColumnIndex::Full, &&[17u64][..])
            .unwrap();
        serializer.finalize(1).unwrap();
        assert_eq!(budget.live.load(Ordering::Relaxed), 0);
        assert_eq!(format_version(&output), 2);
    }
}
