//! Tests of `ColumnarWriter::record_dictionary_column`.
//!
//! This is an integration test of its own because it installs a counting global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};

use tantivy_columnar::{ColumnType, ColumnarReader, ColumnarWriter, DynamicColumn};

const NULL: u32 = ColumnarWriter::NULL_ORDINAL;

/// Tracks, while counting is on, the heap bytes the current thread holds beyond those it held
/// when counting started, and their peak.
struct CountingAllocator;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    static PEAK_BYTES: Cell<isize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        track(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        track(layout.size() as isize);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        track(new_size as isize - layout.size() as isize);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        track(-(layout.size() as isize));
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn track(delta: isize) {
    let _ = COUNTING.try_with(|counting| {
        if counting.get() {
            let live = LIVE_BYTES.with(|live| {
                live.set(live.get() + delta);
                live.get()
            });
            PEAK_BYTES.with(|peak| peak.set(peak.get().max(live)));
        }
    });
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Runs `f` and returns the peak of the heap bytes it held at once.
fn peak_bytes_of(f: impl FnOnce()) -> usize {
    LIVE_BYTES.with(|live| live.set(0));
    PEAK_BYTES.with(|peak| peak.set(0));
    COUNTING.with(|counting| counting.set(true));
    f();
    COUNTING.with(|counting| counting.set(false));
    PEAK_BYTES.with(Cell::get) as usize
}

/// A dictionary value that counts how often its bytes are read.
struct CountedValue<'a> {
    bytes: Vec<u8>,
    reads: &'a AtomicUsize,
}

impl AsRef<[u8]> for CountedValue<'_> {
    fn as_ref(&self) -> &[u8] {
        self.reads.fetch_add(1, Ordering::Relaxed);
        &self.bytes
    }
}

fn dictionary(num_values: usize) -> Vec<String> {
    let mut values: Vec<String> = (0..num_values).map(|i| format!("value-{i:05}")).collect();
    values.sort();
    values
}

/// Ordinals of a deterministic pseudo-random sequence, with a null every `null_every` rows
/// (never if 0).
fn ordinals(num_rows: usize, num_values: usize, null_every: usize) -> Vec<u32> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..num_rows)
        .map(|row| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if null_every != 0 && row % null_every == null_every - 1 {
                NULL
            } else {
                ((state >> 33) % num_values as u64) as u32
            }
        })
        .collect()
}

/// A column written row by row, through `record_str` or `record_bytes`.
struct RowByRow<'a> {
    name: &'a str,
    column_type: ColumnType,
    values: &'a [String],
    ordinals: &'a [u32],
}

impl RowByRow<'_> {
    fn record(&self, writer: &mut ColumnarWriter) {
        // Makes the column present even if no row has a value.
        writer.record_column_type(self.name, self.column_type, false);
        for (row, &ord) in self.ordinals.iter().enumerate() {
            if ord == NULL {
                continue;
            }
            let value = &self.values[ord as usize];
            match self.column_type {
                ColumnType::Str => writer.record_str(row as u32, self.name, value),
                ColumnType::Bytes => writer.record_bytes(row as u32, self.name, value.as_bytes()),
                _ => unreachable!(),
            }
        }
    }

    fn record_dictionary(&self, writer: &mut ColumnarWriter) {
        writer
            .record_dictionary_column(
                self.name,
                self.column_type,
                self.values,
                self.ordinals.to_vec(),
            )
            .unwrap();
    }
}

fn other_columns(writer: &mut ColumnarWriter, num_rows: u32) {
    for row in 0..num_rows {
        writer.record_numerical(row, "a_number", row as u64 * 3);
        writer.record_numerical(row, "color", -(row as i64));
        if row % 2 == 0 {
            writer.record_str(row, "z_other", if row % 4 == 0 { "x" } else { "y" });
        }
    }
}

fn serialize(writer: &mut ColumnarWriter, num_rows: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    writer.serialize(num_rows, None, &mut bytes).unwrap();
    bytes
}

/// Asserts that writing `columns` with `record_dictionary_column` gives the bytes of writing them
/// row by row, alone and among other columns.
fn assert_identical(columns: &[RowByRow<'_>], num_rows: u32) {
    for with_other_columns in [false, true] {
        let mut row_by_row = ColumnarWriter::default();
        let mut from_dictionary = ColumnarWriter::default();
        if with_other_columns {
            other_columns(&mut row_by_row, num_rows);
            other_columns(&mut from_dictionary, num_rows);
        }
        for column in columns {
            column.record(&mut row_by_row);
            column.record_dictionary(&mut from_dictionary);
        }
        let expected = serialize(&mut row_by_row, num_rows);
        let actual = serialize(&mut from_dictionary, num_rows);
        assert!(
            expected == actual,
            "the columnar differs (other columns: {with_other_columns}, rows: {num_rows})"
        );
    }
}

fn column<'a>(
    name: &'a str,
    column_type: ColumnType,
    values: &'a [String],
    ordinals: &'a [u32],
) -> RowByRow<'a> {
    RowByRow {
        name,
        column_type,
        values,
        ordinals,
    }
}

#[test]
fn identical_to_row_by_row_for_every_value_present() {
    let values = dictionary(300);
    let full = ordinals(5_000, 300, 0);
    assert_identical(&[column("color", ColumnType::Str, &values, &full)], 5_000);
    assert_identical(&[column("color", ColumnType::Bytes, &values, &full)], 5_000);
}

#[test]
fn identical_to_row_by_row_with_nulls() {
    let values = dictionary(50);
    let with_nulls = ordinals(10_000, 50, 7);
    assert_identical(
        &[column("color", ColumnType::Str, &values, &with_nulls)],
        10_000,
    );
    // Rows past the end of the ordinals have no value.
    assert_identical(
        &[column("color", ColumnType::Str, &values, &with_nulls)],
        10_003,
    );
    let mut leading_nulls = ordinals(4_000, 50, 0);
    leading_nulls[..1_000].fill(NULL);
    assert_identical(
        &[column("color", ColumnType::Bytes, &values, &leading_nulls)],
        4_000,
    );
    // Sparse: a value every 100 rows.
    let sparse = ordinals(20_000, 50, 0)
        .into_iter()
        .enumerate()
        .map(|(row, ord)| if row % 100 == 0 { ord } else { NULL })
        .collect::<Vec<_>>();
    assert_identical(
        &[column("color", ColumnType::Str, &values, &sparse)],
        20_000,
    );
}

#[test]
fn identical_to_row_by_row_when_values_are_unreferenced() {
    let values = dictionary(100);
    // Only even ordinals: half the dictionary is left out of the column.
    let even = ordinals(3_000, 50, 5)
        .into_iter()
        .map(|ord| if ord == NULL { NULL } else { ord * 2 })
        .collect::<Vec<_>>();
    assert_identical(&[column("color", ColumnType::Str, &values, &even)], 3_000);
}

#[test]
fn identical_to_row_by_row_for_empty_columns() {
    let values = dictionary(10);
    let all_null = vec![NULL; 500];
    assert_identical(&[column("color", ColumnType::Str, &values, &all_null)], 500);
    assert_identical(&[column("color", ColumnType::Str, &values, &[])], 500);
    assert_identical(&[column("color", ColumnType::Str, &[], &[])], 500);
    assert_identical(&[column("color", ColumnType::Str, &values, &[])], 0);
}

#[test]
fn identical_to_row_by_row_for_several_columns() {
    let values = dictionary(40);
    let other_values = vec![String::new(), "a".to_string(), "b\u{e9}".to_string()];
    let first = ordinals(2_000, 40, 3);
    let second = ordinals(2_000, 3, 0);
    assert_identical(
        &[
            column("color", ColumnType::Str, &values, &first),
            column("color", ColumnType::Bytes, &values, &second),
            column("brand", ColumnType::Str, &other_values, &second),
        ],
        2_000,
    );
}

#[test]
fn the_column_reads_back_its_values() {
    let values = dictionary(20);
    let ords = ordinals(1_000, 20, 4);
    let mut writer = ColumnarWriter::default();
    writer
        .record_dictionary_column("color", ColumnType::Str, &values, ords.clone())
        .unwrap();
    let reader = ColumnarReader::open(serialize(&mut writer, 1_000)).unwrap();
    let handles = reader.read_columns("color").unwrap();
    assert_eq!(handles.len(), 1);
    let Ok(DynamicColumn::Str(column)) = handles[0].open() else {
        panic!("not a Str column");
    };
    let mut buffer = String::new();
    for (row, &ord) in ords.iter().enumerate() {
        let read: Vec<String> = column
            .term_ords(row as u32)
            .map(|term_ord| {
                column.ord_to_str(term_ord, &mut buffer).unwrap();
                buffer.clone()
            })
            .collect();
        let expected: Vec<String> = if ord == NULL {
            Vec::new()
        } else {
            vec![values[ord as usize].clone()]
        };
        assert_eq!(read, expected, "row {row}");
    }
}

#[test]
fn invalid_input_is_refused() {
    let invalid =
        |result: io::Result<()>| result.unwrap_err().kind() == io::ErrorKind::InvalidInput;
    let mut writer = ColumnarWriter::default();
    assert!(invalid(writer.record_dictionary_column(
        "c",
        ColumnType::U64,
        ["a"],
        vec![0]
    )));
    assert!(invalid(writer.record_dictionary_column(
        "c",
        ColumnType::Str,
        ["b", "a"],
        vec![0]
    )));
    assert!(invalid(writer.record_dictionary_column(
        "c",
        ColumnType::Str,
        ["a", "a"],
        vec![0]
    )));
    assert!(invalid(writer.record_dictionary_column(
        "c",
        ColumnType::Str,
        ["a", "b"],
        vec![0, 2]
    )));
    // A `Str` value must be valid UTF-8; a `Bytes` value need not.
    let not_utf8: [&[u8]; 2] = [b"a", b"\xff"];
    assert!(invalid(writer.record_dictionary_column(
        "c",
        ColumnType::Str,
        not_utf8,
        vec![0]
    )));
    // Nothing was recorded by the refused calls.
    assert_eq!(
        serialize(&mut writer, 0),
        serialize(&mut ColumnarWriter::default(), 0)
    );

    // More ordinals than rows.
    let mut writer = ColumnarWriter::default();
    writer
        .record_dictionary_column("c", ColumnType::Str, ["a"], vec![0, 0, 0])
        .unwrap();
    assert!(invalid(writer.serialize(2, None, &mut Vec::new())));

    // The same column twice, or also recorded row by row.
    let mut writer = ColumnarWriter::default();
    writer
        .record_dictionary_column("c", ColumnType::Str, ["a"], vec![0])
        .unwrap();
    writer
        .record_dictionary_column("c", ColumnType::Str, ["b"], vec![0])
        .unwrap();
    assert!(invalid(writer.serialize(1, None, &mut Vec::new())));
    let mut writer = ColumnarWriter::default();
    writer
        .record_dictionary_column("c", ColumnType::Str, ["a"], vec![0])
        .unwrap();
    writer.record_str(0, "c", "a");
    assert!(invalid(writer.serialize(1, None, &mut Vec::new())));
    // The same name with another type is another column.
    let mut writer = ColumnarWriter::default();
    writer
        .record_dictionary_column("c", ColumnType::Str, ["a"], vec![0])
        .unwrap();
    writer
        .record_dictionary_column("c", ColumnType::Bytes, ["a"], vec![0])
        .unwrap();
    writer.record_bytes(0, "d", b"a");
    writer
        .record_dictionary_column("e", ColumnType::Bytes, not_utf8, vec![1])
        .unwrap();
    writer.serialize(1, None, &mut Vec::new()).unwrap();
}

fn invalid(result: io::Result<()>) -> bool {
    result.unwrap_err().kind() == io::ErrorKind::InvalidInput
}

#[test]
fn a_row_id_mapping_is_refused() {
    let mut writer = ColumnarWriter::default();
    writer
        .record_dictionary_column("c", ColumnType::Str, ["a", "b"], vec![1, 0])
        .unwrap();
    let old_to_new_row_ids = [1, 0];
    assert!(invalid(writer.serialize(
        2,
        Some(&old_to_new_row_ids[..]),
        &mut Vec::new()
    )));
    // Without a dictionary column, the mapping is honored as usual.
    let mut writer = ColumnarWriter::default();
    writer.record_str(0, "c", "b");
    writer.record_str(1, "c", "a");
    writer
        .serialize(2, Some(&old_to_new_row_ids[..]), &mut Vec::new())
        .unwrap();
}

#[test]
fn the_columnar_keeps_the_version_without_plain_columns() {
    let mut writer = ColumnarWriter::default();
    writer
        .record_dictionary_column("c", ColumnType::Str, ["a"], vec![0])
        .unwrap();
    let bytes = serialize(&mut writer, 1);
    // The version is the first 4 bytes of the 8-byte footer.
    let version = u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap());
    assert_eq!(version, 2);
}

// A dictionary column is refused next to a plain-encoded column of the same name and type:
// their keys differ, but a reader would see the column twice.
#[cfg(feature = "plain_codec")]
#[test]
fn a_plain_column_of_the_same_name_is_refused() {
    use tantivy_columnar::StrColumnCodec;

    let mut writer = ColumnarWriter::default();
    writer.set_str_column_codec("c", ColumnType::Str, StrColumnCodec::Plain);
    writer.record_str(0, "c", "a");
    writer
        .record_dictionary_column("c", ColumnType::Str, ["a"], vec![0])
        .unwrap();
    assert!(invalid(writer.serialize(1, None, &mut Vec::new())));
}

/// Records and serializes, into a sink, a column of `num_rows` rows over a 1,000-value dictionary
/// (one row in 9 without a value), and returns the peak of the heap bytes it held besides the
/// caller's ordinals, and the reads of dictionary values.
fn cost_of_dictionary_column(num_rows: usize) -> (usize, usize) {
    let reads = AtomicUsize::new(0);
    let values: Vec<CountedValue<'_>> = dictionary(1_000)
        .into_iter()
        .map(|value| CountedValue {
            bytes: value.into_bytes(),
            reads: &reads,
        })
        .collect();
    let ords = ordinals(num_rows, 1_000, 9);
    let mut writer = ColumnarWriter::default();
    let peak = peak_bytes_of(|| {
        writer
            .record_dictionary_column("color", ColumnType::Str, &values, ords)
            .unwrap();
        writer
            .serialize(num_rows as u32, None, &mut io::sink())
            .unwrap();
    });
    (peak, reads.load(Ordering::Relaxed))
}

/// The same, recording the column row by row with `record_str`.
fn peak_bytes_row_by_row(num_rows: usize) -> usize {
    let values = dictionary(1_000);
    let ords = ordinals(num_rows, 1_000, 9);
    let mut writer = ColumnarWriter::default();
    peak_bytes_of(|| {
        column("color", ColumnType::Str, &values, &ords).record(&mut writer);
        writer
            .serialize(num_rows as u32, None, &mut io::sink())
            .unwrap();
    })
}

#[test]
fn the_cost_per_row_is_one_ordinal() {
    // Both sizes span several 65,536-row blocks of the optional index, whose serializer holds the
    // rows of one block at a time.
    const SMALL: usize = 100_000;
    const LARGE: usize = 400_000;
    let (small_peak, small_reads) = cost_of_dictionary_column(SMALL);
    let (large_peak, large_reads) = cost_of_dictionary_column(LARGE);
    // Each dictionary value is read once, whatever the number of rows.
    assert_eq!(small_reads, 1_000);
    assert_eq!(large_reads, 1_000);
    // Besides the caller's ordinals, which the writer takes over, no heap memory is held per
    // row: 4 times the rows hold at most 16 KiB more.
    assert!(
        large_peak <= small_peak + 16 * 1024,
        "peak heap: {small_peak} bytes for {SMALL} rows, {large_peak} for {LARGE} rows"
    );
    // The measure does see per-row memory: recording row by row holds several bytes per row.
    let extra_rows = LARGE - SMALL;
    let row_by_row_extra = peak_bytes_row_by_row(LARGE) - peak_bytes_row_by_row(SMALL);
    assert!(
        row_by_row_extra > 4 * extra_rows,
        "row by row: {row_by_row_extra} more peak heap bytes for {extra_rows} more rows"
    );
}
