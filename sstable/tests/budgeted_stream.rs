//! `Writer::finish_block` and `BudgetedBlockStream`: decoding an untrusted range sstable
//! without an allocation its budget has not admitted.
//!
//! An instrumented global allocator records the largest single allocation made by this
//! thread while a measurement window is open, independently of what the budget reports.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::OwnedBytes;
use tantivy_sstable::value::RangeValueWriter;
use tantivy_sstable::{BudgetedBlockStream, DecodeBudget, Dictionary, RangeSSTable, Writer};

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    static TOTAL: Cell<usize> = const { Cell::new(0) };
}
struct Allocator;
#[global_allocator]
static ALLOCATOR: Allocator = Allocator;
fn record(bytes: usize) {
    let _ = ARMED.try_with(|armed| {
        if armed.get() {
            let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(bytes)));
            let _ = TOTAL.try_with(|total| total.set(total.get() + bytes));
        }
    });
}
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        unsafe { System.realloc(p, layout, new_size) }
    }
}

/// Runs `f` and returns its result with the largest single allocation it made.
fn largest_allocation<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let (result, largest, _) = allocations(f);
    (result, largest)
}

/// Runs `f` and returns its result with the largest single allocation it made and the sum
/// of every allocation's size (a reallocation counts its new size).
fn allocations<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    LARGEST.with(|l| l.set(0));
    TOTAL.with(|t| t.set(0));
    ARMED.with(|a| a.set(true));
    let result = f();
    ARMED.with(|a| a.set(false));
    (result, LARGEST.with(|l| l.get()), TOTAL.with(|t| t.get()))
}

const KIB_64: usize = 64 * 1024;

/// A budget with a limit, recording what is held and the most ever held.
struct Budget {
    limit: usize,
    held: AtomicUsize,
    peak: AtomicUsize,
}
impl Budget {
    fn new(limit: usize) -> Arc<Budget> {
        Arc::new(Budget {
            limit,
            held: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        })
    }
    fn held(&self) -> usize {
        self.held.load(Ordering::SeqCst)
    }
    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}
impl DecodeBudget for Budget {
    fn reserve(&self, bytes: usize) -> io::Result<()> {
        let mut held = self.held.load(Ordering::SeqCst);
        loop {
            let total = held
                .checked_add(bytes)
                .filter(|&total| total <= self.limit)
                .ok_or_else(|| io::Error::from(io::ErrorKind::OutOfMemory))?;
            match self
                .held
                .compare_exchange(held, total, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => {
                    self.peak.fetch_max(total, Ordering::SeqCst);
                    return Ok(());
                }
                Err(current) => held = current,
            }
        }
    }
    fn release(&self, bytes: usize) {
        self.held.fetch_sub(bytes, Ordering::SeqCst);
    }
}

fn key(i: usize) -> Vec<u8> {
    format!("column-{i:05}\0\x01").into_bytes()
}

type Entry = (Vec<u8>, Range<u64>);

/// A range sstable from the stock writer, with ranges forming one chain.
fn write_sstable(num_keys: usize, block_len: usize) -> (Vec<u8>, Vec<Entry>) {
    let mut writer: Writer<Vec<u8>, RangeValueWriter> = Writer::new(Vec::new());
    writer.set_block_len(block_len);
    let mut entries = Vec::new();
    let mut offset = 0u64;
    for i in 0..num_keys {
        let range = offset..offset + 10 + (i as u64 % 7);
        offset = range.end;
        writer.insert(key(i), &range).unwrap();
        entries.push((key(i), range));
    }
    (writer.finish().unwrap(), entries)
}

fn stream_all(sstable: &[u8], budget: Arc<dyn DecodeBudget>) -> io::Result<Vec<Entry>> {
    let mut stream =
        BudgetedBlockStream::<RangeSSTable>::new(OwnedBytes::new(sstable.to_vec()), budget)?;
    let mut entries = Vec::new();
    while stream.advance()? {
        entries.push((stream.key().to_vec(), stream.value().clone()));
    }
    Ok(entries)
}

fn dictionary_entries(sstable: &[u8]) -> Vec<Entry> {
    let dictionary =
        Dictionary::<RangeSSTable>::from_bytes(OwnedBytes::new(sstable.to_vec())).unwrap();
    let mut stream = dictionary.stream().unwrap();
    let mut entries = Vec::new();
    while stream.advance() {
        entries.push((stream.key().to_vec(), stream.value().clone()));
    }
    entries
}

/// The parts of an sstable: its data blocks (each with its compression flag and content),
/// the index bytes and the footer fields.
struct Parts {
    blocks: Vec<(u8, Vec<u8>)>,
    index: Vec<u8>,
    num_terms: u64,
    version: u32,
}
fn split(sstable: &[u8]) -> Parts {
    let n = sstable.len();
    let index_offset = u64::from_le_bytes(sstable[n - 20..n - 12].try_into().unwrap()) as usize;
    let num_terms = u64::from_le_bytes(sstable[n - 12..n - 4].try_into().unwrap());
    let version = u32::from_le_bytes(sstable[n - 4..].try_into().unwrap());
    let mut blocks = Vec::new();
    let mut pos = 0;
    loop {
        let len = u32::from_le_bytes(sstable[pos..pos + 4].try_into().unwrap()) as usize;
        if len == 0 {
            break;
        }
        blocks.push((sstable[pos + 4], sstable[pos + 5..pos + 4 + len].to_vec()));
        pos += 4 + len;
    }
    assert_eq!(pos + 4, index_offset);
    Parts {
        blocks,
        index: sstable[index_offset..n - 20].to_vec(),
        num_terms,
        version,
    }
}
fn assemble(parts: &Parts) -> Vec<u8> {
    let mut out = Vec::new();
    for (flag, content) in &parts.blocks {
        out.extend_from_slice(&(content.len() as u32 + 1).to_le_bytes());
        out.push(*flag);
        out.extend_from_slice(content);
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let index_offset = out.len() as u64;
    out.extend_from_slice(&parts.index);
    out.extend_from_slice(&index_offset.to_le_bytes());
    out.extend_from_slice(&parts.num_terms.to_le_bytes());
    out.extend_from_slice(&parts.version.to_le_bytes());
    out
}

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

/// An uncompressed block's content: the range chain, then each key's
/// `(keep, suffix)` delta.
fn block_content(offsets: &[u64], keys: &[(usize, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    vint(offsets.len() as u64, &mut out);
    let mut prev = 0;
    for &offset in offsets {
        vint(offset - prev, &mut out);
        prev = offset;
    }
    for &(keep, suffix) in keys {
        out.push(1);
        vint(keep as u64, &mut out);
        vint(suffix.len() as u64, &mut out);
        out.extend_from_slice(suffix);
    }
    out
}

fn sstable_of_blocks(blocks: Vec<Vec<u8>>) -> Vec<u8> {
    assemble(&Parts {
        blocks: blocks.into_iter().map(|b| (0, b)).collect(),
        index: Vec::new(),
        num_terms: 0,
        version: 3,
    })
}

fn assert_invalid<T>(result: io::Result<T>) {
    match result {
        Ok(_) => panic!("expected InvalidData"),
        Err(error) => assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error:?}"),
    }
}

// --- Writer::finish_block ---

#[test]
fn finish_block_starts_a_new_block_and_range_chain() {
    let mut writer: Writer<Vec<u8>, RangeValueWriter> = Writer::new(Vec::new());
    writer.insert(b"a", &(0..10)).unwrap();
    writer.finish_block().unwrap();
    writer.finish_block().unwrap();
    // Not contiguous with the previous range: legal only in a new block.
    writer.insert(b"b", &(20..30)).unwrap();
    writer.insert(b"c", &(30..45)).unwrap();
    writer.finish_block().unwrap();
    writer.insert(b"d", &(5..6)).unwrap();
    let sstable = writer.finish().unwrap();
    let expected = vec![
        (b"a".to_vec(), 0..10),
        (b"b".to_vec(), 20..30),
        (b"c".to_vec(), 30..45),
        (b"d".to_vec(), 5..6),
    ];
    assert_eq!(dictionary_entries(&sstable), expected);
    assert_eq!(split(&sstable).blocks.len(), 3);
    assert_eq!(
        stream_all(&sstable, Budget::new(usize::MAX)).unwrap(),
        expected
    );
}

#[test]
fn finish_block_on_an_empty_block_is_a_no_op() {
    let build = |finish_first: bool| {
        let mut writer: Writer<Vec<u8>, RangeValueWriter> = Writer::new(Vec::new());
        if finish_first {
            writer.finish_block().unwrap();
        }
        writer.insert(b"a", &(0..10)).unwrap();
        writer.insert(b"b", &(10..12)).unwrap();
        writer.finish().unwrap()
    };
    assert_eq!(build(true), build(false));
}

// --- BudgetedBlockStream: valid input ---

#[test]
fn stream_yields_the_entries_the_dictionary_yields() {
    for (num_keys, block_len) in [(0, 4000), (1, 4000), (300, 4000), (300, 64), (1000, 512)] {
        let (sstable, entries) = write_sstable(num_keys, block_len);
        assert_eq!(dictionary_entries(&sstable), entries);
        let budget = Budget::new(usize::MAX);
        assert_eq!(stream_all(&sstable, budget.clone()).unwrap(), entries);
        assert_eq!(budget.held(), 0, "released when the stream drops");
    }
}

#[test]
fn stream_accepts_version_2_footers() {
    let (sstable, entries) = write_sstable(100, 256);
    let mut parts = split(&sstable);
    parts.version = 2;
    assert_eq!(
        stream_all(&assemble(&parts), Budget::new(usize::MAX)).unwrap(),
        entries
    );
}

#[test]
fn stream_never_reads_the_index() {
    let (sstable, entries) = write_sstable(200, 128);
    let mut parts = split(&sstable);
    assert!(!parts.index.is_empty());
    // A block header claiming a huge compressed block, then garbage.
    parts.index = vec![0xff; 64];
    parts.index[4] = 1;
    assert_eq!(
        stream_all(&assemble(&parts), Budget::new(usize::MAX)).unwrap(),
        entries
    );
}

#[test]
fn stream_reserves_one_block_at_a_time() {
    // Same block shape, twice the blocks: the peak reservation does not grow.
    let (small, small_entries) = write_sstable(200, 256);
    let (large, large_entries) = write_sstable(2000, 256);
    let small_budget = Budget::new(usize::MAX);
    let large_budget = Budget::new(usize::MAX);
    assert_eq!(
        stream_all(&small, small_budget.clone()).unwrap(),
        small_entries
    );
    assert_eq!(
        stream_all(&large, large_budget.clone()).unwrap(),
        large_entries
    );
    let largest_block = split(&large)
        .blocks
        .iter()
        .map(|(_, content)| content.len())
        .max()
        .unwrap();
    assert!(large_budget.peak() > 0);
    // The key at most twice the block length while it moves, ranges at 16 bytes each and
    // at most one per byte.
    assert!(
        large_budget.peak() <= largest_block * 18,
        "{}",
        large_budget.peak()
    );
    assert!(large_budget.peak() <= small_budget.peak() * 2);
}

// --- BudgetedBlockStream: footer and block framing ---

#[test]
fn stream_refuses_malformed_footers() {
    let (sstable, _) = write_sstable(10, 4000);
    let budget = Budget::new(usize::MAX);
    for len in [0, 1, 19] {
        assert_invalid(BudgetedBlockStream::<RangeSSTable>::new(
            OwnedBytes::new(vec![0u8; len]),
            budget.clone(),
        ));
    }
    let n = sstable.len();
    for index_offset in [(n - 19) as u64, n as u64, u64::MAX] {
        let mut bad = sstable.clone();
        bad[n - 20..n - 12].copy_from_slice(&index_offset.to_le_bytes());
        assert_invalid(BudgetedBlockStream::<RangeSSTable>::new(
            OwnedBytes::new(bad),
            budget.clone(),
        ));
    }
    for version in [0u32, 1, 4, u32::MAX] {
        let mut bad = sstable.clone();
        bad[n - 4..].copy_from_slice(&version.to_le_bytes());
        assert_invalid(BudgetedBlockStream::<RangeSSTable>::new(
            OwnedBytes::new(bad),
            budget.clone(),
        ));
    }
    assert_eq!(budget.held(), 0);
}

#[test]
fn stream_refuses_a_block_longer_than_the_data() {
    let (sstable, _) = write_sstable(10, 4000);
    // The first block claims to run past the data blocks, into the index.
    let mut bad = sstable.clone();
    bad[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_invalid(stream_all(&bad, Budget::new(usize::MAX)));
    // Fewer than four bytes where a block length is expected.
    let parts = split(&sstable);
    let mut truncated = Vec::new();
    for (flag, content) in &parts.blocks {
        truncated.extend_from_slice(&(content.len() as u32 + 1).to_le_bytes());
        truncated.push(*flag);
        truncated.extend_from_slice(content);
    }
    truncated.extend_from_slice(&[0, 0]);
    let index_offset = truncated.len() as u64;
    truncated.extend_from_slice(&index_offset.to_le_bytes());
    truncated.extend_from_slice(&0u64.to_le_bytes());
    truncated.extend_from_slice(&3u32.to_le_bytes());
    assert_invalid(stream_all(&truncated, Budget::new(usize::MAX)));
}

#[test]
fn stream_refuses_an_unknown_compression_flag() {
    let (sstable, _) = write_sstable(10, 4000);
    let mut parts = split(&sstable);
    parts.blocks[0].0 = 7;
    assert_invalid(stream_all(&assemble(&parts), Budget::new(usize::MAX)));
}

// --- BudgetedBlockStream: block content ---

#[test]
fn stream_refuses_impossible_range_counts_before_allocating() {
    let budget = Budget::new(1 << 20);
    // A count claiming 2^40 ranges in a few bytes.
    let mut content = Vec::new();
    vint(1 << 40, &mut content);
    content.extend_from_slice(&[0, 1, 2]);
    let sstable = sstable_of_blocks(vec![content]);
    let (result, largest) = largest_allocation(|| stream_all(&sstable, budget.clone()));
    assert_invalid(result);
    assert!(largest <= KIB_64, "allocated {largest} bytes");
    assert_eq!(budget.held(), 0);
    // One more range than the bytes can encode.
    let content = block_content(&[0, 5, 9], &[(0, b"a"), (0, b"b")]);
    let mut short = content.clone();
    short[0] = 20;
    assert_invalid(stream_all(&sstable_of_blocks(vec![short]), budget.clone()));
    // A count that does not fit in a vint.
    let content = vec![0xff; 11];
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![content]),
        budget.clone(),
    ));
}

#[test]
fn stream_refuses_overflowing_ranges() {
    let mut content = Vec::new();
    vint(2, &mut content);
    vint(u64::MAX - 1, &mut content);
    vint(5, &mut content);
    content.extend_from_slice(&[1, 0, 1, b'a']);
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![content]),
        Budget::new(usize::MAX),
    ));
}

#[test]
fn stream_refuses_keys_out_of_order_or_repeated() {
    let budget = Budget::new(usize::MAX);
    // Within a block.
    for keys in [
        [(0, &b"b"[..]), (0, &b"a"[..])],
        [(0, &b"ab"[..]), (2, &b""[..])],
        [(0, &b"ab"[..]), (1, &b"a"[..])],
        [(0, &b"ab"[..]), (1, &b"b"[..])],
    ] {
        let content = block_content(&[0, 1, 2], &keys);
        assert_invalid(stream_all(
            &sstable_of_blocks(vec![content]),
            budget.clone(),
        ));
    }
    // Across blocks.
    let first = block_content(&[0, 1], &[(0, b"b")]);
    let second = block_content(&[1, 2], &[(0, b"b")]);
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![first.clone(), second]),
        budget.clone(),
    ));
    let second = block_content(&[1, 2], &[(0, b"a")]);
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![first.clone(), second]),
        budget.clone(),
    ));
    let second = block_content(&[1, 2], &[(0, b"c")]);
    assert_eq!(
        stream_all(&sstable_of_blocks(vec![first, second]), budget.clone()).unwrap(),
        vec![(b"b".to_vec(), 0..1), (b"c".to_vec(), 1..2)]
    );
    assert_eq!(budget.held(), 0);
}

#[test]
fn stream_refuses_keys_and_ranges_that_disagree() {
    let budget = Budget::new(usize::MAX);
    // A key without a range.
    let content = block_content(&[0, 1], &[(0, b"a"), (0, b"b")]);
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![content]),
        budget.clone(),
    ));
    // A range without a key.
    let content = block_content(&[0, 1, 2], &[(0, b"a")]);
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![content]),
        budget.clone(),
    ));
    // A prefix longer than the previous key.
    let content = block_content(&[0, 1, 2], &[(0, b"a"), (3, b"b")]);
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![content]),
        budget.clone(),
    ));
    // A suffix running past the block.
    let mut content = block_content(&[0, 1], &[(0, b"a")]);
    let len = content.len();
    content[len - 2] = 9;
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![content]),
        budget.clone(),
    ));
    // A key longer than its block, kept from the previous block.
    let first = block_content(&[0, 1], &[(0, &[b'a'; 64][..])]);
    let second = block_content(&[1, 2], &[(64, b"b")]);
    assert_invalid(stream_all(
        &sstable_of_blocks(vec![first, second]),
        budget.clone(),
    ));
    assert_eq!(budget.held(), 0);
}

#[test]
fn stream_returns_the_budget_refusal() {
    let (sstable, _) = write_sstable(300, 4000);
    let budget = Budget::new(64);
    let error = stream_all(&sstable, budget.clone()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
    assert_eq!(budget.held(), 0);
}

#[test]
fn stream_fails_once_and_stays_failed() {
    let content = block_content(&[0, 1], &[(0, b"a"), (0, b"b")]);
    let sstable = sstable_of_blocks(vec![content]);
    let budget = Budget::new(usize::MAX);
    let mut stream =
        BudgetedBlockStream::<RangeSSTable>::new(OwnedBytes::new(sstable), budget.clone()).unwrap();
    assert!(stream.advance().unwrap());
    assert!(stream.advance().is_err());
    assert_eq!(budget.held(), 0, "a failure releases the decoded state");
    assert!(stream.advance().is_err());
}

/// Opens `sstable` outside any measurement window, then advances it once inside one.
/// Returns the advance's result, the bytes it allocated, and the most the budget held.
fn first_advance(sstable: Vec<u8>, budget: Arc<Budget>) -> (io::Result<bool>, usize, usize) {
    let mut stream =
        BudgetedBlockStream::<RangeSSTable>::new(OwnedBytes::new(sstable), budget.clone()).unwrap();
    let (result, _, total) = allocations(|| stream.advance());
    (result, total, budget.peak())
}

#[cfg(not(feature = "zstd-compression"))]
#[test]
fn a_compressed_block_without_the_feature_is_refused_without_allocating() {
    let content = block_content(&[0, 1], &[(0, b"a")]);
    let sstable = assemble(&Parts {
        blocks: vec![(1, content)],
        index: Vec::new(),
        num_terms: 0,
        version: 3,
    });
    let budget = Budget::new(usize::MAX);
    let (result, allocated, _) = first_advance(sstable, budget.clone());
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Unsupported);
    assert_eq!(allocated, 0, "the refusal allocated {allocated} bytes");
    assert_eq!(budget.held(), 0);
}

#[cfg(feature = "zstd-compression")]
mod compressed {
    use super::*;

    const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

    /// A frame whose header declares `content_size` (single segment, four-byte size field),
    /// followed by one last raw block of `raw`.
    fn frame_declaring(content_size: u32, raw: &[u8]) -> Vec<u8> {
        let mut frame = ZSTD_MAGIC.to_vec();
        frame.push(0b1010_0000);
        frame.extend_from_slice(&content_size.to_le_bytes());
        let header = 1u32 | ((raw.len() as u32) << 3);
        frame.extend_from_slice(&header.to_le_bytes()[..3]);
        frame.extend_from_slice(raw);
        frame
    }

    /// A frame whose header declares `content_size` in an eight-byte field, followed by one
    /// last raw block of `raw`.
    fn frame_declaring_u64(content_size: u64, raw: &[u8]) -> Vec<u8> {
        let mut frame = ZSTD_MAGIC.to_vec();
        frame.push(0b1110_0000);
        frame.extend_from_slice(&content_size.to_le_bytes());
        let header = 1u32 | ((raw.len() as u32) << 3);
        frame.extend_from_slice(&header.to_le_bytes()[..3]);
        frame.extend_from_slice(raw);
        frame
    }

    fn context_num_bytes() -> usize {
        // SAFETY: a pure function of the zstd build.
        unsafe { zstd::zstd_safe::zstd_sys::ZSTD_estimateDCtxSize() }
    }

    fn compress_without_content_size(data: &[u8]) -> Vec<u8> {
        let mut compressor = zstd::bulk::Compressor::new(3).unwrap();
        compressor
            .set_parameter(zstd::zstd_safe::CParameter::ContentSizeFlag(false))
            .unwrap();
        let frame = compressor.compress(data).unwrap();
        assert!(
            matches!(zstd::zstd_safe::get_frame_content_size(&frame), Ok(None)),
            "the frame declares no content size"
        );
        frame
    }

    fn compressed_sstable(frame: Vec<u8>) -> Vec<u8> {
        assemble(&Parts {
            blocks: vec![(1, frame)],
            index: Vec::new(),
            num_terms: 0,
            version: 3,
        })
    }

    #[test]
    fn stock_writer_blocks_are_compressed() {
        let (sstable, entries) = write_sstable(2000, 4000);
        assert!(split(&sstable).blocks.iter().any(|(flag, _)| *flag == 1));
        let budget = Budget::new(usize::MAX);
        assert_eq!(stream_all(&sstable, budget.clone()).unwrap(), entries);
        assert_eq!(budget.held(), 0);
    }

    #[test]
    fn a_declared_gigabyte_is_refused_before_allocation() {
        let frame = frame_declaring(1 << 30, b"x");
        assert_eq!(zstd::bulk::Decompressor::upper_bound(&frame), Some(1 << 30));
        let budget = Budget::new(1 << 20);
        let sstable = compressed_sstable(frame);
        let (result, largest) = largest_allocation(|| stream_all(&sstable, budget.clone()));
        assert_eq!(result.err().unwrap().kind(), io::ErrorKind::OutOfMemory);
        assert!(largest <= KIB_64, "allocated {largest} bytes");
        assert_eq!(budget.held(), 0);
    }

    #[test]
    fn a_bound_past_the_largest_allocation_is_refused_under_an_admitting_budget() {
        // 2^63 fits in a `usize` but no allocation may exceed `isize::MAX` bytes.
        for declared in [1u64 << 63, (1u64 << 63) | (1 << 62)] {
            let frame = frame_declaring_u64(declared, b"x");
            assert_eq!(
                zstd::bulk::Decompressor::upper_bound(&frame),
                Some(declared as usize)
            );
            let budget = Budget::new(usize::MAX);
            let sstable = compressed_sstable(frame);
            let (result, largest) = largest_allocation(|| stream_all(&sstable, budget.clone()));
            assert_invalid(result);
            assert!(largest <= KIB_64, "allocated {largest} bytes");
            assert_eq!(budget.held(), 0);
        }
    }

    /// An empty frame: its bound is zero, so the context is its only allocation.
    fn empty_frame_sstable() -> Vec<u8> {
        let frame = zstd::bulk::compress(&[], 3).unwrap();
        assert_eq!(zstd::bulk::Decompressor::upper_bound(&frame), Some(0));
        compressed_sstable(frame)
    }

    #[test]
    fn a_zero_budget_refuses_the_decompression_context() {
        let budget = Budget::new(0);
        let (result, largest) =
            largest_allocation(|| stream_all(&empty_frame_sstable(), budget.clone()));
        assert_eq!(result.err().unwrap().kind(), io::ErrorKind::OutOfMemory);
        assert!(largest <= KIB_64, "allocated {largest} bytes");
        assert_eq!(budget.held(), 0);
    }

    /// A budget recording, for each reservation, its size and how many context-sized
    /// allocations preceded it.
    struct OrderBudget {
        reservations: std::sync::Mutex<Vec<(usize, usize)>>,
    }
    impl DecodeBudget for OrderBudget {
        fn reserve(&self, bytes: usize) -> io::Result<()> {
            let seen = LARGEST.with(|l| l.get());
            let before = usize::from(seen >= context_num_bytes());
            ARMED.with(|a| a.set(false));
            self.reservations.lock().unwrap().push((bytes, before));
            ARMED.with(|a| a.set(true));
            Ok(())
        }
        fn release(&self, _: usize) {}
    }

    #[test]
    fn the_decompression_context_is_reserved_before_it_is_created() {
        let context = context_num_bytes();
        assert!(context > KIB_64);
        let budget = Arc::new(OrderBudget {
            reservations: std::sync::Mutex::new(Vec::new()),
        });
        let sstable = empty_frame_sstable();
        let (result, largest) = largest_allocation(|| stream_all(&sstable, budget.clone()));
        // The empty block holds no range count.
        assert_invalid(result);
        let reservations = budget.reservations.lock().unwrap().clone();
        assert_eq!(
            reservations,
            vec![(context, 0)],
            "the context is reserved before any allocation of its size"
        );
        // The context is the stream's own allocation, made after its reservation.
        assert!(largest >= context, "largest allocation {largest}");
        assert_eq!(
            BudgetedBlockStream::<RangeSSTable>::decompression_context_num_bytes(),
            context
        );
    }

    #[test]
    fn the_decompression_context_is_released_on_drop() {
        let (sstable, _) = write_sstable(2000, 4000);
        let budget = Budget::new(usize::MAX);
        let mut stream =
            BudgetedBlockStream::<RangeSSTable>::new(OwnedBytes::new(sstable), budget.clone())
                .unwrap();
        assert!(stream.advance().unwrap());
        assert!(budget.held() >= context_num_bytes());
        drop(stream);
        assert_eq!(budget.held(), 0);
    }

    #[test]
    fn rejected_frames_allocate_only_what_was_reserved() {
        let content = block_content(&[0, 1], &[(0, b"a")]);
        // A frame declaring 100 bytes whose one compressed block is garbage.
        let mut corrupt = ZSTD_MAGIC.to_vec();
        corrupt.push(0b0010_0000);
        corrupt.push(100);
        let header = 1u32 | (2 << 1) | (10 << 3);
        corrupt.extend_from_slice(&header.to_le_bytes()[..3]);
        corrupt.extend_from_slice(&[0xff; 10]);
        assert_eq!(zstd::bulk::Decompressor::upper_bound(&corrupt), Some(100));
        let cases = [
            (
                "decodes past its declared size",
                frame_declaring(2, &content),
            ),
            ("a corrupt block", corrupt),
        ];
        for (case, frame) in cases {
            let budget = Budget::new(usize::MAX);
            let (result, allocated, reserved) =
                first_advance(compressed_sstable(frame), budget.clone());
            assert!(result.is_err(), "{case}");
            assert!(
                allocated <= reserved,
                "{case}: allocated {allocated} bytes, reserved {reserved}"
            );
            assert_eq!(budget.held(), 0, "{case}");
        }
    }

    #[test]
    fn a_computed_bound_above_the_budget_is_refused_before_allocation() {
        let data: Vec<u8> = (0..512 * 1024u32).map(|i| (i % 251) as u8).collect();
        let frame = compress_without_content_size(&data);
        let bound = zstd::bulk::Decompressor::upper_bound(&frame).unwrap();
        assert!(bound >= data.len());
        let budget = Budget::new(KIB_64);
        let sstable = compressed_sstable(frame);
        let (result, largest) = largest_allocation(|| stream_all(&sstable, budget.clone()));
        assert_eq!(result.err().unwrap().kind(), io::ErrorKind::OutOfMemory);
        assert!(largest <= KIB_64, "allocated {largest} bytes");
        assert_eq!(budget.held(), 0);
    }

    #[test]
    fn a_frame_decoding_past_its_declared_size_is_refused() {
        let content = block_content(&[0, 1], &[(0, b"a")]);
        let frame = frame_declaring(2, &content);
        assert_invalid(stream_all(
            &compressed_sstable(frame),
            Budget::new(usize::MAX),
        ));
    }

    #[test]
    fn a_frame_without_a_bound_is_refused() {
        let budget = Budget::new(usize::MAX);
        assert_invalid(stream_all(
            &compressed_sstable(vec![1, 2, 3, 4, 5]),
            budget.clone(),
        ));
        let mut truncated = frame_declaring(4, b"abcd");
        truncated.truncate(truncated.len() - 2);
        assert_invalid(stream_all(&compressed_sstable(truncated), budget.clone()));
        assert_eq!(budget.held(), 0);
    }

    #[test]
    fn a_frame_without_a_content_size_decodes_under_its_computed_bound() {
        let (sstable, entries) = write_sstable(2000, 4000);
        let mut parts = split(&sstable);
        let mut bounds = Vec::new();
        let mut largest_plain = 0;
        for (flag, content) in parts.blocks.iter_mut() {
            let plain = if *flag == 1 {
                zstd::bulk::decompress(content, 1 << 20).unwrap()
            } else {
                content.clone()
            };
            largest_plain = largest_plain.max(plain.len());
            *flag = 1;
            *content = compress_without_content_size(&plain);
            bounds.push(zstd::bulk::Decompressor::upper_bound(content).unwrap());
        }
        let rebuilt = assemble(&parts);
        let largest_bound = *bounds.iter().max().unwrap();
        assert!(largest_bound > largest_plain);
        // The computed bound, plus a block's key (twice its length while it moves), its
        // ranges (16 bytes each, fewer than one per two bytes) and the context.
        let budget = Budget::new(
            largest_bound + 2 * largest_plain + 8 * largest_plain + context_num_bytes(),
        );
        assert_eq!(stream_all(&rebuilt, budget.clone()).unwrap(), entries);
        assert!(budget.peak() >= largest_bound);
        assert_eq!(budget.held(), 0);
    }
}

mod never_panics {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]
        #[test]
        fn corrupted_bytes_never_panic(
            flips in prop::collection::vec((any::<usize>(), any::<u8>()), 1..8),
            truncate in any::<Option<usize>>(),
        ) {
            let (mut sstable, _) = write_sstable(300, 256);
            for (pos, byte) in flips {
                let n = sstable.len();
                sstable[pos % n] = byte;
            }
            if let Some(cut) = truncate {
                let n = sstable.len();
                sstable.truncate(cut % (n + 1));
            }
            let budget = Budget::new(1 << 20);
            let _ = stream_all(&sstable, budget.clone());
            prop_assert_eq!(budget.held(), 0);
        }
    }
}
