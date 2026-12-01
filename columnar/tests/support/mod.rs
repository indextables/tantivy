//! Shared by the directory stream and appending serializer tests: an instrumented allocator, a
//! recording `ScratchBudget`, and helpers that take columnar files apart and describe their
//! columns.
#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::fmt::Write as _;
use std::io;
use std::ops::Range;
use std::sync::Mutex;

use common::OwnedBytes;
use sstable::{Dictionary, RangeSSTable};
use tantivy_columnar::{
    ColumnType, ColumnarReader, DynamicColumn, DynamicColumnHandle, ScratchBudget, ScratchOwner,
};

// --- Instrumented allocator ---
//
// Within a measurement window it records the largest single allocation and, with coverage on,
// attributes every allocation to the innermost `ScratchBudget::enter` scope and fails when an
// owner's live storage exceeds what it reserved, when an allocation has no owner, or when a
// reservation is released while its storage lives. It never consults what the budget reports
// as a peak.

#[derive(Clone, Copy)]
struct Allocation {
    pointer: usize,
    bytes: usize,
    id: u64,
}
const EMPTY: Allocation = Allocation {
    pointer: 0,
    bytes: 0,
    id: 0,
};
#[derive(Clone, Copy)]
struct Owner {
    id: u64,
    reserved: usize,
    live: usize,
}
const EMPTY_OWNER: Owner = Owner {
    id: 0,
    reserved: 0,
    live: 0,
};
// Live allocations, open-addressed by pointer: the FST builder's registry alone keeps up to
// 20,000 small allocations live while it compiles a long key.
const SLOTS: usize = 1 << 16;
fn slot_of(pointer: usize) -> usize {
    ((pointer >> 4) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize >> (usize::BITS - 16)
}
struct Tracker {
    active: bool,
    coverage: bool,
    live: usize,
    largest: usize,
    failed: Option<&'static str>,
    allocations: [Allocation; SLOTS],
    owners: [Owner; 256],
    stack: [u64; 32],
    depth: usize,
}
impl Tracker {
    const fn new() -> Self {
        Self {
            active: false,
            coverage: false,
            live: 0,
            largest: 0,
            failed: None,
            allocations: [EMPTY; SLOTS],
            owners: [EMPTY_OWNER; 256],
            stack: [0; 32],
            depth: 0,
        }
    }
    fn fail(&mut self, why: &'static str) {
        if self.failed.is_none() {
            self.failed = Some(why);
        }
    }
    fn find(&self, pointer: usize) -> Option<usize> {
        let mut i = slot_of(pointer);
        for _ in 0..SLOTS {
            match self.allocations[i].pointer {
                0 => return None,
                p if p == pointer => return Some(i),
                _ => i = (i + 1) % SLOTS,
            }
        }
        None
    }
    fn insert(&mut self, allocation: Allocation) -> bool {
        let mut i = slot_of(allocation.pointer);
        for _ in 0..SLOTS {
            if self.allocations[i].pointer == 0 {
                self.allocations[i] = allocation;
                return true;
            }
            i = (i + 1) % SLOTS;
        }
        false
    }
    /// Empties slot `i`, shifting back the entries that probed past it.
    fn remove(&mut self, mut i: usize) {
        self.allocations[i] = EMPTY;
        let mut j = i;
        loop {
            j = (j + 1) % SLOTS;
            let pointer = self.allocations[j].pointer;
            if pointer == 0 {
                return;
            }
            let home = slot_of(pointer);
            let stays = if i <= j {
                i < home && home <= j
            } else {
                i < home || home <= j
            };
            if !stays {
                self.allocations[i] = self.allocations[j];
                self.allocations[j] = EMPTY;
                i = j;
            }
        }
    }
    fn allocate(&mut self, pointer: usize, bytes: usize) {
        if !self.active || pointer == 0 {
            return;
        }
        self.largest = self.largest.max(bytes);
        let id = if self.depth == 0 {
            0
        } else {
            self.stack[self.depth - 1]
        };
        if !self.insert(Allocation { pointer, bytes, id }) {
            self.fail("too many live allocations to track");
        }
        self.live += bytes;
        if self.coverage {
            match self.owners.iter_mut().find(|o| o.id == id && id != 0) {
                Some(owner) => {
                    owner.live += bytes;
                    if owner.live > owner.reserved {
                        self.fail("an owner's live storage exceeded its reservation");
                    }
                }
                None => self.fail("an allocation without a reserving owner"),
            }
        }
    }
    fn deallocate(&mut self, pointer: usize) {
        if !self.active {
            return;
        }
        if let Some(slot) = self.find(pointer) {
            let allocation = self.allocations[slot];
            self.remove(slot);
            self.live -= allocation.bytes;
            if self.coverage {
                if let Some(owner) = self
                    .owners
                    .iter_mut()
                    .find(|o| o.id == allocation.id && allocation.id != 0)
                {
                    owner.live -= allocation.bytes;
                } else {
                    self.fail("a deallocation whose owner was already released");
                }
            }
        }
    }
}
thread_local! { static TRACKER: RefCell<Tracker> = const { RefCell::new(Tracker::new()) }; }
pub struct Allocator;
#[global_allocator]
static ALLOCATOR: Allocator = Allocator;
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        let _ = TRACKER.try_with(|t| t.borrow_mut().allocate(p as usize, layout.size()));
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACKER.try_with(|t| t.borrow_mut().allocate(p as usize, layout.size()));
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        let _ = TRACKER.try_with(|t| t.borrow_mut().deallocate(p as usize));
        unsafe { System.dealloc(p, layout) };
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = unsafe { System.realloc(p, layout, new_size) };
        if !new.is_null() {
            let _ = TRACKER.try_with(|t| {
                let mut t = t.borrow_mut();
                if t.active && t.coverage {
                    // Charge old and new storage together, even for an in-place realloc.
                    if let Some(slot) = t.find(p as usize) {
                        let id = t.allocations[slot].id;
                        if t.owners
                            .iter()
                            .any(|o| o.id == id && o.live + new_size > o.reserved)
                        {
                            t.fail("a reallocation exceeded its owner's reservation");
                        }
                    }
                }
                t.deallocate(p as usize);
                t.allocate(new as usize, new_size);
            });
        }
        new
    }
}

pub struct Measured<T> {
    pub result: T,
    /// The largest single allocation made in the window.
    pub largest: usize,
}

/// Runs `f` in a measurement window. With `coverage`, every allocation must belong to a
/// reservation that covers it, and every reservation made in the window must be released.
pub fn measure<T>(coverage: bool, f: impl FnOnce() -> T) -> Measured<T> {
    TRACKER.with(|t| {
        let mut t = t.borrow_mut();
        t.active = true;
        t.coverage = coverage;
        t.live = 0;
        t.largest = 0;
        t.failed = None;
        t.depth = 0;
        t.allocations.fill(EMPTY);
        t.owners.fill(EMPTY_OWNER);
    });
    let result = f();
    let (largest, failed, depth, reserved) = TRACKER.with(|t| {
        let mut t = t.borrow_mut();
        t.active = false;
        (
            t.largest,
            t.failed,
            t.depth,
            t.owners.iter().map(|o| o.reserved).sum::<usize>(),
        )
    });
    assert_eq!(depth, 0, "unbalanced allocation scopes");
    if coverage {
        assert_eq!(reserved, 0, "a reservation outlived the window");
        assert_eq!(failed, None);
    }
    Measured { result, largest }
}

pub const KIB_64: usize = 64 * 1024;

// --- A recording budget ---

const OWNERS: [ScratchOwner; 5] = [
    ScratchOwner::Directory,
    ScratchOwner::Column,
    ScratchOwner::DistinctValues,
    ScratchOwner::Output,
    ScratchOwner::BaseDirectory,
];
fn owner_index(owner: ScratchOwner) -> usize {
    OWNERS.iter().position(|o| *o == owner).unwrap()
}

#[derive(Default)]
struct Ledger {
    held: [usize; 5],
    peak: [usize; 5],
    outputs: Vec<(Range<u64>, bool)>,
}

/// A `ScratchBudget` with a limit per owner, recording what each owner holds.
pub struct TrackedBudget {
    limits: [usize; 5],
    ledger: Mutex<Ledger>,
}
impl TrackedBudget {
    pub fn unlimited() -> Self {
        Self::with_limits(&[])
    }
    pub fn with_limits(limits: &[(ScratchOwner, usize)]) -> Self {
        let mut all = [usize::MAX; 5];
        for &(owner, limit) in limits {
            all[owner_index(owner)] = limit;
        }
        Self {
            limits: all,
            ledger: Mutex::new(Ledger::default()),
        }
    }
    pub fn held(&self, owner: ScratchOwner) -> usize {
        self.ledger.lock().unwrap().held[owner_index(owner)]
    }
    pub fn total_held(&self) -> usize {
        self.ledger.lock().unwrap().held.iter().sum()
    }
    pub fn peak(&self, owner: ScratchOwner) -> usize {
        self.ledger.lock().unwrap().peak[owner_index(owner)]
    }
    pub fn outputs(&self) -> Vec<(Range<u64>, bool)> {
        self.ledger.lock().unwrap().outputs.clone()
    }
}
impl ScratchBudget for TrackedBudget {
    fn reserve(&self, id: u64, owner: ScratchOwner, bytes: usize) -> io::Result<()> {
        let i = owner_index(owner);
        {
            let mut ledger = self.ledger.lock().unwrap();
            let held = ledger.held[i].saturating_add(bytes);
            if held > self.limits[i] {
                return Err(io::ErrorKind::OutOfMemory.into());
            }
            ledger.held[i] = held;
            ledger.peak[i] = ledger.peak[i].max(held);
        }
        TRACKER.with(|t| {
            let mut t = t.borrow_mut();
            if !t.active {
                return;
            }
            let pos = t
                .owners
                .iter()
                .position(|o| o.id == id)
                .or_else(|| t.owners.iter().position(|o| o.id == 0));
            match pos {
                Some(pos) => {
                    t.owners[pos].id = id;
                    t.owners[pos].reserved += bytes;
                }
                None => t.fail("too many owners to track"),
            }
        });
        Ok(())
    }
    fn release(&self, id: u64, owner: ScratchOwner, bytes: usize) {
        self.ledger.lock().unwrap().held[owner_index(owner)] -= bytes;
        TRACKER.with(|t| {
            let mut t = t.borrow_mut();
            if !t.active {
                return;
            }
            if let Some(pos) = t.owners.iter().position(|o| o.id == id) {
                if t.owners[pos].live != 0 {
                    t.fail("a reservation released while its storage lives");
                }
                if t.owners[pos].reserved != bytes {
                    t.fail("a reservation released in part");
                }
                t.owners[pos] = EMPTY_OWNER;
            } else if bytes != 0 {
                t.fail("a release of an unknown reservation");
            }
        });
    }
    fn enter(&self, id: u64, owner: ScratchOwner) {
        TRACKER.with(|t| {
            let mut t = t.borrow_mut();
            if !t.active {
                return;
            }
            // Output is written to presized sinks and must not pose as scratch.
            let id = if owner == ScratchOwner::Output { 0 } else { id };
            let depth = t.depth;
            if depth < t.stack.len() {
                t.stack[depth] = id;
                t.depth += 1;
            } else {
                t.fail("scopes nested too deep");
            }
        });
    }
    fn exit(&self, _: u64, _: ScratchOwner) {
        TRACKER.with(|t| {
            let mut t = t.borrow_mut();
            if t.active {
                if t.depth == 0 {
                    t.fail("an exit without an enter");
                } else {
                    t.depth -= 1;
                }
            }
        });
    }
    fn output_finished(&self, _: u64, range: Range<u64>, success: bool) {
        // The ledger lock may allocate on first use only; this runs with tracking paused.
        let active = TRACKER.with(|t| std::mem::replace(&mut t.borrow_mut().active, false));
        self.ledger.lock().unwrap().outputs.push((range, success));
        TRACKER.with(|t| t.borrow_mut().active = active);
    }
}

// --- Columnar files ---

pub const MAGIC: [u8; 4] = [2, 113, 119, 66];

/// A columnar file taken apart.
pub struct ColumnarParts {
    pub column_data: Vec<u8>,
    pub directory: Vec<u8>,
    pub footer: [u8; 20],
}
pub fn split_columnar(bytes: &[u8]) -> ColumnarParts {
    let n = bytes.len();
    let footer: [u8; 20] = bytes[n - 20..].try_into().unwrap();
    let directory_len = u64::from_le_bytes(footer[..8].try_into().unwrap()) as usize;
    ColumnarParts {
        column_data: bytes[..n - 20 - directory_len].to_vec(),
        directory: bytes[n - 20 - directory_len..n - 20].to_vec(),
        footer,
    }
}
pub fn columnar_footer(directory_len: u64, num_rows: u32, version: u32) -> [u8; 20] {
    let mut footer = [0u8; 20];
    footer[..8].copy_from_slice(&directory_len.to_le_bytes());
    footer[8..12].copy_from_slice(&num_rows.to_le_bytes());
    footer[12..16].copy_from_slice(&version.to_le_bytes());
    footer[16..].copy_from_slice(&MAGIC);
    footer
}
pub fn assemble_columnar(
    column_data: &[u8],
    directory: &[u8],
    num_rows: u32,
    version: u32,
) -> Vec<u8> {
    let mut out = column_data.to_vec();
    out.extend_from_slice(directory);
    out.extend_from_slice(&columnar_footer(directory.len() as u64, num_rows, version));
    out
}

/// A directory sstable from `(key, range)` entries, each block holding `per_block` entries
/// (a block's ranges must form a chain).
pub fn directory_of(entries: &[(Vec<u8>, Range<u64>)], per_block: usize) -> Vec<u8> {
    let mut writer = sstable::Writer::<_, sstable::value::RangeValueWriter>::new(Vec::new());
    for (i, (key, range)) in entries.iter().enumerate() {
        if i > 0 && i % per_block == 0 {
            writer.finish_block().unwrap();
        }
        writer.insert(key, range).unwrap();
    }
    writer.finish().unwrap()
}

pub fn directory_entries(directory: &[u8]) -> Vec<(Vec<u8>, Range<u64>)> {
    let dictionary =
        Dictionary::<RangeSSTable>::from_bytes(OwnedBytes::new(directory.to_vec())).unwrap();
    let mut stream = dictionary.stream().unwrap();
    let mut entries = Vec::new();
    while stream.advance() {
        entries.push((stream.key().to_vec(), stream.value().clone()));
    }
    entries
}

/// The ranges of each data block of a directory, block by block, through the stock block
/// reader. A block's ranges are its chain of offsets taken pairwise.
pub fn directory_blocks(directory: &[u8]) -> Vec<Vec<Range<u64>>> {
    fn vint(bytes: &[u8], pos: &mut usize) -> u64 {
        let mut value = 0u64;
        let mut shift = 0;
        loop {
            let byte = bytes[*pos];
            *pos += 1;
            value |= u64::from(byte & 127) << shift;
            if byte < 128 {
                return value;
            }
            shift += 7;
        }
    }
    let n = directory.len();
    let index_offset = u64::from_le_bytes(directory[n - 20..n - 12].try_into().unwrap()) as usize;
    let mut reader = sstable::BlockReader::new(OwnedBytes::new(directory[..index_offset].to_vec()));
    let mut blocks = Vec::new();
    while reader.read_block().unwrap() {
        let buffer = reader.buffer();
        let mut pos = 0;
        let count = vint(buffer, &mut pos);
        let mut offsets = Vec::new();
        let mut offset = 0u64;
        for _ in 0..count {
            offset += vint(buffer, &mut pos);
            offsets.push(offset);
        }
        blocks.push(offsets.windows(2).map(|w| w[0]..w[1]).collect());
    }
    blocks
}

/// Each data block's decoded length and number of entries.
pub fn directory_block_sizes(directory: &[u8]) -> Vec<(usize, usize)> {
    let n = directory.len();
    let index_offset = u64::from_le_bytes(directory[n - 20..n - 12].try_into().unwrap()) as usize;
    let mut reader = sstable::BlockReader::new(OwnedBytes::new(directory[..index_offset].to_vec()));
    let mut sizes = Vec::new();
    let mut blocks = directory_blocks(directory).into_iter();
    while reader.read_block().unwrap() {
        sizes.push((reader.buffer().len(), blocks.next().unwrap().len()));
    }
    sizes
}

pub fn key_of(name: &str, column_type: ColumnType) -> Vec<u8> {
    let mut key = name.as_bytes().to_vec();
    key.push(0);
    key.push(column_type.to_code());
    key
}

/// A canonical text of a column: its type, cardinality and every row's values, with
/// strings and bytes resolved through the dictionary.
pub fn describe(handle: &DynamicColumnHandle) -> String {
    let column = handle.open().unwrap();
    let mut out = format!("{:?} ", handle.column_type());
    macro_rules! rows {
        ($col:expr) => {{
            let col = $col;
            write!(out, "{:?}:", col.get_cardinality()).unwrap();
            for row in 0..col.num_docs() {
                let values: Vec<_> = col.values_for_doc(row).collect();
                write!(out, "{values:?};").unwrap();
            }
        }};
    }
    match column {
        DynamicColumn::Bool(c) => rows!(c),
        DynamicColumn::I64(c) => rows!(c),
        DynamicColumn::U64(c) => rows!(c),
        DynamicColumn::F64(c) => rows!(c),
        DynamicColumn::IpAddr(c) => rows!(c),
        DynamicColumn::DateTime(c) => rows!(c),
        DynamicColumn::Bytes(c) => {
            write!(out, "{:?}:", c.ords().get_cardinality()).unwrap();
            for row in 0..c.num_rows() {
                for ord in c.term_ords(row) {
                    let mut term = Vec::new();
                    c.ord_to_bytes(ord, &mut term).unwrap();
                    write!(out, "{term:?},").unwrap();
                }
                out.push(';');
            }
        }
        DynamicColumn::Str(c) => {
            write!(out, "{:?}:", c.ords().get_cardinality()).unwrap();
            for row in 0..c.num_rows() {
                for ord in c.term_ords(row) {
                    let mut term = String::new();
                    c.ord_to_str(ord, &mut term).unwrap();
                    write!(out, "{term:?},").unwrap();
                }
                out.push(';');
            }
        }
        #[cfg(feature = "plain_codec")]
        DynamicColumn::PlainBytes(c) => write!(out, "plain:{}", c.num_values()).unwrap(),
        #[cfg(feature = "plain_codec")]
        DynamicColumn::PlainStr(c) => write!(out, "plain:{}", c.num_values()).unwrap(),
    }
    out
}

/// Every column of a columnar file, in directory order: name, type and description.
pub fn describe_all(bytes: &[u8]) -> Vec<(String, String)> {
    let reader = ColumnarReader::open(common::file_slice::FileSlice::from(bytes.to_vec())).unwrap();
    reader
        .list_columns()
        .unwrap()
        .into_iter()
        .map(|(name, handle)| (name, describe(&handle)))
        .collect()
}
