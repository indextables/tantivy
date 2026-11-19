//! Reservation and allocation attribution for immediate serialization.
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The owner of a group of scratch allocations. No group is automatically exempt from
/// the budget. In particular, directory and codec metadata are charged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScratchOwner {
    Directory,
    Column,
    DistinctValues,
    /// Caller-owned output allocations. Capacity for future output and unfinished columns
    /// remain charged by the caller; only completed byte ranges may be excluded.
    Output,
    /// Decoding an existing columnar file's directory: one block's decompression buffer, its
    /// rebuilt key and its decoded ranges, a small fixed handle and, once a block is
    /// compressed, the zstd decompression context
    /// (`sstable::BudgetedBlockStream::decompression_context_num_bytes`).
    BaseDirectory,
}

/// A caller's shared reservation ledger. The same ledger must charge caller-owned keys,
/// replay/source staging, and unfinished output. Methods must not panic.
///
/// Reservations are conservative capacity bounds, **not measurements of live memory**.
/// `enter`/`exit` delimit synchronous allocation scopes: an instrumented allocator can tag
/// each real allocation with `id`, then follow its actual lifetime through deallocation.
/// IDs are unique across serializers. A reservation may cover several allocations owned
/// by one codec or dictionary; it is released only after all of that owner's storage dies.
/// Output writes and caller-provided iterators remain the caller's responsibility.
///
/// `reserve` must atomically acquire `additional` bytes or return an error without changing
/// the ledger. `release` cannot fail. Attribution callbacks must not allocate recursively
/// through the allocator they instrument.
pub trait ScratchBudget: Send + Sync {
    fn reserve(&self, id: u64, owner: ScratchOwner, additional: usize) -> io::Result<()>;
    fn release(&self, id: u64, owner: ScratchOwner, bytes: usize);
    fn enter(&self, _id: u64, _owner: ScratchOwner) {}
    fn exit(&self, _id: u64, _owner: ScratchOwner) {}
    /// Marks the exact output range produced by a column or the final directory/footer.
    /// A failed range is unfinished output, not an allowed memory exclusion.
    fn output_finished(&self, _id: u64, _range: std::ops::Range<u64>, _success: bool) {}
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
pub(crate) fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) struct Reservation {
    budget: Option<Arc<dyn ScratchBudget>>,
    id: u64,
    owner: ScratchOwner,
    bytes: usize,
}

impl Reservation {
    pub(crate) fn new(budget: Option<Arc<dyn ScratchBudget>>, owner: ScratchOwner) -> Self {
        Self {
            budget,
            id: next_id(),
            owner,
            bytes: 0,
        }
    }
    pub(crate) fn grow(&mut self, bytes: usize) -> io::Result<()> {
        if bytes > self.bytes {
            if let Some(budget) = &self.budget {
                budget.reserve(self.id, self.owner, bytes - self.bytes)?;
            }
            self.bytes = bytes;
        }
        Ok(())
    }
    pub(crate) fn grow_by(&mut self, additional: usize) -> io::Result<()> {
        self.grow(checked_bound(self.bytes, additional, 1)?)
    }
    pub(crate) fn enter(&self) -> AllocationScope {
        if let Some(budget) = &self.budget {
            budget.enter(self.id, self.owner);
        }
        AllocationScope {
            budget: self.budget.clone(),
            id: self.id,
            owner: self.owner,
        }
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            budget.release(self.id, self.owner, self.bytes);
        }
    }
}
pub(crate) struct AllocationScope {
    budget: Option<Arc<dyn ScratchBudget>>,
    id: u64,
    owner: ScratchOwner,
}
impl Drop for AllocationScope {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            budget.exit(self.id, self.owner);
        }
    }
}

pub(crate) fn checked_bound(base: usize, count: usize, per_item: usize) -> io::Result<usize> {
    count
        .checked_mul(per_item)
        .and_then(|n| base.checked_add(n))
        .ok_or_else(|| io::ErrorKind::InvalidInput.into())
}

// Includes vector growth/relocation, delta blocks, value blocks, index keys, directory
// output, and the FST builder (20,000 registry cells plus transitions/unfinished nodes).
// `max_key_len` is the longest key inserted. This is an acquisition ceiling, never an
// allocation or a reported memory peak.
pub(crate) fn sstable_bound(
    key_bytes: usize,
    max_key_len: usize,
    entries: usize,
) -> io::Result<usize> {
    let encoded = checked_bound(key_bytes, entries, 21)?;
    let bound = if encoded > 4_000 {
        // Blocks hold about 4,000 bytes, so only here can there be several blocks and an FST.
        let bound = checked_bound(2 * 1024 * 1024, encoded, 128)?;
        checked_bound(bound, fst_stack_bound(max_key_len)?, 1)?
    } else {
        checked_bound(512, encoded, 16)?
    };
    with_compression(bound, encoded)
}

/// As [`sstable_bound`], for a directory that may hold a block per entry: its sstable index
/// then always builds an FST, and each block adds index metadata.
pub(crate) fn sstable_bound_block_per_entry(
    key_bytes: usize,
    max_key_len: usize,
    entries: usize,
) -> io::Result<usize> {
    let bound = if entries > 1 {
        let encoded = checked_bound(key_bytes, entries, 21)?;
        let bound = checked_bound(2 * 1024 * 1024, encoded, 128)?;
        let bound = checked_bound(bound, fst_stack_bound(max_key_len)?, 1)?;
        with_compression(bound, encoded)?.max(sstable_bound(key_bytes, max_key_len, entries)?)
    } else {
        sstable_bound(key_bytes, max_key_len, entries)?
    };
    checked_bound(bound, entries, BLOCK_METADATA_NUM_BYTES)
}

// The FST builder (tantivy-fst 0.5, `raw::build`) keeps a stack of unfinished nodes holding
// one node per byte of the key being added plus one (`UnfinishedNodes::add_suffix`). A node,
// `BuilderNodeUnfinished`, is 64 bytes: a 40-byte `BuilderNode` and a 24-byte
// `Option<LastTransition>`. The stack starts at a capacity of 64 nodes (4 KiB, within the
// fixed allowance), only grows, and doubles when full; a doubling from capacity `c` holds the
// `c` old and `2c` new nodes together and happens only for a key longer than `c - 1` bytes, so
// `c` never exceeds the longest key. The index's keys are block keys, possibly shortened,
// never longer than the longest key inserted.
const FST_STACK_NODE_NUM_BYTES: usize = 64;
const FST_STACK_INITIAL_CAPACITY: usize = 64;
fn fst_stack_bound(max_key_len: usize) -> io::Result<usize> {
    if max_key_len < FST_STACK_INITIAL_CAPACITY {
        return Ok(0);
    }
    checked_bound(0, max_key_len, 3 * FST_STACK_NODE_NUM_BYTES)
}

// A block above 2,048 bytes is compressed with a zstd context of its own, allocated by zstd
// outside the Rust allocator and freed before the next block.
#[cfg(feature = "zstd-compression")]
fn with_compression(bound: usize, encoded: usize) -> io::Result<usize> {
    if encoded > 2048 {
        checked_bound(bound, 1, sstable::zstd_compression_context_num_bytes())
    } else {
        Ok(bound)
    }
}
#[cfg(not(feature = "zstd-compression"))]
fn with_compression(bound: usize, _encoded: usize) -> io::Result<usize> {
    Ok(bound)
}
// A block's index entry, its share of the index's growth, and its block address.
const BLOCK_METADATA_NUM_BYTES: usize = 256;

pub(crate) fn output_scope(budget: &Option<Arc<dyn ScratchBudget>>, id: u64) -> AllocationScope {
    if let Some(budget) = budget {
        budget.enter(id, ScratchOwner::Output);
    }
    AllocationScope {
        budget: budget.clone(),
        id,
        owner: ScratchOwner::Output,
    }
}
