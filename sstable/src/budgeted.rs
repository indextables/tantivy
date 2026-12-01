//! Decoding an untrusted sstable under a caller's memory budget.
//!
//! [`Dictionary`](crate::Dictionary) trusts the bytes it opens: it reads the index whole, sizes
//! a decompression buffer from the frame header, and expands a value block to the count it
//! declares. [`BudgetedBlockStream`] instead streams the entries of an sstable whose bytes may
//! be hostile, admitting every allocation sized by those bytes through a [`DecodeBudget`]
//! before making it.
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;
use std::{io, mem};

use common::OwnedBytes;

use crate::{RangeSSTable, SSTable};

/// A caller's admission for the memory a decoder allocates.
///
/// Implementations must not panic.
pub trait DecodeBudget: Send + Sync {
    /// Acquires `bytes` more, atomically, or fails without changing the ledger.
    fn reserve(&self, bytes: usize) -> io::Result<()>;
    /// Returns `bytes` previously acquired. Cannot fail.
    fn release(&self, bytes: usize);
}

const FOOTER_NUM_BYTES: usize = 20;
const BLOCK_LEN_NUM_BYTES: usize = 4;
const VINT_MODE: u8 = 1;
const MAX_VINT_NUM_BYTES: usize = 10;

// Rejected input yields an allocation-free error: a decoder refusing hostile bytes, possibly
// with its budget exhausted, allocates nothing to say so.
fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

/// The bytes `count` elements of `T` take, refusing a size no allocation can have: a
/// `Vec` never exceeds `isize::MAX` bytes, and asking for more panics.
fn layout_num_bytes<T>(count: usize) -> io::Result<usize> {
    count
        .checked_mul(mem::size_of::<T>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(invalid)
}

/// Reads a vint at `*pos`, refusing one that runs past `bytes` or overflows a `u64`.
fn read_vint(bytes: &[u8], pos: &mut usize) -> io::Result<u64> {
    let mut value = 0u64;
    for i in 0..MAX_VINT_NUM_BYTES {
        let byte = *bytes.get(*pos).ok_or_else(invalid)?;
        *pos += 1;
        let payload = u64::from(byte & 127);
        if i == MAX_VINT_NUM_BYTES - 1 && payload > 1 {
            return Err(invalid());
        }
        value |= payload << (7 * i);
        if byte < 128 {
            return Ok(value);
        }
    }
    Err(invalid())
}

/// Bytes reserved for each buffer the stream reuses across blocks. Each only grows, so
/// together they cover the largest block decoded so far.
#[derive(Default)]
struct Reserved {
    decompressed: usize,
    key: usize,
    ranges: usize,
    context: usize,
}
impl Reserved {
    fn total(&self) -> usize {
        self.decompressed + self.key + self.ranges + self.context
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum State {
    Active,
    Finished,
    Failed,
}

/// Streams the entries of an untrusted sstable in key order, under a [`DecodeBudget`].
///
/// The stream reads the sstable's data blocks front to back, one block at a time, and never
/// its index. Every allocation sized by the input is reserved before it is made:
///
/// - a compressed block's decompression buffer, at the bound `zstd` gives for the frame (the
///   content size its header declares or, without one, the bound computed from its block headers).
///   The frame is decompressed into exactly that capacity;
/// - a block's decoded values, at the count the block declares, once that count is checked against
///   the bytes left to encode it;
/// - the rebuilt key, at the block's decoded length, which bounds every key it holds;
/// - for the first compressed block, the zstd decompression context, at
///   [`decompression_context_num_bytes`](Self::decompression_context_num_bytes). The context
///   lives in a buffer the stream allocates, so zstd allocates nothing itself; it decodes
///   frames in one shot, and refuses legacy frames, which would need a context of their own.
///
/// Buffers are reused from block to block, so the stream holds one block's decoded state
/// at a time; its reservation grows to cover the largest block decoded so far and is released
/// in one call when the stream ends, fails or drops.
///
/// Malformed input is refused with [`io::ErrorKind::InvalidData`] before any buffer of the
/// offending size is allocated: a footer or block that runs past the bytes, a frame without a
/// computable bound, one whose bound exceeds `isize::MAX` or that fails to decode within it, a
/// count
/// its bytes cannot encode, an overflowing range, a key that is not strictly greater than the
/// previous one, or a block whose keys and values disagree. A budget refusal is returned as
/// the budget's error. Without the `zstd-compression` feature, a compressed block is refused
/// with [`io::ErrorKind::Unsupported`]. Refusing allocates nothing. After any error the stream
/// is failed and every later [`advance`](Self::advance) errs. The stream never panics.
pub struct BudgetedBlockStream<S: SSTable = RangeSSTable> {
    /// The data blocks not yet read.
    data: OwnedBytes,
    budget: Arc<dyn DecodeBudget>,
    reserved: Reserved,
    state: State,
    /// The current block: a slice of the input, or `decompressed`.
    plain: OwnedBytes,
    compressed: bool,
    decompressed: Vec<u8>,
    /// Position of the next key in the current block.
    cursor: usize,
    key: Vec<u8>,
    has_key: bool,
    ranges: Vec<Range<u64>>,
    /// Index of the next entry's value in `ranges`.
    next_value: usize,
    /// The storage of a static zstd decompression context, once a compressed block needs one.
    /// `u64` elements give it the 8-byte alignment zstd requires.
    #[cfg(feature = "zstd-compression")]
    context: Vec<u64>,
    _sstable: PhantomData<S>,
}

impl BudgetedBlockStream<RangeSSTable> {
    /// Opens `sstable` for streaming. Reads only its 20-byte footer, refusing one whose index
    /// offset lies past the bytes before it or whose version is not 2 or 3. Allocates nothing.
    pub fn new(sstable: OwnedBytes, budget: Arc<dyn DecodeBudget>) -> io::Result<Self> {
        let bytes = sstable.as_slice();
        let footer_start = bytes
            .len()
            .checked_sub(FOOTER_NUM_BYTES)
            .ok_or_else(invalid)?;
        let footer = &bytes[footer_start..];
        let index_offset = u64::from_le_bytes(footer[0..8].try_into().map_err(|_| invalid())?);
        let version = u32::from_le_bytes(footer[16..20].try_into().map_err(|_| invalid())?);
        if !matches!(version, 2 | 3) {
            return Err(invalid());
        }
        let index_offset = usize::try_from(index_offset)
            .ok()
            .filter(|&offset| offset <= footer_start)
            .ok_or_else(invalid)?;
        Ok(BudgetedBlockStream {
            // Empty views share the input's storage: `OwnedBytes::empty` would allocate.
            plain: sstable.slice(0..0),
            data: sstable.slice(0..index_offset),
            budget,
            reserved: Reserved::default(),
            state: State::Active,
            compressed: false,
            decompressed: Vec::new(),
            cursor: 0,
            key: Vec::new(),
            has_key: false,
            ranges: Vec::new(),
            next_value: 0,
            #[cfg(feature = "zstd-compression")]
            context: Vec::new(),
            _sstable: PhantomData,
        })
    }

    /// Advances to the next entry. Returns `false` once every entry has been read.
    pub fn advance(&mut self) -> io::Result<bool> {
        match self.state {
            State::Active => {}
            State::Finished => return Ok(false),
            State::Failed => return Err(invalid()),
        }
        match self.advance_inner() {
            Ok(true) => Ok(true),
            Ok(false) => {
                self.free(State::Finished);
                Ok(false)
            }
            Err(error) => {
                self.free(State::Failed);
                Err(error)
            }
        }
    }

    /// The current entry's key. Empty before the first successful
    /// [`advance`](Self::advance).
    pub fn key(&self) -> &[u8] {
        &self.key
    }

    /// The current entry's byte range. An empty range before the first successful
    /// [`advance`](Self::advance).
    pub fn value(&self) -> &Range<u64> {
        const NONE: &Range<u64> = &(0..0);
        self.next_value
            .checked_sub(1)
            .and_then(|current| self.ranges.get(current))
            .unwrap_or(NONE)
    }

    fn block(&self) -> &[u8] {
        if self.compressed {
            &self.decompressed
        } else {
            self.plain.as_slice()
        }
    }

    fn advance_inner(&mut self) -> io::Result<bool> {
        loop {
            if self.cursor < self.block().len() {
                self.decode_entry()?;
                return Ok(true);
            }
            if self.next_value != self.ranges.len() {
                // The block declared more values than it holds keys.
                return Err(invalid());
            }
            if !self.load_block()? {
                return Ok(false);
            }
        }
    }

    /// Reads the next data block's header and content. Returns `false` at the end marker or
    /// the end of the data blocks.
    fn load_block(&mut self) -> io::Result<bool> {
        let data = self.data.as_slice();
        if data.is_empty() {
            return Ok(false);
        }
        let len_bytes: [u8; BLOCK_LEN_NUM_BYTES] = data
            .get(..BLOCK_LEN_NUM_BYTES)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or_else(invalid)?;
        let block_len = u32::from_le_bytes(len_bytes) as usize;
        if block_len <= 1 {
            // The end marker (the stock reader also ends at a block holding only its flag).
            self.data = self.data.slice(0..0);
            return Ok(false);
        }
        let end = BLOCK_LEN_NUM_BYTES
            .checked_add(block_len)
            .filter(|&end| end <= data.len())
            .ok_or_else(invalid)?;
        let flag = data[BLOCK_LEN_NUM_BYTES];
        let content = self.data.slice(BLOCK_LEN_NUM_BYTES + 1..end);
        self.data = self.data.slice(end..self.data.len());
        match flag {
            0 => {
                self.compressed = false;
                self.plain = content;
            }
            1 => {
                self.plain = content.slice(0..0);
                self.decompress(content.as_slice())?;
                self.compressed = true;
            }
            _ => return Err(invalid()),
        }
        self.load_values()?;
        // Every key of the block is at most its decoded length (see `decode_entry`).
        let block_len = self.block().len();
        self.grow_key(block_len)?;
        Ok(true)
    }

    /// The bytes reserved for the zstd decompression context, before the first compressed
    /// block is decoded: the size zstd gives for a static context (`ZSTD_estimateDCtxSize`).
    /// It stays reserved until the stream ends, fails or drops.
    #[cfg(feature = "zstd-compression")]
    pub fn decompression_context_num_bytes() -> usize {
        zstd_context::num_bytes()
    }

    #[cfg(feature = "zstd-compression")]
    fn decompress(&mut self, frame: &[u8]) -> io::Result<()> {
        // `ZSTD_decompressBound` parses the frame headers only and allocates nothing.
        let bound = zstd::zstd_safe::decompress_bound(frame).map_err(|_| invalid())?;
        let bound = usize::try_from(bound).map_err(|_| invalid())?;
        let bound = layout_num_bytes::<u8>(bound)?;
        if bound > self.decompressed.capacity() {
            // The previous contents are not needed: free them before allocating.
            self.decompressed = Vec::new();
            self.reserve_to(Component::Decompressed, bound)?;
            self.decompressed = Vec::with_capacity(bound);
        }
        self.decompressed.clear();
        self.decompressed.resize(bound, 0);
        if self.context.is_empty() {
            let words = zstd_context::num_bytes().div_ceil(mem::size_of::<u64>());
            let bytes = layout_num_bytes::<u64>(words)?;
            self.reserve_to(Component::Context, bytes)?;
            let mut context = vec![0u64; words];
            zstd_context::init(&mut context)?;
            self.context = context;
        }
        let len = zstd_context::decompress(&mut self.context, &mut self.decompressed, frame)?;
        self.decompressed.truncate(len);
        Ok(())
    }

    #[cfg(not(feature = "zstd-compression"))]
    fn decompress(&mut self, _frame: &[u8]) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }

    /// Decodes the block's range chain, reserving it at its checked count first.
    fn load_values(&mut self) -> io::Result<()> {
        let mut pos = 0;
        let count = read_vint(self.block(), &mut pos)?;
        // Each offset takes at least one byte.
        let remaining = self.block().len() - pos;
        if count > remaining as u64 {
            return Err(invalid());
        }
        let num_ranges = (count as usize).saturating_sub(1);
        if num_ranges > self.ranges.capacity() {
            self.ranges = Vec::new();
            let bytes = layout_num_bytes::<Range<u64>>(num_ranges)?;
            self.reserve_to(Component::Ranges, bytes)?;
            self.ranges = Vec::with_capacity(num_ranges);
        }
        self.ranges.clear();
        let block: &[u8] = if self.compressed {
            &self.decompressed
        } else {
            self.plain.as_slice()
        };
        if count > 0 {
            let mut start = read_vint(block, &mut pos)?;
            for _ in 0..num_ranges {
                let end = start
                    .checked_add(read_vint(block, &mut pos)?)
                    .ok_or_else(invalid)?;
                self.ranges.push(start..end);
                start = end;
            }
        }
        self.cursor = pos;
        self.next_value = 0;
        Ok(())
    }

    /// Ensures the key holds `len` bytes without reallocating, keeping its contents: the
    /// next block's first key is compared with, and may share a prefix with, the current one.
    fn grow_key(&mut self, len: usize) -> io::Result<()> {
        let capacity = self.key.capacity();
        if len <= capacity {
            return Ok(());
        }
        // The old and new keys live together while the contents move.
        let bytes = capacity
            .checked_add(layout_num_bytes::<u8>(len)?)
            .ok_or_else(invalid)?;
        self.reserve_to(Component::Key, bytes)?;
        let mut key = Vec::with_capacity(len);
        key.extend_from_slice(&self.key);
        self.key = key;
        Ok(())
    }

    fn decode_entry(&mut self) -> io::Result<()> {
        let Self {
            plain,
            compressed,
            decompressed,
            cursor,
            key,
            has_key,
            ranges,
            next_value,
            ..
        } = self;
        let block: &[u8] = if *compressed {
            decompressed
        } else {
            plain.as_slice()
        };
        let mut pos = *cursor;
        let header = block[pos];
        pos += 1;
        let (keep, add) = if header == VINT_MODE {
            (read_vint(block, &mut pos)?, read_vint(block, &mut pos)?)
        } else {
            (u64::from(header & 0b1111), u64::from(header >> 4))
        };
        let keep = usize::try_from(keep)
            .ok()
            .filter(|&keep| keep <= key.len())
            .ok_or_else(invalid)?;
        let suffix_end = usize::try_from(add)
            .ok()
            .and_then(|add| pos.checked_add(add))
            .filter(|&end| end <= block.len())
            .ok_or_else(invalid)?;
        let suffix = &block[pos..suffix_end];
        // A key never exceeds its block's length, so the key buffer never reallocates.
        if keep + suffix.len() > block.len() {
            return Err(invalid());
        }
        // The new key shares `key[..keep]`; it is greater iff its suffix is.
        if *has_key && suffix <= &key[keep..] {
            return Err(invalid());
        }
        if *next_value >= ranges.len() {
            return Err(invalid());
        }
        key.truncate(keep);
        key.extend_from_slice(suffix);
        *has_key = true;
        *cursor = suffix_end;
        *next_value += 1;
        Ok(())
    }

    fn reserve_to(&mut self, component: Component, bytes: usize) -> io::Result<()> {
        let reserved = match component {
            Component::Decompressed => &mut self.reserved.decompressed,
            Component::Key => &mut self.reserved.key,
            Component::Ranges => &mut self.reserved.ranges,
            Component::Context => &mut self.reserved.context,
        };
        if bytes > *reserved {
            self.budget.reserve(bytes - *reserved)?;
            *reserved = bytes;
        }
        Ok(())
    }

    /// Frees every buffer, then releases the whole reservation in one call.
    fn free(&mut self, state: State) {
        self.state = state;
        self.plain = self.plain.slice(0..0);
        self.data = self.data.slice(0..0);
        self.decompressed = Vec::new();
        self.key = Vec::new();
        self.ranges = Vec::new();
        self.next_value = 0;
        self.cursor = 0;
        #[cfg(feature = "zstd-compression")]
        {
            self.context = Vec::new();
        }
        let total = mem::take(&mut self.reserved).total();
        if total > 0 {
            self.budget.release(total);
        }
    }
}

#[derive(Clone, Copy)]
// Only a compressed block reserves a decompression buffer and a context.
#[cfg_attr(not(feature = "zstd-compression"), allow(dead_code))]
enum Component {
    Decompressed,
    Key,
    Ranges,
    Context,
}

impl<S: SSTable> Drop for BudgetedBlockStream<S> {
    fn drop(&mut self) {
        // Free the buffers before releasing what covered them.
        self.decompressed = Vec::new();
        self.key = Vec::new();
        self.ranges = Vec::new();
        #[cfg(feature = "zstd-compression")]
        {
            self.context = Vec::new();
        }
        let total = mem::take(&mut self.reserved).total();
        if total > 0 {
            self.budget.release(total);
        }
    }
}

/// A zstd decompression context in caller-provided storage (`ZSTD_initStaticDCtx`): zstd
/// never allocates for it, and reports errors as codes, so refusing a frame allocates
/// nothing.
#[cfg(feature = "zstd-compression")]
mod zstd_context {
    use std::io;

    use zstd::zstd_safe::zstd_sys;

    use super::invalid;

    /// The storage a static context needs: `sizeof(ZSTD_DCtx)`.
    pub(super) fn num_bytes() -> usize {
        // SAFETY: a pure function of the zstd build.
        unsafe { zstd_sys::ZSTD_estimateDCtxSize() }
    }

    /// Initializes a context in `storage`, which must hold at least [`num_bytes`].
    pub(super) fn init(storage: &mut [u64]) -> io::Result<()> {
        let pointer = storage.as_mut_ptr().cast::<std::ffi::c_void>();
        // SAFETY: `storage` is 8-byte aligned, writable for its whole length, and outlives
        // every use of the context, which is only ever reached through it.
        let context = unsafe { zstd_sys::ZSTD_initStaticDCtx(pointer, size_of_val(storage)) };
        // zstd places the context at the start of the storage.
        if context.cast::<std::ffi::c_void>() != pointer {
            return Err(invalid());
        }
        Ok(())
    }

    /// Decompresses every frame of `src` into `dst` with the context [`init`] placed in
    /// `storage`, returning the decoded length. Refuses a frame that does not decode within
    /// `dst`, is corrupt, or is legacy, which a static context cannot decode.
    pub(super) fn decompress(storage: &mut [u64], dst: &mut [u8], src: &[u8]) -> io::Result<usize> {
        let context = storage.as_mut_ptr().cast::<zstd_sys::ZSTD_DCtx>();
        // SAFETY: `context` is the static context `init` placed at the start of `storage`,
        // borrowed mutably here; `dst` and `src` are valid for their lengths.
        let code = unsafe {
            zstd_sys::ZSTD_decompressDCtx(
                context,
                dst.as_mut_ptr().cast(),
                dst.len(),
                src.as_ptr().cast(),
                src.len(),
            )
        };
        // SAFETY: a pure function of its argument.
        if unsafe { zstd_sys::ZSTD_isError(code) } != 0 {
            return Err(invalid());
        }
        Ok(code)
    }
}

#[cfg(test)]
mod tests {
    use super::read_vint;

    #[test]
    fn read_vint_refuses_overflow_and_truncation() {
        let mut pos = 0;
        assert_eq!(read_vint(&[0x7f], &mut pos).unwrap(), 127);
        let max = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01];
        let mut pos = 0;
        assert_eq!(read_vint(&max, &mut pos).unwrap(), u64::MAX);
        assert_eq!(pos, 10);
        let mut over = max;
        over[9] = 0x02;
        assert!(read_vint(&over, &mut 0).is_err());
        assert!(read_vint(&[0xff; 11], &mut 0).is_err());
        assert!(read_vint(&[0x80], &mut 0).is_err());
        assert!(read_vint(&[], &mut 0).is_err());
    }
}
