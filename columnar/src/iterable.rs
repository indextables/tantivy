use std::io;
use std::ops::Range;
use std::sync::Arc;

use crate::{ColumnValues, RowId};

/// Length of the blocks [`Iterable::try_for_each_block`] hands out by default.
pub const ITERABLE_BLOCK_LEN: usize = 1024;

/// A replayable value source. Each call must yield an independent iterator with the
/// same contents; serializers may interleave multiple replays. Source implementations
/// are responsible for budgeting any decoder, spool, or iterator storage they allocate.
pub trait Iterable<T = u64> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = T> + '_>;

    /// Calls `sink` on consecutive blocks of values whose concatenation is exactly the
    /// sequence `boxed_iter` yields, stopping at the first error.
    ///
    /// Blocks may have any length, including zero. This lets a consumer pay one dynamic call
    /// per block rather than per value; a source that can decode many values at once (e.g.
    /// with `ColumnValues::get_range`) should override it. The default implementation fills
    /// a stack buffer of [`ITERABLE_BLOCK_LEN`] values from `boxed_iter`, and allocates
    /// nothing beyond what `boxed_iter` allocates.
    fn try_for_each_block(&self, sink: &mut dyn FnMut(&[T]) -> io::Result<()>) -> io::Result<()>
    where T: Copy {
        let mut iter = self.boxed_iter();
        let Some(first) = iter.next() else {
            return Ok(());
        };
        // The buffer is initialized with copies of the first value, which also is its first
        // element: `T` need not implement `Default`.
        let mut buffer = [first; ITERABLE_BLOCK_LEN];
        let mut len = 1;
        loop {
            for (slot, val) in buffer[len..].iter_mut().zip(&mut iter) {
                *slot = val;
                len += 1;
            }
            if len == 0 {
                return Ok(());
            }
            sink(&buffer[..len])?;
            if len < ITERABLE_BLOCK_LEN {
                return Ok(());
            }
            len = 0;
        }
    }
}

impl<T: Copy> Iterable<T> for &[T] {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = T> + '_> {
        Box::new(self.iter().copied())
    }

    fn try_for_each_block(&self, sink: &mut dyn FnMut(&[T]) -> io::Result<()>) -> io::Result<()>
    where T: Copy {
        if self.is_empty() {
            return Ok(());
        }
        sink(self)
    }
}

impl<T: Copy> Iterable<T> for Range<T>
where Range<T>: Iterator<Item = T>
{
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = T> + '_> {
        Box::new(self.clone())
    }
}

impl Iterable for Arc<dyn crate::ColumnValues<RowId>> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        Box::new(self.iter().map(|row_id| row_id as u64))
    }

    fn try_for_each_block(&self, sink: &mut dyn FnMut(&[u64]) -> io::Result<()>) -> io::Result<()> {
        let mut row_ids = [0 as RowId; ITERABLE_BLOCK_LEN];
        let mut vals = [0u64; ITERABLE_BLOCK_LEN];
        let num_vals = self.num_vals() as u64;
        let mut start = 0u64;
        while start < num_vals {
            let len = (num_vals - start).min(ITERABLE_BLOCK_LEN as u64) as usize;
            self.get_range(start, &mut row_ids[..len]);
            for (val, &row_id) in vals.iter_mut().zip(&row_ids[..len]) {
                *val = row_id as u64;
            }
            sink(&vals[..len])?;
            start += len as u64;
        }
        Ok(())
    }
}

/// Collects values into full blocks of [`ITERABLE_BLOCK_LEN`] values, for sources that
/// produce them a few at a time from `ColumnValues::get_range`.
pub(crate) struct BlockFiller<T> {
    buffer: [T; ITERABLE_BLOCK_LEN],
    len: usize,
}

impl<T: Copy + PartialOrd + 'static> BlockFiller<T> {
    /// `fill` only initializes the buffer: it is never handed to a sink.
    pub(crate) fn new(fill: T) -> Self {
        BlockFiller {
            buffer: [fill; ITERABLE_BLOCK_LEN],
            len: 0,
        }
    }

    /// Appends the values `range` of `column`, handing every full block to `sink`.
    pub(crate) fn push_range(
        &mut self,
        column: &dyn ColumnValues<T>,
        range: Range<RowId>,
        sink: &mut dyn FnMut(&[T]) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut start = range.start;
        while start < range.end {
            let len = ((range.end - start) as usize).min(ITERABLE_BLOCK_LEN - self.len);
            column.get_range(start as u64, &mut self.buffer[self.len..self.len + len]);
            self.len += len;
            start += len as RowId;
            if self.len == ITERABLE_BLOCK_LEN {
                sink(&self.buffer)?;
                self.len = 0;
            }
        }
        Ok(())
    }

    /// Hands the last, partial block to `sink`.
    pub(crate) fn finish(self, sink: &mut dyn FnMut(&[T]) -> io::Result<()>) -> io::Result<()> {
        if self.len > 0 {
            sink(&self.buffer[..self.len])?;
        }
        Ok(())
    }
}
