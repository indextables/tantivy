use std::io;
#[cfg(feature = "quickwit")]
use std::ops::Range;

#[cfg(all(test, feature = "quickwit"))]
mod automaton_bitset_tests;
#[cfg(all(test, feature = "quickwit"))]
mod warm_term_info_range_tests;

use common::json_path_writer::JSON_END_OF_PATH;
use common::{BinarySerializable, ByteCount, VInt};
#[cfg(feature = "quickwit")]
use common::{BitSet, OwnedBytes};
#[cfg(feature = "quickwit")]
use futures_util::{FutureExt, StreamExt, TryStreamExt};
#[cfg(feature = "quickwit")]
use itertools::Itertools;
#[cfg(feature = "quickwit")]
use tantivy_fst::automaton::{AlwaysMatch, Automaton};

#[cfg(feature = "quickwit")]
use crate::directory::FileHandle;
use crate::directory::FileSlice;
use crate::positions::{PositionReader, COMPRESSION_BLOCK_SIZE as POSITION_BLOCK_SIZE};
use crate::postings::compression::{compressed_block_size, BlockDecoder, COMPRESSION_BLOCK_SIZE};
use crate::postings::{BlockInfo, BlockSegmentPostings, SegmentPostings, SkipReader, TermInfo};
use crate::schema::{IndexRecordOption, Term, Type};
use crate::termdict::TermDictionary;

#[cfg(feature = "quickwit")]
// This is how many bytes we can hope to receive during a TTFB from S3 (~80MiB/s, 50ms).
const MERGE_HOLES_UNDER_BYTES: usize = (80 * 1024 * 1024 * 50) / 1000;

#[cfg(feature = "quickwit")]
struct CallbackExecutor<E>(E);

#[cfg(feature = "quickwit")]
impl<E, F> CallbackExecutor<E>
where
    E: Fn(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
    F: std::future::Future<Output = io::Result<()>>,
{
    async fn spawn_blocking<T: Send + 'static>(
        &self,
        task: impl FnOnce() -> T + Send + 'static,
    ) -> io::Result<T> {
        let (sender, receiver) = oneshot::channel();
        (self.0)(Box::new(move || {
            let _ = sender.send(task());
            Ok(())
        }))
        .await?;
        receiver.await.map_err(|_| io::Error::other("task dropped"))
    }
}

/// The descriptors a dictionary walk can have queued for its downloads (FORK-39): the walk
/// waits on its thread when the channel is full, so the queue never outgrows this.
#[cfg(feature = "quickwit")]
pub const POSTING_RANGE_CHANNEL_CAPACITY: usize = 64;

/// The bytes of storage one walk's descriptor channel can hold: a queue node (the descriptor,
/// its option tag and a link) per slot, the slots being the capacity plus the walk's one sender
/// plus the queue's stub node, with a fixed allowance for the channel's shared state.
#[cfg(feature = "quickwit")]
pub const POSTING_RANGE_CHANNEL_BYTES: usize =
    (POSTING_RANGE_CHANNEL_CAPACITY + 2) * 4 * std::mem::size_of::<usize>() + 1024;

#[cfg(feature = "quickwit")]
fn posting_range_channel(
    buffer: usize,
) -> (
    futures_channel::mpsc::Sender<Range<usize>>,
    futures_channel::mpsc::Receiver<Range<usize>>,
) {
    futures_channel::mpsc::channel(buffer)
}

/// Wakes the thread a blocking send parked.
#[cfg(feature = "quickwit")]
struct UnparkThread(std::thread::Thread);

#[cfg(feature = "quickwit")]
impl std::task::Wake for UnparkThread {
    fn wake(self: std::sync::Arc<Self>) {
        self.0.unpark();
    }
}

/// Sends `item`, parking the calling thread while the channel is full; fails when the receiver
/// is gone (dropping it wakes a parked sender).
#[cfg(feature = "quickwit")]
fn send_waiting<T>(sender: &mut futures_channel::mpsc::Sender<T>, item: T) -> io::Result<()> {
    use std::task::{Context, Poll, Waker};
    let waker = Waker::from(std::sync::Arc::new(UnparkThread(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match sender.poll_ready(&mut cx) {
            Poll::Ready(Ok(())) => {
                return sender
                    .start_send(item)
                    .map_err(|_| io::Error::other("failed to send posting range back"));
            }
            Poll::Ready(Err(_)) => {
                return Err(io::Error::other("failed to send posting range back"))
            }
            Poll::Pending => std::thread::park(),
        }
    }
}

#[cfg(feature = "quickwit")]
fn send_coalesced_posting_ranges(
    posting_ranges: impl Iterator<Item = std::ops::Range<usize>>,
    mut sender: futures_channel::mpsc::Sender<std::ops::Range<usize>>,
) -> io::Result<()> {
    let merged_posting_ranges = posting_ranges.coalesce(|range1, range2| {
        if range1.end + MERGE_HOLES_UNDER_BYTES >= range2.start {
            Ok(range1.start..range2.end)
        } else {
            Err((range1, range2))
        }
    });
    for posting_range in merged_posting_ranges {
        send_waiting(&mut sender, posting_range)?;
    }
    Ok(())
}

/// An automaton can match millions of terms. To save memory until their postings are read,
/// we keep three VInts per match instead of a `TermInfo`.
#[cfg(feature = "quickwit")]
#[derive(Default)]
struct PostingListMetadata {
    metadata_bytes: Vec<u8>,
    byte_offset_after_previous_list: usize,
}

#[cfg(feature = "quickwit")]
impl PostingListMetadata {
    fn push(&mut self, info: &TermInfo) {
        let range = &info.postings_range;
        let gap = range.start - self.byte_offset_after_previous_list;
        for value in [gap as u64, range.len() as u64, u64::from(info.doc_freq)] {
            VInt(value).serialize_into_vec(&mut self.metadata_bytes);
        }
        self.byte_offset_after_previous_list = range.end;
    }

    fn into_ranges_and_doc_freqs(self) -> impl Iterator<Item = (Range<usize>, u32)> + Clone {
        let mut metadata_bytes = OwnedBytes::new(self.metadata_bytes);
        let mut previous_end = 0;
        std::iter::from_fn(move || {
            if metadata_bytes.is_empty() {
                return None;
            }
            let mut next = || {
                VInt::deserialize_u64(&mut metadata_bytes).expect("complete posting list metadata")
            };
            let start = previous_end + next() as usize;
            let end = start + next() as usize;
            previous_end = end;
            Some((start..end, next() as u32))
        })
    }
}

/// The inverted index reader is in charge of accessing
/// the inverted index associated with a specific field.
///
/// # Note
///
/// It is safe to delete the segment associated with
/// an `InvertedIndexReader`. As long as it is open,
/// the [`FileSlice`] it is relying on should
/// stay available.
///
/// `InvertedIndexReader` are created by calling
/// [`SegmentReader::inverted_index()`](crate::SegmentReader::inverted_index).
pub struct InvertedIndexReader {
    termdict: TermDictionary,
    postings_file_slice: FileSlice,
    positions_file_slice: FileSlice,
    record_option: IndexRecordOption,
    total_num_tokens: u64,
}

/// Object that records the amount of space used by a field in an inverted index.
pub(crate) struct InvertedIndexFieldSpace {
    pub field_name: String,
    pub field_type: Type,
    pub postings_size: ByteCount,
    pub positions_size: ByteCount,
    pub num_terms: u64,
}

/// Returns None if the term is not a valid JSON path.
fn extract_field_name_and_field_type_from_json_path(term: &[u8]) -> Option<(String, Type)> {
    let index = term.iter().position(|&byte| byte == JSON_END_OF_PATH)?;
    let field_type_code = term.get(index + 1).copied()?;
    let field_type = Type::from_code(field_type_code)?;
    // Let's flush the current field.
    let field_name = String::from_utf8_lossy(&term[..index]).to_string();
    Some((field_name, field_type))
}

impl InvertedIndexFieldSpace {
    fn record(&mut self, term_info: &TermInfo) {
        self.postings_size += ByteCount::from(term_info.posting_num_bytes() as u64);
        self.positions_size += ByteCount::from(term_info.positions_num_bytes() as u64);
        self.num_terms += 1;
    }
}

impl InvertedIndexReader {
    pub(crate) fn new(
        termdict: TermDictionary,
        postings_file_slice: FileSlice,
        positions_file_slice: FileSlice,
        record_option: IndexRecordOption,
    ) -> io::Result<InvertedIndexReader> {
        let (total_num_tokens_slice, postings_body) = postings_file_slice.split(8);
        let total_num_tokens = u64::deserialize(&mut total_num_tokens_slice.read_bytes()?)?;
        Ok(InvertedIndexReader {
            termdict,
            postings_file_slice: postings_body,
            positions_file_slice,
            record_option,
            total_num_tokens,
        })
    }

    /// Creates an empty `InvertedIndexReader` object, which
    /// contains no terms at all.
    pub fn empty(record_option: IndexRecordOption) -> InvertedIndexReader {
        InvertedIndexReader {
            termdict: TermDictionary::empty(),
            postings_file_slice: FileSlice::empty(),
            positions_file_slice: FileSlice::empty(),
            record_option,
            total_num_tokens: 0u64,
        }
    }

    /// Returns the term info associated with the term.
    pub fn get_term_info(&self, term: &Term) -> io::Result<Option<TermInfo>> {
        self.termdict.get(term.serialized_value_bytes())
    }

    /// Return the term dictionary datastructure.
    pub fn terms(&self) -> &TermDictionary {
        &self.termdict
    }

    /// Return the fields and types encoded in the dictionary in lexicographic order.
    /// Only valid on JSON fields.
    ///
    /// Notice: This requires a full scan and therefore **very expensive**.
    /// TODO: Move to sstable to use the index.
    pub(crate) fn list_encoded_json_fields(&self) -> io::Result<Vec<InvertedIndexFieldSpace>> {
        let mut stream = self.termdict.stream()?;
        let mut fields: Vec<InvertedIndexFieldSpace> = Vec::new();

        let mut current_field_opt: Option<InvertedIndexFieldSpace> = None;
        // Current field bytes, including the JSON_END_OF_PATH.
        let mut current_field_bytes: Vec<u8> = Vec::new();

        while let Some((term, term_info)) = stream.next() {
            if let Some(current_field) = &mut current_field_opt {
                if term.starts_with(&current_field_bytes) {
                    // We are still in the same field.
                    current_field.record(term_info);
                    continue;
                }
            }

            // This is a new field!
            // Let's flush the current field.
            fields.extend(current_field_opt.take());
            current_field_bytes.clear();

            // And create a new one.
            let Some((field_name, field_type)) =
                extract_field_name_and_field_type_from_json_path(term)
            else {
                error!(
                    "invalid term bytes encountered {term:?}. this only happens if the term \
                     dictionary is corrupted. please report"
                );
                continue;
            };
            let mut field_space = InvertedIndexFieldSpace {
                field_name,
                field_type,
                postings_size: ByteCount::default(),
                positions_size: ByteCount::default(),
                num_terms: 0u64,
            };
            field_space.record(term_info);

            // We include the json type and the json end of path to make sure the prefix check
            // is meaningful.
            current_field_bytes.extend_from_slice(&term[..field_space.field_name.len() + 2]);
            current_field_opt = Some(field_space);
        }

        // We need to flush the last field as well.
        fields.extend(current_field_opt.take());

        Ok(fields)
    }

    /// Resets the block segment to another position of the postings
    /// file.
    ///
    /// This is useful for enumerating through a list of terms,
    /// and consuming the associated posting lists while avoiding
    /// reallocating a [`BlockSegmentPostings`].
    ///
    /// # Warning
    ///
    /// This does not reset the positions list.
    pub fn reset_block_postings_from_terminfo(
        &self,
        term_info: &TermInfo,
        block_postings: &mut BlockSegmentPostings,
    ) -> io::Result<()> {
        let postings_slice = self
            .postings_file_slice
            .slice(term_info.postings_range.clone());
        let postings_bytes = postings_slice.read_bytes()?;
        block_postings.reset(term_info.doc_freq, postings_bytes)?;
        Ok(())
    }

    /// Returns a block postings given a `Term`.
    /// This method is for an advanced usage only.
    ///
    /// Most users should prefer using [`Self::read_postings()`] instead.
    pub fn read_block_postings(
        &self,
        term: &Term,
        option: IndexRecordOption,
    ) -> io::Result<Option<BlockSegmentPostings>> {
        self.get_term_info(term)?
            .map(move |term_info| self.read_block_postings_from_terminfo(&term_info, option))
            .transpose()
    }

    /// Returns a block postings given a `term_info`.
    /// This method is for an advanced usage only.
    ///
    /// Most users should prefer using [`Self::read_postings()`] instead.
    pub fn read_block_postings_from_terminfo(
        &self,
        term_info: &TermInfo,
        requested_option: IndexRecordOption,
    ) -> io::Result<BlockSegmentPostings> {
        let postings_data = self
            .postings_file_slice
            .slice(term_info.postings_range.clone());
        BlockSegmentPostings::open(
            term_info.doc_freq,
            postings_data.read_bytes()?,
            self.record_option,
            requested_option,
        )
    }

    /// Bounds the maximum per-document frequency of a term with positions without making a read.
    ///
    /// The positions range starts with a VInt block count and stores one bit-width byte per
    /// full block of 128 positions, even for a zero-bit block. The packed blocks are followed
    /// by a VInt tail of at most 127 positions. A range of L bytes therefore holds at most
    /// 128 * L + 127 positions across all documents.
    pub fn term_freq_length_bound(&self, term_info: &TermInfo) -> u32 {
        let block_size = POSITION_BLOCK_SIZE as u64;
        let bound = (term_info.positions_range.len() as u64)
            .saturating_mul(block_size)
            .saturating_add(block_size - 1);
        u32::try_from(bound).unwrap_or(u32::MAX)
    }

    /// Bounds the largest term frequency of a term with positions in this segment.
    ///
    /// Reads the posting list only, never the positions: the skip data bounds each full block
    /// of 128 documents, and the frequencies of the last partial block are decoded exactly.
    /// A posting list of at most 4 KiB is read once; a longer one takes one read for its skip
    /// data and one for its partial block. A term without positions is unsupported.
    pub fn term_freq_upper_bound(&self, term_info: &TermInfo) -> io::Result<u32> {
        const SHORT_LIST: usize = 4_096;
        let doc_freq = term_info.doc_freq as usize;
        if doc_freq == 0 {
            return Ok(0);
        }
        if !self.record_option.has_positions() || term_info.positions_range.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "term has no positions",
            ));
        }
        let range = term_info.postings_range.clone();
        let whole = if range.len() <= SHORT_LIST {
            Some(self.postings_file_slice.read_bytes_slice(range.clone())?)
        } else {
            None
        };
        let read = |part: Range<usize>| -> io::Result<OwnedBytes> {
            match &whole {
                Some(bytes) => Ok(bytes.slice(part.start - range.start..part.end - range.start)),
                None => self.postings_file_slice.read_bytes_slice(part),
            }
        };
        let invalid =
            |message: &str| io::Error::new(io::ErrorKind::InvalidData, message.to_string());

        let blocks = doc_freq / COMPRESSION_BLOCK_SIZE;
        let mut bound = 0;
        let mut tail_start = range.start;
        if blocks != 0 {
            let skip_bytes = blocks * crate::postings::POSITION_SKIP_ENTRY_LEN;
            // A VInt records the skip data length before the first entry.
            let mut bytes = read(range.start..range.end.min(range.start + skip_bytes + 10))?;
            let read_len = bytes.len();
            let skip_len = VInt::deserialize_u64(&mut bytes)?;
            if skip_len != skip_bytes as u64 || bytes.len() < skip_bytes {
                return Err(invalid("invalid positions skip data"));
            }
            tail_start = range.start + (read_len - bytes.len()) + skip_bytes;
            let mut skips = SkipReader::new(bytes, doc_freq as u32, self.record_option);
            while let BlockInfo::BitPacked {
                doc_num_bits,
                tf_num_bits,
                tf_sum,
                ..
            } = skips.block_info()
            {
                if doc_num_bits > 32 || tf_num_bits > 32 {
                    return Err(invalid("invalid term frequency block"));
                }
                // The bitpacker encodes frequencies minus one. A 32-bit width can
                // represent any u32 frequency.
                let bits_bound = 1_u32
                    .checked_shl(u32::from(tf_num_bits))
                    .unwrap_or(u32::MAX);
                bound = bound.max(tf_sum.min(bits_bound));
                tail_start +=
                    compressed_block_size(doc_num_bits) + compressed_block_size(tf_num_bits);
                skips.advance();
            }
        }
        let tail_docs = doc_freq % COMPRESSION_BLOCK_SIZE;
        if tail_docs != 0 {
            // The tail holds one VInt doc delta and one VInt frequency per document.
            if tail_start > range.end || range.end - tail_start > 10 * tail_docs {
                return Err(invalid("invalid postings tail length"));
            }
            let tail = BlockSegmentPostings::open(
                tail_docs as u32,
                read(tail_start..range.end)?,
                self.record_option,
                IndexRecordOption::WithFreqs,
            )?;
            bound = bound.max(
                tail.freqs()[..tail.block_len()]
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0),
            );
        }
        Ok(bound)
    }

    /// Returns the maximum term frequency of a term with positions in this segment.
    ///
    /// Decodes frequencies in the posting list a block at a time. Reads at most
    /// 1,280 bytes at once and does not read positions. A term without positions
    /// is unsupported.
    pub fn max_term_freq(&self, term_info: &TermInfo) -> io::Result<u32> {
        const SKIP_CHUNK: usize = 64;
        let doc_freq = term_info.doc_freq as usize;
        if doc_freq == 0 {
            return Ok(0);
        }
        if !self.record_option.has_positions() || term_info.positions_range.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "term has no positions",
            ));
        }
        let blocks = doc_freq / COMPRESSION_BLOCK_SIZE;
        let mut postings_start = term_info.postings_range.start;
        let postings_end = term_info.postings_range.end;
        let mut maximum = 0;
        if blocks != 0 {
            let entry_len = crate::postings::POSITION_SKIP_ENTRY_LEN;
            let mut header = self
                .postings_file_slice
                .read_bytes_slice(postings_start..postings_end.min(postings_start + 10))?;
            let header_len = header.len();
            let skip_len = VInt::deserialize_u64(&mut header)?;
            if skip_len != (blocks * entry_len) as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid positions skip data",
                ));
            }
            let skip_start = postings_start + header_len - header.len();
            postings_start = skip_start + skip_len as usize;

            let mut decoder = BlockDecoder::default();
            for first in (0..blocks).step_by(SKIP_CHUNK) {
                let count = SKIP_CHUNK.min(blocks - first);
                let begin = skip_start + first * entry_len;
                let end = begin + count * entry_len;
                if end > postings_end {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                let bytes = self.postings_file_slice.read_bytes_slice(begin..end)?;
                let docs = (count * COMPRESSION_BLOCK_SIZE) as u32;
                let mut skips = SkipReader::new(bytes, docs, self.record_option);
                while let BlockInfo::BitPacked {
                    doc_num_bits,
                    tf_num_bits,
                    strict_delta_encoded,
                    ..
                } = skips.block_info()
                {
                    let freq_start = postings_start + compressed_block_size(doc_num_bits);
                    let freq_end = freq_start + compressed_block_size(tf_num_bits);
                    if freq_end > postings_end || tf_num_bits > 32 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid term frequency block",
                        ));
                    }
                    let block_max = if tf_num_bits == 0 {
                        u32::from(strict_delta_encoded)
                    } else {
                        let bytes = self
                            .postings_file_slice
                            .read_bytes_slice(freq_start..freq_end)?;
                        decoder.uncompress_block_unsorted(
                            &bytes,
                            tf_num_bits,
                            strict_delta_encoded,
                        );
                        decoder.output_array().iter().copied().max().unwrap_or(0)
                    };
                    maximum = maximum.max(block_max);
                    postings_start = freq_end;
                    skips.advance();
                }
            }
        }
        let tail_docs = doc_freq % COMPRESSION_BLOCK_SIZE;
        if tail_docs != 0 {
            // The tail holds one VInt doc delta and one VInt frequency per document.
            if postings_end.saturating_sub(postings_start) > 10 * tail_docs {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid postings tail length",
                ));
            }
            let bytes = self
                .postings_file_slice
                .read_bytes_slice(postings_start..postings_end)?;
            let tail = BlockSegmentPostings::open(
                tail_docs as u32,
                bytes,
                self.record_option,
                IndexRecordOption::WithFreqs,
            )?;
            maximum = maximum.max(
                tail.freqs()[..tail.block_len()]
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0),
            );
        }
        Ok(maximum)
    }

    /// Returns a posting object given a `term_info`.
    /// This method is for an advanced usage only.
    ///
    /// Most users should prefer using [`Self::read_postings()`] instead.
    pub fn read_postings_from_terminfo(
        &self,
        term_info: &TermInfo,
        option: IndexRecordOption,
    ) -> io::Result<SegmentPostings> {
        let option = option.downgrade(self.record_option);

        let block_postings = self.read_block_postings_from_terminfo(term_info, option)?;
        let position_reader = {
            if option.has_positions() {
                let positions_data = self
                    .positions_file_slice
                    .read_bytes_slice(term_info.positions_range.clone())?;
                let position_reader = PositionReader::open(positions_data)?;
                Some(position_reader)
            } else {
                None
            }
        };
        Ok(SegmentPostings::from_block_postings(
            block_postings,
            position_reader,
        ))
    }

    /// Returns the total number of tokens recorded for all documents
    /// (including deleted documents).
    pub fn total_num_tokens(&self) -> u64 {
        self.total_num_tokens
    }

    /// Returns the segment postings associated with the term, and with the given option,
    /// or `None` if the term has never been encountered and indexed.
    ///
    /// If the field was not indexed with the indexing options that cover
    /// the requested options, the returned [`SegmentPostings`] the method does not fail
    /// and returns a `SegmentPostings` with as much information as possible.
    ///
    /// For instance, requesting [`IndexRecordOption::WithFreqs`] for a
    /// [`TextOptions`](crate::schema::TextOptions) that does not index position
    /// will return a [`SegmentPostings`] with `DocId`s and frequencies.
    pub fn read_postings(
        &self,
        term: &Term,
        option: IndexRecordOption,
    ) -> io::Result<Option<SegmentPostings>> {
        self.get_term_info(term)?
            .map(move |term_info| self.read_postings_from_terminfo(&term_info, option))
            .transpose()
    }

    /// Returns the number of documents containing the term.
    pub fn doc_freq(&self, term: &Term) -> io::Result<u32> {
        Ok(self
            .get_term_info(term)?
            .map(|term_info| term_info.doc_freq)
            .unwrap_or(0u32))
    }
}

#[cfg(feature = "quickwit")]
impl InvertedIndexReader {
    pub(crate) async fn get_term_info_async(&self, term: &Term) -> io::Result<Option<TermInfo>> {
        self.termdict.get_async(term.serialized_value_bytes()).await
    }

    async fn get_term_range_async<'a, A: Automaton + 'a>(
        &'a self,
        terms: impl std::ops::RangeBounds<Term>,
        automaton: A,
        limit: Option<u64>,
        merge_holes_under_bytes: usize,
    ) -> io::Result<impl Iterator<Item = TermInfo> + 'a>
    where
        A::State: Clone,
    {
        use std::ops::Bound;
        // Matching terms are only used for their `TermInfo`.
        let range_builder = self.termdict.search(automaton).without_keys();
        let range_builder = match terms.start_bound() {
            Bound::Included(bound) => range_builder.ge(bound.serialized_value_bytes()),
            Bound::Excluded(bound) => range_builder.gt(bound.serialized_value_bytes()),
            Bound::Unbounded => range_builder,
        };
        let range_builder = match terms.end_bound() {
            Bound::Included(bound) => range_builder.le(bound.serialized_value_bytes()),
            Bound::Excluded(bound) => range_builder.lt(bound.serialized_value_bytes()),
            Bound::Unbounded => range_builder,
        };
        let range_builder = if let Some(limit) = limit {
            range_builder.limit(limit)
        } else {
            range_builder
        };

        let mut stream = range_builder
            .into_stream_async_merging_holes(merge_holes_under_bytes)
            .await?;

        let iter = std::iter::from_fn(move || stream.next_without_key().cloned());

        // limit on stream is only an optimization to load less data, the stream may still return
        // more than limit elements.
        let limit = limit.map(|limit| limit as usize).unwrap_or(usize::MAX);
        let iter = iter.take(limit);

        Ok(iter)
    }

    /// Warmup a block postings given a `Term`.
    /// This method is for an advanced usage only.
    ///
    /// returns a boolean, whether the term was found in the dictionary
    pub async fn warm_postings(&self, term: &Term, with_positions: bool) -> io::Result<bool> {
        let term_info_opt: Option<TermInfo> = self.get_term_info_async(term).await?;
        if let Some(term_info) = term_info_opt {
            let postings = self
                .postings_file_slice
                .read_bytes_slice_async(term_info.postings_range.clone());
            if with_positions {
                let positions = self
                    .positions_file_slice
                    .read_bytes_slice_async(term_info.positions_range.clone());
                futures_util::future::try_join(postings, positions).await?;
            } else {
                postings.await?;
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Warmup a block postings given a range of `Term`s.
    /// This method is for an advanced usage only.
    ///
    /// returns a boolean, whether a term matching the range was found in the dictionary
    pub async fn warm_postings_range(
        &self,
        terms: impl std::ops::RangeBounds<Term>,
        limit: Option<u64>,
        with_positions: bool,
    ) -> io::Result<bool> {
        let mut term_info = self
            .get_term_range_async(terms, AlwaysMatch, limit, 0)
            .await?;

        let Some(first_terminfo) = term_info.next() else {
            // no key matches, nothing more to load
            return Ok(false);
        };

        let last_terminfo = term_info.last().unwrap_or_else(|| first_terminfo.clone());

        self.warm_postings_term_info_range(&first_terminfo, &last_terminfo, with_positions)
            .await?;
        Ok(true)
    }

    /// Warms the postings, and with `with_positions` the positions, of the contiguous run of
    /// dictionary terms from the one `first` describes to the one `last` describes, both included:
    /// one read of the postings file and one of the positions file, made together. These are the
    /// reads [`Self::warm_postings_range`] makes once it has walked its range.
    ///
    /// For a caller that walks a term range itself through [`Self::terms`] (to keep the terms it
    /// meets, for instance) and warms what it walked without walking it again.
    /// This method is for an advanced usage only.
    pub async fn warm_postings_term_info_range(
        &self,
        first: &TermInfo,
        last: &TermInfo,
        with_positions: bool,
    ) -> io::Result<()> {
        let postings_range = first.postings_range.start..last.postings_range.end;
        let positions_range = first.positions_range.start..last.positions_range.end;

        let postings = self
            .postings_file_slice
            .read_bytes_slice_async(postings_range);
        if with_positions {
            let positions = self
                .positions_file_slice
                .read_bytes_slice_async(positions_range);
            futures_util::future::try_join(postings, positions).await?;
        } else {
            postings.await?;
        }
        Ok(())
    }

    async fn download_posting_ranges(
        &self,
        posting_ranges: futures_channel::mpsc::Receiver<std::ops::Range<usize>>,
    ) -> io::Result<bool> {
        let slices_downloaded = posting_ranges
            .map(|posting_range| {
                self.postings_file_slice
                    .read_bytes_slice_async(posting_range)
                    .map(|result| result.map(|_slice| ()))
            })
            .buffer_unordered(5)
            .try_collect::<Vec<()>>()
            .await?;
        Ok(!slices_downloaded.is_empty())
    }

    /// The dictionary block entries [`Self::warm_postings_automaton`] keeps alive for
    /// `automaton`, each allocated once at its count and never grown (FORK-39): the block list of
    /// its downloading pass (holes merged) plus that of its enumerating pass (no merging), both
    /// held until the walk ends. A caller charges the walk `count * BLOCK_ENTRY_BYTES` plus
    /// [`POSTING_RANGE_CHANNEL_BYTES`] before it starts. Reads nothing beyond the dictionary's
    /// block index, which opening this reader loaded.
    #[cfg(feature = "quickwit")]
    pub fn warm_postings_automaton_block_entries<A: Automaton>(&self, automaton: &A) -> usize
    where
        A::State: Clone,
    {
        self.termdict
            .block_entry_count(automaton, MERGE_HOLES_UNDER_BYTES)
            + self.termdict.block_entry_count(automaton, 0)
    }

    /// Warmup a block postings given a range of `Term`s.
    /// This method is for an advanced usage only.
    ///
    /// returns a boolean, whether a term matching the range was found in the dictionary
    pub async fn warm_postings_automaton<
        A: Automaton + Clone + Send + 'static,
        E: FnOnce(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
        F: std::future::Future<Output = io::Result<()>>,
    >(
        &self,
        automaton: A,
        // with_positions: bool, at the moment we have no use for it, and supporting it would add
        // complexity to the coalesce
        executor: E,
    ) -> io::Result<bool>
    where
        A::State: Clone,
    {
        self.warm_postings_automaton_with_capacity(
            automaton,
            executor,
            POSTING_RANGE_CHANNEL_CAPACITY,
        )
        .await
    }

    /// [`Self::warm_postings_automaton`] with a descriptor channel of `capacity` (FORK-39): the
    /// public method passes [`POSTING_RANGE_CHANNEL_CAPACITY`]; tests pass one.
    pub(crate) async fn warm_postings_automaton_with_capacity<
        A: Automaton + Clone + Send + 'static,
        E: FnOnce(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
        F: std::future::Future<Output = io::Result<()>>,
    >(
        &self,
        automaton: A,
        executor: E,
        capacity: usize,
    ) -> io::Result<bool>
    where
        A::State: Clone,
    {
        // We build a first iterator to download everything. Simply calling the function already
        // download everything we need from the sstable, but doesn't start iterating over it.
        let _term_info_iter = self
            .get_term_range_async(.., automaton.clone(), None, MERGE_HOLES_UNDER_BYTES)
            .await?;

        let (sender, posting_ranges_to_load_stream) = posting_range_channel(capacity);
        let termdict = self.termdict.clone();
        let cpu_bound_task = move || {
            // then we build a 2nd iterator, this one with no holes, so we don't go through blocks
            // we can't match.
            // This makes the assumption there is a caching layer below us, which gives sync read
            // for free after the initial async access. This might not always be true, but is in
            // Quickwit.
            // We build things from this closure otherwise we get into lifetime issues that can only
            // be solved with self referential strucs. Returning an io::Result from here is a bit
            // more leaky abstraction-wise, but a lot better than the alternative
            let mut stream = termdict.search(automaton).without_keys().into_stream()?;

            let posting_ranges = std::iter::from_fn(move || {
                stream
                    .next_without_key()
                    .map(|value| value.postings_range.clone())
            });
            send_coalesced_posting_ranges(posting_ranges, sender)
        };
        let task_handle = executor(Box::new(cpu_bound_task));

        let (_, postings_found) = futures_util::future::try_join(
            task_handle,
            self.download_posting_ranges(posting_ranges_to_load_stream),
        )
        .await?;
        Ok(postings_found)
    }

    /// Reads postings matched by an automaton and unions their document IDs into a bitset.
    ///
    /// Streams selected dictionary blocks, then requests the matching posting ranges
    /// as one ordered stream.
    /// No synchronous body reads or directory cache are required. Dictionary blocks are released
    /// after enumerating each batch. Posting buffers are released after decoding each batch.
    ///
    /// `max_doc` must be the segment's maximum document ID plus one, including deleted documents.
    /// Deleted documents are included in the result.
    ///
    /// Term enumeration and postings decoding run via `executor`. Use a thread-pool executor
    /// to keep this CPU work off the calling thread.
    pub async fn create_bitset_for_automaton<A, E, F>(
        &self,
        automaton: A,
        max_doc: u32,
        executor: E,
    ) -> io::Result<BitSet>
    where
        A: Automaton + Send + 'static,
        A::State: Clone + Send + 'static,
        E: Fn(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
        F: std::future::Future<Output = io::Result<()>>,
    {
        const TARGET_BYTES_PER_CPU_TASK: usize = 1024 * 1024;
        let executor = &CallbackExecutor(executor);
        let termdict = self.termdict.clone();
        let (mut automaton, (byte_ranges, first_ordinals), mut bitset) = executor
            .spawn_blocking(move || {
                let candidate_blocks = termdict.candidate_block_ranges(&automaton);
                let bitset = BitSet::with_max_value(max_doc);
                (automaton, candidate_blocks, bitset)
            })
            .await?;
        if byte_ranges.is_empty() {
            return Ok(bitset);
        }
        let mut dictionary_blocks = self.termdict.stream_blocks(byte_ranges, first_ordinals);
        let flush_batch = |batch, automaton: A, mut postinglist_metadata: PostingListMetadata| async move {
            let mut terms = self
                .termdict
                .search(automaton)
                .without_keys()
                .into_stream_from_delta_reader(sstable::DeltaReader::from_multiple_blocks(batch))?;
            executor
                .spawn_blocking(move || {
                    while let Some(info) = terms.next_without_key() {
                        postinglist_metadata.push(info);
                    }
                    (terms.into_automaton(), postinglist_metadata)
                })
                .await
        };
        let mut postinglist_metadata = PostingListMetadata::default();
        let mut batch = Vec::new();
        let mut batch_bytes = 0;
        // We don't want to block the async runtime, and we don't want to call spawn_blocking for
        // every block, so we batch blocks together until we reach a target number of bytes.
        while let Some(block) = dictionary_blocks.try_next().await? {
            batch_bytes += block.0.len();
            batch.push(block);
            if batch_bytes >= TARGET_BYTES_PER_CPU_TASK {
                (automaton, postinglist_metadata) =
                    flush_batch(batch, automaton, postinglist_metadata).await?;
                batch = Vec::new();
                batch_bytes = 0;
            }
        }
        drop(dictionary_blocks);
        if !batch.is_empty() {
            (_, postinglist_metadata) = flush_batch(batch, automaton, postinglist_metadata).await?;
        }
        let ranges_and_doc_freqs = postinglist_metadata.into_ranges_and_doc_freqs();
        let posting_ranges = ranges_and_doc_freqs.clone().map(|(range, _)| range);
        let mut doc_freqs = ranges_and_doc_freqs.map(|(_, doc_freq)| doc_freq);
        let mut posting_lists = self
            .postings_file_slice
            .stream_ranges(Box::new(posting_ranges))
            .fuse();
        let record_option = self.record_option;
        while !posting_lists.is_done() {
            let mut batch = Vec::new();
            let mut batch_bytes = 0;
            while let Some(posting_list_bytes) = posting_lists.try_next().await? {
                let doc_freq = doc_freqs.next().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "unexpected posting list")
                })?;
                batch_bytes += posting_list_bytes.len() + std::mem::size_of::<(u32, OwnedBytes)>();
                batch.push((doc_freq, posting_list_bytes));
                if batch_bytes >= TARGET_BYTES_PER_CPU_TASK {
                    break;
                }
            }
            if batch.is_empty() {
                break;
            }
            bitset = executor
                .spawn_blocking(move || -> io::Result<BitSet> {
                    for (doc_freq, posting_list_bytes) in batch {
                        let mut postings = BlockSegmentPostings::open(
                            doc_freq,
                            posting_list_bytes,
                            record_option,
                            IndexRecordOption::Basic,
                        )?;
                        while !postings.docs().is_empty() {
                            for &doc in postings.docs() {
                                bitset.insert(doc);
                            }
                            postings.advance();
                        }
                    }
                    Ok(bitset)
                })
                .await??;
        }
        Ok(bitset)
    }

    /// Warmup the block postings for all terms.
    /// This method is for an advanced usage only.
    ///
    /// If you know which terms to pre-load, prefer using [`Self::warm_postings`] or
    /// [`Self::warm_postings`] instead.
    pub async fn warm_postings_full(&self, with_positions: bool) -> io::Result<()> {
        self.postings_file_slice.read_bytes_async().await?;
        if with_positions {
            self.positions_file_slice.read_bytes_async().await?;
        }
        Ok(())
    }

    /// Returns the number of documents containing the term asynchronously.
    pub async fn doc_freq_async(&self, term: &Term) -> io::Result<u32> {
        Ok(self
            .get_term_info_async(term)
            .await?
            .map(|term_info| term_info.doc_freq)
            .unwrap_or(0u32))
    }
}

/// FORK-39: the posting-range descriptors a dictionary walk hands to its downloads go through a
/// bounded channel whose sender waits on the walking thread when it is full; the consumer reads
/// on its own; dropping the receiver wakes a waiting sender, which then fails.
#[cfg(all(test, feature = "quickwit"))]
mod descriptor_channel_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::task::{Poll, Waker};
    use std::time::Duration;

    use common::HasLen;

    use super::*;
    use crate::postings::TermInfo;
    use crate::schema::IndexRecordOption;
    use crate::termdict::{TermDictionary, TermDictionaryBuilder};

    /// More matched terms than the channel and the downloads in flight can hold at once.
    const TERMS: usize = 200;

    /// A gate async reads wait at until it opens.
    #[derive(Default)]
    struct Gate {
        open: AtomicBool,
        waiting: Mutex<Vec<Waker>>,
    }

    impl Gate {
        async fn pass(&self) {
            std::future::poll_fn(|cx| {
                if self.open.load(Ordering::SeqCst) {
                    return Poll::Ready(());
                }
                self.waiting.lock().unwrap().push(cx.waker().clone());
                if self.open.load(Ordering::SeqCst) {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await
        }

        fn open(&self) {
            self.open.store(true, Ordering::SeqCst);
            for waker in self.waiting.lock().unwrap().drain(..) {
                waker.wake();
            }
        }
    }

    /// A postings file of `len` bytes whose async reads (the warmup's downloads) wait at the
    /// gate and are counted; its bytes are zeros, never allocated beyond what a read returns.
    struct VirtualPostings {
        len: usize,
        gate: Arc<Gate>,
        reads: Arc<AtomicUsize>,
    }

    impl std::fmt::Debug for VirtualPostings {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "VirtualPostings({})", self.len)
        }
    }

    impl HasLen for VirtualPostings {
        fn len(&self) -> usize {
            self.len
        }
    }

    #[async_trait::async_trait]
    impl FileHandle for VirtualPostings {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            Ok(OwnedBytes::new(vec![0u8; range.len()]))
        }

        async fn read_bytes_async(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.gate.pass().await;
            Ok(OwnedBytes::new(vec![0u8; range.len()]))
        }
    }

    /// An inverted index of `TERMS` matched terms (keys ending in `a`), each followed by an
    /// unmatched term whose posting list is longer than the hole the walk merges, so no matched
    /// posting list coalesces with the next and each is its own descriptor. (Posting lists are
    /// contiguous in the postings file: only unmatched lists make gaps.)
    fn spread_index(gate: Arc<Gate>, reads: Arc<AtomicUsize>) -> InvertedIndexReader {
        let mut builder = TermDictionaryBuilder::create(Vec::new()).unwrap();
        let gap = MERGE_HOLES_UNDER_BYTES + 1000;
        let mut offset = 0;
        for i in 0..TERMS {
            for (suffix, len) in [("a", 16), ("b", gap)] {
                let info = TermInfo {
                    doc_freq: 1,
                    postings_range: offset..offset + len,
                    positions_range: 0..0,
                };
                builder
                    .insert(format!("k{i:05}{suffix}").as_bytes(), &info)
                    .unwrap();
                offset += len;
            }
        }
        let termdict = TermDictionary::open(FileSlice::from(builder.finish().unwrap())).unwrap();
        let postings = FileSlice::new(Arc::new(VirtualPostings {
            len: 8 + offset,
            gate,
            reads,
        }));
        InvertedIndexReader::new(
            termdict,
            postings,
            FileSlice::empty(),
            IndexRecordOption::Basic,
        )
        .unwrap()
    }

    /// Matches the keys that end in `a`.
    #[derive(Clone, Copy)]
    struct EndsInA;

    impl Automaton for EndsInA {
        type State = u8;

        fn start(&self) -> u8 {
            0
        }

        fn is_match(&self, last: &u8) -> bool {
            *last == b'a'
        }

        fn accept(&self, _last: &u8, byte: u8) -> u8 {
            byte
        }
    }

    const PENDING: u8 = 0;
    const CLAIMED: u8 = 1;

    /// An executor over a one-worker pool whose tasks carry a claim guard: the worker claims a
    /// task (pending to claimed) before running it and skips it when its result is no longer
    /// wanted, as quickwit's search pool does (FORK-37).
    /// `released` turns true when the task's guard is released: its closure has ended, or the
    /// worker skipped it.
    fn one_worker_executor(
        pool: Arc<rayon::ThreadPool>,
        released: Arc<std::sync::atomic::AtomicBool>,
    ) -> impl FnOnce(
        Box<dyn FnOnce() -> io::Result<()> + Send>,
    )
        -> std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<()>> + Send>> {
        struct Released(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for Released {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        move |task| {
            let released = Released(released);
            let guard = Arc::new(std::sync::atomic::AtomicU8::new(PENDING));
            let (tx, rx) = futures::channel::oneshot::channel();
            pool.spawn(move || {
                let _released = released;
                if tx.is_canceled() {
                    return;
                }
                if guard
                    .compare_exchange(PENDING, CLAIMED, Ordering::SeqCst, Ordering::SeqCst)
                    .is_err()
                {
                    return;
                }
                let _ = tx.send(task());
            });
            Box::pin(async move {
                rx.await
                    .map_err(|_| io::Error::other("the task was skipped"))?
            })
        }
    }

    /// Whether the pool's one worker is free: a probe task runs within the wait.
    fn worker_free(pool: &rayon::ThreadPool, wait: Duration) -> bool {
        let (tx, rx) = std::sync::mpsc::channel();
        pool.spawn(move || {
            let _ = tx.send(());
        });
        rx.recv_timeout(wait).is_ok()
    }

    fn wait_for(what: &str, cond: impl Fn() -> bool) {
        for _ in 0..500 {
            if cond() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("timed out waiting for {what}");
    }

    /// The real warmup on a one-worker pool with a claim guard: the walk occupies the sole worker
    /// and fills the descriptor channel while the downloads are held at their first reads; the
    /// downloads need no worker, so releasing the reads lets them drain the channel and the walk
    /// end, and every posting list is read (CORE-SRCH-RES-026).
    #[test]
    fn the_walk_on_the_sole_worker_waits_for_held_downloads_that_need_no_worker() {
        let gate = Arc::new(Gate::default());
        let reads = Arc::new(AtomicUsize::new(0));
        let reader = spread_index(gate.clone(), reads.clone());
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let executor = one_worker_executor(pool.clone(), released.clone());
        let warm = std::thread::spawn(move || {
            futures::executor::block_on(
                reader.warm_postings_automaton_with_capacity(EndsInA, executor, 1),
            )
        });
        wait_for("the first held download", || {
            reads.load(Ordering::SeqCst) >= 1
        });
        assert!(
            !worker_free(&pool, Duration::from_millis(300)),
            "the walk holds the sole worker, waiting on the full channel"
        );
        let held = reads.load(Ordering::SeqCst);
        assert!(
            held <= 5,
            "only the downloads in flight have started: {held}"
        );
        assert!(
            !released.load(Ordering::SeqCst),
            "the walk's guard is held while it waits"
        );
        gate.open();
        assert!(warm.join().unwrap().unwrap(), "postings were found");
        assert_eq!(
            reads.load(Ordering::SeqCst),
            TERMS,
            "every posting list was read"
        );
        assert!(
            released.load(Ordering::SeqCst),
            "the walk ended and released its guard"
        );
        assert!(worker_free(&pool, Duration::from_secs(5)), "the walk ended");
    }

    /// Dropping the warmup while its walk waits on the full channel on the sole worker drops the
    /// channel's receiver, which wakes the walk: its closure fails and ends, freeing the worker
    /// (CORE-SRCH-RES-026, CORE-SRCH-WARM-018).
    #[test]
    fn dropping_the_warmup_frees_the_worker_its_waiting_walk_holds() {
        let gate = Arc::new(Gate::default());
        let reads = Arc::new(AtomicUsize::new(0));
        let reader = spread_index(gate, reads.clone());
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let executor = one_worker_executor(pool.clone(), released.clone());
        let (cancel_tx, cancel_rx) = futures::channel::oneshot::channel::<()>();
        let warm = std::thread::spawn(move || {
            futures::executor::block_on(async move {
                let warm = std::pin::pin!(
                    reader.warm_postings_automaton_with_capacity(EndsInA, executor, 1)
                );
                // Dropped here when the cancellation comes first.
                let _ = futures::future::select(warm, cancel_rx).await;
            })
        });
        wait_for("the first held download", || {
            reads.load(Ordering::SeqCst) >= 1
        });
        assert!(
            !worker_free(&pool, Duration::from_millis(300)),
            "the walk holds the sole worker"
        );
        assert!(
            !released.load(Ordering::SeqCst),
            "the blocked walk holds its guard"
        );
        cancel_tx.send(()).unwrap();
        warm.join().unwrap();
        wait_for("the blocked walk's guard released", || {
            released.load(Ordering::SeqCst)
        });
        assert!(
            worker_free(&pool, Duration::from_secs(5)),
            "the walk's closure ended once the warmup was dropped"
        );
    }

    /// The bytes of channel storage a caller charges cover the descriptors the channel holds.
    #[test]
    fn the_channel_storage_is_bounded() {
        assert!(
            POSTING_RANGE_CHANNEL_BYTES
                >= (POSTING_RANGE_CHANNEL_CAPACITY + 1) * std::mem::size_of::<Range<usize>>()
        );
    }
}

#[cfg(test)]
mod term_freq_tests {
    use std::io;
    use std::ops::Range;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use common::{HasLen, OwnedBytes};

    use super::InvertedIndexReader;
    use crate::directory::{FileHandle, FileSlice};
    use crate::schema::{Schema, TEXT};
    use crate::{Index, TantivyDocument, Term};

    #[test]
    fn term_freq_upper_bound_covers_full_blocks_and_vint_tails() -> crate::Result<()> {
        let mut schema = Schema::builder();
        let field = schema.add_text_field("text", TEXT);
        let index = Index::create_in_ram(schema.build());
        let mut writer = index.writer_for_tests::<TantivyDocument>()?;
        for doc in 0..129 {
            let mut text = String::from("uniform ");
            if doc < 128 {
                text.push_str("full ");
                text.push_str("spike ");
                if doc == 12 {
                    text.push_str(&"spike ".repeat(8));
                }
            }
            if doc == 128 {
                text.push_str(&"tail ".repeat(257));
                text.push_str("tiny ");
            }
            writer.add_document(doc!(field => text))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let reader = searcher.segment_reader(0).inverted_index(field)?;
        for (key, expected, exact) in [
            ("full", 1, 1),
            ("spike", 16, 9),
            ("tail", 257, 257),
            ("uniform", 1, 1),
            ("tiny", 1, 1),
        ] {
            let info = reader
                .get_term_info(&Term::from_field_text(field, key))?
                .unwrap();
            assert_eq!(reader.term_freq_upper_bound(&info)?, expected, "{key}");
            let maximum = reader.max_term_freq(&info)?;
            assert_eq!(maximum, exact, "{key}");
            if key == "uniform" {
                // The first 128 positions form a zero-bit block, followed by one VInt.
                let bytes = reader
                    .positions_file_slice
                    .read_bytes_slice(info.positions_range.clone())?;
                assert_eq!(bytes.len(), 3);
                assert_eq!(bytes.as_slice()[1], 0);
            }
            assert!(reader.term_freq_length_bound(&info) >= maximum, "{key}");
        }
        Ok(())
    }

    #[derive(Debug)]
    struct CountingBytes {
        bytes: OwnedBytes,
        reads: Arc<AtomicUsize>,
    }

    impl HasLen for CountingBytes {
        fn len(&self) -> usize {
            self.bytes.len()
        }
    }

    #[async_trait::async_trait]
    impl FileHandle for CountingBytes {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            Ok(self.bytes.slice(range))
        }
    }

    /// The reader's posting list behind a read counter, with no positions file: a read of the
    /// positions fails.
    fn postings_only(
        reader: &InvertedIndexReader,
    ) -> io::Result<(InvertedIndexReader, Arc<AtomicUsize>)> {
        let reads = Arc::new(AtomicUsize::new(0));
        let handle = CountingBytes {
            bytes: reader.postings_file_slice.read_bytes()?,
            reads: reads.clone(),
        };
        Ok((
            InvertedIndexReader {
                termdict: reader.termdict.clone(),
                postings_file_slice: FileSlice::new(Arc::new(handle)),
                positions_file_slice: FileSlice::empty(),
                record_option: reader.record_option,
                total_num_tokens: reader.total_num_tokens,
            },
            reads,
        ))
    }

    /// The bound reads the posting list only: the positions range is the larger one and the
    /// one a caller's cache is least likely to hold. A short list takes one read; a long list
    /// reads its skip data and its tail block.
    #[test]
    fn term_freq_upper_bound_reads_the_posting_list_only() -> crate::Result<()> {
        let mut schema = Schema::builder();
        let field = schema.add_text_field("text", TEXT);
        let index = Index::create_in_ram(schema.build());
        let mut writer = index.writer_for_tests::<TantivyDocument>()?;
        for doc in 0..20_000u32 {
            let mut text = format!("short{} ", doc % 2);
            if doc < 2_000 {
                text.push_str("quick ");
            }
            if doc % 3 == 0 {
                text.push_str(&"long ".repeat(1 + (doc as usize % 7)));
            }
            writer.add_document(doc!(field => text))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let reader = searcher.segment_reader(0).inverted_index(field)?;
        let (counted, reads) = postings_only(&reader)?;
        for (key, max_reads) in [("quick", 1), ("short0", 2), ("long", 2)] {
            let info = reader
                .get_term_info(&Term::from_field_text(field, key))?
                .unwrap();
            let maximum = reader.max_term_freq(&info)?;
            reads.store(0, Ordering::SeqCst);
            let bound = counted.term_freq_upper_bound(&info)?;
            let made = reads.load(Ordering::SeqCst);
            assert!(bound >= maximum, "{key}: {bound} < {maximum}");
            assert!(made <= max_reads, "{key}: {made} posting list reads");
            if info.postings_range.len() <= 4_096 {
                assert_eq!(made, 1, "{key}: a short list takes one read");
            }
        }
        // The tail block's frequencies are exact.
        let info = reader
            .get_term_info(&Term::from_field_text(field, "quick"))?
            .unwrap();
        assert_eq!(info.doc_freq, 2_000);
        assert_eq!(counted.term_freq_upper_bound(&info)?, 1);
        Ok(())
    }
}
