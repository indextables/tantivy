use std::future::Future;
use std::io;
use std::ops::Range;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use common::HasLen;

use super::InvertedIndexReader;
use crate::directory::{FileHandle, FileSlice, OwnedBytes};
use crate::schema::{Schema, Term, TEXT};
use crate::{Index, IndexWriter};

/// A file that records the byte ranges read from it.
#[derive(Debug)]
struct RecordingFile {
    bytes: OwnedBytes,
    reads: Arc<Mutex<Vec<Range<usize>>>>,
}

impl HasLen for RecordingFile {
    fn len(&self) -> usize {
        self.bytes.len()
    }
}

impl FileHandle for RecordingFile {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        self.reads.lock().unwrap().push(range.clone());
        Ok(self.bytes.slice(range))
    }

    // `FileHandle` is an `async_trait`; this is its expansion of an async `read_bytes_async`.
    fn read_bytes_async<'life0, 'async_trait>(
        &'life0 self,
        range: Range<usize>,
    ) -> Pin<Box<dyn Future<Output = io::Result<OwnedBytes>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        Self: 'async_trait,
    {
        let result = self.read_bytes(range);
        Box::pin(async move { result })
    }
}

type Reads = Arc<Mutex<Vec<Range<usize>>>>;

fn recording_reader(
    source: &InvertedIndexReader,
) -> crate::Result<(InvertedIndexReader, Reads, Reads)> {
    let mut reader = InvertedIndexReader::empty(source.record_option);
    reader.termdict = source.termdict.clone();
    let postings_reads = Reads::default();
    let positions_reads = Reads::default();
    reader.postings_file_slice = FileSlice::new(Arc::new(RecordingFile {
        bytes: source.postings_file_slice.read_bytes()?,
        reads: postings_reads.clone(),
    }));
    reader.positions_file_slice = FileSlice::new(Arc::new(RecordingFile {
        bytes: source.positions_file_slice.read_bytes()?,
        reads: positions_reads.clone(),
    }));
    Ok((reader, postings_reads, positions_reads))
}

#[test]
fn test_warm_postings_term_info_range_reads_what_the_range_warmup_reads() -> crate::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("text", TEXT);
    let index = Index::create_in_ram(schema.build());
    let mut writer: IndexWriter = index.writer_for_tests()?;
    for i in 0..40 {
        writer.add_document(doc!(field => format!("aa bb d{i:02} ee")))?;
    }
    writer.commit()?;
    let searcher = index.reader()?.searcher();
    let source = searcher.segment_reader(0).inverted_index(field)?;
    let start = Term::from_field_text(field, "d");
    let end = Term::from_field_text(field, "e");

    for with_positions in [true, false] {
        let (by_range, range_postings, range_positions) = recording_reader(&source)?;
        assert!(futures::executor::block_on(by_range.warm_postings_range(
            start.clone()..end.clone(),
            Some(10),
            with_positions,
        ))?);

        // Walk the same range keeping the keys, then warm the run of terms it took.
        let (by_term_infos, postings, positions) = recording_reader(&source)?;
        let mut stream = by_term_infos
            .terms()
            .range()
            .ge(start.serialized_value_bytes())
            .lt(end.serialized_value_bytes())
            .limit(10)
            .into_stream()?;
        let mut taken = Vec::new();
        while taken.len() < 10 && stream.advance() {
            taken.push((stream.key().to_vec(), stream.value().clone()));
        }
        assert_eq!(taken.len(), 10);
        assert_eq!(taken[0].0, b"d00");
        futures::executor::block_on(by_term_infos.warm_postings_term_info_range(
            &taken[0].1,
            &taken[9].1,
            with_positions,
        ))?;
        assert_eq!(*postings.lock().unwrap(), *range_postings.lock().unwrap());
        assert_eq!(*positions.lock().unwrap(), *range_positions.lock().unwrap());
        assert_eq!(postings.lock().unwrap().len(), 1);
        assert_eq!(positions.lock().unwrap().len(), usize::from(with_positions));
    }
    Ok(())
}
