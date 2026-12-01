//! A segment whose `.fast` file is served as its own column data followed by columns
//! appended with `ColumnarSerializer::try_new_appending` answers queries, aggregations and
//! fast-field lookups as a segment written with all of its columns does.
use std::io;
use std::ops::{Bound, Range};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use columnar::{ColumnarFooter, ColumnarReader, ColumnarSerializer, ScratchBudget, ScratchOwner};
use common::{HasLen, OwnedBytes};

use crate::aggregation::agg_req::Aggregations;
use crate::aggregation::agg_result::AggregationResults;
use crate::aggregation::{AggContextParams, AggregationCollector};
use crate::collector::DocSetCollector;
use crate::directory::error::{DeleteError, OpenReadError, OpenWriteError};
use crate::directory::{
    Directory, FileHandle, FileSlice, RamDirectory, WatchCallback, WatchHandle, WritePtr,
};
use crate::index::SegmentComponent;
use crate::query::{AllQuery, Query, RangeQuery};
use crate::schema::{
    FAST, Field, NumericOptions, STORED, STRING, Schema, SchemaBuilder, TextOptions,
};
use crate::{DocAddress, Index, IndexWriter, TantivyDocument, Term};

const NUM_DOCS: u64 = 300;

struct Unlimited;
impl ScratchBudget for Unlimited {
    fn reserve(&self, _: u64, _: ScratchOwner, _: usize) -> io::Result<()> {
        Ok(())
    }
    fn release(&self, _: u64, _: ScratchOwner, _: usize) {}
}

/// Fields `a`, `f` and `s` are the segment's own fast fields; `b`, `n` and `t` are fast in
/// the full schema only, and served from appended columns.
fn schema(appended_fast: bool) -> Schema {
    let mut builder: SchemaBuilder = Schema::builder();
    builder.add_u64_field("a", FAST | STORED);
    builder.add_f64_field("f", FAST);
    builder.add_text_field("s", STRING | FAST);
    let numeric = if appended_fast {
        NumericOptions::default().set_fast()
    } else {
        NumericOptions::default().set_stored()
    };
    builder.add_u64_field("b", numeric.clone());
    builder.add_i64_field("n", numeric);
    let text = if appended_fast {
        TextOptions::default().set_fast_no_tokenizer()
    } else {
        TextOptions::default().set_stored()
    };
    builder.add_text_field("t", text);
    builder.build()
}

fn field(schema: &Schema, name: &str) -> Field {
    schema.get_field(name).unwrap()
}

/// One single-segment index. Without `appended`, documents hold the own fields only.
fn build(dir: RamDirectory, schema: Schema, appended: bool) -> Index {
    let index = Index::create(dir, schema.clone(), Default::default()).unwrap();
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 50_000_000).unwrap();
    for i in 0..NUM_DOCS {
        let mut doc = TantivyDocument::default();
        doc.add_u64(field(&schema, "a"), i * 3);
        doc.add_f64(field(&schema, "f"), i as f64 / 4.0);
        doc.add_text(field(&schema, "s"), format!("s{}", i % 11));
        if appended {
            if i % 5 != 0 {
                doc.add_u64(field(&schema, "b"), (i * 7) % 101);
            }
            doc.add_i64(field(&schema, "n"), i as i64 - 150);
            if i % 4 == 1 {
                doc.add_i64(field(&schema, "n"), -(i as i64));
            }
            doc.add_text(field(&schema, "t"), format!("t{}", i % 13));
        }
        writer.add_document(doc).unwrap();
    }
    writer.commit().unwrap();
    index
}

fn fast_path(index: &Index) -> PathBuf {
    let metas = index.searchable_segment_metas().unwrap();
    assert_eq!(metas.len(), 1);
    metas[0].relative_path(SegmentComponent::FastFields)
}

/// Serves `path` as `base` followed by `tail`.
#[derive(Debug)]
struct ComposedFile {
    base: FileSlice,
    tail: OwnedBytes,
}
impl HasLen for ComposedFile {
    fn len(&self) -> usize {
        self.base.len() + self.tail.len()
    }
}
impl FileHandle for ComposedFile {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        let split = self.base.len();
        if range.end <= split {
            self.base.read_bytes_slice(range)
        } else if range.start >= split {
            Ok(self.tail.slice(range.start - split..range.end - split))
        } else {
            let mut joined = self.base.read_bytes_slice(range.start..split)?.to_vec();
            joined.extend_from_slice(&self.tail.as_slice()[..range.end - split]);
            Ok(OwnedBytes::new(joined))
        }
    }
}

/// A directory serving one composed file and a replaced `meta.json` over another directory.
#[derive(Clone, Debug)]
struct ComposedDirectory {
    inner: RamDirectory,
    path: PathBuf,
    file: Arc<ComposedFile>,
    meta: Vec<u8>,
}
impl Directory for ComposedDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        if path == self.path {
            Ok(self.file.clone())
        } else {
            self.inner.get_file_handle(path)
        }
    }
    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        self.inner.delete(path)
    }
    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        self.inner.exists(path)
    }
    fn open_write(&self, path: &Path) -> Result<WritePtr, OpenWriteError> {
        self.inner.open_write(path)
    }
    fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
        if path == Path::new("meta.json") {
            Ok(self.meta.clone())
        } else {
            self.inner.atomic_read(path)
        }
    }
    fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.inner.atomic_write(path, data)
    }
    fn watch(&self, watch_callback: WatchCallback) -> crate::Result<WatchHandle> {
        self.inner.watch(watch_callback)
    }
    fn sync_directory(&self) -> io::Result<()> {
        Ok(())
    }
}

/// The base index (own fast fields only), with its segment's `.fast` file composed from its
/// own column data and the columns `b`, `n` and `t` copied from the reference index.
fn composed_index(reference: &Index) -> Index {
    let base_dir = RamDirectory::create();
    let base = build(base_dir.clone(), schema(false), false);
    let path = fast_path(&base);
    // The raw file ends with tantivy's footer; the managed read strips it.
    let raw = base_dir.open_read(&path).unwrap();
    let body = base
        .directory()
        .open_read(&path)
        .unwrap()
        .read_bytes()
        .unwrap();
    let tantivy_footer = raw.slice_from(body.len()).read_bytes().unwrap();
    let footer =
        ColumnarFooter::parse(&body.as_slice()[body.len() - ColumnarFooter::NUM_BYTES..]).unwrap();
    let column_data_len = footer.column_data_num_bytes(body.len() as u64).unwrap();
    let directory = body.slice(column_data_len as usize..body.len() - ColumnarFooter::NUM_BYTES);

    let reference_fast = reference
        .directory()
        .open_read(&fast_path(reference))
        .unwrap();
    let reference_columnar = ColumnarReader::open(reference_fast).unwrap();
    let mut output = Vec::new();
    let mut serializer = ColumnarSerializer::try_new_appending(
        &mut output,
        Arc::new(Unlimited),
        &footer,
        column_data_len,
        directory,
    )
    .unwrap();
    for (name, handle) in reference_columnar.list_columns().unwrap() {
        if ["b", "n", "t"].contains(&name.as_str()) {
            serializer
                .write_existing_column(&name, &handle.open().unwrap())
                .unwrap();
        }
    }
    serializer.finalize(footer.num_rows()).unwrap();
    output.extend_from_slice(tantivy_footer.as_slice());

    let mut meta: serde_json::Value =
        serde_json::from_slice(&base_dir.atomic_read(Path::new("meta.json")).unwrap()).unwrap();
    meta["schema"] = serde_json::to_value(schema(true)).unwrap();
    let directory = ComposedDirectory {
        inner: base_dir,
        path,
        file: Arc::new(ComposedFile {
            base: raw.slice(0..column_data_len as usize),
            tail: OwnedBytes::new(output),
        }),
        meta: serde_json::to_vec(&meta).unwrap(),
    };
    Index::open(directory).unwrap()
}

fn matching_docs(index: &Index, query: &dyn Query) -> Vec<DocAddress> {
    let searcher = index.reader().unwrap().searcher();
    let mut docs: Vec<DocAddress> = searcher
        .search(query, &DocSetCollector)
        .unwrap()
        .into_iter()
        .collect();
    docs.sort();
    docs
}

fn aggregate(index: &Index, request: serde_json::Value) -> serde_json::Value {
    let request: Aggregations = serde_json::from_value(request).unwrap();
    let collector = AggregationCollector::from_aggs(
        request,
        AggContextParams::new(Default::default(), index.tokenizers().clone()),
    );
    let searcher = index.reader().unwrap().searcher();
    let result: AggregationResults = searcher.search(&AllQuery, &collector).unwrap();
    serde_json::to_value(result).unwrap()
}

#[test]
fn appended_columns_answer_as_a_segment_written_with_them() {
    let reference = build(RamDirectory::create(), schema(true), true);
    let composed = composed_index(&reference);
    let full = schema(true);

    // Range queries over appended and own columns.
    let queries: Vec<Box<dyn Query>> = vec![
        Box::new(RangeQuery::new(
            Bound::Included(Term::from_field_u64(field(&full, "b"), 10)),
            Bound::Excluded(Term::from_field_u64(field(&full, "b"), 40)),
        )),
        Box::new(RangeQuery::new(
            Bound::Included(Term::from_field_i64(field(&full, "n"), -100)),
            Bound::Included(Term::from_field_i64(field(&full, "n"), 20)),
        )),
        Box::new(RangeQuery::new(
            Bound::Included(Term::from_field_u64(field(&full, "a"), 30)),
            Bound::Unbounded,
        )),
    ];
    for query in &queries {
        let expected = matching_docs(&reference, query.as_ref());
        assert!(!expected.is_empty());
        assert_eq!(matching_docs(&composed, query.as_ref()), expected);
    }

    // Terms aggregations over appended and own string columns, with a metric over another.
    for (terms, metric) in [("t", "b"), ("s", "n"), ("t", "a")] {
        let request = serde_json::json!({
            "group": {
                "terms": { "field": terms, "size": 100 },
                "aggs": { "total": { "sum": { "field": metric } } }
            }
        });
        let expected = aggregate(&reference, request.clone());
        assert_eq!(aggregate(&composed, request), expected);
    }

    // Typed fast-field lookups.
    let reference_searcher = reference.reader().unwrap().searcher();
    let composed_searcher = composed.reader().unwrap().searcher();
    let expected = reference_searcher.segment_reader(0).fast_fields();
    let actual = composed_searcher.segment_reader(0).fast_fields();
    let (expected_b, actual_b) = (expected.u64("b").unwrap(), actual.u64("b").unwrap());
    let (expected_n, actual_n) = (expected.i64("n").unwrap(), actual.i64("n").unwrap());
    let (expected_a, actual_a) = (expected.u64("a").unwrap(), actual.u64("a").unwrap());
    let expected_t = expected.str("t").unwrap().unwrap();
    let actual_t = actual.str("t").unwrap().unwrap();
    for doc in 0..NUM_DOCS as u32 {
        assert_eq!(actual_b.first(doc), expected_b.first(doc));
        assert_eq!(
            actual_n.values_for_doc(doc).collect::<Vec<_>>(),
            expected_n.values_for_doc(doc).collect::<Vec<_>>()
        );
        assert_eq!(actual_a.first(doc), expected_a.first(doc));
        let term = |column: &columnar::StrColumn| {
            let ord = column.term_ords(doc).next().unwrap();
            let mut term = String::new();
            column.ord_to_str(ord, &mut term).unwrap();
            term
        };
        assert_eq!(term(&actual_t), term(&expected_t));
    }
}
