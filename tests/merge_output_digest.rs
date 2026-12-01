//! Cross-revision check of merged segment bytes.
//!
//! Builds a deterministic series of random segment sets (deletes, merge-time filters that
//! leave segments empty, index sorting, several indexed fields of different kinds), merges
//! each one and writes every file of the merged segment to `$MERGE_DIGEST_OUT/case_<n>/`.
//! Running it on two revisions and comparing the directories (`diff -r`) shows whether a
//! change to the merge altered its output. Uses the public API only, so the same file runs
//! on older revisions.
//!
//! ```text
//! MERGE_DIGEST_OUT=/tmp/out MERGE_DIGEST_CASES=200 \
//!     cargo test --release --test merge_output_digest -- --ignored --nocapture
//! ```

use std::path::PathBuf;

use rand::prelude::*;
use rand::rngs::StdRng;
use tantivy::directory::RamDirectory;
use tantivy::fastfield::{write_alive_bitset, AliveBitSet};
use tantivy::index::SegmentComponent;
use tantivy::indexer::{merge_filtered_segments, NoMergePolicy};
use tantivy::schema::{
    IndexRecordOption, Schema, TextFieldIndexing, TextOptions, FAST, INDEXED, STORED, TEXT,
};
use tantivy::{
    BitSet, Directory, Index, IndexSettings, IndexSortByField, IndexWriter, Order, TantivyDocument,
    Term,
};

const WORDS: [&str; 9] = ["a", "b", "c", "d", "été", "日本", "straße", "y", "z"];

const COMPONENTS: [SegmentComponent; 6] = [
    SegmentComponent::Postings,
    SegmentComponent::Positions,
    SegmentComponent::Terms,
    SegmentComponent::FieldNorms,
    SegmentComponent::FastFields,
    SegmentComponent::Store,
];

fn schema() -> Schema {
    let mut builder = Schema::builder();
    builder.add_text_field(
        "basic",
        TextOptions::default().set_indexing_options(
            TextFieldIndexing::default().set_index_option(IndexRecordOption::Basic),
        ),
    );
    builder.add_text_field(
        "freqs",
        TextOptions::default().set_indexing_options(
            TextFieldIndexing::default().set_index_option(IndexRecordOption::WithFreqs),
        ),
    );
    builder.add_text_field("body", TEXT | STORED);
    builder.add_u64_field("id", INDEXED | STORED);
    builder.add_i64_field("num", INDEXED);
    builder.add_u64_field("sort", INDEXED | FAST);
    builder.add_json_field("json", TEXT);
    builder.add_text_field("stored", STORED);
    builder.build()
}

fn random_text(rng: &mut StdRng, max_words: usize) -> String {
    let num_words = rng.random_range(0..=max_words);
    (0..num_words)
        .map(|_| WORDS[rng.random_range(0..WORDS.len())])
        .collect::<Vec<_>>()
        .join(" ")
}

/// What a case exercised, for the summary line.
#[derive(Default)]
struct Stats {
    cases: usize,
    merged_non_empty: usize,
    sorted: usize,
    with_writer_deletes: usize,
    with_empty_segment_in_merge: usize,
    with_filter: usize,
    segments: usize,
}

/// Merges one random segment set; returns the merged segment's files.
fn run_case(seed: u64, stats: &mut Stats) -> Vec<(SegmentComponent, Vec<u8>)> {
    stats.cases += 1;
    let mut rng = StdRng::seed_from_u64(seed);
    let schema = schema();
    let id_field = schema.get_field("id").unwrap();
    let sorted = rng.random_bool(0.3);
    stats.sorted += sorted as usize;
    let mut with_deletes = false;
    let settings = IndexSettings {
        sort_by_field: sorted.then(|| IndexSortByField {
            field: "sort".to_string(),
            order: if rng.random_bool(0.5) {
                Order::Asc
            } else {
                Order::Desc
            },
        }),
        ..IndexSettings::default()
    };
    let index = Index::builder()
        .schema(schema.clone())
        .settings(settings.clone())
        .create_in_ram()
        .unwrap();
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 50_000_000).unwrap();
    writer.set_merge_policy(Box::new(NoMergePolicy));

    let num_segments = rng.random_range(1..=6);
    let mut next_id = 0u64;
    // Per committed segment, keyed by its first doc id: an optional merge-time filter.
    let mut filters: Vec<(u64, Option<u32>)> = Vec::new();
    for _ in 0..num_segments {
        let num_docs = match rng.random_range(0..6) {
            0 => 0,
            1 => 1,
            2 => 128,
            3 => 129,
            _ => rng.random_range(0..700),
        };
        if num_docs == 0 {
            continue;
        }
        let first_id = next_id;
        let max_words = rng.random_range(0..8);
        for _ in 0..num_docs {
            let json = serde_json::json!({
                "id": next_id,
                "basic": random_text(&mut rng, max_words),
                "freqs": random_text(&mut rng, max_words),
                "body": random_text(&mut rng, max_words),
                "num": rng.random_range(-50i64..50),
                "sort": rng.random_range(0u64..1_000),
                "json": { "k": random_text(&mut rng, 3), "n": rng.random_range(0u64..5) },
                "stored": random_text(&mut rng, 2),
            });
            let doc = TantivyDocument::parse_json(&schema, &json.to_string()).unwrap();
            writer.add_document(doc).unwrap();
            next_id += 1;
        }
        writer.commit().unwrap();
        if rng.random_bool(0.35) {
            let modulo = rng.random_range(1..5u64);
            for doc_id in (first_id..next_id).filter(|doc_id| doc_id % modulo == 0) {
                writer.delete_term(Term::from_field_u64(id_field, doc_id));
            }
            writer.commit().unwrap();
            with_deletes = true;
        }
        // Merge-time filter; modulo 1 leaves the segment empty in the merge.
        let filter = rng.random_bool(0.25).then(|| rng.random_range(1..5u32));
        filters.push((first_id, filter));
    }
    writer.wait_merging_threads().unwrap();

    let mut segments = index.searchable_segments().unwrap();
    if segments.is_empty() {
        return Vec::new();
    }
    // Order segments by their first doc id, so the case is independent of segment uuids.
    let first_id_of = |segment: &tantivy::Segment| -> u64 {
        let reader = tantivy::SegmentReader::open(segment).unwrap();
        let doc: TantivyDocument = reader.get_store_reader(0).unwrap().get(0).unwrap();
        use tantivy::schema::Value;
        doc.get_first(id_field).unwrap().as_u64().unwrap()
    };
    segments.sort_by_cached_key(first_id_of);
    stats.with_writer_deletes += with_deletes as usize;
    stats.segments += segments.len();
    let mut with_filter = false;
    let mut with_empty = false;
    let alive_bitsets = segments
        .iter()
        .map(|segment| {
            let first_id = first_id_of(segment);
            let filter = filters
                .iter()
                .find(|(id, _)| *id == first_id)
                .and_then(|(_, filter)| *filter)?;
            let max_doc = segment.meta().max_doc();
            with_filter = true;
            with_empty |= filter == 1;
            let mut bitset = BitSet::with_max_value_and_full(max_doc);
            for doc in (0..max_doc).filter(|doc| doc % filter == 0) {
                bitset.remove(doc);
            }
            let mut bytes = Vec::new();
            write_alive_bitset(&bitset, &mut bytes).unwrap();
            Some(AliveBitSet::open(tantivy::directory::OwnedBytes::new(
                bytes,
            )))
        })
        .collect();
    stats.with_filter += with_filter as usize;
    stats.with_empty_segment_in_merge += with_empty as usize;

    let merged = merge_filtered_segments(
        &segments,
        settings,
        alive_bitsets,
        Box::new(RamDirectory::create()) as Box<dyn Directory>,
    )
    .unwrap();
    let merged_segments = merged.searchable_segments().unwrap();
    assert!(merged_segments.len() <= 1);
    let Some(segment) = merged_segments.into_iter().next() else {
        return Vec::new();
    };
    stats.merged_non_empty += 1;
    COMPONENTS
        .iter()
        .map(|component| {
            let bytes = segment
                .open_read(component.clone())
                .unwrap()
                .read_bytes()
                .unwrap()
                .as_slice()
                .to_vec();
            (component.clone(), bytes)
        })
        .collect()
}

#[test]
#[ignore = "cross-revision tool: set MERGE_DIGEST_OUT and compare two runs"]
fn dump_merge_outputs() {
    let out = PathBuf::from(std::env::var("MERGE_DIGEST_OUT").expect("set MERGE_DIGEST_OUT"));
    let num_cases: u64 = std::env::var("MERGE_DIGEST_CASES")
        .ok()
        .map(|cases| cases.parse().unwrap())
        .unwrap_or(100);
    let mut stats = Stats::default();
    for seed in 0..num_cases {
        let dir = out.join(format!("case_{seed:04}"));
        std::fs::create_dir_all(&dir).unwrap();
        for (component, bytes) in run_case(seed, &mut stats) {
            std::fs::write(dir.join(format!("{component:?}")), bytes).unwrap();
        }
    }
    eprintln!(
        "cases={} merged_non_empty={} sorted={} with_writer_deletes={} with_filter={} \
         with_empty_segment_in_merge={} source_segments={}",
        stats.cases,
        stats.merged_non_empty,
        stats.sorted,
        stats.with_writer_deletes,
        stats.with_filter,
        stats.with_empty_segment_in_merge,
        stats.segments,
    );
}
