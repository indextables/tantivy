//! `index_json_value` is usable outside the crate: a `PostingsWriter` that records the terms it
//! receives sees the paths, types and positions a JSON field is indexed with.

use std::io;

use tantivy::indexer::{DocIdMapping, IndexingTerm, OrderedPathId};
use tantivy::json_utils::{index_json_value, IndexingPositionsPerPath, JsonPathWriter};
use tantivy::postings::{Addr, FieldSerializer, IndexingContext, PostingsWriter};
use tantivy::schema::{Field, OwnedValue, Type};
use tantivy::tokenizer::{SimpleTokenizer, TextAnalyzer};
use tantivy::DocId;

#[derive(Default)]
struct RecordedTerms(Vec<(u32, Type, Vec<u8>, u32)>);

impl PostingsWriter for RecordedTerms {
    fn subscribe(
        &mut self,
        _doc: DocId,
        pos: u32,
        term: &IndexingTerm,
        _ctx: &mut IndexingContext,
    ) {
        let value = &term.serialized_term()[4..];
        let path_id = u32::from_be_bytes(value[..4].try_into().unwrap());
        let typ = Type::from_code(value[4]).unwrap();
        self.0.push((path_id, typ, value[5..].to_vec(), pos));
    }

    fn serialize(
        &self,
        _term_addrs: &[(Field, OrderedPathId, &[u8], Addr)],
        _ordered_id_to_path: &[&str],
        _doc_id_map: Option<&DocIdMapping>,
        _ctx: &IndexingContext,
        _serializer: &mut FieldSerializer,
    ) -> io::Result<()> {
        Ok(())
    }

    fn total_num_tokens(&self) -> u64 {
        self.0.len() as u64
    }
}

#[test]
fn test_index_json_value_with_custom_postings_writer() {
    let value = OwnedValue::from(
        serde_json::from_str::<serde_json::Value>(
            r#"{"a": ["hello world", 7, "again"], "b": {"c": true, "d": 7.5, "e": null}}"#,
        )
        .unwrap(),
    );
    let mut ctx = IndexingContext::new(1 << 4);
    let mut terms = RecordedTerms::default();
    let mut term_buffer = IndexingTerm::with_capacity(16);
    term_buffer.set_field(Field::from_field_id(0));
    index_json_value(
        0,
        &value,
        &mut TextAnalyzer::from(SimpleTokenizer::default()),
        &mut term_buffer,
        &mut JsonPathWriter::new(),
        &mut terms,
        &mut ctx,
        &mut IndexingPositionsPerPath::default(),
    );
    assert_eq!(terms.total_num_tokens(), 6);

    let path_ids = ctx.path_to_unordered_id.unordered_id_to_ordered_id();
    let paths = ctx.path_to_unordered_id.ordered_id_to_path();
    let recorded: Vec<(&str, Type, &[u8], u32)> = terms
        .0
        .iter()
        .map(|(path_id, typ, value, pos)| {
            let path = paths[path_ids[*path_id as usize].path_id() as usize];
            (path, *typ, value.as_slice(), *pos)
        })
        .collect();
    let seven = tantivy::i64_to_u64(7).to_be_bytes();
    let seven_and_half = tantivy::f64_to_u64(7.5).to_be_bytes();
    let yes = 1u64.to_be_bytes();
    // The second string of the array starts after a position gap.
    assert_eq!(
        recorded,
        [
            ("a", Type::Str, &b"hello"[..], 0),
            ("a", Type::Str, &b"world"[..], 1),
            ("a", Type::I64, &seven[..], 0),
            ("a", Type::Str, &b"again"[..], 3),
            ("b\u{1}c", Type::Bool, &yes[..], 0),
            ("b\u{1}d", Type::F64, &seven_and_half[..], 0),
        ]
    );
}
