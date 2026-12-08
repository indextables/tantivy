use std::sync::Arc;

use super::{prefix_end, CompletionTermInfos, PhrasePrefixScorer};
use crate::fieldnorm::FieldNormReader;
use crate::index::SegmentReader;
use crate::postings::SegmentPostings;
use crate::query::bm25::Bm25Weight;
use crate::query::explanation::does_not_match;
use crate::query::{EmptyScorer, Explanation, PositionBudget, Scorer, Weight};
use crate::schema::{IndexRecordOption, Term};
use crate::{DocId, DocSet, Score};

pub struct PhrasePrefixWeight {
    phrase_terms: Vec<(usize, Term)>,
    prefix: (usize, Term),
    similarity_weight_opt: Option<Bm25Weight>,
    max_expansions: u32,
    completions: Option<Arc<Vec<Term>>>,
    completion_term_infos: Option<CompletionTermInfos>,
    position_budget: Option<PositionBudget>,
}

impl PhrasePrefixWeight {
    /// Creates a new phrase weight.
    /// If `similarity_weight_opt` is None, then scoring is disabled
    pub fn new(
        phrase_terms: Vec<(usize, Term)>,
        prefix: (usize, Term),
        similarity_weight_opt: Option<Bm25Weight>,
        max_expansions: u32,
    ) -> PhrasePrefixWeight {
        PhrasePrefixWeight {
            phrase_terms,
            prefix,
            similarity_weight_opt,
            max_expansions,
            completions: None,
            completion_term_infos: None,
            position_budget: None,
        }
    }

    /// Matches the last position against exactly `completions` (sorted, without duplicates)
    /// instead of the dictionary terms beginning with the prefix.
    pub(crate) fn set_completions(&mut self, completions: Arc<Vec<Term>>) {
        self.completions = Some(completions);
    }

    /// Opens the completions of each segment from the dictionary entries `term_infos` returns
    /// for it (see [`super::PhrasePrefixQuery::set_completions_with_term_infos`]).
    pub(crate) fn set_completion_term_infos(&mut self, term_infos: CompletionTermInfos) {
        self.completion_term_infos = Some(term_infos);
    }

    /// Makes the scorers of this weight charge `position_budget` (see [`PositionBudget`]).
    pub(crate) fn set_position_budget(&mut self, position_budget: PositionBudget) {
        self.position_budget = Some(position_budget);
    }

    fn fieldnorm_reader(&self, reader: &SegmentReader) -> crate::Result<FieldNormReader> {
        let field = self.phrase_terms[0].1.field();
        if self.similarity_weight_opt.is_some() {
            if let Some(fieldnorm_reader) = reader.fieldnorms_readers().get_field(field)? {
                return Ok(fieldnorm_reader);
            }
        }
        Ok(FieldNormReader::constant(reader.max_doc(), 1))
    }

    pub(crate) fn phrase_scorer(
        &self,
        reader: &SegmentReader,
        boost: Score,
    ) -> crate::Result<Option<PhrasePrefixScorer<SegmentPostings>>> {
        let similarity_weight_opt = self
            .similarity_weight_opt
            .as_ref()
            .map(|similarity_weight| similarity_weight.boost_by(boost));
        let fieldnorm_reader = self.fieldnorm_reader(reader)?;
        let mut term_postings_list = Vec::new();
        for &(offset, ref term) in &self.phrase_terms {
            if let Some(postings) = reader
                .inverted_index(term.field())?
                .read_postings(term, IndexRecordOption::WithFreqsAndPositions)?
            {
                term_postings_list.push((offset, postings));
            } else {
                return Ok(None);
            }
        }

        let inv_index = reader.inverted_index(self.prefix.1.field())?;
        if let Some(completions) = &self.completions {
            let mut suffixes = Vec::with_capacity(completions.len());
            let term_infos = self
                .completion_term_infos
                .as_ref()
                .and_then(|term_infos| term_infos(reader));
            if let Some(term_infos) = term_infos {
                for term_info in &term_infos {
                    suffixes.push(inv_index.read_postings_from_terminfo(
                        term_info,
                        IndexRecordOption::WithFreqsAndPositions,
                    )?);
                }
            } else {
                for completion in completions.iter() {
                    if let Some(postings) = inv_index
                        .read_postings(completion, IndexRecordOption::WithFreqsAndPositions)?
                    {
                        suffixes.push(postings);
                    }
                }
            }
            return Ok(Some(PhrasePrefixScorer::new(
                term_postings_list,
                similarity_weight_opt,
                fieldnorm_reader,
                suffixes,
                self.prefix.0,
                self.position_budget.clone(),
            )));
        }
        let mut stream = inv_index
            .terms()
            .range()
            .ge(self.prefix.1.serialized_value_bytes());
        if let Some(end) = prefix_end(self.prefix.1.serialized_value_bytes()) {
            stream = stream.lt(&end);
        }

        #[cfg(feature = "quickwit")]
        {
            // We don't have this on the fst, hence  we end up needing a feature flag.
            //
            // This is not a problem however as we enforce the limit below too.
            // The point of `stream.limit` is to limit the number of term dictionary
            // blocks being downloaded.
            stream = stream.limit(self.max_expansions as u64);
        }

        let mut stream = stream.into_stream()?;

        let mut suffixes = Vec::with_capacity(self.max_expansions as usize);
        let mut new_term = self.prefix.1.clone();
        while stream.advance() && (suffixes.len() as u32) < self.max_expansions {
            new_term.clear_with_type(new_term.typ());
            new_term.append_bytes(stream.key());
            if reader.has_deletes() {
                if let Some(postings) =
                    inv_index.read_postings(&new_term, IndexRecordOption::WithFreqsAndPositions)?
                {
                    suffixes.push(postings);
                }
            } else if let Some(postings) =
                inv_index.read_postings(&new_term, IndexRecordOption::WithFreqsAndPositions)?
            {
                suffixes.push(postings);
            }
        }

        Ok(Some(PhrasePrefixScorer::new(
            term_postings_list,
            similarity_weight_opt,
            fieldnorm_reader,
            suffixes,
            self.prefix.0,
            self.position_budget.clone(),
        )))
    }
}

impl Weight for PhrasePrefixWeight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        if let Some(scorer) = self.phrase_scorer(reader, boost)? {
            Ok(Box::new(scorer))
        } else {
            Ok(Box::new(EmptyScorer))
        }
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> crate::Result<Explanation> {
        let scorer_opt = self.phrase_scorer(reader, 1.0)?;
        if scorer_opt.is_none() {
            return Err(does_not_match(doc));
        }
        let mut scorer = scorer_opt.unwrap();
        if scorer.seek(doc) != doc {
            return Err(does_not_match(doc));
        }
        let fieldnorm_reader = self.fieldnorm_reader(reader)?;
        let fieldnorm_id = fieldnorm_reader.fieldnorm_id(doc);
        let phrase_count = scorer.phrase_count();
        let mut explanation = Explanation::new("Phrase Prefix Scorer", scorer.score());
        if let Some(similarity_weight) = self.similarity_weight_opt.as_ref() {
            explanation.add_detail(similarity_weight.explain(fieldnorm_id, phrase_count));
        }
        Ok(explanation)
    }
}

#[cfg(test)]
mod tests {
    use crate::collector::DocSetCollector;
    use crate::docset::{SeekDangerResult, TERMINATED};
    use crate::index::Index;
    use crate::query::position_budget::tests::TestCharger;
    use crate::query::{EnableScoring, PhrasePrefixQuery, PositionBudget, Query};
    use crate::schema::{Schema, TEXT};
    use crate::{DocSet, IndexWriter, Term};

    pub fn create_index(texts: &[&'static str]) -> crate::Result<Index> {
        let mut schema_builder = Schema::builder();
        let text_field = schema_builder.add_text_field("text", TEXT);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        {
            let mut index_writer: IndexWriter = index.writer_for_tests()?;
            for &text in texts {
                let doc = doc!(text_field=>text);
                index_writer.add_document(doc)?;
            }
            index_writer.commit()?;
        }
        Ok(index)
    }

    #[test]
    pub fn test_phrase_count_long() -> crate::Result<()> {
        let index = create_index(&[
            "aa bb dd cc",
            "aa aa bb c dd aa bb cc aa bb dc",
            " aa bb cd",
        ])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = PhrasePrefixQuery::new(vec![
            Term::from_field_text(text_field, "aa"),
            Term::from_field_text(text_field, "bb"),
            Term::from_field_text(text_field, "c"),
        ]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query
            .phrase_prefix_query_weight(enable_scoring)
            .unwrap()
            .unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 1);
        assert_eq!(phrase_scorer.phrase_count(), 2);
        assert_eq!(phrase_scorer.advance(), 2);
        assert_eq!(phrase_scorer.doc(), 2);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), TERMINATED);
        Ok(())
    }

    #[test]
    pub fn test_phrase_count_mid() -> crate::Result<()> {
        let index = create_index(&["aa dd cc", "aa aa bb c dd aa bb cc aa dc", " aa bb cd"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = PhrasePrefixQuery::new(vec![
            Term::from_field_text(text_field, "aa"),
            Term::from_field_text(text_field, "b"),
        ]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query
            .phrase_prefix_query_weight(enable_scoring)
            .unwrap()
            .unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 1);
        assert_eq!(phrase_scorer.phrase_count(), 2);
        assert_eq!(phrase_scorer.advance(), 2);
        assert_eq!(phrase_scorer.doc(), 2);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), TERMINATED);
        Ok(())
    }

    #[test]
    pub fn test_phrase_count_short() -> crate::Result<()> {
        let index = create_index(&["aa dd", "aa aa bb c dd aa bb cc aa dc", " aa bb cd"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = PhrasePrefixQuery::new(vec![Term::from_field_text(text_field, "c")]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        assert!(phrase_query
            .phrase_prefix_query_weight(enable_scoring)
            .unwrap()
            .is_none());
        let weight = phrase_query.weight(enable_scoring).unwrap();
        let mut phrase_scorer = weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(phrase_scorer.doc(), 1);
        assert_eq!(phrase_scorer.advance(), 2);
        assert_eq!(phrase_scorer.doc(), 2);
        assert_eq!(phrase_scorer.advance(), TERMINATED);
        Ok(())
    }

    fn matching_docs(index: &Index, query: &dyn Query) -> crate::Result<Vec<u32>> {
        let searcher = index.reader()?.searcher();
        let mut docs: Vec<u32> = searcher
            .search(query, &DocSetCollector)?
            .into_iter()
            .map(|doc_address| doc_address.doc_id)
            .collect();
        docs.sort_unstable();
        Ok(docs)
    }

    #[test]
    pub fn test_phrase_prefix_gap_before_last_term() -> crate::Result<()> {
        let index = create_index(&["aa bb cc dd", "aa bb dd", "aa bb cc ee"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let term = |text: &str| Term::from_field_text(text_field, text);
        // Two leading terms, a gap of one position, then the prefix (positions 0, 1, 3).
        let gapped = PhrasePrefixQuery::new_with_offset(vec![
            (0, term("aa")),
            (1, term("bb")),
            (3, term("d")),
        ]);
        assert_eq!(matching_docs(&index, &gapped)?, vec![0]);
        // One leading term and a gap (positions 0, 2).
        let gapped_single =
            PhrasePrefixQuery::new_with_offset(vec![(0, term("aa")), (2, term("d"))]);
        assert_eq!(matching_docs(&index, &gapped_single)?, vec![1]);
        // Leading terms that do not start at offset 0 (positions 1, 2, 4).
        let shifted = PhrasePrefixQuery::new_with_offset(vec![
            (1, term("aa")),
            (2, term("bb")),
            (4, term("d")),
        ]);
        assert_eq!(matching_docs(&index, &shifted)?, vec![0]);
        Ok(())
    }

    #[test]
    pub fn test_phrase_prefix_from_completions() -> crate::Result<()> {
        let index = create_index(&["aa bb dd", "aa bb de", "aa bb df", "dd", "aa bb cc dd"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let term = |text: &str| Term::from_field_text(text_field, text);

        let mut query = PhrasePrefixQuery::new(vec![term("aa"), term("bb"), term("d")]);
        // Unsorted, with a duplicate and a term absent from the index.
        query.set_completions(vec![term("df"), term("dz"), term("dd"), term("df")]);
        // The completion list is the expansion: no cap applies to it.
        query.set_max_expansions(1);
        assert_eq!(
            query.completions(),
            Some(&[term("dd"), term("df"), term("dz")][..])
        );
        // "de" begins with the prefix but is not a completion: the range is not walked.
        assert_eq!(matching_docs(&index, &query)?, vec![0, 2]);

        // A gap before the last term applies to the completions too.
        let mut gapped = PhrasePrefixQuery::new_with_offset(vec![
            (0, term("aa")),
            (1, term("bb")),
            (3, term("d")),
        ]);
        gapped.set_completions(vec![term("dd")]);
        assert_eq!(matching_docs(&index, &gapped)?, vec![4]);

        // A leading term absent from the index matches nothing.
        let mut absent = PhrasePrefixQuery::new(vec![term("zz"), term("d")]);
        absent.set_completions(vec![term("dd")]);
        assert_eq!(matching_docs(&index, &absent)?, Vec::<u32>::new());

        // With no leading term, a document matches when it holds a completion.
        let mut single = PhrasePrefixQuery::new(vec![term("d")]);
        single.set_completions(vec![term("de"), term("df")]);
        assert_eq!(matching_docs(&index, &single)?, vec![1, 2]);
        Ok(())
    }

    /// The scorer opens each completion from the dictionary entry the caller supplies for the
    /// segment, and looks nothing up: a completion whose entry is left out matches nothing.
    #[test]
    pub fn test_phrase_prefix_from_completions_with_term_infos() -> crate::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        use crate::postings::TermInfo;
        use crate::SegmentReader;

        let index = create_index(&["aa bb dd", "aa bb de", "aa bb df", "dd", "aa bb cc dd"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let term = |text: &str| Term::from_field_text(text_field, text);
        fn entries(
            reader: &SegmentReader,
            field: crate::schema::Field,
            keys: &[&str],
        ) -> Vec<TermInfo> {
            let inverted = reader.inverted_index(field).unwrap();
            keys.iter()
                .filter_map(|key| {
                    inverted
                        .get_term_info(&Term::from_field_text(field, key))
                        .unwrap()
                })
                .collect()
        }
        let calls = Arc::new(AtomicUsize::new(0));

        // Every completion's entry supplied: the same matches as `set_completions`.
        let mut query = PhrasePrefixQuery::new(vec![term("aa"), term("bb"), term("d")]);
        let counter = calls.clone();
        query.set_completions_with_term_infos(
            vec![term("df"), term("dz"), term("dd")],
            Arc::new(move |reader: &SegmentReader| {
                counter.fetch_add(1, Ordering::SeqCst);
                Some(entries(reader, text_field, &["dd", "df", "dz"]))
            }),
        );
        assert_eq!(
            query.completions(),
            Some(&[term("dd"), term("df"), term("dz")][..])
        );
        assert_eq!(matching_docs(&index, &query)?, vec![0, 2]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Only `df`'s entry supplied: `dd` is never looked up, so its documents do not match.
        let mut subset = PhrasePrefixQuery::new(vec![term("aa"), term("bb"), term("d")]);
        subset.set_completions_with_term_infos(
            vec![term("dd"), term("df")],
            Arc::new(move |reader: &SegmentReader| Some(entries(reader, text_field, &["df"]))),
        );
        assert_eq!(matching_docs(&index, &subset)?, vec![2]);

        // No entries for the segment: each completion is looked up.
        let mut fallback = PhrasePrefixQuery::new(vec![term("aa"), term("bb"), term("d")]);
        fallback.set_completions_with_term_infos(
            vec![term("dd"), term("df")],
            Arc::new(|_: &SegmentReader| None),
        );
        assert_eq!(matching_docs(&index, &fallback)?, vec![0, 2]);
        Ok(())
    }

    #[test]
    pub fn test_phrase_prefix_position_budget() -> crate::Result<()> {
        let many = "aa bb dd ".repeat(150);
        let many: &'static str = Box::leak(many.into_boxed_str());
        let index = create_index(&["aa bb dd", many, "aa dd"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let term = |text: &str| Term::from_field_text(text_field, text);
        let searcher = index.reader()?.searcher();
        let reader = searcher.segment_reader(0);
        let index_big_first = create_index(&[many, "aa bb dd"])?;
        let searcher_big_first = index_big_first.reader()?.searcher();
        // Two leading terms (a phrase scorer inside) and one leading term.
        for (terms, expected) in [
            (vec![term("aa"), term("bb"), term("d")], vec![0, 1]),
            (vec![term("bb"), term("d")], vec![0, 1]),
        ] {
            for completions in [false, true] {
                let new_query = || {
                    let mut query = PhrasePrefixQuery::new(terms.clone());
                    if completions {
                        query.set_completions(vec![term("dd")]);
                    }
                    query
                };
                assert_eq!(matching_docs(&index, &new_query())?, expected);

                let charger = TestCharger::with_limit(u64::MAX);
                let budget = PositionBudget::new(charger.clone());
                let mut query = new_query();
                query.set_position_budget(budget.clone());
                assert_eq!(matching_docs(&index, &query)?, expected);
                // The 150 positions of doc 1 outgrow the leading and completion buffers.
                assert!(charger.charged() >= 2 * 100 * 4, "{}", charger.charged());
                assert_eq!(charger.released(), charger.charged());
                assert!(!budget.is_refused());

                // Refused at doc 1: the scorer stops there.
                let charger = TestCharger::with_limit(0);
                let budget = PositionBudget::new(charger.clone());
                let mut query = new_query();
                query.set_position_budget(budget.clone());
                let weight = query.weight(EnableScoring::disabled_from_searcher(&searcher))?;
                let mut scorer = weight.scorer(reader, 1.0)?;
                assert_eq!(scorer.doc(), 0);
                assert_eq!(scorer.advance(), TERMINATED);
                assert!(budget.is_refused());
                assert_eq!(scorer.seek(2), TERMINATED);
                assert_eq!(
                    scorer.seek_danger(2),
                    SeekDangerResult::SeekLowerBound(TERMINATED)
                );
                // Refused inside `Weight::scorer`: the refused scorer comes back, latched.
                let charger = TestCharger::with_limit(0);
                let budget = PositionBudget::new(charger.clone());
                let mut query = new_query();
                query.set_position_budget(budget.clone());
                let weight =
                    query.weight(EnableScoring::disabled_from_searcher(&searcher_big_first))?;
                let mut scorer = weight.scorer(searcher_big_first.segment_reader(0), 1.0)?;
                assert!(budget.is_refused());
                assert_eq!(scorer.doc(), TERMINATED);
                assert_eq!(scorer.advance(), TERMINATED);
                assert_eq!(
                    scorer.seek_danger(1),
                    SeekDangerResult::SeekLowerBound(TERMINATED)
                );
            }
        }
        Ok(())
    }

    #[test]
    pub fn test_phrase_no_match() -> crate::Result<()> {
        let index = create_index(&["aa dd", "aa aa bb c dd aa bb cc aa dc", " aa bb cd"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = PhrasePrefixQuery::new(vec![
            Term::from_field_text(text_field, "aa"),
            Term::from_field_text(text_field, "cc"),
            Term::from_field_text(text_field, "d"),
        ]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let weight = phrase_query.weight(enable_scoring).unwrap();
        let mut phrase_scorer = weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(phrase_scorer.advance(), TERMINATED);
        Ok(())
    }
}
