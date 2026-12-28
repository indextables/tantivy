use rustc_hash::FxHashMap;

use super::PhraseScorer;
use crate::docset::SeekDangerResult;
use crate::fieldnorm::FieldNormReader;
use crate::index::SegmentReader;
use crate::postings::SegmentPostings;
use crate::query::bm25::Bm25Weight;
use crate::query::explanation::does_not_match;
use crate::query::{EmptyScorer, Explanation, PositionBudget, Scorer, Weight};
use crate::schema::{IndexRecordOption, Term};
use crate::{DocId, DocSet, Score, TERMINATED};

pub struct PhraseWeight {
    phrase_terms: Vec<(usize, Term)>,
    similarity_weight_opt: Option<Bm25Weight>,
    slop: u32,
    position_budget: Option<PositionBudget>,
}

impl PhraseWeight {
    /// Creates a new phrase weight.
    /// If `similarity_weight_opt` is None, then scoring is disabled
    pub fn new(
        phrase_terms: Vec<(usize, Term)>,
        similarity_weight_opt: Option<Bm25Weight>,
    ) -> PhraseWeight {
        let slop = 0;
        PhraseWeight {
            phrase_terms,
            similarity_weight_opt,
            slop,
            position_budget: None,
        }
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
    ) -> crate::Result<Option<PhraseScorer<SegmentPostings>>> {
        let Some((seek_result, mut scorer)) = self.phrase_scorer_danger(reader, 0, boost)? else {
            return Ok(None);
        };
        if let SeekDangerResult::SeekLowerBound(target) = seek_result {
            if target < TERMINATED {
                scorer.seek(target);
            }
        }
        Ok(Some(scorer))
    }

    fn phrase_scorer_danger(
        &self,
        reader: &SegmentReader,
        target: DocId,
        boost: Score,
    ) -> crate::Result<Option<(SeekDangerResult, PhraseScorer<SegmentPostings>)>> {
        let similarity_weight_opt = self
            .similarity_weight_opt
            .as_ref()
            .map(|similarity_weight| similarity_weight.boost_by(boost));
        let fieldnorm_reader = self.fieldnorm_reader(reader)?;
        let mut term_postings_list = Vec::new();
        for &(offset, ref term) in &self.phrase_terms {
            let Some(postings) = reader
                .inverted_index(term.field())?
                .read_postings(term, IndexRecordOption::WithFreqsAndPositions)?
            else {
                return Ok(None);
            };
            term_postings_list.push((offset, postings));
        }
        // Only a phrase with a slop needs to know which of its terms repeat.
        let words = (self.slop > 0).then(|| {
            let mut words: FxHashMap<&Term, usize> = FxHashMap::default();
            self.phrase_terms
                .iter()
                .enumerate()
                .map(|(ord, (_, term))| *words.entry(term).or_insert(ord))
                .collect()
        });
        Ok(Some(PhraseScorer::new_danger(
            term_postings_list,
            words,
            similarity_weight_opt,
            fieldnorm_reader,
            self.slop,
            0,
            target,
            self.position_budget.clone(),
        )))
    }

    pub fn slop(&mut self, slop: u32) {
        self.slop = slop;
    }
}

impl Weight for PhraseWeight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        if let Some(scorer) = self.phrase_scorer(reader, boost)? {
            Ok(Box::new(scorer))
        } else {
            Ok(Box::new(EmptyScorer))
        }
    }

    fn scorer_danger(
        &self,
        reader: &SegmentReader,
        target: DocId,
        boost: Score,
    ) -> crate::Result<(SeekDangerResult, Box<dyn Scorer>)> {
        let Some((seek_result, scorer)) = self.phrase_scorer_danger(reader, target, boost)? else {
            return Ok((
                SeekDangerResult::SeekLowerBound(TERMINATED),
                Box::new(EmptyScorer),
            ));
        };
        Ok((seek_result, Box::new(scorer)))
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
        let mut explanation = Explanation::new("Phrase Scorer", scorer.score());
        if let Some(similarity_weight) = self.similarity_weight_opt.as_ref() {
            explanation.add_detail(similarity_weight.explain(fieldnorm_id, phrase_count));
        }
        Ok(explanation)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::create_index;
    use crate::collector::Count;
    use crate::docset::{SeekDangerResult, TERMINATED};
    use crate::query::position_budget::tests::TestCharger;
    use crate::query::{
        BooleanQuery, EnableScoring, Occur, PhraseQuery, PositionBudget, Query, TermQuery, Weight,
    };
    use crate::schema::IndexRecordOption;
    use crate::{DocSet, Term};

    #[test]
    pub fn test_phrase_count() -> crate::Result<()> {
        let index = create_index(&["a c", "a a b d a b c", " a b"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = PhraseQuery::new(vec![
            Term::from_field_text(text_field, "a"),
            Term::from_field_text(text_field, "b"),
        ]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query.phrase_weight(enable_scoring).unwrap();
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

    fn drain(scorer: &mut dyn crate::query::Scorer) -> Vec<u32> {
        let mut docs = Vec::new();
        let mut doc = scorer.doc();
        while doc != TERMINATED {
            docs.push(doc);
            doc = scorer.advance();
        }
        docs
    }

    fn many_positions_index() -> crate::Result<crate::Index> {
        create_index(&[
            "a b".to_string(),
            "a b ".repeat(150),
            "a x b c ".repeat(150),
            "c d".to_string(),
        ])
    }

    #[test]
    fn test_phrase_position_budget_charges_growth_and_releases_on_drop() -> crate::Result<()> {
        let index = many_positions_index()?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let reader = searcher.segment_reader(0);
        for (terms, slop, expected) in [
            (vec!["a", "b"], 0, vec![0, 1]),
            (vec!["a", "b", "c"], 2, vec![2]),
        ] {
            let terms: Vec<(usize, Term)> = terms
                .iter()
                .enumerate()
                .map(|(offset, text)| (offset, Term::from_field_text(text_field, text)))
                .collect();
            for scoring in [false, true] {
                let enable_scoring = if scoring {
                    EnableScoring::enabled_from_searcher(&searcher)
                } else {
                    EnableScoring::disabled_from_searcher(&searcher)
                };
                let unbudgeted = PhraseQuery::new_with_offset_and_slop(terms.clone(), slop)
                    .weight(enable_scoring)?;
                assert_eq!(drain(unbudgeted.scorer(reader, 1.0)?.as_mut()), expected);

                let charger = TestCharger::with_limit(u64::MAX);
                let budget = PositionBudget::new(charger.clone());
                let mut query = PhraseQuery::new_with_offset_and_slop(terms.clone(), slop);
                query.set_position_budget(budget.clone());
                let weight = query.weight(enable_scoring)?;
                let mut scorer = weight.scorer(reader, 1.0)?;
                assert_eq!(drain(scorer.as_mut()), expected);
                // 150 positions per term outgrow the buffers' initial capacity of 100.
                assert!(charger.charged() >= 2 * 100 * 4, "{}", charger.charged());
                assert_eq!(charger.released(), 0);
                drop(scorer);
                assert_eq!(charger.released(), charger.charged());
                assert!(!budget.is_refused());
            }
        }
        Ok(())
    }

    #[test]
    fn test_phrase_position_budget_refusal_latches_and_terminates() -> crate::Result<()> {
        let index = many_positions_index()?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let reader = searcher.segment_reader(0);
        let new_query = |first: &str, second: &str| {
            let charger = TestCharger::with_limit(0);
            let budget = PositionBudget::new(charger);
            let mut query = PhraseQuery::new(vec![
                Term::from_field_text(text_field, first),
                Term::from_field_text(text_field, second),
            ]);
            query.set_position_budget(budget.clone());
            (query, budget)
        };

        // Refused inside `Weight::scorer` (doc 0 holds no "b a", doc 1 needs more memory): the
        // refused scorer comes back, latched.
        let (query, budget) = new_query("b", "a");
        let weight = query.weight(EnableScoring::disabled_from_searcher(&searcher))?;
        let mut scorer = weight.scorer(reader, 1.0)?;
        assert!(budget.is_refused());
        assert_eq!(scorer.doc(), TERMINATED);
        assert_eq!(scorer.advance(), TERMINATED);
        assert_eq!(scorer.seek(2), TERMINATED);
        assert_eq!(
            scorer.seek_danger(2),
            SeekDangerResult::SeekLowerBound(TERMINATED)
        );

        // Refused at a later document: the scorer stops there, and a seek past it finds nothing.
        let (query, budget) = new_query("a", "b");
        let weight = query.weight(EnableScoring::disabled_from_searcher(&searcher))?;
        let mut scorer = weight.scorer(reader, 1.0)?;
        assert_eq!(scorer.doc(), 0);
        assert!(!budget.is_refused());
        assert_eq!(scorer.advance(), TERMINATED);
        assert!(budget.is_refused());
        assert_eq!(scorer.seek(3), TERMINATED);

        // A refusal in a clause the caller does not hold is read from the handle.
        let (query, budget) = new_query("a", "b");
        let boolean = BooleanQuery::new(vec![
            (Occur::Should, Box::new(query) as Box<dyn Query>),
            (
                Occur::Should,
                Box::new(TermQuery::new(
                    Term::from_field_text(text_field, "d"),
                    IndexRecordOption::Basic,
                )),
            ),
        ]);
        let count = searcher.search(&boolean, &Count)?;
        // Doc 0 by the phrase, doc 3 by the term; doc 1 was refused.
        assert_eq!(count, 2);
        assert!(budget.is_refused());
        Ok(())
    }

    #[test]
    fn test_phrase_weight_scorer_danger() -> crate::Result<()> {
        let index = create_index(&["a b", "a c b", "a b", "a c"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = PhraseQuery::new(vec![
            Term::from_field_text(text_field, "a"),
            Term::from_field_text(text_field, "b"),
        ]);
        let phrase_weight =
            phrase_query.phrase_weight(EnableScoring::disabled_from_searcher(&searcher))?;
        let reader = searcher.segment_reader(0);

        let (seek_result, mut scorer) = phrase_weight.scorer_danger(reader, 1, 1.0)?;
        assert_eq!(seek_result, SeekDangerResult::SeekLowerBound(2));
        assert_eq!(scorer.seek_danger(2), SeekDangerResult::Found);
        assert_eq!(scorer.doc(), 2);

        let (seek_result, scorer) = phrase_weight.scorer_danger(reader, 2, 1.0)?;
        assert_eq!(seek_result, SeekDangerResult::Found);
        assert_eq!(scorer.doc(), 2);

        let (seek_result, _) = phrase_weight.scorer_danger(reader, 3, 1.0)?;
        assert_eq!(seek_result, SeekDangerResult::SeekLowerBound(TERMINATED));

        let scoring_phrase_weight =
            phrase_query.phrase_weight(EnableScoring::enabled_from_searcher(&searcher))?;
        let (seek_result, mut danger_scorer) =
            scoring_phrase_weight.scorer_danger(reader, 2, 2.0)?;
        assert_eq!(seek_result, SeekDangerResult::Found);
        let mut regular_scorer = scoring_phrase_weight.scorer(reader, 2.0)?;
        assert_eq!(regular_scorer.seek(2), 2);
        assert_eq!(danger_scorer.score(), regular_scorer.score());
        Ok(())
    }
}
