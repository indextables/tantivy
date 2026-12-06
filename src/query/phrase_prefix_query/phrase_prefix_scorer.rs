use crate::docset::{DocSet, SeekDangerResult, TERMINATED};
use crate::fieldnorm::FieldNormReader;
use crate::postings::Postings;
use crate::query::bm25::Bm25Weight;
use crate::query::phrase_query::{intersection_count, PhraseScorer};
use crate::query::position_budget::PositionCharges;
use crate::query::{PositionBudget, Scorer};
use crate::{DocId, Score};

// MultiPrefix is the larger variant, and also the one we expect most often. PhraseScorer is > 1kB
// though, it would be interesting to slim it down if possible.
#[expect(clippy::large_enum_variant)]
enum PhraseKind<TPostings: Postings> {
    SinglePrefix {
        position_offset: u32,
        postings: TPostings,
        positions: Vec<u32>,
    },
    MultiPrefix(PhraseScorer<TPostings>),
}

impl<TPostings: Postings> PhraseKind<TPostings> {
    /// The positions of the current document where the leading terms match, or `None` when
    /// decoding them was refused memory.
    fn get_intersection(&mut self, charges: &mut PositionCharges) -> Option<&[u32]> {
        match self {
            PhraseKind::SinglePrefix {
                position_offset,
                postings,
                positions,
            } => {
                if positions.is_empty() {
                    if !charges.reserve(positions, postings.term_freq() as usize) {
                        return None;
                    }
                    postings.positions_with_offset(*position_offset, positions);
                }
                Some(positions)
            }
            PhraseKind::MultiPrefix(postings) => Some(postings.get_intersection()),
        }
    }
}

impl<TPostings: Postings> DocSet for PhraseKind<TPostings> {
    fn advance(&mut self) -> DocId {
        match self {
            PhraseKind::SinglePrefix {
                postings,
                positions,
                ..
            } => {
                positions.clear();
                postings.advance()
            }
            PhraseKind::MultiPrefix(postings) => postings.advance(),
        }
    }

    fn doc(&self) -> DocId {
        match self {
            PhraseKind::SinglePrefix { postings, .. } => postings.doc(),
            PhraseKind::MultiPrefix(postings) => postings.doc(),
        }
    }

    fn size_hint(&self) -> u32 {
        match self {
            PhraseKind::SinglePrefix { postings, .. } => postings.size_hint(),
            PhraseKind::MultiPrefix(postings) => postings.size_hint(),
        }
    }

    fn seek(&mut self, target: DocId) -> DocId {
        match self {
            PhraseKind::SinglePrefix {
                postings,
                positions,
                ..
            } => {
                positions.clear();
                postings.seek(target)
            }
            PhraseKind::MultiPrefix(postings) => postings.seek(target),
        }
    }
}

impl<TPostings: Postings> Scorer for PhraseKind<TPostings> {
    #[inline]
    fn score(&mut self) -> Score {
        match self {
            PhraseKind::SinglePrefix { positions, .. } => {
                if positions.is_empty() {
                    0.0
                } else {
                    1.0
                }
            }
            PhraseKind::MultiPrefix(postings) => postings.score(),
        }
    }
}

pub struct PhrasePrefixScorer<TPostings: Postings> {
    phrase_scorer: PhraseKind<TPostings>,
    suffixes: Vec<TPostings>,
    suffix_offset: u32,
    phrase_count: u32,
    suffix_position_buffer: Vec<u32>,
    charges: PositionCharges,
}

impl<TPostings: Postings> PhrasePrefixScorer<TPostings> {
    /// A scorer matching `term_postings` (each at its offset) followed by any of `suffixes` at
    /// `suffix_pos`. If similarity_weight is None, then scoring is disabled. With a
    /// `position_budget`, it and its leading phrase scorer charge it before each growth of a
    /// position buffer past its initial capacity (see [`PositionBudget`]).
    pub fn new(
        mut term_postings: Vec<(usize, TPostings)>,
        similarity_weight_opt: Option<Bm25Weight>,
        fieldnorm_reader: FieldNormReader,
        suffixes: Vec<TPostings>,
        suffix_pos: usize,
        position_budget: Option<PositionBudget>,
    ) -> PhrasePrefixScorer<TPostings> {
        // The leading terms' positions and the suffix's positions are both shifted so that a
        // match of the whole phrase lands on `max_offset`, whatever the gaps between offsets.
        let max_leading_offset = term_postings
            .iter()
            .map(|(pos, _)| *pos)
            .max()
            .expect("PhrasePrefixScorer must have at least two terms");
        let max_offset = max_leading_offset.max(suffix_pos);

        let phrase_scorer = if term_postings.len() > 1 {
            PhraseKind::MultiPrefix(PhraseScorer::new_with_offset(
                term_postings,
                similarity_weight_opt,
                fieldnorm_reader,
                0,
                max_offset - max_leading_offset,
                position_budget.clone(),
            ))
        } else {
            let (pos, postings) = term_postings
                .pop()
                .expect("PhrasePrefixScorer must have at least two terms");
            let offset = max_offset - pos;
            PhraseKind::SinglePrefix {
                position_offset: offset as u32,
                postings,
                positions: Vec::with_capacity(100),
            }
        };
        let mut phrase_prefix_scorer = PhrasePrefixScorer {
            phrase_scorer,
            suffixes,
            suffix_offset: (max_offset - suffix_pos) as u32,
            phrase_count: 0,
            suffix_position_buffer: Vec::with_capacity(100),
            charges: PositionCharges::new(position_budget),
        };
        if phrase_prefix_scorer.doc() != TERMINATED && !phrase_prefix_scorer.matches_prefix() {
            phrase_prefix_scorer.advance();
        }
        phrase_prefix_scorer
    }

    pub fn phrase_count(&self) -> u32 {
        self.phrase_count
    }

    #[inline]
    fn is_refused(&self) -> bool {
        self.charges.is_refused()
    }

    /// The bytes of capacity of the buffers a position budget charges, the leading phrase
    /// scorer's included (test observation only).
    #[cfg(test)]
    pub(crate) fn position_buffers_capacity_bytes(&self) -> u64 {
        let leading = match &self.phrase_scorer {
            PhraseKind::SinglePrefix { positions, .. } => {
                (positions.capacity() * std::mem::size_of::<u32>()) as u64
            }
            PhraseKind::MultiPrefix(scorer) => scorer.position_buffers_capacity_bytes(),
        };
        leading + (self.suffix_position_buffer.capacity() * std::mem::size_of::<u32>()) as u64
    }

    /// Whether a suffix matches after the leading terms in the current document. False when a
    /// position buffer growth was refused (`self.is_refused()`).
    fn matches_prefix(&mut self) -> bool {
        let mut count = 0;
        let current_doc = self.doc();
        let Some(pos_matching) = self.phrase_scorer.get_intersection(&mut self.charges) else {
            return false;
        };
        for suffix in &mut self.suffixes {
            if suffix.doc() > current_doc {
                continue;
            }
            let doc = suffix.seek(current_doc);
            if doc == current_doc {
                if !self.charges.reserve(
                    &mut self.suffix_position_buffer,
                    suffix.term_freq() as usize,
                ) {
                    return false;
                }
                suffix.positions_with_offset(self.suffix_offset, &mut self.suffix_position_buffer);
                count += intersection_count(pos_matching, &self.suffix_position_buffer);
            }
        }
        self.phrase_count = count as u32;
        count != 0
    }
}

// A scorer refused a position buffer growth answers TERMINATED to every call.
impl<TPostings: Postings> DocSet for PhrasePrefixScorer<TPostings> {
    fn advance(&mut self) -> DocId {
        if self.is_refused() {
            return TERMINATED;
        }
        loop {
            let doc = self.phrase_scorer.advance();
            if doc == TERMINATED || self.matches_prefix() {
                return doc;
            }
            if self.is_refused() {
                return TERMINATED;
            }
        }
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.is_refused() {
            return TERMINATED;
        }
        let doc = self.phrase_scorer.seek(target);
        if doc == TERMINATED || self.matches_prefix() {
            return doc;
        }
        if self.is_refused() {
            return TERMINATED;
        }
        self.advance()
    }

    fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
        if self.is_refused() {
            return SeekDangerResult::SeekLowerBound(TERMINATED);
        }
        let seek_res = self.phrase_scorer.seek_danger(target);
        if seek_res != SeekDangerResult::Found {
            return seek_res;
        }
        // The intersection matched. Now let's see if we match the prefix.
        if self.matches_prefix() {
            SeekDangerResult::Found
        } else if self.is_refused() {
            SeekDangerResult::SeekLowerBound(TERMINATED)
        } else {
            SeekDangerResult::SeekLowerBound(target + 1)
        }
    }

    fn doc(&self) -> DocId {
        if self.is_refused() {
            return TERMINATED;
        }
        self.phrase_scorer.doc()
    }

    fn size_hint(&self) -> u32 {
        self.phrase_scorer.size_hint()
    }

    fn cost(&self) -> u64 {
        self.phrase_scorer.cost()
    }
}

impl<TPostings: Postings> Scorer for PhrasePrefixScorer<TPostings> {
    #[inline]
    fn score(&mut self) -> Score {
        // TODO modify score??
        self.phrase_scorer.score()
    }
}
