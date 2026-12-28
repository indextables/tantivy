use std::cmp::Ordering;

use rustc_hash::FxHashMap;

use crate::docset::{DocSet, SeekDangerResult, TERMINATED};
use crate::fieldnorm::FieldNormReader;
use crate::postings::Postings;
use crate::query::bm25::Bm25Weight;
use crate::query::position_budget::PositionCharges;
use crate::query::{Intersection, PositionBudget, Scorer};
use crate::{DocId, Score};

struct PostingsWithOffset<TPostings> {
    offset: u32,
    postings: TPostings,
}

impl<TPostings: Postings> PostingsWithOffset<TPostings> {
    pub fn new(segment_postings: TPostings, offset: u32) -> PostingsWithOffset<TPostings> {
        PostingsWithOffset {
            offset,
            postings: segment_postings,
        }
    }

    pub fn positions(&mut self, output: &mut Vec<u32>) {
        self.postings.positions_with_offset(self.offset, output)
    }

    /// The number of positions [`Self::positions`] writes for the current document.
    pub fn term_freq(&self) -> u32 {
        self.postings.term_freq()
    }
}

impl<TPostings: Postings> DocSet for PostingsWithOffset<TPostings> {
    fn advance(&mut self) -> DocId {
        self.postings.advance()
    }

    fn seek(&mut self, target: DocId) -> DocId {
        self.postings.seek(target)
    }

    fn doc(&self) -> DocId {
        self.postings.doc()
    }

    fn size_hint(&self) -> u32 {
        self.postings.size_hint()
    }
}

/// Scores the documents where the terms of a phrase occur at their offsets
/// (within `slop`), with BM25 over the phrase count when a similarity weight
/// is given. Each position is any [`Postings`], e.g. a union of several terms.
///
/// A document matches a phrase with a slop when one occurrence of each term
/// can be chosen, a term that repeats in the phrase at another occurrence each time, such that the
/// distances `position - offset in the phrase` of the chosen occurrences lie at most `slop` apart.
/// This is Lucene's rule. It depends on the document alone, not on how frequent the terms are.
pub struct PhraseScorer<TPostings: Postings> {
    intersection_docset: Intersection<PostingsWithOffset<TPostings>, PostingsWithOffset<TPostings>>,
    num_terms: usize,
    left_positions: Vec<u32>,
    right_positions: Vec<u32>,
    phrase_count: u32,
    fieldnorm_reader: FieldNormReader,
    similarity_weight_opt: Option<Bm25Weight>,
    slop: u32,
    /// Matches a phrase with a slop, except one of two different terms; `None` for the others.
    slop_window: Option<Box<SlopWindow>>,
    charges: PositionCharges,
}

/// One term of a phrase with slop, however often the phrase repeats it.
struct SlopWord {
    /// The docset of the intersection its positions are read from.
    docset: usize,
    /// The positions of the term in the current document, ascending.
    positions: Vec<u32>,
    /// For each occurrence in the phrase, in phrase order: the shift that takes a position to where
    /// the phrase would end, and the index in `positions` of the occurrence chosen for it. The
    /// shifts descend.
    occurrences: Vec<(u32, usize)>,
    /// The first position that no earlier match has used.
    free_from: u64,
}

/// Finds the windows of `slop` that hold one shifted position of each term of a phrase.
///
/// The window's start only moves up. For a start, each occurrence takes the first position of its
/// term that the window has not passed and that the occurrence before it in the phrase left over;
/// no other choice fits a window where this one does not, because the occurrences of a term have
/// windows of one length whose ends ascend in phrase order. An occurrence that then lies behind the
/// window's end moves the start up to the first window that holds it.
///
/// Neither a start nor a chosen position ever moves back, so a document costs at most
/// `terms * (positions + 1)` steps, where `positions` sums the positions of the phrase's terms, a
/// repeated term once for each time it occurs, whatever the slop.
struct SlopWindow {
    /// In the order in which the intersection holds their docsets: rarest first.
    words: Vec<SlopWord>,
    start: u64,
    #[cfg(test)]
    steps: usize,
}

impl SlopWindow {
    fn new(terms: impl Iterator<Item = (usize, u32)>) -> SlopWindow {
        let mut words: Vec<SlopWord> = Vec::new();
        let mut by_word: FxHashMap<usize, usize> = FxHashMap::default();
        for (docset, (word, shift)) in terms.enumerate() {
            let slot = *by_word.entry(word).or_insert(words.len());
            if slot == words.len() {
                words.push(SlopWord {
                    docset,
                    positions: Vec::new(),
                    occurrences: Vec::new(),
                    free_from: 0,
                });
            }
            words[slot].occurrences.push((shift, 0));
        }
        for word in &mut words {
            word.occurrences
                .sort_unstable_by_key(|&(shift, _)| std::cmp::Reverse(shift));
            // A term given twice at one offset is one condition.
            word.occurrences.dedup_by_key(|&mut (shift, _)| shift);
        }
        SlopWindow {
            words,
            start: 0,
            #[cfg(test)]
            steps: 0,
        }
    }

    /// Moves to the first window from the current start on that holds an occurrence of each of the
    /// first `num_words` terms. Returns false if there is none.
    fn settle(&mut self, num_words: usize, slop: u32) -> bool {
        loop {
            let start = self.start;
            for word in &mut self.words[..num_words] {
                let mut free_from = word.free_from;
                for (shift, chosen) in &mut word.occurrences {
                    let shift = u64::from(*shift);
                    let position = loop {
                        #[cfg(test)]
                        {
                            self.steps += 1;
                        }
                        let Some(&position) = word.positions.get(*chosen) else {
                            return false;
                        };
                        let position = u64::from(position);
                        if position >= free_from && position + shift >= self.start {
                            break position;
                        }
                        *chosen += 1;
                    };
                    free_from = position + 1;
                    self.start = self
                        .start
                        .max((position + shift).saturating_sub(u64::from(slop)));
                }
            }
            if self.start == start {
                return true;
            }
        }
    }

    /// Takes the occurrences of the window just found away from the windows that follow.
    fn use_up(&mut self) {
        for word in &mut self.words {
            if let Some(&(_, chosen)) = word.occurrences.last() {
                word.free_from = u64::from(word.positions[chosen]) + 1;
            }
        }
    }
}

/// Returns true if and only if the two sorted arrays contain a common element
fn intersection_exists(left: &[u32], right: &[u32]) -> bool {
    let mut left_index = 0;
    let mut right_index = 0;
    while left_index < left.len() && right_index < right.len() {
        let left_val = left[left_index];
        let right_val = right[right_index];
        match left_val.cmp(&right_val) {
            Ordering::Less => {
                left_index += 1;
            }
            Ordering::Equal => {
                return true;
            }
            Ordering::Greater => {
                right_index += 1;
            }
        }
    }
    false
}

pub(crate) fn intersection_count(left: &[u32], right: &[u32]) -> usize {
    let mut left_index = 0;
    let mut right_index = 0;
    let mut count = 0;
    while left_index < left.len() && right_index < right.len() {
        let left_val = left[left_index];
        let right_val = right[right_index];
        match left_val.cmp(&right_val) {
            Ordering::Less => {
                left_index += 1;
            }
            Ordering::Equal => {
                count += 1;
                left_index += 1;
                right_index += 1;
            }
            Ordering::Greater => {
                right_index += 1;
            }
        }
    }
    count
}

/// Intersect twos sorted arrays `left` and `right` and outputs the
/// resulting array in left.
///
/// Returns the length of the intersection
#[inline]
fn intersection(left: &mut Vec<u32>, right: &[u32]) {
    let mut left_index = 0;
    let mut right_index = 0;
    let mut count = 0;
    let left_len = left.len();
    let right_len = right.len();
    while left_index < left_len && right_index < right_len {
        let left_val = left[left_index];
        let right_val = right[right_index];
        match left_val.cmp(&right_val) {
            Ordering::Less => {
                left_index += 1;
            }
            Ordering::Equal => {
                left[count] = left_val;
                count += 1;
                left_index += 1;
                right_index += 1;
            }
            Ordering::Greater => {
                right_index += 1;
            }
        }
    }
    left.truncate(count);
}

/// Intersect twos sorted arrays `left` and `right` and outputs the
/// resulting array in left_positions if update_left is true.
///
/// Condition for match is that the distance between left and right is less than or equal to `slop`.
///
/// Returns the length of the intersection
#[inline]
fn intersection_count_with_slop(
    left_positions: &mut Vec<u32>,
    right_positions: &[u32],
    slop: u32,
    update_left: bool,
) -> usize {
    let mut left_index = 0;
    let mut right_index = 0;
    let mut count = 0;
    let left_len = left_positions.len();
    let right_len = right_positions.len();
    while left_index < left_len && right_index < right_len {
        let left_val = left_positions[left_index];
        let right_val = right_positions[right_index];

        let distance = left_val.abs_diff(right_val);
        if distance <= slop {
            while left_index + 1 < left_len {
                // there could be a better match
                let next_left_val = left_positions[left_index + 1];
                if next_left_val > right_val {
                    // the next value is outside the range, so current one is the best.
                    break;
                }
                // the next value is better.
                left_index += 1;
            }

            // store the match in left.
            if update_left {
                left_positions[count] = right_val;
            }
            count += 1;
            left_index += 1;
            right_index += 1;
        } else if left_val < right_val {
            left_index += 1;
        } else {
            right_index += 1;
        }
    }
    if update_left {
        left_positions.truncate(count);
    }

    count
}

fn intersection_exists_with_slop(
    left_positions: &[u32],
    right_positions: &[u32],
    slop: u32,
) -> bool {
    let mut left_index = 0;
    let mut right_index = 0;
    let left_len = left_positions.len();
    let right_len = right_positions.len();
    while left_index < left_len && right_index < right_len {
        let left_val = left_positions[left_index];
        let right_val = right_positions[right_index];
        let distance = left_val.abs_diff(right_val);
        if distance <= slop {
            return true;
        } else if left_val < right_val {
            left_index += 1;
        } else {
            right_index += 1;
        }
    }
    false
}

impl<TPostings: Postings> PhraseScorer<TPostings> {
    /// A scorer over `term_postings` (each with its offset in the phrase),
    /// positioned on the first match. If `similarity_weight_opt` is None,
    /// then scoring is disabled (every match scores 1).
    ///
    /// # Panics
    ///
    /// If `term_postings` has fewer than two postings. A phrase of one term is a term query.
    pub fn new(
        term_postings: Vec<(usize, TPostings)>,
        similarity_weight_opt: Option<Bm25Weight>,
        fieldnorm_reader: FieldNormReader,
        slop: u32,
    ) -> PhraseScorer<TPostings> {
        Self::new_with_offset(
            term_postings,
            None,
            similarity_weight_opt,
            fieldnorm_reader,
            slop,
            0,
            None,
        )
    }

    /// With a `position_budget`, the scorer charges it before each growth of a position buffer
    /// past its initial capacity (see [`PositionBudget`]).
    ///
    /// `words` numbers the terms of the postings, in their order: equal numbers stand for one term
    /// that the phrase repeats. Without it every term is taken for a word of its own.
    pub(crate) fn new_with_offset(
        term_postings_with_offset: Vec<(usize, TPostings)>,
        words: Option<Vec<usize>>,
        similarity_weight_opt: Option<Bm25Weight>,
        fieldnorm_reader: FieldNormReader,
        slop: u32,
        offset: usize,
        position_budget: Option<PositionBudget>,
    ) -> PhraseScorer<TPostings> {
        let (seek_result, mut scorer) = Self::new_danger(
            term_postings_with_offset,
            words,
            similarity_weight_opt,
            fieldnorm_reader,
            slop,
            offset,
            0,
            position_budget,
        );
        if let SeekDangerResult::SeekLowerBound(target) = seek_result {
            if target < TERMINATED {
                scorer.seek(target);
            }
        }
        scorer
    }

    /// Creates a phrase scorer near `target` without scanning forward to the next phrase match.
    ///
    /// On a miss, the scorer follows the danger-state contract: it must only receive further
    /// `seek_danger` calls until one returns [`SeekDangerResult::Found`].
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn new_danger(
        mut term_postings_with_offset: Vec<(usize, TPostings)>,
        words: Option<Vec<usize>>,
        similarity_weight_opt: Option<Bm25Weight>,
        fieldnorm_reader: FieldNormReader,
        slop: u32,
        offset: usize,
        target: DocId,
        position_budget: Option<PositionBudget>,
    ) -> (SeekDangerResult, PhraseScorer<TPostings>) {
        for (_, postings) in &mut term_postings_with_offset {
            if postings.doc() < target {
                // We do not optimize for that seek.
                // This would require a constructor Intersection::new that
                // accepts postings in the danger zone and we prefer to avoid that.
                postings.seek(target);
            }
        }
        let num_docs = fieldnorm_reader.num_docs();
        let max_offset = term_postings_with_offset
            .iter()
            .map(|&(offset, _)| offset)
            .max()
            .unwrap_or(0)
            + offset;
        let num_docsets = term_postings_with_offset.len();
        // Two different terms need no window: any two positions near each other match.
        let one_word = |words: &Vec<usize>| words.windows(2).all(|pair| pair[0] == pair[1]);
        let needs_window = num_docsets > 2 || words.as_ref().is_some_and(one_word);
        let slop_words = (slop > 0 && needs_window).then(|| {
            term_postings_with_offset
                .iter()
                .enumerate()
                .map(|(ord, &(offset, _))| {
                    let word = words.as_ref().map_or(ord, |words| words[ord]);
                    (word, (max_offset - offset) as u32)
                })
                .collect::<Vec<_>>()
        });
        let postings_with_offsets = term_postings_with_offset
            .into_iter()
            .enumerate()
            .map(|(ord, (offset, postings))| {
                // The intersection reorders the postings. Those of `slop_words` carry their place
                // in it, which the slop window then reads; it does not use the offset.
                let offset = if slop_words.is_some() {
                    ord
                } else {
                    max_offset - offset
                };
                PostingsWithOffset::new(postings, offset as u32)
            })
            .collect::<Vec<_>>();
        let mut intersection_docset = Intersection::new(postings_with_offsets, num_docs);
        let slop_window = slop_words.map(|slop_words| {
            Box::new(SlopWindow::new((0..num_docsets).map(|docset| {
                let ord = intersection_docset.docset_mut_specialized(docset).offset;
                slop_words[ord as usize]
            })))
        });
        let mut scorer = PhraseScorer {
            intersection_docset,
            num_terms: num_docsets,
            left_positions: Vec::with_capacity(100),
            right_positions: Vec::with_capacity(100),
            phrase_count: 0u32,
            similarity_weight_opt,
            fieldnorm_reader,
            slop,
            slop_window,
            charges: PositionCharges::new(position_budget),
        };
        let doc = scorer.doc();
        debug_assert!(doc >= target);
        let seek_result = if doc >= TERMINATED {
            SeekDangerResult::SeekLowerBound(TERMINATED)
        } else if doc > target {
            SeekDangerResult::SeekLowerBound(doc)
        } else if scorer.phrase_match() {
            SeekDangerResult::Found
        } else if scorer.is_refused() {
            SeekDangerResult::SeekLowerBound(TERMINATED)
        } else {
            SeekDangerResult::SeekLowerBound(target + 1)
        };
        (seek_result, scorer)
    }

    /// The number of phrase matches in the current document (computed when
    /// scoring is enabled).
    pub fn phrase_count(&self) -> u32 {
        self.phrase_count
    }

    /// Whether a growth of a position buffer was refused by the position budget.
    #[inline]
    pub(crate) fn is_refused(&self) -> bool {
        self.charges.is_refused()
    }

    pub(crate) fn get_intersection(&mut self) -> &[u32] {
        intersection(&mut self.left_positions, &self.right_positions);
        &self.left_positions
    }

    fn phrase_match(&mut self) -> bool {
        let scoring = self.similarity_weight_opt.is_some();
        if !self.has_slop() {
            self.compute_phrase_match();
            if !scoring {
                return !self.is_refused()
                    && intersection_exists(&self.left_positions, &self.right_positions[..]);
            }
            self.phrase_count = if self.is_refused() {
                0
            } else {
                intersection_count(&self.left_positions, &self.right_positions[..]) as u32
            };
            return self.phrase_count > 0;
        }
        if self.slop_window.is_some() {
            return self.slop_window_match(scoring);
        }
        self.compute_phrase_match();
        if !scoring {
            return !self.is_refused()
                && intersection_exists_with_slop(
                    &self.left_positions,
                    &self.right_positions[..],
                    self.slop,
                );
        }
        self.phrase_count = if self.is_refused() {
            0
        } else {
            intersection_count_with_slop(
                &mut self.left_positions,
                &self.right_positions[..],
                self.slop,
                false,
            ) as u32
        };
        self.phrase_count > 0
    }

    /// `phrase_match` for a phrase that `slop_window` matches. Out of line, which leaves the code
    /// of the other phrases small.
    #[inline(never)]
    fn slop_window_match(&mut self, scoring: bool) -> bool {
        if !scoring {
            return self.first_slop_window();
        }
        self.phrase_count = self.count_slop_windows();
        self.phrase_count > 0
    }

    /// Whether a window of `slop` holds the phrase's terms in the current document. Decodes the
    /// positions of the rarest terms first, and no more once these fit no window. Returns false
    /// when the growth of a buffer is refused (`self.is_refused()`).
    fn first_slop_window(&mut self) -> bool {
        let Some(window) = self.slop_window.as_mut() else {
            return false;
        };
        window.start = 0;
        for ord in 0..window.words.len() {
            let word = &mut window.words[ord];
            let postings = self.intersection_docset.docset_mut_specialized(word.docset);
            if !self
                .charges
                .reserve(&mut word.positions, postings.term_freq() as usize)
            {
                return false;
            }
            postings.postings.positions(&mut word.positions);
            word.free_from = 0;
            for (_, chosen) in &mut word.occurrences {
                *chosen = 0;
            }
            if !window.settle(ord + 1, self.slop) {
                return false;
            }
        }
        true
    }

    /// Counts the windows of `slop` that hold the phrase's terms in the current document, from the
    /// first on, each with occurrences that lie after those of the one before.
    fn count_slop_windows(&mut self) -> u32 {
        if !self.first_slop_window() {
            return 0;
        }
        let Some(window) = self.slop_window.as_mut() else {
            return 0;
        };
        let mut count = 1;
        loop {
            window.use_up();
            if !window.settle(window.words.len(), self.slop) {
                return count;
            }
            count += 1;
        }
    }

    /// Decodes the positions of the current document into the position buffers. Returns early,
    /// leaving them incomplete, when a growth is refused (`self.is_refused()`).
    ///
    /// Not for a phrase that `slop_window` matches (`first_slop_window`).
    #[inline(always)]
    fn compute_phrase_match(&mut self) {
        {
            let postings = self.intersection_docset.docset_mut_specialized(0);
            if !self
                .charges
                .reserve(&mut self.left_positions, postings.term_freq() as usize)
            {
                return;
            }
            postings.positions(&mut self.left_positions);
        }
        for i in 1..self.num_terms - 1 {
            {
                let postings = self.intersection_docset.docset_mut_specialized(i);
                if !self
                    .charges
                    .reserve(&mut self.right_positions, postings.term_freq() as usize)
                {
                    return;
                }
                postings.positions(&mut self.right_positions);
            }
            intersection(&mut self.left_positions, &self.right_positions);
            if self.left_positions.is_empty() {
                return;
            }
        }
        let postings = self
            .intersection_docset
            .docset_mut_specialized(self.num_terms - 1);
        if !self
            .charges
            .reserve(&mut self.right_positions, postings.term_freq() as usize)
        {
            return;
        }
        postings.positions(&mut self.right_positions);
    }

    fn has_slop(&self) -> bool {
        self.slop > 0
    }
}

// A scorer refused a position buffer growth answers TERMINATED to every call.
impl<TPostings: Postings> DocSet for PhraseScorer<TPostings> {
    fn advance(&mut self) -> DocId {
        if self.is_refused() {
            return TERMINATED;
        }
        loop {
            let doc = self.intersection_docset.advance();
            if doc == TERMINATED || self.phrase_match() {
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
        debug_assert!(target >= self.doc());
        let doc = self.intersection_docset.seek(target);
        if doc == TERMINATED || self.phrase_match() {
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
        if target < self.doc() {
            return SeekDangerResult::SeekLowerBound(self.doc());
        }
        let seek_res = self.intersection_docset.seek_danger(target);
        if seek_res != SeekDangerResult::Found {
            return seek_res;
        }
        // The intersection matched. Now let's see if we match the phrase.
        if self.phrase_match() {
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
        self.intersection_docset.doc()
    }

    fn size_hint(&self) -> u32 {
        // We adjust the intersection estimate, since actual phrase hits are much lower than where
        // the all appear.
        // The estimate should depend on average field length, e.g. if the field is really short
        // a phrase hit is more likely
        self.intersection_docset.size_hint() / (10 * self.num_terms as u32)
    }

    /// Returns a best-effort hint of the
    /// cost to drive the docset.
    fn cost(&self) -> u64 {
        // While determing a potential hit is cheap for phrases, evaluating an actual hit is
        // expensive since it requires to load positions for a doc and check if they are next to
        // each other.
        // So the cost estimation would be the number of times we need to check if a doc is a hit *
        // 10 * self.num_terms.
        self.intersection_docset.size_hint() as u64 * 10 * self.num_terms as u64
    }
}

impl<TPostings: Postings> Scorer for PhraseScorer<TPostings> {
    #[inline]
    fn score(&mut self) -> Score {
        let doc = self.doc();
        let fieldnorm_id = self.fieldnorm_reader.fieldnorm_id(doc);
        if let Some(similarity_weight) = self.similarity_weight_opt.as_ref() {
            similarity_weight.score(fieldnorm_id, self.phrase_count)
        } else {
            1.0f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_intersection_sym(left: &[u32], right: &[u32], expected: &[u32]) {
        test_intersection_aux(left, right, expected, 0);
        test_intersection_aux(right, left, expected, 0);
    }

    fn test_intersection_aux(left: &[u32], right: &[u32], expected: &[u32], slop: u32) {
        let mut left_vec = Vec::from(left);
        if slop == 0 {
            assert_eq!(intersection_count(&left_vec, right), expected.len());
            intersection(&mut left_vec, right);
            assert_eq!(&left_vec, expected);
        } else {
            let mut right_vec = Vec::from(right);
            let right_mut = &mut right_vec[..];
            intersection_count_with_slop(&mut left_vec, right_mut, slop, true);
            assert_eq!(&left_vec, expected);
        }
    }

    #[test]
    fn test_intersection() {
        test_intersection_sym(&[1], &[1], &[1]);
        test_intersection_sym(&[1], &[2], &[]);
        test_intersection_sym(&[], &[2], &[]);
        test_intersection_sym(&[5, 7], &[1, 5, 10, 12], &[5]);
        test_intersection_sym(&[1, 5, 6, 9, 10, 12], &[6, 8, 9, 12], &[6, 9, 12]);
    }
    #[test]
    fn test_slop() {
        // The slop is not symmetric. It does not allow for the phrase to be out of order.
        test_intersection_aux(&[1], &[2], &[2], 1);
        test_intersection_aux(&[1], &[3], &[], 1);
        test_intersection_aux(&[1], &[3], &[3], 2);
        test_intersection_aux(&[], &[2], &[], 100000);
        test_intersection_aux(&[5, 7, 11], &[1, 5, 10, 12], &[5, 10], 1);
        test_intersection_aux(&[1, 5, 6, 9, 10, 12], &[6, 8, 9, 12], &[6, 8, 9, 12], 1);
        test_intersection_aux(&[1, 5, 6, 9, 10, 12], &[6, 8, 9, 12], &[6, 8, 9, 12], 10);
        test_intersection_aux(&[1, 3, 5], &[2, 4, 6], &[2, 4, 6], 1);
        test_intersection_aux(&[1, 3, 5], &[2, 4, 6], &[], 0);
    }

    fn test_merge(left: &[u32], right: &[u32], expected_left: &[u32], slop: u32) {
        let mut left_vec = Vec::from(left);
        let mut right_vec = Vec::from(right);
        let right_mut = &mut right_vec[..];
        intersection_count_with_slop(&mut left_vec, right_mut, slop, true);
        assert_eq!(&left_vec, expected_left);
    }

    #[test]
    fn test_merge_slop() {
        test_merge(&[1, 2], &[1], &[1], 1);
        test_merge(&[3], &[4], &[4], 2);
        test_merge(&[3], &[4], &[4], 2);
        test_merge(&[1, 5, 6, 9, 10, 12], &[6, 8, 9, 12], &[6, 8, 9, 12], 10);
    }
}

#[cfg(test)]
mod slop_window_tests {
    use rand::prelude::*;
    use rand::rngs::StdRng;

    use super::*;
    use crate::postings::Postings;
    use crate::query::position_budget::tests::TestCharger;

    /// One document's positions of a term.
    struct Positions(Vec<u32>, DocId);

    impl DocSet for Positions {
        fn advance(&mut self) -> DocId {
            self.1 = TERMINATED;
            TERMINATED
        }
        fn doc(&self) -> DocId {
            self.1
        }
        fn size_hint(&self) -> u32 {
            1
        }
    }

    impl Postings for Positions {
        fn term_freq(&self) -> u32 {
            self.0.len() as u32
        }
        fn append_positions_with_offset(&mut self, offset: u32, output: &mut Vec<u32>) {
            output.extend(self.0.iter().map(|position| position + offset));
        }
    }

    /// The phrase count of a document `text` for `phrase`, or 0 or 1 without scoring. The scorer
    /// takes the terms in `order`, as it would take them from the rarest on.
    fn count(text: &[u8], phrase: &[u8], order: &[usize], slop: u32, scoring: bool) -> u32 {
        scorer(text, phrase, order, slop, scoring, None).map_or(0, |scorer| {
            if scorer.doc() == TERMINATED {
                0
            } else if scoring {
                scorer.phrase_count()
            } else {
                1
            }
        })
    }

    fn scorer(
        text: &[u8],
        phrase: &[u8],
        order: &[usize],
        slop: u32,
        scoring: bool,
        budget: Option<PositionBudget>,
    ) -> Option<PhraseScorer<Positions>> {
        let mut postings = Vec::new();
        for &at in order {
            let positions: Vec<u32> = (0u32..)
                .zip(text)
                .filter_map(|(position, word)| (*word == phrase[at]).then_some(position))
                .collect();
            if positions.is_empty() {
                return None;
            }
            postings.push((at, Positions(positions, 0)));
        }
        let words = order.iter().map(|&at| usize::from(phrase[at])).collect();
        Some(PhraseScorer::new_with_offset(
            postings,
            Some(words),
            scoring.then(|| Bm25Weight::for_one_term(1, 1, 1.0)),
            FieldNormReader::constant(1, 1),
            slop,
            0,
            budget,
        ))
    }

    /// The rule as Lucene defines it, by trying every choice: a position of its own for each word
    /// of the phrase, whose distances to the word's place in the phrase differ by at most `slop`.
    fn matches(text: &[u8], phrase: &[u8], slop: i64) -> bool {
        fn choose(text: &[u8], phrase: &[u8], slop: i64, taken: &mut Vec<usize>) -> bool {
            let distances = || taken.iter().zip(0i64..).map(|(at, i)| *at as i64 - i);
            if let (Some(low), Some(high)) = (distances().min(), distances().max()) {
                if high - low > slop {
                    return false;
                }
            }
            if taken.len() == phrase.len() {
                return true;
            }
            (0..text.len()).any(|at| {
                if text[at] != phrase[taken.len()] || taken.contains(&at) {
                    return false;
                }
                taken.push(at);
                let found = choose(text, phrase, slop, taken);
                taken.pop();
                found
            })
        }
        choose(text, phrase, slop, &mut Vec::new())
    }

    fn permutations(len: usize) -> Vec<Vec<usize>> {
        if len == 0 {
            return vec![Vec::new()];
        }
        let mut out = Vec::new();
        for shorter in permutations(len - 1) {
            for at in 0..len {
                let mut order = shorter.clone();
                order.insert(at, len - 1);
                out.push(order);
            }
        }
        out
    }

    fn random_case(rng: &mut StdRng, num_words: usize, repeats: bool) -> (Vec<u8>, Vec<u8>) {
        let mut phrase: Vec<u8> = (0..num_words as u8).collect();
        if repeats {
            let vocabulary = rng.random_range(1..num_words as u8);
            phrase.fill_with(|| rng.random_range(0..vocabulary));
        }
        // The phrase itself, with words swapped, left out, doubled or put between.
        let mut text = phrase.clone();
        for _ in 0..rng.random_range(0..6) {
            let at = rng.random_range(0..=text.len());
            match rng.random_range(0..4) {
                0 if at + 1 < text.len() => text.swap(at, at + 1),
                1 if at < text.len() && text.len() > 1 => {
                    text.remove(at);
                }
                2 => text.insert(at, phrase[rng.random_range(0..num_words)]),
                _ => text.insert(at, 99),
            }
        }
        (text, phrase)
    }

    #[test]
    fn test_slop_matches_the_rule_for_every_order_of_the_terms() {
        let mut rng = StdRng::seed_from_u64(928);
        // [with repeats][matches]
        let mut seen = [[0u32; 2]; 2];
        for num_words in 2..=7 {
            let orders = permutations(num_words);
            for case in 0..(6_000 / orders.len()).max(8) {
                let repeats = case % 2 == 1;
                let (text, phrase) = random_case(&mut rng, num_words, repeats);
                for slop in 1..=5 {
                    let expected = matches(&text, &phrase, i64::from(slop));
                    seen[usize::from(repeats)][usize::from(expected)] += 1;
                    for order in &orders {
                        let shown =
                            format!("{text:?} for {phrase:?}~{slop} in the order {order:?}");
                        assert_eq!(
                            count(&text, &phrase, order, slop, false) > 0,
                            expected,
                            "{shown}"
                        );
                        assert_eq!(
                            count(&text, &phrase, order, slop, true) > 0,
                            expected,
                            "{shown}, counted"
                        );
                    }
                }
            }
        }
        assert!(seen.iter().flatten().all(|cases| *cases > 500), "{seen:?}");
    }

    #[test]
    fn test_slop_counts_windows_that_share_no_position() {
        for order in permutations(3) {
            for (text, slop, expected) in [
                (&[0u8, 1, 2][..], 1, 1),
                (&[0, 1, 2, 0, 1, 2], 1, 2),
                (&[0, 9, 1, 2, 9, 9, 0, 1, 9, 2], 1, 2),
                (&[0, 9, 1, 9, 2, 9, 9, 0, 1, 2], 1, 1),
                (&[0, 1, 1, 2], 1, 1),
                (&[0, 0, 1, 1, 2, 2], 2, 2),
            ] {
                assert_eq!(
                    count(text, &[0, 1, 2], &order, slop, true),
                    expected,
                    "{text:?}~{slop} {order:?}"
                );
            }
            assert_eq!(count(&[0; 9], &[0; 3], &order, 1, true), 3);
        }
    }

    /// The steps of the search, a word that fills the document 100,000 times included, stay within
    /// `terms * (positions + 1)`.
    #[test]
    fn test_slop_is_linear_in_the_positions() {
        const LEN: u32 = 100_000;
        let all: Vec<u32> = (0..LEN).collect();
        let sparse: Vec<u32> = (0..LEN).map(|at| at * 9).collect();
        for num_terms in [3usize, 7] {
            for (positions, one_word) in [(&all, true), (&sparse, true), (&sparse, false)] {
                let terms = (0..num_terms).map(|ord| {
                    let word = if one_word { 0 } else { ord };
                    (word, (num_terms - 1 - ord) as u32)
                });
                let mut window = SlopWindow::new(terms);
                for (ord, word) in window.words.iter_mut().enumerate() {
                    // Without repeats: words that miss each other all along the document.
                    word.positions = positions
                        .iter()
                        .map(|at| at + 4 * (ord as u32 % 2))
                        .collect();
                }
                let num_words = window.words.len();
                let found = window.settle(num_words, 1);
                assert_eq!(found, positions[1] == 1, "{num_terms} terms");
                let positions = LEN as usize * num_terms;
                assert!(
                    window.steps <= num_terms * (positions + 1),
                    "{} steps for {num_terms} terms, one word: {one_word}",
                    window.steps
                );
            }
        }
        // Counting goes through the whole document.
        let text = vec![0u8; LEN as usize];
        assert_eq!(count(&text, &[0; 5], &[4, 2, 0, 1, 3], 5, true), LEN / 5);
    }

    #[test]
    fn test_slop_positions_are_charged_and_refused() {
        let text: Vec<u8> = (0..3_000u32).map(|at| (at % 3) as u8).collect();
        let order = [2, 0, 1, 3];
        // One term occurs twice and its positions are held once: 3 buffers of 1,000 positions.
        for (limit, granted) in [
            (u64::MAX, 12_000),
            (12_000, 12_000),
            (11_999, 8_000),
            (0, 0),
        ] {
            let charger = TestCharger::with_limit(limit);
            let budget = PositionBudget::new(charger.clone());
            let scorer = scorer(&text, &[0, 1, 2, 0], &order, 5, true, Some(budget.clone()));
            let scorer = scorer.unwrap();
            assert_eq!(charger.charged(), granted, "{limit}");
            assert_eq!(budget.is_refused(), limit < 12_000);
            assert_eq!(scorer.doc() == TERMINATED, limit < 12_000);
            drop(scorer);
            assert_eq!(charger.released(), granted);
        }
    }
}

#[cfg(all(test, feature = "unstable"))]
mod bench {

    use test::Bencher;

    use super::*;

    #[bench]
    fn bench_intersection_short(b: &mut Bencher) {
        let mut left = Vec::new();
        b.iter(|| {
            left.clear();
            left.extend_from_slice(&[1, 5, 10, 12]);
            let right = [5, 7];
            intersection(&mut left, &right);
        });
    }

    #[bench]
    fn bench_intersection_medium_slop(b: &mut Bencher) {
        let mut left = Vec::new();
        let left_data: Vec<u32> = (0..100).collect();

        b.iter(|| {
            left.clear();
            left.extend_from_slice(&left_data);
            let right = [5, 7, 55, 200];
            intersection_count_with_slop(&mut left, &right[..], 2, true) as u32
        });
    }

    #[bench]
    fn bench_intersection_medium(b: &mut Bencher) {
        let mut left = Vec::new();
        let left_data: Vec<u32> = (0..100).collect();
        b.iter(|| {
            left.clear();
            left.extend_from_slice(&left_data);
            let right = [5, 7, 55, 200];
            intersection(&mut left, &right);
        });
    }

    #[bench]
    fn bench_intersection_count_short(b: &mut Bencher) {
        b.iter(|| {
            let left = [1, 5, 10, 12];
            let right = [5, 7];
            intersection_count(&left, &right);
        });
    }
}
