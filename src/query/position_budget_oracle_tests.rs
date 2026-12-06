//! The scorer oracle of the position budget (FORK-21; scenarios S49-34 and S49-98).
//!
//! Each seed generates a corpus of 300 documents over a vocabulary with 0 to 120 completions of
//! the prefix `px`, with term frequencies from 1 to 5,000, in one or three segments, some
//! documents deleted. Over it, phrase-prefix queries (one or two leading terms, with and without
//! a gap before the prefix, slop 0) and phrase queries (two or three terms, slop 0 to 2) are run:
//!
//! - (a) without a budget, from the caller's list of completions; for a phrase-prefix query with at
//!   most 50 completions, (a) equals the scorer built by the capped path (no list, the dictionary
//!   range walked up to `max_expansions`);
//! - (b) with a budget that grants everything;
//! - (c) for every callback index `i` of (b), with a budget whose host denies ask `i` and grants
//!   the ask it makes again inside the same call;
//! - (d) for every callback index `i` of (b), with a budget that refuses callback `i`.
//!
//! (b) and (c) equal (a) exactly (documents, `phrase_count` and scores), driven by `advance`, by
//! `seek` to random targets and by `seek_danger` under an [`Intersection`]. In (d) the latch is
//! set, the documents emitted are a prefix of (a)'s and nothing is emitted after the refusal.
//! In (b), (c) and (d), after construction and after every step, each scorer's position buffers
//! hold exactly their initial capacity plus the bytes granted to that scorer (a denied or refused
//! ask adds nothing, and under slop the slop and intermediate buffers are counted the same way),
//! and dropping the scorer releases exactly what it was granted. A refused callback `i` leaves
//! the buffers at that capacity: the buffer had not grown when the callback was made, so every
//! growth is charged before it happens.

use std::sync::{Arc, Mutex};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::phrase_prefix_query::PhrasePrefixScorer;
use super::{
    EnableScoring, Intersection, PhrasePrefixQuery, PhraseQuery, PhraseScorer, PositionBudget,
    PositionCharger, Scorer,
};
use crate::docset::{DocSet, SeekDangerResult, TERMINATED};
use crate::indexer::NoMergePolicy;
use crate::postings::SegmentPostings;
use crate::schema::{Field, Schema, INDEXED, TEXT};
use crate::{DocId, Index, IndexWriter, Score, Searcher, SegmentReader, Term};

const NUM_DOCS: u64 = 300;
const MAX_COMPLETIONS: usize = 120;
const MAX_TERM_FREQ: u64 = 5_000;
/// The default `max_expansions` of a [`PhrasePrefixQuery`]: the capped path's cap.
const CAP: usize = 50;
/// Every budgeted buffer starts at `Vec::with_capacity(100)`.
const INITIAL_ELEMS: u64 = 100;
const FILLERS: [&str; 6] = ["w0", "w1", "w2", "w3", "w4", "w5"];
/// Terms sorting next to the prefix's range, outside it.
const NEIGHBOURS: [&str; 3] = ["p", "pw0", "pz0"];

// ---------------------------------------------------------------------------------------------
// The charger
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Plan {
    /// (b): every ask is granted.
    GrantAll,
    /// (c): the host's own budget denies ask `i`; the host frees memory of its own and asks
    /// again inside the same call, and that ask is granted.
    DenyThenGrant(usize),
    /// (d): callback `i` is refused.
    Refuse(usize),
}

#[derive(Default, Debug)]
struct Log {
    /// The bytes of every callback, in order.
    asks: Vec<u64>,
    /// The asks the host's own budget denied before granting the ask made again.
    host_denied: Vec<u64>,
    granted: u64,
    released: u64,
    refused_at: Option<usize>,
}

struct OracleCharger {
    plan: Plan,
    log: Mutex<Log>,
}

impl PositionCharger for OracleCharger {
    fn charge(&self, num_bytes: u64) -> bool {
        let mut log = self.log.lock().unwrap();
        let index = log.asks.len();
        log.asks.push(num_bytes);
        match self.plan {
            Plan::Refuse(refused) if refused == index => {
                log.refused_at = Some(index);
                false
            }
            Plan::DenyThenGrant(denied) if denied == index => {
                // The first ask is denied: it adds nothing. The ask made again is granted.
                log.host_denied.push(num_bytes);
                log.granted += num_bytes;
                true
            }
            _ => {
                log.granted += num_bytes;
                true
            }
        }
    }

    fn release(&self, num_bytes: u64) {
        self.log.lock().unwrap().released += num_bytes;
    }
}

// ---------------------------------------------------------------------------------------------
// The corpus
// ---------------------------------------------------------------------------------------------

struct Corpus {
    index: Index,
    text: Field,
    /// `px000` .. : every completion of the prefix `px` in the vocabulary.
    completions: Vec<String>,
    num_segments: usize,
}

fn pick<'a>(rng: &mut StdRng, items: &'a [String]) -> &'a str {
    &items[rng.random_range(0..items.len())]
}

/// A phrase instance: the leading terms, maybe a filler, a completion (or a filler when the
/// vocabulary has none).
fn pattern(rng: &mut StdRng, completion: &str) -> Vec<String> {
    let filler = FILLERS[rng.random_range(0..FILLERS.len())];
    let shapes: [&[&str]; 8] = [
        &["la", "lb", "C"],
        &["la", "lb", "F", "C"],
        &["la", "C"],
        &["la", "F", "C"],
        &["la", "lb"],
        &["la", "F", "lb", "C"],
        &["la", "lb", "F", "F", "C"],
        &["lb", "la", "C"],
    ];
    shapes[rng.random_range(0..shapes.len())]
        .iter()
        .map(|token| match *token {
            "C" => completion.to_string(),
            "F" => filler.to_string(),
            other => other.to_string(),
        })
        .collect()
}

fn random_token(rng: &mut StdRng, completions: &[String]) -> String {
    let roll: f64 = rng.random();
    if roll < 0.2 {
        "la".to_string()
    } else if roll < 0.4 {
        "lb".to_string()
    } else if roll < 0.6 && !completions.is_empty() {
        pick(rng, completions).to_string()
    } else if roll < 0.95 {
        FILLERS[rng.random_range(0..FILLERS.len())].to_string()
    } else {
        NEIGHBOURS[rng.random_range(0..NEIGHBOURS.len())].to_string()
    }
}

fn completion_or_filler(rng: &mut StdRng, completions: &[String]) -> String {
    if completions.is_empty() {
        FILLERS[rng.random_range(0..FILLERS.len())].to_string()
    } else {
        pick(rng, completions).to_string()
    }
}

/// A short document: random tokens, with a phrase instance in half of them.
fn short_doc(rng: &mut StdRng, completions: &[String]) -> String {
    let len = rng.random_range(1..=30);
    let mut tokens: Vec<String> = (0..len).map(|_| random_token(rng, completions)).collect();
    if rng.random_bool(0.5) {
        let completion = completion_or_filler(rng, completions);
        let at = rng.random_range(0..=tokens.len());
        let instance = pattern(rng, &completion);
        tokens.splice(at..at, instance);
    }
    tokens.join(" ")
}

/// A long document: a phrase instance repeated `term_freq` times over one to three completions,
/// with filler noise between some repetitions.
fn long_doc(rng: &mut StdRng, completions: &[String], term_freq: u64) -> String {
    let rotation: Vec<String> = (0..rng.random_range(1..=3))
        .map(|_| completion_or_filler(rng, completions))
        .collect();
    let noise = rng.random_range(0.0..0.5);
    let mut tokens = Vec::new();
    for repetition in 0..term_freq as usize {
        let completion = rotation[repetition % rotation.len()].clone();
        tokens.extend(pattern(rng, &completion));
        if rng.random_bool(noise) {
            tokens.push(random_token(rng, completions));
        }
    }
    tokens.join(" ")
}

/// A term frequency from 1 to 5,000, uniform in its logarithm.
fn log_uniform_term_freq(rng: &mut StdRng) -> u64 {
    let exponent = rng.random_range(0.0..=(MAX_TERM_FREQ as f64).ln());
    (exponent.exp().round() as u64).clamp(1, MAX_TERM_FREQ)
}

fn generate_corpus(rng: &mut StdRng) -> crate::Result<Corpus> {
    let num_completions = rng.random_range(0..=MAX_COMPLETIONS);
    let completions: Vec<String> = (0..num_completions).map(|i| format!("px{i:03}")).collect();
    let num_segments = if rng.random_bool(0.5) { 1 } else { 3 };

    let mut long_docs: Vec<(u64, u64)> = Vec::new();
    // One document with a frequency in the thousands, and a few at random frequencies.
    long_docs.push((
        rng.random_range(0..NUM_DOCS),
        rng.random_range(1_000..=MAX_TERM_FREQ),
    ));
    for _ in 0..rng.random_range(2..=6) {
        long_docs.push((rng.random_range(0..NUM_DOCS), log_uniform_term_freq(rng)));
    }

    let mut schema_builder = Schema::builder();
    let text = schema_builder.add_text_field("text", TEXT);
    let id = schema_builder.add_u64_field("id", INDEXED);
    let index = Index::create_in_ram(schema_builder.build());
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 60_000_000)?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    // Segments of different sizes, so that `reader_at` walks them in a reproducible order.
    let segment_ends: &[u64] = if num_segments == 1 {
        &[NUM_DOCS]
    } else {
        &[90, 190, NUM_DOCS]
    };
    for doc_id in 0..NUM_DOCS {
        let body = match long_docs.iter().find(|(at, _)| *at == doc_id) {
            Some(&(_, term_freq)) => long_doc(rng, &completions, term_freq),
            None => short_doc(rng, &completions),
        };
        writer.add_document(doc!(text => body, id => doc_id))?;
        if segment_ends.contains(&(doc_id + 1)) {
            writer.commit()?;
        }
    }
    for doc_id in 0..NUM_DOCS {
        if rng.random_bool(0.07) {
            writer.delete_term(Term::from_field_u64(id, doc_id));
        }
    }
    writer.commit()?;
    writer.wait_merging_threads()?;
    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.segment_readers().len(), num_segments);
    Ok(Corpus {
        index,
        text,
        completions,
        num_segments,
    })
}

/// The `segment`-th segment by size: the searcher orders segments by their random ids, and the
/// drivers' inputs belong to a segment, so a seed is reproduced only in an order of its own.
fn reader_at(searcher: &Searcher, segment: usize) -> &SegmentReader {
    let mut readers: Vec<&SegmentReader> = searcher.segment_readers().iter().collect();
    readers.sort_by_key(|reader| reader.max_doc());
    readers[segment]
}

// ---------------------------------------------------------------------------------------------
// The queries and their scorers
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Spec {
    /// Leading terms at their offsets, the prefix `px` at `prefix_offset`.
    Prefix {
        leading: Vec<(usize, String)>,
        prefix_offset: usize,
    },
    Phrase {
        terms: Vec<(usize, String)>,
        slop: u32,
    },
}

impl Spec {
    /// The bytes of the budgeted buffers of a new scorer of this query.
    fn initial_capacity_bytes(&self) -> u64 {
        // A phrase scorer: left, right and intermediate positions (u32), two slop buffers (u8).
        let phrase = INITIAL_ELEMS * (3 * 4 + 2);
        match self {
            Spec::Phrase { .. } => phrase,
            Spec::Prefix { leading, .. } => {
                let leading_bytes = if leading.len() > 1 {
                    phrase
                } else {
                    INITIAL_ELEMS * 4
                };
                leading_bytes + INITIAL_ELEMS * 4
            }
        }
    }
}

enum Node {
    Prefix(PhrasePrefixScorer<SegmentPostings>),
    Phrase(PhraseScorer<SegmentPostings>),
    /// The other side of the intersection: a sorted set of documents, cheaper than any scorer.
    Filter {
        docs: Vec<DocId>,
        cursor: usize,
    },
}

impl Node {
    fn capacity_bytes(&self) -> Option<u64> {
        match self {
            Node::Prefix(scorer) => Some(scorer.position_buffers_capacity_bytes()),
            Node::Phrase(scorer) => Some(scorer.position_buffers_capacity_bytes()),
            Node::Filter { .. } => None,
        }
    }

    fn phrase_count(&self) -> u32 {
        match self {
            Node::Prefix(scorer) => scorer.phrase_count(),
            Node::Phrase(scorer) => scorer.phrase_count(),
            Node::Filter { .. } => 0,
        }
    }
}

impl DocSet for Node {
    fn advance(&mut self) -> DocId {
        match self {
            Node::Prefix(scorer) => scorer.advance(),
            Node::Phrase(scorer) => scorer.advance(),
            Node::Filter { docs, cursor } => {
                *cursor = (*cursor + 1).min(docs.len());
                docs.get(*cursor).copied().unwrap_or(TERMINATED)
            }
        }
    }

    fn seek(&mut self, target: DocId) -> DocId {
        match self {
            Node::Prefix(scorer) => scorer.seek(target),
            Node::Phrase(scorer) => scorer.seek(target),
            Node::Filter { docs, cursor } => {
                while *cursor < docs.len() && docs[*cursor] < target {
                    *cursor += 1;
                }
                docs.get(*cursor).copied().unwrap_or(TERMINATED)
            }
        }
    }

    fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
        match self {
            Node::Prefix(scorer) => scorer.seek_danger(target),
            Node::Phrase(scorer) => scorer.seek_danger(target),
            Node::Filter { .. } => {
                let doc = self.seek(target);
                if doc == target {
                    SeekDangerResult::Found
                } else {
                    SeekDangerResult::SeekLowerBound(doc)
                }
            }
        }
    }

    fn doc(&self) -> DocId {
        match self {
            Node::Prefix(scorer) => scorer.doc(),
            Node::Phrase(scorer) => scorer.doc(),
            Node::Filter { docs, cursor } => docs.get(*cursor).copied().unwrap_or(TERMINATED),
        }
    }

    fn size_hint(&self) -> u32 {
        match self {
            Node::Prefix(scorer) => scorer.size_hint(),
            Node::Phrase(scorer) => scorer.size_hint(),
            Node::Filter { docs, .. } => docs.len() as u32,
        }
    }

    fn cost(&self) -> u64 {
        match self {
            Node::Prefix(scorer) => scorer.cost(),
            Node::Phrase(scorer) => scorer.cost(),
            // The filter leads the intersection: the scorer is driven by `seek_danger`.
            Node::Filter { .. } => 0,
        }
    }
}

impl Scorer for Node {
    fn score(&mut self) -> Score {
        match self {
            Node::Prefix(scorer) => scorer.score(),
            Node::Phrase(scorer) => scorer.score(),
            Node::Filter { .. } => 0.0,
        }
    }
}

/// How the query is built: (a) is `List` without a budget; the capped path is `Capped`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Build {
    List,
    Capped,
}

/// A builder of one segment's scorer, `None` when a leading term is absent from the segment.
struct Query {
    spec: Spec,
    text: Field,
    completions: Vec<Term>,
    scoring: bool,
}

impl Query {
    fn scorer(
        &self,
        searcher: &Searcher,
        segment_ord: usize,
        build: Build,
        budget: Option<&PositionBudget>,
    ) -> crate::Result<Option<Node>> {
        let enable_scoring = if self.scoring {
            EnableScoring::enabled_from_searcher(searcher)
        } else {
            EnableScoring::disabled_from_searcher(searcher)
        };
        let reader = reader_at(searcher, segment_ord);
        let term = |text: &str| Term::from_field_text(self.text, text);
        match &self.spec {
            Spec::Prefix {
                leading,
                prefix_offset,
            } => {
                let mut terms: Vec<(usize, Term)> = leading
                    .iter()
                    .map(|(offset, text)| (*offset, term(text)))
                    .collect();
                terms.push((*prefix_offset, term("px")));
                let mut query = PhrasePrefixQuery::new_with_offset(terms);
                if build == Build::List {
                    query.set_completions(self.completions.clone());
                }
                if let Some(budget) = budget {
                    query.set_position_budget(budget.clone());
                }
                let weight = query
                    .phrase_prefix_query_weight(enable_scoring)?
                    .expect("a phrase-prefix query with a leading term");
                Ok(weight.phrase_scorer(reader, 1.0)?.map(Node::Prefix))
            }
            Spec::Phrase { terms, slop } => {
                let terms: Vec<(usize, Term)> = terms
                    .iter()
                    .map(|(offset, text)| (*offset, term(text)))
                    .collect();
                let mut query = PhraseQuery::new_with_offset_and_slop(terms, *slop);
                if let Some(budget) = budget {
                    query.set_position_budget(budget.clone());
                }
                let weight = query.phrase_weight(enable_scoring)?;
                Ok(weight.phrase_scorer(reader, 1.0)?.map(Node::Phrase))
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The drivers
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum DriverKind {
    Advance,
    Seek,
    Danger,
}

/// One emitted document: the segment, the seek target that reached it (for the seek driver),
/// the document, its `phrase_count` (not observable under the intersection) and its score.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Hit {
    segment: usize,
    target: Option<DocId>,
    doc: DocId,
    phrase_count: Option<u32>,
    score_bits: u32,
}

/// The random inputs of the drivers, per segment, shared by every run of a query.
struct DriverInputs {
    seek_targets: Vec<Vec<DocId>>,
    filters: Vec<Vec<DocId>>,
}

fn driver_inputs(rng: &mut StdRng, searcher: &Searcher) -> DriverInputs {
    let mut seek_targets = Vec::new();
    let mut filters = Vec::new();
    for segment in 0..searcher.segment_readers().len() {
        let reader = reader_at(searcher, segment);
        let max_doc = reader.max_doc();
        let mut targets: Vec<DocId> = (0..rng.random_range(0..40))
            .map(|_| rng.random_range(0..=max_doc))
            .collect();
        targets.sort_unstable();
        targets.dedup();
        seek_targets.push(targets);
        let density = rng.random_range(0.1..=1.0);
        filters.push((0..max_doc).filter(|_| rng.random_bool(density)).collect());
    }
    DriverInputs {
        seek_targets,
        filters,
    }
}

struct Run {
    hits: Vec<Hit>,
    /// The charger's log, for a budgeted run.
    log: Option<Log>,
    latched: bool,
}

/// What a budgeted run checks after construction and after every step: the scorer's buffers
/// hold their initial capacity plus exactly what this scorer was granted.
struct Accounting<'a> {
    charger: &'a OracleCharger,
    initial: u64,
    granted_before: u64,
}

impl Accounting<'_> {
    fn granted_to_scorer(&self) -> u64 {
        self.charger.log.lock().unwrap().granted - self.granted_before
    }

    fn check(&self, node: &Node, context: &str) {
        let capacity = node.capacity_bytes().expect("a scorer node");
        assert_eq!(
            capacity,
            self.initial + self.granted_to_scorer(),
            "{context}: buffer capacity bytes != initial + granted ({:?})",
            self.charger.log.lock().unwrap()
        );
    }
}

fn hit(segment: usize, target: Option<DocId>, node: &mut Node) -> Hit {
    Hit {
        segment,
        target,
        doc: node.doc(),
        phrase_count: Some(node.phrase_count()),
        score_bits: node.score().to_bits(),
    }
}

/// Asserts that a refused scorer answers TERMINATED to everything.
fn assert_terminated_after_refusal(node: &mut Node, context: &str) {
    assert_eq!(node.doc(), TERMINATED, "{context}: doc after refusal");
    assert_eq!(
        node.advance(),
        TERMINATED,
        "{context}: advance after refusal"
    );
    assert_eq!(
        node.seek(TERMINATED),
        TERMINATED,
        "{context}: seek after refusal"
    );
    assert_eq!(
        node.seek_danger(TERMINATED),
        SeekDangerResult::SeekLowerBound(TERMINATED),
        "{context}: seek_danger after refusal"
    );
}

fn run(
    query: &Query,
    searcher: &Searcher,
    inputs: &DriverInputs,
    driver: DriverKind,
    build: Build,
    plan: Option<Plan>,
) -> crate::Result<Run> {
    let charger = plan.map(|plan| {
        Arc::new(OracleCharger {
            plan,
            log: Mutex::new(Log::default()),
        })
    });
    let budget = charger
        .as_ref()
        .map(|charger| PositionBudget::new(charger.clone() as Arc<dyn PositionCharger>));
    let latched = || budget.as_ref().is_some_and(PositionBudget::is_refused);
    let mut hits = Vec::new();
    let num_segments = searcher.segment_readers().len();
    let mut segment = 0;
    while segment < num_segments {
        if latched() {
            // The caller stops at the refusal.
            break;
        }
        let context = format!("{:?} {driver:?} {plan:?} segment {segment}", query.spec);
        let accounting = charger.as_deref().map(|charger| Accounting {
            charger,
            initial: query.spec.initial_capacity_bytes(),
            granted_before: charger.log.lock().unwrap().granted,
        });
        let check = |node: &Node, step: &str| {
            if let Some(accounting) = &accounting {
                accounting.check(node, &format!("{context} {step}"));
            }
        };
        let Some(mut node) = query.scorer(searcher, segment, build, budget.as_ref())? else {
            segment += 1;
            continue;
        };
        check(&node, "construction");
        match driver {
            DriverKind::Advance => {
                let mut doc = node.doc();
                while doc != TERMINATED {
                    hits.push(hit(segment, None, &mut node));
                    doc = node.advance();
                    check(&node, "advance");
                }
            }
            DriverKind::Seek => {
                let mut doc = node.doc();
                if doc != TERMINATED {
                    hits.push(hit(segment, None, &mut node));
                }
                for &target in &inputs.seek_targets[segment] {
                    if doc == TERMINATED {
                        break;
                    }
                    if target <= doc {
                        continue;
                    }
                    doc = node.seek(target);
                    check(&node, "seek");
                    if doc != TERMINATED {
                        hits.push(hit(segment, Some(target), &mut node));
                    }
                }
            }
            DriverKind::Danger => {
                let filter = Node::Filter {
                    docs: inputs.filters[segment].clone(),
                    cursor: 0,
                };
                let num_docs = reader_at(searcher, segment).max_doc();
                let mut intersection = Intersection::new(vec![filter, node], num_docs);
                let check_intersection = |intersection: &mut Intersection<Node, Node>,
                                          step: &str| {
                    for ord in 0..2 {
                        let side = intersection.docset_mut_specialized(ord);
                        if side.capacity_bytes().is_some() {
                            check(&*side, step);
                        }
                    }
                };
                check_intersection(&mut intersection, "intersection construction");
                let mut doc = intersection.doc();
                while doc != TERMINATED {
                    hits.push(Hit {
                        segment,
                        target: None,
                        doc,
                        phrase_count: None,
                        score_bits: intersection.score().to_bits(),
                    });
                    doc = intersection.advance();
                    check_intersection(&mut intersection, "intersection advance");
                }
                // Take the scorer back out of the intersection.
                let mut sides = Vec::new();
                for ord in 0..2 {
                    let side = intersection.docset_mut_specialized(ord);
                    if side.capacity_bytes().is_some() {
                        sides.push(std::mem::replace(
                            side,
                            Node::Filter {
                                docs: Vec::new(),
                                cursor: 0,
                            },
                        ));
                    }
                }
                node = sides.pop().expect("the scorer side of the intersection");
            }
        }
        if let Some(accounting) = &accounting {
            if latched() {
                assert_terminated_after_refusal(&mut node, &context);
                check(&node, "after refusal");
            }
            let granted = accounting.granted_to_scorer();
            let released_before = accounting.charger.log.lock().unwrap().released;
            drop(node);
            let released = accounting.charger.log.lock().unwrap().released - released_before;
            assert_eq!(released, granted, "{context}: released on drop != granted");
        }
        segment += 1;
    }
    let was_latched = latched();
    if was_latched {
        // Once latched, the handle refuses every later charge without asking the charger.
        let charger = charger.as_ref().unwrap();
        let asks_before = charger.log.lock().unwrap().asks.len();
        for later in segment + 1..num_segments {
            if let Some(mut node) = query.scorer(searcher, later, build, budget.as_ref())? {
                let mut doc = node.doc();
                while doc != TERMINATED {
                    doc = node.advance();
                }
            }
        }
        assert_eq!(
            charger.log.lock().unwrap().asks.len(),
            asks_before,
            "{:?} {driver:?} {plan:?}: a latched handle asked the charger",
            query.spec
        );
    }
    let log = charger.map(|charger| std::mem::take(&mut *charger.log.lock().unwrap()));
    Ok(Run {
        hits,
        log,
        latched: was_latched,
    })
}

// ---------------------------------------------------------------------------------------------
// The oracle
// ---------------------------------------------------------------------------------------------

/// Checks the unbudgeted drivers against each other: a seek lands on the first document of
/// `advance` at or after its target, and the intersection emits `advance`'s documents that are
/// in the filter, with their scores.
fn check_unbudgeted_drivers(
    advance: &[Hit],
    seek: &[Hit],
    danger: &[Hit],
    inputs: &DriverInputs,
    context: &str,
) {
    for seek_hit in seek {
        let target = seek_hit.target.unwrap_or(0);
        let expected = advance
            .iter()
            .find(|hit| hit.segment == seek_hit.segment && hit.doc >= target)
            .unwrap_or_else(|| panic!("{context}: seek found {seek_hit:?}, advance nothing"));
        assert_eq!(
            Hit {
                target: seek_hit.target,
                ..*expected
            },
            *seek_hit,
            "{context}: seek disagrees with advance"
        );
    }
    let expected_danger: Vec<Hit> = advance
        .iter()
        .filter(|hit| inputs.filters[hit.segment].binary_search(&hit.doc).is_ok())
        .map(|hit| Hit {
            phrase_count: None,
            ..*hit
        })
        .collect();
    assert_eq!(
        danger,
        &expected_danger[..],
        "{context}: intersection disagrees with advance"
    );
}

fn check_query(
    query: &Query,
    searcher: &Searcher,
    inputs: &DriverInputs,
    context: &str,
) -> crate::Result<OracleCounts> {
    let mut counts = OracleCounts::default();
    let advance_a = run(
        query,
        searcher,
        inputs,
        DriverKind::Advance,
        Build::List,
        None,
    )?;
    // (a) and the capped path.
    if let Spec::Prefix { .. } = query.spec {
        if query.completions.len() <= CAP {
            let capped = run(
                query,
                searcher,
                inputs,
                DriverKind::Advance,
                Build::Capped,
                None,
            )?;
            assert_eq!(
                capped.hits, advance_a.hits,
                "{context}: (a) differs from the capped path"
            );
            counts.capped_comparisons += 1;
        }
    }
    let seek_a = run(query, searcher, inputs, DriverKind::Seek, Build::List, None)?;
    let danger_a = run(
        query,
        searcher,
        inputs,
        DriverKind::Danger,
        Build::List,
        None,
    )?;
    check_unbudgeted_drivers(
        &advance_a.hits,
        &seek_a.hits,
        &danger_a.hits,
        inputs,
        context,
    );
    counts.hits += advance_a.hits.len();

    for (driver, a) in [
        (DriverKind::Advance, &advance_a),
        (DriverKind::Seek, &seek_a),
        (DriverKind::Danger, &danger_a),
    ] {
        let context = format!("{context} {driver:?}");
        // (b)
        let b = run(
            query,
            searcher,
            inputs,
            driver,
            Build::List,
            Some(Plan::GrantAll),
        )?;
        assert_eq!(b.hits, a.hits, "{context}: (b) differs from (a)");
        assert!(!b.latched, "{context}: (b) latched");
        let b_log = b.log.unwrap();
        assert_eq!(
            b_log.released, b_log.granted,
            "{context}: (b) released != granted"
        );
        let num_callbacks = b_log.asks.len();
        counts.callbacks += num_callbacks;
        for i in 0..num_callbacks {
            // (c)
            let c = run(
                query,
                searcher,
                inputs,
                driver,
                Build::List,
                Some(Plan::DenyThenGrant(i)),
            )?;
            assert_eq!(
                c.hits, a.hits,
                "{context}: (c) at callback {i} differs from (a)"
            );
            assert!(!c.latched, "{context}: (c) at callback {i} latched");
            let c_log = c.log.unwrap();
            assert_eq!(
                c_log.asks, b_log.asks,
                "{context}: (c) at callback {i}: other asks"
            );
            assert_eq!(c_log.host_denied, vec![b_log.asks[i]]);
            assert_eq!(
                c_log.granted, b_log.granted,
                "{context}: (c) at callback {i}"
            );
            assert_eq!(c_log.released, c_log.granted);
            // (d)
            let d = run(
                query,
                searcher,
                inputs,
                driver,
                Build::List,
                Some(Plan::Refuse(i)),
            )?;
            assert!(
                d.latched,
                "{context}: (d) at callback {i}: the latch is not set"
            );
            let d_log = d.log.unwrap();
            assert_eq!(d_log.refused_at, Some(i));
            assert_eq!(
                d_log.asks[..],
                b_log.asks[..=i],
                "{context}: (d) at callback {i}: asks after the refusal"
            );
            assert_eq!(d_log.granted, b_log.asks[..i].iter().sum::<u64>());
            assert_eq!(d_log.released, d_log.granted);
            assert!(
                d.hits.len() <= a.hits.len() && d.hits[..] == a.hits[..d.hits.len()],
                "{context}: (d) at callback {i}: not a prefix of (a)"
            );
            counts.refusals += 1;
        }
    }
    Ok(counts)
}

#[derive(Default, Debug)]
struct OracleCounts {
    queries: usize,
    hits: usize,
    callbacks: usize,
    refusals: usize,
    capped_comparisons: usize,
    three_segments: usize,
}

impl OracleCounts {
    fn add(&mut self, other: OracleCounts) {
        self.queries += 1;
        self.hits += other.hits;
        self.callbacks += other.callbacks;
        self.refusals += other.refusals;
        self.capped_comparisons += other.capped_comparisons;
    }
}

fn queries_for(rng: &mut StdRng, corpus: &Corpus) -> Vec<Query> {
    let completions: Vec<Term> = corpus
        .completions
        .iter()
        .map(|text| Term::from_field_text(corpus.text, text))
        .collect();
    let mut specs = Vec::new();
    // Phrase prefix, slop 0: one or two leading terms, with and without a gap.
    for (leading, gap) in [(1, false), (1, true), (2, false), (2, true)] {
        let leading_terms: Vec<(usize, String)> = ["la", "lb"][..leading]
            .iter()
            .enumerate()
            .map(|(offset, text)| (offset, text.to_string()))
            .collect();
        specs.push(Spec::Prefix {
            prefix_offset: leading + usize::from(gap),
            leading: leading_terms,
        });
    }
    // Plain phrase, slop 0 to 2, two or three terms.
    for slop in 0..=2 {
        let mut terms = vec![(0, "la".to_string()), (1, "lb".to_string())];
        if rng.random_bool(0.6) {
            terms.push((2, completion_or_filler(rng, &corpus.completions)));
        }
        specs.push(Spec::Phrase { terms, slop });
    }
    specs
        .into_iter()
        .map(|spec| Query {
            spec,
            text: corpus.text,
            completions: completions.clone(),
            scoring: rng.random_bool(0.75),
        })
        .collect()
}

fn scorer_oracle(seeds: std::ops::Range<u64>) -> crate::Result<OracleCounts> {
    let mut total = OracleCounts::default();
    for seed in seeds {
        let mut rng = StdRng::seed_from_u64(seed);
        let corpus = generate_corpus(&mut rng)?;
        let searcher = corpus.index.reader()?.searcher();
        if corpus.num_segments == 3 {
            total.three_segments += 1;
        }
        let inputs = driver_inputs(&mut rng, &searcher);
        for query in queries_for(&mut rng, &corpus) {
            let context = format!(
                "seed {seed} ({} completions, {} segments, scoring {})",
                corpus.completions.len(),
                corpus.num_segments,
                query.scoring
            );
            total.add(check_query(&query, &searcher, &inputs, &context)?);
        }
    }
    Ok(total)
}

/// S49-34 (FORK-21): the scorer with and without a budget; charge before growth. A short run of
/// the oracle.
#[test]
fn s49_34_scorer_oracle() -> crate::Result<()> {
    let counts = scorer_oracle(0..8)?;
    assert!(counts.callbacks > 0, "{counts:?}");
    Ok(())
}

/// S49-98 (FORK-21): the scorer oracle of S49-34, run for 200 seeds.
#[test]
fn s49_98_scorer_oracle_200_seeds() -> crate::Result<()> {
    let counts = scorer_oracle(0..200)?;
    // The generator covers what the scenario names.
    assert!(
        counts.three_segments > 0 && counts.three_segments < 200,
        "{counts:?}"
    );
    assert!(counts.capped_comparisons > 0, "{counts:?}");
    assert!(counts.refusals > 0 && counts.callbacks > 0, "{counts:?}");
    eprintln!("s49_98: {counts:?}");
    Ok(())
}
