//! Test harness for FORK-21's position budget (Slice 49 scenarios, H-fork-t).
//!
//! `ScriptedBudget` answers each charge callback by its index in the run: it grants, it denies
//! the first ask and grants the ask the caller makes again inside the same call (the caller
//! freed memory in between), or it refuses. It records each callback's bytes and asks. The
//! scorers' test-only `position_buffer_capacity_bytes` hooks let a test compare a buffer's
//! capacity before and after each scorer step with what the budget granted in that step.
//!
//! Assumed FORK-21 API (not yet written; the tests compile once it exists), shaped by the
//! coordinator's ruling SCEN-49-COORD:
//! - `crate::query::PositionBudget`: `trait PositionBudget: Send + Sync { fn charge(&self,
//!   additional_bytes: usize) -> BudgetAnswer; }`, called before a decoded position or slop buffer
//!   grows past its capacity, with the bytes the growth adds; the fixed initial capacity of 100
//!   elements is never charged.
//! - `crate::query::BudgetAnswer { Granted, Refused }` (`Clone, Copy, Debug, PartialEq, Eq`).
//! - `crate::query::PositionBudgetHandle`: `Clone`; `PositionBudgetHandle::new(Arc<dyn
//!   PositionBudget>)`; `fn refused(&self) -> bool`. The refusal latches on this handle, the
//!   caller's, not on the scorer; every clone shares the latch.
//! - A refused scorer answers `TERMINATED` from `doc`, `advance` and `seek`, and
//!   `SeekLowerBound(TERMINATED)` from `seek_danger`; `Weight::scorer` returns such a scorer, not an
//!   error, when the refusal happens inside the constructor.
//! - `PhrasePrefixQuery::new_with_completions(leading: Vec<(usize, Term)>, prefix: (usize, Term),
//!   completions: Vec<Term>)`: the query built from the caller's list, walking no range; it
//!   normalizes the list (sorts it and removes duplicates).
//! - `PhrasePrefixQuery::set_position_budget(&mut self, PositionBudgetHandle)` and
//!   `PhraseQuery::set_position_budget(&mut self, PositionBudgetHandle)`.

use std::sync::{Arc, Mutex};

use crate::docset::{DocSet, SeekDangerResult, TERMINATED};
use crate::postings::SegmentPostings;
use crate::query::{
    BudgetAnswer, EnableScoring, PhrasePrefixQuery, PhrasePrefixScorer, PhrasePrefixWeight,
    PositionBudget, PositionBudgetHandle, Scorer,
};
use crate::schema::{
    Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions, STORED, STRING,
};
use crate::tokenizer::{LowerCaser, SimpleTokenizer, StopWordFilter, TextAnalyzer};
use crate::{DocId, Index, IndexWriter, Score, Searcher, Term};

/// How the scripted budget answers one callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scripted {
    /// One ask, granted.
    Grant,
    /// The first ask is denied, the caller frees memory and asks again inside the same call,
    /// and that ask is granted: the scorer sees `Granted`.
    DenyThenGrant,
    /// The first ask is denied, the caller frees memory, and the second ask is denied too: the
    /// scorer sees `Refused`.
    DenyTwice,
    /// One ask, refused: the scorer sees `Refused`.
    Refuse,
}

/// One charge callback as the budget saw it.
#[derive(Clone, Debug)]
pub(crate) struct Callback {
    pub bytes: usize,
    /// Asks made inside this callback (2 for `DenyThenGrant` and `DenyTwice`).
    pub asks: usize,
    pub answer: BudgetAnswer,
}

pub(crate) struct ScriptedBudget {
    default: Scripted,
    by_index: Vec<(usize, Scripted)>,
    log: Mutex<Vec<Callback>>,
}

impl ScriptedBudget {
    pub(crate) fn granting() -> Arc<ScriptedBudget> {
        ScriptedBudget::scripted(Scripted::Grant, &[])
    }

    /// Answers callback `i` as `by_index` says, every other callback as `default`.
    pub(crate) fn scripted(default: Scripted, by_index: &[(usize, Scripted)]) -> Arc<ScriptedBudget> {
        Arc::new(ScriptedBudget {
            default,
            by_index: by_index.to_vec(),
            log: Mutex::new(Vec::new()),
        })
    }

    /// Answers every callback the same way.
    pub(crate) fn always(answer: Scripted) -> Arc<ScriptedBudget> {
        ScriptedBudget::scripted(answer, &[])
    }

    pub(crate) fn callbacks(&self) -> Vec<Callback> {
        self.log.lock().unwrap().clone()
    }

    pub(crate) fn callback_count(&self) -> usize {
        self.log.lock().unwrap().len()
    }

    pub(crate) fn refused(&self) -> bool {
        self.log
            .lock()
            .unwrap()
            .iter()
            .any(|callback| callback.answer == BudgetAnswer::Refused)
    }

    pub(crate) fn granted_bytes(&self) -> usize {
        granted_bytes(&self.callbacks())
    }

    /// Asks (not callbacks) of at least `bytes`.
    pub(crate) fn asks_of_at_least(&self, bytes: usize) -> usize {
        self.callbacks()
            .iter()
            .filter(|callback| callback.bytes >= bytes)
            .map(|callback| callback.asks)
            .sum()
    }

    fn answer_for(&self, index: usize) -> Scripted {
        self.by_index
            .iter()
            .find(|(i, _)| *i == index)
            .map(|(_, answer)| *answer)
            .unwrap_or(self.default)
    }

    pub(crate) fn as_budget(self: &Arc<Self>) -> Arc<dyn PositionBudget> {
        self.clone()
    }
}

/// A scripted budget and the caller's handle the scorer latches a refusal on.
pub(crate) struct Budgeted {
    pub script: Arc<ScriptedBudget>,
    pub handle: PositionBudgetHandle,
}

impl Budgeted {
    pub(crate) fn new(script: Arc<ScriptedBudget>) -> Budgeted {
        let handle = PositionBudgetHandle::new(script.as_budget());
        Budgeted { script, handle }
    }

    pub(crate) fn always(answer: Scripted) -> Budgeted {
        Budgeted::new(ScriptedBudget::always(answer))
    }

    /// The latch the scorer set agrees with what the script answered.
    pub(crate) fn assert_latch_matches_script(&self) {
        assert_eq!(self.handle.refused(), self.script.refused());
    }
}

impl PositionBudget for ScriptedBudget {
    fn charge(&self, additional_bytes: usize) -> BudgetAnswer {
        let mut log = self.log.lock().unwrap();
        let (asks, answer) = match self.answer_for(log.len()) {
            Scripted::Grant => (1, BudgetAnswer::Granted),
            Scripted::DenyThenGrant => (2, BudgetAnswer::Granted),
            Scripted::DenyTwice => (2, BudgetAnswer::Refused),
            Scripted::Refuse => (1, BudgetAnswer::Refused),
        };
        log.push(Callback {
            bytes: additional_bytes,
            asks,
            answer,
        });
        answer
    }
}

pub(crate) fn granted_bytes(callbacks: &[Callback]) -> usize {
    callbacks
        .iter()
        .filter(|callback| callback.answer == BudgetAnswer::Granted)
        .map(|callback| callback.bytes)
        .sum()
}

/// Bytes by which the buffers grew between two capacity snapshots (buffers never shrink).
pub(crate) fn growth_bytes(before: &[(&'static str, usize)], after: &[(&'static str, usize)]) -> usize {
    assert_eq!(before.len(), after.len());
    before
        .iter()
        .zip(after)
        .map(|((name_before, cap_before), (name_after, cap_after))| {
            assert_eq!(name_before, name_after);
            assert!(cap_after >= cap_before, "the buffer {name_before} shrank");
            cap_after - cap_before
        })
        .sum()
}

/// Names of the buffers that grew between two snapshots.
pub(crate) fn grown(before: &[(&'static str, usize)], after: &[(&'static str, usize)]) -> Vec<&'static str> {
    before
        .iter()
        .zip(after)
        .filter(|((_, b), (_, a))| a > b)
        .map(|((name, _), _)| *name)
        .collect()
}

/// The fixed initial capacity of a buffer, in bytes (100 elements; never charged).
pub(crate) fn initial_capacity_bytes(name: &str) -> usize {
    match name {
        "left_slops" | "slops_buffer" => 100,
        _ => 100 * std::mem::size_of::<u32>(),
    }
}

/// Bytes by which the buffers have grown past their fixed initial capacities.
pub(crate) fn grown_past_initial(capacities: &[(&'static str, usize)]) -> usize {
    capacities
        .iter()
        .map(|(name, capacity)| {
            assert!(*capacity >= initial_capacity_bytes(name));
            capacity - initial_capacity_bytes(name)
        })
        .sum()
}

/// CA-3 at the scorer, per step: the buffers grew by exactly what the budget granted in that step,
/// so a step whose callback was refused (or that made none) grew nothing, a grant covers the
/// growth that follows it, and no growth goes uncharged.
pub(crate) fn check_step(
    before: &[(&'static str, usize)],
    after: &[(&'static str, usize)],
    step_callbacks: &[Callback],
) {
    let growth = growth_bytes(before, after);
    let granted = granted_bytes(step_callbacks);
    assert_eq!(
        growth, granted,
        "buffers grew by {growth} bytes in a step whose callbacks granted {granted} \
         ({step_callbacks:?})"
    );
}

/// One emitted document: id, `phrase_count()` and score at that document.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Hit {
    pub doc: DocId,
    pub count: u32,
    pub score: Score,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Driver {
    Advance,
    /// `seek` to targets drawn from a PRNG with this seed, each past the current document.
    Seek(u64),
    /// `seek_danger` on every document id in order.
    SeekDanger,
}

/// Drives one segment's scorer to its end and returns the documents it emitted. With a budget,
/// every step is checked with `check_step`, and once the handle has latched a refusal the scorer
/// answers `TERMINATED` (`SeekLowerBound(TERMINATED)` for `seek_danger`) and finds nothing more.
pub(crate) fn drive(
    scorer: &mut PhrasePrefixScorer<SegmentPostings>,
    driver: Driver,
    budget: Option<&Budgeted>,
    max_doc: DocId,
) -> Vec<Hit> {
    let refused = || budget.map(|b| b.handle.refused()).unwrap_or(false);
    let callback_count = || budget.map(|b| b.script.callback_count()).unwrap_or(0);
    let mut hits = Vec::new();
    match driver {
        Driver::Advance | Driver::Seek(_) => {
            let mut rng = Rng::new(match driver {
                Driver::Seek(seed) => seed,
                _ => 0,
            });
            let mut doc = scorer.doc();
            if refused() {
                assert_eq!(doc, TERMINATED, "a scorer refused in its constructor is terminated");
            }
            while doc != TERMINATED {
                hits.push(Hit {
                    doc,
                    count: scorer.phrase_count(),
                    score: scorer.score(),
                });
                let before = scorer.position_buffer_capacity_bytes();
                let first = callback_count();
                doc = match driver {
                    Driver::Advance => scorer.advance(),
                    _ => {
                        let target = doc.saturating_add(1 + rng.below(7) as DocId);
                        if target >= max_doc {
                            scorer.seek(TERMINATED)
                        } else {
                            scorer.seek(target)
                        }
                    }
                };
                if let Some(b) = budget {
                    let after = scorer.position_buffer_capacity_bytes();
                    check_step(&before, &after, &b.script.callbacks()[first..]);
                    if b.handle.refused() {
                        assert_eq!(doc, TERMINATED, "the refusing step answers TERMINATED");
                    }
                }
            }
            if refused() {
                assert_eq!(scorer.doc(), TERMINATED);
                assert_eq!(scorer.advance(), TERMINATED);
            }
        }
        Driver::SeekDanger => {
            for target in 0..max_doc {
                let before = scorer.position_buffer_capacity_bytes();
                let first = callback_count();
                let result = scorer.seek_danger(target);
                if let Some(b) = budget {
                    let after = scorer.position_buffer_capacity_bytes();
                    check_step(&before, &after, &b.script.callbacks()[first..]);
                }
                if refused() {
                    // A refused scorer skips no document as found.
                    assert_eq!(result, SeekDangerResult::SeekLowerBound(TERMINATED));
                    continue;
                }
                if result == SeekDangerResult::Found {
                    hits.push(Hit {
                        doc: target,
                        count: scorer.phrase_count(),
                        score: scorer.score(),
                    });
                }
            }
        }
    }
    hits
}

pub(crate) fn weight_of(
    query: &PhrasePrefixQuery,
    searcher: &Searcher,
    scoring: bool,
) -> PhrasePrefixWeight {
    let enable_scoring = if scoring {
        EnableScoring::enabled_from_searcher(searcher)
    } else {
        EnableScoring::disabled_from_searcher(searcher)
    };
    query
        .phrase_prefix_query_weight(enable_scoring)
        .unwrap()
        .expect("the query has leading terms")
}

/// Builds the phrase-prefix scorer of every segment, in segment order.
pub(crate) fn segment_scorers(
    query: &PhrasePrefixQuery,
    searcher: &Searcher,
    scoring: bool,
) -> Vec<crate::Result<Option<PhrasePrefixScorer<SegmentPostings>>>> {
    let weight = weight_of(query, searcher, scoring);
    searcher
        .segment_readers()
        .iter()
        .map(|reader| weight.phrase_scorer(reader, 1.0))
        .collect()
}

/// What a run over every segment emitted, and how far its buffers grew past their initial
/// capacities, summed over the segments it built.
#[derive(Debug)]
pub(crate) struct Run {
    pub hits: Vec<Vec<Hit>>,
    pub grown_bytes: usize,
}

/// Drives every segment of `query` in turn. A segment's scorer is built only when the one before
/// it has ended without a refusal: the caller stops at a latched refusal.
pub(crate) fn run(
    query: &PhrasePrefixQuery,
    searcher: &Searcher,
    scoring: bool,
    driver: Driver,
    budget: Option<&Budgeted>,
) -> Run {
    let weight = weight_of(query, searcher, scoring);
    let mut hits = Vec::new();
    let mut grown_bytes = 0;
    for reader in searcher.segment_readers() {
        if budget.map(|b| b.handle.refused()).unwrap_or(false) {
            break;
        }
        match weight.phrase_scorer(reader, 1.0).unwrap() {
            Some(mut scorer) => {
                hits.push(drive(&mut scorer, driver, budget, reader.max_doc()));
                grown_bytes += grown_past_initial(&scorer.position_buffer_capacity_bytes());
            }
            None => hits.push(Vec::new()),
        }
    }
    if let Some(b) = budget {
        b.assert_latch_matches_script();
    }
    Run { hits, grown_bytes }
}

pub(crate) fn docs(hits: &[Hit]) -> Vec<DocId> {
    hits.iter().map(|hit| hit.doc).collect()
}

/// A small deterministic PRNG (xorshift64*), so the generated corpora need no new dependency.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub(crate) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }

    pub(crate) fn chance(&mut self, per_cent: u64) -> bool {
        self.below(100) < per_cent
    }
}

/// The analyzer of fixture G: the default analysis with `the` dropped, leaving a position gap.
pub(crate) const STOP_TOKENIZER: &str = "s49_stop";

/// A fixture index: `msg` text with positions and a stored value, `tag` a raw string, `key` a
/// raw string `k<global id>` used to delete documents.
pub(crate) struct Fixture {
    pub index: Index,
    pub msg: Field,
    pub tag: Field,
    pub key: Field,
}

impl Fixture {
    pub(crate) fn searcher(&self) -> Searcher {
        self.index.reader().unwrap().searcher()
    }

    pub(crate) fn msg_term(&self, text: &str) -> Term {
        Term::from_field_text(self.msg, text)
    }
}

/// One document: its `msg` text and optional `tag`.
#[derive(Clone, Debug)]
pub(crate) struct DocSpec {
    pub msg: String,
    pub tag: Option<String>,
}

/// Writes `segments` (one commit each, so one segment each, ids counted across segments) and then
/// deletes the documents whose global ids are in `deleted`. `stop_the` selects G's analyzer.
pub(crate) fn build(segments: &[Vec<DocSpec>], deleted: &[u64], stop_the: bool) -> Fixture {
    let tokenizer = if stop_the { STOP_TOKENIZER } else { "default" };
    let mut schema_builder = Schema::builder();
    let msg = schema_builder.add_text_field(
        "msg",
        TextOptions::default()
            .set_indexing_options(
                TextFieldIndexing::default()
                    .set_tokenizer(tokenizer)
                    .set_index_option(IndexRecordOption::WithFreqsAndPositions),
            )
            .set_stored(),
    );
    let tag = schema_builder.add_text_field("tag", STRING);
    let key = schema_builder.add_text_field("key", STRING | STORED);
    let schema = schema_builder.build();
    let index = Index::create_in_ram(schema);
    index.tokenizers().register(
        STOP_TOKENIZER,
        TextAnalyzer::builder(SimpleTokenizer::default())
            .filter(LowerCaser)
            .filter(StopWordFilter::remove(vec!["the".to_string()]))
            .build(),
    );
    let mut writer: IndexWriter = index.writer_for_tests().unwrap();
    let mut id = 0u64;
    for segment in segments {
        for spec in segment {
            let mut doc = crate::TantivyDocument::default();
            doc.add_text(msg, &spec.msg);
            if let Some(t) = &spec.tag {
                doc.add_text(tag, t);
            }
            doc.add_text(key, format!("k{id}"));
            writer.add_document(doc).unwrap();
            id += 1;
        }
        writer.commit().unwrap();
    }
    if !deleted.is_empty() {
        for id in deleted {
            writer.delete_term(Term::from_field_text(key, &format!("k{id}")));
        }
        writer.commit().unwrap();
    }
    Fixture {
        index,
        msg,
        tag,
        key,
    }
}

/// `hot-suffix(T)`: `quick brown` followed by `brown` T − 1 more times.
pub(crate) fn hot_suffix(t: usize) -> String {
    let mut text = String::from("quick brown");
    for _ in 1..t {
        text.push_str(" brown");
    }
    text
}

/// `hot-lead(T)`: `quick` T − 1 times and then `quick brown`.
pub(crate) fn hot_lead(t: usize) -> String {
    let mut text = String::new();
    for _ in 1..t {
        text.push_str("quick ");
    }
    text.push_str("quick brown");
    text
}

/// T of a first hot document.
pub(crate) const HOT_T: usize = 1_000;

/// The fork starts each position buffer with room for 100 positions, so a hot document's growth
/// adds at least (T − 100) four-byte positions; no other document of the fixtures grows a buffer.
pub(crate) const HOT_MIN_BYTES: usize = (HOT_T - 100) * 4;

/// Fixture A's 200 `msg` texts, before hot documents replace some of them.
pub(crate) fn fixture_a_texts() -> Vec<String> {
    (0..200u32)
        .map(|id| {
            match id {
                0 | 63 | 64 | 65 | 199 => "quick brown fox",
                7 => "quick broth",
                100 => "quick bronze",
                3 => "quick red brown",
                5 => "brown quick",
                101 => "quick",
                102 => "brown",
                _ => "lorem ipsum",
            }
            .to_string()
        })
        .collect()
}

/// R_A: the documents `msg:"quick bro"*` selects in fixture A.
pub(crate) const R_A: [DocId; 7] = [0, 7, 63, 64, 65, 100, 199];

/// Fixture A in one segment, with `hot` texts replacing the documents they name, `tag` = `t` on
/// `tagged`, and `deleted` deleted.
pub(crate) fn fixture_a(hot: &[(u32, String)], tagged: &[u32], deleted: &[u64]) -> Fixture {
    let mut texts = fixture_a_texts();
    for (id, text) in hot {
        texts[*id as usize] = text.clone();
    }
    let specs = texts
        .into_iter()
        .enumerate()
        .map(|(id, msg)| DocSpec {
            msg,
            tag: tagged.contains(&(id as u32)).then(|| "t".to_string()),
        })
        .collect::<Vec<_>>();
    build(&[specs], deleted, false)
}

/// `msg:"quick bro"*` over A's three completions, in term order, built from the caller's list.
pub(crate) fn a_query(fixture: &Fixture, budget: Option<&Budgeted>) -> PhrasePrefixQuery {
    let mut query = PhrasePrefixQuery::new_with_completions(
        vec![(0, fixture.msg_term("quick"))],
        (1, fixture.msg_term("bro")),
        vec![
            fixture.msg_term("bronze"),
            fixture.msg_term("broth"),
            fixture.msg_term("brown"),
        ],
    );
    if let Some(budget) = budget {
        query.set_position_budget(budget.handle.clone());
    }
    query
}

/// Fixture G (IQ-045's gap): the analyzer drops `the`; query positions 0, 1 and 3.
pub(crate) fn fixture_g(doc2: &str) -> Fixture {
    let texts = [
        "alpha beta the gamma",
        "alpha beta gamma",
        doc2,
        "alpha beta delta gamma",
    ];
    let specs = texts
        .iter()
        .map(|msg| DocSpec {
            msg: msg.to_string(),
            tag: None,
        })
        .collect::<Vec<_>>();
    build(&[specs], &[], true)
}

/// `msg:"alpha beta the gam"*` on G: `alpha`@0, `beta`@1, completions of `gam` at 3.
pub(crate) fn g_query(fixture: &Fixture, budget: Option<&Budgeted>) -> PhrasePrefixQuery {
    let mut query = PhrasePrefixQuery::new_with_completions(
        vec![(0, fixture.msg_term("alpha")), (1, fixture.msg_term("beta"))],
        (3, fixture.msg_term("gam")),
        vec![fixture.msg_term("gamma"), fixture.msg_term("gamut")],
    );
    if let Some(budget) = budget {
        query.set_position_budget(budget.handle.clone());
    }
    query
}
