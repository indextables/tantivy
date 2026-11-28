//! Slice 49 adversarial scenarios at the scorer (H-fork-t), for FORK-21: the phrase-prefix
//! query built from the caller's list of completions, its scorer's offset of the last token, and
//! the position budget of the phrase and phrase-prefix scorers. Scenario IDs are those of the
//! cleanroom's `docs/decisions/slice-49-scenarios.md`; the spec IDs are the cleanroom's. The
//! semantics of the latch, of the charged buffers and of the caller's list follow the
//! coordinator's ruling SCEN-49-COORD (see `test_budget.rs`).

use super::test_budget::*;
use crate::collector::{Count, DocSetCollector};
use crate::docset::{DocSet, SeekDangerResult, TERMINATED};
use crate::query::{
    AllQuery, BooleanQuery, BudgetAnswer, ConstScorer, EnableScoring, Intersection, Occur,
    PhrasePrefixQuery, PhraseQuery, Query, Scorer, TermQuery, VecDocSet,
};
use crate::schema::IndexRecordOption;
use crate::{DocAddress, DocId, Term};

fn all_docs(run: &Run) -> Vec<DocId> {
    run.hits.iter().flat_map(|hits| docs(hits)).collect()
}

/// Everything a boxed query's scorer emits on segment 0, collected to its end; the caller reads
/// the latch afterwards.
fn boxed_run(fixture: &Fixture, query: &dyn Query) -> Vec<DocId> {
    let searcher = fixture.searcher();
    let weight = query
        .weight(EnableScoring::disabled_from_searcher(&searcher))
        .unwrap();
    let mut scorer = weight.scorer(searcher.segment_reader(0), 1.0).unwrap();
    let mut emitted = Vec::new();
    let mut doc = scorer.doc();
    while doc != TERMINATED {
        emitted.push(doc);
        doc = scorer.advance();
    }
    emitted
}

fn tag_query(fixture: &Fixture) -> Box<dyn Query> {
    Box::new(TermQuery::new(
        Term::from_field_text(fixture.tag, "t"),
        IndexRecordOption::Basic,
    ))
}

// --- S49-01 to S49-04: the hot completion on the first, a middle and the last document ---

// @spec FORK-21, CORE-QRY-IQ-043, CORE-SRCH-SCAN-029
#[test]
fn s49_01_first_document_inside_the_constructor() {
    let fixture = fixture_a(&[(0, hot_suffix(HOT_T))], &[], &[]);
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let query = a_query(&fixture, Some(&budget));
    let searcher = fixture.searcher();
    let mut scorers = segment_scorers(&query, &searcher, false);
    // The charge is asked, denied, asked again and granted inside `Weight::scorer`, before any
    // collector exists: the constructor tests document 0.
    assert_eq!(budget.script.callback_count(), 1);
    assert_eq!(budget.script.asks_of_at_least(HOT_MIN_BYTES), 2);
    let mut scorer = scorers.remove(0).unwrap().unwrap();
    assert_eq!(scorer.doc(), 0);
    let hits = drive(&mut scorer, Driver::Advance, Some(&budget), 200);
    assert_eq!(docs(&hits), R_A.to_vec());
    assert_eq!(budget.script.callback_count(), 1, "no document but 0 grows a buffer");
    assert!(!budget.handle.refused(), "the latch is clear after collection");
    assert_eq!(
        grown_past_initial(&scorer.position_buffer_capacity_bytes()),
        budget.script.granted_bytes()
    );
}

// @spec FORK-21, CORE-QRY-IQ-043, CORE-SRCH-SCAN-029
#[test]
fn s49_02_first_document_refusal_stands() {
    let fixture = fixture_a(&[(0, hot_suffix(HOT_T))], &[], &[]);
    for refusal in [Scripted::DenyTwice, Scripted::Refuse] {
        let budget = Budgeted::always(refusal);
        let query = a_query(&fixture, Some(&budget));
        let searcher = fixture.searcher();
        let weight = query
            .weight(EnableScoring::disabled_from_searcher(&searcher))
            .unwrap();
        // `Weight::scorer` returns the latched scorer, not an error.
        let mut scorer = weight.scorer(searcher.segment_reader(0), 1.0).unwrap();
        assert_eq!(budget.script.callback_count(), 1);
        assert_eq!(budget.script.callbacks()[0].answer, BudgetAnswer::Refused);
        // The refusal is on the caller's handle, so an ended scorer is not taken for an empty one.
        assert!(budget.handle.refused());
        assert_eq!(scorer.doc(), TERMINATED);
        assert_eq!(scorer.advance(), TERMINATED);
        assert_eq!(scorer.seek(TERMINATED), TERMINATED);
    }
}

// @spec FORK-21, CORE-QRY-IQ-043, CORE-SRCH-SCAN-029, CORE-QRY-IQ-045
#[test]
fn s49_03_middle_document_mid_block() {
    let fixture = fixture_a(&[(64, hot_suffix(HOT_T))], &[], &[]);
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let query = a_query(&fixture, Some(&budget));
    let searcher = fixture.searcher();
    let mut scorer = segment_scorers(&query, &searcher, false)
        .remove(0)
        .unwrap()
        .unwrap();
    let mut seen = vec![scorer.doc()];
    for _ in 0..3 {
        let before = budget.script.callback_count();
        let doc = scorer.advance();
        seen.push(doc);
        if doc == 64 {
            // The charge fired in the step that accepts 64, and in no earlier one.
            assert_eq!(before, 0);
            assert_eq!(budget.script.callback_count(), 1);
        }
    }
    assert_eq!(seen, vec![0, 7, 63, 64]);
    assert_eq!(budget.script.asks_of_at_least(HOT_MIN_BYTES), 2);
    // The scorer goes on at the same document: next 65, 100, 199.
    assert_eq!(scorer.advance(), 65);
    assert_eq!(scorer.advance(), 100);
    assert_eq!(scorer.advance(), 199);
    assert_eq!(scorer.advance(), TERMINATED);
    assert!(!budget.handle.refused());
}

// @spec FORK-21, CORE-QRY-IQ-043, CORE-SRCH-SCAN-029
#[test]
fn s49_04_last_document() {
    let fixture = fixture_a(&[(199, hot_suffix(HOT_T))], &[], &[]);
    let searcher = fixture.searcher();
    // (a) denied once, then granted: 199 once, then the scorer ends normally.
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let query = a_query(&fixture, Some(&budget));
    let outcome = run(&query, &searcher, false, Driver::Advance, Some(&budget));
    assert_eq!(all_docs(&outcome), R_A.to_vec());
    assert_eq!(budget.script.asks_of_at_least(HOT_MIN_BYTES), 2);
    assert!(!budget.handle.refused());
    assert_eq!(outcome.grown_bytes, budget.script.granted_bytes());
    // (b) denied twice: the six earlier documents were emitted, then the refusing `advance`
    // answered TERMINATED, which only the latch tells apart from exhaustion.
    let budget = Budgeted::always(Scripted::DenyTwice);
    let query = a_query(&fixture, Some(&budget));
    let outcome = run(&query, &searcher, false, Driver::Advance, Some(&budget));
    assert!(budget.handle.refused());
    assert_eq!(all_docs(&outcome), R_A[..6].to_vec());
}

// --- S49-07, S49-08: leading-term buffers ---

// @spec FORK-21, CORE-QRY-IQ-040, CORE-QRY-IQ-043
#[test]
fn s49_07_leading_term_buffer_one_leading_term() {
    let fixture = fixture_a(&[(64, hot_lead(HOT_T))], &[], &[]);
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let query = a_query(&fixture, Some(&budget));
    let searcher = fixture.searcher();
    let mut scorer = segment_scorers(&query, &searcher, false)
        .remove(0)
        .unwrap()
        .unwrap();
    let mut seen = vec![scorer.doc()];
    loop {
        let before = scorer.position_buffer_capacity_bytes();
        let doc = scorer.advance();
        let after = scorer.position_buffer_capacity_bytes();
        if doc == 64 {
            assert_eq!(grown(&before, &after), vec!["leading"]);
        } else {
            assert!(grown(&before, &after).is_empty());
        }
        if doc == TERMINATED {
            break;
        }
        seen.push(doc);
    }
    assert_eq!(seen, R_A.to_vec());
    assert_eq!(budget.script.callback_count(), 1);
    assert_eq!(budget.script.asks_of_at_least(HOT_MIN_BYTES), 2);
    assert!(!budget.handle.refused());
}

// @spec FORK-21, CORE-QRY-IQ-040, CORE-QRY-IQ-043, CORE-QRY-IQ-045
#[test]
fn s49_08_leading_term_buffers_two_leading_terms_with_a_gap() {
    let mut hot_beta = String::from("alpha beta the gamut");
    let mut hot_gamut = hot_beta.clone();
    for _ in 0..HOT_T {
        hot_beta.push_str(" beta");
        hot_gamut.push_str(" gamut");
    }
    for (doc2, expected_buffers) in [
        (hot_beta, &["left", "right"][..]),
        (hot_gamut, &["suffix"][..]),
    ] {
        let fixture = fixture_g(&doc2);
        let budget = Budgeted::always(Scripted::DenyThenGrant);
        let query = g_query(&fixture, Some(&budget));
        let searcher = fixture.searcher();
        let mut scorer = segment_scorers(&query, &searcher, false)
            .remove(0)
            .unwrap()
            .unwrap();
        let mut seen = vec![scorer.doc()];
        loop {
            let before = scorer.position_buffer_capacity_bytes();
            let doc = scorer.advance();
            let after = scorer.position_buffer_capacity_bytes();
            if doc == 2 {
                // `beta` decodes into the left or right buffer, whichever the intersection's
                // cost order gives it.
                let grew = grown(&before, &after);
                assert_eq!(grew.len(), 1);
                assert!(expected_buffers.contains(&grew[0]), "{grew:?}");
            }
            if doc == TERMINATED {
                break;
            }
            seen.push(doc);
        }
        // Document 1 never matches: the completion is tested at offset 2 from `beta`.
        assert_eq!(seen, vec![0, 2, 3]);
        assert_eq!(budget.script.callback_count(), 1);
        assert_eq!(budget.script.asks_of_at_least(HOT_MIN_BYTES), 2);
        assert!(!budget.handle.refused());
    }
}

// --- S49-09: interrupted between completions ---

// @spec FORK-21, CORE-QRY-IQ-043
#[test]
fn s49_09_interrupted_between_completions() {
    // The completions are tested in term order (`bronze`, `broth`, `brown`), so the hot one is
    // `brown`, the third: `bronze` and `broth` have each added one to the count when it is
    // decoded.
    let mut doc5 = String::from("quick bronze quick broth quick brown");
    for _ in 0..HOT_T {
        doc5.push_str(" brown");
    }
    let specs = (0..10)
        .map(|id| DocSpec {
            msg: if id == 5 { doc5.clone() } else { "lorem ipsum".to_string() },
            tag: None,
        })
        .collect::<Vec<_>>();
    let fixture = build(&[specs], &[], false);
    let searcher = fixture.searcher();
    let unbudgeted = run(&a_query(&fixture, None), &searcher, true, Driver::Advance, None);
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let budgeted = run(
        &a_query(&fixture, Some(&budget)),
        &searcher,
        true,
        Driver::Advance,
        Some(&budget),
    );
    assert_eq!(budget.script.callback_count(), 1);
    assert_eq!(budget.script.asks_of_at_least(HOT_MIN_BYTES), 2);
    assert_eq!(docs(&budgeted.hits[0]), vec![5]);
    // A resume that restarted the completion loop without resetting the count would give 5.
    assert_eq!(budgeted.hits[0][0].count, 3);
    assert_eq!(budgeted.hits, unbudgeted.hits);
}

// --- S49-10, S49-11: under AND, NOT and OR ---

// @spec FORK-21, CORE-QRY-IQ-043, CORE-QRY-IQ-044, CORE-SRCH-SCAN-029
#[test]
fn s49_10_under_a_conjunction_seek_danger() {
    let fixture = fixture_a(&[(64, hot_suffix(HOT_T))], &[7, 64, 199], &[]);
    let searcher = fixture.searcher();
    // Directly: `seek_danger(64)` is the step that charges.
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let query = a_query(&fixture, Some(&budget));
    let mut scorer = segment_scorers(&query, &searcher, false)
        .remove(0)
        .unwrap()
        .unwrap();
    assert_eq!(scorer.seek_danger(7), SeekDangerResult::Found);
    assert_eq!(budget.script.callback_count(), 0);
    assert_eq!(scorer.seek_danger(64), SeekDangerResult::Found);
    assert_eq!(budget.script.callback_count(), 1);
    assert_eq!(scorer.seek_danger(199), SeekDangerResult::Found);

    // Directly, refused: `seek_danger(64)` answers SeekLowerBound(TERMINATED), never the
    // SeekLowerBound(65) that would make the refusal a skipped document, and 199 is not found.
    let budget = Budgeted::always(Scripted::DenyTwice);
    let query = a_query(&fixture, Some(&budget));
    let mut scorer = segment_scorers(&query, &searcher, false)
        .remove(0)
        .unwrap()
        .unwrap();
    assert_eq!(scorer.seek_danger(7), SeekDangerResult::Found);
    assert_eq!(
        scorer.seek_danger(64),
        SeekDangerResult::SeekLowerBound(TERMINATED)
    );
    assert!(budget.handle.refused());
    assert_eq!(
        scorer.seek_danger(199),
        SeekDangerResult::SeekLowerBound(TERMINATED)
    );

    // Under `tag:t AND msg:"quick bro"*`, granted after a denial: [7, 64, 199].
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let conjunction = BooleanQuery::new(vec![
        (Occur::Must, tag_query(&fixture)),
        (Occur::Must, Box::new(a_query(&fixture, Some(&budget))) as Box<dyn Query>),
    ]);
    assert_eq!(boxed_run(&fixture, &conjunction), vec![7, 64, 199]);
    assert_eq!(budget.script.asks_of_at_least(HOT_MIN_BYTES), 2);
    assert!(!budget.handle.refused());

    // Refused: the conjunction ends after 7 (never [7, 199]), and the caller reads the latch on
    // its handle although it holds no handle to the clause's scorer.
    let budget = Budgeted::always(Scripted::DenyTwice);
    let conjunction = BooleanQuery::new(vec![
        (Occur::Must, tag_query(&fixture)),
        (Occur::Must, Box::new(a_query(&fixture, Some(&budget))) as Box<dyn Query>),
    ]);
    assert_eq!(boxed_run(&fixture, &conjunction), vec![7]);
    assert!(budget.handle.refused());
}

// @spec FORK-21, CORE-QRY-IQ-043, CORE-QRY-IQ-044, CORE-SRCH-SCAN-029
#[test]
fn s49_11_under_not_and_under_or() {
    // (a) `NOT msg:"quick bro"*`: the scorer is `Exclude`'s exclusion set (`seek_danger`).
    let fixture = fixture_a(&[(64, hot_suffix(HOT_T))], &[], &[]);
    let all_but_r_a: Vec<DocId> = (0..200).filter(|doc| !R_A.contains(doc)).collect();
    let negation = |budget: &Budgeted| {
        BooleanQuery::new(vec![
            (Occur::Must, Box::new(AllQuery) as Box<dyn Query>),
            (Occur::MustNot, Box::new(a_query(&fixture, Some(budget))) as Box<dyn Query>),
        ])
    };
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let emitted = boxed_run(&fixture, &negation(&budget));
    assert_eq!(emitted.len(), 193);
    assert_eq!(emitted, all_but_r_a);
    assert!(!budget.handle.refused());
    // Refused: a terminated exclusion set excludes nothing more, so the exclusion goes on to emit
    // documents of R_A (the 194 that include 64); the latch on the caller's handle is what keeps
    // that from being taken as the answer. Up to 64 the emission is exact.
    let budget = Budgeted::always(Scripted::DenyTwice);
    let emitted = boxed_run(&fixture, &negation(&budget));
    assert!(budget.handle.refused());
    let before_64: Vec<DocId> = emitted.iter().copied().filter(|doc| *doc < 64).collect();
    let expected_before_64: Vec<DocId> =
        all_but_r_a.iter().copied().filter(|doc| *doc < 64).collect();
    assert_eq!(before_64, expected_before_64);

    // (b) `msg:"quick bro"* OR tag:t`, `tag` = `t` on 1 and 150: the union's refill.
    let fixture = fixture_a(&[(64, hot_suffix(HOT_T))], &[1, 150], &[]);
    let mut union_rows: Vec<DocId> = R_A.iter().copied().chain([1, 150]).collect();
    union_rows.sort();
    let disjunction = |budget: &Budgeted| {
        BooleanQuery::new(vec![
            (Occur::Should, Box::new(a_query(&fixture, Some(budget))) as Box<dyn Query>),
            (Occur::Should, tag_query(&fixture)),
        ])
    };
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    assert_eq!(boxed_run(&fixture, &disjunction(&budget)), union_rows);
    assert!(!budget.handle.refused());
    // Refused inside the refill, before the collector has seen a document: the union emits a
    // short set ([1, 150] and what the clause matched before 64), never a document outside the
    // true rows, and the latch is set.
    let budget = Budgeted::always(Scripted::DenyTwice);
    let emitted = boxed_run(&fixture, &disjunction(&budget));
    assert!(budget.handle.refused());
    assert!(emitted.iter().all(|doc| union_rows.contains(doc)), "{emitted:?}");
    assert_ne!(emitted, union_rows);
    assert!(!emitted.contains(&64));
}

// --- S49-34: the scorer with and without a budget; charge before growth ---

struct Corpus {
    fixture: Fixture,
    query_leading: Vec<(usize, &'static str)>,
    prefix_position: usize,
    completions: Vec<String>,
}

fn generated_corpus(seed: u64) -> Corpus {
    let mut rng = Rng::new(seed);
    let num_completions = [0usize, 1, 3, 49, 50, 51, 120][rng.below(7) as usize];
    let two_leading = rng.chance(50);
    let gap = rng.chance(50);
    let segments = if rng.chance(50) { 3 } else { 1 };
    let completions: Vec<String> = (0..num_completions).map(|k| format!("bro{k:03}")).collect();
    let phrase = match (two_leading, gap) {
        (false, false) => "alpha",
        (false, true) => "alpha the",
        (true, false) => "alpha beta",
        (true, true) => "alpha beta the",
    };
    let filler = ["alpha", "beta", "the", "zeta", "omega"];
    let mut hot_docs = Vec::new();
    for _ in 0..rng.below(4) {
        hot_docs.push(rng.below(300) as usize);
    }
    let mut texts = Vec::new();
    for id in 0..300usize {
        let mut words: Vec<String> = Vec::new();
        for _ in 0..rng.below(8) {
            words.push(filler[rng.below(filler.len() as u64) as usize].to_string());
        }
        if !completions.is_empty() && rng.chance(30) {
            let k = rng.below(completions.len() as u64) as usize;
            words.push(format!("{phrase} {}", completions[k]));
        }
        if id < completions.len() {
            // Every completion is a term of the dictionary.
            words.push(completions[id].clone());
        }
        if hot_docs.contains(&id) {
            let tf = [1_000usize, 3_000, 5_000][rng.below(3) as usize];
            let hot_word = if completions.is_empty() || rng.chance(50) {
                if rng.chance(50) {
                    "alpha".to_string()
                } else {
                    "beta".to_string()
                }
            } else {
                completions[rng.below(completions.len() as u64) as usize].clone()
            };
            if let Some(first) = completions.first() {
                words.push(format!("{phrase} {first}"));
            }
            for _ in 0..tf {
                words.push(hot_word.clone());
            }
        }
        texts.push(words.join(" "));
    }
    let per_segment = 300 / segments;
    let segment_specs: Vec<Vec<DocSpec>> = texts
        .chunks(per_segment)
        .map(|chunk| {
            chunk
                .iter()
                .map(|msg| DocSpec {
                    msg: msg.clone(),
                    tag: None,
                })
                .collect()
        })
        .collect();
    let deleted: Vec<u64> = (0..300u64).filter(|_| rng.chance(5)).collect();
    let fixture = build(&segment_specs, &deleted, true);
    let query_leading = if two_leading {
        vec![(0, "alpha"), (1, "beta")]
    } else {
        vec![(0, "alpha")]
    };
    let prefix_position = query_leading.len() + usize::from(gap);
    Corpus {
        fixture,
        query_leading,
        prefix_position,
        completions,
    }
}

impl Corpus {
    fn leading_terms(&self) -> Vec<(usize, Term)> {
        self.query_leading
            .iter()
            .map(|(pos, text)| (*pos, self.fixture.msg_term(text)))
            .collect()
    }

    fn listed(&self, budget: Option<&Budgeted>) -> PhrasePrefixQuery {
        let mut query = PhrasePrefixQuery::new_with_completions(
            self.leading_terms(),
            (self.prefix_position, self.fixture.msg_term("bro")),
            self.completions
                .iter()
                .map(|text| self.fixture.msg_term(text))
                .collect(),
        );
        if let Some(budget) = budget {
            query.set_position_budget(budget.handle.clone());
        }
        query
    }

    /// Today's capped path: the query that walks the prefix range under `max_expansions` 50.
    fn capped(&self) -> PhrasePrefixQuery {
        let mut terms = self.leading_terms();
        terms.push((self.prefix_position, self.fixture.msg_term("bro")));
        PhrasePrefixQuery::new_with_offset(terms)
    }
}

/// The hits of `got`, segment after segment, are the start of `expected`'s.
fn is_prefix(got: &Run, expected: &Run) -> bool {
    let got: Vec<&Hit> = got.hits.iter().flatten().collect();
    let all: Vec<&Hit> = expected.hits.iter().flatten().collect();
    got.len() <= all.len() && got.iter().zip(&all).all(|(a, b)| a == b)
}

// @spec FORK-21
#[test]
fn s49_34_scorer_with_and_without_a_budget_charge_before_growth() {
    for seed in 1..=12u64 {
        let corpus = generated_corpus(seed);
        let searcher = corpus.fixture.searcher();
        for scoring in [false, true] {
            for driver in [Driver::Advance, Driver::Seek(seed), Driver::SeekDanger] {
                // (a) no budget.
                let unbudgeted = run(&corpus.listed(None), &searcher, scoring, driver, None);
                if corpus.completions.len() <= 50 {
                    let capped = run(&corpus.capped(), &searcher, scoring, driver, None);
                    assert_eq!(
                        unbudgeted.hits, capped.hits,
                        "seed {seed}: the list differs from the walk"
                    );
                }
                // (b) a budget that grants everything: the same documents, counts and scores, and
                // the bytes charged over the run equal the growth past the initial capacities.
                let granting = Budgeted::new(ScriptedBudget::granting());
                let granted = run(
                    &corpus.listed(Some(&granting)),
                    &searcher,
                    scoring,
                    driver,
                    Some(&granting),
                );
                assert_eq!(granted.hits, unbudgeted.hits, "seed {seed} {driver:?}: granting");
                assert_eq!(granted.grown_bytes, granting.script.granted_bytes());
                assert!(!granting.handle.refused());
                let callbacks = granting.script.callback_count();
                // (c) callback i denied, then granted on the ask made again inside the call; and
                // every callback of the run denied once and granted on its retry.
                let mut scripts: Vec<std::sync::Arc<ScriptedBudget>> = (0..callbacks)
                    .map(|i| ScriptedBudget::scripted(Scripted::Grant, &[(i, Scripted::DenyThenGrant)]))
                    .collect();
                scripts.push(ScriptedBudget::always(Scripted::DenyThenGrant));
                for script in scripts {
                    let budget = Budgeted::new(script);
                    let outcome = run(
                        &corpus.listed(Some(&budget)),
                        &searcher,
                        scoring,
                        driver,
                        Some(&budget),
                    );
                    assert_eq!(outcome.hits, unbudgeted.hits, "seed {seed} {driver:?}: deny-then-grant");
                    assert!(!budget.handle.refused());
                    assert_eq!(budget.script.callback_count(), callbacks);
                    // A denied ask adds nothing.
                    assert_eq!(budget.script.granted_bytes(), granting.script.granted_bytes());
                    assert_eq!(outcome.grown_bytes, budget.script.granted_bytes());
                }
                // (d) callback i refused: the latch is set, the documents emitted are a prefix of
                // (a)'s, and nothing is emitted after the refusal (checked in `drive`).
                for i in 0..callbacks {
                    let budget = Budgeted::new(ScriptedBudget::scripted(
                        Scripted::Grant,
                        &[(i, Scripted::Refuse)],
                    ));
                    let outcome = run(
                        &corpus.listed(Some(&budget)),
                        &searcher,
                        scoring,
                        driver,
                        Some(&budget),
                    );
                    assert!(budget.handle.refused());
                    assert_eq!(budget.script.callback_count(), i + 1, "no ask after the refusal");
                    assert!(is_prefix(&outcome, &unbudgeted), "seed {seed} {driver:?}: refuse at {i}");
                    assert_eq!(outcome.grown_bytes, budget.script.granted_bytes());
                }
            }
            // `seek_danger` under an `Intersection`: equals (a) on the even documents.
            let reference = run(&corpus.listed(None), &searcher, scoring, Driver::Advance, None);
            for (ord, reader) in searcher.segment_readers().iter().enumerate() {
                let evens: Vec<DocId> = (0..reader.max_doc()).filter(|d| d % 2 == 0).collect();
                let expected: Vec<DocId> = reference.hits[ord]
                    .iter()
                    .map(|hit| hit.doc)
                    .filter(|d| d % 2 == 0)
                    .collect();
                let budget = Budgeted::always(Scripted::DenyThenGrant);
                let weight = weight_of(&corpus.listed(Some(&budget)), &searcher, scoring);
                let Some(scorer) = weight.phrase_scorer(reader, 1.0).unwrap() else {
                    assert!(expected.is_empty());
                    continue;
                };
                let filter = ConstScorer::new(VecDocSet::from(evens), 1.0);
                let mut intersection = Intersection::new(
                    vec![
                        Box::new(filter) as Box<dyn Scorer>,
                        Box::new(scorer) as Box<dyn Scorer>,
                    ],
                    reader.max_doc(),
                );
                let mut got = Vec::new();
                let mut doc = intersection.doc();
                while doc != TERMINATED {
                    got.push(doc);
                    doc = intersection.advance();
                }
                assert_eq!(got, expected, "seed {seed}: intersection");
                assert!(!budget.handle.refused());
            }
        }
    }
}

/// A plain phrase scorer's documents and buffer growth, step by step, under `budget`.
fn plain_phrase_run(
    fixture: &Fixture,
    terms: &[Term],
    slop: u32,
    budget: Option<&Budgeted>,
) -> (Vec<DocId>, usize) {
    let searcher = fixture.searcher();
    let mut query = PhraseQuery::new(terms.to_vec());
    query.set_slop(slop);
    if let Some(budget) = budget {
        query.set_position_budget(budget.handle.clone());
    }
    let weight = query
        .phrase_weight(EnableScoring::disabled_from_searcher(&searcher))
        .unwrap();
    let mut scorer = weight
        .phrase_scorer(searcher.segment_reader(0), 1.0)
        .unwrap()
        .unwrap();
    let mut docs = Vec::new();
    while scorer.doc() != TERMINATED {
        docs.push(scorer.doc());
        let before = scorer.position_buffer_capacity_bytes();
        let first = budget.map(|b| b.script.callback_count()).unwrap_or(0);
        scorer.advance();
        if let Some(b) = budget {
            let after = scorer.position_buffer_capacity_bytes();
            check_step(&before, &after, &b.script.callbacks()[first..]);
        }
    }
    (docs, grown_past_initial(&scorer.position_buffer_capacity_bytes()))
}

// @spec FORK-21
#[test]
fn s49_34_plain_phrase_scorer_charges_before_growth() {
    // The fork's API accepts a budget on a plain phrase query too (the core gives it none).
    // Without slop: the left and right buffers.
    let mut hot = String::from("quick brown");
    for _ in 0..HOT_T {
        hot.push_str(" quick");
    }
    let fixture = fixture_a(&[(64, hot)], &[], &[]);
    let terms = vec![fixture.msg_term("quick"), fixture.msg_term("brown")];
    let (unbudgeted, _) = plain_phrase_run(&fixture, &terms, 0, None);
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let (budgeted, grown_bytes) = plain_phrase_run(&fixture, &terms, 0, Some(&budget));
    assert_eq!(budgeted, unbudgeted);
    assert_eq!(budget.script.callback_count(), 1);
    assert_eq!(grown_bytes, budget.script.granted_bytes());

    // With slop over three terms: the slop buffers `left_slops`, `slops_buffer` and
    // `positions_buffer` grow too, and every growth past their initial capacity is charged.
    let mut hot3 = String::from("quick red brown");
    for _ in 0..HOT_T {
        hot3.push_str(" quick red brown");
    }
    let fixture = fixture_a(&[(64, hot3)], &[], &[]);
    let terms = vec![
        fixture.msg_term("quick"),
        fixture.msg_term("red"),
        fixture.msg_term("brown"),
    ];
    let (unbudgeted, _) = plain_phrase_run(&fixture, &terms, 1, None);
    let budget = Budgeted::always(Scripted::DenyThenGrant);
    let (budgeted, grown_bytes) = plain_phrase_run(&fixture, &terms, 1, Some(&budget));
    assert_eq!(budgeted, unbudgeted);
    assert!(budgeted.contains(&64));
    assert!(budget.script.callback_count() >= 2);
    assert_eq!(grown_bytes, budget.script.granted_bytes());
    // Refused at the first callback: the latch is set and 64 is not emitted.
    let budget = Budgeted::new(ScriptedBudget::scripted(Scripted::Grant, &[(0, Scripted::Refuse)]));
    let (refused_docs, grown_bytes) = plain_phrase_run(&fixture, &terms, 1, Some(&budget));
    assert!(budget.handle.refused());
    assert!(unbudgeted.starts_with(&refused_docs));
    assert!(!refused_docs.contains(&64));
    assert_eq!(grown_bytes, budget.script.granted_bytes());
}

// --- S49-36: the list is the caller's; nothing walks again ---

fn eighty_completions(segments: usize) -> Fixture {
    let specs: Vec<DocSpec> = (0..80)
        .map(|k| DocSpec {
            msg: format!("quick bro{k:02}"),
            tag: None,
        })
        .collect();
    let chunks: Vec<Vec<DocSpec>> = specs.chunks(80 / segments).map(|c| c.to_vec()).collect();
    build(&chunks, &[], false)
}

fn listed(fixture: &Fixture, completions: &[String]) -> PhrasePrefixQuery {
    PhrasePrefixQuery::new_with_completions(
        vec![(0, fixture.msg_term("quick"))],
        (1, fixture.msg_term("bro")),
        completions.iter().map(|c| fixture.msg_term(c)).collect(),
    )
}

fn matched(fixture: &Fixture, query: &dyn Query) -> Vec<DocAddress> {
    let mut docs: Vec<DocAddress> = fixture
        .searcher()
        .search(query, &DocSetCollector)
        .unwrap()
        .into_iter()
        .collect();
    docs.sort();
    docs
}

// @spec FORK-21, CORE-QRY-IQ-040
#[test]
fn s49_36_the_list_is_the_callers_nothing_walks_again() {
    let names: Vec<String> = (0..80).map(|k| format!("bro{k:02}")).collect();
    let fixture = eighty_completions(1);
    // (a) all 80 match, and no `max_expansions` applies to a list.
    let mut all = listed(&fixture, &names);
    all.set_max_expansions(10);
    assert_eq!(fixture.searcher().search(&all, &Count).unwrap(), 80);
    // The query matches only through the list: a term left out of it matches nothing, which a
    // query walking the dictionary would have found.
    let without_40: Vec<String> = names.iter().filter(|n| *n != "bro40").cloned().collect();
    let docs = matched(&fixture, &listed(&fixture, &without_40));
    assert_eq!(docs.len(), 79);
    assert!(!docs.contains(&DocAddress::new(0, 40)));
    // (b) the empty list matches nothing.
    assert_eq!(fixture.searcher().search(&listed(&fixture, &[]), &Count).unwrap(), 0);
    // (c) a term one of two segments lacks is skipped without error.
    let two = eighty_completions(2);
    assert_eq!(two.searcher().segment_readers().len(), 2);
    let both = vec!["bro05".to_string(), "bro70".to_string()];
    assert_eq!(
        matched(&two, &listed(&two, &both)),
        vec![DocAddress::new(0, 5), DocAddress::new(1, 30)]
    );
    // (d) 51 terms of which only the 51st matches: the document is returned (the capped walk
    // stops at 50 terms and misses it).
    let mut specs: Vec<DocSpec> = (0..50)
        .map(|k| DocSpec {
            msg: format!("lorem bro{k:02}"),
            tag: None,
        })
        .collect();
    specs.push(DocSpec {
        msg: "quick bro50".to_string(),
        tag: None,
    });
    let fifty_one = build(&[specs], &[], false);
    let names_51: Vec<String> = (0..51).map(|k| format!("bro{k:02}")).collect();
    assert_eq!(
        matched(&fifty_one, &listed(&fifty_one, &names_51)),
        vec![DocAddress::new(0, 50)]
    );
    let capped = PhrasePrefixQuery::new(vec![
        fifty_one.msg_term("quick"),
        fifty_one.msg_term("bro"),
    ]);
    assert_eq!(fifty_one.searcher().search(&capped, &Count).unwrap(), 0);
    // Not observable without a storage hook here: that no term stream is opened on the
    // dictionary and that the empty list reads no postings (the core's H-capped request
    // equality covers it).
}

// @spec FORK-21, CORE-QRY-IQ-040
#[test]
fn s49_36_the_query_normalizes_the_callers_list() {
    // The query sorts the caller's list and removes its duplicates: an unsorted list holding a
    // term twice matches what the sorted, deduplicated list matches, and the duplicated term is
    // counted once in `phrase_count`.
    let mut texts: Vec<String> = (0..10).map(|_| "lorem ipsum".to_string()).collect();
    texts[2] = "quick brown".to_string();
    texts[4] = "quick broth quick brown".to_string();
    texts[6] = "quick bronze".to_string();
    let specs: Vec<DocSpec> = texts
        .into_iter()
        .map(|msg| DocSpec { msg, tag: None })
        .collect();
    let fixture = build(&[specs], &[], false);
    let searcher = fixture.searcher();
    let sorted = ["bronze", "broth", "brown"].map(String::from);
    let messy = ["brown", "bronze", "brown", "broth", "bronze"].map(String::from);
    let reference = run(&listed(&fixture, &sorted), &searcher, true, Driver::Advance, None);
    let normalized = run(&listed(&fixture, &messy), &searcher, true, Driver::Advance, None);
    assert_eq!(docs(&reference.hits[0]), vec![2, 4, 6]);
    assert_eq!(normalized.hits, reference.hits);
    assert_eq!(normalized.hits[0][0].count, 1, "a duplicated `brown` is counted once");
    assert_eq!(normalized.hits[0][1].count, 2);
}
