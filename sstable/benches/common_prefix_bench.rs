//! `common_prefix_len`: the original byte-at-a-time loop against the word-at-a-time version,
//! on its own and through the sstable write path (`Writer::insert_key`, once per key).

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tantivy_sstable::{Dictionary, MonotonicU64SSTable};

#[allow(dead_code)]
#[path = "../src/common_prefix.rs"]
mod common_prefix;

use common_prefix::{common_prefix_len, common_prefix_len_scalar};

/// `count` pairs whose common prefix is exactly `prefix_len` bytes, followed by `tail` random
/// bytes each.
fn pairs_with_prefix(rng: &mut StdRng, count: usize, prefix_len: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..count)
        .map(|_| {
            let prefix: Vec<u8> = (0..prefix_len).map(|_| rng.random()).collect();
            let mut left = prefix.clone();
            let mut right = prefix;
            let a: u8 = rng.random();
            left.push(a);
            right.push(a.wrapping_add(1 + rng.random_range(0..255u8)));
            let tail = rng.random_range(0..8);
            left.extend((0..tail).map(|_| rng.random::<u8>()));
            right.extend((0..tail).map(|_| rng.random::<u8>()));
            (left, right)
        })
        .collect()
}

/// Sorted, deduplicated term-like keys: words from a small alphabet with a long-tailed length.
fn sorted_terms(rng: &mut StdRng, count: usize) -> Vec<Vec<u8>> {
    let mut keys: Vec<Vec<u8>> = (0..count)
        .map(|_| {
            let len = match rng.random_range(0..10) {
                0 => rng.random_range(16..64),
                _ => rng.random_range(3..14),
            };
            (0..len)
                .map(|_| b"etaoinshrdlucmfw"[rng.random_range(0..16)])
                .collect()
        })
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

/// Sorted keys sharing long prefixes (paths / URLs / ids), the case word-at-a-time is for.
fn sorted_paths(rng: &mut StdRng, count: usize) -> Vec<Vec<u8>> {
    let mut keys: Vec<Vec<u8>> = (0..count)
        .map(|_| {
            format!(
                "https://www.example.com/{}/{}/item-{:08}",
                ["docs", "blog", "products", "support"][rng.random_range(0..4)],
                rng.random_range(0..50),
                rng.random_range(0..100_000_000u32)
            )
            .into_bytes()
        })
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

fn bench_pairs(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(7);
    let mut group = c.benchmark_group("common_prefix_len");
    for prefix_len in [0usize, 3, 7, 12, 24, 48, 128] {
        let pairs = pairs_with_prefix(&mut rng, 1024, prefix_len);
        group.throughput(Throughput::Elements(pairs.len() as u64));
        group.bench_function(format!("scalar/prefix_{prefix_len}"), |b| {
            b.iter(|| {
                pairs
                    .iter()
                    .map(|(l, r)| common_prefix_len_scalar(black_box(l), black_box(r)))
                    .sum::<usize>()
            })
        });
        group.bench_function(format!("word/prefix_{prefix_len}"), |b| {
            b.iter(|| {
                pairs
                    .iter()
                    .map(|(l, r)| common_prefix_len(black_box(l), black_box(r)))
                    .sum::<usize>()
            })
        });
    }
    for (name, keys) in [
        ("terms", sorted_terms(&mut rng, 100_000)),
        ("paths", sorted_paths(&mut rng, 100_000)),
    ] {
        group.throughput(Throughput::Elements(keys.len() as u64 - 1));
        group.bench_function(format!("scalar/consecutive_{name}"), |b| {
            b.iter(|| {
                keys.windows(2)
                    .map(|w| common_prefix_len_scalar(black_box(&w[0]), black_box(&w[1])))
                    .sum::<usize>()
            })
        });
        group.bench_function(format!("word/consecutive_{name}"), |b| {
            b.iter(|| {
                keys.windows(2)
                    .map(|w| common_prefix_len(black_box(&w[0]), black_box(&w[1])))
                    .sum::<usize>()
            })
        });
    }
    group.finish();
}

/// End to end: building a dictionary (the term dictionary write and merge path). Compare this
/// group across builds (before/after), not within one run.
fn bench_write(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(11);
    let mut group = c.benchmark_group("sstable_write");
    for (name, keys) in [
        ("terms", sorted_terms(&mut rng, 100_000)),
        ("paths", sorted_paths(&mut rng, 100_000)),
    ] {
        group.throughput(Throughput::Elements(keys.len() as u64));
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut builder =
                    Dictionary::<MonotonicU64SSTable>::builder(Vec::with_capacity(1 << 22))
                        .unwrap();
                for (ord, key) in keys.iter().enumerate() {
                    builder.insert(key, &(ord as u64)).unwrap();
                }
                builder.finish().unwrap().len()
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_pairs, bench_write);
criterion_main!(benches);
