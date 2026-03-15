use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use signature_core::path::{Path, add_time_channel, lead_lag_transform};
use signature_core::signature::{compute_signature, SignatureConfig};
use signature_core::log_signature::compute_log_signature;

fn random_path(n_steps: usize, dim: usize) -> Path {
    let data = Array2::from_shape_fn((n_steps, dim), |(i, j)| {
        // Simple pseudo-random walk
        let seed = (i * 31 + j * 97) as f64;
        (seed * 0.1).sin() * 0.01
    });
    // Cumsum to make it a random walk
    let mut walk = Array2::zeros((n_steps, dim));
    for j in 0..dim {
        walk[[0, j]] = data[[0, j]];
        for i in 1..n_steps {
            walk[[i, j]] = walk[[i - 1, j]] + data[[i, j]];
        }
    }
    Path::new(walk).unwrap()
}

fn bench_signature_depth(c: &mut Criterion) {
    let path = random_path(100, 3);
    let mut group = c.benchmark_group("signature_depth");

    for depth in [2, 3, 4, 5] {
        let config = SignatureConfig {
            depth,
            parallel: false,
            ..Default::default()
        };
        group.bench_with_input(
            BenchmarkId::new("sequential", depth),
            &depth,
            |b, _| {
                b.iter(|| compute_signature(black_box(&path), &config))
            },
        );
    }
    group.finish();
}

fn bench_signature_length(c: &mut Criterion) {
    let config = SignatureConfig {
        depth: 4,
        parallel: false,
        ..Default::default()
    };
    let mut group = c.benchmark_group("signature_path_length");

    for n in [50, 100, 500, 1000] {
        let path = random_path(n, 2);
        group.bench_with_input(
            BenchmarkId::new("dim2_depth4", n),
            &n,
            |b, _| {
                b.iter(|| compute_signature(black_box(&path), &config))
            },
        );
    }
    group.finish();
}

fn bench_parallel_vs_sequential(c: &mut Criterion) {
    let path = random_path(10000, 2);
    let mut group = c.benchmark_group("parallel_vs_sequential");

    let seq_config = SignatureConfig {
        depth: 4,
        parallel: false,
        ..Default::default()
    };
    let par_config = SignatureConfig {
        depth: 4,
        parallel: true,
        chunk_size: 128,
    };

    group.bench_function("sequential_10k", |b| {
        b.iter(|| compute_signature(black_box(&path), &seq_config))
    });
    group.bench_function("parallel_10k", |b| {
        b.iter(|| compute_signature(black_box(&path), &par_config))
    });
    group.finish();
}

fn bench_augmentations(c: &mut Criterion) {
    let path = random_path(200, 3);
    let mut group = c.benchmark_group("augmentations");

    group.bench_function("add_time", |b| {
        b.iter(|| add_time_channel(black_box(&path)))
    });
    group.bench_function("lead_lag", |b| {
        b.iter(|| lead_lag_transform(black_box(&path)))
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_signature_depth,
    bench_signature_length,
    bench_parallel_vs_sequential,
    bench_augmentations,
);
criterion_main!(benches);
