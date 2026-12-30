// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Finite-difference Jacobian: parallel (`rayon`) vs. sequential.
//!
//! The `par` feature enables the separate parallel API. Both variants call
//! the same synthetic residual with the same input in one executable.
//!
//! # Usage
//!
//! `cargo bench -p numeris-bench --bench fd_jacobian`
//!
//! The crossover is governed by two knobs: `n` (number of columns / fan-out) and
//! the per-evaluation cost of `f`. Parallelism wins once `n * cost(f)` exceeds
//! thread-dispatch overhead — large `n` and/or an expensive `f`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
#[cfg(feature = "par")]
use numeris::optim::finite_difference_jacobian_dyn_par;
use numeris::DynVector;

/// Synthetic residual `f: R^n -> R^n` with a tunable per-element cost.
///
/// `work` extra transcendental ops per output element simulate an expensive
/// evaluation (an ODE step, a measurement model, etc.) — the regime where
/// parallelizing the columns actually pays.
fn make_f(work: usize) -> impl Fn(&DynVector<f64>) -> DynVector<f64> + Sync + Send {
    move |x: &DynVector<f64>| {
        let n = x.len();
        let mut out = DynVector::zeros(n);
        for i in 0..n {
            let mut v = x[i] * x[i];
            for _ in 0..work {
                v = (v + 1.0).sqrt().ln_1p();
            }
            out[i] = v;
        }
        out
    }
}

fn bench(c: &mut Criterion) {
    // (dimension, per-eval work) pairs spanning the crossover.
    let cases = [(4usize, 0usize), (16, 4), (64, 4), (256, 8)];

    let mut group = c.benchmark_group("fd_jacobian");
    for (n, work) in cases {
        let x = DynVector::from_slice(&(0..n).map(|k| 0.5 + k as f64).collect::<Vec<_>>());
        group.throughput(Throughput::Elements(n as u64));
        let label = format!("n{n}_w{work}");

        group.bench_with_input(BenchmarkId::new("seq", &label), &x, |b, x| {
            let f = make_f(work);
            b.iter(|| std::hint::black_box(numeris::optim::finite_difference_jacobian_dyn(&f, x)));
        });

        // The parallel variant only exists when numeris's `rayon` feature is on
        // (selected via this bench crate's `par` feature).
        #[cfg(feature = "par")]
        group.bench_with_input(BenchmarkId::new("par", &label), &x, |b, x| {
            let f = make_f(work);
            b.iter(|| std::hint::black_box(finite_difference_jacobian_dyn_par(&f, x)));
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
