// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Measure data exchange separately from factorization.
//!
//! # Usage
//!
//! ```text
//! cargo bench -p numeris-bench --bench interop --features numeris/nalgebra-034
//! ```

use criterion::{criterion_group, criterion_main, BatchSize, Criterion};
use nalgebra::DMatrix;
use numeris::linalg::{cholesky_in_place, copy_r, form_q, lu_in_place, lu_solve, qr_in_place};
use numeris::{DynMatrix, NalgebraView034};
use std::hint::black_box;

fn storage(c: &mut Criterion) {
    for n in [64, 512] {
        let a = DynMatrix::from_fn(n, n, |i, j| (i + n * j) as f64);
        assert_eq!(a.as_nalgebra().as_ptr(), a.as_slice().as_ptr());
        let owned = a.clone();
        let ptr = owned.as_slice().as_ptr();
        let transferred = DMatrix::from(owned);
        assert_eq!(transferred.as_ptr(), ptr);
        assert_eq!(DynMatrix::from(transferred).as_slice().as_ptr(), ptr);

        let mut g = c.benchmark_group(format!("storage_{n}"));
        g.bench_function("view", |b| b.iter(|| black_box(&a).as_nalgebra()));
        // Reuse the same buffer, crossing a black-box boundary in each direction.
        // Returning to the starting type avoids timing setup clones or frees.
        g.bench_function("roundtrip", |b| {
            let mut data = Some(a.clone());
            b.iter(|| {
                let na = DMatrix::from(black_box(data.take().unwrap()));
                data = Some(DynMatrix::from(black_box(na)));
            });
        });
        g.bench_function("copy", |b| b.iter(|| DMatrix::from(black_box(&a))));
    }
}

fn factors(c: &mut Criterion) {
    let n = 64;
    // Symmetric and strictly diagonally dominant with positive diagonal.
    let a = DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            n as f64
        } else {
            ((i * j + i + j) % 17) as f64 / 17.0
        }
    });
    let mut tau = vec![0.0; n];
    let mut perm = vec![0; n];

    // Validate the factors on the same nalgebra storage outside the timed loop.
    let mut check = a.clone();
    cholesky_in_place(&mut check).unwrap();
    let l = check.lower_triangle();
    assert!((&l * l.transpose() - &a).norm() < 1e-10);
    check.copy_from(&a);
    lu_in_place(&mut check, &mut perm).unwrap();
    let rhs = nalgebra::DVector::from_element(n, 1.0);
    let mut x = nalgebra::DVector::zeros(n);
    lu_solve(&check, &perm, rhs.as_slice(), x.as_mut_slice());
    assert!((&a * x - rhs).norm() < 1e-10);
    check.copy_from(&a);
    qr_in_place(&mut check, &mut tau).unwrap();
    let mut q = DMatrix::zeros(n, n);
    let mut r = DMatrix::zeros(n, n);
    form_q(&check, &tau, &mut q);
    copy_r(&check, &mut r);
    assert!((&q * r - &a).norm() < 1e-10);
    assert!((q.transpose() * q - DMatrix::identity(n, n)).norm() < 1e-10);

    // Both routines receive an owned, freshly cloned input. Criterion excludes
    // input setup and destruction of the returned factors from timing.
    let mut g = c.benchmark_group("nalgebra_64");
    macro_rules! pair {
        ($name:literal, $numeris:expr, $native:expr) => {
            g.bench_function(concat!($name, "/numeris"), |b| {
                b.iter_batched(|| a.clone(), $numeris, BatchSize::PerIteration)
            });
            g.bench_function(concat!($name, "/nalgebra"), |b| {
                b.iter_batched(|| a.clone(), $native, BatchSize::PerIteration)
            });
        };
    }
    pair!(
        "cholesky",
        |mut input| {
            cholesky_in_place(&mut input).unwrap();
            input
        },
        |input| input.cholesky().unwrap()
    );
    pair!(
        "lu",
        |mut input| {
            lu_in_place(&mut input, &mut perm).unwrap();
            black_box(&perm);
            input
        },
        |input| input.lu()
    );
    pair!(
        "qr",
        |mut input| {
            qr_in_place(&mut input, &mut tau).unwrap();
            black_box(&tau);
            input
        },
        |input| input.qr()
    );
}

criterion_group!(benches, storage, factors);
criterion_main!(benches);
