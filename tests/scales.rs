// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Uniform changes of units must not alter rank, solutions or Schur blocks.

#[cfg(feature = "alloc")]
use numeris::{DynMatrix, DynVector};
use numeris::{Matrix, Vector};

#[test]
fn solve_and_detect_singularity_across_scales() {
    for scale in [1e-310_f64, 1e-200, 1e-20, 1e-9, 1e200] {
        let a = Matrix::new([[1., 2.], [3., 1.]]) * scale;
        let b = Vector::from_array([-3., 1.]) * scale;
        let singular = Matrix::new([[1., 2.], [2., 4.]]) * scale;
        let check = |x: &[f64]| {
            assert!((x[0] - 1.).abs() < 1e-11);
            assert!((x[1] + 2.).abs() < 1e-11);
        };
        check(a.lu().unwrap().solve(&b).as_slice());
        check(a.qr().unwrap().solve(&b).as_slice());
        assert!(singular.lu().is_err());
        assert!(singular.qr().is_err());
        #[cfg(feature = "alloc")]
        {
            let a = DynMatrix::from(a);
            let b = DynVector::from_slice(b.as_slice());
            check(a.lu().unwrap().solve(&b).as_slice());
            check(a.qr().unwrap().solve(&b).as_slice());
            assert!(DynMatrix::from(singular).lu().is_err());
            assert!(DynMatrix::from(singular).qr().is_err());
        }
    }
}

#[test]
fn pivoted_qr_preserves_scaled_columns() {
    for scale in [1e-30_f32, 1e-4, 1e30] {
        let a = Matrix::new([[0., -2.], [1., 0.]]) * scale;
        let check = |qr: &[f32], perm: &[usize]| {
            for j in 0..2 {
                for i in 0..2 {
                    assert!(((qr[2 * j + i] - a[(i, perm[j])]) / scale).abs() < 1e-5);
                }
            }
        };
        let qr = a.qr().unwrap();
        check((qr.q() * qr.r()).as_slice(), &[0, 1]);
        let p = a.qr_col_pivot();
        assert_eq!(p.rank(scale * 1e-5), 2);
        check((p.q() * p.r()).as_slice(), p.permutation());
        #[cfg(feature = "alloc")]
        {
            let p = DynMatrix::from(a).qr_col_pivot();
            assert_eq!(p.rank(scale * 1e-5), 2);
            check((&p.q() * &p.r()).as_slice(), p.permutation());
        }
    }
}

#[test]
fn scaled_schur_pairs_and_francis_shifts() {
    for scale in [1e-200_f64, 1e-9, 1e200] {
        let rotation = Matrix::new([[0., -1.], [1., 0.]]) * scale;
        let check = |re: &[f64], im: &[f64]| {
            assert!(re.iter().all(|r| (r / scale).abs() < 1e-12));
            assert!((im[0] / scale - 1.).abs() < 1e-12);
            assert!((im[1] / scale + 1.).abs() < 1e-12);
        };
        let (re, im) = rotation.eigenvalues().unwrap();
        check(&re, &im);
        #[cfg(feature = "alloc")]
        {
            let (re, im) = DynMatrix::from(rotation).eigenvalues().unwrap();
            check(&re, &im);
        }

        // Companion matrix of (x-1)(x-2)(x-3).
        let a = Matrix::new([[0., 0., 6.], [1., 0., -11.], [0., 1., 6.]]) * scale;
        let (mut re, im) = a.eigenvalues().unwrap();
        re.sort_by(f64::total_cmp);
        for i in 0..3 {
            assert!((re[i] / scale - (i + 1) as f64).abs() < 1e-10);
            assert!((im[i] / scale).abs() < 1e-10);
        }
    }
}

#[cfg(feature = "complex")]
#[test]
fn complex_solutions_survive_extreme_scales() {
    use numeris::Complex;
    for s in [1e-200_f64, 1e200] {
        let i = Complex::new(0., s);
        let r = Complex::new(s, 0.);
        let a = Matrix::new([[i, r], [r, i]]);
        let b = Vector::from_array([i + r, r + i]);
        for x in [a.lu().unwrap().solve(&b), a.qr().unwrap().solve(&b)] {
            for v in x.as_slice() {
                assert!((*v - Complex::new(1., 0.)).norm() < 1e-12);
            }
        }
    }
}
