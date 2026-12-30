// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! In-place matrix factorization and solve tests.

use numeris::linalg::{
    apply_qh_in_place, back_substitute_lt, cholesky_in_place, copy_r, form_q, forward_substitute,
    lu_in_place, lu_solve, qr_col_pivot_in_place, qr_in_place, LinalgError,
};
use numeris::{Matrix, MatrixMut, MatrixRef};

#[test]
fn factor_and_solve() {
    let mut lu = Matrix::new([[0., 2.], [1., 3.]]);
    let mut perm = [0; 2];
    assert!(!lu_in_place(&mut lu, &mut perm).unwrap());
    let mut x = [0.; 2];
    lu_solve(&lu, &perm, &[4., 7.], &mut x);
    assert_eq!(x, [1., 2.]);

    let mut l = Matrix::new([[4., 2.], [2., 10.]]);
    cholesky_in_place(&mut l).unwrap();
    let mut y = [0.; 2];
    forward_substitute(&l, &[8., 22.], &mut y);
    back_substitute_lt(&l, &y, &mut x);
    assert_eq!(x, [1., 2.]);
    assert_eq!(l[(0, 1)], 2.);
    let mut bad = Matrix::new([[1., 2.], [2., 1.]]);
    assert_eq!(
        cholesky_in_place(&mut bad),
        Err(LinalgError::NotPositiveDefinite)
    );
    assert_eq!(
        lu_in_place(&mut Matrix::<f64, 2, 2>::zeros(), &mut perm),
        Err(LinalgError::Singular)
    );
}

#[test]
fn thin_qr_and_pivoted_qr() {
    let a = Matrix::new([[1.0_f64, 4.], [2., 7.], [1., 3.]]);
    for pivot in [false, true] {
        let mut packed = a;
        let mut tau = [0.; 2];
        let mut p = [0, 1];
        if pivot {
            qr_col_pivot_in_place(&mut packed, &mut tau, &mut p);
            assert_eq!(p, [1, 0]);
        } else {
            qr_in_place(&mut packed, &mut tau).unwrap();
        }
        let mut q = Matrix::new([[f64::NAN; 2]; 3]);
        let mut r = Matrix::new([[f64::NAN; 2]; 2]);
        form_q(&packed, &tau, &mut q);
        copy_r(&packed, &mut r);
        assert!((q.transpose() * q - Matrix::eye()).frobenius_norm() < 1e-13);
        let reconstructed = q * r;
        for j in 0..2 {
            for i in 0..3 {
                assert!((reconstructed[(i, j)] - a[(i, p[j])]).abs() < 1e-13);
            }
        }
        let mut b = [1., 2., 1.];
        apply_qh_in_place(&packed, &tau, &mut b);
        let j = if pivot { 1 } else { 0 };
        assert!((b[0] - r[(0, j)]).abs() < 1e-13);
        assert!((b[1] - r[(1, j)]).abs() < 1e-13);
        assert!(b[2].abs() < 1e-13);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn dynamic_qr_reconstruction() {
    use numeris::DynMatrix;
    let a = DynMatrix::from_fn(81, 17, |i, j| {
        if i == j {
            10.
        } else {
            ((i + j * 3) as f64).sin()
        }
    });
    let mut packed = a.clone();
    let mut tau = [0.; 17];
    qr_in_place(&mut packed, &mut tau).unwrap();
    let mut q = DynMatrix::zeros(81, 17);
    let mut r = DynMatrix::zeros(17, 17);
    form_q(&packed, &tau, &mut q);
    copy_r(&packed, &mut r);
    assert!((&q * r - a).frobenius_norm() < 1e-12);
    assert!((q.transpose() * q - DynMatrix::eye(17)).frobenius_norm() < 1e-13);
}

#[test]
#[should_panic(expected = "tau length")]
fn invalid_workspace() {
    qr_in_place(&mut Matrix::<f64, 3, 2>::zeros(), &mut [0.]).unwrap();
}

#[test]
fn custom_storage_without_split_borrows() {
    struct Columns([[f64; 2]; 2]);
    impl MatrixRef<f64> for Columns {
        fn nrows(&self) -> usize {
            2
        }
        fn ncols(&self) -> usize {
            2
        }
        fn get(&self, i: usize, j: usize) -> &f64 {
            &self.0[j][i]
        }
        fn col_as_slice(&self, j: usize, start: usize) -> &[f64] {
            &self.0[j][start..]
        }
    }
    impl MatrixMut<f64> for Columns {
        fn get_mut(&mut self, i: usize, j: usize) -> &mut f64 {
            &mut self.0[j][i]
        }
        fn col_as_mut_slice(&mut self, j: usize, start: usize) -> &mut [f64] {
            &mut self.0[j][start..]
        }
    }
    let mut m = Columns([[4., 2.], [2., 10.]]);
    cholesky_in_place(&mut m).unwrap();
    assert_eq!(m.0, [[2., 1.], [2., 3.]]);
}

#[cfg(feature = "complex")]
#[test]
fn complex_qh_matches_conjugate_transpose() {
    use numeris::Complex;
    let c = Complex::<f64>::new;
    let mut packed = Matrix::new([[c(1., 2.), c(3., -1.)], [c(-1., 3.), c(4., 2.)]]);
    let mut tau = [c(0., 0.); 2];
    // Both diagonal products equal 10i. Exercise the singular case before
    // perturbing one entry so the two columns are linearly independent.
    let mut singular = packed;
    assert_eq!(
        qr_in_place(&mut singular, &mut tau),
        Err(LinalgError::Singular)
    );
    packed[(1, 1)] += c(1., 0.);
    qr_in_place(&mut packed, &mut tau).unwrap();
    let mut q = Matrix::<_, 2, 2>::zeros();
    form_q(&packed, &tau, &mut q);
    let b = [c(1., -2.), c(0., 3.)];
    let mut result = b;
    apply_qh_in_place(&packed, &tau, &mut result);
    for j in 0..2 {
        let expected = q[(0, j)].conj() * b[0] + q[(1, j)].conj() * b[1];
        assert!((result[j] - expected).norm() < 1e-13);
    }
}
