// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Matrix factorizations and allocation-free in-place solvers.
//!
//! [`lu_in_place`] and [`cholesky_in_place`] overwrite square inputs.
//! [`qr_in_place`] and [`qr_col_pivot_in_place`] accept tall or square inputs.
//! Use [`form_q`] and [`copy_r`] to unpack either QR factorization.
//!
//! ```
//! use numeris::{Matrix, linalg::{lu_in_place, lu_solve}};
//! let mut a = Matrix::new([[0.0_f64, 2.0], [1.0, 3.0]]);
//! let mut perm = [0; 2];
//! lu_in_place(&mut a, &mut perm).unwrap();
//! let mut x = [0.0; 2];
//! lu_solve(&a, &perm, &[4.0, 7.0], &mut x);
//! assert_eq!(x, [1.0, 2.0]);
//! ```

pub(crate) mod cholesky;
pub(crate) mod expm;
pub(crate) mod hessenberg;
pub(crate) mod lu;
pub(crate) mod qr;
pub(crate) mod schur;
pub(crate) mod svd;
pub(crate) mod symmetric_eigen;

pub use cholesky::{
    back_substitute_lt, cholesky_in_place, cholesky_rank1_downdate, cholesky_rank1_update,
    forward_substitute, CholeskyDecomposition,
};
pub use expm::expm;
pub use lu::{lu_in_place, lu_solve, LuDecomposition};
pub use qr::{
    apply_qh_inplace as apply_qh_in_place, copy_r, form_q, qr_col_pivot_in_place, qr_in_place,
    QrDecomposition, QrPivotDecomposition,
};
pub use schur::SchurDecomposition;
pub use svd::SvdDecomposition;
pub use symmetric_eigen::SymmetricEigen;

use crate::traits::{LinalgScalar, MatrixMut, MatrixRef};
use num_traits::{Float, One, Zero};

/// Reference magnitude for relative pivot tests and scaling.
pub(crate) fn max_abs<T: LinalgScalar>(a: &impl MatrixRef<T>) -> T::Real {
    let mut scale = T::Real::zero();
    for j in 0..a.ncols() {
        for &x in a.col_as_slice(j, 0) {
            scale = scale.max(x.modulus());
        }
    }
    scale
}

/// Bring a nonzero matrix to unit scale before forming products or squares.
/// Split the scale when its reciprocal would overflow (subnormal inputs).
pub(crate) fn normalize_matrix<T: LinalgScalar>(a: &mut impl MatrixMut<T>) -> T::Real {
    let scale = max_abs(a);
    if scale.is_zero() || scale == T::Real::one() {
        return T::Real::one();
    }
    let inv = scale.recip();
    for j in 0..a.ncols() {
        let col = a.col_as_mut_slice(j, 0);
        if inv.is_finite() {
            crate::simd::scale_in_place_dispatch(col, T::from_real(inv));
        } else {
            let factor = T::from_real(scale.sqrt().recip());
            for x in col {
                *x = *x * factor * factor;
            }
        }
    }
    scale
}

/// Complex division forms the squared modulus of the denominator. If that
/// square is outside the normal range, bring the denominator near unity
/// while applying the same scaling to the numerator. Real division needs
/// no such adjustment and the type test folds away at monomorphization.
#[inline]
pub(crate) fn divide<T: LinalgScalar>(a: T, b: T) -> T {
    if core::any::TypeId::of::<T>() != core::any::TypeId::of::<T::Real>() {
        let magnitude = b.modulus();
        if !(magnitude * magnitude).is_normal() && magnitude > T::Real::zero() {
            let factor = T::from_real(magnitude.sqrt().recip());
            return (a * factor * factor) / (b * factor * factor);
        }
    }
    a / b
}

/// Restore the scale of the upper factor only. The packed reflectors
/// below the diagonal are dimensionless.
pub(crate) fn restore_upper<T: LinalgScalar>(a: &mut impl MatrixMut<T>, scale: T::Real) {
    if scale != T::Real::one() {
        for j in 0..a.ncols() {
            crate::simd::scale_in_place_dispatch(
                &mut a.col_as_mut_slice(j, 0)[..=j],
                T::from_real(scale),
            );
        }
    }
}

/// Compute a scale from two column tails, then subtract scale * source from destination.
/// Safe custom storage can decline a simultaneous borrow and use the scalar loop.
#[inline]
fn update_column<T: LinalgScalar>(
    m: &mut impl MatrixMut<T>,
    src: usize,
    dst: usize,
    start: usize,
    scale: impl FnOnce(&[T], &[T]) -> T,
) -> T {
    if let Some((x, y)) = m.col_pair_mut(src, dst) {
        let (x, y) = (&x[start..], &mut y[start..]);
        assert_eq!(x.len(), y.len());
        let factor = scale(x, y);
        crate::simd::axpy_neg_dispatch(y, factor, x);
        factor
    } else {
        let (x, y) = (m.col_as_slice(src, start), m.col_as_slice(dst, start));
        assert_eq!(x.len(), y.len());
        let factor = scale(x, y);
        for i in start..m.nrows() {
            let x = *m.get(i, src);
            let y = m.get_mut(i, dst);
            *y = *y - factor * x;
        }
        factor
    }
}

/// Errors from linear algebra operations.
///
/// Returned by decomposition constructors and convenience methods
/// (`solve`, `inverse`, `cholesky`, `qr`, `lu`).
///
/// ```
/// use numeris::Matrix;
/// use numeris::linalg::LinalgError;
///
/// let singular = Matrix::new([[1.0_f64, 2.0], [2.0, 4.0]]);
/// assert_eq!(singular.lu().unwrap_err(), LinalgError::Singular);
///
/// let not_pd = Matrix::new([[1.0_f64, 5.0], [5.0, 1.0]]);
/// assert_eq!(not_pd.cholesky().unwrap_err(), LinalgError::NotPositiveDefinite);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LinalgError {
    /// Matrix is singular or nearly singular.
    Singular,
    /// Matrix is not positive definite (required for Cholesky).
    NotPositiveDefinite,
    /// Iterative algorithm did not converge within the iteration budget.
    ConvergenceFailure,
}

impl core::fmt::Display for LinalgError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LinalgError::Singular => write!(f, "matrix is singular"),
            LinalgError::NotPositiveDefinite => write!(f, "matrix is not positive definite"),
            LinalgError::ConvergenceFailure => write!(f, "iterative algorithm did not converge"),
        }
    }
}

/// Make an entry of a reduced band real by rotating a basis column.
/// The previous column already carries `phase`. Choose the next phase so
/// conj(next) * entry * phase is real, resetting at a disconnected block.
/// For real matrices keep the signed entry and skip the column update.
#[inline]
fn real_band_entry<T: crate::traits::LinalgScalar>(
    entry: T,
    phase: &mut T,
    basis: &mut impl MatrixMut<T>,
    col: usize,
    accumulate: bool,
) -> T::Real {
    use num_traits::{Float, One, Zero};
    if core::any::TypeId::of::<T>() == core::any::TypeId::of::<T::Real>() {
        return entry.re();
    }
    let z = entry * *phase;
    let mag = z.modulus();
    if mag.is_zero() {
        *phase = T::one();
        return mag;
    }
    // Real scaling avoids squaring the denominator in complex division.
    *phase = if mag < T::Real::min_positive_value() {
        let scaled = z * T::from_real(T::Real::max_value());
        scaled * T::from_real(T::Real::one() / scaled.modulus())
    } else {
        z * T::from_real(T::Real::one() / mag)
    };
    if accumulate {
        crate::simd::scale_in_place_dispatch(basis.col_as_mut_slice(col, 0), *phase);
    }
    mag
}
