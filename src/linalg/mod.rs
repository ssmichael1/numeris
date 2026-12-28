pub(crate) mod cholesky;
pub(crate) mod expm;
pub(crate) mod hessenberg;
pub(crate) mod lu;
pub(crate) mod qr;
pub(crate) mod schur;
pub(crate) mod svd;
pub(crate) mod symmetric_eigen;

pub use cholesky::CholeskyDecomposition;
pub use cholesky::{cholesky_rank1_downdate, cholesky_rank1_update};
pub use expm::expm;
pub use lu::LuDecomposition;
pub use qr::QrDecomposition;
pub use qr::QrPivotDecomposition;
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

/// Get mutable references to sub-column slices of two different columns
/// simultaneously.
///
/// Returns `(a_slice, b_slice)` where:
/// - `a_slice = &mut m[row_start..nrows, col_a]`
/// - `b_slice = &mut m[row_start..nrows, col_b]`
///
/// # Panics
///
/// Panics if `col_a == col_b` — the disjointness of the two slices is what
/// makes the aliasing below sound, so it is checked in release builds too.
#[inline]
#[allow(unsafe_code)] // audited exception to the crate-wide deny; see lib.rs
pub(crate) fn split_two_col_slices<T>(
    m: &mut impl MatrixMut<T>,
    col_a: usize,
    col_b: usize,
    row_start: usize,
) -> (&mut [T], &mut [T]) {
    assert_ne!(col_a, col_b, "split_two_col_slices: columns must differ");
    let ptr = m as *mut dyn MatrixMut<T>;
    // SAFETY: two exclusive reborrows of the same matrix coexist here, which is
    // sound only because they reach *disjoint* memory: `col_a != col_b`
    // (asserted above), and `MatrixMut` hands out each column as a separate
    // non-overlapping contiguous region, so no aliasing `&mut` to the same
    // bytes ever exist. Both reborrows derive from the same raw pointer, so
    // creating the second does not invalidate the first's provenance.
    let a = unsafe { &mut *ptr }.col_as_mut_slice(col_a, row_start);
    // SAFETY: as above — the same argument, reaching the second disjoint column.
    let b = unsafe { &mut *ptr }.col_as_mut_slice(col_b, row_start);
    (a, b)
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
