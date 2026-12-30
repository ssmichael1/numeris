// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Norms and normalization for fixed-size matrices.

use crate::matrix::vector::Vector;
use crate::traits::{FloatScalar, LinalgScalar, Scalar};
use crate::Matrix;
use num_traits::{Float, Zero};

// Keep the compensated sum and its original iteration order for ordinary
// inputs. If squaring lost the scale, hypot avoids forming unscaled squares.
#[inline]
pub(crate) fn finish_norm<T: LinalgScalar>(sum: T::Real, values: &[T]) -> T::Real {
    if sum.is_normal() {
        return sum.sqrt();
    }
    values
        .iter()
        .fold(T::Real::zero(), |n, x| n.hypot(x.modulus()))
}

// ── Vector norms ────────────────────────────────────────────────────

impl<T: Scalar, const N: usize> Vector<T, N> {
    /// Squared L2 norm. For complex floats, returns the sum of squared
    /// moduli with zero imaginary part.
    ///
    /// ```
    /// use numeris::Vector;
    /// let v = Vector::from_array([3.0, 4.0]);
    /// assert_eq!(v.norm_squared(), 25.0);
    ///
    /// let vi = Vector::from_array([3, 4]);
    /// assert_eq!(vi.norm_squared(), 25);
    /// ```
    pub fn norm_squared(&self) -> T {
        crate::simd::complex_norm_squared(self.as_slice()).unwrap_or_else(|| self.dot(self))
    }
}

impl<T: LinalgScalar, const N: usize> Vector<T, N> {
    /// L2 (Euclidean) norm.
    ///
    /// For complex vectors, this is `sqrt(sum(|x_i|^2))`.
    ///
    /// ```
    /// use numeris::Vector;
    /// let v = Vector::from_array([3.0_f64, 4.0]);
    /// assert!((v.norm() - 5.0).abs() < 1e-12);
    /// ```
    pub fn norm(&self) -> T::Real {
        let mut sum = <T::Real as Zero>::zero();
        let mut comp = <T::Real as Zero>::zero();
        for i in 0..N {
            let m = self[i].modulus();
            let prod = m * m;
            let y = prod - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
        finish_norm(sum, self.as_slice())
    }

    /// L1 norm (sum of absolute values / moduli).
    ///
    /// ```
    /// use numeris::Vector;
    /// let v = Vector::from_array([1.0_f64, -2.0, 3.0]);
    /// assert!((v.norm_l1() - 6.0).abs() < 1e-12);
    /// ```
    pub fn norm_l1(&self) -> T::Real {
        let mut sum = <T::Real as Zero>::zero();
        let mut comp = <T::Real as Zero>::zero();
        for i in 0..N {
            let val = self[i].modulus();
            let y = val - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
        sum
    }

    /// Return a unit vector in the same direction, or `None` if the norm is zero.
    ///
    /// The zero check is exact and includes empty vectors.
    ///
    /// ```
    /// use numeris::Vector;
    /// let v = Vector::from_array([3.0_f64, 4.0]);
    /// let u = v.try_normalize().unwrap();
    /// assert!((u.norm() - 1.0).abs() < 1e-12);
    /// assert!(Vector::<f64, 2>::zeros().try_normalize().is_none());
    /// ```
    pub fn try_normalize(&self) -> Option<Self> {
        let n = self.norm();
        if n.is_zero() {
            return None;
        }
        let inv = T::from_real(n.recip());
        Some(*self * inv)
    }

    /// Return a unit vector in the same direction.
    ///
    /// # Panics
    /// Panics if the norm is zero. Use [`Self::try_normalize`] to handle this case.
    ///
    /// ```
    /// use numeris::Vector;
    /// let v = Vector::from_array([3.0_f64, 4.0]);
    /// let u = v.normalize();
    /// assert!((u.norm() - 1.0).abs() < 1e-12);
    /// assert!((u[0] - 0.6).abs() < 1e-12);
    /// ```
    pub fn normalize(&self) -> Self {
        self.try_normalize()
            .expect("cannot normalize a zero vector")
    }
}

impl<T: FloatScalar, const M: usize, const N: usize> Matrix<T, M, N> {
    /// Scaled Frobenius norm: `frobenius_norm() / sqrt(M * N)`.
    ///
    /// Makes the error metric independent of state dimension,
    /// used by ODE solvers for step size control.
    ///
    /// ```
    /// use numeris::Vector;
    /// let v = Vector::from_array([3.0_f64, 4.0]);
    /// let sn = v.scaled_norm();
    /// assert!((sn - 5.0 / 2.0_f64.sqrt()).abs() < 1e-12);
    /// ```
    pub fn scaled_norm(&self) -> T {
        self.frobenius_norm() / T::from(M * N).unwrap().sqrt()
    }
}

// ── Matrix norms ────────────────────────────────────────────────────

impl<T: Scalar, const M: usize, const N: usize> Matrix<T, M, N> {
    /// Squared Frobenius norm. For complex floats, returns the sum of squared
    /// moduli with zero imaginary part.
    pub fn frobenius_norm_squared(&self) -> T {
        if let Some(sum) = crate::simd::complex_norm_squared(self.as_slice()) {
            return sum;
        }
        let mut sum = T::zero();
        for i in 0..M {
            for j in 0..N {
                sum = sum + self[(i, j)] * self[(i, j)];
            }
        }
        sum
    }
}

impl<T: LinalgScalar, const M: usize, const N: usize> Matrix<T, M, N> {
    /// Frobenius norm (square root of sum of squared moduli).
    ///
    /// ```
    /// use numeris::Matrix;
    /// let m = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);
    /// assert!((m.frobenius_norm() - 30.0_f64.sqrt()).abs() < 1e-12);
    /// ```
    pub fn frobenius_norm(&self) -> T::Real {
        let mut sum = <T::Real as Zero>::zero();
        let mut comp = <T::Real as Zero>::zero();
        for i in 0..M {
            for j in 0..N {
                let m = self[(i, j)].modulus();
                let prod = m * m;
                let y = prod - comp;
                let t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
        }
        finish_norm(sum, self.as_slice())
    }

    /// Infinity norm (maximum row sum of moduli).
    ///
    /// ```
    /// use numeris::Matrix;
    /// let m = Matrix::new([[1.0_f64, -2.0], [3.0, 4.0]]);
    /// // row sums: |1|+|-2| = 3, |3|+|4| = 7
    /// assert!((m.norm_inf() - 7.0).abs() < 1e-12);
    /// ```
    pub fn norm_inf(&self) -> T::Real {
        let mut max = <T::Real as Zero>::zero();
        for i in 0..M {
            let mut row_sum = <T::Real as Zero>::zero();
            for j in 0..N {
                row_sum = row_sum + self[(i, j)].modulus();
            }
            if row_sum > max {
                max = row_sum;
            }
        }
        max
    }

    /// One norm (maximum column sum of moduli).
    ///
    /// ```
    /// use numeris::Matrix;
    /// let m = Matrix::new([[1.0_f64, -2.0], [3.0, 4.0]]);
    /// // col sums: |1|+|3| = 4, |-2|+|4| = 6
    /// assert!((m.norm_one() - 6.0).abs() < 1e-12);
    /// ```
    pub fn norm_one(&self) -> T::Real {
        let mut max = <T::Real as Zero>::zero();
        for j in 0..N {
            let mut col_sum = <T::Real as Zero>::zero();
            for i in 0..M {
                col_sum = col_sum + self[(i, j)].modulus();
            }
            if col_sum > max {
                max = col_sum;
            }
        }
        max
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Vector norm tests ───────────────────────────────────────

    #[test]
    fn vector_norm_squared() {
        let v = Vector::from_array([3.0, 4.0]);
        assert_eq!(v.norm_squared(), 25.0);
    }

    #[test]
    fn vector_norm_squared_integer() {
        let v = Vector::from_array([3, 4]);
        assert_eq!(v.norm_squared(), 25);
    }

    #[test]
    fn vector_norm() {
        let v = Vector::from_array([3.0_f64, 4.0]);
        assert!((v.norm() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn vector_norm_l1() {
        let v = Vector::from_array([1.0_f64, -2.0, 3.0]);
        assert!((v.norm_l1() - 6.0).abs() < 1e-12);
    }

    #[test]
    fn try_normalize_zero_and_empty() {
        assert!(Vector::<f64, 2>::zeros().try_normalize().is_none());
        assert!(Vector::<f64, 0>::zeros().try_normalize().is_none());
    }

    #[test]
    #[should_panic(expected = "cannot normalize a zero vector")]
    fn zero_vector_normalize() {
        Vector::<f64, 2>::zeros().normalize();
    }

    #[test]
    fn extreme_norms() {
        for scale in [1e-200_f64, 1e200] {
            let v = Vector::from_array([3.0 * scale, 4.0 * scale]);
            assert!((v.norm() / scale - 5.0).abs() < 1e-14);
            assert!((v.frobenius_norm() / scale - 5.0).abs() < 1e-14);
            assert!((v.try_normalize().unwrap()[0] - 0.6).abs() < 1e-14);
        }
    }

    #[test]
    fn vector_normalize() {
        let v = Vector::from_array([3.0_f64, 4.0]);
        let u = v.try_normalize().unwrap();
        assert_eq!(u, v.normalize());
        assert!((u.norm() - 1.0).abs() < 1e-12);
        assert!((u[0] - 0.6).abs() < 1e-12);
        assert!((u[1] - 0.8).abs() < 1e-12);
    }

    #[test]
    fn vector_normalize_3d() {
        let v = Vector::from_array([1.0_f64, 1.0, 1.0]);
        let u = v.normalize();
        assert!((u.norm() - 1.0).abs() < 1e-12);
    }

    // ── Matrix norm tests ───────────────────────────────────────

    #[test]
    fn frobenius_norm() {
        let m = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);
        // sqrt(1 + 4 + 9 + 16) = sqrt(30)
        assert!((m.frobenius_norm() - 30.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn frobenius_norm_squared_integer() {
        let m = Matrix::new([[1, 2], [3, 4]]);
        assert_eq!(m.frobenius_norm_squared(), 30);
    }

    #[test]
    fn norm_inf() {
        let m = Matrix::new([[1.0_f64, -2.0], [3.0, 4.0]]);
        // row sums: |1|+|-2| = 3, |3|+|4| = 7
        assert!((m.norm_inf() - 7.0).abs() < 1e-12);
    }

    #[test]
    fn norm_one() {
        let m = Matrix::new([[1.0_f64, -2.0], [3.0, 4.0]]);
        // col sums: |1|+|3| = 4, |-2|+|4| = 6
        assert!((m.norm_one() - 6.0).abs() < 1e-12);
    }
}
