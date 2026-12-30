// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Norms and normalization for dynamically sized matrices.

use num_traits::{Float, Zero};

use crate::traits::{LinalgScalar, Scalar};

use super::vector::DynVector;
use super::DynMatrix;

// ── Vector norms ────────────────────────────────────────────────────

impl<T: Scalar> DynVector<T> {
    /// Squared L2 norm. For complex floats, returns the sum of squared
    /// moduli with zero imaginary part.
    ///
    /// ```
    /// use numeris::DynVector;
    /// let v = DynVector::from_slice(&[3.0, 4.0]);
    /// assert_eq!(v.norm_squared(), 25.0);
    /// ```
    pub fn norm_squared(&self) -> T {
        crate::simd::complex_norm_squared(self.as_slice()).unwrap_or_else(|| self.dot(self))
    }
}

impl<T: LinalgScalar> DynVector<T> {
    /// L2 (Euclidean) norm.
    ///
    /// ```
    /// use numeris::DynVector;
    /// let v = DynVector::from_slice(&[3.0_f64, 4.0]);
    /// assert!((v.norm() - 5.0).abs() < 1e-12);
    /// ```
    pub fn norm(&self) -> T::Real {
        let mut sum = <T::Real as Zero>::zero();
        let mut comp = <T::Real as Zero>::zero();
        for i in 0..self.len() {
            let m = self[i].modulus();
            let prod = m * m;
            let y = prod - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
        crate::matrix::norm::finish_norm(sum, self.as_slice())
    }

    /// L1 norm (sum of absolute values / moduli).
    ///
    /// ```
    /// use numeris::DynVector;
    /// let v = DynVector::from_slice(&[1.0_f64, -2.0, 3.0]);
    /// assert!((v.norm_l1() - 6.0).abs() < 1e-12);
    /// ```
    pub fn norm_l1(&self) -> T::Real {
        let mut sum = <T::Real as Zero>::zero();
        let mut comp = <T::Real as Zero>::zero();
        for i in 0..self.len() {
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
    /// use numeris::DynVector;
    /// let v = DynVector::from_slice(&[3.0_f64, 4.0]);
    /// let u = v.try_normalize().unwrap();
    /// assert!((u.norm() - 1.0).abs() < 1e-12);
    /// assert!(DynVector::<f64>::zeros(2).try_normalize().is_none());
    /// ```
    pub fn try_normalize(&self) -> Option<Self> {
        let n = self.norm();
        if n.is_zero() {
            return None;
        }
        let inv = T::from_real(n.recip());
        Some(Self::from_vec(
            self.as_slice().iter().map(|&x| x * inv).collect(),
        ))
    }

    /// Return a unit vector in the same direction.
    ///
    /// # Panics
    /// Panics if the norm is zero. Use [`Self::try_normalize`] to handle this case.
    ///
    /// ```
    /// use numeris::DynVector;
    /// let v = DynVector::from_slice(&[3.0_f64, 4.0]);
    /// let u = v.normalize();
    /// assert!((u.norm() - 1.0).abs() < 1e-12);
    /// assert!((u[0] - 0.6).abs() < 1e-12);
    /// ```
    pub fn normalize(&self) -> Self {
        self.try_normalize()
            .expect("cannot normalize a zero vector")
    }
}

// ── Matrix norms ────────────────────────────────────────────────────

impl<T: Scalar> DynMatrix<T> {
    /// Squared Frobenius norm. For complex floats, returns the sum of squared
    /// moduli with zero imaginary part.
    pub fn frobenius_norm_squared(&self) -> T {
        if let Some(sum) = crate::simd::complex_norm_squared(self.as_slice()) {
            return sum;
        }
        let mut sum = T::zero();
        for &x in &self.data {
            sum = sum + x * x;
        }
        sum
    }
}

impl<T: LinalgScalar> DynMatrix<T> {
    /// Frobenius norm (square root of sum of squared moduli).
    ///
    /// ```
    /// use numeris::DynMatrix;
    /// let m = DynMatrix::from_rows(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
    /// assert!((m.frobenius_norm() - 30.0_f64.sqrt()).abs() < 1e-12);
    /// ```
    pub fn frobenius_norm(&self) -> T::Real {
        let mut sum = <T::Real as Zero>::zero();
        let mut comp = <T::Real as Zero>::zero();
        for &x in &self.data {
            let m = x.modulus();
            let prod = m * m;
            let y = prod - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
        crate::matrix::norm::finish_norm(sum, self.as_slice())
    }

    /// Infinity norm (maximum row sum of moduli).
    ///
    /// ```
    /// use numeris::DynMatrix;
    /// let m = DynMatrix::from_rows(2, 2, &[1.0_f64, -2.0, 3.0, 4.0]);
    /// assert!((m.norm_inf() - 7.0).abs() < 1e-12);
    /// ```
    pub fn norm_inf(&self) -> T::Real {
        let mut max = <T::Real as Zero>::zero();
        for i in 0..self.nrows {
            let mut row_sum = <T::Real as Zero>::zero();
            for j in 0..self.ncols {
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
    /// use numeris::DynMatrix;
    /// let m = DynMatrix::from_rows(2, 2, &[1.0_f64, -2.0, 3.0, 4.0]);
    /// assert!((m.norm_one() - 6.0).abs() < 1e-12);
    /// ```
    pub fn norm_one(&self) -> T::Real {
        let mut max = <T::Real as Zero>::zero();
        for j in 0..self.ncols {
            let mut col_sum = <T::Real as Zero>::zero();
            for i in 0..self.nrows {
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

    #[test]
    fn vector_norm_squared() {
        let v = DynVector::from_slice(&[3.0, 4.0]);
        assert_eq!(v.norm_squared(), 25.0);
    }

    #[test]
    fn vector_norm() {
        let v = DynVector::from_slice(&[3.0_f64, 4.0]);
        assert!((v.norm() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn vector_norm_l1() {
        let v = DynVector::from_slice(&[1.0_f64, -2.0, 3.0]);
        assert!((v.norm_l1() - 6.0).abs() < 1e-12);
    }

    #[test]
    fn try_normalize_zero_and_empty() {
        assert!(DynVector::<f64>::zeros(2).try_normalize().is_none());
        assert!(DynVector::<f64>::zeros(0).try_normalize().is_none());
    }

    #[test]
    #[should_panic(expected = "cannot normalize a zero vector")]
    fn zero_vector_normalize() {
        DynVector::<f64>::zeros(2).normalize();
    }

    #[test]
    fn extreme_norms() {
        for scale in [1e-30_f32, 1e30] {
            let v = DynVector::from_slice(&[3.0 * scale, 4.0 * scale]);
            let m = DynMatrix::from_slice(2, 1, v.as_slice());
            assert!((v.norm() / scale - 5.0).abs() < 1e-5);
            assert!((m.frobenius_norm() / scale - 5.0).abs() < 1e-5);
            assert!((v.try_normalize().unwrap()[0] - 0.6).abs() < 1e-6);
        }
    }

    #[test]
    fn vector_normalize() {
        let v = DynVector::from_slice(&[3.0_f64, 4.0]);
        let u = v.try_normalize().unwrap();
        assert_eq!(u, v.normalize());
        assert!((u.norm() - 1.0).abs() < 1e-12);
        assert!((u[0] - 0.6).abs() < 1e-12);
        assert!((u[1] - 0.8).abs() < 1e-12);
    }

    #[test]
    fn frobenius_norm() {
        let m = DynMatrix::from_rows(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
        assert!((m.frobenius_norm() - 30.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn frobenius_norm_squared_integer() {
        let m = DynMatrix::from_rows(2, 2, &[1, 2, 3, 4]);
        assert_eq!(m.frobenius_norm_squared(), 30);
    }

    #[test]
    fn norm_inf() {
        let m = DynMatrix::from_rows(2, 2, &[1.0_f64, -2.0, 3.0, 4.0]);
        assert!((m.norm_inf() - 7.0).abs() < 1e-12);
    }

    #[test]
    fn norm_one() {
        let m = DynMatrix::from_rows(2, 2, &[1.0_f64, -2.0, 3.0, 4.0]);
        assert!((m.norm_one() - 6.0).abs() < 1e-12);
    }
}
