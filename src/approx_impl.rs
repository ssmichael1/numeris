// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Component-wise comparison with scalar tolerances and exact shape checks.

use crate::{Matrix, Quaternion, Scalar};
use approx::{AbsDiffEq, RelativeEq, UlpsEq};

trait Components<T> {
    fn all_eq(&self, other: &Self, eq: impl Fn(&T, &T) -> bool) -> bool;
}

impl<T> Components<T> for Quaternion<T> {
    fn all_eq(&self, other: &Self, eq: impl Fn(&T, &T) -> bool) -> bool {
        eq(&self.w, &other.w)
            && eq(&self.x, &other.x)
            && eq(&self.y, &other.y)
            && eq(&self.z, &other.z)
    }
}

macro_rules! matrix_components {
    ($ty:ty $(, $dim:ident)*) => {
        impl<T: Scalar, $(const $dim: usize,)*> Components<T> for $ty {
            fn all_eq(&self, other: &Self, eq: impl Fn(&T, &T) -> bool) -> bool {
                self.shape() == other.shape()
                    && self.as_slice().iter().zip(other.as_slice()).all(|(x, y)| eq(x, y))
            }
        }
    };
}

macro_rules! approx_impl {
    ($ty:ty $(, $dim:ident)*) => {
        impl<T: Scalar + AbsDiffEq, $(const $dim: usize,)*> AbsDiffEq for $ty
        where
            T::Epsilon: Copy,
        {
            type Epsilon = T::Epsilon;
            fn default_epsilon() -> Self::Epsilon { T::default_epsilon() }
            fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
                self.all_eq(other, |a, b| a.abs_diff_eq(b, epsilon))
            }
        }

        impl<T: Scalar + RelativeEq, $(const $dim: usize,)*> RelativeEq for $ty
        where
            T::Epsilon: Copy,
        {
            fn default_max_relative() -> Self::Epsilon { T::default_max_relative() }
            fn relative_eq(
                &self, other: &Self, epsilon: Self::Epsilon, max_relative: Self::Epsilon,
            ) -> bool {
                self.all_eq(other, |a, b| a.relative_eq(b, epsilon, max_relative))
            }
        }

        impl<T: Scalar + UlpsEq, $(const $dim: usize,)*> UlpsEq for $ty
        where
            T::Epsilon: Copy,
        {
            fn default_max_ulps() -> u32 { T::default_max_ulps() }
            fn ulps_eq(&self, other: &Self, epsilon: Self::Epsilon, max_ulps: u32) -> bool {
                self.all_eq(other, |a, b| a.ulps_eq(b, epsilon, max_ulps))
            }
        }
    };
}

matrix_components!(Matrix<T, M, N>, M, N);
approx_impl!(Matrix<T, M, N>, M, N);
approx_impl!(Quaternion<T>);

#[cfg(feature = "alloc")]
mod dynamic {
    use super::*;
    use crate::{DynMatrix, DynVector};

    matrix_components!(DynMatrix<T>);
    matrix_components!(DynVector<T>);
    approx_impl!(DynMatrix<T>);
    approx_impl!(DynVector<T>);
}
