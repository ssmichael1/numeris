// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Approximate equality checks for matrices and vectors.

#![cfg(feature = "approx")]

use approx::{abs_diff_eq, assert_relative_eq, assert_ulps_eq, relative_eq, ulps_eq};
use numeris::{Matrix, Quaternion, Vector};

#[test]
fn scalar_tolerances_apply_to_each_component() {
    let a = Matrix::new([[1.0_f64, 1e6], [2., 0.]]);
    let b = Matrix::new([[1.0_f64, 1e6 + 1.], [2., 1e-10]]);
    assert_relative_eq!(a, b, epsilon = 1e-9, max_relative = 2e-6);
    assert!(!abs_diff_eq!(a, b, epsilon = 1e-9));
    assert!(!relative_eq!(a, b, epsilon = 1e-12, max_relative = 2e-6));
    let v = Vector::from_array([2.0_f32, 1.0]);
    let w = Vector::from_array([2.0_f32, f32::from_bits(1.0f32.to_bits() + 2)]);
    assert_ulps_eq!(v, w, max_ulps = 2);
    assert!(!ulps_eq!(v, w, max_ulps = 1));
    let q = Quaternion::new(1.0_f64, 0., 0., 0.);
    assert!(abs_diff_eq!(
        q,
        Quaternion::new(1., 0., 0., 1e-9),
        epsilon = 1e-8
    ));
    assert!(!relative_eq!(q, -q));
}

#[cfg(feature = "alloc")]
#[test]
fn dynamic_comparison_checks_shape_before_elements() {
    use numeris::{DMatrix, DVector};
    let a = DMatrix::from_slice(2, 1, &[1.0_f64, 2.]);
    let b = DMatrix::from_slice(1, 2, a.as_slice());
    assert!(!abs_diff_eq!(a, b));
    assert!(!relative_eq!(a, b));
    assert!(!ulps_eq!(a, b));
    assert_relative_eq!(a, a.clone());
    let v = DVector::from_slice(&[1.0_f64, 2.]);
    assert!(!ulps_eq!(v, DVector::from_slice(&[1.])));
    assert_ulps_eq!(v, v.clone());
}
