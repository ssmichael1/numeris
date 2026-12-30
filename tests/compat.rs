// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Compatibility tests for fixed-size matrix and vector aliases.

use numeris::{RowSVector, SMatrix, SVector};

#[test]
fn fixed_constructors() {
    let m = SMatrix::<_, 2, 3>::from_row_slice(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(m.shape(), (2, 3));
    assert_eq!(m.as_slice(), &[1, 4, 2, 5, 3, 6]);
    assert_eq!(SMatrix::from_column_slice(m.as_slice()), m);
    assert_eq!(
        RowSVector::<_, 3>::from_row_slice(&[1, 2, 3]).shape(),
        (1, 3)
    );
    assert_eq!(
        SVector::<_, 3>::from_column_slice(&[1, 2, 3]).shape(),
        (3, 1)
    );
    assert_eq!(SMatrix::<i32, 0, 3>::from_row_slice(&[]).shape(), (0, 3));
}

#[test]
#[should_panic]
fn wrong_fixed_length() {
    SMatrix::<_, 2, 3>::from_row_slice(&[1, 2, 3]);
}

#[cfg(feature = "alloc")]
#[test]
fn dynamic_constructors() {
    use numeris::{DMatrix, DVector};
    let m = DMatrix::from_row_slice(2, 3, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(m.shape(), (2, 3));
    assert_eq!(m.as_slice(), &[1, 4, 2, 5, 3, 6]);
    assert_eq!(DMatrix::from_column_slice(2, 3, m.as_slice()), m);
    let v = DVector::from_column_slice(&[1, 2, 3]);
    assert_eq!(v.shape(), (3, 1));
    assert_eq!(v, DVector::from_row_slice(&[1, 2, 3]));
}
