// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Downstream compatibility checks for the selected nalgebra adapter.

// Each fixture enables exactly one version of the view extension trait.
use numeris::*;

fn main() {
    let mut spd = SMatrix::new([[4.0_f64, 2.0], [2.0, 10.0]]);
    let view: nalgebra::MatrixView2<'_, f64> = spd.as_nalgebra();
    assert_eq!(view.as_ptr(), spd.as_slice().as_ptr());
    linalg::cholesky_in_place(&mut spd.as_nalgebra_mut()).unwrap();
    approx::assert_relative_eq!(spd, SMatrix::new([[2., 2.], [1., 3.]]));

    let m = SMatrix::<_, 2, 3>::from_row_slice(&[1, 2, 3, 4, 5, 6]);
    let a: nalgebra::SMatrix<i32, 2, 3> = m.into();
    assert_eq!(a[(1, 2)], 6);
    assert_eq!(SMatrix::from(a), m);

    let v = SVector::<_, 2>::from_column_slice(&[1, 2]);
    let b: nalgebra::Vector2<i32> = v.into();
    assert_eq!(SVector::from(b), v);

    let d: nalgebra::DMatrix<i32> = DMatrix::from_column_slice(2, 3, m.as_slice()).into();
    assert_eq!(DMatrix::from(d).as_slice(), m.as_slice());
    let v: nalgebra::DVector<i32> = DVector::from_column_slice(&[1, 2]).into();
    assert_eq!(DVector::from(v).as_slice(), &[1, 2]);

    let q = Quaternion::new(1.0_f64, 0.0, 0.0, 0.0);
    let unit = nalgebra::UnitQuaternion::try_from(q).unwrap();
    assert_eq!(Quaternion::from(unit), q);
}
