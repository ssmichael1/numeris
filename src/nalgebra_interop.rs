// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

// Matrix conversions and borrowed views for each supported nalgebra version.

use crate::traits::{MatrixMut, MatrixRef, Scalar};
use crate::{FloatScalar, Matrix, Quaternion};

impl<T: FloatScalar> From<Quaternion<T>> for nalgebra::Quaternion<T> {
    fn from(q: Quaternion<T>) -> Self {
        Self::new(q.w, q.x, q.y, q.z)
    }
}

impl<T: FloatScalar> From<nalgebra::Quaternion<T>> for Quaternion<T> {
    fn from(q: nalgebra::Quaternion<T>) -> Self {
        let [x, y, z, w] = q.coords.data.0[0];
        Self::new(w, x, y, z)
    }
}

impl<T: FloatScalar> From<nalgebra::UnitQuaternion<T>> for Quaternion<T> {
    fn from(q: nalgebra::UnitQuaternion<T>) -> Self {
        q.into_inner().into()
    }
}

impl<T: FloatScalar> TryFrom<Quaternion<T>> for nalgebra::UnitQuaternion<T> {
    type Error = Quaternion<T>;

    /// Normalize finite, nonzero input. Return the original quaternion on failure.
    fn try_from(q: Quaternion<T>) -> Result<Self, Self::Error> {
        let [w, x, y, z] = [q.w, q.x, q.y, q.z];
        if ![w, x, y, z].iter().all(|v| v.is_finite()) {
            return Err(q);
        }
        // Scale before squaring so even subnormal and near-maximum inputs normalize.
        let scale = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
        if scale == T::zero() {
            return Err(q);
        }
        let scaled = Quaternion::new(w / scale, x / scale, y / scale, z / scale);
        // At least one scaled component has magnitude 1 and none exceeds 1.
        Ok(Self::new_unchecked(scaled.normalize().into()))
    }
}

// ── Fixed-size Matrix ↔ SMatrix ────────────────────────────────────

impl<T: Scalar + nalgebra::Scalar, const M: usize, const N: usize> From<Matrix<T, M, N>>
    for nalgebra::SMatrix<T, M, N>
where
    nalgebra::Const<M>: nalgebra::DimName,
    nalgebra::Const<N>: nalgebra::DimName,
{
    #[inline]
    fn from(m: Matrix<T, M, N>) -> Self {
        Self::from_array_storage(nalgebra::ArrayStorage(m.data))
    }
}

impl<T: Scalar + nalgebra::Scalar, const M: usize, const N: usize> From<&Matrix<T, M, N>>
    for nalgebra::SMatrix<T, M, N>
where
    nalgebra::Const<M>: nalgebra::DimName,
    nalgebra::Const<N>: nalgebra::DimName,
{
    #[inline]
    fn from(m: &Matrix<T, M, N>) -> Self {
        nalgebra::SMatrix::from_column_slice(m.as_slice())
    }
}

impl<T: Scalar + nalgebra::Scalar, const M: usize, const N: usize> From<nalgebra::SMatrix<T, M, N>>
    for Matrix<T, M, N>
where
    nalgebra::Const<M>: nalgebra::DimName,
    nalgebra::Const<N>: nalgebra::DimName,
{
    #[inline]
    fn from(m: nalgebra::SMatrix<T, M, N>) -> Self {
        Matrix { data: m.data.0 }
    }
}

impl<T: Scalar + nalgebra::Scalar, const M: usize, const N: usize> From<&nalgebra::SMatrix<T, M, N>>
    for Matrix<T, M, N>
where
    nalgebra::Const<M>: nalgebra::DimName,
    nalgebra::Const<N>: nalgebra::DimName,
{
    #[inline]
    fn from(m: &nalgebra::SMatrix<T, M, N>) -> Self {
        Matrix::from_slice(m.as_slice())
    }
}

/// Borrow numeris storage as a nalgebra matrix or vector without copying.
/// Import the trait for the nalgebra minor used by the caller.
pub trait NalgebraView {
    /// Shared view with the original dimensions.
    type View<'a>
    where
        Self: 'a;
    /// Exclusive view with the original dimensions.
    type ViewMut<'a>
    where
        Self: 'a;

    /// Borrow the original column-major data.
    fn as_nalgebra(&self) -> Self::View<'_>;
    /// Borrow the original column-major data for in-place edits.
    fn as_nalgebra_mut(&mut self) -> Self::ViewMut<'_>;
}

impl<T: nalgebra::Scalar, const M: usize, const N: usize> NalgebraView for Matrix<T, M, N> {
    type View<'a> = nalgebra::SMatrixView<'a, T, M, N>;
    type ViewMut<'a> = nalgebra::SMatrixViewMut<'a, T, M, N>;

    fn as_nalgebra(&self) -> Self::View<'_> {
        nalgebra::SMatrixView::from_slice(self.as_slice())
    }

    fn as_nalgebra_mut(&mut self) -> Self::ViewMut<'_> {
        nalgebra::SMatrixViewMut::from_slice(self.as_mut_slice())
    }
}

// Require unit row stride. Adjacent columns may have padding, as in a submatrix.
impl<T, R: nalgebra::Dim, C: nalgebra::Dim, S> MatrixRef<T> for nalgebra::Matrix<T, R, C, S>
where
    S: nalgebra::RawStorage<T, R, C, RStride = nalgebra::U1>,
{
    fn nrows(&self) -> usize {
        self.nrows()
    }
    fn ncols(&self) -> usize {
        self.ncols()
    }
    fn get(&self, row: usize, col: usize) -> &T {
        &self[(row, col)]
    }
    fn col_as_slice(&self, col: usize, row_start: usize) -> &[T] {
        &self.column(col).data.into_slice()[row_start..]
    }
}

impl<T: nalgebra::Scalar, R: nalgebra::Dim, C: nalgebra::Dim, S> MatrixMut<T>
    for nalgebra::Matrix<T, R, C, S>
where
    S: nalgebra::RawStorageMut<T, R, C, RStride = nalgebra::U1>,
{
    fn get_mut(&mut self, row: usize, col: usize) -> &mut T {
        &mut self[(row, col)]
    }
    fn col_as_mut_slice(&mut self, col: usize, row_start: usize) -> &mut [T] {
        &mut self.column_mut(col).data.into_slice_mut()[row_start..]
    }
    fn col_pair_mut(&mut self, a: usize, b: usize) -> Option<(&mut [T], &mut [T])> {
        assert!(a < self.ncols() && b < self.ncols() && a != b);
        let (x, y) = self.columns_range_pair_mut(a, b);
        Some((x.data.into_slice_mut(), y.data.into_slice_mut()))
    }
}

// ── Dynamic: DynMatrix ↔ DMatrix, DynVector ↔ DVector ─────────────

#[cfg(feature = "alloc")]
mod dyn_interop {
    use super::{nalgebra, NalgebraView};
    use crate::dynmatrix::{DynMatrix, DynVector};
    use crate::traits::Scalar;

    impl<T: nalgebra::Scalar> NalgebraView for DynMatrix<T> {
        type View<'a> = nalgebra::DMatrixView<'a, T>;
        type ViewMut<'a> = nalgebra::DMatrixViewMut<'a, T>;

        fn as_nalgebra(&self) -> Self::View<'_> {
            nalgebra::DMatrixView::from_slice(self.as_slice(), self.nrows(), self.ncols())
        }

        fn as_nalgebra_mut(&mut self) -> Self::ViewMut<'_> {
            let (rows, cols) = self.shape();
            nalgebra::DMatrixViewMut::from_slice(self.as_mut_slice(), rows, cols)
        }
    }

    impl<T: Scalar> NalgebraView for DynVector<T> {
        type View<'a> = nalgebra::DVectorView<'a, T>;
        type ViewMut<'a> = nalgebra::DVectorViewMut<'a, T>;

        fn as_nalgebra(&self) -> Self::View<'_> {
            nalgebra::DVectorView::from_slice(self.as_slice(), self.len())
        }

        fn as_nalgebra_mut(&mut self) -> Self::ViewMut<'_> {
            let len = self.len();
            nalgebra::DVectorViewMut::from_slice(self.as_mut_slice(), len)
        }
    }

    impl<T: Scalar + nalgebra::Scalar> From<DynMatrix<T>> for nalgebra::DMatrix<T> {
        #[inline]
        fn from(m: DynMatrix<T>) -> Self {
            Self::from_data(nalgebra::VecStorage::new(
                nalgebra::Dyn(m.nrows()),
                nalgebra::Dyn(m.ncols()),
                m.into_vec(),
            ))
        }
    }

    impl<T: Scalar + nalgebra::Scalar> From<&DynMatrix<T>> for nalgebra::DMatrix<T> {
        #[inline]
        fn from(m: &DynMatrix<T>) -> Self {
            nalgebra::DMatrix::from_column_slice(m.nrows(), m.ncols(), m.as_slice())
        }
    }

    impl<T: Scalar + nalgebra::Scalar> From<nalgebra::DMatrix<T>> for DynMatrix<T> {
        #[inline]
        fn from(m: nalgebra::DMatrix<T>) -> Self {
            Self::from_vec(m.nrows(), m.ncols(), m.data.into())
        }
    }

    impl<T: Scalar + nalgebra::Scalar> From<&nalgebra::DMatrix<T>> for DynMatrix<T> {
        #[inline]
        fn from(m: &nalgebra::DMatrix<T>) -> Self {
            DynMatrix::from_slice(m.nrows(), m.ncols(), m.as_slice())
        }
    }

    impl<T: Scalar + nalgebra::Scalar> From<DynVector<T>> for nalgebra::DVector<T> {
        #[inline]
        fn from(v: DynVector<T>) -> Self {
            Self::from_data(nalgebra::VecStorage::new(
                nalgebra::Dyn(v.len()),
                nalgebra::Const::<1>,
                v.inner.into_vec(),
            ))
        }
    }

    impl<T: Scalar + nalgebra::Scalar> From<&DynVector<T>> for nalgebra::DVector<T> {
        #[inline]
        fn from(v: &DynVector<T>) -> Self {
            nalgebra::DVector::from_column_slice(v.as_slice())
        }
    }

    impl<T: Scalar + nalgebra::Scalar> From<nalgebra::DVector<T>> for DynVector<T> {
        #[inline]
        fn from(v: nalgebra::DVector<T>) -> Self {
            Self::from_vec(v.data.into())
        }
    }

    impl<T: Scalar + nalgebra::Scalar> From<&nalgebra::DVector<T>> for DynVector<T> {
        #[inline]
        fn from(v: &nalgebra::DVector<T>) -> Self {
            DynVector::from_slice(v.as_slice())
        }
    }
}

// ── Tests ──────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_storage_and_padded_submatrix() {
        let mut m = Matrix::new([[1, 2, 3], [4, 5, 6]]);
        let v: nalgebra::SMatrixView<'_, i32, 2, 3> = m.as_nalgebra();
        assert_eq!(v.as_ptr(), m.as_slice().as_ptr());
        assert_eq!(v[(1, 0)], 4);
        m.as_nalgebra_mut()[(0, 2)] = 42;
        assert_eq!(m[(0, 2)], 42);

        let mut vector = crate::Vector::from_array([1, 2, 3]);
        let mut view: nalgebra::SVectorViewMut<'_, i32, 3> = vector.as_nalgebra_mut();
        view[1] = 7;
        assert_eq!(vector[1], 7);

        // Factor only the center. Each column is contiguous but the block is not.
        let mut parent = nalgebra::SMatrix::<f64, 4, 4>::repeat(-1.0);
        let mut block = parent.view_mut((1, 1), (2, 2));
        block.copy_from(&nalgebra::Matrix2::new(4.0, 2.0, 2.0, 10.0));
        crate::linalg::cholesky_in_place(&mut block).unwrap();
        let block = parent.view((1, 1), (2, 2));
        assert_eq!(MatrixRef::col_as_slice(&block, 0, 0), &[2.0, 1.0]);
        assert_eq!(MatrixRef::col_as_slice(&block, 1, 0), &[2.0, 3.0]);
        for i in [0, 3] {
            assert!(parent
                .row(i)
                .iter()
                .chain(parent.column(i).iter())
                .all(|&x| x == -1.0));
        }
    }

    #[test]
    fn quaternion_components_and_units() {
        let q = Quaternion::new(4.0_f32, 1.0, -2.0, 3.0);
        let raw: nalgebra::Quaternion<_> = q.into();
        assert_eq!(raw.coords.as_slice(), &[1.0, -2.0, 3.0, 4.0]);
        assert_eq!(Quaternion::from(raw), q);

        for scale in [f64::MAX, f64::from_bits(1), 1.0] {
            let q = Quaternion::new(scale, -scale, scale, scale);
            let unit = nalgebra::UnitQuaternion::try_from(q).unwrap();
            assert_eq!(Quaternion::from(unit), Quaternion::new(0.5, -0.5, 0.5, 0.5));
        }
        for bad in [0.0_f64, f64::NAN, f64::INFINITY] {
            let q = Quaternion::new(0.0, bad, 0.0, 0.0);
            assert!(nalgebra::UnitQuaternion::try_from(q).is_err());
        }
    }

    #[cfg(any(feature = "std", feature = "libm"))]
    #[test]
    fn unit_quaternion_composition() {
        use crate::Vector3;
        let a = Quaternion::from_axis_angle(Vector3::from_array([1.0_f64, 0.0, 0.0]), 0.8);
        let b = Quaternion::from_axis_angle(Vector3::from_array([0.0, 1.0, 0.0]), -0.4);
        let v = Vector3::from_array([0.1, 0.2, 0.3]);
        let na = nalgebra::UnitQuaternion::try_from(a).unwrap();
        let nb = nalgebra::UnitQuaternion::try_from(b).unwrap();
        let rotated = nb * na * nalgebra::Vector3::from(v);
        assert!((Vector3::from(rotated) - b * (a * v)).norm() < 1e-14);
    }

    #[test]
    fn matrix_to_smatrix_roundtrip() {
        let nm = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);
        let na: nalgebra::SMatrix<f64, 2, 2> = nm.into();
        assert_eq!(na[(0, 0)], 1.0);
        assert_eq!(na[(0, 1)], 2.0);
        assert_eq!(na[(1, 0)], 3.0);
        assert_eq!(na[(1, 1)], 4.0);
        let back: Matrix<f64, 2, 2> = na.into();
        assert_eq!(back, nm);
    }

    #[test]
    fn matrix_ref_roundtrip() {
        let nm = Matrix::new([[1.0_f64, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let na: nalgebra::SMatrix<f64, 2, 3> = (&nm).into();
        let back: Matrix<f64, 2, 3> = (&na).into();
        assert_eq!(back, nm);
    }

    #[test]
    fn vector_to_svector_roundtrip() {
        // Vector<T,N> = Matrix<T,N,1> and SVector<T,N> = SMatrix<T,N,1>:
        // From impls work directly, no transpose needed.
        use crate::Vector;
        let nv = Vector::from_array([1.0_f64, 2.0, 3.0]);
        let na: nalgebra::SVector<f64, 3> = nv.into();
        assert_eq!(na[0], 1.0);
        assert_eq!(na[1], 2.0);
        assert_eq!(na[2], 3.0);
        assert_eq!(na.nrows(), 3);
        assert_eq!(na.ncols(), 1);
        let back: Vector<f64, 3> = na.into();
        assert_eq!(back, nv);
    }

    #[test]
    fn vector_ref_roundtrip() {
        use crate::Vector;
        let nv = Vector::from_array([10.0_f32, 20.0, 30.0, 40.0]);
        let na: nalgebra::SMatrix<f32, 4, 1> = (&nv).into();
        let back: Vector<f32, 4> = (&na).into();
        assert_eq!(back, nv);
    }

    #[test]
    fn smatrix_matrix_ref_trait() {
        let na = nalgebra::SMatrix::<f64, 3, 3>::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
        assert_eq!(na.nrows(), 3);
        assert_eq!(na.ncols(), 3);
        assert_eq!(*MatrixRef::get(&na, 0, 0), 1.0);
        assert_eq!(*MatrixRef::get(&na, 1, 0), 4.0);
        assert_eq!(*MatrixRef::get(&na, 0, 1), 2.0);

        let col1 = MatrixRef::col_as_slice(&na, 1, 0);
        assert_eq!(col1, &[2.0, 5.0, 8.0]);

        let col2_from1 = MatrixRef::col_as_slice(&na, 2, 1);
        assert_eq!(col2_from1, &[6.0, 9.0]);
    }

    #[test]
    fn smatrix_matrix_mut_trait() {
        let mut na = nalgebra::SMatrix::<f64, 2, 2>::zeros();
        *MatrixMut::get_mut(&mut na, 0, 1) = 42.0;
        assert_eq!(na[(0, 1)], 42.0);

        let col = MatrixMut::col_as_mut_slice(&mut na, 0, 0);
        col[0] = 10.0;
        col[1] = 20.0;
        assert_eq!(na[(0, 0)], 10.0);
        assert_eq!(na[(1, 0)], 20.0);
    }

    #[test]
    fn lu_on_nalgebra_smatrix() {
        use crate::linalg::lu::lu_in_place;

        let mut na =
            nalgebra::SMatrix::<f64, 3, 3>::new(2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0);
        let mut perm = [0usize; 3];
        let result = lu_in_place(&mut na, &mut perm);
        assert!(result.is_ok());
    }

    #[test]
    fn cholesky_on_nalgebra_smatrix() {
        use crate::linalg::cholesky::cholesky_in_place;

        // SPD matrix: [[4, 2], [2, 3]]
        let mut na = nalgebra::SMatrix::<f64, 2, 2>::new(4.0, 2.0, 2.0, 3.0);
        let result = cholesky_in_place(&mut na);
        assert!(result.is_ok());
    }

    #[test]
    fn nonsquare_matrix_roundtrip() {
        let nm = Matrix::new([
            [1.0_f64, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ]);
        let na: nalgebra::SMatrix<f64, 3, 4> = nm.into();
        let back: Matrix<f64, 3, 4> = na.into();
        assert_eq!(back, nm);
    }

    #[test]
    fn i32_matrix_roundtrip() {
        let nm = Matrix::new([[1_i32, 2], [3, 4]]);
        let na: nalgebra::SMatrix<i32, 2, 2> = nm.into();
        let back: Matrix<i32, 2, 2> = na.into();
        assert_eq!(back, nm);
    }

    #[cfg(feature = "alloc")]
    mod dyn_tests {
        use super::{nalgebra, NalgebraView};
        use crate::dynmatrix::{DynMatrix, DynVector};
        use crate::traits::{MatrixMut, MatrixRef};

        #[test]
        fn dynamic_views_share_storage() {
            let mut a = DynMatrix::from_rows(2, 3, &[1, 2, 3, 4, 5, 6]);
            assert_eq!(a.as_nalgebra().as_ptr(), a.as_slice().as_ptr());
            a.as_nalgebra_mut()[(1, 2)] = 9;
            assert_eq!(a[(1, 2)], 9);
            let mut v = DynVector::from_slice(&[1, 2]);
            assert_eq!(v.as_nalgebra().as_ptr(), v.as_slice().as_ptr());
            let mut view: nalgebra::DVectorViewMut<'_, i32> = v.as_nalgebra_mut();
            *MatrixMut::get_mut(&mut view, 1, 0) = 7;
            assert_eq!(v[1], 7);
            let mut empty = DynMatrix::<i32>::zeros(0, 3);
            assert_eq!(empty.as_nalgebra_mut().shape(), (0, 3));
        }

        #[test]
        fn owned_conversions_preserve_buffers() {
            let m = DynMatrix::from_rows(2, 3, &[1, 2, 3, 4, 5, 6]);
            let ptr = m.as_slice().as_ptr();
            let na: nalgebra::DMatrix<_> = m.into();
            assert_eq!(ptr, na.as_slice().as_ptr());
            assert_eq!(na.as_slice(), &[1, 4, 2, 5, 3, 6]);
            let back = DynMatrix::from(na);
            assert_eq!(ptr, back.as_slice().as_ptr());
            assert_eq!(back.shape(), (2, 3));

            let v = DynVector::from_slice(&[1, 2, 3]);
            let ptr = v.as_slice().as_ptr();
            let na: nalgebra::DVector<_> = v.into();
            assert_eq!(ptr, na.as_slice().as_ptr());
            let back = DynVector::from(na);
            assert_eq!(ptr, back.as_slice().as_ptr());
            assert_eq!(back.as_slice(), &[1, 2, 3]);

            for (r, c) in [(0, 3), (2, 0)] {
                let m = DynMatrix::<i32>::from_slice(r, c, &[]);
                assert_eq!(DynMatrix::from(nalgebra::DMatrix::from(m)).shape(), (r, c));
            }
        }

        #[test]
        fn dynmatrix_to_dmatrix_roundtrip() {
            let dm = DynMatrix::from_rows(2, 3, &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let na: nalgebra::DMatrix<f64> = (&dm).into();
            assert_eq!(na.nrows(), 2);
            assert_eq!(na.ncols(), 3);
            assert_eq!(na[(0, 0)], 1.0);
            assert_eq!(na[(0, 2)], 3.0);
            assert_eq!(na[(1, 0)], 4.0);
            let back: DynMatrix<f64> = na.into();
            assert_eq!(back, dm);
        }

        #[test]
        fn dynvector_to_dvector_roundtrip() {
            let dv = DynVector::from_slice(&[1.0_f64, 2.0, 3.0]);
            let na: nalgebra::DVector<f64> = (&dv).into();
            assert_eq!(na.len(), 3);
            assert_eq!(na[0], 1.0);
            assert_eq!(na[2], 3.0);
            let back: DynVector<f64> = na.into();
            assert_eq!(back, dv);
        }

        #[test]
        fn dmatrix_matrix_ref_trait() {
            let na = nalgebra::DMatrix::from_row_slice(2, 3, &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
            assert_eq!(MatrixRef::nrows(&na), 2);
            assert_eq!(MatrixRef::ncols(&na), 3);
            assert_eq!(*MatrixRef::get(&na, 0, 0), 1.0);
            assert_eq!(*MatrixRef::get(&na, 1, 0), 4.0);
            assert_eq!(*MatrixRef::get(&na, 0, 2), 3.0);

            let col1 = MatrixRef::col_as_slice(&na, 1, 0);
            assert_eq!(col1, &[2.0, 5.0]);
        }

        #[test]
        fn dmatrix_matrix_mut_trait() {
            let mut na = nalgebra::DMatrix::zeros(3, 3);
            *MatrixMut::get_mut(&mut na, 1, 2) = 99.0;
            assert_eq!(na[(1, 2)], 99.0);

            let col = MatrixMut::col_as_mut_slice(&mut na, 0, 1);
            col[0] = 10.0;
            col[1] = 20.0;
            assert_eq!(na[(1, 0)], 10.0);
            assert_eq!(na[(2, 0)], 20.0);
        }

        #[test]
        fn lu_on_nalgebra_dmatrix() {
            use crate::linalg::lu::lu_in_place;

            let mut na = nalgebra::DMatrix::from_row_slice(
                3,
                3,
                &[2.0_f64, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0],
            );
            let mut perm = [0usize; 3];
            let result = lu_in_place(&mut na, &mut perm);
            assert!(result.is_ok());
        }
    }

    /// The claim the feature exists for: a value handed to another library
    /// through mint arrives intact. nalgebra's own mint conversions are the
    /// second hop, and numeris's direct `nalgebra` conversions the reference.
    #[cfg(all(feature = "mint", any(feature = "std", feature = "libm")))]
    mod nalgebra_cross {
        use super::nalgebra;
        use crate::{Matrix, Quaternion, Vector};

        #[test]
        fn vector_matches_direct_conversion() {
            let v = Vector::from_array([1.0_f64, -2.0, 3.5]);
            let direct: nalgebra::Vector3<f64> = v.into();

            let hop: mint::Vector3<f64> = v.into();
            let via_mint: nalgebra::Vector3<f64> = hop.into();
            assert_eq!(via_mint, direct);

            let hop: mint::Vector3<f64> = direct.into();
            assert_eq!(Vector::<f64, 3>::from(hop), v);
        }

        #[test]
        fn vector2_and_vector4_match_direct_conversion() {
            let v2 = Vector::from_array([1.0_f64, -2.0]);
            let hop: mint::Vector2<f64> = v2.into();
            assert_eq!(nalgebra::Vector2::from(hop), nalgebra::Vector2::from(v2));

            let v4 = Vector::from_array([1.0_f64, -2.0, 3.5, 4.0]);
            let hop: mint::Vector4<f64> = v4.into();
            assert_eq!(nalgebra::Vector4::from(hop), nalgebra::Vector4::from(v4));
        }

        #[test]
        fn point_roundtrip() {
            let v = Vector::from_array([1.0_f64, -2.0, 3.5]);
            let hop: mint::Point3<f64> = v.into();
            let p: nalgebra::Point3<f64> = hop.into();
            assert_eq!(p.coords, nalgebra::Vector3::from(v));

            let hop: mint::Point3<f64> = p.into();
            assert_eq!(Vector::<f64, 3>::from(hop), v);
        }

        /// Every shape nalgebra converts (it covers five of mint's nine, and
        /// only the column layout), from both mint layouts, in both directions.
        /// Asymmetric entries, so a transposed result cannot compare equal.
        macro_rules! matrix_test {
            ($name:ident, $r:literal, $c:literal, $col:ident, $row:ident) => {
                #[test]
                fn $name() {
                    let a = Matrix::<f64, $r, $c>::from_fn(|i, j| (10 * i + j) as f64);
                    let direct: nalgebra::SMatrix<f64, $r, $c> = a.into();

                    let hop: mint::$col<f64> = a.into();
                    assert_eq!(nalgebra::SMatrix::<f64, $r, $c>::from(hop), direct);
                    // nalgebra only speaks the column layout; mint turns a row
                    // matrix into one.
                    let hop: mint::$row<f64> = a.into();
                    let hop = mint::$col::from(hop);
                    assert_eq!(nalgebra::SMatrix::<f64, $r, $c>::from(hop), direct);

                    let hop: mint::$col<f64> = direct.into();
                    assert_eq!(Matrix::<f64, $r, $c>::from(hop), a);
                    let hop = mint::$row::from(hop);
                    assert_eq!(Matrix::<f64, $r, $c>::from(hop), a);
                }
            };
        }

        matrix_test!(matrix_2x2, 2, 2, ColumnMatrix2, RowMatrix2);
        matrix_test!(matrix_2x3, 2, 3, ColumnMatrix2x3, RowMatrix2x3);
        matrix_test!(matrix_3x3, 3, 3, ColumnMatrix3, RowMatrix3);
        matrix_test!(matrix_3x4, 3, 4, ColumnMatrix3x4, RowMatrix3x4);
        matrix_test!(matrix_4x4, 4, 4, ColumnMatrix4, RowMatrix4);

        fn test_quaternion() -> Quaternion<f64> {
            let axis = Vector::from_array([1.0_f64, 2.0, 3.0]);
            Quaternion::from_axis_angle(axis / axis.norm(), 0.7)
        }

        #[test]
        fn quaternion_components() {
            let q = test_quaternion();
            let hop: mint::Quaternion<f64> = q.into();
            let nq: nalgebra::Quaternion<f64> = hop.into();
            assert_eq!((nq.w, nq.i, nq.j, nq.k), (q.w, q.x, q.y, q.z));

            let hop: mint::Quaternion<f64> = nq.into();
            assert_eq!(Quaternion::from(hop), q);
        }

        /// Components arriving in the right slots is necessary but not the
        /// point: the converted quaternion must be the same rotation.
        #[test]
        fn quaternion_is_the_same_rotation() {
            let q = test_quaternion();
            let hop: mint::Quaternion<f64> = q.into();
            let nq = nalgebra::UnitQuaternion::from_quaternion(hop.into());

            let v = Vector::from_array([0.3_f64, -1.2, 2.0]);
            let rotated: nalgebra::Vector3<f64> = (q * v).into();
            assert!((nq * nalgebra::Vector3::from(v) - rotated).norm() < 1e-14);

            let hop: mint::ColumnMatrix3<f64> = q.to_rotation_matrix().into();
            let dcm: nalgebra::Matrix3<f64> = hop.into();
            assert!((nq.to_rotation_matrix().matrix() - dcm).norm() < 1e-14);
        }
    }
}
