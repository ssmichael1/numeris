//! Conversions between numeris and [`mint`] types.
//!
//! Enabled by the `mint` cargo feature. [`mint`] is a small crate of plain,
//! arithmetic-free math structs that exists only as an exchange format: nalgebra,
//! glam, cgmath, euclid and others each convert to and from it, so two libraries
//! can pass values to one another without depending on each other — or on a
//! particular version of each other. `mint` is `no_std` and has no dependencies,
//! so the feature works on embedded targets.
//!
//! # What converts
//!
//! `mint` only defines types of dimension 2, 3 and 4. Every conversion is a
//! `From` impl in both directions:
//!
//! | numeris | mint |
//! |---|---|
//! | `Vector<T, N>`, `N` = 2, 3, 4 | `Vector2` / `Vector3` / `Vector4` |
//! | `Vector<T, N>`, `N` = 2, 3 | `Point2` / `Point3` |
//! | `Matrix<T, R, C>`, `R`, `C` ∈ {2, 3, 4} | `ColumnMatrix{R}x{C}` and `RowMatrix{R}x{C}` |
//! | `Quaternion<T>` | `Quaternion` |
//!
//! [`mint::IntoMint`] is implemented as well, naming the default target:
//! `VectorN` for vectors, `ColumnMatrix…` for matrices (numeris storage is
//! column-major, so that conversion is a plain move), `Quaternion` for
//! quaternions. numeris has no separate point type, so a `Point` arrives as a
//! `Vector`; going the other way the target type picks which one you get.
//!
//! Larger and dynamic types (a 6-vector state, a 6×6 covariance, `DynMatrix`)
//! have no `mint` counterpart; use the `nalgebra` feature or a slice for those.
//! `mint::EulerAngles` is not covered either.
//!
//! # Conventions
//!
//! - `ColumnMatrix` and `RowMatrix` describe the same mathematical matrix and
//!   differ only in how it is laid out: `ColumnMatrix3 { x, y, z }` holds three
//!   columns, `RowMatrix3 { x, y, z }` three rows. Element `(i, j)` is preserved
//!   either way; nothing is transposed.
//! - numeris quaternions are scalar-first (`w, x, y, z`); `mint::Quaternion` is
//!   `{ v: {x, y, z}, s }`. The conversion maps `w ↔ s` by name, so the differing
//!   field order is not a concern. No normalization is applied.
//!
//! # Examples
//!
//! ```
//! # #[cfg(feature = "mint")] {
//! use numeris::{Matrix, Quaternion, Vector};
//!
//! let v = Vector::from_array([1.0_f64, 2.0, 3.0]);
//! let m: mint::Vector3<f64> = v.into();
//! assert_eq!((m.x, m.y, m.z), (1.0, 2.0, 3.0));
//! let back: Vector<f64, 3> = m.into();
//! assert_eq!(back, v);
//!
//! // Rows in, columns out: `x` is the first column.
//! let a = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);
//! let c: mint::ColumnMatrix2<f64> = a.into();
//! assert_eq!((c.x.x, c.x.y), (1.0, 3.0));
//!
//! let q = Quaternion::new(1.0_f64, 0.0, 0.0, 0.0);
//! let mq: mint::Quaternion<f64> = q.into();
//! assert_eq!(mq.s, 1.0);
//! # }
//! ```
//!
//! Handing a value to another library is two hops, with the `mint` type named
//! in the middle. Shown for nalgebra, which needs its own `convert-mint` feature
//! (numeris turns that on when its `mint` and `nalgebra` features are both
//! enabled):
//!
//! ```
//! # #[cfg(all(feature = "mint", feature = "nalgebra"))] {
//! let v = numeris::Vector::from_array([1.0_f64, 2.0, 3.0]);
//! let m: mint::Vector3<f64> = v.into();
//! let n: nalgebra::Vector3<f64> = m.into();
//! assert_eq!(n, nalgebra::Vector3::new(1.0, 2.0, 3.0));
//! # }
//! ```
//!
//! The other library may cover less of `mint` than numeris does: nalgebra
//! converts vectors, points, quaternions and five `ColumnMatrix` shapes (2×2,
//! 2×3, 3×3, 3×4, 4×4) and no `RowMatrix`; `mint` itself turns a row matrix
//! into a column one.

use crate::{Matrix, Quaternion};

// ── Vectors and points ─────────────────────────────────────────────
//
// `Vector<T, N>` is `Matrix<T, N, 1>`, stored as `[[T; N]; 1]`: the single
// column is exactly the `[T; N]` mint converts to and from.

macro_rules! mint_vector {
    ($($mint:ident => $n:literal),* $(,)?) => {$(
        impl<T> From<Matrix<T, $n, 1>> for mint::$mint<T> {
            #[inline]
            fn from(v: Matrix<T, $n, 1>) -> Self {
                let [col] = v.data;
                col.into()
            }
        }

        impl<T> From<mint::$mint<T>> for Matrix<T, $n, 1> {
            #[inline]
            fn from(v: mint::$mint<T>) -> Self {
                Matrix { data: [v.into()] }
            }
        }
    )*};
}

mint_vector!(
    Vector2 => 2,
    Vector3 => 3,
    Vector4 => 4,
    Point2 => 2,
    Point3 => 3,
);

macro_rules! mint_vector_into_mint {
    ($($mint:ident => $n:literal),* $(,)?) => {$(
        impl<T> mint::IntoMint for Matrix<T, $n, 1> {
            type MintType = mint::$mint<T>;
        }
    )*};
}

mint_vector_into_mint!(Vector2 => 2, Vector3 => 3, Vector4 => 4);

// ── Matrices ───────────────────────────────────────────────────────
//
// `mint::ColumnMatrix{R}x{C}` is C columns of R elements and converts to and
// from `[[T; R]; C]` — numeris's own storage, so that direction is a move.
// `mint::RowMatrix{R}x{C}` is R rows of C elements, `[[T; C]; R]`, the layout
// `Matrix::new` takes.

macro_rules! mint_matrix {
    ($(($r:literal, $c:literal) => $col:ident, $row:ident);* $(;)?) => {$(
        impl<T> From<Matrix<T, $r, $c>> for mint::$col<T> {
            #[inline]
            fn from(m: Matrix<T, $r, $c>) -> Self {
                m.data.into()
            }
        }

        impl<T> From<mint::$col<T>> for Matrix<T, $r, $c> {
            #[inline]
            fn from(m: mint::$col<T>) -> Self {
                Matrix { data: m.into() }
            }
        }

        impl<T: Copy> From<Matrix<T, $r, $c>> for mint::$row<T> {
            #[inline]
            fn from(m: Matrix<T, $r, $c>) -> Self {
                let rows: [[T; $c]; $r] =
                    core::array::from_fn(|i| core::array::from_fn(|j| m.data[j][i]));
                rows.into()
            }
        }

        impl<T: Copy> From<mint::$row<T>> for Matrix<T, $r, $c> {
            #[inline]
            fn from(m: mint::$row<T>) -> Self {
                Matrix::new(m.into())
            }
        }

        impl<T> mint::IntoMint for Matrix<T, $r, $c> {
            type MintType = mint::$col<T>;
        }
    )*};
}

mint_matrix!(
    (2, 2) => ColumnMatrix2, RowMatrix2;
    (2, 3) => ColumnMatrix2x3, RowMatrix2x3;
    (2, 4) => ColumnMatrix2x4, RowMatrix2x4;
    (3, 2) => ColumnMatrix3x2, RowMatrix3x2;
    (3, 3) => ColumnMatrix3, RowMatrix3;
    (3, 4) => ColumnMatrix3x4, RowMatrix3x4;
    (4, 2) => ColumnMatrix4x2, RowMatrix4x2;
    (4, 3) => ColumnMatrix4x3, RowMatrix4x3;
    (4, 4) => ColumnMatrix4, RowMatrix4;
);

// ── Quaternion ─────────────────────────────────────────────────────

impl<T> From<Quaternion<T>> for mint::Quaternion<T> {
    #[inline]
    fn from(q: Quaternion<T>) -> Self {
        mint::Quaternion {
            v: mint::Vector3 {
                x: q.x,
                y: q.y,
                z: q.z,
            },
            s: q.w,
        }
    }
}

impl<T> From<mint::Quaternion<T>> for Quaternion<T> {
    #[inline]
    fn from(q: mint::Quaternion<T>) -> Self {
        Quaternion {
            w: q.s,
            x: q.v.x,
            y: q.v.y,
            z: q.v.z,
        }
    }
}

impl<T> mint::IntoMint for Quaternion<T> {
    type MintType = mint::Quaternion<T>;
}

// ── Tests ──────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use crate::{Matrix, Quaternion, Vector};
    use mint::IntoMint;

    /// Convert through `IntoMint`'s associated type, as a generic consumer would.
    fn to_mint<V: IntoMint>(v: V) -> V::MintType {
        v.into()
    }

    #[test]
    fn vector_roundtrip() {
        let v2 = Vector::from_array([1.0_f64, 2.0]);
        let m2: mint::Vector2<f64> = v2.into();
        assert_eq!((m2.x, m2.y), (1.0, 2.0));
        assert_eq!(Vector::<f64, 2>::from(m2), v2);

        let v3 = Vector::from_array([1.0_f32, 2.0, 3.0]);
        let m3: mint::Vector3<f32> = v3.into();
        assert_eq!((m3.x, m3.y, m3.z), (1.0, 2.0, 3.0));
        assert_eq!(Vector::<f32, 3>::from(m3), v3);

        let v4 = Vector::from_array([1_i32, 2, 3, 4]);
        let m4: mint::Vector4<i32> = v4.into();
        assert_eq!((m4.x, m4.y, m4.z, m4.w), (1, 2, 3, 4));
        assert_eq!(Vector::<i32, 4>::from(m4), v4);
    }

    #[test]
    fn point_roundtrip() {
        let v2 = Vector::from_array([1.0_f64, 2.0]);
        let p2: mint::Point2<f64> = v2.into();
        assert_eq!((p2.x, p2.y), (1.0, 2.0));
        assert_eq!(Vector::<f64, 2>::from(p2), v2);

        let v3 = Vector::from_array([1.0_f64, 2.0, 3.0]);
        let p3: mint::Point3<f64> = v3.into();
        assert_eq!((p3.x, p3.y, p3.z), (1.0, 2.0, 3.0));
        assert_eq!(Vector::<f64, 3>::from(p3), v3);
    }

    #[test]
    fn column_matrix_holds_columns() {
        let a = Matrix::new([[1.0_f64, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let c: mint::ColumnMatrix3<f64> = a.into();
        // `y` is the second column.
        assert_eq!((c.y.x, c.y.y, c.y.z), (2.0, 5.0, 8.0));
        assert_eq!(Matrix::<f64, 3, 3>::from(c), a);
    }

    #[test]
    fn row_matrix_holds_rows() {
        let a = Matrix::new([[1.0_f64, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let r: mint::RowMatrix3<f64> = a.into();
        // `y` is the second row.
        assert_eq!((r.y.x, r.y.y, r.y.z), (4.0, 5.0, 6.0));
        assert_eq!(Matrix::<f64, 3, 3>::from(r), a);
    }

    #[test]
    fn row_and_column_forms_agree() {
        // mint's own Row ↔ Column conversion must land on the same numeris matrix.
        let a = Matrix::new([[1.0_f64, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]);
        let c: mint::ColumnMatrix2x4<f64> = a.into();
        let r: mint::RowMatrix2x4<f64> = a.into();
        assert_eq!(mint::RowMatrix2x4::from(c), r);
        assert_eq!(mint::ColumnMatrix2x4::from(r), c);
    }

    /// Every shape, with distinct elements so a swapped index cannot hide.
    macro_rules! shape_test {
        ($name:ident, $r:literal, $c:literal, $col:ident, $row:ident) => {
            #[test]
            fn $name() {
                let a = Matrix::<i32, $r, $c>::from_fn(|i, j| (10 * i + j) as i32);

                let c: mint::$col<i32> = a.into();
                let cols: [[i32; $r]; $c] = c.into();
                for i in 0..$r {
                    for j in 0..$c {
                        assert_eq!(cols[j][i], a[(i, j)]);
                    }
                }
                assert_eq!(Matrix::<i32, $r, $c>::from(c), a);

                let r: mint::$row<i32> = a.into();
                let rows: [[i32; $c]; $r] = r.into();
                for i in 0..$r {
                    for j in 0..$c {
                        assert_eq!(rows[i][j], a[(i, j)]);
                    }
                }
                assert_eq!(Matrix::<i32, $r, $c>::from(r), a);
            }
        };
    }

    shape_test!(shape_2x2, 2, 2, ColumnMatrix2, RowMatrix2);
    shape_test!(shape_2x3, 2, 3, ColumnMatrix2x3, RowMatrix2x3);
    shape_test!(shape_2x4, 2, 4, ColumnMatrix2x4, RowMatrix2x4);
    shape_test!(shape_3x2, 3, 2, ColumnMatrix3x2, RowMatrix3x2);
    shape_test!(shape_3x3, 3, 3, ColumnMatrix3, RowMatrix3);
    shape_test!(shape_3x4, 3, 4, ColumnMatrix3x4, RowMatrix3x4);
    shape_test!(shape_4x2, 4, 2, ColumnMatrix4x2, RowMatrix4x2);
    shape_test!(shape_4x3, 4, 3, ColumnMatrix4x3, RowMatrix4x3);
    shape_test!(shape_4x4, 4, 4, ColumnMatrix4, RowMatrix4);

    #[test]
    fn quaternion_roundtrip() {
        let q = Quaternion::new(1.0_f64, 2.0, 3.0, 4.0);
        let m: mint::Quaternion<f64> = q.into();
        assert_eq!(m.s, 1.0);
        assert_eq!((m.v.x, m.v.y, m.v.z), (2.0, 3.0, 4.0));
        assert_eq!(Quaternion::from(m), q);
    }

    #[test]
    fn into_mint_targets() {
        let v: mint::Vector3<f64> = to_mint(Vector::from_array([1.0_f64, 2.0, 3.0]));
        assert_eq!(v.z, 3.0);

        let m: mint::ColumnMatrix2<f64> = to_mint(Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]));
        assert_eq!(m.y.x, 2.0);

        let q: mint::Quaternion<f64> = to_mint(Quaternion::new(1.0_f64, 0.0, 0.0, 0.0));
        assert_eq!(q.s, 1.0);
    }

    /// The claim the feature exists for: a value handed to another library
    /// through mint arrives intact. nalgebra's own mint conversions are the
    /// second hop, and numeris's direct `nalgebra` conversions the reference.
    #[cfg(feature = "nalgebra")]
    mod nalgebra_cross {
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
