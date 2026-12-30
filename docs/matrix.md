<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Matrix

`Matrix<T, M, N>` is the core fixed-size matrix type — stack-allocated, const-generic, column-major storage.

## Storage Layout

```
Matrix<T, M, N>  →  [[T; M]; N]   (N columns, each of length M)
```

Element `(row, col)` is at `data[col][row]`. This is **column-major** (Fortran / LAPACK order), which makes column-oriented inner loops — AXPY, Householder reflections, dot products — operate on contiguous memory.

`Matrix::new()` accepts **row-major** input (as you'd write on paper) and transposes internally:

```rust
use numeris::Matrix;

// Written as rows, stored column-major
let a: Matrix<f64, 2, 3> = Matrix::new([
    [1.0, 2.0, 3.0],   // row 0
    [4.0, 5.0, 6.0],   // row 1
]);
assert_eq!(a[(0, 2)], 3.0);  // row 0, col 2
assert_eq!(a[(1, 0)], 4.0);  // row 1, col 0
```

## Constructors

```rust
use numeris::{Matrix, Matrix3};

// From row-major nested array
let a = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);

// All zeros / all ones / identity
let z = Matrix::<f64, 3, 3>::zeros();
let o = Matrix::<f64, 2, 4>::ones();
let id = Matrix3::<f64>::eye();

// From function f(row, col)
let m = Matrix::<f64, 3, 3>::from_fn(|r, c| (r * 3 + c) as f64);

// From column-major slice
let data = [1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0]; // col0=[1,4], col1=[2,5], col2=[3,6]
let m = Matrix::<f64, 2, 3>::from_col_slice(&data);
```

## Indexing

```rust
let a = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);

// Element access
let v = a[(0, 1)];        // row 0, col 1 → 2.0

// Row / column access
let row = a.row(0);       // Matrix<f64, 1, 2>
let col = a.col(1);       // Matrix<f64, 2, 1>

// Mutable element
let mut b = a;
b[(1, 0)] = 99.0;
```

## Arithmetic

```rust
use numeris::{Matrix, Vector};

let a = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);
let b = Matrix::new([[5.0_f64, 6.0], [7.0, 8.0]]);

// Matrix operations
let c = a + b;              // element-wise add
let d = a - b;              // element-wise subtract
let e = a * b;              // matrix multiply (2×2 * 2×2)
let f = -a;                 // negation

// Scalar operations
let g = a * 2.0;
let h = a / 2.0;

// Matrix-vector multiply
let v = Vector::from_array([1.0_f64, 0.0]);
let w = a * v;       // a * v → Vector<f64, 2>

// Transpose
let at = a.transpose();     // Matrix<f64, 2, 2>

// Element-wise multiply / divide
let p = a.element_mul(&b);
let q = a.element_div(&b);
```

## Square Matrix Operations

```rust
use numeris::Matrix3;

let m = Matrix3::new([[4.0_f64, 2.0, 0.0], [2.0, 3.0, 1.0], [0.0, 1.0, 2.0]]);

let tr = m.trace();          // sum of diagonal = 9.0
let d  = m.det();            // determinant (via LU for N>4, direct formula for N≤4)
let dg = m.diag();           // diagonal as Vector<f64, 3>
let p2 = m.pow(2);           // matrix power (integer exponent)
let sym = m.is_symmetric();  // true/false

// Construct diagonal matrix
let v = numeris::Vector::from_array([1.0_f64, 2.0, 3.0]);
let d = Matrix3::from_diag(&v);
```

## Norms

For complex floating-point values, `norm_squared()` and
`frobenius_norm_squared()` sum squared magnitudes. For example, the vector
`[1, i]` has squared norm `2 + 0i`, while its unconjugated dot product
with itself is zero.
Euclidean and Frobenius norms use `hypot` when squaring the components
causes overflow or underflow.

$$
\|A\|_F = \sqrt{\sum_{i,j} |a_{ij}|^2},
\qquad
\|A\|_\infty = \max_i \sum_j |a_{ij}|,
\qquad
\|A\|_1 = \max_j \sum_i |a_{ij}|,
$$

the Frobenius norm, the maximum absolute row sum, and the maximum absolute
column sum respectively.

```rust
let a = Matrix::new([[3.0_f64, 0.0], [4.0, 0.0]]);

let frob = a.frobenius_norm();  // √(9+16) = 5.0
let inf  = a.norm_inf();        // max row sum = 4.0
let one  = a.norm_one();        // max col sum = 7.0
```

## Vectors

`Vector<T, N>` is a column vector — a type alias for `Matrix<T, N, 1>`, matching nalgebra's convention. Single-index access: `v[i]`.

```rust
use numeris::{Vector, Vector3};

let v = Vector::from_array([3.0_f64, 4.0, 0.0]);
let u = Vector::from_array([1.0_f64, 0.0, 0.0]);

let d   = v.dot(&u);           // 3.0
let n   = v.norm();            // 5.0
let n1  = v.norm_l1();         // 7.0
let hat = v.normalize();       // unit vector

let cross = v.cross(&u);       // 3D cross product → Vector3<f64>
let outer = v.outer(&u);       // outer product → Matrix<f64, 3, 3>
```

Use `try_normalize()` when a direction might be undefined, for example when
two points coincide. It returns `None` for an exactly zero norm, including
empty vectors. There is no tolerance cutoff. Use `normalize()` when you know
the vector is nonzero and want a panic if that assumption fails.

```rust
use numeris::Vector;

let start = Vector::from_array([1.0_f64, 2.0]);
let end = Vector::from_array([1.0_f64, 2.0]);
let direction = (end - start).try_normalize();
assert!(direction.is_none());
```

### nalgebra interop

Already have a nalgebra matrix? [Use it directly with Numeris](nalgebra.md#factor-a-nalgebra-matrix-directly)
or [transfer a dynamic buffer](nalgebra.md#transfer-ownership-or-make-a-copy).

`SMatrix<T, R, C>`, `SVector<T, N>` and `RowSVector<T, N>` alias
`Matrix<T, R, C>`, `Matrix<T, N, 1>` and `Matrix<T, 1, N>` without any extra features.
Both slice constructors require exactly one value per element.

```rust
use numeris::SMatrix;
let a = SMatrix::<_, 2, 3>::from_row_slice(&[1, 2, 3, 4, 5, 6]);
assert_eq!(a.shape(), (2, 3));
assert_eq!(a, SMatrix::from_column_slice(&[1, 4, 2, 5, 3, 6]));
```

For direct conversion to and from nalgebra, use `nalgebra-033` for 0.33,
`nalgebra-034` for 0.34, or `nalgebra-035` (also called `nalgebra`) for 0.35.
You can enable multiple versions together. Fixed-size adapters work with
`default-features = false`, including on targets without an allocator.
Import the matching extension trait to borrow a matrix or vector as a nalgebra
view. Each trait preserves the original dimensions and lifetime.

| nalgebra | Trait |
|---|---|
| 0.33 | `numeris::NalgebraView033` |
| 0.34 | `numeris::NalgebraView034` |
| 0.35 | `numeris::NalgebraView035` |

```rust
use numeris::{NalgebraView035, SMatrix};
let mut m = SMatrix::new([[1, 2, 3], [4, 5, 6]]);
let view = m.as_nalgebra();
assert_eq!(view.as_ptr(), m.as_slice().as_ptr());
m.as_nalgebra_mut()[(1, 2)] = 9;
assert_eq!(m[(1, 2)], 9);
```

If multiple traits are in scope, use `NalgebraView035::as_nalgebra(&m)`
to select one explicitly. In the other direction, [in-place factorizations](linalg.md#in-place-factorization)
accept nalgebra matrices and mutable views with row stride `U1`. A submatrix
can have gaps between columns.

### Approximate equality

Enable `approx` and add `approx = "0.5"` to your dependencies to use its
assertion macros. Each component uses the scalar's comparison and default
tolerances. Dynamic shapes must match, even when element counts are equal.
Quaternion comparisons check all four components, so opposite signs compare
as different values even when they describe the same rotation.

```rust
use numeris::Vector;
let a = Vector::from_array([1.0_f64, 2.0]);
let b = Vector::from_array([1.0, 2.0 + 1e-10]);
approx::assert_relative_eq!(a, b, max_relative = 1e-9);
```

### mint interop

With the `mint` feature, vectors, small matrices and quaternions convert to and from the [mint](https://docs.rs/mint) exchange types with `From`/`Into`. Because nalgebra, glam and cgmath each convert to mint too, this passes values to those libraries without depending on a particular version of them.

```rust
use numeris::{Matrix, Quaternion, Vector};

let v = Vector::from_array([1.0_f64, 2.0, 3.0]);
let m: mint::Vector3<f64> = v.into();
let back: Vector<f64, 3> = m.into();

// ColumnMatrix3 { x, y, z } holds columns, RowMatrix3 { x, y, z } holds rows;
// element (i, j) is the same either way.
let a = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);
let c: mint::ColumnMatrix2<f64> = a.into();
let r: mint::RowMatrix2<f64> = a.into();

// numeris is scalar-first (w, x, y, z); mint is { v, s }. Mapped by name.
let q: mint::Quaternion<f64> = Quaternion::new(1.0, 0.0, 0.0, 0.0).into();
```

| numeris | mint |
|---|---|
| `Vector<T, N>`, N = 2, 3, 4 | `Vector2`, `Vector3`, `Vector4` |
| `Vector<T, N>`, N = 2, 3 | `Point2`, `Point3` |
| `Matrix<T, R, C>`, R, C ∈ {2, 3, 4} | `ColumnMatrix…`, `RowMatrix…` |
| `Quaternion<T>` | `Quaternion` |

mint stops at dimension 4 and has no dynamic types, so a 6-vector or a `DynMatrix` goes through the `nalgebra` feature or a slice instead.

## Block Operations

```rust
use numeris::{Matrix, Matrix3};

let big = Matrix3::new([
    [1.0_f64, 2.0, 3.0],
    [4.0,     5.0, 6.0],
    [7.0,     8.0, 9.0],
]);

// Extract sub-block starting at (row_start, col_start), size M×N
let sub: Matrix<f64, 2, 2> = big.block::<2, 2>(0, 0); // [[1,2],[4,5]]

// Extract top-left / top-right / bottom-left / bottom-right corners
let tl: Matrix<f64, 2, 2> = big.top_left::<2, 2>();
let tr: Matrix<f64, 2, 1> = big.top_right::<2, 1>();

// Head / tail for vectors
use numeris::Vector;
let v = Vector::from_array([1.0_f64, 2.0, 3.0, 4.0, 5.0]);
let h: numeris::Vector<f64, 3> = v.head::<3>();   // [1, 2, 3]
let t: numeris::Vector<f64, 2> = v.tail::<2>();   // [4, 5]

// Insert sub-block
let mut m = Matrix3::<f64>::zeros();
let patch = Matrix::<f64, 2, 2>::new([[9.0, 8.0], [7.0, 6.0]]);
m.set_block(1, 1, &patch);
```

## Size Aliases

Square matrices and vectors up to 6×6:

| Square | Rectangular (examples) | Vectors |
|---|---|---|
| `Matrix1<T>` | `Matrix2x3<T>` | `Vector1<T>` |
| `Matrix2<T>` | `Matrix3x4<T>` | `Vector2<T>` |
| `Matrix3<T>` | `Matrix4x6<T>` | `Vector3<T>` |
| … up to `Matrix6<T>` | All M×N for M,N ∈ 1..=6, M≠N | … `Vector6<T>` |

```rust
use numeris::{Matrix3, Matrix4x3, Vector3};

let rot: Matrix3<f64>     = Matrix3::eye();
let pts: Matrix4x3<f64>   = Matrix4x3::zeros();   // 4 rows, 3 cols
let v:   Vector3<f64>     = Vector3::from_array([1.0, 2.0, 3.0]);
```

## Utilities

```rust
let a = Matrix::new([[1.0_f64, -2.0], [-3.0, 4.0]]);

let s = a.sum();        // sum of all elements = 0.0
let b = a.abs();        // element-wise abs → [[1,2],[3,4]]
let c = a.map(|x| x * x);  // element-wise map

// Row/column swap
let mut m = Matrix3::<f64>::eye();
m.swap_rows(0, 2);
m.swap_cols(0, 1);

// As flat slice (column-major order)
let s: &[f64] = a.as_slice();
```

## Iteration

```rust
let a = Matrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);

for val in a.iter() {
    // visits in column-major order: 1.0, 3.0, 2.0, 4.0
}

for val in a {    // IntoIterator, consumes a
    // same order
}
```

## Linear Algebra

Linear algebra operations are documented on the [Linalg](linalg.md) page. Convenience methods available directly on `Matrix`:

```rust
let a = Matrix::new([[4.0_f64, 2.0], [2.0, 3.0]]);

let lu   = a.lu().unwrap();
let chol = a.cholesky().unwrap();
let qr   = a.qr().unwrap();
let svd  = a.svd().unwrap();
let eig  = a.eig_symmetric().unwrap();
let sch  = a.schur().unwrap();

let inv  = a.inverse().unwrap();
let det  = a.det();
let (re, im) = a.eigenvalues().unwrap();
```
