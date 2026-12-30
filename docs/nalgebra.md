<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Using Numeris with nalgebra

You can keep your nalgebra matrices and call Numeris directly. Start with
[in-place LU, Cholesky or QR](linalg.md#in-place-factorization) if you already
own the input. If your data starts in Numeris, you can lend it to nalgebra
through a view or transfer ownership of a dynamic buffer.

## Choose your adapter

Match the Numeris feature to the nalgebra version already in your project.
To borrow Numeris storage as a nalgebra view, import the matching trait from `numeris`.

| nalgebra | Feature | View trait |
|---|---|---|
| 0.35 | `nalgebra-035` or `nalgebra` | `NalgebraView035` |
| 0.34 | `nalgebra-034` | `NalgebraView034` |
| 0.33 | `nalgebra-033` | `NalgebraView033` |

!!! tip "Upgrading to Numeris 0.8.0"
    The `nalgebra` feature now selects 0.35. If your project uses 0.33 or 0.34,
    switch to the matching versioned feature to avoid pulling in a second
    incompatible version. You can enable several adapters when you need them.

For example, if you already use nalgebra 0.34, keep that dependency and add
the Numeris line below.

```toml
[dependencies]
nalgebra = "0.34"
numeris = { version = "0.8", features = ["nalgebra-034"] }
```

## Factor a nalgebra matrix directly

Pass the matrix by mutable reference. Cholesky writes the factor into the
lower triangle and leaves the upper triangle unchanged. Copy the input first
if you need its original values later.

```rust
use nalgebra::Matrix2;
use numeris::linalg::cholesky_in_place;

let mut a = Matrix2::new(4.0_f64, 2.0, 2.0, 10.0);
let original = a;
cholesky_in_place(&mut a).unwrap();

let l = a.lower_triangle();
assert!((l * l.transpose() - original).norm() < 1e-12);
```

The same functions accept dynamic matrices and mutable submatrix views with
contiguous columns (row stride `U1`). Gaps between columns are fine.
See [in-place factorization](linalg.md#in-place-factorization) for the
scratch space and output layout of each algorithm.

See [measured costs for nalgebra matrices](performance.md#nalgebra-interoperability)
for in-place factorization, views, copies and buffer transfers.

## Borrow Numeris data in nalgebra

Use `as_nalgebra()` for a read-only view or `as_nalgebra_mut()` to write
through to the original matrix. Both borrow the existing elements.

```rust
use numeris::{NalgebraView034, SMatrix};

let mut a = SMatrix::new([[1.0_f64, 2.0], [3.0, 4.0]]);
a.as_nalgebra_mut().column_mut(0).scale_mut(2.0);

assert_eq!(a[(1, 0)], 6.0);
assert_eq!(a.as_nalgebra().trace(), 6.0);
```

If multiple view traits are in scope, select one explicitly with
`NalgebraView034::as_nalgebra(&a)`.

You can also pass a borrowed view to a function that expects nalgebra storage.
Here the factorization updates the original Numeris matrix.

```rust
use numeris::{NalgebraView034, SMatrix, linalg::cholesky_in_place};

let mut a = SMatrix::new([[4.0_f64, 2.0], [2.0, 10.0]]);
cholesky_in_place(&mut a.as_nalgebra_mut()).unwrap();
assert_eq!(a.as_nalgebra()[(1, 1)], 3.0);
```

## Transfer ownership or make a copy

Use `.into()` on an owned dynamic matrix or vector to move its backing
buffer between libraries. Converting a reference to an owned value copies
the elements instead.

```rust
let a = nalgebra::DMatrix::from_row_slice(2, 3, &[1, 2, 3, 4, 5, 6]);
let buffer = a.as_ptr();
let b: numeris::DMatrix<i32> = a.into();
assert_eq!(b.as_slice().as_ptr(), buffer);

let c: nalgebra::DMatrix<i32> = b.into();
assert_eq!(c.as_ptr(), buffer);
assert_eq!(c[(1, 2)], 6);
```

For fixed sizes, use `From` or `Into` to convert values.

```rust
let m = numeris::SMatrix::<_, 2, 3>::from_row_slice(&[1, 2, 3, 4, 5, 6]);
let a: nalgebra::SMatrix<i32, 2, 3> = m.into();
assert_eq!(a[(1, 2)], 6);
```

Numeris offers
familiar [matrix and vector aliases](matrix.md#nalgebra-interop) such as
`SMatrix`, `SVector` and `RowSVector` without an adapter. The [dynamic aliases](dynmatrix.md)
`DMatrix` and `DVector` require `alloc`.

## Quaternions and embedded targets

- [Raw quaternion conversions](quaternion.md#nalgebra-conversions) preserve
  components. Converting to `nalgebra::UnitQuaternion` with `try_from`
  normalizes finite, nonzero inputs and returns the original quaternion on failure.
- All three adapters support [`no_std`](no-std.md). Disable default features
  on both dependencies for bare metal. Fixed-size conversions and views work
  without a heap. Enable `alloc` for dynamic storage. Numeris forwards
  `alloc`, `libm`, `std` and `mint` to enabled adapters.
