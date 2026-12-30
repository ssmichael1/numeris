<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Getting Started

Add Numeris to a Rust project, choose features and run your first matrix calculation.

!!! tip "Starting with an existing nalgebra project?"
    [Choose the adapter for nalgebra 0.33, 0.34 or 0.35](nalgebra.md#choose-your-adapter)
    and run a Numeris factorization on your existing matrix.

## Installation

Run `cargo new numeris-demo`, then `cd numeris-demo`. Add this line under the existing
`[dependencies]` heading in `Cargo.toml`. Numeris requires Rust 1.89 or later.

```toml
numeris = "0.8"
```

## Solve a linear system

Replace `src/main.rs` with this example and run `cargo run`.

```rust
use numeris::{Matrix, Vector};

fn main() {
    let a = Matrix::new([[3.0_f64, 1.0], [1.0, 2.0]]);
    let b = Vector::from_array([9.0, 8.0]);
    let x = a.solve(&b).expect("the matrix is invertible");

    assert!((a * x - b).norm() < 1e-12);
    println!("x = [{}, {}]", x[0], x[1]); // approximately [2, 3]
}
```

The solution satisfies $3x_0 + x_1 = 9$ and $x_0 + 2x_1 = 8$.
The assertion checks how closely the solution reproduces the right-hand side.
For repeated solves with the same matrix, [factor it once with LU](linalg.md#lu-decomposition).

## Choose a matrix type

| Your data | Type | Alternative name |
|---|---|---|
| Fixed rows and columns | `Matrix<T, M, N>` | `SMatrix<T, M, N>` |
| Fixed column vector | `Vector<T, N>` | `SVector<T, N>` |
| Runtime rows and columns | `DynMatrix<T>` | `DMatrix<T>` |
| Runtime column vector | `DynVector<T>` | `DVector<T>` |

Fixed sizes use stack storage. Dynamic sizes require `alloc`, enabled by default.
The alternative names are available in Numeris 0.8.0 without a nalgebra dependency.
See [nalgebra](nalgebra.md) and [mint](matrix.md#mint-interop) for conversions.

`Matrix::new` and `DynMatrix::from_rows` accept rows. Both types store columns contiguously.
Use zero-based `(row, column)` indices for matrices and a single index for vectors.
The following snippets can run inside `main`.

### Matrix arithmetic

```rust
use numeris::{Matrix, Vector, Matrix3};

// Matrix creation — new() takes row-major input, stores column-major
let a = Matrix::new([
    [1.0_f64, 2.0, 3.0],
    [4.0,     5.0, 6.0],
    [7.0,     8.0, 9.0],
]);

// Size aliases
let id: Matrix3<f64> = Matrix3::eye();
let z: Matrix3<f64>  = Matrix3::zeros();

// Arithmetic
let b = a * id;          // matrix multiply
let c = a + &b;          // element-wise add
let d = a * 2.0;         // scalar multiply

// Vectors
let v = Vector::from_array([1.0_f64, 0.0, 0.0]);
let w = a * v;    // A * v (matrix-vector)
let dot = v.dot(&w);

// Indexing
let elem = a[(1, 2)];    // row 1, col 2 = 6.0
```

### Dynamic matrices

```rust
use numeris::{DynMatrix, DynVector};

let a = DynMatrix::from_rows(3, 3, &[
    2.0_f64, 1.0, -1.0,
    -3.0,   -1.0,  2.0,
    -2.0,    1.0,  2.0,
]);
let b = DynVector::from_slice(&[8.0, -11.0, -3.0]);
let x = a.solve(&b).unwrap();
assert!((x[0] - 2.0).abs() < 1e-12);
```

See [Matrix](matrix.md) and [DynMatrix](dynmatrix.md) for examples of slicing, conversions and solving systems.

## Prelude

The `prelude` module re-exports common types and traits so you can get started quickly:

```rust
use numeris::prelude::*;
use numeris::{matrix, vector};

let m = matrix![1.0, 2.0; 3.0, 4.0];
let v = vector![1.0_f64, 2.0];
let r = m * v;
```

The prelude includes `Matrix`, `Vector`, all size aliases (`Matrix1`–`Matrix6`, `Vector1`–`Vector6`), scalar traits (`Scalar`, `FloatScalar`, `LinalgScalar`), `LinalgError`, and `Quaternion`.

## Macros

Two convenience macros for constructing matrices and vectors:

```rust
use numeris::{matrix, vector};

// matrix! uses MATLAB-like syntax: semicolons separate rows
let m = matrix![1.0, 2.0, 3.0; 4.0, 5.0, 6.0];  // 2×3
let s = matrix![42.0];                              // 1×1

// vector! creates a column vector (N×1)
let v = vector![1.0_f64, 2.0, 3.0];
```

!!! note
    `matrix!` and `vector!` are `#[macro_export]` macros at the crate root. Import them with `use numeris::{matrix, vector};` — they are **not** included in the prelude.

## Integrate a differential equation

To try an optional module, update the existing `[dependencies]` section to enable `ode`.

```toml
[dependencies]
numeris = { version = "0.8", features = ["ode"] }
```

This harmonic oscillator returns to its starting position after one period.

```rust
use numeris::ode::{AdaptiveSettings, RKAdaptive, RKTS54};
use numeris::Vector;

fn main() {
    let y0 = Vector::from_array([1.0_f64, 0.0]);
    let sol = RKTS54::integrate(
        0.0, std::f64::consts::TAU, &y0,
        |_t, y| Vector::from_array([y[1], -y[0]]),
        &AdaptiveSettings::default(),
    ).unwrap();

    assert!((sol.y - y0).norm() < 1e-6);
}
```

See [ODE integration](ode.md) for solver selection, tolerances and dense output.

## Cargo features

The default `std` feature enables `alloc`. Add optional modules by name in your dependency's `features` list.

| Feature | Default | What it enables |
|---|---|---|
| `std` | Yes | Standard library math, `alloc` and dense output when `ode` is enabled. |
| `alloc` | Via `std` | Dynamic matrices and vectors, plus heap-backed variants of enabled modules. |
| `ode` | No | Fixed-step and adaptive integration, including stiff systems. |
| `optim` | No | Root finding, BFGS and nonlinear least squares. |
| `quad` | No | Gauss–Legendre, adaptive Simpson and composite integration. |
| `interp` | No | Linear, Hermite, Lagrange, cubic spline and bilinear interpolation. |
| `fft` | No | Fixed-size real and complex FFTs. Runtime plans, 2D transforms and convolution require `alloc`. Re-exports `Complex`. |
| `control` | No | IIR filters, PID control and tuning, lead/lag compensators. |
| `imageproc` | No | Image processing on `DynMatrix`. Enables `alloc`. |
| `estimate` | No | Kalman filters, RTS smoothing and batch least squares. Enables `alloc`. |
| `special` | No | Gamma, beta, error functions and related functions. |
| `stats` | No | Ten probability distributions. Enables `special`. |
| `complex` | No | Complex matrix arithmetic, LU, QR, Cholesky, SVD and Hermitian eigendecomposition. Schur requires real inputs. |
| `libm` | No | Forwards `libm` to enabled numeric dependencies. The core already enables it on `num-traits`. |
| `nalgebra` | No | Selects `nalgebra-035` for nalgebra 0.35. |
| `nalgebra-033`, `nalgebra-034`, `nalgebra-035` | No | Matrix, vector and quaternion conversions for the matching minor version. Dynamic types require `alloc`. |
| `mint` | No | Conversions for small vectors, points, matrices and quaternions. |
| `approx` | No | Component-wise approximate comparisons for matrices, vectors and quaternions. |
| `serde` | No | Serialization with row-major matrices and flat vectors. Each dynamic matrix row must match the declared width. |
| `rayon` | No | Parallel image filters, 2D FFT batches and explicit parallel differentiation routines. Enables `std`. |
| `runtime-dispatch` | No | Runtime CPU detection for wider x86_64 SIMD kernels. Enables `std`. |
| `all` | No | All modules with the nalgebra 0.35 adapter. Cargo's `--all-features` enables all three adapters. |

To enable every module, replace the Numeris line under `[dependencies]` with the following.

```toml
numeris = { version = "0.8", features = ["all"] }
```

## Build variants

When working **in the Numeris repository**, use these commands to check specific builds.

```bash
cargo build
cargo build --features all
cargo build --no-default-features
cargo build --no-default-features --features alloc
cargo build --features imageproc,rayon
```

For application settings, see [embedded targets](no-std.md), [SIMD and runtime dispatch](simd.md)
and [parallelism](performance.md#parallelism-rayon).
