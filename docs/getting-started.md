# Getting Started

## Installation

Add numeris to your `Cargo.toml`:

```toml
[dependencies]
numeris = "0.6"
```

The default feature is `std` (which implies `alloc`). To enable additional modules, list them explicitly:

```toml
[dependencies]
numeris = { version = "0.7", features = ["ode", "optim", "control", "estimate", "interp", "special", "stats", "complex"] }

# Or enable everything at once:
numeris = { version = "0.7", features = ["all"] }
```

## Cargo Features

| Feature | Default | Description |
|---|---|---|
| `std` | **yes** | Implies `alloc`. Uses hardware FPU via system libm. Full float speed. |
| `alloc` | via `std` | Enables `DynMatrix` / `DynVector` (heap-allocated, runtime-sized). |
| `ode` | no | ODE integration — RK4, 7 adaptive solvers, RODAS4 stiff solver. |
| `optim` | no | Optimization — root finding, BFGS, Gauss-Newton, Levenberg-Marquardt. |
| `control` | no | Digital IIR filters (Butterworth, Chebyshev Type I) and PID controller. |
| `estimate` | no | State estimation — EKF, UKF, SR-UKF, CKF, RTS smoother, batch LSQ. Implies `alloc`. |
| `interp` | no | Interpolation — linear, Hermite, Lagrange, cubic spline, bilinear. |
| `special` | no | Special functions — gamma, lgamma, digamma, beta, betainc, erf. |
| `quad` | no | Numerical quadrature — Gauss-Legendre, adaptive Simpson, composite rules. |
| `fft` | no | Fast Fourier Transform — fixed-size no-alloc complex/real FFT; `DynFft` (any length), 2D, convolution with `alloc`. Re-exports `Complex`. |
| `stats` | no | Statistical distributions (10 families) with sampling. Implies `special`. |
| `complex` | no | `Complex<f32>` / `Complex<f64>` support for all decompositions. |
| `nalgebra` | no | Conversions between numeris and nalgebra types. |
| `mint` | no | Conversions to and from [mint](https://docs.rs/mint) types (2–4-dimensional vectors, matrices, quaternions). No-std. See [Matrix](matrix.md#mint-interop). |
| `serde` | no | Serialize/deserialize all types via serde. Row-major format. |
| `rayon` | no | Multi-threaded parallelism on runtime-sized paths (dynamic finite-difference Jacobians, most `imageproc` filters). Purely additive; implies `std`. See [Performance](performance.md#parallelism-rayon). |
| `libm` | baseline | Pure-Rust software float math. Always on as fallback. |
| `all` | no | All of the above. |

## Build Variants

```bash
# Default (std only — matrix, linalg, quaternion)
cargo build

# All features — the kitchen sink
cargo build --features all

# No-std embedded target
cargo build --no-default-features --features libm

# No-std with heap (DynMatrix available)
cargo build --no-default-features --features "libm,alloc"

# Optimization + complex numbers
cargo build --features "optim,complex"

# State estimation (also enables DynMatrix)
cargo build --features estimate

# Multi-threaded image processing (rayon implies std)
cargo build --features "imageproc,rayon"
```

## SIMD Acceleration

SIMD is **always-on** for `f32` and `f64` — no feature flag required.

- **aarch64**: NEON intrinsics, always available
- **x86_64**: SSE2 always available; AVX + FMA and AVX-512 via compiler flags, or at runtime with the `runtime-dispatch` feature

To enable AVX/AVX-512 on x86_64 at compile time:

```bash
# Enable all native CPU features (recommended for code built where it runs)
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Or explicitly
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo build --release           # AVX tier
RUSTFLAGS="-C target-feature=+avx2,+fma,+avx512f" cargo build --release  # AVX-512 tier
```

For one binary that must run on many machines (a CLI, a Python wheel), enable `runtime-dispatch`
instead and let a one-time CPU probe pick the tier — see [SIMD & Runtime Dispatch](simd.md).

SIMD (within-core) and the optional `rayon` feature (across-core) are orthogonal and compose — see [Parallelism](performance.md#parallelism-rayon).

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

## First Examples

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

### Linear system solve

```rust
use numeris::{Matrix, Vector};

let a = Matrix::new([
    [2.0_f64, 1.0, -1.0],
    [-3.0,   -1.0,  2.0],
    [-2.0,    1.0,  2.0],
]);
let b = Vector::from_array([8.0, -11.0, -3.0]);

// High-level convenience
let x = a.solve(&b).unwrap();
assert!((x[0] - 2.0).abs() < 1e-12);
assert!((x[1] - 3.0).abs() < 1e-12);
assert!((x[2] + 1.0).abs() < 1e-12);

// Or access the decomposition directly
let lu = a.lu().unwrap();
let x2 = lu.solve(&b);
let inv = lu.inverse();
let det = lu.det();
```

### ODE integration

```rust
use numeris::ode::{RKAdaptive, RKTS54, AdaptiveSettings};
use numeris::Vector;

// Simple harmonic oscillator: [x, v]' = [v, -x]
let y0 = Vector::from_array([1.0_f64, 0.0]);  // x=1, v=0
let tau = 2.0 * std::f64::consts::PI;

let sol = RKTS54::integrate(
    0.0, tau, &y0,
    |_t, y| Vector::from_array([y[1], -y[0]]),
    &AdaptiveSettings::default(),
).unwrap();

// After one full period, x ≈ 1, v ≈ 0
assert!((sol.y[0] - 1.0).abs() < 1e-6);
assert!(sol.y[1].abs() < 1e-6);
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
```

See the [Matrix](matrix.md) and [DynMatrix](dynmatrix.md) pages for the full API.
