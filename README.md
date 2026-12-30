<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# numeris

[![Crates.io](https://img.shields.io/crates/v/numeris)](https://crates.io/crates/numeris)
[![docs.rs](https://img.shields.io/docsrs/numeris)](https://docs.rs/numeris)
[![License: MIT](https://img.shields.io/crates/l/numeris)](https://opensource.org/licenses/MIT)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-blue)](https://www.rust-lang.org)

Numeris is a pure Rust numerical computing library for embedded systems, WebAssembly and desktop applications.

Solve linear systems, integrate differential equations and process signals with fixed-size data on the stack. When dimensions depend on your input, use heap-backed matrices and vectors. Both storage types share the same linear algebra algorithms.

[![Try the inverted pendulum in your browser. A cart moves under a tilting pole to keep it upright.](.github/pendulum.svg)](https://numeris-rs.dev/demos/pendulum/)

[Push the cart](https://numeris-rs.dev/demos/pendulum/) and change the controller response. The [Rust simulation](demos/src/pendulum.rs) uses Numeris to integrate the equations of motion in WebAssembly.

[Interactive demos](https://numeris-rs.dev/demos/) · [Getting started](https://numeris-rs.dev/getting-started/) · [User guide](https://numeris-rs.dev/) · [API reference](https://docs.rs/numeris/) · [Changelog](CHANGELOG.md)

> **Already using nalgebra?** Numeris 0.8.0 works directly with nalgebra 0.33, 0.34 and 0.35.
> Run LU, Cholesky or QR on your existing matrices, borrow zero-copy views or move dynamic buffers between libraries.
> [Choose your adapter and try an example](https://numeris-rs.dev/nalgebra/).

## nalgebra compatibility

Keep your existing nalgebra dependency and add the matching Numeris feature.

| nalgebra | Numeris feature |
|---|---|
| 0.35 | `nalgebra-035` or `nalgebra` |
| 0.34 | `nalgebra-034` |
| 0.33 | `nalgebra-033` |

**Upgrading from 0.7.1?** The `nalgebra` feature now selects 0.35. For example,
a project using 0.34 should use these dependencies.

```toml
[dependencies]
nalgebra = "0.34"
numeris = { version = "0.8", features = ["nalgebra-034"] }
```

Factor a nalgebra matrix in place. The lower triangle holds the Cholesky factor.

```rust
use nalgebra::Matrix2;
use numeris::linalg::cholesky_in_place;

fn main() {
    let mut a = Matrix2::new(4.0_f64, 2.0, 2.0, 10.0);
    cholesky_in_place(&mut a).unwrap();
    assert_eq!(a[(1, 0)], 1.0);
    assert_eq!(a[(1, 1)], 3.0);
}
```

The [nalgebra guide](https://numeris-rs.dev/nalgebra/) covers borrowed views,
ownership transfers, quaternion conversions and `no_std` support. Multiple
adapters can coexist. For other math libraries, see [mint conversions](https://numeris-rs.dev/matrix/#mint-interop).

## Quick start

For a standalone project with Rust 1.89 or later, add Numeris to `Cargo.toml`.

```toml
[dependencies]
numeris = "0.8"
```

Run this example in `src/main.rs` with `cargo run`. It solves $Ax = b$ and checks the residual.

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

## Choosing a matrix type

Use `Matrix<T, M, N>` when the row and column counts are known at compile time.
Use `DynMatrix<T>` when they come from a file, a sensor or another runtime input.
A `Vector<T, N>` is a single column. The familiar aliases `SMatrix`, `SVector`
and `RowSVector` work without nalgebra. `DMatrix` and `DVector` require `alloc`.

- `Matrix::new` and `DynMatrix::from_rows` accept rows as written on paper.
- Storage is column-major. Use `from_row_slice` or `from_column_slice` to specify the input layout.
- Index with `a[(row, col)]` starting at zero. Both coordinates must be in bounds.
- Squared Euclidean and Frobenius norms sum squared magnitudes, including for complex floats. For fixed and dynamic vectors, `try_normalize()` returns `None` when the norm is zero (including empty vectors). `normalize()` panics in that case.

## Available modules

| Task | Guide | Cargo feature |
|---|---|---|
| Work with fixed-size vectors and matrices | [Matrix](https://numeris-rs.dev/matrix/) | Built in |
| Set dimensions at runtime | [DynMatrix](https://numeris-rs.dev/dynmatrix/) | `alloc` (default via `std`) |
| Solve systems, factor matrices and compute eigenvalues | [Linear algebra](https://numeris-rs.dev/linalg/) | Built in |
| Rotate vectors or interpolate orientations | [Quaternions](https://numeris-rs.dev/quaternion/) | Built in |
| Integrate differential equations with RK4, adaptive RK or RODAS4 | [ODE integration](https://numeris-rs.dev/ode/) | `ode` |
| Find roots, minimize functions or fit models | [Optimization](https://numeris-rs.dev/optim/) | `optim` |
| Integrate a function over an interval | [Quadrature](https://numeris-rs.dev/quad/) | `quad` |
| Interpolate curves and grids | [Interpolation](https://numeris-rs.dev/interp/) | `interp` |
| Transform signals or convolve arrays | [FFT](https://numeris-rs.dev/fft/) | `fft` |
| Design filters, compensators and PID controllers | [Digital control](https://numeris-rs.dev/control/) | `control` |
| Filter images, detect edges and label components | [Image processing](https://numeris-rs.dev/imageproc/) | `imageproc` |
| Evaluate gamma, beta and error functions | [Special functions](https://numeris-rs.dev/special/) | `special` |
| Evaluate and sample probability distributions | [Statistics](https://numeris-rs.dev/stats/) | `stats` |
| Estimate state with Kalman filters and smoothers | [State estimation](https://numeris-rs.dev/estimate/) | `estimate` |

## Integrate a differential equation

To try an optional module, replace the dependency above with this one.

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

For segmented integration, set `AdaptiveSettings::initial_step` to the previous
`Solution::next_step` when it is nonzero. A zero-length adaptive integration
returns the initial state unchanged. See [step selection and warm starts](https://numeris-rs.dev/ode/#starting-step-and-warm-start).

## Embedded and no_std

Disable default features to use fixed-size matrices, linear algebra and quaternions without a heap.

```toml
[dependencies]
numeris = { version = "0.8", default-features = false }
```

Add `alloc` if your target has an allocator and needs runtime-sized data.
Both `estimate` and `imageproc` enable it automatically. See the
[embedded guide](https://numeris-rs.dev/no-std/) for target settings and allocation requirements.

## Cargo features

Pre-1.0 releases may include breaking changes. Check the [changelog](CHANGELOG.md) before upgrading.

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

## Performance

Floating-point kernels use NEON on aarch64 and SSE2 on x86_64, with scalar fallbacks on other architectures.
Enable [runtime dispatch](https://numeris-rs.dev/simd/) for a portable x86_64 binary that can use AVX with FMA or AVX-512.
Use [Rayon](https://numeris-rs.dev/performance/#parallelism-rayon) for larger workloads across cores.

Selected single-thread medians from an Apple M3 (NEON, `f64`, Rust 1.101.0)
compare Numeris [`abad949`](https://github.com/ssmichael1/numeris/commit/abad949443e7ff61ccf378197a07d8844422cf31)
with nalgebra 0.34.1 and faer 0.24.0. The 4×4 cases use fixed-size Numeris
and nalgebra matrices. The larger cases use dynamic storage throughout.

<!-- bench:overview -->

| Operation | Numeris | nalgebra | faer |
| --- | ---: | ---: | ---: |
| QR 4×4 | 46.7 ns | 94.9 ns | 310 ns |
| Inverse 4×4 | 32.6 ns | 22.2 ns | — |
| Multiply 50×50 | 5.42 µs | 6.03 µs | 6.08 µs |
| Multiply 1000×1000 | 44.2 ms | 38.8 ms | 36.4 ms |

In a separate test on a 64×64 nalgebra matrix, QR took **23.5 µs** with the Numeris development adapter and **35.3 µs** with nalgebra. Numeris reused a coefficient buffer. Both timings exclude input cloning.

<!-- /bench -->

See [benchmarks and methodology](https://numeris-rs.dev/performance/#benchmark-results)
for all sizes, [nalgebra interoperability](https://numeris-rs.dev/performance/#nalgebra-interoperability),
FFT timings and parallel speedups. To measure the matrix cases locally, run
`RAYON_NUM_THREADS=1 cargo bench -p numeris-bench --bench comparison --no-default-features`.

## Acknowledgments

The register-blocked SIMD matrix multiply micro-kernels are inspired by [nano-gemm](https://github.com/sarah-quinones/nano-gemm) and [faer](https://github.com/sarah-quinones/faer-rs) by Sarah Quinones.

## License

MIT
