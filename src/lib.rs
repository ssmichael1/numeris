// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! # numeris
//!
//! Pure-Rust numerical algorithms library — high performance with SIMD support
//! (NEON, SSE2, AVX, AVX-512) while also supporting no-std for embedded and WASM
//! targets. Similar in scope to SciPy.
//!
//! **Documentation & examples:** <https://numeris-rs.dev/>
//!
//! ## Quick start
//!
//! ```
//! use numeris::{Matrix, Vector};
//!
//! // Solve a linear system Ax = b
//! let a = Matrix::new([
//!     [2.0_f64, 1.0, -1.0],
//!     [-3.0, -1.0, 2.0],
//!     [-2.0, 1.0, 2.0],
//! ]);
//! let b = Vector::from_array([8.0, -11.0, -3.0]);
//! let x = a.solve(&b).unwrap(); // x = [2, 3, -1]
//! ```
//!
//! ## Modules
//!
//! - [`mod@matrix`] — Fixed-size `Matrix<T, M, N>` with const-generic dimensions.
//!   Stack-allocated `[[T; M]; N]` column-major storage (matches LAPACK conventions).
//!   `Matrix::new()` accepts row-major input and transposes internally.
//!   Includes arithmetic, indexing, norms, block operations, and iteration.
//!   Squared norms use squared magnitudes for complex floats. For fixed and
//!   dynamic vectors, `try_normalize()` returns `None` when the norm is zero,
//!   including empty vectors. `normalize()` panics in that case.
//!   [`Vector<T, N>`] is a type alias for an N×1 column matrix (matching
//!   nalgebra convention).
//!
//! - [`dynmatrix`] — Heap-allocated `DynMatrix<T>` with runtime dimensions
//!   (requires `alloc` feature, included with `std`). `Vec<T>` column-major storage
//!   (`col * nrows + row`). `from_rows()` accepts row-major data (transposes
//!   internally); `from_slice()` accepts column-major data directly.
//!   Implements [`MatrixRef`] / [`MatrixMut`], so all linalg free functions work
//!   automatically. Indexing checks both coordinates. Serde requires each
//!   row to match the declared width. [`DynVector<T>`] newtype for single-index vector access.
//!   Includes `DynLu`, `DynCholesky`, `DynQr`, `DynSvd`, `DynSymmetricEigen`,
//!   `DynSchur` wrapper structs.
//!
//! - [`linalg`] — LU (relative pivot tests), Cholesky (A = LL^H), QR (scaled Householder),
//!   SVD (Householder bidiagonalization + Golub-Kahan implicit-shift QR),
//!   symmetric/Hermitian eigendecomposition (Householder tridiagonalization +
//!   implicit QR with Wilkinson shift, specialized Givens reduction for
//!   fixed real 3×3 matrices), and real Schur decomposition (Hessenberg
//!   reduction + Francis double-shift QR). Each provides `solve()`, `inverse()`,
//!   `det()`, `eigenvalues()`, etc. Free functions operate on
//!   `&mut impl MatrixMut<T>` for in-place use; wrapper structs offer a
//!   higher-level API. Fixed inverses up to 4×4 scale the input before
//!   forming cofactors and fall back to pivoted LU for small determinants.
//!
//! - [`ode`] — Fixed-step RK4 and 7 adaptive Runge-Kutta solvers (RKF45,
//!   RKTS54, RKV65, RKV87, RKV98, RKV98NoInterp, RKV98Efficient). PI step-size
//!   controller with dense output / interpolation. Supports both vector and
//!   matrix state (e.g., state transition matrix propagation). RODAS4 L-stable
//!   Rosenbrock method for stiff systems (vector state, user-supplied or
//!   finite-difference Jacobians). Optional starting-step hint
//!   (`AdaptiveSettings::initial_step`) and warm-start handoff between
//!   segments (`Solution::next_step`). Adaptive solvers preserve the initial
//!   state on zero-length intervals. Requires `ode` feature.
//!
//! - [`optim`] — Optimization: scalar root finding ([`optim::brent`],
//!   [`optim::newton_1d`]), BFGS quasi-Newton minimization ([`optim::minimize_bfgs`]),
//!   Gauss-Newton ([`optim::least_squares_gn`]) and Levenberg-Marquardt
//!   ([`optim::least_squares_lm`]) nonlinear least squares. Finite-difference
//!   Jacobian and gradient utilities. Fixed-size routines are no-alloc;
//!   dynamic-dimension counterparts ([`optim::minimize_bfgs_dyn`],
//!   [`optim::least_squares_gn_dyn`], [`optim::least_squares_lm_dyn`],
//!   [`optim::finite_difference_gradient_dyn`],
//!   [`optim::finite_difference_jacobian_dyn`]) operate on
//!   [`DynVector`] / [`DynMatrix`] and require the `alloc` feature.
//!   Requires `optim` feature.
//!
//! - [`control`] — Digital IIR filters: [`control::Biquad`] second-order section and
//!   [`control::BiquadCascade`] for cascaded filters. Design functions for Butterworth
//!   and Chebyshev Type I lowpass/highpass. [`control::Pid`] discrete-time PID controller
//!   with anti-windup. [`control::lead_compensator`] and [`control::lag_compensator`] for
//!   compensator design via bilinear transform. PID tuning via [`control::FopdtModel`]
//!   (Ziegler-Nichols, Cohen-Coon, SIMC) and [`control::ziegler_nichols_ultimate`].
//!   No `complex` feature dependency. Requires `control` feature.
//!
//! - [`estimate`] — State estimation: [`estimate::Ekf`] (Extended Kalman Filter),
//!   [`estimate::Ukf`] (Unscented Kalman Filter), [`estimate::SrUkf`] (Square-Root UKF),
//!   [`estimate::Ckf`] (Cubature Kalman Filter), [`estimate::rts_smooth`] (RTS smoother),
//!   and [`estimate::BatchLsq`] (batch least-squares). Closure-based dynamics and
//!   measurement models, Joseph-form covariance update, Merwe-scaled sigma points.
//!   EKF and BatchLsq are fully no-std; sigma-point filters and RTS require `alloc`.
//!   Requires `estimate` feature.
//!
//! - [`interp`] — Interpolation: [`interp::LinearInterp`], [`interp::HermiteInterp`],
//!   [`interp::LagrangeInterp`] (barycentric), [`interp::CubicSpline`] (natural BCs),
//!   and [`interp::BilinearInterp`] (2D rectangular grid).
//!   Fixed-size (const N, stack-allocated, no-std) and dynamic variants (`Dyn*`, requires
//!   `alloc`). Out-of-bounds evaluations extrapolate. Requires `interp` feature.
//!
//! - [`imageproc`] — 2D image processing on `DynMatrix` buffers. Full
//!   toolkit: convolution ([`imageproc::convolve2d`],
//!   [`imageproc::convolve2d_separable`], banded internally, with
//!   allocation-free `_into` variants), blurs / sharpening / gradients /
//!   Laplacian / LoG, order-statistic filters (quickselect and
//!   Huang sliding-histogram for u16), morphology (Van Herk max/min plus
//!   opening / closing / top-hat / black-hat / morphology gradient),
//!   integral image and local mean / variance / stddev, thresholding
//!   (binary / Otsu / adaptive), Canny edge detection, Harris and
//!   Shi-Tomasi corners, difference of Gaussians and Gaussian pyramid,
//!   connected-components labeling (SAUF union-find, 4- or 8-connectivity,
//!   with per-component area / bbox / centroid / second moments, and
//!   optional `DynMatrix<u32>` or row-major `Vec<u32>` labels image),
//!   geometric utilities (flip, rotate 90°/180°/270°, pad, crop,
//!   resize bilinear and nearest). See [`imageproc`] module for details.
//!   Requires `imageproc` feature (implies `alloc`).
//!
//! - [`special`] — Special functions: [`special::gamma`], [`special::lgamma`],
//!   [`special::digamma`], [`special::beta`] / [`special::lbeta`],
//!   regularized incomplete gamma ([`special::gamma_inc`] / [`special::gamma_inc_upper`]),
//!   regularized incomplete beta ([`special::betainc`]),
//!   and error functions ([`special::erf`] / [`special::erfc`]).
//!   Generic over `FloatScalar` (f32/f64), fully no-std. Requires `special` feature.
//!
//! - [`quad`] — Numerical quadrature (integration): [`quad::gauss_legendre`] (N-point
//!   Gauss-Legendre, N=1..10,15,20), [`quad::adaptive_simpson`] (automatic subdivision),
//!   [`quad::trapezoid`] and [`quad::simpson`] (composite rules). All no-alloc.
//!   Requires `quad` feature.
//!
//! - [`fft`] — Fast Fourier Transform. Fixed-size no-alloc complex FFT
//!   ([`fft::fft`] / [`fft::fft_inplace`], power-of-two `N ≤ 4096`) and real-input
//!   [`fft::rfft`] / [`fft::irfft`]. With `alloc`: [`fft::DynFft`] for any length
//!   (Bluestein for prime/awkward sizes, SIMD-accelerated butterflies),
//!   [`fft::DynRealFft`], FFT-based [`fft::fft_convolve`] / [`fft::fft_correlate`],
//!   2D [`fft::DynFft2`] / [`fft::DynRealFft2`] over `DynMatrix` (batches
//!   parallelize under `rayon`), and [`fft::fft_convolve2d`] /
//!   [`fft::fft_correlate2d`]; plans are shareable via [`fft::DynFft::make_scratch`]
//!   and [`fft::DynFft::forward_with`]. [`fft::fftshift`] / [`fft::ifftshift`] are
//!   no-alloc, and the 2D [`fft::fftshift2d`] / [`fft::ifftshift2d`] allocate
//!   nothing. Requires `fft` feature.
//!
//! - [`stats`] — Statistical distributions with [`stats::ContinuousDistribution`] and
//!   [`stats::DiscreteDistribution`] traits. Continuous: [`stats::Normal`],
//!   [`stats::Uniform`], [`stats::Exponential`], [`stats::Gamma`], [`stats::Beta`],
//!   [`stats::ChiSquared`], [`stats::StudentT`]. Discrete: [`stats::Bernoulli`],
//!   [`stats::Binomial`], [`stats::Poisson`]. Built-in [`stats::Rng`] (xoshiro256++)
//!   with `sample()` / `sample_array()` on every distribution.
//!   Requires `stats` feature (implies `special`).
//!
//! - [`quaternion`] — Unit quaternion for 3D rotations. Scalar-first `[w, x, y, z]`.
//!   Construct from axis-angle, Euler angles, or rotation matrices. Supports
//!   Hamilton product, vector rotation, SLERP, and conversion back to matrices.
//!
//! - [`traits`] — Element trait hierarchy:
//!   - [`Scalar`] — all matrix elements (`Copy + PartialEq + Debug + Zero + One + Num`)
//!   - [`FloatScalar`] — real floats (`Scalar + Float`), used by quaternions
//!   - [`LinalgScalar`] — real floats and complex numbers, used by decompositions and norms
//!   - [`MatrixRef`] / [`MatrixMut`] — generic read/write access for algorithms
//!
//! ## Complex matrices
//!
//! Enable the `complex` feature to use decompositions with `Complex<f32>` /
//! `Complex<f64>`. Cholesky generalizes to Hermitian (A = LL^H), QR uses
//! complex Householder reflections, and SVD and Hermitian eigendecomposition
//! preserve complex phases in the unitary factors. Zero overhead
//! for real-only code paths.
//!
//! ## nalgebra compatibility
//!
//! [`SMatrix`], [`SVector`] and [`RowSVector`] work without dependencies on nalgebra.
//! With `alloc`, `DMatrix` and `DVector` alias the dynamic types. Use
//! `from_row_slice` or `from_column_slice` to specify input order.
//!
//! Enable the feature matching your nalgebra minor. Owned dynamic conversions
//! transfer the buffer. Conversions from references copy into independent storage.
//! Raw quaternions preserve components. Conversion to a nalgebra unit quaternion
//! normalizes finite nonzero inputs and returns the original value on failure.
//!
//! ```
//! # #[cfg(feature = "nalgebra-035")] {
//! # use nalgebra035 as nalgebra;
//! use numeris::{SMatrix, Quaternion};
//! let m = SMatrix::<_, 2, 3>::from_row_slice(&[1, 2, 3, 4, 5, 6]);
//! let a: nalgebra::SMatrix<i32, 2, 3> = m.into();
//! assert_eq!(a[(1, 2)], 6);
//! let q = Quaternion::new(2.0_f64, 0.0, 0.0, 0.0);
//! let unit = nalgebra::UnitQuaternion::try_from(q).unwrap();
//! assert_eq!(Quaternion::from(unit), Quaternion::identity());
//! # }
//! ```
//!
//! Import `NalgebraView033`, `NalgebraView034` or `NalgebraView035` for zero-copy
//! shared and mutable views. With several adapters, use a qualified trait call.
//! [`linalg::lu_in_place`], [`linalg::cholesky_in_place`] and [`linalg::qr_in_place`]
//! accept native matrices and nalgebra views with unit row stride.
//!
//! ```
//! # #[cfg(feature = "nalgebra-035")] {
//! use numeris::{NalgebraView035, Matrix, linalg::cholesky_in_place};
//! let mut a = Matrix::new([[4.0_f64, 2.0], [2.0, 10.0]]);
//! cholesky_in_place(&mut a.as_nalgebra_mut()).unwrap();
//! assert_eq!(a.as_nalgebra()[(1, 1)], 3.0);
//! # }
//! ```
//!
//! ## Cargo features
//!
//! | Feature   | Default  | Description |
//! |-----------|----------|-------------|
//! | `std`     | yes      | Implies `alloc`. Hardware FPU via system libm |
//! | `alloc`   | via std  | `DynMatrix` / `DynVector` (heap-allocated, runtime-sized) |
//! | `ode`     | no       | ODE integration (RK4, adaptive solvers) |
//! | `optim`   | no       | Optimization (root finding, BFGS, Gauss-Newton, LM) |
//! | `control` | no       | Digital IIR filters, PID, lead/lag compensators, PID tuning |
//! | `estimate`| no       | State estimation (EKF, UKF). Implies `alloc` |
//! | `interp`  | no       | Interpolation (linear, Hermite, Lagrange, cubic spline, bilinear 2D) |
//! | `imageproc` | no     | 2D image processing: filters, morphology, integral image, thresholding, Canny, corners, DoG, pyramid, geometric. Implies `alloc` |
//! | `quad`    | no       | Numerical quadrature (Gauss-Legendre, adaptive Simpson, composite rules) |
//! | `fft`     | no       | Fast Fourier Transform (fixed no-alloc + `DynFft`/Bluestein, rfft, convolution). Implies `complex` re-export |
//! | `special` | no       | Special functions (gamma, beta, erf, incomplete gamma/beta) |
//! | `stats`   | no       | Statistical distributions (Normal, Gamma, etc.) with sampling. Implies `special` |
//! | `libm`    | baseline | Pure-Rust software float fallback |
//! | `complex` | no       | `Complex<f32>` / `Complex<f64>` support via `num-complex` |
//! | `approx` | no | Component-wise `AbsDiffEq`, `RelativeEq` and `UlpsEq` for matrices, vectors and quaternions |
//! | `nalgebra` | no | Selects `nalgebra-035` for nalgebra 0.35. |
//! | `nalgebra-033`, `nalgebra-034`, `nalgebra-035` | no | Select the matching nalgebra minor for matrix, vector and quaternion conversions. Supports `no_std`. Dynamic types require `alloc`. |
//! | `mint`    | no       | Conversions to and from `mint` types (2–4-dimensional vectors, matrices, quaternions) for version-independent interop with nalgebra, glam, cgmath. No-std |
//! | `serde`   | no       | Serialize/deserialize all types via serde |
//! | `rayon`   | no       | Multi-threaded parallelism on runtime-sized paths (e.g. dynamic finite-difference Jacobians, most `imageproc` filters). Implies `std` |
//! | `runtime-dispatch` | no | x86_64: probe the CPU once and use the AVX / AVX-512 kernels when present, rather than only the compile-time target features. Implies `std` |
//! | `all` | no | All modules with the nalgebra 0.35 adapter. Cargo’s `--all-features` enables all three adapters. |
//!
//! ## SIMD tiers
//!
//! SIMD is always-on for `f32` / `f64`: NEON on aarch64, SSE2 on x86_64, with
//! AVX and AVX-512 selected at compile time when `-C target-feature` /
//! `-C target-cpu=native` enable them. The `runtime-dispatch` feature makes
//! that compile-time tier a floor: the AVX / AVX-512 kernels are compiled into
//! every x86_64 build and a one-time, cached CPU probe raises the tier to the
//! widest the running machine supports — the mode for one prebuilt binary that
//! must run everywhere. Purely additive; no effect on aarch64 or no-std builds.
//! One consequence: the tiers round differently (fused vs. separate
//! multiply-add, reduction order), so with the feature the same binary can give
//! results that differ at round-off level between machines.
//!
//! ## Parallelism
//!
//! SIMD is always-on and parallelizes *within* a core; the optional `rayon`
//! feature parallelizes *across* cores, and the two compose. It is opt-in
//! (rayon needs `std`, so it is never part of the no-std baseline) and purely
//! additive — builds without it are unchanged. Only heap-backed, runtime-sized
//! paths with independent, disjoint output columns are parallelized: dynamic
//! finite-difference Jacobians (the separate `_par` routines
//! [`optim::finite_difference_jacobian_dyn_par`],
//! [`optim::finite_difference_gradient_dyn_par`]) and most `imageproc` filters
//! (convolution/blur, rank & median, morphology, resize, local statistics).
//! Small fixed-size [`Matrix`] operations and order-sensitive reductions are
//! never parallelized. Each routine gates on total work (so small inputs stay
//! sequential) and writes to disjoint slices, so results are identical
//! regardless of thread count. Speedups run ~2.5–4× on large images.
//!
//! The feature is purely additive — it never changes an existing signature
//! (the parallel optim routines are *new* `_par` functions; the sequential ones
//! keep their `FnMut` bound).

#![cfg_attr(not(feature = "std"), no_std)]
// Coefficient tables (quadrature nodes/weights, Runge-Kutta tableaux, Lanczos
// constants, …) are written at full published precision. The extra digits beyond
// f64 are harmless (the compiler rounds to the nearest representable value), so
// allow the lint crate-wide rather than truncating documented source values.
#![allow(clippy::excessive_precision)]
// Numerical code legitimately favors index-based loops: 2D access (`a[i][j]`,
// `A[k][j]`), parallel indexing of several arrays by the same index, and
// `f(i, j)` element constructors are clearer with explicit indices than with
// zipped iterators. `needless_range_loop` is a known false positive here.
#![allow(clippy::needless_range_loop)]
// Iterative solvers (BFGS, Gauss-Newton, LM, …) keep evaluation counters
// (`f_evals`, `j_evals`) that are *not* loop counters — they increment
// conditionally / multiple times per iteration (line search, etc.), so they
// cannot be replaced by `enumerate()`.
#![allow(clippy::explicit_counter_loop)]
// Low-level numeric kernels (SIMD matmul with strides, Van Herk passes, ODE
// `integrate` entry points) genuinely need many parameters (dimensions, scratch
// buffers, callbacks); factoring them into structs would only obscure the math.
#![allow(clippy::too_many_arguments)]
// Only the SIMD kernels and the `MaybeUninit` stack in `quad` use unsafe.
// Requiring an explicit
// `unsafe` block inside every `unsafe fn` keeps the caller's obligation (stated
// in the fn's `# Safety` section) distinct from the operations that actually
// rely on it, so a reader can see which lines consume the precondition. This is
// the default in edition 2024; the crate is on 2021, so it is opted into here.
#![warn(unsafe_op_in_unsafe_fn)]
// Confine `unsafe` to the enumerated, audited sites: the `simd` module plus the
// `quad::adaptive_simpson` function. A new `unsafe` anywhere
// else is a compile error (CI runs clippy with `-D warnings`), so "the unsafe
// surface is exactly these places" is enforced, not just claimed.
#![deny(unsafe_code)]
// Machine-enforce the per-block safety-comment convention: every `unsafe`
// block must carry a justifying comment, and safety comments on safe code are
// flagged as stale. (`clippy.toml` sets `accept-comment-above-statement`, since
// many blocks are `let x = unsafe { … }` initializers with the comment above
// the statement.)
#![warn(clippy::undocumented_unsafe_blocks)]
#![warn(clippy::unnecessary_safety_comment)]

#[cfg(feature = "alloc")]
#[cfg_attr(all(test, not(feature = "std")), macro_use)]
extern crate alloc;

#[macro_use]
mod macros;
pub mod prelude;

#[cfg(feature = "alloc")]
pub mod dynmatrix;
pub mod linalg;
pub mod matrix;
// The SIMD kernels are the crate's audited `unsafe` core (see the
// `#![deny(unsafe_code)]` note above).
#[allow(unsafe_code)]
mod simd;
// The `par` module backs the parallel paths: `imageproc` and the `fft` 2D
// batch transforms (always, sequential or parallel) and the `optim` `_par`
// routines (only under `rayon`).
#[cfg(any(
    feature = "imageproc",
    all(feature = "fft", feature = "alloc"),
    all(feature = "optim", feature = "alloc", feature = "rayon")
))]
mod par;
// Marker trait used in public `imageproc` / `fft` signatures; an implementation
// detail of the `rayon` feature, hidden from the docs.
#[cfg(any(feature = "imageproc", all(feature = "fft", feature = "alloc")))]
#[doc(hidden)]
pub use par::MaybeSync;
#[cfg(feature = "control")]
pub mod control;
#[cfg(feature = "estimate")]
pub mod estimate;
// Shared forward-difference Jacobian kernel for optim / estimate / ode.
#[cfg(any(feature = "optim", feature = "estimate", feature = "ode"))]
mod fdiff;
#[cfg(feature = "fft")]
pub mod fft;
#[cfg(feature = "imageproc")]
pub mod imageproc;
#[cfg(feature = "interp")]
pub mod interp;
#[cfg(feature = "mint")]
mod mint_interop;
// Compile the same adapters against each selected nalgebra crate identity.
macro_rules! nalgebra_interop {
    ($feature:literal, $dependency:ident, $view:ident) => {
        #[cfg(feature = $feature)]
        pub use self::$dependency::NalgebraView as $view;
        #[cfg(feature = $feature)]
        mod $dependency {
            use ::$dependency as nalgebra;
            include!("nalgebra_interop.rs");
        }
    };
}
nalgebra_interop!("nalgebra-033", nalgebra033, NalgebraView033);
nalgebra_interop!("nalgebra-034", nalgebra034, NalgebraView034);
nalgebra_interop!("nalgebra-035", nalgebra035, NalgebraView035);
#[cfg(feature = "approx")]
mod approx_impl;
#[cfg(feature = "ode")]
pub mod ode;
#[cfg(feature = "optim")]
pub mod optim;
#[cfg(feature = "quad")]
pub mod quad;
pub mod quaternion;
#[cfg(feature = "serde")]
mod serde_impl;
#[cfg(feature = "special")]
pub mod special;
#[cfg(feature = "stats")]
pub mod stats;
pub mod traits;

#[cfg(feature = "alloc")]
pub use dynmatrix::{
    DynMatrix, DynMatrixf32, DynMatrixf64, DynMatrixi32, DynMatrixi64, DynMatrixu32, DynMatrixu64,
    DynVector, DynVectorf32, DynVectorf64, DynVectori32, DynVectori64, DynVectoru32, DynVectoru64,
};
#[cfg(all(feature = "alloc", feature = "complex"))]
pub use dynmatrix::{DynMatrixz32, DynMatrixz64, DynVectorz32, DynVectorz64};
pub use matrix::aliases::{
    Matrix1, Matrix1x2, Matrix1x3, Matrix1x4, Matrix1x5, Matrix1x6, Matrix2, Matrix2x1, Matrix2x3,
    Matrix2x4, Matrix2x5, Matrix2x6, Matrix3, Matrix3x1, Matrix3x2, Matrix3x4, Matrix3x5,
    Matrix3x6, Matrix4, Matrix4x1, Matrix4x2, Matrix4x3, Matrix4x5, Matrix4x6, Matrix5, Matrix5x1,
    Matrix5x2, Matrix5x3, Matrix5x4, Matrix5x6, Matrix6, Matrix6x1, Matrix6x2, Matrix6x3,
    Matrix6x4, Matrix6x5, Vector1, Vector2, Vector4, Vector5, Vector6,
};
pub use matrix::vector::{Vector, Vector3};
pub use matrix::Matrix;
pub use quaternion::Quaternion;
pub use traits::{FloatScalar, LinalgScalar, MatrixMut, MatrixRef, Scalar};

#[cfg(any(feature = "complex", feature = "fft"))]
pub use num_complex::Complex;

/// Fixed-size, column-major matrix. Equivalent to [`Matrix`].
pub type SMatrix<T, const R: usize, const C: usize> = Matrix<T, R, C>;
/// Fixed-size column vector.
pub type SVector<T, const N: usize> = Vector<T, N>;
/// Fixed-size row vector.
pub type RowSVector<T, const N: usize> = Matrix<T, 1, N>;
/// Dynamically sized, column-major matrix.
#[cfg(feature = "alloc")]
pub type DMatrix<T> = DynMatrix<T>;
/// Dynamically sized column vector.
#[cfg(feature = "alloc")]
pub type DVector<T> = DynVector<T>;
