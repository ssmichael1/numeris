# Numeris

Numeris is a pure Rust numerical computing library for embedded systems, WebAssembly and desktop applications.

Solve linear systems, integrate differential equations and process signals with fixed-size data on the stack. When dimensions depend on your input, use heap-backed matrices and vectors. Both storage types share the same linear algebra algorithms.

**Already using nalgebra?** Numeris 0.7.2 supports nalgebra 0.33, 0.34 and 0.35.
Run LU, Cholesky or QR directly on your matrices and mutable views.
You can also borrow Numeris data in nalgebra without copying it.

[Use with nalgebra](nalgebra.md){ .md-button .md-button--primary }
[Getting started](getting-started.md){ .md-button }
[API reference](https://docs.rs/numeris/){ .md-button }

## Quick start

With Rust 1.89 or later, add Numeris to `Cargo.toml`.

```toml
[dependencies]
numeris = "0.7"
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

## Find a module

| Task | Guide | Cargo feature |
|---|---|---|
| Work with fixed-size vectors and matrices | [Matrix](matrix.md) | Built in |
| Set dimensions at runtime | [DynMatrix](dynmatrix.md) | `alloc` (default via `std`) |
| Solve systems, factor matrices and compute eigenvalues | [Linear algebra](linalg.md) | Built in |
| Rotate vectors or interpolate orientations | [Quaternions](quaternion.md) | Built in |
| Integrate differential equations with RK4, adaptive RK or RODAS4 | [ODE integration](ode.md) | `ode` |
| Find roots, minimize functions or fit models | [Optimization](optim.md) | `optim` |
| Integrate a function over an interval | [Quadrature](quad.md) | `quad` |
| Interpolate curves and grids | [Interpolation](interp.md) | `interp` |
| Transform signals or convolve arrays | [FFT](fft.md) | `fft` |
| Design filters, compensators and PID controllers | [Digital control](control.md) | `control` |
| Filter images, detect edges and label components | [Image processing](imageproc.md) | `imageproc` |
| Evaluate gamma, beta and error functions | [Special functions](special.md) | `special` |
| Evaluate and sample probability distributions | [Statistics](stats.md) | `stats` |
| Estimate state with Kalman filters and smoothers | [State estimation](estimate.md) | `estimate` |

## Configure your build

- [Choose Cargo features](getting-started.md#cargo-features) for your application.
- [Build for embedded targets](no-std.md) with or without an allocator.
- [Compare benchmarks](performance.md) and [configure SIMD](simd.md) for your hardware.
- [Explore the design](design.md) of the shared matrix algorithms.

!!! note "Before upgrading"
    The API is still evolving before 1.0. Check the [changelog](https://github.com/ssmichael1/numeris/blob/main/CHANGELOG.md) for breaking changes.
