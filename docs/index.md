---
hide:
  - navigation
  - toc
---

<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

<div class="home" markdown="1">
<div class="hero" markdown="1">
<div markdown="1">

# Numeris

<p class="lead">Numerical computing in pure Rust</p>

Solve linear systems, integrate differential equations and process signals.
Use the same algorithms on bare-metal devices and desktop CPUs.

**Using nalgebra?** Run LU, Cholesky and QR directly on your existing matrices with the adapters for 0.33, 0.34 and 0.35.

<div class="actions" markdown="1">

[Use with nalgebra :material-arrow-right:](nalgebra.md){ .md-button .md-button--primary }
[Try interactive demos](demos/index.md){ .md-button }
[Getting started](getting-started.md){ .md-button }
[API reference :material-arrow-top-right:](https://docs.rs/numeris/){ .api-link }

</div>
</div>
<canvas class="surface" aria-hidden="true"></canvas>
</div>

## Quick start

<div class="example" markdown="1">
<div markdown="1">

With Rust 1.89 or later, add Numeris to `Cargo.toml`.

```toml
[dependencies]
numeris = "0.8"
```

Solve $Ax=b$ in `src/main.rs` and check the residual with `cargo run`.

```rust
use numeris::{Matrix, Vector};

fn main() {
    let a = Matrix::new([
        [3.0_f64, 1.0],
        [1.0, 2.0],
    ]);
    let b = Vector::from_array([9.0, 8.0]);
    let x = a.solve(&b).unwrap();

    let residual = a * x - b;
    assert!(residual.norm() < 1e-12);
    println!("{:?}", x.as_slice());
}
```

</div>
<figure class="solution">
  <figcaption>Solution of the linear system</figcaption>
  <svg viewBox="0 0 440 288" role="img" aria-label="The lines 3x plus y equals 9 and x plus 2y equals 8 intersect at x equals 2, y equals 3.">
    <path class="gridlines" d="M48 24H408 M48 60H408 M48 96H408 M48 132H408 M48 168H408 M48 204H408 M48 240H408 M48 24V240 M108 24V240 M168 24V240 M228 24V240 M288 24V240 M348 24V240 M408 24V240"/>
    <path class="axes" d="M48 24V240H408"/>
    <g text-anchor="middle">
      <text x="48" y="260">0</text><text x="108" y="260">1</text><text x="168" y="260">2</text>
      <text x="228" y="260">3</text><text x="288" y="260">4</text><text x="348" y="260">5</text>
      <text x="408" y="260">6</text><text x="228" y="280">x</text>
      <text x="32" y="245">0</text><text x="32" y="209">1</text><text x="32" y="173">2</text>
      <text x="32" y="137">3</text><text x="32" y="101">4</text><text x="32" y="65">5</text>
      <text x="32" y="29">6</text><text x="12" y="137">y</text>
    </g>
    <path d="M108 24L228 240" stroke="var(--blue)" stroke-width="3"/>
    <path d="M48 96L408 204" stroke="var(--teal)" stroke-width="3" stroke-dasharray="8 4"/>
    <circle cx="168" cy="132" r="6" fill="currentColor" stroke="var(--md-default-bg-color)" stroke-width="2"/>
    <text x="182" y="119" font-weight="700">(2, 3)</text>
  </svg>
  <div class="legend"><span>3x + y = 9</span><span>x + 2y = 8</span></div>
</figure>
</div>

## Find a module

<div class="modules" markdown="1">
<div markdown="1">

### :material-matrix: Linear algebra

[Fixed-size matrices](matrix.md) · [Dynamic matrices](dynmatrix.md)

[Solvers and decompositions](linalg.md) · [Quaternions](quaternion.md)

</div>
<div markdown="1">

### :material-chart-bell-curve-cumulative: Numerical methods

[ODE integration](ode.md) · [Optimization](optim.md)

[Quadrature](quad.md) · [Interpolation](interp.md)

</div>
<div markdown="1">

### :material-sine-wave: Signals and images

[Fourier transforms](fft.md) · [Digital control](control.md)

[Image processing](imageproc.md)

</div>
<div markdown="1">

### :material-chart-scatter-plot: Statistics and estimation

[Distributions](stats.md) · [Special functions](special.md)

[Kalman filters and smoothing](estimate.md)

</div>
</div>

## Configure your build

<div class="targets" markdown="1">
<div markdown="1">

### Embedded

Fixed-size operations run without a heap. Disable default features for `no_std` and add `alloc` when you need dynamic matrices.

[Embedded guide :material-arrow-right:](no-std.md)

</div>
<div markdown="1">

### Desktop and server

Use [SIMD](simd.md) on supported CPUs and enable Rayon for parallel image filters and 2D FFT batches.

[Explore benchmarks :material-arrow-right:](performance.md)

</div>
</div>

[Cargo features](getting-started.md#cargo-features) · [Library design](design.md) · [Changelog and breaking changes](https://github.com/ssmichael1/numeris/blob/main/CHANGELOG.md)

</div>
