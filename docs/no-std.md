<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Embedded Rust and `no_std`

For fixed-size matrices, linear algebra and quaternions, disable the default
features. This configuration needs neither an operating system nor an allocator.

```toml
[dependencies]
numeris = { version = "0.8", default-features = false }
```

## Choose a memory model

`no_std` means that the standard library is unavailable. A target can still
provide a heap through `alloc`. Conversely, an algorithm can use only stack
storage even when its Cargo feature enables `alloc`.

| Operation | Features to add with defaults disabled | Uses heap storage? |
|---|---|---|
| Fixed matrices, decompositions and quaternions | None | No |
| Runtime-sized matrices and vectors | `alloc` | Yes |
| RK4, adaptive Runge–Kutta and RODAS4 | `ode` | No |
| Dense ODE interpolation | `ode`, `std` | Yes, requires the standard library |
| Fixed-size optimization and interpolation | `optim` or `interp` | No |
| Filters, PID and quadrature | `control` or `quad` | No |
| Special functions and distributions | `special` or `stats` | No |
| Fixed FFT, power-of-two length up to 4096 | `fft` | No |
| Runtime FFT plans, 2D transforms and convolution | `fft`, `alloc` | Yes |
| EKF and batch least squares | `estimate` (enables `alloc`) | No for the fixed-size calculations |
| Sigma-point filters and RTS smoothing | `estimate` (enables `alloc`) | Yes |
| Image processing on dynamic matrices | `imageproc` (enables `alloc`) | Yes |

For a build that must exclude `alloc` entirely, leave `estimate` and
`imageproc` disabled. For heap-backed operations on bare metal, provide a
global allocator in the application. Both `rayon` and `runtime-dispatch`
enable `std`.

Fixed-size arrays and solver workspaces count toward your stack budget.
Check the largest matrix and the number of temporary arrays before increasing
dimensions on a microcontroller.

## Fixed-step integration without a heap

Add `ode` to integrate a state in a periodic control loop. Use this dependency
in place of the one above.

```toml
[dependencies]
numeris = { version = "0.8", default-features = false, features = ["ode"] }
```

This library function advances a harmonic oscillator by one step. The two
state entries are position and velocity. Pass the time step before the derivative.

```rust
#![no_std]
use numeris::{ode::rk4_step, Vector};

pub fn advance(t: f32, y: &Vector<f32, 2>, dt: f32) -> Vector<f32, 2> {
    rk4_step(t, y, dt, |_t, state| {
        Vector::from_array([state[1], -state[0]])
    })
}
```

When the time step can vary, [adaptive solvers](ode.md#adaptive-solvers)
can return the final state without storing a trajectory. [Dense output](ode.md#dense-output-interpolation)
stores intermediate data and requires `std`.

## Keep filter state in the application

The [estimation module](estimate.md) enables `alloc`. The fixed-size EKF
prediction below stores position, velocity and covariance in the filter itself.

```toml
[dependencies]
numeris = { version = "0.8", default-features = false, features = ["estimate"] }
```

```rust
#![no_std]
use numeris::{estimate::Ekf, Matrix, Vector};

pub fn new_tracker() -> Ekf<f32, 2, 1> {
    Ekf::new(Vector::from_array([0.0, 1.0]), Matrix::eye())
}

pub fn predict(tracker: &mut Ekf<f32, 2, 1>, dt: f32) {
    let transition = Matrix::new([[1.0, dt], [0.0, 1.0]]);
    tracker.predict(|x| transition * x, |_| transition, None);
}
```

Create the tracker once and pass a mutable reference on each tick.
This constant-velocity model assumes zero process noise. See the
[filter comparison](estimate.md#filter-comparison) for alternatives.

## Float math and target selection

Numeris enables the `libm` fallback on `num-traits` even with default
features disabled. The explicit `libm` feature forwards that choice to
enabled dependencies such as nalgebra and `num-complex`. Hardware support
for arithmetic depends on the processor, precision and Rust target.

For example, from the Numeris repository, check the library against a
Cortex-M target with a soft-float ABI.

```bash
rustup target add thumbv7em-none-eabi
cargo build --target thumbv7em-none-eabi --no-default-features --features ode
```

Use `thumbv7em-none-eabihf` for compatible Cortex-M systems configured
for the hard-float ABI. Match the target to the board and its runtime.
A single-precision FPU can accelerate `f32` arithmetic while `f64` still
uses software routines.

Integer matrices also support basic arithmetic. For operations such as
decompositions, see the [scalar trait requirements](design.md).
