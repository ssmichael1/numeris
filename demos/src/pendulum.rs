// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Cart with a point mass on a rigid rod. Positive angles lean right from upright.
//! The browser draws the state and handles input. All dynamics run here.
//!
//! # References
//!
//! See [Tedrake, ch. 3](https://underactuated.mit.edu/acrobot.html) with the angle shifted to upright.

#![deny(unsafe_code)]

use numeris::{ode::rk4_step, Vector};

// Cart position (m), speed (m/s), pole angle (rad), angular velocity (rad/s).
type State = Vector<f64, 4>;
const CART: f64 = 1.0;
const BOB: f64 = 0.2;
const LENGTH: f64 = 0.75;
const G: f64 = 9.81;
const DT: f64 = 1.0 / 240.0;

fn initial() -> State {
    State::from_array([0.0, 0.0, 12.0_f64.to_radians(), 0.0])
}

// Eliminate angular acceleration from the coupled equations
// (M+m)x'' + mL(θ''cos θ − θ'²sin θ) = F and Lθ'' = g sin θ − x''cos θ.
fn derivative(state: &State, force: f64) -> State {
    let (sin, cos) = state[2].sin_cos();
    let a = (force + BOB * sin * (LENGTH * state[3].powi(2) - G * cos)) / (CART + BOB * sin * sin);
    State::from_array([state[1], a, state[3], (G * sin - a * cos) / LENGTH])
}

fn step(state: &State, rate: f64) -> State {
    // Place the linearized closed-loop poles at −r, −r, −2r, −2r.
    // Near upright, F = M x'' + m g θ. Hold this force for one sample.
    let force = if rate == 0.0 {
        0.0
    } else {
        let x = 4.0 * rate.powi(4) * LENGTH / G;
        let v = 12.0 * rate.powi(3) * LENGTH / G;
        let gains = State::from_array([
            x,
            v,
            G + LENGTH * (13.0 * rate.powi(2) + x),
            LENGTH * (6.0 * rate + v),
        ]);
        (CART * gains.dot(state) + BOB * G * state[2]).clamp(-25.0, 25.0)
    };
    rk4_step(0.0, state, DT, |_, y| derivative(y, force))
}

fn push(mut state: State, impulse: f64) -> State {
    let (sin, cos) = state[2].sin_cos();
    let dv = impulse / (CART + BOB * sin * sin);
    state[1] += dv;
    state[3] -= dv * cos / LENGTH;
    state
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::cell::Cell;

    thread_local! { static STATE: Cell<State> = Cell::new(initial()); }

    // SAFETY: This standalone Wasm module owns these uniquely prefixed symbols.
    // Only numeric values cross the boundary. No pointers or shared buffers.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn pendulum_reset() {
        STATE.set(initial());
    }

    // SAFETY: pendulum_push is unique in this module and accepts a scalar.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn pendulum_push(impulse: f64) {
        STATE.set(push(STATE.get(), impulse));
    }

    // SAFETY: pendulum_step is unique in this module with a scalar ABI.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn pendulum_step(rate: f64) -> bool {
        let y = step(&STATE.get(), rate);
        STATE.set(y);
        // Stop rendering once both position and velocity errors are negligible.
        rate > 0.0
            && y[0].abs() < 0.001
            && y[1].abs() < 0.002
            && y[2].abs() < 0.0005
            && y[3].abs() < 0.001
    }

    // SAFETY: pendulum_position is unique in this module with a scalar ABI.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn pendulum_position() -> f64 {
        STATE.get()[0]
    }

    // SAFETY: pendulum_angle is unique in this module with a scalar ABI.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn pendulum_angle() -> f64 {
        STATE.get()[2].to_degrees()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controller_recovers_after_pushes() {
        for rate in [1.5, 2.0, 3.0] {
            let mut y = initial();
            for i in 0..2400 {
                if i == 240 || i == 480 {
                    y = push(y, if i == 240 { 1.0 } else { -1.0 });
                }
                y = step(&y, rate);
                assert!(y[0].abs() < 1.2 && y[2].abs() < 0.6);
            }
            assert!(y.norm() < 0.002, "{rate} {y:?}");
        }
    }

    #[test]
    fn uncontrolled_pole_falls_and_conserves_energy() {
        let energy = |y: &State| {
            let vx = y[1] + LENGTH * y[3] * y[2].cos();
            let vy = LENGTH * y[3] * y[2].sin();
            CART * y[1].powi(2) / 2.0 + BOB * ((vx * vx + vy * vy) / 2.0 + G * LENGTH * y[2].cos())
        };
        let mut y = initial();
        let start = energy(&y);
        for _ in 0..180 {
            y = step(&y, 0.0);
        }
        assert!(y[2] > std::f64::consts::FRAC_PI_2);
        assert!((energy(&y) - start).abs() < 1e-7);
    }
}
