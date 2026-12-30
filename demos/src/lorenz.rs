// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! The Lorenz system, sampled at equal intervals with adaptive internal steps.
//!
//! # References
//!
//! Lorenz, Deterministic Nonperiodic Flow (1963), equations 25–27.

#![deny(unsafe_code)]

use numeris::{
    ode::{AdaptiveSettings, RKAdaptive, RKTS54},
    Vector,
};

type Point = Vector<f64, 3>;
const SAMPLE: f64 = 0.01;

#[derive(Clone, Copy)]
struct Orbit {
    point: Point,
    next_step: Option<f64>,
}

impl Orbit {
    fn new() -> Self {
        Self {
            point: Point::from_array([1.0, 1.0, 1.0]),
            next_step: None,
        }
    }

    fn advance(&mut self, rho: f64) -> bool {
        // The derivatives are autonomous, so each interval may start at t = 0.
        let Ok(solution) = RKTS54::integrate(
            0.0,
            SAMPLE,
            &self.point,
            |_, p| {
                let (x, y, z) = (p[0], p[1], p[2]);
                Point::from_array([10.0 * (y - x), x * (rho - z) - y, x * y - 8.0 * z / 3.0])
            },
            &AdaptiveSettings {
                initial_step: self.next_step,
                ..Default::default()
            },
        ) else {
            return false;
        };
        self.point = solution.y;
        self.next_step = (solution.next_step > 0.0).then_some(solution.next_step);
        true
    }
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::cell::Cell;

    thread_local! { static ORBIT: Cell<Orbit> = Cell::new(Orbit::new()); }

    // SAFETY: Unique module export with no arguments or return value.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn lorenz_reset() {
        ORBIT.set(Orbit::new());
    }

    // SAFETY: Unique module export with a scalar ABI.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn lorenz_step(rho: f64) -> bool {
        let mut orbit = ORBIT.get();
        let ok = orbit.advance(rho);
        ORBIT.set(orbit);
        ok
    }

    // SAFETY: Unique module export. Only a scalar coordinate is returned.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn lorenz_coord(axis: usize) -> f64 {
        ORBIT.get().point[axis]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_axis_decays_exponentially() {
        let mut orbit = Orbit::new();
        orbit.point = Point::from_array([0.0, 0.0, 1.0]);
        for _ in 0..100 {
            assert!(orbit.advance(28.0));
        }
        assert!((orbit.point[2] - (-8.0_f64 / 3.0).exp()).abs() < 1e-10);
    }

    #[test]
    fn reflection_preserves_the_orbit() {
        let mut a = Orbit::new();
        let mut b = Orbit::new();
        b.point = Point::from_array([-1.0, -1.0, 1.0]);
        for _ in 0..100 {
            assert!(a.advance(28.0) && b.advance(28.0));
            assert!((a.point[0] + b.point[0]).abs() < 1e-10);
            assert!((a.point[1] + b.point[1]).abs() < 1e-10);
            assert!((a.point[2] - b.point[2]).abs() < 1e-10);
        }
    }
}
