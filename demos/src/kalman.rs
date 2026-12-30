// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Track a maneuvering target with a constant-velocity Kalman filter.
//!
//! # References
//!
//! See Särkkä and Svensson, Bayesian Filtering and Smoothing, 2nd ed. (2023).

#![deny(unsafe_code)]

use numeris::{estimate::Ekf, Matrix, Vector};

const DT: f64 = 0.1;
const SAMPLES: usize = 201;

fn track(noise: f64, acceleration: f64, mut seed: u32) -> Vec<[f64; 4]> {
    // Repeat the same noise realization while tuning either parameter.
    let mut uniform = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (f64::from(seed) + 0.5) / 4294967296.0
    };
    let f = Matrix::new([[1.0, DT], [0.0, 1.0]]);
    let h = Matrix::new([[1.0, 0.0]]);
    let g = Vector::from_array([DT * DT / 2.0, DT]);
    let q = (g * g.transpose()) * acceleration.powi(2);
    let r = Matrix::new([[noise.powi(2)]]);
    let mut filter = Ekf::<f64, 2, 1>::new(Vector::from_array([0.0, 0.0]), Matrix::eye() * 25.0);
    let mut samples = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let time = i as f64 * DT;
        let truth = 3.0 * (0.5 * time).sin() + (1.2 * time).sin();
        let normal = (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
        let reading = truth + noise * normal;
        if i > 0 {
            // Linear models have constant Jacobians F and H.
            filter.predict(|x| f * *x, |_| f, Some(&q));
        }
        filter
            .update(&Vector::from_array([reading]), |x| h * *x, |_| h, &r)
            .expect("positive measurement variance");
        samples.push([
            truth,
            reading,
            filter.state()[0],
            filter.covariance()[(0, 0)].sqrt(),
        ]);
    }
    samples
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::cell::RefCell;

    thread_local! { static DATA: RefCell<Vec<[f64; 4]>> = const { RefCell::new(Vec::new()) }; }

    // SAFETY: Unique demo symbol with only numeric arguments and return value.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn kalman_track(noise: f64, acceleration: f64, seed: u32) -> usize {
        DATA.replace(track(noise, acceleration, seed));
        SAMPLES
    }

    // SAFETY: Unique scalar-only export. Array indexing remains bounds checked.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn kalman_sample(i: usize, column: usize) -> f64 {
        DATA.with_borrow(|data| data[i][column])
    }
}

#[test]
fn scalar_posterior_and_tracking_accuracy() {
    let data = track(1.0, 3.0, 42);
    // First observation, prior variance 25 and measurement variance 1.
    assert!((data[0][2] - 25.0 / 26.0 * data[0][1]).abs() < 1e-12);
    assert!((data[0][3].powi(2) - 25.0 / 26.0).abs() < 1e-12);
    let error = |column: usize| {
        data.iter()
            .map(|row| (row[0] - row[column]).powi(2))
            .sum::<f64>()
    };
    assert!(error(2) < error(1));
}
