// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Record accepted BFGS steps on the Rosenbrock function.
//!
//! # References
//!
//! Rosenbrock (1960), <https://doi.org/10.1093/comjnl/3.3.175>.

#![deny(unsafe_code)]

use numeris::{optim::minimize_bfgs, Vector};

fn objective(x: f64, y: f64, b: f64) -> f64 {
    (1.0 - x).powi(2) + b * (y - x * x).powi(2)
}

fn trace(x0: f64, y0: f64, b: f64) -> (Vec<[f64; 2]>, bool) {
    let mut path = Vec::new();
    let result = minimize_bfgs(
        |v| objective(v[0], v[1], b),
        |v| {
            // The gradient is evaluated at the initial and accepted points only.
            let (x, y) = (v[0], v[1]);
            path.push([x, y]);
            let dy = 2.0 * b * (y - x * x);
            Vector::from_array([2.0 * (x - 1.0) - 2.0 * x * dy, dy])
        },
        &Vector::from_array([x0, y0]),
        &Default::default(),
    );
    (path, result.is_ok())
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::cell::RefCell;

    thread_local! { static PATH: RefCell<Vec<[f64; 2]>> = const { RefCell::new(Vec::new()) }; }

    // SAFETY: Unique demo symbol with only numeric arguments and return value.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn optim_value(x: f64, y: f64, b: f64) -> f64 {
        objective(x, y, b)
    }

    // SAFETY: Unique scalar-only export. Negative length indicates failure.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn optim_trace(x: f64, y: f64, b: f64) -> i32 {
        let (path, converged) = trace(x, y, b);
        let n = path.len() as i32;
        PATH.replace(path);
        if converged {
            n
        } else {
            -n
        }
    }

    // SAFETY: Unique scalar-only export. Array indexing remains bounds checked.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn optim_point(i: usize, axis: usize) -> f64 {
        PATH.with_borrow(|path| path[i][axis])
    }
}

#[test]
fn descends_to_known_minimum() {
    for b in [1.0, 10.0, 100.0] {
        for (x, y) in [(-1.2, 1.0), (1.0, 1.0), (0.0, -1.0), (1.7, 2.2)] {
            let (path, converged) = trace(x, y, b);
            assert!(converged);
            assert_eq!(path[0], [x, y]);
            for pair in path.windows(2) {
                let (p, q) = (pair[0], pair[1]);
                assert!(objective(p[0], p[1], b) >= objective(q[0], q[1], b));
            }
            let [x, y] = *path.last().unwrap();
            assert!((x - 1.0).hypot(y - 1.0) < 1e-5);
        }
    }
}
