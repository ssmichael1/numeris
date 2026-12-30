// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Synthetic grayscale landscape with repeatable salt-and-pepper noise.
//!
//! # References
//!
//! See Gonzalez and Woods, Digital Image Processing, 4th ed. (2018), ch. 3.

#![deny(unsafe_code)]

use numeris::imageproc::{
    gaussian_blur, gradient_magnitude, median_filter, sobel_gradients, BorderMode::Reflect,
};
use numeris::DynMatrix;

const SIDE: usize = 256;

fn scene(row: usize, col: usize) -> f32 {
    let (x, y) = (col as f32, row as f32);
    let sun = (x - 172.0).powi(2) + (y - 73.0).powi(2);
    if y >= 169.0 {
        let ripple = (y * 2.7 + 0.13 * x).sin() * (0.025 * x + y).cos();
        let light = (1.0 - (x - 172.0 + ripple * 20.0).abs() / 38.0).max(0.0);
        return 0.36 - 0.002 * (y - 169.0) + 0.07 * ripple + light * (0.4 + 0.3 * ripple);
    }
    let ridge = 4.0 * (x * 0.16).sin() + (x * 0.8).sin();
    if y > 123.0 + 0.44 * x.min(256.0 - x) + ridge {
        0.09
    } else if y > 79.0 + 0.74 * (x - 67.0).abs() + ridge {
        if y < 104.0 + 8.0 * (x * 0.27).sin() {
            0.94
        } else {
            0.27
        }
    } else if y > 91.0 + 0.65 * (x - 211.0).abs() - ridge {
        0.45
    } else if sun < 33.0 * 33.0 {
        1.0
    } else {
        0.16 + 0.004 * y
    }
}

fn noisy_scene(percent: u32) -> DynMatrix<f32> {
    DynMatrix::from_fn(SIDE, SIDE, |row, col| {
        // Hash the coordinates so increasing the slider keeps earlier speckles.
        let mut v = (row * SIDE + col) as u32;
        v = (v ^ (v >> 16)).wrapping_mul(0x7feb352d);
        v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
        v ^= v >> 16;
        if v % 100 < percent {
            (v >> 31) as f32
        } else {
            scene(row, col)
        }
    })
}

fn filter(input: &DynMatrix<f32>, mode: u32, radius: usize) -> DynMatrix<f32> {
    match mode {
        0 => median_filter(input, radius, Reflect),
        1 => gaussian_blur(input, radius as f32, Reflect),
        _ => {
            let blurred = gaussian_blur(input, radius as f32, Reflect);
            let (gx, gy) = sobel_gradients(&blurred, Reflect);
            gradient_magnitude(&gx, &gy)
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::cell::RefCell;
    thread_local! { static PIXELS: RefCell<Vec<u8>> = RefCell::new(vec![0; 2*SIDE*SIDE]); }

    // SAFETY: Unique export. Both row-major byte planes remain in module
    // storage and are read by the page before another render can overwrite them.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn image_render(mode: u32, noise: u32, radius: usize) -> *const u8 {
        let input = noisy_scene(noise);
        let output = filter(&input, mode, radius.clamp(1, 4));
        PIXELS.with_borrow_mut(|pixels| {
            let (before, after) = pixels.split_at_mut(SIDE * SIDE);
            for (plane, image) in [(before, input), (after, output)] {
                for (i, byte) in plane.iter_mut().enumerate() {
                    *byte = (image[(i / SIDE, i % SIDE)] * 255.0).round() as u8;
                }
            }
            pixels.as_ptr()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_removes_impulse_noise() {
        let clean = noisy_scene(0);
        let noisy = noisy_scene(10);
        let denoised = filter(&noisy, 0, 1);
        assert!((&denoised - &clean).frobenius_norm() < 0.5 * (&noisy - &clean).frobenius_norm());
    }

    #[test]
    fn constant_field_is_preserved_and_has_no_edges() {
        let flat = DynMatrix::fill(16, 16, 0.5);
        assert!((filter(&flat, 1, 2) - flat.clone()).frobenius_norm() < 1e-5);
        assert!(filter(&flat, 2, 2).frobenius_norm() < 1e-5);
    }
}
