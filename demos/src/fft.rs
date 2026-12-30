// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! A one-second record and its one-sided amplitude spectrum.
//!
//! # References
//!
//! For window leakage see [Harris (1978)](https://doi.org/10.1109/PROC.1978.10837).

#![deny(unsafe_code)]

use numeris::{fft::rfft, Complex};
use std::f64::consts::TAU;

const N: usize = 256;
const BINS: usize = N / 2 + 1;

fn analyze(a: f64, b: f64, gain: f64, hann: bool) -> [f64; N + BINS] {
    let mut result = [0.0; N + BINS];
    let mut weight_sum = 0.0;
    let samples: [f64; N] = std::array::from_fn(|i| {
        let phase = TAU * i as f64 / N as f64;
        let weight = if hann { 0.5 - 0.5 * phase.cos() } else { 1.0 };
        weight_sum += weight;
        weight * ((a * phase).sin() + gain * (b * phase).sin())
    });
    result[..N].copy_from_slice(&samples);
    let mut bins = [Complex::new(0.0, 0.0); BINS];
    rfft(&samples, &mut bins);
    for (k, z) in bins.iter().enumerate() {
        // Only interior bins have a distinct negative-frequency partner.
        let scale = if k == 0 || k == N / 2 { 1.0 } else { 2.0 };
        result[N + k] = scale * z.re.hypot(z.im) / weight_sum;
    }
    result
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use std::cell::Cell;
    thread_local! { static RESULT: Cell<[f64; N + BINS]> = const { Cell::new([0.0; N + BINS]) }; }

    // SAFETY: Unique export. The page reads the 385 f64 values from stable
    // module storage immediately, before the next call replaces them.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn fft_analyze(a: f64, b: f64, gain: f64, hann: bool) -> *const f64 {
        RESULT.set(analyze(a, b, gain, hann));
        RESULT.with(|data| data.as_ptr().cast())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tones_recover_their_amplitudes() {
        for hann in [false, true] {
            let data = analyze(12.0, 40.0, 0.6, hann);
            assert!((data[N + 12] - 1.0).abs() < 1e-12);
            assert!((data[N + 40] - 0.6).abs() < 1e-12);
            assert!((data[N + 13] - if hann { 0.5 } else { 0.0 }).abs() < 1e-12);
        }
    }

    #[test]
    fn off_bin_signal_preserves_mean_square() {
        let data = analyze(10.5, 43.5, 0.7, false);
        let power = data[..N].iter().map(|x| x * x).sum::<f64>() / N as f64;
        let spectrum = data[N].powi(2)
            + data[N + N / 2].powi(2)
            + data[N + 1..N + N / 2].iter().map(|x| x * x).sum::<f64>() / 2.0;
        assert!((power - spectrum).abs() < 1e-12);
    }
}
