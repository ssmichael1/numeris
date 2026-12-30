// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Step selection, error control and integration for adaptive Runge–Kutta methods.

use super::{OdeError, Solution};
use crate::traits::FloatScalar;
use crate::Matrix;

/// Settings for adaptive step-size control.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveSettings<T> {
    /// Absolute error tolerance (default: 1e-8).
    pub abs_tol: T,
    /// Relative error tolerance (default: 1e-8).
    pub rel_tol: T,
    /// Minimum step-size decrease factor (default: 0.2).
    pub min_factor: T,
    /// Maximum step-size increase factor (default: 10.0).
    pub max_factor: T,
    /// Safety factor for step-size controller (default: 0.9).
    pub safety: T,
    /// Minimum allowed step size (default: 1e-6).
    pub min_step: T,
    /// Maximum number of steps before returning [`OdeError::MaxStepsExceeded`]
    /// (default: 100_000).
    pub max_steps: usize,
    /// Whether to store dense output for interpolation (default: false).
    /// Only meaningful with the `std` feature.
    pub dense_output: bool,
    /// Optional minimum allowed step size for rejection logic (default: `None`).
    ///
    /// When set, if the proposed step size after rejection drops below `h_min`,
    /// the step size is clamped to `h_min` and the step is accepted with reduced
    /// accuracy rather than rejecting forever. This prevents infinite loops on
    /// stiff-ish systems that the solver cannot resolve.
    pub h_min: Option<T>,
    /// First step to attempt, as a magnitude — the sign of `tf - t0` is
    /// applied, and a value longer than the interval is clamped to it
    /// (default: `None`).
    ///
    /// `None` runs the Hairer–Nørsett–Wanner starting-step heuristic
    /// (*Solving ODEs I*, §II.4). It costs two extra derivative evaluations
    /// and is deliberately conservative: for a high-order method on a problem
    /// whose natural time scale is far from 1 in the working units (an orbit
    /// in metres and seconds, say) it can start several orders of magnitude
    /// below the working step and spend a dozen accepted steps growing into
    /// it. Supplying a value skips the heuristic entirely. Too large a value
    /// costs one rejection before the controller corrects it; too small a
    /// value is grown within a few steps. To continue a previous integration
    /// without that cold start, pass its [`Solution::next_step`].
    ///
    /// Zero or non-finite values return [`OdeError::InvalidInitialStep`].
    pub initial_step: Option<T>,
}

impl Default for AdaptiveSettings<f64> {
    fn default() -> Self {
        Self {
            abs_tol: 1e-8,
            rel_tol: 1e-8,
            min_factor: 0.2,
            max_factor: 10.0,
            safety: 0.9,
            min_step: 1e-6,
            max_steps: 100_000,
            dense_output: false,
            h_min: None,
            initial_step: None,
        }
    }
}

impl Default for AdaptiveSettings<f32> {
    fn default() -> Self {
        Self {
            abs_tol: 1e-6,
            rel_tol: 1e-6,
            min_factor: 0.2,
            max_factor: 10.0,
            safety: 0.9,
            min_step: 1e-4,
            max_steps: 100_000,
            dense_output: false,
            h_min: None,
            initial_step: None,
        }
    }
}

impl<T: FloatScalar> AdaptiveSettings<T> {
    fn validated_initial_step(&self) -> Result<Option<T>, OdeError> {
        if self
            .initial_step
            .is_some_and(|h| !h.is_finite() || h.is_zero())
        {
            return Err(OdeError::InvalidInitialStep);
        }
        Ok(self.initial_step)
    }
}

impl<T: FloatScalar, const M: usize, const N: usize> Solution<T, M, N> {
    /// A zero-length interval needs neither a starting-step estimate nor any stages.
    pub(super) fn unchanged(
        t: T,
        y: Matrix<T, M, N>,
        settings: &AdaptiveSettings<T>,
    ) -> Result<Self, OdeError> {
        Ok(Self {
            t,
            y,
            evals: 0,
            accepted: 0,
            rejected: 0,
            next_step: settings.validated_initial_step()?.unwrap_or_else(T::zero),
            #[cfg(feature = "std")]
            dense: None,
        })
    }
}

/// Choose the first step of an adaptive integration.
///
/// Uses [`AdaptiveSettings::initial_step`] when set (sign of `tf - t0`
/// applied, clamped to the interval, no derivative evaluations); otherwise the
/// Hairer–Nørsett–Wanner starting-step heuristic (*Solving ODEs I*, §II.4, as
/// adapted from OrdinaryDiffEq.jl), which spends two evaluations of `f`.
/// Returns the signed step and the number of evaluations used.
pub(super) fn initial_step<T: FloatScalar, const M: usize, const N: usize>(
    t0: T,
    tf: T,
    y0: &Matrix<T, M, N>,
    f: &mut impl FnMut(T, &Matrix<T, M, N>) -> Matrix<T, M, N>,
    settings: &AdaptiveSettings<T>,
    order: usize,
) -> Result<(T, usize), OdeError> {
    let interval = (tf - t0).abs();
    let tdir = if tf > t0 { T::one() } else { -T::one() };

    if let Some(h_user) = settings.validated_initial_step()? {
        let h_mag = h_user.abs();
        // Never start with a step longer than the whole interval.
        return Ok(((if h_mag < interval { h_mag } else { interval }) * tdir, 0));
    }

    let sci = y0.abs() * settings.rel_tol + settings.abs_tol;
    let d0 = y0.element_div(&sci).scaled_norm();
    let ydot0 = f(t0, y0);
    let d1 = ydot0.element_div(&sci).scaled_norm();
    // Clamp the probe step to |tf − t0| so the trial evaluation below
    // never samples `f` outside the integration interval (the heuristic
    // can otherwise overshoot it — or be infinite when `d1 == 0`).
    let h0_mag = T::from(0.01).unwrap() * d0 / d1;
    let h0 = (if h0_mag < interval { h0_mag } else { interval }) * tdir;
    let y1 = *y0 + ydot0 * h0;
    let ydot1 = f(t0 + h0, &y1);
    let d2 = (ydot1 - ydot0).element_div(&sci).scaled_norm() / h0;

    let dmax = if d1 > d2 { d1 } else { d2 };
    let order_t = T::from(order).unwrap();
    let h1 = if dmax < T::from(1e-15).unwrap() {
        let h0_abs = h0.abs();
        let floor = T::from(1e-6).unwrap();
        if h0_abs * T::from(1e-3).unwrap() > floor {
            h0_abs * T::from(1e-3).unwrap()
        } else {
            floor
        }
    } else {
        T::from(10.0)
            .unwrap()
            .powf(-(T::from(2.0).unwrap() + dmax.log10()) / order_t)
    };

    let h0_100 = T::from(100.0).unwrap() * h0.abs();
    let h1_abs = h1.abs();
    let h_mag = if h0_100 < h1_abs { h0_100 } else { h1_abs };
    // Never start with a step longer than the whole interval.
    Ok(((if h_mag < interval { h_mag } else { interval }) * tdir, 2))
}

/// Maximum number of consecutive step rejections before the adaptive
/// integrators give up with [`OdeError::TooManyRejections`].
///
/// [`rejected_step_factor`] shrinks `h` by at least 2× on every rejection
/// after the first, so this many consecutive rejections shrink the step by
/// at least 2⁴⁹ ≈ 5·10¹⁴ — the full useful dynamic range of an `f64` step.
/// The limit can therefore only be reached on a problem the solver cannot
/// resolve at *any* step size (a tolerance below machine precision, a
/// non-finite or noisy right-hand side), never by a kink or discontinuity
/// in an otherwise well-posed `f`.
pub(super) const MAX_CONSECUTIVE_REJECTS: usize = 50;

/// Divisor applied to the step size after a rejected step.
///
/// A single rejection uses the order-based estimate `enorm^β₁ / safety`,
/// which assumes the local error scales like `h^(p+1)`. That assumption
/// fails when the right-hand side has a kink or discontinuity inside the
/// step — there the error is O(h)–O(h²), so the high-order estimate shrinks
/// `h` far too gently (for a 9th-order method, `enorm = 30` gives a divisor
/// of only 1.4, and the number of rejections needed to step past the kink
/// grows without bound as the tolerance tightens). Repeated rejections are
/// the signature of exactly that case, so from the second consecutive
/// rejection on the divisor is at least 2, guaranteeing geometric progress.
/// Both branches are capped at `1 / settings.min_factor`.
pub(super) fn rejected_step_factor<T: FloatScalar>(
    enorm: T,
    beta1: T,
    consecutive_rejects: usize,
    settings: &AdaptiveSettings<T>,
) -> T {
    let one = T::one();
    let hi = one / settings.min_factor;
    let mut q = enorm.powf(beta1) / settings.safety;
    if consecutive_rejects > 1 {
        let two = one + one;
        if q < two {
            q = two;
        }
    }
    if q < hi {
        q
    } else {
        hi
    }
}

/// Trait for adaptive Runge-Kutta solvers.
///
/// Each solver is a zero-size struct that implements this trait with
/// const Butcher tableau coefficients. `STAGES` is the number of stages
/// and `NI` is the number of interpolation polynomial terms.
///
/// The Butcher coefficients are stored as `f64` even when integrating
/// with `f32` — they are compile-time constants cast via
/// `T::from(coeff).unwrap()` at use sites.
///
/// Step-size control uses a PID controller based on:
///
/// > G. Söderlind and L. Wang, "Adaptive time-stepping and computational
/// > stability," *J. Comput. Appl. Math.*, vol. 185, no. 2, pp. 225–243,
/// > 2006. <https://doi.org/10.1016/j.cam.2005.03.008>
pub trait RKAdaptive<const STAGES: usize, const NI: usize> {
    /// Butcher A matrix (lower triangular).
    const A: [[f64; STAGES]; STAGES];
    /// Weights for the higher-order solution.
    const B: [f64; STAGES];
    /// Error weights: `B[i] - Bhat[i]` for step error estimation.
    const BERR: [f64; STAGES];
    /// Nodes (abscissae).
    const C: [f64; STAGES];
    /// Interpolation coefficients (STAGES × NI).
    const BI: [[f64; NI]; STAGES];
    /// Order of the propagating (higher-order) method, used in the PID step-size controller.
    const ORDER: usize;
    /// First Same As Last optimization.
    const FSAL: bool;

    /// Integrate from `t0` to `tf` with initial state `y0`.
    ///
    /// The state can be a vector (`Matrix<T, S, 1>`) or a general matrix
    /// (`Matrix<T, M, N>`), enabling matrix ODE integration (e.g., state
    /// transition matrices, matrix Riccati equations).
    fn integrate<T: FloatScalar, const M: usize, const N: usize>(
        t0: T,
        tf: T,
        y0: &Matrix<T, M, N>,
        mut f: impl FnMut(T, &Matrix<T, M, N>) -> Matrix<T, M, N>,
        settings: &AdaptiveSettings<T>,
    ) -> Result<Solution<T, M, N>, OdeError> {
        if t0 == tf {
            return Solution::unchanged(t0, *y0, settings);
        }
        let mut nevals: usize = 0;
        let mut naccept: usize = 0;
        let mut nreject: usize = 0;
        let mut t = t0;
        let mut y = *y0;

        let one = T::one();
        let zero = T::zero();
        let tdir = if tf > t0 { one } else { -one };

        // PID controller state: two previous error norms (Söderlind & Wang 2006)
        let mut enorm_prev = T::from(1.0e-4).unwrap();
        let mut enorm_prev2 = T::from(1.0e-4).unwrap();

        let (mut h, init_evals) = initial_step(t0, tf, y0, &mut f, settings, Self::ORDER)?;
        nevals += init_evals;

        // PID step-size controller coefficients (Söderlind & Wang 2006, §4)
        //
        // The step-size ratio is: h_{n+1}/h_n = 1/q, where
        //   q = (e_n)^β₁ · (e_{n-1})^β₂ · (e_{n-2})^β₃ / safety
        //
        // Coefficients from Söderlind's H211b controller:
        //   β₁ = 1/p + α/p,  β₂ = -α/p,  β₃ ≈ 0  (with α = 1/4)
        // which for the full PID becomes:
        //   β₁ = 0.7/p,  β₂ = -0.4/p,  β₃ = 0
        // We extend to PID with a small β₃ for additional smoothing.
        let order_f = T::from(Self::ORDER).unwrap();
        let beta1 = T::from(0.7).unwrap() / order_f;
        let beta2 = T::from(0.4).unwrap() / order_f;
        let beta3 = T::from(0.1).unwrap() / order_f;

        // For FSAL methods, cache the last k evaluation
        let mut k_last: Option<Matrix<T, M, N>> = None;

        // Consecutive rejection counter for robustness
        let mut consecutive_rejects: usize = 0;

        #[cfg(feature = "std")]
        let mut dense_store = if settings.dense_output {
            Some(super::DenseOutput {
                t: Vec::new(),
                h: Vec::new(),
                stages: Vec::new(),
                y: Vec::new(),
            })
        } else {
            None
        };

        // The controller's latest *unclamped* proposal, reported as
        // `Solution::next_step` so a follow-on integration can warm-start.
        let mut h_next;

        loop {
            h_next = h;
            // Clamp step to not overshoot end
            if (tdir > zero && (t + h) >= tf) || (tdir < zero && (t + h) <= tf) {
                h = tf - t;
            }

            // Compute k-stages on the stack
            let mut karr = [Matrix::<T, M, N>::zeros(); STAGES];

            if Self::FSAL && k_last.is_some() {
                karr[0] = k_last.take().unwrap();
            } else {
                karr[0] = f(t, &y);
                nevals += 1;
            }

            for k in 1..STAGES {
                let mut ysum = y;
                for j in 0..k {
                    let a_kj = T::from(Self::A[k][j]).unwrap();
                    if a_kj != zero {
                        ysum += karr[j] * a_kj * h;
                    }
                }
                karr[k] = f(t + T::from(Self::C[k]).unwrap() * h, &ysum);
                nevals += 1;
            }

            // Higher-order solution
            let mut ynp1 = y / h;
            for (idx, ki) in karr.iter().enumerate() {
                let b_idx = T::from(Self::B[idx]).unwrap();
                if b_idx != zero {
                    ynp1 += *ki * b_idx;
                }
            }
            ynp1 *= h;

            // Error estimate
            let mut yerr = Matrix::<T, M, N>::zeros();
            for (idx, ki) in karr.iter().enumerate() {
                let berr_abs = Self::BERR[idx].abs();
                if berr_abs > 1.0e-20 {
                    let berr_t = T::from(Self::BERR[idx]).unwrap();
                    yerr += *ki * berr_t;
                }
            }
            yerr *= h;

            // Normalized error
            let enorm = {
                let ymax = y.abs().element_max(&ynp1.abs()) * settings.rel_tol + settings.abs_tol;
                yerr.element_div(&ymax).scaled_norm()
            };

            if !enorm.is_finite() {
                return Err(OdeError::StepNotFinite);
            }

            // PID step-size controller (coefficients precomputed above the loop)
            let q = {
                let raw = enorm.powf(beta1) / enorm_prev.powf(beta2) * enorm_prev2.powf(beta3)
                    / settings.safety;
                let lo = one / settings.max_factor;
                let hi = one / settings.min_factor;
                if raw < lo {
                    lo
                } else if raw > hi {
                    hi
                } else {
                    raw
                }
            };

            // Check if h_min forces acceptance
            let h_min_accept = if let Some(hm) = settings.h_min {
                h.abs() <= hm
            } else {
                false
            };

            if enorm < one || h.abs() <= settings.min_step || h_min_accept {
                // Accept step
                #[cfg(feature = "std")]
                if let Some(ref mut ds) = dense_store {
                    ds.t.push(t);
                    ds.h.push(h);
                    ds.stages.push(karr.to_vec());
                    ds.y.push(y);
                }

                if Self::FSAL {
                    k_last = Some(karr[STAGES - 1]);
                }

                let floor = T::from(1.0e-4).unwrap();
                enorm_prev2 = enorm_prev;
                enorm_prev = if enorm > floor { enorm } else { floor };
                t = t + h;
                y = ynp1;
                h = h / q;

                naccept += 1;
                consecutive_rejects = 0;
                if (tdir > zero && t >= tf) || (tdir < zero && t <= tf) {
                    break;
                }
            } else {
                // Reject step — shrink by at least 2× after the first
                // consecutive rejection (see `rejected_step_factor`).
                if Self::FSAL {
                    k_last = None;
                }
                nreject += 1;
                consecutive_rejects += 1;
                if consecutive_rejects > MAX_CONSECUTIVE_REJECTS {
                    return Err(OdeError::TooManyRejections);
                }
                h = h / rejected_step_factor(enorm, beta1, consecutive_rejects, settings);

                // Enforce h_min floor on rejected step size
                if let Some(hm) = settings.h_min {
                    if h.abs() < hm {
                        h = hm * tdir;
                    }
                }
            }

            if naccept + nreject >= settings.max_steps {
                return Err(OdeError::MaxStepsExceeded);
            }
        }

        Ok(Solution {
            t,
            y,
            evals: nevals,
            accepted: naccept,
            rejected: nreject,
            next_step: h_next,
            #[cfg(feature = "std")]
            dense: dense_store,
        })
    }

    /// Interpolate the dense output at a given point.
    ///
    /// Requires `std` feature and `dense_output = true` in settings.
    #[cfg(feature = "std")]
    fn interpolate<T: FloatScalar, const M: usize, const N: usize>(
        t_interp: T,
        sol: &Solution<T, M, N>,
    ) -> Result<Matrix<T, M, N>, OdeError> {
        let dense = sol.dense.as_ref().ok_or(OdeError::NoDenseOutput)?;
        if dense.t.is_empty() {
            return Err(OdeError::NoDenseOutput);
        }

        let forward = sol.t > dense.t[0];

        // Bounds check
        let (lo, hi) = if forward {
            (dense.t[0], sol.t)
        } else {
            (sol.t, dense.t[0])
        };
        if t_interp < lo || t_interp > hi {
            return Err(OdeError::InterpOutOfBounds);
        }

        // Find the step containing t_interp via binary search
        let idx = if forward {
            // dense.t is ascending; find last step where t[i] <= t_interp
            let i = dense.t.partition_point(|&x| x <= t_interp);
            i.saturating_sub(1)
        } else {
            // dense.t is descending; partition_point expects [true,..,false]
            // x >= t_interp is true for early (large) values, false for later (small) ones
            let i = dense.t.partition_point(|&x| x >= t_interp);
            i.saturating_sub(1)
        };

        let h = dense.h[idx];
        let t_frac = (t_interp - dense.t[idx]) / h;

        // Compute interpolant coefficients bi[i] = sum_j(BI[i][j] * t^(j+1))
        // Equation (6) of Verner 2010
        let mut bi = [T::zero(); STAGES];
        for i in 0..STAGES {
            let mut tj = T::one();
            let mut sum = T::zero();
            for j in 0..NI {
                tj = tj * t_frac;
                sum = sum + T::from(Self::BI[i][j]).unwrap() * tj;
            }
            bi[i] = sum;
        }

        // Equation (5): y_interp = (y/h + sum(k[i] * bi[i])) * h
        let mut result = dense.y[idx] / h;
        for (i, ki) in dense.stages[idx].iter().enumerate() {
            if bi[i] != T::zero() {
                result += *ki * bi[i];
            }
        }
        result *= h;

        Ok(result)
    }

    /// Interpolate the dense output at multiple points in one pass.
    ///
    /// `t_interps` must be sorted in the same direction as the integration
    /// (ascending for forward, descending for backward). This avoids
    /// repeated binary searches by walking the step index forward.
    ///
    /// Requires `std` feature and `dense_output = true` in settings.
    #[cfg(feature = "std")]
    fn interpolate_batch<T: FloatScalar, const M: usize, const N: usize>(
        t_interps: &[T],
        sol: &Solution<T, M, N>,
    ) -> Result<Vec<Matrix<T, M, N>>, OdeError> {
        let dense = sol.dense.as_ref().ok_or(OdeError::NoDenseOutput)?;
        if dense.t.is_empty() {
            return Err(OdeError::NoDenseOutput);
        }

        let forward = sol.t > dense.t[0];
        let (lo, hi) = if forward {
            (dense.t[0], sol.t)
        } else {
            (sol.t, dense.t[0])
        };

        let mut results = Vec::with_capacity(t_interps.len());
        let mut step_idx = 0usize;
        let n_steps = dense.t.len();

        for &t_interp in t_interps {
            if t_interp < lo || t_interp > hi {
                return Err(OdeError::InterpOutOfBounds);
            }

            // Advance step_idx forward to find the correct step
            // (assumes t_interps is sorted in the same direction as dense.t)
            if forward {
                while step_idx + 1 < n_steps && dense.t[step_idx + 1] <= t_interp {
                    step_idx += 1;
                }
            } else {
                while step_idx + 1 < n_steps && dense.t[step_idx + 1] >= t_interp {
                    step_idx += 1;
                }
            }

            let h = dense.h[step_idx];
            let t_frac = (t_interp - dense.t[step_idx]) / h;

            let mut bi = [T::zero(); STAGES];
            for i in 0..STAGES {
                let mut tj = T::one();
                let mut sum = T::zero();
                for j in 0..NI {
                    tj = tj * t_frac;
                    sum = sum + T::from(Self::BI[i][j]).unwrap() * tj;
                }
                bi[i] = sum;
            }

            let mut result = dense.y[step_idx] / h;
            for (i, ki) in dense.stages[step_idx].iter().enumerate() {
                if bi[i] != T::zero() {
                    result += *ki * bi[i];
                }
            }
            result *= h;
            results.push(result);
        }

        Ok(results)
    }
}
