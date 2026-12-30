// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Adaptive Rosenbrock integration for stiff systems of differential equations.
//!
//! # References
//!
//! - E. Hairer & G. Wanner, "Solving Ordinary Differential Equations II" (1996), §IV.7
//! - E. Hairer, rodas.f — <http://www.unige.ch/~hairer/prog/stiff/rodas.f>
//! - OrdinaryDiffEq.jl (SciML/Julia) — Rosenbrock integrators

use super::adaptive::{rejected_step_factor, MAX_CONSECUTIVE_REJECTS};
use super::{AdaptiveSettings, OdeError};
use crate::linalg::lu::{lu_in_place, lu_solve};
use crate::matrix::vector::Vector;
use crate::traits::FloatScalar;
use crate::Matrix;

/// Type alias for Rosenbrock solutions (always vector state).
pub type RosenbrockSolution<T, const S: usize> = super::Solution<T, S, 1>;

/// Trait for Rosenbrock (linearly-implicit Runge-Kutta) solvers.
///
/// Each solver is a zero-size struct that implements this trait with
/// const coefficient arrays. `STAGES` is the number of stages.
///
/// Unlike explicit RK methods ([`super::RKAdaptive`]), Rosenbrock methods
/// solve linear systems involving the Jacobian at each stage, making them
/// suitable for stiff ODEs without requiring nonlinear Newton iterations.
///
/// Each step solves:
///
/// ```text
/// (I/(hγ) − J) k_i = f(t + α_i h, y + Σ a_ij k_j) + Σ (c_ij/h) k_j + h γ_i ∂f/∂t
/// ```
///
/// where `J = ∂f/∂y` is factored once per step via LU decomposition and
/// `γ_i` are the row sums of Γ ([`Self::GAMMA_SUM`]). The `∂f/∂t` term keeps
/// the method at full order on non-autonomous problems; it is estimated once
/// per step by a forward difference in `t` (one extra evaluation of `f`), as
/// `rodas.f` does when no analytic time derivative is supplied.
/// The solution is `y_{n+1} = y_n + Σ m_i k_i` and the error estimate
/// is `err = Σ (m_i − m̂_i) k_i`.
pub trait Rosenbrock<const STAGES: usize> {
    /// Stage coupling matrix (lower-triangular, zero diagonal).
    const A: [[f64; STAGES]; STAGES];
    /// Off-diagonal Γ coupling (lower-triangular, zero diagonal).
    const C: [[f64; STAGES]; STAGES];
    /// Shared diagonal element of the Γ matrix.
    const GAMMA_DIAG: f64;
    /// Time offsets for each stage.
    const ALPHA: [f64; STAGES];
    /// Row sums of the full Γ matrix (diagonal + off-diagonal) — the weights
    /// `γ_i` of the `h γ_i ∂f/∂t` term in each stage equation.
    const GAMMA_SUM: [f64; STAGES];
    /// Solution weights (higher-order).
    const M: [f64; STAGES];
    /// Embedded solution weights (for error estimation).
    const MHAT: [f64; STAGES];
    /// Order of the higher-order method.
    const ORDER: usize;

    /// Integrate from `t0` to `tf` with user-supplied Jacobian.
    ///
    /// `jac(t, y)` must return the Jacobian matrix `∂f/∂y` at `(t, y)`.
    ///
    /// # Example
    ///
    /// ```
    /// use numeris::ode::{Rosenbrock, RODAS4, AdaptiveSettings};
    /// use numeris::{Vector, Matrix};
    ///
    /// // Stiff decay: y' = -1000*y, y(0) = 1, exact: e^{-1000t}
    /// let y0 = Vector::from_array([1.0_f64]);
    /// let settings = AdaptiveSettings::default();
    /// let sol = RODAS4::integrate(
    ///     0.0, 0.01, &y0,
    ///     |_t, y| Vector::from_array([-1000.0 * y[0]]),
    ///     |_t, _y| Matrix::new([[-1000.0]]),
    ///     &settings,
    /// ).unwrap();
    /// let exact = (-1000.0_f64 * 0.01).exp();
    /// assert!((sol.y[0] - exact).abs() < 1e-6);
    /// ```
    fn integrate<T: FloatScalar, const S: usize>(
        t0: T,
        tf: T,
        y0: &Vector<T, S>,
        f: impl FnMut(T, &Vector<T, S>) -> Vector<T, S>,
        jac: impl FnMut(T, &Vector<T, S>) -> Matrix<T, S, S>,
        settings: &AdaptiveSettings<T>,
    ) -> Result<RosenbrockSolution<T, S>, OdeError> {
        rosenbrock_step_loop::<Self, T, S, STAGES>(t0, tf, y0, f, JacSource::User(jac), settings)
    }

    /// Integrate from `t0` to `tf` with automatic finite-difference Jacobian.
    ///
    /// The Jacobian is computed internally via forward differences.
    /// Costs an extra `S` function evaluations per step.
    ///
    /// # Example
    ///
    /// ```
    /// use numeris::ode::{Rosenbrock, RODAS4, AdaptiveSettings};
    /// use numeris::Vector;
    ///
    /// // Stiff decay: y' = -1000*y
    /// let y0 = Vector::from_array([1.0_f64]);
    /// let settings = AdaptiveSettings::default();
    /// let sol = RODAS4::integrate_auto(
    ///     0.0, 0.01, &y0,
    ///     |_t, y| Vector::from_array([-1000.0 * y[0]]),
    ///     &settings,
    /// ).unwrap();
    /// let exact = (-1000.0_f64 * 0.01).exp();
    /// assert!((sol.y[0] - exact).abs() < 1e-6);
    /// ```
    fn integrate_auto<T: FloatScalar, const S: usize>(
        t0: T,
        tf: T,
        y0: &Vector<T, S>,
        f: impl FnMut(T, &Vector<T, S>) -> Vector<T, S>,
        settings: &AdaptiveSettings<T>,
    ) -> Result<RosenbrockSolution<T, S>, OdeError> {
        rosenbrock_step_loop::<Self, T, S, STAGES>(
            t0,
            tf,
            y0,
            f,
            JacSource::<fn(T, &Vector<T, S>) -> Matrix<T, S, S>>::Auto,
            settings,
        )
    }
}

/// Internal enum to distinguish user-supplied vs auto Jacobian.
enum JacSource<J> {
    User(J),
    Auto,
}

/// Core integration loop shared by `integrate` and `integrate_auto`.
fn rosenbrock_step_loop<R, T, const S: usize, const STAGES: usize>(
    t0: T,
    tf: T,
    y0: &Vector<T, S>,
    mut f: impl FnMut(T, &Vector<T, S>) -> Vector<T, S>,
    mut jac_source: JacSource<impl FnMut(T, &Vector<T, S>) -> Matrix<T, S, S>>,
    settings: &AdaptiveSettings<T>,
) -> Result<RosenbrockSolution<T, S>, OdeError>
where
    R: Rosenbrock<STAGES> + ?Sized,
    T: FloatScalar,
{
    let one = T::one();
    let zero = T::zero();
    if t0 == tf {
        return super::Solution::unchanged(t0, *y0, settings);
    }
    let tdir = if tf > t0 { one } else { -one };

    let mut t = t0;
    let mut y = *y0;
    let mut nevals: usize = 0;
    let mut naccept: usize = 0;
    let mut nreject: usize = 0;

    // PID controller state
    let mut enorm_prev = T::from(1.0e-4).unwrap();
    let mut enorm_prev2 = T::from(1.0e-4).unwrap();

    // Consecutive rejection counter for robustness
    let mut consecutive_rejects: usize = 0;

    let (mut h, init_evals) =
        super::adaptive::initial_step(t0, tf, y0, &mut f, settings, R::ORDER)?;
    nevals += init_evals;

    // Reusable LU storage
    let mut w_mat = Matrix::<T, S, S>::zeros();
    let mut perm = [0usize; S];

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

    let gamma = T::from(R::GAMMA_DIAG).unwrap();

    // PID step-size controller coefficients (Söderlind & Wang 2006)
    let order_f = T::from(R::ORDER).unwrap();
    let beta1 = T::from(0.7).unwrap() / order_f;
    let beta2 = T::from(0.4).unwrap() / order_f;
    let beta3 = T::from(0.1).unwrap() / order_f;

    // The controller's latest *unclamped* proposal, reported as
    // `Solution::next_step` so a follow-on integration can warm-start.
    let mut h_next;

    loop {
        h_next = h;
        // Clamp step to not overshoot end
        if (tdir > zero && (t + h) >= tf) || (tdir < zero && (t + h) <= tf) {
            h = tf - t;
        }

        let inv_hgamma = one / (h * gamma);

        // Evaluate f at current point
        let fy = f(t, &y);
        nevals += 1;

        // Get Jacobian
        let jac_mat = match &mut jac_source {
            JacSource::User(jac_fn) => jac_fn(t, &y),
            JacSource::Auto => {
                // Reuse the already-evaluated fy as the base value (no extra eval).
                let j = crate::fdiff::forward_diff_jacobian(&y, &fy, |yp| f(t, yp));
                nevals += S;
                j
            }
        };

        // Time derivative ∂f/∂t at (t, y), by forward difference with the
        // step rodas.f uses (IDFX = 0): δ = √(ε · max(1e-5, |t|)). Without
        // the h γ_i ∂f/∂t stage term below, a non-autonomous f degrades the
        // method to order 1 (it becomes a W-method missing J's t-column).
        let dfdt = {
            let delta = (T::epsilon() * t.abs().max(T::from(1.0e-5).unwrap())).sqrt();
            let t_pert = t + delta;
            // Divide by the step actually taken: (t + δ) − t is exact, δ is not.
            let delta = t_pert - t;
            nevals += 1;
            (f(t_pert, &y) - fy) * (one / delta)
        };

        // Form W = I/(hγ) − J and LU-factorize
        for i in 0..S {
            for j in 0..S {
                w_mat[(i, j)] = -jac_mat[(i, j)];
            }
            w_mat[(i, i)] = w_mat[(i, i)] + inv_hgamma;
        }

        if lu_in_place(&mut w_mat, &mut perm).is_err() {
            return Err(OdeError::SingularJacobian);
        }

        // Compute stages k_1, ..., k_STAGES
        //
        // Stage formula (Hairer & Wanner II eq. IV.7.4', rodas.f):
        //   (I/(hγ) − J) k_i = f(t + α_i h, y + Σ a_ij k_j) + Σ (c_ij/h) k_j
        //                      + h γ_i ∂f/∂t
        //
        // The C coefficients couple stages directly (no J multiplication).
        // Solution: y_{n+1} = y_n + Σ m_i k_i
        let mut karr = [Vector::<T, S>::zeros(); STAGES];

        for i in 0..STAGES {
            // Stage argument: y + Σ a_ij k_j
            let mut y_stage = y;
            for jj in 0..i {
                let a_ij = T::from(R::A[i][jj]).unwrap();
                if a_ij != zero {
                    y_stage += karr[jj] * a_ij;
                }
            }

            // f at the stage point (reuse fy for stage 0)
            let ti = t + T::from(R::ALPHA[i]).unwrap() * h;
            let fi = if i == 0 {
                fy
            } else {
                nevals += 1;
                f(ti, &y_stage)
            };

            // RHS = fi + Σ (c_ij/h) k_j
            let mut rhs = fi;
            if i > 0 {
                let inv_h = one / h;
                for jj in 0..i {
                    let c_ij = T::from(R::C[i][jj]).unwrap();
                    if c_ij != zero {
                        rhs += karr[jj] * (c_ij * inv_h);
                    }
                }
            }

            // + h γ_i ∂f/∂t (exactly zero for autonomous f: f(t+δ, y) == f(t, y))
            let gamma_i = T::from(R::GAMMA_SUM[i]).unwrap();
            if gamma_i != zero {
                rhs += dfdt * (h * gamma_i);
            }

            // Solve W k_i = rhs
            let mut rhs_flat = [zero; S];
            for idx in 0..S {
                rhs_flat[idx] = rhs[idx];
            }
            let mut ki_flat = [zero; S];
            lu_solve(&w_mat, &perm, &rhs_flat, &mut ki_flat);
            karr[i] = Vector::from_array(ki_flat);
        }

        // Solution: y_{n+1} = y_n + Σ m_i k_i
        let mut ynp1 = y;
        for (idx, ki) in karr.iter().enumerate() {
            let m_idx = T::from(R::M[idx]).unwrap();
            if m_idx != zero {
                ynp1 += *ki * m_idx;
            }
        }

        // Error estimate: err = Σ (m_i − m̂_i) k_i
        let mut yerr = Vector::<T, S>::zeros();
        for (idx, ki) in karr.iter().enumerate() {
            let diff = R::M[idx] - R::MHAT[idx];
            if diff.abs() > 1.0e-20 {
                yerr += *ki * T::from(diff).unwrap();
            }
        }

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
            // consecutive rejection (see `adaptive::rejected_step_factor`).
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

    Ok(super::Solution {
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
