// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Generic scalar fallback implementations for SIMD-dispatched operations.
//!
//! These are used for types that don't have SIMD specializations (integers,
//! complex numbers) or on architectures without SIMD support.

use crate::traits::Scalar;

/// Dot product of two slices (scalar fallback).
///
/// Uses Kahan compensated summation for improved numerical accuracy
/// when accumulating many floating-point products.
#[inline]
pub fn dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = T::zero();
    let mut comp = T::zero(); // Kahan compensation
    for i in 0..a.len() {
        let prod = a[i] * b[i];
        let y = prod - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Matrix multiply C += A * B with register-blocked micro-kernel and k-blocking.
///
/// Uses a 4×4 register-blocked approach with k-blocking (KC=256) to keep the
/// A panel and B micro-panel in L2 cache. Accumulates the full k-block in
/// local variables before writing back to C. Technique inspired by nano-gemm
/// (Sarah Quinones, <https://github.com/sarah-quinones/nano-gemm>).
///
/// `a` is m×n, `b` is n×p, `c` is m×p (all column-major flat slices).
/// Column-major indexing: element (row, col) is at `col * nrows + row`.
#[inline]
pub fn matmul<T: Scalar>(a: &[T], b: &[T], c: &mut [T], m: usize, n: usize, p: usize) {
    debug_assert_eq!(a.len(), m * n);
    debug_assert_eq!(b.len(), n * p);
    debug_assert_eq!(c.len(), m * p);

    const MR: usize = 4;
    const NR: usize = 4;
    const KC: usize = 256;

    let m_full = (m / MR) * MR;
    let p_full = (p / NR) * NR;

    let mut kb = 0;
    while kb < n {
        let k_end = (kb + KC).min(n);

        // Interior: full MR×NR tiles, register-blocked
        for jb in 0..p_full / NR {
            let j0 = jb * NR;
            for ib in 0..m_full / MR {
                let i0 = ib * MR;

                // 16 scalar accumulators (4 rows × 4 cols)
                let mut acc = [[T::zero(); NR]; MR];

                for k in kb..k_end {
                    let a_base = k * m + i0;
                    for jj in 0..NR {
                        let b_val = b[(j0 + jj) * n + k];
                        for ii in 0..MR {
                            acc[ii][jj] = acc[ii][jj] + a[a_base + ii] * b_val;
                        }
                    }
                }

                // Write back: C += acc
                for jj in 0..NR {
                    let c_base = (j0 + jj) * m + i0;
                    for ii in 0..MR {
                        c[c_base + ii] = c[c_base + ii] + acc[ii][jj];
                    }
                }
            }
        }

        // Bottom edge: rows m_full..m, cols 0..p_full
        for j in 0..p_full {
            for k in kb..k_end {
                let b_kj = b[j * n + k];
                let a_col = k * m;
                let c_col = j * m;
                for i in m_full..m {
                    c[c_col + i] = c[c_col + i] + a[a_col + i] * b_kj;
                }
            }
        }

        // Right edge: cols p_full..p, all rows
        for j in p_full..p {
            for k in kb..k_end {
                let b_kj = b[j * n + k];
                for i in 0..m {
                    c[j * m + i] = c[j * m + i] + a[k * m + i] * b_kj;
                }
            }
        }

        kb += KC;
    }
}

/// Element-wise addition: out[i] = a[i] + b[i].
#[inline]
pub fn add_slices<T: Scalar>(a: &[T], b: &[T], out: &mut [T]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    for i in 0..a.len() {
        out[i] = a[i] + b[i];
    }
}

/// Element-wise subtraction: out[i] = a[i] - b[i].
#[inline]
pub fn sub_slices<T: Scalar>(a: &[T], b: &[T], out: &mut [T]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), out.len());
    for i in 0..a.len() {
        out[i] = a[i] - b[i];
    }
}

/// Scalar multiplication: out[i] = a[i] * scalar.
#[inline]
pub fn scale_slices<T: Scalar>(a: &[T], scalar: T, out: &mut [T]) {
    debug_assert_eq!(a.len(), out.len());
    for i in 0..a.len() {
        out[i] = a[i] * scalar;
    }
}

/// In-place addition: a[i] += b[i].
///
/// Used only by `DynMatrix` arithmetic, so gated on `alloc`.
#[cfg(feature = "alloc")]
#[inline]
pub fn add_assign_slices<T: Scalar>(a: &mut [T], b: &[T]) {
    debug_assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        a[i] = a[i] + b[i];
    }
}

/// In-place subtraction: a[i] -= b[i].
///
/// Used only by `DynMatrix` arithmetic, so gated on `alloc`.
#[cfg(feature = "alloc")]
#[inline]
pub fn sub_assign_slices<T: Scalar>(a: &mut [T], b: &[T]) {
    debug_assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        a[i] = a[i] - b[i];
    }
}

/// In-place scale: a[i] *= scalar.
///
/// The fallback for `scale_in_place_dispatch`, so it is not `alloc`-gated like
/// its `add`/`sub` siblings — Cholesky reaches it on no-std builds.
#[inline]
pub fn scale_assign_slices<T: Scalar>(a: &mut [T], scalar: T) {
    for i in 0..a.len() {
        a[i] = a[i] * scalar;
    }
}

/// AXPY: y[i] = y[i] - alpha * x[i].
///
/// This is the core operation in Gaussian elimination, Householder reflections,
/// and most linalg inner loops. Uses subtraction because that's the dominant
/// pattern in decompositions.
#[inline]
#[allow(dead_code)]
pub fn axpy_neg<T: Scalar>(y: &mut [T], alpha: T, x: &[T]) {
    debug_assert_eq!(y.len(), x.len());
    for i in 0..y.len() {
        y[i] = y[i] - alpha * x[i];
    }
}

/// AXPY: y[i] = y[i] + alpha * x[i].
///
/// Positive variant used in matrix-vector products and accumulation loops.
#[inline]
#[allow(dead_code)]
pub fn axpy_pos<T: Scalar>(y: &mut [T], alpha: T, x: &[T]) {
    debug_assert_eq!(y.len(), x.len());
    for i in 0..y.len() {
        y[i] = y[i] + alpha * x[i];
    }
}

/// Strided 1D correlation: out[i] = Σ_k kernel[k] · src[i + k·stride].
#[inline]
#[allow(dead_code)]
pub fn conv1d<T: Scalar>(out: &mut [T], src: &[T], kernel: &[T], stride: usize) {
    debug_assert!(stride >= 1);
    debug_assert!(kernel.is_empty() || src.len() >= out.len() + (kernel.len() - 1) * stride);
    for (i, cell) in out.iter_mut().enumerate() {
        let mut sum = T::zero();
        for (k, &w) in kernel.iter().enumerate() {
            sum = sum + w * src[i + k * stride];
        }
        *cell = sum;
    }
}

/// Decimation-in-time radix-2 butterfly on deinterleaved (structure-of-arrays)
/// real/imaginary slices — the reference for the SIMD FFT kernels.
///
/// For each `k`: `v = bot[k] · w[k]` (complex), then `top[k] += v`,
/// `bot[k] -= v`. `tr`/`ti` are the top halves, `br`/`bi` the bottom halves,
/// and `wr`/`wi` the stage twiddles, all of equal length.
#[inline]
#[allow(dead_code)]
pub fn fft_butterfly<T: Scalar>(
    tr: &mut [T],
    ti: &mut [T],
    br: &mut [T],
    bi: &mut [T],
    wr: &[T],
    wi: &[T],
) {
    let half = tr.len();
    debug_assert_eq!(ti.len(), half);
    debug_assert_eq!(br.len(), half);
    debug_assert_eq!(bi.len(), half);
    debug_assert_eq!(wr.len(), half);
    debug_assert_eq!(wi.len(), half);
    for k in 0..half {
        // v = bot[k] * w[k]
        let vr = br[k] * wr[k] - bi[k] * wi[k];
        let vi = br[k] * wi[k] + bi[k] * wr[k];
        let trk = tr[k];
        let tik = ti[k];
        tr[k] = trk + vr;
        ti[k] = tik + vi;
        br[k] = trk - vr;
        bi[k] = tik - vi;
    }
}

/// Decimation-in-time radix-4 butterfly on deinterleaved (structure-of-arrays)
/// slices — the reference for the SIMD `fft_butterfly4` kernels.
///
/// Fuses two radix-2 stages (`len = 2q` then `4q`): with `w1 = w^k`,
/// `w2 = w^2k`, `w3 = w^3k` for `w = exp(-2πi/4q)`,
/// `t1 = w2·b`, `t2 = w1·c`, `t3 = w3·d`, `a' = a + t1`, `b' = a − t1`,
/// `u = t2 + t3`, `v = t2 − t3`, then `a ← a' + u`, `c ← a' − u`,
/// `b ← b' − i·v`, `d ← b' + i·v`. All fourteen slices have equal length.
#[inline]
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn fft_butterfly4<T: Scalar>(
    ar: &mut [T],
    ai: &mut [T],
    br: &mut [T],
    bi: &mut [T],
    cr: &mut [T],
    ci: &mut [T],
    dr: &mut [T],
    di: &mut [T],
    w1r: &[T],
    w1i: &[T],
    w2r: &[T],
    w2i: &[T],
    w3r: &[T],
    w3i: &[T],
) {
    let q = ar.len();
    for s in [
        &*ai, &*br, &*bi, &*cr, &*ci, &*dr, &*di, w1r, w1i, w2r, w2i, w3r, w3i,
    ] {
        debug_assert_eq!(s.len(), q);
    }
    for k in 0..q {
        let t1r = br[k] * w2r[k] - bi[k] * w2i[k];
        let t1i = br[k] * w2i[k] + bi[k] * w2r[k];
        let t2r = cr[k] * w1r[k] - ci[k] * w1i[k];
        let t2i = cr[k] * w1i[k] + ci[k] * w1r[k];
        let t3r = dr[k] * w3r[k] - di[k] * w3i[k];
        let t3i = dr[k] * w3i[k] + di[k] * w3r[k];
        let (apr, api) = (ar[k] + t1r, ai[k] + t1i);
        let (bpr, bpi) = (ar[k] - t1r, ai[k] - t1i);
        let (ur, ui) = (t2r + t3r, t2i + t3i);
        let (vr, vi) = (t2r - t3r, t2i - t3i);
        ar[k] = apr + ur;
        ai[k] = api + ui;
        cr[k] = apr - ur;
        ci[k] = api - ui;
        br[k] = bpr + vi;
        bi[k] = bpi - vr;
        dr[k] = bpr - vi;
        di[k] = bpi + vr;
    }
}
