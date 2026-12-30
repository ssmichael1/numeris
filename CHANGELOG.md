<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Changelog

Release notes for Numeris, ordered from newest to oldest.

## 0.8.1

- Added seven [interactive WebAssembly demos](https://numeris-rs.dev/demos/) with Rust source, including an inverted pendulum and a Kalman filter.
  ([#62](https://github.com/ssmichael1/numeris/pull/62))

- Added `Vector::try_normalize()` and `DynVector::try_normalize()`. Both return
  `None` for zero or empty vectors. `normalize()` still panics in those cases.
  ([#58](https://github.com/ssmichael1/numeris/pull/58))

## 0.8.0

### Compatibility and migration ([#57](https://github.com/ssmichael1/numeris/pull/57))

- **Breaking change.** `nalgebra` now selects 0.35. Applications on 0.33 or 0.34 should switch to
  `nalgebra-033` or `nalgebra-034`. The previous version range could resolve
  a second incompatible nalgebra. All three adapters support `no_std`.
- Borrow fixed and dynamic storage through `as_nalgebra()` and
  `as_nalgebra_mut()` using the adapter's version-specific view trait.
- Public in-place LU, Cholesky and QR functions accept nalgebra views with
  contiguous columns. Safe disjoint column borrows replace the unsafe split.
- The optional `approx` feature adds absolute, relative and ULP comparisons
  for matrices, vectors and quaternions.
- Added `SMatrix`, `SVector`, `RowSVector`, `DMatrix`, `DVector`, `shape()` and
  explicit row-major and column-major slice constructors.
- Owned nalgebra dynamic matrix and vector conversions reuse the backing buffer.
  Raw quaternion conversions preserve components and checked conversion to
  `UnitQuaternion` normalizes finite nonzero inputs.
- Redesigned the guides and added reproducible benchmarks for matrix operations and nalgebra conversions.

### Numerical and validation fixes

- Real symmetric 3×3 matrices with repeated eigenvalues now retain an orthonormal eigenbasis ([#52](https://github.com/ssmichael1/numeris/pull/52)).
- Fixed-size inverses through 4×4 now scale the input before forming cofactors and use pivoted LU when the normalized determinant is small ([#53](https://github.com/ssmichael1/numeris/pull/53)).
- Complex SVD and Hermitian eigendecomposition preserve phase information during reduction to real form ([#54](https://github.com/ssmichael1/numeris/pull/54)).
- QR, pivoted QR, LU and real Schur use scale-aware tests for small pivots and deflation ([#55](https://github.com/ssmichael1/numeris/pull/55)).
- Adaptive Runge–Kutta and Rosenbrock solvers return the initial state without
  evaluating the derivative when the start and end times coincide.
- Dynamic matrix indexing checks both coordinates. An out-of-range row can
  no longer read or overwrite the next column.
- Vector and Frobenius squared norms sum squared magnitudes for complex
  floating-point inputs, preserving the existing return types.
- Euclidean and Frobenius norms fall back to `hypot` when the sum of squares
  overflows or underflows.
- Normalizing a zero vector now panics for both fixed and dynamic vectors.
- Serde rejects ragged dynamic matrix rows even when their combined length
  matches the declared shape.

## 0.7.1

- **`nalgebra` feature accepts nalgebra 0.33 through 0.35** ([#50](https://github.com/ssmichael1/numeris/pull/50)).
  The optional dependency was pinned to `0.33`, so a crate on a newer nalgebra got a
  second copy and the `From`/`Into` conversions did not apply to its types. The
  requirement is now `>=0.33, <0.36`: Cargo unifies it with whichever of those
  versions the rest of the dependency graph uses (and picks the newest when nothing
  else constrains it). CI runs the interop tests against each supported minor.
- **New `mint` feature — conversions to and from [mint](https://docs.rs/mint) types** ([#51](https://github.com/ssmichael1/numeris/pull/51)).
  `mint` is the neutral exchange format that nalgebra, glam, cgmath and others all
  convert to, so it gives interop that does not depend on which version of those
  crates is in the build. `From` in both directions for `Vector<T, N>` (N = 2, 3, 4)
  ↔ `Vector2`/`3`/`4` and `Point2`/`3`; `Matrix<T, R, C>` (R, C ∈ {2, 3, 4}) ↔
  `ColumnMatrix…` and `RowMatrix…`; `Quaternion` ↔ `mint::Quaternion`; plus
  `mint::IntoMint`. No-std, no further dependencies. Larger and dynamic types have
  no `mint` counterpart and still go through the `nalgebra` feature or a slice.
  With `nalgebra` also enabled, the feature turns on nalgebra's `convert-mint`, and
  the two-hop route is tested against the direct conversions on each supported
  nalgebra minor.

## 0.7.0

Runtime SIMD dispatch, and an MSRV bump to 1.89 that it needs — hence the minor
bump. No public API changes. Also the first published release with the RODAS4
fix (0.6.1 was never published; its entry is folded in here).

- **Fix: RODAS4 lost its order on non-autonomous problems** ([#46](https://github.com/ssmichael1/numeris/issues/46)).
  The Rosenbrock stage equation was missing the `h γ_i ∂f/∂t` term
  (Hairer & Wanner II, eq. IV.7.4'), so whenever `f` depended on `t` the method
  behaved as a first-order W-method. Fixed-step errors on a forced pendulum go from
  first-order (1.1e-4 at 128 steps) to fourth-order (1.6e-12); in adaptive mode a
  1e-10 tolerance now takes 131 steps instead of 62,422, and the result actually
  meets it. `∂f/∂t` is estimated once per step by a forward difference in `t` (as
  `rodas.f` does without an analytic derivative), costing one extra evaluation of
  `f` per step. `Rosenbrock::GAMMA_SUM`, previously declared but unused, now
  supplies the `γ_i`. Autonomous problems give the same results as before, apart
  from that extra evaluation. Thanks to @rcgiri-physics for the report and analysis.
- **New `runtime-dispatch` feature — runtime SIMD tier selection on x86_64.**
  Until now the AVX / AVX-512 kernels were only compiled when the matching
  target feature was enabled crate-wide (`-C target-cpu=native`), which is
  useless for a binary built once and run on many machines. With the feature
  (implies `std`), every x86_64 build contains all three tiers — each kernel now
  carries its own `#[target_feature(enable = ...)]` — and a private `isa()`
  selector picks the widest one the running CPU and OS support via a one-time
  `std::is_x86_feature_detected!` probe, cached in a single byte (one relaxed
  load and a compare per dispatch thereafter — not benchmarked; expected to be
  within the code-alignment noise of even the smallest fixed-size operations).
  The compile-time target features remain a floor the probe can only raise, so
  a `target-cpu=native` build is unchanged: the selector is a constant and the
  dispatch `match` folds away. aarch64 is untouched (NEON is the baseline).
  Purely additive in API terms; note that because the tiers round differently
  (fused vs. separate multiply-add, reduction order), the same binary can now
  give results that differ at round-off level between machines — compare with a
  tolerance across machines, or build without the feature to pin the tier.
- **`simd` internals.** The per-ISA `cfg` ladders in every `*_dispatch` function
  collapsed into one `x86_select!` macro over the `Isa` tier; the AVX / AVX-512
  modules compile on every x86_64 target (dead without the feature or the
  matching target feature, and dropped by the linker). This adds the crate's
  single dispatch-site `unsafe` — calling a `#[target_feature]` function, which
  is unsafe unless the caller carries the same attribute (a crate-wide
  `-C target-feature` flag does not count) — with the compile-time floor or
  the probe as its documented justification. Register-only
  intrinsic calls (broadcasts, horizontal sums) inside the attributed kernels no
  longer need `unsafe` and lost it; the shared kernel macros take an
  `@feature "avx"` argument that emits the attribute. New tests run every tier
  the CPU supports directly against the scalar reference, and check the probe
  against `std`'s.
- **MSRV bumped to 1.89** (from 1.80): safe functions may carry
  `#[target_feature]` from 1.86 (otherwise every kernel would have to become an
  `unsafe fn`), and the AVX-512 intrinsics stabilized in 1.89 (they are now
  compiled unconditionally on x86_64). The bump unlocked two clippy lints:
  `manual_is_multiple_of` (seven `n % k == 0` sites rewritten) and
  `chunks_exact_to_as_chunks` (the hand-written `dot` kernels of all eight ISA
  files and two `fft` helpers now use `as_chunks::<N>()`, whose `[T; N]` element
  type states the width the SAFETY arguments rely on; the shared kernel macros
  keep `chunks_exact($lanes)`, which the lint does not reach).
- **AVX and AVX-512 tiers now fuse every multiply-add.** The AVX kernels used a
  separate `mul` + `add`; `dot`, the matmul micro-kernels, AXPY and `conv1d` now
  use `fmadd` / `fnmadd` (AVX-512 already fused its matmul; its `dot`, AXPY and
  `conv1d` now do too). One instruction and one rounding per multiply-add — a
  real throughput gain where the accumulators live in registers (matmul, `conv1d`,
  `dot`), noise on the bandwidth-bound element-wise kernels; NEON has always
  fused, so results already varied by platform within the tests' tolerances. The
  AVX tier therefore requires the `fma` feature alongside `avx` — as a compile-time
  floor (`-C target-feature=+avx2,+fma`, which `x86-64-v3` and `target-cpu=native`
  on any Haswell+/Zen include) and in the runtime probe. Every AVX2 CPU has FMA;
  the AVX-only Sandy / Ivy Bridge parts (2011–2013) now take the SSE2 tier. The
  shared `_fma` kernel macros (written for NEON's accumulator-first `vfmaq`) serve
  the x86 tiers through two tiny accumulator-first adapters per file.
- **CI**: a `runtime-dispatch` job tests the feature on the baseline x86_64
  target (no `target-cpu` flag) so the probe path is exercised, alongside the
  existing `x86-64-v3` matrix where the compile-time floor is AVX2.
- **Docs: FFT positioning corrected.** The `fft` module rustdoc, mkdocs page,
  README block and design notes claimed "roughly 2–4× FFTW throughput", which
  read as faster than FFTW and was stale either way; they now state the
  measured relationship (within ~1.0–1.3× of rustfft, so FFTW ahead by a
  modest constant factor) and link the performance table. The "audience is
  embedded" framing is replaced throughout: numeris is designed to run well on
  no-std / no-alloc targets, not built for them exclusively. The FFT
  performance notes now say radix-4 (they said radix-2), the `ifftshift`
  inverse statement is corrected to hold for every length, and the module
  rustdoc no longer claims `DynFft::new` returns `FftError` (it panics on a
  zero length).

## 0.6.0

The FFT module (0.5.20 and 0.5.21 below were never published; their entries are
folded in here) plus an ODE starting-step hint / warm start that adds a public
field and an error variant — hence the minor bump.

- **New `fft` module — Fast Fourier Transform** (new `fft` feature). Pure-Rust,
  no-std-first, integrated with the crate's `Complex` and SIMD support. Two tiers:
  - **Fixed-size, no-alloc** — in-place complex `fft` / `ifft` (with a precomputed
    `TwiddleTable`) and table-free `fft_inplace` / `ifft_inplace` over
    `[Complex<T>; N]` for power-of-two `N ≤ 4096`; real-input `rfft` / `irfft`
    (half-size packing). Works on the stack with no heap — the embedded path.
  - **Runtime-sized (`alloc`)** — `DynFft` planner for *any* length: power-of-two
    lengths use the radix core directly, all others (including primes) go through
    **Bluestein's algorithm** (chirp-z → power-of-two FFTs). Plus `DynRealFft`,
    FFT-based `fft_convolve` / `fft_correlate`, and no-alloc `fftshift` / `ifftshift`.
  - **SIMD** — the `DynFft` power-of-two path deinterleaves into structure-of-arrays
    re/im buffers and runs radix-2 butterflies through a shared per-ISA kernel macro
    (f32/f64 × NEON/SSE2/AVX/AVX-512), with a scalar reference fallback. Verified by
    executing NEON natively and the x86 SSE2/AVX2 paths under Rosetta; AVX-512
    type-checks and is CI-confirmed. The inverse reuses the accelerated forward via
    the conjugate identity. The no-std fixed tier stays scalar (small N, code-size).
  - **2D FFT (`alloc`)** — `DynFft2` (complex) and `DynRealFft2` (real-input,
    `(rows/2+1)×cols` half-spectrum) over column-major `DynMatrix<Complex<T>>` /
    `DynMatrix<T>`. The separable row–column algorithm reuses the 1D `DynFft`
    (Bluestein covers non-power-of-two dimensions transparently): the contiguous
    column axis transforms in place; the strided row axis is handled by a
    cache-blocked transpose into a work buffer, a batch of contiguous transforms,
    and a transpose back, so both passes run on the SIMD path. Plus no-alloc
    `fftshift2d` / `ifftshift2d` quadrant swaps.
  - **2D FFT convolution (`alloc`)** — `fft_convolve2d` / `fft_correlate2d`: full
    linear convolution / correlation of two real `DynMatrix` operands via
    `DynRealFft2` at the next power of two, `O(N log N)` regardless of kernel size
    — the large-kernel counterpart to `imageproc::convolve2d`.
  - **Shared-plan API** — `DynFft::make_scratch` + `forward_with` / `inverse_with`
    (and the same on `DynRealFft`, with `DynFftScratch` / `DynRealFftScratch`)
    run a transform through a caller-owned scratch, so a plan is read-only during
    a transform and can be shared across threads or kept behind `&`. `forward` /
    `inverse` are unchanged (they use the plan's own scratch).
  - **`rayon`** — the 2D passes (and their transposes) are batches of independent
    1D transforms, so under `rayon` they fan out over columns above the shared
    work gate, each worker with its own scratch; results are identical to the
    sequential path. A single 1D transform never multithreads.
  - **Throughput** — the real-input inverse (`irfft` and even-length
    `DynRealFft::inverse`) now uses the half-size packing trick too (one
    length-`N/2` inverse instead of a length-`N` one); Bluestein's inner
    power-of-two FFTs run on the SIMD SoA core instead of the scalar reference;
    the length-2 and length-4 butterfly stages are fused into one twiddle-free
    pass (they were `n/2 + n/4` kernel calls on 1–2-element blocks); the inverse's
    conjugations are folded into the deinterleave / interleave copies; and
    `fft_convolve` / `fft_correlate` pad to the next power of two and use the real
    plan instead of a Bluestein complex plan at the exact length.
  - Additive and no-std-safe: `--no-default-features --features fft` builds the fixed
    tier with no allocator. The `fft` feature also re-exports `numeris::Complex`.
- **FFT: radix-4 stages in the `DynFft` power-of-two core** — internal-only, no
  API change. After the fused twiddle-free length-2/4 pass, the SoA transform
  now runs radix-4 stages (block size ×4 per sweep, three complex twiddle
  multiplies per four elements via `w, w², w³` tables) as far as they go, with
  one trailing radix-2 stage when `log2(n)` is odd. Each radix-4 stage replaces
  two radix-2 sweeps over the re/im arrays, so a length-`n` transform makes
  about half as many passes over memory and 25% fewer complex multiplies. The
  kernel is a new `simd_fft_butterfly4_kernel!` macro shared across NEON / SSE2 /
  AVX / AVX-512 (same `chunks_exact` + `SAFETY` shape as the radix-2 kernel) with
  a scalar reference, dispatched through the `TypeEq` witness; SIMD and scalar
  paths are cross-checked at lengths straddling every lane width. Everything
  built on the core — Bluestein, real transforms, 2D, convolution — inherits
  the speedup.
- **FFT: bit-reversal as a gather** — the deinterleave-plus-bit-reversal pass
  now writes the re/im arrays sequentially and reads the input at bit-reversed
  indices, instead of the reverse. Once the input outgrows the cache the
  permutation is random access either way, but scattered loads pipeline where
  scattered stores serialize: the pass alone dropped from ~490 µs to ~95 µs at
  `n = 65536` (`f64`), where it had been two thirds of the transform.
- Together (busy M-series machine, `f64`, vs the pre-radix-4 core): `DynFft` 65536 forward
  858 → 342 µs (now within 5% of `rustfft`, from 2.6× slower), 4096 18.7 → 16.4 µs,
  1024 4.0 → 3.5 µs; `DynRealFft` 65536 599 → 342 µs; Bluestein 4093 132 → 74 µs;
  `DynFft2` 1024² 4.9 → 4.1 ms. The bench crate gains a head-to-head against
  `rustfft` (`fft_vs_rustfft`).
- **`ode`: starting-step hint and warm start.** `AdaptiveSettings::initial_step:
  Option<T>` sets the first step to attempt (magnitude; sign of `tf - t0`
  applied, clamped to the interval) and skips the Hairer–Nørsett–Wanner
  starting-step heuristic and its two probe evaluations. `Solution::next_step`
  reports the controller's last *unclamped* proposal — the step it would take
  after `t`, not the final step shortened to land on `tf` — so a follow-on
  integration can pass it straight back as `initial_step`. Both apply to the
  Runge-Kutta solvers and to `RODAS4`. Motivation: the heuristic is deliberately
  conservative and, on a problem whose natural time scale is far from 1 in the
  working units (an orbit in metres and seconds), can start several orders of
  magnitude below the working step; with a 1e-9 tolerance, RKV98 spent about half
  the derivative evaluations of a one-hour LEO arc growing out of that start.
  A hint within a factor of a few of the working step removes the ramp entirely,
  and chaining segments through `next_step` makes them cost the same as one
  continuous integration. Zero or non-finite hints return the new
  `OdeError::InvalidInitialStep`. `AdaptiveSettings` now derives
  `Debug`, `Clone`, `Copy` so a hinted copy can be built with struct-update
  syntax. The heuristic itself is unchanged and now lives in one shared helper
  instead of being duplicated in the RK and Rosenbrock loops.
  **Migration:** additive for the documented usage
  (`AdaptiveSettings { .., ..Default::default() }`, reading `Solution` fields,
  propagating `OdeError` with `?`); a full `AdaptiveSettings` / `Solution`
  struct literal or exhaustive destructure must add the new field, and an
  exhaustive `match` on `OdeError` must add the new variant.

## 0.5.19

- **Banded separable convolution and allocation-free `_into` variants** —
  `convolve2d_separable` (and so `gaussian_blur` and every filter built on
  it: `unsharp_mask`, `laplacian_of_gaussian`, `canny`, the corner detectors,
  DoG, the Gaussian pyramid) no longer materializes the whole-image
  intermediate. The image is processed in bands of output columns (64 by
  default, wider for long kernels): each band's vertical pass runs over the
  band plus a kernel-half-width halo into a `(band + K_x − 1) · nrows`
  scratch slab, and its horizontal pass reads that slab straight into the
  band's output columns. The slab stays cache-resident across the horizontal
  pass instead of a full intermediate being streamed twice, and one 16 MB
  allocation per 2048² f32 call disappears. Results are **bit-for-bit
  identical** to before and independent of band width and thread count —
  every output column is computed by the same per-column pass reading the
  same values in the same order; tests compare raw bit patterns (signed
  zeros included) against a test-only two-pass reference for `f32` and
  `f64` across odd/even shapes below and above the SIMD block widths, images
  narrower than the kernel half-width, all four border modes, three kernel
  lengths, and bands that do and do not divide the width, are narrower than
  the kernel, or exceed it — with and without `rayon`. Under `rayon` the
  bands run in parallel through a new internal `par::for_each_chunk_mut_init`
  (rayon `for_each_init`, so the slab is allocated per rayon job, not per band)
  above the same work gate as before with an 8-band floor. New additive API:
  `convolve2d_separable_into(src, ky, kx, border, &mut dst)` and
  `gaussian_blur_into(src, sigma, border, &mut dst)` write into a
  caller-owned output (resized to `src`'s shape only when it does not match,
  contents discarded), so a pipeline filtering same-size frames reuses one
  buffer; the allocating functions are thin wrappers over them.
  `gaussian_blur_kernel(sigma)` exposes the exact 3σ-truncated kernel
  `gaussian_blur` uses. Motivated by profiling the tetra3rs star plate
  solver, where the old two whole-image passes' allocations and first-touch
  page faults were roughly a third of the parallel-build blur; see
  `bench/benches/convolve.rs` (`gaussian_blur_2048_f32`).

## 0.5.18

- **Adaptive ODE solvers no longer abort on kinks in the right-hand side** —
  a step straddling a discontinuity in `f` (Earth-shadow switching solar
  radiation pressure on/off, a piecewise control law, a step forcing) has a
  local error that scales like `h` rather than `h^(p+1)`, so the order-based
  rejection shrink `enorm^(0.7/p) / safety` was far too gentle for the
  high-order methods (for RKV98, `enorm = 30` shrank `h` by only 1.4×) and the
  fixed limit of 10 consecutive rejections was exhausted before the step got
  past the kink, returning `OdeError::TooManyRejections`. Reproduced on a
  pure kink `y' = sign(0.5 − t)` at `tol = 1e-8` (RKTS54, RKV87, all RKV98
  variants) and on an oscillator with a 1e-7 step forcing at `tol = 1e-10`
  (RKV98 — the orbit-propagator case that surfaced it). Every rejection after
  the first consecutive one now shrinks `h` by at least 2× (still capped at
  `1 / min_factor`), and the consecutive-rejection limit is 50 — with the
  forced halving that is a 2⁴⁹ step reduction, so it can only fire when the
  tolerance is unreachable at any step size (e.g. below machine precision),
  which is what the error now documents. The rule engages only from the
  second consecutive rejection, so smooth problems take exactly the same
  steps as before. Shared between the explicit RK loop and the Rosenbrock
  loop via one `rejected_step_factor` helper. Regression tests cover the pure
  kink on all seven explicit solvers and RODAS4 with `min_step = 0` (so no
  forced-acceptance path can mask a failure), the small-forcing RKV98 case,
  and an unchanged smooth-problem step count.

## 0.5.17

- **ODE solvers: initial step clamped to `|tf − t0|`** — the automatic
  initial-step heuristic shared by the adaptive RK solvers and RODAS4 computes
  a probe step `h0 = 0.01·d0/d1` and evaluates the RHS at `t0 + h0` before the
  main loop's overshoot clamp applies. For a short interval with a slowly
  varying RHS, that probe could sample `f` far outside `[t0, tf]` (or at an
  infinite `t` when `d1 == 0`) — a problem for right-hand sides backed by
  ephemerides, lookup tables, or anything else only defined on the integration
  interval. Both the probe step and the returned initial `h` are now clamped
  to the interval magnitude; regression tests assert every RHS evaluation
  stays inside `[t0, tf]`, forward and backward, explicit and Rosenbrock.
- **`unsafe` confinement and safety comments are now compiler-enforced** —
  `#![deny(unsafe_code)]` at the crate root with `#[allow(unsafe_code)]` on
  exactly the audited sites (the `simd` module, `linalg`'s two-column split,
  `quad`'s `MaybeUninit` stack), so a new `unsafe` anywhere else fails the
  clippy `-D warnings` CI gate; `clippy::undocumented_unsafe_blocks` /
  `unnecessary_safety_comment` are warned on crate-wide (with
  `accept-comment-above-statement` in a new `clippy.toml`), machine-enforcing
  the `// SAFETY:` convention instead of leaving it to review. Following the
  `conv1d` precedent, preconditions that unsafe bounds arguments rely on in
  release builds were promoted from `debug_assert!` to real `assert!`: the
  three `a`/`b`/`c` length checks in every SIMD `matmul` (three integer
  compares per call, amortized over the O(m·n·p) kernel) and the
  `col_a != col_b` disjointness check in `linalg::split_two_col_slices` (one
  compare per call, amortized over a full-column reflection/AXPY). CI's
  workflow token is now least-privilege (`permissions: contents: read`).
- **Every `unsafe` block now carries a `// SAFETY:` comment** — internal-only;
  no code change, comments only. The remaining undocumented blocks were the
  matmul microkernel call sites (each now restates how the surrounding tile
  loops meet the microkernel's `# Safety` bounds contract), the matmul
  right-edge vector loops, the microkernel bodies (which consume the caller's
  contract under `unsafe_op_in_unsafe_fn`), `linalg`'s two-column split
  (disjointness argument), and `quad`'s `MaybeUninit` stack (write-before-pop
  invariant). The crate-level lint comment in `lib.rs` and the CLAUDE.md
  `unsafe`-discipline notes now name the two audited `unsafe` sites outside
  `simd/` instead of claiming there are none.

## 0.5.16

- **SIMD kernel bounds proofs made structural; `# Safety` contracts written down**
  — internal-only; no API change and results are bit-for-bit identical. The
  element-wise, AXPY and `dot` kernels computed their own chunk offsets
  (`chunks = n / lanes`, then `ptr.add(off + 6)`), so each vector access rested
  on an arithmetic argument re-derived per kernel. They now iterate
  `chunks_exact(BLOCK)` / `chunks_exact_mut(BLOCK)`, which reduces every bounds
  proof to "the chunk is exactly as wide as the loads that cover it" and moves
  the scalar tails out of `unsafe` entirely. Blocks are narrowed from one
  whole-body `unsafe` to per-operation blocks, each with a `SAFETY` comment.
  `conv1d` is the exception: its source reads are strided and cannot be
  expressed as chunks, so its window precondition was promoted from
  `debug_assert!` to a real `assert!` — checked once per call, not per element —
  which is what makes the strided loads sound in release builds and not only
  under `debug_assertions`; its output stores and kernel iteration are safe.
  All 24 private `microkernel_*` functions gained the `# Safety` sections they
  were missing (`clippy::missing_safety_doc` does not fire on private items),
  stating the tile/k-range bounds the caller must uphold. `unsafe_op_in_unsafe_fn`
  is now warned on crate-wide — the default in edition 2024, opted into here on
  2021 — so an `unsafe fn` body can no longer silently consume its own
  precondition.
  Performance: every `comparison` benchmark lands within ±1.7% of 0.5.15 on an
  M1 Ultra, and `gaussian_blur` within ±2.2%. Read those numbers with the
  following caveat, which this refactor established the hard way. An
  intermediate version of `dot` moved `lu_6x6` / `inverse_6x6` by 12–14%,
  reproducibly and with tight confidence intervals — on benchmarks that never
  call `dot`. Disassembly showed the cause was **code alignment, not codegen**:
  `LuDecomposition<f64, 6>::new` compiled to a byte-identical instruction stream
  in both builds (512 instructions compared; the only differences were
  constant-pool `adrp`/`ldr` offsets, i.e. the same constants relocated), and
  only its address changed — from `0x1000700e0` to `0x100070024` — because the
  edit to `dot` had shrunk the preceding code by 188 bytes. A semantically inert
  never-called function inserted at the same point shifted these benchmarks by
  under 2%, so the effect is discontinuous in the shift, not proportional to it.
  The practical consequence: on the fixed-size `comparison` benchmarks (80–200 ns)
  reproducibility and a small p-value do **not** distinguish a real kernel change
  from an alignment shift. Treat single-digit-percent differences there as layout
  noise unless disassembly confirms the affected function's code actually changed.

- **`TypeId` dispatch casts routed through a single witness type** —
  internal-only; no API change and results are bit-for-bit identical. The
  `simd/mod.rs` dispatch layer bridges its generic `T: Scalar` signatures to the
  ISA kernels' concrete `f32`/`f64` slices with a reinterpreting cast, made
  sound by a `TypeId` comparison. That argument was previously re-derived
  independently at each of 83 cast sites, where a copy-paste slip — testing
  `f64` and casting to `f32` — would have compiled cleanly and silently
  reinterpreted memory. The comparison now happens once, in the sole constructor
  of a zero-sized `TypeEq<T, U>` witness, and every cast flows through a method
  on that witness, so the type that was tested is necessarily the type that is
  cast to. The module's reinterpreting `unsafe` drops from 83 blocks to four,
  each carrying a `SAFETY` comment; no dispatch site contains `unsafe` any more.
- **Fixed aliasing violation in `scale_in_place_dispatch`** — the in-place scale
  used by Cholesky built a `&[T]` and a `&mut [T]` over the same buffer and
  passed both to `scale_slices`. The kernel never reads ahead of its writes, so
  the results were correct, but holding a shared and an exclusive reference to
  the same memory simultaneously violates Rust's aliasing rules and is undefined
  behavior regardless (Miri rejects it under Stacked Borrows). Each ISA now gets
  a real in-place `scale_in_place` kernel — added once to the shared
  `simd_elementwise_kernels!` macro, so all eight per-ISA files pick it up — that
  loads and stores through a single `&mut` borrow. Measured on an M1 Ultra:
  `cholesky_6x6` −3%, `cholesky_4x4` −0.5%, everything else within noise.

## 0.5.15

- **Separable convolution rewritten as single-traversal SIMD tap sums —
  `gaussian_blur` ~1.4–2× faster** — internal-only; no API change. The two 1D
  passes in `convolve2d_separable` previously ran one full AXPY sweep over the
  image per kernel tap: each tap re-read and re-wrote the whole destination
  (3 memory ops per element per tap, after a `zeros` memset). Each pass now
  makes a single traversal through a new strided `conv1d` SIMD kernel
  (`out[i] = Σ_k kernel[k] · src[i + k·stride]`, stride 1 down a column,
  stride `nrows` across columns) that accumulates the whole tap sum in four
  vector registers and stores each output element exactly once. The kernel is
  generated per ISA from two shared macros (`simd_conv1d_kernel_fma` for NEON,
  `simd_conv1d_kernel_muladd` for SSE2/AVX/AVX-512) with a generic scalar
  fallback, dispatched via the existing `TypeId` scheme. Everything built on
  the separable passes speeds up: `gaussian_blur`, `box_blur`, `unsharp_mask`,
  `laplacian_of_gaussian`, `canny`, corners, DoG, Gaussian pyramid. Measured on
  an M1 Ultra (f64, σ=1/σ=2): 32² −49%/−48%, 128² −39%/−36%, 512² (parallel)
  −21%/−68%; ~2–4× faster than SciPy's `gaussian_filter` at matched truncation
  on the same machine. Summation order per pixel is unchanged (taps in index
  order), but border-adjacent pixels now add border taps after interior taps,
  so results can differ from 0.5.14 by float-rounding noise near edges.

## 0.5.14

- **SIMD kernels de-duplicated via macros (~790 fewer lines)** — internal-only;
  no API change and results are bit-for-bit identical. The element-wise
  `add_slices` / `sub_slices` / `scale_slices` and the `axpy_neg` / `axpy_pos`
  kernels were hand-written near-identically in all eight per-ISA files
  (f32/f64 × NEON/SSE2/AVX/AVX-512) — the bodies differ only in vector width
  and intrinsic names. They are now generated from three shared macros
  (`simd_elementwise_kernels`, `simd_axpy_kernels_muladd` for x86's separate
  multiply+add, `simd_axpy_kernels_fma` for NEON's fused multiply-add), each
  invoked once per file. The seven repetitive `*_dispatch` arch/type cascades in
  `simd/mod.rs` likewise collapse into one `simd_dispatch!` macro. `dot` and
  `matmul` keep their bespoke per-ISA kernels (their reductions / micro-kernels
  genuinely diverge). Adding a new ISA or element-wise op is now a one-line
  change instead of an eight-file edit. Verified: full suite on aarch64 (NEON)
  and the x86 SSE2 path executed under Rosetta both pass; AVX / AVX-512 paths
  type-check and lint clean.
- **Docs: corrected drift for the shipped `quad` module and the `ode` feature
  default** — the `quad` module (Gauss-Legendre, adaptive Simpson, composite
  rules) has been implemented and feature-gated for some time but was still
  listed as unchecked/future work in `CLAUDE.md` and `README.md` and omitted
  from the `CLAUDE.md` file layout and Cargo-feature list; it (and the
  previously-undocumented `macros.rs`, `prelude.rs`, `serde_impl.rs`,
  `control/lead_lag.rs`, `control/pid_tune.rs`, `stats/rng.rs`, and the `all`
  feature's `quad` + `imageproc` members) are now documented. The crate-level
  Cargo-features table also incorrectly marked `ode` as a default feature; it is
  opt-in (only `std` is default), matching `Cargo.toml` and the README.
- **QR: shared Q / Qᴴ / R / det between the fixed-size and `Dyn` wrappers —
  fixes a lost-SIMD regression in dynamic QR** — internal-only; results are
  bit-for-bit identical, but dynamic QR is now faster. `DynQr::q` /
  `DynQrPivot::q` and `DynQr::solve` reconstructed Q and applied Qᴴ with scalar
  inner loops, silently forgoing the SIMD-dispatched conjugated-dot / AXPY that
  the fixed-size `QrDecomposition` already used. The Householder-application math
  now lives in four `pub(crate)` free functions over `MatrixRef` / `MatrixMut`
  in `linalg::qr` — `form_q`, `apply_qh_inplace`, `copy_r`, `diag_product` —
  called by both the fixed-size and `Dyn` wrappers, so dynamic QR gets the
  vectorized path and the Q / Qᴴ / R / det logic has a single source of truth.
- **estimate: EKF `_fd` methods collapsed to delegations** — internal-only; no
  API change and behavior is identical (the `*_fd_matches_explicit` tests still
  pass). `predict_fd` / `update_fd` / `update_fd_gated` / `update_fd_iterated`
  were byte-for-byte copies of their explicit-Jacobian twins that only differed
  in sourcing the Jacobian from `fd_jacobian`; each now delegates to its twin
  with a `|x| fd_jacobian(&f, x)` closure (using `&F: Fn`), dropping ~80 lines.
- **estimate: removed the dead `cholupdate` module** — **(minor breaking change)**
  the private rank-1 Cholesky update/downdate helper was never used in production
  (SR-UKF re-Choleskys instead), and `linalg` already exposes public
  `cholesky_rank1_update` / `cholesky_rank1_downdate`. Deleting it also removes
  the now-unreachable `EstimateError::CholdowndateFailed` variant — the only
  public-API change in this batch. Match on `EstimateError` non-exhaustively or
  drop the arm.
- **stats: `ChiSquared` now delegates to an inner `Gamma`** — internal-only;
  results are identical. `ChiSquared(k)` is exactly `Gamma(k/2, 1/2)`, and every
  method (pdf / ln_pdf / cdf / mean / variance / sample, and even the
  Wilson-Hilferty quantile guess) reduces algebraically to Gamma's, so the
  duplicated formulas were replaced by a thin wrapper holding a `Gamma<T>`.
- **control: shared biquad-cascade builder for Butterworth / Chebyshev** —
  internal-only; filter coefficients are bit-for-bit identical. The four
  designers (`butterworth_{lowpass,highpass}`, `chebyshev1_{lowpass,highpass}`)
  repeated the same skeleton — bilinear pre-warp, a conjugate-pair loop, an
  odd-order real section, and (for Chebyshev) a passband-gain normalization.
  These now go through shared `pub(super)` helpers in `biquad.rs` (`prewarp`,
  `assemble_cascade`, `cascade_gain_at`, `scale_first_section_gain`), with the
  per-family pole placement factored into small `*_pole` helpers.
- **ode: dropped the phantom `JacSource` variant** — internal-only. The
  Rosenbrock Jacobian-source enum carried an unused `T` type parameter, forcing a
  `_Phantom(PhantomData<T>)` variant with an `unreachable!()` match arm. The enum
  only needs the closure type, so `T`/`S` (and the phantom) are gone.
- **estimate: shared UKF/CKF gain-update and predict-finalization** —
  internal-only; results are identical. The UKF and CKF had byte-for-byte
  identical `apply_update` bodies and predict tails (`γ·P_sigma + Q`, symmetrize,
  variance floor). These are now free functions in `estimate` — `sigma_point_update`,
  `store_predicted`, and the shared `symmetrize_and_floor`.
- **estimate: fixed a no_std build break** — `cholesky_with_jitter` built its
  jitter ladder with `10f64.powi(..)`, which does not exist without `std`, so
  `--no-default-features` builds enabling `estimate` failed to compile. The ladder
  is now written as `{1e-9, 1e-7, 1e-5}` literals. (The `simd_elementwise_kernels`
  macro also gained the `#[allow(unused_macros)]` its two siblings already had, so
  no_std non-SIMD targets like `thumbv7em` build warning-free.) CI now also builds
  the full no_std feature surface (`estimate`/`control`/`stats`/…) on `thumbv7em`,
  not just the core matrix baseline, so this class of regression can't recur.
- **Shared forward-difference Jacobian kernel** — internal-only; results are
  identical (the `ode` variant's last-bit `·(1/h)` → `/h` change is well within
  the adaptive solver's tolerance). `optim::finite_difference_jacobian`,
  `estimate::fd_jacobian`, and the Rosenbrock private `fd_jacobian` each re-encoded
  the same step-size policy `h_j = √ε·max(|x_j|, 1)`; they now share one
  `crate::fdiff::forward_diff_jacobian` (a new private module gated on
  `optim`/`estimate`/`ode`) that takes a precomputed `f0`, so the Rosenbrock hot
  loop still pays no extra evaluation. The scalar `finite_difference_gradient`
  keeps its own (scalar-output) form. The step-size policy itself is a single
  `fdiff::fd_step` helper, so the remaining forward-difference routines that
  don't share the vector kernel — the scalar gradient and the four dynamic FD
  functions (sequential + `rayon` parallel, Jacobian + gradient) — no longer
  re-spell `√ε·max(|x_j|, 1)` inline.

## 0.5.13

- **Review follow-ups: one less image pass and ~190 lines of duplication
  removed** — internal-only; results are arithmetically identical.
  - `imageproc`: `local_variance` (and `local_stddev` / `adaptive_threshold`
    built on it) no longer materializes a full squared copy of the image before
    building its second summed-area table; a fused `integral_image_with_squares`
    builds both tables in one pass over the source.
  - `interp`: the cubic Hermite basis evaluation and the natural-spline Thomas
    solve + Horner segment evaluation were duplicated between the fixed-size
    and `Dyn` variants; both now share module-level helpers
    (`hermite_segment[_with_derivative]`, `natural_spline_coeffs`,
    `cubic_eval[_with_derivative]`).
  - `stats`: the identical `sample_array` method was copy-pasted across all ten
    distributions; it is now generated by a small `impl_sample_array!` macro.
- **stats: parameter-only constants cached at construction** — internal-only;
  results are arithmetically identical. Distribution structs now precompute the
  parts of their (log-)density that depend only on the immutable parameters,
  instead of recomputing them on every `pdf` / `ln_pdf` / `pmf` call (which
  multiplies inside the Newton-based `quantile` solvers): `Gamma` caches
  `α·ln β − lgamma(α)`, `ChiSquared` caches `−(k/2)·ln 2 − lgamma(k/2)`,
  `StudentT` caches `lgamma((ν+1)/2) − lgamma(ν/2) − ½·ln(νπ)`, `Beta` caches
  `lbeta(α, β)`, `Binomial` caches `lgamma(n+1)`, `ln p`, `ln(1−p)`, `Poisson`
  caches `ln λ`, and `Normal` caches `σ·√(2π)` and `−ln σ − ½·ln(2π)`.
- **special: deduplicated incomplete-gamma core** — `erf`/`erfc` previously
  carried a ~85-line copy of the `incgamma` series/continued-fraction
  implementation (Option-returning instead of Result-returning). The core is
  now a single `pub(crate)` Option-based routine in `incgamma.rs`; the public
  `gamma_inc` / `gamma_inc_upper` wrap it with domain checks, and `erf`/`erfc`
  call it directly.
- **Fixed: `special`/`stats` now actually build under no-std** —
  `gamma_fn.rs` and the Box-Muller sampler called inherent `f64` math methods
  (`TAU.sqrt()`, `.ln()`, `.cos()`), which only exist with `std`, so
  `--no-default-features --features special,stats` failed to compile. The
  derived constants √(2π) and ½·ln(2π) are now precomputed literals (also
  removing a per-call recomputation in `gamma`/`lgamma`), and the sampler uses
  fully-qualified `num_traits::Float` calls (libm-backed in no-std, identical
  inherent methods with `std`).
- **SIMD conjugated dot in linalg Householder loops** — internal-only. A new
  private `simd::dotc_dispatch` computes `Σ conj(aᵢ)·bᵢ`, forwarding to the
  SIMD `dot_dispatch` for `f32`/`f64` (where `conj` is the identity) with a
  scalar conjugating loop for complex elements. The column-oriented Householder
  reflection loops in QR (`qr_in_place`, `qr_col_pivot_in_place`, `q()`,
  `solve`), SVD bidiagonalization, and Hessenberg reduction previously computed
  `vᴴ·A[:,j]` with a scalar loop right next to a SIMD-dispatched AXPY; they now
  use the dispatched dot, and the redundant second `split_two_col_slices` call
  per column was removed by reordering the diagonal-element update after the
  AXPY. Slices shorter than 8 elements keep the inlined scalar loop — the
  out-of-line SIMD kernel call costs more than it saves there (a 4×4 QR
  regressed ~33% without the cutoff; with it, benchmarks show ~2× on 80×80
  dynamic QR and parity at 4×4/6×6).
- **Hot-loop performance cleanups** — internal-only; no API or behavior changes.
  - `estimate`: `Ukf`, `SrUkf`, and `Ckf` `update_gated` previously ran the full
    sigma-point measurement transform (Cholesky of P, sigma points, measurement
    transform, innovation covariance, Cholesky of S) to compute the NIS, then
    called `update`, which recomputed all of it from scratch. The transform is
    now factored into a shared private `measurement_transform` /
    `apply_update` pair used by both paths, roughly halving the cost of every
    accepted gated update (and deleting ~60 duplicated lines per filter).
    `predict` also reuses the new shared sigma-point generation.
  - `optim`: `least_squares_lm` computed `j.transpose()` twice per iteration
    (for `JᵀJ` and `Jᵀr`); it is now computed once.
    `finite_difference_jacobian_dyn` / `finite_difference_gradient_dyn` cloned
    the full state vector once per column; they now clone once and
    perturb/restore in place.
  - `ode`: the PID step-size controller coefficients (β₁, β₂, β₃) were rebuilt
    from `T::from(...)` conversions and divisions on every step in both the
    adaptive RK loop and the Rosenbrock loop; they are now hoisted above the
    step loop (along with `GAMMA_DIAG` in the Rosenbrock loop).
  - `imageproc`: `morphology_gradient`, `top_hat`, and `black_hat` replaced
    their per-element bounds-checked subtraction loops with the SIMD-dispatched
    slice subtraction already used by `DynMatrix` operators; `unsharp_mask`
    reuses the blurred buffer and iterates flat slices instead of per-element
    indexing (one less full-image allocation).
  - `dynmatrix`: by-value `Neg` negates in place instead of allocating a new
    backing vector.

## 0.5.12

- **`rayon` feature (opt-in parallelism)** — a new `rayon` Cargo feature adds
  multi-threaded parallelism on runtime-sized paths without disturbing the
  no-std-first baseline. It implies `std` and is purely additive: builds without
  it are byte-for-byte unchanged, and enabling it never alters an existing
  signature. Dispatch is hidden behind a private `par` module (mirroring `simd`).
  - First slice: new parallel finite-difference routines
    `finite_difference_jacobian_dyn_par` and `finite_difference_gradient_dyn_par`
    compute their columns across threads (each an independent evaluation of `f`),
    writing into disjoint slices so the result is identical regardless of thread
    count and equal to the sequential version. They require `Fn + Sync + Send`.
    Kept as *separate* functions (not a feature-gated change to the sequential
    `finite_difference_jacobian_dyn` / `_gradient_dyn`, which keep their `FnMut`
    signatures) so that enabling `rayon` — possibly transitively, via another
    crate — can never break a caller passing a `FnMut` closure. Parallelism
    engages only above a column threshold, biased toward the regime it helps (an
    expensive `f`); see `bench/fd_jacobian` and `bench/results.md` for the
    measured crossover (≈4× at n=256 with a moderately expensive evaluation).
  - Second slice: separable convolution (`convolve2d_separable`, and thus
    `gaussian_blur` / `box_blur` and everything built on them — `unsharp_mask`,
    `laplacian_of_gaussian`, `canny`, `harris_corners`, `shi_tomasi_corners`,
    `difference_of_gaussians`, `gaussian_pyramid`) computes its output columns in
    parallel. Each output column is a disjoint write, so results are unchanged.
    The fan-out decision is gated on per-pass *work* (`nrows · ncols · klen`),
    not column count, so it accounts for image height and kernel size — a small
    image stays sequential, a large one parallelizes (~2.6× at 512² for a small
    Gaussian; see `bench/convolve`).
  - Third slice: more `imageproc` per-column kernels — the rank / median filters
    (`rank_filter`, `percentile_filter`, `median_filter` and its 3×3/5×5 fast
    paths), `resize_bilinear`, and the local-statistics queries (`local_mean`,
    `local_variance`, `local_stddev`, and `adaptive_threshold` / `median_pool_upsampled`
    built on them). The median quickselect is the most expensive per-pixel work
    in imageproc — ~3.4–3.7× at 256² (see `bench/rank`). Fan-out is gated on
    per-pass work scaled by window area, and a shared `par::work_col_threshold`
    helper now backs all the imageproc gates. That helper also scales the work
    budget by `rayon::current_num_threads()` (normalized to the 8-core tuning
    machine), so the fan-out crossover adapts to the host core count — smaller
    inputs parallelize on a 2-core laptop, larger ones are required on a
    many-core server. The summed-area-table build under the local-stats queries
    stays sequential (it is a prefix-sum scan, a separate decomposition).
  - Fourth slice: morphology (`max_filter`/`min_filter`, `dilate`/`erode`,
    `opening`/`closing`, `morphology_gradient`, `top_hat`, `black_hat`). Under
    `rayon` the separable Van Herk filter runs the horizontal direction as a
    second *vertical* pass in transposed space (`out = (V(T(V(src))))ᵀ`), so both
    filter passes and both transposes parallelize over output columns while
    keeping O(1)-per-pixel cost — ~3.9–4.1× at 512²–1024² (`bench/morphology`).
    The change is `cfg`-split: the no-`rayon` build keeps the original lean
    sequential pass (two buffers + row scratch, no transposes), so the embedded
    baseline is unchanged; the two extra full-image allocations are paid only
    when `rayon` is enabled.
  - The `Send + Sync` requirement these parallel paths place on the element type
    is expressed through a hidden `MaybeSync` marker bound that is empty (a
    blanket impl for all types) unless `rayon` is enabled, so non-`rayon`
    signatures are unconstrained and `f32`/`f64` satisfy it automatically when it
    applies.
  - Fixed-size `Matrix` Jacobians and other small stack-allocated paths stay
    sequential by design.

- **MSRV corrected to 1.80.** The declared `rust-version` was `1.77`, but core
  matrix code uses `[T]::as_flattened` / `as_flattened_mut` (stabilized in Rust
  1.80), so the crate never actually built on 1.77 with a fresh lockfile. The
  declaration now reflects reality. (rayon also requires 1.80, so the feature
  does not raise the floor.)

- **Clippy clean + CI gate.** The codebase is now `clippy -D warnings` clean and
  a clippy job was added to CI. Incidental additions from the cleanup:
  `Vector::is_empty`, a `Default` impl for `BatchLsq`, and a `SmoothedStates<T, N>`
  type alias for the `rts_smooth` return type. `Pid::with_derivative_filter` now
  rejects a NaN time constant (the precondition assert was `!(tau < 0)`, which
  let NaN through; it is now `tau >= 0`).

## 0.5.11

- **Dynamic-dimension `optim` routines** — `minimize_bfgs_dyn`,
  `least_squares_gn_dyn`, `least_squares_lm_dyn`,
  `finite_difference_gradient_dyn`, and `finite_difference_jacobian_dyn` mirror
  the fixed-size API but accept `DynVector<T>` / `DynMatrix<T>`, picking the
  parameter and residual dimensions at runtime. Settings structs
  (`BfgsSettings`, `GaussNewtonSettings`, `LmSettings`) and `OptimError` are
  shared with the fixed-size routines; results come back as
  `MinimizeResultDyn<T>` / `LeastSquaresResultDyn<T>`. The dynamic variants
  require the `alloc` feature; fixed-size routines remain no-alloc.

## 0.5.10

- **`imageproc::connected_components`** — connected-components labeling via two-pass SAUF
  (Scan + Array-based Union-Find), with path compression and union by rank. Operates on any
  `MatrixRef<T>` with foreground defined as `elem != background`; accepts 4- or 8-connectivity.
  Each `Component` reports `area`, inclusive bounding box, centroid, and central second moments
  (`mu20`, `mu02`, `mu11`). Two labels-image variants:
  - `connected_components_labeled` returns a `DynMatrix<u32>` (column-major, matches the rest
    of the imageproc API) for downstream masking.
  - `connected_components_with_label_buffer` returns a row-major flat `Vec<u32>` for
    cache-friendly downstream iteration when sweeping per-component bounding boxes in
    scan order.

## 0.5.9

- **`imageproc` feature** — 2D image processing on `DynMatrix<T>` buffers, column-major,
  `BorderMode`-aware (Zero / Constant / Replicate / Reflect), no-std with `alloc`. Convolution
  inner loops dispatch through the existing SIMD dot/AXPY kernels on contiguous column slices.
  - **Filtering**: `convolve2d` (any `MatrixRef` kernel), `convolve2d_separable`,
    `gaussian_blur`, `box_blur`, `unsharp_mask`, `laplacian`, `laplacian_of_gaussian`,
    `sobel_gradients`, `scharr_gradients`, `gradient_magnitude`.
  - **Order statistics**: `rank_filter`, `percentile_filter`, `median_filter` (quickselect
    with 3×3 and 5×5 stack-array fast paths), `median_filter_u16` (Huang sliding histogram,
    bit-exact vs. quickselect), `median_pool`, `median_pool_upsampled`.
  - **Morphology** (Van Herk - Gil-Werman, ~3 compares per pixel regardless of radius):
    `max_filter`, `min_filter`, `dilate`, `erode`, `opening`, `closing`, `morphology_gradient`,
    `top_hat`, `black_hat`.
  - **Local statistics** via integral image (O(1) per pixel): `integral_image`,
    `integral_rect_sum`, `local_mean`, `local_variance`, `local_stddev`.
  - **Multi-scale**: `difference_of_gaussians`, `gaussian_pyramid`.
  - **Thresholding**: `threshold`, `threshold_otsu` (256-bin between-class variance),
    `adaptive_threshold` (local mean + offset).
  - **Edges & corners**: `canny` (Gaussian → Sobel → NMS → hysteresis),
    `harris_corners`, `shi_tomasi_corners`.
  - **Geometric**: `flip_horizontal`, `flip_vertical`, `rotate_90` / `180` / `270`,
    `pad` (BorderMode-aware), `crop`, `resize_nearest`, `resize_bilinear` (precomputed
    per-axis tables, column-contiguous inner loop).
  - Kernel generators: `gaussian_kernel_1d`, `box_kernel_1d`, `sobel_x_3x3` / `sobel_y_3x3`,
    `scharr_x_3x3` / `scharr_y_3x3`, `laplacian_3x3` / `laplacian_3x3_diag`.
- **`DynMatrix::into_vec`** — zero-copy extraction of the underlying column-major `Vec<T>`
  by moving ownership out. Useful for recovering an owned pixel buffer after chaining
  through numeric routines.

## 0.5.7

- **Binary search interpolation** — dense output `interpolate` now uses `partition_point`
  for O(log n) step lookup instead of O(n) linear scan.
- **`interpolate_batch`** — new method for interpolating at multiple sorted time points
  in a single O(n+m) pass, avoiding repeated binary searches.

## 0.5.6

- **`Quaternion::rotation_between(a, b)`** — shortest-arc unit quaternion that rotates
  vector `a` to vector `b`. Normalizes inputs, handles parallel and anti-parallel cases.

## 0.5.5

- **`serde` feature** — optional serialization/deserialization for all types:
  - `Matrix<T, M, N>` serializes as row-major `[[1,2],[3,4]]` (matches `Matrix::new()` input).
  - `Vector<T, N>` serializes as flat `[1,2,3]`.
  - `Quaternion<T>` serializes as `{"w":1.0,"x":0.0,"y":0.0,"z":0.0}`.
  - `DynMatrix<T>` serializes as `{"nrows":2,"ncols":3,"data":[[1,2,3],[4,5,6]]}`.
  - `DynVector<T>` serializes as flat `[1,2,3]`.
  - `Solution` and `DenseOutput` also serializable.
- **Improved `Display` for `Matrix`**:
  - Precision formatting: `format!("{:.2}", m)` works.
  - Vectors display as compact `[1, 2, 3]` instead of columnar.
  - Padding inside `│` borders for readability.

## 0.5.4

- **`From<[T; N]>` for `Vector`** — `let v: Vector<f64, 3> = [1.0, 2.0, 3.0].into()`.
- **`Eq` and `Hash` for `Matrix`** — enables integer matrices as HashMap keys.
- **`Default` for `Matrix`** — returns the zero matrix.
- **`AsRef<[T]>` / `AsMut<[T]>` for `Matrix`** — view as flat column-major slice.
- **`solve_matrix` on `CholeskyDecomposition` and `QrDecomposition`** — multi-RHS solve.
- **`Quaternion::from_axis_angle` normalizes axis** — no longer requires pre-normalized input.

## 0.5.3

- **`Solution` and `DenseOutput` derive `Debug`**.
- **`DynVector` iterators**: `iter()`, `iter_mut()`, `IntoIterator` impls.
- **`DynVector::from_fn(n, |i| ...)`** constructor.
- **`Matrix::t()` / `DynMatrix::t()`** shorthand for `transpose()`.
- **`LuDecomposition::solve_matrix(&b)`** — multi-RHS solve (`AX = B`).
- **`PartialOrd` / `Ord` / `Eq` for `Vector`** — lexicographic ordering.

## 0.5.2

- **`DynVector` is now N×1** (column vector), matching `Vector<T, N>` = `Matrix<T, N, 1>`.
  Previously stored as 1×N internally — `nrows()` and `ncols()` now return the expected values.
- **`DynVector::zeros`** no longer takes a dummy parameter: `DynVector::<f64>::zeros(n)`.
- **`vecmul` removed** — use `a * v` (standard `Mul` trait) instead. `Vector` is now N×1 so
  `Matrix<T,M,N> * Vector<T,N>` works directly via matrix multiplication.
- **`vector!` macro** doc corrected: creates a column vector (N×1), not a row vector.

## 0.5.1

- **`DynMatrix::zeros`** no longer takes a dummy type-inference parameter.
  Use `DynMatrix::<f64>::zeros(m, n)` instead of `DynMatrix::zeros(m, n, 0.0_f64)`.
- **`DynMatrix::eye`** same change: `DynMatrix::<f64>::eye(n)` instead of `DynMatrix::eye(n, 0.0_f64)`.

## 0.5.0

### Breaking Changes

- **Vector is now a column vector**: `Vector<T, N>` = `Matrix<T, N, 1>` (was `Matrix<T, 1, N>`).
  This matches nalgebra's convention. Single-index access `v[i]` still works.
- **`ColumnVector` removed**: Use `Vector` everywhere. `from_column()` replaced by `from_array()`.
- **`ColumnVector1`–`ColumnVector6` aliases removed**: Use `Vector1`–`Vector6`.
- **ODE `Solution` type**: Now `Solution<T, M, N>` (was `Solution<T, S>`), parameterized by
  matrix dimensions instead of a single size.
- **MSRV bumped to 1.77** (from 1.70).

### New Features

- **nalgebra interop** (`nalgebra` cargo feature):
  - `From`/`Into` conversions between `Matrix<T,M,N>` and `nalgebra::SMatrix<T,M,N>` (owned + ref).
  - `From`/`Into` for `DynMatrix<T>` / `DynVector<T>` and `nalgebra::DMatrix<T>` / `DVector<T>`.
  - `MatrixRef` / `MatrixMut` implemented for `nalgebra::SMatrix` and `DMatrix`, so numeris
    linalg free functions (`lu_in_place`, `cholesky_in_place`, `qr_in_place`, etc.) work
    directly on nalgebra matrices.
- **Matrix ODE integration**: `rk4`, `rk4_step`, and all `RKAdaptive` solvers now accept
  `Matrix<T, M, N>` as state (not just vectors), enabling matrix ODE integration
  (e.g., state transition matrices, matrix Riccati equations). Rosenbrock solvers remain
  vector-only due to Jacobian requirements.
- **`scaled_norm` generalized**: Moved from `Vector<T, N>` to `Matrix<T, M, N>`, using
  `frobenius_norm() / sqrt(M * N)`.

### Migration Guide

Replace `ColumnVector` with `Vector` and `from_column` with `from_array`:

```rust
// Before (0.4)
use numeris::ColumnVector;
let x = ColumnVector::from_column([1.0, 2.0]);
let val = x[(0, 0)];

// After (0.5)
use numeris::Vector;
let x = Vector::from_array([1.0, 2.0]);
let val = x[0];
```

ODE solution types gain a second dimension parameter:

```rust
// Before: Solution<T, S>
// After:  Solution<T, M, N>  (vectors are Solution<T, S, 1>)
```

## 0.4.0

- Numerical stability improvements and robustness guards.
- Spline diagonal check, matrix exponential overflow clamp, Cholesky SIMD scaling.

## 0.3.0

- Added `quad` module (Gauss-Legendre, adaptive Simpson, composite rules).
- Added `stats` sampling via xoshiro256++ RNG.
- Added lead/lag compensators, PID tuning (Ziegler-Nichols, Cohen-Coon, SIMC).
- Added `matrix!`/`vector!` macros, `prelude` module.

## 0.2.0

- Initial public release on crates.io.
- Matrix, linalg, quaternion, ODE, dynmatrix, interp, optim, estimate, control, special, stats modules.
- SIMD acceleration (NEON, SSE2, AVX, AVX-512).
