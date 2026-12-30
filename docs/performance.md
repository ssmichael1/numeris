<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Performance

Compare Numeris with other Rust libraries and reproduce the benchmarks on your hardware.

## Benchmark results

On an Apple M3, Numeris had the shortest median time for **4×4 QR** and
**50×50 matrix multiplication**. nalgebra was fastest for the **4×4 inverse**,
and faer led at **1000×1000 multiplication**. Choose the operation and size
closest to your workload. Small differences can change with compiler settings
and system load.

These are single-threaded `f64` measurements unless stated otherwise. Times
are medians of 30 Criterion samples, including the cost of returning the API
result. Lower times are better. A dash means the harness omits that case.
[Run details and reproduction](#reproduce-the-results) include the exact
library versions and how the development adapter was tested.

## Fixed-size linear algebra

![Grouped bars comparing median latency of four 6×6 operations in Numeris, nalgebra and faer](includes/plot_bench_fixed.svg)

Numeris and nalgebra use compile-time dimensions. faer uses runtime-sized
matrices even at these sizes. Input construction happens before timing.
These measurements compare the public calls, including any allocations
and result handling. They cannot isolate arithmetic throughput.

<!-- bench:fixed -->

| Operation | Numeris | nalgebra | faer |
| --- | ---: | ---: | ---: |
| Multiply 4×4 | 6.32 ns | 4.85 ns | 59.7 ns |
| Multiply 6×6 | 17.6 ns | 18.4 ns | 85.9 ns |
| LU 4×4 | 29.6 ns | 16.5 ns | 221 ns |
| LU 6×6 | 78.7 ns | 68.7 ns | 302 ns |
| Cholesky 4×4 | 6.3 ns | 11.5 ns | 137 ns |
| Cholesky 6×6 | 31.3 ns | 39.8 ns | 182 ns |
| QR 4×4 | 46.7 ns | 94.9 ns | 310 ns |
| QR 6×6 | 185 ns | 219 ns | 466 ns |
| Inverse 4×4 | 32.6 ns | 22.2 ns | — |
| Inverse 6×6 | 152 ns | 121 ns | — |
| Symmetric eigen 4×4 | 159 ns | 198 ns | 568 ns |
| Symmetric eigen 6×6 | 284 ns | 540 ns | 1.07 µs |
| Symmetric eigen 3×3, repeated | 40.6 ns | 119 ns | 530 ns |
| Real Schur 6×6 | 1.23 µs | 1.52 µs | — |

<!-- /bench -->

The 3×3 symmetric case uses a matrix with a repeated eigenvalue. QR and
Schur use dense, strictly diagonally dominant inputs. For fixed inverses
through 4×4, the measured revision scales the input before computing cofactors
and can fall back to pivoted LU for small normalized determinants.

### SVD and input rank

The original SVD input was a sum of a row term and a column term. Its
rank is two for both sizes. The full-rank cases use the same diagonally
dominant inputs as QR. All three libraries compute singular vectors.

<!-- bench:svd -->

| Operation | Numeris | nalgebra | faer |
| --- | ---: | ---: | ---: |
| SVD 4×4, full rank | 732 ns | 861 ns | 1.65 µs |
| SVD 4×4, rank two | 405 ns | 462 ns | 1.26 µs |
| SVD 6×6, full rank | 2.16 µs | 2.43 µs | 3.62 µs |
| SVD 6×6, rank two | 496 ns | 930 ns | 1.84 µs |

<!-- /bench -->

## Dynamic matrices

All three libraries use heap-backed matrices and allocate the multiplication
result. The top panel uses logarithmic axes. The lower panel divides each
time by the Numeris time at that size. Below 1 means faster than Numeris.

![Matrix multiplication time and ratio to Numeris across five square sizes](includes/plot_bench_scaling.svg)

<!-- bench:dynamic -->

| Operation | Numeris | nalgebra | faer |
| --- | ---: | ---: | ---: |
| Multiply 50×50 | 5.42 µs | 6.03 µs | 6.08 µs |
| Multiply 100×100 | 40.2 µs | 41.4 µs | 42 µs |
| Multiply 200×200 | 302 µs | 293 µs | 298 µs |
| Multiply 500×500 | 4.88 ms | 4.63 ms | 4.58 ms |
| Multiply 1000×1000 | 44.2 ms | 38.8 ms | 36.4 ms |
| LU 50×50 | 7.88 µs | 7.73 µs | 7.39 µs |
| Dot product, length 100 | 16.1 ns | 11.8 ns | — |

<!-- /bench -->

See [SIMD and matrix multiply kernels](simd.md#matrix-multiply-micro-kernels)
for the implementation and [embedded targets](no-std.md) for memory
requirements. Timings on this desktop CPU do not predict microcontroller latency.

## nalgebra interoperability

!!! note "Development adapter"
    These measurements used a development build of the nalgebra 0.34 adapter before the 0.8.0 version bump.
    The other sections use the main-branch revision below. The adapter examples
    require the [version-specific features](nalgebra.md#choose-your-adapter).

### Factor an existing nalgebra matrix

Both paths start with identical 64×64 `nalgebra::DMatrix<f64>` data.
Criterion prepares a fresh clone before each iteration and drops the
returned factors after timing. Numeris writes into the supplied matrix
and reuses caller-provided LU permutation and QR coefficient buffers.
nalgebra returns its native decomposition objects. Neither path converts
the input to another matrix type.

<!-- bench:adapter -->

| 64×64 factorization | Numeris in place | nalgebra native |
| --- | ---: | ---: |
| Cholesky | 10.1 µs | 10.5 µs |
| LU | 14.5 µs | 16 µs |
| QR | 23.5 µs | 35.3 µs |

<!-- /bench -->

Before timing, the harness checks Cholesky and QR reconstruction, QR
orthogonality and an LU solve residual on the same input.

### Borrow, transfer or copy

[Borrow a view](nalgebra.md#borrow-numeris-data-in-nalgebra) to keep the
original owner. Move an owned matrix to hand off its allocation. Copy a
reference when you need two independent matrices.

<!-- bench:storage -->

| Matrix | Borrow a view | Move both ways | Copy once |
| --- | ---: | ---: | ---: |
| 64×64 | 0.685 ns | 6.46 ns | 476 ns |
| 512×512 | 0.728 ns | 9.72 ns | 32.8 µs |

<!-- /bench -->

The view case creates only the descriptor. The move case sends the **same
buffer** from Numeris to nalgebra and back. The copy case constructs and
drops one owned nalgebra matrix from a Numeris reference. These are different
tasks. The harness verifies pointer identity for the view and both moves.
At nanosecond scales, loop and optimization barriers contribute to the timing.

## FFT

The complex forward comparison uses `f64`, one thread and identical inputs.
Plans and scratch buffers are prepared once. Each iteration copies the input
into a working buffer and runs the transform. The ratio is Numeris time divided
by rustfft time. A value above 1 means rustfft finished first.

<!-- bench:fft -->

| Samples | Numeris | rustfft | Time ratio |
| --- | ---: | ---: | ---: |
| 1,024 | 3.51 µs | 2.52 µs | 1.39× |
| 4,096 | 16.5 µs | 12.5 µs | 1.31× |
| 65,536 | 344 µs | 312 µs | 1.10× |

<!-- /bench -->

### Other transforms

The fixed-size path runs without a heap. The dynamic transforms reuse their
plans. The convolution cases time the complete `fft_convolve` call on two
input lengths, including allocation and planning.

<!-- bench:transforms -->

| Numeris operation | Median |
| --- | ---: |
| Fixed complex forward, 1024 | 11.3 µs |
| Complex forward, 65,536 (f32) | 215 µs |
| Complex inverse, 65,536 | 344 µs |
| Bluestein, 1009 | 17.2 µs |
| Bluestein, 4093 | 74.8 µs |
| Real forward, 65,536 | 352 µs |
| Real inverse, 65,536 | 348 µs |
| Convolution, 4096 × 512 | 147 µs |
| Convolution, 10,000 × 1000 | 300 µs |

<!-- /bench -->

[Choose a transform](fft.md#choose-a-transform) based on input type,
dimensions and available memory. The following section covers 2D FFTs.

## Parallelism (`rayon`)

Enable `rayon` to distribute independent work across CPU cores. It requires
`std`. SIMD still operates within each worker.

```toml
numeris = { version = "0.8", features = ["rayon"] }
```

### Measured speedups

Speedup is the sequential median divided by the median with eight Rayon
workers. **Above 1× is faster.** Results depend on core count, the amount of
work per output and memory traffic.

![Speedup with eight Rayon workers for filters, 2D transforms and a Jacobian](includes/plot_bench_parallel.svg)

<!-- bench:parallel -->

| Workload | Sequential | 8 workers | Speedup |
| --- | ---: | ---: | ---: |
| Gaussian blur, σ = 2 · 512² | 588 µs | 286 µs | 2.06× |
| Median, 3×3 · 256² | 802 µs | 248 µs | 3.23× |
| Median, 5×5 · 256² | 2.15 ms | 689 µs | 3.11× |
| Dilation, radius 3 · 1024² | 12.9 ms | 4.18 ms | 3.08× |
| Complex FFT · 512² | 3.35 ms | 986 µs | 3.40× |
| Complex FFT · 1024² | 16.1 ms | 4.12 ms | 3.91× |
| Real FFT · 1024² | 8.53 ms | 2.26 ms | 3.78× |
| Real inverse · 1024² | 8.68 ms | 2.45 ms | 3.54× |
| Jacobian · 16 variables | 8.96 µs | 19.9 µs | 0.45× |
| Jacobian · 64 variables | 122 µs | 46.6 µs | 2.61× |
| Jacobian · 256 variables | 5.15 ms | 1.07 ms | 4.82× |

<!-- /bench -->

Image and 2D FFT comparisons use separate builds with Rayon off and on.
The Jacobian uses both public APIs in one binary. Each residual applies
four rounds of square root and logarithm per component at 16 and 64 variables,
and eight at 256. At 16 variables the sequential version was faster. Thread
scheduling can cost more than the work it distributes.

### What is parallelized

- [Image processing](imageproc.md) distributes filters over output columns
  or bands. These include separable convolution, median and rank filters,
  local statistics, bilinear resize and morphology.
- [2D FFTs](fft.md) parallelize batches of independent 1D transforms,
  sharing the plan and keeping scratch space private. A single 1D transform
  remains sequential.
- [Optimization](optim.md) exposes `finite_difference_jacobian_dyn_par`
  and `finite_difference_gradient_dyn_par` for thread-safe callbacks.
  Sequential variants still accept `FnMut`.

### Determinism and gating

Workers write to disjoint output regions and preserve reduction order.
Image and FFT routines estimate work before scheduling threads. Small
inputs can stay sequential even in a Rayon build.

## Reproduce the results

| Setting | Measured configuration |
|---|---|
| Run date | 28 December 2026 UTC |
| CPU and OS | Apple M3, 8 cores, aarch64 NEON, macOS 27.2.1 |
| Compiler | Rust 1.101.0, LLVM 23.1.8, Cargo bench profile, empty `RUSTFLAGS` |
| Numeris | [`abad949`](https://github.com/ssmichael1/numeris/commit/abad949443e7ff61ccf378197a07d8844422cf31) with the updated harnesses |
| Adapter only | Development worktree based on `de29c2c`, feature `nalgebra-034` |
| Comparisons | nalgebra 0.34.1, faer 0.24.0, rustfft 6.4.1 |
| Threading | One Rayon worker for comparisons, eight for parallel cases |
| Criterion | 0.5.1, 250 ms warm-up, 1 s target per case, 30 samples, 10,000 bootstrap resamples |

The [downloadable measurement CSV](includes/benchmarks.csv)
records medians and 95% bootstrap intervals in nanoseconds. The intervals
describe variation within this run. They exclude variation across builds
and machines. Longer cases can exceed the one-second target.

From the repository root, run a single suite with the benchmark crate's
default `par` feature disabled.

```bash
RAYON_NUM_THREADS=1 cargo bench -p numeris-bench --no-default-features --bench comparison
RAYON_NUM_THREADS=1 cargo bench -p numeris-bench --no-default-features --bench fft
```

For the full campaign with the sample settings above, use a checkout
containing the adapters and pass a new directory for Criterion output.
This runs all suites against your current checkout.

```bash
sh bench/measure.sh "$PWD/target/measurements"
python3 bench/collect.py target/measurements > target/measurements.csv
```

See the [benchmark notes](https://github.com/ssmichael1/numeris/blob/main/bench/results.md)
for how to refresh the tables and charts.
