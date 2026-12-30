<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Demo references

These sources describe the models and algorithms in the [interactive demos](demos/index.md).

## Demo models

- **Cart and pole.** R. Tedrake, [Underactuated Robotics, chapter 3](https://underactuated.mit.edu/acrobot.html), derives the coupled equations. The [pendulum demo](demos/pendulum.md) measures angle from upright.
- **Lorenz attractor.** E. N. Lorenz, *Deterministic Nonperiodic Flow*, Journal of the Atmospheric Sciences 20 (1963), 130–141, equations 25–27. The [demo](demos/lorenz.md) varies the parameter ρ.
- **Optimization landscape.** H. H. Rosenbrock, [An Automatic Method for Finding the Greatest or Least Value of a Function](https://doi.org/10.1093/comjnl/3.3.175) (1960). The [playground](demos/optim.md) varies the valley curvature.

## Quaternions

- **Spherical interpolation.** K. Shoemake, [Animating rotation with quaternion curves](https://doi.org/10.1145/325334.325242) (1985). The [attitude demo](demos/attitude.md) uses SLERP between two poses.

## Fourier transforms

- **Real signals and windows.** A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed. (2010), chapters 8–10, cover DFT symmetry, convolution and spectral analysis. See F. J. Harris, [On the use of windows for harmonic analysis with the discrete Fourier transform](https://doi.org/10.1109/PROC.1978.10837) (1978), for the leakage tradeoff in the [FFT demo](demos/fft.md).

## Image processing

- **Filtering and geometry.** R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. (2018), covers spatial filtering, resampling, morphology and segmentation. The [image guide](imageproc.md) specifies correlation direction, border handling and pixel coordinates.
- **Thresholds and edges.** N. Otsu, [A Threshold Selection Method from Gray-Level Histograms](https://doi.org/10.1109/TSMC.1979.4310076) (1979), maximizes between-class variance. J. Canny, [A Computational Approach to Edge Detection](https://doi.org/10.1109/TPAMI.1986.4767851) (1986), describes edge localization and hysteresis. Numeris uses Sobel gradients and four quantized directions for nonmaximum suppression.

## State estimation

- **Filtering and smoothing.** S. Särkkä and L. Svensson, [Bayesian Filtering and Smoothing](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf), 2nd ed. (2023), §§6.3, 7.2, 8.6, 8.8, 12.2 and 13.1, covers Kalman, extended, cubature and unscented filtering and the linear and extended RTS recursions. See also H. E. Rauch, F. Tung and C. T. Striebel, *Maximum likelihood estimates of linear dynamic systems* (1965).
