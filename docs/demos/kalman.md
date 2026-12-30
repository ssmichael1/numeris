---
hide:
  - toc
---

<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Kalman filter

Turn up the sensor noise, then adjust how much acceleration the filter expects. Can you reduce the tracking error without missing the turns?

<section class="demo" data-demo="kalman">
  <div class="demo-title"><strong>Position tracking</strong><span role="status">Loading…</span></div>
  <canvas role="img" aria-label="Actual position, noisy readings and filtered position over twenty seconds"></canvas>
  <fieldset disabled>
    <label>Sensor noise <input type="range" min="0.1" max="2" step="0.1" value="1"> <output>1.0 m</output></label>
    <label>Acceleration <input type="range" min="0.1" max="10" step="0.1" value="3"> <output>3.0 m/s²</output></label>
    <button class="primary">New readings</button>
    <button>Reset</button>
  </fieldset>
  <noscript>Enable JavaScript to run this demo.</noscript>
</section>

## What to look for

The simulated target changes direction, but the filter predicts constant velocity between readings spaced 0.1 seconds apart. A small acceleration setting gives a smooth trace that can lag behind a turn. A large setting lets the estimate follow new readings more closely.

The controls set standard deviations. Sensor noise changes both the simulated readings and the measurement variance $R = \sigma_z^2$. The acceleration setting changes the process covariance $Q = \sigma_a^2 gg^\top$, where $g = [\Delta t^2/2,\,\Delta t]^\top$. The demo calls `Ekf::predict` to advance position and velocity, then `Ekf::update` to correct both from a position reading. Both models are linear, so their Jacobians are the transition and measurement matrices themselves.

The shaded band spans two estimated standard deviations on either side of the filtered position. Compare the root mean square error (RMSE) of the readings and the estimate against the true trajectory. **New readings** draws a fresh noise sample while keeping the trajectory fixed.

[Kalman filter guide](../estimate.md#extended-kalman-filter-ekf) · [References](../references.md#state-estimation) · [Rust source](../assets/demos/kalman.rs) · [All demos](index.md)
