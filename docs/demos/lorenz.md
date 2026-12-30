---
hide:
  - toc
---

<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Lorenz attractor

Trace a chaotic orbit. Lower ρ to 16 to see it settle into a spiral, then return to 28 to watch it switch between two lobes. Rotate the view to see how the loops pass each other.

<section class="demo" data-demo="lorenz" aria-label="Lorenz attractor explorer">
  <div class="demo-title"><strong>Lorenz trajectory</strong><span role="status">Loading…</span></div>
  <canvas style="aspect-ratio:1.8" role="img" aria-label="Projected three-dimensional orbit. The blue path fades into teal with a gold marker at the latest sample."></canvas>
  <fieldset disabled>
    <label>ρ <input type="range" name="rho" min="10" max="45" value="28"><output>28</output></label>
    <label>View <input type="range" name="view" min="-180" max="180" value="35"><output>35°</output></label>
    <button class="primary">Trace</button>
    <button name="reset">Reset</button>
  </fieldset>
  <noscript>Enable JavaScript to run this demo.</noscript>
</section>

## What changes the orbit?

The Lorenz system describes a simplified model of convection. Starting at $(1,1,1)$, the solver follows

$$
\dot x = 10(y-x), \qquad \dot y = x(\rho-z)-y, \qquad \dot z = xy-\tfrac83 z.
$$

Changing $\rho$ changes the dynamics. **View** rotates the same samples about the vertical $z$ axis. **Trace** replays 40 time units with a gold marker following the trajectory.

Numeris uses the adaptive Tsitouras method (`RKTS54`) between output samples spaced 0.01 time units apart. Each interval starts with the step size suggested by the previous one.

[Adaptive ODE solvers](../ode.md#adaptive-solvers) · [References](../references.md#demo-models) · [Rust source](../assets/demos/lorenz.rs) · [All demos](index.md)
