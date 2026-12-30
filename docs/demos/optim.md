---
hide:
  - toc
---

<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Optimization playground

Click the landscape to choose a starting point, then scrub through the accepted BFGS steps. Make the valley narrower and see how the path changes.

<section class="demo" data-demo="optim">
  <div class="demo-title"><strong>Rosenbrock valley</strong><span role="status">Loading…</span></div>
  <canvas style="cursor:crosshair" role="img" aria-label="Rosenbrock contours and BFGS trajectory. Use the start menu to choose a point."></canvas>
  <fieldset disabled>
    <label>Start <select><option value="-1.2,1">−1.2, 1</option><option value="0,-1">0, −1</option><option value="1.7,2.2">1.7, 2.2</option><option disabled hidden>Custom</option></select></label>
    <label>Valley <select><option value="1">Wide</option><option value="10">Medium</option><option value="100" selected>Narrow</option></select></label>
    <label>Step <input type="range" min="0" max="1" value="1"> <output></output></label>
    <button class="primary">Reset</button>
  </fieldset>
  <noscript>Enable JavaScript to run this demo.</noscript>
</section>

## Following the valley

The Rosenbrock function $f(x,y) = (1-x)^2 + b(y-x^2)^2$ has its minimum at $(1,1)$, marked by the white ring. Darker bands indicate lower values. The gold dot marks the starting point. The teal path connects successive points accepted by the solver.

The **Valley** setting changes $b$ from 1 to 10 to 100. Larger values penalize deviations from $y=x^2$ more strongly. BFGS uses changes in the gradient to estimate the curvature and a line search to choose how far to move. Each step on the slider shows the objective value at that point. If the solver stops before convergence, **Stopped** appears beside the value and the path ends at the last accepted point.

[BFGS guide](../optim.md#bfgs-minimization) · [References](../references.md#demo-models) · [Rust source](../assets/demos/optim.rs) · [All demos](index.md)
