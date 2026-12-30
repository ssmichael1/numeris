---
hide:
  - toc
---

<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Inverted pendulum

Push the cart in either direction. Watch how the controller moves the cart under the pole to catch it. Reset and switch feedback off to see the difference.

<section class="demo" data-demo="pendulum" aria-label="Inverted pendulum simulation">
  <div class="demo-title">
    <strong>Inverted pendulum</strong>
    <span role="status">Loading…</span>
  </div>
  <div class="pendulum-scene">
    <svg viewBox="0 0 600 260" role="img" aria-label="A cart moves along a rail to keep a pivoting rod upright. The dashed line marks vertical.">
      <defs>
        <pattern id="rail-ticks" width="18" height="12" patternUnits="userSpaceOnUse">
          <path d="M9 0v10" stroke="#6e91b8" stroke-width="2"/>
        </pattern>
        <linearGradient id="cart-blue" x2="0" y2="1">
          <stop stop-color="#80bbff"/>
          <stop offset="1" stop-color="#377ee7"/>
        </linearGradient>
      </defs>
      <rect x="30" y="228" width="540" height="12" fill="url(#rail-ticks)"/>
      <path d="M30 226H570 M300 226v18" stroke="#abc6e4" stroke-width="3" stroke-linecap="round"/>
      <g id="cart" transform="translate(300 188)">
        <path d="M0 0V-170" stroke="#99bedf" stroke-dasharray="5 6" stroke-width="2"/>
        <path id="angle-arc" d="M0 -95 A95 95 0 0 1 19.75 -92.92" stroke="#5eead4" stroke-width="3" fill="none"/>
        <g fill="#10243e" stroke="#93c5fd" stroke-width="5">
          <circle cx="-31" cy="25" r="10"/>
          <circle cx="31" cy="25" r="10"/>
        </g>
        <rect x="-55" y="-9" width="110" height="27" rx="6" fill="url(#cart-blue)"/>
        <g id="pole" transform="rotate(12)">
          <path d="M0 0V-135" stroke="#fff" stroke-width="7"/>
          <circle cy="-135" r="16" fill="#5eead4" stroke="#10243e" stroke-width="3"/>
          <circle cx="-4" cy="-139" r="4" fill="white" opacity=".55"/>
        </g>
        <circle r="9" fill="#10243e" stroke="#fff" stroke-width="4"/>
      </g>
    </svg>
    <span class="pendulum-readout">Angle <b id="angle">12.0°</b></span>
    <span class="pendulum-readout">Position <b id="position">0.00 m</b></span>
  </div>
  <fieldset disabled>
    <label>Feedback
      <select id="feedback">
        <option value="0">Off</option>
        <option value="1.5">Gentle</option>
        <option value="2" selected>Normal</option>
        <option value="3">Fast</option>
      </select>
    </label>
    <button id="run">Run</button>
    <button id="push-left" aria-label="Push cart left">← Push</button>
    <button id="push-right" aria-label="Push cart right">Push →</button>
    <button id="reset">Reset</button>
  </fieldset>
  <noscript>Enable JavaScript to run the simulation.</noscript>
</section>

## How it works

A 1 kg cart carries a 0.2 kg mass at the end of a 0.75 m rod. The pole starts 12° from vertical. Every 1/240 of a simulated second, the controller combines the cart position, cart speed, pole angle and angular velocity into a horizontal force limited to 25 N.

Numeris advances the nonlinear equations with a fourth-order Runge–Kutta step. **Fast** applies a more aggressive correction than **Gentle**. If the pole reaches horizontal or the cart travels 1.2 m from the center, press **Reset** to try again.

[Fixed-step RK4](../ode.md#fixed-step-rk4) · [References](../references.md#demo-models) · [Rust source](../assets/demos/pendulum.rs) · [All demos](index.md)
