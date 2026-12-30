---
hide:
  - toc
---

<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Satellite attitude

A satellite’s **attitude** is its orientation in space. Set the target with roll, pitch and yaw, then select **Slew**. The four numbers below the satellite form the **unit quaternion** that rotates it from its reference orientation to its current pose.

<section class="demo" data-demo="attitude" aria-label="Satellite attitude explorer">
  <div class="demo-title"><strong>Satellite attitude</strong><span role="status">Loading…</span></div>
  <canvas style="aspect-ratio:1.8" role="img" aria-label="A satellite with two solar arrays and a body frame. Gold indicates the X axis, teal the Y axis and blue the Z axis."></canvas>
  <div class="quaternion" role="group" aria-label="Current unit quaternion">
    <strong>Unit quaternion q</strong>
    <span>w <b>—</b></span>
    <span>x <b>—</b></span>
    <span>y <b>—</b></span>
    <span>z <b>—</b></span>
  </div>
  <fieldset disabled>
    <label>Roll <input name="roll" type="range" min="-180" max="180" value="25"><output>25°</output></label>
    <label>Pitch <input name="pitch" type="range" min="-90" max="90" value="-12"><output>−12°</output></label>
    <label>Yaw <input name="yaw" type="range" min="-180" max="180" value="28"><output>28°</output></label>
    <button class="primary">Slew</button>
    <button name="quarter-turn">90° yaw</button>
    <button name="reset">Reset</button>
  </fieldset>
  <noscript>Enable JavaScript to run this demo.</noscript>
</section>

## Reading the quaternion

Select **90° yaw** to turn the satellite a quarter turn about the blue $Z$ axis. The readout shows $q = [0.7071, 0, 0, 0.7071]$. Only $z$ changes alongside $w$ because the rotation is entirely about $Z$.

Why 0.7071? A quaternion uses **half the rotation angle**. For a rotation of $\theta$ about a unit axis $\hat{\mathbf{n}}$, the scalar part is $w = \cos(\theta/2)$ and the vector part is $[x,y,z] = \hat{\mathbf{n}}\sin(\theta/2)$. At 90°, both the sine and cosine of 45° equal $1/\sqrt{2}$.

Select **Slew** to replay the turn from $[1,0,0,0]$, the identity quaternion. Numeris uses spherical linear interpolation (SLERP) to follow the shorter arc to the target. Pause anywhere along the way and the four components still satisfy $w^2+x^2+y^2+z^2=1$, up to rounding.

The model illustrates orientation alone. It assumes constant angular speed during each maneuver and omits torques and orbital motion.

[Quaternion interpolation](../quaternion.md#interpolation-slerp) · [References](../references.md#quaternions) · [Rust source](../assets/demos/attitude.rs) · [All demos](index.md)
