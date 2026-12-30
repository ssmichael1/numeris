---
hide:
  - toc
---

<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Image filtering

Increase the noise and compare the median filter with Gaussian blur. Watch what happens to the snow line and the reflections in the water.

<section class="demo" data-demo="image">
  <div class="demo-title"><strong>Mountain lake</strong><span role="status">Loading…</span></div>
  <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:2%;padding:3%;text-align:center;font-size:.72rem">
    <div><canvas width="256" height="256" style="display:block;width:100%;margin-bottom:.4rem" role="img" aria-label="Mountain lake with salt-and-pepper noise"></canvas>Input</div>
    <div><canvas width="256" height="256" style="display:block;width:100%;margin-bottom:.4rem" role="img" aria-label="Filtered mountain lake"></canvas><span id="filter-name"></span></div>
  </div>
  <fieldset disabled>
    <label>Filter <select><option>Median</option><option>Gaussian blur</option><option>Sobel edges</option></select></label>
    <label>Noise <input type="range" min="0" max="40" value="12"><output></output></label>
    <label><span id="size-label">Radius</span> <input type="range" min="1" max="4" value="1"><output></output></label>
    <button>Reset</button>
  </fieldset>
  <noscript>Enable JavaScript to run this demo.</noscript>
</section>

## Comparing filters

Rust generates a 256 × 256 grayscale landscape and replaces a fraction of its pixels with black or white. The noise pattern stays fixed as you switch filters. Both images use the same blue-to-white intensity scale.

* **Median** sorts the neighborhood by brightness and takes the middle value. A radius of one uses a 3 × 3 square, so a single outlier has little effect.
* **Gaussian blur** averages nearby pixels with weights that decrease with distance. Increasing the standard deviation $\sigma$ smooths fine details along with the noise.
* **Sobel edges** applies the Gaussian blur first, then measures changes in brightness along both axes. Bright contours mark a large gradient magnitude $\sqrt{G_x^2 + G_y^2}$. The display clips values above one.

[Image processing guide](../imageproc.md) · [References](../references.md#image-processing) · [Rust source](../assets/demos/image.rs) · [All demos](index.md)
