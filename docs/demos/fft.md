---
hide:
  - toc
---

<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Interactive FFT

Move tone B toward tone A. Try a half-hertz setting, then switch the window to Hann and watch how the peaks change.

<section class="demo" data-demo="fft">
  <div class="demo-title"><strong>Two-tone signal</strong><span role="status">Loading…</span></div>
  <canvas style="height:340px" role="img" aria-label="Waveform above its one-sided amplitude spectrum"></canvas>
  <fieldset disabled>
    <label>Tone A <input type="range" min="2" max="126" step="0.5" value="12"><output></output></label>
    <label>Tone B <input type="range" min="2" max="126" step="0.5" value="47"><output></output></label>
    <label>B amplitude <input type="range" min="0" max="1" step="0.05" value="0.65"><output></output></label>
    <label>Window <select><option>Rectangular</option><option>Hann</option></select></label>
    <button>Reset</button>
  </fieldset>
  <noscript>Enable JavaScript to run this demo.</noscript>
</section>

## Reading the spectrum

Numeris samples two sine waves at 256 Hz for one second. The upper plot shows the first quarter second of the windowed signal. The lower plot uses all 256 samples. Each bar represents a frequency bin spaced 1 Hz from its neighbors.

A whole number of cycles fits the rectangular window exactly. A fractional cycle spreads energy into nearby bins, a phenomenon called **spectral leakage**. The Hann window tapers both ends of the record to reduce distant leakage at the cost of a wider peak.

For interior bins, the amplitude is $2|X_k|/\sum_n w_n$, where $w_n$ are the window weights. This recovers the amplitude of an isolated sine wave centered on a bin. The factor of two accounts for the negative-frequency partner.

[Real-input FFT guide](../fft.md#real-input-transforms) · [References](../references.md#fourier-transforms) · [Rust source](../assets/demos/fft.rs) · [All demos](index.md)
