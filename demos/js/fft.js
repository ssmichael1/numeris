// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/** Plot a two-tone signal and its amplitude spectrum. */

export function mount(root, wasm) {
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const inputs = [...root.querySelectorAll("input")];
  const outputs = root.querySelectorAll("output");
  const windowType = root.querySelector("select");
  const status = root.querySelector('[role="status"]');

  function draw() {
    const width = canvas.clientWidth;
    const scale = window.devicePixelRatio;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(canvas.clientHeight * scale);
    ctx.scale(scale, scale);
    const [a, b, gain] = inputs.map(input => input.valueAsNumber);
    outputs[0].textContent = a + " Hz";
    outputs[1].textContent = b + " Hz";
    outputs[2].textContent = gain.toFixed(2);
    const ptr = wasm.fft_analyze(a, b, gain, windowType.selectedIndex === 1);
    const record = new Float64Array(wasm.memory.buffer, ptr, 385);
    const bins = record.subarray(256);
    const peak = Math.max(...bins);
    status.textContent = "Peak " + bins.indexOf(peak) + " Hz";

    const span = width - 62;
    function axes(top, title, labels, ticks) {
      ctx.textAlign = "left";
      ctx.fillStyle = "#fff";
      ctx.font = "600 14px system-ui";
      ctx.fillText(title, 18, top - 18);
      ctx.font = "12px system-ui";
      ctx.fillStyle = "#bdd5f0";
      ctx.textAlign = "right";
      labels.forEach((text, i) => {
        const y = top + i * 48;
        ctx.fillRect(40, y, span, 0.5);
        ctx.fillText(text, 32, y + 4);
      });
      ctx.textAlign = "center";
      ticks.forEach((text, i) => {
        const x = 40 + span * i / (ticks.length - 1);
        ctx.fillStyle = "#365577";
        ctx.fillRect(x, top, 1, 96);
        ctx.fillStyle = "#bdd5f0";
        ctx.fillText(text, x, top + 114);
      });
    }

    axes(42, "Signal · ms", ["2", "0", "−2"], [0, 62.5, 125, 187.5, 250]);
    ctx.beginPath();
    for (let i = 0; i <= 64; i++) {
      ctx.lineTo(40 + span * i / 64, 90 - record[i] * 24);
    }
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#80bbff";
    ctx.stroke();

    const maximum = peak > 1.001 ? 2 : 1;
    axes(208, "Amplitude spectrum · Hz", [maximum, maximum / 2, 0], [0, 32, 64, 96, 128]);
    const bar = Math.max(1.5, span / 150);
    ctx.fillStyle = "#5eead4";
    bins.forEach((magnitude, i) => {
      ctx.fillRect(40 + i * span / 128 - bar / 2, 304, bar, -96 * magnitude / maximum);
    });
  }

  root.querySelector("fieldset").oninput = draw;
  root.querySelector("button").onclick = () => {
    inputs.forEach(input => { input.value = input.defaultValue; });
    windowType.selectedIndex = 0;
    draw();
  };
  new ResizeObserver(draw).observe(canvas);
  draw();
}
