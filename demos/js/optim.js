// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/** Trace BFGS iterations across the Rosenbrock surface. */

export function mount(root, wasm) {
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const [start, valley] = root.querySelectorAll("select");
  const step = root.querySelector("input");
  const label = root.querySelector("output");
  const status = root.querySelector('[role="status"]');
  const bands = document.createElement("canvas");
  let path, converged, bounds;

  function solve() {
    const [x, y] = start.value.split(",").map(Number);
    const n = wasm.optim_trace(x, y, +valley.value);
    converged = n > 0;
    path = Array.from({length: Math.abs(n)}, (_, i) =>
      [wasm.optim_point(i, 0), wasm.optim_point(i, 1)]);
    step.max = path.length - 1;
    step.value = step.max;
    step.disabled = path.length === 1;
    layout();
  }

  // Cache the contour bands so that moving the slider only redraws the path.
  function layout() {
    const width = canvas.clientWidth;
    if (!width) return;
    const height = Math.max(305, Math.round(width * 0.56));
    const scale = window.devicePixelRatio;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    canvas.style.height = height + "px";
    ctx.scale(scale, scale);
    const w = width - 60, h = height - 65;
    const xs = path.map(p => p[0]), ys = path.map(p => p[1]);
    const left = Math.min(-2, ...xs) - 0.1, right = Math.max(2, ...xs) + 0.1;
    const bottom = Math.min(-1, ...ys) - 0.2, top = Math.max(2.5, ...ys) + 0.2;
    bounds = {w, h, left, right, bottom, top};
    bands.width = Math.min(900, Math.round(w * scale));
    bands.height = Math.round(h / w * bands.width);
    const surface = bands.getContext("2d");
    const pixels = surface.createImageData(bands.width, bands.height);
    // Logarithmic spacing reveals small changes near the minimum.
    const b = +valley.value;
    const range = Math.log1p(10 * wasm.optim_value(-2, -1, b));
    let k = 0;
    for (let j = 0; j < bands.height; j++) {
      const y = top - (top - bottom) * j / bands.height;
      for (let i = 0; i < bands.width; i++) {
        const x = left + (right - left) * i / bands.width;
        const z = Math.log1p(10 * wasm.optim_value(x, y, b)) / range;
        const t = Math.min(1, Math.floor(z * 16) / 16);
        pixels.data[k++] = 9 + 40 * t;
        pixels.data[k++] = 24 + 93 * t;
        pixels.data[k++] = 47 + 142 * t;
        pixels.data[k++] = 255;
      }
    }
    surface.putImageData(pixels, 0, 0);
    draw();
  }

  function draw() {
    const {w, h, left, right, bottom, top} = bounds;
    const X = x => 36 + w * (x - left) / (right - left);
    const Y = y => 32 + h * (top - y) / (top - bottom);
    ctx.clearRect(0, 0, w + 60, h + 65);
    ctx.drawImage(bands, 36, 32, w, h);
    ctx.fillStyle = "#bdd5f0";
    ctx.font = "13px system-ui";
    ctx.textAlign = "center";
    for (let x = Math.ceil(left); x <= right; x++) ctx.fillText(x, X(x), h + 53);
    for (let y = Math.ceil(bottom); y <= top; y++) ctx.fillText(y, 18, Y(y) + 4);
    ctx.fillText("x", w + 51, h + 53);
    ctx.fillText("y", 18, 20);
    const i = +step.value;
    const [x, y] = path[i];
    label.value = i + " / " + (path.length - 1);
    status.textContent = (converged ? "" : "Stopped · ") +
      "f = " + wasm.optim_value(x, y, +valley.value).toPrecision(4);
    ctx.fillText("x = " + x.toFixed(4) + "     y = " + y.toFixed(4), 36 + w / 2, 21);

    ctx.beginPath();
    for (let j = 0; j <= i; j++) ctx.lineTo(X(path[j][0]), Y(path[j][1]));
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#5eead4";
    ctx.stroke();
    for (let j = 0; j <= i; j++) {
      ctx.beginPath();
      ctx.arc(X(path[j][0]), Y(path[j][1]), j === 0 || j === i ? 5 : 2.5, 0, 2 * Math.PI);
      ctx.fillStyle = j ? "#5eead4" : "#ffbc66";
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(X(1), Y(1), 9, 0, 2 * Math.PI);
    ctx.strokeStyle = "#fff";
    ctx.stroke();
  }

  canvas.onclick = event => {
    const {w, h, left, right, bottom, top} = bounds;
    const x = left + (right - left) * (event.offsetX - 36) / w;
    const y = top - (top - bottom) * (event.offsetY - 32) / h;
    if (x < left || x > right || y < bottom || y > top) return;
    const custom = start.options[3];
    custom.value = [x, y].join(",");
    custom.text = x.toFixed(2) + ", " + y.toFixed(2);
    start.selectedIndex = 3;
    solve();
  };
  root.querySelector("button").onclick = () => {
    start.selectedIndex = 0;
    valley.value = "100";
    solve();
  };
  start.onchange = valley.onchange = solve;
  step.oninput = draw;
  solve();
  new ResizeObserver(layout).observe(canvas);
}
