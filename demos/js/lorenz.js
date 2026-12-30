// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/** Draw the Lorenz trajectory as the model parameters change. */

export function mount(root, wasm) {
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const rho = root.querySelector('[name="rho"]');
  const view = root.querySelector('[name="view"]');
  const trace = root.querySelector(".primary");
  const status = root.querySelector('[role="status"]');
  const samples = 4000;
  let orbit, projected, frame, count;

  function draw() {
    const w = canvas.width, h = canvas.height;
    if (!w || !h || !canvas.clientWidth || !projected) return;
    ctx.clearRect(0, 0, w, h);
    const px = w / canvas.clientWidth;
    ctx.fillStyle = "#365577";
    for (let x = 10 * px; x < w; x += 20 * px) {
      for (let y = 10 * px; y < h; y += 20 * px) ctx.fillRect(x, y, px, px);
    }
    const ink = ctx.createLinearGradient(0, h, w, 0);
    ink.addColorStop(0, "#4288ff");
    ink.addColorStop(0.5, "#80bbff");
    ink.addColorStop(1, "#5eead4");
    ctx.strokeStyle = ink;
    ctx.lineWidth = Math.max(0.8 * px, w / 660);
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 0; i <= count; i++) ctx.lineTo(...projected[i]);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(...projected[count], 4 * px, 0, 2 * Math.PI);
    ctx.fillStyle = "#ffbc66";
    ctx.fill();
    ctx.fillStyle = "#bdd5f0";
    ctx.font = `${13 * px}px monospace`;
    ctx.fillText("t = " + (count / 100).toFixed(2), 16 * px, 24 * px);
  }

  function project() {
    view.nextElementSibling.textContent = view.value + "°";
    const a = Number(view.value) * Math.PI / 180;
    const cos = Math.cos(a), sin = Math.sin(a);
    const w = canvas.width, h = canvas.height;
    if (!w || !h || !canvas.clientWidth) return;
    // Tilt the camera down slightly so successive turns are distinguishable.
    let extent = 0, bottom = Infinity, top = -Infinity;
    projected = orbit.map(([x, y, z]) => {
      const u = x * cos + y * sin;
      const v = z * Math.cos(0.24) + (y * cos - x * sin) * Math.sin(0.24);
      extent = Math.max(extent, Math.abs(u));
      bottom = Math.min(bottom, v);
      top = Math.max(top, v);
      return [u, v];
    });
    const scale = Math.min(w * 0.45 / extent, h * 0.88 / (top - bottom));
    for (const p of projected) {
      p[0] = w / 2 + scale * p[0];
      p[1] = h / 2 - scale * (p[1] - (top + bottom) / 2);
    }
    draw();
  }

  function stop() {
    cancelAnimationFrame(frame);
    frame = null;
    const complete = count === samples;
    trace.textContent = complete ? "Trace" : "Resume";
    status.textContent = complete ? "Full orbit" : "Paused";
  }

  function compute() {
    count = samples;
    stop();
    rho.nextElementSibling.textContent = rho.value;
    wasm.lorenz_reset();
    const r = Number(rho.value);
    orbit = [];
    for (let i = 0; i <= samples; i++) {
      if (i && !wasm.lorenz_step(r)) throw new Error("Lorenz integration failed");
      orbit.push([0, 1, 2].map(axis => wasm.lorenz_coord(axis)));
    }
    project();
  }

  trace.onclick = () => {
    if (frame != null) return stop();
    if (count === samples) count = 0;
    const start = performance.now() - count * 4;
    trace.textContent = "Pause";
    status.textContent = "Tracing";
    function update(now) {
      count = Math.min(samples, Math.max(0, Math.floor((now - start) / 4)));
      draw();
      if (count === samples) stop();
      else frame = requestAnimationFrame(update);
    }
    frame = requestAnimationFrame(update);
  };
  rho.oninput = compute;
  view.oninput = project;
  root.querySelector('[name="reset"]').onclick = () => {
    rho.value = rho.defaultValue;
    view.value = view.defaultValue;
    compute();
  };
  compute();
  new ResizeObserver(() => {
    canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
    canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
    project();
  }).observe(canvas);
}
