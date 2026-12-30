// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/** Plot target motion, noisy measurements and Kalman estimates. */

export function mount(root, wasm) {
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const [noise, acceleration] = root.querySelectorAll("input");
  const [sensorLabel, accelLabel] = root.querySelectorAll("output");
  const [resample, reset] = root.querySelectorAll("button");
  const status = root.querySelector('[role="status"]');
  let seed = 42;
  let data;

  function update() {
    sensorLabel.value = Number(noise.value).toFixed(1) + " m";
    accelLabel.value = Number(acceleration.value).toFixed(1) + " m/s²";
    const count = wasm.kalman_track(+noise.value, +acceleration.value, seed);
    data = Array.from({length: count}, (_, i) =>
      [0, 1, 2, 3].map(j => wasm.kalman_sample(i, j)));
    const rmse = j => Math.sqrt(data.reduce((sum, row) =>
      sum + (row[j] - row[0]) ** 2, 0) / count).toFixed(2);
    status.textContent = "RMSE · sensor " + rmse(1) + " m · filtered " + rmse(2) + " m";
    draw();
  }

  function draw() {
    const width = canvas.clientWidth;
    if (!width) return;
    const height = Math.max(290, Math.round(width * 0.48));
    const ratio = window.devicePixelRatio;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.height = height + "px";
    ctx.scale(ratio, ratio);
    const span = Math.max(6, 2 * Math.ceil(Math.max(...data.map(
      ([, z, p, s]) => Math.max(Math.abs(z), Math.abs(p) + 2 * s))) / 2));
    const x = i => 39 + i * (width - 62) / (data.length - 1);
    const y = p => 47 + (1 - p / span) * (height - 84) / 2;
    ctx.font = "13px system-ui";
    ctx.fillStyle = "#bdd5f0";
    ctx.strokeStyle = "#324967";
    ctx.textAlign = "right";
    ctx.beginPath();
    for (let j = -2; j <= 2; j++) {
      const p = j * span / 2;
      ctx.fillText(p + (j === 2 ? " m" : ""), 32, y(p) + 4);
      ctx.moveTo(x(0), y(p));
      ctx.lineTo(x(data.length - 1), y(p));
    }
    ctx.textAlign = "center";
    for (let t = 0; t <= 20; t += 5) {
      ctx.fillText(t + " s", x(t * 10), height - 13);
      ctx.moveTo(x(t * 10), y(-span));
      ctx.lineTo(x(t * 10), y(span));
    }
    ctx.stroke();
    ["Actual", "Sensor", "Filtered"].forEach((name, i) => {
      ctx.fillStyle = ["#fff", "#ffbc66", "#5eead4"][i];
      ctx.fillText(["┄ ", "● ", "━ "][i] + name, (i + 0.5) * width / 3, 23);
    });

    ctx.beginPath();
    data.forEach(([, , p, s], i) => ctx.lineTo(x(i), y(p + 2 * s)));
    for (let i = data.length - 1; i >= 0; i--) {
      ctx.lineTo(x(i), y(data[i][2] - 2 * data[i][3]));
    }
    ctx.fillStyle = "#5eead42b";
    ctx.fill();
    ctx.fillStyle = "#ffbc66c0";
    data.forEach(([, z], i) => {
      ctx.beginPath();
      ctx.arc(x(i), y(z), 2, 0, 2 * Math.PI);
      ctx.fill();
    });
    for (const j of [0, 2]) {
      ctx.strokeStyle = j ? "#5eead4" : "#fff";
      ctx.setLineDash(j ? [] : [5, 4]);
      ctx.lineWidth = j ? 2.5 : 1.8;
      ctx.beginPath();
      data.forEach((row, i) => ctx.lineTo(x(i), y(row[j])));
      ctx.stroke();
    }
  }

  noise.oninput = acceleration.oninput = update;
  resample.onclick = () => { seed += 7919; update(); };
  reset.onclick = () => {
    seed = 42;
    noise.value = 1;
    acceleration.value = 3;
    update();
  };
  update();
  new ResizeObserver(draw).observe(root);
}
