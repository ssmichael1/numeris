// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/** Render the satellite as its orientation changes. */

// Rectangular faces in satellite coordinates. The face order around each box
// gives outward normals, so the renderer can cull the hidden sides.
function satellite() {
  const faces = [];
  function box(center, size, color, cells = false) {
    for (let axis = 0; axis < 3; axis++) {
      for (const sign of [-1, 1]) {
        const a = (axis + 1) % 3, b = (axis + 2) % 3;
        const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => {
          const p = center.slice();
          p[axis] += sign * size[axis] / 2;
          p[a] += u * size[a] / 2;
          p[b] += v * size[b] / 2;
          return p;
        });
        faces.push({ corners, axis, sign, color, cells: cells && axis === 1 });
      }
    }
  }
  box([0, 0, 0], [1.3, 1, 1.3], [206, 223, 244]);
  box([0, 0, 0.68], [1.36, 1.06, 0.19], [255, 182, 64]);
  box([0, 0, -0.68], [1.36, 1.06, 0.19], [255, 182, 64]);
  box([0, -0.58, 0], [0.75, 0.16, 0.75], [51, 75, 108]);
  box([0, -0.67, 0], [0.5, 0.05, 0.5], [94, 234, 212]);
  box([0, 0, 0.99], [0.09, 0.09, 0.44], [208, 230, 249]);
  box([0, 0, 1.23], [0.18, 0.18, 0.12], [255, 188, 102]);
  for (const s of [-1, 1]) {
    box([s * 0.9, 0, 0], [0.5, 0.13, 0.13], [215, 233, 247]);
    box([s * 2.35, 0, 0], [2.4, 0.09, 1.4], [62, 127, 224], true);
  }
  return faces;
}

export function mount(root, wasm) {
  const status = root.querySelector('[role="status"]');
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const controls = Array.from(root.querySelectorAll("input"));
  const slew = root.querySelector(".primary");
  const components = root.querySelectorAll(".quaternion b");
  const faces = satellite();
  let frame, fraction = 1, verticalSpan;

  function draw() {
    const angle = wasm.attitude_pose(...controls.map(input => Number(input.value)), fraction);
    components.forEach((value, i) => {
      const component = wasm.attitude_component(i);
      value.textContent = (Math.abs(component) < 0.00005 ? 0 : component).toFixed(4);
    });
    const w = canvas.width, h = canvas.height;
    if (!w || !h || !canvas.clientWidth) return;
    const px = w / canvas.clientWidth;
    // Camera looks along +Y, with elevation above the XY plane.
    const axes = [0, 1, 2].map(i => {
      const [x, y, z] = [0, 1, 2].map(row => wasm.attitude_rotation(row, i));
      return [x, -0.28 * y - 0.96 * z, 0.28 * z - 0.96 * y];
    });
    const scale = Math.min(w * 0.11, h * 0.43 / verticalSpan);
    const project = v => [0, 1, 2].map(i => axes.reduce((sum, axis, j) => sum + axis[i] * v[j], 0));
    const visible = faces.filter(face => face.sign * axes[face.axis][2] > 0).map(face => {
      const points = face.corners.map(project);
      const depth = points.reduce((sum, p) => sum + p[2], 0);
      return { ...face, points, depth };
    });
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#6084a7";
    for (let i = 1; i <= 85; i++) {
      ctx.fillRect((i * 0.618 % 1) * w, (i * i * 0.414 % 1) * h, px, px);
    }
    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.scale(scale, scale);
    ctx.lineWidth = px / scale;
    ctx.lineJoin = "round";
    for (const face of visible.sort((a, b) => a.depth - b.depth)) {
      const { points, color, cells, axis, sign } = face;
      const normal = axes[axis];
      const light = 0.68 + 0.32 * sign * (0.65 * normal[2] - 0.72 * normal[1] - 0.24 * normal[0]);
      ctx.fillStyle = "rgb(" + color.map(c => Math.round(c * light)).join(",") + ")";
      ctx.strokeStyle = cells ? "#afe0ff" : "#1c3551";
      ctx.beginPath();
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      if (!cells) continue;
      ctx.beginPath();
      for (const [edge, n] of [[1, 4], [3, 8]]) {
        for (let k = 1; k < n; k++) {
          const d = points[edge].map((v, i) => (v - points[0][i]) * k / n);
          ctx.moveTo(points[0][0] + d[0], points[0][1] + d[1]);
          ctx.lineTo(points[4 - edge][0] + d[0], points[4 - edge][1] + d[1]);
        }
      }
      ctx.strokeStyle = "#a1d5ff99";
      ctx.stroke();
    }
    ctx.restore();

    ctx.font = `${13 * px}px monospace`;
    ctx.fillStyle = "#bdd5f0";
    ctx.fillText("Rotation " + angle.toFixed(1) + "°", 16 * px, 24 * px);
    ctx.save();
    const r = Math.min(0.12 * h, 40 * px);
    ctx.translate(r + 20 * px, h - r - 20 * px);
    ctx.lineWidth = 2 * px;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    axes.forEach(([x, y], i) => {
      ctx.strokeStyle = ctx.fillStyle = ["#ffbc66", "#5eead4", "#80bbff"][i];
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(r * x, r * y);
      ctx.stroke();
      ctx.fillText("XYZ"[i], (r + 10 * px) * x, (r + 10 * px) * y);
    });
    ctx.restore();
  }

  function stop() {
    cancelAnimationFrame(frame);
    frame = null;
    status.textContent = fraction === 1 ? "At target" : "Paused";
    slew.textContent = fraction === 1 ? "Slew" : "Resume";
  }

  function setTarget() {
    for (const input of controls) input.nextElementSibling.textContent = input.value + "°";
    // Keep the camera fixed throughout a slew. Estimate the largest vertical
    // panel extent along the arc, including the width of the solar arrays.
    const target = controls.map(input => Number(input.value));
    verticalSpan = 0;
    for (let i = 0; i <= 32; i++) {
      wasm.attitude_pose(...target, i / 32);
      const vertical = 0.28 * wasm.attitude_rotation(1, 0) + 0.96 * wasm.attitude_rotation(2, 0);
      verticalSpan = Math.max(verticalSpan, 3.55 * Math.abs(vertical) + 0.75);
    }
    fraction = 1;
    stop();
    draw();
  }

  slew.onclick = () => {
    if (frame != null) return stop();
    if (fraction === 1) fraction = 0;
    const start = performance.now() - fraction * 3500;
    status.textContent = "Slewing";
    slew.textContent = "Pause";
    function update(now) {
      fraction = Math.max(0, Math.min(1, (now - start) / 3500));
      draw();
      if (fraction === 1) stop();
      else frame = requestAnimationFrame(update);
    }
    frame = requestAnimationFrame(update);
  };
  root.querySelector('[name="quarter-turn"]').onclick = () => {
    for (const input of controls) input.value = input.name === "yaw" ? 90 : 0;
    setTarget();
  };
  root.querySelector('[name="reset"]').onclick = () => {
    for (const input of controls) input.value = input.defaultValue;
    setTarget();
  };
  for (const input of controls) input.oninput = setTarget;
  setTarget();
  new ResizeObserver(() => {
    canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
    canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
    draw();
  }).observe(canvas);
}
