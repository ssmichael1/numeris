// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/** Compare noise removal filters on a grayscale image. */

export function mount(root, wasm) {
  const [noise, radius] = root.querySelectorAll("input");
  const [amount, size] = root.querySelectorAll("output");
  const filter = root.querySelector("select");
  const contexts = [...root.querySelectorAll("canvas")].map(canvas => canvas.getContext("2d"));
  const frame = new ImageData(256, 256);
  const count = frame.width * frame.height;
  root.querySelector('[role="status"]').textContent = "256 × 256 px";

  function draw() {
    const mode = filter.selectedIndex;
    amount.textContent = noise.value + "%";
    size.textContent = radius.value + " px";
    root.querySelector("#size-label").textContent = mode === 0 ? "Radius" : "Blur σ";
    root.querySelector("#filter-name").textContent = filter.options[mode].text;
    const ptr = wasm.image_render(mode, noise.valueAsNumber, radius.valueAsNumber);
    const pixels = new Uint8Array(wasm.memory.buffer, ptr, 2 * count);
    contexts.forEach((ctx, plane) => {
      for (let i = 0; i < count; i++) {
        const t = pixels[plane * count + i] / 255;
        frame.data[i * 4] = 8 + 244 * t * t;
        frame.data[i * 4 + 1] = 24 + 231 * t;
        frame.data[i * 4 + 2] = 49 + 206 * Math.sqrt(t);
        frame.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(frame, 0, 0);
    });
  }

  root.querySelector("fieldset").oninput = draw;
  root.querySelector("button").onclick = () => {
    filter.selectedIndex = 0;
    noise.value = noise.defaultValue;
    radius.value = radius.defaultValue;
    draw();
  };
  draw();
}
