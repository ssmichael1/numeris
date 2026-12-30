// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/**
 * Orthographic projection of a sampled surface. Paint back to front so the
 * nearer ridges obscure the grid behind them, including on high-DPI displays.
 */

const surface = document.querySelector("canvas.surface");
if (surface) {
  const draw = () => {
    const ctx = surface.getContext("2d");
    const scale = surface.clientWidth * window.devicePixelRatio / 600;
    if (!scale) return;
    surface.width = Math.round(600 * scale);
    surface.height = Math.round(380 * scale);
    ctx.scale(scale, scale);
    const dark = document.body.dataset.mdColorScheme === "slate";
    const ink = ctx.createLinearGradient(40, 100, 540, 280);
    ink.addColorStop(0, dark ? "#a5b4fc" : "#4338ca");
    ink.addColorStop(.44, dark ? "#60a5fa" : "#2563eb");
    ink.addColorStop(1, dark ? "#2dd4bf" : "#008d83");
    const point = (x, y) => {
      const peak = (u, v) => Math.exp(-3.8 * ((x-u)**2 + (y-v)**2));
      const z = 1.2*peak(-.32,-.2) + .82*peak(.62,.22) - .68*peak(-.15,.55);
      return [300 + 153*x - 124*y, 209 + 62*x + 70*y - 123*z];
    };
    ctx.lineWidth = 1.1;
    ctx.lineJoin = "round";
    ctx.strokeStyle = ink;
    ctx.fillStyle = dark ? "#14233b" : "#eef6ff";
    const n = 40;
    for (let j = 0; j < n; j++) {
      const y = 2*j/n - 1;
      const strip = new Path2D();
      const ribs = new Path2D();
      for (let i = 0; i <= n; i++) {
        const x = 2*i/n - 1;
        strip.lineTo(...point(x, y));
        ribs.moveTo(...point(x, y));
        ribs.lineTo(...point(x, y + 2/n));
      }
      for (let i = n; i >= 0; i--) strip.lineTo(...point(2*i/n-1, y + 2/n));
      strip.closePath();
      ctx.fill(strip);
      ctx.stroke(strip);
      ctx.stroke(ribs);
    }
  };
  new ResizeObserver(draw).observe(surface);
  new MutationObserver(draw).observe(document.body, {attributes: true, attributeFilter: ["data-md-color-scheme"]});
}
