// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/** Animate the cart and pendulum and handle user input. */

export function mount(demo, model) {
  const status = demo.querySelector('[role="status"]');
  const run = demo.querySelector("#run");
  const left = demo.querySelector("#push-left");
  const right = demo.querySelector("#push-right");
  const feedback = demo.querySelector("#feedback");
  const angle = demo.querySelector("#angle");
  const position = demo.querySelector("#position");
  const cart = demo.querySelector("#cart");
  const pole = demo.querySelector("#pole");
  const arc = demo.querySelector("#angle-arc");
  let frame = null;
  let balanced = false;
  let last;
  let ticks = 0;

  function draw(x, degrees) {
    cart.setAttribute("transform", `translate(${300 + 180 * x} 188)`);
    pole.setAttribute("transform", `rotate(${degrees})`);
    const a = degrees * Math.PI / 180;
    arc.setAttribute("d", `M0 -95 A95 95 0 0 ${a > 0 ? 1 : 0} ${95 * Math.sin(a)} ${-95 * Math.cos(a)}`);
    angle.textContent = Math.round(degrees * 10) / 10 + "°";
    position.textContent = (Math.round(x * 100) / 100).toFixed(2) + " m";
  }

  function pause(message) {
    cancelAnimationFrame(frame);
    frame = null;
    status.textContent = message;
    run.textContent = "Run";
  }

  function animate(now) {
    // Accumulate fixed steps across display refresh rates. Drop long gaps
    // when a background tab becomes visible again.
    ticks += Math.max(0, Math.min(now - last, 100)) * 240 / 1000;
    last = now;
    const rate = Number(feedback.value);
    while (ticks >= 1) {
      balanced = model.pendulum_step(rate);
      if (balanced) {
        draw(model.pendulum_position(), model.pendulum_angle());
        pause("Balanced");
        run.textContent = "Replay";
        ticks = 0;
        return;
      }
      ticks--;
      const x = model.pendulum_position();
      const degrees = model.pendulum_angle();
      if (Math.abs(x) >= 1.2 || Math.abs(degrees) >= 90) {
        draw(x, degrees);
        pause(Math.abs(x) >= 1.2 ? "Rail limit" : "Pole fell");
        run.disabled = left.disabled = right.disabled = true;
        return;
      }
    }
    draw(model.pendulum_position(), model.pendulum_angle());
    frame = requestAnimationFrame(animate);
  }

  function start() {
    if (frame !== null) return;
    balanced = false;
    run.textContent = "Pause";
    status.textContent = "Running";
    last = performance.now();
    frame = requestAnimationFrame(animate);
  }

  function reset() {
    balanced = false;
    pause("Ready");
    ticks = 0;
    model.pendulum_reset();
    draw(model.pendulum_position(), model.pendulum_angle());
    run.disabled = left.disabled = right.disabled = false;
  }

  run.onclick = () => {
    if (balanced) reset();
    if (frame === null) start();
    else pause("Paused");
  };
  left.onclick = () => { model.pendulum_push(-1); start(); };
  right.onclick = () => { model.pendulum_push(1); start(); };
  demo.querySelector("#reset").onclick = reset;
  reset();
}
