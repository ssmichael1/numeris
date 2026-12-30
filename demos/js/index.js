// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

/** Load the WebAssembly module and mount the demo for the current page. */

// Resolve relative to this module so previews work under a URL prefix too.
const root = document.querySelector("section[data-demo]");
if (root) {
  try {
    const [ui, response] = await Promise.all([
      import(`./${root.dataset.demo}.js`),
      fetch(new URL("../../assets/demos.wasm", import.meta.url)),
    ]);
    if (!response.ok) throw new Error(response.statusText);
    const { instance } = await WebAssembly.instantiate(await response.arrayBuffer());
    ui.mount(root, instance.exports);
    root.querySelector("fieldset").disabled = false;
  } catch (error) {
    console.error("Numeris demo failed to load", error);
    root.querySelector('[role="status"]').textContent = "Could not load demo. Reload to retry.";
  }
}
