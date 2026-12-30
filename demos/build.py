# Copyright (c) 2026 Steven Michael
# SPDX-License-Identifier: MIT

"""Build the WebAssembly demos and expose their assets to MkDocs."""

import subprocess
from pathlib import Path

from mkdocs.structure.files import File


def on_files(files, config):
    demo = Path(__file__).resolve().parent
    target = demo.parent / "target"
    subprocess.run(
        [
            "cargo", "build", "-p", "numeris-demos", "--profile", "demo",
            "--target", "wasm32-unknown-unknown", "--target-dir", target,
        ],
        cwd=demo,
        check=True,
    )
    wasm = target / "wasm32-unknown-unknown" / "demo" / "numeris_demos.wasm"
    assets = {"assets/demos.wasm": wasm, "stylesheets/demos.css": demo / "demos.css"}
    # Publish the Rust source from the same checkout as the WebAssembly binary.
    for page in (demo.parent / "docs/demos").glob("*.md"):
        if page.stem != "index":
            assets[f"assets/demos/{page.stem}.rs"] = demo / "src" / f"{page.stem}.rs"
    for script in (demo / "js").glob("*.js"):
        assets[f"javascripts/demos/{script.name}"] = script
    for url, path in assets.items():
        files.append(File.generated(config, url, abs_src_path=str(path)))
