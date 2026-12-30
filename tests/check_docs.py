# Copyright (c) 2026 Steven Michael
# SPDX-License-Identifier: MIT

"""Check site output, links, tables and Rust examples.

Run after mkdocs build --strict. Requires Python 3.11+ and thumbv7em-none-eabi."""

import json
import re
import subprocess
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARGO = tomllib.loads((ROOT / "Cargo.toml").read_text())
README = (ROOT / "README.md").read_text()
SITE = "https://numeris-rs.dev/"


def check_build_outputs():
    # Check the generated assets and the Rust source offered for download.
    site = ROOT / "site"
    assets = ["assets/demos.wasm", "stylesheets/demos.css", "javascripts/demos/index.js"]
    for page in (ROOT / "docs/demos").glob("*.md"):
        if page.stem != "index":
            assets.append(f"demos/{page.stem}/index.html")
            assets.append(f"assets/demos/{page.stem}.svg")
            assets.append(f"javascripts/demos/{page.stem}.js")
            source = ROOT / "demos/src" / f"{page.stem}.rs"
            published = site / "assets/demos" / source.name
            if published.read_bytes() != source.read_bytes():
                raise ValueError(f"Demo source does not match the build: {published}")
    for asset in assets:
        if not (site / asset).is_file():
            raise ValueError(f"Missing demo asset: {asset}")


def check_tables():
    expected = set(CARGO["features"]) - {"default"}
    tables = []
    for file in ("README.md", "docs/getting-started.md"):
        section = (ROOT / file).read_text().split("## Cargo features\n")[1]
        rows = [
            line
            for line in section.split("\n## ")[0].splitlines()
            if line.startswith("| `")
        ]
        names = [
            name for row in rows for name in re.findall(r"`([^`]+)`", row.split("|")[1])
        ]
        if set(names) != expected:
            raise ValueError(
                f"{file}: missing {expected - set(names)}, extra {set(names) - expected}"
            )
        if len(names) != len(expected):
            raise ValueError(f"{file}: duplicate feature in table")
        tables.append(rows)
    if tables[0] != tables[1]:
        raise ValueError("README and Getting Started feature descriptions disagree")


def check_links():
    # MkDocs validates Markdown links within docs/. Check the README against its output.
    for url in re.findall(r"\]\(([^)]+)\)", README):
        if url.startswith(SITE):
            page, _, anchor = url.removeprefix(SITE).partition("#")
            html = (ROOT / "site" / page / "index.html").read_text()
            if anchor and f'id="{anchor}"' not in html:
                raise ValueError(f"Missing README anchor: {url}")
        elif "://" not in url and not (ROOT / url).exists():
            raise ValueError(f"Missing README file: {url}")


def examples():
    # A TOML block configures the Rust examples that follow it on that page.
    for file in (
        "README.md",
        "docs/index.md",
        "docs/getting-started.md",
        "docs/nalgebra.md",
        "docs/quaternion.md",
        "docs/no-std.md",
    ):
        text = (ROOT / file).read_text()
        deps = {"numeris": CARGO["package"]["version"]}
        for block in re.finditer(
            r"^```(rust|toml)\n(.*?)^```$", text, re.MULTILINE | re.DOTALL
        ):
            lang, code = block.groups()
            line = text.count("\n", 0, block.start()) + 1
            if lang == "toml":
                data = tomllib.loads(code)
                deps = data.get("dependencies", data)
                spec = deps["numeris"]
                version = spec if isinstance(spec, str) else spec["version"]
                if version.split(".")[:2] != CARGO["package"]["version"].split(".")[:2]:
                    raise ValueError(
                        f"{file}:{line}: outdated Numeris version {version}"
                    )
            else:
                yield file, line, deps, code


def check_examples(directory):
    groups = defaultdict(list)
    for file, line, deps, code in examples():
        spec = deps["numeris"]
        options = spec if isinstance(spec, dict) else {}
        dependency = f"numeris = {{ path = {json.dumps(str(ROOT))}"
        dependency += f", features = {json.dumps(options.get('features', []))}"
        if not options.get("default-features", True):
            dependency += ", default-features = false"
        dependency += " }\n"
        if "nalgebra" in deps:
            dependency += f'nalgebra = "{deps["nalgebra"]}"\n'
        embedded = code.startswith("#![no_std]")
        groups[dependency, embedded].append((file, line, code))

    if not groups:
        raise ValueError("No documentation examples found")

    for index, ((dependency, embedded), snippets) in enumerate(groups.items()):
        project = directory / str(index)
        project.mkdir()
        (project / "Cargo.toml").write_text(
            '[package]\nname = "guide"\nversion = "0.0.0"\nedition = "2021"\n'
            '[lib]\npath = "lib.rs"\n[dependencies]\n' + dependency
        )
        source = []
        for file, line, code in snippets:
            print(f"Checking {file}:{line}", flush=True)
            if embedded:
                source.append(code.removeprefix("#![no_std]"))
            else:
                source.append(
                    f"//! {file}:{line}\n//! ```rust\n"
                    + "".join(f"//! {s}\n" for s in code.splitlines())
                    + "//! ```\n"
                )
        command = (
            ["check", "--target", "thumbv7em-none-eabi"]
            if embedded
            else ["test", "--doc"]
        )
        (project / "lib.rs").write_text(
            ("#![no_std]\n" if embedded else "") + "".join(source)
        )
        subprocess.run(
            ["cargo", *command, "--target-dir", directory / "target"],
            cwd=project,
            check=True,
        )


if __name__ == "__main__":
    check_build_outputs()
    check_tables()
    check_links()
    with tempfile.TemporaryDirectory() as tmp:
        check_examples(Path(tmp))
