# Copyright (c) 2026 Steven Michael
# SPDX-License-Identifier: MIT

"""Regression tests for file headers and Git file discovery."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from check_headers import COPYRIGHT, SPDX, check

RUST = f"// {COPYRIGHT}\n// {SPDX}\n\n"
HASH = f"# {COPYRIGHT}\n# {SPDX}\n\n"
MARKDOWN = f"<!--\n{COPYRIGHT}\n{SPDX}\n-->\n\n"


class HeaderTests(unittest.TestCase):
    def test_notice_order_spacing_and_purpose(self):
        for text in (
            "//! Purpose.",
            RUST.replace("MIT", "Apache-2.0") + "//! Purpose.",
            RUST.replace("2026", "2025") + "//! Purpose.",
            RUST[:-1] + "//! Purpose.",
            RUST + "use crate::Matrix;",
            RUST + "// Purpose.",
            "#![no_std]\n" + RUST + "//! Purpose.",
        ):
            with self.subTest(text=text):
                self.assertIsNotNone(check(Path("src/new.rs"), text))
        self.assertIsNone(check(Path("src/nalgebra_interop.rs"), RUST + "// Conversions."))

    def test_shebang_and_front_matter(self):
        script = '#!/usr/bin/env python3\n' + HASH + '"""Generate plots."""'
        self.assertIsNone(check(Path("plots.py"), script))
        page = "---\nhide: [toc]\n---\n\n" + MARKDOWN + "# FFT\n\nCompute a spectrum."
        self.assertIsNone(check(Path("docs/fft.md"), page))
        self.assertIsNotNone(check(Path("docs/fft.md"), MARKDOWN + "# FFT\n"))
        self.assertIsNotNone(check(Path("docs/fft.md"), "---\n" + MARKDOWN))

    def test_usage_and_references_belong_to_the_header(self):
        path = Path("bench/benches/example.rs")
        intro = RUST + "//! Measure FFT throughput.\n"
        self.assertIsNotNone(check(path, intro + "\nfn main() {}\n//! # Usage"))
        intro += "//! # Usage\n//! cargo bench\n"
        citation = "//! <https://doi.org/10.1090/S0025-5718-1965-0178586-1>"
        self.assertIsNotNone(check(path, intro + citation))
        self.assertIsNone(check(path, intro + "//! # References\n" + citation))

    def test_git_discovery_and_exemptions(self):
        script = Path(__file__).resolve().with_name("check_headers.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def run(*args):
                return subprocess.run(args, cwd=root, capture_output=True, text=True)

            run("git", "init", "-q").check_returncode()
            for name in ("LICENSE", "plot.svg", "data.csv"):
                (root / name).write_text("exempt")
            run("git", "add", ".").check_returncode()
            source = root / "new file.rs"
            source.write_text("fn main() {}")
            run(sys.executable, script).check_returncode()
            result = run(sys.executable, script, "--include-untracked")
            self.assertEqual(result.returncode, 1)
            self.assertIn(source.name, result.stderr)
            run("git", "add", source.name).check_returncode()
            self.assertEqual(run(sys.executable, script).returncode, 1)
            source.write_text(RUST + "//! Example program.\n\nfn main() {}")
            run(sys.executable, script).check_returncode()
