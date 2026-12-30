# Copyright (c) 2026 Steven Michael
# SPDX-License-Identifier: MIT

"""Check Numeris file headers from the repository root using only Python and Git."""

import argparse
import ast
import os
from pathlib import Path
import re
import subprocess
import sys

COPYRIGHT = "Copyright (c) 2026 Steven Michael"
SPDX = "SPDX-License-Identifier: MIT"

# Add generated files by path so an unrelated source file cannot opt itself out.
EXEMPT = {"LICENSE", "docs/CNAME", "Cargo.lock"}
# These files can be expanded with include!, which rejects inner doc comments.
INCLUDE_FRAGMENTS = {"src/nalgebra_interop.rs", "tests/downstream/consumer.rs"}
HASH_FILES = {".gitignore", ".git-blame-ignore-revs", ".githooks/pre-commit", "docs/requirements.txt"}


def check(path, text):
    """Return the first header problem, or None for a valid header."""
    ext = path.suffix.lower()
    name = path.as_posix()
    if text.startswith(("#!/", "#! /")):
        text = text.partition("\n")[2]
    if ext == ".md" and text.startswith("---\n"):
        _, end, text = text[3:].partition("\n---\n")
        if not end:
            return "unterminated YAML front matter"
        text = text.lstrip("\n")
    elif ext in {".yaml", ".yml"}:
        text = text.removeprefix("---\n")

    if ext == ".md":
        notice = f"<!--\n{COPYRIGHT}\n{SPDX}\n-->"
        purpose = r"(?:<div [^>]+>\n)*\n*# [^\s#][^\n]*\n\n[^\s#]"
    elif ext == ".css":
        notice = f"/* {COPYRIGHT} */\n/* {SPDX} */"
        purpose = r"/\*\s*[^\s*/]"
    elif ext in {".rs", ".js", ".mjs", ".ts"}:
        notice = f"// {COPYRIGHT}\n// {SPDX}"
        if ext == ".rs":
            purpose = r"//!? \S" if name in INCLUDE_FRAGMENTS else r"//! \S"
        else:
            purpose = r"/\*\*\s*(?:\* )?[^\s*/]"
    elif name in HASH_FILES or ext in {".py", ".sh", ".toml", ".yml", ".yaml"}:
        notice = f"# {COPYRIGHT}\n# {SPDX}"
        purpose = r"# \S"
    else:
        return "unknown format, add a header rule or explicit exemption in tests/check_headers.py"

    if not text.startswith(notice + "\n\n"):
        return f"expected this notice followed by a blank line:\n{notice}"
    body = text.removeprefix(notice + "\n\n")
    if ext == ".py":
        try:
            doc = ast.get_docstring(ast.parse(body))
        except SyntaxError as exc:
            return f"cannot parse Python module: {exc}"
        if not doc or not doc.strip():
            return "expected a Python module docstring after the notice"
        return None
    if not re.match(purpose, body):
        return "expected a purpose statement after the notice (see AGENTS.md)"
    if ext == ".rs":
        docs = set()
        for line in body.splitlines():
            if not line.startswith("//!"):
                break
            if "doi.org/" in line and "//! # References" not in docs:
                return "put DOI citations under # References in the Rust file header"
            docs.add(line)
        if path.parent.as_posix() in {"examples", "bench/benches"} and "//! # Usage" not in docs:
            return "add a # Usage section to the Rust file header"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-untracked", action="store_true", help="also check new local files")
    args = parser.parse_args()
    command = ["git", "ls-files", "-z", "--cached"]
    if args.include_untracked:
        command.extend(["--others", "--exclude-standard"])
    checked = errors = 0
    for filename in subprocess.check_output(command).split(b"\0"):
        if not filename:
            continue
        path = Path(os.fsdecode(filename))
        if path.as_posix() in EXEMPT or path.suffix.lower() in {".csv", ".svg"}:
            continue
        if path.is_symlink() or not path.is_file():
            continue
        checked += 1
        try:
            error = check(path, path.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            error = "expected UTF-8 text, review exemptions for binary assets"
        if error:
            print(f"{path}: {error}", file=sys.stderr)
            errors += 1
    print(f"Checked {checked} file headers, {errors} errors.")
    return int(errors != 0)


if __name__ == "__main__":
    sys.exit(main())
