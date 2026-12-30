<!--
Copyright (c) 2026 Steven Michael
SPDX-License-Identifier: MIT
-->

# Working on Numeris

Follow this convention when creating or updating source and documentation files.

## File headers

Start each hand-written file that supports comments with these two lines
in the language’s comment syntax, followed by a blank line.

```rust
// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT
```

Run `python3 tests/check_headers.py --include-untracked` from the repository
root before staging new files. CI checks every tracked file on pull requests
and pushes to main. Add rules for new formats and list generated exceptions
in `tests/check_headers.py`. Review descriptions and citations for accuracy
when reviewing the code.

Keep executable shebangs and YAML front matter first. Preserve third-party
notices and coefficient provenance. Leave generated files, CSV, SVG, CNAME
and the license text unchanged.

- Start Rust modules, tests, benchmarks and examples with a short `//!`
  purpose statement after the notice. Use `//` for `include!` fragments.
  Explain the algorithm, storage, allocation or stability constraints where
  useful. Put runnable commands under `# Usage` and sources under
  `# References`, with DOI links when available.
- Use a Python module docstring, shell or configuration comments, a
  JavaScript `/** ... */` description or a CSS block comment for the purpose.
- Use an HTML comment for the Markdown notice. Open the page with a
  descriptive H1 and a short introduction.
- Omit paths, author fields, revision dates and version banners.
