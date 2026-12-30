#!/bin/sh
# Copyright (c) 2026 Steven Michael
# SPDX-License-Identifier: MIT

# Resolve each consumer independently, without the workspace lockfile or bench dependencies.
set -eu
cd "$(dirname "$0")/../.."
minor=${1:?expected a nalgebra minor such as 0.34}
feature=${2:-nalgebra-${minor%.*}${minor#*.}}
dir="target/downstream/$feature"
mkdir -p "$dir"
cat > "$dir/Cargo.toml" <<MANIFEST
[workspace]

[package]
name = "consumer"
version = "0.1.0"
edition = "2021"

[[bin]]
name = "consumer"
path = "../../../tests/downstream/consumer.rs"

[dependencies]
approx = "0.5"
numeris = { path = "../../..", features = ["$feature", "approx"] }
nalgebra = { version = "$minor", default-features = false, features = ["std"] }
MANIFEST
cargo run --manifest-path "$dir/Cargo.toml" --target-dir target/downstream/build
