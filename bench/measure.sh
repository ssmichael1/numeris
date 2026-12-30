#!/bin/sh
# Copyright (c) 2026 Steven Michael
# SPDX-License-Identifier: MIT

# Collect Criterion baselines for the performance guide.

# Run from the repository root. Use a fresh output directory for each campaign.
set -eu
export CRITERION_HOME=${1:?usage: sh bench/measure.sh /absolute/path/to/new-results}
case "$CRITERION_HOME" in
    /*) mkdir -p "$(dirname "$CRITERION_HOME")" && mkdir "$CRITERION_HOME" ;;
    *) echo "Use an absolute path" >&2; exit 1 ;;
esac
export RUSTFLAGS=""
measure() {
    target=$1
    baseline=$2
    shift 2
    cargo bench -p numeris-bench --bench "$target" "$@" \
        --warm-up-time 0.25 --measurement-time 1 --sample-size 30 \
        --nresamples 10000 --noplot --save-baseline "$baseline"
}
export RAYON_NUM_THREADS=1
for target in comparison fft convolve rank morphology; do
    measure "$target" seq --no-default-features --
done
export RAYON_NUM_THREADS=8
measure fft par -- '^dyn(real)?fft2/'
for target in convolve rank morphology fd_jacobian; do
    measure "$target" par --
done
export RAYON_NUM_THREADS=1
measure interop adapter --no-default-features --features numeris/nalgebra-034 --
