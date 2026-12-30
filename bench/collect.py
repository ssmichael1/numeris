# Copyright (c) 2026 Steven Michael
# SPDX-License-Identifier: MIT

"""Export named Criterion baselines as CSV. Preserve the source directory for audit."""

import csv
import json
import statistics
import sys
from pathlib import Path


def collect(root):
    rows = []
    for baseline in ("seq", "par", "adapter"):
        paths = sorted(root.rglob(f"{baseline}/benchmark.json"))
        if not paths:
            raise ValueError(f"Missing {baseline} measurements")
        for path in paths:
            name = json.loads(path.read_text())["full_id"]
            sample = json.loads(path.with_name("sample.json").read_text())
            estimate = json.loads(path.with_name("estimates.json").read_text())[
                "median"
            ]
            times = [
                t / n for t, n in zip(sample["times"], sample["iters"], strict=True)
            ]
            median = statistics.median(times)
            ci = estimate["confidence_interval"]
            if (
                len(times) != 30
                or abs(median - estimate["point_estimate"]) > 1e-8 * median
            ):
                raise ValueError(f"Check samples for {name}")
            if (
                ci["confidence_level"] != 0.95
                or not 0 < ci["lower_bound"] <= median <= ci["upper_bound"]
            ):
                raise ValueError(f"Check confidence interval for {name}")
            rows.append((baseline, name, median, ci["lower_bound"], ci["upper_bound"]))
    return rows


if __name__ == "__main__":
    rows = collect(Path(sys.argv[1]))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["baseline", "benchmark", "median_ns", "low95_ns", "high95_ns"])
    for baseline, name, *values in rows:
        writer.writerow([baseline, name, *(f"{v:.9g}" for v in values)])
