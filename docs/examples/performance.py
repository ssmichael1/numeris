# Copyright (c) 2026 Steven Michael
# SPDX-License-Identifier: MIT

"""Generate benchmark tables and plots from the same Criterion snapshot."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIBS = ["Numeris", "nalgebra", "faer"]
SIZES = [50, 100, 200, 500, 1000]
SMALL = {
    "matmul": "Multiply",
    "lu": "LU",
    "cholesky": "Cholesky",
    "qr": "QR",
    "inverse": "Inverse",
    "eigen_symmetric": "Symmetric eigen",
}
PARALLEL = {
    "Gaussian blur, σ = 2 · 512²": "gaussian_blur/512/sigma2",
    "Median, 3×3 · 256²": "median_filter/r1/256",
    "Median, 5×5 · 256²": "median_filter/r2/256",
    "Dilation, radius 3 · 1024²": "dilate/1024",
    "Complex FFT · 512²": "dynfft2/forward/512",
    "Complex FFT · 1024²": "dynfft2/forward/1024",
    "Real FFT · 1024²": "dynrealfft2/forward/1024",
    "Real inverse · 1024²": "dynrealfft2/inverse/1024",
    "Jacobian · 16 variables": "n16_w4",
    "Jacobian · 64 variables": "n64_w4",
    "Jacobian · 256 variables": "n256_w8",
}


def read_data():
    with (ROOT / "bench/results.csv").open() as f:
        data = {}
        for row in csv.DictReader(f):
            key = row["baseline"], row["benchmark"]
            if key in data:
                raise ValueError(f"Duplicate measurement: {key}")
            data[key] = float(row["median_ns"])
        return data


def parallel(data, key):
    if key.startswith("n"):
        return [data["par", f"fd_jacobian/{mode}/{key}"] for mode in ("seq", "par")]
    return [data[mode, key] for mode in ("seq", "par")]


def duration(ns):
    for factor, unit in [(1e6, "ms"), (1e3, "µs"), (1, "ns")]:
        if ns >= factor or factor == 1:
            return f"{ns / factor:.3g} {unit}"


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    return "\n".join(
        [
            line(headers),
            line(["---"] + ["---:"] * (len(headers) - 1)),
            *(line(row) for row in rows),
        ]
    )


def tables(data):
    def compare(cases):
        rows = []
        for key, label in cases:
            libs = LIBS[:2] if key.startswith(("dot_", "inverse_", "schur_")) else LIBS
            cells = [duration(data["seq", f"{key}/{lib.lower()}"]) for lib in libs]
            rows.append([label, *cells, *(["—"] if len(libs) == 2 else [])])
        return table(["Operation", *LIBS], rows)

    fixed = [
        (f"{op}_{n}x{n}", f"{name} {n}×{n}")
        for op, name in SMALL.items()
        for n in (4, 6)
    ]
    fixed += [
        ("eigen_symmetric_3x3", "Symmetric eigen 3×3, repeated"),
        ("schur_6x6", "Real Schur 6×6"),
    ]
    dynamic = [(f"matmul_dyn_{n}x{n}", f"Multiply {n}×{n}") for n in SIZES]
    overview = compare(
        [("qr_4x4", "QR 4×4"), ("inverse_4x4", "Inverse 4×4"), dynamic[0], dynamic[-1]]
    )
    inplace = duration(data["adapter", "nalgebra_64/qr/numeris"])
    native = duration(data["adapter", "nalgebra_64/qr/nalgebra"])
    yield (
        "overview",
        (
            overview + "\n\n"
            f"In a separate test on a 64×64 nalgebra matrix, QR took **{inplace}** with the "
            f"Numeris development adapter and **{native}** with nalgebra. "
            "Numeris reused a coefficient buffer. Both timings exclude input cloning."
        ),
    )
    yield "fixed", compare(fixed)
    yield (
        "dynamic",
        compare(
            dynamic
            + [("lu_dyn_50x50", "LU 50×50"), ("dot_100", "Dot product, length 100")]
        ),
    )
    yield (
        "svd",
        compare(
            [
                (f"svd_{n}x{n}_{case}", f"SVD {n}×{n}, {label}")
                for n in (4, 6)
                for case, label in (("full", "full rank"), ("rank2", "rank two"))
            ]
        ),
    )
    yield (
        "adapter",
        table(
            ["64×64 factorization", "Numeris in place", "nalgebra native"],
            [
                [
                    op,
                    *(
                        duration(data["adapter", f"nalgebra_64/{op.lower()}/{lib}"])
                        for lib in ("numeris", "nalgebra")
                    ),
                ]
                for op in ("Cholesky", "LU", "QR")
            ],
        ),
    )
    yield (
        "storage",
        table(
            ["Matrix", "Borrow a view", "Move both ways", "Copy once"],
            [
                [
                    f"{n}×{n}",
                    *(
                        duration(data["adapter", f"storage_{n}/{mode}"])
                        for mode in ("view", "roundtrip", "copy")
                    ),
                ]
                for n in (64, 512)
            ],
        ),
    )
    rows = []
    for n in (1024, 4096, 65536):
        a, b = [
            data["seq", f"fft_vs_rustfft/{lib}/{n}"] for lib in ("numeris", "rustfft")
        ]
        rows.append([f"{n:,}", duration(a), duration(b), f"{a / b:.2f}×"])
    yield "fft", table(["Samples", "Numeris", "rustfft", "Time ratio"], rows)
    cases = {
        "Fixed complex forward, 1024": "fft_inplace_fixed/f64/1024",
        "Complex forward, 65,536 (f32)": "dynfft_forward/f32/65536",
        "Complex inverse, 65,536": "dynfft_inverse/f64/65536",
        "Bluestein, 1009": "dynfft_bluestein/f64/1009",
        "Bluestein, 4093": "dynfft_bluestein/f64/4093",
        "Real forward, 65,536": "dynrealfft/forward/65536",
        "Real inverse, 65,536": "dynrealfft/inverse/65536",
        "Convolution, 4096 × 512": "fft_convolve/4096x512",
        "Convolution, 10,000 × 1000": "fft_convolve/10000x1000",
    }
    yield (
        "transforms",
        table(
            ["Numeris operation", "Median"],
            [[label, duration(data["seq", key])] for label, key in cases.items()],
        ),
    )
    rows = []
    for label, key in PARALLEL.items():
        seq, par = parallel(data, key)
        rows.append([label, duration(seq), duration(par), f"{seq / par:.2f}×"])
    yield "parallel", table(["Workload", "Sequential", "8 workers", "Speedup"], rows)


def update_tables(write):
    for key, content in tables(read_data()):
        path = ROOT / ("README.md" if key == "overview" else "docs/performance.md")
        text = path.read_text()
        start = f"<!-- bench:{key} -->\n"
        end = "\n<!-- /bench -->"
        before, rest = text.split(start)
        old, after = rest.split(end, 1)
        new = "\n" + content + "\n"
        if old != new:
            if not write:
                raise ValueError(
                    f"Stale {key} table. Run python3 docs/examples/performance.py --write"
                )
            path.write_text(before + start + new + end + after)


def plots(plt, savefig, colors):
    data = read_data()
    palette = [colors[i] for i in (0, 1, 2)]
    ops = list(SMALL)[:4]
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for i, lib in enumerate(LIBS):
        values = [data["seq", f"{op}_6x6/{lib.lower()}"] for op in ops]
        ax.barh(
            [j + (i - 1) * 0.25 for j in range(len(ops))],
            values,
            0.22,
            label=lib,
            color=palette[i],
        )
    ax.set_yticks(range(len(ops)), [SMALL[op] for op in ops])
    ax.invert_yaxis()
    ax.set_xlabel("Median time per 6×6 operation (ns)")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(False, axis="y")
    savefig(fig, "plot_bench_fixed")

    fig, (ax, ratio) = plt.subplots(
        2, 1, figsize=(6.4, 4.9), sharex=True, height_ratios=(2, 1)
    )
    for i, lib in enumerate(LIBS):
        times = [data["seq", f"matmul_dyn_{n}x{n}/{lib.lower()}"] for n in SIZES]
        base = [data["seq", f"matmul_dyn_{n}x{n}/numeris"] for n in SIZES]
        style = {
            "color": palette[i],
            "marker": ["o", "s", "^"][i],
            "linestyle": ["-", "--", ":"][i],
            "label": lib,
        }
        ax.loglog(SIZES, [v / 1e3 for v in times], **style)
        ratio.plot(SIZES, [v / b for v, b in zip(times, base)], **style)
    ax.set_ylabel("Median time (µs)")
    ax.legend(loc="upper left", frameon=False)
    ratio.set_xticks(SIZES, [str(n) for n in SIZES])
    ratio.minorticks_off()
    ratio.set_ylabel("Time / Numeris")
    ratio.set_xlabel("Rows and columns per square matrix")
    savefig(fig, "plot_bench_scaling")

    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    speeds = []
    for key in PARALLEL.values():
        seq, par = parallel(data, key)
        speeds.append(seq / par)
    bars = ax.barh(list(PARALLEL), speeds, color=colors[2], height=0.62)
    ax.bar_label(bars, fmt="%.2f×", padding=4, fontsize=9)
    ax.set_xlim(0, max(1, max(speeds)) * 1.2)
    ax.axvline(1, color="#64748b", linestyle="--")
    ax.invert_yaxis()
    ax.set_xlabel("Sequential time / eight-worker time")
    ax.grid(False, axis="y")
    savefig(fig, "plot_bench_parallel")


if __name__ == "__main__":
    update_tables("--write" in sys.argv)
