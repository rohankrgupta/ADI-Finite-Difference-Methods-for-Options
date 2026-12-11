"""Make the figures and the table of Section 6 of the report from the benchmark results.

Reads docs/benchmarks/results_hardware.csv (48 problems: the C++ port on the i7-13700KF and the CUDA port on
the RTX 3070 Ti and the A100, milliseconds per schedule row) and docs/benchmarks/gpu_step_1601x801.csv (the
kernel times of one GPU step, from Nsight Systems). Writes into report/figures/:
    cpu_scaling.pdf      C++ speedup over 1 thread against grid size (Douglas, American); left panel
    gpu_time.pdf         time per step against grid size: best CPU setting and both GPUs; right panel
    gpu_step.pdf         where one GPU step goes (Douglas, American, 1601 x 801, RTX 3070 Ti)
    table_speedups.tex   speedups per grid, median and range over the 8 problems (4 schemes x 2 option types)

Usage (from the repository root):
    uv run --no-project --with-requirements requirements.txt -- python report/make_figures.py
    ... python report/make_figures.py --results path/to/results_hardware.csv

Project: ADI finite-difference methods for American options under Heston
         Math/CS 714, UW–Madison, Fall 2026
Author:  Ganesh Arivoli <arivoli@wisc.edu>
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "docs" / "benchmarks" / "results_hardware.csv"
STEP = REPO_ROOT / "docs" / "benchmarks" / "gpu_step_1601x801.csv"
OUT = REPO_ROOT / "report" / "figures"

GRIDS = ["101x51", "201x101", "401x201", "801x401", "1601x801", "3201x1601"]
SCHEME, OPTION = "Douglas", "American"  # the problem of the two line figures, as in the talk

# The C++ port keeps 15 float64 arrays per node in an American Douglas run: 7 for the operators (three diagonals
# each of A1 and A2, and the mixed-derivative coefficient), 6 work arrays (U, A0U, A1U, A2U, R, Y1), lambda and the
# payoff. Above L3_BYTES of them, a pass no longer finds its data in the i7-13700KF's L3 cache.
BYTES_PER_NODE = 15 * 8
L3_BYTES = 30 * 2**20

INK, INK_2, RULE, SHADE = "#0b0b0b", "#52514e", "#d9d8d4", "#f1f0ed"  # text and axes, as in scripts/bench_gpu.py
# The talk's colours (talk/deckstyle.py): grey for the CPU, blue and amber for the GPUs; blue for the node passes,
# greens for the two solves, amber for the American update.
GREY, BLUE, AMBER, GREEN, LIGHT_GREEN = "#53657d", "#315ac6", "#b4651e", "#167564", "#7cc2b0"
# Thread counts are ordered, so one hue from light to dark; the pinned run is the 8-thread colour, dashed.
THREADS = [
    ("8", "8 threads", "#7f90a8", "-", "o"),
    ("8p", "8 threads, pinned", "#7f90a8", (0, (3, 2)), "s"),
    ("16", "16 threads", "#53657d", "-", "^"),
    ("24", "24 threads", "#263241", "-", "D"),
]
# Each pass of the step: colour, text colour inside the bar, short label (the caption spells out "IT").
PASSES = {
    "explicit stage": (BLUE, "white", "explicit stage"),
    "solve along s": (GREEN, "white", "solve along s"),
    "solve along v": (LIGHT_GREEN, INK, "solve along v"),
    "Ikonen-Toivanen update": (AMBER, "white", "IT update"),
}

PANEL = (3.15, 2.5)  # inches: the two line figures sit side by side in the report, each half the text width

plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.labelcolor": INK,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,  # embed TrueType, so the text stays text in the PDF
    }
)


def nodes(grid: str) -> int:
    m, n = (int(k) for k in grid.split("x"))
    return m * n


def grid_label(grid: str) -> str:
    """Two lines, so six grids fit under a half-width panel."""
    m, n = grid.split("x")
    return f"{m}\n×{n}"


def pick(rows: list[dict], grid: str) -> dict:
    return next(r for r in rows if r["grid"] == grid and r["scheme"] == SCHEME and r["option"] == OPTION)


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=INK_2, labelsize=6.5)
    ax.grid(True, color=RULE, linewidth=0.5)
    ax.set_axisbelow(True)


def grid_axis(ax) -> None:
    """Grid sizes on a log axis, one labelled tick per grid."""
    x = [nodes(g) for g in GRIDS]
    ax.set_xscale("log")
    ax.set_xlim(x[0] / 1.6, x[-1] * 1.6)
    ax.xaxis.set_major_locator(FixedLocator(x))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: grid_label(GRIDS[x.index(round(v))])))
    ax.set_xlabel("grid (nodes along s × along v)")


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, metadata={"CreationDate": None})  # no date, so an unchanged figure is an unchanged file
    plt.close(fig)
    print(f"wrote report/figures/{name}")


def fig_cpu_scaling(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=PANEL, layout="constrained")
    style(ax)
    grid_axis(ax)
    x = [nodes(g) for g in GRIDS]
    fits = L3_BYTES / BYTES_PER_NODE  # nodes whose arrays just fill the L3 cache
    ax.axvspan(fits, x[-1] * 1.6, color=SHADE, zorder=0, linewidth=0)
    ax.axvline(fits, color=INK_2, linewidth=0.8, linestyle=(0, (1, 2)))
    ax.text(fits * 1.12, 7.7, "data larger\nthan L3", color=INK_2, fontsize=6.5, va="top")
    for key, label, color, dash, marker in THREADS:
        y = [float(pick(rows, g)["cpu_1_ms"]) / float(pick(rows, g)[f"cpu_{key}_ms"]) for g in GRIDS]
        ax.plot(x, y, color=color, linestyle=dash, linewidth=1.4, marker=marker, markersize=4, label=label)
    ax.set_ylim(0, 8)
    ax.set_ylabel("speedup over 1 thread")
    fig.legend(loc="outside upper center", ncol=2, frameon=False, labelcolor=INK_2, handlelength=2.4)
    save(fig, "cpu_scaling.pdf")


def fig_gpu_time(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=PANEL, layout="constrained")
    style(ax)
    grid_axis(ax)
    x = [nodes(g) for g in GRIDS]
    series = [
        ("cpu_best_ms", "i7-13700KF, fastest setting", GREY, "o"),
        ("rtx3070ti_final_ms", "RTX 3070 Ti", BLUE, "s"),
        ("a100_final_ms", "A100", AMBER, "D"),
    ]
    for column, label, color, marker in series:
        ax.plot(
            x,
            [float(pick(rows, g)[column]) for g in GRIDS],
            color=color,
            linewidth=1.4,
            marker=marker,
            markersize=4,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_ylim(0.005, 200)
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("time per step (ms)")
    fig.legend(loc="outside upper center", ncol=2, frameon=False, labelcolor=INK_2, handlelength=2.4)
    save(fig, "gpu_time.pdf")


def percent_shares(values: list[float]) -> list[int]:
    """Whole percentages that add up to 100 (largest remainders get the leftover points)."""
    exact = [100 * v / sum(values) for v in values]
    shares = [int(e) for e in exact]
    for k in sorted(range(len(exact)), key=lambda k: exact[k] - shares[k], reverse=True)[: 100 - sum(shares)]:
        shares[k] += 1
    return shares


def fig_gpu_step(step: list[tuple[str, float]]) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 0.9), layout="constrained")
    total = sum(us for _, us in step)
    left = 0.0
    for (name, us), share in zip(step, percent_shares([us for _, us in step])):
        color, text_color, label = PASSES[name]
        width = 100 * us / total
        ax.barh(0, width, left=left, height=0.8, color=color, edgecolor="white", linewidth=1.5)
        ax.text(
            left + width / 2,
            0,
            f"{label}\n{share}%  ·  {us:.0f} µs",
            ha="center",
            va="center",
            fontsize=7,
            color=text_color,
        )
        left += width
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.45, 0.45)
    ax.axis("off")
    save(fig, "gpu_step.pdf")


def column(device: str, build: str) -> str:
    """The CSV column of a build: v1, opt1 or final on a GPU, or cpu for the best CPU setting."""
    return "cpu_best_ms" if build == "cpu" else f"{device}_{build}_ms"


def table_speedups(rows: list[dict]) -> None:
    """Median and range over the 8 problems of each grid: opt 1 over v1, final over v1, final over the best CPU."""
    ratios = [("v1", "opt1"), ("v1", "final"), ("cpu", "final")]
    out = [
        "% Generated by report/make_figures.py from docs/benchmarks/results_hardware.csv; do not edit by hand.",
        r"\begin{tabular}{l rrr rrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{RTX 3070 Ti} & \multicolumn{3}{c}{A100} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Grid & opt 1 / v1 & final / v1 & CPU / final & opt 1 / v1 & final / v1 & CPU / final \\",
        r"\midrule",
    ]
    for grid in GRIDS + ["all"]:
        group = [r for r in rows if grid == "all" or r["grid"] == grid]
        cells = []
        for device in ("rtx3070ti", "a100"):
            for num, den in ratios:
                v = [float(r[column(device, num)]) / float(r[column(device, den)]) for r in group]
                cells.append(f"{statistics.median(v):.1f} {{\\scriptsize ({min(v):.1f}--{max(v):.1f})}}")
        name = "all 48" if grid == "all" else "$" + grid.replace("x", r"\times") + "$"
        if grid == "all":
            out.append(r"\midrule")
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / "table_speedups.tex").write_text("\n".join(out))
    print("wrote report/figures/table_speedups.tex")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, default=RESULTS, help="results_hardware.csv")
    parser.add_argument("--step", type=Path, default=STEP, help="gpu_step_1601x801.csv")
    args = parser.parse_args()

    with open(args.results, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(args.step, newline="") as f:
        step = [(r["pass"], float(r["avg_us"])) for r in csv.DictReader(line for line in f if not line.startswith("#"))]
    if len(rows) != 48 or [name for name, _ in step] != list(PASSES):
        raise SystemExit("unexpected input: want the 48 problems and the four passes of one step")

    OUT.mkdir(parents=True, exist_ok=True)
    fig_cpu_scaling(rows)
    fig_gpu_time(rows)
    fig_gpu_step(step)
    table_speedups(rows)


if __name__ == "__main__":
    main()
