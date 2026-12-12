"""Make the table and the figure of Section 5 (strong correlation) of the report.

Part A (theory): von Neumann analysis of one ADI step on the scalar model problem. The step is applied to
U' = (lambda_0 + lambda_1 + lambda_2) U, with z_j = dtau * lambda_j. The mixed term satisfies
z_0 = 2 gamma sqrt(Re z_1 Re z_2) with |gamma| <= |rho|. For each scheme, bisection finds the smallest
theta_adi with |R| <= 1 at every sampled (z_0, z_1, z_2), in two models: pure diffusion (z_1, z_2 real and
<= 0) and convection-diffusion (z_1, z_2 anywhere in the left half-plane).

Part B (practice): the solver on a European put, for rho from 0 to -0.99 and dtau from 1/2 to 1/160, with
each scheme's default theta_adi. The time error is the largest difference, near (S0, v0), from a 1280-step
run of the same scheme on the same grid.

Probe: the solver with theta_adi below the thresholds of Part A, to see whether the predicted
instability appears.

Writes into report/figures/:
    table_q1.tex       smallest stable theta_adi against |rho|, both models, and each scheme's default
    q1_time_error.pdf  time error against dtau for each scheme and five values of rho; full text width
and prints the numbers that the text of Section 5 quotes.

Usage (from the repository root, with the package installed as in the top-level README):
    python report/make_q1.py

Takes a few minutes.

Project: ADI finite-difference methods for American options under Heston
         Math/CS 714, UW–Madison, Fall 2026
Author:  Rohan Gupta
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from adi_heston import HestonParams, OptionSpec
from adi_heston.grid import Grid
from adi_heston.solver import DEFAULT_THETA, SCHEMES, solve

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "report" / "figures"

NAMES = {
    "douglas": "Douglas",
    "craig_sneyd": "Craig--Sneyd",
    "modified_craig_sneyd": "Modified Craig--Sneyd",
    "hundsdorfer_verwer": "Hundsdorfer--Verwer",
}
PLAIN_NAMES = {k: v.replace("--", "–") for k, v in NAMES.items()}  # for matplotlib
THETA_LABELS = {
    "douglas": "\\tfrac12",
    "craig_sneyd": "\\tfrac12",
    "modified_craig_sneyd": "\\tfrac13",
    "hundsdorfer_verwer": "0.789",
}
TABLE_RHOS = (0.0, 0.9, 0.99, 1.0)

# Part B: the European put of Section 4, priced at S0 = K, v0 = theta.
K, T, S0, V0 = 100.0, 1.0, 100.0, 0.04
RHOS = (0.0, -0.5, -0.9, -0.95, -0.99)
STEPS = (2, 5, 10, 20, 40, 80, 160)
FINE_STEPS = 1280
QUOTED_STEPS = 40  # the step count whose time error the text compares across rho
GRID = Grid.build(K=K, S_max=8 * K, V_max=5.0, m=100, n=50)

# Style as in report/make_figures.py, so the report's figures match.
INK, INK_2, RULE = "#0b0b0b", "#52514e", "#d9d8d4"
RHO_COLOURS = ("#b9c8ec", "#8aa3e0", "#5b7ed3", "#315ac6", "#1d3a8a")  # one blue, light to dark as |rho| grows
plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.labelcolor": INK,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
    }
)


# ---- Part A: von Neumann -----------------------------------------------------------------


def amplification(scheme: str, theta: float, z0, z1, z2):
    """Amplification factor of one step for the scalar model problem (Haentjens & in 't Hout 2015, eqs. 4.1-4.4)."""
    z = z0 + z1 + z2
    p = (1 - theta * z1) * (1 - theta * z2)
    douglas = 1 + z / p
    if scheme == "douglas":
        return douglas
    if scheme == "craig_sneyd":
        return 1 + (z + 0.5 * z0 * (douglas - 1)) / p
    if scheme == "modified_craig_sneyd":
        return 1 + (z + (theta * z0 + (0.5 - theta) * z) * (douglas - 1)) / p
    return douglas + (1 + z + 0.5 * z * (douglas - 1) - douglas) / p  # Hundsdorfer-Verwer: second pass about Y2


def model(convection: bool):
    """Sampled (z1, z2, sqrt(Re z1 Re z2)). Real parts from 0 to -1e4; with convection, imaginary parts of both signs."""
    x = -np.concatenate([[0.0], np.logspace(-2, 4, 25 if convection else 121)])
    if not convection:
        Z1, Z2 = np.meshgrid(x, x, indexing="ij")
        return Z1, Z2, np.sqrt(Z1 * Z2)
    y = np.concatenate([[0.0], np.logspace(-2, 4, 11), -np.logspace(-2, 4, 11)])
    X1, Y1, X2, Y2 = np.meshgrid(x, y, x, y, indexing="ij")
    return X1 + 1j * Y1, X2 + 1j * Y2, np.sqrt(X1 * X2)  # the mixed term couples only the diffusion parts


def stability_threshold(scheme: str, rho: float, sample) -> float:
    """Smallest theta_adi (to about 1e-4) with |R| <= 1 at every sampled point, by bisection on [0, 1]."""
    Z1, Z2, root = sample

    def stable(theta: float) -> bool:
        return all(
            np.abs(amplification(scheme, theta, 2 * g * root, Z1, Z2)).max() <= 1 + 1e-9
            for g in np.linspace(-abs(rho), abs(rho), 11)
        )

    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if stable(mid) else (mid, hi)
    return hi


def table_q1() -> None:
    diffusion, convection = model(False), model(True)
    lines = [
        "% Generated by report/make_q1.py; do not edit by hand.",
        "\\begin{tabular}{l c " + "c" * len(TABLE_RHOS) + " " + "c" * len(TABLE_RHOS) + "}",
        "\\toprule",
        f" & & \\multicolumn{{{len(TABLE_RHOS)}}}{{c}}{{diffusion, $|\\rho| =$}} & "
        f"\\multicolumn{{{len(TABLE_RHOS)}}}{{c}}{{with convection, $|\\rho| =$}} \\\\",
        f"\\cmidrule(lr){{3-{2 + len(TABLE_RHOS)}}} \\cmidrule(lr){{{3 + len(TABLE_RHOS)}-{2 + 2 * len(TABLE_RHOS)}}}",
        "Scheme & default $\\vartheta$ & "
        + " & ".join(f"{r:g}" for r in TABLE_RHOS * 2) + " \\\\",
        "\\midrule",
    ]
    for scheme in SCHEMES:
        d = [stability_threshold(scheme, r, diffusion) for r in TABLE_RHOS]
        c = [stability_threshold(scheme, r, convection) for r in TABLE_RHOS]
        print(f"  {scheme}: diffusion {d}, convection {c}")
        lines.append(
            f"{NAMES[scheme]} & ${THETA_LABELS[scheme]}$ & "
            + " & ".join(f"{t:.2f}" for t in d + c) + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_q1.tex").write_text("\n".join(lines) + "\n")
    print("wrote report/figures/table_q1.tex")


# ---- Part B: the solver --------------------------------------------------------------------


def params(rho: float) -> HestonParams:
    return HestonParams(r=0.025, q=0.0, kappa=1.5, theta=0.04, xi=0.3, rho=rho)


def region_max(U: np.ndarray) -> float:
    """Largest |U| over 50 <= s <= 150 and v <= 1, the region around (S0, v0) where accuracy matters."""
    S, V = GRID.mesh()
    return float(np.abs(U[(S >= 50) & (S <= 150) & (V <= 1.0)]).max())


def time_errors() -> dict[tuple[str, float], list[float]]:
    errors = {}
    option = OptionSpec(K, T)
    for rho in RHOS:
        for scheme in SCHEMES:
            fine = solve(params(rho), option, GRID, FINE_STEPS, scheme=scheme).U
            errors[scheme, rho] = []
            for N in STEPS:
                U = solve(params(rho), option, GRID, N, scheme=scheme).U
                errors[scheme, rho].append(region_max(U - fine) if np.isfinite(U).all() else float("inf"))
    i = STEPS.index(QUOTED_STEPS)
    print(f"time error at dtau = 1/{QUOTED_STEPS}, rho = 0 and rho = {RHOS[-1]}, and their ratio:")
    for scheme in SCHEMES:
        e0, e1 = errors[scheme, RHOS[0]][i], errors[scheme, RHOS[-1]][i]
        print(f"  {scheme}: {e0:.2e} {e1:.2e} ratio {e1 / e0:.1f}")
    return errors


def fig_time_error(errors: dict[tuple[str, float], list[float]]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.3), sharey=True, layout="constrained")
    dtau = [T / N for N in STEPS]
    for ax, scheme in zip(axes, SCHEMES):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(RULE)
        ax.tick_params(colors=INK_2, labelsize=6.5)
        ax.grid(True, color=RULE, linewidth=0.5)
        ax.set_axisbelow(True)
        for colour, rho in zip(RHO_COLOURS, RHOS):
            ax.plot(dtau, errors[scheme, rho], color=colour, linewidth=1.2, marker="o", markersize=2.5,
                    label=f"$\\rho = {rho:g}$")
        ref = np.array([1 / 160, 1 / 2])  # reference slopes below the data; the caption names them
        for order, style in ((1, (0, (1, 2))), (2, (0, (4, 3)))):
            ax.plot(ref, 1e-2 * (ref / ref[1]) ** order, color=INK_2, linewidth=0.8, linestyle=style)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(PLAIN_NAMES[scheme], color=INK, fontsize=7.5)
        ax.set_xlabel("$\\Delta\\tau$")
    axes[0].set_ylabel("time error near $(S_0, v_0)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(RHOS), frameon=False, handlelength=1.5)
    fig.savefig(OUT / "q1_time_error.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote report/figures/q1_time_error.pdf")


# ---- Probe ---------------------------------------------------------------------------------


def probe() -> None:
    """theta_adi below and at the thresholds, at strong correlation.

    An unstable mode grows by a fixed factor per step, starting from roundoff (the start-up steps damp the payoff
    kink), so it only shows after enough steps: hence up to 320 steps.
    """
    cases = [("douglas", 0.4), ("craig_sneyd", 0.4), ("modified_craig_sneyd", 0.2), ("modified_craig_sneyd", 1 / 3),
             ("hundsdorfer_verwer", 0.5)]
    print("probe: largest |U| on the grid (the payoff is at most K = 100):")
    for rho in (-0.9, -0.99):
        for scheme, theta in cases:
            sizes = []
            for N in (10, 20, 40, 80, 160, 320):
                U = solve(params(rho), OptionSpec(K, T), GRID, N, scheme=scheme, theta_adi=theta).U
                sizes.append(float(np.abs(U).max()) if np.isfinite(U).all() else float("inf"))
            print(f"  rho={rho} {scheme} theta={theta:.3f}: " + " ".join(f"{s:.1e}" for s in sizes))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table_q1()
    fig_time_error(time_errors())
    probe()


if __name__ == "__main__":
    main()
