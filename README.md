# ADI Finite-Difference Methods for American Options under the Heston Model

Math/CS 714 final project, UW–Madison, Fall 2026 · Ganesh Arivoli, Rohan Gupta · Instructor: Yue Sun

We price American put options under the Heston stochastic-volatility model by solving the pricing PDE with four
alternating direction implicit (ADI) schemes: Douglas, Craig–Sneyd, modified Craig–Sneyd and Hundsdorfer–Verwer. The
early-exercise constraint is handled with the Ikonen–Toivanen update. We validate the solver against Black–Scholes,
the semi-analytic Heston price and published American prices, and we study how the schemes behave under strong
correlation. We then port the time loop to multithreaded C++ and to CUDA, and compare their speed.

The final report is in [`report/`](report/) (main file `report/main.tex`).

## What is where

| Folder | Contents |
|---|---|
| `python/adi_heston/` | The Python reference solver: grids, finite-difference weights, operators, schemes, reference prices |
| `python/tests/` | Its tests, one file per module |
| `cpp/` | The multithreaded C++ port; see [`cpp/README.md`](cpp/README.md) |
| `cuda/` | The CUDA port; see [`cuda/README.md`](cuda/README.md) |
| `fixtures/` | Saved Python inputs and outputs that both ports are checked against; see [`fixtures/README.md`](fixtures/README.md) |
| `scripts/` | Benchmarks of the two ports, and the check of the CUDA port |
| `report/` | The report, and the scripts that make its tables and figures |
| `docs/` | The proposal, the problem formulation, and the benchmark data behind Section 6 of the report |

## Setup and tests

Requires Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

The 159 tests run in about 10 seconds.

## Checking the ports

Both ports are checked against the saved Python outputs in `fixtures/`. The C++ port matches them bit for bit at
every thread count:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
cpp/build/adi_port fixtures/small out/small --threads 8
python -m adi_heston.fixtures check fixtures/small out/small
```

The CUDA port needs an NVIDIA GPU and the CUDA 12 toolkit:

```bash
cmake -S cuda -B cuda/build/default
cmake --build cuda/build/default -j
python scripts/check_cuda.py --build cuda/build/default
```

The READMEs in `cpp/` and `cuda/` describe the build options and the benchmarks.

## Reproducing the report

Every table and figure in the report is made by a script. Run each from the repository root:

| Section | Script | Makes |
|---|---|---|
| 4, Validation | `python report/make_validation.py` | Tables 3 and 4 |
| 5, Strong correlation | `python report/make_strong_correlation.py` | Table 5 and Figure 1 |
| 6, Parallel implementation | `python report/make_figures.py` | Table 6 and Figures 2 and 3, from `docs/benchmarks/` |

The outputs go into `report/figures/`, which `report/main.tex` reads.

## Code conventions

- **Arrays.** A 2D solution is an array `U` of shape `(m+1, n+1)` with `U[i, j] = u(s_i, v_j)`. Axis 0 is the stock
  price s and axis 1 is the variance v.
- **Operators.** These are stored as stencil coefficient arrays, not sparse matrices. Applying an operator is a
  stencil sweep, and solving is a batched tridiagonal (Thomas) solve along one axis. The C++ and CUDA ports use the
  same layout.
- **Precision.** Everything is float64.
- **Names.** `theta` is the Heston long-run variance and `theta_adi` is the ADI weight. Parameters are passed as
  `HestonParams` and `OptionSpec`.
