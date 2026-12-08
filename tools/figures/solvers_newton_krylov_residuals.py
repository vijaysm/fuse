# SPDX-License-Identifier: BSD-3-Clause
"""solvers-newton-krylov-residuals.png: fuse::num::solve() (Newton-Krylov)
nonlinear residual history, T = double and T = float, on the arctangent
system F(x)_i = atan(x_i) - atan(c_i) (docs/user/linear-algebra.md's own
worked example), started at x_i = 20 for every i, with every tolerance
left at its T-dependent default (default_newton_atol<T>() etc.).

Data produced on Perlmutter, FUSE at commit dde28707 (branch docs-solvers),
Release build, single rank:

  ./solvers_newton_krylov_driver newton_krylov_residuals.csv

(tools/figures/drivers/newton_krylov_residuals.cpp).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import fuse_style as fs

fs.apply()


def main():
    import pandas as pd

    df = pd.read_csv(fs.data("solvers-newton-krylov-residuals.csv"))
    # The trace holds ||F|| at the start of each Newton step; the residual after
    # the last step is the driver's printed final_residual_norm.
    final = pd.read_csv(fs.data("solvers-newton-krylov-final.csv")).set_index("element_type")

    fig, ax = fs.plt.subplots(figsize=(6.0, 4.0))
    for etype, color, marker in (("double", fs.COLORS[0], fs.MARKERS[0]), ("float", fs.COLORS[1], fs.MARKERS[1])):
        sub = df[df.element_type == etype].sort_values("iteration")
        x = list(sub.iteration) + [int(final.loc[etype, "steps"])]
        y = list(sub.norm_f) + [float(final.loc[etype, "final_norm_f"])]
        ax.semilogy(x, y, marker=marker, color=color, markersize=4,
                    label="%s (%d steps)" % (etype, int(final.loc[etype, "steps"])))
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel(r"$\|F\|$")
    ax.set_title("Newton-Krylov on the arctangent system, default tolerances")
    ax.legend(frameon=False)
    fig.tight_layout()
    fs.save(fig, "solvers-newton-krylov-residuals.png")


if __name__ == "__main__":
    main()
