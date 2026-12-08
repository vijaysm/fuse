# SPDX-License-Identifier: BSD-3-Clause
"""solvers-temporal-order.png: error vs. step size (log-log) for DIRK
(ESDIRK3(2)4L[2]SA, order 3) and Rosenbrock (ROS3P, order 3) on a scalar
ODE, and for physics-kit's Crank-Nicolson transient (order 2) on a
manufactured reaction-diffusion problem, each with a reference slope
triangle for its nominal order.

DIRK/Rosenbrock rows: y' = -y^2, y(0) = 1, exact y(t) = 1/(1+t), fixed
step, error = |y(1) - exact| directly. physics_kit_crank_nicolson rows:
the SAME smooth_problem() diffusion_reaction_transient_test.cpp measures
SDIRK22/Kutta22/ROS22 on (u = exp(-t)(1 + sin(pi x) sin(pi y)) on the unit
square, 4x4 Q1 mesh), measured by SELF-CONVERGENCE on that one mesh (the
difference between the n-step and 2n-step states isolates the temporal
error from the mesh's own, dt-independent spatial error).

Data produced on Perlmutter, FUSE at commit dde28707 (branch
docs-solvers), Release build, single rank:

  ./solvers_temporal_order_driver temporal_order.csv

(tools/figures/drivers/temporal_order.cpp).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import fuse_style as fs

fs.apply()

ORDER = {"esdirk324l2sa": 3, "ros3p": 3, "physics_kit_crank_nicolson": 2}
LABEL = {
    "esdirk324l2sa": "ESDIRK3(2)4L[2]SA (DIRK, order 3)",
    "ros3p": "ROS3P (Rosenbrock, order 3)",
    "physics_kit_crank_nicolson": "physics-kit Crank-Nicolson (order 2)",
}


def main():
    import pandas as pd

    df = pd.read_csv(fs.data("solvers-temporal-order.csv"))

    fig, ax = fs.plt.subplots(figsize=(6.4, 4.6))
    for i, method in enumerate(["esdirk324l2sa", "ros3p", "physics_kit_crank_nicolson"]):
        sub = df[df.method == method].sort_values("dt")
        ax.loglog(sub.dt, sub.error, marker=fs.MARKERS[i], color=fs.COLORS[i], label=LABEL[method])

    # Reference slope triangles, placed near the coarse end of each curve.
    cn = df[df.method == "physics_kit_crank_nicolson"].sort_values("dt")
    fs.slope_triangle(ax, cn.dt.iloc[1] * 1.3, cn.error.iloc[1] * 0.35, 2)
    dirk = df[df.method == "esdirk324l2sa"].sort_values("dt")
    fs.slope_triangle(ax, dirk.dt.iloc[1] * 1.3, dirk.error.iloc[1] * 0.12, 3)

    ax.set_xlabel(r"step size $\Delta t$")
    ax.set_ylabel("error\n(direct for DIRK/Rosenbrock, self-convergence for CN)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Temporal order: DIRK, Rosenbrock, physics-kit Crank-Nicolson")
    fig.tight_layout()
    fs.save(fig, "solvers-temporal-order.png")


if __name__ == "__main__":
    main()
