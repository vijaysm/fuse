# SPDX-License-Identifier: BSD-3-Clause
"""solvers-gray-scott-splitting.png: temporal order of
fuse_physics::fe::advance_operator_split() under Lie (order 1) and Strang
(order 2) splitting, measured against an RK4 integration of the reduced
0-D Gray-Scott kinetics (the same homogeneous-field reduction
physics-kit/test/gray_scott_operator_split_test.cpp uses), with a
reference slope triangle for each order.

Data produced on Perlmutter, FUSE at commit dde28707 (branch
docs-solvers), Release build, single rank:

  ./solvers_gray_scott_splitting_driver gray_scott_splitting.csv

(tools/figures/drivers/gray_scott_splitting.cpp).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import fuse_style as fs

fs.apply()


def main():
    import pandas as pd

    df = pd.read_csv(fs.data("solvers-gray-scott-splitting.csv"))

    fig, ax = fs.plt.subplots(figsize=(6.0, 4.4))
    for i, (scheme, order, label) in enumerate([("lie", 1, "Lie (order 1)"), ("strang", 2, "Strang (order 2)")]):
        sub = df[df.scheme == scheme].sort_values("dt")
        ax.loglog(sub.dt, sub.error, marker=fs.MARKERS[i], color=fs.COLORS[i], label=label)

    lie = df[df.scheme == "lie"].sort_values("dt")
    fs.slope_triangle(ax, lie.dt.iloc[1] * 1.4, lie.error.iloc[1] * 0.3, 1)
    strang = df[df.scheme == "strang"].sort_values("dt")
    fs.slope_triangle(ax, strang.dt.iloc[1] * 1.4, strang.error.iloc[1] * 0.12, 2)

    ax.set_xlabel(r"macro step $\Delta t$")
    ax.set_ylabel("error vs. RK4 reference of the reduced 0-D kinetics")
    ax.legend(frameon=False)
    ax.set_title("Gray-Scott operator splitting: Lie vs. Strang")
    fig.tight_layout()
    fs.save(fig, "solvers-gray-scott-splitting.png")


if __name__ == "__main__":
    main()
