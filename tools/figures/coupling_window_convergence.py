# SPDX-License-Identifier: BSD-3-Clause
"""WindowCoupler self-convergence: error vs step size, order 2 in time.

Data: docs/user/figures/data/coupling-window-convergence.csv, from
tools/figures/drivers/fuse_figure_driver_coupling window-convergence
(built as part of the docs-coupling tree's own CMake configure, FUSE
commit e5cf2652, perlmutter, source ~/bin/e3sm-gnu-envs.sh). The driver
links only public headers (fuse::WindowCoupler, fuse::WindowMember); it
reproduces, through that public API alone, the same closed-form linear
ODE pair and phase-aligned refinement family (d = 35*m, Tc = 13/d,
hB = 7/d, m in {2,4,8,16,32}) that
test/runtime/window_coupler_test.cpp's ErrorConvergesAtOrderTwo* family
measures at tier 0, for the four Fixed/Adjustable policy combinations of
an incommensurate (7:13) pair of components.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuse_style as style

style.apply()
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(style.data("coupling-window-convergence.csv"))))
cases = {}
for r in rows:
    cases.setdefault(r["case"], []).append((float(r["step_size"]), float(r["error"])))

labels = {
    "adjustable_adjustable": "A adjustable, B adjustable",
    "fixed_fixed": "A fixed, B fixed",
    "fixed_a_adjustable_b": "A fixed, B adjustable",
    "adjustable_a_fixed_b": "A adjustable, B fixed",
}

fig, ax = plt.subplots()
for i, (case, label) in enumerate(labels.items()):
    pts = sorted(cases[case])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.loglog(xs, ys, marker=style.MARKERS[i], color=style.COLORS[i], label=label)
style.slope_triangle(ax, 0.03, 2e-6, 2)
ax.set_xlabel("window length Tc (A's own interval)")
ax.set_ylabel("error at t = 2.6 vs closed-form solution")
ax.set_title("WindowCoupler self-convergence (7:13 incommensurate pair)")
ax.legend(fontsize=8)
style.save(fig, "coupling-window-convergence.png")
print("wrote coupling-window-convergence.png")
for case, pts in cases.items():
    pts = sorted(pts)
    orders = []
    for i in range(len(pts) - 1):
        import math
        orders.append(math.log(pts[i][1] / pts[i + 1][1]) / math.log(2.0))
    print(case, "orders:", [f"{o:.3f}" for o in orders])
