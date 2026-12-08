# SPDX-License-Identifier: BSD-3-Clause
"""Newton-Krylov coupled iterations per period, by declared predictor.

Data: docs/user/figures/data/coupling-predictor-iterations.csv, from
tools/figures/drivers/fuse_figure_driver_coupling predictor-compare
(FUSE commit e5cf2652, perlmutter, source ~/bin/e3sm-gnu-envs.sh). The
driver reproduces examples/dn_heat/main.cpp's own build_graph() (same
32-station two-slab graph, same tolerance and clock), with
NewtonConfig::residual_path = Direct and each of the three
IterationPredictor values (AdvanceOnce, PreviousWindowValue, Extrapolate
at order 2) run for the same 20 coupling periods.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuse_style as style

style.apply()
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(style.data("coupling-predictor-iterations.csv"))))
series = {}
for r in rows:
    series.setdefault(r["predictor"], []).append((int(r["period"]), int(r["newton_steps"])))

fig, ax = plt.subplots()
offsets = {"AdvanceOnce": 0.0, "PreviousWindowValue": 0.08, "Extrapolate": -0.08}
for i, (name, pts) in enumerate(series.items()):
    pts = sorted(pts)
    xs = [p[0] + offsets[name] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, marker=style.MARKERS[i], color=style.COLORS[i], linestyle="None",
            label=name, markersize=7, alpha=0.85)
ax.set_xlabel("coupling period")
ax.set_ylabel("Newton steps to convergence")
ax.set_title("dn_heat: Newton iterations per period, by predictor (residual_path = Direct)")
ax.set_ylim(0, 6)
ax.legend()
style.save(fig, "coupling-predictor-iterations.png")
print("wrote coupling-predictor-iterations.png")
for name, pts in series.items():
    ys = [p[1] for p in pts]
    print(name, "min/max/total:", min(ys), max(ys), sum(ys))
