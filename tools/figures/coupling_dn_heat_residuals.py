# SPDX-License-Identifier: BSD-3-Clause
"""dn_heat: residual history of the final coupling period, by accelerator.

Data: docs/user/figures/data/coupling-dn-heat-residuals.csv, from
tools/figures/drivers/fuse_figure_driver_coupling dn-heat-residuals (FUSE
commit e5cf2652, perlmutter, source ~/bin/e3sm-gnu-envs.sh). The driver
reproduces examples/dn_heat/main.cpp's own build_graph(), run for the same
20 coupling periods the shipped example's default invocation uses
(build/examples/fuse_example_dn_heat, no flags), and dumps the FULL final-
period residual history for Picard, Aitken, IQN-ILS and Newton -- the
shipped example's own print_residuals() truncates this to six head values
and one tail value. Sweep counts (734, 46, 10, 4) match that run's own
printed table exactly.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuse_style as style

style.apply()
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(style.data("coupling-dn-heat-residuals.csv"))))
series = {}
for r in rows:
    series.setdefault(r["accelerator"], []).append((int(r["sweep"]), float(r["residual"])))

order = ["picard", "aitken", "iqn-ils", "newton"]
labels = {"picard": "Picard (734 sweeps)", "aitken": "Aitken (46 sweeps)",
          "iqn-ils": "IQN-ILS (10 sweeps)", "newton": "Newton (4 steps)"}

fig, ax = plt.subplots()
for i, name in enumerate(order):
    pts = sorted(series[name])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.semilogy(xs, ys, color=style.COLORS[i], label=labels[name], linewidth=1.8)
ax.set_xlabel("sweep (or Newton step)")
ax.set_ylabel("coupling residual, 2-norm")
ax.set_title("dn_heat: final-period residual history, by accelerator")
ax.set_xlim(0, 60)
ax.legend()
style.save(fig, "coupling-dn-heat-residuals.png")
print("wrote coupling-dn-heat-residuals.png")
for name in order:
    pts = sorted(series[name])
    print(name, "n=", len(pts), "first=", pts[0][1], "last=", pts[-1][1])
