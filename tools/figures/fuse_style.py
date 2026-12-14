# SPDX-License-Identifier: BSD-3-Clause
"""Shared style for the documentation figures under docs/user/figures.

Every figure script in tools/figures imports this module, reads the data file
it plots from docs/user/figures/data, and writes one PNG next to it:

    python3 tools/figures/<script>.py

The scripts need matplotlib and numpy, and some read their data with pandas. Figures are data from real runs of the
examples, tests and the drivers in tools/figures/drivers (configure with
-DFUSE_BUILD_FIGURE_DRIVERS=ON); the script header names the command that
produced the data.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIGURES = os.path.join(ROOT, "docs", "user", "figures")
DATA = os.path.join(FIGURES, "data")

# Okabe-Ito colour-blind safe palette.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def apply():
    plt.rcParams.update({
        "figure.figsize": (6.4, 4.0),
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=COLORS),
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
    })


def data(name):
    return os.path.join(DATA, name)


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def slope_triangle(ax, x0, y0, order, width=0.5, label=True):
    """Draw a reference slope of the given order on log-log axes at (x0, y0)."""
    import numpy as np
    x1 = x0 * 10 ** width
    y1 = y0 * (x1 / x0) ** order
    ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color="0.4", linewidth=0.8)
    if label:
        ax.text(x1 * 1.05, np.sqrt(y0 * y1), str(order), color="0.3", fontsize=8, va="center")
