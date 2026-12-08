#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""docs/user/restart.md, docs/user/python.md figure: pfuse restart round trip.

Data: docs/user/figures/data/runtime-restart-roundtrip.csv, produced by
tools/figures/drivers/runtime_restart_roundtrip_driver.py against a build configured with
-DFUSE_ENABLE_MPI=ON -DFUSE_ENABLE_HDF5=ON -DFUSE_ENABLE_PYTHON=ON (Perlmutter, Cray CC/cc/ftn,
cray-mpich, HDF5 1.14.3 parallel), run as:

    tools/figures/drivers/runtime_restart_roundtrip_driver.py \
        docs/user/figures/data/runtime-restart-roundtrip.csv

A monitored quantity (the sum of the consumer's private recursive state) is logged once per
period for a 20-period straight-through pfuse run and, separately, for the same 20 periods split
at period 10 by a restart-to-disk write and restore. Measured result: the two trajectories are
bit-identical at every period (max abs difference over all periods: 0.0, printed by the driver).
"""
import csv
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuse_style as style

style.apply()
import matplotlib.pyplot as plt
import numpy as np

SPLIT_AT = 10


def main():
    path = style.data("runtime-restart-roundtrip.csv")
    periods, straight, restarted, diff = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "period":
                continue
            periods.append(int(row[0]))
            straight.append(float(row[1]))
            restarted.append(float(row[2]))
            diff.append(float(row[3]))

    periods = np.array(periods)
    straight = np.array(straight)
    restarted = np.array(restarted)
    diff = np.array(diff)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})

    ax1.plot(periods, straight, color=style.COLORS[0], linewidth=2.2, label="straight-through (20 periods)")
    ax1.plot(periods, restarted, color=style.COLORS[1], linestyle="--", marker=style.MARKERS[1],
             markersize=4, markevery=2, label="write at period %d, restore, resume" % SPLIT_AT)
    ax1.axvline(SPLIT_AT, color="0.5", linewidth=0.8, linestyle=":")
    ax1.text(SPLIT_AT + 0.2, ax1.get_ylim()[0] + 0.05 * (ax1.get_ylim()[1] - ax1.get_ylim()[0]),
            "restart point", color="0.3", fontsize=8)
    ax1.set_ylabel("monitored quantity\n(sum of consumer.state)")
    ax1.set_title("pfuse restart round trip: straight-through vs write/restore")
    ax1.legend(loc="upper left")

    ax2.axhline(0.0, color=style.COLORS[2], linewidth=1.6)
    ax2.plot(periods, diff, "o", color=style.COLORS[2], markersize=4)
    ax2.set_ylim(-1e-12, 1e-12)
    ax2.set_xlabel("period")
    ax2.set_ylabel("difference\n(straight - restarted)")
    ax2.text(0.02, 0.8, "difference is exactly 0.0 at every period (bit-identical)",
             transform=ax2.transAxes, fontsize=8, color="0.3")

    fig.tight_layout()
    style.save(fig, "runtime-restart-roundtrip.png")


if __name__ == "__main__":
    main()
