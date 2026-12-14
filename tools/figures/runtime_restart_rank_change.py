#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""docs/user/restart.md figure: restoring a restart point at a different rank count.

Data: docs/user/figures/data/runtime-restart-rank-change.csv, produced by
tools/figures/drivers/runtime_restart_rank_change_driver.cpp (built in an MPI+HDF5 build with
-DFUSE_BUILD_FIGURE_DRIVERS=ON; it links the build tree's fuse::restart_io, which the installed
package does not export) run on Perlmutter as:

    srun -n <write_ranks> ./runtime_restart_rank_change_driver write <file> 240
    ./runtime_restart_rank_change_driver read <file> 240 <write_ranks> <csv_out> [append]

for write_ranks in {1, 2, 3, 4} (real MPI ranks, fuse::restart_io::create_restart_point_collective)
and, for each write, read_ranks in {1, 2, 3, 4, 6, 8, 12, 16, 24} (the SAME global id range
partitioned read_ranks ways, each partition read back through the ordinary, independent
open_restart_point()/get_field() path -- the same per-rank-independent reads
docs/user/restart.md "Change the rank count between write and restore" describes). Measured
result: max_abs_diff is exactly 0.0 for every (write_ranks, read_ranks) pair -- restoring by
global id reproduces the written values bit for bit, regardless of how many real MPI ranks wrote
collectively or how many partitions later read the point back.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuse_style as style

style.apply()
import matplotlib.pyplot as plt
import numpy as np


def main():
    path = style.data("runtime-restart-rank-change.csv")
    rows = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "write_ranks":
                continue
            rows.append((int(row[0]), int(row[1]), int(row[2]), float(row[3])))

    write_ranks_values = sorted(set(r[0] for r in rows))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, w in enumerate(write_ranks_values):
        sub = sorted([(r[1], r[3]) for r in rows if r[0] == w])
        xs = [s[0] for s in sub]
        ys = [s[1] for s in sub]
        ax.plot(xs, ys, marker=style.MARKERS[i % len(style.MARKERS)],
                color=style.COLORS[i % len(style.COLORS)],
                label="written at %d real MPI rank(s)" % w, markersize=6)

    ax.axhline(1e-13, color="0.5", linewidth=0.8, linestyle="--")
    ax.text(1.1, 1.3e-13, "~1e-13: round-off of CONTINUED computation after a rank-count\n"
                          "change (docs/user/restart.md) -- not the restore itself",
           fontsize=7.5, color="0.35", va="bottom")
    ax.set_ylim(-0.5e-13, 3e-13)
    ax.set_xlabel("read partitions (simulated rank count at restore)")
    ax.set_ylabel("max |restored - written| over all 240 ids")
    ax.set_title("Restart restore error vs. write/read rank count (global-id layout)")
    ax.legend(loc="upper right", fontsize=8)
    ax.text(0.02, 0.06, "measured: 0.0 for every pair -- restore by global id is bit-exact",
           transform=ax.transAxes, fontsize=8, color="0.25")

    fig.tight_layout()
    style.save(fig, "runtime-restart-rank-change.png")


if __name__ == "__main__":
    main()
