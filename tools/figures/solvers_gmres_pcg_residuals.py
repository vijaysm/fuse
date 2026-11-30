"""solvers-gmres-pcg-residuals.png: relative residual vs. iteration for
pcg() (SSOR-preconditioned) and gmres() (Jacobi-preconditioned), T = double
and T = float, on the row-distributed periodic 1-D Laplacian (global_n =
240), at 1, 2 and 4 MPI ranks.

Data produced on Perlmutter (shared CPU queue, 8 tasks x 4 cpus-per-task,
GNU PrgEnv, cray-mpich), FUSE configured as
docs/dev/testing.md's Tier 0-2 CPU recipe (Release, FUSE_ENABLE_MPI=ON,
FUSE_ENABLE_PHYSICS_KIT=ON), at commit dde28707 (branch docs-solvers):

  srun -n 1 ./solvers_gmres_pcg_driver 240 gmres_pcg_1rank.csv
  srun -n 2 ./solvers_gmres_pcg_driver 240 gmres_pcg_2rank.csv
  srun -n 4 ./solvers_gmres_pcg_driver 240 gmres_pcg_4rank.csv

(tools/figures/drivers/gmres_pcg_residuals.cpp, linked against the
installed FUSE via find_package(fuse-coupler)). The three rank counts'
own residual histories are bit-for-bit identical at every iteration (the
distributed ghost-exchange gives the same reduction regardless of how the
240 rows are partitioned), so this figure plots the 4-rank run and states
that fact rather than drawing three indistinguishable sets of lines.
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import fuse_style as fs

fs.apply()


def main():
    import pandas as pd

    df = pd.read_csv(fs.data("solvers-gmres-pcg-residuals.csv"))
    df4 = df[df.ranks == 4]

    fig, axes = fs.plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    for ax, solver, precond, title in (
        (axes[0], "gmres", "jacobi", "gmres() (Jacobi)"),
        (axes[1], "pcg", "ssor", "pcg() (SSOR)"),
    ):
        for etype, color, marker in (("double", fs.COLORS[0], fs.MARKERS[0]), ("float", fs.COLORS[1], fs.MARKERS[1])):
            sub = df4[(df4.solver == solver) & (df4.preconditioner == precond) & (df4.element_type == etype)]
            sub = sub.sort_values("iteration")
            y = np.maximum(sub.relative_residual.to_numpy(), 1e-18)
            ax.semilogy(sub.iteration, y, marker=marker, color=color, label=etype, markersize=4)
        ax.set_xlabel("iteration")
        ax.set_title(title)
        ax.axhline(1.0, color="0.7", linewidth=0.6)
    axes[0].set_ylabel("relative residual")
    axes[0].legend(frameon=False)
    fig.suptitle("Periodic 1-D Laplacian (global_n=240), row-distributed, 4 MPI ranks")
    fig.tight_layout()
    fs.save(fig, "solvers-gmres-pcg-residuals.png")


if __name__ == "__main__":
    main()
