"""solvers-gray-scott-pattern.png: the V-species field of examples/
gray_scott at t_end=400 on a 48x48 grid with the Pearson 'lambda' Gray-
Scott parameters (F=0.0392, k=0.0649, Du=2e-5, Dv=1e-5, L=2.5, the
example's own defaults). The variance of v matches
docs/user/gray-scott.md's own "Pattern formation" measurement (settling
to about 2.47e-04 from t ~ 302 on); the field's own shape is four
separate, symmetric point maxima at the four corners of the original
4x4 seeded patch, not one contiguous spot.

Data produced on Perlmutter, FUSE at commit dde28707 (branch
docs-solvers), Release build, single rank:

  ./examples/fuse_example_gray_scott --n 48 --dt 1.0 --t-end 400 \
      --output gray_scott_pattern.csv
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import fuse_style as fs

fs.apply()


def main():
    import pandas as pd

    df = pd.read_csv(fs.data("solvers-gray-scott-pattern.csv"))
    n_i = int(df.i.max()) + 1
    n_j = int(df.j.max()) + 1
    v = np.zeros((n_j, n_i))
    v[df.j.to_numpy(), df.i.to_numpy()] = df.v.to_numpy()

    fig, ax = fs.plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(v, origin="lower", cmap="viridis", extent=[0, 2.5, 0, 2.5])
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("v")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Gray-Scott V field, t=400, 48x48 grid (max v={df.v.max():.3f})")
    fig.tight_layout()
    fs.save(fig, "solvers-gray-scott-pattern.png")


if __name__ == "__main__":
    main()
