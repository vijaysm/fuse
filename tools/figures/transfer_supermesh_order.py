# SPDX-License-Identifier: BSD-3-Clause
"""Supermesh conservative-remap observed order of accuracy, 2D and 3D.

Data: docs/user/figures/data/transfer-supermesh-order.csv, produced by
tools/figures/drivers/transfer_supermesh_study.cpp (its own order_study_2d/
order_study_3d), run as:

    fuse_driver_transfer_supermesh_study

built from the Release/Ninja configuration in docs/dev/build.md
(FUSE_ENABLE_MOAB=ON, FUSE_ENABLE_PHYSICS_KIT=ON), one rank, on Perlmutter.
The same job also ran ctest: the backend.supermesh ROW is reported FAILED
(SEGFAULT) because the SupermeshDevice sub-tests in that same gtest binary
crash on this CPU/OpenMP build (see docs/user/geometry.md's "device clip
is unverified" section) -- but every individual host-path gtest case this
figure's own data depends on (Supermesh.ObservedOrderOnANonMatchingPair
IsAtLeastOne, Supermesh.ThreeDimensionalObservedOrderOnANonMatchingPair
IsAtLeastOne, and 32 others) printed OK before that crash, and
physics.fe_transfer / physics.fe_transfer_convergence /
physics.fe_transfer_galerkin / physics.fe_transfer_emulated_ranks are
separate ctest rows that all passed outright. The 2D pairs are native-backend "generated:quad:NxM" cells
(ns -> ns*5/3, ns in {9,18,36,72}); the 3D pairs are serial-backend
"generated:box:NxNxN" cells at the same ratio (ns in {3,6,9,12}), identical
to Supermesh.ThreeDimensionalObservedOrderOnANonMatchingPairIsAtLeastOne in
test/backend/supermesh_test.cpp.
"""
import numpy as np
import pandas as pd

from fuse_style import apply, data, save, slope_triangle, COLORS, MARKERS

apply()
import matplotlib.pyplot as plt

df = pd.read_csv(data("transfer-supermesh-order.csv"))

fig, ax = plt.subplots()
for i, dim in enumerate((2, 3)):
    sub = df[df.dim == dim].sort_values("h")
    h = sub.h.to_numpy()
    l2 = sub.l2_error.to_numpy()
    order = np.polyfit(np.log(h), np.log(l2), 1)[0]
    ax.loglog(h, l2, marker=MARKERS[i], color=COLORS[i],
              label=f"{dim}D (observed order {order:.2f})")

slope_triangle(ax, 0.02, 0.006, 1, width=0.35, label=True)

ax.set_xlabel("mesh spacing h (source)")
ax.set_ylabel("L2 error of the remapped field")
ax.set_title("Supermesh conservative remap: observed order of accuracy")
ax.legend()
path = save(fig, "transfer-supermesh-order.png")
print("wrote", path)
