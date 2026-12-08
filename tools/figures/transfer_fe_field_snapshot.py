# SPDX-License-Identifier: BSD-3-Clause
"""A field before and after a non-matching-mesh FE transfer.

Data: docs/user/figures/data/transfer-fe-field-snapshot.csv, written by
tools/figures/drivers/transfer_fe_methods.cpp at its nb=16 (16x16 source,
25x25 target) refinement level: the source mesh's own P1 nodal values of
the smooth test field, and the target mesh's own nodal values after the
CONSERVATIVE (row-lumped Galerkin) transfer -- same Perlmutter run as
transfer-fe-methods.png.
"""
import pandas as pd

from fuse_style import apply, data, save

apply()
import matplotlib.pyplot as plt

df = pd.read_csv(data("transfer-fe-field-snapshot.csv"))
src = df[df.mesh == "source"]
tgt = df[df.mesh == "target"]

fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4))
vmin = min(src.value.min(), tgt.value.min())
vmax = max(src.value.max(), tgt.value.max())

sc0 = axes[0].scatter(src.x, src.y, c=src.value, s=14, cmap="viridis", vmin=vmin, vmax=vmax)
axes[0].set_title("Source: 16x16 mesh (before)")
axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
axes[0].set_aspect("equal")

sc1 = axes[1].scatter(tgt.x, tgt.y, c=tgt.value, s=7, cmap="viridis", vmin=vmin, vmax=vmax)
axes[1].set_title("Target: 25x25 mesh (after conservative transfer)")
axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
axes[1].set_aspect("equal")

fig.colorbar(sc1, ax=axes, shrink=0.85, label="field value")
fig.suptitle("Non-matching-mesh FE field transfer")
path = save(fig, "transfer-fe-field-snapshot.png")
print("wrote", path)
