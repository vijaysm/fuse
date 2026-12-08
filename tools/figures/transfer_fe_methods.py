# SPDX-License-Identifier: BSD-3-Clause
"""FE field transfer methods: pointwise RMS error against mesh spacing.

Data: docs/user/figures/data/transfer-fe-methods.csv, produced by
tools/figures/drivers/transfer_fe_methods.cpp, run as:

    fuse_driver_transfer_fe_methods

built with FUSE_ENABLE_PHYSICS_KIT=ON (same Perlmutter job as the field
snapshot figure; ctest rows physics.fe_transfer, physics.fe_transfer_convergence
and physics.fe_transfer_galerkin all passed in the same run). Three
fuse_physics::fe operators (consistent pointwise sampling, conservative
row-lumped Galerkin, and the Galerkin L2 projection solved by PCG) transfer
a smooth scalar field between non-matching 2D box meshes refined together
(ratio 11/7); rms_error is against the true field at the target's own
vertices, conservation_rel_error is the relative difference between the
total mesh integral of the source field and of the transferred field (each
integral by this driver's own area-times-corner-mean quadrature, exact for
the Q1 field FUSE's generator produces).

The conservation_rel_error column is not plotted: the test field's
oscillatory term, sin(2*pi*x)*sin(1.5*pi*y), has exactly one period in x over
[0, 1], and the area-times-corner-mean quadrature is the composite
trapezoidal rule on a uniform grid, which integrates it to machine precision
at every resolution. All three methods therefore read near rounding on this
field, which does not separate a conservative from a non-conservative method;
docs/user/fe-field-transfer.md tabulates the values with that caveat.
"""
import numpy as np
import pandas as pd

from fuse_style import apply, data, save, COLORS, MARKERS

apply()
import matplotlib.pyplot as plt  # noqa: E402

df = pd.read_csv(data("transfer-fe-methods.csv"))
methods = ["consistent", "conservative", "galerkin"]
labels = {"consistent": "consistent (pointwise)",
          "conservative": "conservative (row-lumped)",
          "galerkin": "Galerkin projection (PCG)"}

fig, ax = plt.subplots()
for i, m in enumerate(methods):
    sub = df[df.method == m].sort_values("h")
    order = np.polyfit(np.log(sub.h), np.log(sub.rms_error), 1)[0]
    ax.loglog(sub.h, sub.rms_error, marker=MARKERS[i], color=COLORS[i],
              label="%s, observed order %.2f" % (labels[m], order))
ax.set_xlabel("source mesh spacing h")
ax.set_ylabel("RMS error at target vertices")
ax.set_title("FE field transfer on a non-matching pair (ratio 11/7)")
ax.legend()
path = save(fig, "transfer-fe-methods.png")
print("wrote", path)
