"""FE field transfer methods: RMS error and conservation error comparison.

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

CAVEAT on the right-hand panel: the test field's own oscillatory term,
sin(2*pi*x)*sin(1.5*pi*y), is periodic in x with exactly one period over
[0, 1], and the area-times-corner-mean quadrature is the composite
trapezoidal rule on a uniform grid -- which integrates a periodic function
to spectral (machine-precision) accuracy independent of resolution. That
swallows the one part of the field that could show a real difference
between a conservative and a non-conservative method here, which is why
all three methods read near rounding regardless of h: this specific
measurement cannot distinguish them on this field, not evidence that the
consistent (pointwise) operator conserves in general.
"""
import numpy as np
import pandas as pd

from fuse_style import apply, data, save, COLORS, MARKERS

apply()
import matplotlib.pyplot as plt

df = pd.read_csv(data("transfer-fe-methods.csv"))
methods = ["consistent", "conservative", "galerkin"]
labels = {"consistent": "consistent (pointwise)",
          "conservative": "conservative (row-lumped)",
          "galerkin": "Galerkin projection (PCG)"}

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

ax = axes[0]
for i, m in enumerate(methods):
    sub = df[df.method == m].sort_values("h")
    ax.loglog(sub.h, sub.rms_error, marker=MARKERS[i], color=COLORS[i], label=labels[m])
ax.set_xlabel("source mesh spacing h")
ax.set_ylabel("RMS error at target vertices")
ax.set_title("Pointwise accuracy")
ax.legend()

ax = axes[1]
for i, m in enumerate(methods):
    sub = df[df.method == m].sort_values("h")
    err = np.maximum(sub.conservation_rel_error.to_numpy(), 1e-17)
    ax.semilogy(sub.h, err, marker=MARKERS[i], color=COLORS[i], label=labels[m])
ax.set_xlabel("source mesh spacing h")
ax.set_ylabel("relative conservation error (total integral)")
ax.set_title("Conservation of the total integral\n(this test field does not separate the three methods -- see caption)")
ax.set_ylim(1e-17, 1e-13)
ax.legend()

fig.suptitle("FE field transfer: consistent vs conservative vs Galerkin projection")
fig.tight_layout()
path = save(fig, "transfer-fe-methods.png")
print("wrote", path)
