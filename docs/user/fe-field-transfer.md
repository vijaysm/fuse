# Finite-element field transfer (physics-kit)

This page is for transferring a scalar field between two independently
generated finite-element meshes that do not match: a port of KARMA's
`KARMAFEMTransfer`, in `fuse_physics/fe/fe_transfer.hpp`
(`fuse-physics-kit`, `-DFUSE_ENABLE_PHYSICS_KIT=ON`). It is a different
code path from [](interface-transfer.md)'s `H`/`H^T` pair: that one works
directly on a `fuse::backend::MeshView` and is 1D-curve or standard-cell
general interpolation; this one works on physics-kit's own `fe::DofMap`
and `fe::Basis`, so it reads the finite-element basis the field was
actually built with rather than assuming a piecewise-linear one.

## Three operators

| Name | Builder | Row / column | Guarantee |
|---|---|---|---|
| **Consistent** | `build_fe_consistent_transfer_weights` | row = a target evaluation point, col = a source dof | exact for the source field's own polynomial space; not conservative (a dof carries no measure) |
| **Conservative** | `build_fe_conservative_transfer_weights` | row = target dof, col = source dof | row-lumped Galerkin: rows sum to 1 wherever the target dof's support is fully covered, so the total is conserved by construction |
| **Galerkin projection** | `build_fe_galerkin_projection_operator[_distributed]` | row = target dof, col = source dof | `y = M_t^{-1} M_ts x` (the literal port of `project_cg`), solved by PCG with Jacobi preconditioning; conservative to the solve tolerance under full coverage |

All three need a `FEFieldSource` on each side -- the `(mesh, dof_map,
variable, basis)` tuple `make_fe_field_source` builds for you from a
`spatial::Mesh`, a `DofMap` and a `BasisRegistry`:

```cpp
#include "fuse_physics/fe/fe_transfer.hpp"

using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::Variable;

// A scalar, order-1 continuous Lagrange ("P1") variable named "u".
const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};

fuse::physics::spatial::Mesh source_mesh(2), target_mesh(2);
source_mesh.generate_2d_box(32, 32, {0, 0, 0}, {1, 1, 0});
target_mesh.generate_2d_box(50, 50, {0, 0, 0}, {1, 1, 0});   // non-matching: 32 vs 32*11/7 = 50

fuse::physics::fe::BasisRegistry registry;
fuse::physics::fe::DofMap source_dofs(source_mesh, {u}, registry);
fuse::physics::fe::DofMap target_dofs(target_mesh, {u}, registry);
auto source = fuse::physics::fe::make_fe_field_source(source_mesh, source_dofs, 0, registry).value();
auto target = fuse::physics::fe::make_fe_field_source(target_mesh, target_dofs, 0, registry).value();

// Consistent: pointwise, at any points (here the target's own vertices).
const auto h = fuse::physics::fe::build_fe_consistent_transfer_weights(source, target_mesh.vertex_positions());

// Conservative: row-lumped, target dof <- source dof.
const auto p = fuse::physics::fe::build_fe_conservative_transfer_weights(source, target, /*quadrature_degree=*/4);

// Galerkin projection: u_t = M_t^{-1} M_ts u_s, PCG-solved.
fuse::linalg::PcgOptions pcg;
pcg.rel_tol = 1e-13;   // KARMA's own project_cg uses the same value against PETSc KSPCG
const auto g = fuse::physics::fe::build_fe_galerkin_projection_operator(source, target, 4, pcg);
```

Every builder returns an ordinary `fuse::RemapWeights`/`fuse::LinearOperator`
(`WeightsOperator` for the first two, `GalerkinProjectionOperator` for the
third), so `apply`, `row_sums` and the rest of the usual operator interface
work unchanged. The Galerkin projection's `apply`/`apply_transpose` each run
a full PCG solve per call -- a documented, non-fixed cost, unlike the other
two, which are plain sparse triplet lists.

## Why the row-lumped variant is exact, not approximate

`build_fe_conservative_transfer_weights` assembles the raw coupling matrix
`P_ik = sum_q phi_i^tgt(x_q) * JxW_q * phi_k^src(xi(x_q))` over the
target's own quadrature points, then normalises each row by its own
achieved sum `m_i = sum_k P_ik`. Because the source basis is a partition
of unity at every point the locator resolves, `m_i` is exactly the target
basis function's own integral over the covered part of its support --
the same row-sum-one argument [](interface-transfer.md)'s header proves
for its own `H^T D`, generalised from a 1D hat function to an arbitrary
Lagrange basis and quadrature rule. `sum_i m_i * y_i` therefore equals the
source field's integral over the covered region exactly, not to a
tolerance.

## Measured: pointwise accuracy and conservation on a non-matching pair

The three operators were run on the same non-matching 2D pair (box
meshes, ratio 11/7, refined together) carrying a smooth, non-polynomial
test field, measuring the RMS error against the true field at the
target's own vertices and a conservation error -- the relative difference
between the source field's own total integral and the transferred field's
total integral on the target mesh, both by an exact-for-bilinear
quadrature:

![FE field transfer: RMS error against source mesh spacing for consistent interpolation, row-lumped conservative transfer and Galerkin projection](figures/transfer-fe-methods.png)

RMS error at the target vertices against source mesh spacing, from `fuse_driver_transfer_fe_methods` on four refinement levels. Fitted observed orders: 1.93 (consistent), 1.58 (row-lumped conservative), 1.92 (Galerkin projection).

| Method | h=0.125 RMS | h=0.0208 RMS | Conservation error (all levels) |
|---|---|---|---|
| Consistent | 9.18e-03 | 2.90e-04 | at rounding (1e-15 to 1e-16) |
| Conservative | 1.91e-02 | 1.13e-03 | at rounding (0 to 3e-15) |
| Galerkin projection | 5.19e-03 | 1.68e-04 | at rounding (5e-16 to 3e-15) |

The Galerkin projection is the most accurate of the three pointwise on
this problem, and the row-lumped conservative variant the least -- the
price of lumping the mass matrix rather than solving against the full
one.

**The conservation column does not separate the three methods on this
test field, and is therefore not plotted.** The test field's own oscillatory term, `sin(2*pi*x)*sin(1.5*pi*y)`,
completes exactly one period in `x` over `[0, 1]`; the driver's own
quadrature (area times the mean of the four corner values) is the
composite trapezoidal rule on a uniform grid, and the trapezoidal rule
integrates a periodic function to spectral (machine-precision) accuracy
independent of resolution. That swallows the one part of the field whose
transfer could show a real difference between a conservative and a
non-conservative method, which is why all three operators measure
conservation error at rounding (1e-15 to 1e-17) here regardless of `h`:
the measurement cannot distinguish them on this field, not evidence that
the consistent (pointwise) operator conserves in general. The conservative
and Galerkin projection operators are still conservative BY CONSTRUCTION
(the row-sum identity above, and the Galerkin-orthogonality identity
`M_ts * 1_s == M_t * 1_t` under full coverage, respectively) -- that
guarantee does not depend on this measurement -- but demonstrating it
numerically against the consistent operator's lack of one would need a
test field without this quadrature's blind spot (a non-periodic field, or
a quadrature that is not itself exact on the oscillatory component).

Driver and data:

```{literalinclude} ../../tools/figures/drivers/transfer_fe_methods.cpp
:language: cpp
:lines: 1-28
```

Raw data: `docs/user/figures/data/transfer-fe-methods.csv`.

## A field before and after transfer

The same run's conservative transfer, at its 16x16-source to 25x25-target
level, read back at both meshes' own vertices:

![A field transferred between non-matching meshes](figures/transfer-fe-field-snapshot.png)

Raw data: `docs/user/figures/data/transfer-fe-field-snapshot.csv`.

## Distributed (partitioned operation)

Every builder above has a `_distributed` counterpart
(`build_fe_consistent_transfer_weights_distributed`,
`build_fe_conservative_transfer_weights_distributed`,
`build_fe_galerkin_projection_operator_distributed`) for the case
[](transfer-maps.md) and [](interface-transfer.md) both already describe
for their own methods: two independently partitioned, non-matching meshes
with no shared-topology ghost halo to reuse. The design mirrors
`nodal_remap_distributed.hpp`'s own choice for the identical problem:
every rank first replicates the WHOLE source field (`gather_source_field_
replica`, collective over `ParallelEnvironment::reducer`) and then locates
and evaluates against that replica exactly as the serial path does against
a local `Mesh`, trading efficiency for robustness on the same class of
problem. `gather_global_dof_values` does the matching thing for a
caller's own dof array before calling the consistent or conservative
distributed builder. The Galerkin projection's distributed builder solves
its PCG system across the real communicator: ghost updates and reductions
inside `fuse::linalg::pcg` touch remote data, so `claims().rank_local` is
always false for it, unlike the other two operators.

## Scope and known limits

- **Scalar fields only.** `components != 1` is refused,
  `E-PHYSICS-TRANSFER-COMPONENTS`; a caller still applies a built operator
  to a multi-component array afterwards (the weights do not depend on
  which component), the restriction is only on which `Variable` these
  builders may be pointed at.
- **One element topology per mesh.** `make_fe_field_source` reads element
  1's own geometry kind and uses it for every element; a mixed-topology
  mesh needs a per-element kind table this port does not have.
- **The point locator is a linear scan.** `fe::PointLocator`'s broad phase
  is a per-element axis-aligned bounding-box test, O(n_elements) per query
  rather than a spatial index's O(log n_elements) -- correct, and adequate
  for the element counts a convergence study like the one above uses, but
  a stated performance limit, not a correctness one. A `fuse::search`-backed
  broad phase is the natural follow-up; it is not implemented.
- **The Galerkin projection is not a fixed-cost operator.** Every `apply`,
  `apply_transpose`, `row_sums` and `col_sums` call runs a full PCG solve;
  a solve that exhausts `PcgOptions::max_iterations` is
  `E-PHYSICS-TRANSFER-PCG-NOT-CONVERGED`.
- **Not added to the generic operator-conformance suite.** The Galerkin
  projection's `claims()` are accurate only to the solve tolerance, not to
  round-off, so it is checked by its own test
  (`fe_transfer_galerkin_test.cpp`) rather than the suite that assumes
  round-off-exact adjoint/claims agreement.

## Errors

| Code | Raised when |
|---|---|
| `E-PHYSICS-TRANSFER-COMPONENTS` | the source or target `Variable` has `components != 1` |
| `E-PHYSICS-TRANSFER-EMPTY-MESH` | `make_fe_field_source` was given a mesh with no elements to read a representative kind from |
| `E-PHYSICS-TRANSFER-BASIS` | the `(cell kind, family, order, continuity)` combination has no matching entry in the `BasisRegistry` |
| `E-PHYSICS-TRANSFER-UNCOVERED` | a point or dof could not be located in the source, under `TransferCoveragePolicy::Refuse` (the default) |
| `E-PHYSICS-TRANSFER-GID-RANGE` | a global dof id does not fit the `double` the replica or triplet wire format carries |
| `E-PHYSICS-TRANSFER-SHAPE` | a caller's buffer length disagrees with the operator's own `rows()`/`n_local_dofs()` |
| `E-PHYSICS-TRANSFER-GATHER` | the collective replica assembly produced the wrong total dof count |
| `E-PHYSICS-TRANSFER-PCG-NOT-CONVERGED` | the Galerkin projection's PCG solve exhausted `max_iterations` |

`TransferCoveragePolicy::Zero` instead of the default `Refuse` leaves an
uncovered row all-zero and degrades `max_row_defect`/coverage tracking
gracefully rather than refusing outright.

## See also

- [](interface-transfer.md) for the backend's own 1D/general nodal
  interpolation pair, `H` and `H^T D`
- [](point-cloud-remap.md) for moving least squares, the other
  pointwise, MOAB-free method
- [](transfer-maps.md) for persisting weights (not available for the
  Galerkin projection operator, which is not weights-shaped)
- [](geometry.md) for the supermesh conservative remap this page's methods
  are compared against in spirit (both are conservative-by-construction
  on a covered region, by different constructions)
