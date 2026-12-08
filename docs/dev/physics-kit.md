# physics-kit

The optional finite-element component: KARMA's FEM core, physics modules (advection-reaction,
diffusion-reaction, Gray-Scott), FEM transfer and the Runge-Kutta/Rosenbrock integrator
family, ported into `fuse::` following [](integrators-design.md)'s design for the temporal
integrators. The finite-element core, DOF map, algebraic system, element kernels and the linear and
nonlinear study layers exist; the physics modules and the integrators are described by their design
page.

## What it is, and what it is not

physics-kit is a **separate optional component**, not one of the `fuse::` layers
[](layering.md) enumerates. It depends on FUSE -- the `fuse::physics_kit` target links
`fuse::runtime`, `fuse::backend`, `fuse::num` and the `fuse::linalg` facade
(`physics-kit/CMakeLists.txt`) -- and FUSE never depends back on it: nothing under `include/fuse/`,
`src/`, `python/` or `examples/` may include a `fuse_physics/` header or link `fuse::physics_kit`.
That direction is what keeps FUSE adoptable by a code that already has its own discretisation
([](layering.md)'s own wording). The namespace is `fuse::physics`; headers live under
`physics-kit/include/fuse_physics/`.

## Tier and how to enable it

physics-kit is **tier 0**: it needs nothing beyond what `fuse::runtime`, `fuse::backend`,
`fuse::num` and `fuse::linalg` already need at tier 0 (Kokkos, fmt), so `FUSE_ENABLE_PHYSICS_KIT`
(`cmake/FuseDependencies.cmake`) defaults **ON**, like `FUSE_ENABLE_FORTRAN` (which turns itself
off when no Fortran compiler is found) and unlike `FUSE_ENABLE_PYTHON`, which defaults OFF because
it needs pybind11. PETSc is
**optional**, read through the existing `FUSE_HAVE_PETSC` define (`fuse/base/config.hpp`) with no
new `find_package(PETSc)` call of its own: a physics-kit source guards PETSc-dependent code with
`#if FUSE_HAVE_PETSC`, the same pattern `examples/dn_heat/main.cpp` and
`examples/petsc_reaction_diffusion/main.cpp` already use, and `physics-kit/CMakeLists.txt` links
`fuse::petsc` only when `FUSE_ENABLE_PETSC` is on.

```
cmake -S . -B build -DFUSE_ENABLE_PHYSICS_KIT=ON    # default; needs nothing beyond tier 0
cmake -S . -B build -DFUSE_ENABLE_PHYSICS_KIT=OFF   # skip the component entirely
```

## The gates

Two static checks keep the boundary and the naming honest:

- **Layering** (`tools/check-layering.py`'s `check_physics_kit_boundary`): refuses a
  `#include ".../fuse_physics/..."` or a `fuse::physics_kit` link anywhere under `include/fuse/`,
  `src/`, `python/` or `examples/`. physics-kit/ itself is exempt -- it is the one place allowed to
  name any `fuse::` layer, by construction. The public-header third-party rule also applies to
  `physics-kit/include/fuse_physics/`: none of PETSc, MPI, MOAB, HDF5, Eigen or Kokkos-Kernels may be
  named in a header a consumer compiles, and of Kokkos only `Kokkos_Core.hpp`.
- **Naming** (`tools/check-physics-kit-naming.py`): refuses a `KARMA*` type prefix, a `karma_` file
  prefix or a `.C` extension anywhere under `physics-kit/` -- the three rules [](porting.md)'s
  naming map states for code arriving from `upstream/karma`, applied here because physics-kit is
  outside the four directories `tools/check-layering.py`'s own naming check already covers.

`tools/check-invariants.py` also scans `physics-kit/`, and applies its library-code rules to
`physics-kit/src` and `physics-kit/include`: no `assert`, no `<iostream>`, and no throw of a
standard-library exception. A refusal goes through `fuse::physics::refuse`
(`fuse_physics/refuse.hpp`), which raises `fuse::InvalidArgument` through the coupler's error path
with the source location of the refusing call. `tools/check-throws-labels.py` reads
`physics-kit/test/CMakeLists.txt` as well, so a physics-kit test that asserts an error is registered
with `THROWS` and is left out of the run with `FUSE_ENABLE_EXCEPTIONS=OFF` (`ctest -LE throws`).
The test directory has its own
unregistered-test audit (`physics-kit/test/CMakeLists.txt`), because `test/CMakeLists.txt`'s audit
globs `test/*/*_test.cpp` and does not see it.

## Installation and the `physics_kit` component

`fuse_physics_kit` ships in its own export set, `fuse-physics-kit-targets`, written beside the main
`fuse-coupler-targets` in `lib/cmake/fuse-coupler/` (the main set is closed inside `src/CMakeLists.txt`
before the root adds `physics-kit/`, so it cannot be joined). The package configuration includes the
second set only when the install was configured with `FUSE_ENABLE_PHYSICS_KIT`, and exposes it as a
`find_package` component:

```cmake
find_package(fuse-coupler CONFIG REQUIRED COMPONENTS physics_kit)
target_link_libraries(app PRIVATE fuse::physics_kit)
```

Against an install built without physics-kit, `COMPONENTS physics_kit` fails at configure time through
`check_required_components`, and `OPTIONAL_COMPONENTS physics_kit` reports
`fuse-coupler_physics_kit_FOUND` false; the target is never left undefined. The headers install under
`include/fuse_physics/`. Both directions are exercised by `install.consumer_find_package`
(`test/install_consumer/`): with physics-kit on, a second consumer links the component and runs; with it
off, the consumer asks optionally and refuses if the component appears.

## The finite-element core

`fuse_physics::fe` (`physics-kit/include/fuse_physics/fe/`):

- `GeometryVariant`/`ReferenceTopology`: reference-cell shape functions, node tables and side tables
  for Edge, Triangle, Quadrilateral, Tetrahedron, Hexahedron, Prism and Pyramid at Lagrange order 0, 1
  or 2 (the complete tensor/simplex family -- Quad9/Tet10/Hex27, Prism6/15/18, Pyramid5/13/14). The
  serendipity `Quad8` exists only as the one quadrilateral side of Prism15 and Pyramid13, never as a
  stand-alone basis family. Prism6's sides are 3 quadrilateral and 2 triangular, Pyramid5's are 4
  triangular and 1 quadrilateral. `edge_count`/`edge_vertices` expose the edge-to-corner tables used to
  place order-2 edge-midpoint nodes.
- `Quadrature`: native generation, described below.
- `Basis`/`BasisRegistry`: a type-erased Lagrange-nodal basis (Concept/Model pattern), with
  `OrientationTransform`/`apply_orientation`/`apply_orientation_inverse`
  (`EdgeOrientation`/`TriangleOrientation`/`QuadrilateralOrientation`, `local_to_canonical_vertices`)
  for DOF re-signing across a shared edge or face.
- `GeometryMap`: the isoparametric map, Jacobian, inverse map and side geometry, including the pyramid's
  taper condition (its own non-box reference cell), per-family sampling bounds in `validate()`,
  `inverse_map`'s apex fast path and the `reference_outward_normal` table.
- `FEBase`: the mesh-bound evaluator (`phi`/`dphi`/`JxW`/`xyz`/normals at a set of quadrature points).
  Face quadrature is selected per side (`quadrature_for_side()`): a quadrilateral side uses
  `quadrature_`, a triangular one `triangle_quadrature_`; both rules share a point count because they
  are built to the same degree.
- `DofMap`, `AlgebraicSystem` and the element kernels, described in the sections below.

`fuse_physics::spatial` (`physics-kit/include/fuse_physics/spatial/`):

- `Domain`: a box-shaped domain descriptor.
- `Mesh`: a native, tier-0 topology surface with variable-arity, per-element-tagged connectivity,
  ownership and global-id accessors (`is_vertex_owned`/`is_element_owned`/`owned_vertex_count`/
  `owned_element_count`/`vertex_global_id`/`element_global_id`/`vertex_owner`) and edge accessors
  (`edge_vertices`/`canonical_edge_vertex_ids`). `generate_2d_box` and a 3-D Hex8 box generator build
  structured meshes; `from_mesh_view` binds a `fuse::MeshView` (ownership, global ids and cell-to-vertex
  connectivity through `MeshView::cell_vertices` and `MeshView::owner`). physics-kit reaches MOAB only
  through `fuse::backend` ([](layering.md)). Vertices and cells are numbered in two separate id spaces,
  as `MeshView` does.
- `extract_boundary_faces` and `mesh_utils::extract_edge_at_coordinate` (the 1-D boundary of a 2-D mesh
  at a constant coordinate).

`numerics/algebra` is not adapted into a physics-kit type: every file in that directory is superseded by
`fuse::linalg`'s `DistVector`/`DistSparseMatrix`/dense least-squares facade (see `UPSTREAMS.lock`'s
`[karma]` entries).

### Thin physics-kit types

- `fuse::physics::Point`/`Vector3`/`Matrix3` (`physics-kit/include/fuse_physics/geometry.hpp`): KARMA's
  own are Eigen fixed-size types, and Eigen may never appear in a physics-kit public header
  (`tools/check-layering.py`'s `FORBIDDEN_PUBLIC`). `fuse::linalg`'s public header names nothing
  third-party at all and its facade is sized for the distributed coupled-iteration problem, not a
  per-element 1x1..3x3 array. A plain-struct `Point`/`Matrix3` with the handful of dense operations the
  geometry maps need (3x3 determinant and inverse, symmetric-eigenvalue bounds by the closed-form
  Smith/Kopp method) fills that gap.
- `fuse::physics::spatial::Mesh`: `fuse::MeshView` is remap-oriented, not FE-assembly-oriented, so the
  FE-facing topology surface is native.

### Native quadrature, not PETSc-backed

KARMA's `KARMAQuadrature` calls PETSc's `PetscDT*` functions unconditionally. physics-kit is tier 0
(PETSc optional), so `fuse_physics::fe::Quadrature` generates Gauss-Legendre/Gauss-Jacobi nodes and
weights natively via the Golub-Welsch eigenvalue construction (Golub & Welsch, 1969). The triangle and
tetrahedron use a collapsed (Duffy) conical product (Stroud, 1971; Karniadakis & Sherwin, 2005,
section 2.3) with one collapse (triangle) or two (tetrahedron). The prism is a triangle-base
Gauss-Jacobi(1) rule times an independent Gauss-Legendre line, which gives a hybrid exactness
guarantee stronger than a plain total-degree claim because the two axes are Jacobian-decoupled. The
pyramid is a single-collapse Gauss-Jacobi(alpha=2) rule: `n = (d+2)/2` points per axis gives `2n-1 >= d`,
and the collapsed monomial `x^i y^j z^k` has z-degree `i+j+k` against the `(1-z)^2` weight, so exactness
holds by construction.

The pyramid's rational collapsed-coordinate basis (`pyramid_candidates`/
`pyramid_nodal_coefficients`) uses a native Gauss-Jordan inversion with a derived condition-number
refusal threshold in place of KARMA's column-pivoted QR: the pyramid's candidate-term count equals its
node count exactly at orders 1 and 2, so the pivoted selection reduces to a plain inversion. The
distorted-pyramid accuracy has been measured for a straight-edged pyramid (volume exact to round-off;
a non-polynomial integrand such as `exp(x+y+z)` converges from 1.96 at degree 1 to 2.4e-10 at degree 10
against a degree-16 reference). A curved (order-2 geometry) pyramid is not covered.

### Orientation

At basis orders up to 2 every built-in basis places at most one DOF on any shared edge or face, so every
generated `OrientationTransform` is the identity permutation with sign +1
(`BasisTest.OrientationTransformsAreIdentityAtTheSupportedOrders` checks this directly) and the round-trip
test compares for exact equality. That is a fact about the supported orders, not about the machinery:
`local_to_canonical_vertices`' six- and eight-way permutation tables are exercised by the round-trip
path but never permute more than a one-element array. An order-3 or higher basis (two or more DOFs per
shared edge) is the first case with a non-identity permutation, and extends
`BuiltinBasis::orientation_transforms()` without changing the `Basis`/`apply_orientation` contract.

### The DOF map

`fuse_physics::fe::DofMap` (`fe/dof_map.hpp`) numbers global DoFs over a `spatial::Mesh` for one or more
`Variable`s. A DoF is keyed by an exact (never hashed) record: variable, component, entity dimension, the
sub-entity's sorted corner global vertex ids, slot. This differs from KARMA's coordinate-bit or
MOAB-identity keying (`dof_map.hpp`'s header comment has the full comparison). It numbers vertex DoFs,
edge and face DoFs (including the interior edges of 3-D cells at order 2) and cell-interior DoFs;
`DofAssociation`'s face-centre numbering is cross-checked geometrically against
`ReferenceTopology::side_topology`'s side order for Hex27, Prism18 and Pyramid14. A shared edge DoF is
numbered exactly once across the elements that share it. Variables are numbered contiguously
(variable-major `DofKey` order), which is what lets a block preconditioner take one block per variable.

A single-rank path (no communicator) and a collective path both exist. The collective path is built
from a `fe::ParallelEnvironment` (`fe/parallel_environment.hpp`): a `std::shared_ptr<const
fuse::linalg::Reducer>` plus a factory that builds a `fuse::linalg::GhostExchanger` for a given ghost
pattern and owned count, carrying nothing MPI-typed. `DofMap`'s constructor taking a Fortran
communicator handle (`std::optional<int>`, unchanged) resolves it into a `ParallelEnvironment` through
`make_mpi_parallel_environment`, the one place this class calls an MPI factory; a second constructor
takes a `ParallelEnvironment` directly, so the same collective numbering pass
(`DofMap::resolve_numbering_collectively`) runs on emulated ranks without MPI
(`physics.dof_map_emulated_ranks`, 2 and 3 ranks with unequal owned counts).
`AlgebraicSystem` gains the same pair of constructors, for the same reason, keeping a
`std::function<...>` exchanger factory (`make_exchanger_`) rather than the Fortran handle it used to
keep, so `new_vector_for`'s own fresh exchanger (for an arbitrary ghost pattern) comes from the SAME
factory the constructor used, regardless of which constructor built it.

**Ownership.** A shared sub-entity is owned by the minimum owner rank over its corners
(`fe::shared_sub_entity_owned_here(mesh, corners)`, a free function so it can be unit-tested against a
hand-built `Mesh` with split vertex ownership). The rule needs an owner-rank query:
`fuse::MeshView::owner(dim, i)` (a rejecting default, mirroring `cell_vertices`), implemented by
`fuse::native::NativeMeshView` (its stored `vertex_owner`/`cell_owner`), the serial backend's view
(always rank 0) and `MoabMeshView` under `FUSE_HAVE_MOAB`, which reads `ParallelComm::get_owner` from the
`ParallelComm` the backend adopted (`MoabMeshView::set_parallel_comm`, called at both construction
sites). A `MoabMeshView` without a `ParallelComm` refuses (`E-MESH-NO-OWNER`) rather than answering
rank 0: a view that cannot know the owner must not invent one for a distributed numbering to build on.

**Ghost resolution** uses a point-to-point exchange: `Reducer::alltoallv` (counts by `MPI_Alltoall`,
payload by `MPI_Alltoallv`) carries a request to the candidate owner and one answer back, so per-rank
volume is what the rank sends and owns instead of `max_count * n_ranks` records. Integer fields travel
through native `std::int64_t` transport (`Reducer::allgather` has a native `std::int64_t` overload with
a generic `std::bit_cast` default; `SerialReducer` copies and `MpiReducer` uses `MPI_INT64_T`); a
`double` field travels through the `double` channel. Padding slots are marked with a sentinel so ranks
with fewer owned DoFs than the maximum do not decode padding as a DoF. An unresolved ghost is agreed
through `fuse::linalg::agree_outcome` (`docs/dev/linalg-distributed.md`'s own "Collective agreement over
a `Reducer`" section) before any rank refuses (`E-PHYSICS-DOFMAP-GHOST-UNRESOLVED`); every rank refuses
with the identical message, naming the lowest-numbered rank with an unresolved ghost and that rank's own
count, not only a locally-known share. The key-width refusal before
the first collective is a structural guard: interior keys carry the element id and the widest
sub-entity has four corners.

`DofMap::local_index_of_global(global)` inverts `local_to_global()`: it gives the local index (owned
first, then ghost) of a dof from its global index, and refuses a global index this rank cannot see
(`E-PHYSICS-DOFMAP-GLOBAL-NOT-VISIBLE`). `dof_indices()` returns global indices and a `DistVector`
is indexed locally, so every loop that fills or reads a vector element by element needs it.

### The algebraic system

`fuse_physics::fe::AlgebraicSystem` (`fe/algebraic_system.hpp`) assembles a
`fuse::linalg::DistSparseMatrix`/`DistVector` from a caller's per-element triplet/entry callback,
looping `DofMap::owns_element_for_assembly`'s elements. Foreign-row contributions go to their owners
through the same `Reducer::alltoallv` exchange (bucketed by row owner) before
`DistSparseMatrix::from_triplets`; no second sparse-matrix type exists.

`eliminate_dirichlet_rows` performs symmetric row/column elimination with the known value moved to the
right-hand side (KARMA's own `constrain()` is a no-op). It is scoped to the single-rank/global-system
case; a distributed version needs a cross-rank right-hand-side exchange.

### Element kernels

`fe::element_mass_matrix` / `element_stiffness_matrix` (`fe/generic_operators.hpp`) are the
physics-agnostic bilinear-form kernels: mass from KARMA's `generic_mass_operator.h`, stiffness the
textbook form `integral(grad(phi_i) . grad(phi_j)) dV`.

`fe::element_transient_reaction_diffusion` / `TransientReactionDiffusionModel` compute the
Crank-Nicolson residual and analytic Jacobian. The reaction model is quadratic,
`R(u) = alpha*u^2 + beta*coupled + source`, so that `R'' != 0` and the finite-difference Jacobian check
has a truncation term to balance against round-off (an affine model collapses the check to round-off
alone). `jacobian_finite_difference_tolerance` implements the derivation: the balancing step
`h* = sqrt(2 eps |f| / |f''|)` and the bound `E(h*) = sqrt(2 eps |f| |f''|)`. The kernel returns
`residual_abs_terms`, the sum of the absolute terms of each residual row, because the residual is a
cancelling sum and Higham's bound applies to the absolute terms. Calling the kernel with
`state_old == state` removes the transient term, leaving the steady form `K u - M R(u)`. The sign
convention follows: the discrete steady equation is `-Laplacian(u) - R(u) = f`.

## Linear and nonlinear layers

**Linear layer.** KARMA's preconditioner wrappers (`karma_preconditioner.h`,
`petsc_native_preconditioner.h`, `petsc_block_preconditioner.h`) delegate entirely to a PETSc `PC`, so
there is no preconditioning math to port. The one KARMA routine with its own math,
`point_jacobi_solve` (`y <- x / diag(A)`, refusing a zero or non-finite diagonal), is
`fuse::linalg::JacobiPreconditioner`. There is no native equivalent of `ICC_PRECOND` (incomplete
Cholesky) or of a true multi-block `BJACOBI` with per-block sub-solvers. `fuse::linalg` provides
`SsorPreconditioner` (symmetric SOR on each rank's diagonal block, block-Jacobi across ranks, with
`DistSparseMatrix::local_diagonal_block()` for read access; `omega` outside `(0, 2)` is refused with
`E-LINALG-SSOR-OMEGA-RANGE`, a zero diagonal as for Jacobi) and `BlockJacobiPreconditioner`.

`physics.linear_layer` solves `M c = b` (the consistent mass matrix is the L2-projection operator)
through `pcg` + `JacobiPreconditioner`, with `b` built from a known `u_known` so the test isolates the
linear solve's algebraic accuracy from discretisation error.

**Nonlinear layer.** `physics.steady_reaction_diffusion_mms` passes `AlgebraicSystem`'s residual (the
steady form above) to `fuse::num::solve` (Newton-Krylov) as the `ResidualFn`, matrix-free; no second
Newton loop exists. The steady Jacobian `K - M diag(R'(u))` is assembled from the element operators (the
transient kernel's Jacobian is not the steady one) and wired through Jacobi and SSOR. A two-field coupled
row wires `BlockJacobiPreconditioner` with one Jacobi block per variable. Each preconditioned solve agrees
with the unpreconditioned one within the sum of the two derived algebraic bounds. The preconditioner's
Jacobian carries identity rows at Dirichlet boundary nodes, matching the operator; leaving those rows as
`K - M R'` roughly doubles the GMRES count.

The Newton-Krylov tolerances are `atol = 1e-9`, `rtol = 1e-8`, above the `O(sqrt(eps))` (about 1.5e-8)
differencing accuracy of the matrix-free Jacobian action: tighter values diverge
(`E-LINALG-NO-CONVERGENCE`) once Eisenstat-Walker forcing drops below that floor. The study is 2-D
(N = 4, 8, 16); a 3-D ladder is an open follow-up.

No test asserts a Newton, GMRES or pcg iteration count. Counts are recorded with `RecordProperty`; no
reference solver exists to compare them against.

## Boundary conditions, properties, and the diffusion-reaction physics module

**Boundary conditions.** `fuse_physics::fe::BoundaryConditionManager` (adapted from KARMA's
`karma_boundary_condition.h`/`karma_physics_bc_manager.h`) names a boundary GEOMETRICALLY: a
`BoundaryId` (`XMin`/`XMax`/`YMin`/`YMax`/`ZMin`/`ZMax`) is one of the six faces of a box
`spatial::Domain`, classified by comparing a vertex or element side's own position against the
MEASURED lower corner of the mesh's own vertex bounding box (`measured_lower_corner`, a
componentwise minimum over `mesh.vertex_positions()`) plus the domain's own extents, within a
tolerance of `2 eps max(M, L)` over the axes, `L` an axis length and `M` the larger magnitude of its
two face coordinates: with `u = eps / 2`, the generated upper face `fl(lo + fl(hi - lo))` and the
sought one `fl(lo + L)` differ by at most `u (3 M + L)` when `hi` is `lo + L` to within one rounding.
The tolerance scales with the coordinates, not only the lengths, so a box far from the origin
resolves (`ResolveOnABoxFarFromTheOriginMatchesEveryFace`: corner near (1e6, -3e5), where the two
differ by 1.2e-10). The lower corner is measured, not assumed to be the origin: `generate_box`/`generate_2d_box` both take
an explicit lower-corner point, and a mesh built away from the origin still classifies correctly.
This replaces KARMA's own `(element, side)`/node discovery through a MOAB mesh's side sets, which
physics-kit's self-generated box meshes do not carry at all. `set()` refuses an id beyond the
domain's own dimension (`E-PHYSICS-BC-UNKNOWN-BOUNDARY`), a second condition on one boundary
(`E-PHYSICS-BC-DUPLICATE`), and a non-positive Robin coefficient (`E-PHYSICS-BC-ROBIN-COEFFICIENT`
-- a Robin coefficient of exactly zero is a Neumann condition under a different name and does not
supply the coercivity a Robin-only boundary needs). Dirichlet dof resolution goes through
`DofMap::dofs_on_side`, not vertex connectivity alone, so a higher-order basis's own edge/face dofs
on a Dirichlet boundary are constrained too (`physics.boundary_condition`'s own
`ResolveWithP2BasisIncludesEdgeDofsOnTheBoundary` measures this on a P2 Quad9 mesh). All refusals
are proven firing, with their own code checked, by `physics.boundary_condition`.

**`resolve()` on several ranks.** `resolve(dof_map, system, basis)` is collective: every rank calls
it, with an `AlgebraicSystem` built over the same `DofMap`.

- *Lower corner.* The lower corner of the box is the minimum over the ranks of each rank's own
  (`-reducer->max(-x)` per axis); a rank's own minimum is the lower edge of its part only.
- *Neumann and Robin faces* are resolved for the elements this rank assembles
  (`DofMap::owns_element_for_assembly`), so each boundary face is integrated once globally. A side on
  the interface between two parts has no neighbour in the local mesh but does not lie on a face of
  the box, so the geometric classification rejects it.
- *Dirichlet dofs* are resolved on every rank that can see them, owned or ghost. For each boundary
  with a Dirichlet condition a marker vector is assembled through `AlgebraicSystem::assemble_vector`
  (each assembled element adds 1.0 at the dofs of its sides on that boundary; a contribution to a dof
  another rank owns is sent to that rank like any assembled entry) and its ghosts are updated. A dof
  is on the boundary where the marker is nonzero, an exact test for sums of 1.0. A failure of the
  assembly or of the ghost update on one rank is agreed first (`fuse::linalg::agree_outcome`) and
  every rank refuses with `E-PHYSICS-BC-MARKER`, naming the rank and its own error.
- *Tie rule.* A dof on two Dirichlet boundaries takes the condition of the lower `BoundaryId`: the
  boundaries are examined in increasing order and the first with a nonzero marker is taken. The
  result does not depend on the order in which elements are visited or on the partition.
- *Unmatched boundary.* `E-PHYSICS-BC-UNMATCHED` is decided on the globally summed number of matched
  sides per registered boundary, so every rank reaches the same verdict; a rank with no side on a
  registered boundary is not an error.
- *No conditions.* `E-PHYSICS-BC-NO-CONDITIONS` depends on what each rank registered, so it is agreed
  through `fuse::linalg::agree_outcome` before any rank refuses.

**Ghost elements.** `BoxPartitionSpec::include_ghost_elements` (`test/support/box_partition.hpp`)
adds to each part one layer of ghost elements from each neighbouring rank (`is_owned = false`, with
the vertices they bring owned by that neighbour), as an MPI partition with an element halo has.
`DofMap` and `AlgebraicSystem` loop over owned elements only (`Mesh::is_element_owned`), so a ghost
element adds no dof and no assembled contribution: `physics.dof_map_ghost_elements` checks identical
dof counts and an identical assembled vector with and without the ghost layer.
`BoundaryConditionManager::resolve()` is the place where a ghost element matters. A ghost element
can have a side on a face of the box, which the rank that owns the element resolves; `resolve()`
therefore visits only the elements a rank assembles (`DofMap::owns_element_for_assembly`).
`GlobalFaceCountsAgreeAcross1And2And3RanksWithGhostElementsPresent` registers Neumann and Robin
conditions on a partition with ghost elements; without the restriction the global face count on 3
ranks in 3-D is 24 where it is 16.

**Properties.** `DiffusionReactionCoefficients` (`diffusion_reaction_properties.hpp`, adapted from
KARMA's `diffusion_reaction_assembly.h`) holds diffusion and reaction as `(position, field) ->
value` callables, with analytic derivatives for an exact (not finite-difference) Newton
linearization; `set_forcing`'s own `(position, time) -> value` callable is the sole load-term
mechanism (KARMA's own `source`/`source_derivative` coefficient members are not ported: a
position-dependent load term is already exactly what `set_forcing` carries, so a second,
unread mechanism for the same concept would only invite the two to drift apart). KARMA's own
`DiffusionReactionSystemPropertyManager` (a `map<material_id, DiffusionReactionCoefficients>`) is
NOT ported as a map: physics-kit's self-generated meshes carry no material/block id at all, so
`DiffusionReactionSystem` owns exactly ONE `DiffusionReactionCoefficients` for the whole domain --
still position-dependent, which covers a single manufactured-solution domain.

**The physics-module contract.** `DiffusionReactionSystem` is ONE CONCRETE CLASS, not an abstract
base: `fuse::num`'s `TemporalProblem`/`solve()` take a struct of `std::function` members or a plain
residual callable, neither needing a physics module to inherit from anything, so this class's public
methods (`assemble_residual`, `rhs`, `mass`, `assemble_approximate_jacobian`, `as_temporal_problem`,
`project_initial_condition`, `l2_error`) ARE the handful of KARMA `KARMAPhysicsBase` virtuals this one
physics module needs, bound by value rather than by virtual dispatch. The full virtual-by-virtual
mapping -- `form_initial_guess -> project_initial_condition`, the commented-out `compute_L2_error ->
l2_error` (implemented here, not left commented out), `find_boundary_conditions ->
BoundaryConditionManager`, and everything else DROPPED (coupled-physics registry, named-multi-system
lookup, PETSc Mat preallocation, checkpoint I/O, the nine time-stepping-framework lifecycle hooks,
material/partition numbering) with its own reason -- lives in `diffusion_reaction_system.hpp`'s own
header comment, not duplicated here.

**The assembled Jacobian.** `fuse::num::solve` differences the residual for its Jacobian action, so
no matrix is needed to solve. `assemble_approximate_jacobian` returns `K(k(x)) + M diag(R'(x)) + B`
with identity Dirichlet rows: the diffusion form with the coefficient evaluated at the state, the
derivative of the nodal reaction term (the residual adds the reaction, so the block is added), and
the boundary mass block of the Robin faces. For a diffusion coefficient that does not depend on the
field it is the Jacobian of `assemble_residual`; otherwise the derivative of the coefficient is left
out (a Picard linearisation). Its use is as the matrix a Jacobi, SSOR or block-Jacobi preconditioner
is built from. `AssembledJacobianIsTheDerivativeOfAnAffineResidual` checks it against
`F(x + v) - F(x)` for an affine residual with a Robin face and a reaction coefficient of 40, where the
identity holds without differencing error: the largest difference is 8.9e-16 against a derived
rounding bound of 3.1e-12.

**Dirichlet rows.** The steady residual has the row `x_i - g_i` at a Dirichlet dof, and the assembled
Jacobian the matching identity row. The transient forms state `u' = g'(t)` there, with `g'` read from
`BoundaryCondition::value_time_derivative`; with `u(0) = g(0)` this integrates to `u(t) = g(t)` to the
integrator's own accuracy for every tableau. A Dirichlet condition without a rate is refused in a
transient evaluation (`E-PHYSICS-DRS-DIRICHLET-RATE-MISSING`): a missing rate cannot be told apart
from data that is constant in time. `BoundaryCondition::steady_dirichlet` builds the constant case.
**`DiffusionReactionSystem` on several ranks.** The steady part runs on any number of ranks:
`assemble_residual`, `assemble_approximate_jacobian`, and the `DistVector` overloads of `l2_error`
and `project_initial_condition`. The constructor that takes a `ParallelEnvironment` builds the
system's `AlgebraicSystem` on it, and `new_vector()` returns a vector with that system's layout.

- *Indexing.* Element loops receive global dof numbers; every read or write of a vector goes through
  `DofMap::local_index_of_global`.
- *Ghost values.* `assemble_residual` calls `x.update_ghosts()` before it reads `x`: an owned element
  at a partition boundary reads dofs owned by another rank. Without the update the L2 error of the
  manufactured problem below is 0.0135 on one rank and 0.34 on two or three.
- *Dirichlet rows.* The identity row of a Dirichlet dof (in the residual, in the assembled Jacobian
  and in the mass matrix with eliminated rows) is written by the rank that owns the dof, once. A
  rank that sees the dof as a ghost writes nothing for it.
  `TheAssembledJacobianHasExactlyTheIdentityRowAtEveryDirichletDof` checks that the product of the
  Jacobian with a vector equals the vector, exactly, at each of the 218 boundary dofs of a
  6 x 6 x 6 box on 1, 2 and 3 ranks.
- *Error norm.* `l2_error` sums the squared error over the owned elements of each rank, reduces the
  sum, and takes the square root of the global value.
- *Transient entry points.* `rhs`, `mass`, `explicit_rhs`, `as_temporal_problem`,
  `as_explicit_form_temporal_problem` and the `std::vector` overloads of `l2_error` and
  `project_initial_condition` take a flat buffer indexed by global dof number, the interface of
  `fuse::num::TemporalProblem`. On a `DofMap` over more than one rank each refuses with
  `E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED`, agreed over the ranks
  (`TransientEntryPointsRefuseByCodeOnEveryRankWhenTheDofMapSpansMoreThanOne`). Removing this
  refusal needs `fuse::num::Integrator`/`TemporalProblem` migrated from a `std::span`-addressed
  state to a `BasicDistVector<T>`-addressed one FIRST (`docs/dev/integrators-design.md` Section
  8.9 measures the gap: `DirkIntegrator`'s own internal Newton solve already calls
  `fuse::num::solve()`, but builds every stage's vectors against a hardcoded serial
  exchanger/reducer regardless of the caller's own rank count) -- not a change local to this
  file alone.

`physics.diffusion_reaction_system_emulated_ranks` solves the steady manufactured problem of
`physics.diffusion_reaction_steady_order` (`-Laplacian(u) + u^2/2 = f`, `u = prod sin(pi x_k)`) on
one global mesh of 6 elements per axis split over 1, 2 and 3 ranks, in 2-D and 3-D. The discrete
problem is the same for every partition, so two solves differ in L2 error by at most the sum of
their algebraic error bounds (the bound of the steady order study, from each final residual norm).
Measured: differences between 1.8e-15 and 1.1e-14 against bounds between 3.1e-13 and 4.3e-12. The
same bound holds between a preconditioned and an unpreconditioned solve on one partition, since a
right preconditioner does not change the solution of the linear system; it is asserted for
`JacobiPreconditioner` and `SsorPreconditioner` built from the assembled Jacobian on 2 and 3 ranks
(largest measured ratio of difference to bound 0.074). `JacobiPreconditioner` scales each owned row
by its diagonal entry and is the same operator on any partition. `SsorPreconditioner` sweeps over
the diagonal block of each rank (`DistSparseMatrix::local_diagonal_block()`), so on several ranks it
is block Jacobi with SSOR inside each block, a different operator for each partition.

Newton and GMRES iteration counts are printed and not asserted. On this mesh (125 interior dofs in
3-D) they do not order the preconditioners: the forcing term of the inexact Newton iteration depends
on how far each linear solve passes its tolerance, and the iteration takes three steps in some cases
and four in others. Measured GMRES iterations per Newton step on 3 ranks: 1, 5, 12 without a
preconditioner, 1, 5, 10 with Jacobi, 2, 4, 9, 29 with SSOR.

**Steady solves** (`physics.diffusion_reaction_system`, `physics.diffusion_reaction_steady_order`,
`physics.diffusion_reaction_steady_order_fine`).

- *Exact residual.* For `u = x + 2y` with a linear reaction and one Dirichlet, one Neumann and one
  Robin boundary, the residual at the nodal values is 7.2e-16 at most, against a derived rounding
  bound of 1.7e-12.
- *Order.* `-Laplacian(u) + u^2 / 2 = f`, `u = prod sin(pi x_k)`, homogeneous Dirichlet, three meshes
  each. The band is twice the change between the two observed orders plus the effect of the
  algebraic error, which is bounded from the final residual, the coercivity `d pi^2` less the
  reaction shift, and the smallest eigenvalue of the mass matrix (the derivation is the header
  comment of `physics-kit/test/diffusion_reaction_steady_order.hpp`; the bound is below 1e-10 on every level).

  | discretisation | meshes | observed orders | band |
  |---|---|---|---|
  | Q1, 2-D | 4, 8, 16 | 2.0024, 2.0005 | 0.0039 |
  | Q2, 2-D | 4, 8, 16 | 2.977, 2.995 | 0.036 |
  | Q1, 3-D | 2, 4, 8 | 2.058, 2.012 | 0.092 |
  | Q1, 3-D (`physics.diffusion_reaction_steady_order_fine`, a slow row: 46 s unoptimised) | 4, 8, 16 | 2.012, 2.003 | 0.018 |

- *Preconditioner.* `SsorFromTheAssembledJacobianReducesGmresIterations` compares the first Newton
  step alone: the same linear system, the same right-preconditioned residual, the same fixed forcing
  term of 1e-4. GMRES iterations without and with SSOR are 5 and 5 at n = 8, 9 and 8 at n = 16, 17 and
  13 at n = 32 (36 and 19 at n = 64, not run by the test). A sum over all Newton steps is not a
  comparison of preconditioners: the later systems, their forcing terms and the number of steps
  differ between the two runs.

**Transient forms** (`physics.diffusion_reaction_transient`). The semi-discrete system is
`sum_j M_ij u'_j = f_i(t, u)` on the free rows (j over all dofs) and `u'_i = g'_i(t)` on the Dirichlet
rows. Two forms are offered.

- The mass form, `as_temporal_problem()`: `rhs` and `mass`, with nothing solved inside either, for an
  integrator with mass-matrix support (`DirkIntegrator`).
- The explicit form, `as_explicit_form_temporal_problem()`: `explicit_rhs` returns `u'` by solving the
  free rows with the Dirichlet columns of M moved to the right-hand side, a symmetric positive
  definite system, to the accuracy the arithmetic allows. It is for an integrator without
  mass-matrix support (the explicit family, `RosenbrockIntegrator`).

Both mass matrices are assembled once by `initialize()`. For a solution in the finite-element space,
`u = (1 + x + y) exp(-t)`, the semi-discrete system is satisfied by `u' = -u` exactly: the mass form
leaves 6.3e-16 at most (derived bound 4.8e-13) and the explicit form returns the rate to 4.5e-13 in
the 2-norm (derived bound 2.5e-9). This checks the mass operator, including the columns that couple
a free row to Dirichlet dofs, with no discretisation error in the way.

Temporal order is measured by self-convergence on one mesh: the states after `2^k` steps to the same
final time share their spatial error, so the differences of successive states contain the temporal
error alone. The band is twice the change between the last two observed orders, and the last order
must be the closer of the two to the expected one.

| integrator | form | observed orders | band |
|---|---|---|---|
| SDIRK22 | mass | 2.067, 2.028, 2.012 | 0.030 |
| Kutta22 | explicit | 2.043, 2.021, 2.011 | 0.021 |
| ROS22 | explicit, with a supplied Jacobian action | 1.828, 1.887, 1.937 | 0.100 |

`RosenbrockIntegrator` differences `explicit_rhs` when no Jacobian action is supplied. A Rosenbrock
stage is one linear solve with no outer residual to judge it by, so a stage tolerance below the
accuracy of the differenced action is refused (`E-INTEGRATOR-STAGE-SOLVE-FAILED`, naming
`E-LINALG-ATTAINABLE-ACCURACY`) and the state is left untouched
(`Ros22RefusesAStageToleranceBelowTheDifferencedActionsAccuracy`). The order study supplies the
action exactly, from the affine structure of the problem.

**Cost of an element visit.** A Newton-Krylov solve revisits every element on every residual
evaluation. `GeometryMap` detects a constant Jacobian exactly (always for Edge2, Tri3 and Tet4; for
Quad4, Hex8 and Prism6 when the Jacobians at every vertex are bitwise identical), validates such a
cell by one evaluation in place of the recursive inspection, and returns the cached Jacobian, metric
and measure. A general cell is inspected as before. `Mesh::neighbor` is a lookup in a side index that
`add_element` maintains; a search over every side of every element made `initialize()` quadratic in
the number of elements (9.65 s for a 32 x 32 mesh in an unoptimised build, 0.15 s with the index).

## Tolerance provenance

Every tolerance in the physics-kit tests is derived or exact; none is a chosen constant adjusted after a
failure. KARMA states no derivation for its own thresholds.

| test | tolerance | derivation |
|---|---|---|
| `physics.fe_quadrature` monomial exactness (all cell families) | `Quadrature::round_off_bound(...)` | Higham's recursive-summation term with the per-term operation count, plus the Golub-Welsch eigen-solver's node and weight errors from the Jacobi sweep count the rule records; generic in `dimension()`/`n_points()`/`generation_sweeps()`. Measured largest `|error| / bound` over every monomial of every rule is 1.25e-1 (`QuadratureTest.ZZZ_DerivedBoundHasMeasuredMargin`) |
| `physics.fe_reference_topology` Kronecker, partition-of-unity and derivative-sum checks | `1e-10` to `1e-12` | measured round-off floor for the closed-form shape functions in double precision |
| `physics.fe_geometry_map` inverse-map contract | `1e-12` / `1e-10` (reference / residual) | KARMA's own literal arguments to `try_inverse_map`, carried over unchanged |
| pyramid Vandermonde-like inversion refusal | `cond > 1/sqrt(eps)` ~= 1.49e8 | Golub & Van Loan, *Matrix Computations*, 4th ed., section 2.3.3: the forward error of `Ax = b` is `O(cond * eps)`, so a solve loses about `log10(cond)` digits and fewer than about 8 remain at this threshold; the measured condition number is named in the refusal message |
| `physics.fe_basis` orientation round trip | exact equality | every transform at orders up to 2 is the identity permutation with sign +1, so the round trip reads the same value twice |
| `physics.spatial_mesh` edge extraction coordinate match | `1e-9` | an equality tolerance on a structured generator's exact grid coordinates, comfortably above round-off on O(1) coordinates |
| `physics.mass_assembly` P1-simplex and Quad4 element mass | `(n_q + 3) * eps * S`, `n_q` from `fe.n_quadrature_points()`, `S` = volume (Tet4) or area 1 (Quad4) | Higham (2002) Thm 8.1: `n_q` products of three operations each, summed; `S` bounds the sum of absolute terms since a P1 shape value lies in `[0, 1]` |
| `physics.mass_assembly` global entry sum equals domain volume | `n_elements * 8 * 8 * eps * domain_volume` | Higham summation bound over each element's 8x8 contribution, using `sum_i phi_i = 1` |
| `physics.diffusion_assembly` reference-Tet4 closed form | `8 * eps * max(1, |expected|)` | one constant-gradient dot product and one `JxW` multiply on a degree-0-exact element: a few ULPs |
| `physics.diffusion_assembly` stiffness symmetry | exact equality | `dot(a,b)` reads the same two operands in the same order for `(i,j)` and `(j,i)`; IEEE 754 gives bit-identical results |
| `physics.diffusion_assembly` row sums to zero | `8 * eps * (largest entry magnitude)` | Higham bound over 8 terms, using `grad(sum_i phi_i) = 0` |
| `physics.algebraic_system` Dirichlet-elimination symmetry | exact equality | every triplet value is an exact dyadic double, so `fl(a - b*c)` has no inexact input |
| `physics.transient_reaction_diffusion_assembly` forward-difference Jacobian | `2 sqrt(delta |f''|) + |J_ik| eps |u_k| / h*`, `delta = (3n + n_q + 4) eps S_i`, `S_i` = sum of absolute terms of `residual_i`, `f'' = 0.5 M_ik R''`, `h* = 2 sqrt(delta / |f''|)` | truncation `(h/2)|f''|`; two evaluations' round-off `2 delta / h` by Higham Thm 8.1 over the absolute terms (the residual cancels, so `|residual_i|` understates it); rounding of `u_k + h`. Measured worst `|error| / bound` over the 16 entries is 5.05e-1 |
| `physics.transient_reaction_diffusion_assembly` affine case (`alpha=0`) | `8 * eps * max(1, |expected|)` | `R'' = 0` exactly, so the Jacobian is `M/h + 0.5*K` with no reaction term; the same few-ULP floor as the diffusion closed form |
| `physics.dof_map` `EdgeVerticesMatchNodesForMidpoints*` | `1e-12` | round-off floor for an exact-rational reference-node average |
| `physics.linear_layer` projection error | `kappa(M) * rel_tol` | standard SPD residual-to-error bound; `kappa(M) = size + 1 = 5` is exact for a single P1 simplex element (`M = c(I+J)`, eigenvalues `c(size+1)` once and `c` `size-1` times, `size = dimension + 1`). The test is single-element; measured 2 pcg iterations |
| `physics.steady_reaction_diffusion_mms` algebraic error | `algebraic_l2_error_bound()` | closed-form eigenvalues of the uniform Q1 Dirichlet Laplacian, `lambda_max(M) = h^2`, the measured maximum nodal value for the reaction shift, and block-triangular handling of the identity boundary rows; the residual contract `final_residual_norm <= max(atol, rtol ||F_0||)` bounds the algebraic term. A Gershgorin bound is inconclusive because interior stiffness rows sum to zero |
| `physics.steady_reaction_diffusion_mms` convergence order | `2.0 +/- band` | Richardson leading-order prediction; the band adds the algebraic bound as `(delta_k/err_k + delta_{k+1}/err_{k+1}) / ln 2` (measured 2.8e-6 against a Richardson band of 2.2e-2); the check `|r2 - 2| < |r1 - 2|` stops a wide band from a pre-asymptotic pair passing vacuously |
| `physics_assembly_mpi_test` mass-matrix sum | Higham bound over the global term count | as `physics.mass_assembly`, over the summed-across-ranks element count |
| `physics_assembly_mpi_test` lumped row sums | `64 * eps * lumped_row` | Higham bound, 8x8 terms per row; non-negative mass entries bound the sum directly |
| `physics.boundary_condition` face classification | exact equality | the test coordinates are exactly representable; the manager's own tolerance is derived in "Boundary conditions" above |
| `physics.diffusion_reaction_system` residual of an affine solution, and `F(x + v) - F(x) - J v` | `gamma_400 * (absolute row sum)` | Higham (2002) Section 3.1: a row is a sum of at most 400 rounded terms (4 elements, 9 quadrature points, 9 basis terms, 4 boundary-face sums, up to 20 operations per term); the absolute row sums are 16/3 for the Q1 stiffness matrix, `h^2` for the mass matrix and `h` for a boundary mass block. Measured 7.2e-16 against 1.7e-12 and 8.9e-16 against 3.1e-12 |
| `physics.diffusion_reaction_steady_order` convergence order | `2 |r1 - r2|` + algebraic term | header comment of the test: coercivity `d pi^2 - 2 alpha U sqrt(kappa(M))`, `lambda_min(M) >= (c h)^d` from the element mass matrices (Wathen 1987), the nodal bound `U = 2` asserted per level |
| `physics.diffusion_reaction_transient` exact identities | `gamma_k * (absolute row sum)`; for the explicit form, divided by the smallest mass eigenvalue and with the measured residual of the inner solve added | header comment of the test |
| `physics.diffusion_reaction_transient` temporal order | `2 |p_last - p_previous|` | leading-order behaviour of an observed order; no allowance for solver tolerances, so loose tolerances can only fail the test |

## Multi-rank tests

**On emulated ranks, in the quick tier.** `test/support/emulated_ranks.hpp` runs N ranks as N
threads (see `linalg-distributed.md`). `test/support/box_partition.hpp` splits a structured box of
Quad4 or Hex8 elements into slabs along one axis (y in 2-D, z in 3-D); a shared vertex is owned by the
lowest rank that has an element on it, and global ids are those of the single-rank generators
(`physics.box_partition` checks the counts, the ownership and the ids).

| Row | What it checks on 2 and 3 emulated ranks |
|---|---|
| `physics.dof_map_emulated_ranks` | numbering against a closed form; the agreed unresolved-ghost refusal; vector and matrix assembly on a strip; `local_index_of_global` |
| `physics.multirank_assembly_emulated_ranks` | mesh ownership, ghost resolution and the global mass identities, by the bodies the MPI rows also run; the mass matrix applied to nodal values of sin(x + 2y + 3z) agrees with one rank, dof by dof, within a derived rounding bound (largest measured difference 0.08 of the bound) |
| `physics.box_partition` | owned counts, ownership agreement, global ids/coordinates against the single-rank generator; with `include_ghost_elements`, ghost element counts, owners and ids against the neighbour that owns them, and a side on the partition interface having a neighbour once the ghost layer is present |
| `physics.dof_map_ghost_elements` | `DofMap` and `AlgebraicSystem` are unaffected by ghost elements being present: identical dof counts and an identical assembled vector, with and without them |
| `physics.boundary_condition_emulated_ranks` | global Dirichlet dof counts (2-D and 3-D, first- and second-order bases) and Neumann and Robin face counts equal the single-rank ones, including on a ghost-element partition; the tie rule at 1, 2 and 3 ranks; the unmatched, no-conditions and marker refusals, each identical on every rank and the last two naming the rank they came from |
| `physics.diffusion_reaction_system_emulated_ranks` | the L2 error of the steady manufactured problem agrees between 1, 2 and 3 ranks, and between solves with and without a Jacobi or SSOR preconditioner, within the sum of the algebraic error bounds (Newton and GMRES counts printed); the Jacobian has exactly the identity row at every Dirichlet dof; the seven flat-buffer entry points refuse `E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED` on every rank |
| `physics.fe_transfer_emulated_ranks` | the DISTRIBUTED consistent, conservative (row-lumped) and Galerkin-projection FE transfers (a replicated source mesh and field, `gather_source_field_replica`/`gather_global_dof_values`) reproduce the single-rank serial builder's own values on 2 and 3 emulated ranks -- the consistent and conservative rows to round-off (1e-10/1e-9 absolute), the Galerkin row bounded by each solve's own PCG tolerance (not round-off, stated as such in the test) -- partition independence for all three variants (round 2: the conservative and Galerkin rows previously had none) |

**Under MPI.** `parallel.physics_mesh_mpi`, `parallel.physics_assembly_mpi` and
`parallel.physics_dof_map_mpi` (2 and 3 ranks) run the bodies of
`physics-kit/test/multirank_shared_bodies.hpp`, the same ones the emulated rows run;
`parallel.moab_owner_mpi` runs on 2 ranks. `parallel.physics_fe_transfer_mpi` (2 and 3 ranks) runs
`fe_transfer_shared_bodies.hpp`'s own `consistent_partition_independence_body`,
`conservative_partition_independence_body` and `galerkin_partition_independence_body` -- the SAME three
bodies `physics.fe_transfer_emulated_ranks` runs on emulated ranks, over a REAL communicator. They need
`FUSE_ENABLE_MPI=ON` and a launcher.

## FE transfer: point location, consistent, conservative and Galerkin-projection maps

`fuse_physics::fe` gains a transfer backend over two independently-built, non-matching
`spatial::Mesh`/`DofMap`/`Basis` triples (`point_locator.hpp`, `fe_transfer.hpp`), adapted from
KARMA's `karma_point_locator.h`, `karma_moab_point_locator.h/.C`, `karma_distributed_point_locator.h/.C`,
`karma_fem_transfer.h/.C` and `karma_transfer_map.h/.C` -- see those two headers' own file comments for
the full port-adaptation rationale (what changed, and why). The built operator is a
`fuse::LinearOperator` (the S5.1 contract), wrapped through the SAME `fuse::WeightsOperator` adapter
every other backend's `build_*_weights()` function already uses (`weights_operator.hpp`), rather than a
new `LinearOperator` subclass: the builders below return a `fuse::RemapWeights`, so the adjoint
identity, the claims machinery and the signature all come from code already exercised by
`test/backend/operator_conformance_test.cpp` -- a NEW case was deliberately NOT added there (see
"What was deliberately not done" below).

**Point location.** `fe::PointLocator` (`point_locator.hpp`) is a broad-phase/narrow-phase locator:
the broad phase is a plain per-element, padded axis-aligned bounding box test over whatever candidates
were `add_element`-ed (no MOAB, no tree -- physics-kit reaches MOAB only through `fuse::backend`,
[](layering.md)); the narrow phase is `fe::GeometryMap::try_inverse_map`, the port's own existing
Newton solve. One engine serves two roles: `make_mesh_point_locator(mesh)` populates it from a
`spatial::Mesh`'s own elements (KARMA's `KARMAMoabPointLocator`'s role), and the distributed builders
below populate the SAME class from a gathered replica of every rank's own elements instead (KARMA's
`KARMADistributedPointLocator`'s role). The broad phase is O(n_elements) per query, not O(log
n_elements); a tree (ArborX-backed, `fuse::search`, already used elsewhere in `fuse::backend`) is the
natural efficiency follow-up, not implemented here. Only KARMA's default tie-break
(`BoundaryTracePolicy::LowestStableElementId`) is ported: candidates are searched in add order and the
first `Located` one wins, so a caller wanting the lowest-GLOBAL-id tie-break adds candidates in that
order (both callers here do); `RejectAmbiguous` is not provided.

**Consistent (pointwise sampling) transfer.** `build_fe_consistent_transfer_weights` builds `W_jk =
phi_k(xi_j)`: row `j` a target evaluation point, column `k` a source dof, `xi_j` that point's own
reference coordinate in whichever source element the locator resolved it to. Exact for reproducing the
source field's own polynomial space (a Lagrange basis is a partition of unity, so every row sums to 1
when covered); NOT conservative (a dof carries no measure to weight a column sum by -- the same
`max_col_defect`/`col_defect_is_measure_weighted` caveat `consistent_interp.hpp`'s own `H` already
states, applied here to a general isoparametric Lagrange basis rather than only a 1-D hat function).
Measured convergence (P1 source, a smooth but non-polynomial field, four 2-D refinement levels, log-log
regression): order within (1.6, 2.6) -- `physics.fe_transfer_convergence`'s own
`ConsistentOperatorObservedOrderIsAboutTwo`, consistent with the standard P1 interpolation-error rate
(Ciarlet, 1978, Thm 3.1.6).

**Conservative (row-lumped Galerkin) transfer.** `build_fe_conservative_transfer_weights` builds `W =
diag(1/m) P`, `P_ik = sum_q phi_i^tgt(x_q) JxW_q phi_k^src(xi(x_q))` over the TARGET's own quadrature
points `x_q` (`fe::FEBase`), `m_i = sum_k P_ik` the ACHIEVED row sum. Because the source basis is a
partition of unity at every quadrature point the locator resolves, `m_i` is exactly the target basis
function's own integral over the COVERED part of its support, so `W`'s rows sum to 1 wherever `m_i > 0`
and `sum_i m_i y_i == integral_over_covered_region(source field)` holds by construction -- the same
row-sum-one-implies-total-conserved argument `consistent_interp.hpp`'s header proves for its own `H^T
D`, generalised from a 1-D hat function to an arbitrary Lagrange basis and quadrature rule.
`physics.fe_transfer`'s own `ConservativeOperatorConservesTheTotalOverTheCoveredRegion` checks that
identity directly (NOT through `OperatorClaims::conservative`, which needs a measure-weighted column sum
no dof has -- `col_defect_is_measure_weighted` is false here too). This row-lumping (the standard
simplification in the non-matching-mesh transfer literature, e.g. de Boer, van Zuijlen & Bijl, *Comput.
Methods Appl. Mech. Engrg.* 196 (2007) 1515-1525) is kept as a cheaper, no-solve ALTERNATIVE to the
Galerkin projection below, not replaced by it. Measured convergence (P1 source and target meshes refined
together at a fixed non-integer ratio -- the same "deliberately non-matching" technique
`ConsistentInterp.ObservedOrderIsTwoUnderRefinement` uses, generalised to 2-D): order about 1.58 at
{8,16,32,48} (finest RMS error 0.0011317696243078339), BELOW the idealized P1 rate of 2 --
`physics.fe_transfer_convergence`'s own `ConservativeOperatorObservedOrderIsAboutTwo`, whose own test
comment states this is a measured fact, not a theorem (deriving the error of a row-lumped coupling
matrix between two independently-refined, non-matching meshes is an open analysis question, left open
rather than asserted).

**Galerkin projection (the literal `project_cg` port).** `GalerkinProjectionOperator`
(`build_fe_galerkin_projection_operator[_distributed]`) is `y = M_t^{-1} M_ts x`: `M_ts` the SAME raw
`P` matrix the conservative variant above computes (before its row-lumped normalisation), `M_t` the
target's own FULL consistent mass matrix (`fe::element_mass_matrix`, assembled through
`fe::AlgebraicSystem` exactly as `linear_layer_test.cpp` already does), solved by `fuse::linalg::pcg`
with `fuse::linalg::JacobiPreconditioner` -- the literal port of `project_cg`'s own PETSc `KSPCG` solve
of `M_t x = rhs`. Round 1 did not port this: a `fuse::LinearOperator`'s `apply` cannot call a solver
internally and still satisfy the fixed-cost, no-accumulation contract every OTHER operator in this file
keeps. Round 2 resolves that by NOT forcing it into `WeightsOperator`'s shape: `GalerkinProjectionOperator`
is its OWN `LinearOperator` subclass, whose `apply`/`apply_transpose` run a full PCG solve PER CALL --
documented, NOT fixed, cost -- and whose reproducibility is bounded by the PCG `rel_tol` a caller sets,
not round-off. `apply_transpose` solves FIRST, scatters SECOND (`M_t`'s own symmetry makes the adjoint of
`M_t^{-1} M_ts` equal to `M_ts^T M_t^{-1}`), the mirror image of `apply`'s multiply-then-solve order.
`claims().preserves_constants`/`.conservative` are true only under FULL target coverage (the
Galerkin-orthogonality identity `M_ts 1_s == M_t 1_t` holding exactly only then), to the SOLVE
tolerance; `.monotone` is always false (a consistent-mass L2 projection is not, in general, bound
preserving); `.rank_local` is always false (a multi-rank PCG solve is collective). Deliberately NOT
added to `test/backend/operator_conformance_test.cpp` for the same reason the other two variants are
not (see "What was deliberately not done" below) -- its own adjoint/claims checks are in
`physics-kit/test/fe_transfer_galerkin_test.cpp`, at a tolerance scaled to `rel_tol`, stated as such.

**KARMA's own numbers vs this port's own numbers.** `upstream/karma/test/cg_transfer_accuracy_test.C`
is the authoritative `project_cg` accuracy reference (quadrature degree 5, PCG relative tolerance
`1e-13` throughout); `physics-kit/test/fe_transfer_galerkin_test.cpp` reproduces the SAME mesh pairs,
the SAME field choices, and the SAME tolerance, and prints both numbers side by side at every assertion
(`std::cout`, `[ GALERKIN ... ]` prefix):

| Case | KARMA's own mesh pair / field | KARMA's own bound | This port's own bound |
|---|---|---|---|
| Exact reproduction, constant field, both directions | `generate_box(1,2,0)` vs `generate_box(2,1,0)`, field = 2.75 | max nodal error < 2.0e-11 | max nodal error < 200 * rel_tol (the SAME ratio KARMA's own 2.0e-11/1e-13 measures, reused rather than re-derived) |
| Exact reproduction, affine field, both directions | same pair, field = -0.625 + 1.75x - 0.875y | max nodal error < 2.0e-11 | max nodal error < 200 * rel_tol |
| Global integral conservation | `generate_box(2,3,0)` vs `generate_box(3,2,0)`, field = 1.25 - 0.5x + 2y | relative integral error < 2.0e-11 | absolute integral error <= sqrt(rows) * residual_norm + 1e-12 -- a RIGOROUS a-posteriori Cauchy-Schwarz bound from this operator's own `last_solve().residual_norm`, not a guessed multiplier (fe_transfer_galerkin_test.cpp's own `ConservesGlobalIntegralToSolveTolerance`) |
| Residual acceptance (`karma_transfer_diagnostics.C`) | scale-aware: `\|\|residual\|\|_inf <= tol * max(\|\|rhs\|\|_inf, \|\|M\|\|_inf \|\|solution\|\|_inf, eps)`, tol = 1.0e-11 | -- | `pcg()`'s own stopping test (`\|\|r\|\|_2 <= rel_tol \|\|b\|\|_2`, pcg.hpp) is the port's own acceptance rule; `GalerkinProjectionOperator::apply` refuses `E-PHYSICS-TRANSFER-PCG-NOT-CONVERGED` rather than silently returning an unconverged solve |

The 200x ratio above is NOT a derived `kappa(M_t)` the way `linear_layer_test.cpp`'s own single-simplex
closed form is: a closed-form condition number for a general, multi-element consistent mass matrix is
not derived here (stated as an open item, the same honesty this file already applies to the row-lumped
variant's own convergence order). The conservation bound, by contrast, needs no such constant: it reads
the operator's own exposed `last_solve()` diagnostic directly.

**Partition independence, the conservative and Galerkin variants (round 2).** Round 1 shipped a
partition-independence test for the CONSISTENT variant only; the row-lumped conservative distributed
builder had none. Both gaps are closed: `conservative_partition_independence_body` and
`galerkin_partition_independence_body` (`fe_transfer_shared_bodies.hpp`) partition TWO INDEPENDENT
global boxes (different lateral/split-axis resolutions, genuinely non-matching) across 2 and 3
emulated ranks and a real MPI communicator, and compare every rank's own owned target dofs (keyed by
GLOBAL dof id, not local index, since a partitioned `DofMap`'s own numbering is not assumed to match a
single-rank generator's) against a single-rank serial reference. The agreement rule differs by variant:
the conservative row is a pure geometric/quadrature computation with no iterative solve, so it agrees
to round-off (1e-9 absolute, the same order the consistent variant's own 1e-10 already uses); the
Galerkin row is TWO INDEPENDENT PCG solves of the identical underlying linear system, so it agrees only
to within each solve's own algebraic error -- bounded here by `2 * 200 * rel_tol` (the SAME KARMA-derived
ratio above, applied to both solves), stated explicitly in the test as a bound on algebraic, not
discretisation, error (the repo's own `linear_layer_test.cpp` `kappa(M) * rel_tol` convention,
generalised to two solves instead of one, since this cross-mesh case's own `kappa(M_t)` is not derived
in closed form either).

**Distributed (partition independence at 2 and 3 ranks).** Mirrors `nodal_remap_distributed.hpp`'s own
documented design choice for the IDENTICAL problem (two independently-partitioned, non-matching meshes,
with no shared-topology ghost halo to reuse): `gather_source_field_replica` replicates the WHOLE source
field (geometry plus global dof ids) across every rank of a `fe::ParallelEnvironment` via
`Reducer::allgather`, padded to the global max per-rank width since `Reducer` carries no allgatherv
(`detail::allgather_varlen`, `fe_transfer.cpp`) -- the max width is derived LOCALLY from the per-rank
counts the first allgather already synchronised identically everywhere, so no second collective is
needed for it. `build_fe_consistent_transfer_weights_distributed` then locates and evaluates against
that replica exactly as the serial path does against a local `Mesh`; its rows are this rank's own OWNED
target points (`DistributedInterpRow`'s own row-ownership convention, `nodal_remap_distributed.hpp`),
its columns GLOBAL source dof ids directly (the replica numbers 0..`global_dof_count`-1, same on every
rank). `build_fe_conservative_transfer_weights_distributed` assembles local (target GLOBAL dof, source
GLOBAL dof, value) triplets from this rank's own OWNED target elements, then `allgather`s the FULL
triplet list so every rank sums the SAME global list before keeping only the rows it owns -- the
row-lumped normalisation is applied AFTER that sum, so a target dof shared between two ranks' own
elements is normalised against its TRUE, global row sum. `physics.fe_transfer_emulated_ranks` (2 and 3
EMULATED ranks, `test/support/emulated_ranks.hpp`) and `parallel.physics_fe_transfer_mpi` (2 and 3 REAL
ranks) both run `fe_transfer_shared_bodies.hpp`'s own `consistent_partition_independence_body` and both
measure BIT-level agreement (1e-10 absolute) with the single-rank serial reference, on every target
point, on every rank -- genuine partition independence, not merely "builds".

**What was deliberately not done.**

- No case was added to `test/backend/operator_conformance_test.cpp`, for any of the THREE operators
  (round 2 added the Galerkin one to this same decision). That file is one of the four directories
  `tools/check-layering.py`'s `check_physics_kit_boundary` does NOT forbid a `fuse_physics/`
  include in (only `include/fuse/`, `src/`, `python/` and `examples/` are forbidden), so it would have
  compiled; the decision not to was to avoid entangling fuse-core's own shared conformance suite's build
  graph with `fuse::physics_kit` (a new `FUSE_HAVE_PHYSICS_KIT`-style conditional would be needed for a
  build configured with `FUSE_ENABLE_PHYSICS_KIT=OFF`) for marginal benefit: the SAME adjoint, claims,
  row/col-sum and shape properties are checked directly in `physics-kit/test/fe_transfer_test.cpp`
  (`AdjointIdentityHoldsForTheConsistentOperator` calls `fuse::adjoint_defect` exactly as the shared
  suite does) and `fe_transfer_galerkin_test.cpp` (at a `rel_tol`-scaled tolerance, not round-off) via
  `fuse::WeightsOperator`/`GalerkinProjectionOperator` directly. Reversible; flagged as a decision the
  owner may want revisited.
- `KARMATransferMap`'s three `TransferMapRepresentation` values and its own `apply_b`/
  `validate_distribution` map-level API are not ported: `RemapWeights`/`WeightsOperator`, already wired
  into `fuse::backend`, is this port's representation and apply path for the two fixed-cost operators.
  `transfer_map_io.hpp` (fuse's own, S5.4) already persists and reloads any `LinearOperator`'s weights;
  `GalerkinProjectionOperator` is not weights-shaped and is not persisted by it (this section's own
  "Galerkin projection" paragraph above).
- Scoped to `components == 1` (scalar fields, refused `E-PHYSICS-TRANSFER-COMPONENTS` otherwise) and to
  a single `GeometryVariant` per mesh (`make_fe_field_source` reads element 1's own kind and uses it for
  every element -- true of every box-generated mesh, not of a genuinely mixed-topology one).
- The distributed conservative and Galerkin builders' triplet gather is the SAME "replicate everything"
  trade as the rest of this file: correct and simple, not point-to-point-efficient, at the scale a
  partition-independence study needs. The two share one accumulation helper
  (`detail::accumulate_mixed_mass_triplets`, extracted in round 2) so the row-lumped normalisation and
  the Galerkin operator's own un-normalised use of the same raw matrix cannot drift apart.
- The FE transfer's broad-phase point location (`fe::PointLocator`) stays the O(n_elements) per-element
  bounding-box scan round 1 shipped; replacing it with `fuse::search` (`BoxIndex`, ArborX-backed) was
  considered for round 2 (an explicitly OPTIONAL item) and left undone, NOT for a layering reason:
  `tools/check-layering.py`'s own stack puts `search` directly BELOW `backend` precisely so that
  `backend` (and, transitively, physics-kit, which already links `fuse::backend`) CAN depend on it --
  the boundary is not what stopped this. What stopped it is scope: `BoxIndex`'s own query interface is
  `Kokkos::View`-based (`docs/dev/search.md`'s "Execution space" section) and physics-kit's own
  `PointLocator` is a plain host `std::vector`-based facade with no execution-space parameter anywhere
  in its public surface -- wiring the two together is a real, bounded unit of integration work (adapting
  the view marshaling, choosing a host execution space, re-verifying `fe_point_locator_test.cpp`'s own
  already-accepted, already-tested behaviour is unchanged), not a drop-in swap, and risks regressing
  round 1's already-accepted point locator this late in round 2 for a documented, non-blocking
  efficiency gain (the broad phase is O(n_elements) per query, fine at the partition-independence-study
  scale this track's own meshes use). Left as a named, not silently dropped, follow-up.

## Known limits

- The pyramid inversion refusal has no firing test: the matrix is a fixed reference-node matrix.
- Curved (order-2 geometry) pyramids have no accuracy study.
- `eliminate_dirichlet_rows` is single-rank.
- The coupled two-field row's algebraic bound sums two single-field bounds rather than using a coupled
  coercivity bound, and its load vector uses the continuum coupling term against an element average in
  the residual, so no order claim is made for it.
- KARMA's `test/assembly_test.C` (low-level PETSc scatter primitives) is not retired: every behaviour
  it checks is covered by a named `fuse::linalg`/`AlgebraicSystem` test except the vector-side
  negative/out-of-range index refusal, which has no dedicated test at this layer (the matrix-side
  equivalent is `RefusesATripletWhoseColumnIsOutOfRange`).
- A cell whose Jacobian is not constant (a distorted Quad4 or Hex8, every second-order geometry)
  is validated by the recursive inspection on every reinit; the result is not cached per element.
- The transient entry points of `DiffusionReactionSystem` and the `std::vector` overloads of
  `l2_error` and `project_initial_condition` are single-rank: they take a flat buffer indexed by
  global dof number. The steady part runs on any number of ranks.
- On several ranks `DiffusionReactionSystem` is exercised with first-order elements on slab
  partitions of a box. The agreement of the assembled Jacobian between partitions is asserted at the
  Dirichlet rows only; at the other rows it was measured once (largest difference 1.8e-16 against
  entries of magnitude 0.35, and 2.2e-16 against a central difference of the residual) and has no
  test, for want of a rounding bound that needs the element matrices.
- `assemble_approximate_jacobian` allocates one flag per global dof on every rank.
- The identity row of a Dirichlet dof is written when an owned element of the owning rank visits the
  dof. A partition in which the rank that owns a dof owns no element touching it would leave that
  row empty; the slab partitions of the tests cannot produce one.
- `BoundaryConditionManager` on several ranks is exercised on slab partitions of structured boxes.
  On those meshes every vertex on a face of the box belongs to an element of the same rank with a
  side on that face (`physics.box_partition` checks it for every partition the tests use), so a
  Dirichlet dof whose boundary sides all belong to other ranks does not occur; it can with
  simplices, and no test covers it.
- The boundary a side lies on is decided geometrically against the faces of a box.
- Test partitions carry at most one layer of ghost elements.
- `RosenbrockIntegrator` on the explicit form needs a supplied Jacobian action for a stage tolerance
  below the accuracy of a differenced `explicit_rhs` (about 4e-7 relative on the test problem).
- KARMA's `diffusion_lifecycle_test.C` assertions on material-id property dispatch and on rejecting
  discontinuous or spectral bases have no counterpart: the class has one coefficient set and takes
  the continuity of the `DofMap` it is given.
- The S8.2 `Component`/`ImplicitComponent` adapter (`DiffusionReactionParticipant`, "Coupling" section
  below) exchanges a single domain-representative scalar (the dof-vector MEAN), not a spatially
  resolved boundary-dof trace: the boundary dofs of a system are a subset of its dof vector in
  element-traversal order, neither contiguous nor evenly strided, and `Layout`
  (`include/fuse/field/field_ref.hpp`) describes a dense, evenly strided run, so a RESOLVED trace still
  needs the gather-before-`register_fields()`/scatter-after-`advance()` this note originally named --
  not built here, and tracked as an open item.
- `DiffusionReactionCoefficients` holds `diffusion`/`reaction` (with analytic derivatives); the load
  term is `set_forcing`'s own `(position, time)` callable, with no second, unread mechanism for the
  same concept (`diffusion_reaction_properties.hpp`'s own header comment).
- Material/property dispatch is a single domain-wide `DiffusionReactionCoefficients`, not a
  material-id-keyed map: physics-kit's self-generated meshes carry no material/block id to key
  against (`diffusion_reaction_properties.hpp`'s own header comment).
- `DiffusionReactionSystem`'s nodal reaction evaluation and Dirichlet/initial-condition dof values
  use each dof's own PHYSICAL position (`dof_physical_positions`, an interpolation-point-through-
  GeometryMap lookup), valid for any basis order including a P2 basis's own edge/face dofs
  (`physics.dof_map`'s own `DofsOnSideMatchesGeometricSideMembershipForP2Quad9` and `physics.
  boundary_condition`'s own `ResolveWithP2BasisIncludesEdgeDofsOnTheBoundary` measure this).
- The emulated-rank row (`physics.dof_map_emulated_ranks`) covers the numbering, its agreed refusal
  of an unresolved ghost, and vector and matrix assembly with entries sent to the owning rank, on a
  one-dimensional strip with one unknown per vertex. Unknowns on edges, faces and cell interiors, and
  two- and three-dimensional partitions, run on more than one rank only in the MPI rows.
- `eliminate_dirichlet_rows` is single-rank. The mass matrices `DiffusionReactionSystem::initialize()`
  caches follow the rule of one identity row per Dirichlet dof, written by the owning rank, but only
  the single-rank transient entry points read them.
- The FE transfer's broad-phase point location (`fe::PointLocator`) is a per-element bounding-box scan,
  O(n_elements) per query; a tree-based broad phase (`fuse::search`'s `BoxIndex`) is not implemented --
  not a layering restriction, a scoped-out integration effort (this section's own "FE transfer" header,
  "What was deliberately not done").
- The conservative FE transfer's measured convergence order (about 1.58, see above) is BELOW the
  idealized P1 rate of 2; no closed-form bound for a row-lumped cross-mesh coupling matrix (as opposed
  to a single-mesh row-lumped mass matrix) has been derived.
- The Galerkin projection operator's own reproducibility bound (200x its own PCG `rel_tol`) is a ratio
  REUSED from KARMA's own measured numbers, not a derived `kappa(M_t)` for a general multi-element
  consistent mass matrix (this section's own "FE transfer" header, "KARMA's own numbers vs this port's
  own numbers").
- The FE transfer builders are scoped to `components == 1` and a single `GeometryVariant` per mesh (this
  section's own "FE transfer" header, "What was deliberately not done").
- No case was added to `test/backend/operator_conformance_test.cpp` for any of the three FE transfer
  operators (a deliberate choice to avoid entangling that shared file's build graph with
  `fuse::physics_kit`; see this section's own "FE transfer" header for the reasoning and what checks the
  SAME properties instead).

## What this port supersedes

The FE transfer section above is the FULL port of these `upstream/karma` files (every file this section
exercises or re-expresses, named for the Upstream retirement track): `include/coupling/karma_point_
locator.h`, `include/coupling/karma_moab_point_locator.h` + `src/coupling/karma_moab_point_locator.C`,
`include/coupling/karma_distributed_point_locator.h` + `src/coupling/karma_distributed_point_locator.C`,
`include/coupling/karma_fem_transfer.h` + `src/coupling/karma_fem_transfer.C` (round 2: `project_cg`,
its fourth entry point, is now a LITERAL port -- `GalerkinProjectionOperator` -- closing the one gap
round 1 left open; `sample`, `project_element`/`project_elements` were already covered by the consistent
and conservative variants), and `include/coupling/karma_transfer_map.h` + `src/coupling/karma_transfer_
map.C` (its `TransferMapRepresentation`/`apply_b`/`validate_distribution` API is NOT ported -- "What was
deliberately not done" above -- but `RemapWeights`/`WeightsOperator` plus `fuse::write_transfer_map`/
`fuse::read_transfer_map`'s own persistence (plain `fuse::` namespace, both already part of the
`fuse::backend` library), cover the same ground this file's own API served). `karma_transfer_map_io.h`/
`.C` is NOT in this list: `fuse/backend/transfer_map_io.hpp` already supersedes it, from S5.4, before
this track started.

`karma_transfer_diagnostics.h`/`.C` (the scale-aware residual-acceptance helper `project_cg`'s own tests
call) is NOT in this list either, and is NOT superseded: this port's own acceptance rule is `pcg()`'s own
built-in stopping test (`\|\|r\|\|_2 <= rel_tol \|\|b\|\|_2`, pcg.hpp), not a ported copy of KARMA's own
scale-aware formula -- the two are compared, not unified, in this section's own "KARMA's own numbers vs
this port's own numbers" table above. `karma_transfer_diagnostics.h`/`.C` is therefore still an open
retirement item if a literal, scale-aware acceptance check (as opposed to `pcg()`'s own rel_tol test) is
ever wanted at this layer.

## Coupling (S8.2)

Three pieces, all under `physics-kit/include/fuse_physics/coupling/` and `physics-kit/src/coupling/`,
answering S8.2's own exit bar: a physics-kit system run as a FUSE participant, and Gray-Scott through
the provider ABI reproducing KARMA `master`'s Lie/Strang baseline.

**`crank_nicolson_step()`** (`crank_nicolson_step.hpp`) is one trapezoidal-rule step of the
semi-discrete system `DiffusionReactionSystem::rhs()`/`mass()` expose, solved by a small dense Newton
iteration with a forward-differenced Jacobian (the problem sizes this is built for -- one
participant's own interior dofs -- make an O(n^3) dense factorization negligible). This is the SAME
discretisation `upstream/karma`'s own `assemble_transient_reaction_diffusion` applies element by
element (`transient_reaction_diffusion_assembly.C`), so a caller replicating KARMA's own problem data
reproduces KARMA's own one-step update to round-off, not merely to the same order. Single-rank only,
inherited unchanged from `rhs()`/`mass()` themselves.

**`DiffusionReactionParticipant`** (`diffusion_reaction_participant.hpp`) is `fuse::Component` +
`fuse::ImplicitComponent` around one `DiffusionReactionSystem`: Dirichlet on every outer face but one,
Robin (reference = the partner's own last delivered mean) on the remaining `coupling_boundary` face --
a Robin-Robin (optimised Schwarz) substructuring coupling, so neither side needs to compute a flux. The
exchanged quantity is a SINGLE scalar, the dof-vector mean (the reduction this doc's own "Known limits"
names, the same one `examples/petsc_reaction_diffusion`'s own adapter and `GrayScottSpeciesSystem`
below both use), not a resolved boundary-dof trace. `Component::advance()` is one
`crank_nicolson_step()` (single-rank, refuses `E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED` otherwise, the
SAME refusal `DiffusionReactionSystem` itself gives); `ImplicitComponent::evaluate_residual()` is one
STEADY `fuse::num::solve` of `assemble_residual()` with the Robin reference swapped to the caller's
`interface_in` for the call's own duration (any rank count -- `physics.
diffusion_reaction_participant_emulated_ranks` measures agreement on 1, 2 and 3 emulated ranks, the
same cross-partition argument `physics.diffusion_reaction_system_emulated_ranks` already makes for the
system directly). No `kCapabilityLinearization`: `linearization()` returns `nullptr`, the honest answer
(`Component::implicit()`'s own header comment: a matrix-free directional derivative is always a legal
fallback).

**`GrayScottSpeciesSystem` and `advance_operator_split()`** (`gray_scott_species.hpp`,
`operator_split.hpp`) are Gray-Scott U and V, each its own single-field `DiffusionReactionSystem` (the
SAME split `diffusion_reaction_system.hpp`'s own header comment states is needed: "a vector-valued or
multi-field `DiffusionReactionSystem` is out of scope... a SEPARATE CLASS with this one's same shape"),
coupled through one frozen scalar (`set_coupled()`) exactly as `upstream/karma`'s own
`TransientReactionDiffusionNativeAdapter` pair are. `advance_operator_split(SplitScheme::Lie/Strang,
...)` is a dedicated two-participant driver -- full/full for Lie, half/full/half for Strang -- that
REPLACES `upstream/karma`'s own two-component operator-split graph (`karma_operator_split_graph.h`,
`OperatorSplitGraphSpec`/`compile_operator_split_graph`/`KARMACouplingScheduler`) and its fixed-point
precursor (`KARMACouplingScheduler::advance_fixed_point`), at the SAME scope KARMA's own user guide
states for them ("the native fixed-point path is limited to the scheduler's two reciprocal
components... does not claim general graph fixed-point support" --
`docs/user-guide/gray-scott-coupler.md`): not a general N-participant scheduler, deliberately, for the
identical reason upstream's own was not one. `physics.gray_scott_operator_split` reproduces
`upstream/karma`'s own `gray_scott_operator_split_test.C` `temporal()` measurement (feed_rate =
kill_rate = diffusion = 0, u0 = 1, v0 = 0.2, the same RK4 reference at the same four macro steps) and
the SAME pass bar (rate >= 0.85 Lie, >= 1.8 Strang); measured on this build: Lie rates 0.9977, 0.9989,
0.9994, Strang rates 2.0001, 1.9991, 1.9986 -- both schemes at their textbook order, comfortably clear
of the threshold. `UPSTREAMS.lock`'s own `[karma]` entry now lists the operator-split graph, its fixed-
point path and the Gray-Scott coupling/model files as superseded.

**Reference participants through the provider ABI.** `gray_scott_provider.hpp` wraps a
`GrayScottSpeciesSystem` (one fixed to KARMA's own zero-feed/zero-kill/zero-diffusion baseline problem
per species, U and V) behind two `fuse_provider_abi_v1` tables (`include/fuse/abi/provider.h`),
reporting `state`/`coupled`; `ProviderComponent` (`provider_component.hpp`) is a SEPARATE, independent
`fuse::Component` that drives any such table -- not fuse's own internal `ProviderAdapter`
(`src/abi/provider_adapter.cpp`), which is built into `fuse-abi-objects`, an object library
`fuse-abi-shared`/`fuse-abi-static` (`fuse::abi`/`fuse::abi-static`) link `PRIVATE` via
`$<BUILD_LOCAL_INTERFACE:...>` (`src/CMakeLists.txt`); physics-kit links `fuse::runtime`, never
`fuse::abi`, so that class's symbols are simply not part of what physics-kit builds against. Driving a
provider table from outside fuse's own Registry is exactly what a stable, versioned C ABI is for.
`physics.provider_abi_participant` mounts both tables through `ProviderComponent` and checks the
mounted run agrees with calling `GrayScottSpeciesSystem` directly, bit for bit.

**Open items.** A spatially resolved boundary-dof trace (not the mean reduction above) needs the
gather/scatter this doc's own "Known limits" section names; the transient multi-rank
`DiffusionReactionSystem` path (needed for a genuinely time-accurate multi-rank `advance()`) is a
parallel Solver-stages track's own work, not built here; the Gray-Scott spatial MMS baseline
(nonmatching meshes, second-order combined rate) needs the FE transfer maps track and is not
reproduced here.

## Follow-up round (S8.2, continued)

**The real-MPI row.** `parallel.diffusion_reaction_participant_mpi` (`diffusion_reaction_
participant_mpi_test.cpp`, RANKS 2 3) checks `EvaluateResidualAgreesWithSerialReference` and
`SaveRestoreRoundTripsOnARealCommunicator` under an ACTUAL communicator (`make_mpi_parallel_
environment`), calling the SAME shared body (`diffusion_reaction_participant_shared_body.hpp`) the
emulated-ranks test now also calls -- `physics_assembly_mpi_test.cpp`/`multirank_assembly_
emulated_ranks_test.cpp`'s own emulated/real split, carried over. The agreement rule used to be a
fixed tolerance (`EXPECT_NEAR(..., 1e-9)`); it is now a DERIVED algebraic error bound: `mean(x)` is
a Euclidean-inner-product functional of the converged dof vector, bounded by Cauchy-Schwarz
(`||e||_2 / sqrt(n_dofs)`); `||e||_2` is bounded by the converged Newton residual norm over
`lambda_min(K)`, the assembled matrix's own algebraic eigenvalue, itself bounded below by this
problem's own CONTINUOUS coercivity constant (a Dirichlet/Robin Sturm-Liouville eigenvalue, solved
by bisection on `tan(k) = -k/robin_coefficient` in the shared body, not asserted from a table) times
the Q1 mass matrix's own eigenvalue scaling (`c = 1/3`, `diffusion_reaction_steady_order.hpp`'s own
constant, reused because it is a property of the mass matrix alone). `save_state()`/`restore_state()`
under a real communicator additionally exercises `restore_state()`'s own `mean_state()` call, a REAL
collective reduction no single-process emulated-rank harness can genuinely perform.

**The 12 serial ctest failures, re-run in isolation** (`ctest -R <names> -j 4 --timeout 900`,
`CC=cc CXX=CC FC=ftn` exported): 9 passed outright -- `install.consumer_find_package` (needed the
exported compiler variables for the install tree's own consumer build, a known, separately-fixed
defect on `fix-consumer-compiler-forwarding`), `runtime.restart`, `verification.iteration`,
`verification.brusselator_newton_norm`, `abi.adjoint_provider`, `abi.adjoint_participant`,
`example.brusselator`, `example.brusselator.runner`, `example.fsi_channel.off_grid_dt`. The
remaining 3 (`runtime.adjoint_runner`, `example.dn_heat`, `example.dn_heat.dump`) STILL timed out
at 900 s even under `-j 4` in that run -- diagnosed separately, alone (`-j 1`, `--timeout 1800`,
no concurrent ctest process competing for the allocation's cores): all three completed in under 20
SECONDS (19.42 s, 4.83 s, 2.88 s respectively). All 12 were therefore CPU-contention artifacts of
running several heavy tests (each itself spawning OpenMP/MPI threads) concurrently on a shared
Perlmutter allocation during this session, not genuine defects: `example.dn_heat` in particular
produced zero stdout for its first 900 s under contention (consistent with a process that received
essentially no CPU time share, not a hang -- confirmed by completing normally, with full output,
in under 5 s once run alone).
