# physics-kit: finite-element building blocks

physics-kit is an optional library on top of FUSE for the part of a coupled simulation that is a
finite-element discretisation: reference cells, quadrature, bases, meshes of cells, global
degree-of-freedom numbering and assembly of element matrices into the distributed matrices and
vectors of [](linear-algebra.md). This page is for someone who wants to write a finite-element
component without writing the element machinery, and for anyone deciding whether the library fits
their problem.

It is a toolbox, not a solver. It provides the pieces below and no ready-made physics: there is no
heat-conduction or flow module to switch on, and it defines no `fuse::Component`. You write the
component, as in [](component-interface.md), and call physics-kit inside its `advance()`. FUSE
itself never depends on physics-kit, so a code that already has its own discretisation is unaffected.

## Build it and link it

physics-kit needs nothing beyond the base build (Kokkos and fmt), so `FUSE_ENABLE_PHYSICS_KIT`
defaults to `ON`. PETSc is not required. Its headers are under `fuse_physics/` and its code is in
the namespace `fuse::physics`.

```bash
cmake -S . -B build -DFUSE_ENABLE_PHYSICS_KIT=ON     # the default
cmake --build build -j
ctest --test-dir build -R "^physics\." --output-on-failure
```

From a project that uses an installed FUSE:

```cmake
find_package(fuse-coupler CONFIG REQUIRED COMPONENTS physics_kit)
target_link_libraries(my_fem_app PRIVATE fuse::physics_kit)
```

The request fails at configure time against an install built with `FUSE_ENABLE_PHYSICS_KIT=OFF`;
`OPTIONAL_COMPONENTS physics_kit` instead sets `fuse-coupler_physics_kit_FOUND` to false. Linking
`fuse::physics_kit` brings `fuse::runtime`, `fuse::backend`, `fuse::num` and `fuse::linalg` with it.
`fuse::physics::version()` and `fuse::physics::has_petsc()` (`fuse_physics/version.hpp`) report the
FUSE version it was built against and whether the build had PETSc.

## A worked example: Poisson on a square

The program solves `-laplace(u) = f` on the unit square with `u = 0` on the boundary and bilinear
(Q1) elements, for the exact solution `u = x (1 - x) y (1 - y)`. It builds a mesh, numbers the
degrees of freedom, assembles the stiffness matrix and the load vector from the element kernels,
solves with preconditioned conjugate gradients, and reports the largest nodal error on four meshes.
The boundary rows are replaced by the identity, which is exact here because the boundary value is
zero. It compiles and runs as shown.

```cpp
// Poisson on the unit square with Q1 elements: -laplace(u) = f, u = 0 on the boundary,
// exact u = x (1 - x) y (1 - y), so f = 2 (x (1 - x) + y (1 - y)).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <Kokkos_Core.hpp>

#include "fuse/base/error.hpp"
#include "fuse/linalg/pcg.hpp"
#include "fuse/linalg/preconditioner.hpp"
#include "fuse_physics/fe/algebraic_system.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/fe_base.hpp"
#include "fuse_physics/fe/generic_operators.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace fe = fuse::physics::fe;
using fuse::physics::Point;
using fuse::physics::spatial::EntityHandle;
using fuse::linalg::Triplet;

double u_exact(const Point& p) { return p.x * (1.0 - p.x) * p.y * (1.0 - p.y); }
double source(const Point& p) { return 2.0 * (p.x * (1.0 - p.x) + p.y * (1.0 - p.y)); }

double solve(unsigned n, std::size_t& iterations) {
  fuse::physics::spatial::Mesh mesh(2);
  mesh.generate_2d_box(n, n, Point(0, 0), Point(1, 1));

  fe::BasisRegistry registry;
  fe::Variable u{"u", fe::FieldBasisFamily::LagrangeNodal, 1, fe::BasisContinuity::cG, 1};
  fe::DofMap dofs(mesh, {u}, registry);
  fe::AlgebraicSystem system(mesh, dofs);

  const auto basis = registry.create(
      {fe::CellFamily::Quadrilateral, fe::FieldBasisFamily::LagrangeNodal, 1, fe::BasisContinuity::cG});
  fe::FEBase element(mesh, fe::GeometryVariant::Quad4, basis, /*quadrature_degree=*/2);

  // Vertex handles are 1-based; a Q1 dof sits on each vertex. Find the boundary dofs.
  std::vector<std::int64_t> vertex_dof(mesh.n_vertices() + 1, -1);
  std::vector<std::int64_t> idx;
  for (EntityHandle e = 1; e <= mesh.n_elements(); ++e) {
    dofs.dof_indices(e, idx);
    const auto& corners = mesh.element_connectivity(e);
    for (std::size_t k = 0; k < corners.size(); ++k) vertex_dof[corners[k]] = idx[k];
  }
  std::vector<char> boundary(static_cast<std::size_t>(dofs.n_dofs()), 0);
  for (std::size_t v = 0; v < mesh.n_vertices(); ++v) {
    const Point& p = mesh.vertex_positions()[v];
    if (p.x == 0.0 || p.x == 1.0 || p.y == 0.0 || p.y == 1.0) boundary[vertex_dof[v + 1]] = 1;
  }

  // Stiffness matrix with the (zero) Dirichlet rows and columns replaced by the identity.
  std::vector<char> identity_done(boundary.size(), 0);
  auto K = system.assemble_matrix(
      [&](EntityHandle e, const std::vector<std::int64_t>& rows, std::vector<Triplet>& out) {
        const auto k = fe::element_stiffness_matrix(element, e);
        const std::size_t m = rows.size();
        for (std::size_t i = 0; i < m; ++i) {
          if (boundary[rows[i]]) {
            if (!identity_done[rows[i]]) {   // duplicates are summed: emit the 1 once
              identity_done[rows[i]] = 1;
              out.push_back(Triplet{rows[i], rows[i], 1.0});
            }
            continue;
          }
          for (std::size_t j = 0; j < m; ++j)
            if (!boundary[rows[j]]) out.push_back(Triplet{rows[i], rows[j], k[i * m + j]});
        }
      });
  if (!K.ok()) { std::printf("%s\n", K.error().message.c_str()); return -1.0; }

  auto b = system.new_vector();
  b.set_zero();
  auto rhs = system.assemble_vector(
      [&](EntityHandle e, const std::vector<std::int64_t>& rows,
          std::vector<std::pair<std::int64_t, double>>& out) {
        const auto f = fe::element_load_vector(element, e, source);
        for (std::size_t i = 0; i < rows.size(); ++i)
          if (!boundary[rows[i]]) out.emplace_back(rows[i], f[i]);
      },
      b);
  if (!rhs.ok()) { std::printf("%s\n", rhs.error().message.c_str()); return -1.0; }

  auto jacobi = fuse::linalg::JacobiPreconditioner::from_matrix(K.value());
  auto x = system.new_vector();
  x.set_zero();
  fuse::linalg::PcgOptions opt;
  opt.rel_tol = 1e-12;
  auto report = fuse::linalg::pcg(K.value(), jacobi.value(), x, b, opt);
  if (!report.ok() || !report.value().converged) { std::printf("pcg failed\n"); return -1.0; }
  iterations = report.value().iterations;

  double max_error = 0.0;
  for (std::size_t v = 0; v < mesh.n_vertices(); ++v) {
    const Point& p = mesh.vertex_positions()[v];
    max_error = std::fmax(max_error, std::fabs(x.data()[vertex_dof[v + 1]] - u_exact(p)));
  }
  return max_error;
}

int main(int argc, char** argv) {
  fuse::initialize();
  Kokkos::ScopeGuard kokkos(argc, argv);
  double previous = 0.0;
  for (unsigned n : {8u, 16u, 32u, 64u}) {
    std::size_t it = 0;
    const double err = solve(n, it);
    std::printf("n=%2u  max nodal error %.3e  pcg iterations %zu", n, err, it);
    if (previous > 0.0) std::printf("  ratio %.2f", previous / err);
    std::printf("\n");
    previous = err;
  }
}
```

Expected output (exact digits can vary by platform):

```text
n= 8  max nodal error 7.771e-04  pcg iterations 10
n=16  max nodal error 1.924e-04  pcg iterations 22  ratio 4.04
n=32  max nodal error 4.800e-05  pcg iterations 46  ratio 4.01
n=64  max nodal error 1.199e-05  pcg iterations 93  ratio 4.00
```

The error falls by a factor of four each time the mesh is halved, which is the second-order
convergence of Q1 elements. The pieces the program uses are described next.

## Element-level quantities

`FEBase` evaluates a basis on one cell at the quadrature points: shape functions `get_phi()`,
their physical gradients `get_dphi()`, the weights times the Jacobian determinant `get_JxW()`,
the physical points `get_xyz()` and, on a face, the outward normals `get_normals()`. Construct it with
`FEIntegrationDomain::Volume` (the default) to integrate over cells or `FEIntegrationDomain::Face` to
integrate over a side, and call `reinit(element)` or `reinit(element, side)` before reading. The
program below sums `JxW` over every cell of a `2 x 1` rectangle for its area, and over every boundary
side for its perimeter:

```cpp
#include <cstdio>
#include <vector>
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/fe_base.hpp"
#include "fuse_physics/fe/generic_operators.hpp"
#include "fuse_physics/spatial/mesh.hpp"
#include "fuse_physics/spatial/mesh_utils.hpp"

namespace fe = fuse::physics::fe;
using fuse::physics::Point;

int main() {
  fuse::physics::spatial::Mesh mesh(2);
  mesh.generate_2d_box(4, 4, Point(0, 0), Point(2, 1));          // 2 x 1 rectangle, 16 Quad4

  fe::BasisRegistry registry;
  const auto basis = registry.create(
      {fe::CellFamily::Quadrilateral, fe::FieldBasisFamily::LagrangeNodal, 1, fe::BasisContinuity::cG});

  fe::FEBase cell(mesh, fe::GeometryVariant::Quad4, basis, /*quadrature_degree=*/2);
  double area = 0.0;
  for (std::size_t e = 1; e <= mesh.n_elements(); ++e) {           // handles are 1-based
    cell.reinit(e);
    for (const double w : cell.get_JxW()) area += w;
  }

  fe::FEBase face(mesh, fe::GeometryVariant::Quad4, basis, 2, fe::FEIntegrationDomain::Face);
  double perimeter = 0.0;
  for (std::size_t e = 1; e <= mesh.n_elements(); ++e)
    for (unsigned side = 0; side < mesh.n_sides(e); ++side) {
      if (!mesh.is_boundary_side(e, side)) continue;
      face.reinit(e, side);
      for (const double w : face.get_JxW()) perimeter += w;
    }

  const auto boundary = fuse::physics::spatial::extract_boundary_faces(mesh);
  const auto k = fe::element_stiffness_matrix(cell, 1);
  double row_sum = 0.0;
  for (int j = 0; j < 4; ++j) row_sum += k[j];
  std::printf("area %.12g  perimeter %.12g  boundary sides %zu  stiffness row sum %.1e\n", area, perimeter, boundary.size(), row_sum);
}
```

```text
area 2  perimeter 6  boundary sides 16  stiffness row sum -2.2e-16
```

## What is in the library

| Header (`fuse_physics/`) | Provides |
|---|---|
| `geometry.hpp` | `Point`, `Vector3` (an alias of `Point`) and `Matrix3`: small plain structs with the dense operations the cell maps need. They are not a general linear-algebra library; use `fuse::linalg` for that. |
| `fe/reference_topology.hpp` | `GeometryVariant` (`Edge2`, `Edge3`, `Tri3`, `Tri6`, `Quad4`, `Quad8`, `Quad9`, `Tet4`, `Tet10`, `Hex8`, `Hex27`, `Prism6`, `Prism15`, `Prism18`, `Pyramid5`, `Pyramid13`, `Pyramid14`), `CellFamily`, and `ReferenceTopology`: reference nodes, shape functions and their derivatives, and the sides of each cell. |
| `fe/quadrature.hpp` | `Quadrature(family, degree)`: Gauss-type rules for every cell family, exact to the polynomial degree you ask for (0 to 64). The rules are generated, not looked up, and need no PETSc. |
| `fe/basis.hpp` | `Basis`, `BasisKey` and `BasisRegistry`. The registry holds Lagrange nodal bases of order 0, 1 and 2 on every cell family; `register_factory()` adds your own. `OrientationTransform` handles the re-signing of degrees of freedom shared between cells. |
| `fe/geometry_map.hpp` | `GeometryMap`: the isoparametric map from reference to physical cell, its Jacobian and metric, the inverse map (`try_inverse_map()` reports `Located`, `NotContained` or `InvalidGeometry`), and the geometry of a side. |
| `fe/fe_base.hpp` | `FEBase`, the evaluator described above. |
| `spatial/domain.hpp` | `Domain`: a box-shaped domain descriptor (`Shape::Edge`, `Square`, `Cube`; `Hexagon` and `Unstructured` are refused). |
| `spatial/mesh.hpp` | `Mesh`: vertex positions, per-cell connectivity and kind, ownership and global ids, side and edge queries, `neighbor()` and `is_boundary_side()`. Built with `generate_box()` (3-D, `Hex8`), `generate_2d_box()` (2-D, `Quad4`), `add_vertex()` / `add_element()`, or `from_mesh_view()` from any `fuse::MeshView`, so a FUSE mesh backend feeds it directly. |
| `spatial/mesh_utils.hpp` | `extract_boundary_faces()` and `extract_edge_at_coordinate()` (the 1-D boundary of a 2-D mesh on a line `x = value` or `y = value`). |
| `fe/dof_map.hpp` | `DofMap`: global numbering of the degrees of freedom of one or more `Variable`s (name, basis family, order, continuity, components) over a mesh, including the degrees of freedom on shared edges, faces and cell interiors. `dof_indices(element, indices)` gives an element's global indices. |
| `fe/parallel_environment.hpp` | `ParallelEnvironment`: a `fuse::linalg::Reducer` plus a `fuse::linalg::GhostExchanger` factory, carrying nothing MPI-typed. `make_serial_parallel_environment()`/`make_mpi_parallel_environment(comm_f)` build one; `DofMap` and `AlgebraicSystem` each take one directly, as an alternative to their own Fortran-communicator constructor. |
| `fe/algebraic_system.hpp` | `AlgebraicSystem`: `assemble_matrix()` and `assemble_vector()` take a callback per element and return a `fuse::linalg::DistSparseMatrix` or fill a `DistVector`; `eliminate_dirichlet_rows()` applies symmetric Dirichlet elimination to a triplet list. |
| `fe/generic_operators.hpp` | Element kernels: `element_mass_matrix()`, `element_stiffness_matrix()`, `element_load_vector()` for a source function, and `element_transient_reaction_diffusion()`, the Crank-Nicolson residual and analytic Jacobian of `u_t = laplace(u) + R(u)` for a quadratic reaction `R(u) = alpha u^2 + beta coupled + source`. |
| `fe/point_locator.hpp` | `PointLocator`: given a physical point, finds which element contains it and that point's own reference coordinates. `make_mesh_point_locator(mesh)` builds one over a `Mesh`'s own elements. |
| `fe/fe_transfer.hpp` | `build_fe_consistent_transfer_weights()`/`build_fe_conservative_transfer_weights()`: a `fuse::RemapWeights` (wrap in `fuse::WeightsOperator` for the `fuse::LinearOperator` interface) that samples or conservatively (row-lumped) projects a scalar field between two independently-built, non-matching meshes. `build_fe_galerkin_projection_operator()` is the FULL (non-lumped) consistent-mass L2 projection, solved by PCG -- its own `GalerkinProjectionOperator`, not a `RemapWeights`. The `_distributed` variants of all three, plus `gather_source_field_replica()`/`gather_global_dof_values()`, do the same across ranks. See "Transferring a field between non-matching meshes" below. |

## Conventions to know

- **Handles are 1-based.** `EntityHandle` is a mesh-local index starting at 1; 0 means no entity.
  Loop `for (e = 1; e <= mesh.n_elements(); ++e)`. Global ids (`vertex_global_id()`,
  `element_global_id()`) are separate, and vertices and cells are numbered in separate spaces.
- **Programmer errors raise, assembly returns.** An invalid argument (a basis the registry does not
  hold, an unsupported cell shape, an unrecognised domain shape) raises `fuse::InvalidArgument`
  through the coupler's error path, as `FUSE_THROW` does: the on-error policy (`FUSE_ON_ERROR`) runs,
  the error carries the source location of the refusing call and the rank, and with
  `FUSE_ENABLE_EXCEPTIONS=OFF` the process reports the error and aborts.
  `assemble_matrix()` and `assemble_vector()` return a `fuse::Result`, so check `.ok()`.
- **Element kernels reinitialise `FEBase` themselves.** `element_stiffness_matrix(fe, element)` calls
  `fe.reinit(element)`; build the `FEBase` once and reuse it for every element.
- **The mesh holds order-1 cells.** A `Mesh` stores `Edge2`, `Tri3`, `Quad4`, `Tet4`, `Pyramid5`,
  `Prism6` and `Hex8` cells; a higher-order basis puts its extra degrees of freedom on the edges,
  faces and interiors of those cells, and `DofMap` numbers them.
- **Callbacks are per owned element.** `assemble_matrix()` calls your function for each element this
  rank assembles, with the element's global dof indices, and you append `Triplet{row, col, value}`
  entries; duplicates are summed, so a diagonal entry that several elements would add must be emitted
  once, as in the example.

## Running on several ranks

`DofMap` and `AlgebraicSystem` take an optional Fortran communicator handle (`MPI_Comm_c2f`). Without
one they number and assemble on a single process. With one, on an MPI build (`FUSE_ENABLE_MPI=ON`),
the numbering is collective and every rank ends up with the same global numbering. A degree of
freedom on a vertex belongs to the rank that owns the vertex, one on a shared edge or face to the
lowest rank among the owners of its corners, and one inside a cell to the owner of the cell. Each
rank's mesh is expected to hold a one-layer halo of ghost vertices around the cells it owns. Ghost
indices are resolved with one point-to-point exchange, and rows that an element assembles for another
rank are sent to their owner. A rank that fails the collective check agrees the failure with its peers
(the `E-PHYSICS-DOFMAP-*` codes below) instead of leaving them waiting. Build a distributed `Mesh`
with `Mesh::from_mesh_view()` on a partitioned mesh from [](meshes.md). In an MPI build the test
suite has multi-rank tests of the mesh, the numbering and the assembled mass matrix, registered for 2
and 3 ranks; a default build runs the SAME assertions on 2 and 3 EMULATED ranks (threads of one
process, no launcher needed) instead, through `test/support/emulated_ranks.hpp`.

`BoundaryConditionManager::resolve()` runs on any rank count: it takes an `AlgebraicSystem`
alongside the `Basis`, and a Dirichlet dof is resolved on every rank that can see it, owned or
ghost, through a marker vector assembled and ghost-updated per boundary; a dof on two Dirichlet
boundaries takes the lower `BoundaryId`, independent of partition or traversal order. A mesh with
one layer of ghost ELEMENTS from each neighbouring rank (`test/support/box_partition.hpp`'s own
`BoxPartitionSpec::include_ghost_elements`) is supported too: only an assembled (owned) element's
own sides are ever visited for boundary resolution.

`DiffusionReactionSystem`'s STEADY-part methods (`assemble_residual`, `assemble_approximate_
jacobian`, the `DistVector` overloads of `l2_error` and `project_initial_condition`) run on any
rank count as well: every per-dof array is addressed by its LOCAL index, a Dirichlet dof's own
identity row is emitted once, by the rank that owns it, and `l2_error`'s quadrature sum is reduced
across ranks before the square root. Jacobi and SSOR both precondition the resulting distributed
Jacobian (Limitations below states what each does across a rank boundary). The TRANSIENT entry
points (`rhs`, `mass`, `explicit_rhs`, `as_temporal_problem`, `as_explicit_form_temporal_problem`)
and the plain `std::vector`-based overloads of `l2_error`/`project_initial_condition` stay
single-rank (Limitations below).

## A worked example: boundary conditions and the diffusion-reaction physics module

`fuse_physics::fe::BoundaryConditionManager` names a Dirichlet, Neumann or Robin condition by which
of the six faces of a box `Domain` it sits on (`BoundaryId::XMin`, `XMax`, `YMin`, `YMax`, `ZMin`,
`ZMax`), resolved against a mesh and dof map with no mesh-side tagging required.
`fuse_physics::fe::DiffusionReactionSystem` owns a `Mesh`/`DofMap`/`FEBase`/`BoundaryConditionManager`
together and provides the steady Newton residual (`fuse::num::solve`'s own `ResidualFn` contract)
directly. The test below builds a 3 x 3 mesh of bilinear quadrilaterals, registers one condition of
each kind together with a linear reaction, and checks that the residual vanishes to rounding for the
affine solution `u = x + 2y`, which the bilinear space contains.

```{literalinclude} ../../physics-kit/test/diffusion_reaction_system_test.cpp
:start-at: "TEST(DiffusionReactionSystemTest, ResidualVanishesForAnAffineSolutionWithAllThreeBoundaryKinds) {"
:end-at: "EXPECT_LE(max_abs(fx), bound);"
```

A Dirichlet condition for a steady problem, or one whose data does not depend on time, is built with
`BoundaryCondition::steady_dirichlet(value)`. For time-dependent data set `value_time_derivative` as
well; a transient evaluation refuses a Dirichlet condition without it.

For time integration the system offers two forms. `as_temporal_problem()` is `M u' = f(t, u)` with a
mass operator, for `fuse::num::DirkIntegrator`. `as_explicit_form_temporal_problem()` is
`u' = M^-1 f(t, u)`, for the explicit integrators and `fuse::num::RosenbrockIntegrator`, which take no
mass operator. `physics.diffusion_reaction_transient` measures second order for SDIRK22, Kutta22 and
ROS22, and `physics.diffusion_reaction_steady_order` measures the spatial order of a nonlinear steady
solve for bilinear and biquadratic quadrilaterals and trilinear hexahedra.

`crank_nicolson_step()` (the same function the Gray-Scott species system below uses internally, one
trapezoidal step per call, not through an `Integrator`) can also be driven directly on a plain,
single-variable `DiffusionReactionSystem`. The figure below does that on a 4x4 mesh of the smooth
manufactured problem `u = exp(-t)(1 + sin(pi x) sin(pi y))`
(`diffusion_reaction_transient_test.cpp`'s own `smooth_problem()`), measured by self-convergence on
that one mesh -- the difference between the `n`-step and `2n`-step states to the same final time,
which isolates the temporal error from the mesh's own, step-independent spatial error -- and it
shows the expected order 2:

![Crank-Nicolson temporal order, physics-kit](figures/solvers-temporal-order.png)

*crank_nicolson_step() on smooth_problem(), 4x4 Q1 mesh, self-convergence difference vs. step size;
the same figure, alongside DIRK and Rosenbrock on a plain scalar ODE, is in [](integrators.md).*

## Transferring a field between non-matching meshes

Two independently-built `Mesh`/`DofMap`/`Basis` triples -- a structural mesh and a fluid mesh, say,
neither one derived from the other -- need a field sampled or conservatively projected from one to the
other. `fe/fe_transfer.hpp` builds that as a `fuse::RemapWeights`, which `fuse::WeightsOperator` turns
into a `fuse::LinearOperator` (so `apply`/`apply_transpose`/`row_sums`/`col_sums`/`signature` all work).
Persisting one through the `fuse::backend` library's own `fuse::write_transfer_map`/
`fuse::read_transfer_map` (plain `fuse::` namespace, `fuse/backend/transfer_map_io.hpp`) needs a
`fuse::MeshView` adapter over the DofMap's own local index space, not provided here.

```cpp
#include "fuse/backend/weights_operator.hpp"
#include "fuse/linalg/pcg.hpp"
#include "fuse_physics/fe/fe_transfer.hpp"

using namespace fuse::physics::fe;

BasisRegistry registry;
DofMap source_dof_map(source_mesh, {Variable{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1}},
                      registry);
auto source = make_fe_field_source(source_mesh, source_dof_map, /*variable=*/0, registry).value();

// Consistent: sample the source field AT a set of physical points.
auto h = build_fe_consistent_transfer_weights(source, target_points);
fuse::WeightsOperator op(h.value());
std::vector<double> y(op.rows());
op.apply(source_dof_values, y, /*components=*/1);

// Conservative: project the source field onto a TARGET mesh's own dofs,
// conserving the total over whatever the target mesh covers. No solve --
// cheap, but the row-lumped mass is an approximation of the full consistent one.
auto target = make_fe_field_source(target_mesh, target_dof_map, 0, registry).value();
auto p = build_fe_conservative_transfer_weights(source, target, /*quadrature_degree=*/4);

// Galerkin projection: the FULL (non-lumped) consistent-mass L2 projection,
// y = M_t^{-1} M_ts x, solved by PCG. NOT fixed-cost: apply()/apply_transpose()
// each run a full solve, to the PcgOptions::rel_tol given here (default 1e-10).
fuse::linalg::PcgOptions pcg_options;
pcg_options.rel_tol = 1e-12;
auto g = build_fe_galerkin_projection_operator(source, target, /*quadrature_degree=*/5, pcg_options);
std::vector<double> z(g.value()->rows());
g.value()->apply(source_dof_values, z, /*components=*/1);
g.value()->last_solve().converged;  // diagnostics from the MOST RECENT apply()/apply_transpose() call
```

`make_fe_field_source()` reads the mesh's own element 1 as every element's `GeometryVariant` (a
mixed-topology mesh is not supported) and resolves the matching `Basis` from `registry`; all three
builders are scoped to a scalar (`components == 1`) variable. A target point/quadrature point the
locator cannot place inside the source mesh is refused by default (`E-PHYSICS-TRANSFER-UNCOVERED`);
pass `TransferCoveragePolicy::Zero` to leave that row all-zero instead and keep going (the consistent
builder only -- the conservative and Galerkin builders degrade coverage gracefully on their own, via
`min_tgt_coverage`/`coverage_fraction`).

**Choosing between the conservative and Galerkin variants.** Both conserve the total over the covered
region and both reproduce a constant or affine field exactly (to round-off for the conservative
variant, to the PCG `rel_tol` for the Galerkin one) -- the conservative variant costs ONE assembly pass
and no solve; the Galerkin variant costs a full PCG solve on every `apply()`/`apply_transpose()` call,
in exchange for solving the FULL consistent-mass system KARMA's own `project_cg` solves, not its
row-lumped approximation. `claims().conservative`/`.preserves_constants` are true for the Galerkin
operator only under full target coverage, same as the conservative variant.

**Across ranks.** `gather_source_field_replica(source, environment)` replicates the whole source field
(geometry and global dof ids) across a `ParallelEnvironment`'s ranks; `gather_global_dof_values()` does
the same for the field's own values, once per period if they change.
`build_fe_consistent_transfer_weights_distributed()`/`build_fe_conservative_transfer_weights_distributed()`/
`build_fe_galerkin_projection_operator_distributed()` then build the SAME three kinds of operator
against that replica, each rank producing its own OWNED rows -- for the consistent and conservative
variants, point for point identical (to round-off) to what a single-rank run of the same global problem
would produce; for the Galerkin variant, identical to within each solve's own PCG tolerance, not
round-off (measured on 2 and 3 ranks, both emulated and over a real communicator, all three variants;
see [](../dev/physics-kit.md)'s own "FE transfer" section, including the KARMA-vs-FUSE numbers table for
the Galerkin operator specifically).

## Limitations

- **A Rosenbrock integrator needs a Jacobian action for tight stage tolerances.** Without one it
  differences `explicit_rhs`, whose accuracy limits the stage solve; a tolerance below that limit is
  refused (`E-INTEGRATOR-STAGE-SOLVE-FAILED`). Set `TemporalProblem::jacobian_action`, or use
  `DirkIntegrator` on the mass form.
- **No material-id-keyed properties.** `DiffusionReactionCoefficients` is one position-dependent set
  of coefficients for the whole domain, not a per-block map (the self-generated box meshes carry no
  material/block id at all).
- **A preconditioner is optional.** `fuse::num::solve` differences the residual and needs no matrix.
  `assemble_approximate_jacobian()` returns the matrix a `JacobiPreconditioner` or `SsorPreconditioner`
  can be built from; it leaves out the derivative of a field-dependent diffusion coefficient.
- **General cells are validated on every visit.** A cell with a constant Jacobian (a box, a simplex)
  is validated by one evaluation; a distorted or second-order cell is inspected recursively each time
  it is bound.
- **Mesh generators are boxes.** `generate_box()` makes `Hex8` cells and `generate_2d_box()` makes
  `Quad4` cells. Other cell kinds come from `add_element()` or `from_mesh_view()`; polygonal and
  polyhedral cells are refused (`E-PHYSICS-MESH-CELL-SHAPE`).
- **Bases.** The built-in bases are Lagrange nodal of order at most 2.
- **Dirichlet elimination is single-rank.** `eliminate_dirichlet_rows()` works on a whole triplet
  list and so on one process; on several ranks, impose the boundary rows inside the element
  callback, as the example does.
- **`DiffusionReactionSystem`'s TRANSIENT entry points are single-rank.** `rhs`, `mass`,
  `explicit_rhs`, `as_temporal_problem` and `as_explicit_form_temporal_problem`, and the plain
  `std::vector`-based overloads of `l2_error`/`project_initial_condition`, address a flat buffer by
  a GLOBAL dof number, correct only where that coincides with the LOCAL storage offset a `DistVector`
  actually indexes by, i.e. one rank; each refuses `E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED`, agreed
  across every rank, on more than one rank rather than read or write past a rank-local array. The
  flat buffer is the state type of `fuse::num::TemporalProblem`; the STEADY-part methods take a
  `DistVector` and run on any rank count (above). Lifting this restriction needs the integrator
  interface itself migrated to `BasicDistVector<T>` first (`docs/dev/integrators-design.md`
  Section 8.9), not a change confined to this class.
- **Jacobi and SSOR precondition a distributed Jacobian differently.** `JacobiPreconditioner` scales
  each OWNED row by its own reciprocal diagonal, needing no communication, so it is exact on any
  rank count. `SsorPreconditioner` reads only its own rank's local diagonal block: this is
  BLOCK-JACOBI ACROSS RANKS with SSOR WITHIN each block, a different (still symmetric positive
  definite) preconditioner from the single-rank SSOR it reduces to at one rank, not an approximation
  of it.
- **Domain shapes.** `Domain` refuses `Shape::Hexagon` and `Shape::Unstructured`.
- **FE transfer is scalar and single-topology.** `build_fe_consistent_transfer_weights()`/
  `build_fe_conservative_transfer_weights()`/`build_fe_galerkin_projection_operator()` and their
  `_distributed` variants are scoped to a `components == 1` variable and to a mesh whose every element
  shares `make_fe_field_source()`'s own element-1 `GeometryVariant`. Point location is a per-element
  bounding-box scan, not a tree, so it costs O(n_elements) per query. The conservative variant's
  measured convergence order (about 1.58 on the project's own test problem) is below the idealized P1
  rate of 2; see [](../dev/physics-kit.md)'s own "FE transfer" section for the derivation that is and is
  not available.
- **The Galerkin projection operator is not fixed-cost.** Unlike every other `fuse::LinearOperator` in
  this library, `GalerkinProjectionOperator::apply()`/`apply_transpose()` each run a full PCG solve
  against the target's own consistent mass matrix -- documented cost, not a surprise, but not the "pure
  sparse matvec" every other operator here is. Its reproducibility (two calls, or two different
  partitions, agreeing with each other) is bounded by `PcgOptions::rel_tol`, not round-off; `last_solve()`
  reports the most recent call's own iteration count, residual and convergence flag.

## Error codes

| Code | Meaning |
|---|---|
| `E-PHYSICS-MESH-CELL-SHAPE` | `Mesh::from_mesh_view()` met a cell that has no fixed-node variant (polygon, polyhedron) |
| `E-PHYSICS-DOFMAP-MPI-REQUIRED` | a communicator was given to a build without MPI |
| `E-PHYSICS-DOFMAP-GHOST-WITHOUT-COMMUNICATOR` | the mesh has ghost vertices but no communicator was given |
| `E-PHYSICS-DOFMAP-OWNERSHIP-CONFLICT` | the partition leaves a shared entity without a single owner |
| `E-PHYSICS-DOFMAP-GHOST-UNRESOLVED` | a ghost degree of freedom has no owner among the ranks |
| `E-PHYSICS-DOFMAP-DOF-NOT-VISIBLE` | an index or a `storage()` query names a degree of freedom this rank cannot see |
| `E-PHYSICS-DOFMAP-AGREEMENT-REFUSED`, `E-PHYSICS-DOFMAP-AGREEMENT-COMM-FAILURE` | the ranks disagreed, or the communication that agrees a failure failed |
| `E-PHYSICS-DOFMAP-SUBENTITY-UNSUPPORTED`, `E-PHYSICS-DOFMAP-ORIENTATION-NOT-FOUND`, `E-PHYSICS-DOFMAP-KEY-TOO-WIDE` | structural checks that a conforming mesh and a built-in basis cannot reach |
| `E-PHYSICS-BC-UNKNOWN-BOUNDARY` | a boundary id names an axis beyond the domain's own dimension (e.g. `ZMin` on a 2-D domain) |
| `E-PHYSICS-BC-DUPLICATE` | a second condition was registered on a boundary id that already has one |
| `E-PHYSICS-BC-ROBIN-COEFFICIENT` | a Robin condition's own coefficient was not strictly positive |
| `E-PHYSICS-BC-NO-CONDITIONS` | `resolve()` was called with no condition ever registered |
| `E-PHYSICS-BC-MPI-NOT-SUPPORTED` | `resolve()` was called against a multi-rank `DofMap` |
| `E-PHYSICS-BC-UNMATCHED` | a registered boundary condition matched no side of the mesh at all |
| `E-PHYSICS-DRS-NOT-SCALAR` | `DiffusionReactionSystem` was constructed against a `DofMap` with more than one variable |
| `E-PHYSICS-DRS-NOT-INITIALIZED` | `assemble_residual`, `rhs`, `mass`, `explicit_rhs`, `assemble_approximate_jacobian` or `project_initial_condition` was called before `initialize()` |
| `E-PHYSICS-DRS-DIRICHLET-RATE-MISSING` | a transient evaluation met a Dirichlet condition without `value_time_derivative` |
| `E-PHYSICS-TRANSFER-COMPONENTS` | an FE transfer builder was pointed at a variable with more than one component |
| `E-PHYSICS-TRANSFER-EMPTY-MESH` | `make_fe_field_source()` was given a mesh with no elements |
| `E-PHYSICS-TRANSFER-BASIS` | the `BasisRegistry` has no factory for the variable's own (cell, family, order, continuity) key |
| `E-PHYSICS-TRANSFER-UNCOVERED` | a target point or quadrature point was not inside any source element, under the default `TransferCoveragePolicy::Refuse` |
| `E-PHYSICS-TRANSFER-GID-RANGE` | a global dof id exceeded a `double`'s exact-integer range during a distributed gather |
| `E-PHYSICS-TRANSFER-SHAPE`, `E-PHYSICS-TRANSFER-GATHER` | `gather_global_dof_values()` was given the wrong number of owned values, or ranks disagreed on their own owned count or ordering |
| `E-PHYSICS-TRANSFER-PCG-NOT-CONVERGED` | the Galerkin projection operator's own target-mass PCG solve exhausted `PcgOptions::max_iterations` without meeting `rel_tol` |
| `E-PHYSICS-CN-SIZE`, `E-PHYSICS-CN-INTERVAL`, `E-PHYSICS-CN-SINGULAR`, `E-PHYSICS-CN-DIVERGED` | `crank_nicolson_step()`'s own argument-size, interval, singular-Jacobian and non-convergence refusals |
| `E-PHYSICS-PARTICIPANT-COMPONENT`, `E-PHYSICS-PARTICIPANT-NO-CHECKPOINT`, `E-PHYSICS-PARTICIPANT-RESIDUAL-SHAPE`, `E-PHYSICS-PARTICIPANT-RESIDUAL-DIVERGED` | `DiffusionReactionParticipant`'s own refusals (`coupling/diffusion_reaction_participant.hpp`) |
| `E-PHYSICS-PROVIDER-DESCRIBE`, `E-PHYSICS-PROVIDER-COMPONENT`, `E-PHYSICS-PROVIDER-FIELD`, `E-PHYSICS-PROVIDER-MEMSPACE`, `E-PHYSICS-PROVIDER-BIND`, `E-PHYSICS-PROVIDER-ADVANCE`, `E-PHYSICS-PROVIDER-SAVE`, `E-PHYSICS-PROVIDER-RESTORE` | `ProviderComponent`'s own refusals (`coupling/provider_component.hpp`) |

## Coupling: physics-kit as a FUSE participant

`coupling/diffusion_reaction_participant.hpp` wraps one `DiffusionReactionSystem` as a real
`fuse::Component` + `fuse::ImplicitComponent`: `Component::advance()` steps it in time (Crank-Nicolson,
single rank); `ImplicitComponent::evaluate_residual()` solves it to steady state given a partner's
delivered interface value (any rank count). Two participants coupled this way exchange one Robin
boundary's own reference value against the partner's own domain mean -- a Robin-Robin substructuring
coupling that needs no flux computation on either side.

`coupling/gray_scott_species.hpp` and `coupling/operator_split.hpp` give Gray-Scott U and V as a
reciprocal pair, advanced by `advance_operator_split(SplitScheme::Lie` or `Strang, ...)` -- first- and
second-order operator splitting respectively, reproducing KARMA `master`'s own measured Gray-Scott
temporal-order baseline (`physics.gray_scott_operator_split`). `coupling/gray_scott_provider.hpp`
exposes the same two species through `include/fuse/abi/provider.h`'s plain-C provider ABI; mount either
table into a real `fuse::Component` with `coupling/provider_component.hpp`'s `ProviderComponent`, which
drives ANY `fuse_provider_abi_v1` table, not only these two.

**Re-measured splitting order.** The figure below re-runs `physics.gray_scott_operator_split`'s own
problem (the homogeneous-field reduction to the 0-D kinetics `u' = -u v^2`, `v' = u v^2`, against an
RK4 reference) outside the test suite, over the same four macro steps. The measured rates -- Lie
0.998-0.999, Strang 1.999-2.000 over the three step halvings -- agree with the same bounds measured
previously.

![Gray-Scott Lie vs. Strang splitting order](figures/solvers-gray-scott-splitting.png)

*advance_operator_split() on the homogeneous-field reduction, u0=1, v0=0.2, against an RK4
reference at step 1e-5: Lie order 1, Strang order 2, both within the thresholds
physics.gray_scott_operator_split itself checks (0.85 and 1.8 respectively).*

See docs/dev/physics-kit.md's own "Coupling (S8.2)" section for the full design and what remains open
(a spatially resolved boundary trace, a real-MPI row, the Gray-Scott spatial MMS baseline).

## Tests

The tests are the `physics.*` entries of `ctest` (reference topology, quadrature, basis, geometry
map, `FEBase`, faces, mesh, domain, DOF map, algebraic system, mass, diffusion and transient
reaction-diffusion assembly, the linear solve, a manufactured-solution convergence study of a
steady reaction-diffusion problem solved with Newton-Krylov, boundary conditions, the
diffusion-reaction physics module, the FE transfer point locator and its consistent/conservative/
Galerkin-projection builders -- the Galerkin one reproducing KARMA's own `cg_transfer_accuracy_test.C`
cases side by side with KARMA's own quoted numbers -- their measured convergence order under mesh
refinement, partition independence on 2 and 3 emulated ranks for all three variants, the
Component/ImplicitComponent coupling adapter (single-rank and 1-2-3 emulated-rank rows), the Gray-Scott
operator-split temporal order, and the provider-ABI participant) and, in an MPI build, the
`parallel.physics_*` entries (including `parallel.physics_fe_transfer_mpi`, the same three
partition-independence checks over a real communicator, and `parallel.diffusion_reaction_participant_mpi`).

## See also

- [](linear-algebra.md) for `DistVector`, `DistSparseMatrix`, `pcg`, `gmres` and the preconditioners
  that solve what physics-kit assembles, and for the Newton-Krylov solver.
- [](integrators.md) for stepping a semi-discrete system in time inside a component.
- [](component-interface.md) for wrapping the result as a FUSE component.
- [](build.md) for the option and the installed component.
