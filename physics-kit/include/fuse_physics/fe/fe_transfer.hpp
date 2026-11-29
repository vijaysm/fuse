#pragma once

/// Finite-element field transfer as a `fuse::LinearOperator`: samples or
/// projects a scalar field discretised by one `fe::DofMap`/`fe::Basis` pair
/// onto another mesh's points or dofs, adapted from KARMA's
/// karma_fem_transfer.h/.C, karma_transfer_map.h/.C and
/// karma_distributed_point_locator.h/.C (port-adapted; see
/// docs/dev/physics-kit.md and this file's own sections below).
///
/// WHAT THIS PORTS, AND WHAT IT DOES NOT. KARMA's `KARMAFEMTransfer` has
/// four entry points: `sample` (pointwise, consistent), `project_element`/
/// `project_elements` (an L2 projection coefficient per element, built but
/// never assembled into a global system) and `project_cg` (a full Galerkin
/// L2 projection solved by CG against a target `KARMASystem`). This port
/// keeps the two properties those four entry points actually serve --
/// consistent (pointwise) sampling and a conservative projection -- but
/// re-expresses both as the one thing S5.1 requires of every transfer:
/// `fuse::LinearOperator`'s pure sparse apply/apply_transpose, with no
/// implicit solve inside either. `project_cg`'s CG solve of `M_tgt x = b`
/// is NOT ported (a `LinearOperator` cannot call a solver internally and
/// still satisfy `apply`'s "no accumulation, single-valued" contract at a
/// fixed cost); the conservative variant below is the row-LUMPED
/// (diagonal-mass) Galerkin projection instead -- `M_tgt`'s off-diagonal
/// terms replaced by their own row sum, a standard simplification in the
/// non-matching-mesh transfer literature (e.g. the "conservative" variant
/// of de Boer, van Zuijlen & Bijl, "Review of coupling methods for
/// non-matching meshes", Comput. Methods Appl. Mech. Engrg. 196 (2007)
/// 1515-1525, and the same row-sum-lumping idea `consistent_interp.hpp`'s
/// own `H^T D` already uses for its 1-D nodal case) -- exact for the
/// SAME reason `consistent_interp.hpp`'s header proves `H^T D` exact: a
/// Lagrange basis is a partition of unity (`sum_i phi_i(x) == 1`), so the
/// row-lumped mass IS the row's own achieved integral, not an
/// approximation of it. `KARMATransferMap`'s three `TransferMapRepresentation`
/// values and its own `apply_b`/`validate_distribution` map-level API are
/// also not ported: the `RemapWeights`/`WeightsOperator` pair already
/// wired into `fuse::backend` (`weights_operator.hpp`) is this port's own
/// representation and apply path, used here exactly as
/// `consistent_interp.hpp`/`general_interp.hpp` already use it for every
/// other backend. `transfer_map_io.hpp` (fuse's own, not KARMA's) already
/// persists and reloads any `LinearOperator`'s weights (S5.4); this file
/// adds no second persistence format.
///
/// TWO VARIANTS, ONE PROOF EACH.
///
///   * CONSISTENT (`build_fe_consistent_transfer_weights`): row = a target
///     evaluation point, col = a source dof. `W_jk = phi_k(xi_j)`, `xi_j`
///     the source-mesh reference coordinate `fe::PointLocator` resolves
///     physical point `j` to. Exact for reproducing the source field's own
///     polynomial space (`phi` partition of unity => every row sums to 1),
///     NOT conservative (a dof carries no measure to weight a column sum
///     by -- the same `max_col_defect` caveat `consistent_interp.hpp`
///     documents for `H`, and `col_defect_is_measure_weighted` is set
///     false here for the identical reason).
///
///   * CONSERVATIVE (`build_fe_conservative_transfer_weights`): row =
///     target dof, col = source dof. Built as `W = diag(1/m) * P`, `P_ik =
///     sum_q phi_i^tgt(x_q) * JxW_q * phi_k^src(xi(x_q))` summed over every
///     quadrature point `x_q` of every target element touching dof `i`
///     (the target's OWN quadrature, `fe::FEBase`), `xi(x_q)` that
///     point's source reference coordinate, and `m_i = sum_k P_ik` the
///     ACHIEVED row sum (the row-lumped mass). Because the source basis
///     is a partition of unity at every point this port's own locator
///     resolves, `m_i = sum_q phi_i^tgt(x_q) * JxW_q * 1` over whichever
///     quadrature points landed inside the source mesh -- exactly the
///     target basis function's own integral over the COVERED part of its
///     support, so `W`'s rows sum to 1 wherever `m_i > 0` and the identity
///     `sum_i m_i * y_i == integral_over_covered_region(source field)`
///     holds by construction (the same row-sum-one => total-conserved
///     argument `consistent_interp.hpp`'s header proves for its own
///     `H^T D`, generalised from a 1-D hat function to an arbitrary
///     Lagrange basis and quadrature rule). `test/fe_transfer_test.cpp`
///     checks this identity directly, the same way
///     `ConsistentInterp.TransposeConservesTotalLoad` checks it for `H^T
///     D` -- NOT through `OperatorClaims::conservative` (which needs a
///     measure-weighted column sum no dof has; `col_defect_is_measure_
///     weighted` is false here too, for the same reason it is false for
///     `H`).
///
/// SCOPE. Scalar (`components == 1`) fields only -- refused
/// (E-PHYSICS-TRANSFER-COMPONENTS) for a vector variable, a stated
/// limitation; `LinearOperator::apply`'s own `components` parameter still
/// lets a caller apply a built operator to a multi-component array (each
/// component transferred identically, since the WEIGHTS do not depend on
/// which component), the restriction is only on which Variable this file's
/// own builders may be pointed at. Single topology per mesh (every element
/// the same GeometryVariant) -- true of every mesh physics-kit's own
/// generators (`Mesh::generate_box`/`generate_2d_box`) and
/// `Mesh::from_mesh_view` on a conforming box backend build, `make_fe_
/// field_source` below reads element 1's own kind and uses it as every
/// element's kind in the locator's narrow phase (a mixed-topology mesh
/// would need a per-element kind table, not implemented).
///
/// DISTRIBUTED (S8.1/S8.2's own "partition independence at 2 and 3 ranks"
/// requirement). Mirrors `nodal_remap_distributed.hpp`'s OWN documented
/// design choice for the identical problem (two independently-partitioned,
/// NON-MATCHING meshes, where no shared-topology ghost halo exists to
/// reuse): every rank first replicates the WHOLE source field (geometry +
/// global dof ids, `gather_source_field_replica`) via `ParallelEnvironment`'s
/// `Reducer`, then locates and evaluates against that replica exactly as
/// the serial path does against a local `Mesh` -- robustness over
/// efficiency, the same trade that file's header names and accepts for
/// this exact class of problem, not a new distributed geometric algorithm.
/// `fuse::linalg::Reducer::allgather` is FIXED-size only (`comm.hpp`
/// carries no allgatherv); `detail::allgather_varlen` (fe_transfer.cpp)
/// pads every rank's own buffer to the global max width (one extra
/// `Reducer::max` collective) rather than reaching for a new
/// `Alltoallv`-based primitive -- acceptable for the modest mesh sizes a
/// convergence/partition-independence study needs, the same scale
/// `nodal_remap_distributed.hpp`'s own Allgatherv-of-the-whole-source-mesh
/// choice targets.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "fuse/backend/remap_plan.hpp"
#include "fuse/base/result.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"
#include "fuse_physics/fe/point_locator.hpp"
#include "fuse_physics/fe/reference_topology.hpp"
#include "fuse_physics/geometry.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace fuse::physics::fe {

/// One scalar field: which mesh, which DofMap (built over that mesh),
/// which of the DofMap's own variables (by index, `dof_map->variable(i)`),
/// and the Basis that variable's own BasisKey resolves to against
/// `element_kind` (every element's geometry, this file's own uniform-
/// topology scope). `basis` and `element_kind` are carried explicitly
/// (not re-derived from `dof_map`/`mesh` on every call) because building a
/// Basis from a BasisRegistry is itself a (cheap but non-trivial) lookup
/// `make_fe_field_source` below does once.
struct FEFieldSource {
  const spatial::Mesh* mesh = nullptr;
  const DofMap* dof_map = nullptr;
  unsigned variable = 0;
  Basis basis;  // no default: fe::Basis has no default constructor (basis.hpp); always set by
                // make_fe_field_source or by a caller building one directly from a BasisRegistry.
  GeometryVariant element_kind = GeometryVariant::Tet4;
};

/// Builds `FEFieldSource` for `dof_map->variable(variable)` against
/// `mesh`'s own element 1 geometry kind (the uniform-topology scope this
/// file's header states), resolving the matching Basis through `registry`.
/// Refuses E-PHYSICS-TRANSFER-COMPONENTS for a variable whose own
/// `components != 1` and E-PHYSICS-TRANSFER-EMPTY-MESH for a mesh with no
/// elements at all (nothing to read a representative kind from).
[[nodiscard]] Result<FEFieldSource> make_fe_field_source(const spatial::Mesh& mesh, const DofMap& dof_map,
                                                          unsigned variable, const BasisRegistry& registry);

enum class TransferCoveragePolicy {
  Refuse,  ///< E-PHYSICS-TRANSFER-UNCOVERED on the first point/dof this
           ///< builder cannot locate in the source.
  Zero     ///< an uncovered row is left all-zero (coverage degrades
           ///< gracefully; `max_row_defect`/`min_tgt_coverage` record it).
};

/// The CONSISTENT (pointwise sampling) transfer: see this file's own
/// header for the matrix this builds. `n_rows == target_points.size()`,
/// `n_cols == source.dof_map->n_visible_dofs()` (the SAME local index
/// space -- owned dofs first, then ghosts -- every other `WeightsOperator`
/// caller in this codebase uses, so `x` for the returned operator's
/// `apply` is `source.dof_map->n_visible_dofs()` doubles in that order).
[[nodiscard]] Result<RemapWeights> build_fe_consistent_transfer_weights(
    const FEFieldSource& source, std::span<const Point> target_points,
    const PointLocatorOptions& locator_options = {}, TransferCoveragePolicy policy = TransferCoveragePolicy::Refuse);

/// The CONSERVATIVE (row-lumped Galerkin) transfer: see this file's own
/// header for the matrix this builds and the identity it satisfies.
/// `n_rows == target.dof_map->n_visible_dofs()`, `n_cols == source.dof_map
/// ->n_visible_dofs()`. `quadrature_degree` is the target's own
/// integration degree (`fe::FEBase`'s own contract: exact for `phi_i^tgt *
/// phi_k^src` of that total degree on an affine target element).
[[nodiscard]] Result<RemapWeights> build_fe_conservative_transfer_weights(const FEFieldSource& source,
                                                                          const FEFieldSource& target,
                                                                          int quadrature_degree,
                                                                          const PointLocatorOptions& locator_options = {});

// ---------------------------------------------------------------------------
// Distributed: see this file's own header, "DISTRIBUTED" section, for the
// replicate-then-locate design and its documented trade.
// ---------------------------------------------------------------------------

/// One replicated source element: physical node coordinates and this
/// element's own GLOBAL dof ids for `source.variable` (basis-association
/// order, the same order `DofMap::dof_indices` returns for a
/// `components == 1` variable) -- enough to rebuild a `fe::GeometryMap`
/// and evaluate `source.basis` on any rank, without that rank needing
/// `source.mesh`/`source.dof_map` themselves.
struct ReplicatedElement {
  GeometryVariant variant = GeometryVariant::Tet4;
  std::vector<Point> nodes;
  std::vector<std::int64_t> global_dofs;
};

struct SourceFieldReplica {
  std::vector<ReplicatedElement> elements;  ///< every OWNED element, every rank's, same order on every rank
  BasisKey basis_key;
  std::int64_t global_dof_count = 0;  ///< source.dof_map->n_dofs(); identical on every rank
};

/// COLLECTIVE over `environment.reducer`: every rank of it must call this,
/// including one with zero owned elements. Gathers every rank's own OWNED
/// source elements (`source.dof_map->owns_element_for_assembly`) into one
/// replica every rank holds in full, via `environment.reducer->allgather`
/// (padded to the global max per-rank byte count -- see this file's own
/// "DISTRIBUTED" header section).
[[nodiscard]] Result<SourceFieldReplica> gather_source_field_replica(const FEFieldSource& source,
                                                                      const ParallelEnvironment& environment);

/// Replicates `local_owned_values` (`dof_map.n_local_dofs()` doubles, this
/// rank's own OWNED dof values in GLOBAL ascending order -- i.e.
/// `local_owned_values[i]` is global dof `dof_map.first_owned_dof() + i`)
/// into one array of `dof_map.n_dofs()` doubles, indexed directly by
/// GLOBAL dof id, identical on every rank -- the `x` a `SourceFieldReplica`-
/// built operator's `apply` expects, refreshed once per period the same
/// way `nodal_remap_distributed.hpp`'s own `apply_distributed_H` refreshes
/// its replicated source values. COLLECTIVE over `environment.reducer`.
[[nodiscard]] Result<std::vector<double>> gather_global_dof_values(const DofMap& dof_map,
                                                                    std::span<const double> local_owned_values,
                                                                    const ParallelEnvironment& environment);

/// The CONSISTENT transfer against a replica: `n_rows ==
/// owned_target_points.size()` (THIS rank's own owned evaluation points --
/// `nodal_remap_distributed.hpp`'s own per-rank row-ownership convention),
/// `n_cols == replica.global_dof_count`, column `k` = GLOBAL source dof
/// `k` directly (no further translation). NOT itself collective (every
/// rank already holds the full replica); call once per rank after
/// `gather_source_field_replica`.
[[nodiscard]] Result<RemapWeights> build_fe_consistent_transfer_weights_distributed(
    const SourceFieldReplica& replica, std::span<const Point> owned_target_points,
    const PointLocatorOptions& locator_options = {}, TransferCoveragePolicy policy = TransferCoveragePolicy::Refuse);

/// The CONSERVATIVE transfer against a replica, for THIS rank's own owned
/// target elements. COLLECTIVE over `environment.reducer`: assembles local
/// (target GLOBAL dof, source GLOBAL dof, value) triplets from every
/// element `target.dof_map->owns_element_for_assembly` names, then
/// `Reducer::allgather`s the full triplet list (the same padded-allgather
/// trade as `gather_source_field_replica`) so every rank can sum the
/// SAME global list of contributions to a shared target dof before
/// keeping only the rows it owns -- the row-lumped normalisation (this
/// file's own header) is applied AFTER that sum, so a target dof shared
/// between two ranks' own elements is still normalised against its
/// TRUE, global row sum, not a per-rank partial one. `n_rows ==
/// target.dof_map->n_local_dofs()` (this rank's own OWNED target dofs,
/// row `i` = global dof `target.dof_map->first_owned_dof() + i`),
/// `n_cols == source_replica.global_dof_count`.
[[nodiscard]] Result<RemapWeights> build_fe_conservative_transfer_weights_distributed(
    const SourceFieldReplica& source_replica, const FEFieldSource& target, int quadrature_degree,
    const ParallelEnvironment& environment, const PointLocatorOptions& locator_options = {});

}  // namespace fuse::physics::fe
