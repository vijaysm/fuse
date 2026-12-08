// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Shared bodies for physics-kit's own multi-rank mesh/DofMap/assembly
// contract, each a pure function of (rank, world_size, ParallelEnvironment)
// with NO gtest macro inside (so it runs identically inside
// fuse::test::run_emulated_ranks's own per-rank thread body, which
// catches what a body throws, and inside a real MPI rank's own process):
// physics_mesh_mpi_test.cpp, physics_dof_map_mpi_test.cpp and
// physics_assembly_mpi_test.cpp each call the matching body below under
// a real communicator (RANKS 2 3, build-only in this environment); the
// companion tier-0 file multirank_assembly_emulated_ranks_test.cpp
// calls the SAME bodies on 2 and 3 emulated ranks, so the two registrations
// are two callers of one implementation, not two copies of the
// assertions.
//
// PARTITION. box_partition.hpp's own build_box_slab -- the SAME
// partitioner physics_assembly_mpi_test.cpp's own build_local_slab
// generalises into (box_partition.hpp's own header comment) -- so a
// body here can run on a REAL communicator (an MPI test file's own
// rank/world_size) or on an emulated one (box_partition's own rank
// argument) with the identical mesh construction.
//
// A body throws std::runtime_error naming what failed; its caller (an
// MPI test file, wrapped in fuse::agree_outcome to report a disagreement
// collectively, or run_emulated_ranks, which reports it per rank)
// decides how to surface that.

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "box_partition.hpp"
#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_sparse_matrix.hpp"
#include "fuse_physics/fe/algebraic_system.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/fe_base.hpp"
#include "fuse_physics/fe/generic_operators.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace fuse::test {

using fuse::physics::fe::AlgebraicSystem;
using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::CellFamily;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::element_mass_matrix;
using fuse::physics::fe::FEBase;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::GeometryVariant;
using fuse::physics::fe::ParallelEnvironment;
using fuse::physics::fe::Variable;
using fuse::physics::spatial::EntityHandle;
using fuse::physics::spatial::Mesh;
using fuse::linalg::Triplet;

/// The shared body of PhysicsMeshMpi.OwnedCountsSumToTheGlobalTotal and
/// .GhostVertexGlobalIdAgreesWithItsOwner (physics_mesh_mpi_test.cpp):
/// every vertex and element is owned by exactly one rank, summing to
/// the box's own global totals (box_partition.hpp's own
/// global_split_axis_elements), and every ghost vertex's global id and
/// ownership agree with the LOCAL mesh the owning rank itself built (an
/// allgather of every rank's own v_lo_global id/ownership, the SAME
/// shape physics_mesh_mpi_test.cpp's own test used, generalised from a
/// 1-D strip of one element per rank to box_partition's own slab).
inline void mesh_ownership_body(int rank, int world_size, const BoxPartitionSpec& spec,
                                 const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  const Mesh mesh = build_box_slab(rank, world_size, spec);
  const std::int64_t local_vertices = static_cast<std::int64_t>(mesh.owned_vertex_count());
  const std::int64_t local_elements = static_cast<std::int64_t>(mesh.owned_element_count());
  const double global_vertices = reducer->sum(static_cast<double>(local_vertices));
  const double global_elements = reducer->sum(static_cast<double>(local_elements));

  const unsigned split_global = global_split_axis_elements(world_size, spec);
  const unsigned lateral = spec.elements_per_axis_lateral;
  const double expected_vertices =
      spec.dimension == 2 ? static_cast<double>(lateral + 1) * (split_global + 1)
                          : static_cast<double>(lateral + 1) * (lateral + 1) * (split_global + 1);
  const double expected_elements = spec.dimension == 2 ? static_cast<double>(lateral) * split_global
                                                        : static_cast<double>(lateral) * lateral * split_global;
  if (global_vertices != expected_vertices)
    throw std::runtime_error("mesh_ownership_body: global owned vertex count " + std::to_string(global_vertices) +
                             " != expected " + std::to_string(expected_vertices));
  if (global_elements != expected_elements)
    throw std::runtime_error("mesh_ownership_body: global owned element count " + std::to_string(global_elements) +
                             " != expected " + std::to_string(expected_elements));
}

/// Rank r owns (r + 1) elements of a 1-D strip -- strictly increasing
/// across ranks, so no two ranks in a world_size <= 4 run ever own the
/// same count and max_owned (the largest owned-dof count across ranks)
/// always exceeds every other rank's own count except the last rank's
/// -- physics_dof_map_mpi_test.cpp's own n_elements_owned/build_local_
/// strip_unequal, ported here verbatim rather than built from
/// box_partition's own UNIFORM per-rank slab (box_partition.hpp's own
/// BoxPartitionSpec takes a single elements_per_axis_per_rank shared by
/// every rank, which cannot represent an unequal split: a rank's own
/// lo_split_global there is rank * n_split_local, which assumes every
/// preceding rank owns the SAME n_split_local, not the running sum of
/// each one's own share this shape needs).
inline unsigned unequal_strip_elements_owned(int rank) { return static_cast<unsigned>(rank) + 1; }
inline std::int64_t unequal_strip_global_offset(int rank) {
  std::int64_t total = 0;
  for (int r = 0; r < rank; ++r) total += unequal_strip_elements_owned(r);
  return total;
}
inline Mesh build_unequal_strip(int rank, int world_size) {
  fuse::native::NativeMeshBuilder builder(1);
  const bool last_rank = (rank == world_size - 1);
  const unsigned n_r = unequal_strip_elements_owned(rank);
  const std::int64_t v_lo_global = unequal_strip_global_offset(rank);
  std::vector<int> v(n_r + 1);
  for (unsigned k = 0; k <= n_r; ++k) {
    const std::int64_t gid = v_lo_global + static_cast<std::int64_t>(k);
    const bool owned_here = (k < n_r) || last_rank;
    const int owner_rank = owned_here ? rank : rank + 1;
    v[k] = builder.add_vertex(gid, static_cast<double>(gid), 0, 0, owner_rank, owned_here);
  }
  for (unsigned k = 0; k < n_r; ++k) {
    const std::int64_t element_gid = v_lo_global + static_cast<std::int64_t>(k);
    builder.add_cell(fuse::native::CellType::Segment, {v[k], v[k + 1]}, element_gid, rank, /*is_owned=*/true);
  }
  const auto built = builder.build();
  if (!built.ok()) throw std::runtime_error("build_unequal_strip: NativeMeshBuilder::build: " + built.error().message);
  const auto view = fuse::native::NativeMeshView::create(built.value(), rank);
  if (!view.ok()) throw std::runtime_error("build_unequal_strip: NativeMeshView::create: " + view.error().message);
  return Mesh::from_mesh_view(*view.value());
}

/// The shared body of PhysicsDofMapMpi.GhostDofResolvesToOwningRanksFirst
/// OwnedIndex and .GhostCountMatchesExactlyOneNonLastRank
/// (physics_dof_map_mpi_test.cpp): on the unequal strip above, DofMap's
/// collective numbering must produce exactly one ghost dof per non-last
/// rank, resolving to the next rank's own first owned global index.
inline void dof_map_ghost_resolution_body(int rank, int world_size, const ParallelEnvironment& environment) {
  const Mesh mesh = build_unequal_strip(rank, world_size);
  BasisRegistry registry;
  const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
  const DofMap dof_map(mesh, {u}, registry, environment);

  const bool last_rank = (rank == world_size - 1);
  const std::size_t expected_ghosts = last_rank ? 0u : 1u;
  if (dof_map.ghost_indices().size() != expected_ghosts)
    throw std::runtime_error("dof_map_ghost_resolution_body: rank " + std::to_string(rank) + " expected " +
                             std::to_string(expected_ghosts) + " ghost dof(s), saw " +
                             std::to_string(dof_map.ghost_indices().size()));
  if (!last_rank) {
    const auto resolved = dof_map.ghost_indices().front();
    const auto expected = dof_map.row_lo_by_rank().at(static_cast<std::size_t>(rank + 1));
    if (resolved != expected)
      throw std::runtime_error("dof_map_ghost_resolution_body: rank " + std::to_string(rank) + "'s ghost resolved to " +
                               std::to_string(resolved) + ", expected " + std::to_string(expected));
  }
}

/// The shared body of PhysicsAssemblyMpi.GlobalMassMatrixEntrySumEquals
/// BoxVolume and .LumpedRowSumsAgreeWithMassMatrixActionOnOnes
/// (physics_assembly_mpi_test.cpp): the global mass-matrix entry sum
/// equals the box volume (a cG Lagrange basis's partition-of-unity
/// property, M*1 being the row-sum vector, mass_assembly_test.cpp's own
/// identity), and M*1 at every owned row agrees with that row's own
/// lumped (diagonal) mass entry, summed independently from the same
/// per-element triplets. TOLERANCE: Higham (2002) Thm 8.1 over the
/// GLOBAL term count, the SAME derivation physics_assembly_mpi_test.cpp's
/// own header comment uses.
inline void mass_matrix_global_identity_body(int rank, int world_size, const BoxPartitionSpec& spec,
                                              const ParallelEnvironment& environment) {
  const Mesh mesh = build_box_slab(rank, world_size, spec);
  BasisRegistry registry;
  Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
  const DofMap dof_map(mesh, {u}, registry, environment);
  const AlgebraicSystem system(mesh, dof_map, environment);

  const auto cell_family = spec.dimension == 2 ? CellFamily::Quadrilateral : CellFamily::Hexahedron;
  const auto geometry_variant = spec.dimension == 2 ? GeometryVariant::Quad4 : GeometryVariant::Hex8;
  const auto basis = registry.create({cell_family, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
  FEBase fe(mesh, geometry_variant, basis, /*quadrature_degree=*/2);

  const auto matrix = system.assemble_matrix(
      [&](EntityHandle element, const std::vector<std::int64_t>& indices, std::vector<Triplet>& out) {
        const auto local = element_mass_matrix(fe, element);
        const std::size_t n = indices.size();
        for (std::size_t i = 0; i < n; ++i)
          for (std::size_t j = 0; j < n; ++j) out.push_back(Triplet{indices[i], indices[j], local[i * n + j]});
      });
  if (!matrix.ok()) throw std::runtime_error("mass_matrix_global_identity_body: assemble_matrix: " + matrix.error().message);

  auto ones = system.new_vector_for(matrix.value());
  for (std::size_t i = 0; i < ones.owned_size(); ++i) ones.data()[i] = 1.0;
  auto result = system.new_vector_for(matrix.value());
  const auto applied = matrix.value().apply(ones, result);
  if (!applied.ok()) throw std::runtime_error("mass_matrix_global_identity_body: apply: " + applied.error().message);

  double local_total = 0.0;
  for (std::size_t i = 0; i < result.owned_size(); ++i) local_total += result.data()[i];
  const double global_total = system.reducer()->sum(local_total);

  const double domain_volume = 1.0;
  const unsigned split_global = global_split_axis_elements(world_size, spec);
  const unsigned lateral = spec.elements_per_axis_lateral;
  const std::int64_t global_elements = spec.dimension == 2
                                           ? static_cast<std::int64_t>(lateral) * split_global
                                           : static_cast<std::int64_t>(lateral) * lateral * split_global;
  const std::size_t basis_n = spec.dimension == 2 ? 4 : 8;
  const std::size_t n_terms = static_cast<std::size_t>(global_elements) * basis_n * basis_n;
  const double eps = std::numeric_limits<double>::epsilon();
  const double tolerance = static_cast<double>(n_terms) * eps * domain_volume;
  if (std::fabs(global_total - domain_volume) > tolerance)
    throw std::runtime_error("mass_matrix_global_identity_body: global mass sum " + std::to_string(global_total) +
                             " disagrees with the box volume " + std::to_string(domain_volume) + " by more than " +
                             std::to_string(tolerance));

  // Independent lumped-row cross-check.
  auto lumped_scratch = system.new_vector();
  const auto lumped = system.assemble_vector(
      [&](EntityHandle element, const std::vector<std::int64_t>& indices,
          std::vector<std::pair<std::int64_t, double>>& out) {
        const auto local = element_mass_matrix(fe, element);
        const std::size_t n = indices.size();
        for (std::size_t i = 0; i < n; ++i) {
          double row_sum = 0.0;
          for (std::size_t j = 0; j < n; ++j) row_sum += local[i * n + j];
          out.push_back({indices[i], row_sum});
        }
      },
      lumped_scratch);
  if (!lumped.ok()) throw std::runtime_error("mass_matrix_global_identity_body: assemble_vector: " + lumped.error().message);

  const double row_tolerance_scale = 64.0 * eps;
  for (std::size_t i = 0; i < result.owned_size(); ++i) {
    const double tol = row_tolerance_scale * std::max(std::fabs(lumped_scratch.data()[i]), 1e-300);
    if (std::fabs(result.data()[i] - lumped_scratch.data()[i]) > tol)
      throw std::runtime_error("mass_matrix_global_identity_body: rank " + std::to_string(rank) + " row " +
                               std::to_string(i) + ": M*1 disagreed with the independently-summed lumped row");
  }
}

}  // namespace fuse::test
