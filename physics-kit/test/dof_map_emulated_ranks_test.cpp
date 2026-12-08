// SPDX-License-Identifier: BSD-3-Clause
// fuse::physics::fe::DofMap numbered collectively by 2 and 3 emulated
// ranks (test/support/emulated_ranks.hpp), through the constructor that
// takes a ParallelEnvironment.
//
// The mesh is a strip of segments along x. Rank r owns r + 1 elements, so
// the owned-dof counts differ from rank to rank; its vertices are numbered
// from the total of the elements of the ranks before it, and its last
// vertex is owned by rank r + 1 (a ghost here) except on the last rank.
// With one P1 unknown per vertex the global numbering is known in closed
// form: rank r owns r + 1 dofs (the last rank one more), numbered
// contiguously after those of the ranks before it, and its one ghost dof
// is the first dof owned by rank r + 1.

#include "fuse_physics/fe/dof_map.hpp"

#include "fuse_physics/fe/algebraic_system.hpp"

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/base/error.hpp"

#include "emulated_ranks.hpp"
#include "fuse/backend/native_mesh.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace {

using fuse::physics::fe::AlgebraicSystem;
using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::ParallelEnvironment;
using fuse::physics::fe::Variable;
using fuse::physics::spatial::Mesh;

std::int64_t elements_before(int rank) {
  std::int64_t total = 0;
  for (int r = 0; r < rank; ++r) total += r + 1;
  return total;
}

// `ghost_gid_shift` moves the global id of the ghost vertex of every rank
// but the last: with a nonzero shift the rank named as its owner holds no
// vertex of that id.
Mesh build_strip(int rank, int size, std::int64_t ghost_gid_shift = 0) {
  fuse::native::NativeMeshBuilder builder(1);
  const bool last = rank == size - 1;
  const int n_elements = rank + 1;
  const std::int64_t first = elements_before(rank);
  std::vector<int> vertex(static_cast<std::size_t>(n_elements) + 1);
  for (int k = 0; k <= n_elements; ++k) {
    const bool owned = k < n_elements || last;
    const std::int64_t gid = first + k + (owned ? 0 : ghost_gid_shift);
    vertex[static_cast<std::size_t>(k)] =
        builder.add_vertex(gid, static_cast<double>(first + k), 0, 0, owned ? rank : rank + 1, owned);
  }
  for (int k = 0; k < n_elements; ++k)
    builder.add_cell(fuse::native::CellType::Segment,
                     {vertex[static_cast<std::size_t>(k)], vertex[static_cast<std::size_t>(k) + 1]}, first + k, rank,
                     /*is_owned=*/true);
  const auto built = builder.build();
  if (!built.ok()) throw std::runtime_error("NativeMeshBuilder::build: " + built.error().message);
  const auto view = fuse::native::NativeMeshView::create(built.value(), rank);
  if (!view.ok()) throw std::runtime_error("NativeMeshView::create: " + view.error().message);
  return Mesh::from_mesh_view(*view.value());
}

// DofMap asks its environment for a reducer only; an exchanger is asked
// for by the algebraic system (assembling_environment_of below).
ParallelEnvironment environment_of(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = [](const fuse::linalg::GhostPattern&, std::size_t)
      -> std::shared_ptr<const fuse::linalg::GhostExchanger> {
    throw std::logic_error("DofMap must not build a ghost exchanger");
  };
  return environment;
}

struct Numbering {
  std::int64_t n_dofs = -1, n_local = -1, first_owned = -1;
  std::vector<std::int64_t> row_lo, ghosts, local_to_global;
  std::vector<std::vector<std::int64_t>> element_dofs;
};

TEST(DofMapEmulatedRanksTest, StripIsNumberedContiguouslyByRankWithGhostsResolved) {
  for (const int size : {2, 3}) {
    std::vector<Numbering> seen(static_cast<std::size_t>(size));
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const Mesh mesh = build_strip(rank, size);
          BasisRegistry registry;
          const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
          const DofMap dof_map(mesh, {u}, registry, environment_of(reducer));
          Numbering& mine = seen[static_cast<std::size_t>(rank)];  // one slot per rank: no lock needed
          mine.n_dofs = dof_map.n_dofs();
          mine.n_local = dof_map.n_local_dofs();
          mine.first_owned = dof_map.first_owned_dof();
          mine.row_lo = dof_map.row_lo_by_rank();
          mine.ghosts = dof_map.ghost_indices();
          mine.local_to_global = dof_map.local_to_global();
          for (fuse::physics::spatial::EntityHandle e = 1; e <= mesh.n_elements(); ++e) {
            std::vector<std::int64_t> indices;
            dof_map.dof_indices(e, indices);
            mine.element_dofs.push_back(indices);
          }
        });
    ASSERT_TRUE(outcome.ok()) << "size " << size << "\n" << outcome.describe();

    const std::int64_t n_vertices = elements_before(size) + 1;
    std::vector<std::int64_t> expected_row_lo;
    for (int r = 0; r < size; ++r) expected_row_lo.push_back(elements_before(r));
    for (int rank = 0; rank < size; ++rank) {
      const Numbering& n = seen[static_cast<std::size_t>(rank)];
      const bool last = rank == size - 1;
      SCOPED_TRACE("size " + std::to_string(size) + " rank " + std::to_string(rank));
      EXPECT_EQ(n.n_dofs, n_vertices);
      EXPECT_EQ(n.n_local, rank + 1 + (last ? 1 : 0));
      EXPECT_EQ(n.first_owned, elements_before(rank));
      EXPECT_EQ(n.row_lo, expected_row_lo);
      // The global index of a dof equals the global id of its vertex here:
      // vertices are numbered in rank order and each rank owns its own.
      if (last) {
        EXPECT_TRUE(n.ghosts.empty());
      } else {
        ASSERT_EQ(n.ghosts.size(), 1u);
        EXPECT_EQ(n.ghosts[0], elements_before(rank + 1));
      }
      EXPECT_EQ(n.local_to_global.size(), static_cast<std::size_t>(n.n_local) + (last ? 0u : 1u));
      ASSERT_EQ(n.element_dofs.size(), static_cast<std::size_t>(rank) + 1);
      for (int k = 0; k <= rank; ++k) {
        const std::vector<std::int64_t> expected = {elements_before(rank) + k, elements_before(rank) + k + 1};
        EXPECT_EQ(n.element_dofs[static_cast<std::size_t>(k)], expected) << "element " << k;
      }
    }
  }
}

// Rank 0 holds a ghost vertex that rank 1, named as its owner, does not
// hold. Rank 0 cannot resolve that dof; rank 1 has nothing unresolved. Both
// ranks must refuse, with the same message, naming rank 0 and its count.
TEST(DofMapEmulatedRanksTest, AGhostItsOwnerDoesNotHoldIsRefusedOnEveryRankNamingTheOrigin) {
  for (const int size : {2, 3}) {
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const Mesh mesh = build_strip(rank, size, rank == 0 ? 1000 : 0);
          BasisRegistry registry;
          const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
          const DofMap dof_map(mesh, {u}, registry, environment_of(reducer));
        });
    EXPECT_TRUE(outcome.communicator_failure.empty()) << outcome.communicator_failure;
    const std::string expected_origin =
        "DofMap::resolve_numbering_collectively: rank 0 of " + std::to_string(size) +
        " refused (1 refusing rank(s); the lowest-numbered is reported) with E-PHYSICS-DOFMAP-GHOST-UNRESOLVED: "
        "1 ghost dof(s) on this rank were not reported as OWNED by their candidate owner";
    for (int rank = 0; rank < size; ++rank) {
      const std::string& error = outcome.error[static_cast<std::size_t>(rank)];
      EXPECT_NE(error.find(expected_origin), std::string::npos) << "size " << size << " rank " << rank << ": " << error;
      EXPECT_EQ(error, outcome.error[0]) << "every rank must refuse with the identical message";
    }
  }
}

ParallelEnvironment assembling_environment_of(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = fuse::test::emulated_exchanger_factory(reducer);
  return environment;
}

// Assembly over the strip on 2 and 3 emulated ranks. Every element adds 1
// to each of its two dofs and the matrix [[2, 1], [1, 2]]. The strip has
// N = 1 + 2 + ... + size elements and N + 1 vertices, numbered in order,
// so the assembled vector is 1 at the two end vertices and 2 elsewhere,
// and the matrix applied to the vector of ones is 3 at the ends and 6
// elsewhere, whichever rank assembled the element. All values are small
// integers, so the comparisons are exact.
TEST(DofMapEmulatedRanksTest, VectorAndMatrixAssemblyOverTheStripMatchTheClosedForm) {
  for (const int size : {2, 3}) {
    const std::int64_t last_dof = elements_before(size);
    std::vector<std::string> wrong(static_cast<std::size_t>(size));
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const Mesh mesh = build_strip(rank, size);
          BasisRegistry registry;
          const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
          const auto environment = assembling_environment_of(reducer);
          const DofMap dof_map(mesh, {u}, registry, environment);
          const AlgebraicSystem system(mesh, dof_map, environment);
          std::string& mine = wrong[static_cast<std::size_t>(rank)];

          auto load = system.new_vector();
          const auto assembled = system.assemble_vector(
              [](fuse::physics::spatial::EntityHandle, const std::vector<std::int64_t>& indices,
                 std::vector<std::pair<std::int64_t, double>>& out) {
                for (const auto index : indices) out.emplace_back(index, 1.0);
              },
              load);
          if (!assembled.ok()) throw std::runtime_error("assemble_vector: " + assembled.error().message);

          const auto matrix = system.assemble_matrix(
              [](fuse::physics::spatial::EntityHandle, const std::vector<std::int64_t>& indices,
                 std::vector<fuse::linalg::Triplet>& out) {
                for (std::size_t a = 0; a < indices.size(); ++a)
                  for (std::size_t b = 0; b < indices.size(); ++b)
                    out.push_back({indices[a], indices[b], a == b ? 2.0 : 1.0});
              });
          if (!matrix.ok()) throw std::runtime_error("assemble_matrix: " + matrix.error().message);
          auto ones = system.new_vector_for(matrix.value());
          auto product = system.new_vector_for(matrix.value());
          for (std::size_t i = 0; i < ones.owned_size(); ++i) ones.data()[i] = 1.0;
          const auto applied = matrix.value().apply(ones, product);
          if (!applied.ok()) throw std::runtime_error("apply: " + applied.error().message);

          if (load.owned_size() != static_cast<std::size_t>(dof_map.n_local_dofs())) mine += "owned size; ";
          for (std::size_t i = 0; i < load.owned_size(); ++i) {
            const std::int64_t global = dof_map.first_owned_dof() + static_cast<std::int64_t>(i);
            const bool end = global == 0 || global == last_dof;
            if (load.data()[i] != (end ? 1.0 : 2.0))
              mine += "vector at dof " + std::to_string(global) + " is " + std::to_string(load.data()[i]) + "; ";
            if (product.data()[i] != (end ? 3.0 : 6.0))
              mine += "matrix row sum at dof " + std::to_string(global) + " is " + std::to_string(product.data()[i]) + "; ";
          }
        });
    ASSERT_TRUE(outcome.ok()) << "size " << size << "\n" << outcome.describe();
    for (int rank = 0; rank < size; ++rank)
      EXPECT_TRUE(wrong[static_cast<std::size_t>(rank)].empty())
          << "size " << size << " rank " << rank << ": " << wrong[static_cast<std::size_t>(rank)];
  }
}

// LocalIndexOfGlobalInvertsLocalToGlobalAcrossRanksIncludingTheGhost --
// for every owned AND ghost dof on 2 and 3 emulated ranks,
// local_index_of_global(local_to_global()[i]) must return i exactly
// (the identity local_to_global/local_index_of_global together state);
// a global index outside the strip (never owned anywhere this rank can
// see) is refused by name on every rank.
TEST(DofMapEmulatedRanksTest, LocalIndexOfGlobalInvertsLocalToGlobalAcrossRanksIncludingTheGhost) {
  for (const int size : {2, 3}) {
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const Mesh mesh = build_strip(rank, size);
          BasisRegistry registry;
          const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
          const DofMap dof_map(mesh, {u}, registry, environment_of(reducer));
          const auto& l2g = dof_map.local_to_global();
          for (std::size_t i = 0; i < l2g.size(); ++i)
            if (dof_map.local_index_of_global(l2g[i]) != static_cast<std::int64_t>(i))
              throw std::runtime_error("local_index_of_global did not invert local_to_global at local index " +
                                       std::to_string(i));
          const std::int64_t out_of_range = dof_map.n_dofs();  // never owned or ghost anywhere
          try {
            (void)dof_map.local_index_of_global(out_of_range);
            throw std::runtime_error("an out-of-range global index must be refused");
          } catch (const fuse::InvalidArgument& e) {
            if (std::string(e.what()).find("E-PHYSICS-DOFMAP-GLOBAL-NOT-VISIBLE") == std::string::npos)
              throw std::runtime_error(std::string("refused for another reason: ") + e.what());
          }
        });
    ASSERT_TRUE(outcome.ok()) << "size " << size << "\n" << outcome.describe();
  }
}

}  // namespace
