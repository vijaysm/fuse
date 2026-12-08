// SPDX-License-Identifier: BSD-3-Clause
// fuse::physics::fe::DofMap and AlgebraicSystem on a partition with ghost
// elements (BoxPartitionSpec::include_ghost_elements). Both loop over
// owned elements only (Mesh::is_element_owned: DofMap::classify_owned_and_
// ghost_dofs, AlgebraicSystem::assemble_vector and assemble_matrix), so a
// ghost element adds no dof key and no assembled contribution. The same
// partition built with and without ghost elements gives an identical
// DofMap (owned and visible dof counts) and an identical assembled vector,
// on 2 and 3 emulated ranks.

#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "box_partition.hpp"
#include "emulated_ranks.hpp"
#include "fuse_physics/fe/algebraic_system.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"

namespace {

using fuse::physics::fe::AlgebraicSystem;
using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::ParallelEnvironment;
using fuse::physics::fe::Variable;
using fuse::test::BoxPartitionSpec;
using fuse::test::build_box_slab;

ParallelEnvironment environment_of(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = fuse::test::emulated_exchanger_factory(reducer);
  return environment;
}

TEST(DofMapGhostElementsTest, DofMapCountsAreIdenticalWithAndWithoutGhostElementsOn2And3Ranks) {
  for (const int size : {2, 3}) {
    for (const unsigned dimension : {2u, 3u}) {
      BoxPartitionSpec spec_no_ghost;
      spec_no_ghost.dimension = dimension;
      spec_no_ghost.elements_per_axis_per_rank = 2;
      spec_no_ghost.elements_per_axis_lateral = 2;
      spec_no_ghost.include_ghost_elements = false;
      BoxPartitionSpec spec_ghost = spec_no_ghost;
      spec_ghost.include_ghost_elements = true;

      const auto outcome = fuse::test::run_emulated_ranks(
          size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
            const auto environment = environment_of(reducer);
            const auto mesh_a = build_box_slab(rank, size, spec_no_ghost);
            const auto mesh_b = build_box_slab(rank, size, spec_ghost);
            ASSERT_GT(mesh_b.n_elements(), mesh_a.n_elements())
                << "the ghost-element partition must actually add ghost elements for this test to mean anything";

            BasisRegistry registry;
            const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
            const DofMap dof_a(mesh_a, {u}, registry, environment);
            const DofMap dof_b(mesh_b, {u}, registry, environment);
            EXPECT_EQ(dof_a.n_local_dofs(), dof_b.n_local_dofs()) << "rank " << rank;
            EXPECT_EQ(dof_a.n_visible_dofs(), dof_b.n_visible_dofs()) << "rank " << rank;
            EXPECT_EQ(dof_a.n_dofs(), dof_b.n_dofs()) << "rank " << rank;
          });
      ASSERT_TRUE(outcome.ok()) << "size " << size << " dimension " << dimension << "\n" << outcome.describe();
    }
  }
}

TEST(DofMapGhostElementsTest, AssembledVectorIsIdenticalWithAndWithoutGhostElementsOn2And3Ranks) {
  for (const int size : {2, 3}) {
    for (const unsigned dimension : {2u, 3u}) {
      BoxPartitionSpec spec_no_ghost;
      spec_no_ghost.dimension = dimension;
      spec_no_ghost.elements_per_axis_per_rank = 2;
      spec_no_ghost.elements_per_axis_lateral = 2;
      spec_no_ghost.include_ghost_elements = false;
      BoxPartitionSpec spec_ghost = spec_no_ghost;
      spec_ghost.include_ghost_elements = true;

      const auto outcome = fuse::test::run_emulated_ranks(
          size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
            const auto environment = environment_of(reducer);
            const auto mesh_a = build_box_slab(rank, size, spec_no_ghost);
            const auto mesh_b = build_box_slab(rank, size, spec_ghost);

            BasisRegistry registry;
            const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
            const DofMap dof_a(mesh_a, {u}, registry, environment);
            const DofMap dof_b(mesh_b, {u}, registry, environment);
            const AlgebraicSystem sys_a(mesh_a, dof_a, environment);
            const AlgebraicSystem sys_b(mesh_b, dof_b, environment);

            auto va = sys_a.new_vector();
            auto vb = sys_b.new_vector();
            const auto assemble_ones = [](fuse::physics::spatial::EntityHandle,
                                           const std::vector<std::int64_t>& indices,
                                           std::vector<std::pair<std::int64_t, double>>& out) {
              for (const auto g : indices) out.push_back({g, 1.0});
            };
            const auto res_a = sys_a.assemble_vector(assemble_ones, va);
            const auto res_b = sys_b.assemble_vector(assemble_ones, vb);
            ASSERT_TRUE(res_a.ok()) << res_a.error().message;
            ASSERT_TRUE(res_b.ok()) << res_b.error().message;
            ASSERT_TRUE(va.update_ghosts().ok());
            ASSERT_TRUE(vb.update_ghosts().ok());

            ASSERT_EQ(dof_a.n_visible_dofs(), dof_b.n_visible_dofs()) << "rank " << rank;
            for (std::int64_t i = 0; i < dof_a.n_visible_dofs(); ++i)
              EXPECT_EQ(va.data()[static_cast<std::size_t>(i)], vb.data()[static_cast<std::size_t>(i)])
                  << "rank " << rank << " local dof " << i;
          });
      ASSERT_TRUE(outcome.ok()) << "size " << size << " dimension " << dimension << "\n" << outcome.describe();
    }
  }
}

}  // namespace
