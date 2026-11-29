// physics.fe_transfer_emulated_ranks -- partition independence of the
// DISTRIBUTED FE transfer builders (fe_transfer.hpp): splitting the SAME
// global source mesh and the SAME global set of target points across 2 or
// 3 EMULATED ranks (test/support/emulated_ranks.hpp) must reproduce,
// value for value, what a single-rank (serial) computation gives for the
// identical global problem -- "partition independence at 2 and 3 ranks"
// (S8.1/S8.2's own task). The shared body is
// fe_transfer_shared_bodies.hpp's own consistent_partition_independence_
// body; the companion real-communicator row is
// physics_fe_transfer_mpi_test.cpp (compiled under FUSE_ENABLE_MPI, never
// executed in this environment).

#include "fuse_physics/fe/fe_transfer.hpp"

#include <map>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/backend/weights_operator.hpp"
#include "fuse/linalg/comm.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/spatial/mesh.hpp"

#include "box_partition.hpp"
#include "emulated_ranks.hpp"
#include "fe_transfer_shared_bodies.hpp"
#include "fe_transfer_support.hpp"

namespace {

using fuse::WeightsOperator;
using fuse::physics::Point;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::build_fe_consistent_transfer_weights;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::make_fe_field_source;
using fuse::physics::spatial::Mesh;
using fuse::test::BoxPartitionSpec;
using fuse::test::consistent_partition_independence_body;
using fuse::test::environment_from_reducer;
using fuse::test::fe_transfer_support::sample_p1_field;
using fuse::test::fe_transfer_support::scalar_p1;
using fuse::test::fe_transfer_support::smooth_field;
using fuse::test::global_split_axis_elements;

// physics.fe_transfer_emulated_ranks.ConsistentTransferMatchesTheSerial
// ReferenceOn2And3Ranks -- the actual partition-independence check.
TEST(FeTransferEmulatedRanksTest, ConsistentTransferMatchesTheSerialReferenceOn2And3Ranks) {
  BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = 2;
  spec.elements_per_axis_lateral = 5;

  std::mt19937 rng(23);
  std::uniform_real_distribution<double> dist(0.06, 0.94);
  std::vector<Point> targets;
  for (int i = 0; i < 18; ++i) targets.emplace_back(dist(rng), dist(rng), 0.0);

  for (const int world_size : {2, 3}) {
    const unsigned ny = global_split_axis_elements(world_size, spec);
    Mesh reference_mesh(2);
    reference_mesh.generate_2d_box(spec.elements_per_axis_lateral, ny, Point(0, 0, 0), Point(1, 1, 0));
    BasisRegistry registry;
    DofMap reference_dof_map(reference_mesh, {scalar_p1("u")}, registry);
    auto reference_source = make_fe_field_source(reference_mesh, reference_dof_map, 0, registry).value();
    const auto reference_values = sample_p1_field(reference_mesh, smooth_field);
    auto reference_built = build_fe_consistent_transfer_weights(reference_source, targets);
    ASSERT_TRUE(reference_built.ok()) << reference_built.error().message;
    WeightsOperator reference_op(reference_built.value());
    std::vector<double> reference_y(reference_op.rows(), 0.0);
    ASSERT_TRUE(reference_op.apply(reference_values, reference_y, 1).ok());

    std::vector<std::map<std::size_t, double>> per_rank_values(static_cast<std::size_t>(world_size));
    const auto outcome = fuse::test::run_emulated_ranks(
        world_size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          consistent_partition_independence_body(rank, world_size, spec, targets, environment_from_reducer(reducer),
                                                  per_rank_values[static_cast<std::size_t>(rank)]);
        });
    ASSERT_TRUE(outcome.ok()) << outcome.describe();

    std::size_t checked = 0;
    for (int rank = 0; rank < world_size; ++rank) {
      for (const auto& [j, value] : per_rank_values[static_cast<std::size_t>(rank)]) {
        EXPECT_NEAR(value, reference_y[j], 1e-10)
            << "world_size " << world_size << " rank " << rank << " target " << j;
        ++checked;
      }
    }
    EXPECT_EQ(checked, targets.size());
  }
}

}  // namespace
