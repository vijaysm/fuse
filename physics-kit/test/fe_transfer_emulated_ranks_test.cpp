// SPDX-License-Identifier: BSD-3-Clause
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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/backend/weights_operator.hpp"
#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/pcg.hpp"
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
using fuse::physics::fe::build_fe_conservative_transfer_weights;
using fuse::physics::fe::build_fe_consistent_transfer_weights;
using fuse::physics::fe::build_fe_galerkin_projection_operator;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::make_fe_field_source;
using fuse::physics::spatial::Mesh;
using fuse::test::BoxPartitionSpec;
using fuse::test::conservative_partition_independence_body;
using fuse::test::consistent_partition_independence_body;
using fuse::test::environment_from_reducer;
using fuse::test::galerkin_partition_independence_body;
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

// physics.fe_transfer_emulated_ranks.ConservativeTransferMatchesTheSerial
// ReferenceOn2And3Ranks -- partition independence of the DISTRIBUTED
// row-lumped builder (round-2 item: this builder previously had NO
// partition-independence test at all). TWO INDEPENDENTLY partitioned,
// genuinely non-matching global meshes (different lateral/split-axis
// resolutions, box_partition.hpp's own build_box_slab for each), so this
// is the distributed analogue of fe_transfer_test.cpp's own serial
// ConservativeOperatorConservesTheTotalOverTheCoveredRegion and
// fe_transfer_convergence_test.cpp's own non-matching pair, not a
// matching-mesh special case.
TEST(FeTransferEmulatedRanksTest, ConservativeTransferMatchesTheSerialReferenceOn2And3Ranks) {
  BoxPartitionSpec source_spec;
  source_spec.dimension = 2;
  source_spec.elements_per_axis_per_rank = 2;
  source_spec.elements_per_axis_lateral = 5;

  BoxPartitionSpec target_spec;
  target_spec.dimension = 2;
  target_spec.elements_per_axis_per_rank = 3;
  target_spec.elements_per_axis_lateral = 4;

  constexpr int kQuadratureDegree = 4;

  for (const int world_size : {2, 3}) {
    const unsigned source_ny = global_split_axis_elements(world_size, source_spec);
    Mesh reference_source_mesh(2);
    reference_source_mesh.generate_2d_box(source_spec.elements_per_axis_lateral, source_ny, Point(0, 0, 0),
                                          Point(1, 1, 0));
    BasisRegistry registry;
    DofMap reference_source_dof_map(reference_source_mesh, {scalar_p1("u")}, registry);
    auto reference_source = make_fe_field_source(reference_source_mesh, reference_source_dof_map, 0, registry).value();
    const auto reference_source_values = sample_p1_field(reference_source_mesh, smooth_field);

    const unsigned target_ny = global_split_axis_elements(world_size, target_spec);
    Mesh reference_target_mesh(2);
    reference_target_mesh.generate_2d_box(target_spec.elements_per_axis_lateral, target_ny, Point(0, 0, 0),
                                          Point(1, 1, 0));
    DofMap reference_target_dof_map(reference_target_mesh, {scalar_p1("u")}, registry);
    auto reference_target = make_fe_field_source(reference_target_mesh, reference_target_dof_map, 0, registry).value();

    auto reference_built =
        build_fe_conservative_transfer_weights(reference_source, reference_target, kQuadratureDegree);
    ASSERT_TRUE(reference_built.ok()) << reference_built.error().message;
    WeightsOperator reference_op(reference_built.value());
    std::vector<double> reference_y(reference_op.rows(), 0.0);
    ASSERT_TRUE(reference_op.apply(reference_source_values, reference_y, 1).ok());

    // Keyed by GLOBAL dof id, not local row index (fe_transfer_support.
    // hpp's own sample_p1_owned_values comment: do not assume local ==
    // global - 1 on a partitioned mesh).
    std::map<std::int64_t, double> reference_by_global;
    for (std::size_t i = 0; i < reference_y.size(); ++i) {
      reference_by_global[reference_target_dof_map.local_to_global()[i]] = reference_y[i];
    }

    std::vector<std::map<std::int64_t, double>> per_rank_values(static_cast<std::size_t>(world_size));
    const auto outcome = fuse::test::run_emulated_ranks(
        world_size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          conservative_partition_independence_body(rank, world_size, source_spec, target_spec,
                                                    environment_from_reducer(reducer), kQuadratureDegree,
                                                    per_rank_values[static_cast<std::size_t>(rank)]);
        });
    ASSERT_TRUE(outcome.ok()) << outcome.describe();

    std::size_t checked = 0;
    for (int rank = 0; rank < world_size; ++rank) {
      for (const auto& [global_dof, value] : per_rank_values[static_cast<std::size_t>(rank)]) {
        EXPECT_NEAR(value, reference_by_global.at(global_dof), 1e-9)
            << "world_size " << world_size << " rank " << rank << " global_dof " << global_dof;
        ++checked;
      }
    }
    EXPECT_EQ(checked, static_cast<std::size_t>(reference_target_dof_map.n_dofs()));
  }
}

// physics.fe_transfer_emulated_ranks.GalerkinProjectionMatchesTheSerial
// ReferenceOn2And3Ranks -- the DISTRIBUTED companion to
// fe_transfer_galerkin_test.cpp's own serial cases. Agreement rule:
// bounded by the SOLVE TOLERANCES, not round-off (fe_transfer.hpp's own
// header, "GALERKIN PROJECTION") -- two independent PCG solves of the
// SAME underlying linear system (one serial, one split across emulated
// ranks) agree to within each solve's own algebraic error, not to machine
// precision; the multiplier reused here is the SAME KARMA-derived ratio
// (fe_transfer_galerkin_test.cpp's own kReproductionRatio comment) on
// BOTH solves' own rel_tol, since the measured disagreement is bounded by
// the sum of each solve's own distance from the one true answer.
TEST(FeTransferEmulatedRanksTest, GalerkinProjectionMatchesTheSerialReferenceOn2And3Ranks) {
  BoxPartitionSpec source_spec;
  source_spec.dimension = 2;
  source_spec.elements_per_axis_per_rank = 2;
  source_spec.elements_per_axis_lateral = 5;

  BoxPartitionSpec target_spec;
  target_spec.dimension = 2;
  target_spec.elements_per_axis_per_rank = 3;
  target_spec.elements_per_axis_lateral = 4;

  constexpr int kQuadratureDegree = 4;
  fuse::linalg::PcgOptions pcg_options;
  pcg_options.rel_tol = 1e-12;
  constexpr double kAgreementRatio = 2.0 * 200.0;  // two independent solves, each up to ~200x their own rel_tol

  for (const int world_size : {2, 3}) {
    const unsigned source_ny = global_split_axis_elements(world_size, source_spec);
    Mesh reference_source_mesh(2);
    reference_source_mesh.generate_2d_box(source_spec.elements_per_axis_lateral, source_ny, Point(0, 0, 0),
                                          Point(1, 1, 0));
    BasisRegistry registry;
    DofMap reference_source_dof_map(reference_source_mesh, {scalar_p1("u")}, registry);
    auto reference_source = make_fe_field_source(reference_source_mesh, reference_source_dof_map, 0, registry).value();
    const auto reference_source_values = sample_p1_field(reference_source_mesh, smooth_field);

    const unsigned target_ny = global_split_axis_elements(world_size, target_spec);
    Mesh reference_target_mesh(2);
    reference_target_mesh.generate_2d_box(target_spec.elements_per_axis_lateral, target_ny, Point(0, 0, 0),
                                          Point(1, 1, 0));
    DofMap reference_target_dof_map(reference_target_mesh, {scalar_p1("u")}, registry);
    auto reference_target = make_fe_field_source(reference_target_mesh, reference_target_dof_map, 0, registry).value();

    auto reference_built = build_fe_galerkin_projection_operator(reference_source, reference_target,
                                                                  kQuadratureDegree, pcg_options);
    ASSERT_TRUE(reference_built.ok()) << reference_built.error().message;
    std::vector<double> reference_y(reference_built.value()->rows(), 0.0);
    ASSERT_TRUE(reference_built.value()->apply(reference_source_values, reference_y, 1).ok());
    ASSERT_TRUE(reference_built.value()->last_solve().converged);

    std::map<std::int64_t, double> reference_by_global;
    for (std::size_t i = 0; i < reference_y.size(); ++i) {
      reference_by_global[reference_target_dof_map.local_to_global()[i]] = reference_y[i];
    }

    std::vector<std::map<std::int64_t, double>> per_rank_values(static_cast<std::size_t>(world_size));
    const auto outcome = fuse::test::run_emulated_ranks(
        world_size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          galerkin_partition_independence_body(rank, world_size, source_spec, target_spec,
                                                environment_from_reducer(reducer), kQuadratureDegree, pcg_options,
                                                per_rank_values[static_cast<std::size_t>(rank)]);
        });
    ASSERT_TRUE(outcome.ok()) << outcome.describe();

    std::size_t checked = 0;
    double max_diff = 0.0;
    for (int rank = 0; rank < world_size; ++rank) {
      for (const auto& [global_dof, value] : per_rank_values[static_cast<std::size_t>(rank)]) {
        const double diff = std::abs(value - reference_by_global.at(global_dof));
        max_diff = std::max(max_diff, diff);
        EXPECT_LE(diff, kAgreementRatio * pcg_options.rel_tol)
            << "world_size " << world_size << " rank " << rank << " global_dof " << global_dof;
        ++checked;
      }
    }
    std::cout << "[ GALERKIN partition independence ] world_size " << world_size << " max diff = " << max_diff
              << ", bound = " << kAgreementRatio * pcg_options.rel_tol << "\n";
    EXPECT_EQ(checked, static_cast<std::size_t>(reference_target_dof_map.n_dofs()));
  }
}

}  // namespace
