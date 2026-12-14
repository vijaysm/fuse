// SPDX-License-Identifier: BSD-3-Clause
// physics-kit/test/physics_fe_transfer_mpi_test.cpp -- fuse_physics::fe
// FE transfer's own partition independence over a REAL multi-rank
// communicator, calling consistent_partition_independence_body
// (fe_transfer_shared_bodies.hpp), the SAME body
// fe_transfer_emulated_ranks_test.cpp's own
// ConsistentTransferMatchesTheSerialReferenceOn2And3Ranks runs on
// emulated ranks at tier 0. Registered with RANKS 2 3
// (physics-kit/test/CMakeLists.txt), build-only under FUSE_ENABLE_MPI=ON
// -- MPI cannot start in this environment, matching every other
// *_mpi_test.cpp in this tree.

#include "fuse/base/config.hpp"

#include <gtest/gtest.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "fuse/backend/weights_operator.hpp"
#include "fuse/field/collective_agreement.hpp"
#include "fuse/linalg/pcg.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/fe_transfer.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"
#include "fuse_physics/spatial/mesh.hpp"

#include "box_partition.hpp"
#include "fe_transfer_shared_bodies.hpp"
#include "fe_transfer_support.hpp"

#include "fuse_test_main.hpp"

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
using fuse::test::galerkin_partition_independence_body;
using fuse::test::fe_transfer_support::sample_p1_field;
using fuse::test::fe_transfer_support::scalar_p1;
using fuse::test::fe_transfer_support::smooth_field;
using fuse::test::global_split_axis_elements;

TEST(PhysicsFeTransferMpi, ConsistentTransferMatchesTheSerialReference) {
  FUSE_REQUIRE_AT_LEAST_RANKS(2);
  int rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);
  const auto environment = fuse::physics::fe::make_mpi_parallel_environment(comm_f);

  BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = 2;
  spec.elements_per_axis_lateral = 5;

  std::mt19937 rng(23);
  std::uniform_real_distribution<double> dist(0.06, 0.94);
  std::vector<Point> targets;
  for (int i = 0; i < 18; ++i) targets.emplace_back(dist(rng), dist(rng), 0.0);

  const fuse::Result<void> local_check = [&]() -> fuse::Result<void> {
    try {
      std::map<std::size_t, double> out_values;
      consistent_partition_independence_body(rank, world_size, spec, targets, environment, out_values);

      // Every rank builds and checks against the SAME single-rank serial
      // reference (redundant across ranks, deliberately -- cheap, and it
      // means a disagreement is attributable to THIS rank's own share
      // rather than needing a second collective to find out which rank
      // saw it).
      const unsigned ny = global_split_axis_elements(world_size, spec);
      Mesh reference_mesh(2);
      reference_mesh.generate_2d_box(spec.elements_per_axis_lateral, ny, Point(0, 0, 0), Point(1, 1, 0));
      BasisRegistry registry;
      DofMap reference_dof_map(reference_mesh, {scalar_p1("u")}, registry);
      auto reference_source = make_fe_field_source(reference_mesh, reference_dof_map, 0, registry).value();
      const auto reference_values = sample_p1_field(reference_mesh, smooth_field);
      auto reference_built = build_fe_consistent_transfer_weights(reference_source, targets);
      if (!reference_built.ok()) return fuse::Failure{"E-TEST-FE-TRANSFER", reference_built.error().message};
      WeightsOperator reference_op(reference_built.value());
      std::vector<double> reference_y(reference_op.rows(), 0.0);
      if (!reference_op.apply(reference_values, reference_y, 1).ok())
        return fuse::Failure{"E-TEST-FE-TRANSFER", "reference apply failed"};

      for (const auto& [j, value] : out_values) {
        if (std::abs(value - reference_y[j]) > 1e-10) {
          return fuse::Failure{"E-TEST-FE-TRANSFER", "target " + std::to_string(j) + " disagreed with the serial reference"};
        }
      }
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-FE-TRANSFER", e.what()};
    }
  }();
  const auto agreed =
      fuse::agree_outcome(comm_f, local_check, "E-TEST-FE-TRANSFER-AGREEMENT", "E-TEST-FE-TRANSFER-COMM-FAILURE",
                          "physics_fe_transfer_mpi_test consistent transfer check");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

// PhysicsFeTransferMpi.ConservativeTransferMatchesTheSerialReference --
// the real-communicator companion to FeTransferEmulatedRanksTest.
// ConservativeTransferMatchesTheSerialReferenceOn2And3Ranks (same
// bodies, same bound), round-2's own "this builder had NO partition-
// independence test at all" item.
TEST(PhysicsFeTransferMpi, ConservativeTransferMatchesTheSerialReference) {
  FUSE_REQUIRE_AT_LEAST_RANKS(2);
  int rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);
  const auto environment = fuse::physics::fe::make_mpi_parallel_environment(comm_f);

  BoxPartitionSpec source_spec;
  source_spec.dimension = 2;
  source_spec.elements_per_axis_per_rank = 2;
  source_spec.elements_per_axis_lateral = 5;
  BoxPartitionSpec target_spec;
  target_spec.dimension = 2;
  target_spec.elements_per_axis_per_rank = 3;
  target_spec.elements_per_axis_lateral = 4;
  constexpr int kQuadratureDegree = 4;

  const fuse::Result<void> local_check = [&]() -> fuse::Result<void> {
    try {
      std::map<std::int64_t, double> out_values;
      conservative_partition_independence_body(rank, world_size, source_spec, target_spec, environment,
                                                kQuadratureDegree, out_values);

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
      if (!reference_built.ok()) return fuse::Failure{"E-TEST-FE-TRANSFER", reference_built.error().message};
      WeightsOperator reference_op(reference_built.value());
      std::vector<double> reference_y(reference_op.rows(), 0.0);
      if (!reference_op.apply(reference_source_values, reference_y, 1).ok())
        return fuse::Failure{"E-TEST-FE-TRANSFER", "reference apply failed"};

      std::map<std::int64_t, double> reference_by_global;
      for (std::size_t i = 0; i < reference_y.size(); ++i) {
        reference_by_global[reference_target_dof_map.local_to_global()[i]] = reference_y[i];
      }

      for (const auto& [global_dof, value] : out_values) {
        if (std::abs(value - reference_by_global.at(global_dof)) > 1e-9) {
          return fuse::Failure{"E-TEST-FE-TRANSFER",
                               "global dof " + std::to_string(global_dof) + " disagreed with the serial reference"};
        }
      }
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-FE-TRANSFER", e.what()};
    }
  }();
  const auto agreed =
      fuse::agree_outcome(comm_f, local_check, "E-TEST-FE-TRANSFER-AGREEMENT", "E-TEST-FE-TRANSFER-COMM-FAILURE",
                          "physics_fe_transfer_mpi_test conservative transfer check");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

// PhysicsFeTransferMpi.GalerkinProjectionMatchesTheSerialReference -- the
// real-communicator companion to FeTransferEmulatedRanksTest.
// GalerkinProjectionMatchesTheSerialReferenceOn2And3Ranks: agreement
// bounded by each solve's own PCG tolerance, not round-off.
TEST(PhysicsFeTransferMpi, GalerkinProjectionMatchesTheSerialReference) {
  FUSE_REQUIRE_AT_LEAST_RANKS(2);
  int rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);
  const auto environment = fuse::physics::fe::make_mpi_parallel_environment(comm_f);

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
  constexpr double kAgreementRatio = 2.0 * 200.0;

  const fuse::Result<void> local_check = [&]() -> fuse::Result<void> {
    try {
      std::map<std::int64_t, double> out_values;
      galerkin_partition_independence_body(rank, world_size, source_spec, target_spec, environment,
                                            kQuadratureDegree, pcg_options, out_values);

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
      if (!reference_built.ok()) return fuse::Failure{"E-TEST-FE-TRANSFER", reference_built.error().message};
      std::vector<double> reference_y(reference_built.value()->rows(), 0.0);
      if (!reference_built.value()->apply(reference_source_values, reference_y, 1).ok())
        return fuse::Failure{"E-TEST-FE-TRANSFER", "reference apply failed"};
      if (!reference_built.value()->last_solve().converged)
        return fuse::Failure{"E-TEST-FE-TRANSFER", "reference PCG solve did not converge"};

      std::map<std::int64_t, double> reference_by_global;
      for (std::size_t i = 0; i < reference_y.size(); ++i) {
        reference_by_global[reference_target_dof_map.local_to_global()[i]] = reference_y[i];
      }

      for (const auto& [global_dof, value] : out_values) {
        const double diff = std::abs(value - reference_by_global.at(global_dof));
        if (diff > kAgreementRatio * pcg_options.rel_tol) {
          return fuse::Failure{"E-TEST-FE-TRANSFER",
                               "global dof " + std::to_string(global_dof) + " disagreed with the serial reference"};
        }
      }
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-FE-TRANSFER", e.what()};
    }
  }();
  const auto agreed =
      fuse::agree_outcome(comm_f, local_check, "E-TEST-FE-TRANSFER-AGREEMENT", "E-TEST-FE-TRANSFER-COMM-FAILURE",
                          "physics_fe_transfer_mpi_test galerkin projection check");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

}  // namespace
