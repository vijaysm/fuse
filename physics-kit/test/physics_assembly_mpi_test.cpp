// SPDX-License-Identifier: BSD-3-Clause
// physics-kit/test/physics_assembly_mpi_test.cpp -- the GLOBAL assembled
// mass matrix over a REAL, multi-rank partitioned box, calling
// mass_matrix_global_identity_body (multirank_shared_bodies.hpp), the
// SAME body multirank_assembly_emulated_ranks_test.cpp's own
// GlobalMassMatrixIdentityOn2And3RanksIn2DAnd3D runs on emulated ranks
// at tier 0. Registered with RANKS 2 3 (physics-kit/test/CMakeLists.txt),
// build-only under FUSE_ENABLE_MPI=ON -- MPI cannot start in this
// environment, matching every other *_mpi_test.cpp in this tree.

#include "fuse/base/config.hpp"

#include <gtest/gtest.h>
#include <mpi.h>

#include <stdexcept>

#include "fuse/field/collective_agreement.hpp"
#include "multirank_shared_bodies.hpp"

#include "fuse_test_main.hpp"

namespace {

TEST(PhysicsAssemblyMpi, GlobalMassMatrixIdentityDimension3) {
  FUSE_REQUIRE_AT_LEAST_RANKS(2);
  int rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);
  fuse::test::BoxPartitionSpec spec;
  spec.dimension = 3;
  spec.elements_per_axis_per_rank = 2;
  spec.elements_per_axis_lateral = 2;
  const auto environment = fuse::physics::fe::make_mpi_parallel_environment(comm_f);

  const fuse::Result<void> local_check = [&]() -> fuse::Result<void> {
    try {
      fuse::test::mass_matrix_global_identity_body(rank, world_size, spec, environment);
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-MASS-IDENTITY", e.what()};
    }
  }();
  const auto agreed = fuse::agree_outcome(comm_f, local_check, "E-TEST-MASS-IDENTITY-AGREEMENT",
                                          "E-TEST-MASS-IDENTITY-COMM-FAILURE", "physics_assembly_mpi_test mass check");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

TEST(PhysicsAssemblyMpi, GlobalMassMatrixIdentityDimension2) {
  FUSE_REQUIRE_AT_LEAST_RANKS(2);
  int rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);
  fuse::test::BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = 2;
  spec.elements_per_axis_lateral = 2;
  const auto environment = fuse::physics::fe::make_mpi_parallel_environment(comm_f);

  const fuse::Result<void> local_check = [&]() -> fuse::Result<void> {
    try {
      fuse::test::mass_matrix_global_identity_body(rank, world_size, spec, environment);
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-MASS-IDENTITY", e.what()};
    }
  }();
  const auto agreed = fuse::agree_outcome(comm_f, local_check, "E-TEST-MASS-IDENTITY-AGREEMENT",
                                          "E-TEST-MASS-IDENTITY-COMM-FAILURE", "physics_assembly_mpi_test mass check");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

}  // namespace
