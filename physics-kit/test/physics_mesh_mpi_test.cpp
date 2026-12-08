// SPDX-License-Identifier: BSD-3-Clause
// physics-kit/test/physics_mesh_mpi_test.cpp -- fuse_physics::spatial::Mesh
// bound to a REAL multi-rank fuse::backend::NativeMeshView over
// MPI_COMM_WORLD, calling mesh_ownership_body (multirank_shared_bodies.hpp),
// the SAME body multirank_assembly_emulated_ranks_test.cpp's own
// MeshOwnershipMatchesTheGlobalBoxOn2And3Ranks runs on emulated ranks at
// tier 0 -- one implementation, two callers. Registered with RANKS 2 3
// through fuse_add_mpi_test(... SRC_DIR .) from physics-kit/test/
// CMakeLists.txt, where the fuse::physics_kit target exists (compiling
// physics-kit sources into a fuse-side executable is not an option
// because the target is defined after test/ is added).
//
// MPI CANNOT START IN THIS ENVIRONMENT: this file is
// compiled here, never run; run it with `mpirun` on a host with MPI.
//
// REGISTRATION. physics-kit/test/CMakeLists.txt's own fuse_add_gtest calls
// run AFTER add_subdirectory(test) at the root (root CMakeLists.txt's own
// ordering, test/CMakeLists.txt's header comment), so fuse::physics_kit
// does not exist as a CMake target while THIS directory's listfile
// executes -- there is no ordering fix that does not reorder the whole
// tree. physics-kit/test/CMakeLists.txt's own manual block for this one
// target compiles physics-kit's needed .cpp sources directly into this
// executable instead of linking fuse::physics_kit, the same device
// test/partition/'s own fuse_partition_add_gtest wrapper already uses for
// an analogous cross-directory-scope problem.

#include "fuse/base/config.hpp"

#include <gtest/gtest.h>
#include <mpi.h>

#include <stdexcept>

#include "fuse/field/collective_agreement.hpp"
#include "fuse/linalg/comm.hpp"
#include "multirank_shared_bodies.hpp"

#include "fuse_test_main.hpp"

namespace {

TEST(PhysicsMeshMpi, OwnershipMatchesTheGlobalBoxDimension2) {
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
      fuse::test::mesh_ownership_body(rank, world_size, spec, environment.reducer);
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-MESH-OWNERSHIP", e.what()};
    }
  }();
  const auto agreed = fuse::agree_outcome(comm_f, local_check, "E-TEST-MESH-OWNERSHIP-AGREEMENT",
                                          "E-TEST-MESH-OWNERSHIP-COMM-FAILURE", "physics_mesh_mpi_test ownership check");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

TEST(PhysicsMeshMpi, OwnershipMatchesTheGlobalBoxDimension3) {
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
      fuse::test::mesh_ownership_body(rank, world_size, spec, environment.reducer);
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-MESH-OWNERSHIP", e.what()};
    }
  }();
  const auto agreed = fuse::agree_outcome(comm_f, local_check, "E-TEST-MESH-OWNERSHIP-AGREEMENT",
                                          "E-TEST-MESH-OWNERSHIP-COMM-FAILURE", "physics_mesh_mpi_test ownership check");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

}  // namespace
