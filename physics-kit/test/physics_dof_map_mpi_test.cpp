// SPDX-License-Identifier: BSD-3-Clause
// physics-kit/test/physics_dof_map_mpi_test.cpp -- fuse_physics::fe::
// DofMap's own collective ghost resolution over a REAL multi-rank
// partition with UNEQUAL owned-dof counts per rank, calling
// dof_map_ghost_resolution_body (multirank_shared_bodies.hpp), the SAME
// body multirank_assembly_emulated_ranks_test.cpp's own DofMapGhost
// ResolutionWithUnequalOwnedCountsOn2And3Ranks runs on emulated ranks at
// tier 0. Registered with RANKS 2 3 (physics-kit/test/CMakeLists.txt),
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

TEST(PhysicsDofMapMpi, GhostResolutionWithUnequalOwnedCounts) {
  FUSE_REQUIRE_AT_LEAST_RANKS(2);
  int rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);
  const auto environment = fuse::physics::fe::make_mpi_parallel_environment(comm_f);

  const fuse::Result<void> local_check = [&]() -> fuse::Result<void> {
    try {
      fuse::test::dof_map_ghost_resolution_body(rank, world_size, environment);
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-DOF-MAP-GHOST", e.what()};
    }
  }();
  const auto agreed = fuse::agree_outcome(comm_f, local_check, "E-TEST-DOF-MAP-GHOST-AGREEMENT",
                                          "E-TEST-DOF-MAP-GHOST-COMM-FAILURE", "physics_dof_map_mpi_test ghost check");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

}  // namespace
