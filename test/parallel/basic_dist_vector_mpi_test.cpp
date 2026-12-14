// SPDX-License-Identifier: BSD-3-Clause
// Tier 1: BasicDistVector<std::int64_t>'s byte-path ghost exchange
// (fuse::linalg::GhostExchanger::update_bytes, comm.hpp), over a REAL
// MPI_COMM_WORLD. The same pattern and reference values as
// test/linalg/basic_dist_vector_test.cpp's emulated-rank rows, over
// make_mpi_exchanger()/make_mpi_reducer() instead of the emulated ones --
// built here (FUSE_ENABLE_MPI), never run here (MPI cannot start in this
// environment, docs/dev/testing.md); run on the host.
//
// Registered with fuse_add_mpi_test, RANKS 2 3.

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "fuse_test_main.hpp"

namespace {

using fuse::linalg::BasicDistVector;
using fuse::linalg::GhostPattern;

// 3 ranks each own 2 entries (global 0..5, rank r owns {2r, 2r+1}); rank
// 0 ghosts entries from TWO different owners (rank 1's local 0 and rank
// 2's local 0, when 3 ranks are present); rank 0's own local 0 is
// ghosted by every OTHER rank present (one owner's entry is a ghost on
// more than one rank) -- the same two properties
// test/linalg/basic_dist_vector_test.cpp's emulated-rank row covers.
TEST(BasicDistVectorMpi, Int64GhostExchangeOverRealMpi) {
  const int size = fuse::testing::size();
  if (size != 2 && size != 3) {
    GTEST_SKIP() << "this row is registered for RANKS 2 3 only, have " << size;
  }
  const int rank = fuse::testing::rank();
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);

  // 2^53 + 1 is not representable in double: arriving unchanged proves
  // the ghost travelled as its own int64 bytes, never through a double.
  constexpr std::int64_t kAbove2To53 = (std::int64_t{1} << 53) + 1;
  const std::vector<std::int64_t> owned_value = {100, 101, kAbove2To53, 103, 104, 105};
  const std::vector<std::int64_t> owned = {owned_value[2 * rank], owned_value[2 * rank + 1]};

  GhostPattern pattern;
  if (rank == 0) {
    if (size == 2) {
      pattern = GhostPattern{{1}, {0}};
    } else {
      pattern = GhostPattern{{1, 2}, {0, 0}};
    }
  } else {
    pattern = GhostPattern{{0}, {0}};
  }

  auto reducer = fuse::linalg::make_mpi_reducer(comm_f);
  auto exchanger = fuse::linalg::make_mpi_exchanger(comm_f, pattern, owned.size());
  BasicDistVector<std::int64_t> v(owned.size(), exchanger, reducer);
  for (std::size_t i = 0; i < owned.size(); ++i) v.data()[i] = owned[i];

  const auto result = v.update_ghosts();
  ASSERT_TRUE(result.ok()) << result.error().message;

  if (rank == 0) {
    EXPECT_EQ(v.data()[v.owned_size() + 0], owned_value[2]);
    if (size == 3) {
      EXPECT_EQ(v.data()[v.owned_size() + 1], owned_value[4]);
    }
  } else {
    EXPECT_EQ(v.data()[v.owned_size() + 0], owned_value[0]);
  }
}

}  // namespace
