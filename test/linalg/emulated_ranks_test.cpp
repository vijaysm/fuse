// test/support/emulated_ranks.hpp: the emulated Reducer returns what the
// Reducer contract (fuse/linalg/comm.hpp) states for known data on 1, 2
// and 3 ranks, and a collective call that cannot complete ends in a named
// failure on every rank, never in a hang.

#include "emulated_ranks.hpp"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

using fuse::linalg::Reducer;
using fuse::test::run_emulated_ranks;
using RankBody = std::shared_ptr<const Reducer>;

// Runs `body` on `size` ranks and requires that no rank failed. `body`
// records its checks through `check`, which is safe to call from any rank.
struct Checks {
  std::mutex mutex;
  std::vector<std::string> failed;
  void require(bool condition, const std::string& what) {
    if (condition) return;
    std::lock_guard<std::mutex> lock(mutex);
    failed.push_back(what);
  }
};

TEST(EmulatedRanks, SumAndMaxReduceOverEveryRank) {
  for (const int size : {1, 2, 3}) {
    Checks checks;
    const auto outcome = run_emulated_ranks(size, [&](int rank, const RankBody& reducer) {
      checks.require(reducer->rank() == rank && reducer->size() == size, "rank and size");
      // 1 + 2 + ... + size, and the largest of -1, -2, ..., -size.
      checks.require(reducer->sum(static_cast<double>(rank + 1)) == size * (size + 1) / 2.0, "sum");
      checks.require(reducer->max(-static_cast<double>(rank + 1)) == -1.0, "max");
      double both[2] = {1.0, static_cast<double>(rank)};
      reducer->sum(both, 2);
      checks.require(both[0] == size && both[1] == size * (size - 1) / 2.0, "sum of an array");
    });
    EXPECT_TRUE(outcome.ok()) << outcome.describe();
    EXPECT_TRUE(checks.failed.empty()) << "size " << size << ": " << checks.failed.front();
  }
}

TEST(EmulatedRanks, AllgatherReturnsEveryContributionInRankOrder) {
  for (const int size : {1, 2, 3}) {
    Checks checks;
    const auto outcome = run_emulated_ranks(size, [&](int rank, const RankBody& reducer) {
      const double send[2] = {10.0 * rank, 10.0 * rank + 1.0};
      std::vector<double> recv(2 * static_cast<std::size_t>(size));
      reducer->allgather(send, 2, recv.data());
      const std::int64_t send_i[1] = {(std::int64_t{1} << 60) + rank};  // not representable as a double
      std::vector<std::int64_t> recv_i(static_cast<std::size_t>(size));
      reducer->allgather(send_i, 1, recv_i.data());
      for (int r = 0; r < size; ++r) {
        checks.require(recv[2 * static_cast<std::size_t>(r)] == 10.0 * r && recv[2 * static_cast<std::size_t>(r) + 1] == 10.0 * r + 1.0,
                       "allgather(double)");
        checks.require(recv_i[static_cast<std::size_t>(r)] == (std::int64_t{1} << 60) + r, "allgather(int64)");
      }
    });
    EXPECT_TRUE(outcome.ok()) << outcome.describe();
    EXPECT_TRUE(checks.failed.empty()) << "size " << size << ": " << checks.failed.front();
  }
}

// Rank s sends d + 1 values to rank d, each equal to 100 s + d. Rank d must
// receive, from each source in ascending order, d + 1 copies of 100 s + d.
TEST(EmulatedRanks, AlltoallvRoutesEachSliceToItsDestinationInSourceOrder) {
  for (const int size : {1, 2, 3}) {
    Checks checks;
    const auto outcome = run_emulated_ranks(size, [&](int rank, const RankBody& reducer) {
      std::vector<int> send_counts;
      std::vector<std::int64_t> send_i;
      std::vector<double> send_d;
      for (int d = 0; d < size; ++d) {
        send_counts.push_back(d + 1);
        for (int k = 0; k <= d; ++k) {
          send_i.push_back(100 * rank + d);
          send_d.push_back(0.5 + 100 * rank + d);
        }
      }
      std::vector<int> recv_counts_i, recv_counts_d;
      const auto got_i = reducer->alltoallv(send_i, send_counts, recv_counts_i);
      const auto got_d = reducer->alltoallv(send_d, send_counts, recv_counts_d);
      checks.require(got_i.size() == static_cast<std::size_t>(size * (rank + 1)), "alltoallv(int64) length");
      checks.require(got_d.size() == got_i.size(), "alltoallv(double) length");
      std::size_t at = 0;
      for (int s = 0; s < size; ++s) {
        checks.require(recv_counts_i.at(static_cast<std::size_t>(s)) == rank + 1, "alltoallv(int64) counts");
        checks.require(recv_counts_d.at(static_cast<std::size_t>(s)) == rank + 1, "alltoallv(double) counts");
        for (int k = 0; k <= rank; ++k, ++at) {
          checks.require(at < got_i.size() && got_i[at] == 100 * s + rank, "alltoallv(int64) payload");
          checks.require(at < got_d.size() && got_d[at] == 0.5 + 100 * s + rank, "alltoallv(double) payload");
        }
      }
    });
    EXPECT_TRUE(outcome.ok()) << outcome.describe();
    EXPECT_TRUE(checks.failed.empty()) << "size " << size << ": " << checks.failed.front();
  }
}

TEST(EmulatedRanks, RanksMakingDifferentCollectiveCallsFailOnEveryRank) {
  const auto outcome = run_emulated_ranks(2, [](int rank, const RankBody& reducer) {
    if (rank == 0)
      (void)reducer->sum(1.0);
    else
      (void)reducer->max(1.0);
  });
  EXPECT_FALSE(outcome.ok());
  for (const auto& error : outcome.error)
    EXPECT_NE(error.find("different collective calls"), std::string::npos) << error;
  EXPECT_NE(outcome.communicator_failure.find("sum(double)"), std::string::npos) << outcome.communicator_failure;
  EXPECT_NE(outcome.communicator_failure.find("max(double)"), std::string::npos) << outcome.communicator_failure;
}

TEST(EmulatedRanks, ARankThatLeavesBeforeACollectiveCallFailsTheRanksWaitingForIt) {
  const auto start = std::chrono::steady_clock::now();
  const auto outcome = run_emulated_ranks(3, [](int rank, const RankBody& reducer) {
    if (rank != 1) (void)reducer->sum(1.0);
  });
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(60))
      << "the failure must not wait for the time limit (120 s)";
  EXPECT_TRUE(outcome.error.at(1).empty()) << outcome.error.at(1);
  for (const int rank : {0, 2})
    EXPECT_NE(outcome.error.at(static_cast<std::size_t>(rank)).find("rank 1 has left without making this collective call"),
              std::string::npos)
        << outcome.error.at(static_cast<std::size_t>(rank));
}

TEST(EmulatedRanks, ARankThatThrowsIsReportedAndReleasesTheOthers) {
  const auto outcome = run_emulated_ranks(2, [](int rank, const RankBody& reducer) {
    if (rank == 1) throw std::runtime_error("rank 1 gave up");
    (void)reducer->sum(1.0);
  });
  EXPECT_EQ(outcome.error.at(1), "rank 1 gave up");
  EXPECT_NE(outcome.error.at(0).find("rank 1 has left"), std::string::npos) << outcome.error.at(0);
}

// A rank that neither calls nor leaves within the time limit: the waiting
// rank fails after the limit, and the late rank fails when it does call.
TEST(EmulatedRanks, ACollectiveCallNotJoinedWithinTheTimeLimitFails) {
  const auto outcome = run_emulated_ranks(
      2,
      [](int rank, const RankBody& reducer) {
        if (rank == 1) std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        (void)reducer->sum(1.0);
      },
      std::chrono::milliseconds(100));
  EXPECT_NE(outcome.error.at(0).find("waited 100 ms in sum(double): 1 of 2 ranks made this collective call"),
            std::string::npos)
      << outcome.error.at(0);
  EXPECT_FALSE(outcome.error.at(1).empty());
}

}  // namespace
