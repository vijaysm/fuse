// SPDX-License-Identifier: BSD-3-Clause
// fuse/linalg/collective_agreement.hpp: the message shape, the single-rank
// case, and the agreement among 2, 3 and 4 emulated ranks
// (test/support/emulated_ranks.hpp): which rank is reported, that every
// rank returns the identical Failure, and that the origin's code and
// message arrive verbatim.

#include "fuse/linalg/collective_agreement.hpp"

#include <mutex>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "emulated_ranks.hpp"

namespace fuse::linalg {
namespace {

TEST(LinalgCollectiveAgreement, MessageCarriesRankCountOriginCodeAndOriginTextVerbatim) {
  EXPECT_EQ(format_agreed_refusal("DofMap::resolve_numbering_collectively", 2, 1, 3, "E-PHYSICS-DOFMAP-X",
                                   "entry 1 was never resolved"),
            "DofMap::resolve_numbering_collectively: rank 2 of 3 refused "
            "(1 refusing rank(s); the lowest-numbered is reported) with "
            "E-PHYSICS-DOFMAP-X: entry 1 was never resolved");
}

TEST(LinalgCollectiveAgreement, SingleRankSuccessAgreesToSuccess) {
  const auto reducer = make_serial_reducer();
  const auto r = agree_outcome(reducer, Result<void>::success(), "E-AGREED", "phase");
  EXPECT_TRUE(r.ok());
}

TEST(LinalgCollectiveAgreement, SingleRankRefusalReportsItselfAsOrigin) {
  const auto reducer = make_serial_reducer();
  const Failure local{"E-LOCAL", "local trouble"};
  const auto r = agree_outcome(reducer, Result<void>(local), "E-AGREED", "phase");
  ASSERT_FALSE(r.ok());
  EXPECT_EQ(r.error().code, "E-AGREED");
  EXPECT_EQ(r.error().origin_rank, 0);
  EXPECT_EQ(r.error().origin_code, "E-LOCAL");
  EXPECT_NE(r.error().message.find("local trouble"), std::string::npos);
  EXPECT_NE(r.error().message.find("rank 0 of 1"), std::string::npos);
}

TEST(LinalgCollectiveAgreement, LongMessageSurvivesTheCommonWidthPadding) {
  // The message is longer than a short code: the common-width padding
  // (collective_agreement.hpp's own algorithm, step 2) must size itself
  // from the LONGEST payload across ranks, not truncate to a fixed
  // guess.
  const auto reducer = make_serial_reducer();
  const std::string long_message(200, 'x');
  const Failure local{"E-LOCAL", long_message};
  const auto r = agree_outcome(reducer, Result<void>(local), "E-AGREED", "phase");
  ASSERT_FALSE(r.ok());
  EXPECT_NE(r.error().message.find(long_message), std::string::npos);
}


// What each emulated rank returned from one agree_outcome call. `local[r]`
// is rank r's own outcome: an empty code means success.
struct LocalOutcome {
  std::string code;
  std::string message;
};

std::vector<Result<void>> agree_on(const std::vector<LocalOutcome>& local, std::string_view agreed_code,
                                   std::string_view phase) {
  const int size = static_cast<int>(local.size());
  std::vector<Result<void>> returned(local.size(), Result<void>::success());
  std::mutex mutex;
  const auto outcome = fuse::test::run_emulated_ranks(size, [&](int rank, const std::shared_ptr<const Reducer>& reducer) {
    const auto& mine = local[static_cast<std::size_t>(rank)];
    const Result<void> own = mine.code.empty() ? Result<void>::success() : Result<void>(Failure{mine.code, mine.message});
    Result<void> agreed = agree_outcome(reducer, own, agreed_code, phase);
    std::lock_guard<std::mutex> lock(mutex);
    returned[static_cast<std::size_t>(rank)] = std::move(agreed);
  });
  EXPECT_TRUE(outcome.ok()) << outcome.describe();
  return returned;
}

TEST(LinalgCollectiveAgreement, EveryRankSucceedsWhenNoRankRefuses) {
  for (const int size : {1, 2, 3, 4}) {
    const auto returned = agree_on(std::vector<LocalOutcome>(static_cast<std::size_t>(size)), "E-AGREED", "phase");
    for (const auto& r : returned) EXPECT_TRUE(r.ok()) << "size " << size;
  }
}

// One refusing rank, at every position of a 3-rank run: every rank returns
// the same Failure, naming that rank and carrying its code and message.
TEST(LinalgCollectiveAgreement, ARefusalOnOneRankReachesEveryRankWithItsOrigin) {
  for (int origin = 0; origin < 3; ++origin) {
    std::vector<LocalOutcome> local(3);
    local[static_cast<std::size_t>(origin)] = {"E-LOCAL-" + std::to_string(origin), "trouble on rank " + std::to_string(origin)};
    const auto returned = agree_on(local, "E-AGREED", "the phase");
    const std::string expected = format_agreed_refusal("the phase", origin, 1, 3, "E-LOCAL-" + std::to_string(origin),
                                                       "trouble on rank " + std::to_string(origin));
    for (std::size_t rank = 0; rank < returned.size(); ++rank) {
      ASSERT_FALSE(returned[rank].ok()) << "origin " << origin << " rank " << rank;
      EXPECT_EQ(returned[rank].error().code, "E-AGREED");
      EXPECT_EQ(returned[rank].error().origin_rank, origin);
      EXPECT_EQ(returned[rank].error().origin_code, "E-LOCAL-" + std::to_string(origin));
      EXPECT_EQ(returned[rank].error().message, expected) << "origin " << origin << " rank " << rank;
    }
  }
}

// Ranks 1 and 3 of 4 refuse with different codes and messages of different
// lengths: the lowest-numbered refusing rank is reported, with the count.
TEST(LinalgCollectiveAgreement, TheLowestNumberedRefusingRankIsReportedWithTheCount) {
  std::vector<LocalOutcome> local(4);
  local[1] = {"E-FIRST", "short"};
  local[3] = {"E-SECOND-WITH-A-LONGER-CODE", std::string(300, 'y')};
  const auto returned = agree_on(local, "E-AGREED", "phase");
  const std::string expected = format_agreed_refusal("phase", 1, 2, 4, "E-FIRST", "short");
  for (const auto& r : returned) {
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.error().origin_rank, 1);
    EXPECT_EQ(r.error().origin_code, "E-FIRST");
    EXPECT_EQ(r.error().message, expected);
  }
}

// The message is carried byte for byte: an empty one, one with an embedded
// NUL, and one with bytes above 127.
TEST(LinalgCollectiveAgreement, TheOriginMessageArrivesByteForByte) {
  const std::vector<std::string> messages = {std::string(), std::string("before\0after", 12), std::string("\xff\x80 tail")};
  for (const auto& message : messages) {
    std::vector<LocalOutcome> local(3);
    local[2] = {"E-LOCAL", message};
    const auto returned = agree_on(local, "E-AGREED", "phase");
    const std::string expected = format_agreed_refusal("phase", 2, 1, 3, "E-LOCAL", message);
    for (const auto& r : returned) {
      ASSERT_FALSE(r.ok());
      EXPECT_EQ(r.error().message, expected);
      EXPECT_EQ(r.error().message.size(), expected.size());
    }
  }
}

}  // namespace
}  // namespace fuse::linalg
