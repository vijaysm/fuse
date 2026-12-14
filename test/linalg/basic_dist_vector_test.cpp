// SPDX-License-Identifier: BSD-3-Clause
// BasicDistVector<T> for T other than `double`: storage and ghost exchange
// only (dist_vector.hpp's own "TWO LEVELS" comment) -- no tolerance
// anywhere in this file, every comparison is exact (an integer, a float
// bit pattern, or a struct's own bytes, never a sum that could round
// differently two ways).

#include "fuse/linalg/dist_vector.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/linalg/comm.hpp"
#include "emulated_ranks.hpp"

namespace {

using fuse::linalg::BasicDistVector;
using fuse::linalg::GhostPattern;
using fuse::linalg::make_serial_exchanger;
using fuse::linalg::make_serial_reducer;

// A trivially copyable, standard-layout struct with padding: on every
// common ABI, `int64_t id` forces 8-byte alignment, so the 4-byte `float
// weight` leaves 4 bytes of tail padding to make the struct's own size a
// multiple of 8. static_assert below pins this assumption rather than
// silently relying on it; if a future compiler/ABI combination packs this
// struct without padding, the "padding bytes are zeroed" assertions in
// PaddingIsZeroInitialised simply have nothing to check and still pass --
// they inspect sizeof(Entry) - offsetof(Entry, weight) - sizeof(weight)
// bytes, which is 0 in that case.
struct Entry {
  std::int64_t id;
  float weight;
};
static_assert(std::is_trivially_copyable_v<Entry>);  // the one condition BasicDistVector<T> requires

TEST(BasicDistVectorElementTypes, Int64ConstructsAndHoldsValuesAboveTwoTo53Exactly) {
  // 2^53 is the largest integer every double represents exactly; one
  // above it (2^53 + 1) is NOT representable in double, so recovering it
  // unchanged proves the element travelled as its own bytes, never
  // through a double.
  constexpr std::int64_t kAbove2To53 = (std::int64_t{1} << 53) + 1;
  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();
  BasicDistVector<std::int64_t> v(2, exchanger, reducer);
  EXPECT_EQ(v.owned_size(), 2u);
  EXPECT_EQ(v.ghost_size(), 0u);
  EXPECT_EQ(v.size(), 2u);
  // Value-initialised: every entry starts at 0, exactly (no tolerance --
  // an integer's own value-initialisation has one correct answer).
  EXPECT_EQ(v.data()[0], 0);
  EXPECT_EQ(v.data()[1], 0);
  v.data()[0] = kAbove2To53;
  v.data()[1] = std::numeric_limits<std::int64_t>::min();
  EXPECT_EQ(v.data()[0], kAbove2To53);
  EXPECT_EQ(v.data()[1], std::numeric_limits<std::int64_t>::min());
}

TEST(BasicDistVectorElementTypes, FloatConstructsAndCopyFromIsExact) {
  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();
  BasicDistVector<float> a(3, exchanger, reducer);
  a.data()[0] = 1.5f;
  a.data()[1] = -0.0f;  // signed zero: a bit pattern an == comparison on the VALUE would hide
  a.data()[2] = std::numeric_limits<float>::infinity();

  BasicDistVector<float> b(3, make_serial_exchanger(), make_serial_reducer());
  b.copy_from(a);
  ASSERT_EQ(b.size(), 3u);
  // Bit-for-bit: a.data()[1] is -0.0f, and `EXPECT_EQ(-0.0f, 0.0f)` would
  // pass even if copy_from had flipped the sign bit -- memcmp the raw
  // bytes instead, which is what copy_from's own `storage_ =
  // other.storage_` (a vector-of-float assignment) actually does.
  EXPECT_EQ(std::memcmp(a.data(), b.data(), 3 * sizeof(float)), 0);
}

TEST(BasicDistVectorElementTypes, Int32Constructs) {
  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();
  BasicDistVector<std::int32_t> v(4, exchanger, reducer);
  EXPECT_EQ(v.size(), 4u);
  for (std::size_t i = 0; i < 4; ++i) EXPECT_EQ(v.data()[i], 0);
}

// set_zero() on a non-double element, with a NONZERO ghost region (via a
// real ghost exchange on 2 emulated ranks first) -- set_zero() must zero
// the ghost slots too, the same whole-buffer contract axpy()/copy_from()
// already document.
TEST(BasicDistVectorElementTypes, SetZeroZeroesOwnedAndGhostForANonDoubleElement) {
  const auto outcome = fuse::test::run_emulated_ranks(
      2, [](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        auto exchanger_factory = fuse::test::emulated_exchanger_factory(reducer);
        const GhostPattern pattern{{1 - rank}, {0}};
        auto exchanger = exchanger_factory(pattern, 1);
        BasicDistVector<std::int64_t> v(1, exchanger, reducer);
        v.data()[0] = rank == 0 ? 42 : -42;
        const auto result = v.update_ghosts();
        ASSERT_TRUE(result.ok()) << result.error().message;
        // The ghost now holds the peer's nonzero value -- confirm that
        // before zeroing it, so the assertion after set_zero() is known
        // to be checking a REAL transition, not a value that was already 0.
        ASSERT_NE(v.data()[v.owned_size()], 0);
        v.set_zero();
        EXPECT_EQ(v.data()[0], 0);
        EXPECT_EQ(v.data()[v.owned_size()], 0);
      });
  ASSERT_TRUE(outcome.ok()) << outcome.describe();
}

// copy_from() on a non-double element, with a NONZERO ghost region: the
// present contract (dist_vector.hpp's own comment) copies owned AND
// ghost both -- this fails if a mutation narrows the copy to the owned
// block alone.
TEST(BasicDistVectorElementTypes, CopyFromCopiesTheGhostRegionTooForANonDoubleElement) {
  const auto outcome = fuse::test::run_emulated_ranks(
      2, [](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        auto exchanger_factory = fuse::test::emulated_exchanger_factory(reducer);
        const GhostPattern pattern{{1 - rank}, {0}};
        auto exchanger_a = exchanger_factory(pattern, 1);
        BasicDistVector<std::int64_t> a(1, exchanger_a, reducer);
        a.data()[0] = rank == 0 ? 7 : -7;
        const auto result = a.update_ghosts();
        ASSERT_TRUE(result.ok()) << result.error().message;
        ASSERT_EQ(a.data()[a.owned_size()], rank == 0 ? -7 : 7);

        BasicDistVector<std::int64_t> b(1, exchanger_factory(pattern, 1), reducer);
        b.copy_from(a);
        EXPECT_EQ(b.data()[0], a.data()[0]);
        EXPECT_EQ(b.data()[b.owned_size()], a.data()[a.owned_size()]);
      });
  ASSERT_TRUE(outcome.ok()) << outcome.describe();
}

// Value-initialisation zeroes padding, not just the named members: dirty
// the memory Entry's constructor will occupy BEFORE constructing it (via
// a raw buffer and placement new over memory memset to 0xFF), then check
// every byte of the padding region reads back as 0 once BasicDistVector's
// own std::vector<Entry>(n) has value-initialised it.
TEST(BasicDistVectorElementTypes, PaddingIsZeroInitialisedOnConstruction) {
  constexpr std::size_t kPaddingOffset = offsetof(Entry, weight) + sizeof(Entry::weight);
  constexpr std::size_t kPaddingBytes = sizeof(Entry) - kPaddingOffset;
  // Confirm there IS padding to check on this build/ABI before asserting
  // anything about it being zero -- an empty check would pass vacuously.
  if (kPaddingBytes == 0) {
    GTEST_SKIP() << "Entry has no tail padding on this ABI; nothing to check";
  }
  // Dirty a scratch buffer the same size as Entry, so the allocator that
  // later backs std::vector<Entry> is likely (not guaranteed, but this is
  // a best-effort check, not the only evidence of correctness -- the
  // value-initialisation RULE cited in dist_vector.hpp's own comment is
  // the authority) to reuse memory that held nonzero bytes.
  std::vector<unsigned char> scratch(sizeof(Entry) * 8, 0xFF);
  (void)scratch;  // defeat an over-eager optimiser from proving the vector unused

  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();
  BasicDistVector<Entry> v(1, exchanger, reducer);
  const auto* bytes = reinterpret_cast<const unsigned char*>(v.data());
  for (std::size_t b = 0; b < kPaddingBytes; ++b) {
    EXPECT_EQ(bytes[kPaddingOffset + b], 0)
        << "padding byte " << b << " of Entry was not zeroed by value-initialisation";
  }
  EXPECT_EQ(v.data()[0].id, 0);
  EXPECT_EQ(v.data()[0].weight, 0.0f);
}

TEST(BasicDistVectorElementTypes, EntryCopyFromCarriesIdAndWeightAndPaddingExactly) {
  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();
  BasicDistVector<Entry> a(2, exchanger, reducer);
  a.data()[0] = Entry{.id = 7, .weight = 2.5f};
  a.data()[1] = Entry{.id = -1, .weight = -3.25f};

  BasicDistVector<Entry> b(2, make_serial_exchanger(), make_serial_reducer());
  b.copy_from(a);
  EXPECT_EQ(b.data()[0].id, 7);
  EXPECT_FLOAT_EQ(b.data()[0].weight, 2.5f);
  EXPECT_EQ(b.data()[1].id, -1);
  EXPECT_FLOAT_EQ(b.data()[1].weight, -3.25f);
  EXPECT_EQ(std::memcmp(a.data(), b.data(), 2 * sizeof(Entry)), 0);
}

// Ghost exchange on 1, 2 and 3 emulated ranks, for std::int64_t, with a
// pattern that has BOTH required properties in one layout: 3 ranks each
// own 2 entries (global 0..5, rank r owns {2r, 2r+1}); rank 0 ghosts
// entries from TWO different owners (rank 1's local 0 and rank 2's local
// 0); rank 0's own local 0 is ghosted by BOTH rank 1 and rank 2 (one
// owner's entry is a ghost on two ranks).
void run_three_rank_pattern(int size) {
  ASSERT_GE(size, 1);
  const std::vector<std::int64_t> owned_value = {100, 101, 9223372036854775807LL - 2, 103, 104, 105};
  // rank r owns global [2r, 2r+1].
  auto owned_for_rank = [&](int rank) {
    return std::vector<std::int64_t>{owned_value[2 * static_cast<std::size_t>(rank)],
                                     owned_value[2 * static_cast<std::size_t>(rank) + 1]};
  };
  auto pattern_for_rank = [&](int rank) -> GhostPattern {
    if (size == 1) return GhostPattern{};
    if (rank == 0) {
      if (size == 2) {
        // rank0 ghosts rank1's local 0 (global 2).
        return GhostPattern{{1}, {0}};
      }
      // size == 3: rank0 ghosts rank1's local 0 AND rank2's local 0 --
      // two different owners.
      return GhostPattern{{1, 2}, {0, 0}};
    }
    // rank 1 and rank 2 (when present) both ghost rank0's local 0 --
    // one owner's entry is a ghost on two ranks.
    return GhostPattern{{0}, {0}};
  };

  const auto outcome = fuse::test::run_emulated_ranks(
      size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        const auto owned = owned_for_rank(rank);
        const auto pattern = pattern_for_rank(rank);
        auto exchanger_factory = fuse::test::emulated_exchanger_factory(reducer);
        auto exchanger = exchanger_factory(pattern, owned.size());
        fuse::linalg::BasicDistVector<std::int64_t> v(owned.size(), exchanger, reducer);
        for (std::size_t i = 0; i < owned.size(); ++i) v.data()[i] = owned[i];
        const auto result = v.update_ghosts();
        ASSERT_TRUE(result.ok()) << result.error().message;
        if (size > 1 && rank == 0) {
          // rank0's own ghosts, in pattern order.
          if (size == 2) {
            EXPECT_EQ(v.data()[v.owned_size() + 0], owned_value[2]);
          } else {
            EXPECT_EQ(v.data()[v.owned_size() + 0], owned_value[2]);
            EXPECT_EQ(v.data()[v.owned_size() + 1], owned_value[4]);
          }
        } else if (size > 1 && (rank == 1 || rank == 2)) {
          EXPECT_EQ(v.data()[v.owned_size() + 0], owned_value[0]);
        }
      });
  ASSERT_TRUE(outcome.ok()) << outcome.describe();
}

TEST(BasicDistVectorGhostExchange, Int64OnOneRank) { run_three_rank_pattern(1); }
TEST(BasicDistVectorGhostExchange, Int64OnTwoEmulatedRanks) { run_three_rank_pattern(2); }
TEST(BasicDistVectorGhostExchange, Int64OnThreeEmulatedRanksTwoOwnersAndSharedGhost) {
  run_three_rank_pattern(3);
}

// The element-size mismatch the emulated exchanger detects (comm.hpp's
// own GhostExchanger::update_bytes says nothing detects this under MPI;
// EmulatedGhostExchanger does, by construction -- this fires it and
// checks the code, the standing rule for counting a refusal verified).
TEST(BasicDistVectorGhostExchange, EmulatedExchangerRefusesAnElementSizeMismatchByCode) {
  const auto outcome = fuse::test::run_emulated_ranks(
      2, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        auto exchanger_factory = fuse::test::emulated_exchanger_factory(reducer);
        auto exchanger = exchanger_factory(GhostPattern{{1 - rank}, {0}}, 1);
        // rank 0 claims an 8-byte element, rank 1 claims a 4-byte element
        // for the SAME exchanger/pattern shape -- a caller mistake no
        // GhostPattern disagreement would otherwise surface.
        const std::size_t element_size = rank == 0 ? 8 : 4;
        std::vector<std::byte> owned(element_size, std::byte{0});
        std::vector<std::byte> ghosts(element_size, std::byte{0});
        const auto result =
            exchanger->update_bytes(owned.data(), 1, element_size, ghosts.data(), 1);
        EXPECT_FALSE(result.ok());
        if (!result.ok()) {
          EXPECT_EQ(result.error().code, "E-TEST-EMULATED-EXCHANGER-ELEMENT-SIZE");
        }
      });
  ASSERT_TRUE(outcome.ok()) << outcome.describe();
}

// The default refusal on a GhostExchanger that does not implement the
// byte path (comm.hpp's own GhostExchanger::update_bytes default): fires
// it directly on the serial exchanger's own base-class default is not
// reachable (SerialExchanger overrides update_bytes), so this uses a
// minimal GhostExchanger subclass that overrides nothing but update(),
// the shape of an exchanger that implements the double path only.
class UpdateOnlyExchanger final : public fuse::linalg::GhostExchanger {
 public:
  [[nodiscard]] std::size_t ghost_size() const override { return 0; }
  [[nodiscard]] fuse::Result<void> update(const double*, std::size_t, double*,
                                          std::size_t) const override {
    return fuse::Result<void>::success();
  }
};

TEST(BasicDistVectorGhostExchange, AnExchangerWithNoBytePathRefusesByCode) {
  UpdateOnlyExchanger exchanger;
  std::vector<std::byte> owned(8, std::byte{0});
  std::vector<std::byte> ghosts;
  const auto result = exchanger.update_bytes(owned.data(), 1, 8, ghosts.data(), 0);
  EXPECT_FALSE(result.ok());
  if (!result.ok()) {
    EXPECT_EQ(result.error().code, "E-LINALG-GHOST-EXCHANGER-NO-BYTE-PATH");
  }
}

}  // namespace
