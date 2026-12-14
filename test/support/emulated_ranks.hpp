// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Emulated ranks: N ranks of a parallel run as N threads of one process,
// for tests of collective code that must run without an MPI launcher.
//
// Each rank thread holds an EmulatedReducer, an implementation of
// fuse::linalg::Reducer whose collective functions block until every rank
// has made the same call, then return what the MPI implementation
// (src/linalg/comm_mpi.cpp) returns for the same arguments. The calls are
// real rendezvous, not replayed values: a rank that makes a different
// call, makes none, or leaves early is detected.
//
// FAILURE IS BOUNDED, NEVER A HANG. A collective call cannot complete when
//   - the ranks present made different calls (a mismatch of collectives),
//   - a rank has left its body while others wait for it, or
//   - not every rank arrives within the time limit.
// In each case the communicator records one failure naming the rank and
// the call, wakes every waiting rank, and every rank's pending and later
// collective call throws EmulatedRankFailure. run_emulated_ranks() catches
// what a rank body throws and returns one message per rank; a test asserts
// on those. The time limit only bounds the third case; the first two are
// detected at once.
//
// run_emulated_ranks(size, body) calls body(rank, reducer) on `size`
// threads and returns when all have left.
//
// emulated_exchanger_factory(reducer) gives the matching
// fuse::linalg::GhostExchanger factory: an update is one collective call in
// which every rank contributes its owned values and reads each of its
// ghosts from the owned values of the rank that owns it. EmulatedGhostExchanger
// implements both GhostExchanger::update() (double) and
// GhostExchanger::update_bytes() (any trivially copyable element, one
// fuse::linalg::BasicDistVector<T>), the latter also catching a rank that
// disagrees with its peers about the element's own byte size.

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "fuse/linalg/comm.hpp"

namespace fuse::test {

class EmulatedRankFailure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// The state the rank threads of one emulated run share.
class EmulatedCommunicator {
 public:
  explicit EmulatedCommunicator(int size, std::chrono::milliseconds time_limit = std::chrono::seconds(120))
      : size_(size),
        time_limit_(time_limit),
        deposit_(static_cast<std::size_t>(size)),
        present_(static_cast<std::size_t>(size), 0),
        call_(static_cast<std::size_t>(size)),
        left_(static_cast<std::size_t>(size), 0) {}

  [[nodiscard]] int size() const noexcept { return size_; }

  /// One collective call: rank `rank` contributes `mine` under the name
  /// `call` and receives every rank's contribution, indexed by rank.
  std::vector<std::vector<char>> rendezvous(int rank, const std::string& call, std::vector<char> mine) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!failure_.empty()) throw EmulatedRankFailure(failure_);
    const auto r = static_cast<std::size_t>(rank);
    const std::uint64_t round = round_;
    deposit_[r] = std::move(mine);
    call_[r] = call;
    present_[r] = 1;
    ++arrived_;
    for (std::size_t other = 0; other < present_.size(); ++other) {
      if (present_[other] && call_[other] != call) {
        fail("emulated ranks made different collective calls: rank " + std::to_string(rank) + " called " + call +
             " while rank " + std::to_string(other) + " called " + call_[other]);
      }
    }
    if (arrived_ == size_) {
      result_ = std::move(deposit_);
      deposit_.assign(static_cast<std::size_t>(size_), {});
      present_.assign(static_cast<std::size_t>(size_), 0);
      arrived_ = 0;
      ++round_;
      changed_.notify_all();
      return result_;
    }
    check_no_rank_has_left(rank, call);
    const bool in_time = changed_.wait_for(lock, time_limit_, [&] {
      return round_ != round || !failure_.empty() || any_rank_has_left();
    });
    if (!failure_.empty()) throw EmulatedRankFailure(failure_);
    if (round_ != round) return result_;
    check_no_rank_has_left(rank, call);
    (void)in_time;
    fail("emulated rank " + std::to_string(rank) + " waited " + std::to_string(time_limit_.count()) +
         " ms in " + call + ": " + std::to_string(arrived_) + " of " + std::to_string(size_) +
         " ranks made this collective call");
    throw EmulatedRankFailure(failure_);  // not reached: fail() throws
  }

  /// A rank's body has returned or thrown; ranks waiting for it are released.
  void leave(int rank) {
    std::lock_guard<std::mutex> lock(mutex_);
    left_[static_cast<std::size_t>(rank)] = 1;
    changed_.notify_all();
  }

  [[nodiscard]] std::string failure() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return failure_;
  }

 private:
  [[nodiscard]] bool any_rank_has_left() const {
    for (const char l : left_)
      if (l) return true;
    return false;
  }
  void check_no_rank_has_left(int rank, const std::string& call) {
    for (std::size_t other = 0; other < left_.size(); ++other) {
      if (left_[other])
        fail("emulated rank " + std::to_string(rank) + " is waiting in " + call + ", but rank " +
             std::to_string(other) + " has left without making this collective call");
    }
  }
  [[noreturn]] void fail(const std::string& message) {
    if (failure_.empty()) failure_ = message;
    changed_.notify_all();
    throw EmulatedRankFailure(failure_);
  }

  int size_;
  std::chrono::milliseconds time_limit_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::vector<std::vector<char>> deposit_;
  std::vector<char> present_;
  std::vector<std::string> call_;
  std::vector<char> left_;
  std::vector<std::vector<char>> result_;
  int arrived_ = 0;
  std::uint64_t round_ = 0;
  std::string failure_;
};

namespace detail {
template <class T>
std::vector<char> to_bytes(const T* values, std::size_t n) {
  static_assert(std::is_trivially_copyable_v<T>);
  std::vector<char> bytes(n * sizeof(T));
  if (n != 0) std::memcpy(bytes.data(), values, bytes.size());
  return bytes;
}
template <class T>
std::vector<T> from_bytes(const std::vector<char>& bytes) {
  static_assert(std::is_trivially_copyable_v<T>);
  std::vector<T> values(bytes.size() / sizeof(T));
  if (!values.empty()) std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
  return values;
}
}  // namespace detail

/// fuse::linalg::Reducer for one emulated rank. Reductions combine the
/// contributions in rank order, so a result does not depend on the order
/// in which the threads arrive.
class EmulatedReducer final : public fuse::linalg::Reducer {
 public:
  EmulatedReducer(std::shared_ptr<EmulatedCommunicator> communicator, int rank)
      : communicator_(std::move(communicator)), rank_(rank) {}

  [[nodiscard]] double sum(double local) const override {
    double total = 0.0;
    for (const auto& bytes : communicator_->rendezvous(rank_, "sum(double)", detail::to_bytes(&local, 1)))
      total += detail::from_bytes<double>(bytes).at(0);
    return total;
  }
  void sum(double* inout, std::size_t n) const override {
    const auto all = communicator_->rendezvous(rank_, "sum(double*, " + std::to_string(n) + ")",
                                               detail::to_bytes(inout, n));
    for (std::size_t k = 0; k < n; ++k) inout[k] = 0.0;
    for (const auto& bytes : all) {
      const auto values = detail::from_bytes<double>(bytes);
      for (std::size_t k = 0; k < n; ++k) inout[k] += values.at(k);
    }
  }
  [[nodiscard]] double max(double local) const override {
    const auto all = communicator_->rendezvous(rank_, "max(double)", detail::to_bytes(&local, 1));
    double largest = detail::from_bytes<double>(all.at(0)).at(0);
    for (const auto& bytes : all) {
      const double value = detail::from_bytes<double>(bytes).at(0);
      if (value > largest) largest = value;
    }
    return largest;
  }
  [[nodiscard]] int rank() const override { return rank_; }
  [[nodiscard]] int size() const override { return communicator_->size(); }

  void allgather(const double* send, std::size_t n_each, double* recv) const override {
    gather(send, n_each, recv, "allgather(double, ");
  }
  void allgather(const std::int64_t* send, std::size_t n_each, std::int64_t* recv) const override {
    gather(send, n_each, recv, "allgather(int64, ");
  }
  std::vector<std::int64_t> alltoallv(const std::vector<std::int64_t>& send, const std::vector<int>& send_counts,
                                      std::vector<int>& recv_counts) const override {
    return route(send, send_counts, recv_counts, "alltoallv(int64)");
  }
  std::vector<double> alltoallv(const std::vector<double>& send, const std::vector<int>& send_counts,
                                std::vector<int>& recv_counts) const override {
    return route(send, send_counts, recv_counts, "alltoallv(double)");
  }

 private:
  template <class T>
  void gather(const T* send, std::size_t n_each, T* recv, const char* name) const {
    const auto all = communicator_->rendezvous(rank_, name + std::to_string(n_each) + ")",
                                               detail::to_bytes(send, n_each));
    for (std::size_t r = 0; r < all.size(); ++r) {
      const auto values = detail::from_bytes<T>(all[r]);
      for (std::size_t k = 0; k < n_each; ++k) recv[r * n_each + k] = values.at(k);
    }
  }
  // Each rank contributes its counts (one per destination) followed by its
  // payload grouped by destination; rank `rank_` receives, from each source
  // in ascending order, the slice that source addressed to it.
  template <class T>
  std::vector<T> route(const std::vector<T>& send, const std::vector<int>& send_counts,
                       std::vector<int>& recv_counts, const char* name) const {
    const auto n_ranks = static_cast<std::size_t>(size());
    if (send_counts.size() != n_ranks)
      throw EmulatedRankFailure(std::string(name) + ": send_counts has " + std::to_string(send_counts.size()) +
                                " entries for " + std::to_string(n_ranks) + " ranks");
    std::vector<char> mine = detail::to_bytes(send_counts.data(), n_ranks);
    const std::vector<char> payload = detail::to_bytes(send.data(), send.size());
    mine.insert(mine.end(), payload.begin(), payload.end());
    const auto all = communicator_->rendezvous(rank_, name, std::move(mine));
    recv_counts.assign(n_ranks, 0);
    std::vector<T> received;
    for (std::size_t source = 0; source < n_ranks; ++source) {
      std::vector<int> counts(n_ranks);
      std::memcpy(counts.data(), all[source].data(), n_ranks * sizeof(int));
      const std::vector<char> body(all[source].begin() + static_cast<std::ptrdiff_t>(n_ranks * sizeof(int)),
                                   all[source].end());
      const auto values = detail::from_bytes<T>(body);
      std::size_t offset = 0;
      for (int destination = 0; destination < rank_; ++destination)
        offset += static_cast<std::size_t>(counts[static_cast<std::size_t>(destination)]);
      const int count = counts[static_cast<std::size_t>(rank_)];
      recv_counts[source] = count;
      for (int k = 0; k < count; ++k) received.push_back(values.at(offset + static_cast<std::size_t>(k)));
    }
    return received;
  }

  friend std::function<std::shared_ptr<const fuse::linalg::GhostExchanger>(const fuse::linalg::GhostPattern&, std::size_t)>
  emulated_exchanger_factory(const std::shared_ptr<const fuse::linalg::Reducer>& reducer);

  std::shared_ptr<EmulatedCommunicator> communicator_;
  int rank_;
};

/// fuse::linalg::GhostExchanger for one emulated rank and one ghost
/// pattern. update() is collective, as under MPI: every rank calls it.
/// The collective call is made first and the arguments checked after it,
/// so a rank whose arguments are refused does not leave the others waiting.
class EmulatedGhostExchanger final : public fuse::linalg::GhostExchanger {
 public:
  EmulatedGhostExchanger(std::shared_ptr<EmulatedCommunicator> communicator, int rank,
                         fuse::linalg::GhostPattern pattern, std::size_t owned_n)
      : communicator_(std::move(communicator)), rank_(rank), pattern_(std::move(pattern)), owned_n_(owned_n) {}

  [[nodiscard]] std::size_t ghost_size() const override { return pattern_.owner_rank.size(); }

  [[nodiscard]] fuse::Result<void> update(const double* owned, std::size_t owned_n, double* ghosts,
                                          std::size_t ghost_n) const override {
    const auto all = communicator_->rendezvous(rank_, "ghost update", detail::to_bytes(owned, owned_n));
    if (owned_n != owned_n_ || ghost_n != ghost_size())
      return fuse::Failure{"E-TEST-EMULATED-EXCHANGER-SIZE",
                           "emulated ghost update on rank " + std::to_string(rank_) + ": " + std::to_string(owned_n) +
                               " owned and " + std::to_string(ghost_n) + " ghost entries passed, the exchanger was built for " +
                               std::to_string(owned_n_) + " and " + std::to_string(ghost_size())};
    for (std::size_t g = 0; g < ghost_n; ++g) {
      const int owner = pattern_.owner_rank[g];
      const std::int64_t index = pattern_.remote_local_index[g];
      const bool owner_exists = owner >= 0 && owner < communicator_->size();
      const std::size_t owner_n = owner_exists ? all[static_cast<std::size_t>(owner)].size() / sizeof(double) : 0;
      if (!owner_exists || index < 0 || static_cast<std::size_t>(index) >= owner_n)
        return fuse::Failure{"E-TEST-EMULATED-EXCHANGER-PATTERN",
                             "emulated ghost update on rank " + std::to_string(rank_) + ": ghost " + std::to_string(g) +
                                 " names entry " + std::to_string(index) + " of rank " + std::to_string(owner) +
                                 ", which owns " + std::to_string(owner_n) + " entries"};
      std::memcpy(&ghosts[g], all[static_cast<std::size_t>(owner)].data() + static_cast<std::size_t>(index) * sizeof(double),
                  sizeof(double));
    }
    return fuse::Result<void>::success();
  }

  /// The byte-and-size analogue of update() above
  /// (fuse::linalg::GhostExchanger::update_bytes, comm.hpp): every
  /// rank's own `element_size` travels in the collective payload (the
  /// first 8 bytes, a little-endian std::uint64_t, ahead of its owned
  /// bytes) so a rank whose T has a DIFFERENT byte size than its peers
  /// -- the mismatch comm.hpp's own update_bytes() documents as
  /// undetected under MPI -- is caught HERE instead: every rank sees
  /// every other rank's own tag in `all` before interpreting a single
  /// payload byte, so the check below is the SAME on every rank (all
  /// compare against rank 0's own tag), never a locally computed
  /// condition one rank alone could reach.
  [[nodiscard]] fuse::Result<void> update_bytes(const std::byte* owned, std::size_t owned_n,
                                                std::size_t element_size, std::byte* ghosts,
                                                std::size_t ghost_n) const override {
    const auto size_tag = static_cast<std::uint64_t>(element_size);
    std::vector<char> mine(sizeof(size_tag) + owned_n * element_size);
    std::memcpy(mine.data(), &size_tag, sizeof(size_tag));
    if (owned_n != 0) std::memcpy(mine.data() + sizeof(size_tag), owned, owned_n * element_size);
    const auto all = communicator_->rendezvous(rank_, "ghost update bytes", std::move(mine));

    std::uint64_t reference_tag = size_tag;
    if (!all.empty() && all[0].size() >= sizeof(std::uint64_t)) {
      std::memcpy(&reference_tag, all[0].data(), sizeof(reference_tag));
    }
    for (std::size_t r = 0; r < all.size(); ++r) {
      std::uint64_t tag = 0;
      if (all[r].size() >= sizeof(tag)) std::memcpy(&tag, all[r].data(), sizeof(tag));
      if (tag != reference_tag) {
        return fuse::Failure{"E-TEST-EMULATED-EXCHANGER-ELEMENT-SIZE",
                             "emulated ghost update_bytes: rank 0 passed element_size=" +
                                 std::to_string(reference_tag) + " but rank " + std::to_string(r) +
                                 " passed element_size=" + std::to_string(tag) +
                                 "; every rank must agree on the element's byte size"};
      }
    }

    if (owned_n != owned_n_ || ghost_n != ghost_size())
      return fuse::Failure{"E-TEST-EMULATED-EXCHANGER-SIZE",
                           "emulated ghost update_bytes on rank " + std::to_string(rank_) + ": " +
                               std::to_string(owned_n) + " owned and " + std::to_string(ghost_n) +
                               " ghost entries passed, the exchanger was built for " +
                               std::to_string(owned_n_) + " and " + std::to_string(ghost_size())};
    for (std::size_t g = 0; g < ghost_n; ++g) {
      const int owner = pattern_.owner_rank[g];
      const std::int64_t index = pattern_.remote_local_index[g];
      const bool owner_exists = owner >= 0 && owner < communicator_->size();
      const std::size_t owner_payload_bytes =
          owner_exists ? all[static_cast<std::size_t>(owner)].size() - sizeof(std::uint64_t) : 0;
      const std::size_t owner_n = element_size == 0 ? 0 : owner_payload_bytes / element_size;
      if (!owner_exists || index < 0 || static_cast<std::size_t>(index) >= owner_n)
        return fuse::Failure{"E-TEST-EMULATED-EXCHANGER-PATTERN",
                             "emulated ghost update_bytes on rank " + std::to_string(rank_) + ": ghost " +
                                 std::to_string(g) + " names entry " + std::to_string(index) + " of rank " +
                                 std::to_string(owner) + ", which owns " + std::to_string(owner_n) + " entries"};
      std::memcpy(ghosts + g * element_size,
                 all[static_cast<std::size_t>(owner)].data() + sizeof(std::uint64_t) +
                     static_cast<std::size_t>(index) * element_size,
                 element_size);
    }
    return fuse::Result<void>::success();
  }

 private:
  std::shared_ptr<EmulatedCommunicator> communicator_;
  int rank_;
  fuse::linalg::GhostPattern pattern_;
  std::size_t owned_n_;
};

/// The exchanger factory that belongs to an emulated rank's reducer.
inline std::function<std::shared_ptr<const fuse::linalg::GhostExchanger>(const fuse::linalg::GhostPattern&, std::size_t)>
emulated_exchanger_factory(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  const auto emulated = std::dynamic_pointer_cast<const EmulatedReducer>(reducer);
  if (!emulated) throw std::invalid_argument("emulated_exchanger_factory: the reducer is not an EmulatedReducer");
  return [communicator = emulated->communicator_, rank = emulated->rank_](
             const fuse::linalg::GhostPattern& pattern,
             std::size_t owned_n) -> std::shared_ptr<const fuse::linalg::GhostExchanger> {
    return std::make_shared<EmulatedGhostExchanger>(communicator, rank, pattern, owned_n);
  };
}

/// What each rank's body ended with: an empty string for a body that
/// returned, the exception's what() for one that threw.
struct EmulatedRunOutcome {
  std::vector<std::string> error;  ///< indexed by rank
  std::string communicator_failure;  ///< the first rendezvous failure, if any
  [[nodiscard]] bool ok() const {
    for (const auto& e : error)
      if (!e.empty()) return false;
    return communicator_failure.empty();
  }
  [[nodiscard]] std::string describe() const {
    std::string text = communicator_failure.empty() ? "" : "communicator: " + communicator_failure + "\n";
    for (std::size_t r = 0; r < error.size(); ++r)
      if (!error[r].empty()) text += "rank " + std::to_string(r) + ": " + error[r] + "\n";
    return text;
  }
};

using EmulatedRankBody = std::function<void(int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer)>;

inline EmulatedRunOutcome run_emulated_ranks(int size, const EmulatedRankBody& body,
                                             std::chrono::milliseconds time_limit = std::chrono::seconds(120)) {
  auto communicator = std::make_shared<EmulatedCommunicator>(size, time_limit);
  EmulatedRunOutcome outcome;
  outcome.error.assign(static_cast<std::size_t>(size), "");
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(size));
  for (int rank = 0; rank < size; ++rank) {
    threads.emplace_back([&, rank] {
      try {
        body(rank, std::make_shared<EmulatedReducer>(communicator, rank));
      } catch (const std::exception& e) {
        outcome.error[static_cast<std::size_t>(rank)] = e.what()[0] != '\0' ? e.what() : "exception with an empty message";
      } catch (...) {
        outcome.error[static_cast<std::size_t>(rank)] = "exception of an unknown type";
      }
      communicator->leave(rank);
    });
  }
  for (auto& thread : threads) thread.join();
  outcome.communicator_failure = communicator->failure();
  return outcome;
}

}  // namespace fuse::test
