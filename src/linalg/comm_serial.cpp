// SPDX-License-Identifier: BSD-3-Clause
// The one-rank, no-MPI-symbol-touched Reducer and GhostExchanger
// (comm.hpp's own header comment): always compiled, the reference every
// other implementation's one-participant behaviour must agree with.

#include "fuse/linalg/comm.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "fuse/base/error.hpp"

namespace fuse::linalg {

namespace {

class SerialReducer : public Reducer {
 public:
  [[nodiscard]] double sum(double local) const override { return local; }
  void sum(double* inout, std::size_t n) const override {
    // One participant: every value already IS the global sum; nothing to
    // combine it with. `inout`/`n` are unused on purpose, not a dangling
    // reference to a removed body.
    (void)inout;
    (void)n;
  }
  [[nodiscard]] double max(double local) const override { return local; }
  [[nodiscard]] int rank() const override { return 0; }
  [[nodiscard]] int size() const override { return 1; }

  void allgather(const double* send, std::size_t n_each, double* recv) const override {
    // One participant: the concatenation over `[0, size())` is this
    // participant's own `send`, copied once, same as every other
    // `SerialReducer` operation being its argument's identity.
    std::copy(send, send + n_each, recv);
  }

  /// The int64_t analogue, native (comm.hpp's own header comment on why
  /// this override exists rather than falling through to the base
  /// class's bit_cast-based default): one participant, so the answer is
  /// again a plain copy, needing no cast at all either way.
  void allgather(const std::int64_t* send, std::size_t n_each, std::int64_t* recv) const override {
    std::copy(send, send + n_each, recv);
  }

  /// One participant: whatever is "sent" to anyone is sent to this one
  /// rank, so the payload returns unchanged and `recv_counts` mirrors
  /// `send_counts` -- the base class's own default does exactly this;
  /// overridden explicitly here only for the SAME discoverability reason
  /// the int64 allgather override is (comm.hpp's own header
  /// comment on this class).
  std::vector<std::int64_t> alltoallv(const std::vector<std::int64_t>& send,
                                       const std::vector<int>& send_counts,
                                       std::vector<int>& recv_counts) const override {
    recv_counts = send_counts;
    return send;
  }
  std::vector<double> alltoallv(const std::vector<double>& send, const std::vector<int>& send_counts,
                                 std::vector<int>& recv_counts) const override {
    recv_counts = send_counts;
    return send;
  }
};

class SerialExchanger : public GhostExchanger {
 public:
  [[nodiscard]] std::size_t ghost_size() const override { return 0; }

  [[nodiscard]] Result<void> update(const double* owned, std::size_t owned_n, double* ghosts,
                                    std::size_t ghost_n) const override {
    (void)owned;
    (void)owned_n;
    (void)ghosts;
    // A one-rank build has no peer to carry a ghost's value, so a nonzero
    // ghost_n reaching here is this library's own wiring mistake (a
    // DistVector was built with the serial exchanger but a nonempty
    // GhostPattern), not a recoverable runtime condition -- the same
    // distinction collectives.cpp's refuse_no_mpi() draws between "the
    // caller's input was bad" (Result) and "our own invariant broke"
    // (FUSE_ASSERT).
    FUSE_ASSERT(ghost_n == 0,
               "SerialExchanger::update called with ghost_n={} > 0; the serial exchanger "
               "carries no pattern and can only answer for zero ghosts",
               ghost_n);
    return Result<void>::success();
  }

  /// The byte-and-size analogue of `update()` above (comm.hpp's own
  /// header comment on `GhostExchanger::update_bytes`): a one-rank build
  /// has no peer either way, so this is the same `ghost_n == 0` invariant
  /// check, independent of `element_size`.
  [[nodiscard]] Result<void> update_bytes(const std::byte* owned, std::size_t owned_n,
                                          std::size_t element_size, std::byte* ghosts,
                                          std::size_t ghost_n) const override {
    (void)owned;
    (void)owned_n;
    (void)element_size;
    (void)ghosts;
    FUSE_ASSERT(ghost_n == 0,
               "SerialExchanger::update_bytes called with ghost_n={} > 0; the serial exchanger "
               "carries no pattern and can only answer for zero ghosts",
               ghost_n);
    return Result<void>::success();
  }
};

}  // namespace

std::shared_ptr<const Reducer> make_serial_reducer() {
  return std::make_shared<const SerialReducer>();
}

std::shared_ptr<const GhostExchanger> make_serial_exchanger() {
  return std::make_shared<const SerialExchanger>();
}

}  // namespace fuse::linalg
