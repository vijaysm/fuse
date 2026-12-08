// SPDX-License-Identifier: BSD-3-Clause
// src/linalg/comm_mpi.cpp -- the only translation unit in fuse::linalg that
// names mpi.h (comm.hpp's own header comment: the same isolation
// fuse::partition::detail::collectives and fuse::search::distributed use
// for their own MPI symbols). Only added to fuse-coupler-linalg's sources,
// and only linked against MPI::MPI_CXX, when FUSE_ENABLE_MPI (src/CMakeLists.txt).
//
// THE GHOST EXCHANGE PATTERN, BUILT ONCE. Exactly the two-phase shape
// src/backend/moab_backend.cpp's halo exchange already uses for a
// different entity set (its own header comment there, "Tell each owner
// what we want, and learn what we are asked for"), specialised to the case
// where GhostPattern already carries the owner's own local index for every
// ghost (no global-id lookup is needed to derive it, unlike MOAB's halo,
// which starts from global ids and has to resolve ownership from them):
//
//   1. Group this rank's own ghosts by owner into `req_counts`/`req_displs`
//      (ascending owner rank) and `fill_index` (fill_index[k] is which
//      GHOST SLOT the k-th grouped request answers -- the unpack map).
//      The VALUES sent in that request are `remote_local_index[g]` itself
//      (no translation: the pattern already names the owner's own local
//      position for the entry it wants).
//   2. One MPI_Alltoall of `req_counts` against every other rank's own
//      request counts gives `ans_counts`/`ans_displs`: how many requests
//      THIS rank must answer, and from whom.
//   3. One MPI_Alltoallv of the request VALUES (grouped by req_counts/
//      req_displs) into `ans_index` (sized by ans_counts/ans_displs) tells
//      this rank exactly which of ITS OWN owned entries every other rank
//      wants, in the order that rank will expect them back -- the pack map.
//
// Steps 1-3 run once, in make_mpi_exchanger. `update()` repeats only the
// data motion: pack `owned[ans_index[k]]` into a send buffer ordered by
// `ans_counts`/`ans_displs`, one MPI_Alltoallv of MPI_DOUBLE into a
// receive buffer ordered by `req_counts`/`req_displs`, then unpack
// `ghosts[fill_index[k]] = recv[k]`. `update_bytes()` is a SEPARATE path
// for a BasicDistVector<T> whose T is not double (dist_vector.hpp): the
// SAME pack/Alltoallv/unpack shape, but over a committed
// MPI_Type_contiguous(element_size, MPI_BYTE) derived datatype instead of
// MPI_DOUBLE, with `ans_counts`/`ans_displs`/`req_counts`/`req_displs`
// UNCHANGED (counts of the derived type, never counts of bytes) --
// `update()`'s own MPI_DOUBLE call is untouched by update_bytes()
// existing, and neither calls the other. A single MPI_Alltoallv per call
// is what the contract names explicitly; persistent point-to-point
// communication would save the (fixed, amortised-once) pattern's setup
// cost on every call, which Alltoallv already does not pay again -- the
// only remaining saving would be the Alltoallv call's own internal
// bookkeeping versus a matched Isend/Irecv set, and nothing measured here
// shows that bookkeeping is the bottleneck, so the simpler,
// already-proven-correct-elsewhere collective is kept.

// Explicit, not transitive: the feature macro is read below (docs/dev/invariants.md).
#include "fuse/base/config.hpp"

#include "fuse/linalg/comm.hpp"

#include "fuse/base/error.hpp"

#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#if FUSE_HAVE_MPI
#include <algorithm>
#include <mpi.h>
#endif

namespace fuse::linalg {

#if FUSE_HAVE_MPI

namespace {

MPI_Comm resolve(int comm_f) { return MPI_Comm_f2c(comm_f); }

class MpiReducer : public Reducer {
 public:
  explicit MpiReducer(MPI_Comm comm) : comm_(comm) {
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);
  }

  [[nodiscard]] double sum(double local) const override {
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm_);
    return global;
  }

  void sum(double* inout, std::size_t n) const override {
    if (n == 0) return;
    // A count above INT_MAX silently truncates
    // through static_cast<int> into a wrong-size MPI_Allreduce (UB-
    // adjacent at the MPI level, not a refusal) rather than failing
    // loudly here.
    FUSE_ASSERT(n <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
               "MpiReducer::sum: {} entries exceeds MPI's int count limit ({})", n,
               std::numeric_limits<int>::max());
    MPI_Allreduce(MPI_IN_PLACE, inout, static_cast<int>(n), MPI_DOUBLE, MPI_SUM, comm_);
  }

  [[nodiscard]] double max(double local) const override {
    double global = local;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm_);
    return global;
  }

  [[nodiscard]] int rank() const override { return rank_; }
  [[nodiscard]] int size() const override { return size_; }

  void allgather(const double* send, std::size_t n_each, double* recv) const override {
    // Same INT_MAX boundary as sum() above.
    FUSE_ASSERT(n_each <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
               "MpiReducer::allgather: {} entries exceeds MPI's int count limit ({})", n_each,
               std::numeric_limits<int>::max());
    MPI_Allgather(send, static_cast<int>(n_each), MPI_DOUBLE, recv, static_cast<int>(n_each),
                 MPI_DOUBLE, comm_);
  }

  /// The int64_t analogue, native (comm.hpp's own header comment: an
  /// allgather moves bytes, not arithmetic, so the integer payload
  /// travels through MPI_INT64_T directly, never through MPI_DOUBLE's
  /// own wire format). Same INT_MAX boundary as the double overload.
  void allgather(const std::int64_t* send, std::size_t n_each, std::int64_t* recv) const override {
    FUSE_ASSERT(n_each <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
               "MpiReducer::allgather: {} entries exceeds MPI's int count limit ({})", n_each,
               std::numeric_limits<int>::max());
    MPI_Allgather(send, static_cast<int>(n_each), MPI_INT64_T, recv, static_cast<int>(n_each),
                 MPI_INT64_T, comm_);
  }

  /// The real two-collective exchange comm.hpp's own `alltoallv` header
  /// comment describes: one `MPI_Alltoall` for the counts (every
  /// participant learns how many entries every OTHER participant is
  /// about to send it), then one `MPI_Alltoallv` for the payload itself,
  /// using displacements derived from an exclusive prefix sum of each
  /// side's own counts -- the SAME two-phase shape `make_mpi_exchanger`
  /// above builds once and reuses; this one pays both phases on every
  /// call, since (per this method's own contract) nothing here is
  /// assumed to repeat along a fixed pattern.
  std::vector<std::int64_t> alltoallv(const std::vector<std::int64_t>& send,
                                       const std::vector<int>& send_counts,
                                       std::vector<int>& recv_counts) const override {
    FUSE_ASSERT(static_cast<int>(send_counts.size()) == size_,
               "MpiReducer::alltoallv(int64_t): send_counts.size()={} != size()={}",
               send_counts.size(), size_);
    recv_counts.assign(static_cast<std::size_t>(size_), 0);
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm_);

    std::vector<int> send_displs(static_cast<std::size_t>(size_), 0);
    std::vector<int> recv_displs(static_cast<std::size_t>(size_), 0);
    for (int r = 1; r < size_; ++r) {
      send_displs[static_cast<std::size_t>(r)] =
          send_displs[static_cast<std::size_t>(r) - 1] + send_counts[static_cast<std::size_t>(r) - 1];
      recv_displs[static_cast<std::size_t>(r)] =
          recv_displs[static_cast<std::size_t>(r) - 1] + recv_counts[static_cast<std::size_t>(r) - 1];
    }
    const int recv_total = size_ == 0 ? 0 : recv_displs.back() + recv_counts.back();
    std::vector<std::int64_t> recv(static_cast<std::size_t>(recv_total));
    MPI_Alltoallv(send.data(), send_counts.data(), send_displs.data(), MPI_INT64_T, recv.data(),
                 recv_counts.data(), recv_displs.data(), MPI_INT64_T, comm_);
    return recv;
  }

  /// The `double` analogue, native for the same reason the `double`
  /// overload of `allgather` above is: the payload travels through
  /// MPI_DOUBLE's own wire format directly rather than a bit_cast
  /// detour through the int64 path (which would also work, but is not
  /// the native transport).
  std::vector<double> alltoallv(const std::vector<double>& send, const std::vector<int>& send_counts,
                                 std::vector<int>& recv_counts) const override {
    FUSE_ASSERT(static_cast<int>(send_counts.size()) == size_,
               "MpiReducer::alltoallv(double): send_counts.size()={} != size()={}",
               send_counts.size(), size_);
    recv_counts.assign(static_cast<std::size_t>(size_), 0);
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm_);

    std::vector<int> send_displs(static_cast<std::size_t>(size_), 0);
    std::vector<int> recv_displs(static_cast<std::size_t>(size_), 0);
    for (int r = 1; r < size_; ++r) {
      send_displs[static_cast<std::size_t>(r)] =
          send_displs[static_cast<std::size_t>(r) - 1] + send_counts[static_cast<std::size_t>(r) - 1];
      recv_displs[static_cast<std::size_t>(r)] =
          recv_displs[static_cast<std::size_t>(r) - 1] + recv_counts[static_cast<std::size_t>(r) - 1];
    }
    const int recv_total = size_ == 0 ? 0 : recv_displs.back() + recv_counts.back();
    std::vector<double> recv(static_cast<std::size_t>(recv_total));
    MPI_Alltoallv(send.data(), send_counts.data(), send_displs.data(), MPI_DOUBLE, recv.data(),
                 recv_counts.data(), recv_displs.data(), MPI_DOUBLE, comm_);
    return recv;
  }

 private:
  MPI_Comm comm_;
  int rank_ = 0;
  int size_ = 1;
};

class MpiExchanger : public GhostExchanger, public PackedExchanger {
 public:
  MpiExchanger(MPI_Comm comm, std::size_t owned_n, std::size_t ghost_n,
              std::vector<int> req_counts, std::vector<int> req_displs,
              std::vector<std::int64_t> fill_index, std::vector<int> ans_counts,
              std::vector<int> ans_displs, std::vector<std::int64_t> ans_index)
      : comm_(comm),
        owned_n_(owned_n),
        ghost_n_(ghost_n),
        req_counts_(std::move(req_counts)),
        req_displs_(std::move(req_displs)),
        fill_index_(std::move(fill_index)),
        ans_counts_(std::move(ans_counts)),
        ans_displs_(std::move(ans_displs)),
        ans_index_(std::move(ans_index)) {}

  /// Frees every derived datatype `update_bytes()` committed and cached
  /// (below) -- `MPI_Type_free` is not collective, so this needs no
  /// coordination with any other rank, the same way freeing an ordinary
  /// local buffer would not.
  ~MpiExchanger() override {
    // An exchanger can outlive MPI_Finalize (a vector held past the end of
    // main); a datatype cannot be freed then, and need not be.
    int finalized = 0;
    if (MPI_Finalized(&finalized) != MPI_SUCCESS || finalized != 0) return;
    for (auto& [size, type] : byte_types_) MPI_Type_free(&type);
  }

  [[nodiscard]] std::size_t ghost_size() const override { return ghost_n_; }

  [[nodiscard]] Result<void> update(const double* owned, std::size_t owned_n, double* ghosts,
                                    std::size_t ghost_n) const override {
    FUSE_ASSERT(owned_n == owned_n_,
               "MpiExchanger::update called with owned_n={}, but this exchanger's pattern was "
               "built for owned_n={}; the vector and the exchanger disagree about how many "
               "entries this participant owns",
               owned_n, owned_n_);
    FUSE_ASSERT(ghost_n == ghost_n_,
               "MpiExchanger::update called with ghost_n={}, but this exchanger's pattern "
               "carries {} ghosts",
               ghost_n, ghost_n_);

    const int send_total = ans_displs_.back();
    // A total this call accumulated past
    // INT_MAX wraps to a negative `int` -- caught here (a negative
    // size_t cast below would otherwise allocate a bogus-huge buffer)
    // rather than left as the same silent, UB-adjacent truncation
    // sum()/allgather() above now refuse instead of absorbing.
    FUSE_ASSERT(send_total >= 0,
               "MpiExchanger::update: accumulated send total overflowed int (wrapped to {})",
               send_total);
    std::vector<double> send_buf(static_cast<std::size_t>(send_total), 0.0);
    for (int k = 0; k < send_total; ++k) {
      const std::int64_t idx = ans_index_[static_cast<std::size_t>(k)];
      send_buf[static_cast<std::size_t>(k)] = owned[idx];
    }

    const int recv_total = req_displs_.back();
    FUSE_ASSERT(recv_total >= 0,
               "MpiExchanger::update: accumulated recv total overflowed int (wrapped to {})",
               recv_total);
    std::vector<double> recv_buf(static_cast<std::size_t>(recv_total), 0.0);
    // The Alltoallv itself is exchange_packed() below, reused rather than
    // re-dialled here -- `update()` is exactly
    // this function's own pack/unpack loops wrapped around that call.
    const auto ex = exchange_packed(send_buf.data(), recv_buf.data());
    if (!ex.ok()) return ex.error();
    for (int k = 0; k < recv_total; ++k) {
      ghosts[fill_index_[static_cast<std::size_t>(k)]] = recv_buf[static_cast<std::size_t>(k)];
    }
    return Result<void>::success();
  }

  /// The byte-and-size ghost update (comm.hpp's own header comment on
  /// `GhostExchanger::update_bytes`): a SEPARATE path from `update()`
  /// above under MPI, never routed through it and never routing through
  /// it -- `update()`'s own `MPI_DOUBLE`/`exchange_packed()` call is
  /// UNCHANGED from before this method existed (the double path's own
  /// tested behaviour, including its maximum message size, is untouched
  /// by anything below). `update_bytes()` moves `element_size`-byte
  /// elements over a CONTIGUOUS DERIVED DATATYPE of `element_size` bytes
  /// (`MPI_Type_contiguous(element_size, MPI_BYTE, &type)`, committed,
  /// cached per distinct `element_size` for this exchanger's lifetime and
  /// freed in the destructor -- caching avoids a commit/free pair on
  /// every call, which matters because `update_ghosts()` calls this once
  /// per ghost refresh and a `BasicDistVector<T>`'s own `T` does not
  /// change between refreshes, so the SAME `element_size` is looked up
  /// every time after the first): `ans_counts_`/`ans_displs_`/
  /// `req_counts_`/`req_displs_` are passed to `MPI_Alltoallv` UNCHANGED,
  /// as counts of the DERIVED type (each one logically `element_size`
  /// bytes), not counts of bytes -- no multiplication of a count or a
  /// displacement by `element_size` anywhere, so no new int-overflow
  /// condition exists beyond the ELEMENT-count check `update()` already
  /// carries (immediately below): the largest exchangeable message, in
  /// ELEMENTS, is identical to `update()`'s own limit regardless of
  /// `element_size`.
  ///
  /// ELEMENT SIZE ACROSS RANKS: nothing here detects a rank that calls
  /// this with a DIFFERENT `element_size` than its peers -- each
  /// participant derives `element_size` from its own `sizeof(T)` and
  /// builds its own derived datatype from it, with no exchange of that
  /// value first. A mismatch (only possible if ranks disagree about
  /// `T`'s own layout, e.g. a heterogeneous build) would make the
  /// Alltoallv's two derived datatypes disagree about how many bytes one
  /// logical count unit is, silently. Detecting it would cost one
  /// additional collective per exchanger (an `MPI_Allreduce`/`MPI_Bcast`
  /// of `element_size` over `comm_`, which this class already holds, so
  /// no new communicator or injected `Reducer` would be needed) and is
  /// not implemented; `fuse::test::EmulatedGhostExchanger::
  /// update_bytes` (test/support/emulated_ranks.hpp) DOES detect it,
  /// because its own rendezvous already delivers every rank's payload to
  /// every rank before any byte is interpreted.
  [[nodiscard]] Result<void> update_bytes(const std::byte* owned, std::size_t owned_n,
                                          std::size_t element_size, std::byte* ghosts,
                                          std::size_t ghost_n) const override {
    FUSE_ASSERT(owned_n == owned_n_,
               "MpiExchanger::update_bytes called with owned_n={}, but this exchanger's pattern "
               "was built for owned_n={}; the vector and the exchanger disagree about how many "
               "entries this participant owns",
               owned_n, owned_n_);
    FUSE_ASSERT(ghost_n == ghost_n_,
               "MpiExchanger::update_bytes called with ghost_n={}, but this exchanger's pattern "
               "carries {} ghosts",
               ghost_n, ghost_n_);
    FUSE_ASSERT(element_size <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
               "MpiExchanger::update_bytes: element_size={} exceeds MPI's int count limit ({})",
               element_size, std::numeric_limits<int>::max());

    // Element counts, UNCHANGED from update()'s own check above -- these
    // bound the number of DERIVED-TYPE units Alltoallv moves, never the
    // number of bytes, so element_size plays no part in this check.
    const int send_total = ans_displs_.back();
    FUSE_ASSERT(send_total >= 0,
               "MpiExchanger::update_bytes: accumulated send total overflowed int (wrapped to {})",
               send_total);
    const int recv_total = req_displs_.back();
    FUSE_ASSERT(recv_total >= 0,
               "MpiExchanger::update_bytes: accumulated recv total overflowed int (wrapped to {})",
               recv_total);

    const auto byte_type_or_failure = byte_type_for(element_size);
    if (!byte_type_or_failure.ok()) return byte_type_or_failure.error();
    const MPI_Datatype byte_type = byte_type_or_failure.value();

    std::vector<std::byte> send_buf(static_cast<std::size_t>(send_total) * element_size);
    for (int k = 0; k < send_total; ++k) {
      const std::int64_t idx = ans_index_[static_cast<std::size_t>(k)];
      std::memcpy(send_buf.data() + static_cast<std::size_t>(k) * element_size,
                 owned + static_cast<std::size_t>(idx) * element_size, element_size);
    }

    std::vector<std::byte> recv_buf(static_cast<std::size_t>(recv_total) * element_size);
    const int rc = MPI_Alltoallv(send_buf.data(), ans_counts_.data(), ans_displs_.data(), byte_type,
                                 recv_buf.data(), req_counts_.data(), req_displs_.data(), byte_type,
                                 comm_);
    if (rc != MPI_SUCCESS) {
      return Failure{"E-LINALG-MPI-ALLTOALLV", "MPI_Alltoallv of ghost bytes failed"};
    }
    for (int k = 0; k < recv_total; ++k) {
      std::memcpy(ghosts + fill_index_[static_cast<std::size_t>(k)] * element_size,
                 recv_buf.data() + static_cast<std::size_t>(k) * element_size, element_size);
    }
    return Result<void>::success();
  }

  // ---- PackedExchanger: the same Alltoallv, over buffers a caller packed
  // and will unpack itself (comm.hpp's own header comment on why this
  // exists alongside update()). ----

  [[nodiscard]] const std::vector<std::int64_t>& pack_index() const override { return ans_index_; }
  [[nodiscard]] const std::vector<std::int64_t>& unpack_index() const override {
    return fill_index_;
  }
  [[nodiscard]] const std::vector<int>& send_counts() const override { return ans_counts_; }
  [[nodiscard]] const std::vector<int>& send_displs() const override { return ans_displs_; }
  [[nodiscard]] const std::vector<int>& recv_counts() const override { return req_counts_; }
  [[nodiscard]] const std::vector<int>& recv_displs() const override { return req_displs_; }

  [[nodiscard]] Result<void> exchange_packed(const double* send, double* recv) const override {
    const int rc = MPI_Alltoallv(send, ans_counts_.data(), ans_displs_.data(), MPI_DOUBLE, recv,
                                 req_counts_.data(), req_displs_.data(), MPI_DOUBLE, comm_);
    if (rc != MPI_SUCCESS) {
      return Failure{"E-LINALG-MPI-ALLTOALLV", "MPI_Alltoallv of ghost values failed"};
    }
    return Result<void>::success();
  }

  [[nodiscard]] Result<void> exchange_packed_adjoint(const double* send,
                                                      double* recv) const override {
    // The SAME Alltoallv as exchange_packed(), with send/receive roles
    // swapped -- this rank now sends using its own REQUEST grouping and
    // receives using its own ANSWER grouping (comm.hpp's own header
    // comment on PackedExchanger explains why this is the adjoint).
    const int rc = MPI_Alltoallv(send, req_counts_.data(), req_displs_.data(), MPI_DOUBLE, recv,
                                 ans_counts_.data(), ans_displs_.data(), MPI_DOUBLE, comm_);
    if (rc != MPI_SUCCESS) {
      return Failure{"E-LINALG-MPI-ALLTOALLV",
                     "MPI_Alltoallv (adjoint) of scatter contributions failed"};
    }
    return Result<void>::success();
  }

 private:
  /// Returns the cached derived datatype for `element_size`, committing
  /// and caching a new one on the first request for that size. `mutable`
  /// because `update_bytes()` is `const` (every other method here is) --
  /// the cache is an IMPLEMENTATION detail of a logically read-only
  /// operation, the same posture `DistVector`'s own lazily-built state
  /// never needed because it has none; this is the one place that does.
  Result<MPI_Datatype> byte_type_for(std::size_t element_size) const {
    const auto it = byte_types_.find(element_size);
    if (it != byte_types_.end()) return it->second;
    MPI_Datatype type = MPI_DATATYPE_NULL;
    if (MPI_Type_contiguous(static_cast<int>(element_size), MPI_BYTE, &type) != MPI_SUCCESS ||
        MPI_Type_commit(&type) != MPI_SUCCESS) {
      return Failure{"E-LINALG-MPI-DATATYPE",
                     "MPI could not create the contiguous datatype of " + std::to_string(element_size) +
                         " bytes for a ghost exchange"};
    }
    byte_types_.emplace(element_size, type);
    return type;
  }

  MPI_Comm comm_;
  std::size_t owned_n_;
  std::size_t ghost_n_;
  std::vector<int> req_counts_;
  std::vector<int> req_displs_;          // size + 1
  std::vector<std::int64_t> fill_index_;  // size == ghost_n_, grouped-by-owner order
  std::vector<int> ans_counts_;
  std::vector<int> ans_displs_;          // size + 1
  std::vector<std::int64_t> ans_index_;  // size == ans_displs_.back(); local owned indices to send
  /// One committed MPI_Type_contiguous per distinct element_size
  /// update_bytes() has been asked for, freed in the destructor above.
  mutable std::unordered_map<std::size_t, MPI_Datatype> byte_types_;
};

/// `src/backend/moab_backend.cpp`'s own `OwnedComm` pattern (its header
/// comment: "Our own duplicate of the caller's communicator... Freed in
/// the destructor unless MPI has already been finalised, exactly as the
/// MPI transport does"), reused here for the SAME reason: a
/// `ParticipantSetReducer` is held by `RegionRuntime::newton_reducer`
/// for the Runner's own lifetime (every Newton evaluation of a window or
/// ordinary region re-uses it; see `comm.hpp`'s own header comment on
/// why this is a per-region, built-once object rather than one
/// constructed fresh per solve), so its split communicator cannot be
/// freed at the end of the function that created it the way
/// `Runner::Impl::attach_comm_graphs()`'s own per-component splits are
/// (that function's own "nothing outlives this function" comment does
/// NOT apply here) -- `MPI_Comm_free` is collective, so the free is tied
/// to this object's own destruction, which happens when
/// `RegionRuntime::newton_reducer`'s `shared_ptr` drops its last
/// reference. `resolve_regions()` destroys the OLD `regions` vector (and
/// therefore every OLD `newton_reducer`) at the TOP of every call,
/// before building new ones (`regions.clear()`) -- identically, in the
/// SAME region-index order, on every rank, since `resolve_regions()`
/// itself runs identically everywhere; a re-`initialize()` therefore
/// frees every OLD split in the same collectively-safe order it was
/// built in, the same guarantee `MoabMeshBackend`'s own placement
/// contexts rely on.
class ParticipantSetReducer : public Reducer {
 public:
  ParticipantSetReducer(MPI_Comm sub, int rank, int size)
      : comm_(sub), rank_(rank), size_(size) {}

  ~ParticipantSetReducer() override {
    if (comm_ == MPI_COMM_NULL) return;
    int finalized = 0;
    if (MPI_Finalized(&finalized) == MPI_SUCCESS && finalized == 0) {
      MPI_Comm_free(&comm_);
    }
    comm_ = MPI_COMM_NULL;
  }

  // Non-copyable, non-movable: this object's one `MPI_Comm` member must
  // never have two live owners that could both try to free it (the SAME
  // reason `MoabMeshBackend::Impl::PlacementContext` is heap-allocated
  // behind a `unique_ptr` rather than stored by value in a growing
  // vector). Held exclusively by one `shared_ptr<const Reducer>`
  // (`RegionRuntime::newton_reducer`), which is all the sharing this
  // object ever needs.
  ParticipantSetReducer(const ParticipantSetReducer&) = delete;
  ParticipantSetReducer& operator=(const ParticipantSetReducer&) = delete;

  [[nodiscard]] double sum(double local) const override {
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm_);
    return global;
  }

  void sum(double* inout, std::size_t n) const override {
    if (n == 0) return;
    MPI_Allreduce(MPI_IN_PLACE, inout, static_cast<int>(n), MPI_DOUBLE, MPI_SUM, comm_);
  }

  [[nodiscard]] double max(double local) const override {
    double global = local;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm_);
    return global;
  }

  [[nodiscard]] int rank() const override { return rank_; }
  [[nodiscard]] int size() const override { return size_; }

  void allgather(const double* send, std::size_t n_each, double* recv) const override {
    MPI_Allgather(send, static_cast<int>(n_each), MPI_DOUBLE, recv, static_cast<int>(n_each),
                 MPI_DOUBLE, comm_);
  }

 private:
  MPI_Comm comm_;
  int rank_;
  int size_;
};

}  // namespace

std::shared_ptr<const Reducer> make_mpi_reducer(int comm_f) {
  return std::make_shared<const MpiReducer>(resolve(comm_f));
}

Result<ParticipantSetReducerResult> make_participant_set_reducer(
    int base_comm_f, const std::vector<int>& participants) {
  const MPI_Comm base = resolve(base_comm_f);
  int base_size = 1;
  int base_rank = 0;
  if (MPI_Comm_size(base, &base_size) != MPI_SUCCESS ||
     MPI_Comm_rank(base, &base_rank) != MPI_SUCCESS) {
    return Failure{"E-LINALG-PARTICIPANT-SPLIT",
                   "could not size or rank the base communicator to build a "
                   "ParticipantSetReducer"};
  }
  // `participants` is built once, deterministically, from the SAME graph
  // on every rank (`resolve_regions()`'s own derivation,
  // runner_impl.hpp's `RegionRuntime::participants` comment) -- not
  // re-agreed here, the SAME trust `attach_comm_graphs()`'s own
  // `MPI_Comm_split` loop places in `graph.component(cid).ranks`. Range-
  // checked defensively (an out-of-range entry is a caller bug this
  // function can catch cheaply before handing a bogus colour/key to
  // `MPI_Comm_split`), not re-sorted or re-deduplicated: `resolve_regions()`
  // already sorts and de-duplicates `region_ranks` before assigning it to
  // `RegionRuntime::participants` (src/runtime/iteration.cpp).
  for (const int p : participants) {
    if (p < 0 || p >= base_size) {
      return Failure{"E-LINALG-PARTICIPANT-SPLIT",
                     "participant rank " + std::to_string(p) +
                         " is outside the base communicator's [0, " +
                         std::to_string(base_size) + ")"};
    }
  }

  const auto self = std::find(participants.begin(), participants.end(), base_rank);
  const bool participating = self != participants.end();
  const int colour = participating ? 0 : MPI_UNDEFINED;
  // Position WITHIN `participants`, not the base rank number -- so the
  // split's own rank i is exactly participants[i], matching
  // `decide_window_convergence()`'s existing cross-rank reduction order
  // for Picard and `docs/user/placement.md`'s "indexing per-rank data --
  // by position in the processor set" convention
  // `MoabMeshBackend::set_placements()` already follows for the
  // identical reason.
  const int key =
      participating ? static_cast<int>(std::distance(participants.begin(), self)) : 0;

  MPI_Comm sub = MPI_COMM_NULL;
  const int rc = MPI_Comm_split(base, colour, key, &sub);
  if (rc != MPI_SUCCESS) {
    return Failure{"E-LINALG-PARTICIPANT-SPLIT",
                   "MPI_Comm_split failed with code " + std::to_string(rc) +
                       " while building a ParticipantSetReducer"};
  }
  if (sub == MPI_COMM_NULL) {
    // Not a participant: no Reducer to return, and nothing further to
    // build -- "a rank outside the participant set must not enter a
    // reduction" holds by construction, since this rank now holds no
    // Reducer object at all for this region.
    return ParticipantSetReducerResult{};
  }
  int sub_rank = 0, sub_size = 1;
  if (MPI_Comm_rank(sub, &sub_rank) != MPI_SUCCESS ||
     MPI_Comm_size(sub, &sub_size) != MPI_SUCCESS) {
    MPI_Comm_free(&sub);
    return Failure{"E-LINALG-PARTICIPANT-SPLIT",
                   "could not size or rank the split participant communicator"};
  }
  ParticipantSetReducerResult out;
  out.comm_f = MPI_Comm_c2f(sub);
  out.reducer = std::make_shared<ParticipantSetReducer>(sub, sub_rank, sub_size);
  return out;
}

std::shared_ptr<const GhostExchanger> make_mpi_exchanger(int comm_f, const GhostPattern& pattern,
                                                          std::size_t owned_n) {
  MPI_Comm comm = resolve(comm_f);
  int size = 1;
  MPI_Comm_size(comm, &size);
  const std::size_t np = static_cast<std::size_t>(size);
  const std::size_t ghost_n = pattern.owner_rank.size();
  FUSE_ASSERT(pattern.remote_local_index.size() == ghost_n,
             "GhostPattern has {} owner entries but {} remote_local_index entries; one entry "
             "per ghost is required",
             ghost_n, pattern.remote_local_index.size());

  // Phase 1: group this rank's own ghosts by owner.
  std::vector<int> req_counts(np, 0);
  for (int owner : pattern.owner_rank) {
    FUSE_ASSERT(owner >= 0 && static_cast<std::size_t>(owner) < np,
               "GhostPattern names owner rank {}, outside [0, {})", owner, np);
    ++req_counts[static_cast<std::size_t>(owner)];
  }
  std::vector<int> req_displs(np + 1, 0);
  for (std::size_t r = 0; r < np; ++r) req_displs[r + 1] = req_displs[r] + req_counts[r];

  std::vector<std::int64_t> req_values(ghost_n, 0);
  std::vector<std::int64_t> fill_index(ghost_n, 0);
  {
    std::vector<int> cursor(req_displs.begin(), req_displs.end() - 1);
    for (std::size_t g = 0; g < ghost_n; ++g) {
      const auto owner = static_cast<std::size_t>(pattern.owner_rank[g]);
      const int slot = cursor[owner]++;
      req_values[static_cast<std::size_t>(slot)] = pattern.remote_local_index[g];
      fill_index[static_cast<std::size_t>(slot)] = static_cast<std::int64_t>(g);
    }
  }

  // Phase 2: learn how many requests every other rank will send to US.
  std::vector<int> ans_counts(np, 0);
  MPI_Alltoall(req_counts.data(), 1, MPI_INT, ans_counts.data(), 1, MPI_INT, comm);
  std::vector<int> ans_displs(np + 1, 0);
  for (std::size_t r = 0; r < np; ++r) ans_displs[r + 1] = ans_displs[r] + ans_counts[r];

  // Phase 3: learn WHICH of our owned entries every other rank wants.
  std::vector<std::int64_t> ans_index(static_cast<std::size_t>(ans_displs.back()), 0);
  MPI_Alltoallv(req_values.data(), req_counts.data(), req_displs.data(), MPI_INT64_T,
               ans_index.data(), ans_counts.data(), ans_displs.data(), MPI_INT64_T, comm);
  for (std::int64_t idx : ans_index) {
    FUSE_ASSERT(idx >= 0 && static_cast<std::size_t>(idx) < owned_n,
               "a peer requested local owned index {}, outside [0, {}); the requester's "
               "RowOwnership and this rank's own owned_n disagree",
               idx, owned_n);
  }

  return std::make_shared<const MpiExchanger>(comm, owned_n, ghost_n, std::move(req_counts),
                                              std::move(req_displs), std::move(fill_index),
                                              std::move(ans_counts), std::move(ans_displs),
                                              std::move(ans_index));
}

#endif  // FUSE_HAVE_MPI

}  // namespace fuse::linalg
