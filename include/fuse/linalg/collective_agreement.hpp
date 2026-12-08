// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Collective agreement on a per-rank outcome, with provenance, over a
// fuse::linalg::Reducer -- the same contract
// fuse/field/collective_agreement.hpp's agree_outcome() provides over an
// MPI communicator's Fortran handle (that header's own comment states the
// rule: a collective path never returns on a locally computed condition;
// the ranks agree first, then every rank, the originator included,
// returns the identical Failure, with the originating rank's own code and
// message known on every rank for provenance and debugging).
//
// WHY A SEPARATE FUNCTION, NOT A SECOND OVERLOAD IN fuse/field/: that
// header's own agree_outcome depends on nothing but an MPI Fortran handle
// and fuse::base; fuse::field itself links only fuse::base
// (src/CMakeLists.txt's own target_link_libraries(fuse-coupler-field
// PUBLIC fuse::base) -- checked, not assumed) and names no
// fuse::linalg::Reducer type anywhere today. tools/check-layering.py's
// own LAYERS list places `linalg` at rank 1 and `field` at rank 6, so
// `field` depending on `linalg` would not violate the ordering, but it is
// not a dependency that exists today, and physics-kit links fuse::linalg
// PUBLIC already (physics-kit/CMakeLists.txt) while fuse::runtime links
// fuse::field only PRIVATE (src/CMakeLists.txt) -- physics-kit cannot see
// fuse::field's symbols through its current link graph at all. Reducer's
// own interface already carries everything this needs (sum, max,
// allgather, alltoallv), so this lives at the SAME layer Reducer does
// (`linalg`), reachable from every layer above it with no new link edge.
//
// THE ALGORITHM, built only from Reducer::sum/max/allgather (comm.hpp;
// alltoallv is not needed):
//   1. Every rank computes `refused = local.ok() ? 0.0 : 1.0`. Encoding
//      `candidate = refused * (size() - rank())` and reducing with max()
//      gives, on every rank identically, size() - (the LOWEST rank with
//      refused == 1): a refusing rank's own `size() - rank()` strictly
//      decreases as rank increases, so the maximum over refusing ranks
//      belongs to the smallest one -- the same "lowest-numbered reported"
//      convention fuse::agree_outcome documents (MPI_MAXLOC breaking a
//      tie on the smallest index is one way to compute this; this reduces
//      the same answer through max() alone, with no second reduction).
//      sum(refused) gives refusing_ranks on every rank from the SAME
//      allgather-free reduction.
//   2. If refusing_ranks == 0, every rank returns success: no further
//      communication is needed, and none happens.
//   3. Otherwise every rank must learn the origin's own code and message.
//      The origin's payload is its code, a NUL, and its message; every
//      other rank's payload is empty. max() over the payload lengths is
//      therefore the origin's length, and every rank allgathers that many
//      int64 values (Reducer::allgather's int64 overload, one value per
//      byte: not a compact wire format, and adequate for a refusal path).
//      Every rank reads the slice of origin_rank and splits it at the
//      first NUL; the message is everything after it, verbatim.
//   Every reduced quantity is an integer held in a double (0 or 1, a rank
//   count, a byte count), for which sum() and max() are exact.
//
// This needs no new Reducer virtual: alltoallv exists for a point-to-point
// pattern (DofMap's own ghost resolution) that this all-to-all broadcast
// does not have -- every rank needs the SAME one rank's data, which
// allgather delivers directly.

#include <memory>
#include <string_view>

#include "fuse/base/result.hpp"
#include "fuse/linalg/comm.hpp"

namespace fuse::linalg {

/// Agrees `local` across every rank `reducer` was built over. Collective:
/// every rank must call this with the same `reducer`, `agreed_code` and
/// `phase`. Returns success on every rank iff every rank's `local` is ok;
/// otherwise returns, on EVERY rank, a Failure whose `code` is
/// `agreed_code`, whose `origin_rank` and `origin_code` carry the
/// lowest-numbered refusing rank and that rank's own Failure::code, and
/// whose `message` is `format_agreed_refusal(phase, ...)` below, starting
/// with the origin rank and the refusing-rank count followed by the
/// origin's own message verbatim.
[[nodiscard]] Result<void> agree_outcome(const std::shared_ptr<const Reducer>& reducer, const Result<void>& local,
                                          std::string_view agreed_code, std::string_view phase);

/// The one message shape every Failure this file returns carries, pure so
/// a test can pin it: "<phase>: rank R of N refused (K refusing rank(s);
/// the lowest-numbered is reported) with <origin_code>: <origin_message>"
/// -- the SAME shape fuse::format_agreed_refusal (fuse/field/
/// collective_agreement.hpp) uses, duplicated rather than shared across
/// the field/linalg boundary this header's own comment states.
[[nodiscard]] std::string format_agreed_refusal(std::string_view phase, int origin_rank, int refusing_ranks,
                                                 int communicator_size, std::string_view origin_code,
                                                 std::string_view origin_message);

}  // namespace fuse::linalg
