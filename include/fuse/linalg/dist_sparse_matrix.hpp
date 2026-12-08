// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// A sparse matrix split across participants by whole rows, each row held
/// in compressed (CSR) form split into two blocks: a DIAGONAL block (this
/// participant's own columns) and an OFF-PROCESS block (every other
/// column, which becomes one entry of the result vector's ghost region).
/// `apply()` is then exactly "update the input vector's ghosts, then two
/// local CSR products" -- no communication the matrix itself has to do,
/// because the vector's `GhostExchanger` already did it
/// (docs/dev/linalg-distributed.md has the full layout and the worked
/// example this comment only sketches).
///
/// Communication is injected (`fuse::linalg::Reducer`, carried for use by
/// operations built on top of this one, e.g. a matrix norm; nothing in
/// this file issues a new collective of its own -- see `from_triplets`'s
/// own comment for why), never included: this header depends on `base`
/// and `linalg::comm`/`linalg::dist_vector` alone, matching `linalg`'s
/// position in docs/dev/layering.md.
///
/// ELEMENT TYPE `T`: `BasicDistSparseMatrix<T>` stores its CSR VALUES in
/// `T`, matching the "basis in T, dense part in double" design
/// gmres.hpp/pcg.hpp already set (docs/dev/linalg-distributed.md has the
/// full statement): `apply(x, y)` takes and produces `BasicDistVector<T>`,
/// satisfying `LinearOperator<BasicDistSparseMatrix<T>, T>` (operator.hpp)
/// structurally, so this type can now stand directly where X3's Krylov
/// solvers needed a matrix-free operator for any `T != double`.
/// `DistSparseMatrix = BasicDistSparseMatrix<double>` is the one
/// instantiation every existing caller already names (the
/// `BasicDistVector<T>`/`DistVector` precedent, dist_vector.hpp); ASSEMBLY
/// IS UNCHANGED FOR DOUBLE: `from_triplets` still takes `Triplet` with a
/// `double value` (global assembly -- the COO input a caller builds -- is
/// always `double`, independent of the matrix's own storage type), still
/// sums duplicate `(row, col)` entries in `double`, and rounds the summed
/// value to `T` exactly once, the same "computed in double first, cast to
/// T once" discipline `BasicJacobiPreconditioner<T>::from_matrix` and
/// `BasicSsorPreconditioner<T>::from_matrix` already use (preconditioner.hpp)
/// -- for `T = double` this cast is the identity, so every existing
/// `double` caller's assembled values are bit for bit unchanged.
/// `apply()`'s own CSR product widens each `T` value and each `T` vector
/// entry to `double` before multiplying and accumulating (the SAME
/// widen-before-arithmetic rule `BasicDistVector<T>::dot`/`norm2`
/// already applies, dist_vector.hpp), casting the accumulated row sum
/// back to `T` only once, at the end -- for `T = double` every one of
/// those casts is the identity, so `apply()`'s arithmetic is likewise
/// unchanged for `double`. The `GhostPattern` this type derives from
/// `from_triplets`'s triplets and `RowOwnership` is pure rank/index
/// metadata with no value in it at all, so it needs no `T` and is
/// identical for every element type -- UNCHANGED FOR DOUBLE in the
/// stronger sense that there is nothing about it that `T` could change.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "fuse/base/result.hpp"
#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"

namespace fuse::linalg {

/// A COO entry before canonicalisation, in GLOBAL row/column numbering.
/// `fuse::backend`'s own `Triplet` (src/backend/spacetime.cpp) is a
/// different, private type for a 32-bit, single-rank reconstruction
/// system; this one is `fuse::linalg`'s public, distributed-assembly
/// equivalent and the two are not interchangeable. `value` stays `double`
/// regardless of the matrix's own element type `T` -- this file's own top
/// comment states why assembly is unchanged for double.
struct Triplet {
  std::int64_t row;
  std::int64_t col;
  double value;
};

/// How global rows (equivalently, since the operators this solves for are
/// square and partitioned identically on both sides, global columns) are
/// split across participants: `row_lo[r]` is the first row/column rank `r`
/// owns, ascending, one entry per participant. Rank `r`'s own row range is
/// `[row_lo[r], row_lo[r + 1])`, with the last participant's upper bound
/// being the matrix's `global_n` rather than a further `row_lo` entry.
/// Knowing every participant's `row_lo` up front is what lets
/// `from_triplets` resolve a column's owner with one `std::upper_bound`
/// and no communication, exactly as this type's task-level name promises.
struct RowOwnership {
  std::vector<std::int64_t> row_lo;  ///< size == number of participants, ascending
};

template <class T>
  requires VectorAlgebraElement<T>
class BasicDistSparseMatrix {
 public:
  /// Builds this participant's row block `[row_lo, row_hi)` of a
  /// `global_n x global_n` matrix from `t`, a COO list in global
  /// numbering, `double`-valued regardless of `T` (this file's own top
  /// comment). Every triplet must name a row in `[row_lo, row_hi)` --
  /// `t` is this participant's OWN contribution, not the whole matrix --
  /// or the triplet is refused (see below); duplicate `(row, col)` pairs
  /// are summed IN DOUBLE and rounded to `T` once. The column split
  /// (diagonal vs. off-process) and the off-process block's
  /// `GhostPattern` are DERIVED from `t` and `owners`, never supplied by
  /// the caller.
  ///
  /// `reducer` is stored for an operation built on this one to use (a
  /// global matrix norm, say) -- NOT spent here. `from_triplets` issues no
  /// collective of its own: every check below is answerable from this
  /// participant's own `t` and `owners`, which the standing rule that a
  /// collective must never be skipped on a locally computed condition
  /// would otherwise put at risk if a new collective were added and then
  /// short-circuited by one rank's local refusal. Avoided by not adding
  /// one at all, not by being careful with one that exists.
  ///
  /// Errors, never throws:
  ///   * `E-LINALG-FOREIGN-ROW` -- a triplet names a row outside
  ///     `[row_lo, row_hi)`; this participant's own `t` must be exactly
  ///     its own rows, nothing a peer's row could ever satisfy by being
  ///     retried elsewhere.
  ///   * `E-LINALG-COL-RANGE` -- a triplet names a column outside
  ///     `[0, global_n)`, which no `RowOwnership` can resolve an owner for.
  [[nodiscard]] static Result<BasicDistSparseMatrix> from_triplets(
      std::int64_t row_lo, std::int64_t row_hi, std::int64_t global_n,
      const std::vector<Triplet>& t, std::shared_ptr<const Reducer> reducer,
      const RowOwnership& owners);

  /// What a `BasicDistVector<T>` passed to `apply()` as `x` must carry as
  /// its ghost region: exactly the off-process columns `from_triplets`
  /// found, in the order `apply()`'s off-diagonal product reads them.
  /// Independent of `T` -- this file's own top comment.
  [[nodiscard]] const GhostPattern& ghost_pattern() const noexcept { return ghost_pattern_; }

  /// `y <- A x`. Calls `x.update_ghosts()` first (COLLECTIVE under MPI --
  /// see that method's own documentation), then the diagonal and
  /// off-diagonal CSR products, each product widened to `double` before
  /// accumulating and the row sum cast back to `T` once (this file's own
  /// top comment -- the identity for `T = double`). `x` and `y` must both
  /// carry `local_rows()` owned entries, and `x` must carry this matrix's
  /// own `ghost_pattern()` (a shape mismatch there is a caller mistake and
  /// throws, the same split `DistVector::check_same_distribution` draws
  /// elsewhere in this library); a communication failure inside
  /// `update_ghosts()` is the one outcome this returns a `Failure` for.
  /// `x` and `y` must not alias, not even partially: row `i`'s write to
  /// `y` happens before every later row that reads the SAME owned entry
  /// of `x` as an off-diagonal column, so `apply(v, v)` reads some entries
  /// of `v` after they have already been overwritten -- a caller mistake,
  /// asserted at entry (`kernels.hpp`'s num-layer kernels document the
  /// identical no-aliasing rule for their own in-place calls).
  [[nodiscard]] Result<void> apply(BasicDistVector<T>& x, BasicDistVector<T>& y) const;

  /// `d.data()[i] <- A(row_lo + i, row_lo + i)` (`T{}` where the diagonal
  /// entry is structurally absent), for `i` in `[0, local_rows())`. Needs
  /// no communication: a participant's own diagonal entries are always
  /// inside its own diagonal block, by the column split's own definition.
  void diagonal(BasicDistVector<T>& d) const;

  /// This participant's own DIAGONAL block, in CSR over LOCAL row/column
  /// indices (both in `[0, local_rows())`), values in `T` -- the
  /// off-process block is not exposed here
  /// (`fuse::linalg::BasicJacobiPreconditioner<T>`/
  /// `BasicSsorPreconditioner<T>` read this to build a preconditioner
  /// matching this matrix's own element type, preconditioner.hpp).
  /// Returned as spans over this object's own storage, valid for this
  /// object's lifetime; no copy.
  struct DiagonalBlock {
    std::span<const std::size_t> row_ptr;
    std::span<const std::size_t> col_idx;
    std::span<const T> val;
  };
  [[nodiscard]] DiagonalBlock local_diagonal_block() const noexcept {
    return {diag_row_ptr_, diag_col_idx_, diag_val_};
  }

  [[nodiscard]] std::size_t local_rows() const noexcept { return local_rows_; }
  [[nodiscard]] std::int64_t global_rows() const noexcept { return global_n_; }

 private:
  BasicDistSparseMatrix() = default;

  std::int64_t row_lo_ = 0;
  std::int64_t global_n_ = 0;
  std::size_t local_rows_ = 0;
  std::shared_ptr<const Reducer> reducer_;

  // Diagonal block: CSR over LOCAL row/column indices, both in [0, local_rows_).
  std::vector<std::size_t> diag_row_ptr_;
  std::vector<std::size_t> diag_col_idx_;
  std::vector<T> diag_val_;

  // Off-process block: CSR over local rows, columns indexing the GHOST
  // region (0, ghost_pattern_.owner_rank.size()), not the owned block.
  std::vector<std::size_t> off_row_ptr_;
  std::vector<std::size_t> off_col_idx_;
  std::vector<T> off_val_;

  GhostPattern ghost_pattern_;
};

// Closed list, matching `VectorAlgebraElement`'s own two types
// (dist_vector.hpp) and the owner's standing instruction that dd/qd
// element types are a later pass: a `BasicDistSparseMatrix<T>` for any
// other `T` fails to link rather than silently instantiating a template
// this library has not reviewed for it.
extern template class BasicDistSparseMatrix<double>;
extern template class BasicDistSparseMatrix<float>;

/// The one matrix type every existing caller already names; see this
/// file's own top comment for why `T` being open-ended (within the closed
/// list above) does not change anything for it.
using DistSparseMatrix = BasicDistSparseMatrix<double>;

}  // namespace fuse::linalg
