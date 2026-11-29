// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// A preconditioner is the same shape as a `LinearOperator` (operator.hpp):
/// `apply(x, y)` computing `y <- M^-1 x`, an approximate solve rather than
/// an exact one, over `BasicDistVector<T>`. `pcg.hpp`'s and `gmres.hpp`'s
/// solvers take the operator and the preconditioner through two
/// independent template parameters constrained by two independent
/// concepts, `LinearOperator<Op, T>` and `Preconditioner<P, T>`, so that
/// any type satisfying the right shape is accepted --
/// `BasicIdentityPreconditioner<T>` and `BasicJacobiPreconditioner<T>`
/// below, or a caller's own, with no base class and no virtual dispatch.
///
/// `BasicDistSparseMatrix<T>` IS NOW TEMPLATED (dist_sparse_matrix.hpp):
/// its own `diagonal()`/`local_diagonal_block()` return `T`-valued
/// entries, already rounded from the assembled `double` sum exactly once,
/// at `from_triplets()` (that file's own top comment). `BasicJacobiPreconditioner<T>`
/// and `BasicSsorPreconditioner<T>` build from a `BasicDistSparseMatrix<T>`
/// matching their OWN `T` -- no further per-entry rounding happens here,
/// because the matrix already carries `T`-valued entries by the time
/// `from_matrix()` reads them. The reciprocal diagonal (Jacobi) and the
/// zero-diagonal / omega-range checks (SSOR) still widen each entry to
/// `double` before dividing or comparing (the division and the zero-check
/// both happen at full precision, the natural choice since it costs
/// nothing extra and avoids compounding a double rounding error with the
/// division's own), then cast the result to `T` once and store it that
/// way; every `apply()` call afterwards reads the already-`T` values
/// directly, with no further cast. "Once, not per application" is not
/// separately tested by a mutation here: `static_cast<T>` of a value that
/// never changes between calls is a pure, deterministic function of that
/// value (IEEE-754 round-to-nearest has exactly one answer for a given
/// input), so computing it once and reading it back is numerically
/// IDENTICAL, call for call, to recomputing it on every `apply()` -- the
/// two can only differ in how much redundant work the second does, not in
/// any value either one produces, so no test could observe a difference
/// and none is written to claim one. `JacobiPreconditioner`/`SsorPreconditioner`
/// (the `T = double` aliases) take a plain `DistSparseMatrix` exactly as
/// before this change -- `DistSparseMatrix` is `BasicDistSparseMatrix<double>`,
/// so every existing call site is source-unchanged.
///
/// `BasicIdentityPreconditioner<T>`'s own `apply` (`y.copy_from(x)`) needs
/// no such construction: `BasicDistVector<T>::copy_from` already moves
/// `T`'s own bytes for any `T` (dist_vector.hpp), with nothing to round.

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include <fmt/format.h>

#include "fuse/base/error.hpp"
#include "fuse/base/result.hpp"
#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_sparse_matrix.hpp"
#include "fuse/linalg/dist_vector.hpp"

namespace fuse::linalg {

/// Any `P` for which `p.apply(x, y)` computes `y <- M^-1 x` over
/// `BasicDistVector<T>` -- structurally identical to `LinearOperator`
/// (operator.hpp), named separately because the two mean different
/// things to a reader even though nothing in the language distinguishes
/// them: `pcg`/`gmres` constrain their two template parameters by the
/// concept that matches each argument's ROLE, not by a shape the compiler
/// could not tell apart anyway. Carries the SAME uniform-failure
/// precondition `LinearOperator`'s own header comment states: a
/// `p.apply` that can refuse on some ranks of a call and succeed on
/// others strands the solver's other ranks inside a later collective.
/// `BasicIdentityPreconditioner<T>`, `BasicJacobiPreconditioner<T>` and
/// `BasicSsorPreconditioner<T>` below never fail data-dependently, so this
/// is latent for every preconditioner this library builds itself.
template <class P, class T>
concept Preconditioner = requires(const P& p, BasicDistVector<T>& x, BasicDistVector<T>& y) {
  { p.apply(x, y) } -> std::same_as<Result<void>>;
};

/// `M = I`: `apply` copies its input to its output and never fails. The
/// preconditioner a solver is handed when nothing better is known, and the
/// reference an actual preconditioner's effect (fewer iterations, not a
/// different converged answer) is measured against.
template <class T>
class BasicIdentityPreconditioner {
 public:
  [[nodiscard]] Result<void> apply(BasicDistVector<T>& x, BasicDistVector<T>& y) const {
    y.copy_from(x);
    return Result<void>::success();
  }
};
using IdentityPreconditioner = BasicIdentityPreconditioner<double>;

/// `M = diag(A)`: `apply` scales each OWNED entry by the reciprocal of the
/// matching diagonal entry, in `T`. Needs no ghost update and no
/// reduction -- `DistSparseMatrix::diagonal()` already resolved every
/// diagonal entry locally, and scaling one owned entry by another is
/// elementwise.
template <class T>
class BasicJacobiPreconditioner {
 public:
  /// Builds from `a`'s diagonal, `a` a `BasicDistSparseMatrix<T>` matching
  /// this preconditioner's own `T` (this header's own top comment). Each
  /// entry is widened to `double` for the zero-check and the reciprocal,
  /// then cast back to `T` once. Refuses rather than dividing by zero:
  ///
  ///   * `E-LINALG-ZERO-DIAGONAL` -- some owned row's diagonal entry is
  ///     exactly zero, so no reciprocal exists for it. A structurally
  ///     absent diagonal entry (`BasicDistSparseMatrix<T>::diagonal()`
  ///     reports `T{}` for one, per that method's own documentation) is
  ///     indistinguishable here from an explicit zero and refused the same
  ///     way: either way `1/0` is not a number a solver can use. Checked
  ///     in `double`, after widening from `T`: a value that widens to a
  ///     nonzero `double` from a `T`-zero diagonal cannot occur (`T{}`
  ///     widens to `0.0` exactly, for any `T` this concept admits), so
  ///     there is no case this check would miss by running on the widened
  ///     value.
  [[nodiscard]] static Result<BasicJacobiPreconditioner> from_matrix(const BasicDistSparseMatrix<T>& a) {
    // The scratch vector below exists only to receive `diagonal()`'s
    // output; `diagonal()` issues no communication at all (the comment
    // above says why), so which exchanger/reducer it is built with is
    // immaterial -- the no-ghost, one-rank pair is the cheapest choice
    // that satisfies BasicDistVector's constructor.
    BasicDistVector<T> d(a.local_rows(), make_serial_exchanger(), make_serial_reducer());
    a.diagonal(d);

    std::vector<T> inv_diag(a.local_rows());
    for (std::size_t i = 0; i < a.local_rows(); ++i) {
      const double diag_i = static_cast<double>(d.data()[i]);
      if (diag_i == 0.0) {
        return Failure{"E-LINALG-ZERO-DIAGONAL",
                      fmt::format("JacobiPreconditioner::from_matrix: local row {} has a zero "
                                 "(or structurally absent) diagonal entry; no reciprocal exists",
                                 i)};
      }
      inv_diag[i] = static_cast<T>(1.0 / diag_i);  // rounded to T once, here
    }
    return BasicJacobiPreconditioner(std::move(inv_diag));
  }

  [[nodiscard]] Result<void> apply(BasicDistVector<T>& x, BasicDistVector<T>& y) const {
    FUSE_ASSERT(x.owned_size() == inv_diag_.size(),
               "JacobiPreconditioner::apply: x's owned size {} disagrees with the {} diagonal "
               "entries this preconditioner was built from",
               x.owned_size(), inv_diag_.size());
    FUSE_ASSERT(y.owned_size() == inv_diag_.size(),
               "JacobiPreconditioner::apply: y's owned size {} disagrees with the {} diagonal "
               "entries this preconditioner was built from",
               y.owned_size(), inv_diag_.size());
    for (std::size_t i = 0; i < inv_diag_.size(); ++i) {
      y.data()[i] = inv_diag_[i] * x.data()[i];
    }
    return Result<void>::success();
  }

 private:
  explicit BasicJacobiPreconditioner(std::vector<T> inv_diag) : inv_diag_(std::move(inv_diag)) {}

  std::vector<T> inv_diag_;
};
using JacobiPreconditioner = BasicJacobiPreconditioner<double>;

/// Symmetric SOR (SSOR), relaxation `omega`, over THIS PARTICIPANT'S OWN
/// diagonal block alone (`DistSparseMatrix::local_diagonal_block()`) --
/// the off-process block is never read, which makes this BLOCK-JACOBI
/// ACROSS ranks (each rank preconditions only its own rows) with SSOR
/// INSIDE each block -- the standard parallel SSOR construction (no
/// cross-rank triangular solve is attempted; a true global SSOR would
/// need one, and is not what this class does). Symmetric (for a
/// symmetric `A`, the two triangular sweeps below compose to a symmetric
/// positive definite `M`, the standard SSOR result, e.g. Saad,
/// "Iterative Methods for Sparse Linear Systems", 2nd ed., Sec. 4.1) --
/// legal for `pcg` as well as `gmres`, unlike a plain (non-symmetric)
/// SOR sweep would be. The matrix (always `double`, this header's own top
/// comment) and `omega` are both rounded to `T` once, at construction;
/// every sweep below (the forward and backward substitutions) runs
/// entirely in `T`, since a preconditioner application is one of the
/// quantities this stage's own "basis in T, dense part in double" design
/// keeps in `T` (docs/dev/linalg-distributed.md).
///
/// SPLITTING. `A = D + L + U` (`D` diagonal, `L`/`U` the strictly lower/
/// upper parts of the SAME local diagonal-block CSR). The preconditioner
/// matrix is `M = (D/omega + L) D^-1 (D/omega + U)`; `apply(x, y)` solves
/// `M y = x` by two triangular sweeps, never forming `M` itself:
///
///   (D/omega + L) z = x                      -- forward substitution,
///                                                rows 0 .. local_rows()-1
///   (D/omega + U) y = (D/omega) z             -- backward substitution,
///                                                rows local_rows()-1 .. 0
///
/// At `omega = 1` with `L = U = 0` (a diagonal `A`), `M = D`, so `apply`
/// reduces EXACTLY to `JacobiPreconditioner`'s own `y = D^-1 x` -- the
/// sanity check this class's own test fires.
template <class T>
class BasicSsorPreconditioner {
 public:
  /// Builds from `a`'s own local diagonal block and `omega`, `a` a
  /// `BasicDistSparseMatrix<T>` matching this preconditioner's own `T`
  /// (this header's own top comment). Refuses:
  ///
  ///   * `E-LINALG-SSOR-OMEGA-RANGE` -- `omega` is not in the OPEN
  ///     interval `(0, 2)`, the classical SOR convergence requirement
  ///     (Saad, Thm 4.5-ish; `omega <= 0` reverses the sweep's own sign,
  ///     `omega >= 2` over-relaxes past where `M` stays positive
  ///     definite for an SPD `A`). Checked in `double`, before the cast
  ///     to `T`, for the same reason `from_matrix`'s zero-diagonal check
  ///     is.
  ///   * `E-LINALG-ZERO-DIAGONAL` -- the SAME refusal `JacobiPreconditioner`
  ///     makes (a zero or structurally absent diagonal entry has no
  ///     reciprocal), named identically since it is the identical problem.
  [[nodiscard]] static Result<BasicSsorPreconditioner> from_matrix(const BasicDistSparseMatrix<T>& a,
                                                                   double omega = 1.0) {
    if (!(omega > 0.0 && omega < 2.0)) {
      return Failure{"E-LINALG-SSOR-OMEGA-RANGE",
                    fmt::format("SsorPreconditioner::from_matrix: omega {} is not in the open "
                               "interval (0, 2) SOR convergence requires",
                               omega)};
    }
    const auto block = a.local_diagonal_block();
    const std::size_t n = a.local_rows();
    std::vector<double> diag(n, 0.0);  // widened from T, for the zero-check at full precision
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t p = block.row_ptr[i]; p < block.row_ptr[i + 1]; ++p) {
        if (block.col_idx[p] == i) diag[i] = static_cast<double>(block.val[p]);
      }
      if (diag[i] == 0.0) {
        return Failure{"E-LINALG-ZERO-DIAGONAL",
                      fmt::format("SsorPreconditioner::from_matrix: local row {} has a zero (or "
                                 "structurally absent) diagonal entry; no reciprocal exists",
                                 i)};
      }
    }
    std::vector<T> val_t(block.val.begin(), block.val.end());  // already T, plain copy
    std::vector<T> diag_t(diag.begin(), diag.end());
    return BasicSsorPreconditioner(std::vector<std::size_t>(block.row_ptr.begin(), block.row_ptr.end()),
                                   std::vector<std::size_t>(block.col_idx.begin(), block.col_idx.end()),
                                   std::move(val_t), std::move(diag_t), static_cast<T>(omega));
  }

  [[nodiscard]] Result<void> apply(BasicDistVector<T>& x, BasicDistVector<T>& y) const {
    const std::size_t n = diag_.size();
    FUSE_ASSERT(x.owned_size() == n,
               "SsorPreconditioner::apply: x's owned size {} disagrees with the {} rows this "
               "preconditioner was built from",
               x.owned_size(), n);
    FUSE_ASSERT(y.owned_size() == n,
               "SsorPreconditioner::apply: y's owned size {} disagrees with the {} rows this "
               "preconditioner was built from",
               y.owned_size(), n);

    // Forward sweep: (D/omega + L) z = x, rows ascending (row i's own L
    // entries, column < i, are already-computed z values). In T.
    std::vector<T> z(n, T{});
    for (std::size_t i = 0; i < n; ++i) {
      T rhs = x.data()[i];
      for (std::size_t p = row_ptr_[i]; p < row_ptr_[i + 1]; ++p) {
        if (col_idx_[p] < i) rhs -= val_[p] * z[col_idx_[p]];
      }
      z[i] = rhs * omega_ / diag_[i];
    }
    // Backward sweep: (D/omega + U) y = (D/omega) z, rows DESCENDING (row
    // i's own U entries, column > i, are already-computed y values). In T.
    for (std::size_t ii = 0; ii < n; ++ii) {
      const std::size_t i = n - 1 - ii;
      T rhs = (diag_[i] / omega_) * z[i];
      for (std::size_t p = row_ptr_[i]; p < row_ptr_[i + 1]; ++p) {
        if (col_idx_[p] > i) rhs -= val_[p] * y.data()[col_idx_[p]];
      }
      y.data()[i] = rhs * omega_ / diag_[i];
    }
    return Result<void>::success();
  }

 private:
  BasicSsorPreconditioner(std::vector<std::size_t> row_ptr, std::vector<std::size_t> col_idx, std::vector<T> val,
                          std::vector<T> diag, T omega)
      : row_ptr_(std::move(row_ptr)), col_idx_(std::move(col_idx)), val_(std::move(val)), diag_(std::move(diag)),
        omega_(omega) {}

  std::vector<std::size_t> row_ptr_;
  std::vector<std::size_t> col_idx_;
  std::vector<T> val_;
  std::vector<T> diag_;
  T omega_;
};
using SsorPreconditioner = BasicSsorPreconditioner<double>;

}  // namespace fuse::linalg
