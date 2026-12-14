// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// What the Krylov solvers (pcg.hpp, gmres.hpp) need from "a matrix": one
/// method, `apply(x, y)` computing `y <- A x`, taking `BasicDistVector<T>&`
/// rather than `const BasicDistVector<T>&` for `x` because `DistSparseMatrix::apply`
/// (dist_sparse_matrix.hpp) calls `x.update_ghosts()` first -- COLLECTIVE
/// under MPI, so `apply` on the matrix stays `const` while the vector it
/// reads is not. `LinearOperator<Op, T>` below is a structural (duck-typed)
/// concept over exactly that shape, not a base class: `DistSparseMatrix`
/// satisfies it (for `T = double` alone -- it is not templated, see
/// dist_sparse_matrix.hpp) without naming it, the same way `fuse::search`'s
/// own mesh adapter concept (docs/dev/search.md) lets a type below `backend`
/// be consumed from a layer that cannot include it.
///
/// `BasicMatrixFreeOperator<T>` is the other side of the same concept: a
/// Jacobian-free Newton-Krylov step needs `y <- J(u) v` without ever
/// assembling `J`, so it wraps a caller-supplied callable instead of a
/// `DistSparseMatrix`. `MatrixFreeOperator = BasicMatrixFreeOperator<double>`
/// is the one instantiation every existing caller names (the
/// `BasicFieldRef<T>`/`FieldRef`, `BasicDistVector<T>`/`DistVector`
/// precedent). Both `LinearOperator` and `Preconditioner` (preconditioner.hpp)
/// are accepted by `pcg`/`gmres` through the same two template parameters,
/// with no runtime dispatch and no common base class; `T` itself is a third,
/// usually DEDUCED from the `BasicDistVector<T>&` arguments at the call
/// site, so an existing double caller never names it.

#include <concepts>
#include <cstddef>
#include <functional>
#include <utility>

#include "fuse/base/result.hpp"
#include "fuse/linalg/dist_vector.hpp"

namespace fuse::linalg {

/// One iterative-solve run's outcome: how many steps it took, the relative
/// residual norm the stopping test was decided from (ALWAYS the true
/// residual recomputed by a fresh `apply`, never the cheaper per-step
/// recurrence a solver also keeps -- pcg.hpp's and gmres.hpp's own header
/// comments say why that distinction matters), and whether it actually
/// converged. `residual_norm` is `double` regardless of the solver's own
/// element type `T` -- `BasicDistVector<T>::norm2()` already returns
/// `double` for every `T` (dist_vector.hpp), and this field is exactly one
/// of those return values, never rounded to `T`. Returned alongside the
/// solution rather than folded into `Result`'s success value alone, so a
/// caller that logs convergence history does not have to re-derive the
/// residual norm itself.
struct SolverReport {
  std::size_t iterations = 0;
  double residual_norm = 0.0;
  bool converged = false;
  /// True when the solver stopped at its attainable accuracy: the
  /// recurrence reported the tolerance met, but the recomputed true
  /// residual was no smaller than the true residual the current restart
  /// cycle began from. `converged` is then false, the solution vector holds
  /// the iterate whose true residual is `residual_norm`, and no further
  /// iteration with this operator can be expected to reduce it. Only a
  /// solver asked to return in this state sets it (gmres.hpp,
  /// `GmresOptions::return_at_attainable_accuracy`); by default the same
  /// condition is a `Failure`.
  bool at_attainable_accuracy = false;
};

/// Any `Op` for which `op.apply(x, y)` computes `y <- A x` over
/// `BasicDistVector<T>`, reporting failure (a communication failure inside
/// a ghost update, the one outcome `DistSparseMatrix::apply` returns a
/// `Failure` for) through `Result<void>` rather than a thrown exception --
/// the same execution-boundary contract `fuse::Result`'s own header
/// comment describes.
///
/// UNIFORM-FAILURE PRECONDITION. `pcg`/`gmres`
/// return on the FIRST `!apply(...).ok()` with no cross-rank
/// reconciliation of that decision -- unlike `DistSparseMatrix::apply`'s
/// own refusals (every one is either a rank-identical
/// function of locally held data, agreed via `ranks_not_ok` before any
/// collective it guards, or has no later collective in the call), an
/// implementation of this concept whose `apply` can refuse on SOME ranks
/// of a call and succeed on OTHERS makes the solver's failing rank skip
/// every later `dot`/`norm2` collective its peers still enter --
/// rank-agreement.md's own hang class. `BasicMatrixFreeOperator<T>` below
/// wraps an arbitrary caller callable (a residual function's action), which
/// CAN refuse on one rank alone; every operator this library builds
/// itself only fails on an MPI error (process-fatal in practice), so
/// this is latent, not exercised, today. A caller supplying a
/// `BasicMatrixFreeOperator<T>` whose wrapped callable can fail data-dependently
/// must make that failure decision identically on every rank before
/// returning it (the same discipline `schur_slab.cpp`'s own `factor()`
/// uses for its own pre-collective refusals) -- this concept does not,
/// and structurally cannot, enforce that itself.
template <class Op, class T>
concept LinearOperator = requires(const Op& op, BasicDistVector<T>& x, BasicDistVector<T>& y) {
  { op.apply(x, y) } -> std::same_as<Result<void>>;
};

/// The Jacobian-free hook: wraps a callable with the same `apply(x, y)`
/// shape `DistSparseMatrix` has, for a caller that computes `y <- J(u) v`
/// from a residual function's action rather than an assembled matrix (a
/// finite-difference or analytically linearised directional derivative).
/// Satisfies `LinearOperator<BasicMatrixFreeOperator<T>, T>` structurally,
/// with no inheritance -- `pcg` and `gmres` take either one through the
/// same template parameter. `T` is open to any `BasicDistVector<T>`'s own
/// element type; `MatrixFreeOperator = BasicMatrixFreeOperator<double>` is
/// the one instantiation every existing caller names.
template <class T>
class BasicMatrixFreeOperator {
 public:
  using ApplyFn = std::function<Result<void>(BasicDistVector<T>&, BasicDistVector<T>&)>;

  explicit BasicMatrixFreeOperator(ApplyFn fn) : fn_(std::move(fn)) {}

  [[nodiscard]] Result<void> apply(BasicDistVector<T>& x, BasicDistVector<T>& y) const { return fn_(x, y); }

 private:
  ApplyFn fn_;
};

/// The one instantiation every existing caller names; see this header's
/// own comment for why `T` being open-ended does not change anything for
/// it (the same `BasicDistVector<T>`/`DistVector` precedent).
using MatrixFreeOperator = BasicMatrixFreeOperator<double>;

}  // namespace fuse::linalg
