// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// Right-preconditioned GMRES(m): modified Gram-Schmidt Arnoldi, Givens
/// rotations applied to the Hessenberg as each column is produced, restart
/// every `GmresOptions::restart` steps -- the structure
/// unsupported/Eigen/src/IterativeSolvers/GMRES.h uses (Saad and Schultz,
/// "GMRES: A Generalized Minimal Residual Algorithm for Solving
/// Nonsymmetric Linear Systems", SIAM J. Sci. Stat. Comput. 7, 1986), so
/// that a one-rank, identity-preconditioned comparison against it is
/// ITERATE-FOR-ITERATE. Eigen's own implementation orthogonalises with
/// Householder reflections and preconditions on the LEFT (`v <- M^-1 A v`,
/// mixing `M^-1` into the Krylov basis itself); this one orthogonalises
/// with modified Gram-Schmidt and preconditions on the RIGHT (`w <- A M^-1
/// v`, so the Arnoldi recurrence stays over `A` and the basis vectors
/// stay the TRUE residual's Krylov subspace, which is what the "recompute
/// before reporting convergence" discipline below needs). The two
/// orthogonalisation methods compute the same Krylov subspace in exact
/// arithmetic, so the comparison test measures agreement to a stated
/// floating-point bound, not bit-identity.
///
/// ELEMENT TYPE `T`: BASIS IN `T`, DENSE PART IN `double`. `x`, `b` and
/// every `BasicDistVector<T>` this solver builds internally (the Arnoldi
/// basis `v`, the preconditioned/applied scratch vectors `z`/`w`, the
/// correction and trial iterate, the true residual) are stored and
/// computed in `T` -- a preconditioner application is one of them
/// (preconditioner.hpp's own top comment). The Hessenberg matrix `h`, the
/// Givens rotations (`cs`/`sn`), the rotation-based residual estimate
/// `g`, every comparison with `opt.rel_tol`, and the small
/// `(k+1) x (k+1)` upper-triangular least-squares solve are `double`,
/// unconditionally, because `BasicDistVector<T>::dot()`/`norm2()` already
/// return `double` for every `T` (dist_vector.hpp) -- `h[i][k] = w.dot(v[i])`
/// assigns a `double` into a `double`, not a narrowing conversion, for
/// every `T` this file admits. A `double` coefficient (`beta`,
/// `h_subdiag`, an entry of `y` from the triangular solve) is rounded to
/// `T` ONLY at the point it multiplies a `T` vector -- every `axpy`/`scale`
/// call below casts its scalar argument with `static_cast<T>(...)`,
/// which is the identity for `T = double` (dist_vector.hpp's own
/// `VectorAlgebraElement` comment: `static_cast<double>` of an already-
/// `double` value introduces no rounding), so the `double` solve below is
/// UNCHANGED, bit for bit, from before `T` existed.
///
/// WHY THE STOPPING TEST RECOMPUTES RATHER THAN TRUSTS THE ROTATION
/// ESTIMATE. `|g[k+1]|` (the last entry of the Givens-rotated right-hand
/// side) is the STANDARD GMRES residual-norm estimate -- Eigen's own
/// `tol_error = abs(w(k)) / r0Norm` is the same quantity -- and it tracks
/// the true residual well for a well-conditioned basis. Modified
/// Gram-Schmidt loses orthogonality faster than a Householder basis as a
/// cycle's Arnoldi vectors become ill-conditioned (Greenbaum, Rozloznik
/// and Strakos, "Numerical behaviour of the modified Gram-Schmidt GMRES
/// implementation", BIT Numerical Mathematics 37, 1997), which is exactly
/// when the rotation estimate and the true residual can disagree. So,
/// same as pcg.hpp: a candidate convergence is verified by one fresh
/// `apply` before being reported, `SolverReport::residual_norm` is always
/// that recomputed value, and a restart boundary ALREADY recomputes `r0`
/// fresh unconditionally (never from the rotation estimate), the same
/// Eigen's own restart does (`p0 = rhs - mat * x`).
///
/// ATTAINABLE ACCURACY. When the operator is applied inexactly -- a
/// finite-differenced Jacobian action is the common case, rounding in an
/// ill-conditioned exact operator the other (for `T = float`, ordinary
/// rounding in EVERY applied operator is far larger a source than it is
/// for `double`, so this condition is reached far sooner and far more
/// often: scope's own tests exercise it on purpose) -- the Arnoldi
/// recurrence keeps reducing its own residual estimate while the true
/// residual `b - A x` stops at a level set by the operator's error
/// (Simoncini and Szyld, "Theory of inexact Krylov subspace methods and
/// applications to scientific computing", SIAM J. Sci. Comput. 25, 2003;
/// van den Eshof and Sleijpen, "Inexact Krylov subspace methods for
/// linear systems", SIAM J. Matrix Anal. Appl. 26, 2004). A tolerance
/// below that level can never be verified, and without a test for it the
/// solve runs to `max_iterations`. The test uses only quantities already
/// computed and no threshold of its own. Every cycle begins from a
/// recomputed residual `beta`, and the residual is recomputed again
/// wherever the cycle may end: when the rotation estimate meets the
/// tolerance, at the restart boundary and on a breakdown. If that
/// recomputed residual is not below `beta` while the rotation estimate
/// is, the recurrence reports a reduction that did not take place.
/// Restarting cannot help (the cycle already started from a recomputed
/// residual, and would be repeated), so the solve stops there and leaves
/// `x` at the cycle-start iterate. The estimate need not have reached the
/// tolerance: with a short restart it typically settles well above it
/// and well below the recomputed residual, cycle after cycle. A cycle
/// that does reduce the recomputed residual, but not to the tolerance,
/// commits that verified iterate and restarts from its true residual;
/// when its rotation estimate has already met the tolerance it does so
/// at once and does not continue to the restart boundary on an estimate
/// known to be wrong. A cycle in which the rotation estimate shows no
/// reduction either (restarted GMRES on a problem that needs a longer
/// cycle) is not this condition and still ends in
/// `E-LINALG-NO-CONVERGENCE`.
/// `GmresOptions::return_at_attainable_accuracy` selects whether this is a
/// `Failure` (the default) or a report the caller inspects.
///
/// NO SILENT CAP. Exhausting `GmresOptions::max_iterations` (the total
/// Arnoldi-step budget across every restart cycle) without a verified
/// convergence returns `E-LINALG-NO-CONVERGENCE`, carrying the iteration
/// count and the last known relative residual. `GmresOptions::restart <
/// 1` refuses `E-LINALG-OPTIONS` at entry rather than livelocking: with
/// `restart == 0` the Arnoldi loop below never executes a single step,
/// so `total_iter` never advances and the outer restart loop spins
/// through `a.apply` (a collective under MPI) with no exit -- the one
/// configuration `max_iterations` cannot cap.

#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

#include <fmt/format.h>

#include "fuse/linalg/dist_vector.hpp"
#include "fuse/linalg/krylov_defaults.hpp"
#include "fuse/linalg/operator.hpp"
#include "fuse/linalg/preconditioner.hpp"

namespace fuse::linalg {

struct GmresOptions {
  /// The stopping test is `||r||_2 <= rel_tol * ||b||_2`, `r` always a
  /// freshly recomputed residual, never the Givens-rotation estimate
  /// alone (this file's header comment). `gmres()`'s own default ARGUMENT
  /// (not this member initialiser, which must stay a plain literal: a
  /// struct's default member initialiser cannot depend on the calling
  /// function's template parameter) is `default_rel_tol<T>()`
  /// (krylov_defaults.hpp) when a caller omits `opt` entirely; a caller
  /// that names this field explicitly always gets exactly the `double`
  /// value written here, for every `T`.
  double rel_tol = 1e-10;
  std::size_t max_iterations = 1000;
  /// Arnoldi steps per cycle before a restart (`GMRES(m)`'s `m`).
  std::size_t restart = 30;
  /// Called after every accepted Arnoldi step (and once per restart
  /// boundary's fresh `r0`) with `(total_iterations_so_far,
  /// relative_residual_norm)` -- same contract as `PcgOptions::monitor`.
  std::function<void(std::size_t, double)> monitor = nullptr;
  /// What reaching the attainable accuracy (this file's header comment)
  /// returns. `false`: `Failure{"E-LINALG-ATTAINABLE-ACCURACY"}`, so a
  /// caller that only checks `ok()` never mistakes it for convergence.
  /// `true`: a successful `SolverReport` with `converged == false` and
  /// `at_attainable_accuracy == true`, for a caller with its own
  /// convergence test on an outer residual (`fuse::num::solve`). In both
  /// cases `x` holds the iterate the current restart cycle began from,
  /// whose true residual is the one reported.
  bool return_at_attainable_accuracy = false;
};

/// Solves `A x = b` by restarted, right-preconditioned GMRES over
/// `BasicDistVector<T>`. `x` is both the initial guess on input and the
/// solution on output. `T` is deduced from `x`/`b`, never named at a
/// `double` call site. Preconditions are the same `BasicDistVector`
/// caller-mistake checks `axpy`/`dot` already assert on; nothing further
/// is asserted here.
template <class Op, class Precond, class T>
  requires LinearOperator<Op, T> && Preconditioner<Precond, T>
[[nodiscard]] Result<SolverReport> gmres(const Op& a, const Precond& m, BasicDistVector<T>& x,
                                          const BasicDistVector<T>& b,
                                          const GmresOptions& opt = GmresOptions{.rel_tol = default_rel_tol<T>()}) {
  if (opt.restart < 1) {
    return Failure{"E-LINALG-OPTIONS",
                  fmt::format("gmres: GmresOptions::restart must be >= 1, got {} (restart == 0 "
                             "never executes an Arnoldi step, so the restart loop never exits)",
                             opt.restart)};
  }
  const double b_norm = b.norm2();
  if (b_norm == 0.0) {
    x.set_zero();
    if (opt.monitor) opt.monitor(0, 0.0);
    return SolverReport{0, 0.0, true};
  }
  const double breakdown_threshold = default_gmres_breakdown_threshold<T>();

  const std::size_t mrestart = opt.restart;
  std::size_t total_iter = 0;
  double last_residual_norm = b_norm;

  BasicDistVector<T> ax(b);
  BasicDistVector<T> r0(b);

  while (true) {
    // Restart boundary: r0 is ALWAYS a fresh `b - A x`, never derived from
    // the previous cycle's rotation estimate (this file's header comment).
    if (Result<void> s = a.apply(x, ax); !s.ok()) return s.error();
    r0.copy_from(b);
    r0.axpy(static_cast<T>(-1.0), ax);
    const double beta = r0.norm2();
    last_residual_norm = beta;
    if (opt.monitor) opt.monitor(total_iter, beta);
    if (beta <= opt.rel_tol * b_norm) {
      return SolverReport{total_iter, beta, true};
    }
    if (total_iter >= opt.max_iterations) {
      return Failure{"E-LINALG-NO-CONVERGENCE",
                    fmt::format("gmres did not converge within {} iterations; last relative "
                               "residual {:.6e} against tolerance {:.6e}",
                               opt.max_iterations, last_residual_norm / b_norm, opt.rel_tol)};
    }

    std::vector<BasicDistVector<T>> v;  // Arnoldi basis, orthonormal, v[0..k]
    v.reserve(mrestart + 1);
    v.emplace_back(r0);
    v.back().scale(static_cast<T>(1.0 / beta));

    std::vector<std::vector<double>> h(mrestart + 1, std::vector<double>(mrestart, 0.0));
    std::vector<double> cs(mrestart, 0.0), sn(mrestart, 0.0);
    std::vector<double> g(mrestart + 1, 0.0);
    g[0] = beta;

    BasicDistVector<T> z(b);
    BasicDistVector<T> w(b);

    for (std::size_t k = 0; k < mrestart && total_iter < opt.max_iterations; ++k) {
      ++total_iter;

      if (Result<void> s = m.apply(v[k], z); !s.ok()) return s.error();  // z <- M^-1 v_k
      if (Result<void> s = a.apply(z, w); !s.ok()) return s.error();     // w <- A z

      // Modified Gram-Schmidt against every previous basis vector.
      for (std::size_t i = 0; i <= k; ++i) {
        h[i][k] = w.dot(v[i]);
        w.axpy(static_cast<T>(-h[i][k]), v[i]);
      }
      const double h_subdiag = w.norm2();
      h[k + 1][k] = h_subdiag;
      const bool breakdown = h_subdiag <= breakdown_threshold * beta;
      if (!breakdown) {
        v.emplace_back(w);
        v.back().scale(static_cast<T>(1.0 / h_subdiag));
      }

      // Apply the k EXISTING Givens rotations to the new column.
      for (std::size_t i = 0; i < k; ++i) {
        const double h_ik = h[i][k];
        const double h_i1k = h[i + 1][k];
        h[i][k] = cs[i] * h_ik + sn[i] * h_i1k;
        h[i + 1][k] = -sn[i] * h_ik + cs[i] * h_i1k;
      }

      // The new rotation that eliminates h[k+1][k].
      const double h_kk = h[k][k];
      const double h_k1k = h[k + 1][k];
      const double denom = std::sqrt(h_kk * h_kk + h_k1k * h_k1k);
      const double c_k = denom == 0.0 ? 1.0 : h_kk / denom;
      const double s_k = denom == 0.0 ? 0.0 : h_k1k / denom;
      cs[k] = c_k;
      sn[k] = s_k;
      h[k][k] = denom;
      h[k + 1][k] = 0.0;

      const double g_k = g[k];
      g[k] = c_k * g_k + s_k * g[k + 1];
      g[k + 1] = -s_k * g_k + c_k * g[k + 1];

      const double residual_estimate = std::fabs(g[k + 1]);
      last_residual_norm = residual_estimate;
      const bool at_restart_boundary = (k + 1 == mrestart);
      const bool candidate = residual_estimate <= opt.rel_tol * b_norm || breakdown ||
                             at_restart_boundary;
      if (!candidate) {
        if (opt.monitor) opt.monitor(total_iter, residual_estimate);
        continue;
      }

      // Solve the (k+1) x (k+1) upper-triangular system H y = g by back
      // substitution (small and dense: no third-party solver needed).
      std::vector<double> y(k + 1, 0.0);
      for (std::size_t ii = k + 1; ii-- > 0;) {
        double s_val = g[ii];
        for (std::size_t j = ii + 1; j <= k; ++j) s_val -= h[ii][j] * y[j];
        y[ii] = s_val / h[ii][ii];
      }

      BasicDistVector<T> correction(b);
      correction.set_zero();
      for (std::size_t j = 0; j <= k; ++j) correction.axpy(static_cast<T>(y[j]), v[j]);
      BasicDistVector<T> dx(b);
      if (Result<void> s = m.apply(correction, dx); !s.ok()) return s.error();

      BasicDistVector<T> x_trial(x);
      x_trial.axpy(static_cast<T>(1.0), dx);

      if (Result<void> s = a.apply(x_trial, ax); !s.ok()) return s.error();
      BasicDistVector<T> r_true(b);
      r_true.copy_from(b);
      r_true.axpy(static_cast<T>(-1.0), ax);
      const double true_norm = r_true.norm2();

      if (true_norm <= opt.rel_tol * b_norm) {
        x.copy_from(x_trial);
        if (opt.monitor) opt.monitor(total_iter, true_norm);
        return SolverReport{total_iter, true_norm, true};
      }

      if (true_norm >= beta) {
        // This cycle began from the true residual `beta` and has produced
        // no reduction of the recomputed residual. `x` is still the
        // cycle-start iterate and is left there: it is never moved to an
        // iterate whose recomputed residual is not smaller.
        if (residual_estimate < beta) {
          // Attainable accuracy (this file's header comment): the
          // recurrence reports a reduction that the recomputed residual
          // does not show.
          if (opt.monitor) opt.monitor(total_iter, beta);
          if (opt.return_at_attainable_accuracy) {
            return SolverReport{total_iter, beta, false, true};
          }
          return Failure{"E-LINALG-ATTAINABLE-ACCURACY",
                        fmt::format("gmres reached its attainable accuracy after {} iterations: the "
                                   "recurrence reports relative residual {:.6e}, the recomputed "
                                   "residual is {:.6e} and did not decrease over the last restart "
                                   "cycle (it began at {:.6e}); tolerance {:.6e}",
                                   total_iter, residual_estimate / b_norm, true_norm / b_norm,
                                   beta / b_norm, opt.rel_tol)};
        }
        // The recurrence shows no reduction either: the restarted method
        // has stagnated (a longer cycle is needed). The cycle ends; the
        // iteration budget decides.
        if (opt.monitor) opt.monitor(total_iter, residual_estimate);
        break;
      }
      if (opt.monitor) opt.monitor(total_iter, residual_estimate);

      // A verified reduction that has not reached the tolerance ends the
      // cycle: at the restart boundary and on a breakdown, and also when
      // the rotation estimate met the tolerance and the recomputed
      // residual did not. In that last case the recurrence no longer
      // describes the true residual, so further Arnoldi steps of this
      // cycle would be judged by an estimate already known to be wrong,
      // each at the cost of an extra `apply`. `x_trial` is committed and
      // the next cycle starts from its true residual, the
      // residual-replacement step pcg.hpp takes in the same situation.
      x.copy_from(x_trial);
      break;
    }

    if (total_iter >= opt.max_iterations) {
      return Failure{"E-LINALG-NO-CONVERGENCE",
                    fmt::format("gmres did not converge within {} iterations; last relative "
                               "residual {:.6e} against tolerance {:.6e}",
                               opt.max_iterations, last_residual_norm / b_norm, opt.rel_tol)};
    }
  }
}

}  // namespace fuse::linalg
