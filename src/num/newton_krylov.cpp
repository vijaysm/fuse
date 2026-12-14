// SPDX-License-Identifier: BSD-3-Clause
#include "fuse/num/newton_krylov.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include <fmt/format.h>

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/operator.hpp"
#include "fuse/linalg/preconditioner.hpp"

namespace fuse::num {

using fuse::linalg::BasicIdentityPreconditioner;
using fuse::linalg::BasicMatrixFreeOperator;
using fuse::linalg::GmresOptions;
using fuse::linalg::IdentityPreconditioner;
using fuse::linalg::MatrixFreeOperator;
using fuse::linalg::SolverReport;

// ===========================================================================
// 1. MFFD Jacobian action.
// ===========================================================================

template <class T>
BasicMffdJacobianAction<T>::BasicMffdJacobianAction(BasicResidualFn<T> f, MffdOptions opt)
    : f_(std::move(f)), opt_(opt) {}

template <class T>
void BasicMffdJacobianAction<T>::set_point(const BasicDistVector<T>& x, const BasicDistVector<T>& fx) {
  x_ = x;
  fx_ = fx;
}

template <class T>
Result<void> BasicMffdJacobianAction<T>::apply(BasicDistVector<T>& v, BasicDistVector<T>& jv) {
  if (!x_.has_value() || !fx_.has_value()) {
    return Failure{"E-NEWTON-MFFD-NO-POINT",
                  "MffdJacobianAction::apply: set_point() must be called before apply()"};
  }
  // x_norm/v_norm are double for every T (BasicDistVector<T>::norm2(),
  // dist_vector.hpp); h is double throughout and cast to T only where it
  // multiplies a T vector (this file's own top comment).
  const double x_norm = x_->norm2();
  const double v_norm_raw = v.norm2();
  const double v_norm = std::max(v_norm_raw, opt_.min_direction_norm);
  const double h = opt_.error_rel * std::sqrt(1.0 + x_norm) / v_norm;

  trace_.push_back(MffdRecord{h, x_norm, v_norm_raw});

  // xhv <- x + h v. When v is EXACTLY the zero vector (v_norm_raw == 0.0 --
  // gmres's own bootstrapping call at the zero initial guess, the "reached
  // routinely" case this file's own MffdOptions::min_direction_norm
  // comment describes), h is computed from the FLOOR alone and can be
  // enormous (opt_.min_direction_norm's own smallest-normal-double scale
  // divides a double numerator that stays finite only because double's
  // own exponent range is wide; T = float's much narrower range (max
  // ~3.4e38) routinely cannot represent it at all). `static_cast<T>(h)`
  // of a value that overflows T's range is undefined behaviour and, where
  // it yields an infinity, turns the following axpy's own `a * x.storage_[i]`
  // into `inf * 0.0 = NaN` for every entry -- NOT the `x + h*0 == x`
  // identity this class's own apply() depends on. The axpy is SKIPPED
  // entirely in exactly this case instead: `v` being exactly zero already
  // means `h * v` is the zero vector ALGEBRAICALLY, for any h, so `xhv`
  // (already a copy of `x`) needs no further mutation, and `h` itself is
  // still computed and recorded in `double` exactly as before (positive,
  // finite, matching `Mffd.ZeroDirectionIsSafeAndReturnsExactlyZero`'s own
  // trace() checks) -- only the POTENTIALLY T-overflowing cast of it is
  // avoided, never the value itself.
  BasicDistVector<T> xhv(*x_);
  if (v_norm_raw != 0.0) {
    xhv.axpy(static_cast<T>(h), v);
  }

  BasicDistVector<T> fxhv(*fx_);
  if (Result<void> r = f_(xhv, fxhv); !r.ok()) return r.error();
  ++evaluations_;

  // jv <- (F(x + h v) - F(x)) / h
  jv.copy_from(fxhv);
  jv.axpy(static_cast<T>(-1.0), *fx_);
  jv.scale(static_cast<T>(1.0 / h));
  return Result<void>::success();
}

template class BasicMffdJacobianAction<double>;
template class BasicMffdJacobianAction<float>;

// ===========================================================================
// 3. Eisenstat-Walker forcing.
// ===========================================================================

const char* to_cstring(EisenstatWalkerChoice c) noexcept {
  switch (c) {
    case EisenstatWalkerChoice::Constant: return "Constant";
    case EisenstatWalkerChoice::Choice1:  return "Choice1";
    case EisenstatWalkerChoice::Choice2:  return "Choice2";
  }
  return "?";
}

double eisenstat_walker_eta(const EisenstatWalkerOptions& opt, int k, double eta_prev,
                            double norm_fk, double norm_fkm1, double linear_residual_prev) {
  if (opt.choice == EisenstatWalkerChoice::Constant) {
    return std::clamp(opt.eta_constant, opt.eta_min, opt.eta_max);
  }
  if (k <= 0) {
    return std::clamp(opt.eta_initial, opt.eta_min, opt.eta_max);
  }

  double eta = opt.eta_initial;
  if (opt.choice == EisenstatWalkerChoice::Choice1) {
    // eta_k = | ||F_k|| - ||F_{k-1} + J_{k-1} d_{k-1}|| | / ||F_{k-1}||
    if (norm_fkm1 > 0.0 && linear_residual_prev >= 0.0) {
      eta = std::fabs(norm_fk - linear_residual_prev) / norm_fkm1;
    }
  } else {
    // Choice 2: eta_k = gamma (||F_k|| / ||F_{k-1}||)^alpha.
    if (norm_fkm1 > 0.0) {
      eta = opt.gamma * std::pow(norm_fk / norm_fkm1, opt.alpha);
    }
  }

  // The over-solving safeguard: eta_k >= gamma * eta_{k-1}^alpha whenever
  // that quantity exceeds safeguard_threshold.
  const double safeguard = opt.gamma * std::pow(eta_prev, opt.alpha);
  if (safeguard > opt.safeguard_threshold) {
    eta = std::max(eta, safeguard);
  }

  return std::clamp(eta, opt.eta_min, opt.eta_max);
}

// ===========================================================================
// 5. Named convergence and divergence tests.
// ===========================================================================

const char* to_cstring(NewtonStatus s) noexcept {
  switch (s) {
    case NewtonStatus::Running:                 return "Running";
    case NewtonStatus::ConvergedAbsolute:       return "ConvergedAbsolute";
    case NewtonStatus::ConvergedRelative:       return "ConvergedRelative";
    case NewtonStatus::ConvergedStep:           return "ConvergedStep";
    case NewtonStatus::DivergedFunctionCount:   return "DivergedFunctionCount";
    case NewtonStatus::DivergedLineSearch:      return "DivergedLineSearch";
    case NewtonStatus::DivergedResidualGrowth:  return "DivergedResidualGrowth";
    case NewtonStatus::DivergedLinearSolve:     return "DivergedLinearSolve";
    case NewtonStatus::DivergedMaxIterations:   return "DivergedMaxIterations";
    case NewtonStatus::DivergedFunctionError:   return "DivergedFunctionError";
  }
  return "?";
}

bool is_diverged(NewtonStatus s) noexcept {
  switch (s) {
    case NewtonStatus::DivergedFunctionCount:
    case NewtonStatus::DivergedLineSearch:
    case NewtonStatus::DivergedResidualGrowth:
    case NewtonStatus::DivergedLinearSolve:
    case NewtonStatus::DivergedMaxIterations:
    case NewtonStatus::DivergedFunctionError:
      return true;
    default:
      return false;
  }
}

bool is_converged(NewtonStatus s) noexcept {
  return s == NewtonStatus::ConvergedAbsolute || s == NewtonStatus::ConvergedRelative ||
         s == NewtonStatus::ConvergedStep;
}

// ===========================================================================
// 6. Lagged, block-Jacobi preconditioner.
// ===========================================================================

template <class T>
Result<BasicBlockJacobiPreconditioner<T>> BasicBlockJacobiPreconditioner<T>::from_blocks(
    std::vector<BasicPreconditionerBlock<T>> blocks, std::size_t n) {
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  spans.reserve(blocks.size());
  for (const auto& b : blocks) spans.emplace_back(b.offset, b.offset + b.length);
  std::sort(spans.begin(), spans.end());

  std::size_t cursor = 0;
  for (const auto& [lo, hi] : spans) {
    if (lo != cursor) {
      return Failure{"E-NEWTON-PRECOND-COVERAGE",
                    fmt::format("BlockJacobiPreconditioner::from_blocks: blocks leave a gap or "
                               "overlap at offset {} (expected the next block to start there, "
                               "n={})",
                               cursor, n)};
    }
    cursor = hi;
  }
  if (cursor != n) {
    return Failure{"E-NEWTON-PRECOND-COVERAGE",
                  fmt::format("BlockJacobiPreconditioner::from_blocks: blocks cover [0, {}) but "
                             "n={}",
                             cursor, n)};
  }
  return BasicBlockJacobiPreconditioner<T>(std::move(blocks), n);
}

template <class T>
Result<void> BasicBlockJacobiPreconditioner<T>::apply(BasicDistVector<T>& x, BasicDistVector<T>& y) const {
  if (x.owned_size() != n_ || y.owned_size() != n_) {
    return Failure{"E-NEWTON-PRECOND-SHAPE",
                  fmt::format("BlockJacobiPreconditioner::apply: x/y owned sizes {}/{} disagree "
                             "with the {} this preconditioner was built for",
                             x.owned_size(), y.owned_size(), n_)};
  }
  for (const auto& b : blocks_) {
    std::span<const T> r(x.data() + b.offset, b.length);
    std::span<T> z(y.data() + b.offset, b.length);
    if (Result<void> s = b.apply(r, z); !s.ok()) return s.error();
  }
  return Result<void>::success();
}

template class BasicBlockJacobiPreconditioner<double>;
template class BasicBlockJacobiPreconditioner<float>;

// ===========================================================================
// The driver.
// ===========================================================================

namespace {

/// `0.5 * ||v||_2^2`, the Newton merit function at whatever vector `v`
/// already is. Always double: BasicDistVector<T>::norm2() already is.
template <class T>
double half_norm_sq(const BasicDistVector<T>& v) {
  const double n = v.norm2();
  return 0.5 * n * n;
}

}  // namespace

template <class T>
Result<NewtonResult> solve(const NonDeduced<BasicResidualFn<T>>& f, BasicDistVector<T>& x,
                           const NonDeduced<BasicPreconditionerApplyFn<T>>& precond_apply,
                           const NonDeduced<BasicRefreshPreconditionerFn<T>>& refresh_precond,
                           const NewtonKrylovOptions& opt) {
  NewtonResult result;

  BasicDistVector<T> fx(x);
  fx.set_zero();
  if (Result<void> r = f(x, fx); !r.ok()) {
    result.status = NewtonStatus::DivergedFunctionError;
    result.function_error = r.error();
    return result;
  }
  std::size_t function_evaluations = 1;

  const double norm_f0 = fx.norm2();
  result.initial_residual_norm = norm_f0;
  double norm_f = norm_f0;

  auto finish = [&](NewtonStatus status, std::optional<Failure> fn_err = std::nullopt) {
    result.status = status;
    result.function_evaluations = function_evaluations;
    result.final_residual_norm = norm_f;
    if (fn_err) result.function_error = std::move(*fn_err);
    return result;
  };

  if (norm_f0 <= opt.atol) return finish(NewtonStatus::ConvergedAbsolute);

  BasicMffdJacobianAction<T> mffd(f, opt.mffd);
  double eta_prev = opt.forcing.eta_initial;
  double linear_residual_prev = -1.0;
  double norm_f_prev = norm_f0;

  for (int k = 0; k < opt.max_nonlinear_iterations; ++k) {
    NewtonIterationRecord rec;
    rec.iteration = k;
    rec.norm_f = norm_f;

    // -- Preconditioner lag: refresh at k == 0 and every `preconditioner_lag`
    //    steps thereafter.
    if (refresh_precond && (k == 0 || opt.preconditioner_lag <= 0 ||
                            k % opt.preconditioner_lag == 0)) {
      if (Result<void> r = refresh_precond(x, fx); !r.ok()) return r.error();
      rec.preconditioner_refreshed = true;
    }

    // -- Eisenstat-Walker forcing term for this step's linear solve.
    const double eta =
        eisenstat_walker_eta(opt.forcing, k, eta_prev, norm_f, norm_f_prev, linear_residual_prev);
    rec.eta = eta;

    // -- The linear solve: J d = -F, J matrix-free via MFFD, right-
    //    preconditioned.
    mffd.set_point(x, fx);
    mffd.clear_trace();
    BasicMatrixFreeOperator<T> jac_op(
        [&mffd](BasicDistVector<T>& v, BasicDistVector<T>& jv) { return mffd.apply(v, jv); });

    BasicDistVector<T> neg_fx(fx);
    neg_fx.scale(static_cast<T>(-1.0));
    BasicDistVector<T> d(x);
    d.set_zero();

    GmresOptions gmres_opt = opt.gmres;
    gmres_opt.rel_tol = eta;
    // The Jacobian action is differenced, so a forcing term can ask for
    // more than the linear solve can deliver. gmres then returns the best
    // verified iterate, and this loop judges the step by the nonlinear
    // residual (newton_krylov.hpp, "ATTAINABLE ACCURACY OF THE LINEAR
    // SOLVE").
    gmres_opt.return_at_attainable_accuracy = true;

    Result<SolverReport> gmres_result{Failure{"", ""}};
    if (precond_apply) {
      BasicMatrixFreeOperator<T> precond_op(precond_apply);
      gmres_result = fuse::linalg::gmres(jac_op, precond_op, d, neg_fx, gmres_opt);
    } else {
      gmres_result = fuse::linalg::gmres(jac_op, BasicIdentityPreconditioner<T>{}, d, neg_fx, gmres_opt);
    }
    function_evaluations += mffd.evaluations();
    rec.mffd_steps = mffd.trace();

    if (!gmres_result.ok()) {
      result.trace.push_back(rec);
      // gmres() itself returns a Failure for exactly two reasons: its own
      // "E-LINALG-NO-CONVERGENCE" (a genuine Krylov stagnation), or
      // whatever Failure the MatrixFreeOperator it called propagated
      // unchanged from `f` itself (MffdJacobianAction::apply passes `f`'s
      // own Failure through verbatim) -- the latter is a function
      // evaluation error, not a linear-solve divergence, and must be
      // reported as such rather than conflated with it.
      if (gmres_result.error().code == "E-LINALG-NO-CONVERGENCE") {
        return finish(NewtonStatus::DivergedLinearSolve);
      }
      return finish(NewtonStatus::DivergedFunctionError, gmres_result.error());
    }
    const SolverReport& report = gmres_result.value();
    rec.gmres_iterations = report.iterations;
    rec.gmres_residual_norm = report.residual_norm;
    rec.linear_solve_at_attainable_accuracy = report.at_attainable_accuracy;

    // A linear solve that stopped at its attainable accuracy is an inexact
    // Newton step only if it reduced the linear residual at all, that is,
    // if its effective forcing term ||F + J d|| / ||F|| is below 1 (Dembo,
    // Eisenstat and Steihaug 1982). Otherwise d carries no information
    // (it is the zero initial guess when the first cycle already failed,
    // whose residual is ||F|| itself), and x is left where it is.
    if (report.at_attainable_accuracy && !(report.residual_norm < norm_f)) {
      result.trace.push_back(rec);
      return finish(NewtonStatus::DivergedLinearSolve);
    }

    if (function_evaluations > opt.max_function_evaluations) {
      result.trace.push_back(rec);
      return finish(NewtonStatus::DivergedFunctionCount);
    }

    // -- Line search along d.
    const double f0_merit = half_norm_sq(fx);
    BasicDistVector<T> x_trial(x);
    BasicDistVector<T> fx_trial(fx);
    auto eval_at = [&](double lambda, BasicDistVector<T>& xt, BasicDistVector<T>& ft) -> Result<void> {
      xt.copy_from(x);
      xt.axpy(static_cast<T>(lambda), d);
      if (Result<void> r = f(xt, ft); !r.ok()) return r.error();
      ++function_evaluations;
      return Result<void>::success();
    };

    LineSearchStatus ls_status = LineSearchStatus::FullStep;
    double lambda = 1.0;
    std::optional<Failure> function_error;

    if (opt.line_search.kind == LineSearchKind::Basic) {
      LineSearchResult basic = basic_line_search(opt.line_search);
      lambda = basic.lambda;
      ls_status = basic.status;
      rec.line_search_trials = basic.trials;
      if (Result<void> r = eval_at(lambda, x_trial, fx_trial); !r.ok()) function_error = r.error();
    } else if (opt.line_search.kind == LineSearchKind::BT) {
      MeritFn merit = [&](double lmb) -> Result<double> {
        BasicDistVector<T> xt(x), ft(fx);
        if (Result<void> r = eval_at(lmb, xt, ft); !r.ok()) return r.error();
        // Keep the most recent trial around: backtracking_line_search()
        // returns immediately after accepting one, so whatever this left
        // behind is the accepted trial on every status except Failed
        // (handled by the explicit re-evaluation below).
        x_trial.copy_from(xt);
        fx_trial.copy_from(ft);
        return half_norm_sq(ft);
      };
      Result<LineSearchResult> ls = backtracking_line_search(f0_merit, merit, opt.line_search);
      if (!ls.ok()) { function_error = ls.error(); }
      else {
        lambda = ls.value().lambda;
        ls_status = ls.value().status;
        rec.line_search_trials = ls.value().trials;
        // x_trial/fx_trial currently hold the LAST trial evaluated, which
        // is the accepted one on every status this function returns
        // (FullStep/Converged/MaxStepsReached all return after the last
        // trial; Failed may not have evaluated the rejected candidate at
        // all, in which case x_trial/fx_trial still hold the previous
        // accepted trial -- re-evaluate explicitly for correctness).
        if (ls_status == LineSearchStatus::Failed) {
          if (Result<void> r = eval_at(lambda, x_trial, fx_trial); !r.ok()) function_error = r.error();
        }
      }
    } else {  // CP
      BasicDistVector<T> d_copy(d);
      const double g0 = fx.dot(d_copy);
      DirectionalFn directional = [&](double lmb) -> Result<double> {
        BasicDistVector<T> xt(x), ft(fx);
        if (Result<void> r = eval_at(lmb, xt, ft); !r.ok()) return r.error();
        x_trial.copy_from(xt);
        fx_trial.copy_from(ft);
        return ft.dot(d_copy);
      };
      Result<LineSearchResult> ls = critical_point_line_search(g0, directional, opt.line_search);
      if (!ls.ok()) { function_error = ls.error(); }
      else {
        lambda = ls.value().lambda;
        ls_status = ls.value().status;
        rec.line_search_trials = ls.value().trials;
        if (ls_status == LineSearchStatus::Failed) {
          if (Result<void> r = eval_at(lambda, x_trial, fx_trial); !r.ok()) function_error = r.error();
        }
      }
    }

    rec.line_search_status = ls_status;
    rec.line_search_lambda = lambda;

    if (function_error) {
      result.trace.push_back(rec);
      return finish(NewtonStatus::DivergedFunctionError, function_error);
    }
    if (ls_status == LineSearchStatus::Failed || ls_status == LineSearchStatus::MaxStepsReached) {
      result.trace.push_back(rec);
      return finish(NewtonStatus::DivergedLineSearch);
    }
    if (function_evaluations > opt.max_function_evaluations) {
      result.trace.push_back(rec);
      return finish(NewtonStatus::DivergedFunctionCount);
    }

    const double x_norm_prev = x.norm2();
    BasicDistVector<T> step(d);
    step.scale(static_cast<T>(lambda));
    const double dx_norm = step.norm2();
    const double norm_f_this_step = norm_f;  // the pre-step ||F_k||, for norm_f_prev below

    x.copy_from(x_trial);
    fx.copy_from(fx_trial);
    const double norm_f_new = fx.norm2();

    result.trace.push_back(rec);
    // This Newton step DID update x (every return below this point leaves
    // x at the just-accepted iterate, never a rejected or mid-step
    // value), so it counts as completed regardless of which test below
    // ends the loop.
    result.iterations = k + 1;

    norm_f = norm_f_new;
    if (norm_f_new <= opt.atol) return finish(NewtonStatus::ConvergedAbsolute);
    if (norm_f_new <= opt.rtol * norm_f0) return finish(NewtonStatus::ConvergedRelative);
    // The step came from a linear solve that could not meet its forcing
    // term, and it did not reduce ||F||: asking again cannot do better (a
    // later forcing term is met no more closely than this one was), and a
    // short step here is not evidence of convergence, so this is tested
    // before the step-length test.
    if (report.at_attainable_accuracy && !(norm_f_new < norm_f_this_step)) {
      return finish(NewtonStatus::DivergedLinearSolve);
    }
    if (dx_norm <= opt.stol * x_norm_prev) return finish(NewtonStatus::ConvergedStep);
    if (norm_f_new > opt.divergence_tolerance * norm_f0) {
      return finish(NewtonStatus::DivergedResidualGrowth);
    }

    norm_f_prev = norm_f_this_step;
    eta_prev = eta;
    linear_residual_prev = report.residual_norm;
  }

  return finish(NewtonStatus::DivergedMaxIterations);
}

template Result<NewtonResult> solve<double>(const ResidualFn&, DistVector&,
                                            const PreconditionerApplyFn&,
                                            const RefreshPreconditionerFn&,
                                            const NewtonKrylovOptions&);
template Result<NewtonResult> solve<float>(const BasicResidualFn<float>&, BasicDistVector<float>&,
                                           const BasicPreconditionerApplyFn<float>&,
                                           const BasicRefreshPreconditionerFn<float>&,
                                           const NewtonKrylovOptions&);

// ===========================================================================
// The Newton substrate registry.
// ===========================================================================

namespace {

/// The registry itself, and `NewtonSubstrate::Native`'s own registration --
/// a FUNCTION-LOCAL static, constructed the first time ANY caller reaches
/// this function (`register_newton_substrate()` or `newton_substrate()`
/// below, both of which call this first), never a static initialiser in
/// this translation unit that depends on link order. The lambda it seeds
/// the map with is a trivial adapter onto `fuse::num::solve<double>()`
/// itself, already defined above in this same file -- Native therefore
/// never needs an explicit `register_newton_substrate(NewtonSubstrate::
/// Native, ...)` call from anywhere.
std::unordered_map<NewtonSubstrate, NewtonSolveFn>& newton_substrate_registry() {
  static std::unordered_map<NewtonSubstrate, NewtonSolveFn> registry = [] {
    std::unordered_map<NewtonSubstrate, NewtonSolveFn> m;
    m[NewtonSubstrate::Native] =
        [](const ResidualFn& f, DistVector& x,
           const PreconditionerApplyFn& precond_apply,
           const RefreshPreconditionerFn& refresh_precond,
           const NewtonKrylovOptions& opt, int /*comm_f*/) {
          // `comm_f` unused: see `NewtonSolveFn`'s own header comment
          // (newton_krylov.hpp) for why the Native substrate has no use
          // for it -- its own reduction already goes through `x`'s own
          // `Reducer`.
          return solve<double>(f, x, precond_apply, refresh_precond, opt);
        };
    return m;
  }();
  return registry;
}

}  // namespace

void register_newton_substrate(NewtonSubstrate kind, NewtonSolveFn fn) {
  newton_substrate_registry()[kind] = std::move(fn);
}

const NewtonSolveFn* newton_substrate(NewtonSubstrate kind) {
  auto& registry = newton_substrate_registry();
  const auto it = registry.find(kind);
  return it == registry.end() ? nullptr : &it->second;
}

}  // namespace fuse::num
