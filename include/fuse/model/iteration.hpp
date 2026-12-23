// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// Iteration configuration: WHAT was asked for, not how it is computed.
///
/// Moved down from the numerics layer during the merge. The graph's iteration
/// region has to declare a convergence criterion and an acceleration choice, and a
/// model layer that reached up into numerics to do so inverted the dependency (the
/// layering gate caught it). The algorithms -- the `Accelerator` implementations and
/// the criterion's per-iteration evaluation -- stay in `fuse::num`, which depends on
/// this header rather than the reverse.

#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "fuse/base/error.hpp"
#include "fuse/base/rational.hpp"
#include "fuse/base/result.hpp"

namespace fuse {

enum class MeasureKind {
  /// |r| / |x| <= tol, with |x| the reference supplied by the caller
  /// (typically the norm of the current coupling value).
  Relative,
  /// |r| <= tol. The reference is ignored.
  Absolute,
  /// Either of the two above.
  AbsoluteOrRelative,
  /// Same arithmetic as Relative; the distinction is *what the caller passes
  /// as the reference*. Relative divides by the norm of the current value,
  /// ResidualRelative by the norm of the first residual of the current window,
  /// i.e. it measures the reduction of the residual rather than its size
  /// relative to the solution. The enumerator exists so the plan dump and the
  /// report can say which of the two a measure means; the comparison itself is
  /// identical by construction.
  ResidualRelative,
};

[[nodiscard]] constexpr const char* to_cstring(MeasureKind k) noexcept {
  switch (k) {
    case MeasureKind::Relative:           return "Relative";
    case MeasureKind::Absolute:           return "Absolute";
    case MeasureKind::AbsoluteOrRelative: return "AbsoluteOrRelative";
    case MeasureKind::ResidualRelative:   return "ResidualRelative";
  }
  return "?";
}

namespace detail {

/// std::to_string(double) and a default-constructed ostringstream both format
/// through the global locale, so their output changes with LC_NUMERIC (0.5
/// becomes "0,5" under de_DE). The convergence report is diagnostic text that
/// gets logged, diffed and matched, so it is formatted through the classic "C"
/// locale instead. Same reasoning as detail::format_double in ir/dump.hpp; the
/// name differs so both headers can be included in one translation unit.
[[nodiscard]] inline std::string format_convergence_double(double v) {
  // Was an ostringstream imbued with the classic locale, to stop a
  // comma-decimal-separator locale from changing the text of a diagnostic.
  // fmt is locale-independent unless asked otherwise, so the imbue is gone and
  // the property it protected still holds.
  return fmt::format("{}", v);
}

}  // namespace detail

struct ConvergenceMeasure {
  MeasureKind kind = MeasureKind::Relative;
  double      tolerance = 1e-6;
  std::string field;

  /// True when this measure alone considers the iteration converged.
  ///
  /// `reference_norm` is ignored by Absolute and used by every other kind.
  /// The zero-reference, non-finite and AND/OR policies are implemented,
  /// and explained, inline below: a zero-or-negative `reference_norm` falls back to the absolute
  /// check (`have_ref`); a non-finite norm reports "not converged" rather
  /// than throwing; and `AbsoluteOrRelative` is the OR of the two (there is
  /// no AND case among the current MeasureKind values). Throws
  /// std::invalid_argument on a non-positive or non-finite
  /// tolerance, or on a negative (finite) norm -- neither can arise from
  /// fuse::num::norm_l2 and friends, so both indicate a caller bug that must
  /// not be swallowed in a release build.
  [[nodiscard]] bool satisfied(double residual_norm,
                               double reference_norm) const {
    if (!(tolerance > 0.0) || !std::isfinite(tolerance)) {
      FUSE_THROW(InvalidArgument, "{}", std::string() + "ConvergenceMeasure::satisfied: tolerance must be finite and "
          "positive, got " +
          detail::format_convergence_double(tolerance) + " for field '" +
          field + "'");
    }
    // Divergence, not a bug: never converged.
    if (!std::isfinite(residual_norm) || !std::isfinite(reference_norm)) {
      return false;
    }
    if (residual_norm < 0.0 || reference_norm < 0.0) {
      FUSE_THROW(InvalidArgument, "{}", std::string() + "ConvergenceMeasure::satisfied: norms must be non-negative, got "
          "residual " +
          detail::format_convergence_double(residual_norm) + " and reference " +
          detail::format_convergence_double(reference_norm) + " for field '" +
          field + "'");
    }

    const bool absolute_ok = residual_norm <= tolerance;
    const bool have_ref = reference_norm > 0.0;
    // reference_norm > 0 and both operands finite, so the quotient is
    // well-defined; it can overflow to +inf for a denormal reference, and
    // inf <= tol is false, i.e. the overflow errs towards "not converged".
    const bool relative_ok =
        have_ref ? (residual_norm / reference_norm <= tolerance) : absolute_ok;

    switch (kind) {
      case MeasureKind::Absolute:           return absolute_ok;
      case MeasureKind::Relative:
      case MeasureKind::ResidualRelative:   return relative_ok;
      case MeasureKind::AbsoluteOrRelative: return absolute_ok || relative_ok;
    }
    // Unreachable for a valid enumerator. An out-of-range cast reports "not
    // converged", which costs an iteration rather than accepting a wrong
    // answer.
    return false;
  }

  /// The quantity the measure actually compares against `tolerance`, so a
  /// report can print the number the decision was made on. Mirrors
  /// satisfied() exactly, including the zero-reference fallback.
  [[nodiscard]] double compared_value(double residual_norm,
                                      double reference_norm) const {
    if (kind == MeasureKind::Absolute) return residual_norm;
    if (!std::isfinite(residual_norm) || !std::isfinite(reference_norm)) {
      return residual_norm;
    }
    if (!(reference_norm > 0.0)) return residual_norm;
    const double ratio = residual_norm / reference_norm;
    // AbsoluteOrRelative passes if *either* holds, so report whichever branch
    // is closer to passing.
    if (kind == MeasureKind::AbsoluteOrRelative) {
      return ratio < residual_norm ? ratio : residual_norm;
    }
    return ratio;
  }
};

/// Conjunction of measures: `Relative(...) & Absolute(...)` from spec Section 5.3.
///
/// Measure i is tested against `residual_norms[i]` and `reference_norms[i]`,
/// so the caller's ordering is load-bearing; both vectors must have exactly
/// size() entries or the call throws.
///
/// An empty criterion is satisfied -- true is the identity of AND, and
/// all_satisfied() has nothing to refuse. It is *not* a safe default for an
/// iteration region: a region with no measures would stop after one iteration.
/// Rejecting that is the region's job, and empty() is provided for it.
class ConvergenceCriterion {
 public:
  void add(ConvergenceMeasure m) { measures_.push_back(std::move(m)); }

  [[nodiscard]] std::size_t size() const noexcept { return measures_.size(); }
  [[nodiscard]] bool empty() const noexcept { return measures_.empty(); }
  [[nodiscard]] const std::vector<ConvergenceMeasure>& measures()
      const noexcept {
    return measures_;
  }

  /// Every measure must hold. Throws std::invalid_argument if either input
  /// does not have exactly size() entries: padding a short vector with zeros
  /// would report a missing residual as converged, which is the one failure
  /// mode this class exists to prevent, and it must be caught under -DNDEBUG
  /// too.
  [[nodiscard]] bool all_satisfied(
      const std::vector<double>& residual_norms,
      const std::vector<double>& reference_norms) const {
    check_sizes("all_satisfied", residual_norms, reference_norms);
    for (std::size_t i = 0; i < measures_.size(); ++i) {
      if (!measures_[i].satisfied(residual_norms[i], reference_norms[i])) {
        return false;
      }
    }
    return true;
  }

  /// One human-readable line naming every field, the value compared, the
  /// tolerance and the per-measure state. Formatted in the classic locale so
  /// the text does not depend on LC_NUMERIC. Same size contract as
  /// all_satisfied().
  [[nodiscard]] std::string report(
      const std::vector<double>& residual_norms,
      const std::vector<double>& reference_norms) const {
    check_sizes("report", residual_norms, reference_norms);
    if (measures_.empty()) return "(no measures)";
    std::string out;
    for (std::size_t i = 0; i < measures_.size(); ++i) {
      const ConvergenceMeasure& m = measures_[i];
      const double r = residual_norms[i];
      const double ref = reference_norms[i];
      if (i != 0) out += ", ";
      out += m.field;
      out += '[';
      out += to_cstring(m.kind);
      out += "] ";
      out += detail::format_convergence_double(m.compared_value(r, ref));
      out += " vs tol ";
      out += detail::format_convergence_double(m.tolerance);
      out += m.satisfied(r, ref) ? " [ok]" : " [pending]";
    }
    return out;
  }

 private:
  void check_sizes(const char* fn, const std::vector<double>& residual_norms,
                   const std::vector<double>& reference_norms) const {
    if (residual_norms.size() != measures_.size() ||
        reference_norms.size() != measures_.size()) {
      FUSE_THROW(InvalidArgument, "{}", std::string() + std::string{"ConvergenceCriterion::"} + fn + ": expected " +
          std::to_string(measures_.size()) +
          " residual and reference norms, got " +
          std::to_string(residual_norms.size()) + " and " +
          std::to_string(reference_norms.size()));
    }
  }

  std::vector<ConvergenceMeasure> measures_;
};

namespace detail {

/// Validating factory shared by the named constructors in fuse::Converged. The same check
/// runs again in satisfied(), because ConvergenceMeasure is an aggregate and
/// can be brace-initialised past this function.

[[nodiscard]] inline ConvergenceMeasure make_measure(MeasureKind kind,
                                                     double tol,
                                                     std::string field) {
  if (!(tol > 0.0) || !std::isfinite(tol)) {
    FUSE_THROW(InvalidArgument, "{}", std::string() + std::string{"Converged::"} + to_cstring(kind) +
        ": tolerance must be finite and positive, got " +
        format_convergence_double(tol) + " for field '" + field + "'");
  }
  return ConvergenceMeasure{kind, tol, std::move(field)};
}

}  // namespace detail

enum class AccelKind {
  None,
  Constant,
  Aitken,
  Secant,
  Steffensen,
  IQN_ILS,
  IQN_IMVJ,
  /// The native Jacobian-free Newton-Krylov coupler
  /// (`fuse::num::solve()`, fuse/num/newton_krylov.hpp), selected the same
  /// way every quasi-Newton kind above is -- through
  /// `IterationRegionDecl::acceleration.kind` -- even though it replaces
  /// the ENTIRE sweep (Newton owns its own inner Krylov and line-search
  /// loop, where every kind above instead post-processes one Picard sweep
  /// per outer iteration). Choosing it sets
  /// `IterationRegionDecl::requires_residual_capability`/
  /// `requires_linearization_capability`, which `IterationBuilder::
  /// accelerate()`/`::newton()` below set automatically, so a graph author cannot select Newton and forget the
  /// capability a Newton-solved region needs from every member.
  ///
  /// APPENDED AT THE END, not inserted in any more "natural" position:
  /// `fuse::model::yaml_io`'s `kAccelNames` table and
  /// `fuse::descriptor`'s binary encoding both index this enum
  /// positionally, so a reordering would
  /// silently relabel every already-serialized graph's accelerator.
  Newton,
};

/// Which of SNESLineSearchBT/CP/Basic's own strategies the Newton
/// solver's line search uses. Mirrors `fuse::num::LineSearchKind`
/// (fuse/num/line_search.hpp) exactly -- declared again here, rather than
/// reused from there, for the SAME layering reason `AccelKind` itself is
/// declared in this header and not in fuse::num: the model layer must not
/// depend on the numerics layer (this file's own header comment). The
/// runtime wiring translates one into the
/// other at the one call site that constructs a `fuse::num::
/// NewtonKrylovOptions` from a `NewtonConfig`.
enum class LineSearchKind { BT, CP, Basic };

[[nodiscard]] constexpr const char* to_cstring(LineSearchKind k) noexcept {
  switch (k) {
    case LineSearchKind::BT:    return "BT";
    case LineSearchKind::CP:    return "CP";
    case LineSearchKind::Basic: return "Basic";
  }
  return "?";
}

/// Which Eisenstat-Walker forcing-term formula
/// (Eisenstat & Walker, SIAM J. Sci. Comput. 17, 1996) the Newton solver's
/// linear-solve tolerance follows. Mirrors `fuse::num::
/// EisenstatWalkerChoice` for the same reason `LineSearchKind` above does.
enum class EisenstatWalkerChoice { Constant, Choice1, Choice2 };

[[nodiscard]] constexpr const char* to_cstring(EisenstatWalkerChoice c) noexcept {
  switch (c) {
    case EisenstatWalkerChoice::Constant: return "Constant";
    case EisenstatWalkerChoice::Choice1:  return "Choice1";
    case EisenstatWalkerChoice::Choice2:  return "Choice2";
  }
  return "?";
}

/// Which implementation of the
/// Newton seam (docs/dev/newton-krylov.md Sec. 6/Sec. 10) a region's
/// Newton solve actually runs on. Mirrors `fuse::num::NewtonSubstrate`
/// (fuse/num/newton_krylov.hpp) for the SAME layering reason
/// `LineSearchKind`/`EisenstatWalkerChoice` above are declared again here
/// rather than reused from there: the model layer must not depend on the
/// numerics layer. The runtime wiring (`src/runtime/iteration.cpp`)
/// translates one into the other at the one call site that dispatches a
/// region's Newton solve through `fuse::num`'s substrate registry.
enum class NewtonSubstrate {
  /// `fuse::num::solve()` -- the native Jacobian-free Newton-Krylov
  /// coupler (docs/dev/newton-krylov.md Sec. 6-9). Always available: the
  /// registry registers it unconditionally, in every build, regardless
  /// of `FUSE_ENABLE_PETSC`.
  Native,
  /// `fuse::petsc::solve()` -- the PETSc `SNESNEWTONLS` substrate
  /// (docs/dev/newton-krylov.md Sec. 10). Registered only when
  /// `fuse::petsc::install()` has been called (requires
  /// `FUSE_ENABLE_PETSC`); a region selecting this substrate in a build
  /// or a process that never called `install()` refuses at
  /// `Runner::initialize()` with `E-NEWTON-PETSC-UNAVAILABLE`, naming the
  /// region.
  Petsc,
};

[[nodiscard]] constexpr const char* to_cstring(NewtonSubstrate s) noexcept {
  switch (s) {
    case NewtonSubstrate::Native: return "Native";
    case NewtonSubstrate::Petsc:  return "Petsc";
  }
  return "?";
}

/// Which norm Newton's own residual norm,
/// Eisenstat-Walker forcing, line-search merit and stopping test (atol/
/// rtol/stol/divergence_tolerance, `NewtonConfig` below) are measured in,
/// over the region's stacked interface vector -- a vector whose blocks, in
/// general, have different units, different lengths and sit on entities of
/// different measure (docs/user/convergence.md's own account of the
/// defects a PLAIN Euclidean norm over such a vector has, written for
/// Picard's own stopping test and unchanged by anything Newton does).
/// Opt-in: the default is `Plain`.
enum class NewtonNorm {
  /// `sqrt(sum F_i^2)` over the stacked vector exactly as the default Newton
  /// region computes it -- dimensionless
  /// by convention, carrying every defect docs/user/convergence.md
  /// attributes to the plain norm (mesh-resolution dependence, cell-size-
  /// variation dependence, unit confusion between blocks).
  Plain,
  /// Each entry of the stacked vector is scaled by a fixed diagonal weight
  /// before Newton's own norm/forcing/line-search/stopping test ever see
  /// it -- `src/runtime/iteration.cpp`'s own `run_region_newton()`/
  /// `run_region_newton_window()` build this diagonal ONCE per solve and
  /// pass the SUBSTRATE (native or PETSc) a residual function returning
  /// `D * F(x)` rather than `F(x)` itself; the substrate itself needs no
  /// change; it never learns the residual was scaled. See docs/dev/
  /// newton-krylov.md's own new section for the weight formula and the
  /// preconditioner composition this requires.
  MeasureWeighted,
};

[[nodiscard]] constexpr const char* to_cstring(NewtonNorm n) noexcept {
  switch (n) {
    case NewtonNorm::Plain:           return "Plain";
    case NewtonNorm::MeasureWeighted: return "MeasureWeighted";
  }
  return "?";
}

/// How `F(x) = x - G(x)` itself is
/// evaluated for an ordinary (non-window) Newton region. `fuse::
/// ImplicitComponent::evaluate_residual()` (fuse/runtime/component.hpp) is
/// part of the capability seam, but by default a Newton region honours it
/// only as a CAPABILITY bit (`kCapabilityResidual`) a member must declare
/// -- `G(x)` itself is obtained the Picard way, by delivering `x`, calling
/// `advance()` under a checkpoint/restore bracket, and reading back what
/// the compiled dataflow produced (`Runner::Impl::evaluate_region_
/// residual()`, src/runtime/fixed_point_residual.cpp). Opt-in: the default
/// is `Advance`.
enum class NewtonResidualPath {
  /// `G(x)` by one `advance()` call per checkpointed member, under
  /// save_state()/restore_state() -- the default path.
  Advance,
  /// `G(x)` by calling `ImplicitComponent::evaluate_residual()` directly
  /// on every member that provides a block of this region, in place of
  /// `advance()`, with no checkpoint and no restore: `evaluate_residual()`'s
  /// own contract already guarantees it leaves the component bit-identical
  /// to how it found it, so there is nothing to roll back. The SAME
  /// delivery chain (Transport/Remap/Constrain/Epoch) still runs, carrying
  /// each provider's own `residual_out` downstream to the next block's
  /// consumer, exactly as it carries `advance()`'s own output today.
  /// Ordinary (non-window) regions only -- a window-scoped region
  /// selecting this is refused at setup (`E-NEWTON-DIRECT-WINDOW`,
  /// docs/dev/newton-krylov.md's own new section explains why a window
  /// sweep's coroutine-resident state makes this unsound there). Requires
  /// every member providing a block to carry `kCapabilityResidual`
  /// (`E-NEWTON-CAPABILITY`, already enforced for every Newton region
  /// regardless of this field).
  Direct,
};

[[nodiscard]] constexpr const char* to_cstring(NewtonResidualPath p) noexcept {
  switch (p) {
    case NewtonResidualPath::Advance: return "Advance";
    case NewtonResidualPath::Direct:  return "Direct";
  }
  return "?";
}

/// The interval an exchanged quantity is meant to stay in: a concentration in
/// [0, inf), a saturation or a fraction in [0, 1]. Declared per field on an
/// iteration region (`IterationRegionDecl::bounds`).
///
/// An accelerator extrapolates, so the iterate it hands back can leave an
/// interval that everything the components returned respects, and a component
/// that takes a square root or a logarithm of its input then fails on a value
/// no component produced. With bounds declared, FUSE clips each entry of the
/// accelerated iterate to `[lower, upper]` WIDENED to the values that entry
/// has taken in this window's sweeps.
///
/// Widened, so that the declaration cannot move the answer: when a component
/// itself returns a value outside `[lower, upper]`, the fixed point can lie
/// outside too, and a clip to the declared interval alone would hold the
/// iterate away from it. FUSE therefore never adds a violation of its own and
/// never hides one of the components'.
///
/// Only iterates are clipped. What the components return is delivered,
/// measured and, at convergence, left as it is.
struct FieldBounds {
  std::string field;  ///< a channel of the region, or its source or target field
  double lower = -std::numeric_limits<double>::infinity();
  double upper = std::numeric_limits<double>::infinity();
};

/// How the seed `x_0` an iteration region's own fixed-point / Newton solve
/// starts from is obtained -- declared on `IterationRegionDecl` itself
/// (fuse/model/coupling_graph.hpp), independently of `NewtonResidualPath`
/// above and of which nonlinear method the region selects. docs/dev/
/// newton-krylov.md Sec. 12.5 records "the rollback restriction's own
/// scope" as an OPEN QUESTION -- lifting E-ITER-NOROLLBACK for
/// NewtonResidualPath::Direct "means teaching [step_period()'s] generic
/// tick itself to skip the rollback bracket for a region whose OWN
/// residual path never needs to undo it", left unattempted there. This
/// enum, and the predictor-vs-residual-path derivation built on it, is
/// this track's own answer to that open question, not something Sec. 12.5
/// itself specifies: the owner's stated position is that the nonlinear
/// method must not impose how temporal coupling is done, so the choice of
/// predictor is kept out of `NewtonResidualPath` and out of
/// `NewtonConfig` entirely.
///
/// IMPLEMENTED ONLY FOR AN ORDINARY (non-window) NEWTON-ACCELERATED
/// region today. A Picard (or other-accelerator) sweep always re-advances
/// every checkpointed member every sweep regardless of what seeded the
/// first one, so there is no rollback relief to gain by skipping the
/// generic first tick there, and the seeding plumbing below (`resolve_
/// regions()`, src/runtime/iteration.cpp) is not wired for it; a region
/// whose own `acceleration.kind != AccelKind::Newton` declaring anything
/// but `AdvanceOnce` is refused at setup with `E-ITER-PREDICTOR-
/// UNSUPPORTED`. A window-scoped region keeps its own, separate predictor
/// (`CouplingWindowScope`'s own lagged-import/extrapolation machinery,
/// `window_coupler.hpp`), untouched by this field.
enum class IterationPredictor {
  /// Advance every checkpointed member once, under save_state()/
  /// restore_state(), before the region's own solve begins -- step_
  /// period()'s own generic first tick (runner.cpp), unchanged -- and
  /// seed `x_0` from what that advance delivered. The default.
  AdvanceOnce,
  /// Seed `x_0` from the interface value the PREVIOUS period left
  /// behind: the generic first tick is skipped entirely for this
  /// region's own members (`Runner::Impl::skip_generic_tick`,
  /// runner_impl.hpp), so whatever each member's registered Provides
  /// storage already held -- the value its last REAL advance (the
  /// previous period's own committing sweep) produced -- is what the
  /// solve starts from. Zeroth-order in time. Combined with
  /// `NewtonResidualPath::Direct`, no member of the region needs
  /// `kCapabilityRollback` at all -- this is this track's own resolution
  /// of the open question docs/dev/newton-krylov.md Sec. 12.5 records
  /// (see this enum's own top comment): nothing ever advances the member
  /// except the one committing evaluation, at the converged iterate,
  /// once per period.
  PreviousWindowValue,
  /// Seed `x_0` by polynomial extrapolation of this region's own past
  /// converged period values (`fuse::extrapolate_boundary_value()`,
  /// fuse/runtime/window_coupler.hpp -- the SAME fit a coupling window's
  /// own boundary predictor uses), of degree `predictor_extrapolation_
  /// order` (`IterationRegionDecl::predictor_extrapolation_order`,
  /// reduced to however many points are actually on record yet, exactly
  /// like that function's own reduction). The generic first tick is
  /// skipped, for the identical reason `PreviousWindowValue` skips it.
  Extrapolate,
};

[[nodiscard]] constexpr const char* to_cstring(IterationPredictor p) noexcept {
  switch (p) {
    case IterationPredictor::AdvanceOnce:         return "AdvanceOnce";
    case IterationPredictor::PreviousWindowValue: return "PreviousWindowValue";
    case IterationPredictor::Extrapolate:         return "Extrapolate";
  }
  return "?";
}

/// WHAT is asked of the Newton solver, named the same way
/// `AccelConfig` already does for the quasi-Newton ladder -- every numeric
/// default here is SNES's own default for the matching option
/// (`docs/dev/newton-krylov.md`'s own table names each one): SNES's own
/// forcing term clamps only at `eta_max`, never below (it can reach an
/// exact linear solve), so `eta_min`'s default is `0.0`, what makes that
/// default actually BE SNES's own -- the option itself still exists for a
/// caller who wants a nonzero floor ("a cap eta_max = 0.9 and floor"),
/// without presenting it as something SNES does by default.
/// Read only when `IterationRegionDecl::acceleration.kind ==
/// AccelKind::Newton`; otherwise ignored, the same "declaration carries it,
/// nothing acts on it until selected" convention `window_scope` already
/// uses.
struct NewtonConfig {
  LineSearchKind line_search_kind = LineSearchKind::BT;
  EisenstatWalkerChoice forcing_choice = EisenstatWalkerChoice::Choice2;

  /// Eisenstat-Walker's own tuning constants (`fuse::num::
  /// EisenstatWalkerOptions`'s identically named fields carry the full
  /// citation and the over-solving-safeguard rationale).
  double forcing_gamma = 0.9;
  double forcing_alpha = 2.0;
  double eta_initial = 0.3;
  double eta_max = 0.9;
  double eta_min = 0.0;
  double forcing_safeguard_threshold = 0.1;
  double forcing_eta_constant = 0.1;

  double atol = 1e-50;
  double rtol = 1e-8;
  double stol = 1e-8;
  double divergence_tolerance = 1e4;
  int    max_nonlinear_iterations = 50;
  std::size_t max_function_evaluations = 10000;

  /// Line search's own tuning constants (`fuse::num::LineSearchOptions`'s
  /// identically named fields). Read only for the `line_search_kind` they
  /// apply to -- `armijo_alpha`/`lambda_min`/`max_backtracks` for BT,
  /// `secant_tol`/`max_secant_steps` for CP, `damping` for Basic.
  double armijo_alpha = 1e-4;
  double lambda_min = 1e-12;
  int    max_backtracks = 40;
  double secant_tol = 1e-10;
  int    max_secant_steps = 40;
  double damping = 1.0;

  /// GMRES(m)'s own restart and iteration budget.
  int gmres_restart = 30;
  std::size_t gmres_max_iterations = 1000;

  /// Rebuild the preconditioner every this-many Newton steps (and always
  /// before the first) -- SNES's own `-snes_lag_jacobian`.
  int preconditioner_lag = 1;

  /// Whether this region's Newton solve wants each member's own
  /// physics-based block-Jacobi preconditioner (`fuse::num::
  /// BlockJacobiPreconditioner`, composing every member's
  /// `LinearizationToken::apply_preconditioner`) rather than the
  /// identity. `true` here is what `IterationBuilder::newton()` reads to
  /// additionally set `requires_linearization_capability` -- a component
  /// cannot supply a preconditioner block without first being asked to
  /// linearise, so asking for one without the capability bit would be a
  /// silent fallback to the identity rather than the physics-based
  /// preconditioner the author actually requested.
  bool use_block_jacobi_preconditioner = false;

  /// Which Newton substrate
  /// (`fuse::num::newton_substrate()`'s registry) this region's solve
  /// actually dispatches to -- `Native` by default (the library's own
  /// JFNK coupler). APPENDED LAST, the descriptor's own
  /// append-only convention (descriptor.hpp's kGraphVersion history, v13):
  /// a new field is added at the struct's own declared END, never
  /// inserted between existing ones, so every earlier field keeps its
  /// wire offset.
  NewtonSubstrate substrate = NewtonSubstrate::Native;

  /// Which norm Newton's own residual
  /// norm, forcing, line search and stopping test are measured in --
  /// `Plain` by default. APPENDED LAST, after
  /// `substrate` (descriptor.hpp's kGraphVersion history, v14): the
  /// struct's own declared END, never inserted between existing fields.
  NewtonNorm norm = NewtonNorm::Plain;

  /// How `F(x) = x - G(x)` is evaluated
  /// for an ordinary (non-window) region -- `Advance` by default. APPENDED LAST (descriptor
  /// v14), after `norm`.
  NewtonResidualPath residual_path = NewtonResidualPath::Advance;
};

/// How a component's own sub-stepping relates to a
/// coupling window's end (`CouplingWindowScope`, fuse/schedule/window.hpp).
/// Chosen per component, never per region -- a mixed pair is the point.
enum class DtPolicy {
  /// The component keeps its own dt. A substep that would cross the window
  /// end is taken in full anyway (the straddling step): the part of it
  /// beyond the window end is advanced against the partner's trajectory
  /// EXTRAPOLATED past the window end (order >= 2, `WindowCoupler`'s
  /// `extrapolate_boundary_value`), and the whole substep is provisional --
  /// it is rolled back to its own start and recomputed with the partner's
  /// now-converged data as the FIRST act of the next window.
  Fixed,
  /// The component may shorten its own last substep in the window so that it
  /// lands exactly on the window end (preCICE's waveform-iteration
  /// convention). No straddling step and no extrapolation are ever needed
  /// for this component.
  Adjustable,
};

[[nodiscard]] constexpr const char* to_cstring(DtPolicy p) noexcept {
  switch (p) {
    case DtPolicy::Fixed:      return "Fixed";
    case DtPolicy::Adjustable: return "Adjustable";
  }
  return "?";
}

/// Which classical waveform-relaxation scheme a
/// coupling window's own sweep loop runs (Gander & Vandewalle, "Analysis of
/// the parareal time-parallel time-integration method", SIAM J. Sci.
/// Comput. 29(2), 2007, and the earlier waveform-relaxation literature it
/// surveys -- these two names are exactly the classical Jacobi and
/// Gauss-Seidel iterations applied to the window's own coupled fixed-point
/// map, not FUSE-specific terms). Chosen per REGION (`CouplingWindowScope`
/// carries it, not per-channel): every member of one window sweeps under
/// the SAME scheme.
enum class WaveformIteration {
  /// Every field transfer inside the window's own group is loop-carried,
  /// whatever `Channel::lag` the user wrote: every member reads every
  /// partner's PREVIOUS iterate for the whole sweep, exactly as
  /// `WindowCoupler::sweep_window()` does today (its own `delivered`
  /// waveforms are rebuilt only BETWEEN sweeps, from the just-accelerated
  /// iterate, never mid-sweep). The default: it needs no `.lag()` at all to
  /// be schedulable, since neither direction's own field transfer is ever
  /// required to have run earlier in the SAME sweep.
  Jacobi,
  /// Exactly the field transfers the user declared `.lag(...)` on are
  /// loop-carried; every other direction is unlagged and must be delivered
  /// by an EARLIER instruction in the same sweep, same as an ordinary
  /// (non-window) implicit coupling group today. A two-way window with no
  /// lagged transfer at all is refused: with neither direction cut, the
  /// group closes an unbroken cycle with nothing to break it, exactly as
  /// an ordinary iteration region with no lag does today.
  GaussSeidel,
};

[[nodiscard]] constexpr const char* to_cstring(WaveformIteration w) noexcept {
  switch (w) {
    case WaveformIteration::Jacobi:      return "Jacobi";
    case WaveformIteration::GaussSeidel: return "GaussSeidel";
  }
  return "?";
}

/// One member's declared role inside a coupling window
/// (`CouplingWindowScope::policies`).
struct WindowMemberPolicy {
  std::string component;  ///< must name a `ComponentDecl` in the graph
  DtPolicy    policy = DtPolicy::Adjustable;
};

/// The opt-in payload that turns
/// a multi-clock `IterationRegionDecl` into a coupling window instead of the
/// contiguous single-clock loop `schedule()` otherwise requires
/// (`E-SCHED-REGION`; see `fuse::validate_coupling_window`,
/// `fuse/schedule/window.hpp`).
///
/// LIVES HERE, NOT IN `fuse/schedule/window.hpp`. It is a member of
/// `IterationRegionDecl` (`fuse/model/coupling_graph.hpp`), and
/// `coupling_graph.hpp` already includes this header for `DtPolicy` and
/// `ConvergenceCriterion` -- putting the type in `schedule/window.hpp`
/// instead, which itself includes `coupling_graph.hpp` for `CouplingGraph`,
/// would be a circular include. `fuse/schedule/window.hpp`'s free functions
/// (`window_length`, `window_region_members`, `validate_coupling_window`)
/// consume this type; they do not define it.
struct CouplingWindowScope {
  std::optional<std::string> window_component;
  std::optional<Rational>    explicit_interval;

  /// Every component that owns either end of one of the region's channels
  /// must appear here exactly once. `validate_coupling_window()` checks
  /// this; nothing here does, so an incomplete scope can be built
  /// incrementally with `.policies.push_back(...)` before validation.
  std::vector<WindowMemberPolicy> policies;

  /// Order of the temporal interpolant/extrapolant at the window boundary
  /// (`WindowCoupler`'s Waveform basis and its extrapolation degree). Must
  /// be >= 2 (interpolation and extrapolation are at least second order);
  /// `Adjustable`/`Fixed` do not change this floor.
  int order = 2;

  /// Which classical waveform-relaxation scheme this
  /// window's own sweep loop runs. Defaults to `WaveformIteration::Jacobi`
  /// -- the scheme `WindowCoupler` implements, and the one
  /// that needs no `.lag()` declaration at all to be schedulable.
  WaveformIteration iteration = WaveformIteration::Jacobi;

  [[nodiscard]] std::optional<DtPolicy> policy_for(
      std::string_view component) const {
    for (const WindowMemberPolicy& p : policies) {
      if (p.component == component) return p.policy;
    }
    return std::nullopt;
  }
};

/// Column filters for the quasi-Newton least squares, as defined by preCICE
/// and by Davis, Schulte & Uekermann, Math. Comput. Appl. 27(3):40 (2022).
/// With |R_jj| the length of the part of column j that the newer columns do
/// not already explain, and `limit` = AccelConfig::limit:
///   None  keep every column.
///   QR1   drop column j if |R_jj| < limit * ||V||_F. One threshold for the
///         whole matrix, so it wants a much smaller limit than QR2 (preCICE
///         suggests 1e-5..1e-6). It can drop every column, including the
///         newest.
///   QR2   drop column j if |R_jj| < limit * ||v_j||. A per-column threshold on
///         the fraction of the column that is new, invariant under rescaling
///         V. The newest column is always kept, so a non-empty history stays
///         non-empty.
///   QR3   the same retained column set as QR2. In preCICE, QR3 is a cost
///         optimisation that skips QR2's en-bloc refactorisation when a cheap
///         test on the incrementally maintained QR says nothing would be
///         dropped; this implementation keeps no factorisation between calls,
///         so the test and the filter read the same matrix and the outcomes
///         coincide exactly. See `fuse::detail::filter_qn_columns`.
/// See `AccelConfig::filter` and the seam documented there.
enum class FilterKind { None, QR1, QR2, QR3 };

[[nodiscard]] const char* to_cstring(AccelKind k) noexcept;
[[nodiscard]] const char* to_cstring(FilterKind f) noexcept;

struct AccelConfig {
  AccelKind kind = AccelKind::Constant;

  /// Relaxation factor used whenever no usable history exists -- iteration 0
  /// of a window for every method, and any later iteration whose secant
  /// information is degenerate. Must be finite and non-zero.
  double initial_relaxation = 0.1;

  /// Fixed factor for AccelKind::Constant. Must be finite and non-zero.
  double omega = 0.5;

  /// Maximum number of secant column pairs retained within one window. It
  /// also caps the number of past windows IQN_IMVJ chains, at
  /// min(reuse, Accelerator::kMaxJacobianBlocks). Must be in
  /// [1, Accelerator::kMaxReuse]. AccelKind::Secant ignores it and always
  /// keeps exactly one pair.
  ///
  /// MEASURED: raising this above 8 is a NO-OP whenever a filter is active.
  /// The Dirichlet-Neumann demo ran reuse = 8/16/24/32 with QR1 and with
  /// QR2 and got byte-identical sweep counts in every case -- the filter drops
  /// columns long before the history cap binds. Tune `filter`/`limit` first;
  /// `reuse` only bites with FilterKind::None.
  int reuse = 8;

  /// Column filter applied before the least-squares solve.
  ///
  /// `fuse::detail::filter_qn_columns` in src/num/accel_quasi_newton.cpp is the
  /// single point where a filter drops columns, and the definitions and their
  /// sources are documented there. Dropped columns are removed from the stored
  /// history for good, not merely skipped for one solve, so `columns()` reports
  /// what survived.
  ///
  /// A filter is NOT the mechanism that keeps the solve stable: rank deficiency
  /// is handled unconditionally by the rank-revealing pivoted QR in the solver,
  /// which truncates at a machine-precision threshold regardless of this
  /// setting. A filter can only make the retained set smaller than what that
  /// truncation would already accept.
  ///
  /// Filtering is not free on well-conditioned problems: it discards secant
  /// information that a clean least-squares fit could still have used. THE
  /// DEFAULT IS PRECICE'S AND IS TUNED FOR ILL-CONDITIONED FSI. Two independent
  /// measurements in this tree say what it costs when the problem is not:
  ///   * Accelerator.LadderIsMonotoneOnADenseLinearProblem, an exactly-linear
  ///     5-dof problem: IQN_ILS and IQN_IMVJ each take 7 iterations at the
  ///     default and 6 with FilterKind::None. The oldest column's orthogonal
  ///     fraction crosses the 1e-2 limit at iteration 4 and is dropped -- but
  ///     on an exactly-linear problem that 0.18% IS the last missing
  ///     direction, so the exact rank-5 fit lands one iteration later. The
  ///     test pins the count and explains the mechanism.
  ///   * examples/dn_heat, 32 interface stations x 4 conductivity strips over
  ///     20 periods: **211 sweeps unfiltered, 4233 with the default -- a factor
  ///     of 20 -- and one window reaches max_iterations without converging.**
  ///     QR1 at the same limit is worse still (6638-10935 sweeps).
  ///
  /// The default is left at preCICE's, because that is the reference
  /// implementation and diverging from it silently would be its own trap. But
  /// if your problem is well conditioned, FilterKind::None is very likely the
  /// right choice, and a window that will not converge under the default is a
  /// reason to try it before suspecting the accelerator.
  FilterKind filter = FilterKind::QR2;

  /// Threshold consumed by the filter, in the units each filter defines (see
  /// FilterKind). Validated here as finite and in [0, 1); 0 disables the filter
  /// exactly as FilterKind::None does. 1e-2 is preCICE's default for the
  /// relative filters QR2 and QR3; QR1 wants something nearer 1e-5.
  double limit = 1e-2;

  /// Scale each field block of the residual by the reciprocal of its own
  /// 2-norm before the least-squares solve, so a large-magnitude field cannot
  /// dominate the fit. Requires set_field_partition() to have any effect, for
  /// two separate reasons:
  ///   * the default partition is *empty*, not one block. `field_weights`
  ///     returns exactly 1.0 for every entry in that case and no reciprocal
  ///     norm is ever formed, so the solve sees the unscaled system;
  ///   * with an explicit single block (`set_field_partition({0})`) a scalar
  ///     1/||r|| really is formed and applied, but it multiplies both the
  ///     matrix and the right-hand side, so it leaves the least-squares
  ///     minimiser unchanged.
  /// Only a partition with two or more blocks changes the answer.
  bool scale_fields = true;
};

/// Spec Section 5.3. Stateful across the iterations of a window; `reset()` marks a
/// window boundary.

namespace Converged {

[[nodiscard]] inline ConvergenceMeasure Relative(double tol,
                                                 std::string field) {
  return detail::make_measure(MeasureKind::Relative, tol, std::move(field));
}
[[nodiscard]] inline ConvergenceMeasure Absolute(double tol,
                                                 std::string field) {
  return detail::make_measure(MeasureKind::Absolute, tol, std::move(field));
}
[[nodiscard]] inline ConvergenceMeasure AbsoluteOrRelative(double tol,
                                                           std::string field) {
  return detail::make_measure(MeasureKind::AbsoluteOrRelative, tol,
                              std::move(field));
}
[[nodiscard]] inline ConvergenceMeasure ResidualRelative(double tol,
                                                         std::string field) {
  return detail::make_measure(MeasureKind::ResidualRelative, tol,
                              std::move(field));
}

}  // namespace Converged

[[nodiscard]] inline ConvergenceCriterion operator&(ConvergenceMeasure a,
                                                    ConvergenceMeasure b) {
  ConvergenceCriterion c;
  c.add(std::move(a));
  c.add(std::move(b));
  return c;
}

[[nodiscard]] inline ConvergenceCriterion operator&(ConvergenceCriterion c,
                                                    ConvergenceMeasure m) {
  c.add(std::move(m));
  return c;
}


}  // namespace fuse
