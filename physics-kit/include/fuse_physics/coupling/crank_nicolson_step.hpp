// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// One trapezoidal-rule (Crank-Nicolson, theta = 1/2) time step of the
/// semi-discrete system a fuse_physics::fe::DiffusionReactionSystem exposes
/// through its own rhs()/mass() entry points (diffusion_reaction_system.hpp):
///
///   sum_j M_ij u'_j = f_i(t, u)   for a free row i,
///   u'_i = g'_i(t)                for a Dirichlet row i,
///
/// where M is mass() and f is rhs(). The trapezoidal rule applied to that
/// ODE, over one interval [t_old, t_new] of length h = t_new - t_old, is
///
///   M (u_new - u_old) / h = 0.5 * (f(t_old, u_old) + f(t_new, u_new))
///
/// for EVERY row, free or Dirichlet alike: rhs()/mass()'s own Dirichlet-row
/// convention (mass row = identity, rhs row = the boundary rate g'(t)) makes
/// the same formula integrate u'_i = g'_i(t) on those rows too, to second
/// order, by construction (diffusion_reaction_system.hpp's own "TRANSIENT
/// DIRICHLET ROWS ARE DIFFERENTIATED" section).
///
/// This is the SAME discretisation KARMA's own
/// assemble_transient_reaction_diffusion (upstream/karma's
/// transient_reaction_diffusion_assembly.C) applies element by element:
/// residual_i = phi_i*(right-left)/h + diffusion*average(gradients)/2 -
/// phi_i*average(reactions)/2, which is this formula's own element-level
/// form for diffusion_u*Laplacian(u) + reaction(u). A caller whose
/// DiffusionReactionCoefficients and ForcingTerm replicate KARMA's own
/// problem data therefore reproduces KARMA's own one-step update to
/// round-off, not merely to the same order -- see gray_scott_species.hpp,
/// which is built on this function for exactly that reason.
///
/// SCOPE: single-rank only, inherited directly from rhs()/mass() themselves
/// (E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED on a DofMap spanning more than one
/// rank, docs/dev/physics-kit.md's own "Known limits"); this function adds
/// no multi-rank path of its own. The STEADY entry points
/// (assemble_residual/assemble_approximate_jacobian) run on any rank count;
/// diffusion_reaction_steady_component.hpp uses those instead for its own
/// multi-rank row.
///
/// The nonlinear solve is a small DENSE Newton iteration with a forward-
/// differenced Jacobian (the problem size this function is built for --
/// one coupling participant's own interior dofs, typically tens to a few
/// hundred -- makes an O(n^3) dense factorization negligible next to the
/// residual evaluation itself, and keeps this function independent of
/// fuse::num::solve's own DistVector/MPI machinery, which rhs()/mass()
/// do not speak). A caller needing a distributed transient solve has no
/// entry point here or in DiffusionReactionSystem itself; see the "Known
/// limits" section above.

#include <cstddef>
#include <vector>

#include "fuse/base/result.hpp"
#include "fuse_physics/fe/diffusion_reaction_system.hpp"

namespace fuse::physics::fe {

struct CrankNicolsonOptions {
  double atol = 1e-10;        ///< ||residual||_inf absolute tolerance
  double rtol = 1e-9;         ///< ||residual||_inf relative to the initial residual
  int max_newton_iterations = 50;
  /// Forward-difference step as a fraction of max(1, |u_k|); independent of
  /// the Newton tolerances above, picked once at sqrt(unit roundoff): with a
  /// forward difference (f(u+h)-f(u))/h, truncation error scales with h while
  /// cancellation error in the subtraction scales with (unit roundoff)/h, and
  /// sqrt(unit roundoff) is the step size that balances the two.
  double relative_difference_step = 1.4901161193847656e-08;  // sqrt(2^-52)
};

struct CrankNicolsonStepResult {
  int newton_iterations = 0;
  double initial_residual_norm = 0.0;
  double final_residual_norm = 0.0;
};

/// Advances `u` (sized dof_map().n_dofs(), the SAME convention rhs()/mass()
/// use) in place from `t_old` to `t_new` by one trapezoidal step. `u` is
/// the initial Newton guess on entry (the caller's own choice; `u_old`
/// itself is the ordinary one) and the converged new state on a successful
/// return. `u_old` is read only, never aliased to `u` by the caller (the
/// function copies what it needs from `u_old` before `u` is overwritten, so
/// passing the same vector for both is not refused, but is still not a
/// supported call shape its own tests exercise). Refuses E-PHYSICS-CN-SIZE
/// if `u`/`u_old` are not sized dof_map().n_dofs(), E-PHYSICS-CN-INTERVAL if
/// `t_new <= t_old`, and E-PHYSICS-CN-DIVERGED if the dense Newton iteration
/// does not reach `options.atol`/`options.rtol` within
/// `options.max_newton_iterations` (the last iterate is left in `u`
/// regardless, the same "never a mid-step partial value" contract
/// fuse::num::solve's own header comment states for its own x).
[[nodiscard]] Result<CrankNicolsonStepResult> crank_nicolson_step(
    const DiffusionReactionSystem& system, double t_old, double t_new,
    const std::vector<double>& u_old, std::vector<double>& u,
    const CrankNicolsonOptions& options = {});

}  // namespace fuse::physics::fe
