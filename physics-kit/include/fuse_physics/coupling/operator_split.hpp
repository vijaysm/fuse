// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// A dedicated two-participant operator-splitting driver for exactly the
/// pair a Gray-Scott system is (one U species, one V species), replacing
/// upstream/karma's own two-component operator-split graph
/// (include/coupling/karma_operator_split_graph.h,
/// OperatorSplitGraphSpec/compile_operator_split_graph/
/// KARMACouplingScheduler) and its fixed-point precursor
/// (KARMACouplingScheduler::advance_fixed_point) -- see
/// docs/dev/physics-kit.md's own "S8.2" section for the retirement this
/// file completes. KARMA's own user guide (docs/user-guide/
/// gray-scott-coupler.md) states the SAME scope limit this file keeps:
/// "the native fixed-point path is limited to the scheduler's two
/// reciprocal components...and does not claim general graph fixed-point
/// support" -- a general N-participant operator-split scheduler is NOT
/// built here, deliberately, for the identical reason upstream's own
/// was not one.
///
/// SplitScheme::Lie: one macro-step [t_begin, t_end) is A advanced over
/// the WHOLE interval with B frozen at its own last committed value, then
/// B advanced over the WHOLE interval with A frozen at its NEW value --
/// first-order accurate in the macro step (the two operators do not
/// commute, and Lie splitting carries an O(macro_step) error from that
/// alone).
///
/// SplitScheme::Strang: A advanced over the FIRST HALF, then B advanced
/// over the WHOLE interval (with A frozen at its half-step value), then A
/// advanced again over the SECOND HALF (with B frozen at its new,
/// whole-interval value) -- the symmetric (Strang 1968) composition,
/// second-order accurate in the macro step.
///
/// Each half's own `advance_step()` is one crank_nicolson_step() of ITS
/// OWN system (crank_nicolson_step.hpp), so the scheme above composes two
/// already second-order-in-time sub-integrators; the ORDER this driver
/// measures (gray_scott_operator_split_test.cpp) is the SPLITTING error,
/// which dominates the per-substep temporal error at the macro steps a
/// convergence study actually uses (both are second order here only
/// because crank_nicolson_step is itself; a first-order sub-integrator
/// under Strang splitting would still show Strang's own second order
/// until the sub-integrator's own error caught up, exactly KARMA's own
/// test comment: "isolating schedule order from multimesh projection
/// error").

#include "fuse/base/result.hpp"
#include "fuse_physics/coupling/gray_scott_species.hpp"

namespace fuse::physics::fe {

enum class SplitScheme { Lie, Strang };

/// Advances `u` and `v` across `[t_begin, t_end)` by exactly one macro-step
/// of `scheme`, exchanging each species' representative_state() with its
/// partner's set_coupled() between sub-steps (this file's own header
/// comment). Refuses whatever the underlying advance_step() calls refuse
/// (E-PHYSICS-CN-*), leaving both systems at whatever their last attempted
/// sub-step produced -- the same "no retry, no silent partial state"
/// contract crank_nicolson_step() itself states. On success, returns the
/// SUM of every sub-step's own CrankNicolsonStepResult::newton_iterations
/// (2 sub-steps for Lie, 3 for Strang) -- the "iteration counts" half of
/// the S8.2 KARMA baseline this function reproduces.
[[nodiscard]] Result<int> advance_operator_split(SplitScheme scheme, GrayScottSpeciesSystem& u,
                                                 GrayScottSpeciesSystem& v, double t_begin,
                                                 double t_end);

}  // namespace fuse::physics::fe
