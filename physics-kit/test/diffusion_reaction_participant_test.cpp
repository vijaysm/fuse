// SPDX-License-Identifier: BSD-3-Clause
// physics.diffusion_reaction_participant -- the single-rank mechanics of
// fuse_physics::fe::DiffusionReactionParticipant
// (coupling/diffusion_reaction_participant.hpp), the
// fuse::Component/fuse::ImplicitComponent adapter docs/dev/physics-kit.md's
// own "Known limits" names as missing: Component::advance() (one
// crank_nicolson_step() of a Robin-coupled DiffusionReactionSystem),
// save_state()/restore_state() rollback, and
// ImplicitComponent::evaluate_residual()'s own purity contract (same
// inputs give the same output, never mutating what advance() would).

#include <gtest/gtest.h>

#include <cmath>
#include <span>

#include "fuse/base/rational.hpp"
#include "fuse_physics/coupling/diffusion_reaction_participant.hpp"

namespace {

using fuse::Rational;
using fuse::StepContext;
using fuse::physics::fe::BoundaryId;
using fuse::physics::fe::DiffusionReactionParticipant;
using fuse::physics::fe::DiffusionReactionParticipantConfig;

DiffusionReactionParticipantConfig default_config() {
  DiffusionReactionParticipantConfig cfg;
  cfg.elements_per_axis = 3;
  cfg.diffusion = 1.0;
  cfg.reaction_rate = 0.0;
  cfg.coupling_boundary = BoundaryId::XMax;
  cfg.robin_coefficient = 2.0;
  cfg.dirichlet_value = 0.5;
  return cfg;
}

StepContext ctx_over(double t_begin, double t_end) {
  StepContext ctx;
  ctx.t_begin = Rational{static_cast<std::int64_t>(t_begin * 1'000'000), 1'000'000};
  ctx.t_end = Rational{static_cast<std::int64_t>(t_end * 1'000'000), 1'000'000};
  ctx.step = 0;
  ctx.iteration = 0;
  return ctx;
}

TEST(DiffusionReactionParticipantTest, AdvanceMovesTheMeanTowardTheCoupledReference) {
  DiffusionReactionParticipant participant("left", default_config());
  participant.set_coupled(2.0);  // the partner's trace, well above dirichlet_value
  const double mean0 = participant.mean_state();
  const auto r1 = participant.advance(ctx_over(0.0, 0.1));
  ASSERT_TRUE(r1.ok()) << r1.error().message;
  const double mean1 = participant.mean_state();
  // A Robin reference above the Dirichlet value, with every other face
  // fixed at dirichlet_value, pulls the domain mean strictly upward from
  // its initial uniform state.
  EXPECT_GT(mean1, mean0);

  const auto r2 = participant.advance(ctx_over(0.1, 0.2));
  ASSERT_TRUE(r2.ok()) << r2.error().message;
  // Not necessarily monotone step over step: Crank-Nicolson is A-stable but
  // not L-stable, so a step large relative to the mesh's own diffusion
  // time scale (h^2/diffusion) can show a small, bounded, non-monotone
  // correction on the way to the Robin equilibrium rather than a strictly
  // increasing approach -- the invariant that DOES hold is progress
  // relative to the ORIGINAL state, not step-over-step monotonicity.
  EXPECT_GT(participant.mean_state(), mean0);
}

TEST(DiffusionReactionParticipantTest, SaveStateRestoreStateRoundTripsExactly) {
  DiffusionReactionParticipant participant("left", default_config());
  participant.set_coupled(1.5);
  ASSERT_TRUE(participant.advance(ctx_over(0.0, 0.05)).ok());
  ASSERT_TRUE(participant.save_state().ok());
  const std::vector<double> checkpoint = participant.state();

  ASSERT_TRUE(participant.advance(ctx_over(0.05, 0.15)).ok());
  EXPECT_NE(participant.state(), checkpoint);

  ASSERT_TRUE(participant.restore_state().ok());
  EXPECT_EQ(participant.state(), checkpoint);
}

TEST(DiffusionReactionParticipantTest, RestoreWithoutSaveRefuses) {
  DiffusionReactionParticipant participant("left", default_config());
  const auto r = participant.restore_state();
  EXPECT_FALSE(r.ok());
  EXPECT_EQ(r.error().code, "E-PHYSICS-PARTICIPANT-NO-CHECKPOINT");
}

// evaluate_residual()'s own purity contract (component.hpp): calling it
// must not mutate anything save_state() would need to capture, so a
// save_state()/evaluate_residual()/save_state() bracket must produce
// IDENTICAL checkpoints (the same test shape
// examples/petsc_reaction_diffusion's own header comment names for its
// adapter, here exercised directly through state()).
TEST(DiffusionReactionParticipantTest, EvaluateResidualDoesNotMutateLiveState) {
  DiffusionReactionParticipant participant("left", default_config());
  participant.set_coupled(1.2);
  ASSERT_TRUE(participant.advance(ctx_over(0.0, 0.05)).ok());

  const std::vector<double> before = participant.state();
  const double before_coupled_proxy = participant.mean_state();
  const double before_coupled_reference = participant.coupled();
  ASSERT_EQ(before_coupled_reference, 1.2);

  double residual = 0.0;
  const double interface_in = 3.7;
  const auto r = participant.evaluate_residual(ctx_over(0.0, 0.05), std::span<const double>(&interface_in, 1),
                                               std::span<double>(&residual, 1));
  ASSERT_TRUE(r.ok()) << r.error().message;
  EXPECT_TRUE(std::isfinite(residual));

  EXPECT_EQ(participant.state(), before);
  EXPECT_EQ(participant.mean_state(), before_coupled_proxy);

  // The temporary swap of coupled_ to interface_in, used only for this
  // call's own steady solve, must be undone: a caller that never touched
  // set_coupled() again must see its OWN reference value, not the last
  // evaluate_residual()'s interface_in, bit for bit.
  EXPECT_EQ(participant.coupled(), before_coupled_reference);

  // Calling it again with the SAME interface_in must give the SAME
  // residual, bit for bit -- the purity contract's other half.
  double residual_again = 0.0;
  const auto r2 = participant.evaluate_residual(ctx_over(0.0, 0.05), std::span<const double>(&interface_in, 1),
                                                std::span<double>(&residual_again, 1));
  ASSERT_TRUE(r2.ok()) << r2.error().message;
  EXPECT_EQ(residual, residual_again);

  // And a SUBSEQUENT advance() -- which reads coupled_ live -- must behave
  // exactly as if evaluate_residual() had never been called: a fresh
  // participant taken through the SAME two steps (same dt, same coupled_
  // reference throughout) must land on the same state.
  DiffusionReactionParticipant reference("left-reference", default_config());
  reference.set_coupled(1.2);
  ASSERT_TRUE(reference.advance(ctx_over(0.0, 0.05)).ok());
  ASSERT_TRUE(reference.advance(ctx_over(0.05, 0.1)).ok());
  ASSERT_TRUE(participant.advance(ctx_over(0.05, 0.1)).ok());
  EXPECT_EQ(participant.state(), reference.state());
}

TEST(DiffusionReactionParticipantTest, EvaluateResidualRefusesWrongShape) {
  DiffusionReactionParticipant participant("left", default_config());
  std::vector<double> in{1.0, 2.0};
  std::vector<double> out(1);
  const auto r = participant.evaluate_residual(ctx_over(0.0, 0.1), in, out);
  EXPECT_FALSE(r.ok());
  EXPECT_EQ(r.error().code, "E-PHYSICS-PARTICIPANT-RESIDUAL-SHAPE");
}

}  // namespace
