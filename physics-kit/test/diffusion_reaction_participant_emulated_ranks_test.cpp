// SPDX-License-Identifier: BSD-3-Clause
// physics.diffusion_reaction_participant_emulated_ranks -- the MULTI-RANK
// row plan step 1 asks for: DiffusionReactionParticipant::evaluate_residual()
// (the steady path, built on DiffusionReactionSystem::assemble_residual(),
// which runs on any rank count -- docs/dev/physics-kit.md's own
// "MULTI-RANK, STEADY PART ONLY" section) on 1, 2 and 3 emulated ranks, over
// the SAME global partition diffusion_reaction_system_emulated_ranks_test.cpp
// itself builds. Component::advance() (the transient Crank-Nicolson path)
// stays single-rank only, inherited unchanged from
// DiffusionReactionSystem::rhs()/mass() -- see this suite's own
// MultirankAdvanceRefusesByName row.

#include <gtest/gtest.h>

#include <cmath>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

#include "box_partition.hpp"
#include "diffusion_reaction_participant_shared_body.hpp"
#include "emulated_ranks.hpp"
#include "fuse/base/rational.hpp"
#include "fuse_physics/coupling/diffusion_reaction_participant.hpp"

namespace {

using fuse::Rational;
using fuse::StepContext;
using fuse::physics::fe::BoundaryId;
using fuse::physics::fe::DiffusionReactionParticipant;
using fuse::physics::fe::DiffusionReactionParticipantConfig;
using fuse::physics::fe::ParallelEnvironment;
using fuse::test::BoxPartitionSpec;
using fuse::test::build_box_slab;
using fuse::test::participant_shared_config;
using fuse::test::ParticipantResidualResult;

ParallelEnvironment environment_of(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = fuse::test::emulated_exchanger_factory(reducer);
  return environment;
}

DiffusionReactionParticipantConfig test_config() { return participant_shared_config(); }

StepContext steady_ctx() {
  StepContext ctx;
  ctx.t_begin = Rational{0, 1};
  ctx.t_end = Rational{1, 1};
  return ctx;
}

// The discrete steady problem is the SAME for every partition (one global
// mesh, split differently), so evaluate_residual()'s own steady solve must
// settle at the SAME mean on 1, 2 and 3 ranks, within the SUM of each
// rank count's own algebraic error bound (diffusion_reaction_participant_
// shared_body.hpp's own header comment derives it) -- the identical
// additive-bound argument diffusion_reaction_system_emulated_ranks_test.
// cpp's own header comment makes for calling DiffusionReactionSystem
// directly (|value_p - value_1| <= bound_p + bound_1), carried over for
// the adapter instead of an assumed fixed tolerance.
TEST(DiffusionReactionParticipantEmulatedRanksTest, SteadyResidualAgreesAcross1And2And3Ranks) {
  constexpr unsigned kGlobalSplit = 6;
  std::mutex mutex;
  std::vector<ParticipantResidualResult> results_by_size;

  for (const int size : {1, 2, 3}) {
    std::vector<ParticipantResidualResult> per_rank(static_cast<std::size_t>(size));
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const auto environment = environment_of(reducer);
          const auto value = fuse::test::participant_residual_body(rank, size, kGlobalSplit, environment);
          std::lock_guard<std::mutex> lock(mutex);
          per_rank[static_cast<std::size_t>(rank)] = value;
        });
    ASSERT_TRUE(outcome.ok()) << outcome.describe();
    for (int rank = 1; rank < size; ++rank) {
      const double bound = per_rank[static_cast<std::size_t>(rank)].bound + per_rank[0].bound;
      EXPECT_LE(std::abs(per_rank[static_cast<std::size_t>(rank)].mean - per_rank[0].mean), bound)
          << "size " << size << ": rank " << rank << " disagrees with rank 0 by more than bound " << bound;
    }
    results_by_size.push_back(per_rank[0]);
  }
  for (std::size_t i = 1; i < results_by_size.size(); ++i) {
    const double bound = results_by_size[i].bound + results_by_size[0].bound;
    EXPECT_LE(std::abs(results_by_size[i].mean - results_by_size[0].mean), bound)
        << "the steady residual mean must agree across rank counts (same global discretisation) within bound "
        << bound;
  }
}

TEST(DiffusionReactionParticipantEmulatedRanksTest, MultirankAdvanceRefusesByName) {
  BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = 3;
  spec.elements_per_axis_lateral = 6;
  const auto outcome = fuse::test::run_emulated_ranks(
      2, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        const auto mesh = build_box_slab(rank, 2, spec);
        const auto environment = environment_of(reducer);
        DiffusionReactionParticipant participant("p", test_config(), mesh, environment);
        const auto r = participant.advance(steady_ctx());
        if (r.ok()) throw std::runtime_error("advance() should have refused on 2 ranks but did not");
        if (r.error().code != "E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED") {
          throw std::runtime_error("unexpected refusal code: " + r.error().code);
        }
      });
  EXPECT_TRUE(outcome.ok()) << outcome.describe();
}

}  // namespace
