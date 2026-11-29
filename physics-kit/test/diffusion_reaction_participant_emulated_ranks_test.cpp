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

#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

#include "box_partition.hpp"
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

ParallelEnvironment environment_of(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = fuse::test::emulated_exchanger_factory(reducer);
  return environment;
}

DiffusionReactionParticipantConfig test_config() {
  DiffusionReactionParticipantConfig cfg;
  cfg.diffusion = 1.0;
  cfg.reaction_rate = 0.0;
  cfg.coupling_boundary = BoundaryId::XMax;
  cfg.robin_coefficient = 1.0;
  cfg.dirichlet_value = 0.0;
  return cfg;
}

StepContext steady_ctx() {
  StepContext ctx;
  ctx.t_begin = Rational{0, 1};
  ctx.t_end = Rational{1, 1};
  return ctx;
}

double residual_on(int rank, int size, unsigned global_split,
                   const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = global_split / static_cast<unsigned>(size);
  spec.elements_per_axis_lateral = global_split;
  const auto mesh = build_box_slab(rank, size, spec);
  const auto environment = environment_of(reducer);

  DiffusionReactionParticipant participant("p", test_config(), mesh, environment);
  double residual = 0.0;
  const double interface_in = 2.0;
  const auto r = participant.evaluate_residual(steady_ctx(), std::span<const double>(&interface_in, 1),
                                               std::span<double>(&residual, 1));
  if (!r.ok()) throw std::runtime_error("evaluate_residual failed on rank " + std::to_string(rank) +
                                        " of " + std::to_string(size) + ": " + r.error().message);
  return residual;
}

// The discrete steady problem is the SAME for every partition (one global
// mesh, split differently), so evaluate_residual()'s own steady solve must
// settle at the SAME mean on 1, 2 and 3 ranks -- the identical "L2 error
// agrees across partitions" argument
// diffusion_reaction_system_emulated_ranks_test.cpp's own header comment
// makes for calling DiffusionReactionSystem directly, carried over
// unchanged for the adapter.
TEST(DiffusionReactionParticipantEmulatedRanksTest, SteadyResidualAgreesAcross1And2And3Ranks) {
  constexpr unsigned kGlobalSplit = 6;
  std::mutex mutex;
  std::vector<double> results_by_size;

  for (const int size : {1, 2, 3}) {
    std::vector<double> per_rank(static_cast<std::size_t>(size), 0.0);
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const double value = residual_on(rank, size, kGlobalSplit, reducer);
          std::lock_guard<std::mutex> lock(mutex);
          per_rank[static_cast<std::size_t>(rank)] = value;
        });
    ASSERT_TRUE(outcome.ok()) << outcome.describe();
    for (int rank = 1; rank < size; ++rank) {
      EXPECT_NEAR(per_rank[static_cast<std::size_t>(rank)], per_rank[0], 1e-9)
          << "size " << size << ": rank " << rank << " disagrees with rank 0";
    }
    results_by_size.push_back(per_rank[0]);
  }
  for (std::size_t i = 1; i < results_by_size.size(); ++i) {
    EXPECT_NEAR(results_by_size[i], results_by_size[0], 1e-8)
        << "the steady residual mean must agree across rank counts (same global discretisation)";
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
