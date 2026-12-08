// SPDX-License-Identifier: BSD-3-Clause
// physics-kit/test/diffusion_reaction_participant_mpi_test.cpp -- the REAL
// multi-rank row diffusion_reaction_participant_emulated_ranks_test.cpp's
// own SteadyResidualAgreesAcross1And2And3Ranks measures on emulated ranks
// at tier 0: the SAME participant_residual_body (diffusion_reaction_
// participant_shared_body.hpp), built over an ACTUAL communicator
// (make_mpi_parallel_environment), launched at 2 and 3 real ranks
// (physics-kit/test/CMakeLists.txt's own RANKS 2 3). Registered with the
// SAME gating convention physics_assembly_mpi_test.cpp uses -- build-only
// in this environment, MPI cannot start here.
//
// save_state()/restore_state() are also exercised under a real
// communicator: both copy/restore this rank's own LOCAL u_ (no collective
// call), but restore_state() then recomputes mean_state() -- a REAL
// collective reduction through environment.reducer, the one code path an
// emulated-rank harness cannot genuinely exercise (every "rank" there is
// a plain function call in one process, never an actual network message).

#include "fuse/base/config.hpp"

#include <gtest/gtest.h>
#include <mpi.h>

#include <cmath>
#include <span>
#include <stdexcept>

#include "box_partition.hpp"
#include "diffusion_reaction_participant_shared_body.hpp"
#include "fuse/base/rational.hpp"
#include "fuse/field/collective_agreement.hpp"
#include "fuse_physics/coupling/diffusion_reaction_participant.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"

#include "fuse_test_main.hpp"

namespace {

using fuse::physics::fe::DiffusionReactionParticipant;
using fuse::physics::fe::make_mpi_parallel_environment;

TEST(DiffusionReactionParticipantMpi, EvaluateResidualAgreesWithSerialReference) {
  FUSE_REQUIRE_AT_LEAST_RANKS(2);
  int rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);
  constexpr unsigned kGlobalSplit = 6;

  const fuse::Result<void> local_check = [&]() -> fuse::Result<void> {
    try {
      // This rank's own slab of the `world_size`-rank partition.
      const auto environment = make_mpi_parallel_environment(comm_f);
      const auto mine = fuse::test::participant_residual_body(rank, world_size, kGlobalSplit, environment);

      // The SAME global problem solved entirely on this rank alone (size
      // 1, rank 0), its own algebraic bound summed with this rank's own --
      // the identical additive-bound rule the emulated-ranks test applies
      // across 1/2/3 EMULATED ranks, now checked against a REAL partition.
      // make_serial_parallel_environment() (parallel_environment.hpp's own
      // factory), not a hand-built ParallelEnvironment: a value missing
      // make_exchanger throws std::bad_function_call the first time
      // anything needs to build an exchanger, exactly the failure this
      // fix replaces.
      const auto serial_environment = fuse::physics::fe::make_serial_parallel_environment();
      const auto reference = fuse::test::participant_residual_body(0, 1, kGlobalSplit, serial_environment);

      const double bound = mine.bound + reference.bound;
      if (!(std::abs(mine.mean - reference.mean) <= bound)) {
        throw std::runtime_error("rank " + std::to_string(rank) + " of " + std::to_string(world_size) +
                                 ": mean " + std::to_string(mine.mean) + " vs serial reference " +
                                 std::to_string(reference.mean) + ", bound " + std::to_string(bound));
      }
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-PARTICIPANT-RESIDUAL-MPI", e.what()};
    }
  }();
  const auto agreed =
      fuse::agree_outcome(comm_f, local_check, "E-TEST-PARTICIPANT-RESIDUAL-MPI-AGREEMENT",
                          "E-TEST-PARTICIPANT-RESIDUAL-MPI-COMM-FAILURE", "diffusion_reaction_participant_mpi_test");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

TEST(DiffusionReactionParticipantMpi, SaveRestoreRoundTripsOnARealCommunicator) {
  FUSE_REQUIRE_AT_LEAST_RANKS(2);
  int rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);

  const fuse::Result<void> local_check = [&]() -> fuse::Result<void> {
    try {
      fuse::test::BoxPartitionSpec spec;
      spec.dimension = 2;
      spec.elements_per_axis_per_rank = 3;
      spec.elements_per_axis_lateral = 6;
      const auto mesh = fuse::test::build_box_slab(rank, world_size, spec);
      const auto environment = make_mpi_parallel_environment(comm_f);

      DiffusionReactionParticipant participant("p", fuse::test::participant_shared_config(), mesh, environment);
      const std::vector<double> before = participant.state();
      const double before_mean = participant.mean_state();

      if (!participant.save_state().ok()) throw std::runtime_error("save_state() failed");

      // evaluate_residual() is pure (purity contract, this class's own
      // header comment) -- several calls, including on this real
      // communicator, must not perturb the live state restore_state()
      // reads back.
      double residual = 0.0;
      const double interface_in = 1.5;
      const auto r = participant.evaluate_residual(fuse::StepContext{fuse::Rational{0, 1}, fuse::Rational{1, 1}},
                                                    std::span<const double>(&interface_in, 1),
                                                    std::span<double>(&residual, 1));
      if (!r.ok()) throw std::runtime_error("evaluate_residual failed: " + r.error().message);

      if (!participant.restore_state().ok()) throw std::runtime_error("restore_state() failed");
      if (participant.state() != before) throw std::runtime_error("state() changed across save/restore");
      // mean_state() after restore_state() is a REAL collective reduction
      // over this rank's own restored u_ -- the check a single-process
      // emulated-rank harness cannot make.
      if (participant.mean_state() != before_mean) throw std::runtime_error("mean_state() disagreed after restore");

      // restore_state() never clears has_checkpoint_ (diffusion_reaction_
      // participant.cpp's own restore_state()), so a SECOND restore from
      // the same checkpoint succeeds again, idempotently, rather than
      // refusing -- checked here under a real communicator too.
      const auto restore_again = participant.restore_state();
      if (!restore_again.ok()) throw std::runtime_error("a second restore_state() unexpectedly refused: " +
                                                         restore_again.error().message);
      if (participant.state() != before) throw std::runtime_error("state() changed on the second restore");
      return fuse::Result<void>::success();
    } catch (const std::exception& e) {
      return fuse::Failure{"E-TEST-PARTICIPANT-SAVE-RESTORE-MPI", e.what()};
    }
  }();
  const auto agreed = fuse::agree_outcome(comm_f, local_check, "E-TEST-PARTICIPANT-SAVE-RESTORE-MPI-AGREEMENT",
                                          "E-TEST-PARTICIPANT-SAVE-RESTORE-MPI-COMM-FAILURE",
                                          "diffusion_reaction_participant_mpi_test save/restore");
  EXPECT_TRUE(agreed.ok()) << "rank " << rank << ": " << (agreed.ok() ? "" : agreed.error().message);
}

}  // namespace
