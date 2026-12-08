// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// What DofMap, AlgebraicSystem, BoundaryConditionManager and
/// DiffusionReactionSystem need from the parallel environment, carrying
/// nothing MPI-typed: a reducer, and a factory that builds a ghost
/// exchanger for a given ghost pattern and owned count (the same two
/// objects AlgebraicSystem::AlgebraicSystem already builds from a
/// Fortran communicator handle today, algebraic_system.cpp's own
/// constructor, and the same pair AlgebraicSystem::new_vector_for
/// builds a fresh exchanger from for an arbitrary ghost pattern).
///
/// A single value of this type, rather than a Fortran communicator
/// handle, is what every physics-kit class above this header reads:
/// make_mpi_parallel_environment() below is the ONE place that calls
/// fuse::linalg::make_mpi_reducer/make_mpi_exchanger, so a test harness
/// (an emulated-rank Reducer/GhostExchanger pair with no MPI handle at
/// all) builds the same value by filling the two fields directly, with
/// no MPI build requirement and no second code path in the classes that
/// consume it.
///
/// make_exchanger's OWN postcondition matches make_mpi_exchanger's: the
/// returned GhostExchanger's own ghost_size() equals pattern.owner_rank.
/// size(), and its update() moves data for an owned block of exactly
/// owned_n entries -- the two preconditions GhostExchanger::update()
/// already documents (fuse/linalg/comm.hpp).

#include <cstddef>
#include <functional>
#include <memory>

#include "fuse/base/config.hpp"
#include "fuse/linalg/comm.hpp"

namespace fuse::physics::fe {

struct ParallelEnvironment {
  std::shared_ptr<const fuse::linalg::Reducer> reducer;
  std::function<std::shared_ptr<const fuse::linalg::GhostExchanger>(const fuse::linalg::GhostPattern& pattern,
                                                                     std::size_t owned_n)>
      make_exchanger;
};

/// The single-rank convenience value: fuse::linalg::make_serial_reducer()
/// paired with a factory that always returns
/// fuse::linalg::make_serial_exchanger() (which itself ignores its own
/// pattern/owned_n, ghost_size() == 0 unconditionally -- comm.hpp's own
/// header comment on make_serial_exchanger).
[[nodiscard]] ParallelEnvironment make_serial_parallel_environment();

#if FUSE_HAVE_MPI
/// The ONE place a physics-kit class resolves a Fortran communicator
/// handle into a Reducer and an exchanger factory: reducer is
/// fuse::linalg::make_mpi_reducer(fortran_communicator), built once;
/// make_exchanger closes over the SAME handle and calls
/// fuse::linalg::make_mpi_exchanger(fortran_communicator, pattern,
/// owned_n) for whatever pattern/owned_n its caller supplies, exactly
/// as AlgebraicSystem::new_vector_for does today.
[[nodiscard]] ParallelEnvironment make_mpi_parallel_environment(int fortran_communicator);
#endif

}  // namespace fuse::physics::fe
