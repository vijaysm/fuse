// SPDX-License-Identifier: BSD-3-Clause
// fuse_physics::fe::ParallelEnvironment -- see parallel_environment.hpp's
// own header comment for why this is the one place a Fortran
// communicator handle is resolved into a Reducer and exchanger factory.

#include "fuse_physics/fe/parallel_environment.hpp"

#include "fuse/base/config.hpp"

namespace fuse::physics::fe {

ParallelEnvironment make_serial_parallel_environment() {
  ParallelEnvironment environment;
  environment.reducer = fuse::linalg::make_serial_reducer();
  environment.make_exchanger = [](const fuse::linalg::GhostPattern&, std::size_t) {
    return fuse::linalg::make_serial_exchanger();
  };
  return environment;
}

#if FUSE_HAVE_MPI
ParallelEnvironment make_mpi_parallel_environment(int fortran_communicator) {
  ParallelEnvironment environment;
  environment.reducer = fuse::linalg::make_mpi_reducer(fortran_communicator);
  environment.make_exchanger = [fortran_communicator](const fuse::linalg::GhostPattern& pattern,
                                                        std::size_t owned_n) {
    return fuse::linalg::make_mpi_exchanger(fortran_communicator, pattern, owned_n);
  };
  return environment;
}
#endif

}  // namespace fuse::physics::fe
