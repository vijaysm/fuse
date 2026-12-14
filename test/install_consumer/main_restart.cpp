// SPDX-License-Identifier: BSD-3-Clause
// Links fuse::restart_io from an installed fuse-coupler (FUSE_ENABLE_HDF5).
// Opening a restart point that does not exist must come back as a refusal,
// which proves the archive and its HDF5 dependency resolved and run.
#include <fuse/restart_io/hdf5_restart_io.hpp>

#include <cstdio>

int main() {
  auto opened = fuse::restart_io::open_restart_point(
      fuse::restart_io::FileLayout::SeparateMeshAndPoints,
      "fuse-install-consumer-no-such-restart.h5");
  if (opened.ok()) {
    std::printf("fuse-coupler install smoke test: opening a missing restart point succeeded\n");
    return 1;
  }
  std::printf("fuse-coupler install smoke test: restart_io refused a missing point, as expected\n");
  return 0;
}
