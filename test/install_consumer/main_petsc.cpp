// SPDX-License-Identifier: BSD-3-Clause
// Links the installed fuse::petsc. The address of one of its functions is
// taken so that the library's object files, and with them PETSc and the MPI
// C library, must be resolved by the link; nothing is called.
#include "fuse/petsc/token.hpp"

int main() {
  bool (*const owns)() = &fuse::petsc::owns_petsc_initialization;
  return owns == nullptr ? 1 : 0;
}
