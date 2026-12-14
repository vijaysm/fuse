# Third-party notices

FUSE itself is BSD 3-Clause (see `LICENSE`). The components below are obtained by the build, linked
when an option enables them, ported into FUSE, or vendored in this repository, and carry their own terms, reproduced or
summarised here as those terms require. Pinned versions are in `cmake/FuseDependencies.cmake` and
`UPSTREAMS.lock`; `fuse-resolved-dependencies.txt` in a build directory records which were found and
which were fetched.

## Code ported from KARMA, and the vendored parent trees

`physics-kit/` and parts of `include/fuse/` and `src/` are ported from KARMA, the author's earlier
finite-element code, following `docs/dev/porting.md`. The vendored copy under `upstream/karma`
carries the GNU Lesser General Public License, version 3 (`upstream/karma/LICENSE`). KARMA's
copyright holder, Vijay S. Mahadevan (`Copyright (C) 2007-2011 Vijay S Mahadevan` in its sources), is
the copyright holder of this repository and licenses the code ported from KARMA into FUSE under
FUSE's BSD 3-Clause licence.

The vendored copy itself keeps its LGPL-3.0 licence while it remains in `upstream/karma`; it is
removed once the pieces FUSE needs are ported (`UPSTREAMS.lock`, `[karma]`). `upstream/soma` holds the
remaining files of SOMA, the author's earlier coupling code that FUSE supersedes; it is covered by
this repository's `LICENSE`. Nothing in `fuse::` or `physics-kit/` includes or links either tree.

## r3d

The supermesh clip for conservative remap (exact clipping of simplices and their
volume or area, `include/fuse/backend/supermesh_clip.hpp`) is a C++ port of part
of r3d/r2d at commit 58dfbfb2fd2a89e36e3c7ceb5ca6aef3f9c4c4e6. r3d is not a build
dependency.

- Upstream: https://github.com/devonmpowell/r3d
- Author: Devon Powell

Its authors request that work using it cite:

> D. M. Powell and T. Abel, *An exact general remeshing scheme applied to
> physically conservative voxelization*, Journal of Computational Physics 297
> (2015) 340-356.
>
> LA-UR-15-26964.

The notice carried in its sources, reproduced as required:

> This program was prepared by Los Alamos National Security, LLC at Los Alamos National Laboratory (LANL) under contract No. DE-AC52-06NA25396 with the U.S. Department of Energy (DOE). All rights in the program are reserved by the DOE and Los Alamos National Security, LLC. Permission is granted to the public to copy and use this software without charge, provided that this Notice and any statement of authorship are reproduced on all copies. Neither the U.S. Government nor LANS makes any warranty, express or implied, or assumes any liability or responsibility for the use of this software. 

## yaml-cpp

Used by the configuration front-end (`src/model/yaml_io.cpp`), MIT licensed.

- Upstream: https://github.com/jbeder/yaml-cpp
- Copyright (c) 2008-2015 Jesse Beder

## ArborX

The spatial index behind `fuse::search` (`src/search/`). Found when installed, otherwise fetched at
the pinned commit. BSD 3-Clause.

- Upstream: https://github.com/arborx/ArborX
- Copyright (c) ArborX authors

## fmt

The only output formatter in the library (`docs/dev/conventions.md`). Found when installed (version 9
or newer), otherwise fetched with `FUSE_ALLOW_FETCH=ON`. MIT licensed, with fmt's optional exception
that lets object code embedding portions of fmt be redistributed without the notice.

- Upstream: https://github.com/fmtlib/fmt
- Copyright (c) 2012 - present, Victor Zverovich and {fmt} contributors

## Eigen

The default linear-algebra backend (`FUSE_LINALG_BACKEND=eigen`), used header-only and never
modified; `FUSE_LINALG_BACKEND=builtin` removes it. Found when installed, otherwise fetched with
`FUSE_ALLOW_FETCH=ON`. Eigen is primarily licensed under the Mozilla Public License, version 2.0; the
MPL-2.0 is file-level, and the Eigen source files used here are available unmodified from upstream.
A few Eigen files carry BSD or LGPL-2.1 terms (Eigen's `COPYING.README`). Of those, the library code
under `src/` and `include/` includes none of the LGPL-2.1 files; only the test oracle
`test/linalg/gmres_test.cpp` includes `unsupported/Eigen/IterativeSolvers`, which does.

- Upstream: https://gitlab.com/libeigen/eigen
- MPL-2.0 text: https://www.mozilla.org/MPL/2.0/

## GoogleTest

The test harness, used only by the test suite (`FUSE_ENABLE_TESTS`); nothing in the installed
libraries links it. Found when installed, otherwise fetched with `FUSE_ALLOW_FETCH=ON`. BSD 3-Clause.

- Upstream: https://github.com/google/googletest
- Copyright 2008, Google Inc.

## pybind11

Builds the `pfuse` Python module (`FUSE_ENABLE_PYTHON=ON`), header-only, found when installed. BSD
3-Clause.

- Upstream: https://github.com/pybind/pybind11
- Copyright (c) 2016 Wenzel Jakob

## HDF5

Restart to disk (`FUSE_ENABLE_HDF5=ON`, `src/restart_io/`) and the LowFive transport link it; found
when installed, never fetched. Covered by the 3-clause BSD licence of The HDF Group.

- Upstream: https://github.com/HDFGroup/hdf5
- Copyright 2006 by The HDF Group; Copyright 1998-2006 by The Board of Trustees of the University of
  Illinois

## LowFive

The intercepted-HDF5 transport (`FUSE_ENABLE_LOWFIVE=ON`, `src/transport/lowfive_transport.cpp`);
found when installed, never fetched. BSD 3-Clause, Lawrence Berkeley National Laboratory variant.

- Upstream: https://github.com/diatomic/LowFive
- Copyright (c) 2023, The Regents of the University of California, through Lawrence Berkeley National
  Laboratory and UChicago Argonne LLC

## Kokkos, MOAB, PETSc, TempestRemap

Kokkos is found when installed and otherwise fetched with `FUSE_ALLOW_FETCH=ON`; MOAB, PETSc and
TempestRemap are only ever found in installed prefixes. Each carries its own licence: Kokkos is
Apache-2.0 with LLVM exceptions; MOAB is LGPL-2.1-or-later; PETSc is BSD-2-Clause; TempestRemap is
BSD-3-Clause. Nothing from them is vendored into this repository.
