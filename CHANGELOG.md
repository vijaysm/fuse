# Changelog

All notable changes to FUSE are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 1.0, a minor release (0.x) may
change the C++ API, the YAML schema or the build options; the C ABI keeps the growth rules in
[docs/dev/abi-design.md](docs/dev/abi-design.md) from 0.1.0 on.

## [0.1.0] - Unreleased

The first public release.

### Capabilities

**Describing a coupling**
- A coupling is a graph of components, fields and transfers, written with a fluent C++ API, a YAML
  front end, or the versioned binary descriptor that the C, Fortran and Python bindings share.
- `validate()` reports every defect in a graph in one pass. The graph is lowered to an inspectable
  IR and scheduled into a plan that is checked for deadlock at start-up; `--dump` prints it with
  every operator FUSE inserted (unit conversion, time interpolation, remap).
- Exact rational time, multirate components, explicit placement on any set of MPI ranks, coupler
  ranks, unit checking with scale conversion, merging writers, lagged and extrapolated transfers.

**Moving data**
- A serial structured mesh, a native distributed unstructured mesh with halo exchange and
  repartitioning, and MOAB.
- Conservative remap between non-matching meshes (exact supermesh intersection with r3d, or MOAB
  with TempestRemap), consistent interpolation and its conservative transpose, and moving
  least-squares remap for point clouds. Transfer maps can be persisted and reused.
- Transports: in-process copy, MPI, and intercepted HDF5 (LowFive).

**Iterating to convergence**
- Implicit coupling groups with fixed-point iteration, Aitken relaxation, IQN-ILS, IQN-IMVJ and a
  Jacobian-free Newton-Krylov solver (native, with an optional PETSc substrate).
- Declared bounds on the fields of an iteration region: the accelerated iterate is clipped to them,
  widened to what the components returned, so the declaration cannot move the converged answer.
- Waveform iteration over coupling windows, including subcycling.
- In-memory rollback, and HDF5 restart that resumes on a different number of ranks.

**Numerics**
- Distributed vectors and sparse matrices, preconditioned CG and GMRES(*m*), a distributed direct
  solver for periodic banded systems, and a derivative-checking toolkit.
- Explicit, SDIRK/ESDIRK, SSP and Rosenbrock integrators with step control.
- `physics-kit`, an optional finite-element library (reference cells, quadrature, bases, assembly).
- Fields in binary32, bfloat16, binary16, posit16/32, double-double and quad-double; forward-mode
  derivatives through remaps; reverse-mode adjoints of a coupled run (binary64 fields).

**Bindings and launch modes**
- C participant and provider interfaces and the Fortran module `ffuse`, generated from one entry
  list (`include/fuse/abi/entries.def`); `FUSE_ABI_VERSION` 1. `libfuse-abi` carries it as its
  SOVERSION.
- Python bindings (`pfuse`) over the model and runtime.
- One executable, several executables under one `mpiexec` (MPMD), or independently started
  executables joined with MPI accept/connect where the MPI supports it.

**Build and packaging**
- CMake package `fuse-coupler` (`find_package(fuse-coupler CONFIG)`), with `physics_kit` as an
  optional component and `fuse::restart_io` when built with HDF5. The package version file uses
  `SameMinorVersion`.
- Installed dependencies are preferred; `FUSE_ALLOW_FETCH=ON` builds pinned copies of Kokkos, fmt,
  GoogleTest and Eigen, and `FUSE_FETCH_BUNDLED=OFF` forbids fetching r3d, yaml-cpp and ArborX.
  Every configure records what it found or fetched in `fuse-resolved-dependencies.txt`.

### Configurations

Tested in continuous integration on every pull request (Ubuntu 24.04, GCC 13, Kokkos Serial and
OpenMP):

- serial builds with the `builtin` and `eigen` linear-algebra backends, in Release and Debug;
- MPI builds (Open MPI, tests at 1 to 5 ranks) with both backends, in Release;
- an UndefinedBehaviorSanitizer build (Debug) and a build with C++ exceptions turned off;
- the Fortran binding, physics-kit, and the install consumers (`find_package` from C, C++ and
  Fortran);
- the static gates (layering, invariants, ASCII, SPDX headers, generated ABI headers, the vendored
  trees and the mutation-evidence anchors) and the documentation build.

Built and tested by the developers but not yet in CI: MOAB (tier 2), PETSc (tier 3), HDF5 restart,
LowFive, `pfuse`, CUDA device builds, Clang and macOS. Treat these as experimental in 0.1.0.

### Known limitations

- A restart point does not save the one-period delivery buffer of an explicit channel (#34).
- The collective restart writer refuses its own time and period-index scalars (#35).
- The cuSOLVER fluid solve is not bitwise reproducible, so the long FSI energy test is skipped on
  device builds (#13).
- Supermesh clipping runs on the host only (#15).
- The accept/connect launch mode can hang at multi-rank layouts on MPICH ch4:ofi (#14); the
  configure-time probe disables it where it does not work.
- `WindowCoupler` is not second-order accurate when both fixed members straddle several windows (#38).
- `pfuse` does not bind the MOAB backend (#36) or Python-authored implicit components (#37).

The full plan is in [ROADMAP.md](ROADMAP.md).

[0.1.0]: https://github.com/vijaysm/fuse/releases/tag/v0.1.0
