# FUSE

[![CI](https://github.com/vijaysm/fuse/actions/workflows/ci.yml/badge.svg)](https://github.com/vijaysm/fuse/actions/workflows/ci.yml)

**F**lexible, **U**nified, **S**calable **E**xchange: a C++20 library for coupling multiphysics and
multiscale simulations.

You describe a coupled simulation as a graph of components, the fields they exchange and the
transfers between them. FUSE checks the graph, compiles it into an inspectable schedule, and runs it,
on one process or across many MPI ranks, in one executable or several.

- [CI](https://github.com/vijaysm/fuse/actions/workflows/ci.yml) · [Documentation](docs/index.md) · [Wiki](https://github.com/vijaysm/fuse/wiki) ·
  [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Code of conduct](CODE_OF_CONDUCT.md) ·
  [Security](SECURITY.md) · [Citing](CITATION.cff) · [License](LICENSE)

## Why FUSE

Coupling two solvers is easy to get almost right. The time steps do not line up, a flux is not
conserved across non-matching meshes, one rank fails while its peers wait in a collective, or a
result changes with the thread count. FUSE exists to make those problems visible, or impossible:

- **Describe once, check everything.** A coupling is a graph. `validate()` reports every defect in it
  in one pass, not the first one it trips over.
- **Exact time.** Time steps are rational numbers, so a schedule stays in step after millions of
  steps, and the scheduler can prove at start-up that the coupling cannot deadlock.
- **No surprises at run time.** The compiled plan can be printed, including every operator FUSE
  inserted that you did not write (unit conversion, time interpolation, remap).
- **Failures do not hang.** A rank that fails agrees the failure with its peers instead of leaving
  them waiting in a collective.
- **Portable and reproducible.** Kernels run on Kokkos execution spaces. Results can be made
  bit-for-bit identical across thread counts, and the build records exactly which dependency
  versions it used.
- **Bring your own physics.** Your solver stays yours: implement one small C++ interface, call FUSE
  from C or Fortran, drive it from Python, or let FUSE load your code as a plugin.

## Capabilities

**Describing a coupling**
- A fluent C++ API, a YAML front end, and a versioned binary descriptor shared by all language
  bindings.
- Components with independent time steps (multirate coupling), explicit placement on any set of MPI
  ranks, and coupler ranks that do the remapping.
- Unit checking, with automatic scale conversion between compatible units.
- Several sources writing one field (merging), lagged and extrapolated transfers.

**Moving data**
- Meshes: a serial structured mesh, a native distributed unstructured mesh with its own halo exchange
  and repartitioning, and MOAB.
- Conservative remapping between non-matching meshes (exact supermesh intersection, or MOAB with
  TempestRemap), consistent interpolation and its conservative transpose for fluid-structure
  interaction, and moving-least-squares remap for point clouds.
- Persisted transfer maps, so expensive weights are built once.
- Transports: in-process copy, MPI, and intercepted HDF5 (LowFive) for coupling unmodified codes.

**Iterating to convergence**
- Implicit coupling groups with fixed-point iteration, Aitken relaxation, interface quasi-Newton
  (IQN-ILS, IQN-IMVJ) and a Jacobian-free Newton-Krylov solver (native, with an optional PETSc
  substrate).
- Waveform iteration over coupling windows for components with incommensurate time steps, including
  subcycling.
- Resolution- and partition-independent convergence measures.
- In-memory rollback within an iteration, and restart to disk (HDF5) that can resume on a different
  number of ranks.

**Linear algebra, time integration and finite elements**
- Row-distributed vectors and sparse matrices, preconditioned CG and GMRES(*m*), and an exact
  distributed direct solver for periodic banded systems. A derivative-checking toolkit (adjoint
  identity, Taylor remainder) for any operator that claims a Jacobian or a transpose.
- Runge-Kutta (explicit, SDIRK/ESDIRK, SSP) and Rosenbrock time integrators with embedded-pair and
  time-scale step control, for use inside your own components ([guide](docs/user/integrators.md)).
- `physics-kit`, an optional finite-element library: reference cells, quadrature, bases, meshes,
  global degree-of-freedom numbering and assembly into the distributed matrices above
  ([guide](docs/user/physics-kit.md)).

**Number types and derivatives**
- Fields in the type each component wants: binary32, bfloat16, binary16, posit16 and posit32 (the
  coupler widens exactly and rounds once on delivery), and double-double and quad-double (remapped,
  accumulated and conservation-checked in their own type). Also from C, Fortran and plugins, and in
  restart files ([guide](docs/user/number-types.md)).
- Forward-mode derivatives: a field of dual numbers carries its gradient through remaps and linear accumulations, and
  the derivative of the remap weights with respect to the point positions is available for
  moving-least-squares point clouds.
- Reverse-mode derivatives: the adjoint of a coupled run (binary64 fields; the guide lists what is
  supported), with FUSE supplying the transpose of
  each coupling operator and a component, a C or Fortran participant or a plugin supplying the
  adjoint of its own step ([guide](docs/user/field-pipeline.md#reverse-mode-adjoints)).

**Language bindings and launch modes**
- C and Fortran participant interfaces (your code drives FUSE) and provider interfaces (FUSE drives
  your plugin), generated from one list so they cannot disagree.
- Python bindings (`pfuse`) over the model and runtime.
- A coupling split across several separately built executables, launched together under one
  `mpiexec` or started independently and joined over MPI.

Each page of the [documentation](docs/index.md) says what is covered by the automated tests and what
is not.

## Building

### Requirements

- CMake 3.24 or newer and a C++20 compiler (GCC and Clang are both used for development).
- A build tool such as Ninja or Make, and Git.
- Python 3 for the repository's static checks and to build the documentation.

Everything else is found on your system or, with `-DFUSE_ALLOW_FETCH=ON`, built from a pinned
version: Kokkos, fmt, GoogleTest, ArborX and, for the default linear-algebra backend, Eigen. yaml-cpp
is fetched when it is not installed. MPI, MOAB, PETSc, HDF5, a Fortran compiler and pybind11 are
optional.

### Quick start

```bash
git clone https://github.com/vijaysm/fuse.git
cd fuse

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFUSE_ALLOW_FETCH=ON
cmake --build build -j
ctest --test-dir build --output-on-failure -LE bench
```

On a machine that already has Kokkos installed, leave `FUSE_ALLOW_FETCH` off and point CMake at it
with `-DCMAKE_PREFIX_PATH=/path/to/kokkos`. Installed copies are always preferred: a generic fetched
Kokkos should not silently replace one tuned for your machine. Every configure writes
`fuse-resolved-dependencies.txt` into the build directory, recording which dependencies were found
and which were fetched.

Run the smallest complete example:

```bash
./build/examples/fuse_example_mms_pair
./build/examples/fuse_example_mms_pair --dump    # print the compiled coupling without running it
```

### Choosing features

Features are added one dependency family at a time, so the minimal build stays small.

| Configure with | Adds |
|---|---|
| *(nothing)* | The compiler, scheduler and runtime, a complete single-process coupled run, serial and native meshes, YAML input |
| `-DFUSE_ENABLE_MPI=ON` | Distributed transport, multi-rank runs, multi-executable coupling |
| `-DFUSE_ENABLE_MOAB=ON` | MOAB mesh backend and conservative remap with TempestRemap (requires MPI) |
| `-DFUSE_ENABLE_PETSC=ON` | PETSc as a Newton solver substrate |
| `-DFUSE_ENABLE_LOWFIVE=ON` | Coupling unmodified HDF5 codes through intercepted I/O |
| `-DFUSE_ENABLE_HDF5=ON` | Restart to disk |
| `-DFUSE_ENABLE_PYTHON=ON` | The `pfuse` Python module (needs pybind11) |
| `-DFUSE_ENABLE_PHYSICS_KIT=OFF` | Leave out the finite-element library, which is on by default and needs nothing extra |
| `-DFUSE_ENABLE_UNIVERSAL=ON` | Also run the tests that compare double-double, quad-double and posit arithmetic bit for bit with a stillwater-sc/universal checkout |
| `-DFUSE_LINALG_BACKEND=builtin` | Replace Eigen with the built-in dense kernels (some examples need Eigen and are skipped) |
| `-DKokkos_ENABLE_OPENMP=ON` | Threaded kernels (when Kokkos is fetched) |

`CMakePresets.json` defines the same ladder as presets (`tier0` through `tier3`, `all`). It holds no
machine paths: set `CMAKE_PREFIX_PATH` in the environment, or put your prefixes in an untracked
`CMakeUserPresets.json` that inherits a tier preset. The
[build guide](docs/user/build.md) covers every option, floating-point reproducibility, and how
dependencies are resolved.

### Documentation

The documentation is Sphinx with MyST, under [`docs/`](docs/):

```bash
pip install -r docs/requirements.txt
sphinx-build -W -b html docs docs/_build/html
```

The same pages are published to the [project wiki](https://github.com/vijaysm/fuse/wiki), generated
by `tools/docs-to-wiki.py`. Start with `docs/user/getting-started.md`, which takes you from a fresh
clone to a running coupling; `docs/user/index.md` lists every page by task.

## Planned

- Multiscale coupling: instance sets of a micro model, closures that aggregate them for the macro
  scale with exact coverage accounting, and sample pools for training emulators. The contracts are
  declared today (and refused rather than silently ignored); the [multiscale guide](docs/user/multiscale.md)
  shows what you can do now with existing features.
- Surrogate substitution: swapping a learned model for a declared component under a reviewed
  contract (applicability, out-of-distribution detection, determinism, derivatives). Learned models
  already run as ordinary components, see [surrogates](docs/user/surrogates.md).
- Ready-made physics components built on the finite-element library (for example diffusion and
  reaction-diffusion modules wrapped as FUSE components), so a coupled problem such as heat conduction
  against fluid flow needs no hand-written solver. The building blocks exist today (reference
  cells, quadrature, bases, meshes, degree-of-freedom numbering and assembly into distributed
  matrices, see [physics-kit](docs/user/physics-kit.md)), and so do time integrators for your own
  components ([integrators](docs/user/integrators.md)); the ready-made modules do not.
- Broader GPU support through Kokkos device backends, with performance and scaling measurements,
  and a device-capable linear-algebra backend.
- Newton-Krylov iteration over coupling windows on more than one rank.
- Cross-rank reductions in the field pipeline.

[ROADMAP.md](ROADMAP.md) has the full plan and the issue for each item.

## Acknowledgements

FUSE was co-developed, reviewed, tested and brainstormed with Claude models. Its design is inspired
by, and primarily driven by, decisions from earlier codes, among them KARMA, CouPE, MOAB and
PETSc, and a variety of other computational science codes that the author has had the opportunity
to work on over the years.

The exact simplex clipping behind the conservative supermesh remap is a port of r3d/r2d by Devon
Powell (https://github.com/devonmpowell/r3d): D. M. Powell and T. Abel, *An exact general remeshing
scheme applied to physically conservative voxelization*, J. Comput. Phys. 297 (2015) 340-356. Its
notice is in [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).

## Contributing and support

Bug reports and feature requests go to the
[issue tracker](https://github.com/vijaysm/fuse/issues). To contribute code or documentation, read
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

BSD 3-Clause. © 2006–2026 Vijay Mahadevan. See [`LICENSE`](LICENSE). Third-party components are
listed in [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).
