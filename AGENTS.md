# AGENTS.md

Guidance for anyone, human or automated, who changes this repository. It is the short version of
the rules the repository already enforces; the linked pages are the authority. If this file and a
linked page disagree, the page wins and this file is the one to fix.

Read [CONTRIBUTING.md](CONTRIBUTING.md) first. This file adds the detail an agent needs to make a
change that passes review and CI on the first push.

## What FUSE is

FUSE (Flexible, Unified, Scalable Exchange) is a C++20 library for coupling multiphysics and
multiscale simulations. A coupling is a graph of components, the fields they exchange and the
transfers between them. FUSE validates the graph, lowers it to an IR, schedules it into a plan it
can prove deadlock-free, and runs it on one process or across MPI ranks, in one executable or
several. Kernels run on Kokkos execution spaces. Bindings: a C ABI (participant and provider
directions), a Fortran module generated from the same entry list, and Python (`pfuse`).

## Repository map

| Path | What lives there |
|---|---|
| `include/fuse/<layer>/` | Public headers, one directory per layer. |
| `src/<layer>/` | Library sources; private headers stay here (e.g. `src/runtime/runner_impl.hpp`). |
| `fortran/` | `ffuse` module and shim. **Generated** from `include/fuse/abi/entries.def`. |
| `python/` | `pfuse` (pybind11) and its pytest suite. Built with `-DFUSE_ENABLE_PYTHON=ON`. |
| `physics-kit/` | Optional finite-element library (`fuse::physics_kit`), on by default. |
| `examples/` | Complete couplings that check their own answers; each is a ctest row. |
| `test/` | GoogleTest suites by layer, `test/parallel/` (MPI), `test/verification/` (convergence), goldens. |
| `cmake/` | Dependency resolution (`FuseDependencies.cmake`), FP policy, MPI probes, package config. |
| `tools/` | Static gates, the ABI generator, the mutation driver and probes. |
| `build-evidence/` | Mutation-testing records (`*.toml`) and per-area logs. |
| `docs/user/` | User guide (Sphinx + MyST). `docs/dev/` is the developer guide. `docs/history/` is archival. |
| `upstream/` | Vendored parent code bases (SOMA remnants, KARMA). **Never edit.** See below. |

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DFUSE_ALLOW_FETCH=ON
cmake --build build -j
```

- Dependencies are found first; `-DFUSE_ALLOW_FETCH=ON` builds pinned copies of what is missing
  (Kokkos, fmt, GoogleTest, Eigen). r3d, yaml-cpp and ArborX are fetched whenever they are not
  found. Pins live in `cmake/FuseDependencies.cmake` and `UPSTREAMS.lock`; a pin bump is its own
  commit. Every configure writes `fuse-resolved-dependencies.txt` saying what was found or fetched.
- A fetched Kokkos is built as shared libraries (`FUSE_FETCHED_KOKKOS_SHARED`, default ON) so a
  process never holds two Kokkos runtimes.
- Feature options, one dependency family each: `FUSE_ENABLE_MPI`, `FUSE_ENABLE_MOAB` (needs MPI),
  `FUSE_ENABLE_PETSC`, `FUSE_ENABLE_HDF5` (restart to disk), `FUSE_ENABLE_LOWFIVE`,
  `FUSE_ENABLE_PYTHON`, `FUSE_ENABLE_FORTRAN` (default ON, forced OFF with no compiler),
  `FUSE_ENABLE_PHYSICS_KIT` (default ON), `FUSE_ENABLE_CUSPARSE`, `FUSE_ENABLE_UNIVERSAL`.
  `FUSE_LINALG_BACKEND` is `eigen` (default) or `builtin`. There is no Kokkos-Kernels backend.
- Tiers (`CMakePresets.json`): `tier0` (no MPI), `tier1` (+MPI), `tier2` (+MOAB), `tier3` (+PETSc),
  `all`. Put machine-specific prefixes in your own presets, not in the tracked file.
- If a change touches an optional feature, build with that feature on before pushing.

## Test

```bash
ctest --test-dir build --output-on-failure -LE bench          # what CI runs
ctest --test-dir build -L throws                               # only tests that expect a throw
ctest --test-dir build -R 'parallel\.window_newton_mpi' -V     # one family, verbose
```

- Register tests with the helpers in `test/CMakeLists.txt`: `fuse_add_gtest(<layer> <name> ...)`,
  `fuse_add_mpi_test(...)` (registers 1 to 5 ranks), `fuse_add_omp_legs`, `fuse_add_device_twin`.
- A test that needs an option that is OFF is **not registered**, and must be declared with
  `fuse_tests_gated_by(<OPTION> <file>)`; eigen-only tests also go on `_fuse_eigen_gated_tests`.
  The configure-time audit fails on a test source registered nowhere.
- A test that expects an exception carries the `throws` label (`tools/check-throws-labels.py`); the
  no-exceptions leg runs `-LE 'throws|bench'`.
- Labels in use include `parallel`, `mpi`, `example`, `verification`, `abi`, `fortran`, `install`,
  `omp`, `device`, `connect`, `compile_fail`, `bench`, `slow`.
- MPI tests set Open MPI's oversubscription in their own environment. As root, Open MPI also needs
  `OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.
- Run ctest **serially** on small machines. Several OpenMP examples started at once on few cores
  can starve each other (libgomp spin-waits); `OMP_WAIT_POLICY=passive` avoids it.
- Ubuntu 24.04's MPICH 4.2.0 starts every rank as a singleton under `mpiexec`; use Open MPI there.
  The configure-time accept/connect probe (`cmake/FuseMpiDynamic.cmake`) takes about 12 minutes on
  Open MPI, where it then disables those rows.

## Static gates (run before every push)

All need only Python and run in about a second each; CI's `static gates` job runs the same list.

```bash
python3 tools/check-layering.py          # layer order, third-party types out of public headers
python3 tools/check-physics-kit-naming.py
python3 tools/check-invariants.py        # I1, I6 and the output rule
python3 tools/check-ascii.py             # every source is ASCII (Markdown exempt)
python3 tools/check-spdx.py              # every source carries the SPDX licence identifier
python3 tools/check-throws-labels.py
python3 tools/verify-import.py           # upstream/ is byte-identical to its manifest
python3 tools/mutate.py --check-anchors  # mutation records still match the source
python3 tools/gen-abi.py --check         # generated ABI headers match entries.def
```

The documentation builds with warnings as errors:
`pip install -r docs/requirements.txt && sphinx-build -W --keep-going -b html docs docs/_build/html`.

## Rules for code

**Layering.** Libraries form layers and include only from layers below them
(`tools/check-layering.py`): `base`, `linalg`, `model`, `ir`, `schedule`, `num`, `field`, `search`,
`backend`, `partition`, `transport`, `runtime`, `abi`, `petsc`, `restart_io`. `physics-kit/` may
use FUSE; nothing in FUSE may include `fuse_physics/` or link `fuse::physics_kit`. MPI stays out of
the layers below `transport` ([docs/dev/layering.md](docs/dev/layering.md)).

**Invariants** ([docs/dev/invariants.md](docs/dev/invariants.md)). Each names its enforcement; do not
weaken a check to make a change pass.
- I1: time is exact and rational; no `double`/`float` time crosses an ABI, descriptor or instruction.
- I2: every distributed failure is reconciled; a rank agrees its failure with its peers before it
  throws or enters a later collective ([docs/dev/rank-agreement.md](docs/dev/rank-agreement.md)).
- I3: a missing time level, unit or frame is a refusal, never a default.
- I4: no silent fallback. A refusal needs a test that fires it and checks its `E-...` code.
- I5: no allocation after setup in the step loop.
- I6: invariants throw or return a status; never a bare `assert`.
- I7: no Eigen, MOAB, PETSc, MPI or HDF5 type in a public header outside its backend directory.
- I8 to I11: upstream code is imported byte-identical before it is changed; a port is accepted only
  with killed mutants; facts about upstream repositories are dated; `fuse::` never depends on
  `upstream/`.

**Conventions** ([docs/dev/conventions.md](docs/dev/conventions.md)).
- C++20, namespace `fuse::`, headers `<fuse/<layer>/<name>.hpp>`, libraries `libfuse-coupler-<layer>`.
- Naming: `lower_case` functions and variables, `CamelCase` types, `trailing_underscore_` private
  members, `kCamelCase` constants, `FUSE_UPPER_CASE` macros. No `soma::`, `KARMA*`, `karma_*` or
  `.C` names.
- Errors: `FUSE_ASSERT` for invariants, `FUSE_THROW(Type, ...)` for recoverable errors,
  `FUSE_REFUSE("E-CODE", ...)` for deliberate refusals; `Result`/`Diagnostics` with a stable
  `E-...` code. Never a bare `assert` or `throw`.
- Output: `fmt` only. No `iostream`, no `printf` in library code. Byte-compared output never goes
  through the host locale.
- Every source file is ASCII and starts with `SPDX-License-Identifier: BSD-3-Clause` in its
  language's comment syntax (`python3 tools/check-spdx.py --fix` adds it).
- Keep a change to the size its purpose needs. Comment density and style follow the surrounding code.

## The C ABI and Fortran module

- `include/fuse/abi/entries.def` is the single source of truth. `include/fuse/abi/{types,participant,provider}.h`,
  `fortran/ffuse.f90`, `fortran/ffuse_provider.f90` and `fortran/fuse_fortran_shim.c` are generated:
  edit the `.def`, then run `python3 tools/gen-abi.py --write`. Never hand-edit a generated file.
- Growth rules ([docs/dev/abi-design.md](docs/dev/abi-design.md)): members are appended, never
  inserted, reordered, retyped or removed; the callee reads only what `struct_size` covers; an
  appended member must increase `sizeof` (add a `reserved` member if it would land in padding);
  value types never grow. `test/abi/struct_sizes.golden` and the trailing-padding test check this.
- `FUSE_ABI_VERSION` is 1. One exported symbol per ABI direction.
- A Fortran communicator handle of 0 is valid on Open MPI (`MPI_COMM_WORLD`); callers set
  `fuse_setup_options::has_communicator = 1` when they pass one.

## upstream/ and porting

`upstream/` holds the parent code bases FUSE was built from. It is never edited
(`tools/verify-import.py`) and `fuse::` never depends on it. Porting an area follows
[docs/dev/porting.md](docs/dev/porting.md): copy, rename, port the tests first, transform, add
mutation evidence, record supersession in `UPSTREAMS.lock`, and retire a subtree only when every path
it ships is superseded. `upstream/karma` is LGPL-3.0; code ported from it into this repository is
covered by the statement in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## Mutation evidence

A change to a checked operator needs a named mutation killed by a test, recorded under
`build-evidence/` with `tools/mutate.py` ([docs/dev/testing.md](docs/dev/testing.md), "Mutation
evidence"). A record's `old` text must occur exactly once in its file; if you edit the quoted code,
update the record (`tools/mutate.py --check-anchors`).

## Documentation

- `docs/user/` describes what FUSE does now: no plans, task names, dates or to-do lists. Plans go
  in [ROADMAP.md](ROADMAP.md); the README's "Planned" list summarises it.
- Prefer a runnable example included with `literalinclude` to prose. State limitations where a user
  would hit them, and what the tests cover.
- Edit `docs/`, never the wiki (`tools/docs-to-wiki.py` generates it).
- Known defects live in GitHub issues, not in files.

## Git, pull requests and CI

- Commit messages: a one-line header, then one succinct line with the core change
  ([docs/dev/conventions.md](docs/dev/conventions.md), "Commit messages").
- Branch from `main`; name a fix branch after its issue (`fix-<issue>-<topic>`); reference the issue
  in the PR (`Fixes #N`). Keep a PR focused on one change.
- CI (`.github/workflows/ci.yml`): static gates and docs, then a build matrix named
  `<family>+gnu (<backend>, <build type>)`. A push runs the Release legs; a pull request also runs
  the Debug legs and `ubsan+gnu`. Families: `serial`, `mpi` (Open MPI), `ubsan`, `noexceptions`.
  MOAB, PETSc, HDF5, LowFive, pfuse and device builds are not in CI yet; verify them locally when a
  change touches them, and say so in the PR.
- Release work is tracked on the `v0.1.0` milestone.
