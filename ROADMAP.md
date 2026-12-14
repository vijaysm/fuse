# Roadmap

Where FUSE is going after its first release. The user documentation describes what FUSE does today;
this page is the plan, and the README's "Planned" list is its summary. Release-blocking work for
0.1.0 is tracked on the [`v0.1.0` milestone](https://github.com/vijaysm/fuse/milestone/1); items
here are the next steps after it, with their issues where one exists.

## Vision

FUSE should let a scientist couple existing simulation codes, written in any of C++, C, Fortran or
Python, on one process or thousands of ranks, CPU or GPU, and trust the answer: exact time, checked
units, conservative transfers that are proved conservative, failures that never hang a job, results
that are reproducible bit for bit, and a schedule that can be printed and read before anything runs.
Three properties guide every item below:

1. **Correct by construction, verified by tests that would fail.** A capability exists when a test
   that fails without it exists; a refusal is better than a silent approximation.
2. **Portable performance.** The same coupling runs on Kokkos host and device back ends and scales
   with ranks, with measurements published alongside the claims.
3. **Bring your own physics.** Users keep their solvers. FUSE supplies the coupling, the numerics
   around it, and, where it helps, ready-made physics components.

## Toward 1.0

0.x releases may change the C++ API; the C ABI (`FUSE_ABI_VERSION` 1) is already stable and grows
append-only. 1.0 needs:

- A reviewed public C++ API: which headers are public, a `detail` split where internals leak today,
  and a deprecation policy (a release of warnings before a removal).
- Semantic versioning for the library, with the CMake package's compatibility moving from
  `SameMinorVersion` (0.x) to `SameMajorVersion`.
- Every advertised configuration covered by CI, including MOAB, PETSc, HDF5 restart, LowFive, pfuse
  and at least one device build.
- Distribution through Spack and conda-forge, and pfuse wheels on PyPI.
- An API reference generated from the headers.

## Numerics and coupling

- **Newton-Krylov over coupling windows on more than one rank.** Window Newton runs today with its
  participants on one rank each side.
- **Bystander lockstep for ordinary (non-window) Newton regions.** The window-Newton path keeps a
  non-participating rank in step with the participants' transports; the ordinary path still returns
  early on such a rank. No current test places a bystander beside an ordinary Newton region.
- **Second-order WindowCoupler when both Fixed members straddle several windows**
  ([#38](https://github.com/vijaysm/fuse/issues/38)); the Runner still refuses two simultaneous
  straddlers.
- **Integrators on distributed vectors** ([#40](https://github.com/vijaysm/fuse/issues/40)), so the
  transient diffusion-reaction system runs on several ranks; the templated `BasicDistVector<T>`
  Newton-Krylov on the `physics-modules` branch is the starting point.
- **Automatic differentiation with XAD** ([#41](https://github.com/vijaysm/fuse/issues/41)) for
  Jacobian-vector products and adjoints, after #40.
- **Cross-rank reductions in the field pipeline.**
- **A declarable iteration predictor**, independent of the residual path (PR #57).

## Multiscale and learned models

- **Multiscale coupling.** Instance sets of a micro model, closures that aggregate them for the macro
  scale with exact coverage accounting, and sample pools for training emulators. The contracts are
  declared and refused today (`E-MULTISCALE-NOT-IMPLEMENTED`).
- **Surrogate substitution.** Swapping a learned model for a declared component under a reviewed
  contract: applicability, out-of-distribution detection, determinism and derivatives.
- **A component registry with named-contract selection and a compliance harness**
  ([#30](https://github.com/vijaysm/fuse/issues/30)), which surrogate substitution builds on.

## Physics components

- **Ready-made physics modules on physics-kit**: diffusion and reaction-diffusion modules wrapped as
  FUSE components, the FE point locator and transfer backend, and the Galerkin projection, starting
  from the `physics-modules` branch.
- **physics-kit limits** recorded in `docs/dev/physics-kit.md`: multi-rank Dirichlet elimination,
  the 3-D nonlinear ladder, sub-entity DOF maps.

## Meshes, remap and partitioning

- **A stable cross-rank field-entry identity** below the per-dimension mesh global id
  ([#31](https://github.com/vijaysm/fuse/issues/31)).
- **MOAB remap coverage**: cross-placement remap and planar or volume high-order TempestRemap
  methods, which refuse today, and the MOAB-backend parallel-remap harnesses not yet ported.
- **Moving-least-squares** conservative and multi-rank remap; distributed nodal-to-nodal remap;
  degree-3 space-time projection.
- **Partitioning**: the coarse-projected RCB path and pole-cap / face-aware handling
  (`docs/dev/partitioning.md`); ghost layers across a repartition and field hand-off after migration
  (`docs/dev/native-mesh.md`).
- **4-D intersection** for moving meshes.
- **Supermesh test strength**: the three broad-phase mutations that survive
  ([#42](https://github.com/vijaysm/fuse/issues/42)) and a rectilinear per-axis fast path with an
  on/off switch.

## GPU and performance

- **Device supermesh clipping** ([#15](https://github.com/vijaysm/fuse/issues/15), PR #60).
- **Bitwise-reproducible cusolverRf fluid solve** ([#13](https://github.com/vijaysm/fuse/issues/13),
  PR #59) and the IQN-IMVJ default measured on the device leg
  ([#39](https://github.com/vijaysm/fuse/issues/39)).
- **HIP and SYCL** back ends (only Kokkos CUDA has run), a device-capable linear-algebra backend, and
  published performance and scaling measurements.

## Transports and launch modes

- **Accept/connect** on MPI libraries whose dynamic process management is unreliable
  ([#14](https://github.com/vijaysm/fuse/issues/14)): vendor reports and a fallback launch path.
- **LowFive** beyond the one graph shape validated today, and connecting by `service_name`.

## Restart

- **XDMF sidecar and NetCDF-UGRID writers** for restart files.
- **Accelerator state in restart points** for every accelerator (some refuse with
  `E-RESTART-ACCEL-NOT-IMPLEMENTED`).

## Python

- **pfuse bindings for the MOAB mesh backend** ([#36](https://github.com/vijaysm/fuse/issues/36)).
- **Python-authored implicit components** for the Newton-Krylov iteration
  ([#37](https://github.com/vijaysm/fuse/issues/37)).
- **A cffi shim over the C ABI** for Python users who do not need the C++ model.

## Code health and the parent trees

- **Retire `upstream/karma`** once the pieces FUSE needs are ported
  ([#88](https://github.com/vijaysm/fuse/issues/88)), and the remaining `upstream/soma` files.
- **Split the largest runtime sources** (`src/runtime/runner.cpp`, `src/runtime/iteration.cpp`) along
  the seams their sections already mark.
- **Debugging aids** listed in `docs/dev/debugging.md`: start-in-debugger and signal handlers.
- **Run the mutations themselves in CI** (nightly), not only the anchor check; run clang-tidy and
  clang-format in CI, which the conventions already describe as authoritative.

## Continuous integration

- **Tier 2 and tier 3** (MOAB, PETSc) and HDF5 from a conda-forge environment with one consistent MPI
  ([#80](https://github.com/vijaysm/fuse/issues/80)).
- **Clang and macOS** legs, and a **device** leg on a GPU runner.
- **LowFive and multi-executable launch** legs.
