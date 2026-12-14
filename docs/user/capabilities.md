# What FUSE can do

FUSE couples multiphysics and multiscale simulations: components exchange fields over a compiled,
deadlock-checked schedule, on one process or many MPI ranks, in one executable or several. This page
summarises each capability area with one measured result and points to the page that documents it.
Every figure on this page and in the guide comes from a run of the examples, tests or the figure
drivers in `tools/figures/drivers`; the data and the plotting script are in the repository
([Reproducing the figures](examples.md#reproducing-the-documentation-figures)).

## Coupling algorithms

Explicit (lagged) coupling, and implicit iteration regions solved to a fixed point by Picard
iteration, constant or Aitken under-relaxation, secant and Steffensen updates, or the interface
quasi-Newton methods IQN-ILS and IQN-IMVJ with a QR column filter. A region can instead be solved by a Jacobian-free Newton-Krylov
method (native or PETSc), with a declarable predictor (`AdvanceOnce`, `PreviousWindowValue`,
`Extrapolate`) from which the rollback requirement is derived. Components with incommensurate steps
are coupled over a time window with Jacobi or Gauss-Seidel sweeps.

![fsi_channel: sweeps per time step with IQN-ILS and IQN-IMVJ over a 180-step run](figures/coupling-fsi-sweeps.png)

*`example.fsi_channel`, 180 steps: IQN-ILS needs 4014 sweeps in total and 33 at the step nearest the
beam's first natural period (worst 38); IQN-IMVJ, the default, needs 1709 in total, 6 at that step
and at most 18 (the cold start).* Pages: [Runtime](runtime.md), [Convergence](convergence.md),
[Coupling windows](coupling-windows.md), [FSI channel](fsi-channel.md),
[Dirichlet-Neumann heat](dn-heat.md).

## Field transfer and meshes

A dependency-free supermesh (intersection-based) conservative remap on unstructured 1-D, 2-D and
3-D meshes, with a bounding-volume-hierarchy broad phase on the host; MOAB with TempestRemap for
high-order remap on the sphere; consistent interpolation and its conservative transpose for nodal
interfaces; moving least squares for point clouds; and, in physics-kit, finite-element transfer by
consistent interpolation, row-lumped conservative transfer and Galerkin L2 projection, each with a
partitioned form for independently decomposed meshes.

![Supermesh conservative remap: L2 error against mesh spacing in 2-D and 3-D](figures/transfer-supermesh-order.png)

*Observed order of accuracy of the supermesh remap on non-matching pairs: 1.05 in 2-D and 1.06 in
3-D, the expected first order of a cell-average remap.* Pages: [Transfer maps](transfer-maps.md),
[Geometry](geometry.md), [Interface transfer](interface-transfer.md),
[FE field transfer](fe-field-transfer.md), [Point-cloud remap](point-cloud-remap.md),
[Meshes](meshes.md).

## Linear and nonlinear solvers, time integration, physics-kit

Distributed vectors and sparse matrices with ghost exchange in double or single precision; GMRES and
preconditioned conjugate gradients generic over the element type with reductions in double; Jacobi
and SSOR preconditioners; Jacobian-free Newton-Krylov with tolerances scaled to the unit roundoff of
the element type; DIRK, Rosenbrock, explicit Runge-Kutta and SSP integrators; and physics-kit, a
finite-element layer (degree-of-freedom maps, assembly, boundary conditions, diffusion-reaction
systems, Lie and Strang operator splitting).

![Temporal order of DIRK, Rosenbrock and physics-kit Crank-Nicolson](figures/solvers-temporal-order.png)

*Measured temporal order: ESDIRK3(2)4L[2]SA and ROS3P approach 3 (2.99 and 2.98 at the smallest
steps), physics-kit Crank-Nicolson 2.00-2.02.* Pages: [Linear algebra](linear-algebra.md),
[Time integrators](integrators.md), [Number types](number-types.md), [physics-kit](physics-kit.md),
[Gray-Scott](gray-scott.md).

## Runtime, restart and languages

Restart to disk in HDF5, serial or collective MPI-IO, with a layout keyed by global id that can be
read back at a different rank count; refusal of a restart point while an externally driven
participant is suspended mid-period (`E-RESTART-MID-PERIOD`). Participants in C, Fortran and Python
(pfuse, including restart, MPI and the native mesh backend); provider plugins; several executables
coupled through MPI where the MPI library supports it.

![pfuse restart round trip: straight-through run against write, restore and resume](figures/runtime-restart-roundtrip.png)

*`python/examples/restart_roundtrip.py`: writing a restart point at period 10, restoring it and
resuming gives a trajectory bit-identical to the straight-through run at every period.* Pages:
[Restart](restart.md), [Python](python.md), [C ABI](c-abi.md), [Fortran](fortran.md),
[Multiple executables](multiple-executables.md), [Build](build.md).

## Figure gallery

| Figure | Measured result | Page |
|---|---|---|
| [IQN-ILS vs IQN-IMVJ sweeps](figures/coupling-fsi-sweeps.png) | 33 -> 6 sweeps at the near-resonance step | [FSI channel](fsi-channel.md) |
| [WindowCoupler self-convergence](figures/coupling-window-convergence.png) | order 1.999-2.000, and 2.01-2.09 with B Fixed (7:13 incommensurate pair) | [Coupling windows](coupling-windows.md) |
| [Newton predictors](figures/coupling-predictor-iterations.png) | 4 Newton steps per period for all three predictors | [Runtime](runtime.md) |
| [dn_heat residual histories](figures/coupling-dn-heat-residuals.png) | Picard 734, Aitken 46, IQN-ILS 10 sweeps, Newton 4 steps | [Dirichlet-Neumann heat](dn-heat.md) |
| [Supermesh order of accuracy](figures/transfer-supermesh-order.png) | 1.05 (2-D), 1.06 (3-D) | [Geometry](geometry.md) |
| [FE transfer methods](figures/transfer-fe-methods.png) | orders 1.93 (consistent), 1.58 (row-lumped), 1.92 (Galerkin) | [FE field transfer](fe-field-transfer.md) |
| [FE transfer field snapshot](figures/transfer-fe-field-snapshot.png) | 16x16 source to 25x25 target | [FE field transfer](fe-field-transfer.md) |
| [GMRES and PCG residuals](figures/solvers-gmres-pcg-residuals.png) | double and float, 4 MPI ranks | [Linear algebra](linear-algebra.md) |
| [Newton-Krylov residuals](figures/solvers-newton-krylov-residuals.png) | double 20 steps to 5.95e-10, float 18 steps to 2.41e-04 | [Linear algebra](linear-algebra.md) |
| [Temporal order](figures/solvers-temporal-order.png) | 3 (DIRK, Rosenbrock), 2 (Crank-Nicolson) | [Time integrators](integrators.md) |
| [Lie and Strang splitting](figures/solvers-gray-scott-splitting.png) | order 0.998-0.999 and 1.999-2.000 | [physics-kit](physics-kit.md) |
| [Gray-Scott pattern](figures/solvers-gray-scott-pattern.png) | variance of v 2.473e-04 at t = 400 | [Gray-Scott](gray-scott.md) |
| [Restart round trip](figures/runtime-restart-roundtrip.png) | bit-identical over 20 periods | [Restart](restart.md) |
| [Restart at a different rank count](figures/runtime-restart-rank-change.png) | difference 0.0 for 36 write/read combinations | [Restart](restart.md) |

## Known limits

- The device supermesh clip (issue #15) is verified on an NVIDIA A100 and on a CPU build's device
  execution space; HIP and SYCL builds have not been run. Its weights agree with the host path to a
  few ulps, not bitwise (geometry.md, "The device clip").
- Time integrators address their state through spans in one process; the transient
  diffusion-reaction system in physics-kit refuses more than one rank
  (`E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED`).
- A restart point does not save the one-period delivery buffer of an ordinary explicit channel, and
  the collective writer refuses the scalars `write_restart_point()` writes, so collective restart
  goes through `Runner::write_restart_fields()` directly ([Restart](restart.md)).
- The installed package does not export `fuse::restart_io`; restart-to-disk from a consumer project
  needs FUSE's build tree ([Build](build.md)).
- pfuse does not bind the MOAB backend or Python-authored implicit components.
- Coupling across executables by `MPI_Comm_accept`/`MPI_Comm_connect` fails on Cray MPICH and is
  turned off by the configure-time probe there ([Multiple executables](multiple-executables.md)).
- The physics-kit point locator is a linear scan over the elements.
- With two Fixed members that both straddle several windows, `WindowCoupler` measures order 1, not
  2 ([Coupling windows](coupling-windows.md)).
