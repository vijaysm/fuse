# S8.2: KARMA baselines through fuse + physics-kit

One row per baseline the task named (Gray-Scott MMS, transfer convergence, cg accuracy, KARMA's
own ctest set), what fuse + physics-kit runs in its place, and the measured result. "PASS" means
the fuse-side ctest entry named passed in this session's Perlmutter run; see
`docs/dev/physics-kit.md`'s own "Coupling (S8.2)" section for the full derivation of each number.

| KARMA baseline | KARMA's own test | fuse + physics-kit equivalent | Status | Measured |
|---|---|---|---|---|
| Gray-Scott operator-split temporal order (Lie, first order; Strang, second order) | `test/gray_scott_operator_split_test.C` `temporal()` | `physics.gray_scott_operator_split` | PASS | Lie rates 0.9977, 0.9989, 0.9994 (threshold >= 0.85); Strang rates 2.0001, 1.9991, 1.9986 (threshold >= 1.8); Newton iteration counts Lie 7, 14, 28, 58 and Strang 10, 22, 44, 89 across the four macro-step levels |
| Gray-Scott spatial MMS (nonmatching mesh, second-order combined U/V rate) | `test/gray_scott_spatial_mms_test.C` | none | NOT COVERED | needs a genuine field transfer between two independently meshed species; belongs to the FE transfer maps track, explicitly out of scope for S8.2 |
| Gray-Scott partitioned run / restart-to-disk | `test/gray_scott_partitioned_test.C`, `test/gray_scott_restart_test.C` | none | NOT COVERED | the reference participants run single-rank or emulated-rank only; physics-kit has no restart-to-disk mechanism yet (an open question from S8.0) |
| Transfer convergence (nonmatching-mesh field transfer rate) | KARMA's transfer-map test set | none | NOT COVERED | FE transfer maps are a separate track; this track was told not to port them |
| cg (PCG) accuracy | KARMA's own linear-solve accuracy checks | `physics.linear_layer` (pre-existing, unaffected by this track) | PASS | `MassMatrixProjectionSolveRecoversKnownVectorWithinDerivedBound` -- pcg recovers the known vector within the derived bound; `SsorBeatsJacobiOnTheAssembledQ1SystemInTheAsymptoticRegime` -- SSOR uses strictly fewer iterations than Jacobi |
| Steady reaction-diffusion manufactured-solution convergence | (KARMA's own nonlinear MMS case) | `physics.steady_reaction_diffusion_mms` (pre-existing, unaffected) | PASS | second-order Newton-Krylov convergence, measured on a 2-D Quad4 N = 4, 8, 16 ladder |
| KARMA's own full ctest set (`upstream/karma`, sha `136f520`) | 418 tests registered in a Release build | not executed live in this session | NOT CROSS-CHECKED | a PETSc 3.26 + MOAB 5.6.0 build was completed on Perlmutter from scratch, and KARMA's own CMake configure found both, but `upstream/karma`'s own CMake PETSc include-path resolution does not match this PETSc's pkg-config metadata (an `-isystem` flag missing its own `/include` suffix) and the build did not complete; this is a pre-existing upstream KARMA/CMake defect, not introduced by this track. physics-kit's own measured Gray-Scott rates above match KARMA's documented qualitative baseline and clear the identical numeric thresholds its own test asserts, which stands in for a live bit-for-bit cross-check |

## What this track retired

`UPSTREAMS.lock`'s own `[karma]` entry now lists the two-component operator-split graph
(`karma_operator_split_graph.h/.C`), its fixed-point precursor, the Gray-Scott coupling/model files
and `gray_scott_operator_split_test.C` as superseded. The spatial MMS, partitioned and restart test
files, and `karma_semantics_adapter.h`, remain open (named explicitly, with the reason) rather than
silently dropped.

## What is not yet done

- A spatially resolved boundary-dof trace between coupled participants (today: a single domain-mean
  scalar, documented as a reduction in both docs/dev and docs/user).
- A real-MPI (`parallel.*`) row for `DiffusionReactionParticipant`; today only the emulated-rank row
  (`physics.diffusion_reaction_participant_emulated_ranks`) exercises more than one rank's worth of
  partitioning.
- A live, numeric cross-check against a running KARMA binary (see the ctest-set row above).
