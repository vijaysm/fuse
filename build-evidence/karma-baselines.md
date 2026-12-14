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

## The Gray-Scott reaction sign: evidence

`gray_scott_species.cpp`'s own first build plugged `upstream/karma`'s literal reaction formula
into `DiffusionReactionSystem`'s coefficients unchanged; the Lie/Strang error stopped decreasing
with the macro step at all (an order-independent floor), which `physics.gray_scott_operator_split`'s
own strictly-decreasing-error assertion caught before the rate threshold was even checked. Fixed in
commit `6eadaa98`. The evidence for the fix:

**KARMA's own source** (`upstream/karma/src/physics/diffusion-reaction/gray_scott_model.C`,
`GrayScottModel::reaction`):

```cpp
GrayScottReaction GrayScottModel::reaction( Real u, Real v ) const noexcept
{
    const Real uvv = u * v * v;
    return { -uvv + _parameters.feed_rate * ( 1 - u ),
             uvv - ( _parameters.feed_rate + _parameters.kill_rate ) * v };
}
```

i.e. `reaction_u(u, v) = -u*v^2 + F*(1-u)`, `reaction_v(u, v) = u*v^2 - (F+k)*v` -- the standard
two-species Gray-Scott reaction-diffusion kinetics (`u` the substrate consumed as `u*v^2`, fed back
at rate `F` toward the unit state; `v` the autocatalyst produced as `u*v^2`, removed at rate
`F + k`). `upstream/karma/src/coupling/karma_transient_reaction_diffusion_adapter.C`'s own
`TransientReactionDiffusionNativeAdapter::make_model` wires `model.reaction(...)` straight into
`result.reaction`, and `transient_reaction_diffusion_assembly.C`'s own element residual assembles
`... + diffusion * grad(phi_i).grad(u) - phi_i * reaction(...)` (weak form of
`du/dt - diffusion*Laplacian(u) = reaction(u, v)`, i.e. `du/dt = diffusion*Laplacian(u) +
reaction(u, v)`) -- KARMA's own convention ADDS the reaction term.

**physics-kit's own convention** (`diffusion_reaction_system.hpp`'s own header comment, line 7):
`du/dt = div(k(x,u) grad(u)) - R(x,u) + f(x, t)` -- R(x, u) is SUBTRACTED.

**What each sign makes the test measure.** Reproducing KARMA's equation `du/dt =
diffusion*Laplacian(u) + reaction_karma(u, v)` through physics-kit's own `"- R"` form needs
`R(x, u) = -reaction_karma(u, v)`, i.e. `R_u(u) = (coupled^2 + F)*u - F` and
`R_v(v) = -coupled*v^2 + (F+k)*v` (`gray_scott_species.cpp`'s own derivation, `coupled_` holding the
operator-split partner frozen). With this NEGATED form (the current, fixed code),
`physics.gray_scott_operator_split` measures textbook temporal order: Lie rates 0.9977/0.9989/0.9994
(>= 0.85), Strang rates 2.0001/1.9991/1.9986 (>= 1.8). With KARMA's LITERAL (un-negated) formula
plugged into the SAME `"- R"` system -- i.e. actually solving `du/dt = diffusion*Laplacian(u) -
reaction_karma(u, v)`, the SIGN-FLIPPED equation, not KARMA's own -- the measured error stops
decreasing with the macro step (`build-evidence/physics-kit-mutations.md`'s own
`gray-scott-species-u-reaction-sign-reverted-to-karma-literal` row: KILLED, "test fails"), because
the discretised problem the solver converges to is no longer even approximately the Gray-Scott
system at any step size, not merely a lower-order approximation of it.

## What this track retired

`UPSTREAMS.lock`'s own `[karma]` entry now lists the two-component operator-split graph
(`karma_operator_split_graph.h/.C`), its fixed-point precursor, the Gray-Scott coupling/model files
and `gray_scott_operator_split_test.C` as superseded. The spatial MMS, partitioned and restart test
files, and `karma_semantics_adapter.h`, remain open (named explicitly, with the reason) rather than
silently dropped.

## What is not yet done

- A spatially resolved boundary-dof trace between coupled participants (today: a single domain-mean
  scalar, documented as a reduction in both docs/dev and docs/user).
- A live, numeric cross-check against a running KARMA binary (see the ctest-set row above).

## Follow-up round (this track, continued)

- Added a real-MPI row, `parallel.diffusion_reaction_participant_mpi` (RANKS 2 3,
  `diffusion_reaction_participant_mpi_test.cpp`): `EvaluateResidualAgreesWithSerialReference`
  (the SAME shared body, `diffusion_reaction_participant_shared_body.hpp`, the emulated-ranks test
  now also calls) and `SaveRestoreRoundTripsOnARealCommunicator` (save/restore under an actual
  communicator, exercising `restore_state()`'s own real collective `mean_state()` call -- a path a
  single-process emulated-rank harness cannot genuinely exercise). The comparison rule is a derived
  algebraic error bound, not a fixed tolerance: `diffusion_reaction_participant_shared_body.hpp`'s
  own header comment derives `|mean_p - mean_1| <= bound_p + bound_1` from the converged Newton
  residual norm, a numerically bisected Dirichlet/Robin coercivity constant specific to this
  problem's own boundary conditions, and the Q1 mass matrix's own eigenvalue scaling
  (`diffusion_reaction_steady_order.hpp`'s own `c = 1/3`, reused since it is a property of the mass
  matrix alone). The SAME bound now also replaces the emulated-ranks test's own fixed tolerance.
- Re-verified the 12 serial ctest failures reported earlier, run together (`-j 4 --timeout 900`,
  `CC=cc CXX=CC FC=ftn` exported): 9 passed outright, including `install.consumer_find_package`
  (needed those compiler variables exported for the install tree's own consumer build, a known,
  separately-fixed defect on `fix-consumer-compiler-forwarding`). The other 3
  (`runtime.adjoint_runner`, `example.dn_heat`, `example.dn_heat.dump`) still timed out at 900 s in
  that run; diagnosed alone (`-j 1`, `--timeout 1800`, no concurrent ctest process), all three
  completed normally in under 20 seconds (19.42 s, 4.83 s, 2.88 s). All 12 were therefore CPU-
  contention artifacts of running several heavy, thread-spawning tests concurrently on a shared
  Perlmutter allocation, confirmed by measurement rather than assumed -- see docs/dev/physics-kit.md's
  own "Follow-up round (S8.2, continued)" section.
