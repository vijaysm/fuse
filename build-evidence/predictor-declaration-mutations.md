# Mutation evidence -- `predictor-declaration`

Run 2026-11-28 against build `predictor-declaration-nompi`. Regenerate with `tools/mutate.py --write-log`; do not edit.

| Mutation | File | Outcome | Killed by |
|---|---|---|---|
| `predictor-rollback-required-ignored` -- verify_rollback_support() checks supports_rollback() even when rollback_required is false, re-refusing a Direct region whose predictor is not AdvanceOnce | `src/runtime/checkpoint_support.cpp` | **KILLED** (test fails) | `runtime.checkpoint` |
| `predictor-unsupported-gate-disabled` -- verify_iteration_region() never raises E-ITER-PREDICTOR-UNSUPPORTED, silently admitting a non-Newton or window-scoped region with a predictor other than AdvanceOnce | `src/runtime/checkpoint_support.cpp` | **KILLED** (test fails) | `runtime.checkpoint` |
| `direct-mutation-check-disabled` -- evaluate_region_residual_direct() never compares Provides storage before/after evaluate_residual(), admitting a Direct member that mutates its own registered output as a side effect | `src/runtime/fixed_point_residual.cpp` | **KILLED** (test fails) | `runtime.newton_direct` |
| `function-error-swallowed-as-nonconvergence` -- run_region_newton() never special-cases NewtonStatus::DivergedFunctionError, letting it fall into the ordinary non-convergence branch, which (with abort_on_nonconvergence left at its default) proceeds to the committing sweep anyway -- re-admitting the latent bug this track found and fixed alongside E-NEWTON-DIRECT-MUTATION (docs/dev/newton-krylov.md Sec. 12.5's own 'latent bug' paragraph). Anchor includes the two preceding comment lines (unique to the ordinary, non-window site -- run_region_newton_window() has the identical `if` but a different, shorter comment) so this mutates only the site NewtonDirect's own test exercises. | `src/runtime/iteration.cpp` | **KILLED** (test fails) | `runtime.newton_direct` |

**4 killed / 4 total.**
