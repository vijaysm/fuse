# Mutation evidence -- `min-iterations`

Run 2026-12-23 against build `build`. Regenerate with `tools/mutate.py --write-log`; do not edit.

| Mutation | File | Outcome | Killed by |
|---|---|---|---|
| `min-iterations-not-read-by-the-convergence-decision` -- An ordinary region is declared converged as soon as its criterion is met, whatever min_iterations says, so members that predict sweep 0 end it with nothing solved. | `src/runtime/iteration.cpp` | **KILLED** (test fails) | `verification.iteration` |
| `min-iterations-accelerator-keeps-the-predicted-sweep` -- The accelerator and the ResidualRelative reference count sweeps from 0 again, so the predicted sweep enters the secant history (IQN-ILS then returns to the prediction every sweep) and a zero first residual becomes the reference. | `src/runtime/iteration.cpp` | **KILLED** (test fails) | `verification.iteration` |
| `min-iterations-range-not-checked` -- min_iterations above max_iterations is accepted, and the region then runs to max_iterations and is never declared converged. | `src/runtime/checkpoint_support.cpp` | **KILLED** (test fails) | `verification.iteration` |
| `min-iterations-window-coupler-ignores-it` -- The direct window driver ends a window on the first sweep that meets the criterion, whatever min_iterations says. | `src/runtime/window_coupler.cpp` | **KILLED** (test fails) | `runtime.window_coupler` |
| `min-iterations-not-read-by-a-window-scoped-region` -- A window-scoped region under the Runner is declared converged as soon as its criterion is met, whatever min_iterations says. | `src/runtime/iteration.cpp` | **KILLED** (test fails) | `runtime.window_runner` |

**5 killed / 5 total.**
