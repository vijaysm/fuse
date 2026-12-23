# Mutation evidence -- `iterate-bounds`

Run 2026-12-23 against build `build`. Regenerate with `tools/mutate.py --write-log`; do not edit.

| Mutation | File | Outcome | Killed by |
|---|---|---|---|
| `iterate-bounds-not-applied` -- The clipped value is computed and dropped, so the component is fed the accelerator's own excursion. | `src/runtime/iteration.cpp` | **KILLED** (test fails) | `verification.iterate_bounds` |
| `iterate-bounds-not-widened` -- The clip uses the declared interval alone. Where the components return values outside it, the iterate is held away from the fixed point and the region runs to max_iterations or stops at another answer. | `src/runtime/iteration.cpp` | **KILLED** (test fails) | `verification.iterate_bounds` |
| `iterate-bounds-window-history-not-restarted` -- The widened interval is never reset, so it starts at [0, 0] instead of the declared bounds and clips entries the declaration allows. | `src/runtime/iteration.cpp` | **KILLED** (test fails) | `verification.iterate_bounds` |
| `iterate-bounds-unknown-field-ignored` -- A bound whose name matches nothing is dropped instead of refused, so a misspelt field runs unbounded and looks bounded. | `src/runtime/iteration.cpp` | **KILLED** (test fails) | `verification.iterate_bounds` |

**4 killed / 4 total.**
