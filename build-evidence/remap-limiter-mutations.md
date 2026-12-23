# Mutation evidence -- `remap-limiter`

Run 2026-12-23 against build `build`. Regenerate with `tools/mutate.py --write-log`; do not edit.

| Mutation | File | Outcome | Killed by |
|---|---|---|---|
| `remap-limiter-mass-not-put-back` -- The clipped mass is measured and dropped, so a conservative channel delivers bounded values with the wrong integral. | `src/num/remap_limiter.cpp` | **KILLED** (test fails) | `num.remap_limiter` |
| `remap-limiter-nan-spreads` -- One NaN among the target values makes the room NaN, and the redistribution then sets every sound value to its bound. | `src/num/remap_limiter.cpp` | **KILLED** (test fails) | `num.remap_limiter` |
| `remap-limiter-mass-put-back-the-wrong-way` -- Mass clipped off the top is spread towards the lower bounds: the values stay bounded and the integral error doubles instead of closing. | `src/num/remap_limiter.cpp` | **KILLED** (test fails) | `num.remap_limiter` |
| `remap-limiter-shortage-of-room-accepted` -- Where the targets have no room for the clipped mass, the call returns success with the integral short. | `src/num/remap_limiter.cpp` | **KILLED** (test fails) | `num.remap_limiter` |
| `remap-limited-flag-not-applied` -- The Runner resolves the limiter and never runs it, so a channel that asks for bounded values gets the map's overshoot. | `src/runtime/runner.cpp` | **KILLED** (test fails) | `verification.remap_limited` |
| `remap-limited-partial-sum-on-several-ranks` -- The assured sum is accepted on a placement of several ranks, where each would balance its own share only and the result would depend on the partition. | `src/runtime/runner.cpp` | **KILLED** (test fails) | `verification.remap_limited` |

**6 killed / 6 total.**
