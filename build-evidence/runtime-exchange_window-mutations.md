# Mutation evidence -- `runtime-exchange_window`

Run 2026-12-30 against build `build-exp`. Regenerate with `tools/mutate.py --write-log`; do not edit.

| Mutation | File | Outcome | Killed by |
|---|---|---|---|
| `exchange-window-fresh-flux-read-one-sweep-late` -- A channel that is not lagged is read by its consumer in the same sweep. Leaving the previous sweep's data in place still converges, but the flux then conserves only at convergence. | `src/runtime/exchange_window.cpp` | **KILLED** (test fails) | `runtime.exchange_window` |
| `exchange-window-interval-weights-shifted` -- The spline is fitted to running totals, so an interval's weight is the sum over the totals after it. Starting the sum one total early hands over a different flux. | `src/runtime/exchange_window.cpp` | **KILLED** (test fails) | `runtime.exchange_window` |
| `exchange-window-delivers-one-degree-less` -- A line per consumer step is the least that gives fourth order. One degree less is the mean, which still conserves and is second order. | `src/runtime/exchange_window.cpp` | **KILLED** (test fails) | `runtime.exchange_window` |
| `exchange-window-spline-one-degree-less` -- The totals of a flux of degree p need a spline of degree p + 1. | `src/runtime/exchange_window.cpp` | **KILLED** (test fails) | `runtime.exchange_window` |
| `exchange-window-carry-sign` -- The defect carried into the next window is what was sent minus what was applied. | `src/runtime/exchange_window.cpp` | **KILLED** (test fails) | `runtime.exchange_window` |
| `exchange-window-rows-not-reserved` -- run_window() allocates nothing because create() sizes every buffer. Without the reserve the results are the same and the first windows allocate. | `src/runtime/exchange_window.cpp` | **KILLED** (test fails) | `runtime.exchange_window` |

**6 killed / 6 total.**
