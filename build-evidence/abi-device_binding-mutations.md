# Mutation evidence -- `abi/device_binding`

Run 2026-11-28 against build `fix-27-mutate`. Regenerate with `tools/mutate.py --write-log`; do not edit.

| Mutation | File | Outcome | Killed by |
|---|---|---|---|
| `device-binding-env-precedence-dropped` -- the KOKKOS_DEVICE_ID environment variable is never consulted, so a --kokkos-device-id= argument wins even when the variable is also set, inverting the documented precedence (docs/user/environment.md) | `include/fuse/abi/device_binding.hpp` | **KILLED** (test fails) | `abi.device_binding` |

**1 killed / 1 total.**
