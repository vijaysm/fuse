## What this changes

<!-- One or two sentences. Reference the issue: "Fixes #N". -->

## How it was tested

<!-- The ctest rows or commands you ran. If the change touches an optional feature that CI does not
build (MOAB, PETSc, HDF5, LowFive, pfuse, device), say which configuration you built it in. -->

## Checklist

- [ ] The static gates pass (`CONTRIBUTING.md`, "Static gates").
- [ ] New refusals have a test that fires them and checks the `E-...` code; tests that expect a throw carry the `throws` label.
- [ ] A changed checked operator has a killed mutation recorded under `build-evidence/`.
- [ ] `docs/` describes the new behaviour; plans went to `ROADMAP.md`, not `docs/user/`.
- [ ] Generated ABI files were regenerated with `python3 tools/gen-abi.py --write`, not edited by hand.
