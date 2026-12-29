# Mutation evidence -- `backend-supermesh_update`

Run 2026-12-23 against build `build`. Regenerate with `tools/mutate.py --write-log`; do not edit.

| Mutation | File | Outcome | Killed by |
|---|---|---|---|
| `supermesh-update-trusts-the-global-id` -- A cell is kept only when its simplices are bitwise the ones the map was built from. Matching on the global id alone keeps the row of a cell that moved, which is a plausible map for a mesh that no longer exists. | `src/backend/supermesh.cpp` | **KILLED** (test fails) | `backend.supermesh_update` |
| `supermesh-update-source-keeps-the-moved-columns` -- update_source drops the old entries of every source cell that changed before it adds the rebuilt ones. Keeping them counts the moved cell's overlap twice. | `src/backend/supermesh.cpp` | **KILLED** (test fails) | `backend.supermesh_update` |
| `supermesh-update-keeps-a-renumbered-row-unsorted` -- A renumbering of the source cells permutes a row's kept columns, and the full build lists them ascending. Without the sort the entries are the right ones in an order that changes the summation, so the applied field is no longer bitwise the full build's. | `src/backend/supermesh.cpp` | **KILLED** (test fails) | `backend.supermesh_update` |

**3 killed / 3 total.**
