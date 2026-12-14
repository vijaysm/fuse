# Distributed linear algebra containers

`fuse::linalg::DistVector` and `fuse::linalg::DistSparseMatrix`
(`include/fuse/linalg/{dist_vector,dist_sparse_matrix,comm}.hpp`) are the
row-distributed vector and sparse matrix a native Krylov solver (PCG,
PGMRES(m)) and an exact Schur-complement solve are built on. Neither type
names MPI: communication is injected through two small interfaces,
`Reducer` and `GhostExchanger`, with a serial implementation of both that
needs no MPI symbol at all and an MPI implementation
(`src/linalg/comm_mpi.cpp`) behind the same two abstract classes.

## Two levels: storage and exchange, and vector algebra

`DistVector` is `fuse::linalg::BasicDistVector<double>`. `BasicDistVector<T>`
itself is open to any trivially copyable `T` -- an index, a mixed struct
of an id and a weight, a double -- for construction,
`data()`/`owned_size()`/`ghost_size()`/`size()`, `update_ghosts()`,
`copy_from()` and `set_zero()`: these move or zero `T`'s bytes with no
arithmetic on them, the same "an operation that only moves values moves
the limbs" posture `Reducer::allgather`'s int64 overload already takes.
The arithmetic methods -- `axpy`, `scale`, `dot`, `norm2`, `norm_inf` --
are defined only where a cross-rank reduction of `T` exists: `double` and
`float`, named by `BasicDistVector`'s own `VectorAlgebraElement<T>`
concept (`dist_vector.hpp`) so that widening it further is editing one
definition, not re-declaring every arithmetic method. A `BasicDistVector<
std::int64_t>` compiles and exchanges; calling `.dot()` on one does not.

**Float reductions widen to `double`, reuse the existing `Reducer`, and
return `double`.** `fuse::linalg::Reducer::sum`/`max` (`comm.hpp`) are
`double`-typed alone; `dot`/`norm2`/`norm_inf` on a `BasicDistVector<
float>` cast every element to `double` BEFORE any arithmetic (a binary32
value's 24-bit significand needs at most 24 + 24 = 48 bits for an exact
product, inside binary64's own 53-bit significand, with binary32's own
exponent range entirely inside binary64's, for every finite operand pair
-- `dist_vector.hpp`'s own `VectorAlgebraElement` comment has the full
derivation), accumulate in `double`, and reduce through the SAME
`sum`/`max` a `double` vector already uses -- no new `Reducer` virtual.
For `T = double` this cast is the identity, so the `double` path is
UNCHANGED bit for bit. Both methods return `double` regardless of `T`: a
caller compares the accumulated value against a tolerance in the
precision it was computed in, converting to `T` itself only if it wants
to. `axpy`/`scale` stay elementwise in `T` -- no cross-entry accumulation
exists for widening to protect, so each entry takes the same one rounding
in `T`'s own precision either way.

## Krylov solvers and preconditioners: the basis in T, the dense part in double

`gmres()`/`pcg()` (`gmres.hpp`/`pcg.hpp`), the `LinearOperator`/
`Preconditioner` concepts (`operator.hpp`/`preconditioner.hpp`), and
`BasicIdentityPreconditioner`/`BasicJacobiPreconditioner`/
`BasicSsorPreconditioner` (`preconditioner.hpp`) are templates on an
element type `T` in `{double, float}`, `T` deduced from the
`BasicDistVector<T>&` arguments exactly as `axpy`/`scale`/`dot` already
deduce it. `MatrixFreeOperator`, `IdentityPreconditioner`,
`JacobiPreconditioner`, `SsorPreconditioner` remain the `T = double`
aliases every existing caller already spells, so no caller names `T`
itself.

The Krylov basis lives in `T`; the dense bookkeeping around it stays in
`double` regardless of `T`. Every basis vector, iterate, residual
vector, and preconditioner application is stored and computed in `T` --
the same "one rounding, in `T`'s own precision, at the point a double
coefficient multiplies a `T` vector" posture `axpy`/`scale` already take
(the section above). `gmres()`'s own Hessenberg matrix, its Givens
rotations, and its residual estimate; `pcg()`'s `alpha`, `beta`, and the
two inner products that produce them; both solvers' stopping-test
comparisons and `gmres()`'s small triangular solve -- all of these stay
`std::vector<double>`/`double`, unconditionally on `T`, so a `T = double`
caller's bit pattern is the SAME one the untemplated solvers produced.

`test/linalg/gmres_pcg_float_test.cpp`'s `KrylovFloatAttainableAccuracy`
suite is also where this split's own correctness is checked: holding the
Hessenberg or the Givens rotations in `T` instead of `double` does not
change the residual floor an ill-conditioned float solve eventually
reaches (the stopping test always recomputes the residual rather than
trusting the recurrence alone, so a less precise correction step still
arrives at the same floor), but it does change how many iterations the
correction step needs to get there -- 59 iterations for one recorded
problem with the Hessenberg in `double`, 65 with it in `T`
(`build-evidence/mutations/linalg-krylov-float.toml`'s own
`krylov-gmres-hessenberg-kept-in-element-type` row).

`default_rel_tol<T>()` and `default_gmres_breakdown_threshold<T>()`
(`krylov_defaults.hpp`) scale `GmresOptions`/`PcgOptions`'s default
tolerance and breakdown threshold with `T`'s own unit roundoff rather
than carrying one `double` literal for every `T`. Both are a ratio of
`T`'s unit roundoff to `double`'s, against a fixed anchor:
`default_rel_tol<T>()` is `1e-10` for `double` (an `if constexpr` branch
keeps this the historical literal, unchanged) and `(1e-12 / u_double) *
u_T` for any other `T` -- `5.3687091200e-04` for `float`;
`default_gmres_breakdown_threshold<T>()` is `(1e-14 / u_double) * u_T`
for every `T`, which reduces to exactly `1e-14` at `T = double` with no
branch needed (`u_T == u_double` there) -- `5.3687091200e-06` for
`float`. `u_T` is `std::numeric_limits<T>::epsilon() / 2` throughout,
the unit roundoff, not `epsilon()` itself. Both are a function template
of `T`, not a member default on the options struct, so a caller who
wants a different value still names `GmresOptions::rel_tol` or
`GmresOptions::gmres_breakdown_threshold` explicitly, in `double`, for
every `T`.

## `BasicDistSparseMatrix<T>`: assembly and ghost pattern unchanged for double

`DistSparseMatrix` is now `BasicDistSparseMatrix<double>`
(`dist_sparse_matrix.hpp`, the X4 stage of the S8 linalg track): the
class is a template on the CSR value type `T`, closed to
`VectorAlgebraElement`'s own two types (`double` and `float` this pass;
extending the list is the same `extern template` edit everywhere else in
this track has made it). `from_triplets` still takes a `Triplet` with a
`double value` -- global assembly (the COO input a caller builds, and
summing duplicate `(row, col)` entries) is UNCHANGED FOR DOUBLE
regardless of the matrix's own `T`, and the summed value is rounded to
`T` exactly once, at assembly, the same "computed in double first, cast
once" discipline `BasicJacobiPreconditioner<T>`/`BasicSsorPreconditioner<T>`
already used before this change (now one step earlier: the matrix itself
carries the already-rounded `T` values, rather than the preconditioner
rounding them per build). The `GhostPattern` `from_triplets` derives is
pure rank/index metadata with no value in it at all, so it is identical
for every `T` -- there is nothing about it `T` could change.

`apply(x, y)` takes and returns `BasicDistVector<T>`: each CSR product
widens its `T` matrix value and `T` vector entry to `double` before
multiplying and accumulating (the SAME widen-before-arithmetic rule
`BasicDistVector<T>::dot`/`norm2` already apply), and the accumulated row
sum is cast back to `T` once, at the end. For `T = double` every one of
those casts is the identity, so `apply()`'s arithmetic over `double` is
bit for bit unchanged from before this stage.

`BasicJacobiPreconditioner<T>`/`BasicSsorPreconditioner<T>` now build
`from_matrix()` a `BasicDistSparseMatrix<T>` matching their OWN `T`,
rather than always a `double` one: the inverse diagonal (Jacobi), or the
diagonal-block CSR values and the sweep diagonal (SSOR), widen the
matrix's already-`T` entries to `double` for the division and the
zero-diagonal check (full precision, no more rounding error than the
division's own), then cast the result to `T` once and store it that way;
every `apply()` call afterwards reads the already-`T` values with no
further cast. Rounding once rather than per application is not
separately mutation-tested: a `static_cast<T>` of a value that never
changes between calls is a pure, deterministic function of that value,
so the two orderings are numerically identical call for call and no test
could observe a difference (`preconditioner.hpp`'s own header comment
carries the full argument). `JacobiPreconditioner`/`SsorPreconditioner`
(the `T = double` aliases) take a plain `DistSparseMatrix` exactly as
before this stage -- every existing call site is source-unchanged.
`test/linalg/dist_sparse_matrix_float_test.cpp` and
`test/parallel/dist_sparse_matrix_float_mpi_test.cpp` exercise a
genuinely distributed, NON-diagonal SPD `BasicDistSparseMatrix<float>`
(the periodic 1-D Laplacian, real `GhostPattern`, 1/2/3 ranks) with both
preconditioners built directly from it -- the diagonal
matrix-free operator `test/linalg/gmres_pcg_float_test.cpp`'s own rows
use is deliberately too simple to exercise ghost exchange or a
non-trivial preconditioner, and this pairing is what does.

## Data layout: owned, then ghost

Every participant's `DistVector` is one contiguous buffer, the OWNED block
first and the GHOST region immediately after it:

```
data()[0 .. owned_size())                 this participant's own entries
data()[owned_size() .. owned_size()+ghost_size())   copies of entries OTHER
                                                     participants own
```

The owned block is in the participant's own local order -- for a
row-distributed problem, local row `i` corresponds to global row
`row_lo + i`. The ghost region has no global-index order of its own; it is
ordered however the `GhostPattern` that built it says, which in practice is
"ascending by global column" (see below), but nothing in `DistVector`
depends on that order being anything in particular. A caller that needs a
specific ghost's value reads `data()[owned_size() + g]` for whichever `g`
its own bookkeeping (typically a `DistSparseMatrix`'s off-diagonal CSR
column indices) names.

This single-buffer layout is what lets `DistSparseMatrix::apply` read `x`
directly with no repacking: the diagonal CSR product indexes
`x.data()[0 .. owned_size())` and the off-diagonal product indexes
`x.data()[owned_size() + g)` for ghost column `g` -- two plain loops over
one buffer, nothing gathered or scattered first.

A ghost is **refreshed on request, not kept continuously in sync**:
`update_ghosts()` is the one operation that changes the ghost region, and
nothing else touches it. A caller that mutates its own owned block and
then reads a peer's ghost value without calling `update_ghosts()` again
sees whatever the LAST update left there, stale or not -- the same
contract `fuse::backend`'s mesh halos and `fuse::transport`'s copy
transport both already use, named here so a caller coming from either of
those is not surprised by a third variant.

## Communication, injected: `Reducer` and `GhostExchanger`

Both are abstract classes in `comm.hpp`, with no third-party type (not
even `mpi.h`) anywhere a public header can see it (`linalg`'s position in
docs/dev/layering.md: it depends on `base` alone). A `DistVector` holds a
`std::shared_ptr<const Reducer>` and a `std::shared_ptr<const
GhostExchanger>` for its whole lifetime, handed in at construction.

* **`Reducer`** is a global combine over whatever set of participants this
  instance was built for: `sum`/`max`, scalar and vectorised, plus
  `rank()`/`size()`. `make_serial_reducer()` is the one-participant
  identity (sum/max of one value is that value); `make_mpi_reducer(comm_f)`
  wraps an `MPI_Allreduce` per call.

* **`GhostExchanger`** answers one question -- "what are my ghosts worth
  right now" -- along a `GhostPattern` (one `(owner_rank,
  remote_local_index)` pair per ghost) that was fixed when the exchanger
  was built. `make_serial_exchanger()` is the zero-ghost case a one-rank
  `DistVector` uses. `make_mpi_exchanger(comm_f, pattern, owned_n)` derives
  the real exchange plan ONCE:

  1. Group this rank's own ghosts by owner (`req_counts`/`req_displs`,
     ascending owner rank) -- this is also the UNPACK map (`fill_index`):
     which ghost slot each grouped request answers.
  2. One `MPI_Alltoall` of those counts against every other rank's own
     tells this rank how many requests it must answer, and from whom
     (`ans_counts`/`ans_displs`).
  3. One `MPI_Alltoallv` of the request VALUES (each one simply
     `remote_local_index` itself -- the pattern already names the owner's
     own local position, no id lookup needed) tells this rank exactly
     which of its OWN owned entries every other rank wants, in the order
     that rank expects them back -- the PACK map (`ans_index`).

  `update()` repeats only the data motion fixed by that plan: pack
  `owned[ans_index[k]]` into a send buffer ordered by
  `ans_counts`/`ans_displs`, one `MPI_Alltoallv`, unpack
  `ghosts[fill_index[k]] = recv[k]`. This is the same two-phase shape
  `src/backend/moab_backend.cpp`'s halo exchange already uses for a
  different entity set; `src/linalg/comm_mpi.cpp`'s own header comment has
  the line-by-line derivation.

A `GhostExchanger::update()` call is COLLECTIVE under MPI: every
participant named anywhere in any participant's pattern must call it when
any one of them does, the same "global collective discipline"
`fuse::partition::detail`'s collectives document for exactly this reason
(docs/dev/partitioning.md). `DistSparseMatrix::apply` calls it exactly
once, at the start, before either local CSR product.

## The byte-and-size exchange: `GhostExchanger::update_bytes`

`update()` moves `double`s; `update_bytes(owned, owned_n, element_size,
ghosts, ghost_n)` moves `element_size`-byte elements along the SAME
pattern, with no arithmetic on them -- `BasicDistVector<T>::update_ghosts()`
calls `update()` for `T = double` (bit for bit the same call this type
made before it became a template) and `update_bytes()` for any other `T`,
passing `sizeof(T)` as `element_size`.

An exchanger that has not implemented `update_bytes()` REFUSES by name
(`E-LINALG-GHOST-EXCHANGER-NO-BYTE-PATH`), never a silent no-op: the
default lives on `GhostExchanger` itself (`comm.hpp`), so every exchanger
written before this method existed -- `BarrierGhostExchanger`
(`test/verification/brusselator_species_core_decomposition_test.cpp`)
among others -- keeps compiling unedited and answers this call with that
refusal rather than appearing to have moved zero bytes on purpose.

Three exchangers implement it: `SerialExchanger` (`src/linalg/
comm_serial.cpp`, the same `ghost_n == 0` invariant `update()` already
checks, independent of `element_size`), `MpiExchanger` (`src/linalg/
comm_mpi.cpp`), and `fuse::test::EmulatedGhostExchanger`
(`test/support/emulated_ranks.hpp`).

**`MpiExchanger`: two separate paths under MPI, neither calling the
other.** `update()` is UNCHANGED from before `update_bytes()` existed --
the same `MPI_DOUBLE`/`exchange_packed()` call, same tested behaviour,
same maximum message size. `update_bytes()` moves `element_size`-byte
elements over a CONTIGUOUS DERIVED DATATYPE
(`MPI_Type_contiguous(element_size, MPI_BYTE, &type)`, committed once per
distinct `element_size` this exchanger is ever asked for and cached for
its whole lifetime, freed in the destructor -- caching avoids a
commit/free pair on every ghost refresh, which matters because a
`BasicDistVector<T>`'s own `T` does not change between refreshes, so the
same `element_size` is looked up every time after the first) in place of
`MPI_DOUBLE`. `ans_counts_`/`ans_displs_`/`req_counts_`/`req_displs_` are
passed to `MPI_Alltoallv` UNCHANGED -- counts of the DERIVED type (each
logically one `element_size`-byte unit), never counts of bytes, so
**no count or displacement is ever multiplied by `element_size`**, and no
new int-overflow condition exists beyond the ELEMENT-count check
`update()` already carries: the largest exchangeable message, in
ELEMENTS, is identical to `update()`'s own limit regardless of
`element_size`.

**One representation, assumed, not validated under MPI.** Every
participant must build `T` with the IDENTICAL size -- `BasicDistVector<T>`'s
own `static_assert(std::is_trivially_copyable_v<T>)` is a per-rank,
compile-time condition, not a cross-rank one, so it cannot catch two
ranks disagreeing about `T`'s own ABI (a heterogeneous build).
`MpiExchanger::update_bytes` does not exchange `element_size` before
using it: nothing under MPI detects a mismatch today. Detecting it would
cost one additional collective per exchanger (an `MPI_Allreduce`/
`MPI_Bcast` of `element_size` over the communicator the exchanger already
holds) -- not implemented at this point.
`fuse::test::EmulatedGhostExchanger::update_bytes` DOES detect it,
because its own rendezvous already delivers every rank's payload (with
its own claimed `element_size` as a prefix) to every rank before any byte
is interpreted, so comparing against rank 0's own claim is the SAME
computation on every rank, never a locally computed condition --
`BasicDistVectorGhostExchange.EmulatedExchangerRefusesAnElementSizeMismatchByCode`
(`test/linalg/basic_dist_vector_test.cpp`) fires this.

**`PackedExchanger` and the device path stay on `double`.** Neither
changes here: `PackedExchanger::exchange_packed`/`exchange_packed_adjoint`
(`comm.hpp`) are a caller-driven pack/unpack-on-your-own-buffer facility
for a device-resident caller (`fuse::backend`'s own ghost exchange and
nodal-remap exchange plan, `comm.hpp`'s own header comment) that packs and
unpacks ITS OWN buffers using `pack_index()`/`unpack_index()` directly --
orthogonal to `BasicDistVector<T>`'s own `update()`/`update_bytes()`, and
nothing above needs it to become element-generic.

## Collective agreement over a `Reducer`

`fuse::linalg::agree_outcome` (`collective_agreement.hpp`) agrees a
per-rank `Result<void>` across every participant a `Reducer` was built
over, the same contract `fuse::agree_outcome`
(`fuse/field/collective_agreement.hpp`) provides over an MPI
communicator's Fortran handle: a collective path never returns on a
locally computed condition, so every rank, the one that refused included,
returns the identical `Failure` -- its `code` the agreed code the caller
names, its `origin_rank` and `origin_code` the lowest-numbered refusing
rank and that rank's own `Failure::code`, its `message` starting with the
origin rank and the refusing-rank count followed by the origin's own
message verbatim.

It is a separate function from `fuse::agree_outcome` because `fuse::field` links only `fuse::base`
and names no `Reducer`, and a caller that links `fuse::linalg` but not `fuse::field` (physics-kit)
needs it. It is built from `Reducer::sum`, `max` and `allgather` alone, so any `Reducer` serves:
the MPI one, the serial one, and the emulated ranks of the tests.

1. Every rank encodes `candidate = refused * (size() - rank())` (`refused`
   is 1.0 on a refusing rank, 0.0 otherwise) and reduces it with `max()`:
   a refusing rank's own `size() - rank()` strictly decreases as `rank()`
   increases, so the maximum over refusing ranks belongs to the smallest
   one -- `origin_rank = size() - max_candidate`, identical on every rank
   from this ONE reduction. `sum(refused)` gives the refusing-rank count
   from a second, independent reduction over the same local value.
2. If the count is zero, every rank returns success with no further
   communication.
3. Otherwise the origin's payload is its code, a NUL and its message; every other rank's payload is
   empty. `max()` over the payload lengths is therefore the origin's length, and every rank
   allgathers that many `int64` values, one per byte. Every rank reads the slice of `origin_rank` and
   splits it at the first NUL; the message is everything after it, byte for byte.

Every reduced quantity is an integer held in a double (0 or 1, a rank count, a byte count), for
which `sum` and `max` are exact. `linalg.collective_agreement` runs the agreement on 1 to 4 emulated
ranks: no refusal, one refusing rank at each position, two refusing ranks with payloads of different
lengths, and messages that are empty, contain a NUL, or contain bytes above 127.

## Emulated ranks

`test/support/emulated_ranks.hpp` runs N ranks as N threads of one process.
`fuse::test::run_emulated_ranks(size, body)` calls `body(rank, reducer)` on each thread with a
`Reducer` whose collective functions block until every rank has made the same call and then return
what the MPI implementation returns for the same arguments, reductions being combined in rank order.
A collective call that cannot complete does not hang: ranks that make different calls, a rank that
leaves its body while others wait for it, and a call not joined within the time limit each end in
one named failure that every waiting rank receives. `linalg.emulated_ranks` checks the reductions,
both gathers and both `alltoallv` overloads against known data on 1, 2 and 3 ranks, and each of
those failures. `fuse::test::emulated_exchanger_factory(reducer)` gives the matching
`GhostExchanger` factory: an update is one collective call in which every rank contributes its owned
values and reads each ghost from the rank that owns it. The same row checks a `DistVector` built on
it (ghost update, `dot`, `norm_inf` over 1, 2 and 3 ranks) and the refusal of a pattern or a size the
exchanger cannot serve.

`physics-kit`'s `DofMap::resolve_numbering_collectively` is the first
caller: when a ghost dof is not reported as owned by the rank named as its
owner, every rank refuses with the lowest-numbered affected rank's own
count and message.

## The column split: diagonal block vs. off-process block

`DistSparseMatrix::from_triplets` takes a COO list in GLOBAL row/column
numbering -- this participant's OWN rows only -- and a `RowOwnership`
(every participant's `row_lo`, ascending). From those two it derives,
locally and with no communication:

* **Which triplets are a caller mistake.** A triplet whose row falls
  outside `[row_lo, row_hi)` is refused (`E-LINALG-FOREIGN-ROW`): a
  participant's own triplet list must be exactly its own rows, never
  "some other rank's row that will be retried over there" -- there is no
  cross-rank retry in this design, a triplet is either this participant's
  own or it is an error. A column outside `[0, global_n)` is refused
  (`E-LINALG-COL-RANGE`) for the same reason: no `RowOwnership` entry could
  resolve it.

* **Which column is a column this participant already owns.** Since the
  operators this solves for are square and partitioned identically on
  rows and columns, a triplet's column is in the DIAGONAL block exactly
  when it falls in this participant's own `[row_lo, row_hi)` -- the same
  range its rows do, checked the same way, no `RowOwnership` lookup
  needed.

* **Which column is off-process, and who owns it.** Every other column's
  owner is found with one `std::upper_bound` over `RowOwnership::row_lo`
  (ascending, contiguous ranges, so one comparison resolves it). The
  UNIQUE set of such columns, sorted ascending by global column -- which
  also sorts them ascending by owner, because the ranges are contiguous
  and monotonic -- becomes the matrix's `GhostPattern`: ghost `g`'s
  `owner_rank` and `remote_local_index` (`global_col - row_lo[owner]`) are
  fixed at this point, once, and `ghost_pattern()` is what a `DistVector`
  passed to `apply()` as `x` must be built to carry.

* **Duplicates are summed.** Two triplets naming the same `(row, col)` are
  the usual COO-to-CSR convention: their values add, in `from_triplets`
  alone, before either CSR block is assembled.

The result is two ordinary CSR blocks per participant -- a diagonal block
over LOCAL row and column indices, and an off-process block over local
rows but GHOST-local column indices (`0 .. ghost_pattern().owner_rank.size()`
), so `apply()`'s off-diagonal loop reads `x.data()[owned_size() + g]`
directly with no further translation. `diagonal()` needs no communication
at all: a participant's own diagonal entries are, by the column split's
own definition, always inside its own diagonal block.

## Measured against a tier-0 fake, not only the host

MPI cannot start in this environment (docs/dev/testing.md), so the ghost
pattern and reduction logic are measured at tier 0 with an **in-process
fake two-partition split**: two `DistVector`s (or two `DistSparseMatrix`
row blocks) in the SAME process, wired together by a `GhostExchanger` test
double that reads its peer's `data()` directly instead of sending a
message, and a `Reducer` test double that adds in the peer's own local
contribution (computed independently, as ground truth, not by calling the
peer's own code) instead of issuing an `MPI_Allreduce`. This is enough to
catch a wrong unpack index, a dropped off-diagonal product, or a skipped
reduction -- the three mutation rows in
`build-evidence/mutations/linalg.toml` -- without any MPI symbol in the
test binary. `test/parallel/linalg_mpi_test.cpp` repeats the same
properties over a REAL `MPI_COMM_WORLD`, compiled in a tier-1 build and
run on the host, never here: `parallel.linalg_mpi.2` passes on the host
(0.40 s).

## `Reducer::allgather`

`Reducer` grew a fourth method after this page was first written:
`allgather(send, n_each, recv)` concatenates every participant's own
`send` into `recv`, in rank order — `recv[r*n_each .. (r+1)*n_each)`
becomes participant `r`'s own `send`, for every `r`. Unlike `sum`/`max`,
which reduce TO one value, this is the one operation that assembles a
value every rank must hold IN FULL (the Schur complement a decomposed
direct solve needs, [](schur-slab-solver.md)) from each rank's own
contiguous contribution, with no reduction of the values themselves.
Added for, and used by, `fuse::linalg::SchurSlabSolver` alone as of this
writing; `DistVector`/`DistSparseMatrix` themselves have no caller for it.
