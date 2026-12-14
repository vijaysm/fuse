# SPDX-License-Identifier: BSD-3-Clause
"""The MPI collective restart writer from Python (docs/dev/python-surface.md "MPI",
docs/dev/restart.md's "Collective writer scope"). Run under an MPI launcher at exactly 2 ranks
(python/CMakeLists.txt's python.restart_mpi ctest row: srun/mpiexec -n 2); importing and
skipping gracefully are both checked so a stray single-process `pytest` invocation of this file
does something sensible rather than hang or silently pass nothing.

Scope, matching fuse::restart_io's own collective writer: float64/int64 fields only,
FileLayout.SeparateMeshAndPoints only. Each rank writes its OWN disjoint half of one field's
global ids collectively (create_restart_point_collective()'s own contract: every rank calls
together with identical layout/path/provenance), then reads its own ids back through the
ORDINARY (non-collective) reader -- "the READ side needs no new code" is this binding's own
inherited property, not something it had to implement.
"""

import numpy as np
import pytest

pfuse = pytest.importorskip("pfuse", reason="the _pfuse extension is not built")
mpi4py = pytest.importorskip("mpi4py", reason="mpi4py is not installed")
from mpi4py import MPI  # noqa: E402

COMM = MPI.COMM_WORLD

if COMM.Get_size() != 2:
    pytest.skip("test_restart_mpi.py needs exactly 2 MPI ranks", allow_module_level=True)

N_PER_RANK = 4
RANK = COMM.Get_rank()


class BothRanksComponent(pfuse.Component):
    """Placed on RankSet([0, 1]): the identical Python object runs on both processes, so no
    cross-rank field transfer is exercised here -- this test is about the collective restart
    WRITER, not fuse::Transport (covered by test/parallel/restart_collective_mpi_test.cpp on
    the C++ side). `SerialMeshBackend` does not partition its mesh (unlike
    `fuse::native::NativeMeshBackend`), so every rank registers the FULL region -- the
    collective writer's own disjoint-contribution contract is exercised at the `put_field()`
    level instead, by each rank writing only ITS OWN half of that one registered array."""

    def __init__(self):
        super().__init__("both")
        self.data = np.full(2 * N_PER_RANK, float(RANK + 1))
        self._my_ids = np.arange(RANK * N_PER_RANK, (RANK + 1) * N_PER_RANK, dtype=np.int64)

    def register_fields(self, registry, graph):
        for fid in graph.component(graph.find_component(self.name)).fields:
            registry.bind_numpy(fid, self.data)

    def advance(self, ctx):
        pass

    def write_restart(self, writer):
        my_slice = self.data[RANK * N_PER_RANK:(RANK + 1) * N_PER_RANK]
        writer.put_field("data", self._my_ids, my_slice, declared_global_size=2 * N_PER_RANK)

    def read_restart(self, reader):
        my_slice = self.data[RANK * N_PER_RANK:(RANK + 1) * N_PER_RANK]
        reader.get_field("data", self._my_ids, my_slice)


def build_graph():
    g = pfuse.CouplingGraph()
    m = g.add_mesh("m", "generated:line:{}".format(2 * N_PER_RANK))
    r = g.add_region("r", m, dimension=1)
    both = g.add_component("both", ranks=pfuse.RankSet([0, 1]), interval=1)
    g.add_field(both, "data", r, units=pfuse.units.K, intent=pfuse.Intent.Provides)
    return g


def test_collective_write_then_independent_read_round_trips_per_rank(tmp_path_factory):
    # One path, agreed by construction: every rank of a pytest run under the SAME mpiexec
    # launch is handed the SAME tmp_path_factory base only if sharing a filesystem and the
    # SAME test session, which an MPI-launched pytest invocation is -- but to avoid relying on
    # that, rank 0 builds the path and broadcasts it.
    path = None
    if RANK == 0:
        path = str(tmp_path_factory.mktemp("restart_mpi") / "collective.h5")
    path = COMM.bcast(path, root=0)

    cfg = pfuse.RunnerConfig(transport="mpi", base_communicator=COMM.py2f())
    session = pfuse.Session(build_graph())
    comp = BothRanksComponent()
    session.add_component(comp)
    session.initialize(cfg)
    session.run(1)
    tracked_period_index = session.current_period_index

    session.write_restart_point(path, pfuse.rational(0), 0, collective=True)
    COMM.Barrier()

    session2 = pfuse.Session(build_graph())
    comp2 = BothRanksComponent()
    comp2.data[:] = -1.0  # overwritten (this rank's own half only) by the restore, below
    session2.add_component(comp2)
    session2.initialize(cfg)
    # A collective point carries no scalars at all (the collective writer refuses every
    # scalar -- docs/dev/restart.md's "Collective writer scope" -- so write_restart_point()
    # never wrote time/period_index in the first place); collective=True on the restore side
    # reads that back as (None, None, any_accelerator_reset) rather than raising.
    time, period_index, any_reset = session2.restore_restart_point(path, collective=True)
    assert time is None
    assert period_index is None

    # Each rank only ever wrote and restored its OWN half of the field (the collective
    # writer's own disjoint-contribution contract); only that half is checked -- the OTHER
    # half of comp2.data is still this rank's untouched -1.0 sentinel, by construction.
    my_half = slice(RANK * N_PER_RANK, (RANK + 1) * N_PER_RANK)
    np.testing.assert_array_equal(comp2.data[my_half], comp.data[my_half])
    np.testing.assert_array_equal(comp2.data[my_half], np.full(N_PER_RANK, float(RANK + 1)))

    # The Runner's own clock is not a fuse::Component, so restore_restart_fields() (what the
    # collective restore above calls) does not touch it -- the non-collective
    # restore_restart_point() resumes it from the point's own recorded period_index, but a
    # collective point carries no period_index to resume from (asserted above: both are
    # None). A collective caller must therefore track the period index itself and put it
    # back with set_current_period_index(), exactly as done here, so the NEXT run()/
    # run_period() on session2 computes the same step times session's own next call would
    # have (docs/dev/python-surface.md, "Restart").
    session2.set_current_period_index(tracked_period_index)
    assert session2.current_period_index == tracked_period_index == session.current_period_index
