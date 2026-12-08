# SPDX-License-Identifier: BSD-3-Clause
"""fuse::native::NativeMeshBackend from Python (docs/dev/python-surface.md, "The native mesh
backend"; issue #11's backend-binding half). Unlike SerialMeshBackend ("generated:line:N"/
"generated:box:NxMxP" only), the native backend accepts every fuse::native generator
(include/fuse/backend/native_backend.hpp's own SOURCES list), selected with
Session(graph, backend="native", rank=.., num_ranks=..). MOAB is not bound in this version --
see docs/dev/python-surface.md, "What this does not expose" for the recorded scope decision.
"""

import numpy as np
import pytest

pfuse = pytest.importorskip("pfuse", reason="the _pfuse extension is not built")


class Echo(pfuse.Component):
    def __init__(self, name, cells):
        super().__init__(name)
        self.data = np.zeros(cells)

    def register_fields(self, registry, graph):
        for fid in graph.component(graph.find_component(self.name)).fields:
            registry.bind_numpy(fid, self.data)

    def advance(self, ctx):
        self.data[:] = 1.0


def one_component_graph(source, cells, dimension):
    g = pfuse.CouplingGraph()
    m = g.add_mesh("m", source)
    r = g.add_region("r", m, dimension=dimension)
    a = g.add_component("a", ranks=pfuse.RankSet(0, 1), interval=1)
    g.add_field(a, "x", r, units=pfuse.units.K, intent=pfuse.Intent.Provides)
    return g


@pytest.mark.parametrize("source,cells,dimension", [
    ("generated:line:6", 6, 1),
    ("generated:tri:2x2", 8, 2),       # 2*N*M = 2*2*2 triangles
    ("generated:quad:2x3", 6, 2),
])
def test_native_backend_runs_generators_serial_backend_does_not_have(source, cells, dimension):
    g = one_component_graph(source, cells, dimension)
    session = pfuse.Session(g, backend="native", rank=0, num_ranks=1)
    session.add_component(Echo("a", cells))
    session.initialize()
    session.run(1)
    assert session.stats.periods == 1


def test_native_backend_rejects_rank_out_of_range():
    g = one_component_graph("generated:line:4", 4, 1)
    with pytest.raises(pfuse.InvalidArgument):
        pfuse.Session(g, backend="native", rank=2, num_ranks=2)


def test_serial_backend_rejects_a_nonzero_rank():
    g = one_component_graph("generated:line:4", 4, 1)
    with pytest.raises(pfuse.InvalidArgument):
        pfuse.Session(g, backend="serial", rank=0, num_ranks=2)


def test_unknown_backend_name_refuses():
    g = one_component_graph("generated:line:4", 4, 1)
    with pytest.raises(pfuse.InvalidArgument):
        pfuse.Session(g, backend="moab")
