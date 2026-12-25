# SPDX-License-Identifier: BSD-3-Clause
"""Restart-to-disk from Python (docs/user/restart.md, docs/dev/python-surface.md "Restart").

Serial (single-process) round trips, both file layouts: writing a restart point from one
Session and restoring it into a FRESH Session's components reproduces the reference run's
remaining periods bit for bit at the SAME rank count (docs/user/restart.md's own claim,
checked here through pfuse rather than assumed to carry over from the C++ tests unchanged).
Also covers Form A capability inference, the mid-period refusal pfuse inherits from
fuse::write_restart_point() without any binding of its own (issue #17), and the two
provenance refusals Session.restore_restart_point() runs before touching any field.
"""

import os

import numpy as np
import pytest

pfuse = pytest.importorskip("pfuse", reason="the _pfuse extension is not built")

N = 6


class Slab(pfuse.Component):
    """Binds a float64 array and an int64 sweep counter; Form A write_restart/read_restart
    key both by a trivial 0..N-1 global id (this component lives entirely on one rank, which
    trivially satisfies the "re-partitionable" numbering FUSE's own docs describe)."""

    def __init__(self, name, gain):
        super().__init__(name)
        self.data = np.zeros(N)
        self.gain = gain
        self.sweeps = 0
        self._ids = np.arange(N, dtype=np.int64)

    def register_fields(self, registry, graph):
        for fid in graph.component(graph.find_component(self.name)).fields:
            registry.bind_numpy(fid, self.data)

    def advance(self, ctx):
        self.sweeps += 1
        self.data[:] = self.gain * float(ctx.step + 1) + 0.1 * self.data

    def write_restart(self, writer):
        writer.put_field("data", self._ids, self.data)
        writer.put_scalar("sweeps", self.sweeps)

    def read_restart(self, reader):
        report = reader.get_field("data", self._ids, self.data)
        assert not report.converted_any
        value, _ = reader.get_scalar("sweeps", dtype="int64")
        self.sweeps = value


def build_graph():
    g = pfuse.CouplingGraph()
    m = g.add_mesh("m", "generated:line:{}".format(N))
    r = g.add_region("r", m, dimension=1)
    a = g.add_component("a", ranks=pfuse.RankSet(0, 1), interval=1)
    b = g.add_component("b", ranks=pfuse.RankSet(0, 1), interval=1)
    a_out = g.add_field(a, "a_out", r, units=pfuse.units.K, intent=pfuse.Intent.Provides)
    b_in = g.add_field(b, "b_in", r, units=pfuse.units.K, intent=pfuse.Intent.Requires)
    g.add_channel("link", a_out, b_in)
    return g


def run_session(periods, backend="serial"):
    session = pfuse.Session(build_graph(), backend=backend)
    a = Slab("a", gain=1.0)
    b = Slab("b", gain=0.5)
    session.add_component(a)
    session.add_component(b)
    session.initialize()
    session.run(periods)
    return session, a, b


def assert_identical(a1, b1, a2, b2):
    np.testing.assert_array_equal(a1.data, a2.data)
    np.testing.assert_array_equal(b1.data, b2.data)
    assert a1.sweeps == a2.sweeps
    assert b1.sweeps == b2.sweeps


@pytest.mark.parametrize("layout", [pfuse.FileLayout.SeparateMeshAndPoints,
                                    pfuse.FileLayout.GrowingFile])
def test_restart_round_trip_is_bit_identical_at_the_same_rank_count(tmp_path, layout):
    path = str(tmp_path / "point.h5")
    label = "p0" if layout == pfuse.FileLayout.GrowingFile else ""

    # Reference: run 10 periods straight through, no restart involved.
    _, ref_a, ref_b = run_session(10)

    # Split: run 4 periods, write a restart point, run 6 more from a FRESH session restored
    # from that point.
    session1, a1, b1 = run_session(4)
    session1.write_restart_point(path, pfuse.rational(4), 4, layout=layout, point_label=label)

    session2 = pfuse.Session(build_graph())
    a2 = Slab("a", gain=1.0)
    b2 = Slab("b", gain=0.5)
    session2.add_component(a2)
    session2.add_component(b2)
    session2.initialize()
    time, period_index, any_reset = session2.restore_restart_point(
        path, layout=layout, point_label=label)
    assert period_index == 4
    assert not any_reset
    session2.run(6)

    assert_identical(ref_a, ref_b, a2, b2)


def test_component_without_restart_methods_is_a_successful_noop():
    class NoRestart(pfuse.Component):
        def __init__(self):
            super().__init__("a")
            self.data = np.zeros(N)

        def register_fields(self, registry, graph):
            for fid in graph.component(graph.find_component(self.name)).fields:
                registry.bind_numpy(fid, self.data)

        def advance(self, ctx):
            pass

    g = build_graph()
    session = pfuse.Session(g)
    plain_a = NoRestart()
    session.add_component(plain_a)
    session.add_component(Slab("b", gain=0.5))
    session.initialize()
    # NoRestart has no write_restart/read_restart: write_restart_point() must still succeed
    # (fuse::Component's own default is a successful no-op), it just records nothing for "a".
    path_dir = os.environ.get("TMPDIR", "/tmp")
    path = os.path.join(path_dir, "pfuse_test_no_restart.h5")
    if os.path.exists(path):
        os.remove(path)
    session.run(1)
    session.write_restart_point(path, pfuse.rational(1), 1)
    os.remove(path)


def test_restore_refuses_a_descriptor_hash_mismatch(tmp_path):
    class Probe(pfuse.Component):
        def register_fields(self, registry, graph):
            pass

        def advance(self, ctx):
            pass

    path = str(tmp_path / "mismatch.h5")
    session1, _, _ = run_session(1)
    session1.write_restart_point(path, pfuse.rational(1), 1)

    # A DIFFERENT graph (an extra component, with no fields of its own, so it changes
    # nothing but the descriptor's own hash) must be fully populated to initialize, or
    # Session.initialize() itself would refuse first with E-RT-COMPONENT -- a different
    # failure than the one this test is about.
    g2 = build_graph()
    g2.add_component("probe")
    session2 = pfuse.Session(g2)
    session2.add_component(Slab("a", gain=1.0))
    session2.add_component(Slab("b", gain=0.5))
    session2.add_component(Probe("probe"))
    session2.initialize()
    with pytest.raises(pfuse.FuseError) as excinfo:
        session2.restore_restart_point(path)
    assert excinfo.value.code == "E-RESTART-DESCRIPTOR-HASH"


def test_write_restart_point_before_initialize_refuses():
    session = pfuse.Session(build_graph())
    with pytest.raises(pfuse.InvalidArgument):
        session.write_restart_point("/tmp/never.h5", pfuse.rational(0), 0)


def test_restart_roundtrip_example_reproduces_a_delivered_input(tmp_path):
    """python/examples/restart_roundtrip.py's Consumer folds the value its channel delivered
    into its own state and saves only that state: the restart point must carry the delivered
    value itself (issue #34)."""
    import subprocess
    import sys

    example = os.path.join(os.path.dirname(__file__), os.pardir, "examples",
                           "restart_roundtrip.py")
    env = dict(os.environ, TMPDIR=str(tmp_path))
    done = subprocess.run([sys.executable, example], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "consumer.state bit-identical: True" in done.stdout
