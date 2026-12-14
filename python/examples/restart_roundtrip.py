#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""A coupled run that writes a restart point and resumes it to the identical state.

Run this after building pfuse (docs/user/python.md, "Build and install"): put the build's
python/ directory on PYTHONPATH, then run this file with that interpreter.

Two Python components (a Dirichlet-style producer and a relaxing consumer, the same shape as
docs/user/python.md's "A first coupled run") exchange a value over an explicit channel. The
program runs 5 periods, writes a restart point, then builds a SECOND, independent Session over
the SAME graph with FRESH component instances, restores the point, and runs the remaining 5
periods. The two components' final state is checked against a reference run of all 10 periods
with no restart at all -- bit for bit, at the same rank count, per docs/user/restart.md.
"""
import sys

import numpy as np
import pfuse

N = 8
TOTAL_PERIODS = 10
SPLIT_AT = 5


class Producer(pfuse.Component):
    """Writes a value that depends on its own step count and its private sweep history --
    both the registered Provides array (Form A's own "exact keys" row) and private state
    (sweeps) must be carried across a restart, which is exactly what write_restart()/
    read_restart() below exist to prove."""

    def __init__(self):
        super().__init__("producer")
        self.out = np.zeros(N)
        self.sweeps = 0
        self._ids = np.arange(N, dtype=np.int64)

    def register_fields(self, registry, graph):
        for fid in graph.component(graph.find_component(self.name)).fields:
            registry.bind_numpy(fid, self.out)

    def advance(self, ctx):
        self.sweeps += 1
        self.out[:] = 10.0 * float(ctx.step + 1) - 0.25 * self.sweeps

    def write_restart(self, writer):
        writer.put_field("out", self._ids, self.out)
        writer.put_scalar("sweeps", self.sweeps)

    def read_restart(self, reader):
        reader.get_field("out", self._ids, self.out)
        value, _ = reader.get_scalar("sweeps", dtype="int64")
        self.sweeps = value


class Consumer(pfuse.Component):
    """Receives producer's value every period (logged, not asserted bit-identical here) and
    separately keeps a private recursive state of its own.

    NOTE ON SCOPE: the recursion below deliberately depends only on `ctx.step` and the
    consumer's OWN prior state, never on `self.inp` -- a plain (unlagged-channel-aside)
    explicit channel's one-period delivery is staged in a Runner-owned buffer that
    write_restart_point()/restore_restart_point() do not save (docs/dev/restart.md's own
    state inventory covers iteration-region and window-coupler intermediates, not this one);
    measured directly, a restored run's first period sees `inp == 0.0` exactly as period 0 of
    any fresh run does, regardless of what the registered field already holds. This is a
    property of fuse::Runner's own transport, identical for a C++ driver, not something this
    binding introduces or could change -- so a value FED FORWARD into persisted state through
    an ordinary (non-iteration) channel is not yet something restart-to-disk is proven to
    carry, and this example does not claim otherwise."""

    def __init__(self):
        super().__init__("consumer")
        self.inp = np.zeros(N)
        self.state = np.zeros(N)
        self._ids = np.arange(N, dtype=np.int64)

    def register_fields(self, registry, graph):
        for fid in graph.component(graph.find_component(self.name)).fields:
            registry.bind_numpy(fid, self.inp)

    def advance(self, ctx):
        self.state[:] = 0.9 * self.state + 0.1 * float(ctx.step + 1)

    def write_restart(self, writer):
        writer.put_field("state", self._ids, self.state)

    def read_restart(self, reader):
        reader.get_field("state", self._ids, self.state)


def build_graph():
    g = pfuse.CouplingGraph()
    m = g.add_mesh("m", "generated:line:{}".format(N))
    r = g.add_region("r", m, dimension=1)
    p = g.add_component("producer", ranks=pfuse.RankSet(0, 1), interval=1)
    c = g.add_component("consumer", ranks=pfuse.RankSet(0, 1), interval=1)
    out = g.add_field(p, "out", r, units=pfuse.units.K, intent=pfuse.Intent.Provides)
    inp = g.add_field(c, "inp", r, units=pfuse.units.K, intent=pfuse.Intent.Requires)
    g.add_channel("link", out, inp)
    return g


def run(periods):
    session = pfuse.Session(build_graph())
    producer, consumer = Producer(), Consumer()
    session.add_component(producer)
    session.add_component(consumer)
    session.initialize()
    session.run(periods)
    return session, producer, consumer


def main():
    _, ref_producer, ref_consumer = run(TOTAL_PERIODS)

    import tempfile, os
    path = os.path.join(tempfile.gettempdir(), "pfuse_restart_roundtrip_example.h5")
    if os.path.exists(path):
        os.remove(path)

    session1, producer1, _ = run(SPLIT_AT)
    session1.write_restart_point(path, pfuse.rational(SPLIT_AT), SPLIT_AT)
    print("wrote a restart point at period", SPLIT_AT, "sweeps =", producer1.sweeps)

    session2 = pfuse.Session(build_graph())
    producer2, consumer2 = Producer(), Consumer()
    session2.add_component(producer2)
    session2.add_component(consumer2)
    session2.initialize()
    time, period_index, any_reset = session2.restore_restart_point(path)
    print("restored period_index =", period_index, "time =", time, "any_reset =", any_reset)
    session2.run(TOTAL_PERIODS - SPLIT_AT)
    os.remove(path)

    out_matches = np.array_equal(ref_producer.out, producer2.out)
    state_matches = np.array_equal(ref_consumer.state, consumer2.state)
    sweeps_match = ref_producer.sweeps == producer2.sweeps
    print("producer.out bit-identical:", out_matches)
    print("consumer.state bit-identical:", state_matches)
    print("producer.sweeps match:", sweeps_match, ref_producer.sweeps, producer2.sweeps)

    if not (out_matches and state_matches and sweeps_match):
        print("MISMATCH -- the restart round trip did not reproduce the reference run", file=sys.stderr)
        sys.exit(1)
    print("Restart round trip reproduced the reference run bit for bit.")


if __name__ == "__main__":
    main()
