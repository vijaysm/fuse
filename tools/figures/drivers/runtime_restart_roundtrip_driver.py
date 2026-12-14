#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Figure driver for docs/user/restart.md and docs/user/python.md -- a per-period trajectory
for a straight-through pfuse run against the same run split by a restart-to-disk round trip.

This is a driver under tools/figures/drivers/, not a change to python/examples/restart_roundtrip.py:
it reuses that example's own Producer/Consumer/graph shape (docs/user/python.md, "A first coupled
run"; python/examples/restart_roundtrip.py) but drives Session.run_period() one period at a time so
every period's monitored quantity can be logged, instead of only the final state.

Run after building pfuse (docs/user/python.md, "Build and install"), with the build's python/
directory on the interpreter's import path:

    python3 tools/figures/drivers/runtime_restart_roundtrip_driver.py \
        docs/user/figures/data/runtime-restart-roundtrip.csv

Writes one CSV row per period with the straight-through run's and the restarted run's monitored
quantity (sum of the consumer's private recursive state) and their difference. Periods 0..SPLIT_AT-1
come from the FIRST (pre-restart) session in both the straight-through and split runs, so they are
identical by construction; periods SPLIT_AT..TOTAL_PERIODS-1 come from the straight-through session
and, separately, from the restored session resuming after read-back -- the comparison that matters.
"""
import csv
import os
import sys
import tempfile

import numpy as np
import pfuse

N = 8
TOTAL_PERIODS = 20
SPLIT_AT = 10


class Producer(pfuse.Component):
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
    """Recurses on ctx and its own prior state only (never on self.inp), exactly as
    docs/user/restart.md's limitations list requires for a bit-identical restart -- see that
    page's note on an ordinary channel's one-period delivery lag not surviving a restart."""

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


def monitor(consumer):
    return float(np.sum(consumer.state))


def run_straight_through(periods):
    session = pfuse.Session(build_graph())
    producer, consumer = Producer(), Consumer()
    session.add_component(producer)
    session.add_component(consumer)
    session.initialize()
    trajectory = []
    for _ in range(periods):
        session.run_period()
        trajectory.append(monitor(consumer))
    return trajectory, producer, consumer


def run_split(total_periods, split_at, path):
    session1 = pfuse.Session(build_graph())
    producer1, consumer1 = Producer(), Consumer()
    session1.add_component(producer1)
    session1.add_component(consumer1)
    session1.initialize()
    first_half = []
    for _ in range(split_at):
        session1.run_period()
        first_half.append(monitor(consumer1))
    session1.write_restart_point(path, pfuse.rational(split_at), split_at)

    session2 = pfuse.Session(build_graph())
    producer2, consumer2 = Producer(), Consumer()
    session2.add_component(producer2)
    session2.add_component(consumer2)
    session2.initialize()
    session2.restore_restart_point(path)
    second_half = []
    for _ in range(total_periods - split_at):
        session2.run_period()
        second_half.append(monitor(consumer2))
    return first_half + second_half, producer2, consumer2


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "runtime-restart-roundtrip.csv"

    straight, ref_producer, ref_consumer = run_straight_through(TOTAL_PERIODS)

    tmp_path = os.path.join(tempfile.gettempdir(), "fuse_runtime_restart_roundtrip_driver.h5")
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    split, split_producer, split_consumer = run_split(TOTAL_PERIODS, SPLIT_AT, tmp_path)
    os.remove(tmp_path)

    rows = []
    max_abs_diff = 0.0
    for period in range(TOTAL_PERIODS):
        diff = straight[period] - split[period]
        max_abs_diff = max(max_abs_diff, abs(diff))
        rows.append((period, straight[period], split[period], diff))

    out_matches = bool(np.array_equal(ref_producer.out, split_producer.out))
    state_matches = bool(np.array_equal(ref_consumer.state, split_consumer.state))
    sweeps_match = ref_producer.sweeps == split_producer.sweeps

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# pfuse restart round trip: straight-through vs write-at-period-%d/restore" % SPLIT_AT])
        w.writerow(["# command: tools/figures/drivers/runtime_restart_roundtrip_driver.py %s" % out_path])
        w.writerow(["# producer.out bit-identical: %s" % out_matches])
        w.writerow(["# consumer.state bit-identical: %s" % state_matches])
        w.writerow(["# producer.sweeps match: %s (%d vs %d)" % (sweeps_match, ref_producer.sweeps, split_producer.sweeps)])
        w.writerow(["# max_abs_diff_over_all_periods: %.17g" % max_abs_diff])
        w.writerow(["period", "straight_through", "restarted", "difference"])
        for row in rows:
            w.writerow(["%d" % row[0], "%.17g" % row[1], "%.17g" % row[2], "%.17g" % row[3]])

    print("wrote", out_path)
    print("producer.out bit-identical:", out_matches)
    print("consumer.state bit-identical:", state_matches)
    print("producer.sweeps match:", sweeps_match, ref_producer.sweeps, split_producer.sweeps)
    print("max abs difference over all periods:", max_abs_diff)
    if not (out_matches and state_matches and sweeps_match and max_abs_diff == 0.0):
        print("MISMATCH", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
