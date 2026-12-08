# SPDX-License-Identifier: BSD-3-Clause
"""FSI-channel implicit-coupling sweeps per time step, IQN-ILS vs IQN-IMVJ.

Data: docs/user/figures/data/coupling-fsi-sweeps.csv, from two runs of the
shipped example (FUSE commit e5cf2652, perlmutter, source
~/bin/e3sm-gnu-envs.sh, the fuse-cpu tier-0 configure also used for every
other example binary in this tree):

    build/examples/fuse_example_fsi_channel --nx-fluid 24 --ny-fluid 12 \
        --nx-beam 16 --mass-ratio 1.0 --accel iqn-ils  --dt 0.01 --t-end 1.8 \
        --csv fsi_iqn_ils_180.csv
    build/examples/fuse_example_fsi_channel --nx-fluid 24 --ny-fluid 12 \
        --nx-beam 16 --mass-ratio 1.0 --accel iqn-imvj --dt 0.01 --t-end 1.8 \
        --csv fsi_iqn_imvj_180.csv

180 steps (dt=0.01, t_end=1.8). At step 7 (t=0.08, closest to the beam's
first natural period 0.0888 s): IQN-ILS 33 sweeps, IQN-IMVJ 6 -- the
near-resonance spike. Single worst window anywhere in the run: IQN-ILS 38
(step 44, a separate, larger spike), IQN-IMVJ 18 (step 0, cold start) --
matching docs/user/fsi-channel.md's "Limitations" section and
examples/fsi_channel/main.cpp's own accel_config() comment.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuse_style as style

style.apply()
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(style.data("coupling-fsi-sweeps.csv"))))
step = [int(r["step"]) for r in rows]
ils = [int(r["sweeps_iqn_ils"]) for r in rows]
imvj = [int(r["sweeps_iqn_imvj"]) for r in rows]

fig, ax = plt.subplots()
ax.plot(step, ils, color=style.COLORS[1], marker=None, label="IQN-ILS (resonance step 7: 33; worst 38 at step 44)")
ax.plot(step, imvj, color=style.COLORS[0], marker=None, label="IQN-IMVJ (resonance step 7: 6; worst 18 at step 0)")
ax.set_xlabel("time step (dt = 0.01)")
ax.set_ylabel("sweeps to convergence")
ax.set_title("fsi_channel: sweeps per step, 180-step run")
ax.legend()
style.save(fig, "coupling-fsi-sweeps.png")
print("wrote", style.data("coupling-fsi-sweeps.csv"), "->", "coupling-fsi-sweeps.png")
print("IQN-ILS total", sum(ils), "max", max(ils), "at step", ils.index(max(ils)))
print("IQN-IMVJ total", sum(imvj), "max", max(imvj), "at step", imvj.index(max(imvj)))
