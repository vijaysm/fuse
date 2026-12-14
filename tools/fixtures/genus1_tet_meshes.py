#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Unstructured tetrahedral meshes of a genus-1 solid, for supermesh tests.

The domain is the unit cube with the square tunnel [3/8, 5/8]^2 x [0, 1]
removed. It is split into the 8 boxes around the tunnel, and each box is
tetrahedralized independently (scipy.spatial.Delaunay, i.e. Qhull) from its 8
corners and random interior points. The boxes' interface triangulations do
not conform, which the supermesh does not need: the tetrahedra tile the
domain without overlap.

Coordinates are integers in units of 2^-12, so every volume check below is
exact integer arithmetic, and a test may translate the mesh by a power of two
without rounding. Tetrahedra of zero volume (Qhull can emit them for the
coplanar box corners) are dropped, and each box's tetrahedra are checked to
add up to exactly its volume.

Usage: genus1_tet_meshes.py <out-file> --seed N --points N
"""
import argparse

import numpy as np
from scipy.spatial import Delaunay

UNIT = 4096          # 2^12 grid units per unit length
CUTS = (0, 1536, 2560, 4096)   # 0, 3/8, 5/8, 1


def boxes():
    for i in range(3):
        for j in range(3):
            if i == 1 and j == 1:
                continue  # the tunnel
            yield (CUTS[i], CUTS[i + 1]), (CUTS[j], CUTS[j + 1]), (0, UNIT)


def six_volume(p):
    a, b, c, d = (np.asarray(x, dtype=object) for x in p)
    u, v, w = b - a, c - a, d - a
    return (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0]))


def mesh(seed, points):
    rng = np.random.default_rng(seed)
    total = sum((bx[1] - bx[0]) * (by[1] - by[0]) * (bz[1] - bz[0]) for bx, by, bz in boxes())
    verts, tets = [], []
    for bx, by, bz in boxes():
        vol = (bx[1] - bx[0]) * (by[1] - by[0]) * (bz[1] - bz[0])
        n = max(4, round(points * vol / total))
        pts = {(x, y, z) for x in bx for y in by for z in bz}
        while len(pts) < 8 + n:
            pts.add((int(rng.integers(bx[0] + 1, bx[1])), int(rng.integers(by[0] + 1, by[1])),
                     int(rng.integers(bz[0] + 1, bz[1]))))
        pts = sorted(pts)
        tri = Delaunay(np.array(pts, dtype=float))
        base = len(verts)
        verts.extend(pts)
        covered = 0
        for simplex in tri.simplices:
            q = [pts[k] for k in simplex]
            v6 = six_volume(q)
            if v6 == 0:
                continue
            covered += abs(v6)
            tets.append([base + int(k) for k in simplex])
        assert covered == 6 * vol, (covered, 6 * vol)
    return verts, tets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--points", type=int, required=True)
    a = ap.parse_args()
    verts, tets = mesh(a.seed, a.points)
    with open(a.out, "w", encoding="ascii") as f:
        f.write("# FUSE tetrahedral mesh fixture: genus-1 solid (unit cube minus the tunnel\n")
        f.write("# [3/8,5/8]^2 x [0,1]); integer coordinates in units of 2^-12.\n")
        f.write(f"# tools/fixtures/genus1_tet_meshes.py --seed {a.seed} --points {a.points}\n")
        f.write(f"{len(verts)} {len(tets)}\n")
        for v in verts:
            f.write(f"{v[0]} {v[1]} {v[2]}\n")
        for t in tets:
            f.write(f"{t[0]} {t[1]} {t[2]} {t[3]}\n")


if __name__ == "__main__":
    main()
