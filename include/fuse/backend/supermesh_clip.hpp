// SPDX-License-Identifier: BSD-3-Clause
#pragma once

// Portions of this file are a C++ port of r3d/r2d
// (https://github.com/devonmpowell/r3d), written by Devon Powell. Its notice,
// reproduced as it requires:
//
// This program was prepared by Los Alamos National Security, LLC at Los
// Alamos National Laboratory (LANL) under contract No. DE-AC52-06NA25396 with
// the U.S. Department of Energy (DOE). All rights in the program are reserved
// by the DOE and Los Alamos National Security, LLC. Permission is granted to
// the public to copy and use this software without charge, provided that this
// Notice and any statement of authorship are reproduced on all copies.
// Neither the U.S. Government nor LANS makes any warranty, express or implied,
// or assumes any liability or responsibility for the use of this software.

/// The supermesh clip: the exact measure of the intersection of two
/// simplices, used by `build_supermesh_weights` (src/backend/supermesh.cpp)
/// on every execution space. One implementation serves the host path and the
/// device kernel (`fuse::device::clip_measures`, below; GitHub issue #15), so
/// the two produce the same bits when compiled under FUSE_FP_REPRODUCIBLE:
/// `-ffp-contract=off` for the host, and under nvcc `--fmad=false` for every
/// translation unit that runs this clip in a device kernel (supermesh.cpp,
/// src/CMakeLists.txt; the clip test, test/CMakeLists.txt). Without it nvcc
/// contracts `a*b + c` and the device result moves by a few ulps.
///
/// The algorithm is r3d/r2d's (D. Powell and T. Abel, "An exact general
/// remeshing scheme applied to physically conservative voxelization",
/// J. Comput. Phys. 297 (2015) 340-356; github.com/devonmpowell/r3d, commit
/// 58dfbfb2, author Devon Powell; its notice is reproduced below and in
/// THIRD-PARTY-NOTICES.md): the subset
/// `build_supermesh_weights` needs -- r3d_orient, r3d_init_tet, r3d_clip,
/// r3d_reduce, r2d_init_poly, r2d_clip, r2d_reduce -- at polynomial order 0
/// (volume or area only), ported to C++ functions annotated
/// `KOKKOS_INLINE_FUNCTION`. The port keeps r3d's operations and their order,
/// with one numerical change: `pair_measure` translates both simplices so the
/// target simplex's first vertex is the origin. A measure is translation
/// invariant; when the shifted coordinates are exactly representable (the
/// subtraction is exact for vertices within a factor of two of that vertex,
/// Sterbenz) the translated problem is the same problem, so the result does
/// not depend on where the pair sits, and the rounding in the clip planes
/// (`d = -(n . v)`, then `d + n . x`) and in the fan volumes scales with the
/// simplex size rather than with the distance from the origin. This replaces
/// r3d's SHIFT_POLY centroid shift, which treats only the reduction; with the
/// translation in place it measured no benefit.
///
/// Measured against the closed form on a 5^3 -> 7^3 box pair and its image
/// under an affine map with translation (worst entry error): 3D 7.7e-15 and
/// 2D 7.3e-15 here, against 1.8e-14 and 2.9e-13 for upstream r3d/r2d. A pair
/// translated by 2^30 has bitwise the measure it has at the origin
/// (SupermeshClipDevice*.TranslationByAnExactOffsetLeavesTheMeasureUnchanged);
/// without the translation the relative change reached 8.7e-5.
///
/// `kClipMaxVerts` bounds the clip polytope's vertex buffer. r3d's own bound
/// (R3D_MAX_VERTS, 512) is sized for clipping against any number of planes;
/// this builder clips a tetrahedron by another's 4 faces (a triangle by
/// another's 3 edges), whose intersection has at most 8 (6) vertices, so 32
/// leaves four times that headroom and stays small enough for a GPU thread's
/// stack. An overflow returns `false` (measure 0), as r3d_clip's release build
/// returns 0.

#include <cstddef>
#include <cstdint>

#include <Kokkos_Core.hpp>

namespace fuse::supermesh_clip {

/// Four times the classical bound (8, resp. 6) on the vertex count of the
/// intersection of two tetrahedra (resp. two triangles) -- see this header's
/// own top comment for why this is smaller than r3d's R3D_MAX_VERTS (512).
inline constexpr int kClipMaxVerts = 32;

/// r3d.c's ONE_SIXTH literal: the volume is accumulated with a multiplication,
/// as in r3d_reduce, not a division by 6.
inline constexpr double kOneSixth = 0.16666666666666666666666666666666666666666666666666666667;

/// A doubly-linked vertex exactly like r3d_vertex/r2d_vertex: `nbrs[k]` is
/// the index of the k-th neighbour in the SAME buffer. `nbrs` always has
/// three slots (the 3D shape); the 2D port below uses only the first two,
/// matching r2d_vertex's own narrower pnbrs[2].
///
/// No default member initializers, like r3d's C structs: every field the clip
/// reads is written first (init_tet/init_poly_2d, then each inserted vertex),
/// and zero-filling all kClipMaxVerts vertices of every ClipPoly cost about 12%
/// of a 3D pair_measure and 27% of a 2D one on the host (Apple M-series,
/// clang 21: 134 -> 118 ns and 57 -> 42 ns per pair). Results are unchanged
/// bit for bit, including under -ftrivial-auto-var-init=pattern.
struct ClipVertex {
  int nbrs[3];
  double pos[3];
};

/// Mirrors r3d_poly/r2d_poly: a fixed-size vertex buffer plus a live count.
/// `nverts == 0` after a clip means the polytope clipped away to nothing --
/// the SAME convention r3d_clip uses (poly->nverts = 0, "return 1" success).
struct ClipPoly {
  ClipVertex verts[kClipMaxVerts];
  int nverts = 0;
};

// ---------------------------------------------------------------------
// 3D: the tetrahedron-tetrahedron clip (r3d_orient, r3d_init_tet, r3d_clip,
// r3d_reduce at polyorder 0).
// ---------------------------------------------------------------------

/// Port of r3d_orient (r3d.c): six times the signed volume of the
/// tetrahedron `verts[0..3]`. Identical formula and operand order to the
/// upstream function -- the `-ONE_SIXTH *` prefactor there is folded into
/// this port's own caller (`pair_measure` below only tests the
/// SIGN, which `ONE_SIXTH > 0` does not change, so the prefactor is dropped
/// here rather than reproduced as dead arithmetic. The mutation
/// `supermesh-ignores-tet-orientation` checks this sign test is load-bearing.
KOKKOS_INLINE_FUNCTION double orient_sign_3d(const double verts[4][3]) {
  const double adx = verts[0][0] - verts[3][0];
  const double bdx = verts[1][0] - verts[3][0];
  const double cdx = verts[2][0] - verts[3][0];
  const double ady = verts[0][1] - verts[3][1];
  const double bdy = verts[1][1] - verts[3][1];
  const double cdy = verts[2][1] - verts[3][1];
  const double adz = verts[0][2] - verts[3][2];
  const double bdz = verts[1][2] - verts[3][2];
  const double cdz = verts[2][2] - verts[3][2];
  return -(adx * (bdy * cdz - bdz * cdy) + bdx * (cdy * adz - cdz * ady) +
           cdx * (ady * bdz - adz * bdy));
}

/// Port of r3d_init_tet: the fixed tetrahedron connectivity (same four
/// vertices, same neighbour table) plus the vertex positions.
KOKKOS_INLINE_FUNCTION void init_tet(ClipPoly& poly, const double verts[4][3]) {
  poly.nverts = 4;
  poly.verts[0].nbrs[0] = 1; poly.verts[0].nbrs[1] = 3; poly.verts[0].nbrs[2] = 2;
  poly.verts[1].nbrs[0] = 2; poly.verts[1].nbrs[1] = 3; poly.verts[1].nbrs[2] = 0;
  poly.verts[2].nbrs[0] = 0; poly.verts[2].nbrs[1] = 3; poly.verts[2].nbrs[2] = 1;
  poly.verts[3].nbrs[0] = 1; poly.verts[3].nbrs[1] = 2; poly.verts[3].nbrs[2] = 0;
  for (int v = 0; v < 4; ++v) {
    poly.verts[v].pos[0] = verts[v][0];
    poly.verts[v].pos[1] = verts[v][1];
    poly.verts[v].pos[2] = verts[v][2];
  }
}

/// Port of r3d_clip: clips `poly` against `nplanes` half-spaces, keeping
/// `dot(n, x) + d >= 0` -- the SAME per-plane loop structure (signed
/// distances, edge bisection, re-linking, compaction) as the upstream
/// function, with its `#if !defined(NDEBUG) fprintf(...)` overflow
/// diagnostic simply omitted: the upstream function's own release-build
/// behaviour (return 0, nverts left in an undefined state past the
/// overflowing plane) is preserved as "return false", which the caller
/// below reads as measure 0, like a degenerate clipping face.
KOKKOS_INLINE_FUNCTION bool clip_3d(ClipPoly& poly, const double plane_n[][3],
                                     const double plane_d[], int nplanes) {
  int& nverts = poly.nverts;
  if (nverts <= 0) return true;
  double sdists[kClipMaxVerts];
  bool clipped[kClipMaxVerts];

  for (int p = 0; p < nplanes; ++p) {
    const int onv = nverts;
    double smin = 1.0e30, smax = -1.0e30;
    // Every flag, not only the onv old vertices: the compaction below reads
    // clipped[v] for the vertices inserted on this plane too (v >= onv), so a
    // flag left over from an earlier plane or call would drop a live vertex
    // and leave its reindex entry unset. The upstream r3d_clip/r2d_clip
    // clear the whole buffer with memset for the same reason.
    for (int v = 0; v < kClipMaxVerts; ++v) clipped[v] = false;
    for (int v = 0; v < onv; ++v) {
      const double* x = poly.verts[v].pos;
      sdists[v] = plane_d[p] + (x[0] * plane_n[p][0] + x[1] * plane_n[p][1] + x[2] * plane_n[p][2]);
      if (sdists[v] < smin) smin = sdists[v];
      if (sdists[v] > smax) smax = sdists[v];
      if (sdists[v] < 0.0) clipped[v] = true;
    }
    if (smin >= 0.0) continue;
    if (smax <= 0.0) { nverts = 0; return true; }

    for (int vcur = 0; vcur < onv; ++vcur) {
      if (clipped[vcur]) continue;
      for (int np = 0; np < 3; ++np) {
        const int vnext = poly.verts[vcur].nbrs[np];
        if (!clipped[vnext]) continue;
        if (nverts == kClipMaxVerts) return false;  // overflow: upstream release build's own fate
        poly.verts[nverts].nbrs[0] = vcur;
        poly.verts[vcur].nbrs[np] = nverts;
        const double wa = -sdists[vnext], wb = sdists[vcur];
        const double denom = wa + wb;
        for (int k = 0; k < 3; ++k) {
          poly.verts[nverts].pos[k] =
              (wa * poly.verts[vcur].pos[k] + wb * poly.verts[vnext].pos[k]) / denom;
        }
        ++nverts;
      }
    }

    for (int vstart = onv; vstart < nverts; ++vstart) {
      int vcur = vstart;
      int vnext = poly.verts[vcur].nbrs[0];
      int np = 0;
      do {
        for (np = 0; np < 3; ++np) {
          if (poly.verts[vnext].nbrs[np] == vcur) break;
        }
        vcur = vnext;
        const int pnext = (np + 1) % 3;
        vnext = poly.verts[vcur].nbrs[pnext];
      } while (vcur < onv);
      poly.verts[vstart].nbrs[2] = vcur;
      poly.verts[vcur].nbrs[1] = vstart;
    }

    int numunclipped = 0;
    int reindex[kClipMaxVerts];
    for (int v = 0; v < nverts; ++v) {
      if (!clipped[v]) {
        poly.verts[numunclipped] = poly.verts[v];
        reindex[v] = numunclipped++;
      }
    }
    nverts = numunclipped;
    for (int v = 0; v < nverts; ++v) {
      for (int np = 0; np < 3; ++np) poly.verts[v].nbrs[np] = reindex[poly.verts[v].nbrs[np]];
    }
  }
  return true;
}

/// Port of r3d_reduce specialised to `polyorder == 0`: the "build up
/// successive polynomial orders" block of the upstream function is a no-op
/// at order 0 (its loop runs `for (corder = 1; corder <= polyorder; ...)`,
/// vacuous when `polyorder == 0`), so the entire moment pyramid collapses to
/// what remains -- one SIXTH of the signed volume, accumulated one
/// tetrahedral fan triangle at a time, over EVERY face exactly once (the
/// `emarks` visited-half-edge bookkeeping below is the same mechanism the
/// upstream function uses to avoid visiting a face's edges more than once).
///
/// Each `sixv` is a difference of triple products of the vertex coordinates,
/// so its rounding error scales with their magnitude; `pair_measure`'s
/// translation to the target's first vertex keeps that at the simplex size
/// (this header's top comment). r3d_reduce's SHIFT_POLY centroid shift serves
/// the same purpose and is therefore not ported.
KOKKOS_INLINE_FUNCTION double reduce_volume_3d(const ClipPoly& poly) {
  const int nverts = poly.nverts;
  if (nverts <= 0) return 0.0;
  bool emarks[kClipMaxVerts][3];
  for (int v = 0; v < nverts; ++v)
    for (int k = 0; k < 3; ++k) emarks[v][k] = false;

  double moment = 0.0;
  for (int vstart = 0; vstart < nverts; ++vstart) {
    for (int pstart = 0; pstart < 3; ++pstart) {
      if (emarks[vstart][pstart]) continue;
      int pnext = pstart;
      int vcur = vstart;
      emarks[vcur][pnext] = true;
      int vnext = poly.verts[vcur].nbrs[pnext];
      const double v0[3] = {poly.verts[vcur].pos[0], poly.verts[vcur].pos[1], poly.verts[vcur].pos[2]};

      int np = 0;
      for (np = 0; np < 3; ++np) {
        if (poly.verts[vnext].nbrs[np] == vcur) break;
      }
      vcur = vnext;
      pnext = (np + 1) % 3;
      emarks[vcur][pnext] = true;
      vnext = poly.verts[vcur].nbrs[pnext];

      while (vnext != vstart) {
        const double v2[3] = {poly.verts[vcur].pos[0], poly.verts[vcur].pos[1], poly.verts[vcur].pos[2]};
        const double v1[3] = {poly.verts[vnext].pos[0], poly.verts[vnext].pos[1], poly.verts[vnext].pos[2]};
        const double sixv = (-v2[0] * v1[1] * v0[2] + v1[0] * v2[1] * v0[2] + v2[0] * v0[1] * v1[2] -
                             v0[0] * v2[1] * v1[2] - v1[0] * v0[1] * v2[2] + v0[0] * v1[1] * v2[2]);
        moment += kOneSixth * sixv;

        for (np = 0; np < 3; ++np) {
          if (poly.verts[vnext].nbrs[np] == vcur) break;
        }
        vcur = vnext;
        pnext = (np + 1) % 3;
        emarks[vcur][pnext] = true;
        vnext = poly.verts[vcur].nbrs[pnext];
      }
    }
  }
  return moment;
}

// ---------------------------------------------------------------------
// 2D: the triangle-triangle clip (r2d_init_poly, r2d_clip, r2d_reduce at
// polyorder 0).
// ---------------------------------------------------------------------

/// Port of r2d_init_poly specialised to a 3-vertex (triangle) input, the
/// only arity `build_supermesh_weights` ever calls it with.
KOKKOS_INLINE_FUNCTION void init_poly_2d(ClipPoly& poly, const double verts[3][3]) {
  poly.nverts = 3;
  for (int v = 0; v < 3; ++v) {
    poly.verts[v].pos[0] = verts[v][0];
    poly.verts[v].pos[1] = verts[v][1];
    poly.verts[v].nbrs[0] = (v + 1) % 3;
    poly.verts[v].nbrs[1] = (3 + v - 1) % 3;
  }
}

/// Port of r2d_clip: same structure as `clip_3d` above, with the 2D
/// upstream function's two-neighbour linking (`pnbrs[0]`/`pnbrs[1]`, not
/// three) and its own `vertbuffer[*nverts].pnbrs[np] = -1` initial marker
/// for a not-yet-relinked new vertex.
KOKKOS_INLINE_FUNCTION bool clip_2d(ClipPoly& poly, const double plane_n[][3],
                                     const double plane_d[], int nplanes) {
  int& nverts = poly.nverts;
  if (nverts <= 0) return true;
  double sdists[kClipMaxVerts];
  bool clipped[kClipMaxVerts];

  for (int p = 0; p < nplanes; ++p) {
    const int onv = nverts;
    double smin = 1.0e30, smax = -1.0e30;
    // Every flag, not only the onv old vertices: the compaction below reads
    // clipped[v] for the vertices inserted on this plane too (v >= onv), so a
    // flag left over from an earlier plane or call would drop a live vertex
    // and leave its reindex entry unset. The upstream r3d_clip/r2d_clip
    // clear the whole buffer with memset for the same reason.
    for (int v = 0; v < kClipMaxVerts; ++v) clipped[v] = false;
    for (int v = 0; v < onv; ++v) {
      const double* x = poly.verts[v].pos;
      sdists[v] = plane_d[p] + (x[0] * plane_n[p][0] + x[1] * plane_n[p][1]);
      if (sdists[v] < smin) smin = sdists[v];
      if (sdists[v] > smax) smax = sdists[v];
      if (sdists[v] < 0.0) clipped[v] = true;
    }
    if (smin >= 0.0) continue;
    if (smax <= 0.0) { nverts = 0; return true; }

    for (int vcur = 0; vcur < onv; ++vcur) {
      if (clipped[vcur]) continue;
      for (int np = 0; np < 2; ++np) {
        const int vnext = poly.verts[vcur].nbrs[np];
        if (!clipped[vnext]) continue;
        if (nverts == kClipMaxVerts) return false;
        poly.verts[nverts].nbrs[1 - np] = vcur;
        poly.verts[nverts].nbrs[np] = -1;
        poly.verts[vcur].nbrs[np] = nverts;
        const double wa = -sdists[vnext], wb = sdists[vcur];
        const double denom = wa + wb;
        for (int k = 0; k < 2; ++k) {
          poly.verts[nverts].pos[k] =
              (wa * poly.verts[vcur].pos[k] + wb * poly.verts[vnext].pos[k]) / denom;
        }
        ++nverts;
      }
    }

    for (int vstart = onv; vstart < nverts; ++vstart) {
      if (poly.verts[vstart].nbrs[1] >= 0) continue;
      int vcur = poly.verts[vstart].nbrs[0];
      do {
        vcur = poly.verts[vcur].nbrs[0];
      } while (vcur < onv);
      poly.verts[vstart].nbrs[1] = vcur;
      poly.verts[vcur].nbrs[0] = vstart;
    }

    int numunclipped = 0;
    int reindex[kClipMaxVerts];
    for (int v = 0; v < nverts; ++v) {
      if (!clipped[v]) {
        poly.verts[numunclipped] = poly.verts[v];
        reindex[v] = numunclipped++;
      }
    }
    nverts = numunclipped;
    for (int v = 0; v < nverts; ++v) {
      for (int np = 0; np < 2; ++np) poly.verts[v].nbrs[np] = reindex[poly.verts[v].nbrs[np]];
    }
  }
  return true;
}

/// Port of r2d_reduce specialised to `polyorder == 0`: one half of the
/// signed area, summed edge by edge around the polygon boundary (`pnbrs[0]`
/// is "next" -- no fan/emarks bookkeeping needed in 2D, matching the
/// upstream function's own simpler polyorder-0 loop). The edge terms are
/// formed relative to the vertex centroid, as `reduce_volume_3d` does (point 2
/// of this header's top comment); upstream r2d_reduce has the same code
/// under SHIFT_POLY but never compiles it.
KOKKOS_INLINE_FUNCTION double reduce_area_2d(const ClipPoly& poly) {
  const int nverts = poly.nverts;
  if (nverts <= 0) return 0.0;
  double moment = 0.0;
  for (int vcur = 0; vcur < nverts; ++vcur) {
    const int vnext = poly.verts[vcur].nbrs[0];
    const double v0x = poly.verts[vcur].pos[0], v0y = poly.verts[vcur].pos[1];
    const double v1x = poly.verts[vnext].pos[0], v1y = poly.verts[vnext].pos[1];
    const double twoa = v0x * v1y - v0y * v1x;
    moment += 0.5 * twoa;
  }
  return moment;
}

// ---------------------------------------------------------------------
// inward_plane: face `i` of a simplex omits vertex `i`; fills the inward
// unit normal and signed distance, returns false for a degenerate
// (zero-length/zero-area) face. fuse::supermesh_detail::inward_plane
// (src/backend/supermesh_detail.hpp) is a wrapper over this one.
// ---------------------------------------------------------------------

template <int Dim>
KOKKOS_INLINE_FUNCTION bool inward_plane(const double v[][3], int i, double n[3], double& d) {
  const int a = (i + 1) % (Dim + 1);
  const int b = (i + 2) % (Dim + 1);
  if constexpr (Dim == 2) {
    const double tx = v[b][0] - v[a][0];
    const double ty = v[b][1] - v[a][1];
    n[0] = -ty;
    n[1] = tx;
    n[2] = 0.0;
  } else {
    const int c = (i + 3) % 4;
    const double e1[3] = {v[b][0] - v[a][0], v[b][1] - v[a][1], v[b][2] - v[a][2]};
    const double e2[3] = {v[c][0] - v[a][0], v[c][1] - v[a][1], v[c][2] - v[a][2]};
    n[0] = e1[1] * e2[2] - e1[2] * e2[1];
    n[1] = e1[2] * e2[0] - e1[0] * e2[2];
    n[2] = e1[0] * e2[1] - e1[1] * e2[0];
  }
  const double len = Kokkos::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
  if (!(len > 0.0)) return false;
  d = -(n[0] * v[a][0] + n[1] * v[a][1] + n[2] * v[a][2]);
  const double side = n[0] * v[i][0] + n[1] * v[i][1] + n[2] * v[i][2] + d;
  if (side < 0.0) {
    for (int k = 0; k < 3; ++k) n[k] = -n[k];
    d = -d;
  }
  for (int k = 0; k < 3; ++k) n[k] /= len;
  d /= len;
  return true;
}

/// The measure of the intersection of the TARGET simplex `t` (the polytope
/// being clipped) with the SOURCE simplex `s` (whose faces give the clipping
/// half-spaces), for `dim` 2 or 3. `t`/`s` are `[4][3]` so one signature serves
/// both dimensions; only the first `dim + 1` rows are read. The target is
/// reoriented positively, both are translated so `t[0]` is the origin (point 1
/// of this header's top comment), and a degenerate clipping face gives 0.
KOKKOS_INLINE_FUNCTION double pair_measure(const double t_in[4][3], const double s_in[4][3], int dim) {
  double t[4][3], s[4][3];
  for (int v = 0; v < 4; ++v) {
    for (int k = 0; k < 3; ++k) {
      t[v][k] = t_in[v][k] - t_in[0][k];
      s[v][k] = s_in[v][k] - t_in[0][k];
    }
  }
  if (dim == 2) {
    double verts[3][3] = {{t[0][0], t[0][1], 0.0}, {t[1][0], t[1][1], 0.0}, {t[2][0], t[2][1], 0.0}};
    const double twice_area = (verts[1][0] - verts[0][0]) * (verts[2][1] - verts[0][1]) -
                              (verts[2][0] - verts[0][0]) * (verts[1][1] - verts[0][1]);
    if (twice_area < 0.0) {
      for (int k = 0; k < 3; ++k) { const double tmp = verts[1][k]; verts[1][k] = verts[2][k]; verts[2][k] = tmp; }
    }
    if (twice_area == 0.0) return 0.0;

    ClipPoly poly;
    init_poly_2d(poly, verts);

    double plane_n[3][3];
    double plane_d[3];
    for (int f = 0; f < 3; ++f) {
      if (!inward_plane<2>(s, f, plane_n[f], plane_d[f])) return 0.0;
    }
    if (!clip_2d(poly, plane_n, plane_d, 3)) return 0.0;
    const double m = reduce_area_2d(poly);
    return m > 0.0 ? m : 0.0;
  }

  double verts[4][3] = {{t[0][0], t[0][1], t[0][2]},
                        {t[1][0], t[1][1], t[1][2]},
                        {t[2][0], t[2][1], t[2][2]},
                        {t[3][0], t[3][1], t[3][2]}};
  if (orient_sign_3d(verts) < 0.0) {
    for (int k = 0; k < 3; ++k) { const double tmp = verts[1][k]; verts[1][k] = verts[2][k]; verts[2][k] = tmp; }
  }
  ClipPoly poly;
  init_tet(poly, verts);

  double plane_n[4][3];
  double plane_d[4];
  for (int f = 0; f < 4; ++f) {
    if (!inward_plane<3>(s, f, plane_n[f], plane_d[f])) return 0.0;
  }
  if (!clip_3d(poly, plane_n, plane_d, 4)) return 0.0;
  const double m = reduce_volume_3d(poly);
  return m > 0.0 ? m : 0.0;
}

/// The measure of a simplex: the volume of a tetrahedron (`dim == 3`) or the
/// area of a triangle in the xy-plane (`dim == 2`), unsigned, from its edge
/// vectors out of vertex 0. The supermesh measures each cell as the sum of its
/// simplices' measures (in simplex order), so the coverage audit compares the
/// clipped overlaps against the geometry that was actually clipped; host and
/// device call this one function, so the measures are the same bits on both.
KOKKOS_INLINE_FUNCTION double simplex_measure(const double v[4][3], int dim) {
  const double e0[3] = {v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]};
  const double e1[3] = {v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]};
  if (dim == 2) {
    const double cross = e0[0] * e1[1] - e0[1] * e1[0];
    return (cross < 0.0 ? -cross : cross) * 0.5;
  }
  const double e2[3] = {v[3][0] - v[0][0], v[3][1] - v[0][1], v[3][2] - v[0][2]};
  const double det = e0[0] * (e1[1] * e2[2] - e1[2] * e2[1]) -
                     e0[1] * (e1[0] * e2[2] - e1[2] * e2[0]) +
                     e0[2] * (e1[0] * e2[1] - e1[1] * e2[0]);
  return (det < 0.0 ? -det : det) * kOneSixth;
}

}  // namespace fuse::supermesh_clip

namespace fuse::device {

/// Runs `pair_measure` over every candidate pair of a CSR (`offsets`, size
/// n_t + 1, into `src_index`), one Kokkos thread per PAIR rather than per
/// target simplex, so a target with many candidates does not hold up its
/// warp. Each pair's measure lands at the CSR slot its source index
/// occupies; every slot is computed by the same `pair_measure` call on the
/// same inputs whatever the thread layout, so the measures are bitwise those
/// of a sequential loop over the CSR. `OffsetView` and `IndexView` are any
/// rank-1 integer views in `Space` (the supermesh passes the `std::size_t`
/// CSR `fuse::search::BoxIndex` returns); `TVerts`/`SVerts` are any rank-3
/// `[n][4][3]` views in `Space`, a batch's subview included.
template <class Space, class TVerts, class SVerts, class OffsetView, class IndexView>
[[nodiscard]] Kokkos::View<double*, Space> clip_measures(const TVerts& t_verts,
                                                         const SVerts& s_verts,
                                                         const OffsetView& offsets,
                                                         const IndexView& src_index, int dim) {
  using ExecSpace = typename Space::execution_space;
  using Policy = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::int64_t>>;
  const auto nt = static_cast<std::int64_t>(t_verts.extent(0));
  const auto np = static_cast<std::int64_t>(src_index.extent(0));
  Kokkos::View<double*, Space> measures(
      Kokkos::view_alloc("fuse::device::supermesh_clip_measures", Kokkos::WithoutInitializing),
      src_index.extent(0));
  Kokkos::View<int*, Space> pair_target(
      Kokkos::view_alloc("fuse::device::supermesh_pair_target", Kokkos::WithoutInitializing),
      src_index.extent(0));
  Kokkos::parallel_for(
      "fuse::device::supermesh_pair_target", Policy(0, nt), KOKKOS_LAMBDA(const std::int64_t t) {
        for (auto slot = offsets(t); slot < offsets(t + 1); ++slot) {
          pair_target(slot) = static_cast<int>(t);
        }
      });
  Kokkos::parallel_for(
      "fuse::device::supermesh_clip", Policy(0, np), KOKKOS_LAMBDA(const std::int64_t slot) {
        const int t = pair_target(slot);
        const auto s = src_index(slot);
        double tv[4][3];
        double sv[4][3];
        for (int v = 0; v < 4; ++v) {
          for (int k = 0; k < 3; ++k) {
            tv[v][k] = t_verts(t, v, k);
            sv[v][k] = s_verts(s, v, k);
          }
        }
        measures(slot) = fuse::supermesh_clip::pair_measure(tv, sv, dim);
      });
  return measures;
}

}  // namespace fuse::device
