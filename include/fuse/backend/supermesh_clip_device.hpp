// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// The supermesh clip itself (fuse::device::pair_measure, below), moved to a
/// Kokkos device kernel, completing the arc
/// supermesh_candidates_device.hpp's broad phase started (GitHub issue #15:
/// "supermesh clipping runs only on the host"). That header's own "WHY THE
/// CLIP ITSELF STAYS ON THE HOST" comment found the algorithm device-portable
/// (no recursion, no heap allocation, only fixed-size stack buffers on the
/// path `build_supermesh_weights` actually calls) and identified three
/// build-system obstacles in the VENDORED r3d/r2d sources: no
/// `KOKKOS_FUNCTION` annotation, a debug-only `fprintf` not device-callable,
/// and a plain-C translation unit (nvcc picks device compilation by
/// language). This header resolves all three by hand-porting, not patching:
/// a clean-room, FUSE-owned, header-only reimplementation of exactly the six
/// calls `supermesh.cpp`'s `intersect()` makes
/// (`r3d_init_tet`/`r3d_clip`/`r3d_reduce`/`r3d_orient`,
/// `r2d_init_poly`/`r2d_clip`/`r2d_reduce`), restricted to the ONE polynomial
/// order that caller ever asks for (`polyorder == 0`, i.e. volume/area only
/// -- `R3D_NUM_MOMENTS(0) == R2D_NUM_MOMENTS(0) == 1`). It is pure C++,
/// annotated `KOKKOS_FUNCTION`, has no `fprintf` anywhere (the vendored
/// debug message is simply not reproduced -- a buffer overflow here returns
/// `false`, exactly like the vendored `r3d_clip`'s own release-build return
/// value, just without the diagnostic print), and lives in a `.hpp` included
/// from `supermesh.cpp`, a translation unit nvcc_wrapper already compiles as
/// CUDA C++ on a Kokkos-CUDA build -- no change to `cmake/FuseDependencies.cmake`
/// or the vendored r3d/r2d sources is needed, and the vendored copy can move
/// to any future pinned tag without touching this file (the "survives a
/// version bump" acceptance criterion).
///
/// EVERY arithmetic operation below is the SAME operation, in the SAME
/// order, on the SAME operands as the corresponding line of vendored
/// r3d.c/r2d.c (cross-checked line by line against the pinned tag read in
/// full for supermesh_candidates_device.hpp's own feasibility assessment).
/// That is what makes "host results bitwise unchanged" trivially true (the
/// host build never includes this header -- `supermesh.cpp`'s host branch is
/// untouched) and "device results match host within a stated tolerance"
/// something stronger than a coincidence: IEEE-754 double arithmetic is
/// itself deterministic given a fixed operation sequence. That includes the
/// vertex-centroid shift in `r3d_reduce`: r3d's generated r3d-config.h always
/// defines `SHIFT_POLY`, so the host 3D reduce takes it, while r2d.c never
/// sees that header and the host 2D reduce does not. The one remaining
/// host/device difference is contraction: FUSE compiles this kernel without
/// fused multiply-adds (`-ffp-contract=off`, and `--fmad=false` under nvcc,
/// src/CMakeLists.txt), but the vendored r3d.c/r2d.c are built with the
/// system C compiler's default (invariant I8 keeps FUSE's flags out of them),
/// which contracts where the target has FMA. Compiled without contraction on
/// both sides the two paths agree bitwise; as built, to a few ulps. Tests:
/// `supermesh_clip_device_test.cpp` and `supermesh_test.cpp`'s
/// `SupermeshDevice` suite; see also `docs/dev/device-resident-arcs.md`.
///
/// `MaxVerts` bounds the clip polygon's vertex buffer, exactly like
/// `R3D_MAX_VERTS` bounds the vendored one -- but the vendored bound (512,
/// `cmake/FuseDependencies.cmake`'s `R3D_MAX_VERTS` CACHE var) is sized for
/// clipping a polytope against an ARBITRARY number of half-spaces.
/// `build_supermesh_weights` only ever clips a tetrahedron against another
/// tetrahedron's 4 inward faces (3D) or a triangle against another
/// triangle's 3 inward edges (2D) -- a classical bound on the vertex count of
/// two tetrahedra's (or two triangles') intersection is 8 (6 in 2D); `kMaxVerts
/// = 32` below is four times that headroom, small enough to live in a
/// thread-local stack array without the register pressure 512 would cost on
/// a GPU, and is a compile-time constant exactly like the vendored bound, so
/// the same "returns false on overflow rather than writing out of bounds"
/// contract holds.
///
/// WHAT THIS DOES NOT DO: `inward_plane`'s own host implementation
/// (`src/backend/supermesh_detail.hpp`) is ALSO ported here rather than
/// reused, because it is templated on `fuse::Point` (a host/device-safe POD,
/// but the function itself is not annotated `KOKKOS_FUNCTION`, and adding
/// that annotation to a private, test-reaching header out of this header's
/// own scope is a layering change this issue does not ask for); the two
/// copies are kept in lockstep by the line-by-line cross-check this header's
/// own comment above states, and the device test compares the FULL
/// `build_supermesh_weights` result against the host path, not merely this
/// one function.

#include <cstddef>

#include <Kokkos_Core.hpp>

namespace fuse::device {

/// Four times the classical bound (8, resp. 6) on the vertex count of the
/// intersection of two tetrahedra (resp. two triangles) -- see this header's
/// own top comment for why this is independent of the vendored r3d/r2d
/// R3D_MAX_VERTS/R2D_MAX_VERTS (512), which is sized for a different,
/// unbounded-plane-count use this builder never exercises.
inline constexpr int kClipMaxVerts = 32;

/// r3d.c's ONE_SIXTH literal, so the volume is accumulated with the same
/// multiplication as the vendored reduce rather than a division by 6.
inline constexpr double kOneSixth = 0.16666666666666666666666666666666666666666666666666666667;

/// A doubly-linked vertex exactly like r3d_vertex/r2d_vertex: `nbrs[k]` is
/// the index of the k-th neighbour in the SAME buffer. `nbrs` always has
/// three slots (the 3D shape); the 2D port below uses only the first two,
/// matching r2d_vertex's own narrower pnbrs[2].
struct ClipVertex {
  int nbrs[3] = {-1, -1, -1};
  double pos[3] = {0.0, 0.0, 0.0};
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
/// vendored function -- the `-ONE_SIXTH *` prefactor there is folded into
/// this port's own caller (supermesh.cpp's `intersect()` only tests the
/// SIGN, which `ONE_SIXTH > 0` does not change, so the prefactor is dropped
/// here rather than reproduced as dead arithmetic. A mutation
/// (`supermesh-clip-device-orient-sign`) checks this sign test is load-bearing.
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
/// distances, edge bisection, re-linking, compaction) as the vendored
/// function, with its `#if !defined(NDEBUG) fprintf(...)` overflow
/// diagnostic simply omitted: the vendored function's own release-build
/// behaviour (return 0, nverts left in an undefined state past the
/// overflowing plane) is preserved as "return false", which the caller
/// below reads as measure 0 just like `supermesh.cpp`'s own degenerate-face
/// handling.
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
    // and leave its reindex entry unset. The vendored r3d_clip/r2d_clip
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
        if (nverts == kClipMaxVerts) return false;  // overflow: vendored release build's own fate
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
/// successive polynomial orders" block of the vendored function is a no-op
/// at order 0 (its loop runs `for (corder = 1; corder <= polyorder; ...)`,
/// vacuous when `polyorder == 0`), so the entire moment pyramid collapses to
/// what remains -- one SIXTH of the signed volume, accumulated one
/// tetrahedral fan triangle at a time, over EVERY face exactly once (the
/// `emarks` visited-half-edge bookkeeping below is the same mechanism the
/// vendored function uses to avoid visiting a face's edges more than once).
///
/// The fan volumes are formed relative to the vertex centroid `vc`, as the
/// vendored function does under `SHIFT_POLY`. r3d's generated r3d-config.h
/// always contains `#define SHIFT_POLY` (with an empty value), so the
/// `#ifdef SHIFT_POLY` blocks are compiled in. In absolute coordinates each
/// `sixv` is a difference of triple products of the coordinate magnitude,
/// so the rounding error grows with the distance from the origin; relative
/// to `vc` it scales with the polyhedron size instead. The volume moment is
/// not shifted back (r3d_shift_moments starts at m = 1).
KOKKOS_INLINE_FUNCTION double reduce_volume_3d(const ClipPoly& poly) {
  const int nverts = poly.nverts;
  if (nverts <= 0) return 0.0;
  double vc[3] = {0.0, 0.0, 0.0};
  for (int v = 0; v < nverts; ++v)
    for (int k = 0; k < 3; ++k) vc[k] += poly.verts[v].pos[k];
  for (int k = 0; k < 3; ++k) vc[k] /= nverts;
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
      const double v0[3] = {poly.verts[vcur].pos[0] - vc[0], poly.verts[vcur].pos[1] - vc[1],
                            poly.verts[vcur].pos[2] - vc[2]};

      int np = 0;
      for (np = 0; np < 3; ++np) {
        if (poly.verts[vnext].nbrs[np] == vcur) break;
      }
      vcur = vnext;
      pnext = (np + 1) % 3;
      emarks[vcur][pnext] = true;
      vnext = poly.verts[vcur].nbrs[pnext];

      while (vnext != vstart) {
        const double v2[3] = {poly.verts[vcur].pos[0] - vc[0], poly.verts[vcur].pos[1] - vc[1],
                              poly.verts[vcur].pos[2] - vc[2]};
        const double v1[3] = {poly.verts[vnext].pos[0] - vc[0], poly.verts[vnext].pos[1] - vc[1],
                              poly.verts[vnext].pos[2] - vc[2]};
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
/// vendored function's two-neighbour linking (`pnbrs[0]`/`pnbrs[1]`, not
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
    // and leave its reindex entry unset. The vendored r3d_clip/r2d_clip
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
/// vendored function's own simpler polyorder-0 loop). Unlike
/// `reduce_volume_3d`, no centroid shift: r2d.c does not include
/// r3d-config.h, so its `#ifdef SHIFT_POLY` blocks are not compiled and the
/// host path forms each edge term in absolute coordinates.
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
// inward_plane (fuse::supermesh_detail::inward_plane<Dim>'s device port):
// face `i` of a simplex omits vertex `i`; fills the inward unit normal and
// signed distance, returns false for a degenerate (zero-length/zero-area)
// face exactly like the host version.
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

/// The device twin of `supermesh.cpp`'s anonymous-namespace `intersect()`:
/// same branch on `dim`, same orientation normalisation of the TARGET
/// simplex `t` (the polytope being clipped), same per-face inward-plane
/// construction from the SOURCE simplex `s` (the clipping half-spaces), same
/// degenerate-face-clips-to-zero convention. `t`/`s` are `[4][3]` so one
/// signature serves both dimensions; only the first `dim + 1` rows are
/// read.
KOKKOS_INLINE_FUNCTION double pair_measure(const double t[4][3], const double s[4][3], int dim) {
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

/// Runs `pair_measure` over every candidate pair named by a
/// `fuse::device::candidate_pairs` CSR (`supermesh_candidates_device.hpp`),
/// one Kokkos thread per target simplex, writing each pair's measure at the
/// SAME CSR slot its source index occupies -- so the caller's existing
/// accumulation loop (iterate `offsets`/`src_index` in order) needs only to
/// read `measures(slot)` instead of calling the host `intersect()`.
template <class Space>
[[nodiscard]] Kokkos::View<double*, Space> clip_measures(
    const Kokkos::View<double* [4][3], Space>& t_verts,
    const Kokkos::View<double* [4][3], Space>& s_verts,
    const Kokkos::View<int*, Space>& offsets, const Kokkos::View<int*, Space>& src_index, int dim) {
  using ExecSpace = typename Space::execution_space;
  const int nt = static_cast<int>(t_verts.extent(0));
  Kokkos::View<double*, Space> measures(
      Kokkos::view_alloc("fuse::device::supermesh_clip_measures", Kokkos::WithoutInitializing),
      src_index.extent(0));
  Kokkos::parallel_for(
      "fuse::device::supermesh_clip", Kokkos::RangePolicy<ExecSpace>(0, nt),
      KOKKOS_LAMBDA(const int t) {
        double tv[4][3];
        for (int v = 0; v < 4; ++v)
          for (int k = 0; k < 3; ++k) tv[v][k] = t_verts(t, v, k);
        for (int slot = offsets(t); slot < offsets(t + 1); ++slot) {
          const int s = src_index(slot);
          double sv[4][3];
          for (int v = 0; v < 4; ++v)
            for (int k = 0; k < 3; ++k) sv[v][k] = s_verts(s, v, k);
          measures(slot) = pair_measure(tv, sv, dim);
        }
      });
  return measures;
}

}  // namespace fuse::device
