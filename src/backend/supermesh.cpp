// SPDX-License-Identifier: BSD-3-Clause
#include "fuse/backend/supermesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "fuse/backend/supermesh_candidates_device.hpp"
#include "fuse/backend/supermesh_clip_device.hpp"
#include "fuse/base/error.hpp"
#include "fuse/search/box_index.hpp"
#include "fuse/search/types.hpp"

#include "supermesh_detail.hpp"

extern "C" {
#include "r2d.h"
#include "r3d.h"
}

namespace fuse {
namespace {

/// A simplex lifted out of a MeshView, with the cell it belongs to.
struct Simplex {
  std::array<Point, 4> p{};      ///< dim+1 of these are used
  std::size_t          parent = 0;
  double               lo[3] = {0, 0, 0};
  double               hi[3] = {0, 0, 0};
};

[[nodiscard]] double coord(const Point& p, int k) {
  return k == 0 ? p.x : (k == 1 ? p.y : p.z);
}

/// Every simplex of every entity at `dim`, with its bounding box. Rejects when
/// a view carries no geometry: that is legal for a view (the contract says so)
/// but it is not something to build a supermesh from.
[[nodiscard]] Result<std::vector<Simplex>> lift(const MeshView& m, int dim,
                                                const char* which) {
  const std::size_t n = m.entity_count(dim);
  std::vector<Simplex> out;
  out.reserve(n * (dim == 3 ? 6 : 2));
  for (std::size_t c = 0; c < n; ++c) {
    const std::size_t ns = m.simplex_count(dim, c);
    if (ns == 0) {
      return Failure{
          "E-REMAP-NOGEOMETRY",
          std::string{which} + " mesh reports no simplices for entity " +
              std::to_string(c) +
              ", so it carries no geometry to intersect. A supermesh built "
              "from it would be empty, which is indistinguishable from two "
              "meshes that genuinely do not overlap"};
    }
    for (std::size_t s = 0; s < ns; ++s) {
      Simplex sx;
      sx.parent = c;
      m.simplex_points(dim, c, s, sx.p.data());
      for (int k = 0; k < 3; ++k) {
        sx.lo[k] = coord(sx.p[0], k);
        sx.hi[k] = sx.lo[k];
      }
      for (int v = 1; v <= dim; ++v) {
        for (int k = 0; k < 3; ++k) {
          sx.lo[k] = std::min(sx.lo[k], coord(sx.p[v], k));
          sx.hi[k] = std::max(sx.hi[k], coord(sx.p[v], k));
        }
      }
      out.push_back(sx);
    }
  }
  return out;
}

/// `axis1d` is the coordinate axis `build_supermesh_weights` selected for a
/// 1D pair -- `dim == 1` tests ONLY that axis, since the
/// other two are the pair's (near-)constant flat coordinates, not a second
/// dimension to be boxed in. Ignored for `dim >= 2`.
[[nodiscard]] bool boxes_overlap(const Simplex& a, const Simplex& b, int dim,
                                 int axis1d) {
  if (dim == 1) {
    return !(a.hi[axis1d] < b.lo[axis1d] || b.hi[axis1d] < a.lo[axis1d]);
  }
  for (int k = 0; k < dim; ++k) {
    if (a.hi[k] < b.lo[k] || b.hi[k] < a.lo[k]) return false;
  }
  return true;
}

// --- the geometric kernel --------------------------------------------------
//
// r3d and r2d clip a polytope against half-spaces, keeping the side where
// `dot(n, x) + d >= 0` (verified in their clip loops: a vertex with a negative
// signed distance is the one discarded). So the planes of the CLIPPING simplex
// must point INWARD.
//
// The planes are constructed here rather than with r3d_tet_faces_from_verts,
// and the inward direction is established by TESTING against the opposite
// vertex instead of relying on a vertex-ordering convention. The contract on
// MeshView deliberately does not require an orientation, so there is no
// ordering to rely on -- and an outward-pointing plane would not error, it
// would silently return the complement's measure.
//
// `inward_plane` itself lives in supermesh_detail.hpp, a private header
// rather than in this anonymous namespace, so
// test/backend/supermesh_test.cpp can call it directly with a manufactured
// degenerate face (not possible through the public MeshView grammar alone).
using fuse::supermesh_detail::inward_plane;

/// The exact measure of the intersection of two simplices. `axis1d` is the
/// coordinate axis to read for `dim == 1` (hard-coding `.x`
/// would silently measure the wrong thing -- an EMPTY overlap on every pair for
/// a y- or z-aligned line, since both "intervals" degenerate to the same
/// constant x); ignored for `dim >= 2`.
[[nodiscard]] double intersect(const Simplex& t, const Simplex& s, int dim,
                               int axis1d) {
  if (dim == 1) {
    // An overlap of intervals is a subtraction. Using a clipper here would add
    // rounding rather than remove it.
    const double tlo = std::min(coord(t.p[0], axis1d), coord(t.p[1], axis1d));
    const double thi = std::max(coord(t.p[0], axis1d), coord(t.p[1], axis1d));
    const double slo = std::min(coord(s.p[0], axis1d), coord(s.p[1], axis1d));
    const double shi = std::max(coord(s.p[0], axis1d), coord(s.p[1], axis1d));
    return std::max(0.0, std::min(thi, shi) - std::max(tlo, slo));
  }

  if (dim == 2) {
    r2d_poly poly;
    r2d_rvec2 verts[3];
    for (int v = 0; v < 3; ++v) {
      verts[v].xy[0] = t.p[v].x;
      verts[v].xy[1] = t.p[v].y;
    }
    // r2d_init_poly documents counterclockwise input; a clockwise triangle
    // yields inverted edges and a zero or nonsense area. The signed area says
    // which we were handed, and MeshView promises nothing about it.
    const double twice_area =
        (verts[1].xy[0] - verts[0].xy[0]) * (verts[2].xy[1] - verts[0].xy[1]) -
        (verts[2].xy[0] - verts[0].xy[0]) * (verts[1].xy[1] - verts[0].xy[1]);
    if (twice_area < 0.0) std::swap(verts[1], verts[2]);
    if (twice_area == 0.0) return 0.0;  // degenerate target: no area to give
    r2d_init_poly(&poly, verts, 3);

    r2d_plane planes[3];
    for (int f = 0; f < 3; ++f) {
      double n[3], d;
      // A degenerate clipping edge has no half-plane to
      // give; clip to zero rather than silently impose no constraint.
      if (!inward_plane<2>(s.p, f, n, d)) return 0.0;
      planes[f].n.xy[0] = n[0];
      planes[f].n.xy[1] = n[1];
      planes[f].d = d;
    }
    r2d_clip(&poly, planes, 3);
    r2d_real moments[R2D_NUM_MOMENTS(0)];
    r2d_reduce(&poly, moments, 0);
    return moments[0] > 0.0 ? moments[0] : 0.0;
  }

  r3d_poly poly;
  r3d_rvec3 verts[4];
  for (int v = 0; v < 4; ++v) {
    verts[v].xyz[0] = t.p[v].x;
    verts[v].xyz[1] = t.p[v].y;
    verts[v].xyz[2] = t.p[v].z;
  }
  // Same reasoning as the 2D case: r3d_init_tet's moments come out negative
  // for a negatively oriented tetrahedron.
  if (r3d_orient(verts) < 0.0) std::swap(verts[1], verts[2]);
  r3d_init_tet(&poly, verts);

  r3d_plane planes[4];
  for (int f = 0; f < 4; ++f) {
    double n[3], d;
    // A degenerate clipping face has no half-plane to give;
    // clip to zero rather than silently impose no constraint.
    if (!inward_plane<3>(s.p, f, n, d)) return 0.0;
    planes[f].n.xyz[0] = n[0];
    planes[f].n.xyz[1] = n[1];
    planes[f].n.xyz[2] = n[2];
    planes[f].d = d;
  }
  r3d_clip(&poly, planes, 4);
  r3d_real moments[R3D_NUM_MOMENTS(0)];
  r3d_reduce(&poly, moments, 0);
  return moments[0] > 0.0 ? moments[0] : 0.0;
}

/// The host-side CSR of a device-accelerated broad phase: for each target
/// simplex `t` (by position in `ts`), every source simplex index `s` (by
/// position in `ss`) whose box overlaps, found by
/// `fuse::device::candidate_pairs` (supermesh_candidates_device.hpp) rather
/// than this file's own nested `boxes_overlap` loop.
///
/// ONLY CALLED for `dim >= 2`: `fuse::device::boxes_overlap_on_space` tests
/// axes `0 .. dim - 1` unconditionally, exactly `boxes_overlap`'s own
/// `dim >= 2` branch above -- the SAME per-axis test, so the candidate set
/// this returns is IDENTICAL to what the brute-force loop below would keep.
/// `boxes_overlap`'s `dim == 1` branch tests a SINGLE CALLER-CHOSEN axis
/// (`axis1d`, picked per pair of meshes further down in
/// `build_supermesh_weights`, not always axis 0) -- a test the device
/// kernel has no `axis1d` parameter for, so using it for `dim == 1` would
/// silently filter on the wrong axis whenever `axis1d != 0`. The 1D case
/// stays on the existing brute-force loop unconditionally, in every
/// execution space, for exactly this reason.
struct HostCandidateCsr {
  std::vector<int> offsets;    ///< size ts.size() + 1
  std::vector<int> src_index;  ///< size offsets.back(); CSR columns into `ss`
};

[[nodiscard]] HostCandidateCsr device_candidate_pairs(const std::vector<Simplex>& ts,
                                                      const std::vector<Simplex>& ss, int dim) {
  using Space = Kokkos::DefaultExecutionSpace::memory_space;
  const std::size_t nt = ts.size();
  const std::size_t ns = ss.size();

  // A defect class to avoid here (see mls_weights.cpp's
  // build_mls_weights_device, which has the identical hazard for the MLS
  // builder and documents it in full):
  // a `double* [3]` rank-2 view's PER-SPACE default layout differs between
  // Host and Cuda, so a plain HostSpace mirror is layout-incompatible with
  // a same-shape device view and `Kokkos::deep_copy` cannot bridge both a
  // memory-space and a layout change at once. `Kokkos::create_mirror_view`
  // derives the mirror's layout FROM the device view instead of assuming
  // Host's own default, which is the fix.
  Kokkos::View<double* [3], Space> t_lo_d(
      Kokkos::view_alloc("fuse::supermesh_t_lo_d", Kokkos::WithoutInitializing), nt);
  Kokkos::View<double* [3], Space> t_hi_d(
      Kokkos::view_alloc("fuse::supermesh_t_hi_d", Kokkos::WithoutInitializing), nt);
  Kokkos::View<double* [3], Space> s_lo_d(
      Kokkos::view_alloc("fuse::supermesh_s_lo_d", Kokkos::WithoutInitializing), ns);
  Kokkos::View<double* [3], Space> s_hi_d(
      Kokkos::view_alloc("fuse::supermesh_s_hi_d", Kokkos::WithoutInitializing), ns);
  auto t_lo_h = Kokkos::create_mirror_view(t_lo_d);
  auto t_hi_h = Kokkos::create_mirror_view(t_hi_d);
  auto s_lo_h = Kokkos::create_mirror_view(s_lo_d);
  auto s_hi_h = Kokkos::create_mirror_view(s_hi_d);
  for (std::size_t i = 0; i < nt; ++i) {
    for (int k = 0; k < 3; ++k) {
      t_lo_h(i, k) = ts[i].lo[k];
      t_hi_h(i, k) = ts[i].hi[k];
    }
  }
  for (std::size_t i = 0; i < ns; ++i) {
    for (int k = 0; k < 3; ++k) {
      s_lo_h(i, k) = ss[i].lo[k];
      s_hi_h(i, k) = ss[i].hi[k];
    }
  }
  Kokkos::deep_copy(t_lo_d, t_lo_h);
  Kokkos::deep_copy(t_hi_d, t_hi_h);
  Kokkos::deep_copy(s_lo_d, s_lo_h);
  Kokkos::deep_copy(s_hi_d, s_hi_h);

  const fuse::device::CandidatePairs<Space> pairs =
      fuse::device::candidate_pairs<Space>(t_lo_d, t_hi_d, s_lo_d, s_hi_d, dim);

  auto offsets_h = Kokkos::create_mirror_view(pairs.offsets);
  Kokkos::deep_copy(offsets_h, pairs.offsets);
  auto src_index_h = Kokkos::create_mirror_view(pairs.src_index);
  Kokkos::deep_copy(src_index_h, pairs.src_index);

  HostCandidateCsr out;
  out.offsets.assign(offsets_h.data(), offsets_h.data() + offsets_h.extent(0));
  out.src_index.assign(src_index_h.data(), src_index_h.data() + src_index_h.extent(0));
  return out;
}

[[nodiscard]] search::Box to_search_box(const Simplex& s) {
  search::Box b;
  b.lo = search::Point{s.lo[0], s.lo[1], s.lo[2]};
  b.hi = search::Point{s.hi[0], s.hi[1], s.hi[2]};
  return b;
}

/// Read once per process, the same pattern `native_halo.cpp`'s
/// `FUSE_REMAP_HALO_TRACE` uses: an escape hatch that keeps the ALL-PAIRS
/// loop reachable on demand, per the issue's acceptance criterion that the
/// reference stay available, not just deleted once the index lands. Not
/// read by anything else: the index is the default for dim >= 2 precisely
/// because it is now the faster AND the exact-same-answer path
/// (`HostIndexedCandidatesMatchBruteForceIn2DAnd3D`, supermesh_test.cpp).
[[nodiscard]] bool host_brute_force_forced() {
  const bool forced = std::getenv("FUSE_SUPERMESH_HOST_BRUTE_FORCE") != nullptr;  // not cached: gtest runs many TEST()s per process
  return forced;
}

/// The host broad phase for `dim >= 2`: `search::BoxIndex` (ArborX BVH)
/// built once over the SOURCE simplices' boxes, queried once with every
/// TARGET simplex's box (`BoxIndex::query_boxes`, box_index.hpp) --
/// replacing the O(n_t * n_s) nested loop below with an O(n_s log n_s +
/// n_t log n_s + hits) tree build and batched query. `query_boxes` applies
/// the SAME exact per-axis overlap test (`ArborX::intersects(Box)` against
/// an unpadded tree) that `boxes_overlap`'s `dim >= 2` branch does -- no
/// padding, no tolerance -- so the candidate set, and therefore the
/// resulting weights, are identical to the nested loop's, not merely
/// close (verified directly, not just inferred: see the test cited above).
/// Excluded for `dim == 1` for the identical reason `device_candidate_pairs`
/// is: the box test here has no analogue of the 1D path's caller-chosen
/// single axis (`axis1d`), so it would silently filter on the wrong axis
/// whenever that axis is not axis 0 -- the 1D case stays on the nested loop
/// unconditionally, in every execution space and regardless of this flag.
[[nodiscard]] Result<HostCandidateCsr> host_indexed_candidate_pairs(
    const std::vector<Simplex>& ts, const std::vector<Simplex>& ss) {
  std::vector<search::Box> s_boxes;
  s_boxes.reserve(ss.size());
  for (const Simplex& s : ss) s_boxes.push_back(to_search_box(s));
  auto index = search::BoxIndex::build(std::move(s_boxes), search::ExecutionSpace::Host);
  if (!index.ok()) return index.error();

  std::vector<search::Box> t_boxes;
  t_boxes.reserve(ts.size());
  for (const Simplex& t : ts) t_boxes.push_back(to_search_box(t));
  const Result<search::QueryResult> queried = index.value().query_boxes(t_boxes);
  if (!queried.ok()) return queried.error();

  HostCandidateCsr out;
  out.offsets.reserve(queried.value().offsets.size());
  for (const std::size_t off : queried.value().offsets) {
    out.offsets.push_back(static_cast<int>(off));
  }
  out.src_index.reserve(queried.value().indices.size());
  for (const std::size_t idx : queried.value().indices) {
    out.src_index.push_back(static_cast<int>(idx));
  }
  return out;
}

/// The clip itself (GitHub issue #15), run as a device kernel for every CSR
/// pair `device_candidate_pairs` kept: `fuse::device::clip_measures`
/// (supermesh_clip_device.hpp) is the device twin of this file's own
/// `intersect()`, so the measure returned at CSR slot `idx` is exactly what
/// `intersect(ts[t], ss[src_index[idx]], dim, axis1d)` would have computed
/// on the host, for every `dim >= 2` pair (the only case this is called
/// for -- `axis1d` is a `dim == 1` concept and plays no role here).
[[nodiscard]] std::vector<double> device_clip_measures(const std::vector<Simplex>& ts,
                                                        const std::vector<Simplex>& ss,
                                                        const HostCandidateCsr& csr, int dim) {
  using Space = Kokkos::DefaultExecutionSpace::memory_space;
  const std::size_t nt = ts.size();
  const std::size_t ns = ss.size();

  // [4][3]: up to 4 vertices (a tetrahedron; only the first dim + 1 rows
  // are meaningful for a 2D pair), 3 coordinates each. Same
  // create_mirror_view discipline as device_candidate_pairs above and for
  // the identical reason (per-space default layout for a rank >= 2 view).
  Kokkos::View<double* [4][3], Space> t_verts_d(
      Kokkos::view_alloc("fuse::supermesh_t_verts_d", Kokkos::WithoutInitializing), nt);
  Kokkos::View<double* [4][3], Space> s_verts_d(
      Kokkos::view_alloc("fuse::supermesh_s_verts_d", Kokkos::WithoutInitializing), ns);
  auto t_verts_h = Kokkos::create_mirror_view(t_verts_d);
  auto s_verts_h = Kokkos::create_mirror_view(s_verts_d);
  for (std::size_t i = 0; i < nt; ++i) {
    for (int v = 0; v < 4; ++v) {
      t_verts_h(i, v, 0) = ts[i].p[v].x;
      t_verts_h(i, v, 1) = ts[i].p[v].y;
      t_verts_h(i, v, 2) = ts[i].p[v].z;
    }
  }
  for (std::size_t i = 0; i < ns; ++i) {
    for (int v = 0; v < 4; ++v) {
      s_verts_h(i, v, 0) = ss[i].p[v].x;
      s_verts_h(i, v, 1) = ss[i].p[v].y;
      s_verts_h(i, v, 2) = ss[i].p[v].z;
    }
  }
  Kokkos::deep_copy(t_verts_d, t_verts_h);
  Kokkos::deep_copy(s_verts_d, s_verts_h);

  Kokkos::View<int*, Space> offsets_d(
      Kokkos::view_alloc("fuse::supermesh_clip_offsets_d", Kokkos::WithoutInitializing),
      csr.offsets.size());
  Kokkos::View<int*, Space> src_index_d(
      Kokkos::view_alloc("fuse::supermesh_clip_src_index_d", Kokkos::WithoutInitializing),
      csr.src_index.size());
  auto offsets_h = Kokkos::create_mirror_view(offsets_d);
  auto src_index_h = Kokkos::create_mirror_view(src_index_d);
  for (std::size_t i = 0; i < csr.offsets.size(); ++i) offsets_h(i) = csr.offsets[i];
  for (std::size_t i = 0; i < csr.src_index.size(); ++i) src_index_h(i) = csr.src_index[i];
  Kokkos::deep_copy(offsets_d, offsets_h);
  Kokkos::deep_copy(src_index_d, src_index_h);

  const Kokkos::View<double*, Space> measures_d =
      fuse::device::clip_measures<Space>(t_verts_d, s_verts_d, offsets_d, src_index_d, dim);
  auto measures_h = Kokkos::create_mirror_view(measures_d);
  Kokkos::deep_copy(measures_h, measures_d);

  std::vector<double> out(measures_h.data(), measures_h.data() + measures_h.extent(0));
  return out;
}

}  // namespace

Result<RemapWeights> build_supermesh_weights(const MeshView& src,
                                             const MeshView& tgt, int dim,
                                             Conservation conservation) {
  // Extensive normalises by the SOURCE cell's own measure (columns sum to 1,
  // the whole source amount redistributed); every other value (Intensive,
  // and None for a caller that has not threaded a channel's declared
  // conservation through) uses the target-measure normalisation (rows sum
  // to 1).
  const bool extensive = conservation == Conservation::Extensive;
  if (dim < 1 || dim > 3) {
    return Failure{"E-REMAP-DIM",
                   "supermesh weights are defined for entity dimension 1, 2 "
                   "or 3, not " +
                       std::to_string(dim)};
  }

  auto s_lift = lift(src, dim, "source");
  if (!s_lift.ok()) return s_lift.error();
  auto t_lift = lift(tgt, dim, "target");
  if (!t_lift.ok()) return t_lift.error();
  const std::vector<Simplex>& ss = s_lift.value();
  const std::vector<Simplex>& ts = t_lift.value();

  // The 2D kernel is PLANAR: it clips in (x, y) and ignores z. Handed a
  // surface embedded in three-space -- a codimension-1 mesh, the box skin for
  // instance -- it would silently return the measure of the shadow on the
  // xy-plane, which is a plausible number and the wrong one. Reject instead.
  //
  // Supporting it properly needs a surface parameterisation (or great-circle
  // geometry for the spherical case, which is what the TempestRemap tier is
  // for), not a different clipper.
  if (dim == 2) {
    const auto out_of_plane = [](const std::vector<Simplex>& v) {
      double zlo = 0.0, zhi = 0.0;
      bool first = true;
      for (const Simplex& s : v) {
        for (int k = 0; k <= 2; ++k) {
          const double z = s.p[k].z;
          if (first) { zlo = zhi = z; first = false; }
          zlo = std::min(zlo, z);
          zhi = std::max(zhi, z);
        }
      }
      return zhi - zlo;
    };
    const double spread = std::max(out_of_plane(ss), out_of_plane(ts));
    if (spread > 0.0) {
      return Failure{
          "E-REMAP-NONPLANAR",
          "the 2D supermesh kernel clips in the xy-plane, and these surfaces "
          "span " + std::to_string(spread) +
              " in z. Projecting them would return the measure of their "
              "shadow, which is a plausible wrong answer; a surface pair needs "
              "a parameterisation (or great-circle geometry on the sphere, "
              "which the TempestRemap tier provides)"};
    }
  }

  // The 1D kernel (`intersect`'s `dim == 1` branch) is a single coordinate
  // subtraction, with no analogue of the check just above.
  // Reading `.x` unconditionally has two silent failure modes: a
  // line laid out along y or z has every pair of "intervals" degenerate to
  // the SAME constant x, so every overlap computes to exactly 0 -- an
  // EMPTY matrix returned as SUCCESS, indistinguishable from a target
  // field correctly left at zero; and a genuinely diagonal line would have
  // its x-SHADOW measured instead of its own length, a plausible but wrong
  // number for exactly the reason the dim == 2 check above refuses
  // projection rather than risk it.
  //
  // Both are closed the SAME way: find the single coordinate axis along
  // which these segments actually vary (not necessarily x -- a beam laid
  // out along y or z is handled, matching
  // `build_consistent_interp_weights_1d`'s own axis choice,
  // consistent_interp.hpp), and refuse outright, the SAME way the dim == 2
  // check does, when the segments are not aligned with any SINGLE
  // coordinate axis -- i.e. when projecting onto the chosen axis would
  // measure a shadow, not a length.
  int axis1d = 0;
  if (dim == 1) {
    double lo[3], hi[3];
    bool first = true;
    const auto fold = [&](const std::vector<Simplex>& v) {
      for (const Simplex& s : v) {
        for (int vtx = 0; vtx <= 1; ++vtx) {
          for (int k = 0; k < 3; ++k) {
            const double c = coord(s.p[vtx], k);
            if (first) { lo[k] = hi[k] = c; }
            lo[k] = std::min(lo[k], c);
            hi[k] = std::max(hi[k], c);
          }
          first = false;
        }
      }
    };
    fold(ss);
    fold(ts);
    double spread[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    for (int k = 1; k < 3; ++k) {
      if (spread[k] > spread[axis1d]) axis1d = k;
    }
    const double diameter = spread[axis1d];
    const double tol = std::max(diameter, 1.0) * supermesh_detail::kSupermeshCoverageTol;
    int nonzero_axes = 0;
    for (int k = 0; k < 3; ++k) {
      if (spread[k] > tol) ++nonzero_axes;
    }
    if (nonzero_axes > 1) {
      return Failure{
          "E-REMAP-NONPLANAR",
          "the 1D supermesh kernel clips along a single coordinate axis, and "
          "these segments vary along more than one (spread x=" +
              std::to_string(spread[0]) + " y=" + std::to_string(spread[1]) +
              " z=" + std::to_string(spread[2]) +
              "). Projecting onto one axis would measure the segments' "
              "SHADOW, not their own length -- a plausible wrong answer; a "
              "non-axis-aligned 1D interface needs an arc-length "
              "parameterisation, not a coordinate subtraction"};
    }
  }

  RemapWeights w;
  w.n_rows = tgt.entity_count(dim);
  w.n_cols = src.entity_count(dim);
  w.order = 1;

  // Accumulated supermesh measure per (target cell, source cell). A map keyed
  // on the pair, not a dense matrix: the supermesh of two resolved meshes is
  // extremely sparse, and a dense n_rows x n_cols would be the dominant cost
  // and the dominant memory at any realistic size.
  std::map<std::pair<std::size_t, std::size_t>, double> acc;
  std::vector<double> src_covered(w.n_cols, 0.0);
  std::vector<double> tgt_covered(w.n_rows, 0.0);

  // --- the negligible-overlap floor ----------------------------------------
  //
  // Two simplices that merely SHARE A FACE have an intersection of measure
  // zero, but clipping one against the other's coplanar plane returns a
  // rounding-level positive: measured at up to 1.1e-16 of a cell on an
  // identity pair, where it produced 84 spurious off-diagonal entries beside
  // the 27 real ones.
  //
  // Those entries are not numerically harmful -- the diagonal was exactly 1
  // and both residuals were at rounding -- but they are not free either. An
  // entry in the matrix is a DATA DEPENDENCY: in parallel it makes the target
  // rank wait on the source rank that owns that cell, for a contribution of
  // 1e-16. Dropping them is about the communication graph, not about accuracy.
  //
  // The floor is RELATIVE to the target cell's measure, because that is what
  // the weight is divided by and because an absolute epsilon would mean
  // something different on every mesh scale. A contribution below it cannot
  // move a double-precision result. It is applied BEFORE the audit, so mass
  // lost to the floor is reported in `max_col_defect` rather than concealed by
  // computing the audit from entries that were then discarded.
  constexpr double kNegligible = 1e-12;
  // The coverage tolerance itself, and the rejection it backs,
  // live in supermesh_detail::audit_coverage -- the same relative
  // tolerance intx_weights.cpp's MOAB path uses for its over_src/over_tgt
  // audit (`kCoverageTol` there), so the two paths reject on the same
  // threshold, and unit-testable directly (test/backend/supermesh_test.cpp).

  // The broad phase moves off the nested O(n_t * n_s) box-test loop for
  // every `dim >= 2` pair, on both execution spaces. Device uses
  // `fuse::device::candidate_pairs` AND runs the clip itself as a device
  // kernel, `fuse::device::clip_measures` (supermesh_clip_device.hpp, GitHub
  // issue #15). Host uses `search::BoxIndex` (host_indexed_candidate_pairs,
  // above) with the host `intersect()`, unless `FUSE_SUPERMESH_HOST_BRUTE_
  // FORCE` asks for the nested loop explicitly (host_brute_force_forced,
  // above) -- kept reachable as the reference a spatial index must
  // reproduce (`HostIndexedCandidatesMatchBruteForceIn2DAnd3D`,
  // supermesh_test.cpp). `dim == 1` stays on the nested loop everywhere
  // (device_candidate_pairs's own comment states why: neither box test has
  // an `axis1d` parameter). Every broad phase applies the IDENTICAL per-axis
  // box test the nested loop does (`boxes_overlap`'s `dim >= 2` branch), so
  // the candidate set and the accumulation order are unaffected by which
  // one ran; Host mode's weights are bitwise unaffected by the Device
  // branch existing at all.
  const auto space_r = search::resolve_execution_space();
  if (!space_r.ok()) return space_r.error();
  const bool device_broad_phase = space_r.value() == search::ExecutionSpace::Device && dim >= 2;
  const bool host_indexed_broad_phase =
      !device_broad_phase && dim >= 2 && !host_brute_force_forced();

  if (device_broad_phase) {
    const HostCandidateCsr csr = device_candidate_pairs(ts, ss, dim);
    const std::vector<double> measures = device_clip_measures(ts, ss, csr, dim);
    for (std::size_t t = 0; t < ts.size(); ++t) {
      for (int idx = csr.offsets[t]; idx < csr.offsets[t + 1]; ++idx) {
        const std::size_t s = static_cast<std::size_t>(csr.src_index[idx]);
        const double m = measures[static_cast<std::size_t>(idx)];
        if (m <= 0.0) continue;
        acc[{ts[t].parent, ss[s].parent}] += m;
        src_covered[ss[s].parent] += m;
        tgt_covered[ts[t].parent] += m;
      }
    }
  } else if (host_indexed_broad_phase) {
    const Result<HostCandidateCsr> csr_r = host_indexed_candidate_pairs(ts, ss);
    if (!csr_r.ok()) return csr_r.error();
    const HostCandidateCsr& csr = csr_r.value();
    for (std::size_t t = 0; t < ts.size(); ++t) {
      for (int idx = csr.offsets[t]; idx < csr.offsets[t + 1]; ++idx) {
        const std::size_t s = static_cast<std::size_t>(csr.src_index[idx]);
        const double m = intersect(ts[t], ss[s], dim, axis1d);
        if (m <= 0.0) continue;
        acc[{ts[t].parent, ss[s].parent}] += m;
        src_covered[ss[s].parent] += m;
        tgt_covered[ts[t].parent] += m;
      }
    }
  } else {
    // Brute force over bounding-box-compatible pairs: the 1D path always
    // (axis1d has no indexed analogue, see above), or any dimension when
    // `FUSE_SUPERMESH_HOST_BRUTE_FORCE` forces the reference. O(n_t * n_s)
    // box tests -- the honest reference: exact, no tuning parameter, and
    // the candidate set a spatial index must reproduce exactly.
    for (const Simplex& t : ts) {
      for (const Simplex& s : ss) {
        if (!boxes_overlap(t, s, dim, axis1d)) continue;
        const double m = intersect(t, s, dim, axis1d);
        if (m <= 0.0) continue;
        acc[{t.parent, s.parent}] += m;
        src_covered[s.parent] += m;
        tgt_covered[t.parent] += m;
      }
    }
  }

  // --- assemble, and audit while assembling --------------------------------
  w.row.reserve(acc.size());
  w.col.reserve(acc.size());
  w.val.reserve(acc.size());
  double min_w = 1.0;
  std::vector<double> row_sum(w.n_rows, 0.0);
  std::vector<double> col_sum(w.n_cols, 0.0);  // Extensive's own "amount preserved" check
  std::size_t dropped = 0;
  for (const auto& [key, measure] : acc) {
    const auto [j, i] = key;
    // Extensive divides by the SOURCE cell's own measure (so the column
    // sums to 1, the amount fully redistributed); Intensive (and the
    // unchanged default) divides by the TARGET cell's, as always.
    const double divisor = extensive ? src.measure(dim, i) : tgt.measure(dim, j);
    if (!(divisor > 0.0)) {
      return Failure{"E-REMAP-MEASURE",
                     std::string(extensive ? "source" : "target") + " entity " +
                         std::to_string(extensive ? i : j) + " has measure " +
                         std::to_string(divisor) +
                         "; dividing by it would give an infinite weight"};
    }
    const double val = measure / divisor;
    if (val < kNegligible) {
      ++dropped;
      continue;
    }
    w.row.push_back(static_cast<std::int32_t>(j));
    w.col.push_back(static_cast<std::int32_t>(i));
    w.val.push_back(val);
    row_sum[j] += val;
    col_sum[i] += val;
    min_w = std::min(min_w, val);
  }
  // `acc.empty()` (no candidate pair overlapped at all) is
  // not the only way `w.val` ends up empty -- every accumulated entry
  // falling below `kNegligible` and being dropped does too, and the loop
  // above only updates `min_w` for a KEPT entry, so an all-dropped `acc`
  // would otherwise leave `min_w` at its initial 1.0. `RemapWeights`
  // documents zero for an empty matrix (`min_weight`'s own contract); key
  // on `w.val`, the matrix actually returned, not on `acc`, the
  // pre-filter accumulator.
  w.min_weight = w.val.empty() ? 0.0 : min_w;

  for (std::size_t i = 0; i < w.n_cols; ++i) {
    w.src_measure_total += src.measure(dim, i);
  }
  for (std::size_t j = 0; j < w.n_rows; ++j) {
    w.tgt_measure_total += tgt.measure(dim, j);
  }

  // Coverage in the SUPERMESH's own measure, so it is a pure geometric
  // fraction and inherits nothing from either mesh's measure convention.
  // Coverage from the KEPT entries, so it describes the matrix returned.
  std::fill(src_covered.begin(), src_covered.end(), 0.0);
  std::fill(tgt_covered.begin(), tgt_covered.end(), 0.0);
  for (std::size_t k = 0; k < w.val.size(); ++k) {
    const auto j = static_cast<std::size_t>(w.row[k]);
    const auto i = static_cast<std::size_t>(w.col[k]);
    // Recovers the RAW geometric intersection measure from the (already
    // divided) weight -- a purely geometric fact, independent of which
    // convention normalised it, so this must undo whichever division the
    // assembly loop above applied: Extensive divided by src.measure(i),
    // Intensive by tgt.measure(j).
    const double m = extensive ? w.val[k] * src.measure(dim, i) : w.val[k] * tgt.measure(dim, j);
    src_covered[i] += m;
    tgt_covered[j] += m;
  }
  // The MOAB path rejects E-REMAP-INTX when a cell is
  // assigned more area than it has (intx_weights.cpp's over_src/over_tgt
  // audit, kCoverageTol). This path must too: overlap inflated past the
  // cell it came from would otherwise pass as a wrong, conservative-looking
  // weight matrix instead of being caught. Checked against the SAME
  // kept-entries coverage the minimum already uses, so a degenerate cell
  // (contributing zero) cannot trip this.
  for (std::size_t i = 0; i < w.n_cols; ++i) {
    const double m = src.measure(dim, i);
    if (m > 0.0) {
      w.min_src_coverage = std::min(w.min_src_coverage, src_covered[i] / m);
    }
    const auto audit =
        supermesh_detail::audit_coverage(src_covered[i], m, "source", i, dim);
    if (!audit.ok()) return audit.error();
  }
  for (std::size_t j = 0; j < w.n_rows; ++j) {
    const double m = tgt.measure(dim, j);
    if (m > 0.0) {
      w.min_tgt_coverage = std::min(w.min_tgt_coverage, tgt_covered[j] / m);
    }
    const auto audit =
        supermesh_detail::audit_coverage(tgt_covered[j], m, "target", j, dim);
    if (!audit.ok()) return audit.error();
  }

  // Constant preservation: the row residual. A guarantee under Intensive
  // (rows sum to 1 by construction there); under Extensive the row sum is
  // not asked to be 1 at all -- still computed and
  // reported here as a diagnostic (a caller may want it), but the
  // CONSERVED quantity under Extensive is read from max_col_defect/col_sum
  // below, not from this field.
  for (std::size_t j = 0; j < w.n_rows; ++j) {
    w.max_row_defect = std::max(w.max_row_defect, std::abs(row_sum[j] - 1.0));
  }

  // Conservation: the column residual -- "does source cell i's own amount
  // come back out the other side". Extensive's own column sum IS that
  // amount already (sum_j W_ji = 1 by construction, no measure multiply
  // needed: a unit field on source cell i delivers its own value, which IS
  // the amount, to every target cell it overlaps, and the weights already
  // sum that to 1). Intensive needs the ORIGINAL mass computation: sum_j
  // W_ji m_j is the mass a unit DENSITY on source cell i delivers, and it
  // must equal m_i, the amount that density represents.
  if (extensive) {
    for (std::size_t i = 0; i < w.n_cols; ++i) {
      w.max_col_defect = std::max(w.max_col_defect, std::abs(col_sum[i] - 1.0));
    }
  } else {
    std::vector<double> col_mass(w.n_cols, 0.0);
    for (std::size_t k = 0; k < w.val.size(); ++k) {
      col_mass[static_cast<std::size_t>(w.col[k])] +=
          w.val[k] * tgt.measure(dim, static_cast<std::size_t>(w.row[k]));
    }
    for (std::size_t i = 0; i < w.n_cols; ++i) {
      const double mi = src.measure(dim, i);
      if (mi > 0.0) {
        w.max_col_defect =
            std::max(w.max_col_defect, std::abs(col_mass[i] - mi) / mi);
      }
    }
  }
  // Identical for this builder: it assembles from MeshView::measure directly,
  // so there is no second measure convention for the two numbers to differ in.
  // They diverge only for the spherical path, which is conservative in its own
  // great-circle areas.
  w.max_col_defect_native = w.max_col_defect;
  (void)dropped;  // counted for the comment above; not a field on RemapWeights

  // Bound preserving only if actually checked, never by assertion: every
  // weight non-negative AND every row summing to one. A partially covered
  // target cell fails the second and dilutes a constant downwards, so it is
  // not monotone even though its weights are all positive.
  // Bound-preservation is an INTENSIVE-convention question (does a value
  // stay within the range of the values it was built from); Extensive asks
  // a different question (is the amount conserved, max_col_defect above),
  // so this field keeps its existing row-sum-based definition unconditionally
  // rather than being redefined per convention -- a caller reading it on an
  // Extensive matrix should not expect it to mean "bound preserving" there.
  w.monotone = (w.min_weight >= 0.0) && (w.max_row_defect <= 1e-12);
  return w;
}

}  // namespace fuse
