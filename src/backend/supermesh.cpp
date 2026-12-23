// SPDX-License-Identifier: BSD-3-Clause
#include "fuse/backend/supermesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>
#include <Kokkos_Profiling_ScopedRegion.hpp>

#include "fuse/backend/cell_simplices.hpp"
#include "fuse/backend/supermesh_clip.hpp"
#include "fuse/backend/native_mesh.hpp"
#include "fuse/backend/native/geometry.hpp"
#include "fuse/backend/supermesh_lift.hpp"
#include "fuse/backend/supermesh_pair_sums.hpp"
#include "fuse/backend/supermesh_update.hpp"
#include "fuse/base/error.hpp"
#include "fuse/search/box_index.hpp"
#include "fuse/search/types.hpp"

#include "supermesh_detail.hpp"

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

/// Every simplex of every entity at `dim`, with its bounding box, and, for
/// `dim >= 2`, each entity's measure as the sum of its simplices' measures.
///
/// A hexahedron, prism or pyramid whose corners the view reports
/// (`MeshView::cell_vertices`) is cut by the conforming split
/// (`conforming_simplex_corners`, cell_simplices.hpp) on its vertices' global
/// ids, so neighbouring cells cut a shared face along the same diagonal and
/// their simplices do not overlap, whether or not the face is planar. Any
/// other cell, or a view without `cell_vertices`, gives its own simplices
/// (`MeshView::simplex_points`).
///
/// The measure is taken from the same simplices rather than from
/// `MeshView::measure`: a hexahedron with non-planar faces has no single
/// volume (cell_simplices_test.cpp), and the coverage audit must compare the
/// clipped overlaps with the solid that was clipped.
///
/// Rejects when a view carries no geometry: that is legal for a view (the
/// contract says so) but it is not something to build a supermesh from.
struct Lifted {
  std::vector<Simplex> simplices;
  std::vector<double> measure;  ///< per entity; empty for dim == 1
};

[[nodiscard]] Result<Lifted> lift(const MeshView& m, int dim, const char* which) {
  const std::size_t n = m.entity_count(dim);
  Lifted out;
  out.simplices.reserve(n * (dim == 3 ? 6 : 2));
  if (dim >= 2) out.measure.assign(n, 0.0);
  Point corner_points[8];
  long long corner_ids[8];
  for (std::size_t c = 0; c < n; ++c) {
    bool conforming = false;
    CellShape shape = CellShape::Tet;
    std::size_t ncorners = 0;
    std::size_t ns = 0;
    std::string reason;
    if (dim == 3) {
      const Result<MeshView::CellVertices> cv = m.cell_vertices(dim, c);
      if (cv.ok()) {
        shape = cv.value().shape;
        const std::size_t nc = cv.value().vertices.size();
        if ((shape == CellShape::Hex || shape == CellShape::Prism ||
             shape == CellShape::Pyramid) &&
            nc <= 8 && cell_simplex_count(shape, nc) > 0) {
          for (std::size_t k = 0; k < nc; ++k) {
            const std::size_t v = cv.value().vertices[k];
            corner_points[k] = m.centroid(0, v);
            corner_ids[k] = static_cast<long long>(m.global_id(0, v));
          }
          conforming = true;
          ncorners = nc;
          ns = cell_simplex_count(shape, nc);
        }
      } else {
        reason = cv.error().message;
      }
    }
    if (!conforming) ns = m.simplex_count(dim, c);
    if (ns == 0) {
      return Failure{
          "E-REMAP-NOGEOMETRY",
          std::string{which} + " mesh reports no simplices for entity " +
              std::to_string(c) +
              ", so it carries no geometry to intersect. A supermesh built "
              "from it would be empty, which is indistinguishable from two "
              "meshes that genuinely do not overlap" +
              (reason.empty() ? std::string{} : " (the view says: " + reason + ")")};
    }
    double cell_measure = 0.0;
    for (std::size_t s = 0; s < ns; ++s) {
      Simplex sx;
      sx.parent = c;
      if (conforming) {
        int idx[4] = {0, 0, 0, 0};
        (void)conforming_simplex_corners(shape, ncorners, corner_ids, s, idx);
        for (int k = 0; k < 4; ++k) sx.p[static_cast<std::size_t>(k)] = corner_points[idx[k]];
      } else {
        m.simplex_points(dim, c, s, sx.p.data());
      }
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
      if (dim >= 2) {
        double v4[4][3];
        for (int v = 0; v < 4; ++v) {
          v4[v][0] = sx.p[static_cast<std::size_t>(v)].x;
          v4[v][1] = sx.p[static_cast<std::size_t>(v)].y;
          v4[v][2] = sx.p[static_cast<std::size_t>(v)].z;
        }
        cell_measure += supermesh_clip::simplex_measure(v4, dim);
      }
      out.simplices.push_back(sx);
    }
    if (dim >= 2) out.measure[c] = cell_measure;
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
// For `dim >= 2` the measure is fuse::supermesh_clip::pair_measure
// (include/fuse/backend/supermesh_clip.hpp), the same function the device
// kernel `fuse::device::clip_measures` runs, so the host and device paths
// produce the same bits under FUSE_FP_REPRODUCIBLE. Its inward clipping
// planes are tested against the opposite vertex rather than taken from a
// vertex-ordering convention (supermesh_detail.hpp's `inward_plane` comment).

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
  double tv[4][3], sv[4][3];
  for (int v = 0; v < 4; ++v) {
    tv[v][0] = t.p[v].x;
    tv[v][1] = t.p[v].y;
    tv[v][2] = t.p[v].z;
    sv[v][0] = s.p[v].x;
    sv[v][1] = s.p[v].y;
    sv[v][2] = s.p[v].z;
  }
  return supermesh_clip::pair_measure(tv, sv, dim);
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

/// The supermesh's per-(target cell, source cell) measures, one row per
/// target cell with its source cells ascending: the order `std::map` keyed
/// on (target, source) iterates in.
struct PairSumsHost {
  std::vector<std::size_t> row_offsets;  ///< size n_rows + 1
  std::vector<int> cols;
  std::vector<double> sums;
};

/// Target simplices per batch of `indexed_pair_sums`, which bounds the
/// candidate CSR and the measures it holds at once. Whole target cells go in
/// a batch, so a row's sum never spans two batches and the result does not
/// depend on this number; `FUSE_SUPERMESH_BATCH_SIMPLICES` overrides it so a
/// test can prove that.
[[nodiscard]] std::size_t batch_simplices() {
  constexpr std::size_t kDefault = std::size_t{1} << 22;
  const char* env = std::getenv("FUSE_SUPERMESH_BATCH_SIMPLICES");  // not cached, as above
  if (env == nullptr) return kDefault;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(env, &end, 10);
  return (end != env && *end == '\0' && v > 0) ? static_cast<std::size_t>(v) : kDefault;
}

/// The indexed supermesh for `dim >= 2`, on the memory space `Space`
/// (`Kokkos::HostSpace` for the host, the default execution space's memory
/// space for the device): a `search::BoxIndex` (ArborX BVH) over the source
/// simplices' boxes is queried with every target simplex's box, each
/// candidate pair is clipped by `fuse::device::clip_measures`, and
/// `fuse::device::pair_sums` adds the pairs' measures per (target cell,
/// source cell). The index applies the same exact, unpadded per-axis overlap
/// test as `boxes_overlap`'s `dim >= 2` branch and returns each target's
/// candidates in ascending order on either space, and `pair_sums` adds them
/// in the sequential loop's order, so the sums are bitwise those of the
/// nested loop below (`FUSE_SUPERMESH_HOST_BRUTE_FORCE`) on either space
/// (`HostIndexedCandidatesMatchBruteForceIn2DAnd3D`,
/// `UnstructuredGenusOneDeviceClipMatchesHostBitwise`, supermesh_test.cpp).
///
/// Not used for `dim == 1`: the 1D box test filters on a single
/// caller-chosen axis (`axis1d`), which the index has no analogue of, so the
/// 1D case stays on the nested loop in every execution space.
/// A mesh lifted to simplices on memory space `Space`: every simplex's
/// corners (`verts`, rows above `dim` zero) and owning cell (`parent`, cells
/// contiguous and in order), and on the host each cell's simplex range
/// (`cell_first`, size n_cells + 1) and measure (`measure`, the sum of its
/// simplices' measures in simplex order).
template <class Space>
struct LiftedMesh {
  Kokkos::View<double* [4][3], Space> verts;
  Kokkos::View<int*, Space> parent;
  std::vector<std::size_t> cell_first;
  std::vector<double> measure;
};

/// The per-cell host lift, copied to `Space`.
template <class Space>
[[nodiscard]] LiftedMesh<Space> pack_lifted(const Lifted& l) {
  LiftedMesh<Space> out;
  const std::size_t ns = l.simplices.size();
  out.verts = Kokkos::View<double* [4][3], Space>(
      Kokkos::view_alloc("fuse::supermesh_verts", Kokkos::WithoutInitializing), ns);
  out.parent = Kokkos::View<int*, Space>(
      Kokkos::view_alloc("fuse::supermesh_parent", Kokkos::WithoutInitializing), ns);
  auto verts_h = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, out.verts);
  auto parent_h = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, out.parent);
  for (std::size_t i = 0; i < ns; ++i) {
    for (int v = 0; v < 4; ++v) {
      verts_h(i, v, 0) = l.simplices[i].p[static_cast<std::size_t>(v)].x;
      verts_h(i, v, 1) = l.simplices[i].p[static_cast<std::size_t>(v)].y;
      verts_h(i, v, 2) = l.simplices[i].p[static_cast<std::size_t>(v)].z;
    }
    parent_h(i) = static_cast<int>(l.simplices[i].parent);
  }
  Kokkos::deep_copy(out.verts, verts_h);
  Kokkos::deep_copy(out.parent, parent_h);
  out.measure = l.measure;
  out.cell_first.assign(l.measure.size() + 1, 0);
  for (const Simplex& sx : l.simplices) ++out.cell_first[sx.parent + 1];
  for (std::size_t c = 0; c < l.measure.size(); ++c) out.cell_first[c + 1] += out.cell_first[c];
  return out;
}

/// A lifted mesh back on the host as `Simplex`es, for the nested reference loop.
template <class Space>
[[nodiscard]] std::vector<Simplex> unpack_lifted(const LiftedMesh<Space>& m, int dim) {
  auto verts_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, m.verts);
  auto parent_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, m.parent);
  std::vector<Simplex> out(verts_h.extent(0));
  for (std::size_t i = 0; i < out.size(); ++i) {
    Simplex& sx = out[i];
    for (int v = 0; v < 4; ++v) {
      sx.p[static_cast<std::size_t>(v)] = Point{verts_h(i, v, 0), verts_h(i, v, 1), verts_h(i, v, 2)};
    }
    sx.parent = static_cast<std::size_t>(parent_h(i));
    for (int k = 0; k < 3; ++k) {
      sx.lo[k] = coord(sx.p[0], k);
      sx.hi[k] = sx.lo[k];
    }
    for (int v = 1; v <= dim; ++v) {
      for (int k = 0; k < 3; ++k) {
        sx.lo[k] = std::min(sx.lo[k], coord(sx.p[static_cast<std::size_t>(v)], k));
        sx.hi[k] = std::max(sx.hi[k], coord(sx.p[static_cast<std::size_t>(v)], k));
      }
    }
  }
  return out;
}

/// The `CellShape` the array lift uses for a native `CellType`, or nothing
/// when it has no table here (a point, a general polygon or a polyhedron,
/// which keep the per-cell path).
[[nodiscard]] std::optional<CellShape> array_shape(native::CellType t) {
  switch (t) {
    case native::CellType::Triangle: return CellShape::Triangle;
    case native::CellType::Quad: return CellShape::Quad;
    case native::CellType::Tet: return CellShape::Tet;
    case native::CellType::Pyramid: return CellShape::Pyramid;
    case native::CellType::Prism: return CellShape::Prism;
    case native::CellType::Hex: return CellShape::Hex;
    default: return std::nullopt;
  }
}

/// Checks mesh arrays handed to the public `build_supermesh_weights` overload
/// before the lift kernel reads them, which it does without bounds checks:
/// every extent the kernel reads, the cell-to-vertex CSR (starts at 0, never
/// decreases, ends at the index count), every vertex index in range, every
/// cell a type and corner count the array lift has a table for, and every
/// quadrilateral star-shaped about its lowest-id corner (the fan the kernel
/// cuts it by; canonical_fan_triangulation, as NativeMeshView checks). A
/// NativeMeshView's arrays passed these checks at construction.
[[nodiscard]] std::optional<Failure> validate_arrays(
    const native::MeshArrays<Kokkos::HostSpace>& a, int dim, const char* which) {
  const std::string w = which;
  if (a.dim != dim) {
    return Failure{"E-MESH-DIM", w + " mesh arrays are of dimension " + std::to_string(a.dim) +
                                     ", not " + std::to_string(dim)};
  }
  const std::size_t nv = a.vertex_coords.extent(0);
  const std::size_t nc = a.cell_count();
  if (a.vertex_gid.extent(0) != nv) {
    return Failure{"E-MESH-CONNECTIVITY",
                   w + " mesh arrays hold " + std::to_string(nv) + " vertex positions but " +
                       std::to_string(a.vertex_gid.extent(0)) + " vertex global ids"};
  }
  if (a.cell_type.extent(0) != nc) {
    return Failure{"E-MESH-CONNECTIVITY",
                   w + " mesh arrays hold " + std::to_string(nc) + " cells in the offsets but " +
                       std::to_string(a.cell_type.extent(0)) + " cell types"};
  }
  const auto& off = a.cell_vertex_offsets;
  const std::size_t ni = a.cell_vertex_indices.extent(0);
  if (nc > 0 && off(0) != 0) {
    return Failure{"E-MESH-CONNECTIVITY", w + " mesh arrays' cell vertex offsets start at " +
                                              std::to_string(off(0)) + ", not 0"};
  }
  for (std::size_t c = 0; c < nc; ++c) {
    if (off(c + 1) < off(c)) {
      return Failure{"E-MESH-CONNECTIVITY",
                     w + " mesh arrays' cell vertex offsets decrease at cell " + std::to_string(c)};
    }
  }
  if (nc > 0 && static_cast<std::size_t>(off(nc)) != ni) {
    return Failure{"E-MESH-CONNECTIVITY",
                   w + " mesh arrays' cell vertex offsets end at " + std::to_string(off(nc)) +
                       " but there are " + std::to_string(ni) + " cell vertex indices"};
  }
  for (std::size_t k = 0; k < ni; ++k) {
    const int v = a.cell_vertex_indices(k);
    if (v < 0 || static_cast<std::size_t>(v) >= nv) {
      return Failure{"E-MESH-CONNECTIVITY",
                     w + " mesh arrays' cell vertex index " + std::to_string(k) + " is " +
                         std::to_string(v) + ", outside the " + std::to_string(nv) + " vertices"};
    }
  }
  for (std::size_t c = 0; c < nc; ++c) {
    const auto shape = array_shape(static_cast<native::CellType>(a.cell_type(c)));
    const auto corners = static_cast<std::size_t>(off(c + 1) - off(c));
    if (!shape || shape_dimension(*shape) != dim || corners > 8 ||
        cell_simplex_count(*shape, corners) == 0) {
      return Failure{"E-REMAP-NOGEOMETRY",
                     w + " mesh arrays' cell " + std::to_string(c) + " has type " +
                         std::to_string(a.cell_type(c)) + " with " + std::to_string(corners) +
                         " corners, which the array lift has no table for (it takes "
                         "triangles and quadrilaterals in 2D, tetrahedra, pyramids, prisms "
                         "and hexahedra in 3D)"};
    }
    if (*shape == CellShape::Quad) {
      std::vector<std::int64_t> gids(4);
      std::vector<native::Vec3> pts(4);
      for (std::size_t k = 0; k < 4; ++k) {
        const auto v = static_cast<std::size_t>(
            a.cell_vertex_indices(static_cast<std::size_t>(off(c)) + k));
        gids[k] = a.vertex_gid(v);
        pts[k] = {a.vertex_coords(v, 0), a.vertex_coords(v, 1), a.vertex_coords(v, 2)};
      }
      auto fan = native::canonical_fan_triangulation(gids, pts);
      if (!fan.ok()) {
        return Failure{fan.error().code,
                       w + " mesh arrays' cell " + std::to_string(c) + ": " + fan.error().message};
      }
    }
  }
  return std::nullopt;
}

/// The lift from mesh arrays (fuse::native::MeshArrays) as a kernel on
/// `Space` (fuse::device::lift_cells): the same simplices, in the same order,
/// and the same per-cell measures as the per-cell host lift above. Nothing
/// (an empty optional) when the arrays hold another dimension or a cell type
/// with no table here; the caller then takes the per-cell path or refuses.
template <class Space, class ArraySpace>
[[nodiscard]] std::optional<LiftedMesh<Space>> lift_arrays(const native::MeshArrays<ArraySpace>& a,
                                                           int dim) {
  if (a.dim != dim) return std::nullopt;
  const std::size_t nc = a.cell_count();
  auto type_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a.cell_type);
  auto off_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a.cell_vertex_offsets);
  Kokkos::View<std::uint8_t*, Kokkos::HostSpace> shape_h(
      Kokkos::view_alloc("fuse::supermesh_shape_h", Kokkos::WithoutInitializing), nc);
  LiftedMesh<Space> out;
  out.cell_first.assign(nc + 1, 0);
  for (std::size_t c = 0; c < nc; ++c) {
    const auto shape = array_shape(static_cast<native::CellType>(type_h(c)));
    if (!shape || shape_dimension(*shape) != dim) return std::nullopt;
    const auto corners = static_cast<std::size_t>(off_h(c + 1) - off_h(c));
    const std::size_t count = cell_simplex_count(*shape, corners);
    if (count == 0 || corners > 8) return std::nullopt;
    shape_h(c) = static_cast<std::uint8_t>(*shape);
    out.cell_first[c + 1] = out.cell_first[c] + count;
  }
  const std::size_t ns = out.cell_first[nc];
  Kokkos::View<std::uint8_t*, Space> shape_d(
      Kokkos::view_alloc("fuse::supermesh_shape", Kokkos::WithoutInitializing), nc);
  Kokkos::deep_copy(shape_d, shape_h);
  Kokkos::View<std::size_t*, Space> first_d(
      Kokkos::view_alloc("fuse::supermesh_cell_first", Kokkos::WithoutInitializing), nc + 1);
  {
    auto first_h = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, first_d);
    for (std::size_t c = 0; c <= nc; ++c) first_h(c) = out.cell_first[c];
    Kokkos::deep_copy(first_d, first_h);
  }
  const auto coords = Kokkos::create_mirror_view_and_copy(Space{}, a.vertex_coords);
  const auto ids = Kokkos::create_mirror_view_and_copy(Space{}, a.vertex_gid);
  const auto offsets = Kokkos::create_mirror_view_and_copy(Space{}, a.cell_vertex_offsets);
  const auto indices = Kokkos::create_mirror_view_and_copy(Space{}, a.cell_vertex_indices);
  out.verts = Kokkos::View<double* [4][3], Space>(
      Kokkos::view_alloc("fuse::supermesh_verts", Kokkos::WithoutInitializing), ns);
  out.parent = Kokkos::View<int*, Space>(
      Kokkos::view_alloc("fuse::supermesh_parent", Kokkos::WithoutInitializing), ns);
  Kokkos::View<double*, Space> measure_d(
      Kokkos::view_alloc("fuse::supermesh_cell_measure", Kokkos::WithoutInitializing), nc);
  fuse::device::lift_cells<Space>(coords, ids, offsets, indices, shape_d, first_d, dim, out.verts,
                                  out.parent, measure_d);
  auto measure_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, measure_d);
  out.measure.assign(measure_h.data(), measure_h.data() + nc);
  return out;
}

/// An index over the boxes of a host-lifted mesh's simplices.
[[nodiscard]] Result<search::BoxIndex> host_simplex_index(const LiftedMesh<Kokkos::HostSpace>& m,
                                                          int dim) {
  const auto b = fuse::device::simplex_boxes<Kokkos::HostSpace>(m.verts, dim);
  return search::BoxIndex::build(std::vector<search::Box>(b.data(), b.data() + b.extent(0)),
                                 search::ExecutionSpace::Host);
}

/// `kept_index`, when given, is an index already built over `s` on the host
/// (`host_simplex_index`), used instead of building one.
template <class Space>
[[nodiscard]] Result<PairSumsHost> indexed_pair_sums(const LiftedMesh<Space>& t,
                                                     const LiftedMesh<Space>& s,
                                                     std::size_t n_rows, int dim,
                                                     const search::BoxIndex* kept_index = nullptr) {
  constexpr bool kOnHost = std::is_same_v<Space, Kokkos::HostSpace>;
  using DeviceMem = Kokkos::DefaultExecutionSpace::memory_space;
  Kokkos::Profiling::ScopedRegion pairs_region("fuse::supermesh::pairs");
  using SizeView = Kokkos::View<std::size_t*, Space>;

  // Source side, once: the boxes and the index over them.
  std::optional<Kokkos::Profiling::ScopedRegion> source_region(std::in_place, "fuse::supermesh::source_index");
  Result<search::BoxIndex> built = [&]() -> Result<search::BoxIndex> {
    if constexpr (kOnHost) {
      if (kept_index != nullptr) return search::BoxIndex{};
      return host_simplex_index(s, dim);
    } else {
      const auto s_boxes = fuse::device::simplex_boxes<Space>(s.verts, dim);
      return search::BoxIndex::build_device_resident(Kokkos::View<const search::Box*, DeviceMem>(s_boxes));
    }
  }();
  if (!built.ok()) return built.error();
  const search::BoxIndex& index = kept_index != nullptr ? *kept_index : built.value();
  source_region.reset();

  const std::vector<std::size_t>& cell_first = t.cell_first;
  PairSumsHost out;
  out.row_offsets.assign(1, 0);
  out.row_offsets.reserve(n_rows + 1);
  const std::size_t budget = batch_simplices();
  std::size_t r0 = 0;
  while (r0 < n_rows) {
    std::size_t r1 = r0 + 1;
    while (r1 < n_rows && cell_first[r1 + 1] - cell_first[r0] <= budget) ++r1;
    const std::size_t t0 = cell_first[r0];
    const std::size_t nb = cell_first[r1] - t0;
    Kokkos::Profiling::ScopedRegion batch_region("fuse::supermesh::batch");

    const auto t_verts = Kokkos::subview(t.verts, std::make_pair(t0, t0 + nb), Kokkos::ALL, Kokkos::ALL);
    Kokkos::View<std::size_t*, Space> row_simplices(
        Kokkos::view_alloc("fuse::supermesh_row_simplices", Kokkos::WithoutInitializing),
        r1 - r0 + 1);
    {
      auto rows_h = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, row_simplices);
      for (std::size_t r = r0; r <= r1; ++r) rows_h(r - r0) = cell_first[r] - t0;
      Kokkos::deep_copy(row_simplices, rows_h);
    }
    const auto t_boxes = fuse::device::simplex_boxes<Space>(t_verts, dim);

    SizeView offsets;
    SizeView indices;
    if constexpr (kOnHost) {
      const std::vector<search::Box> boxes(t_boxes.data(), t_boxes.data() + t_boxes.extent(0));
      const Result<search::QueryResult> q = index.query_boxes(boxes);
      if (!q.ok()) return q.error();
      offsets = SizeView(Kokkos::view_alloc("fuse::supermesh_offsets", Kokkos::WithoutInitializing),
                         q.value().offsets.size());
      indices = SizeView(Kokkos::view_alloc("fuse::supermesh_indices", Kokkos::WithoutInitializing),
                         q.value().indices.size());
      std::copy(q.value().offsets.begin(), q.value().offsets.end(), offsets.data());
      std::copy(q.value().indices.begin(), q.value().indices.end(), indices.data());
    } else {
      const Result<search::QueryResultView> q = index.query_boxes_device_resident(
          Kokkos::View<const search::Box*, DeviceMem>(t_boxes));
      if (!q.ok()) return q.error();
      offsets = q.value().offsets;
      indices = q.value().indices;
    }

    const Kokkos::View<double*, Space> measures =
        fuse::device::clip_measures<Space>(t_verts, s.verts, offsets, indices, dim);
    const fuse::device::PairSums<Space> sums = fuse::device::pair_sums<Space>(
        row_simplices, offsets, indices, s.parent, measures);

    auto row_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sums.row_offsets);
    auto cols_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sums.cols);
    auto sums_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sums.sums);
    const std::size_t base = out.cols.size();
    for (std::size_t r = 1; r < row_h.extent(0); ++r) out.row_offsets.push_back(base + row_h(r));
    out.cols.insert(out.cols.end(), cols_h.data(), cols_h.data() + cols_h.extent(0));
    out.sums.insert(out.sums.end(), sums_h.data(), sums_h.data() + sums_h.extent(0));
    r0 = r1;
  }
  return out;
}

}  // namespace

namespace {

/// Whether a weight divides an overlap by the source cell's measure
/// (Extensive) rather than the target cell's.
[[nodiscard]] bool divides_by_source(Conservation conservation) {
  const bool extensive = conservation == Conservation::Extensive;
  return extensive;
}

/// The negligible-overlap floor.
///
/// Two simplices that merely SHARE A FACE have an intersection of measure
/// zero, but clipping one against the other's coplanar plane returns a
/// rounding-level positive: measured at up to 1.1e-16 of a cell on an
/// identity pair, where it produced 84 spurious off-diagonal entries beside
/// the 27 real ones.
///
/// Those entries are not numerically harmful -- the diagonal was exactly 1
/// and both residuals were at rounding -- but they are not free either. An
/// entry in the matrix is a DATA DEPENDENCY: in parallel it makes the target
/// rank wait on the source rank that owns that cell, for a contribution of
/// 1e-16. Dropping them is about the communication graph, not about accuracy.
///
/// The floor is RELATIVE to the target cell's measure, because that is what
/// the weight is divided by and because an absolute epsilon would mean
/// something different on every mesh scale. A contribution below it cannot
/// move a double-precision result. It is applied BEFORE the audit, so mass
/// lost to the floor is reported in `max_col_defect` rather than concealed by
/// computing the audit from entries that were then discarded.
constexpr double kNegligible = 1e-12;

/// Appends entry `(j, i)` to `w` from the pair's summed overlap `measure`,
/// or leaves it out when it falls below the floor. Extensive divides by the
/// SOURCE cell's own measure (so the column sums to 1, the amount fully
/// redistributed); Intensive (and the default) divides by the TARGET cell's.
[[nodiscard]] Result<void> append_weight(RemapWeights& w, std::size_t j, std::size_t i,
                                         double measure, const std::vector<double>& src_m,
                                         const std::vector<double>& tgt_m, bool extensive) {
  const double divisor = extensive ? src_m[i] : tgt_m[j];
  if (!(divisor > 0.0)) {
    return Failure{"E-REMAP-MEASURE",
                   std::string(extensive ? "source" : "target") + " entity " +
                       std::to_string(extensive ? i : j) + " has measure " +
                       std::to_string(divisor) +
                       "; dividing by it would give an infinite weight"};
  }
  const double val = measure / divisor;
  if (val < kNegligible) return Result<void>::success();
  w.row.push_back(static_cast<std::int32_t>(j));
  w.col.push_back(static_cast<std::int32_t>(i));
  w.val.push_back(val);
  return Result<void>::success();
}

/// Fills `w`'s audit fields from its triplets and the cells' measures, and
/// refuses over-coverage. A function of the matrix alone, so a matrix updated
/// in place of a full build (`SupermeshUpdater`) gets the same fields.
/// `src_m`/`tgt_m` are the measures the supermesh itself used (the sums of
/// each cell's simplex measures): the weights are divided by them and the
/// coverage audit and `max_col_defect_native` are in them. `src_view`/
/// `tgt_view` are the views' own `MeshView::measure`s, in which
/// `src/tgt_measure_total` and `max_col_defect` are reported
/// (remap_plan.hpp); they differ from the simplex sums for a cell the split
/// does not reproduce exactly (a non-planar hexahedron face, say).
[[nodiscard]] Result<RemapWeights> audit_weights(RemapWeights w,
                                                 const std::vector<double>& src_m,
                                                 const std::vector<double>& tgt_m,
                                                 const std::vector<double>& src_view,
                                                 const std::vector<double>& tgt_view, int dim,
                                                 bool extensive) {
  // The coverage tolerance itself, and the rejection it backs,
  // live in supermesh_detail::audit_coverage -- the same relative
  // tolerance intx_weights.cpp's MOAB path uses for its over_src/over_tgt
  // audit (`kCoverageTol` there), so the two paths reject on the same
  // threshold, and unit-testable directly (test/backend/supermesh_test.cpp).
  double min_w = 1.0;
  std::vector<double> row_sum(w.n_rows, 0.0);
  std::vector<double> col_sum(w.n_cols, 0.0);  // Extensive's own "amount preserved" check
  for (std::size_t k = 0; k < w.val.size(); ++k) {
    row_sum[static_cast<std::size_t>(w.row[k])] += w.val[k];
    col_sum[static_cast<std::size_t>(w.col[k])] += w.val[k];
    min_w = std::min(min_w, w.val[k]);
  }
  // The matrix is empty when no candidate pair overlapped at all, and also
  // when every overlap fell below `kNegligible`; either would leave `min_w`
  // at its initial 1.0. `RemapWeights` documents zero for an empty matrix
  // (`min_weight`'s own contract).
  w.min_weight = w.val.empty() ? 0.0 : min_w;

  for (std::size_t i = 0; i < w.n_cols; ++i) {
    w.src_measure_total += src_view[i];
  }
  for (std::size_t j = 0; j < w.n_rows; ++j) {
    w.tgt_measure_total += tgt_view[j];
  }

  // Coverage in the SUPERMESH's own measure, so it is a pure geometric
  // fraction and inherits nothing from either mesh's measure convention.
  // Coverage from the KEPT entries, so it describes the matrix returned.
  std::vector<double> src_covered(w.n_cols, 0.0);
  std::vector<double> tgt_covered(w.n_rows, 0.0);
  for (std::size_t k = 0; k < w.val.size(); ++k) {
    const auto j = static_cast<std::size_t>(w.row[k]);
    const auto i = static_cast<std::size_t>(w.col[k]);
    // Recovers the RAW geometric intersection measure from the (already
    // divided) weight -- a purely geometric fact, independent of which
    // convention normalised it, so this must undo whichever division the
    // assembly loop above applied: Extensive divided by src.measure(i),
    // Intensive by tgt.measure(j).
    const double m = extensive ? w.val[k] * src_m[i] : w.val[k] * tgt_m[j];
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
    const double m = src_m[i];
    if (m > 0.0) {
      w.min_src_coverage = std::min(w.min_src_coverage, src_covered[i] / m);
    }
    const auto audit =
        supermesh_detail::audit_coverage(src_covered[i], m, "source", i, dim);
    if (!audit.ok()) return audit.error();
  }
  for (std::size_t j = 0; j < w.n_rows; ++j) {
    const double m = tgt_m[j];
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
  const auto col_defect = [&](const std::vector<double>& sm, const std::vector<double>& tm) {
    double defect = 0.0;
    if (extensive) {
      for (std::size_t i = 0; i < w.n_cols; ++i) defect = std::max(defect, std::abs(col_sum[i] - 1.0));
      return defect;
    }
    std::vector<double> col_mass(w.n_cols, 0.0);
    for (std::size_t k = 0; k < w.val.size(); ++k) {
      col_mass[static_cast<std::size_t>(w.col[k])] +=
          w.val[k] * tm[static_cast<std::size_t>(w.row[k])];
    }
    for (std::size_t i = 0; i < w.n_cols; ++i) {
      const double mi = sm[i];
      if (mi > 0.0) defect = std::max(defect, std::abs(col_mass[i] - mi) / mi);
    }
    return defect;
  };
  // In the measure the weights were built from (the simplex sums) and in
  // MeshView::measure. Equal when the two measures are; under Intensive a
  // view whose measure is not the simplex sum (a non-planar hexahedron's
  // trilinear volume) shows the mass the weights lose in the view's own measure here, rather
  // than having the simplex-sum residual certify it.
  w.max_col_defect_native = col_defect(src_m, tgt_m);
  w.max_col_defect = (&src_view == &src_m && &tgt_view == &tgt_m)
                         ? w.max_col_defect_native
                         : col_defect(src_view, tgt_view);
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

/// The weights from the per-(target cell, source cell) sums and the cells'
/// measures: normalisation by the convention, the negligible-overlap floor,
/// and the audit (`audit_weights`, which documents the four measure
/// arguments). Shared by every lift and every pair search.
[[nodiscard]] Result<RemapWeights> assemble_weights(const PairSumsHost& pairs,
                                                    const std::vector<double>& src_m,
                                                    const std::vector<double>& tgt_m,
                                                    const std::vector<double>& src_view,
                                                    const std::vector<double>& tgt_view,
                                                    std::size_t n_rows, std::size_t n_cols,
                                                    int dim, Conservation conservation) {
  Kokkos::Profiling::ScopedRegion assemble_region("fuse::supermesh::assemble_and_audit");
  const bool by_source = divides_by_source(conservation);
  RemapWeights w;
  w.n_rows = n_rows;
  w.n_cols = n_cols;
  w.order = 1;
  w.row.reserve(pairs.cols.size());
  w.col.reserve(pairs.cols.size());
  w.val.reserve(pairs.cols.size());
  for (std::size_t j = 0; j < n_rows; ++j) {
    for (std::size_t k = pairs.row_offsets[j]; k < pairs.row_offsets[j + 1]; ++k) {
      const Result<void> r = append_weight(w, j, static_cast<std::size_t>(pairs.cols[k]),
                                           pairs.sums[k], src_m, tgt_m, by_source);
      if (!r.ok()) return r.error();
    }
  }
  return audit_weights(std::move(w), src_m, tgt_m, src_view, tgt_view, dim, by_source);
}

/// The nested O(n_t * n_s) reference loop with `std::map` accumulation, for
/// lifted simplices on the host.
[[nodiscard]] PairSumsHost nested_pair_sums(const std::vector<Simplex>& ts,
                                            const std::vector<Simplex>& ss, std::size_t n_rows,
                                            int dim, int axis1d) {
  PairSumsHost pairs;
  // Brute force over bounding-box-compatible pairs: the 1D path always
  // (axis1d has no indexed analogue, see above), or any dimension when
  // `FUSE_SUPERMESH_HOST_BRUTE_FORCE` forces the reference. O(n_t * n_s)
  // box tests -- the honest reference: exact, no tuning parameter, and
  // the candidate set a spatial index must reproduce exactly.
  std::map<std::pair<std::size_t, std::size_t>, double> acc;
  for (const Simplex& t : ts) {
    for (const Simplex& s : ss) {
      if (!boxes_overlap(t, s, dim, axis1d)) continue;
      const double m = intersect(t, s, dim, axis1d);
      // A pair whose boxes overlap but whose cells only touch has m == 0;
      // it is no overlap and must not become a matrix entry.
      if (m <= 0.0) continue;
      acc[{t.parent, s.parent}] += m;
    }
  }
  pairs.row_offsets.assign(n_rows + 1, 0);
  pairs.cols.reserve(acc.size());
  pairs.sums.reserve(acc.size());
  for (const auto& [key, measure] : acc) {
    ++pairs.row_offsets[key.first + 1];
    pairs.cols.push_back(static_cast<int>(key.second));
    pairs.sums.push_back(measure);
  }
  for (std::size_t r = 0; r < n_rows; ++r) pairs.row_offsets[r + 1] += pairs.row_offsets[r];
  return pairs;
}

/// Lifts a view on `Space`: from its mesh arrays when it is a
/// `native::NativeMeshView` whose cells all have a table here (the kernel,
/// no per-cell calls), otherwise cell by cell through the view.
template <class Space>
[[nodiscard]] Result<LiftedMesh<Space>> make_lifted(const MeshView& m, int dim, const char* which) {
  Kokkos::Profiling::ScopedRegion region("fuse::supermesh::lift");
  if (const auto* nv = dynamic_cast<const native::NativeMeshView*>(&m)) {
    auto arrays = lift_arrays<Space>(nv->device_arrays(), dim);
    if (arrays) return std::move(*arrays);
  }
  auto l = lift(m, dim, which);
  if (!l.ok()) return l.error();
  return pack_lifted<Space>(l.value());
}

/// The refusal for a 2D pair that leaves the xy-plane, or nothing.
template <class Space>
[[nodiscard]] std::optional<Failure> refuse_nonplanar(const LiftedMesh<Space>& s,
                                                      const LiftedMesh<Space>& t, int dim) {
  if (dim != 2) return std::nullopt;
  const double spread = std::max(fuse::device::z_spread<Space>(s.verts),
                                 fuse::device::z_spread<Space>(t.verts));
  if (!(spread > 0.0)) return std::nullopt;
  return Failure{
      "E-REMAP-NONPLANAR",
      "the 2D supermesh kernel clips in the xy-plane, and these surfaces "
      "span " + std::to_string(spread) +
          " in z. Projecting them would return the measure of their "
          "shadow, which is a plausible wrong answer; a surface pair needs "
          "a parameterisation (or great-circle geometry on the sphere, "
          "which the TempestRemap tier provides)"};
}

/// The dim >= 2 supermesh from two lifted meshes on `Space`.
template <class Space>
[[nodiscard]] Result<RemapWeights> build_from_lifted(const LiftedMesh<Space>& s,
                                                     const LiftedMesh<Space>& t,
                                                     std::size_t n_rows, std::size_t n_cols,
                                                     int dim, Conservation conservation,
                                                     bool brute_force,
                                                     const std::vector<double>* s_view = nullptr,
                                                     const std::vector<double>* t_view = nullptr) {
  if (const auto bad = refuse_nonplanar(s, t, dim)) return *bad;
  PairSumsHost pairs;
  if (brute_force) {
    pairs = nested_pair_sums(unpack_lifted(t, dim), unpack_lifted(s, dim), n_rows, dim, 0);
  } else {
    Result<PairSumsHost> r = indexed_pair_sums<Space>(t, s, n_rows, dim);
    if (!r.ok()) return r.error();
    pairs = std::move(r).value();
  }
  return assemble_weights(pairs, s.measure, t.measure, s_view ? *s_view : s.measure,
                          t_view ? *t_view : t.measure, n_rows, n_cols, dim, conservation);
}

/// Every dimension-`dim` cell's `MeshView::measure`.
[[nodiscard]] std::vector<double> view_measures(const MeshView& m, int dim) {
  std::vector<double> out(m.entity_count(dim));
  for (std::size_t c = 0; c < out.size(); ++c) out[c] = m.measure(dim, c);
  return out;
}

template <class Space>
[[nodiscard]] Result<RemapWeights> build_indexed(const MeshView& src, const MeshView& tgt, int dim,
                                                 Conservation conservation, bool brute_force) {
  auto s = make_lifted<Space>(src, dim, "source");
  if (!s.ok()) return s.error();
  auto t = make_lifted<Space>(tgt, dim, "target");
  if (!t.ok()) return t.error();
  const std::vector<double> s_view = view_measures(src, dim);
  const std::vector<double> t_view = view_measures(tgt, dim);
  return build_from_lifted<Space>(s.value(), t.value(), tgt.entity_count(dim),
                                  src.entity_count(dim), dim, conservation, brute_force, &s_view,
                                  &t_view);
}

[[nodiscard]] Result<RemapWeights> refuse_dim(int dim) {
  return Failure{"E-REMAP-DIM",
                 "supermesh weights are defined for entity dimension 1, 2 "
                 "or 3, not " +
                     std::to_string(dim)};
}

}  // namespace

Result<RemapWeights> build_supermesh_weights(const MeshView& src,
                                             const MeshView& tgt, int dim,
                                             Conservation conservation) {
  if (dim < 1 || dim > 3) return refuse_dim(dim);
  // Kokkos profiling regions name the builder's phases for a Kokkos tool
  // (kokkos-tools' space-time-stack, say); they cost nothing without one.
  Kokkos::Profiling::ScopedRegion build_region("fuse::supermesh::build");

  // Every `dim >= 2` pair takes the indexed pipeline (`indexed_pair_sums`)
  // on the host or, under `FUSE_EXECUTION_SPACE=device`, on the device: the
  // same lift, index query, clip and per-row summation code, so the two give
  // the same bits. The nested O(n_t * n_s) loop stays as the reference the
  // index must reproduce (`FUSE_SUPERMESH_HOST_BRUTE_FORCE`) and for
  // `dim == 1` (`indexed_pair_sums`'s own comment states why). Each path adds
  // a pair's measures in the same order, so which one ran does not change a
  // bit of the weights.
  const auto space_r = search::resolve_execution_space();
  if (!space_r.ok()) return space_r.error();
  const bool on_device = space_r.value() == search::ExecutionSpace::Device;
  if (dim >= 2) {
    return on_device
               ? build_indexed<Kokkos::DefaultExecutionSpace::memory_space>(src, tgt, dim,
                                                                            conservation, false)
               : build_indexed<Kokkos::HostSpace>(src, tgt, dim, conservation,
                                                  host_brute_force_forced());
  }

  auto s_lift = lift(src, dim, "source");
  if (!s_lift.ok()) return s_lift.error();
  auto t_lift = lift(tgt, dim, "target");
  if (!t_lift.ok()) return t_lift.error();
  const std::vector<Simplex>& ss = s_lift.value().simplices;
  const std::vector<Simplex>& ts = t_lift.value().simplices;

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

  const PairSumsHost pairs = nested_pair_sums(ts, ss, tgt.entity_count(dim), dim, axis1d);
  // A 1D segment's length is the view's own.
  std::vector<double> src_m(src.entity_count(dim));
  std::vector<double> tgt_m(tgt.entity_count(dim));
  for (std::size_t i = 0; i < src_m.size(); ++i) src_m[i] = src.measure(dim, i);
  for (std::size_t j = 0; j < tgt_m.size(); ++j) tgt_m[j] = tgt.measure(dim, j);
  return assemble_weights(pairs, src_m, tgt_m, src_m, tgt_m, tgt.entity_count(dim),
                          src.entity_count(dim), dim,
                          conservation);
}

Result<RemapWeights> build_supermesh_weights(const native::MeshArrays<Kokkos::HostSpace>& src,
                                             const native::MeshArrays<Kokkos::HostSpace>& tgt,
                                             int dim, Conservation conservation) {
  if (dim < 2 || dim > 3) return refuse_dim(dim);
  Kokkos::Profiling::ScopedRegion build_region("fuse::supermesh::build");
  const auto space_r = search::resolve_execution_space();
  if (!space_r.ok()) return space_r.error();
  const bool on_device = space_r.value() == search::ExecutionSpace::Device;
  const auto run = [&](auto space_tag) -> Result<RemapWeights> {
    using Space = decltype(space_tag);
    std::optional<LiftedMesh<Space>> lifted[2];
    for (int k = 0; k < 2; ++k) {
      auto bad = validate_arrays(k == 0 ? src : tgt, dim, k == 0 ? "source" : "target");
      if (bad) return *bad;
    }
    {
      Kokkos::Profiling::ScopedRegion region("fuse::supermesh::lift");
      lifted[0] = lift_arrays<Space>(src, dim);
      lifted[1] = lift_arrays<Space>(tgt, dim);
    }
    for (int k = 0; k < 2; ++k) {
      if (!lifted[k]) {
        return Failure{"E-REMAP-NOGEOMETRY",
                       std::string{k == 0 ? "source" : "target"} +
                           " mesh arrays are of dimension " +
                           std::to_string(k == 0 ? src.dim : tgt.dim) +
                           " or hold a cell type the array lift has no table for (it "
                           "takes triangles and quadrilaterals in 2D, tetrahedra, "
                           "pyramids, prisms and hexahedra in 3D); a dimension-" +
                           std::to_string(dim) + " supermesh needs one of those"};
      }
    }
    return build_from_lifted<Space>(*lifted[0], *lifted[1], tgt.cell_count(), src.cell_count(),
                                    dim, conservation, !on_device && host_brute_force_forced());
  };
  return on_device ? run(Kokkos::DefaultExecutionSpace::memory_space{})
                   : run(Kokkos::HostSpace{});
}

// --- SupermeshUpdater (fuse/backend/supermesh_update.hpp) -------------------

namespace {

using HostLifted = LiftedMesh<Kokkos::HostSpace>;

/// One of the two meshes as the updater keeps it.
struct KeptMesh {
  HostLifted lifted;
  std::vector<std::size_t> gid;            ///< per cell
  std::vector<double> view_measure;        ///< per cell, `MeshView::measure`
  std::optional<search::BoxIndex> index;   ///< over the simplices; built when first needed
};

[[nodiscard]] Result<KeptMesh> keep_mesh(const MeshView& m, int dim, const char* which) {
  Result<HostLifted> l = make_lifted<Kokkos::HostSpace>(m, dim, which);
  if (!l.ok()) return l.error();
  KeptMesh out;
  out.lifted = std::move(l).value();
  out.gid.resize(m.entity_count(dim));
  for (std::size_t c = 0; c < out.gid.size(); ++c) out.gid[c] = m.global_id(dim, c);
  out.view_measure = view_measures(m, dim);
  return out;
}

[[nodiscard]] Result<const search::BoxIndex*> index_of(KeptMesh& m, int dim) {
  if (!m.index) {
    Result<search::BoxIndex> r = host_simplex_index(m.lifted, dim);
    if (!r.ok()) return r.error();
    m.index.emplace(std::move(r).value());
  }
  return &*m.index;
}

inline constexpr std::size_t kNoCell = static_cast<std::size_t>(-1);

/// For each cell of `now`, the cell of `before` with the same global id and
/// bitwise the same simplices, or `kNoCell` when there is none and the cell
/// must be rebuilt. Each cell of `before` is matched at most once.
[[nodiscard]] std::vector<std::size_t> unchanged_cells(const KeptMesh& before,
                                                       const KeptMesh& now) {
  const std::size_t n0 = before.gid.size();
  const std::size_t n1 = now.gid.size();
  // Local numbering usually survives a motion, so the map from global ids is
  // built only when some cell is not where it was.
  std::unordered_map<std::size_t, std::size_t> by_gid;
  std::vector<char> taken(n0, 0);
  std::vector<std::size_t> out(n1, kNoCell);
  for (std::size_t c = 0; c < n1; ++c) {
    std::size_t c0 = c;
    if (c >= n0 || before.gid[c] != now.gid[c]) {
      if (by_gid.empty()) {
        by_gid.reserve(n0);
        for (std::size_t k = 0; k < n0; ++k) by_gid.emplace(before.gid[k], k);
      }
      const auto it = by_gid.find(now.gid[c]);
      if (it == by_gid.end()) continue;
      c0 = it->second;
    }
    if (taken[c0] != 0) continue;
    const std::size_t b0 = before.lifted.cell_first[c0];
    const std::size_t b1 = now.lifted.cell_first[c];
    const std::size_t ns = now.lifted.cell_first[c + 1] - b1;
    if (before.lifted.cell_first[c0 + 1] - b0 != ns) continue;
    if (std::memcmp(&before.lifted.verts(b0, 0, 0), &now.lifted.verts(b1, 0, 0),
                    ns * 12 * sizeof(double)) != 0) {
      continue;
    }
    taken[c0] = 1;
    out[c] = c0;
  }
  return out;
}

/// The simplices of `cells` (ascending) as a mesh of its own, cell `k` being
/// `cells[k]`.
[[nodiscard]] HostLifted subset(const HostLifted& m, const std::vector<std::size_t>& cells) {
  HostLifted out;
  out.cell_first.assign(1, 0);
  for (const std::size_t c : cells) {
    out.cell_first.push_back(out.cell_first.back() + m.cell_first[c + 1] - m.cell_first[c]);
    out.measure.push_back(m.measure[c]);
  }
  out.verts = Kokkos::View<double* [4][3], Kokkos::HostSpace>(
      Kokkos::view_alloc("fuse::supermesh_subset_verts", Kokkos::WithoutInitializing),
      out.cell_first.back());
  out.parent = Kokkos::View<int*, Kokkos::HostSpace>(
      Kokkos::view_alloc("fuse::supermesh_subset_parent", Kokkos::WithoutInitializing),
      out.cell_first.back());
  for (std::size_t k = 0; k < cells.size(); ++k) {
    const std::size_t from = m.cell_first[cells[k]];
    const std::size_t to = out.cell_first[k];
    const std::size_t ns = out.cell_first[k + 1] - to;
    std::memcpy(&out.verts(to, 0, 0), &m.verts(from, 0, 0), ns * 12 * sizeof(double));
    for (std::size_t q = 0; q < ns; ++q) out.parent(to + q) = static_cast<int>(k);
  }
  return out;
}

/// `indexed_pair_sums` for a few source cells `s` against every target cell,
/// from an index over the TARGET simplices. The candidates are found source
/// by source and then regrouped by target simplex, each group's sources
/// ascending, which is the CSR a query from the target side returns; the clip
/// and the summation are the same calls, so the sums are the same bits.
[[nodiscard]] Result<PairSumsHost> pair_sums_from_target_index(const HostLifted& t,
                                                               const search::BoxIndex& t_index,
                                                               const HostLifted& s,
                                                               std::size_t n_rows, int dim) {
  using Space = Kokkos::HostSpace;
  const auto s_boxes = fuse::device::simplex_boxes<Space>(s.verts, dim);
  const Result<search::QueryResult> q = t_index.query_boxes(
      std::vector<search::Box>(s_boxes.data(), s_boxes.data() + s_boxes.extent(0)));
  if (!q.ok()) return q.error();
  const std::vector<std::size_t>& s_off = q.value().offsets;
  const std::vector<std::size_t>& s_hit = q.value().indices;

  const std::size_t nt = t.verts.extent(0);
  Kokkos::View<std::size_t*, Space> offsets("fuse::supermesh_offsets", nt + 1);
  Kokkos::View<std::size_t*, Space> indices(
      Kokkos::view_alloc("fuse::supermesh_indices", Kokkos::WithoutInitializing), s_hit.size());
  for (const std::size_t h : s_hit) ++offsets(h + 1);
  for (std::size_t k = 0; k < nt; ++k) offsets(k + 1) += offsets(k);
  std::vector<std::size_t> next(offsets.data(), offsets.data() + nt);
  for (std::size_t k = 0; k + 1 < s_off.size(); ++k) {
    for (std::size_t h = s_off[k]; h < s_off[k + 1]; ++h) indices(next[s_hit[h]]++) = k;
  }

  Kokkos::View<std::size_t*, Space> rows(
      Kokkos::view_alloc("fuse::supermesh_row_simplices", Kokkos::WithoutInitializing), n_rows + 1);
  std::copy(t.cell_first.begin(), t.cell_first.end(), rows.data());
  const Kokkos::View<double*, Space> measures =
      fuse::device::clip_measures<Space>(t.verts, s.verts, offsets, indices, dim);
  const fuse::device::PairSums<Space> sums =
      fuse::device::pair_sums<Space>(rows, offsets, indices, s.parent, measures);
  PairSumsHost out;
  out.row_offsets.assign(sums.row_offsets.data(), sums.row_offsets.data() + n_rows + 1);
  out.cols.assign(sums.cols.data(), sums.cols.data() + sums.cols.extent(0));
  out.sums.assign(sums.sums.data(), sums.sums.data() + sums.sums.extent(0));
  return out;
}

/// First entry of each row, size n_rows + 1; the triplets are row-ascending.
[[nodiscard]] std::vector<std::size_t> row_starts(const RemapWeights& w) {
  std::vector<std::size_t> out(w.n_rows + 1, 0);
  for (const std::int32_t r : w.row) ++out[static_cast<std::size_t>(r) + 1];
  for (std::size_t j = 0; j < w.n_rows; ++j) out[j + 1] += out[j];
  return out;
}

}  // namespace

struct SupermeshUpdater::Impl {
  int dim = 0;
  Conservation conservation = Conservation::None;
  KeptMesh src;
  KeptMesh tgt;
  RemapWeights w;
};

SupermeshUpdater::SupermeshUpdater(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
SupermeshUpdater::SupermeshUpdater(SupermeshUpdater&&) noexcept = default;
SupermeshUpdater& SupermeshUpdater::operator=(SupermeshUpdater&&) noexcept = default;
SupermeshUpdater::~SupermeshUpdater() = default;

const RemapWeights& SupermeshUpdater::weights() const noexcept { return impl_->w; }

Result<SupermeshUpdater> SupermeshUpdater::build(const MeshView& src, const MeshView& tgt, int dim,
                                                 Conservation conservation) {
  if (dim < 2 || dim > 3) {
    return Failure{"E-REMAP-DIM", "a supermesh map is updated for entity dimension 2 or 3, not " +
                                      std::to_string(dim)};
  }
  auto impl = std::make_unique<Impl>();
  impl->dim = dim;
  impl->conservation = conservation;
  Result<KeptMesh> s = keep_mesh(src, dim, "source");
  if (!s.ok()) return s.error();
  impl->src = std::move(s).value();
  Result<KeptMesh> t = keep_mesh(tgt, dim, "target");
  if (!t.ok()) return t.error();
  impl->tgt = std::move(t).value();
  if (const auto bad = refuse_nonplanar(impl->src.lifted, impl->tgt.lifted, dim)) return *bad;
  const Result<const search::BoxIndex*> index = index_of(impl->src, dim);
  if (!index.ok()) return index.error();
  const Result<PairSumsHost> pairs = indexed_pair_sums<Kokkos::HostSpace>(
      impl->tgt.lifted, impl->src.lifted, impl->tgt.gid.size(), dim, index.value());
  if (!pairs.ok()) return pairs.error();
  Result<RemapWeights> w = assemble_weights(
      pairs.value(), impl->src.lifted.measure, impl->tgt.lifted.measure, impl->src.view_measure,
      impl->tgt.view_measure, impl->tgt.gid.size(), impl->src.gid.size(), dim, conservation);
  if (!w.ok()) return w.error();
  impl->w = std::move(w).value();
  return SupermeshUpdater{std::move(impl)};
}

Result<SupermeshUpdateStats> SupermeshUpdater::update_target(const MeshView& tgt) {
  Kokkos::Profiling::ScopedRegion region("fuse::supermesh::update_target");
  Impl& m = *impl_;
  Result<KeptMesh> kept = keep_mesh(tgt, m.dim, "target");
  if (!kept.ok()) return kept.error();
  KeptMesh now = std::move(kept).value();
  if (const auto bad = refuse_nonplanar(m.src.lifted, now.lifted, m.dim)) return *bad;

  const std::size_t n_rows = now.gid.size();
  const std::vector<std::size_t> from = unchanged_cells(m.tgt, now);
  std::vector<std::size_t> changed;
  for (std::size_t j = 0; j < n_rows; ++j) {
    if (from[j] == kNoCell) changed.push_back(j);
  }
  SupermeshUpdateStats stats;
  stats.cells_rebuilt = changed.size();
  stats.cells_kept = n_rows - changed.size();

  PairSumsHost pairs;
  if (!changed.empty()) {
    const Result<const search::BoxIndex*> index = index_of(m.src, m.dim);
    if (!index.ok()) return index.error();
    Result<PairSumsHost> r = indexed_pair_sums<Kokkos::HostSpace>(
        subset(now.lifted, changed), m.src.lifted, changed.size(), m.dim, index.value());
    if (!r.ok()) return r.error();
    pairs = std::move(r).value();
  }

  const bool by_source = divides_by_source(m.conservation);
  const std::vector<std::size_t> old_row = row_starts(m.w);
  RemapWeights w;
  w.n_rows = n_rows;
  w.n_cols = m.src.gid.size();
  w.order = 1;
  w.row.reserve(m.w.val.size() + pairs.cols.size());
  w.col.reserve(m.w.val.size() + pairs.cols.size());
  w.val.reserve(m.w.val.size() + pairs.cols.size());
  std::size_t c = 0;  // position in `changed`
  for (std::size_t j = 0; j < n_rows; ++j) {
    const std::size_t before = w.val.size();
    if (from[j] == kNoCell) {
      for (std::size_t k = pairs.row_offsets[c]; k < pairs.row_offsets[c + 1]; ++k) {
        const Result<void> r =
            append_weight(w, j, static_cast<std::size_t>(pairs.cols[k]), pairs.sums[k],
                          m.src.lifted.measure, now.lifted.measure, by_source);
        if (!r.ok()) return r.error();
      }
      ++c;
      stats.entries_rebuilt += w.val.size() - before;
      continue;
    }
    for (std::size_t k = old_row[from[j]]; k < old_row[from[j] + 1]; ++k) {
      w.row.push_back(static_cast<std::int32_t>(j));
      w.col.push_back(m.w.col[k]);
      w.val.push_back(m.w.val[k]);
    }
    stats.entries_kept += w.val.size() - before;
  }
  Result<RemapWeights> audited =
      audit_weights(std::move(w), m.src.lifted.measure, now.lifted.measure, m.src.view_measure,
                    now.view_measure, m.dim, by_source);
  if (!audited.ok()) return audited.error();
  if (changed.empty() && n_rows == m.tgt.gid.size() && now.gid == m.tgt.gid) {
    now.index = std::move(m.tgt.index);
  }
  m.w = std::move(audited).value();
  m.tgt = std::move(now);
  return stats;
}

Result<SupermeshUpdateStats> SupermeshUpdater::update_source(const MeshView& src) {
  Kokkos::Profiling::ScopedRegion region("fuse::supermesh::update_source");
  Impl& m = *impl_;
  Result<KeptMesh> kept = keep_mesh(src, m.dim, "source");
  if (!kept.ok()) return kept.error();
  KeptMesh now = std::move(kept).value();
  if (const auto bad = refuse_nonplanar(now.lifted, m.tgt.lifted, m.dim)) return *bad;

  const std::size_t n_rows = m.tgt.gid.size();
  const std::size_t n_cols = now.gid.size();
  const std::vector<std::size_t> from = unchanged_cells(m.src, now);
  std::vector<std::size_t> to(m.src.gid.size(), kNoCell);  // old column -> new column
  std::vector<std::size_t> changed;
  for (std::size_t i = 0; i < n_cols; ++i) {
    if (from[i] == kNoCell) changed.push_back(i);
    else to[from[i]] = i;
  }
  SupermeshUpdateStats stats;
  stats.cells_rebuilt = changed.size();
  stats.cells_kept = n_cols - changed.size();

  PairSumsHost pairs;
  pairs.row_offsets.assign(n_rows + 1, 0);
  if (!changed.empty()) {
    const Result<const search::BoxIndex*> index = index_of(m.tgt, m.dim);
    if (!index.ok()) return index.error();
    Result<PairSumsHost> r = pair_sums_from_target_index(
        m.tgt.lifted, *index.value(), subset(now.lifted, changed), n_rows, m.dim);
    if (!r.ok()) return r.error();
    pairs = std::move(r).value();
  }

  const bool by_source = divides_by_source(m.conservation);
  const std::vector<std::size_t> old_row = row_starts(m.w);
  RemapWeights w;
  w.n_rows = n_rows;
  w.n_cols = n_cols;
  w.order = 1;
  w.row.reserve(m.w.val.size() + pairs.cols.size());
  w.col.reserve(m.w.val.size() + pairs.cols.size());
  w.val.reserve(m.w.val.size() + pairs.cols.size());
  // One row's kept entries in the new numbering. A renumbering can permute
  // them, and a row lists its columns ascending.
  std::vector<std::pair<std::size_t, double>> row;
  for (std::size_t j = 0; j < n_rows; ++j) {
    row.clear();
    for (std::size_t k = old_row[j]; k < old_row[j + 1]; ++k) {
      const std::size_t i = to[static_cast<std::size_t>(m.w.col[k])];
      if (i != kNoCell) row.emplace_back(i, m.w.val[k]);
    }
    std::sort(row.begin(), row.end());
    stats.entries_kept += row.size();
    std::size_t k = pairs.row_offsets[j];
    const std::size_t end = pairs.row_offsets[j + 1];
    const auto append_changed_below = [&](std::size_t limit) -> Result<void> {
      for (; k < end; ++k) {
        const std::size_t i = changed[static_cast<std::size_t>(pairs.cols[k])];
        if (i >= limit) break;
        const std::size_t before = w.val.size();
        const Result<void> r = append_weight(w, j, i, pairs.sums[k], now.lifted.measure,
                                             m.tgt.lifted.measure, by_source);
        if (!r.ok()) return r;
        stats.entries_rebuilt += w.val.size() - before;
      }
      return Result<void>::success();
    };
    for (const auto& [i, v] : row) {
      const Result<void> r = append_changed_below(i);
      if (!r.ok()) return r.error();
      w.row.push_back(static_cast<std::int32_t>(j));
      w.col.push_back(static_cast<std::int32_t>(i));
      w.val.push_back(v);
    }
    const Result<void> r = append_changed_below(n_cols);
    if (!r.ok()) return r.error();
  }
  Result<RemapWeights> audited =
      audit_weights(std::move(w), now.lifted.measure, m.tgt.lifted.measure, now.view_measure,
                    m.tgt.view_measure, m.dim, by_source);
  if (!audited.ok()) return audited.error();
  if (changed.empty() && n_cols == m.src.gid.size() && now.gid == m.src.gid) {
    now.index = std::move(m.src.index);
  }
  m.w = std::move(audited).value();
  m.src = std::move(now);
  return stats;
}

}  // namespace fuse
