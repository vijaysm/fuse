// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// The supermesh's lift from mesh arrays to simplices, as Kokkos kernels:
/// each cell's simplices (the conforming split of cell_simplices.hpp for
/// hexahedra, prisms and pyramids, the fan from the lowest-id corner for
/// quadrilaterals, the fixed tables otherwise), each cell's
/// measure as the sum of its simplices' measures in simplex order, and each
/// simplex's bounding box. One thread per cell, so a cell's measure is summed
/// in the same order on every execution space, and the same order as the
/// per-cell host lift in src/backend/supermesh.cpp; the vertex positions are
/// copied, not computed, so the simplices are the host's bits.

#include <cstddef>
#include <cstdint>

#include <Kokkos_Core.hpp>

#include "fuse/backend/cell_simplices.hpp"
#include "fuse/backend/supermesh_clip.hpp"
#include "fuse/search/types.hpp"

namespace fuse::device {

/// Writes simplex `simplex_first(c) + s` of every cell `c`: its `dim + 1`
/// corners into `verts` (unused corner rows zero), `c` into `parent`, and the
/// sum of the cell's simplex measures into `measure(c)`. `shape` holds a
/// `CellShape` per cell, `offsets`/`indices` the cell-to-vertex CSR in
/// cell_simplices.hpp's corner order (at most 8 corners), `ids` a vertex id
/// that every cell sharing the vertex sees, `coords` the vertex positions.
template <class Space, class Coords, class Ids, class Offsets, class Indices, class Shapes,
          class First, class Verts, class Parent, class Measure>
void lift_cells(const Coords& coords, const Ids& ids, const Offsets& offsets,
                const Indices& indices, const Shapes& shape, const First& simplex_first, int dim,
                const Verts& verts, const Parent& parent, const Measure& measure) {
  using ExecSpace = typename Space::execution_space;
  const auto n = static_cast<std::int64_t>(shape.extent(0));
  Kokkos::parallel_for(
      "fuse::device::supermesh_lift",
      Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::int64_t>>(0, n),
      KOKKOS_LAMBDA(const std::int64_t c) {
        const auto cs = static_cast<CellShape>(shape(c));
        const auto first = static_cast<std::size_t>(offsets(c));
        const auto nc = static_cast<std::size_t>(offsets(c + 1)) - first;
        long long vid[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        double p[8][3];
        for (std::size_t k = 0; k < nc; ++k) {
          const auto v = static_cast<std::size_t>(indices(first + k));
          vid[k] = static_cast<long long>(ids(v));
          for (int a = 0; a < 3; ++a) p[k][a] = coords(v, a);
        }
        const bool conforming =
            cs == CellShape::Hex || cs == CellShape::Prism || cs == CellShape::Pyramid;
        const auto base = static_cast<std::size_t>(simplex_first(c));
        const auto count = static_cast<std::size_t>(simplex_first(c + 1)) - base;
        // A quadrilateral is fanned from its lowest-id corner, as
        // NativeMeshView and canonical_fan_triangulation do: (a, a+1, a+2),
        // (a, a+2, a+3). The fixed 0-2 diagonal would cover a concave quad
        // reflex at corner 1 or 3 twice.
        int apex = 0;
        if (cs == CellShape::Quad) {
          for (int k = 1; k < 4; ++k) apex = vid[k] < vid[apex] ? k : apex;
        }
        double cell_measure = 0.0;
        for (std::size_t s = 0; s < count; ++s) {
          int idx[4] = {0, 0, 0, 0};
          if (conforming) {
            (void)conforming_simplex_corners(cs, nc, vid, s, idx);
          } else if (cs == CellShape::Quad) {
            idx[0] = apex;
            idx[1] = (apex + static_cast<int>(s) + 1) % 4;
            idx[2] = (apex + static_cast<int>(s) + 2) % 4;
          } else {
            (void)simplex_corners(cs, nc, s, idx);
          }
          double v4[4][3];
          for (int v = 0; v < 4; ++v) {
            for (int a = 0; a < 3; ++a) {
              v4[v][a] = v <= dim ? p[idx[v]][a] : 0.0;
              verts(base + s, v, a) = v4[v][a];
            }
          }
          parent(base + s) = static_cast<int>(c);
          cell_measure += fuse::supermesh_clip::simplex_measure(v4, dim);
        }
        measure(c) = cell_measure;
      });
}

/// The axis-aligned bounding box of each simplex's `dim + 1` corners.
template <class Space, class Verts>
[[nodiscard]] Kokkos::View<search::Box*, Space> simplex_boxes(const Verts& verts, int dim) {
  using ExecSpace = typename Space::execution_space;
  const auto n = static_cast<std::int64_t>(verts.extent(0));
  Kokkos::View<search::Box*, Space> boxes(
      Kokkos::view_alloc("fuse::device::supermesh_boxes", Kokkos::WithoutInitializing),
      verts.extent(0));
  Kokkos::parallel_for(
      "fuse::device::supermesh_boxes",
      Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::int64_t>>(0, n),
      KOKKOS_LAMBDA(const std::int64_t i) {
        double lo[3] = {verts(i, 0, 0), verts(i, 0, 1), verts(i, 0, 2)};
        double hi[3] = {lo[0], lo[1], lo[2]};
        for (int v = 1; v <= dim; ++v) {
          for (int a = 0; a < 3; ++a) {
            const double x = verts(i, v, a);
            lo[a] = x < lo[a] ? x : lo[a];
            hi[a] = x > hi[a] ? x : hi[a];
          }
        }
        boxes(i) = search::Box{search::Point{lo[0], lo[1], lo[2]},
                               search::Point{hi[0], hi[1], hi[2]}};
      });
  return boxes;
}

/// max z - min z over the first three corners of every simplex (the 2D
/// supermesh's planarity check); 0 for no simplices.
template <class Space, class Verts>
[[nodiscard]] double z_spread(const Verts& verts) {
  using ExecSpace = typename Space::execution_space;
  const auto n = static_cast<std::int64_t>(verts.extent(0));
  if (n == 0) return 0.0;
  double zlo = 0.0;
  double zhi = 0.0;
  Kokkos::parallel_reduce(
      "fuse::device::supermesh_zlo",
      Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::int64_t>>(0, n),
      KOKKOS_LAMBDA(const std::int64_t i, double& m) {
        for (int v = 0; v < 3; ++v) m = verts(i, v, 2) < m ? verts(i, v, 2) : m;
      },
      Kokkos::Min<double>(zlo));
  Kokkos::parallel_reduce(
      "fuse::device::supermesh_zhi",
      Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::int64_t>>(0, n),
      KOKKOS_LAMBDA(const std::int64_t i, double& m) {
        for (int v = 0; v < 3; ++v) m = verts(i, v, 2) > m ? verts(i, v, 2) : m;
      },
      Kokkos::Max<double>(zhi));
  return zhi - zlo;
}

}  // namespace fuse::device
