// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// How a cell of any supported shape is cut into simplices, as INDEX TABLES.
///
/// WHY TABLES AND NOT GEOMETRY. `MeshView` requires every backend to present
/// its cells as simplices, because the clipping kernel then has one geometric
/// case instead of six. Each backend was free to do that decomposition itself,
/// and the structured backend does -- from grid spacing, without a vertex list.
/// A backend over arbitrary cells (MOAB) cannot work that way: it has a corner
/// list and a shape, and needs to know which corners form which simplex. That
/// mapping is pure combinatorics, identical for every such backend, and wrong
/// in the same way for all of them if each writes its own.
///
/// So this header holds only *which corner indices* form each simplex. It
/// touches no coordinates, needs no mesh, and is therefore testable on its own
/// -- which is how the decompositions below are verified: each is applied to a
/// reference cell and the simplex measures must sum to the cell's measure with
/// no overlap.
///
/// PORTABILITY. Every function is `constexpr` and marked for device use, so a
/// Kokkos kernel can decompose a cell in place rather than calling back to the
/// host for the corner list. That is the reason the tables are values rather
/// than `std::vector`s, and the reason nothing here allocates.
///
/// The corner orderings are the ones MOAB and Exodus use (a 3D cell's first
/// face first, then the opposite face in the same rotational sense), because
/// that is what a backend reading a mesh file actually has. A backend with a
/// different convention must permute before calling, not reinterpret.

#include <cstddef>

#include <Kokkos_Macros.hpp>

namespace fuse {

/// The shapes a cell can have. `Polygon` is the only variable-corner shape; the
/// rest imply their corner count, and a mismatch is a caller error the
/// functions below report by returning 0 rather than by reading past the list.
enum class CellShape {
  Edge,      ///< 2 corners, 1-manifold
  Triangle,  ///< 3
  Quad,      ///< 4
  Polygon,   ///< n >= 3, planar, convex or star-shaped about corner 0
  Tet,       ///< 4
  Pyramid,   ///< 5: quad base 0-3, apex 4
  Prism,     ///< 6: triangle 0-2, opposite triangle 3-5
  Hex,       ///< 8: face 0-3, opposite face 4-7
};

/// The manifold dimension a shape spans: 1 for an edge, 2 for the surface
/// shapes, 3 for the volume ones. A simplex of that dimension has `dim + 1`
/// corners, which is how much room `simplex_corners` needs.
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr int shape_dimension(CellShape s) noexcept {
  switch (s) {
    case CellShape::Edge: return 1;
    case CellShape::Triangle:
    case CellShape::Quad:
    case CellShape::Polygon: return 2;
    case CellShape::Tet:
    case CellShape::Pyramid:
    case CellShape::Prism:
    case CellShape::Hex: return 3;
  }
  return 0;
}

/// How many simplices the decomposition produces. 0 means the shape and corner
/// count disagree, which the caller must treat as a rejection -- a silently empty
/// decomposition would look like a legitimately empty cell.
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr std::size_t cell_simplex_count(
    CellShape s, std::size_t corners) noexcept {
  switch (s) {
    case CellShape::Edge:     return corners == 2 ? 1 : 0;
    case CellShape::Triangle: return corners == 3 ? 1 : 0;
    case CellShape::Quad:     return corners == 4 ? 2 : 0;
    // A fan about corner 0. Valid for a convex polygon, and for a non-convex
    // one that is star-shaped about corner 0; anything else needs a real
    // triangulation, which is why `Polygon` is documented as that and not as
    // "any polygon".
    case CellShape::Polygon:  return corners >= 3 ? corners - 2 : 0;
    case CellShape::Tet:      return corners == 4 ? 1 : 0;
    case CellShape::Pyramid:  return corners == 5 ? 2 : 0;
    case CellShape::Prism:    return corners == 6 ? 3 : 0;
    case CellShape::Hex:      return corners == 8 ? 6 : 0;
  }
  return 0;
}

/// Writes the corner indices of simplex `s` into `out` (`shape_dimension + 1`
/// entries). Returns false when the shape, corner count or simplex index is out
/// of range, having written nothing.
///
/// The 3D decompositions all cut about a single corner or diagonal, so the
/// pieces share that corner and cover the cell exactly once. They are NOT
/// arbitrary: each is the standard decomposition for its shape, and the
/// measure-sum test in `test/backend/cell_simplices_test.cpp` is what says so.
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr bool simplex_corners(
    CellShape shape, std::size_t corners, std::size_t s, int* out) noexcept {
  if (out == nullptr || s >= cell_simplex_count(shape, corners)) return false;
  switch (shape) {
    case CellShape::Edge:
      out[0] = 0; out[1] = 1;
      return true;
    case CellShape::Triangle:
      out[0] = 0; out[1] = 1; out[2] = 2;
      return true;
    case CellShape::Quad:
      // The 0-2 diagonal. Either diagonal covers the quad; this one is chosen
      // consistently so two backends decomposing the same quad agree, which
      // matters when one mesh is the supermesh oracle for the other.
      out[0] = 0;
      out[1] = static_cast<int>(s + 1);
      out[2] = static_cast<int>(s + 2);
      return true;
    case CellShape::Polygon:
      out[0] = 0;
      out[1] = static_cast<int>(s + 1);
      out[2] = static_cast<int>(s + 2);
      return true;
    case CellShape::Tet:
      out[0] = 0; out[1] = 1; out[2] = 2; out[3] = 3;
      return true;
    case CellShape::Pyramid: {
      // Base 0-1-2-3 split on its 0-2 diagonal, apex 4 on both.
      constexpr int table[2][4] = {{0, 1, 2, 4}, {0, 2, 3, 4}};
      for (int k = 0; k < 4; ++k) out[k] = table[s][k];
      return true;
    }
    case CellShape::Prism: {
      // Three tets about the 0-5 diagonal of the wedge.
      constexpr int table[3][4] = {{0, 1, 2, 5}, {0, 1, 5, 4}, {0, 4, 5, 3}};
      for (int k = 0; k < 4; ++k) out[k] = table[s][k];
      return true;
    }
    case CellShape::Hex: {
      // Six tets about the main diagonal 0-6. Every tet contains both 0 and 6,
      // and the remaining pair walks the six faces not touching that diagonal,
      // so the six are disjoint and fill the hex for ANY hexahedron, not only
      // for a cube -- the property the measure-sum test checks on a distorted
      // one as well as on a unit cube.
      constexpr int table[6][4] = {{0, 1, 2, 6}, {0, 2, 3, 6}, {0, 3, 7, 6},
                                   {0, 7, 4, 6}, {0, 4, 5, 6}, {0, 5, 1, 6}};
      for (int k = 0; k < 4; ++k) out[k] = table[s][k];
      return true;
    }
  }
  return false;
}


/// A decomposition of the 3D shapes that CONFORMS across shared faces: two
/// cells that share a quadrilateral face cut it along the same diagonal, so
/// their simplices meet face to face and neither overlaps the other. The fixed
/// tables of `simplex_corners` cut each face along whichever diagonal the
/// cell's own corner numbering gives, so two neighbours can cut a shared face
/// differently; where that face is not planar, their simplices then overlap
/// on one side of it and leave a gap on the other.
///
/// The rule is Dompierre, Labbe, Vallet and Camarero's ("How to subdivide
/// pyramids, prisms and hexahedra into tetrahedra", 8th International Meshing
/// Roundtable, 1999): every quadrilateral face is cut along the diagonal
/// through its corner of lowest vertex id. The cell is then cut by the pulling
/// triangulation from its own corner of lowest id `p`: each face that does not
/// contain `p` is triangulated by that rule and each triangle is joined to `p`.
/// A face that contains `p` is cut, implicitly, along the diagonal through
/// `p`, which is its own lowest corner, so every face follows the rule. No
/// vertex is added, and the simplex count is the same as `simplex_corners`':
/// 6 for a hexahedron, 3 for a prism, 2 for a pyramid (`cell_simplex_count`).
///
/// `vid` holds a vertex id per corner (`corners` entries), the same id for a
/// vertex in every cell that uses it -- a global id, or a local index within
/// one mesh. Ties are broken by corner position, so the result is defined
/// for any input. Shapes other than the three above decompose exactly as
/// `simplex_corners` does. Returns false, having written nothing, when the
/// shape, corner count or simplex index is out of range.
namespace cell_simplices_detail {

template <class Id>
KOKKOS_INLINE_FUNCTION constexpr bool lower(const Id* vid, int a, int b) noexcept {
  return vid[a] < vid[b] || (vid[a] == vid[b] && a < b);
}

template <class Id>
KOKKOS_INLINE_FUNCTION constexpr bool pulled_simplex(const int (*faces)[4], int nfaces,
                                                     int ncorners, const Id* vid,
                                                     std::size_t s, int* out) noexcept {
  int p = 0;
  for (int k = 1; k < ncorners; ++k) {
    if (lower(vid, k, p)) p = k;
  }
  std::size_t next = 0;
  for (int f = 0; f < nfaces; ++f) {
    const int* c = faces[f];
    const int n = c[3] < 0 ? 3 : 4;
    bool has_p = false;
    for (int k = 0; k < n; ++k) has_p = has_p || c[k] == p;
    if (has_p) continue;
    if (n == 3) {
      if (next == s) {
        out[0] = p; out[1] = c[0]; out[2] = c[1]; out[3] = c[2];
        return true;
      }
      ++next;
      continue;
    }
    int m = 0;
    for (int k = 1; k < 4; ++k) {
      if (lower(vid, c[k], c[m])) m = k;
    }
    // The diagonal through the face's lowest corner: 0-2 or 1-3.
    const int t[2][3] = {
        {c[m % 2], c[m % 2 + 1], c[m % 2 + 2]},
        {c[m % 2], c[m % 2 + 2], c[(m % 2 + 3) % 4]}};
    for (int h = 0; h < 2; ++h) {
      if (next == s) {
        out[0] = p; out[1] = t[h][0]; out[2] = t[h][1]; out[3] = t[h][2];
        return true;
      }
      ++next;
    }
  }
  return false;
}

}  // namespace cell_simplices_detail

template <class Id>
[[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr bool conforming_simplex_corners(
    CellShape shape, std::size_t corners, const Id* vid, std::size_t s, int* out) noexcept {
  if (out == nullptr || vid == nullptr || s >= cell_simplex_count(shape, corners)) return false;
  // The faces, corners in cyclic order; a triangle has -1 in its fourth slot.
  // Local tables, as in simplex_corners, so a device kernel can index them.
  switch (shape) {
    case CellShape::Hex: {
      constexpr int faces[6][4] = {{0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6},
                                   {3, 0, 4, 7}, {0, 3, 2, 1}, {4, 5, 6, 7}};
      return cell_simplices_detail::pulled_simplex(faces, 6, 8, vid, s, out);
    }
    case CellShape::Prism: {
      constexpr int faces[5][4] = {
          {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}, {0, 2, 1, -1}, {3, 4, 5, -1}};
      return cell_simplices_detail::pulled_simplex(faces, 5, 6, vid, s, out);
    }
    case CellShape::Pyramid: {
      constexpr int faces[5][4] = {
          {0, 3, 2, 1}, {0, 1, 4, -1}, {1, 2, 4, -1}, {2, 3, 4, -1}, {3, 0, 4, -1}};
      return cell_simplices_detail::pulled_simplex(faces, 5, 5, vid, s, out);
    }
    default:
      return simplex_corners(shape, corners, s, out);
  }
}

}  // namespace fuse
