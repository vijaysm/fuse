// SPDX-License-Identifier: BSD-3-Clause
#pragma once

// PRIVATE to src/backend/: not under include/fuse/, because nothing outside
// this translation unit and its whitebox test needs it. Exists so
// test/backend/supermesh_test.cpp can call `inward_plane` directly with a
// manufactured degenerate face (impractical through the public
// MeshView grammar alone -- SerialMeshBackend has no explicit point/cell
// source form to build a degenerate cell with). Reached the same way
// test/parallel/comm_graph_test.cpp reaches the transport layer's private
// CrystalRouter: a `target_include_directories(... PRIVATE
// ${CMAKE_SOURCE_DIR}/src)` added for exactly one test target, not a
// widening of supermesh.hpp's public surface.

#include <array>
#include <cmath>
#include <cstddef>
#include <string>

#include "fuse/backend/mesh_view.hpp"
#include "fuse/backend/supermesh_clip.hpp"
#include "fuse/base/result.hpp"

namespace fuse::supermesh_detail {

/// The per-cell coverage audit's rejection, factored out so it is
/// unit-testable on a synthetic ratio directly -- the defect class it guards
/// against (overlap inflated past the cell it came from) cannot be produced
/// through the public MeshView grammar by a well-formed,
/// non-self-intersecting mesh, so a mutation
/// (`supermesh-no-over-coverage-audit`) is the other evidence. Testing the
/// boundary condition and the error shape directly needs no manufactured
/// invalid geometry.
constexpr double kSupermeshCoverageTol = 1e-9;

[[nodiscard]] inline Result<void> audit_coverage(double covered,
                                                  double measure,
                                                  const char* which,
                                                  std::size_t idx, int dim) {
  if (!(measure > 0.0)) return Result<void>::success();
  const double c = covered / measure;
  if (c > 1.0 + kSupermeshCoverageTol) {
    return Failure{
        "E-REMAP-INTX",
        "the supermesh assigns " + std::to_string(c) + " times its own area "
            "to " + std::string(which) + " cell " + std::to_string(idx) +
            " (dimension " + std::to_string(dim) +
            "); overlaps cannot exceed the cell, so the intersection or its "
            "parent attribution is wrong"};
  }
  return Result<void>::success();
}

}  // namespace fuse::supermesh_detail

namespace fuse::supermesh_detail {

// --- the geometric kernel --------------------------------------------------
//
// The clip (fuse::supermesh_clip, include/fuse/backend/supermesh_clip.hpp)
// keeps the side of each plane where `dot(n, x) + d >= 0`, as r3d/r2d do: a
// vertex with a negative signed distance is the one discarded. So the planes
// of the CLIPPING simplex must point INWARD. The inward direction is
// established by TESTING against the opposite vertex instead of relying on a
// vertex-ordering convention: the MeshView contract does not require an
// orientation, and an outward-pointing plane would not error, it would
// silently return the complement's measure.

/// Face `i` of a simplex omits vertex `i`. Fills the inward plane and
/// returns whether the face was non-degenerate.
///
/// A zero-length edge (2D) or zero-area face (3D) has no
/// normal to give -- `n` comes out `(0,0,0)`, and with it `d == 0`
/// regardless of the vertex used to compute it (`d = -(0 . v[a]) == 0`).
/// The clip keeps the side where `dot(n, x) + d >= 0`, so an
/// unreported `(0,0,0), 0` plane reads `0 >= 0` -- true for EVERY point,
/// i.e. no constraint at all, which is the opposite of what a degenerate
/// clipping face should impose (zero measure, not the whole target).
/// Returning `false` here lets the caller clip to zero instead, the same
/// way the target polygon's own `twice_area == 0.0` check already does.
///
/// A wrapper over fuse::supermesh_clip::inward_plane, the one the clip calls,
/// so this test seam exercises the same arithmetic.
template <int Dim>
[[nodiscard]] inline bool inward_plane(const std::array<Point, 4>& v, int i,
                                       double n[3], double& d) {
  double raw[4][3];
  for (int p = 0; p < 4; ++p) {
    raw[p][0] = v[p].x;
    raw[p][1] = v[p].y;
    raw[p][2] = v[p].z;
  }
  return supermesh_clip::inward_plane<Dim>(raw, i, n, d);
}

}  // namespace fuse::supermesh_detail
