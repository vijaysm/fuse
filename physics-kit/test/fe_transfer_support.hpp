// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Shared helpers for the FE transfer tests (fe_transfer_test.cpp,
// fe_transfer_convergence_test.cpp, fe_transfer_emulated_ranks_test.cpp,
// physics_fe_transfer_mpi_test.cpp): building a P1 scalar field over a
// generated box mesh and reading its own dof values back by vertex
// position. Scoped to order-1 Lagrange fields (this file's own header),
// the case where DofMapTest.SingleVariableNumbersOneDofPerVertex
// (dof_map_test.cpp) already proves the global dof index of a
// self-generated, identity-numbered mesh's vertex v (1-based handle)
// is EXACTLY v - 1: the assumption every helper below relies on.

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/geometry.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace fuse::test::fe_transfer_support {

using fuse::physics::Point;
using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::Variable;
using fuse::physics::spatial::Mesh;

inline Variable scalar_p1(std::string name) {
  return Variable{std::move(name), FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
}

/// `values[v - 1] = f(mesh.vertex_positions()[v - 1])` for every vertex
/// `v` -- the P1 dof array in GLOBAL dof order, for a self-generated
/// (identity-numbered, single-rank) mesh and a single scalar P1 variable
/// built first in the DofMap's own variable list (dof_map_test.cpp's own
/// SingleVariableNumbersOneDofPerVertex comment states why this ordering
/// holds exactly, not just "distinct and in range").
inline std::vector<double> sample_p1_field(const Mesh& mesh, const std::function<double(const Point&)>& f) {
  std::vector<double> values(mesh.n_vertices());
  const auto& positions = mesh.vertex_positions();
  for (std::size_t i = 0; i < positions.size(); ++i) values[i] = f(positions[i]);
  return values;
}

/// This rank's own OWNED dof values, in the order `dof_map.local_to_
/// global()` lists them (local index 0..n_local_dofs()-1) -- the layout
/// `gather_global_dof_values` (fe_transfer.hpp) expects. Robust to any
/// per-rank numbering order (unlike `sample_p1_field` above, which relies
/// on the single-rank identity-numbering invariant): reads each LOCAL
/// element's own dof_indices (GLOBAL ids) against that SAME element's own
/// vertex coordinates (element_coordinates), which for a P1 Lagrange
/// basis line up index-for-index (one dof per vertex, same CN order), so
/// `value_by_global[global_id] = f(that vertex's physical position)`
/// regardless of which rank owns which vertex or in what order the
/// DofMap numbered them.
inline std::vector<double> sample_p1_owned_values(const Mesh& mesh, const DofMap& dof_map, unsigned variable,
                                                   const std::function<double(const Point&)>& f) {
  std::map<std::int64_t, double> value_by_global;
  std::array<Point, 27> coords{};
  for (fuse::physics::spatial::EntityHandle e = 1; e <= mesh.n_elements(); ++e) {
    std::vector<std::int64_t> indices;
    dof_map.dof_indices(e, indices, variable);
    const std::size_t n = mesh.element_coordinates(e, coords);
    for (std::size_t i = 0; i < n && i < indices.size(); ++i) value_by_global[indices[i]] = f(coords[i]);
  }
  std::vector<double> owned(static_cast<std::size_t>(dof_map.n_local_dofs()));
  for (std::size_t i = 0; i < owned.size(); ++i) owned[i] = value_by_global.at(dof_map.local_to_global()[i]);
  return owned;
}

/// A smooth field with no symmetry that would hide an axis-order or
/// orientation bug: a product of sines plus a linear term, inside [0, 1]^d
/// on every mesh this test suite builds. NOT reproduced exactly by a P1
/// basis (unlike a bare linear field, which every P1 interpolant recovers
/// to round-off regardless of mesh quality -- too weak a test of the
/// OBSERVED convergence RATE), so refining the mesh must show the
/// interpolation error actually shrinking at the expected rate.
inline double smooth_field(const Point& p) {
  return 0.3 + 0.5 * p.x - 0.2 * p.y + 0.1 * p.z + 0.25 * std::sin(2.0 * M_PI * p.x) * std::sin(1.5 * M_PI * p.y);
}

}  // namespace fuse::test::fe_transfer_support
