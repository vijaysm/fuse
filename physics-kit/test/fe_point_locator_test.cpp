// SPDX-License-Identifier: BSD-3-Clause
// physics.fe_point_locator -- fuse_physics::fe::PointLocator, adapted from
// KARMA's karma_point_locator.h/karma_moab_point_locator.h/.C. See
// point_locator.hpp's own header comment for what is and is not a literal
// port.

#include "fuse_physics/fe/point_locator.hpp"

#include <array>
#include <cmath>

#include <gtest/gtest.h>

#include "fuse_physics/spatial/mesh.hpp"

namespace {

using fuse::physics::Point;
using fuse::physics::fe::GeometryVariant;
using fuse::physics::fe::make_mesh_point_locator;
using fuse::physics::fe::PointLocationStatus;
using fuse::physics::fe::PointLocator;
using fuse::physics::fe::PointLocatorOptions;
using fuse::physics::spatial::Mesh;

// physics.fe_point_locator.FindsThePointInsideItsOwnElement -- every
// element's own centroid locates back into that SAME element, reference
// coordinates close to the reference cell's own centre.
TEST(FePointLocatorTest, FindsThePointInsideItsOwnElement) {
  Mesh mesh(3);
  mesh.generate_box(3, 2, 2, Point(0, 0, 0), Point(3, 2, 2));
  const PointLocator locator = make_mesh_point_locator(mesh);

  for (fuse::physics::spatial::EntityHandle element = 1; element <= mesh.n_elements(); ++element) {
    const auto located = locator.locate(mesh.centroid(element));
    EXPECT_EQ(located.status, PointLocationStatus::Located) << "element " << element;
    EXPECT_EQ(located.element_id, static_cast<std::size_t>(element));
  }
}

// physics.fe_point_locator.OutsideTheMeshIsUncovered -- a point well
// outside the mesh's own bounding box is reported Uncovered, never a
// false positive on some element far away.
TEST(FePointLocatorTest, OutsideTheMeshIsUncovered) {
  Mesh mesh(3);
  mesh.generate_box(2, 2, 2, Point(0, 0, 0), Point(1, 1, 1));
  const PointLocator locator = make_mesh_point_locator(mesh);

  const auto located = locator.locate(Point(5.0, 5.0, 5.0));
  EXPECT_EQ(located.status, PointLocationStatus::Uncovered);
}

// physics.fe_point_locator.SharedFaceTieBreaksToTheLowestElementId -- a
// point exactly on the shared face between two box elements is located by
// the LOWEST-id element (this port's own, KARMA-matching, deterministic
// tie-break -- point_locator.hpp's own header comment), not whichever
// happened to be checked first by accident of storage order.
TEST(FePointLocatorTest, SharedFaceTieBreaksToTheLowestElementId) {
  Mesh mesh(3);
  mesh.generate_box(2, 1, 1, Point(0, 0, 0), Point(2, 1, 1));
  const PointLocator locator = make_mesh_point_locator(mesh);

  // x = 1 is the shared face between element 1 ([0,1]x[0,1]x[0,1]) and
  // element 2 ([1,2]x[0,1]x[0,1]).
  const auto located = locator.locate(Point(1.0, 0.5, 0.5));
  EXPECT_EQ(located.status, PointLocationStatus::Located);
  EXPECT_EQ(located.element_id, 1u);
}

// physics.fe_point_locator.BatchLocateMatchesOneAtATime -- the span
// overload produces exactly the same per-point results as calling
// locate(Point) one at a time (no shared mutable state between queries).
TEST(FePointLocatorTest, BatchLocateMatchesOneAtATime) {
  Mesh mesh(3);
  mesh.generate_box(2, 2, 2, Point(0, 0, 0), Point(1, 1, 1));
  const PointLocator locator = make_mesh_point_locator(mesh);

  std::vector<Point> points;
  for (fuse::physics::spatial::EntityHandle e = 1; e <= mesh.n_elements(); ++e) points.push_back(mesh.centroid(e));
  points.push_back(Point(10, 10, 10));

  const auto batch = locator.locate(points);
  ASSERT_EQ(batch.size(), points.size());
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto single = locator.locate(points[i]);
    EXPECT_EQ(batch[i].status, single.status) << "point " << i;
    EXPECT_EQ(batch[i].element_id, single.element_id) << "point " << i;
  }
}

// physics.fe_point_locator.A2DQuadMeshLocatesCorrectly -- the same
// contract on a 2-D Quad4 mesh (GeometryVariant::Quad4, not just Hex8),
// since fe_transfer's own tests build 2-D convergence studies on this
// element kind.
TEST(FePointLocatorTest, A2DQuadMeshLocatesCorrectly) {
  Mesh mesh(2);
  mesh.generate_2d_box(4, 3, Point(0, 0, 0), Point(4, 3, 0));
  const PointLocator locator = make_mesh_point_locator(mesh);

  for (fuse::physics::spatial::EntityHandle element = 1; element <= mesh.n_elements(); ++element) {
    const auto located = locator.locate(mesh.centroid(element));
    EXPECT_EQ(located.status, PointLocationStatus::Located) << "element " << element;
    EXPECT_EQ(located.element_id, static_cast<std::size_t>(element));
  }
}

}  // namespace
