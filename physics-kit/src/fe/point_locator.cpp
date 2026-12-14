// SPDX-License-Identifier: BSD-3-Clause
// fuse_physics::fe::PointLocator -- adapted from KARMA's
// karma_moab_point_locator.h/.C (broad phase replaced; see point_locator.hpp's
// own header comment for what is and is not a literal port).

#include "fuse_physics/fe/point_locator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "fuse_physics/fe/geometry_map.hpp"

namespace fuse::physics::fe {

namespace {

Point componentwise_min(const Point& a, const Point& b) noexcept {
  return Point(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z));
}
Point componentwise_max(const Point& a, const Point& b) noexcept {
  return Point(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z));
}

/// A relative pad on each candidate's bounding box: the broad phase must
/// never reject an element the narrow phase (Newton, its own tolerance)
/// would have accepted. Scaled by the box's own diagonal, with an absolute
/// floor so a degenerate (near-planar, e.g. a 2-D mesh's z-extent) box
/// still gets a usable pad.
Point pad_box(const Point& lo, const Point& hi) noexcept {
  const double diag = distance(lo, hi);
  const double pad = std::max(diag, 1.0) * 1e-6;
  return Point(pad, pad, pad);
}

}  // namespace

void PointLocator::add_element(std::size_t id, GeometryVariant variant, std::span<const Point> nodes) {
  Candidate c;
  c.id = id;
  c.variant = variant;
  c.nodes.assign(nodes.begin(), nodes.end());
  if (!c.nodes.empty()) {
    Point lo = c.nodes.front();
    Point hi = c.nodes.front();
    for (const Point& p : c.nodes) {
      lo = componentwise_min(lo, p);
      hi = componentwise_max(hi, p);
    }
    const Point pad = pad_box(lo, hi);
    c.lo = lo - pad;
    c.hi = hi + pad;
  }
  elements_.push_back(std::move(c));
}

LocatedPoint PointLocator::locate(const Point& point) const {
  LocatedPoint best;
  best.status = PointLocationStatus::Uncovered;
  best.residual = std::numeric_limits<double>::infinity();
  bool saw_invalid_geometry = false;

  for (const Candidate& c : elements_) {
    if (point.x < c.lo.x || point.x > c.hi.x || point.y < c.lo.y || point.y > c.hi.y || point.z < c.lo.z ||
        point.z > c.hi.z) {
      continue;  // broad-phase reject: outside the padded bounding box
    }
    GeometryMap geometry(ReferenceTopology(c.variant), c.nodes);
    const InverseMapResult result =
        geometry.try_inverse_map(point, options_.reference_tolerance, options_.residual_tolerance);
    if (result.status == InverseMapStatus::Located) {
      LocatedPoint located;
      located.status = PointLocationStatus::Located;
      located.element_id = c.id;
      located.reference_point = result.reference_point;
      located.residual = result.residual;
      return located;  // lowest-id candidate wins: elements_ is searched in add order
    }
    if (result.status == InverseMapStatus::InvalidGeometry) {
      saw_invalid_geometry = true;
    }
    if (result.residual < best.residual) {
      best.element_id = c.id;
      best.reference_point = result.reference_point;
      best.residual = result.residual;
    }
  }

  best.status = saw_invalid_geometry ? PointLocationStatus::InvalidGeometry : PointLocationStatus::Uncovered;
  if (!std::isfinite(best.residual)) best.residual = 0.0;  // no candidate at all: nothing to report
  return best;
}

std::vector<LocatedPoint> PointLocator::locate(std::span<const Point> points) const {
  std::vector<LocatedPoint> out;
  out.reserve(points.size());
  for (const Point& p : points) out.push_back(locate(p));
  return out;
}

PointLocator make_mesh_point_locator(const spatial::Mesh& mesh, PointLocatorOptions options) {
  PointLocator locator(options);
  std::array<Point, 27> buffer{};
  for (spatial::EntityHandle element = 1; element <= mesh.n_elements(); ++element) {
    const std::size_t n = mesh.element_coordinates(element, buffer);
    locator.add_element(static_cast<std::size_t>(element), mesh.element_kind(element),
                        std::span<const Point>(buffer.data(), n));
  }
  return locator;
}

}  // namespace fuse::physics::fe
