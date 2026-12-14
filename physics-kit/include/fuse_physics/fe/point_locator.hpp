// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// A native point locator over physics-kit's own finite-element geometry:
/// given a physical point, finds the element (and reference coordinates)
/// that contains it, adapted from KARMA's karma_point_locator.h and
/// karma_moab_point_locator.h/.C (port-adapted; see docs/dev/physics-kit.md).
///
/// NOT A LITERAL PORT. KARMA's own locators (karma_point_locator.h's
/// KARMAPointLocator interface, karma_moab_point_locator.h/.C's concrete
/// implementation, karma_distributed_point_locator.h/.C's cross-rank one)
/// search a moab::AdaptiveKDTree built over a KARMAMesh. physics-kit
/// reaches MOAB only through fuse::backend (docs/dev/layering.md), so this
/// port's broad phase is a plain per-element axis-aligned bounding box
/// test (every element's own node coordinates, an exact bound for an affine
/// cell and a safe over-approximation for a curved one) rather than a
/// tree: correct, and adequate for the element counts physics-kit's own
/// tier-0 tests and FE transfer convergence studies use, but O(n_elements)
/// per query rather than O(log n_elements) -- a stated performance
/// limitation, not a correctness one; a KD-tree or ArborX-backed broad
/// phase is the natural efficiency follow-up (fuse::search already exists
/// at the fuse layer, nodal_remap_distributed.hpp's own header comment
/// names it as the next step for exactly this kind of query). The narrow
/// phase is fe::GeometryMap::try_inverse_map, already the port's own
/// Newton solve (geometry_map.hpp); no new root-finding code is added
/// here.
///
/// ONE ENGINE, TWO CALLERS. `PointLocator` itself knows nothing about
/// `spatial::Mesh`: a caller `add_element`s whatever (id, GeometryVariant,
/// node coordinates) triples it has. `make_mesh_point_locator` is the
/// convenience that populates one from a Mesh's own elements directly --
/// KARMA's `KARMAMoabPointLocator`'s role. `fe_transfer.hpp`'s distributed
/// builder populates the SAME class from a gathered replica of every
/// rank's own elements instead -- KARMA's `KARMADistributedPointLocator`'s
/// role, without a second class: the distributed case differs only in
/// WHERE the candidate elements come from (a local Mesh vs. a replicated
/// one), never in how one is searched once added.
///
/// TIE-BREAK. KARMA's own `BoundaryTracePolicy` names two policies for a
/// point that several elements' reference maps both accept (a point
/// exactly on a shared face or vertex, within tolerance): the default
/// `LowestStableElementId` (deterministic, pick the lowest-id element) and
/// `RejectAmbiguous`. This port implements only the default -- elements
/// are searched in the order they were added, and the first one whose
/// inverse map reports `Located` wins -- so a caller that wants the
/// lowest-GLOBAL-id tie-break adds candidates in ascending global-id
/// order (both `make_mesh_point_locator` and the replica-based caller in
/// fe_transfer.hpp do). `RejectAmbiguous` is not provided, a stated scope
/// limit shared with general_interp.hpp's own tie-break comment.

#include <cstddef>
#include <span>
#include <vector>

#include "fuse_physics/fe/reference_topology.hpp"
#include "fuse_physics/geometry.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace fuse::physics::fe {

enum class PointLocationStatus { Located, Uncovered, InvalidGeometry };

struct PointLocatorOptions {
  double reference_tolerance = 1.0e-10;
  double residual_tolerance = 1.0e-10;
};

/// `element_id` is the caller's own opaque handle for the winning
/// candidate -- a `spatial::EntityHandle` when the candidates came from a
/// Mesh, or a replica element index when they came from a gathered
/// replica; `PointLocator` never interprets it itself.
struct LocatedPoint {
  PointLocationStatus status = PointLocationStatus::Uncovered;
  std::size_t element_id = 0;
  Point reference_point = Point::zero();
  double residual = 0.0;
};

class PointLocator {
 public:
  explicit PointLocator(PointLocatorOptions options = {}) : options_(options) {}

  /// Appends one candidate element; `nodes` is copied, in reference-node
  /// order (the same contract fe::GeometryMap::reinit takes). Candidates
  /// should be added in ascending `id` order for the lowest-id tie-break
  /// (this class's own header comment) to mean what it says.
  void add_element(std::size_t id, GeometryVariant variant, std::span<const Point> nodes);

  [[nodiscard]] std::size_t element_count() const noexcept { return elements_.size(); }

  [[nodiscard]] LocatedPoint locate(const Point& point) const;
  [[nodiscard]] std::vector<LocatedPoint> locate(std::span<const Point> points) const;

 private:
  struct Candidate {
    std::size_t id;
    GeometryVariant variant;
    std::vector<Point> nodes;
    Point lo;
    Point hi;
  };
  PointLocatorOptions options_;
  std::vector<Candidate> elements_;
};

/// Populates a PointLocator from every element of `mesh`, `id` = the
/// element's own `spatial::EntityHandle` (ascending, since Mesh hands out
/// handles 1, 2, 3, ... in element_coordinates order) -- KARMA's
/// `KARMAMoabPointLocator`'s role (karma_moab_point_locator.h/.C), ported.
[[nodiscard]] PointLocator make_mesh_point_locator(const spatial::Mesh& mesh, PointLocatorOptions options = {});

}  // namespace fuse::physics::fe
