// fuse_physics::fe::BoundaryConditionManager -- see boundary_condition.hpp's
// own header comment for how physics-kit's geometric boundary identity and
// single-rank scope diverge from KARMA's own MOAB side-set lookup.

#include "fuse_physics/fe/boundary_condition.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fuse/linalg/collective_agreement.hpp"
#include "fuse_physics/fe/geometry_map.hpp"
#include "fuse_physics/fe/reference_topology.hpp"

namespace fuse::physics::fe {

namespace {

[[noreturn]] void refuse(const char* message) { throw std::invalid_argument(message); }

/// The one axis and side (lo = false means the MIN face, true the MAX
/// face) each BoundaryId names.
struct AxisFace {
  int axis;      // 0 = x, 1 = y, 2 = z
  bool at_max;   // false: position's own coordinate must equal lo's; true: must equal lo's plus the axis length
};

AxisFace axis_face_of(BoundaryId id) {
  switch (id) {
    case BoundaryId::XMin: return {0, false};
    case BoundaryId::XMax: return {0, true};
    case BoundaryId::YMin: return {1, false};
    case BoundaryId::YMax: return {1, true};
    case BoundaryId::ZMin: return {2, false};
    case BoundaryId::ZMax: return {2, true};
  }
  refuse("BoundaryConditionManager: unreachable BoundaryId");
}

double axis_coordinate(const Point& p, int axis) {
  switch (axis) {
    case 0: return p.x;
    case 1: return p.y;
    default: return p.z;
  }
}

bool boundary_requires_dimension(BoundaryId id, unsigned dimension) {
  const auto face = axis_face_of(id);
  return static_cast<unsigned>(face.axis) < dimension;
}

const char* boundary_id_name(BoundaryId id) {
  switch (id) {
    case BoundaryId::XMin: return "XMin";
    case BoundaryId::XMax: return "XMax";
    case BoundaryId::YMin: return "YMin";
    case BoundaryId::YMax: return "YMax";
    case BoundaryId::ZMin: return "ZMin";
    case BoundaryId::ZMax: return "ZMax";
  }
  return "?";
}

/// The lower corner of `mesh`'s own vertex bounding box: the
/// componentwise minimum over every vertex, the measured box origin a
/// mesh generated from a non-zero corner (generate_box/generate_2d_box
/// both take an explicit lo point) still needs.
Point measured_lower_corner(const spatial::Mesh& mesh) {
  const auto& positions = mesh.vertex_positions();
  if (positions.empty()) refuse("BoundaryConditionManager: mesh has no vertices to measure a bounding box from");
  Point lo = positions.front();
  for (const auto& p : positions) {
    lo.x = std::min(lo.x, p.x);
    lo.y = std::min(lo.y, p.y);
    lo.z = std::min(lo.z, p.z);
  }
  return lo;
}

}  // namespace

std::vector<BoundaryId> classify_position(const Point& position, const Point& lo, double length_x, double length_y,
                                           double length_z, unsigned dimension, double tolerance) {
  std::vector<BoundaryId> result;
  constexpr std::array<BoundaryId, 6> kAll = {BoundaryId::XMin, BoundaryId::XMax, BoundaryId::YMin,
                                               BoundaryId::YMax, BoundaryId::ZMin, BoundaryId::ZMax};
  const std::array<double, 3> length = {length_x, length_y, length_z};
  for (const auto id : kAll) {
    if (!boundary_requires_dimension(id, dimension)) continue;
    const auto face = axis_face_of(id);
    const double coordinate = axis_coordinate(position, face.axis);
    const double lo_coordinate = axis_coordinate(lo, face.axis);
    const double target = face.at_max ? lo_coordinate + length[static_cast<std::size_t>(face.axis)] : lo_coordinate;
    if (std::fabs(coordinate - target) <= tolerance) result.push_back(id);
  }
  return result;
}

void dof_physical_positions(const spatial::Mesh& mesh, const DofMap& dof_map, unsigned variable, const Basis& basis,
                             std::vector<Point>& out) {
  out.assign(static_cast<std::size_t>(dof_map.n_visible_dofs()), Point{});
  const auto& interpolation_points = basis.interpolation_points();
  std::vector<std::int64_t> indices;
  for (spatial::EntityHandle e = 1; e <= mesh.n_elements(); ++e) {
    if (!dof_map.owns_element_for_assembly(e)) continue;
    dof_map.dof_indices(e, indices, variable);
    const auto& connectivity = mesh.element_connectivity(e);
    const auto& positions = mesh.vertex_positions();
    std::vector<Point> element_vertices;
    element_vertices.reserve(connectivity.size());
    for (const auto v : connectivity) element_vertices.push_back(positions.at(v - 1));
    const GeometryMap gmap(ReferenceTopology(mesh.element_kind(e)), element_vertices);
    for (std::size_t k = 0; k < indices.size() && k < interpolation_points.size(); ++k) {
      const auto local = static_cast<std::size_t>(dof_map.local_index_of_global(indices[k]));
      out[local] = gmap.map(interpolation_points[k]);
    }
  }
}

BoundaryConditionManager::BoundaryConditionManager(const spatial::Mesh& mesh, const spatial::Domain& domain)
    : mesh_(&mesh), domain_(&domain) {}

/// `lo_`/`tolerance_` are resolved here, not in the constructor: a
/// multi-rank mesh's own LOCAL vertices (`measured_lower_corner`) cover
/// only this rank's own partition slab, whose minimum coordinate is
/// NOT the box's own global lower corner on any rank but the one
/// owning the slab that happens to touch it -- a plain per-rank
/// `measured_lower_corner` would classify every other rank's own
/// boundary against the WRONG origin. The GLOBAL lower corner is the
/// componentwise minimum of every rank's own local minimum, through
/// `reducer->max` on the negated coordinate (`-max(-x) == min(x)`
/// exactly, since negation is exact and `max` is exact for a finite
/// comparison) -- `Reducer` (comm.hpp) has no `min` of its own, and
/// needs none for this.
void BoundaryConditionManager::resolve_lower_corner_and_tolerance(const linalg::Reducer& reducer) {
  const Point local_lo = measured_lower_corner(*mesh_);
  lo_.x = -reducer.max(-local_lo.x);
  lo_.y = -reducer.max(-local_lo.y);
  lo_.z = -reducer.max(-local_lo.z);

  // The distance within which a coordinate counts as lying on a face. With
  // u the unit roundoff, lo and L the lower corner and length of one axis
  // and M = max(|lo|, |lo + L|): generate_box places the upper face at
  // fl(lo + fl(hi - lo)) and the face is looked for at fl(lo + L). When
  // hi is lo + L to within one rounding, |fl(hi - lo) - L| <= u (M + L),
  // and each of the two sums rounds by at most u M, so the two coordinates
  // differ by at most u (3 M + L) <= 4 u max(M, L) = 2 eps max(M, L). The
  // largest such value over the axes is used. It scales with the
  // coordinates, not only with the lengths: a box far from the origin
  // carries rounding in proportion to its distance from it.
  double scale = 0.0;
  const std::array<double, 3> lower = {lo_.x, lo_.y, lo_.z};
  const std::array<double, 3> length = {domain_->length_x(), domain_->length_y(), domain_->length_z()};
  for (unsigned axis = 0; axis < domain_->dimension(); ++axis)
    scale = std::max({scale, std::fabs(lower[axis]), std::fabs(lower[axis] + length[axis]), std::fabs(length[axis])});
  tolerance_ = 2.0 * std::numeric_limits<double>::epsilon() * scale;
}

void BoundaryConditionManager::set(BoundaryId boundary_id, BoundaryCondition condition) {
  if (!boundary_requires_dimension(boundary_id, domain_->dimension()))
    refuse(
        "BoundaryConditionManager::set: this boundary id names an axis beyond the domain's own "
        "dimension (E-PHYSICS-BC-UNKNOWN-BOUNDARY)");
  if (condition.kind == BoundaryConditionKind::Robin && !(condition.robin_coefficient > 0.0))
    refuse(
        "BoundaryConditionManager::set: a Robin condition's own coefficient must be strictly "
        "positive for the discrete operator to stay coercive (E-PHYSICS-BC-ROBIN-COEFFICIENT)");
  if (conditions_.find(boundary_id) != conditions_.end())
    refuse(
        "BoundaryConditionManager::set: this boundary id already carries a condition; two "
        "conditions on one boundary are not supported (E-PHYSICS-BC-DUPLICATE)");
  conditions_.emplace(boundary_id, std::move(condition));
}

void BoundaryConditionManager::resolve(const DofMap& dof_map, const AlgebraicSystem& system, const Basis& basis,
                                        unsigned variable) {
  const auto reducer = system.reducer();
  resolve_lower_corner_and_tolerance(*reducer);
  const Result<void> no_conditions_local =
      conditions_.empty()
          ? Result<void>(Failure{"E-PHYSICS-BC-NO-CONDITIONS",
                                  "BoundaryConditionManager::resolve: no boundary condition was ever registered "
                                  "on this rank"})
          : Result<void>::success();
  const auto agreed_conditions =
      linalg::agree_outcome(reducer, no_conditions_local, "E-PHYSICS-BC-NO-CONDITIONS", "BoundaryConditionManager::resolve");
  if (!agreed_conditions.ok()) refuse(agreed_conditions.error().message.c_str());

  dirichlet_.clear();
  neumann_.clear();
  robin_.clear();

  std::vector<Point> dof_position;  // LOCAL-indexed: dof_physical_positions's own header comment
  dof_physical_positions(*mesh_, dof_map, variable, basis, dof_position);

  const auto& positions = mesh_->vertex_positions();

  // Ascending BoundaryId order (std::map<BoundaryId, ...>'s own key
  // order, the scoped enum's underlying integer), one slot per
  // registered boundary for the global matched-side-count reduction
  // below.
  std::vector<BoundaryId> registered_ids;
  for (const auto& [id, condition] : conditions_) {
    (void)condition;
    registered_ids.push_back(id);
  }
  std::vector<double> matched_count(registered_ids.size(), 0.0);
  const auto slot_of = [&](BoundaryId id) -> std::size_t {
    return static_cast<std::size_t>(std::find(registered_ids.begin(), registered_ids.end(), id) -
                                      registered_ids.begin());
  };

  // SIDE RESOLUTION: assembled elements only (DofMap::owns_element_for_
  // assembly), so a partition-interface side -- topologically boundary
  // in a local mesh that holds no ghost ELEMENTS, but geometrically
  // interior -- is caught by classify_position's own geometric test
  // (its corners do not all classify to one box face) and never counted
  // here. Neumann/Robin faces are resolved directly, each exactly once
  // globally since a global boundary face's owning element exists on
  // exactly one rank; Dirichlet matches only record WHICH boundary this
  // element's side belongs to, by (element, side, id) -- the per-dof
  // CONDITION is decided afterward, by the marker mechanism below, not
  // by which side a traversal visited first.
  struct DirichletSideMatch {
    spatial::EntityHandle element;
    unsigned side;
    BoundaryId id;
  };
  std::vector<DirichletSideMatch> dirichlet_matches;

  for (spatial::EntityHandle e = 1; e <= mesh_->n_elements(); ++e) {
    if (!dof_map.owns_element_for_assembly(e)) continue;
    const unsigned n_sides = mesh_->n_sides(e);
    for (unsigned side = 0; side < n_sides; ++side) {
      if (!mesh_->is_boundary_side(e, side)) continue;
      const auto side_vertices = mesh_->side_vertices(e, side);
      // Every corner of this side must classify to the SAME boundary id
      // for the side to belong to it -- an axis-aligned box mesh's own
      // face never straddles two box faces at once (classify_position's
      // own header comment), so intersecting every corner's own
      // candidate set leaves at most one id. Side identity is purely
      // geometric (the mesh's own corner vertices), independent of the
      // field basis's own order.
      std::vector<BoundaryId> common;
      for (std::size_t k = 0; k < side_vertices.size(); ++k) {
        const Point& p = positions.at(side_vertices[k] - 1);
        const auto matches = classify_position(p, lo_, domain_->length_x(), domain_->length_y(), domain_->length_z(),
                                                domain_->dimension(), tolerance_);
        if (k == 0) {
          common = matches;
        } else {
          std::vector<BoundaryId> next;
          for (const auto id : common)
            if (std::find(matches.begin(), matches.end(), id) != matches.end()) next.push_back(id);
          common = std::move(next);
        }
      }
      if (common.empty()) continue;  // an exterior side with no registered condition at all
      const auto found = conditions_.find(common.front());
      if (found == conditions_.end()) continue;
      matched_count[slot_of(common.front())] += 1.0;

      if (found->second.kind == BoundaryConditionKind::Dirichlet) {
        dirichlet_matches.push_back({e, side, common.front()});
      } else if (found->second.kind == BoundaryConditionKind::Neumann) {
        neumann_.push_back(ResolvedFace{e, side, &found->second});
      } else if (found->second.kind == BoundaryConditionKind::Robin) {
        robin_.push_back(ResolvedFace{e, side, &found->second});
      }
    }
  }

  // UNMATCHED: a global reduction, not an agreement -- every rank sums
  // the SAME per-boundary count array and reaches the identical
  // decision with no further communication (this class's own header
  // comment states why this differs from E-PHYSICS-BC-NO-CONDITIONS
  // above, which genuinely could disagree between ranks).
  if (!matched_count.empty()) reducer->sum(matched_count.data(), matched_count.size());
  for (std::size_t i = 0; i < registered_ids.size(); ++i) {
    if (matched_count[i] == 0.0)
      refuse((std::string("BoundaryConditionManager::resolve: boundary ") + boundary_id_name(registered_ids[i]) +
              " matched no side of this mesh on any rank (E-PHYSICS-BC-UNMATCHED)")
                 .c_str());
  }

  // DIRICHLET DOF VISIBILITY AND THE TIE RULE. For each Dirichlet-
  // registered boundary, a marker DistVector: each assembled element
  // adds 1.0 at the dofs of its own sides on THAT boundary (a
  // contribution to a dof owned elsewhere travels to its owner as any
  // assembled entry does); ghosts are updated once assembled, so every
  // rank that can SEE a dof -- owned or ghost -- reads its own marker
  // value with no further communication. A dof's marker is an exact
  // sum of 1.0's (no rounding to compare against), so "on this
  // boundary" is simply "marker != 0.0".
  std::vector<BoundaryId> dirichlet_ids;
  for (const auto id : registered_ids)
    if (conditions_.at(id).kind == BoundaryConditionKind::Dirichlet) dirichlet_ids.push_back(id);

  std::vector<linalg::DistVector> markers;
  markers.reserve(dirichlet_ids.size());
  for (const auto id : dirichlet_ids) {
    std::map<spatial::EntityHandle, std::vector<unsigned>> sides_on_this_boundary;
    for (const auto& m : dirichlet_matches)
      if (m.id == id) sides_on_this_boundary[m.element].push_back(m.side);

    auto marker = system.new_vector();
    const auto assembled = system.assemble_vector(
        [&](spatial::EntityHandle element, const std::vector<std::int64_t>& element_indices,
            std::vector<std::pair<std::int64_t, double>>& out) {
          const auto found_sides = sides_on_this_boundary.find(element);
          if (found_sides == sides_on_this_boundary.end()) return;
          std::vector<unsigned> local_indices;
          for (const unsigned side : found_sides->second) {
            dof_map.dofs_on_side(element, side, variable, basis, local_indices);
            for (const unsigned local_index : local_indices) out.push_back({element_indices.at(local_index), 1.0});
          }
        },
        marker);
    // The assembly and the ghost update are collective. A failure of
    // either on one rank is agreed before any rank refuses, so no rank is
    // left waiting in the next collective call.
    const std::string where = std::string("BoundaryConditionManager::resolve, Dirichlet marker of boundary ") +
                              boundary_id_name(id);
    if (const auto agreed = linalg::agree_outcome(reducer, assembled, "E-PHYSICS-BC-MARKER", where + ", assembly");
        !agreed.ok())
      refuse((agreed.error().message + " (E-PHYSICS-BC-MARKER)").c_str());
    const auto updated = marker.update_ghosts();
    if (const auto agreed = linalg::agree_outcome(reducer, updated, "E-PHYSICS-BC-MARKER", where + ", ghost update");
        !agreed.ok())
      refuse((agreed.error().message + " (E-PHYSICS-BC-MARKER)").c_str());
    markers.push_back(std::move(marker));
  }

  const auto& local_to_global = dof_map.local_to_global();
  for (std::size_t local = 0; local < local_to_global.size(); ++local) {
    // The LOWEST BoundaryId whose marker is positive here -- dirichlet_ids
    // is itself ascending (built from registered_ids, which is ascending),
    // so the first match IS the minimum.
    for (std::size_t k = 0; k < dirichlet_ids.size(); ++k) {
      if (markers[k].data()[local] == 0.0) continue;
      const auto& condition = conditions_.at(dirichlet_ids[k]);
      dirichlet_.push_back(ResolvedDirichlet{local_to_global[local], static_cast<std::int64_t>(local),
                                             dof_position.at(local), &condition});
      break;
    }
  }
}

}  // namespace fuse::physics::fe
