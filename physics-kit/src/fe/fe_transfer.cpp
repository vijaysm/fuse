// SPDX-License-Identifier: BSD-3-Clause
// fuse_physics::fe FE transfer -- adapted from KARMA's karma_fem_transfer.h/.C,
// karma_transfer_map.h/.C and karma_distributed_point_locator.h/.C (fe_transfer.hpp's
// own header comment states what is and is not a literal port).

#include "fuse_physics/fe/fe_transfer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <utility>

#include "fuse/base/bytes.hpp"
#include "fuse_physics/fe/fe_base.hpp"
#include "fuse_physics/fe/generic_operators.hpp"
#include "fuse_physics/fe/geometry_map.hpp"

namespace fuse::physics::fe {

namespace {

constexpr double kRowCoverageTolerance = 1.0e-12;
// The largest integer a double represents exactly -- the same bound
// nodal_remap_distributed.hpp's own gid_fits_double names for a global id
// encoded as a double over an MPI collective.
constexpr double kMaxExactDoubleInteger = 9007199254740992.0;  // 2^53

bool gid_fits_double(std::int64_t gid) {
  return gid >= 0 && static_cast<double>(gid) <= kMaxExactDoubleInteger;
}

/// This file's own single-variable, scalar-only scope (fe_transfer.hpp's
/// header): the GLOBAL dof indices of `element`'s `variable`, translated to
/// LOCAL (owned-then-ghost) indices through `dof_map`.
Result<std::vector<std::int64_t>> local_dof_indices(const DofMap& dof_map, spatial::EntityHandle element,
                                                     unsigned variable) {
  std::vector<std::int64_t> global;
  dof_map.dof_indices(element, global, variable);
  std::vector<std::int64_t> local(global.size());
  for (std::size_t i = 0; i < global.size(); ++i) {
    local[i] = dof_map.local_index_of_global(global[i]);
  }
  return local;
}

Result<void> check_scalar_variable(const DofMap& dof_map, unsigned variable, const char* role) {
  if (dof_map.variable(variable).components != 1) {
    return Failure{"E-PHYSICS-TRANSFER-COMPONENTS",
                   std::string("fe_transfer: the ") + role + " variable has " +
                       std::to_string(dof_map.variable(variable).components) +
                       " components; this port's own FE transfer builders are scoped to "
                       "components == 1 (fe_transfer.hpp's own header, \"SCOPE\")"};
  }
  return Result<void>::success();
}

}  // namespace

Result<FEFieldSource> make_fe_field_source(const spatial::Mesh& mesh, const DofMap& dof_map, unsigned variable,
                                            const BasisRegistry& registry) {
  if (mesh.n_elements() == 0) {
    return Failure{"E-PHYSICS-TRANSFER-EMPTY-MESH",
                   "make_fe_field_source: the mesh has no elements to read a representative "
                   "GeometryVariant from"};
  }
  const auto scalar = check_scalar_variable(dof_map, variable, "field");
  if (!scalar.ok()) return scalar.error();

  const GeometryVariant element_kind = mesh.element_kind(1);
  const Variable& v = dof_map.variable(variable);
  const BasisKey key{cell_family(element_kind), v.family, v.order, v.continuity};
  if (!registry.supports(key)) {
    return Failure{"E-PHYSICS-TRANSFER-BASIS",
                   "make_fe_field_source: the BasisRegistry has no factory for this variable's own "
                   "(cell, family, order, continuity) key"};
  }
  // FEFieldSource has no default constructor (its own Basis member has
  // none, basis.hpp), so every field is set in one aggregate-init
  // expression rather than default-constructed then assigned.
  FEFieldSource source{&mesh, &dof_map, variable, registry.create(key), element_kind};
  return source;
}

// ---------------------------------------------------------------------------
// Consistent (pointwise sampling)
// ---------------------------------------------------------------------------

Result<RemapWeights> build_fe_consistent_transfer_weights(const FEFieldSource& source,
                                                           std::span<const Point> target_points,
                                                           const PointLocatorOptions& locator_options,
                                                           TransferCoveragePolicy policy) {
  const auto scalar = check_scalar_variable(*source.dof_map, source.variable, "source");
  if (!scalar.ok()) return scalar.error();

  const PointLocator locator = make_mesh_point_locator(*source.mesh, locator_options);
  const std::vector<LocatedPoint> located = locator.locate(target_points);

  RemapWeights w;
  w.n_rows = target_points.size();
  w.n_cols = static_cast<std::size_t>(source.dof_map->n_visible_dofs());
  w.order = static_cast<int>(source.basis.key().order) + 1;
  w.col_defect_is_measure_weighted = false;  // a dof has no measure -- consistent_interp.hpp's own caveat

  std::vector<double> phi(source.basis.size());
  double min_weight = 0.0;
  bool any_weight = false;
  std::size_t uncovered_rows = 0;

  for (std::size_t j = 0; j < located.size(); ++j) {
    const LocatedPoint& lp = located[j];
    if (lp.status != PointLocationStatus::Located) {
      ++uncovered_rows;
      if (policy == TransferCoveragePolicy::Refuse) {
        return Failure{"E-PHYSICS-TRANSFER-UNCOVERED",
                       "build_fe_consistent_transfer_weights: target point " + std::to_string(j) +
                           " is not inside any source element (policy Refuse)"};
      }
      continue;  // policy == Zero: emit no triplets for this row
    }
    source.basis.evaluate_values(lp.reference_point, phi);
    const auto local = local_dof_indices(*source.dof_map, static_cast<spatial::EntityHandle>(lp.element_id),
                                         source.variable);
    if (!local.ok()) return local.error();
    double row_sum = 0.0;
    for (std::size_t k = 0; k < phi.size(); ++k) {
      w.row.push_back(static_cast<std::int32_t>(j));
      w.col.push_back(static_cast<std::int32_t>(local.value()[k]));
      w.val.push_back(phi[k]);
      row_sum += phi[k];
      min_weight = any_weight ? std::min(min_weight, phi[k]) : phi[k];
      any_weight = true;
    }
    w.max_row_defect = std::max(w.max_row_defect, std::abs(row_sum - 1.0));
  }
  if (uncovered_rows > 0 && policy == TransferCoveragePolicy::Zero) {
    w.max_row_defect = std::max(w.max_row_defect, 1.0);
  }
  w.min_weight = min_weight;
  w.min_tgt_coverage = target_points.empty() ? 1.0 : 1.0 - static_cast<double>(uncovered_rows) /
                                                           static_cast<double>(target_points.size());
  w.monotone = (min_weight >= -1.0e-12) && (w.max_row_defect <= 1.0e-10);
  return w;
}

// ---------------------------------------------------------------------------
// Conservative (row-lumped Galerkin projection)
// ---------------------------------------------------------------------------

Result<RemapWeights> build_fe_conservative_transfer_weights(const FEFieldSource& source, const FEFieldSource& target,
                                                            int quadrature_degree,
                                                            const PointLocatorOptions& locator_options) {
  const auto src_scalar = check_scalar_variable(*source.dof_map, source.variable, "source");
  if (!src_scalar.ok()) return src_scalar.error();
  const auto tgt_scalar = check_scalar_variable(*target.dof_map, target.variable, "target");
  if (!tgt_scalar.ok()) return tgt_scalar.error();

  const PointLocator source_locator = make_mesh_point_locator(*source.mesh, locator_options);

  // (row, col) -> accumulated value, row-ascending-then-col-ascending by
  // construction of std::map's own key order -- the order RemapWeights'
  // own header asks triplets to be in.
  std::map<std::pair<std::int64_t, std::int64_t>, double> accumulated;
  std::size_t n_quadrature_total = 0;
  std::size_t n_quadrature_located = 0;

  FEBase target_fe(*target.mesh, target.element_kind, target.basis, quadrature_degree);
  std::vector<double> phi_src(source.basis.size());

  for (spatial::EntityHandle element = 1; element <= target.mesh->n_elements(); ++element) {
    target_fe.reinit(element);
    const auto target_local = local_dof_indices(*target.dof_map, element, target.variable);
    if (!target_local.ok()) return target_local.error();
    const auto& phi_tgt = target_fe.get_phi();
    const auto& jxw = target_fe.get_JxW();
    const auto& xyz = target_fe.get_xyz();
    const std::size_t n_tgt_basis = phi_tgt.size();

    for (std::size_t q = 0; q < target_fe.n_quadrature_points(); ++q) {
      ++n_quadrature_total;
      const LocatedPoint lp = source_locator.locate(xyz[q]);
      if (lp.status != PointLocationStatus::Located) continue;  // graceful partial coverage
      ++n_quadrature_located;
      source.basis.evaluate_values(lp.reference_point, phi_src);
      const auto source_local =
          local_dof_indices(*source.dof_map, static_cast<spatial::EntityHandle>(lp.element_id), source.variable);
      if (!source_local.ok()) return source_local.error();
      const double weight = jxw[q];
      for (std::size_t i = 0; i < n_tgt_basis; ++i) {
        const double weighted_phi_i = weight * phi_tgt[i][q];
        if (weighted_phi_i == 0.0) continue;
        const std::int64_t row = target_local.value()[i];
        for (std::size_t k = 0; k < phi_src.size(); ++k) {
          accumulated[{row, source_local.value()[k]}] += weighted_phi_i * phi_src[k];
        }
      }
    }
  }

  // Row-lumped mass: the achieved row sum, BEFORE normalisation -- see
  // fe_transfer.hpp's own header for why this is exactly the target basis
  // function's own integral over the covered part of its support.
  std::map<std::int64_t, double> lumped_mass;
  for (const auto& [key, value] : accumulated) lumped_mass[key.first] += value;

  RemapWeights w;
  w.n_rows = static_cast<std::size_t>(target.dof_map->n_visible_dofs());
  w.n_cols = static_cast<std::size_t>(source.dof_map->n_visible_dofs());
  w.order = static_cast<int>(std::min(source.basis.key().order, target.basis.key().order)) + 1;
  w.col_defect_is_measure_weighted = false;  // a dof has no measure -- same caveat as the consistent variant

  double min_weight = 0.0;
  bool any_weight = false;
  std::size_t uncovered_rows = 0;

  for (const auto& [row, mass] : lumped_mass) {
    if (std::abs(mass) <= kRowCoverageTolerance) {
      ++uncovered_rows;
      continue;
    }
    double row_sum = 0.0;
    const auto lo = accumulated.lower_bound({row, std::numeric_limits<std::int64_t>::min()});
    const auto hi = accumulated.upper_bound({row, std::numeric_limits<std::int64_t>::max()});
    for (auto it = lo; it != hi; ++it) {
      const double val = it->second / mass;
      w.row.push_back(static_cast<std::int32_t>(it->first.first));
      w.col.push_back(static_cast<std::int32_t>(it->first.second));
      w.val.push_back(val);
      row_sum += val;
      min_weight = any_weight ? std::min(min_weight, val) : val;
      any_weight = true;
    }
    w.max_row_defect = std::max(w.max_row_defect, std::abs(row_sum - 1.0));
  }
  if (uncovered_rows > 0) w.max_row_defect = std::max(w.max_row_defect, 1.0);
  w.min_weight = min_weight;
  w.min_tgt_coverage =
      n_quadrature_total == 0 ? 1.0 : static_cast<double>(n_quadrature_located) / static_cast<double>(n_quadrature_total);
  w.monotone = (min_weight >= -1.0e-12) && (w.max_row_defect <= 1.0e-10);
  return w;
}

// ---------------------------------------------------------------------------
// Distributed
// ---------------------------------------------------------------------------

namespace detail {

/// `fuse::linalg::Reducer::allgather` is FIXED-size only; this pads every
/// rank's own buffer to the global max width (derived LOCALLY, with no
/// extra collective, from the per-rank counts the first allgather already
/// synchronised identically on every rank) and returns each rank's own
/// slice trimmed back to its true length -- see fe_transfer.hpp's own
/// "DISTRIBUTED" header section.
std::vector<std::vector<double>> allgather_varlen(std::span<const double> local,
                                                   const ParallelEnvironment& environment) {
  const auto& reducer = environment.reducer;
  const int n_ranks = reducer->size();
  std::vector<double> counts(static_cast<std::size_t>(n_ranks), 0.0);
  {
    const double send = static_cast<double>(local.size());
    reducer->allgather(&send, 1, counts.data());
  }
  double max_count = 0.0;
  for (double c : counts) max_count = std::max(max_count, c);
  const auto width = std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(max_count)));

  std::vector<double> send(width, 0.0);
  for (std::size_t i = 0; i < local.size(); ++i) send[i] = local[i];
  std::vector<double> recv(width * static_cast<std::size_t>(n_ranks), 0.0);
  reducer->allgather(send.data(), width, recv.data());

  std::vector<std::vector<double>> out(static_cast<std::size_t>(n_ranks));
  for (int r = 0; r < n_ranks; ++r) {
    const auto count_r = static_cast<std::size_t>(std::llround(counts[static_cast<std::size_t>(r)]));
    const auto base = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * width);
    out[static_cast<std::size_t>(r)].assign(recv.begin() + base, recv.begin() + base + static_cast<std::ptrdiff_t>(count_r));
  }
  return out;
}

}  // namespace detail

Result<SourceFieldReplica> gather_source_field_replica(const FEFieldSource& source,
                                                        const ParallelEnvironment& environment) {
  const auto scalar = check_scalar_variable(*source.dof_map, source.variable, "source");
  if (!scalar.ok()) return scalar.error();

  std::vector<double> flat;
  std::array<Point, 27> coord_buffer{};
  for (spatial::EntityHandle element = 1; element <= source.mesh->n_elements(); ++element) {
    if (!source.dof_map->owns_element_for_assembly(element)) continue;
    const std::size_t n_nodes = source.mesh->element_coordinates(element, coord_buffer);
    std::vector<std::int64_t> global_dofs;
    {
      std::vector<std::int64_t> raw;
      source.dof_map->dof_indices(element, raw, source.variable);
      global_dofs = raw;
    }
    for (std::int64_t g : global_dofs) {
      if (!gid_fits_double(g)) {
        return Failure{"E-PHYSICS-TRANSFER-GID-RANGE",
                       "gather_source_field_replica: a global dof id exceeds a double's exact integer range"};
      }
    }
    flat.push_back(static_cast<double>(static_cast<int>(source.mesh->element_kind(element))));
    flat.push_back(static_cast<double>(n_nodes));
    for (std::size_t i = 0; i < n_nodes; ++i) {
      flat.push_back(coord_buffer[i].x);
      flat.push_back(coord_buffer[i].y);
      flat.push_back(coord_buffer[i].z);
    }
    flat.push_back(static_cast<double>(global_dofs.size()));
    for (std::int64_t g : global_dofs) flat.push_back(static_cast<double>(g));
  }

  const std::vector<std::vector<double>> by_rank = detail::allgather_varlen(flat, environment);

  SourceFieldReplica replica;
  replica.basis_key = source.basis.key();
  replica.global_dof_count = source.dof_map->n_dofs();
  for (const std::vector<double>& buffer : by_rank) {
    std::size_t pos = 0;
    while (pos < buffer.size()) {
      ReplicatedElement elem;
      elem.variant = static_cast<GeometryVariant>(static_cast<int>(std::llround(buffer[pos++])));
      const auto n_nodes = static_cast<std::size_t>(std::llround(buffer[pos++]));
      elem.nodes.resize(n_nodes);
      for (std::size_t i = 0; i < n_nodes; ++i) {
        elem.nodes[i] = Point(buffer[pos], buffer[pos + 1], buffer[pos + 2]);
        pos += 3;
      }
      const auto n_dofs = static_cast<std::size_t>(std::llround(buffer[pos++]));
      elem.global_dofs.resize(n_dofs);
      for (std::size_t i = 0; i < n_dofs; ++i) elem.global_dofs[i] = static_cast<std::int64_t>(std::llround(buffer[pos++]));
      replica.elements.push_back(std::move(elem));
    }
  }
  return replica;
}

Result<std::vector<double>> gather_global_dof_values(const DofMap& dof_map, std::span<const double> local_owned_values,
                                                      const ParallelEnvironment& environment) {
  if (static_cast<std::int64_t>(local_owned_values.size()) != dof_map.n_local_dofs()) {
    return Failure{"E-PHYSICS-TRANSFER-SHAPE",
                   "gather_global_dof_values: expected " + std::to_string(dof_map.n_local_dofs()) +
                       " owned values, got " + std::to_string(local_owned_values.size())};
  }
  const std::vector<std::vector<double>> by_rank = detail::allgather_varlen(local_owned_values, environment);
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(dof_map.n_dofs()));
  for (const std::vector<double>& block : by_rank) out.insert(out.end(), block.begin(), block.end());
  if (static_cast<std::int64_t>(out.size()) != dof_map.n_dofs()) {
    return Failure{"E-PHYSICS-TRANSFER-GATHER",
                   "gather_global_dof_values: gathered " + std::to_string(out.size()) + " values, expected " +
                       std::to_string(dof_map.n_dofs()) + " (the global dof count) -- ranks disagree on their own "
                       "owned count or ordering"};
  }
  return out;
}

namespace {

PointLocator make_replica_point_locator(const SourceFieldReplica& replica, const PointLocatorOptions& options) {
  PointLocator locator(options);
  for (std::size_t i = 0; i < replica.elements.size(); ++i) {
    locator.add_element(i, replica.elements[i].variant, replica.elements[i].nodes);
  }
  return locator;
}

Basis replica_basis(const SourceFieldReplica& replica, const BasisRegistry& registry) {
  return registry.create(replica.basis_key);
}

}  // namespace

namespace detail {

/// The accumulation step `build_fe_conservative_transfer_weights_distributed`
/// and the Galerkin-projection distributed builder both need: the RAW
/// (un-normalised) mixed-mass triplets `P_ik = sum_q phi_i^tgt(x_q) * JxW_q
/// * phi_k^src(xi(x_q))` (fe_transfer.hpp's own header), keyed by GLOBAL
/// (target dof, source dof) ids and summed over EVERY rank's own
/// contribution (the same padded-allgather `gather_source_field_replica`
/// already uses) -- extracted here so the row-lumped NORMALISATION (that
/// function's own, unchanged below) and the Galerkin operator's own use of
/// the raw matrix (no normalisation at all) share one accumulation loop
/// rather than two copies of it.
struct MixedMassAccumulation {
  std::map<std::pair<std::int64_t, std::int64_t>, double> entries;
  std::size_t n_quadrature_total = 0;    // THIS rank's own owned-element quadrature points
  std::size_t n_quadrature_located = 0;  // ... of which this rank's own locator resolved
};

Result<MixedMassAccumulation> accumulate_mixed_mass_triplets(const SourceFieldReplica& source_replica,
                                                              const FEFieldSource& target, int quadrature_degree,
                                                              const ParallelEnvironment& environment,
                                                              const PointLocatorOptions& locator_options) {
  BasisRegistry registry;
  const Basis source_basis = replica_basis(source_replica, registry);
  const PointLocator source_locator = make_replica_point_locator(source_replica, locator_options);

  FEBase target_fe(*target.mesh, target.element_kind, target.basis, quadrature_degree);
  std::vector<double> phi_src(source_basis.size());
  std::vector<double> local_triplets;  // (row_global, col_global, value) flattened
  MixedMassAccumulation result;

  for (spatial::EntityHandle element = 1; element <= target.mesh->n_elements(); ++element) {
    if (!target.dof_map->owns_element_for_assembly(element)) continue;
    target_fe.reinit(element);
    std::vector<std::int64_t> target_global;
    target.dof_map->dof_indices(element, target_global, target.variable);
    const auto& phi_tgt = target_fe.get_phi();
    const auto& jxw = target_fe.get_JxW();
    const auto& xyz = target_fe.get_xyz();

    for (std::size_t q = 0; q < target_fe.n_quadrature_points(); ++q) {
      ++result.n_quadrature_total;
      const LocatedPoint lp = source_locator.locate(xyz[q]);
      if (lp.status != PointLocationStatus::Located) continue;
      ++result.n_quadrature_located;
      source_basis.evaluate_values(lp.reference_point, phi_src);
      const ReplicatedElement& elem = source_replica.elements.at(lp.element_id);
      const double weight = jxw[q];
      for (std::size_t i = 0; i < phi_tgt.size(); ++i) {
        const double weighted_phi_i = weight * phi_tgt[i][q];
        if (weighted_phi_i == 0.0) continue;
        if (!gid_fits_double(target_global[i])) {
          return Failure{"E-PHYSICS-TRANSFER-GID-RANGE",
                         "accumulate_mixed_mass_triplets: a target global dof id exceeds a double's "
                         "exact integer range"};
        }
        for (std::size_t k = 0; k < phi_src.size(); ++k) {
          local_triplets.push_back(static_cast<double>(target_global[i]));
          local_triplets.push_back(static_cast<double>(elem.global_dofs[k]));
          local_triplets.push_back(weighted_phi_i * phi_src[k]);
        }
      }
    }
  }

  const std::vector<std::vector<double>> by_rank = allgather_varlen(local_triplets, environment);
  for (const std::vector<double>& block : by_rank) {
    for (std::size_t i = 0; i + 3 <= block.size(); i += 3) {
      const auto row = static_cast<std::int64_t>(std::llround(block[i]));
      const auto col = static_cast<std::int64_t>(std::llround(block[i + 1]));
      result.entries[{row, col}] += block[i + 2];
    }
  }
  return result;
}

}  // namespace detail

Result<RemapWeights> build_fe_consistent_transfer_weights_distributed(const SourceFieldReplica& replica,
                                                                      std::span<const Point> owned_target_points,
                                                                      const PointLocatorOptions& locator_options,
                                                                      TransferCoveragePolicy policy) {
  BasisRegistry registry;
  const Basis basis = replica_basis(replica, registry);
  const PointLocator locator = make_replica_point_locator(replica, locator_options);
  const std::vector<LocatedPoint> located = locator.locate(owned_target_points);

  RemapWeights w;
  w.n_rows = owned_target_points.size();
  w.n_cols = static_cast<std::size_t>(replica.global_dof_count);
  w.order = static_cast<int>(replica.basis_key.order) + 1;
  w.col_defect_is_measure_weighted = false;

  std::vector<double> phi(basis.size());
  double min_weight = 0.0;
  bool any_weight = false;
  std::size_t uncovered_rows = 0;

  for (std::size_t j = 0; j < located.size(); ++j) {
    const LocatedPoint& lp = located[j];
    if (lp.status != PointLocationStatus::Located) {
      ++uncovered_rows;
      if (policy == TransferCoveragePolicy::Refuse) {
        return Failure{"E-PHYSICS-TRANSFER-UNCOVERED",
                       "build_fe_consistent_transfer_weights_distributed: owned target point " +
                           std::to_string(j) + " is not inside any replicated source element"};
      }
      continue;
    }
    basis.evaluate_values(lp.reference_point, phi);
    const ReplicatedElement& elem = replica.elements.at(lp.element_id);
    double row_sum = 0.0;
    for (std::size_t k = 0; k < phi.size(); ++k) {
      w.row.push_back(static_cast<std::int32_t>(j));
      w.col.push_back(static_cast<std::int32_t>(elem.global_dofs[k]));
      w.val.push_back(phi[k]);
      row_sum += phi[k];
      min_weight = any_weight ? std::min(min_weight, phi[k]) : phi[k];
      any_weight = true;
    }
    w.max_row_defect = std::max(w.max_row_defect, std::abs(row_sum - 1.0));
  }
  if (uncovered_rows > 0 && policy == TransferCoveragePolicy::Zero) w.max_row_defect = std::max(w.max_row_defect, 1.0);
  w.min_weight = min_weight;
  w.min_tgt_coverage = owned_target_points.empty()
                           ? 1.0
                           : 1.0 - static_cast<double>(uncovered_rows) / static_cast<double>(owned_target_points.size());
  w.monotone = (min_weight >= -1.0e-12) && (w.max_row_defect <= 1.0e-10);
  return w;
}

Result<RemapWeights> build_fe_conservative_transfer_weights_distributed(const SourceFieldReplica& source_replica,
                                                                        const FEFieldSource& target,
                                                                        int quadrature_degree,
                                                                        const ParallelEnvironment& environment,
                                                                        const PointLocatorOptions& locator_options) {
  const auto tgt_scalar = check_scalar_variable(*target.dof_map, target.variable, "target");
  if (!tgt_scalar.ok()) return tgt_scalar.error();

  const auto accumulation =
      detail::accumulate_mixed_mass_triplets(source_replica, target, quadrature_degree, environment, locator_options);
  if (!accumulation.ok()) return accumulation.error();
  const auto& accumulated = accumulation.value().entries;
  const std::size_t n_quadrature_total = accumulation.value().n_quadrature_total;
  const std::size_t n_quadrature_located = accumulation.value().n_quadrature_located;

  std::map<std::int64_t, double> lumped_mass;
  for (const auto& [key, value] : accumulated) lumped_mass[key.first] += value;

  const std::int64_t first_owned = target.dof_map->first_owned_dof();
  const std::int64_t end_owned = target.dof_map->end_owned_dof();

  RemapWeights w;
  w.n_rows = static_cast<std::size_t>(target.dof_map->n_local_dofs());
  w.n_cols = static_cast<std::size_t>(source_replica.global_dof_count);
  w.order = static_cast<int>(std::min(source_replica.basis_key.order, target.basis.key().order)) + 1;
  w.col_defect_is_measure_weighted = false;

  double min_weight = 0.0;
  bool any_weight = false;
  std::size_t uncovered_rows = 0;

  for (std::int64_t row = first_owned; row < end_owned; ++row) {
    const auto it_mass = lumped_mass.find(row);
    if (it_mass == lumped_mass.end() || std::abs(it_mass->second) <= kRowCoverageTolerance) {
      ++uncovered_rows;
      continue;
    }
    const double mass = it_mass->second;
    double row_sum = 0.0;
    const auto lo = accumulated.lower_bound({row, std::numeric_limits<std::int64_t>::min()});
    const auto hi = accumulated.upper_bound({row, std::numeric_limits<std::int64_t>::max()});
    for (auto it = lo; it != hi; ++it) {
      const double val = it->second / mass;
      w.row.push_back(static_cast<std::int32_t>(row - first_owned));
      w.col.push_back(static_cast<std::int32_t>(it->first.second));
      w.val.push_back(val);
      row_sum += val;
      min_weight = any_weight ? std::min(min_weight, val) : val;
      any_weight = true;
    }
    w.max_row_defect = std::max(w.max_row_defect, std::abs(row_sum - 1.0));
  }
  if (uncovered_rows > 0) w.max_row_defect = std::max(w.max_row_defect, 1.0);
  w.min_weight = min_weight;
  w.min_tgt_coverage =
      n_quadrature_total == 0 ? 1.0 : static_cast<double>(n_quadrature_located) / static_cast<double>(n_quadrature_total);
  w.monotone = (min_weight >= -1.0e-12) && (w.max_row_defect <= 1.0e-10);
  return w;
}

// ---------------------------------------------------------------------------
// Galerkin projection (project_cg)
// ---------------------------------------------------------------------------

GalerkinProjectionOperator::GalerkinProjectionOperator(RemapWeights mixed_mass, linalg::DistSparseMatrix target_mass,
                                                       AlgebraicSystem target_system,
                                                       linalg::JacobiPreconditioner jacobi, double coverage_fraction,
                                                       linalg::PcgOptions pcg_options)
    : mixed_mass_(std::move(mixed_mass)),
      mixed_mass_operator_(mixed_mass_),
      target_mass_(std::move(target_mass)),
      jacobi_(std::move(jacobi)),
      target_system_(std::move(target_system)),
      pcg_options_(pcg_options),
      coverage_fraction_(coverage_fraction) {}

std::size_t GalerkinProjectionOperator::rows() const noexcept { return mixed_mass_operator_.rows(); }
std::size_t GalerkinProjectionOperator::cols() const noexcept { return mixed_mass_operator_.cols(); }

OperatorClaims GalerkinProjectionOperator::claims() const noexcept {
  OperatorClaims c;
  c.rank_local = false;
  c.monotone = false;
  const bool fully_covered = coverage_fraction_ >= (1.0 - 1.0e-9);
  c.preserves_constants = fully_covered;
  c.conservative = fully_covered;
  return c;
}

Result<void> GalerkinProjectionOperator::apply(std::span<const double> x, std::span<double> y,
                                               int components) const {
  if (components != 1) {
    return Failure{"E-PHYSICS-TRANSFER-COMPONENTS",
                   "GalerkinProjectionOperator::apply: this port's own Galerkin projection builders are "
                   "scoped to components == 1 (fe_transfer.hpp's own header, \"SCOPE\")"};
  }
  const std::size_t n = rows();
  if (y.size() != n) {
    return Failure{"E-PHYSICS-TRANSFER-SHAPE",
                   "GalerkinProjectionOperator::apply: y has " + std::to_string(y.size()) + " entries, expected " +
                       std::to_string(n)};
  }

  linalg::DistVector rhs = target_system_.new_vector_for(target_mass_);
  {
    std::vector<double> rhs_owned(rhs.owned_size());
    const Result<void> mm = mixed_mass_operator_.apply(x, rhs_owned, 1);
    if (!mm.ok()) return mm.error();
    std::copy(rhs_owned.begin(), rhs_owned.end(), rhs.data());
  }

  linalg::DistVector solution = target_system_.new_vector_for(target_mass_);
  solution.set_zero();
  const auto report = linalg::pcg(target_mass_, jacobi_, solution, rhs, pcg_options_);
  if (!report.ok()) {
    return Failure{"E-PHYSICS-TRANSFER-PCG-NOT-CONVERGED",
                   "GalerkinProjectionOperator::apply: the target mass solve did not converge: " +
                       report.error().message};
  }
  last_solve_.iterations = report.value().iterations;
  last_solve_.residual_norm = report.value().residual_norm;
  last_solve_.converged = report.value().converged;

  std::copy(solution.data(), solution.data() + static_cast<std::ptrdiff_t>(n), y.begin());
  return Result<void>::success();
}

Result<void> GalerkinProjectionOperator::apply_transpose(std::span<const double> y, std::span<double> x,
                                                         int components) const {
  if (components != 1) {
    return Failure{"E-PHYSICS-TRANSFER-COMPONENTS",
                   "GalerkinProjectionOperator::apply_transpose: this port's own Galerkin projection builders "
                   "are scoped to components == 1 (fe_transfer.hpp's own header, \"SCOPE\")"};
  }
  const std::size_t n = rows();
  if (y.size() != n) {
    return Failure{"E-PHYSICS-TRANSFER-SHAPE",
                   "GalerkinProjectionOperator::apply_transpose: y has " + std::to_string(y.size()) +
                       " entries, expected " + std::to_string(n)};
  }

  linalg::DistVector rhs = target_system_.new_vector_for(target_mass_);
  std::copy(y.begin(), y.end(), rhs.data());  // owned block first -- y IS the owned block (dist_vector.hpp)

  linalg::DistVector solution = target_system_.new_vector_for(target_mass_);
  solution.set_zero();
  const auto report = linalg::pcg(target_mass_, jacobi_, solution, rhs, pcg_options_);
  if (!report.ok()) {
    return Failure{"E-PHYSICS-TRANSFER-PCG-NOT-CONVERGED",
                   "GalerkinProjectionOperator::apply_transpose: the target mass solve did not converge: " +
                       report.error().message};
  }
  last_solve_.iterations = report.value().iterations;
  last_solve_.residual_norm = report.value().residual_norm;
  last_solve_.converged = report.value().converged;

  std::vector<double> z(solution.data(), solution.data() + static_cast<std::ptrdiff_t>(n));
  return mixed_mass_operator_.apply_transpose(z, x, 1);
}

Result<void> GalerkinProjectionOperator::row_sums(std::span<double> out) const {
  std::vector<double> ones(cols(), 1.0);
  return apply(ones, out, 1);
}

Result<void> GalerkinProjectionOperator::col_sums(std::span<double> out) const {
  std::vector<double> ones(rows(), 1.0);
  return apply_transpose(ones, out, 1);
}

std::uint64_t GalerkinProjectionOperator::signature() const {
  // Over the mixed-mass operator's own signature, the target mass matrix's
  // global shape and the solve tolerance -- NOT over the PCG iteration
  // count or residual of any past solve (those are measurements ABOUT a
  // call, not properties of what this operator computes, the same
  // exclusion `WeightsOperator::signature()`'s own header states for its
  // audit fields).
  std::vector<std::byte> out;
  bytes::put_integer(out, mixed_mass_operator_.signature(), 8);
  bytes::put_integer(out, static_cast<std::uint64_t>(target_mass_.global_rows()), 8);
  bytes::put_integer(out, std::bit_cast<std::uint64_t>(pcg_options_.rel_tol), 8);
  return bytes::fnv1a(out);
}

Result<std::unique_ptr<GalerkinProjectionOperator>> build_fe_galerkin_projection_operator_distributed(
    const SourceFieldReplica& source_replica, const FEFieldSource& target, int quadrature_degree,
    const ParallelEnvironment& environment, const linalg::PcgOptions& pcg_options,
    const PointLocatorOptions& locator_options) {
  const auto tgt_scalar = check_scalar_variable(*target.dof_map, target.variable, "target");
  if (!tgt_scalar.ok()) return tgt_scalar.error();

  const auto accumulation =
      detail::accumulate_mixed_mass_triplets(source_replica, target, quadrature_degree, environment, locator_options);
  if (!accumulation.ok()) return accumulation.error();
  const auto& accumulated = accumulation.value().entries;

  const std::int64_t first_owned = target.dof_map->first_owned_dof();
  const std::int64_t end_owned = target.dof_map->end_owned_dof();

  // The RAW mixed-mass matrix M_ts, this rank's own owned target rows,
  // NOT row-normalised (unlike build_fe_conservative_transfer_weights_
  // distributed's own use of the same accumulation): a RemapWeights is
  // reused here purely as a (row, col, val) triplet container that
  // WeightsOperator already knows how to apply/transpose, not as a claim
  // that this matrix is itself a remap -- col_defect_is_measure_weighted,
  // order and the coverage/defect audit fields below are therefore left
  // at RemapWeights' own defaults except min_weight, which costs nothing
  // extra to fill in from the same loop.
  RemapWeights mixed_mass;
  mixed_mass.n_rows = static_cast<std::size_t>(target.dof_map->n_local_dofs());
  mixed_mass.n_cols = static_cast<std::size_t>(source_replica.global_dof_count);
  mixed_mass.order = static_cast<int>(std::min(source_replica.basis_key.order, target.basis.key().order)) + 1;
  mixed_mass.col_defect_is_measure_weighted = false;

  double min_weight = 0.0;
  bool any_weight = false;
  std::size_t covered_rows = 0;

  for (const auto& [key, value] : accumulated) {
    const auto& [row, col] = key;
    if (row < first_owned || row >= end_owned) continue;  // another rank's own owned row
    mixed_mass.row.push_back(static_cast<std::int32_t>(row - first_owned));
    mixed_mass.col.push_back(static_cast<std::int32_t>(col));
    mixed_mass.val.push_back(value);
    min_weight = any_weight ? std::min(min_weight, value) : value;
    any_weight = true;
  }
  for (std::int64_t row = first_owned; row < end_owned; ++row) {
    const bool has_entries = accumulated.lower_bound({row, std::numeric_limits<std::int64_t>::min()}) !=
                             accumulated.upper_bound({row, std::numeric_limits<std::int64_t>::max()});
    if (has_entries) ++covered_rows;
  }
  mixed_mass.min_weight = min_weight;
  const std::int64_t n_owned = end_owned - first_owned;
  const double coverage_fraction =
      n_owned == 0 ? 1.0 : static_cast<double>(covered_rows) / static_cast<double>(n_owned);

  AlgebraicSystem target_system(*target.mesh, *target.dof_map, environment);
  FEBase target_fe(*target.mesh, target.element_kind, target.basis, quadrature_degree);
  const auto mass_matrix = target_system.assemble_matrix(
      [&](spatial::EntityHandle element, const std::vector<std::int64_t>& indices,
          std::vector<linalg::Triplet>& out) {
        const auto local = element_mass_matrix(target_fe, element);
        const std::size_t n = indices.size();
        for (std::size_t i = 0; i < n; ++i)
          for (std::size_t j = 0; j < n; ++j) out.push_back(linalg::Triplet{indices[i], indices[j], local[i * n + j]});
      });
  if (!mass_matrix.ok()) return mass_matrix.error();

  auto jacobi = linalg::JacobiPreconditioner::from_matrix(mass_matrix.value());
  if (!jacobi.ok()) return jacobi.error();

  return std::unique_ptr<GalerkinProjectionOperator>(
      new GalerkinProjectionOperator(std::move(mixed_mass), std::move(mass_matrix).value(), std::move(target_system),
                                     std::move(jacobi).value(), coverage_fraction, pcg_options));
}

Result<std::unique_ptr<GalerkinProjectionOperator>> build_fe_galerkin_projection_operator(
    const FEFieldSource& source, const FEFieldSource& target, int quadrature_degree,
    const linalg::PcgOptions& pcg_options, const PointLocatorOptions& locator_options) {
  const ParallelEnvironment environment = make_serial_parallel_environment();
  const auto replica = gather_source_field_replica(source, environment);
  if (!replica.ok()) return replica.error();
  return build_fe_galerkin_projection_operator_distributed(replica.value(), target, quadrature_degree, environment,
                                                           pcg_options, locator_options);
}

}  // namespace fuse::physics::fe
