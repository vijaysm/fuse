// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Shared body of FeTransferEmulatedRanksTest.ConsistentTransferMatchesThe
// SerialReferenceOn2And3Ranks (fe_transfer_emulated_ranks_test.cpp, 2 and
// 3 EMULATED ranks) and PhysicsFeTransferMpi.ConsistentTransferMatchesThe
// SerialReference (physics_fe_transfer_mpi_test.cpp, a REAL communicator,
// RANKS 2 3, build-only in this environment) -- the SAME pattern
// multirank_shared_bodies.hpp already uses for DofMap/AlgebraicSystem: one
// body, two callers, so the assertions are identical regardless of which
// Reducer backs `environment`.

#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/pcg.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/fe_transfer.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"
#include "fuse_physics/geometry.hpp"
#include "fuse_physics/spatial/mesh.hpp"

#include "box_partition.hpp"
#include "emulated_ranks.hpp"
#include "fe_transfer_support.hpp"

#include "fuse/backend/weights_operator.hpp"

namespace fuse::test {

/// Wraps a bare Reducer (the emulated-rank harness's own product) into a
/// ParallelEnvironment with a REAL `make_exchanger`
/// (`emulated_ranks.hpp`'s own `emulated_exchanger_factory`), not a null
/// stub: the consistent/conservative bodies below never call it (DofMap's
/// own ghost resolution and fe_transfer.hpp's own gather functions both
/// use `environment.reducer` only), but `galerkin_partition_independence_
/// body`'s own `fe::AlgebraicSystem`/`new_vector_for` DOES -- a null
/// exchanger there fails `FUSE_ASSERT(exchanger_ != nullptr)` inside
/// `BasicDistVector`'s own constructor (dist_vector.hpp), caught by this
/// file's own first round of emulated-rank testing. `reducer` must be an
/// `EmulatedReducer` (`emulated_exchanger_factory`'s own precondition) --
/// true of every reducer `run_emulated_ranks` hands a body.
inline fuse::physics::fe::ParallelEnvironment environment_from_reducer(
    const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  fuse::physics::fe::ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = emulated_exchanger_factory(reducer);
  return environment;
}

/// Partitions the SAME global [0,1]^2 box `spec` describes as this rank's
/// own local source mesh (test/support/box_partition.hpp's own
/// build_box_slab), replicates it and the sampled `fe_transfer_support::
/// smooth_field` field (gather_source_field_replica/gather_global_dof_
/// values), builds the CONSISTENT transfer against this rank's own
/// round-robin share of `targets`, and records (global target index,
/// value) into `out_values` -- the per-rank half of the partition-
/// independence check; the test body itself compares the UNION of every
/// rank's own `out_values` against a single-rank serial reference.
inline void consistent_partition_independence_body(
    int rank, int world_size, const BoxPartitionSpec& spec, const std::vector<fuse::physics::Point>& targets,
    const fuse::physics::fe::ParallelEnvironment& environment, std::map<std::size_t, double>& out_values) {
  using fuse::physics::fe::BasisRegistry;
  using fuse::physics::fe::build_fe_consistent_transfer_weights_distributed;
  using fuse::physics::fe::DofMap;
  using fuse::physics::fe::gather_global_dof_values;
  using fuse::physics::fe::gather_source_field_replica;
  using fuse::physics::fe::make_fe_field_source;
  using fuse::physics::spatial::Mesh;
  using fuse::test::fe_transfer_support::sample_p1_owned_values;
  using fuse::test::fe_transfer_support::scalar_p1;
  using fuse::test::fe_transfer_support::smooth_field;

  const Mesh mesh = build_box_slab(rank, world_size, spec);
  BasisRegistry registry;
  const DofMap dof_map(mesh, {scalar_p1("u")}, registry, environment);
  auto source = make_fe_field_source(mesh, dof_map, 0, registry).value();

  auto replica = gather_source_field_replica(source, environment);
  if (!replica.ok()) throw std::runtime_error("gather_source_field_replica: " + replica.error().message);

  const auto owned_values = sample_p1_owned_values(mesh, dof_map, 0, smooth_field);
  auto global_values = gather_global_dof_values(dof_map, owned_values, environment);
  if (!global_values.ok()) throw std::runtime_error("gather_global_dof_values: " + global_values.error().message);

  std::vector<fuse::physics::Point> owned_points;
  std::vector<std::size_t> owned_indices;
  for (std::size_t j = 0; j < targets.size(); ++j) {
    if (static_cast<int>(j % static_cast<std::size_t>(world_size)) == rank) {
      owned_points.push_back(targets[j]);
      owned_indices.push_back(j);
    }
  }

  auto built = build_fe_consistent_transfer_weights_distributed(replica.value(), owned_points);
  if (!built.ok())
    throw std::runtime_error("build_fe_consistent_transfer_weights_distributed: " + built.error().message);
  fuse::WeightsOperator op(built.value());
  std::vector<double> y(op.rows(), 0.0);
  const auto applied = op.apply(global_values.value(), y, 1);
  if (!applied.ok()) throw std::runtime_error("apply: " + applied.error().message);

  for (std::size_t k = 0; k < owned_indices.size(); ++k) out_values[owned_indices[k]] = y[k];
}

/// Partitions TWO INDEPENDENT global [0,1]^2 boxes -- `source_spec` and
/// `target_spec` -- as this rank's own local source and target meshes
/// (deliberately DIFFERENT specs, so the two partitions do not line up
/// any more than KARMA's own non-matching mesh pairs do), replicates the
/// source the same way `consistent_partition_independence_body` does, and
/// builds the CONSERVATIVE (row-lumped) transfer against this rank's own
/// owned target dofs. `out_values[global_dof] = y[...]` for every dof
/// this rank owns -- the test body compares the UNION of every rank's own
/// `out_values` against a single-rank serial reference built with
/// `build_fe_conservative_transfer_weights` over the two UNPARTITIONED
/// global meshes.
inline void conservative_partition_independence_body(
    int rank, int world_size, const BoxPartitionSpec& source_spec, const BoxPartitionSpec& target_spec,
    const fuse::physics::fe::ParallelEnvironment& environment, int quadrature_degree,
    std::map<std::int64_t, double>& out_values) {
  using fuse::physics::fe::BasisRegistry;
  using fuse::physics::fe::build_fe_conservative_transfer_weights_distributed;
  using fuse::physics::fe::DofMap;
  using fuse::physics::fe::gather_global_dof_values;
  using fuse::physics::fe::gather_source_field_replica;
  using fuse::physics::fe::make_fe_field_source;
  using fuse::physics::spatial::Mesh;
  using fuse::test::fe_transfer_support::sample_p1_owned_values;
  using fuse::test::fe_transfer_support::scalar_p1;
  using fuse::test::fe_transfer_support::smooth_field;

  const Mesh source_mesh = build_box_slab(rank, world_size, source_spec);
  BasisRegistry registry;
  const DofMap source_dof_map(source_mesh, {scalar_p1("u")}, registry, environment);
  auto source = make_fe_field_source(source_mesh, source_dof_map, 0, registry).value();

  auto replica = gather_source_field_replica(source, environment);
  if (!replica.ok()) throw std::runtime_error("gather_source_field_replica: " + replica.error().message);

  const auto owned_values = sample_p1_owned_values(source_mesh, source_dof_map, 0, smooth_field);
  auto global_values = gather_global_dof_values(source_dof_map, owned_values, environment);
  if (!global_values.ok()) throw std::runtime_error("gather_global_dof_values: " + global_values.error().message);

  const Mesh target_mesh = build_box_slab(rank, world_size, target_spec);
  const DofMap target_dof_map(target_mesh, {scalar_p1("u")}, registry, environment);
  auto target = make_fe_field_source(target_mesh, target_dof_map, 0, registry).value();

  auto built =
      build_fe_conservative_transfer_weights_distributed(replica.value(), target, quadrature_degree, environment);
  if (!built.ok())
    throw std::runtime_error("build_fe_conservative_transfer_weights_distributed: " + built.error().message);
  fuse::WeightsOperator op(built.value());
  std::vector<double> y(op.rows(), 0.0);
  const auto applied = op.apply(global_values.value(), y, 1);
  if (!applied.ok()) throw std::runtime_error("apply: " + applied.error().message);

  const std::int64_t first_owned = target_dof_map.first_owned_dof();
  for (std::size_t i = 0; i < y.size(); ++i) out_values[first_owned + static_cast<std::int64_t>(i)] = y[i];
}

/// Same TWO-INDEPENDENT-PARTITIONS setup as the conservative body above,
/// but builds the GALERKIN PROJECTION operator
/// (build_fe_galerkin_projection_operator_distributed) instead -- the
/// DISTRIBUTED companion to fe_transfer_galerkin_test.cpp's own serial
/// cases. Throws if the PCG solve does not converge (a caller mistake in
/// THIS test's own tolerance, not a property this body is checking), the
/// same convention the other two bodies use for a builder failure.
inline void galerkin_partition_independence_body(
    int rank, int world_size, const BoxPartitionSpec& source_spec, const BoxPartitionSpec& target_spec,
    const fuse::physics::fe::ParallelEnvironment& environment, int quadrature_degree,
    const fuse::linalg::PcgOptions& pcg_options, std::map<std::int64_t, double>& out_values) {
  using fuse::physics::fe::BasisRegistry;
  using fuse::physics::fe::build_fe_galerkin_projection_operator_distributed;
  using fuse::physics::fe::DofMap;
  using fuse::physics::fe::gather_global_dof_values;
  using fuse::physics::fe::gather_source_field_replica;
  using fuse::physics::fe::make_fe_field_source;
  using fuse::physics::spatial::Mesh;
  using fuse::test::fe_transfer_support::sample_p1_owned_values;
  using fuse::test::fe_transfer_support::scalar_p1;
  using fuse::test::fe_transfer_support::smooth_field;

  const Mesh source_mesh = build_box_slab(rank, world_size, source_spec);
  BasisRegistry registry;
  const DofMap source_dof_map(source_mesh, {scalar_p1("u")}, registry, environment);
  auto source = make_fe_field_source(source_mesh, source_dof_map, 0, registry).value();

  auto replica = gather_source_field_replica(source, environment);
  if (!replica.ok()) throw std::runtime_error("gather_source_field_replica: " + replica.error().message);

  const auto owned_values = sample_p1_owned_values(source_mesh, source_dof_map, 0, smooth_field);
  auto global_values = gather_global_dof_values(source_dof_map, owned_values, environment);
  if (!global_values.ok()) throw std::runtime_error("gather_global_dof_values: " + global_values.error().message);

  const Mesh target_mesh = build_box_slab(rank, world_size, target_spec);
  const DofMap target_dof_map(target_mesh, {scalar_p1("u")}, registry, environment);
  auto target = make_fe_field_source(target_mesh, target_dof_map, 0, registry).value();

  auto built = build_fe_galerkin_projection_operator_distributed(replica.value(), target, quadrature_degree,
                                                                  environment, pcg_options);
  if (!built.ok())
    throw std::runtime_error("build_fe_galerkin_projection_operator_distributed: " + built.error().message);
  std::vector<double> y(built.value()->rows(), 0.0);
  const auto applied = built.value()->apply(global_values.value(), y, 1);
  if (!applied.ok()) throw std::runtime_error("apply: " + applied.error().message);
  if (!built.value()->last_solve().converged) throw std::runtime_error("galerkin PCG solve did not converge");

  const std::int64_t first_owned = target_dof_map.first_owned_dof();
  for (std::size_t i = 0; i < y.size(); ++i) out_values[first_owned + static_cast<std::int64_t>(i)] = y[i];
}

}  // namespace fuse::test
