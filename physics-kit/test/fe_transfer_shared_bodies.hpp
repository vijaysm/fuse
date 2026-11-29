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
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/fe_transfer.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"
#include "fuse_physics/geometry.hpp"
#include "fuse_physics/spatial/mesh.hpp"

#include "box_partition.hpp"
#include "fe_transfer_support.hpp"

#include "fuse/backend/weights_operator.hpp"

namespace fuse::test {

/// Wraps a bare Reducer (the emulated-rank harness's own product) into a
/// ParallelEnvironment with a `make_exchanger` that is never actually
/// invoked by anything this body calls (DofMap's own ghost resolution and
/// fe_transfer.hpp's own gather functions both use `environment.reducer`
/// only) -- a safe stub, not a functioning one.
inline fuse::physics::fe::ParallelEnvironment environment_from_reducer(
    const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  fuse::physics::fe::ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = [](const fuse::linalg::GhostPattern&, std::size_t) {
    return std::shared_ptr<const fuse::linalg::GhostExchanger>();
  };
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

}  // namespace fuse::test
