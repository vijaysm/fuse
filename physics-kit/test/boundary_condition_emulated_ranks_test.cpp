// SPDX-License-Identifier: BSD-3-Clause
// fuse_physics::fe::BoundaryConditionManager on 1, 2 and 3 emulated
// ranks (test/support/emulated_ranks.hpp): the global counts of
// Dirichlet dofs (each counted once, by its OWNING rank) and of
// Neumann/Robin faces agree with the single-rank count; the tie rule
// (the LOWER BoundaryId wins at a dof on two Dirichlet boundaries) is
// independent of rank count; the unmatched refusal fires identically
// on every rank; a refusal only one rank can see (no conditions
// registered there) is agreed, naming that rank as the origin.

#include "fuse_physics/fe/boundary_condition.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/base/error.hpp"

#include "box_partition.hpp"
#include "emulated_ranks.hpp"
#include "fuse/linalg/comm.hpp"
#include "fuse_physics/fe/algebraic_system.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/parallel_environment.hpp"
#include "fuse_physics/spatial/domain.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace {

using fuse::physics::Point;
using fuse::physics::fe::AlgebraicSystem;
using fuse::physics::fe::Basis;
using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::BasisKey;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::BoundaryCondition;
using fuse::physics::fe::BoundaryConditionKind;
using fuse::physics::fe::BoundaryConditionManager;
using fuse::physics::fe::BoundaryId;
using fuse::physics::fe::CellFamily;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::GeometryVariant;
using fuse::physics::fe::ParallelEnvironment;
using fuse::physics::fe::Variable;
using fuse::physics::spatial::Domain;
using fuse::physics::spatial::Mesh;
using fuse::physics::spatial::Shape;
using fuse::test::BoxPartitionSpec;
using fuse::test::build_box_slab;
using fuse::test::global_split_axis_elements;

ParallelEnvironment assembling_environment_of(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = fuse::test::emulated_exchanger_factory(reducer);
  return environment;
}

Variable scalar_variable(unsigned order) {
  return Variable{"u", FieldBasisFamily::LagrangeNodal, order, BasisContinuity::cG, 1};
}

// Counts every Dirichlet dof once GLOBALLY (via its owning rank's own
// dirichlet_dofs(), which is exactly the set of dofs this rank OWNS and
// resolves -- a dof visible only as a ghost on another rank is resolved
// THERE too, by that rank's own marker, but the OWNING rank's own
// ghost-updated marker is identical, so filtering to "this rank owns
// it" on every rank and summing gives the global count with no double
// count); same for Neumann/Robin faces, which are resolved by exactly
// the element that owns them.
struct MultirankBoundaryCounts {
  std::int64_t dirichlet = 0;
  std::int64_t neumann = 0;
  std::int64_t robin = 0;
};

MultirankBoundaryCounts run_multirank_boundary(int size, unsigned dimension, unsigned order,
                                                unsigned global_split_target) {
  BoxPartitionSpec spec;
  spec.dimension = dimension;
  spec.elements_per_axis_per_rank = global_split_target / static_cast<unsigned>(size);
  spec.elements_per_axis_lateral = 2;
  std::vector<std::int64_t> local_dirichlet(static_cast<std::size_t>(size), 0), local_neumann(static_cast<std::size_t>(size), 0),
      local_robin(static_cast<std::size_t>(size), 0);
  const auto outcome = fuse::test::run_emulated_ranks(
      size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        const Mesh mesh = build_box_slab(rank, size, spec);
        BasisRegistry registry;
        const auto environment = assembling_environment_of(reducer);
        const DofMap dof_map(mesh, {scalar_variable(order)}, registry, environment);
        const AlgebraicSystem system(mesh, dof_map, environment);
        const auto cell_family = dimension == 2 ? CellFamily::Quadrilateral : CellFamily::Hexahedron;
        const Basis basis = registry.create(BasisKey{cell_family, FieldBasisFamily::LagrangeNodal, order, BasisContinuity::cG});
        const Domain domain(dimension, dimension == 2 ? Shape::Square : Shape::Cube, 1.0, 1.0, dimension == 2 ? 0.0 : 1.0,
                             false);
        BoundaryConditionManager manager(mesh, domain);
        std::vector<BoundaryId> ids{BoundaryId::XMin, BoundaryId::XMax, BoundaryId::YMin, BoundaryId::YMax};
        if (dimension == 3) ids.insert(ids.end(), {BoundaryId::ZMin, BoundaryId::ZMax});
        for (const auto id : ids)
          manager.set(id, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        manager.resolve(dof_map, system, basis);

        std::int64_t owned_dirichlet = 0;
        for (const auto& d : manager.dirichlet_dofs())
          if (d.dof >= dof_map.first_owned_dof() && d.dof < dof_map.end_owned_dof()) ++owned_dirichlet;
        local_dirichlet[static_cast<std::size_t>(rank)] = owned_dirichlet;
        local_neumann[static_cast<std::size_t>(rank)] = static_cast<std::int64_t>(manager.neumann_faces().size());
        local_robin[static_cast<std::size_t>(rank)] = static_cast<std::int64_t>(manager.robin_faces().size());
      });
  if (!outcome.ok()) throw std::runtime_error("run_multirank_boundary: " + outcome.describe());
  MultirankBoundaryCounts total;
  for (int r = 0; r < size; ++r) {
    total.dirichlet += local_dirichlet[static_cast<std::size_t>(r)];
    total.neumann += local_neumann[static_cast<std::size_t>(r)];
    total.robin += local_robin[static_cast<std::size_t>(r)];
  }
  return total;
}

// GlobalDirichletDofAndFaceCountsAgreeAcross1_2And3RanksIn2DAnd3D --
// every boundary is Dirichlet (steady_dirichlet, 0.0 everywhere), so
// neumann/robin stay at 0 and the measured quantity is the Dirichlet
// dof count alone, against the SAME count a single-rank DofMap/
// BoundaryConditionManager resolves on the IDENTICAL global box.
TEST(BoundaryConditionEmulatedRanksTest, GlobalDirichletDofCountAgreesAcross1And2And3RanksIn2DAnd3D) {
  for (const unsigned dimension : {2u, 3u}) {
    for (const unsigned order : {1u, 2u}) {
      const auto reference = run_multirank_boundary(1, dimension, order, 6);
      for (const int size : {2, 3}) {
        const auto candidate = run_multirank_boundary(size, dimension, order, 6);
        EXPECT_EQ(candidate.dirichlet, reference.dirichlet)
            << "dimension " << dimension << " order " << order << " size " << size;
      }
    }
  }
}

// TheTieRuleIsIndependentOfRankCount -- a dof on two Dirichlet
// boundaries (the shared corner of XMin and YMin) takes XMin's own
// value, the LOWER BoundaryId, with DIFFERENT data on the two
// boundaries (not a shared manufactured solution, where either choice
// would be invisible) -- measured at 1, 2 and 3 ranks.
TEST(BoundaryConditionEmulatedRanksTest, TheTieRuleIsIndependentOfRankCount) {
  constexpr double kXMinValue = 11.0;
  constexpr double kYMinValue = 22.0;
  for (const int size : {1, 2, 3}) {
    BoxPartitionSpec spec;
    spec.dimension = 2;
    spec.elements_per_axis_per_rank = 6 / static_cast<unsigned>(size);
    spec.elements_per_axis_lateral = 2;
    std::vector<double> corner_value(static_cast<std::size_t>(size), -1.0);
    std::vector<char> corner_found(static_cast<std::size_t>(size), 0);
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const Mesh mesh = build_box_slab(rank, size, spec);
          BasisRegistry registry;
          const auto environment = assembling_environment_of(reducer);
          const DofMap dof_map(mesh, {scalar_variable(1)}, registry, environment);
          const AlgebraicSystem system(mesh, dof_map, environment);
          const Basis basis =
              registry.create(BasisKey{CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
          const Domain domain(2, Shape::Square, 1.0, 1.0, 0.0, false);
          BoundaryConditionManager manager(mesh, domain);
          manager.set(BoundaryId::XMin, BoundaryCondition::steady_dirichlet(
                                            [](const Point&, double) { return kXMinValue; }));
          manager.set(BoundaryId::XMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
          manager.set(BoundaryId::YMin, BoundaryCondition::steady_dirichlet(
                                            [](const Point&, double) { return kYMinValue; }));
          manager.set(BoundaryId::YMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
          manager.resolve(dof_map, system, basis);
          // The global corner (0, 0) is vertex gid 1 (box_partition.hpp's
          // own 1-based numbering); only the rank that OWNS it reports.
          for (const auto& d : manager.dirichlet_dofs()) {
            if (d.position.x == 0.0 && d.position.y == 0.0) {
              corner_found[static_cast<std::size_t>(rank)] = 1;
              corner_value[static_cast<std::size_t>(rank)] = d.condition->value(d.position, 0.0);
            }
          }
        });
    ASSERT_TRUE(outcome.ok()) << "size " << size << "\n" << outcome.describe();
    int found_count = 0;
    double found_value = 0.0;
    for (int r = 0; r < size; ++r) {
      if (corner_found[static_cast<std::size_t>(r)]) {
        ++found_count;
        found_value = corner_value[static_cast<std::size_t>(r)];
      }
    }
    EXPECT_EQ(found_count, 1) << "size " << size << ": the corner dof must be resolved exactly once, globally";
    EXPECT_EQ(found_value, kXMinValue) << "size " << size << ": the corner must take XMin's value (the lower id)";
  }
}

// TheUnmatchedRefusalFiresIdenticallyOnEveryRank -- a condition
// registered on a boundary the box does not have (ZMin on a 2-D
// domain's own Domain is refused earlier, by set() itself, so this
// test instead shrinks the DOMAIN's own length so YMax never
// geometrically occurs on the mesh that was actually generated) fires
// E-PHYSICS-BC-UNMATCHED on every rank with the identical message.
TEST(BoundaryConditionEmulatedRanksTest, TheUnmatchedRefusalFiresIdenticallyOnEveryRank) {
  for (const int size : {1, 2, 3}) {
    std::vector<std::string> errors(static_cast<std::size_t>(size));
    BoxPartitionSpec spec;
    spec.dimension = 2;
    spec.elements_per_axis_per_rank = 6 / static_cast<unsigned>(size);
    spec.elements_per_axis_lateral = 2;
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const Mesh mesh = build_box_slab(rank, size, spec);
          BasisRegistry registry;
          const auto environment = assembling_environment_of(reducer);
          const DofMap dof_map(mesh, {scalar_variable(1)}, registry, environment);
          const AlgebraicSystem system(mesh, dof_map, environment);
          const Basis basis =
              registry.create(BasisKey{CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
          // A domain shorter than the mesh's own extent: YMax (y = 5.0)
          // never matches any vertex of a mesh built on y in [0, 1].
          const Domain domain(2, Shape::Square, 1.0, 5.0, 0.0, false);
          BoundaryConditionManager manager(mesh, domain);
          manager.set(BoundaryId::YMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
          try {
            manager.resolve(dof_map, system, basis);
            throw std::runtime_error("the unmatched boundary must be refused");
          } catch (const fuse::InvalidArgument& e) {
            errors[static_cast<std::size_t>(rank)] = e.what();
          }
        });
    ASSERT_TRUE(outcome.ok()) << "size " << size << "\n" << outcome.describe();
    for (int rank = 0; rank < size; ++rank) {
      EXPECT_NE(errors[static_cast<std::size_t>(rank)].find("E-PHYSICS-BC-UNMATCHED"), std::string::npos)
          << "size " << size << " rank " << rank << ": " << errors[static_cast<std::size_t>(rank)];
      EXPECT_EQ(errors[static_cast<std::size_t>(rank)], errors[0])
          << "size " << size << " rank " << rank << ": every rank must refuse with the identical message";
    }
  }
}

// ARefusalOnlyOneRankCanSeeIsAgreedWithThatRankNamedAsOrigin -- rank 1
// of 3 registers no condition at all; every rank must refuse
// E-PHYSICS-BC-NO-CONDITIONS, naming rank 1 as the origin.
TEST(BoundaryConditionEmulatedRanksTest, ARefusalOnlyOneRankCanSeeIsAgreedWithThatRankNamedAsOrigin) {
  constexpr int kSize = 3;
  constexpr int kOrigin = 1;
  BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = 2;
  spec.elements_per_axis_lateral = 2;
  std::vector<std::string> errors(kSize);
  const auto outcome = fuse::test::run_emulated_ranks(
      kSize, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        const Mesh mesh = build_box_slab(rank, kSize, spec);
        BasisRegistry registry;
        const auto environment = assembling_environment_of(reducer);
        const DofMap dof_map(mesh, {scalar_variable(1)}, registry, environment);
        const AlgebraicSystem system(mesh, dof_map, environment);
        const Basis basis =
            registry.create(BasisKey{CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
        const Domain domain(2, Shape::Square, 1.0, 1.0, 0.0, false);
        BoundaryConditionManager manager(mesh, domain);
        if (rank != kOrigin) {
          manager.set(BoundaryId::XMin, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
          manager.set(BoundaryId::XMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
          manager.set(BoundaryId::YMin, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
          manager.set(BoundaryId::YMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        }
        try {
          manager.resolve(dof_map, system, basis);
          throw std::runtime_error("rank " + std::to_string(kOrigin) + " registered no condition; must be refused");
        } catch (const fuse::InvalidArgument& e) {
          errors[static_cast<std::size_t>(rank)] = e.what();
        }
      });
  ASSERT_TRUE(outcome.ok()) << outcome.describe();
  for (int rank = 0; rank < kSize; ++rank) {
    EXPECT_NE(errors[static_cast<std::size_t>(rank)].find("E-PHYSICS-BC-NO-CONDITIONS"), std::string::npos)
        << "rank " << rank << ": " << errors[static_cast<std::size_t>(rank)];
    EXPECT_NE(errors[static_cast<std::size_t>(rank)].find("rank " + std::to_string(kOrigin)), std::string::npos)
        << "rank " << rank << " does not name the origin: " << errors[static_cast<std::size_t>(rank)];
    EXPECT_EQ(errors[static_cast<std::size_t>(rank)], errors[0]) << "rank " << rank;
  }
}


// GlobalFaceCountsAgreeAcross1And2And3RanksWithMixedBoundaryKinds --
// XMin Dirichlet, XMax Neumann, YMin Robin, YMax Dirichlet (3-D adds
// ZMin Robin, ZMax Neumann): each resolved exactly once globally
// (DofMap::owns_element_for_assembly's own filter in resolve()), so
// the TOTAL neumann/robin face count and the Dirichlet dof count
// agree with the single-rank count at every rank count.
TEST(BoundaryConditionEmulatedRanksTest, GlobalFaceCountsAgreeAcross1And2And3RanksWithMixedBoundaryKinds) {
  for (const unsigned dimension : {2u, 3u}) {
    const auto run = [&](int size) {
      BoxPartitionSpec spec;
      spec.dimension = dimension;
      spec.elements_per_axis_per_rank = 6 / static_cast<unsigned>(size);
      spec.elements_per_axis_lateral = 2;
      std::vector<std::int64_t> local_dirichlet(static_cast<std::size_t>(size), 0),
          local_neumann(static_cast<std::size_t>(size), 0), local_robin(static_cast<std::size_t>(size), 0);
      const auto outcome = fuse::test::run_emulated_ranks(
          size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
            const Mesh mesh = build_box_slab(rank, size, spec);
            BasisRegistry registry;
            const auto environment = assembling_environment_of(reducer);
            const DofMap dof_map(mesh, {scalar_variable(1)}, registry, environment);
            const AlgebraicSystem system(mesh, dof_map, environment);
            const auto cell_family = dimension == 2 ? CellFamily::Quadrilateral : CellFamily::Hexahedron;
            const Basis basis =
                registry.create(BasisKey{cell_family, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
            const Domain domain(dimension, dimension == 2 ? Shape::Square : Shape::Cube, 1.0, 1.0,
                                dimension == 2 ? 0.0 : 1.0, false);
            BoundaryConditionManager manager(mesh, domain);
            manager.set(BoundaryId::XMin, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
            manager.set(BoundaryId::XMax, BoundaryCondition{BoundaryConditionKind::Neumann,
                                                            [](const Point&, double) { return 0.0; }, 0.0});
            manager.set(BoundaryId::YMin, BoundaryCondition{BoundaryConditionKind::Robin,
                                                            [](const Point&, double) { return 0.0; }, 1.0});
            manager.set(BoundaryId::YMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
            if (dimension == 3) {
              manager.set(BoundaryId::ZMin, BoundaryCondition{BoundaryConditionKind::Robin,
                                                              [](const Point&, double) { return 0.0; }, 1.0});
              manager.set(BoundaryId::ZMax, BoundaryCondition{BoundaryConditionKind::Neumann,
                                                              [](const Point&, double) { return 0.0; }, 0.0});
            }
            manager.resolve(dof_map, system, basis);
            std::int64_t owned_dirichlet = 0;
            for (const auto& d : manager.dirichlet_dofs())
              if (d.dof >= dof_map.first_owned_dof() && d.dof < dof_map.end_owned_dof()) ++owned_dirichlet;
            local_dirichlet[static_cast<std::size_t>(rank)] = owned_dirichlet;
            local_neumann[static_cast<std::size_t>(rank)] = static_cast<std::int64_t>(manager.neumann_faces().size());
            local_robin[static_cast<std::size_t>(rank)] = static_cast<std::int64_t>(manager.robin_faces().size());
          });
      if (!outcome.ok()) throw std::runtime_error("GlobalFaceCounts: " + outcome.describe());
      MultirankBoundaryCounts total;
      for (int r = 0; r < size; ++r) {
        total.dirichlet += local_dirichlet[static_cast<std::size_t>(r)];
        total.neumann += local_neumann[static_cast<std::size_t>(r)];
        total.robin += local_robin[static_cast<std::size_t>(r)];
      }
      return total;
    };
    const auto reference = run(1);
    for (const int size : {2, 3}) {
      const auto candidate = run(size);
      EXPECT_EQ(candidate.dirichlet, reference.dirichlet) << "dimension " << dimension << " size " << size;
      EXPECT_EQ(candidate.neumann, reference.neumann) << "dimension " << dimension << " size " << size;
      EXPECT_EQ(candidate.robin, reference.robin) << "dimension " << dimension << " size " << size;
    }
  }
}


// AGhostDirichletDofIsResolvedFromTheOwningRanksOwnMarker -- rank 0's
// own TOP ghost vertex layer (owned by rank 1) lies on the lateral
// Dirichlet boundaries (XMin/XMax here); resolve() must mark it
// Dirichlet on rank 0 too, reading the value from rank 1's own
// assembled marker through update_ghosts() -- disabling that ghost
// update leaves every ghost dof's own marker at the zero DistVector it
// started from, resolving nothing there.
TEST(BoundaryConditionEmulatedRanksTest, AGhostDirichletDofIsResolvedFromTheOwningRanksOwnMarker) {
  constexpr int kSize = 2;
  BoxPartitionSpec spec;
  spec.dimension = 3;
  spec.elements_per_axis_per_rank = 2;
  spec.elements_per_axis_lateral = 2;
  std::vector<std::int64_t> ghost_dirichlet_count(kSize, 0);
  const auto outcome = fuse::test::run_emulated_ranks(
      kSize, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        const Mesh mesh = build_box_slab(rank, kSize, spec);
        BasisRegistry registry;
        const auto environment = assembling_environment_of(reducer);
        const DofMap dof_map(mesh, {scalar_variable(1)}, registry, environment);
        const AlgebraicSystem system(mesh, dof_map, environment);
        const Basis basis =
            registry.create(BasisKey{CellFamily::Hexahedron, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
        const Domain domain(3, Shape::Cube, 1.0, 1.0, 1.0, false);
        BoundaryConditionManager manager(mesh, domain);
        manager.set(BoundaryId::XMin, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        manager.set(BoundaryId::XMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        manager.set(BoundaryId::YMin, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        manager.set(BoundaryId::YMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        manager.set(BoundaryId::ZMin, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        manager.set(BoundaryId::ZMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        manager.resolve(dof_map, system, basis);
        std::int64_t ghosts = 0;
        for (const auto& d : manager.dirichlet_dofs())
          if (d.dof < dof_map.first_owned_dof() || d.dof >= dof_map.end_owned_dof()) ++ghosts;
        ghost_dirichlet_count[static_cast<std::size_t>(rank)] = ghosts;
      });
  ASSERT_TRUE(outcome.ok()) << outcome.describe();
  // Rank 0 (non-last) has exactly one ghost vertex LAYER (box_partition.hpp's
  // own convention); every one of its vertices lies on the lateral
  // boundary of the unit cube somewhere (an edge, a face or a corner),
  // so rank 0 must resolve at least one ghost dof as Dirichlet. The
  // last rank owns everything it holds, so it has none.
  EXPECT_GT(ghost_dirichlet_count[0], 0) << "rank 0 must resolve at least one ghost dof as Dirichlet";
  EXPECT_EQ(ghost_dirichlet_count[1], 0) << "the last rank owns every vertex it holds";
}

// A GhostExchanger that performs the update of the exchanger it wraps and
// then, on one chosen rank, reports a failure. The collective call itself
// completes on every rank, so the failure is one that only that rank sees.
class FailingOnOneRankExchanger final : public fuse::linalg::GhostExchanger {
 public:
  FailingOnOneRankExchanger(std::shared_ptr<const fuse::linalg::GhostExchanger> inner, bool fails)
      : inner_(std::move(inner)), fails_(fails) {}
  [[nodiscard]] std::size_t ghost_size() const override { return inner_->ghost_size(); }
  [[nodiscard]] fuse::Result<void> update(const double* owned, std::size_t owned_n, double* ghosts,
                                          std::size_t ghost_n) const override {
    if (auto r = inner_->update(owned, owned_n, ghosts, ghost_n); !r.ok()) return r;
    if (fails_) return fuse::Failure{"E-TEST-INJECTED", "injected ghost update failure"};
    return fuse::Result<void>::success();
  }

 private:
  std::shared_ptr<const fuse::linalg::GhostExchanger> inner_;
  bool fails_;
};

// physics.boundary_condition_emulated_ranks
// .AMarkerGhostUpdateThatFailsOnOneRankIsRefusedOnEveryRankNamingIt -- the
// ghost update of the Dirichlet marker fails on rank 1 of 3 only. Every
// rank refuses with the identical message, which names rank 1 and carries
// its own code and message; no rank is left in a later collective call
// (the emulated communicator would report that as its own failure).
TEST(BoundaryConditionEmulatedRanksTest, AMarkerGhostUpdateThatFailsOnOneRankIsRefusedOnEveryRankNamingIt) {
  constexpr int kSize = 3;
  constexpr int kOrigin = 1;
  BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = 2;
  spec.elements_per_axis_lateral = 2;
  const auto outcome = fuse::test::run_emulated_ranks(
      kSize, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        const Mesh mesh = build_box_slab(rank, kSize, spec);
        BasisRegistry registry;
        ParallelEnvironment environment = assembling_environment_of(reducer);
        const auto emulated = environment.make_exchanger;
        environment.make_exchanger = [emulated, rank](const fuse::linalg::GhostPattern& pattern, std::size_t owned_n)
            -> std::shared_ptr<const fuse::linalg::GhostExchanger> {
          return std::make_shared<FailingOnOneRankExchanger>(emulated(pattern, owned_n), rank == kOrigin);
        };
        const DofMap dof_map(mesh, {scalar_variable(1)}, registry, environment);
        const AlgebraicSystem system(mesh, dof_map, environment);
        const Basis basis =
            registry.create(BasisKey{CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
        const Domain domain(2, Shape::Square, 1.0, 1.0, 0.0, false);
        BoundaryConditionManager manager(mesh, domain);
        manager.set(BoundaryId::XMin, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        manager.resolve(dof_map, system, basis);
      });
  EXPECT_TRUE(outcome.communicator_failure.empty()) << outcome.communicator_failure;
  const std::string expected =
      "ghost update: rank 1 of 3 refused (1 refusing rank(s); the lowest-numbered is reported) with E-TEST-INJECTED: "
      "injected ghost update failure (E-PHYSICS-BC-MARKER)";
  for (int rank = 0; rank < kSize; ++rank) {
    const std::string& error = outcome.error[static_cast<std::size_t>(rank)];
    EXPECT_NE(error.find(expected), std::string::npos) << "rank " << rank << ": " << error;
    EXPECT_EQ(error, outcome.error[0]) << "rank " << rank;
  }
}


// GlobalFaceCountsAgreeAcross1And2And3RanksWithGhostElementsPresent --
// the SAME measurement as GlobalFaceCountsAgreeAcross1And2And3Ranks
// WithMixedBoundaryKinds above, on a box_partition.hpp partition
// that also carries one ghost ELEMENT layer from each neighbour
// (spec.include_ghost_elements). BoundaryConditionManager::resolve's
// own owns_element_for_assembly filter (physics-kit/src/fe/boundary_
// condition.cpp) must keep visiting ONLY this rank's own assembled
// (owned) elements even though a ghost element whose OWNER is a
// different rank may itself touch the true global domain boundary (an
// interior rank's own ghost copy of its neighbour's last owned element
// layer, which the neighbour itself also owns and resolves) -- without
// the filter, that ghost element's own lateral sides (every rank owns
// the FULL lateral extent, so a ghost element's lateral faces ARE
// genuine global boundary faces) would be visited a SECOND time, on a
// rank that does not own them, inflating matched_count/neumann_faces()/
// robin_faces() beyond the single-rank truth this test compares
// against -- the mutation boundary-condition-only-assembled-elements-
// disabled changes exactly this.
TEST(BoundaryConditionEmulatedRanksTest, GlobalFaceCountsAgreeAcross1And2And3RanksWithGhostElementsPresent) {
  for (const unsigned dimension : {2u, 3u}) {
    const auto run = [&](int size) {
      BoxPartitionSpec spec;
      spec.dimension = dimension;
      spec.elements_per_axis_per_rank = 6 / static_cast<unsigned>(size);
      spec.elements_per_axis_lateral = 2;
      spec.include_ghost_elements = true;
      std::vector<std::int64_t> local_dirichlet(static_cast<std::size_t>(size), 0),
          local_neumann(static_cast<std::size_t>(size), 0), local_robin(static_cast<std::size_t>(size), 0);
      const auto outcome = fuse::test::run_emulated_ranks(
          size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
            const Mesh mesh = build_box_slab(rank, size, spec);
            BasisRegistry registry;
            const auto environment = assembling_environment_of(reducer);
            const DofMap dof_map(mesh, {scalar_variable(1)}, registry, environment);
            const AlgebraicSystem system(mesh, dof_map, environment);
            const auto cell_family = dimension == 2 ? CellFamily::Quadrilateral : CellFamily::Hexahedron;
            const Basis basis =
                registry.create(BasisKey{cell_family, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
            const Domain domain(dimension, dimension == 2 ? Shape::Square : Shape::Cube, 1.0, 1.0,
                                dimension == 2 ? 0.0 : 1.0, false);
            BoundaryConditionManager manager(mesh, domain);
            manager.set(BoundaryId::XMin, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
            manager.set(BoundaryId::XMax, BoundaryCondition{BoundaryConditionKind::Neumann,
                                                            [](const Point&, double) { return 0.0; }, 0.0});
            manager.set(BoundaryId::YMin, BoundaryCondition{BoundaryConditionKind::Robin,
                                                            [](const Point&, double) { return 0.0; }, 1.0});
            manager.set(BoundaryId::YMax, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
            if (dimension == 3) {
              manager.set(BoundaryId::ZMin, BoundaryCondition{BoundaryConditionKind::Robin,
                                                              [](const Point&, double) { return 0.0; }, 1.0});
              manager.set(BoundaryId::ZMax, BoundaryCondition{BoundaryConditionKind::Neumann,
                                                              [](const Point&, double) { return 0.0; }, 0.0});
            }
            manager.resolve(dof_map, system, basis);
            std::int64_t owned_dirichlet = 0;
            for (const auto& d : manager.dirichlet_dofs())
              if (d.dof >= dof_map.first_owned_dof() && d.dof < dof_map.end_owned_dof()) ++owned_dirichlet;
            local_dirichlet[static_cast<std::size_t>(rank)] = owned_dirichlet;
            local_neumann[static_cast<std::size_t>(rank)] = static_cast<std::int64_t>(manager.neumann_faces().size());
            local_robin[static_cast<std::size_t>(rank)] = static_cast<std::int64_t>(manager.robin_faces().size());
          });
      if (!outcome.ok())
        throw std::runtime_error("GlobalFaceCountsAgreeAcross1And2And3RanksWithGhostElementsPresent: " +
                                  outcome.describe());
      MultirankBoundaryCounts total;
      for (int r = 0; r < size; ++r) {
        total.dirichlet += local_dirichlet[static_cast<std::size_t>(r)];
        total.neumann += local_neumann[static_cast<std::size_t>(r)];
        total.robin += local_robin[static_cast<std::size_t>(r)];
      }
      return total;
    };
    // The single-rank reference needs no ghost elements (there is no
    // neighbour), so run(1) above already measures the TRUE total this
    // comparison is against, exactly as the no-ghost-element test does.
    const auto reference = run(1);
    for (const int size : {2, 3}) {
      const auto candidate = run(size);
      EXPECT_EQ(candidate.dirichlet, reference.dirichlet) << "dimension " << dimension << " size " << size;
      EXPECT_EQ(candidate.neumann, reference.neumann) << "dimension " << dimension << " size " << size;
      EXPECT_EQ(candidate.robin, reference.robin) << "dimension " << dimension << " size " << size;
    }
  }
}

}  // namespace
