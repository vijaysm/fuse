// SPDX-License-Identifier: BSD-3-Clause
// physics.fe_transfer -- fuse_physics::fe FE transfer builders, adapted
// from KARMA's karma_fem_transfer.h/.C and karma_transfer_map.h/.C. See
// fe_transfer.hpp's own header comment for what is and is not a literal
// port, and for the proof the conservative variant's row-lumped
// normalisation conserves the total over the covered region.

#include "fuse_physics/fe/fe_transfer.hpp"

#include <cmath>
#include <functional>
#include <random>

#include <gtest/gtest.h>

#include "fuse/backend/linear_operator.hpp"
#include "fuse/backend/weights_operator.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/fe_base.hpp"
#include "fuse_physics/spatial/mesh.hpp"

#include "fe_transfer_support.hpp"

namespace {

using fuse::LinearOperator;
using fuse::WeightsOperator;
using fuse::physics::Point;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::build_fe_consistent_transfer_weights;
using fuse::physics::fe::build_fe_conservative_transfer_weights;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::FEFieldSource;
using fuse::physics::fe::make_fe_field_source;
using fuse::physics::fe::TransferCoveragePolicy;
using fuse::physics::spatial::Mesh;
using fuse::test::fe_transfer_support::sample_p1_field;
using fuse::test::fe_transfer_support::scalar_p1;
using fuse::test::fe_transfer_support::smooth_field;

// A genuinely linear field: every P1 interpolant on an affine mesh
// reproduces it EXACTLY (no discretisation error at all), so the
// CONSISTENT transfer's own output is checked against the true field
// value, not against "close to", at round-off tolerance.
double linear_field(const Point& p) { return 2.0 - 0.75 * p.x + 1.5 * p.y - 0.4 * p.z; }

struct SourceFixture {
  Mesh mesh;
  BasisRegistry registry;
  DofMap dof_map;
  FEFieldSource source;
  std::vector<double> values;

  explicit SourceFixture(const std::function<double(const Point&)>& f)
      : mesh(3),
        registry(),
        dof_map(init_mesh(mesh), {scalar_p1("u")}, registry),
        source(make_fe_field_source(mesh, dof_map, 0, registry).value()),
        values(sample_p1_field(mesh, f)) {}

  static Mesh& init_mesh(Mesh& m) {
    m.generate_box(4, 3, 2, Point(0, 0, 0), Point(1, 1, 1));
    return m;
  }
};

// physics.fe_transfer.ConsistentOperatorReproducesALinearFieldExactly --
// sampling a P1 source field (seeded from an exactly-linear function) at
// arbitrary, non-nodal points inside the mesh reproduces that function to
// round-off: the matrix-vector product through fuse::WeightsOperator, not
// a hand-evaluated basis value, is what is checked.
TEST(FeTransferTest, ConsistentOperatorReproducesALinearFieldExactly) {
  SourceFixture fx(linear_field);

  std::vector<Point> targets{Point(0.1, 0.2, 0.3), Point(0.9, 0.05, 0.6), Point(0.5, 0.5, 0.5),
                             Point(0.33, 0.81, 0.12)};
  auto built = build_fe_consistent_transfer_weights(fx.source, targets);
  ASSERT_TRUE(built.ok()) << built.error().message;
  const auto& w = built.value();
  EXPECT_LE(w.max_row_defect, 1e-10);

  WeightsOperator op(w);
  EXPECT_EQ(op.rows(), targets.size());
  EXPECT_EQ(op.cols(), static_cast<std::size_t>(fx.dof_map.n_visible_dofs()));
  EXPECT_TRUE(op.claims().preserves_constants);
  EXPECT_TRUE(op.claims().rank_local);

  std::vector<double> y(op.rows(), 0.0);
  const auto applied = op.apply(fx.values, y, 1);
  ASSERT_TRUE(applied.ok()) << applied.error().message;
  for (std::size_t i = 0; i < targets.size(); ++i) {
    EXPECT_NEAR(y[i], linear_field(targets[i]), 1e-10) << "target " << i;
  }
}

// physics.fe_transfer.ConsistentOperatorRefusesAnUncoveredPointByDefault --
// the default coverage policy (Refuse) rejects a point outside the source
// mesh rather than silently returning a zero or garbage row.
TEST(FeTransferTest, ConsistentOperatorRefusesAnUncoveredPointByDefault) {
  SourceFixture fx(linear_field);
  std::vector<Point> targets{Point(0.5, 0.5, 0.5), Point(10.0, 10.0, 10.0)};
  auto built = build_fe_consistent_transfer_weights(fx.source, targets);
  ASSERT_FALSE(built.ok());
  EXPECT_EQ(built.error().code, "E-PHYSICS-TRANSFER-UNCOVERED");
}

// physics.fe_transfer.ZeroPolicyLeavesAnUncoveredRowAllZero -- policy
// Zero degrades gracefully instead of refusing: the uncovered row has no
// nonzeros (apply writes 0 there) and the builder still returns a usable
// operator for every OTHER (covered) row.
TEST(FeTransferTest, ZeroPolicyLeavesAnUncoveredRowAllZero) {
  SourceFixture fx(linear_field);
  std::vector<Point> targets{Point(0.5, 0.5, 0.5), Point(10.0, 10.0, 10.0)};
  auto built = build_fe_consistent_transfer_weights(fx.source, targets, {}, TransferCoveragePolicy::Zero);
  ASSERT_TRUE(built.ok()) << built.error().message;
  const auto& w = built.value();
  EXPECT_GE(w.max_row_defect, 0.99);  // the uncovered row sums to 0, defect 1

  WeightsOperator op(w);
  std::vector<double> y(op.rows(), -123.0);
  const auto applied = op.apply(fx.values, y, 1);
  ASSERT_TRUE(applied.ok());
  EXPECT_NEAR(y[0], linear_field(targets[0]), 1e-10);
  EXPECT_NEAR(y[1], 0.0, 1e-12);
}

// physics.fe_transfer.AdjointIdentityHoldsForTheConsistentOperator --
// LinearOperator's own universal property (linear_operator.hpp: apply and
// apply_transpose are exact adjoints), checked directly through
// fuse::adjoint_defect the same way operator_conformance_test.cpp checks
// it for every other backend.
TEST(FeTransferTest, AdjointIdentityHoldsForTheConsistentOperator) {
  SourceFixture fx(linear_field);
  std::vector<Point> targets{Point(0.1, 0.2, 0.3), Point(0.9, 0.05, 0.6), Point(0.5, 0.5, 0.5)};
  auto built = build_fe_consistent_transfer_weights(fx.source, targets);
  ASSERT_TRUE(built.ok()) << built.error().message;
  WeightsOperator op(built.value());

  std::mt19937 rng(7);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<double> x(op.cols()), y(op.rows());
  for (double& v : x) v = dist(rng);
  for (double& v : y) v = dist(rng);

  const auto defect = fuse::adjoint_defect(op, x, y, 1);
  ASSERT_TRUE(defect.ok()) << defect.error().message;
  EXPECT_LT(defect.value(), 1e-10);
}

// physics.fe_transfer.ConservativeOperatorConservesTheTotalOverTheCovered
// Region -- the identity fe_transfer.hpp's own header proves: summing each
// target dof's own row-lumped mass times the transferred value equals the
// integral of the source field over whatever the target mesh actually
// covers. Target mesh here is a STRICT SUBSET of the source mesh's own
// domain, so "covered region" is the target's own full domain and the
// identity is exact, not merely a coverage-degraded approximation.
TEST(FeTransferTest, ConservativeOperatorConservesTheTotalOverTheCoveredRegion) {
  Mesh source_mesh(3);
  source_mesh.generate_box(5, 4, 3, Point(0, 0, 0), Point(1, 1, 1));
  BasisRegistry registry;
  DofMap source_dof_map(source_mesh, {scalar_p1("u")}, registry);
  auto source = make_fe_field_source(source_mesh, source_dof_map, 0, registry).value();
  const auto source_values = sample_p1_field(source_mesh, linear_field);

  Mesh target_mesh(3);
  target_mesh.generate_box(3, 2, 2, Point(0.1, 0.1, 0.1), Point(0.6, 0.5, 0.5));
  DofMap target_dof_map(target_mesh, {scalar_p1("u")}, registry);
  auto target = make_fe_field_source(target_mesh, target_dof_map, 0, registry).value();

  auto built = build_fe_conservative_transfer_weights(source, target, /*quadrature_degree=*/3);
  ASSERT_TRUE(built.ok()) << built.error().message;
  const auto& w = built.value();
  EXPECT_LE(w.max_row_defect, 1e-8);  // target fully inside the source domain: fully covered

  WeightsOperator op(w);
  std::vector<double> y(op.rows(), 0.0);
  const auto applied = op.apply(source_values, y, 1);
  ASSERT_TRUE(applied.ok()) << applied.error().message;

  // Row-lumped mass per target dof, recomputed independently (summed row
  // of the SAME operator via row_sums()*nothing -- row_sums gives the raw
  // row sum of W itself, which is 1 per row once normalised; the lumped
  // MASS is instead reconstructed from the exact element_mass_matrix-style
  // integral of the target's own P1 basis, the quantity this transfer's
  // normalisation divided by).
  fuse::physics::fe::FEBase target_fe(target_mesh, target.element_kind, target.basis, /*quadrature_degree=*/3);
  std::vector<double> lumped(static_cast<std::size_t>(target_dof_map.n_visible_dofs()), 0.0);
  for (fuse::physics::spatial::EntityHandle e = 1; e <= target_mesh.n_elements(); ++e) {
    target_fe.reinit(e);
    const auto& phi = target_fe.get_phi();
    const auto& jxw = target_fe.get_JxW();
    std::vector<std::int64_t> indices;
    target_dof_map.dof_indices(e, indices, 0);
    for (std::size_t i = 0; i < phi.size(); ++i) {
      double row_sum = 0.0;
      for (std::size_t q = 0; q < target_fe.n_quadrature_points(); ++q) row_sum += phi[i][q] * jxw[q];
      lumped[static_cast<std::size_t>(target_dof_map.local_index_of_global(indices[i]))] += row_sum;
    }
  }

  double total = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) total += lumped[i] * y[i];

  // The exact integral of the linear field over the target box, by the
  // mean-value rule for an affine function over a box: f(centroid) * volume.
  const Point lo(0.1, 0.1, 0.1), hi(0.6, 0.5, 0.5);
  const Point centroid(0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y), 0.5 * (lo.z + hi.z));
  const double volume = (hi.x - lo.x) * (hi.y - lo.y) * (hi.z - lo.z);
  const double expected = linear_field(centroid) * volume;
  EXPECT_NEAR(total, expected, 1e-8);
}

}  // namespace
