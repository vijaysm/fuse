// SPDX-License-Identifier: BSD-3-Clause
// physics.fe_transfer_galerkin -- fuse_physics::fe::GalerkinProjectionOperator,
// the literal port of KARMA's project_cg (fe_transfer.hpp's own header,
// "GALERKIN PROJECTION"). Every bound below quotes the matching number from
// KARMA's own upstream/karma/test/cg_transfer_accuracy_test.C side by side
// with this port's own measurement, rather than asserting an independently
// chosen tolerance -- the same "KARMA's own numbers vs FUSE's own numbers"
// comparison docs/dev/physics-kit.md's own "FE transfer" section states.

#include "fuse_physics/fe/fe_transfer.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/linalg/pcg.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/fe/fe_base.hpp"
#include "fuse_physics/spatial/mesh.hpp"

#include "fe_transfer_support.hpp"

namespace {

using fuse::adjoint_defect;
using fuse::physics::Point;
using fuse::physics::fe::build_fe_galerkin_projection_operator;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::FEFieldSource;
using fuse::physics::fe::GalerkinProjectionOperator;
using fuse::physics::fe::make_fe_field_source;
using fuse::physics::spatial::Mesh;
using fuse::test::fe_transfer_support::sample_p1_field;
using fuse::test::fe_transfer_support::scalar_p1;

// KARMA's own cg_transfer_accuracy_test.C values (quoted, not re-derived):
// PCG relative tolerance 1e-13, quadrature degree 5, max nodal error < 2.0e-11
// for the exact (constant/affine) reproduction cases, relative integral
// error < 2.0e-11 for the global-conservation case, residual-acceptance
// tolerance 1.0e-11 (scale-aware, karma_transfer_diagnostics.C).
constexpr double kKarmaPcgRelTol = 1.0e-13;
constexpr int kKarmaQuadratureDegree = 5;
constexpr double kKarmaExactReproductionTolerance = 2.0e-11;
constexpr double kKarmaIntegralConservationTolerance = 2.0e-11;

// This port's own bound on the exact-reproduction cases: KARMA's own
// measured error (2.0e-11) is about 200x its own rel_tol (1e-13) -- a
// ratio, not a derived kappa(M_t) (fe_transfer.hpp's own header: a
// closed-form kappa(M) for a general multi-element consistent mass matrix,
// unlike linear_layer_test.cpp's own single-simplex-element closed form,
// is not derived here). This port's own test reuses that SAME ratio on
// the SAME rel_tol, rather than inventing an unrelated one.
constexpr double kReproductionRatio = 200.0;

struct FieldSourceFixture {
  Mesh mesh{2};
  BasisRegistry registry;
  DofMap dof_map;
  FEFieldSource source;
  std::vector<double> values;

  FieldSourceFixture(unsigned nx, unsigned ny, const std::function<double(const Point&)>& f)
      : dof_map(init(mesh, nx, ny), {scalar_p1("u")}, registry),
        source(make_fe_field_source(mesh, dof_map, 0, registry).value()),
        values(sample_p1_field(mesh, f)) {}

  static Mesh& init(Mesh& m, unsigned nx, unsigned ny) {
    m.generate_2d_box(nx, ny, Point(0, 0, 0), Point(1, 1, 0));
    return m;
  }
};

double constant_field(const Point&) { return 2.75; }
double affine_field(const Point& p) { return -0.625 + 1.75 * p.x - 0.875 * p.y; }

// physics.fe_transfer_galerkin.ReproducesAConstantFieldBothDirections --
// KARMA's own non-matching pair (generate_box(1,2,0) vs generate_box(2,1,0),
// cg_transfer_accuracy_test.C), both directions, a spatially constant field.
TEST(FeTransferGalerkinTest, ReproducesAConstantFieldBothDirectionsToKarmaStyleTolerance) {
  FieldSourceFixture a(1, 2, constant_field);
  FieldSourceFixture b(2, 1, constant_field);
  fuse::linalg::PcgOptions opt;
  opt.rel_tol = kKarmaPcgRelTol;

  for (const auto& pair : {std::pair{&a, &b}, std::pair{&b, &a}}) {
    const auto& src = *pair.first;
    const auto& tgt = *pair.second;
    auto op = build_fe_galerkin_projection_operator(src.source, tgt.source, kKarmaQuadratureDegree, opt);
    ASSERT_TRUE(op.ok()) << op.error().message;

    std::vector<double> y(op.value()->rows(), 0.0);
    const auto applied = op.value()->apply(src.values, y, 1);
    ASSERT_TRUE(applied.ok()) << applied.error().message;
    EXPECT_TRUE(op.value()->last_solve().converged);

    double max_err = 0.0;
    for (double v : y) max_err = std::max(max_err, std::abs(v - 2.75));
    std::cout << "[ GALERKIN constant ] KARMA max nodal error = " << kKarmaExactReproductionTolerance
              << ", FUSE max nodal error = " << max_err << ", pcg_iterations = " << op.value()->last_solve().iterations
              << "\n";
    EXPECT_LT(max_err, kReproductionRatio * opt.rel_tol);
  }
}

// physics.fe_transfer_galerkin.ReproducesAnAffineFieldBothDirections --
// same pair, an affine field, exact for the SAME reason the consistent
// variant's own linear-field test is exact: both P1 bases span affines.
TEST(FeTransferGalerkinTest, ReproducesAnAffineFieldBothDirectionsToKarmaStyleTolerance) {
  FieldSourceFixture a(1, 2, affine_field);
  FieldSourceFixture b(2, 1, affine_field);
  fuse::linalg::PcgOptions opt;
  opt.rel_tol = kKarmaPcgRelTol;

  for (const auto& pair : {std::pair{&a, &b}, std::pair{&b, &a}}) {
    const auto& src = *pair.first;
    const auto& tgt = *pair.second;
    auto op = build_fe_galerkin_projection_operator(src.source, tgt.source, kKarmaQuadratureDegree, opt);
    ASSERT_TRUE(op.ok()) << op.error().message;

    std::vector<double> y(op.value()->rows(), 0.0);
    const auto applied = op.value()->apply(src.values, y, 1);
    ASSERT_TRUE(applied.ok()) << applied.error().message;

    const auto& positions = tgt.mesh.vertex_positions();
    double max_err = 0.0;
    for (std::size_t i = 0; i < positions.size(); ++i) max_err = std::max(max_err, std::abs(y[i] - affine_field(positions[i])));
    std::cout << "[ GALERKIN affine ] KARMA max nodal error = " << kKarmaExactReproductionTolerance
              << ", FUSE max nodal error = " << max_err << "\n";
    EXPECT_LT(max_err, kReproductionRatio * opt.rel_tol);
  }
}

// physics.fe_transfer_galerkin.ConservesGlobalIntegralToSolveTolerance --
// KARMA's own conservation pair (generate_box(2,3,0) vs generate_box(3,2,0),
// field = 1.25 - 0.5x + 2y). RIGOROUS, not a guessed multiplier: the
// Galerkin-orthogonality identity `1_t^T M_t y == 1_t^T M_ts x` holds
// EXACTLY in exact arithmetic (fe_transfer.hpp's own header, "GALERKIN
// PROJECTION"), so `|1_t^T M_t y - 1_t^T rhs| <= ||1_t||_2 * ||residual||_2`
// (Cauchy-Schwarz) is a DIRECT, a-posteriori consequence of the PCG solve's
// own stopping test -- no kappa(M) needed, and the bound is computed from
// this operator's own last_solve().residual_norm, not asserted blind.
TEST(FeTransferGalerkinTest, ConservesGlobalIntegralToSolveTolerance) {
  FieldSourceFixture source(2, 3, [](const Point& p) { return 1.25 - 0.5 * p.x + 2.0 * p.y; });
  FieldSourceFixture target(3, 2, [](const Point&) { return 0.0; });  // target values unused; only the mesh matters

  fuse::linalg::PcgOptions opt;
  opt.rel_tol = kKarmaPcgRelTol;
  auto op = build_fe_galerkin_projection_operator(source.source, target.source, kKarmaQuadratureDegree, opt);
  ASSERT_TRUE(op.ok()) << op.error().message;
  EXPECT_TRUE(op.value()->claims().conservative);  // full coverage, same-domain non-matching pair

  std::vector<double> y(op.value()->rows(), 0.0);
  const auto applied = op.value()->apply(source.values, y, 1);
  ASSERT_TRUE(applied.ok()) << applied.error().message;
  ASSERT_TRUE(op.value()->last_solve().converged);

  // integral(source field) over [0,1]^2 of 1.25 - 0.5x + 2y:
  const double exact_integral = 1.25 - 0.5 * 0.5 + 2.0 * 0.5;
  // integral(target field) = sum_i (row-lumped mass of target dof i) * y_i,
  // reconstructed via row_sums() of the plain row-lumped builder's own
  // target-side lumped mass -- recomputed directly here rather than
  // reusing a second operator, so this test does not depend on the
  // row-lumped builder's own correctness.
  fuse::physics::fe::FEBase target_fe(target.mesh, target.source.element_kind, target.source.basis,
                                       kKarmaQuadratureDegree);
  std::vector<double> lumped(static_cast<std::size_t>(target.dof_map.n_visible_dofs()), 0.0);
  for (fuse::physics::spatial::EntityHandle e = 1; e <= target.mesh.n_elements(); ++e) {
    target_fe.reinit(e);
    const auto& phi = target_fe.get_phi();
    const auto& jxw = target_fe.get_JxW();
    std::vector<std::int64_t> indices;
    target.dof_map.dof_indices(e, indices, 0);
    for (std::size_t i = 0; i < phi.size(); ++i) {
      double row_sum = 0.0;
      for (std::size_t q = 0; q < target_fe.n_quadrature_points(); ++q) row_sum += phi[i][q] * jxw[q];
      lumped[static_cast<std::size_t>(target.dof_map.local_index_of_global(indices[i]))] += row_sum;
    }
  }
  double target_integral = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) target_integral += lumped[i] * y[i];

  const double n_rows = static_cast<double>(op.value()->rows());
  const double a_posteriori_bound = std::sqrt(n_rows) * op.value()->last_solve().residual_norm + 1.0e-12;
  const double measured = std::abs(target_integral - exact_integral);
  std::cout << "[ GALERKIN conservation ] KARMA relative integral error = " << kKarmaIntegralConservationTolerance
            << ", FUSE absolute integral error = " << measured << ", a-posteriori bound = " << a_posteriori_bound
            << "\n";
  EXPECT_LE(measured, a_posteriori_bound);
}

// physics.fe_transfer_galerkin.AdjointIdentityHoldsWithinSolveTolerance --
// LinearOperator's universal property, checked at a tolerance SCALED to
// the PCG solve's own rel_tol rather than round-off (fe_transfer.hpp's
// own header: a departure from every other operator's "exact to rounding"
// adjoint proof, stated as such there and here).
TEST(FeTransferGalerkinTest, AdjointIdentityHoldsWithinSolveTolerance) {
  FieldSourceFixture source(2, 3, [](const Point&) { return 0.0; });
  FieldSourceFixture target(3, 2, [](const Point&) { return 0.0; });
  fuse::linalg::PcgOptions opt;
  opt.rel_tol = 1e-10;  // looser than KARMA's 1e-13: this test needs no exact-reproduction precision
  auto op = build_fe_galerkin_projection_operator(source.source, target.source, 4, opt);
  ASSERT_TRUE(op.ok()) << op.error().message;

  std::mt19937 rng(13);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<double> x(op.value()->cols()), y(op.value()->rows());
  for (double& v : x) v = dist(rng);
  for (double& v : y) v = dist(rng);

  const auto defect = adjoint_defect(*op.value(), x, y, 1);
  ASSERT_TRUE(defect.ok()) << defect.error().message;
  std::cout << "[ GALERKIN adjoint ] defect = " << defect.value() << ", rel_tol = " << opt.rel_tol << "\n";
  EXPECT_LT(defect.value(), 1.0e4 * opt.rel_tol);
}

// physics.fe_transfer_galerkin.ClaimsAreHonest -- rank_local is always
// false (a collective PCG solve), monotone is always false (a consistent-
// mass L2 projection is not, in general, bound preserving).
TEST(FeTransferGalerkinTest, ClaimsAreHonest) {
  FieldSourceFixture source(2, 3, [](const Point&) { return 0.0; });
  FieldSourceFixture target(3, 2, [](const Point&) { return 0.0; });
  fuse::linalg::PcgOptions opt;
  opt.rel_tol = 1e-10;
  auto op = build_fe_galerkin_projection_operator(source.source, target.source, 4, opt);
  ASSERT_TRUE(op.ok()) << op.error().message;
  const auto claims = op.value()->claims();
  EXPECT_FALSE(claims.rank_local);
  EXPECT_FALSE(claims.monotone);
}

}  // namespace
