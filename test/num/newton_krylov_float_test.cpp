// SPDX-License-Identifier: BSD-3-Clause
// fuse::num::solve<T>(), the X5 stage of the S8 linalg track: templating
// the native Jacobian-free Newton-Krylov coupler (newton_krylov.hpp) over
// BasicDistVector<T>, T = float alongside the existing double behaviour.
//
// WHAT EACH SECTION CHECKS.
//   NewtonKrylovFloat.ConvergesOnADiagonalQuadraticSystem -- solve<float>()
//     on the SAME F(x)_i = x_i^2 - c_i system test/num/newton_krylov_test.cpp's
//     own Mffd.* rows use, at T = float: the driver reaches a named
//     Converged* status and the recomputed (double) residual is within a
//     derived float rounding bound.
//   NewtonKrylovFloat.BlockJacobiPreconditionerAppliesInFloat -- a
//     BasicBlockJacobiPreconditioner<float> built from two blocks, applied
//     directly, checked against the exact per-block inverse in float.
//   Mffd.ZeroDirectionIsSafeAndReturnsExactlyZeroAtFloat -- a regression
//     test for a bug caught by the first perlmutter build of this stage:
//     BasicMffdJacobianAction<float>::apply at v = 0 (gmres's own
//     bootstrapping call, reached on every Newton step) derived h from the
//     zero-division floor alone, a value easily past float's own
//     representable range; casting that overflowing h to float produced an
//     infinity, and `inf * 0.0 = NaN` in the following axpy corrupted the
//     solve from the very first iteration (observed: solve<float>()
//     diverged at iteration 0 on every call). Fixed by skipping the axpy
//     entirely at v = 0 (newton_krylov.cpp's own comment); this test
//     exercises the action directly, at an x large enough that h would
//     overflow float if cast, and checks jv is exactly zero with no NaN.
//   NewtonDefaults.* -- default_newton_atol<T>() matches krylov_defaults.hpp's
//     own (anchor / u_double) * u_T derivation exactly; default_newton_rtol/
//     stol<T>() instead match sqrt(u_T) (that same linear rescaling would
//     put float's rtol/stol above 1, see their own header comment);
//     double unchanged from the historical literals in every case.

#include "fuse/num/newton_krylov.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"

using fuse::Failure;
using fuse::Result;
using fuse::linalg::BasicDistVector;
using fuse::linalg::make_serial_exchanger;
using fuse::linalg::make_serial_reducer;
using fuse::num::BasicBlockJacobiPreconditioner;
using fuse::num::BasicMffdJacobianAction;
using fuse::num::BasicPreconditionerBlock;
using fuse::num::BasicResidualFn;
using fuse::num::default_mffd_error_rel;
using fuse::num::default_mffd_error_rel_for;
using fuse::num::default_newton_atol;
using fuse::num::default_newton_rtol;
using fuse::num::default_newton_stol;
using fuse::num::is_converged;
using fuse::num::NewtonKrylovOptions;
using fuse::num::NewtonResult;
using fuse::num::to_cstring;

namespace {

BasicDistVector<float> float_vec_sized(std::size_t n) {
  return BasicDistVector<float>(n, make_serial_exchanger(), make_serial_reducer());
}

BasicDistVector<float> float_vec_from(const std::vector<float>& v) {
  BasicDistVector<float> out = float_vec_sized(v.size());
  std::copy(v.begin(), v.end(), out.data());
  return out;
}

std::vector<float> to_std_float(const BasicDistVector<float>& v) {
  return std::vector<float>(v.data(), v.data() + v.owned_size());
}

/// F(x)_i = x_i^2 - c_i, the SAME closed-form system
/// test/num/newton_krylov_test.cpp's own Mffd.* rows use, over
/// BasicDistVector<float>.
BasicResidualFn<float> quadratic_residual(const std::vector<float>& c) {
  return [c](BasicDistVector<float>& x, BasicDistVector<float>& fx) -> Result<void> {
    for (std::size_t i = 0; i < x.owned_size(); ++i) {
      fx.data()[i] = x.data()[i] * x.data()[i] - c[i];
    }
    return Result<void>::success();
  };
}

}  // namespace

// ---------------------------------------------------------------------------
// solve<float>()
// ---------------------------------------------------------------------------

TEST(NewtonKrylovFloat, ConvergesOnADiagonalQuadraticSystem) {
  const std::vector<float> c = {4.0f, 9.0f, 16.0f};
  BasicDistVector<float> x = float_vec_from({2.5f, 3.5f, 4.5f});  // near sqrt(c)

  NewtonKrylovOptions opt;
  opt.atol = default_newton_atol<float>();
  opt.rtol = default_newton_rtol<float>();
  opt.stol = default_newton_stol<float>();
  // Naming `opt` explicitly bypasses solve<T>()'s own default-argument
  // expression (this file's header comment, "a caller that names opt
  // explicitly always gets exactly the values written there"), so
  // `opt.mffd.error_rel` must be set here too, not left at MffdOptions{}'s
  // own double-based default (sqrt(double epsilon)): at that value, the
  // differencing step is comparable to or smaller than the rounding noise
  // every float evaluation of F already carries, and the differenced
  // Jacobian action is dominated by noise rather than by J(x)v -- caught
  // by review, this file's own default_mffd_error_rel_for<T>() comment has
  // the full argument.
  opt.mffd.error_rel = default_mffd_error_rel_for<float>();
  opt.max_nonlinear_iterations = 50;
  opt.gmres.max_iterations = 200;

  Result<NewtonResult> r = fuse::num::solve<float>(quadratic_residual(c), x, nullptr, nullptr, opt);
  ASSERT_TRUE(r.ok());
  EXPECT_TRUE(is_converged(r.value().status)) << to_cstring(r.value().status);

  // The driver's own convergence tests (ConvergedRelative: norm_f_new <=
  // rtol * norm_f0; ConvergedStep: dx_norm <= stol * x_norm_prev) already
  // guarantee the residual reduction once a Converged* status is reached
  // -- checked here against the SAME default_newton_rtol<float>() the
  // solve above was configured with, with a small factor of slack for the
  // one step that may overshoot the test by up to its own step size.
  const double rel_residual = r.value().final_residual_norm / r.value().initial_residual_norm;
  const double rtol = default_newton_rtol<float>();
  std::printf("[ newton_krylov_float ] rel_residual=%.3e rtol=%.3e iterations=%d status=%s\n",
             rel_residual, rtol, r.value().iterations, to_cstring(r.value().status));
  EXPECT_LE(rel_residual, 10.0 * rtol);

  // Recomputed (double) residual from the float iterate agrees with what
  // the driver itself reported, confirming the float vectors actually
  // carried the solve (not silently promoted to double somewhere).
  const auto x_final = to_std_float(x);
  double sum_sq = 0.0, sum_sq_c = 0.0;
  for (std::size_t i = 0; i < c.size(); ++i) {
    const double xi = static_cast<double>(x_final[i]);
    const double ri = xi * xi - static_cast<double>(c[i]);
    sum_sq += ri * ri;
    sum_sq_c += static_cast<double>(c[i]) * static_cast<double>(c[i]);
  }
  constexpr double u_float = 0x1p-24;
  EXPECT_NEAR(std::sqrt(sum_sq), r.value().final_residual_norm, 10.0 * u_float * std::sqrt(sum_sq_c));
}

TEST(NewtonKrylovFloat, DivergedFunctionErrorIsReportedAtFloat) {
  BasicResidualFn<float> flaky = [](BasicDistVector<float>&, BasicDistVector<float>&) -> Result<void> {
    return Failure{"E-TEST-FLAKY", "deliberate failure"};
  };
  BasicDistVector<float> x = float_vec_from({1.0f});
  NewtonKrylovOptions opt;
  Result<NewtonResult> r = fuse::num::solve<float>(flaky, x, nullptr, nullptr, opt);
  ASSERT_TRUE(r.ok());
  EXPECT_EQ(r.value().status, fuse::num::NewtonStatus::DivergedFunctionError);
}

// ---------------------------------------------------------------------------
// BasicBlockJacobiPreconditioner<float>
// ---------------------------------------------------------------------------

TEST(NewtonKrylovFloat, BlockJacobiPreconditionerAppliesInFloat) {
  // Two blocks, each a scaled identity: block 0 (offset 0, length 2) is
  // 1/2 * I, block 1 (offset 2, length 1) is 1/5 * I.
  std::vector<BasicPreconditionerBlock<float>> blocks;
  blocks.push_back({0, 2, [](std::span<const float> r, std::span<float> z) -> Result<void> {
                     for (std::size_t i = 0; i < r.size(); ++i) z[i] = r[i] * 0.5f;
                     return Result<void>::success();
                   }});
  blocks.push_back({2, 1, [](std::span<const float> r, std::span<float> z) -> Result<void> {
                     for (std::size_t i = 0; i < r.size(); ++i) z[i] = r[i] * 0.2f;
                     return Result<void>::success();
                   }});
  auto built = BasicBlockJacobiPreconditioner<float>::from_blocks(std::move(blocks), 3);
  ASSERT_TRUE(built.ok()) << built.error().message;

  BasicDistVector<float> r = float_vec_from({10.0f, 20.0f, 30.0f});
  BasicDistVector<float> z = float_vec_sized(3);
  ASSERT_TRUE(built.value().apply(r, z).ok());
  EXPECT_FLOAT_EQ(z.data()[0], 5.0f);
  EXPECT_FLOAT_EQ(z.data()[1], 10.0f);
  EXPECT_FLOAT_EQ(z.data()[2], 6.0f);
}

TEST(NewtonKrylovFloat, BlockJacobiPreconditionerRefusesAGapOrOverlap) {
  std::vector<BasicPreconditionerBlock<float>> blocks;
  blocks.push_back({0, 2, [](std::span<const float>, std::span<float>) { return Result<void>::success(); }});
  // Gap: block covering [3, 4) leaves [2, 3) uncovered for n = 4.
  blocks.push_back({3, 1, [](std::span<const float>, std::span<float>) { return Result<void>::success(); }});
  auto built = BasicBlockJacobiPreconditioner<float>::from_blocks(std::move(blocks), 4);
  ASSERT_FALSE(built.ok());
  EXPECT_EQ(built.error().code, "E-NEWTON-PRECOND-COVERAGE");
}

// ---------------------------------------------------------------------------
// Regression: the zero-direction MFFD call must not overflow T.
// ---------------------------------------------------------------------------

TEST(Mffd, ZeroDirectionIsSafeAndReturnsExactlyZeroAtFloat) {
  // x large enough that h = error_rel * sqrt(1 + ||x||) / min_direction_norm
  // is, as for any x, astronomically larger than float's own max (~3.4e38)
  // -- min_direction_norm's own scale (a smallest-NORMAL-double times a
  // margin) dominates regardless of ||x||, so this reproduces the bug for
  // any nonzero problem, not a specially chosen one.
  const std::vector<float> c = {4.0f, 9.0f};
  BasicDistVector<float> x = float_vec_from({3.0f, 1.0f});
  BasicDistVector<float> fx = float_vec_sized(2);
  ASSERT_TRUE(quadratic_residual(c)(x, fx).ok());

  BasicMffdJacobianAction<float> mffd(quadratic_residual(c));
  mffd.set_point(x, fx);
  BasicDistVector<float> v = float_vec_sized(2);  // zero by construction
  v.set_zero();
  BasicDistVector<float> jv = float_vec_sized(2);
  ASSERT_TRUE(mffd.apply(v, jv).ok());

  ASSERT_EQ(mffd.trace().size(), 1u);
  const double h = mffd.trace().front().h;
  // h itself is still computed and recorded exactly as for T = double
  // (positive, finite) -- only casting it to T is skipped; see this file's
  // own NewtonKrylovFloat.ConvergesOnADiagonalQuadraticSystem fix.
  EXPECT_TRUE(std::isfinite(h));
  EXPECT_GT(h, 0.0);
  EXPECT_GT(h, static_cast<double>(std::numeric_limits<float>::max()))
      << "this case is only a meaningful regression test if h would have overflowed float";
  EXPECT_EQ(jv.data()[0], 0.0f);
  EXPECT_EQ(jv.data()[1], 0.0f);
  EXPECT_FALSE(std::isnan(jv.data()[0]));
  EXPECT_FALSE(std::isnan(jv.data()[1]));
}

// ---------------------------------------------------------------------------
// Default tolerances, scaled by unit roundoff like krylov_defaults.hpp.
// ---------------------------------------------------------------------------

TEST(NewtonDefaults, AtolDoubleIsTheHistoricalLiteralUnchanged) {
  EXPECT_EQ(default_newton_atol<double>(), 1e-50);
}
TEST(NewtonDefaults, RtolDoubleIsTheHistoricalLiteralUnchanged) {
  EXPECT_EQ(default_newton_rtol<double>(), 1e-8);
}
TEST(NewtonDefaults, StolDoubleIsTheHistoricalLiteralUnchanged) {
  EXPECT_EQ(default_newton_stol<double>(), 1e-8);
}

TEST(NewtonDefaults, MffdErrorRelDoubleMatchesTheUntemplatedFunctionExactly) {
  EXPECT_EQ(default_mffd_error_rel_for<double>(), default_mffd_error_rel());
}
TEST(NewtonDefaults, MffdErrorRelFloatMatchesSqrtEpsilonDirectly) {
  // sqrt(numeric_limits<float>::epsilon()) directly, NOT a rescaling of
  // the double value (this function's own header comment): a differencing
  // step scaled from double's own, far tighter noise floor would be
  // comparable to or smaller than the noise every float evaluation of F
  // already carries. Full epsilon (2^-23), not the halved "unit roundoff"
  // default_newton_rtol<T>() uses -- default_mffd_error_rel() itself
  // (the T = double case) is sqrt(full double epsilon), not sqrt(u_double).
  constexpr double eps_float = 0x1p-23;
  const double expected = std::sqrt(eps_float);
  EXPECT_EQ(default_mffd_error_rel_for<float>(), expected);
  EXPECT_GT(default_mffd_error_rel_for<float>(), default_mffd_error_rel());
}

TEST(NewtonDefaults, AtolFloatMatchesTheDerivedFormulaExactly) {
  // atol's double literal (1e-50) is already far below u_double, so the
  // SAME linear (anchor / u_double) * u_T rescaling krylov_defaults.hpp
  // uses stays sensible (and tiny) for float too.
  constexpr double u_double = 0x1p-53;
  constexpr double u_float = 0x1p-24;
  const double expected = (1e-50 / u_double) * u_float;
  EXPECT_EQ(default_newton_atol<float>(), expected);
  EXPECT_LT(default_newton_atol<float>(), 1.0);
}
TEST(NewtonDefaults, RtolFloatMatchesSqrtUnitRoundoffNotALinearRescaling) {
  // rtol/stol's own double literal (1e-8) is a "sqrt(eps)"-scale
  // heuristic, not epsilon-anchored the way krylov_defaults.hpp's rel_tol
  // literal is -- linearly rescaling it by u_float / u_double (~2^29)
  // would give ~5.4, a relative tolerance ABOVE 1 that can never be
  // satisfied. default_newton_rtol<float>() must therefore equal
  // sqrt(u_float), comfortably below 1, not that blown-up value.
  constexpr double u_float = 0x1p-24;
  const double expected = std::sqrt(u_float);
  EXPECT_EQ(default_newton_rtol<float>(), expected);
  EXPECT_LT(default_newton_rtol<float>(), 1.0);
}
TEST(NewtonDefaults, StolFloatMatchesSqrtUnitRoundoffNotALinearRescaling) {
  constexpr double u_float = 0x1p-24;
  const double expected = std::sqrt(u_float);
  EXPECT_EQ(default_newton_stol<float>(), expected);
  EXPECT_LT(default_newton_stol<float>(), 1.0);
}
