// SPDX-License-Identifier: BSD-3-Clause
// physics.gray_scott_operator_split -- temporal order of
// fuse_physics::fe::advance_operator_split() (operator_split.hpp) on the
// SAME problem upstream/karma's own gray_scott_operator_split_test.C
// `temporal()` function measures: Gray-Scott kinetics with feed_rate =
// kill_rate = diffusion = 0 (GrayScottParameters, gray_scott_species.hpp),
// a HOMOGENEOUS initial state u0 = 1, v0 = 0.2, and the IDENTICAL RK4
// reference integration of the resulting 0-D reaction ODE
//   u' = -u v^2, v' = u v^2
// at a reference step 1e-5 to final time 0.05 -- see gray_scott_species.hpp's
// own header comment for why a spatially uniform field reduces EXACTLY to
// this ODE on ANY mesh, which is what removes spatial discretisation error
// from this measurement, exactly as upstream's own "exact_constant_exchange"
// hook does by a different route (forcing the coupling transfer itself to
// be the exact spatial average).
//
// KARMA's own test asserts: errors strictly decreasing across four halvings
// of the macro step (.025, .0125, .00625, .003125), and every measured rate
// at or above 0.85 (Lie, first order) or 1.8 (Strang, second order) --
// upstream/karma's test/gray_scott_operator_split_test.C `temporal()`'s own
// thresholds. This test reproduces both checks unchanged and additionally
// RECORDS the measured errors/rates/iteration counts (RecordProperty) for
// the S8.2 KARMA-baseline table, since KARMA's own test only prints them.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "fuse_physics/coupling/gray_scott_species.hpp"
#include "fuse_physics/coupling/operator_split.hpp"

namespace {

using fuse::physics::fe::advance_operator_split;
using fuse::physics::fe::GrayScottParameters;
using fuse::physics::fe::GrayScottSpecies;
using fuse::physics::fe::GrayScottSpeciesSystem;
using fuse::physics::fe::SplitScheme;

GrayScottParameters baseline_parameters() {
  GrayScottParameters p;
  p.diffusion_u = 0.0;
  p.diffusion_v = 0.0;
  p.feed_rate = 0.0;
  p.kill_rate = 0.0;
  return p;
}

/// Classical RK4 of u' = -u v^2, v' = u v^2 (the baseline_parameters() Gray-
/// Scott kinetics) from (u0, v0) to `final_time` at step `dt` -- the SAME
/// reference upstream/karma's own homogeneous_reference() computes, restated
/// here against the identical right-hand side.
std::array<double, 2> rk4_reference(double u0, double v0, double final_time, double dt) {
  std::array<double, 2> y{u0, v0};
  const int steps = static_cast<int>(std::llround(final_time / dt));
  const auto rhs = [](const std::array<double, 2>& x) -> std::array<double, 2> {
    const double uvv = x[0] * x[1] * x[1];
    return {-uvv, uvv};
  };
  for (int n = 0; n < steps; ++n) {
    const auto k1 = rhs(y);
    const auto k2 = rhs({y[0] + 0.5 * dt * k1[0], y[1] + 0.5 * dt * k1[1]});
    const auto k3 = rhs({y[0] + 0.5 * dt * k2[0], y[1] + 0.5 * dt * k2[1]});
    const auto k4 = rhs({y[0] + dt * k3[0], y[1] + dt * k3[1]});
    for (int i = 0; i < 2; ++i) y[i] += dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0;
  }
  return y;
}

double convergence_rate(double coarse, double fine) { return std::log(coarse / fine) / std::log(2.0); }

struct SplitRun {
  double error = 0.0;
  int total_newton_iterations = 0;
};

/// Runs `scheme` from t=0 to `final_time` with macro step `dt`, u0=1, v0=0.2,
/// and returns the error against rk4_reference() plus the total Newton
/// iteration count crank_nicolson_step() took across every sub-step (U and
/// V combined) -- the "iteration counts" half of this test's own measured
/// baseline.
SplitRun run_split(SplitScheme scheme, double final_time, double dt) {
  GrayScottSpeciesSystem u(GrayScottSpecies::U, baseline_parameters());
  GrayScottSpeciesSystem v(GrayScottSpecies::V, baseline_parameters());
  u.set_uniform_state(1.0);
  v.set_uniform_state(0.2);

  const int steps = static_cast<int>(std::llround(final_time / dt));
  double t = 0.0;
  int total_newton_iterations = 0;
  for (int n = 0; n < steps; ++n) {
    const auto r = advance_operator_split(scheme, u, v, t, t + dt);
    if (!r.ok()) {
      ADD_FAILURE() << "advance_operator_split failed at step " << n << ": " << r.error().message;
      return {};
    }
    total_newton_iterations += r.value();
    t += dt;
  }

  const auto exact = rk4_reference(1.0, 0.2, final_time, 1e-5);
  const double error = std::hypot(u.representative_state() - exact[0], v.representative_state() - exact[1]);
  return {error, total_newton_iterations};
}

void temporal_order(SplitScheme scheme, double minimum_rate, const char* scheme_name) {
  constexpr double kFinalTime = 0.05;
  const std::vector<double> steps{0.025, 0.0125, 0.00625, 0.003125};
  std::vector<double> errors;
  std::vector<int> iteration_counts;
  for (const double dt : steps) {
    const SplitRun run = run_split(scheme, kFinalTime, dt);
    errors.push_back(run.error);
    iteration_counts.push_back(run.total_newton_iterations);
  }
  std::string iteration_list;
  for (int c : iteration_counts) iteration_list += std::to_string(c) + " ";
  ::testing::Test::RecordProperty(std::string(scheme_name) + "_total_newton_iterations", iteration_list);
  std::printf("%s total_newton_iterations (per level, coarsest to finest) %s\n", scheme_name,
             iteration_list.c_str());

  std::vector<double> rates;
  for (std::size_t i = 1; i < errors.size(); ++i) rates.push_back(convergence_rate(errors[i - 1], errors[i]));

  std::string error_list, rate_list;
  for (double e : errors) error_list += std::to_string(e) + " ";
  for (double r : rates) rate_list += std::to_string(r) + " ";
  std::printf("%s errors %s\n%s rates %s\n", scheme_name, error_list.c_str(), scheme_name,
             rate_list.c_str());
  ::testing::Test::RecordProperty(std::string(scheme_name) + "_errors", error_list);
  ::testing::Test::RecordProperty(std::string(scheme_name) + "_rates", rate_list);

  for (std::size_t i = 1; i < errors.size(); ++i) {
    EXPECT_LT(errors[i], errors[i - 1]) << scheme_name << ": error did not decrease at step " << i;
  }
  for (double r : rates) {
    EXPECT_TRUE(std::isfinite(r) && r >= minimum_rate)
        << scheme_name << ": rate " << r << " below threshold " << minimum_rate;
  }
}

}  // namespace

// upstream/karma's own gray_scott_operator_split_test.C `temporal(SplitScheme::Lie)`:
// minimum_rate 0.85 (first order).
TEST(GrayScottOperatorSplitTest, LieSplittingIsAtLeastFirstOrder) {
  temporal_order(SplitScheme::Lie, 0.85, "lie");
}

// upstream/karma's own `temporal(SplitScheme::Strang)`: minimum_rate 1.8
// (second order).
TEST(GrayScottOperatorSplitTest, StrangSplittingIsAtLeastSecondOrder) {
  temporal_order(SplitScheme::Strang, 1.8, "strang");
}
