// SPDX-License-Identifier: BSD-3-Clause
// Figure driver for docs/user/physics-kit.md: measures the temporal order
// of fuse_physics::fe::advance_operator_split() under Lie and Strang
// splitting, re-running the SAME homogeneous-field problem
// physics-kit/test/gray_scott_operator_split_test.cpp measures against
// (an RK4 integration of the reduced 0-D kinetics u' = -u v^2, v' = u v^2,
// which a spatially uniform Gray-Scott field reduces to exactly on this
// system -- see gray_scott_species.hpp's own header comment). No change to
// any library source, test or example: this links an already-built,
// installed FUSE through find_package(fuse-coupler).
//
// Usage: ./solvers_gray_scott_splitting_driver <out_csv>
//
// Output columns: scheme,dt,error,total_newton_iterations

#include <Kokkos_Core.hpp>

#include "fuse/base/error.hpp"
#include "fuse_physics/coupling/gray_scott_species.hpp"
#include "fuse_physics/coupling/operator_split.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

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

// Classical RK4 of u' = -u v^2, v' = u v^2 from (u0, v0) to final_time at
// step dt -- the same reference upstream/karma's own homogeneous_reference()
// computes, and the same one
// physics-kit/test/gray_scott_operator_split_test.cpp's own rk4_reference()
// computes, restated here against the identical right-hand side.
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

int main(int argc, char** argv) {
  fuse::initialize();
  Kokkos::ScopeGuard kokkos_guard(argc, argv);

  const std::string out_path = (argc > 1) ? argv[1] : "gray_scott_splitting.csv";
  std::ofstream out(out_path, std::ios::out | std::ios::trunc);
  out << "scheme,dt,error,total_newton_iterations\n";

  constexpr double kFinalTime = 0.05;
  const std::vector<double> steps{0.025, 0.0125, 0.00625, 0.003125};

  for (SplitScheme scheme : {SplitScheme::Lie, SplitScheme::Strang}) {
    const char* scheme_name = (scheme == SplitScheme::Lie) ? "lie" : "strang";
    for (const double dt : steps) {
      GrayScottSpeciesSystem u(GrayScottSpecies::U, baseline_parameters());
      GrayScottSpeciesSystem v(GrayScottSpecies::V, baseline_parameters());
      u.set_uniform_state(1.0);
      v.set_uniform_state(0.2);

      const int n_steps = static_cast<int>(std::llround(kFinalTime / dt));
      double t = 0.0;
      int total_newton_iterations = 0;
      bool ok = true;
      for (int n = 0; n < n_steps; ++n) {
        const auto r = advance_operator_split(scheme, u, v, t, t + dt);
        if (!r.ok()) {
          std::fprintf(stderr, "advance_operator_split failed at step %d: %s\n", n, r.error().message.c_str());
          ok = false;
          break;
        }
        total_newton_iterations += r.value();
        t += dt;
      }
      if (!ok) continue;

      const auto exact = rk4_reference(1.0, 0.2, kFinalTime, 1e-5);
      const double error = std::hypot(u.representative_state() - exact[0], v.representative_state() - exact[1]);
      out << scheme_name << "," << dt << "," << error << "," << total_newton_iterations << "\n";
      std::printf("%s dt=%g error=%.6e newton_iterations=%d\n", scheme_name, dt, error, total_newton_iterations);
    }
  }
  return 0;
}
