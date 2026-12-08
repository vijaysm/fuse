// SPDX-License-Identifier: BSD-3-Clause
// Figure driver for docs/user/linear-algebra.md: records the
// Newton-Krylov residual history (fuse::num::solve) for T = double and
// T = float on the same arctangent system docs/user/linear-algebra.md's
// own worked example uses, F(x)_i = atan(x_i) - atan(c_i), starting far
// from the root. No change to any library source, test or example:
// this links an already-built, installed FUSE through
// find_package(fuse-coupler).
//
// Usage: ./solvers_newton_krylov_driver <out_csv>
//
// Output columns: element_type,iteration,norm_f,eta,gmres_iterations,line_search_lambda

#include <Kokkos_Core.hpp>

#include "fuse/base/error.hpp"
#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"
#include "fuse/num/newton_krylov.hpp"

#include <cmath>
#include <fstream>
#include <string>
#include <vector>

template <class T>
void run_one(std::ofstream& out) {
  using namespace fuse::num;
  using fuse::linalg::BasicDistVector;

  const std::vector<double> c = {0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 3.0, 0.25};
  auto reducer = fuse::linalg::make_serial_reducer();
  auto exchanger = fuse::linalg::make_serial_exchanger();

  BasicResidualFn<T> residual = [&](BasicDistVector<T>& u, BasicDistVector<T>& fu) -> fuse::Result<void> {
    for (std::size_t i = 0; i < c.size(); ++i) {
      const double ui = static_cast<double>(u.data()[i]);
      fu.data()[i] = static_cast<T>(std::atan(ui) - std::atan(c[i]));
    }
    return fuse::Result<void>::success();
  };

  BasicDistVector<T> u(c.size(), exchanger, reducer);
  for (std::size_t i = 0; i < c.size(); ++i) u.data()[i] = static_cast<T>(20.0);  // far from the root

  // opt omitted entirely: atol/rtol/stol/gmres.rel_tol come from
  // default_newton_atol<T>()/default_newton_rtol<T>()/default_newton_stol<T>()/
  // fuse::linalg::default_rel_tol<T>() -- the point of this figure.
  auto nr = solve<T>(residual, u, /*precond_apply=*/nullptr, /*refresh_precond=*/nullptr);
  const char* type_name = std::is_same_v<T, float> ? "float" : "double";
  if (!nr.ok()) {
    std::fprintf(stderr, "T=%s: solve() failed: %s\n", type_name, nr.error().message.c_str());
    return;
  }
  const NewtonResult& res = nr.value();
  std::printf("newton T=%s: %s in %d steps, |F| %.6e -> %.6e\n", type_name, to_cstring(res.status), res.iterations,
             res.initial_residual_norm, res.final_residual_norm);
  for (const NewtonIterationRecord& rec : res.trace) {
    out << type_name << "," << rec.iteration << "," << rec.norm_f << "," << rec.eta << "," << rec.gmres_iterations
        << "," << rec.line_search_lambda << "\n";
  }
}

int main(int argc, char** argv) {
  fuse::initialize();
  Kokkos::ScopeGuard kokkos_guard(argc, argv);

  const std::string out_path = (argc > 1) ? argv[1] : "newton_krylov_residuals.csv";
  std::ofstream out(out_path, std::ios::out | std::ios::trunc);
  out << "element_type,iteration,norm_f,eta,gmres_iterations,line_search_lambda\n";

  run_one<double>(out);
  run_one<float>(out);
  return 0;
}
