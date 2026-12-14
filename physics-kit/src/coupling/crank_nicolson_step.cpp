// SPDX-License-Identifier: BSD-3-Clause
#include "fuse_physics/coupling/crank_nicolson_step.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace fuse::physics::fe {

namespace {

/// Solves `a x = b` in place (`a` row-major n x n, destroyed; `b` becomes
/// `x`) by Gaussian elimination with partial pivoting (the largest-magnitude
/// candidate in column k, at or below row k, is swapped into the pivot
/// position). Returns false on a numerically singular pivot (the pivot
/// magnitude, AFTER partial pivoting but with no further row/column scaling,
/// is below the fixed absolute threshold `tiny`), leaving `a`/`b` partially
/// reduced -- the caller treats that as a Newton step failure, never as a
/// solution.
[[nodiscard]] bool solve_dense_linear_system(std::vector<double>& a, std::vector<double>& b,
                                             std::size_t n) {
  const double tiny = 1e-300;
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t pivot_row = k;
    double pivot_value = std::fabs(a[k * n + k]);
    for (std::size_t i = k + 1; i < n; ++i) {
      const double v = std::fabs(a[i * n + k]);
      if (v > pivot_value) {
        pivot_value = v;
        pivot_row = i;
      }
    }
    if (pivot_value < tiny) return false;
    if (pivot_row != k) {
      for (std::size_t j = 0; j < n; ++j) std::swap(a[k * n + j], a[pivot_row * n + j]);
      std::swap(b[k], b[pivot_row]);
    }
    const double pivot = a[k * n + k];
    for (std::size_t i = k + 1; i < n; ++i) {
      const double factor = a[i * n + k] / pivot;
      if (factor == 0.0) continue;
      for (std::size_t j = k; j < n; ++j) a[i * n + j] -= factor * a[k * n + j];
      b[i] -= factor * b[k];
    }
  }
  for (std::size_t ii = 0; ii < n; ++ii) {
    const std::size_t i = n - 1 - ii;
    double sum = b[i];
    for (std::size_t j = i + 1; j < n; ++j) sum -= a[i * n + j] * b[j];
    b[i] = sum / a[i * n + i];
  }
  return true;
}

[[nodiscard]] double inf_norm(const std::vector<double>& v) {
  double m = 0.0;
  for (const double x : v) m = std::max(m, std::fabs(x));
  return m;
}

}  // namespace

Result<CrankNicolsonStepResult> crank_nicolson_step(const DiffusionReactionSystem& system,
                                                    double t_old, double t_new,
                                                    const std::vector<double>& u_old,
                                                    std::vector<double>& u,
                                                    const CrankNicolsonOptions& options) {
  const std::size_t n = system.dof_map().n_dofs();
  if (u_old.size() != n || u.size() != n) {
    return Failure{"E-PHYSICS-CN-SIZE",
                   "crank_nicolson_step: expected size " + std::to_string(n) +
                       ", got u_old=" + std::to_string(u_old.size()) +
                       " u=" + std::to_string(u.size())};
  }
  const double h = t_new - t_old;
  if (!(h > 0.0) || !std::isfinite(h)) {
    return Failure{"E-PHYSICS-CN-INTERVAL",
                   "crank_nicolson_step: t_new must exceed t_old (h=" + std::to_string(h) + ")"};
  }

  std::vector<double> f_old(n);
  if (auto r = system.rhs(t_old, std::span<const double>(u_old), std::span<double>(f_old)); !r.ok())
    return r.error();
  std::vector<double> m_u_old(n);
  if (auto r = system.mass(std::span<const double>(u_old), std::span<double>(m_u_old)); !r.ok())
    return r.error();

  // residual(u) = M*(u - u_old)/h - 0.5*(f_old + f(t_new, u))
  const auto residual_of = [&](const std::vector<double>& trial, std::vector<double>& out) -> Result<void> {
    std::vector<double> m_u(n), f_new(n);
    if (auto r = system.mass(std::span<const double>(trial), std::span<double>(m_u)); !r.ok()) return r.error();
    if (auto r = system.rhs(t_new, std::span<const double>(trial), std::span<double>(f_new)); !r.ok())
      return r.error();
    for (std::size_t i = 0; i < n; ++i)
      out[i] = (m_u[i] - m_u_old[i]) / h - 0.5 * (f_old[i] + f_new[i]);
    return Result<void>::success();
  };

  std::vector<double> res(n);
  if (auto r = residual_of(u, res); !r.ok()) return r.error();
  const double initial_norm = inf_norm(res);
  double norm = initial_norm;

  CrankNicolsonStepResult out;
  out.initial_residual_norm = initial_norm;

  std::vector<double> jac(n * n);
  std::vector<double> perturbed = u;
  std::vector<double> res_perturbed(n);
  std::vector<double> step(n);

  int iteration = 0;
  for (; iteration < options.max_newton_iterations; ++iteration) {
    if (norm <= std::max(options.atol, options.rtol * initial_norm)) break;

    // Forward-differenced Jacobian, one column (one dof perturbation) at a
    // time -- O(n) residual evaluations, each O(n) work inside
    // rhs()/mass(), so O(n^2) total per Newton step; negligible next to the
    // O(n^3) dense solve below for the problem sizes this function targets
    // (see this file's own header comment).
    for (std::size_t k = 0; k < n; ++k) {
      const double step_k = options.relative_difference_step * std::max(1.0, std::fabs(u[k]));
      perturbed = u;
      perturbed[k] += step_k;
      if (auto r = residual_of(perturbed, res_perturbed); !r.ok()) return r.error();
      for (std::size_t i = 0; i < n; ++i) jac[i * n + k] = (res_perturbed[i] - res[i]) / step_k;
    }

    for (std::size_t i = 0; i < n; ++i) step[i] = -res[i];
    std::vector<double> jac_copy = jac;
    if (!solve_dense_linear_system(jac_copy, step, n)) {
      return Failure{"E-PHYSICS-CN-SINGULAR",
                     "crank_nicolson_step: the differenced Jacobian is numerically singular at "
                     "Newton iteration " + std::to_string(iteration)};
    }
    for (std::size_t i = 0; i < n; ++i) u[i] += step[i];
    if (auto r = residual_of(u, res); !r.ok()) return r.error();
    norm = inf_norm(res);
  }

  out.newton_iterations = iteration;
  out.final_residual_norm = norm;
  if (norm > std::max(options.atol, options.rtol * initial_norm)) {
    return Failure{"E-PHYSICS-CN-DIVERGED",
                   "crank_nicolson_step: Newton iteration did not converge in " +
                       std::to_string(options.max_newton_iterations) + " steps (final residual " +
                       std::to_string(norm) + ", tolerance " +
                       std::to_string(std::max(options.atol, options.rtol * initial_norm)) + ")"};
  }
  return out;
}

}  // namespace fuse::physics::fe
