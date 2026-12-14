// SPDX-License-Identifier: BSD-3-Clause
// Figure driver for docs/user/integrators.md and docs/user/physics-kit.md:
// measures error vs. step size for fuse::num's DIRK and Rosenbrock
// integrators on a scalar ODE with a known exact solution, and for
// physics-kit's Crank-Nicolson transient (crank_nicolson_step, through
// fuse_physics::fe::DiffusionReactionSystem) on the manufactured
// reaction-diffusion problem physics-kit/test/diffusion_reaction_transient_test.cpp
// also uses. No change to any library source, test or example: this links
// an already-built, installed FUSE through find_package(fuse-coupler).
//
// Usage: ./solvers_temporal_order_driver <out_csv>
//
// Output columns: method,order,dt,error

#include <Kokkos_Core.hpp>

#include "fuse/base/error.hpp"
#include "fuse/num/butcher_tableau.hpp"
#include "fuse/num/dirk_integrator.hpp"
#include "fuse/num/newton_krylov.hpp"
#include "fuse/num/rosenbrock_integrator.hpp"

#include "fuse_physics/coupling/crank_nicolson_step.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/boundary_condition.hpp"
#include "fuse_physics/fe/diffusion_reaction_system.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/spatial/domain.hpp"
#include "fuse_physics/spatial/mesh.hpp"

#include <cmath>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

constexpr double kPi = 3.14159265358979323846;

// --- Part A: scalar ODE y' = -y^2, y(0) = 1, exact y(t) = 1/(1+t). ---
// DIRK (ESDIRK3(2)4L[2]SA, order 3) and Rosenbrock (ROS3P, order 3), fixed
// step, no controller -- the plain error-vs-dt measurement
// docs/user/integrators.md's own worked example introduces informally.
// GENUINELY NONLINEAR (not the linear y' = -y): for that affine problem
// every DIRK stage's Newton-Krylov solve lands on the exact root in one
// step, bringing the stage residual to machine zero immediately, which
// make the attainable-accuracy check on the differenced linear solve
// (linear-algebra.md's own "Attainable accuracy" section) misread the
// already-converged 0/0 reduction as DivergedLinearSolve; the quadratic
// right-hand side below gives the Newton-Krylov solver genuine nonlinear
// work at every stage and step size, which is the case this figure means
// to show.
void run_scalar_ode(std::ofstream& out) {
  using namespace fuse::num;

  TemporalProblem<double> decay;
  decay.dimension = 1;
  decay.rhs = [](double, std::span<const double> y, std::span<double> out) {
    out[0] = -y[0] * y[0];
    return fuse::Result<void>::success();
  };
  // Exact Jacobian action: d/dy(-y^2) = -2y, so J v = -2 y v.
  decay.jacobian_action = [](double, std::span<const double> y, std::span<const double> v, std::span<double> out) {
    out[0] = -2.0 * y[0] * v[0];
    return fuse::Result<void>::success();
  };

  const std::vector<double> steps = {0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625};
  const double t_final = 1.0;
  const double exact = 1.0 / (1.0 + t_final);

  // dirk_options() of diffusion_reaction_transient_test.cpp: rtol=1e-10,
  // everything else at its default. DirkIntegrator always differences
  // rhs for its Newton Jacobian action (jacobian_action is read by
  // RosenbrockIntegrator only, integrators.md), so a tolerance tighter
  // than that finite difference's own accuracy is refused, not met.
  NewtonKrylovOptions dirk_opt;
  dirk_opt.rtol = 1e-10;

  for (const double h : steps) {
    DirkIntegrator<double> integrator(esdirk324l2sa_tableau(), dirk_opt);
    std::vector<double> y{1.0};
    double t = 0.0;
    const int n_steps = static_cast<int>(std::llround(t_final / h));
    bool ok = true;
    for (int s = 0; s < n_steps; ++s) {
      auto r = integrator.step(decay, t, h, std::span<double>(y));
      if (!r.ok()) { std::fprintf(stderr, "esdirk324l2sa step failed at h=%g: %s\n", h, r.error().message.c_str()); ok = false; break; }
      t = r.value().t_new;
    }
    if (ok) out << "esdirk324l2sa,3," << h << "," << std::fabs(y[0] - exact) << "\n";
  }

  for (const double h : steps) {
    RosenbrockIntegrator<double> integrator(ros3p_tableau(), /*step_rtol=*/1e-10, /*stage_tolerance_factor=*/1e-2);
    std::vector<double> y{1.0};
    double t = 0.0;
    const int n_steps = static_cast<int>(std::llround(t_final / h));
    bool ok = true;
    for (int s = 0; s < n_steps; ++s) {
      auto r = integrator.step(decay, t, h, std::span<double>(y));
      if (!r.ok()) { std::fprintf(stderr, "ros3p step failed at h=%g: %s\n", h, r.error().message.c_str()); ok = false; break; }
      t = r.value().t_new;
    }
    if (ok) out << "ros3p,3," << h << "," << std::fabs(y[0] - exact) << "\n";
  }
}

// --- Part B: physics-kit Crank-Nicolson on a manufactured reaction-
// diffusion problem, the SAME smooth_problem() diffusion_reaction_
// transient_test.cpp measures SDIRK22/Kutta22/ROS22 on: u =
// exp(-t)(1 + sin(pi x) sin(pi y)) on the unit square, diffusion 1, no
// reaction, Q1 elements, Dirichlet on all four sides. Measured by
// SELF-CONVERGENCE on this one mesh, the same way
// diffusion_reaction_transient_test.cpp measures SDIRK22/Kutta22/ROS22:
// the states obtained with n and 2n steps to the same final time share
// their spatial discretisation error exactly (same mesh), so the
// difference d_k = ||y_k - y_(2k)|| isolates the temporal error alone --
// comparing each state directly against the exact nodal solution instead
// would plot the sum of a dt-independent spatial term and the temporal
// term, not the temporal order this figure is about.
void run_physics_kit_crank_nicolson(std::ofstream& out) {
  using fuse::physics::Point;
  using fuse::physics::fe::BasisContinuity;
  using fuse::physics::fe::BasisRegistry;
  using fuse::physics::fe::BoundaryCondition;
  using fuse::physics::fe::BoundaryConditionKind;
  using fuse::physics::fe::BoundaryId;
  using fuse::physics::fe::CellFamily;
  using fuse::physics::fe::DiffusionReactionSystem;
  using fuse::physics::fe::DofMap;
  using fuse::physics::fe::FieldBasisFamily;
  using fuse::physics::fe::GeometryVariant;
  using fuse::physics::fe::Variable;
  using fuse::physics::spatial::Domain;
  using fuse::physics::spatial::Mesh;
  using fuse::physics::spatial::Shape;

  auto exact = [](const Point& x, double t) { return std::exp(-t) * (1.0 + std::sin(kPi * x.x) * std::sin(kPi * x.y)); };
  auto boundary = [](const Point&, double t) { return std::exp(-t); };
  auto boundary_rate = [](const Point&, double t) { return -std::exp(-t); };
  auto forcing = [](const Point& x, double t) {
    return -std::exp(-t) + (2.0 * kPi * kPi - 1.0) * std::exp(-t) * std::sin(kPi * x.x) * std::sin(kPi * x.y);
  };

  const unsigned n = 4;  // same mesh resolution as the test's own temporal-order rows
  Mesh mesh(2);
  mesh.generate_2d_box(n, n, Point(0, 0, 0), Point(1, 1, 0));
  BasisRegistry registry;
  DofMap dof_map(mesh, {Variable{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1}}, registry);
  Domain domain(2, Shape::Square, 1.0, 1.0, 0.0, false);
  DiffusionReactionSystem system(
      mesh, domain, dof_map,
      registry.create({CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG}),
      GeometryVariant::Quad4, /*quadrature_degree=*/4);
  system.set_forcing(forcing);
  for (const auto id : {BoundaryId::XMin, BoundaryId::XMax, BoundaryId::YMin, BoundaryId::YMax}) {
    BoundaryCondition bc;
    bc.kind = BoundaryConditionKind::Dirichlet;
    bc.value = boundary;
    bc.value_time_derivative = boundary_rate;
    system.set_boundary_condition(id, bc);
  }
  system.initialize();

  std::vector<double> y0;
  system.project_initial_condition([&](const Point& x) { return exact(x, 0.0); }, y0);

  const double t_final = 0.1;
  const int first_steps = 4;
  const int levels = 6;  // n_steps = first_steps * 2^k, k = 0 .. levels-1

  auto run = [&](int n_steps) {
    std::vector<double> u = y0;
    double t = 0.0;
    const double h = t_final / n_steps;
    for (int s = 0; s < n_steps; ++s) {
      std::vector<double> u_old = u;
      auto r = fuse::physics::fe::crank_nicolson_step(system, t, t + h, u_old, u);
      if (!r.ok()) throw std::runtime_error("crank_nicolson_step failed: " + r.error().message);
      t += h;
    }
    return u;
  };

  std::vector<std::vector<double>> states;
  try {
    for (int k = 0; k < levels; ++k) states.push_back(run(first_steps << k));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return;
  }

  // d_k = ||y_k - y_(k+1)||_L2, the self-convergence difference: both
  // states share the same mesh (same spatial error), so d_k isolates the
  // temporal error at the COARSER level's own step size.
  for (int k = 0; k + 1 < levels; ++k) {
    std::vector<double> diff(states[k].size());
    for (std::size_t i = 0; i < diff.size(); ++i) diff[i] = states[k][i] - states[k + 1][i];
    const double d_k = system.l2_error(diff, 0.0, [](const Point&, double) { return 0.0; });
    const double h_k = t_final / static_cast<double>(first_steps << k);
    out << "physics_kit_crank_nicolson,2," << h_k << "," << d_k << "\n";
  }
}

int main(int argc, char** argv) {
  fuse::initialize();
  Kokkos::ScopeGuard kokkos_guard(argc, argv);

  const std::string out_path = (argc > 1) ? argv[1] : "temporal_order.csv";
  std::ofstream out(out_path, std::ios::out | std::ios::trunc);
  out << "method,order,dt,error\n";

  run_scalar_ode(out);
  run_physics_kit_crank_nicolson(out);
  return 0;
}
