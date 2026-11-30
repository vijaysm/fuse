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
#include <string>
#include <vector>

constexpr double kPi = 3.14159265358979323846;

// --- Part A: scalar decay ODE y' = -y, y(0) = 1, exact y(t) = exp(-t). ---
// DIRK (ESDIRK3(2)4L[2]SA, order 3) and Rosenbrock (ROS3P, order 3), fixed
// step, no controller -- the plain error-vs-dt measurement
// docs/user/integrators.md's own worked example introduces informally.
void run_scalar_ode(std::ofstream& out) {
  using namespace fuse::num;

  TemporalProblem<double> decay;
  decay.dimension = 1;
  decay.rhs = [](double, std::span<const double> y, std::span<double> out) {
    out[0] = -y[0];
    return fuse::Result<void>::success();
  };
  // Exact Jacobian action for the autonomous linear scalar problem: J v = -v.
  decay.jacobian_action = [](double, std::span<const double>, std::span<const double> v, std::span<double> out) {
    out[0] = -v[0];
    return fuse::Result<void>::success();
  };

  const std::vector<double> steps = {0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125};
  const double t_final = 1.0;
  const double exact = std::exp(-t_final);

  NewtonKrylovOptions dirk_opt;
  dirk_opt.rtol = 1e-13;
  dirk_opt.atol = 1e-14;

  for (const double h : steps) {
    DirkIntegrator<double> integrator(esdirk324l2sa_tableau(), dirk_opt);
    std::vector<double> y{1.0};
    double t = 0.0;
    const int n_steps = static_cast<int>(std::llround(t_final / h));
    for (int s = 0; s < n_steps; ++s) {
      auto r = integrator.step(decay, t, h, std::span<double>(y));
      if (!r.ok()) { std::fprintf(stderr, "esdirk324l2sa step failed: %s\n", r.error().message.c_str()); return; }
      t = r.value().t_new;
    }
    out << "esdirk324l2sa,3," << h << "," << std::fabs(y[0] - exact) << "\n";
  }

  for (const double h : steps) {
    RosenbrockIntegrator<double> integrator(ros3p_tableau(), /*step_rtol=*/1e-13, /*stage_tolerance_factor=*/1e-3);
    std::vector<double> y{1.0};
    double t = 0.0;
    const int n_steps = static_cast<int>(std::llround(t_final / h));
    for (int s = 0; s < n_steps; ++s) {
      auto r = integrator.step(decay, t, h, std::span<double>(y));
      if (!r.ok()) { std::fprintf(stderr, "ros3p step failed: %s\n", r.error().message.c_str()); return; }
      t = r.value().t_new;
    }
    out << "ros3p,3," << h << "," << std::fabs(y[0] - exact) << "\n";
  }
}

// --- Part B: physics-kit Crank-Nicolson on a manufactured reaction-
// diffusion problem, the SAME smooth_problem() diffusion_reaction_
// transient_test.cpp measures SDIRK22/Kutta22/ROS22 on: u =
// exp(-t)(1 + sin(pi x) sin(pi y)) on the unit square, diffusion 1, no
// reaction, Q1 elements, Dirichlet on all four sides. Error measured
// directly against the exact nodal solution at t_final (not
// self-convergence), so this figure's error-vs-dt slope is read the
// same way as Part A's.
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
  std::vector<double> y_exact_final;
  system.project_initial_condition([&](const Point& x) { return exact(x, 0.0); }, y_exact_final);

  const std::vector<double> steps = {0.1, 0.05, 0.025, 0.0125, 0.00625};
  const double t_final = 0.1;

  for (const double h : steps) {
    std::vector<double> u = y0;
    double t = 0.0;
    const int n_steps = static_cast<int>(std::llround(t_final / h));
    bool ok = true;
    for (int s = 0; s < n_steps; ++s) {
      std::vector<double> u_old = u;
      auto r = fuse::physics::fe::crank_nicolson_step(system, t, t + h, u_old, u);
      if (!r.ok()) { std::fprintf(stderr, "crank_nicolson_step failed: %s\n", r.error().message.c_str()); ok = false; break; }
      t += h;
    }
    if (!ok) continue;
    std::vector<double> y_exact(y_exact_final.size());
    for (std::size_t i = 0; i < y_exact.size(); ++i) y_exact[i] = y_exact_final[i] * std::exp(-t_final);
    std::vector<double> diff(u.size());
    for (std::size_t i = 0; i < u.size(); ++i) diff[i] = u[i] - y_exact[i];
    const double err = system.l2_error(diff, 0.0, [](const Point&, double) { return 0.0; });
    out << "physics_kit_crank_nicolson,2," << h << "," << err << "\n";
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
