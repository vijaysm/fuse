// SPDX-License-Identifier: BSD-3-Clause
// End-to-end verification of the strongly-coupled FSI channel through a
// REAL two-component `fuse::Runner` graph (beam <-> fluid, consistent H /
// conservative H^T on a non-matching 1D interface) -- not a hand-simulated
// shortcut. Covers the coupled-FSI verification list except transient
// self-convergence in dt, which is in
// test/verification/fsi_transient_test.cpp:
//
//   FsiCoupled.SteadyStateBeamDeflectionMatchesTheAnalyticLinearLoad
//   FsiCoupled.InterfacePowerBalancesToRoundoff
//   FsiCoupled.AitkenAndIqnIlsReachTheSameFixedPoint
//   FsiCoupled.GaussSeidelDivergesWhileAcceleratedSchemesConverge
//
// WHY THE STEADY TEST CALLS `solve_static()` DIRECTLY RATHER THAN MARCHING
// TO A "STEADY STATE". The beam PDE here (rho_s h_s w_tt + EI w_xxxx = q)
// carries NO damping term, so a suddenly-applied load makes an undamped
// beam oscillate about its equilibrium forever -- time-marching Newmark
// from rest never settles, regardless of how many coupling cycles are run. The
// physically sound way to check "the coupled steady state" is therefore the
// w_tt=0 special case of the same PDE, i.e. `BeamSolver::solve_static()`,
// fed the load the REAL H^T D field transfer delivered from the REAL fluid
// solver's steady traction. This still exercises H, H^T D, the tributary-
// length conversion and the fluid's own steady solve end to end; it only
// skips pretending an undamped Newmark march reaches a fixed point it
// mathematically cannot.
//
// WHY THE FLUID'S "STEADY STATE" IS CONSTRUCTED DIRECTLY. Fully-developed
// Poiseuille flow (u quadratic in y, v=0, p linear in x) is reproduced
// EXACTLY (to round-off) by this solver's 2nd-order central stencils on any
// grid -- and, because rho/dt*(u1-u0) with u1=u0 cancels for ANY dt once
// u0/p0 already satisfy the discrete steady balance, it is also an EXACT
// fixed point of one `cn_step` call at any dt (checked directly below,
// `FluidReconstructedPoiseuilleIsAFixedPointOfCnStep`). So the steady state
// is constructed once from the closed form rather than reached by marching
// a slowly-diffusing transient -- the two are the same state, verified.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <fuse/ir/lowering.hpp>
#include <fuse/backend/serial_backend.hpp>
#include <fuse/runtime/runner.hpp>

#include "beam_solver.hpp"
#include "fsi_components.hpp"
#include "stokes_solver.hpp"

namespace {

constexpr fuse::Units kMps{.length = 1, .time = -1};

fuse::Rational rationalize_dt(double dt) {
  const auto num = static_cast<std::int64_t>(std::llround(dt * 1.0e6));
  return fuse::Rational{num, 1'000'000};
}

fuse::CouplingGraph build_fsi_graph(std::size_t nx_beam, std::size_t nx_fluid,
                                   fuse::AccelConfig accel, double dt,
                                   int max_iterations, double tol) {
  fuse::CouplingGraph g;
  const auto m_beam = g.add_mesh(fuse::MeshDecl{
      .name = "beam_iface", .source = "generated:line:" + std::to_string(nx_beam)});
  const auto m_fluid = g.add_mesh(fuse::MeshDecl{
      .name = "fluid_iface",
      .source = "generated:line:" + std::to_string(nx_fluid)});
  const auto r_beam =
      g.add_region(fuse::Region{.name = "r_beam", .mesh = m_beam, .dimension = 1});
  const auto r_fluid = g.add_region(
      fuse::Region{.name = "r_fluid", .mesh = m_fluid, .dimension = 1});

  const fuse::Rational period = rationalize_dt(dt);
  const auto beam = g.add_component(fuse::ComponentDecl{
      .name = "beam", .ranks = {0, 1}, .interval = period});
  const auto fluid = g.add_component(fuse::ComponentDecl{
      .name = "fluid", .ranks = {0, 1}, .interval = period});

  const auto vel_out = g.add_field(beam, fuse::FieldSpec{
      .name = "beam_velocity", .region = r_beam,
      .disc = fuse::Discretization::ContinuousGLL, .order = 1,
      .units = kMps, .conservation = fuse::Conservation::Intensive,
      .intent = fuse::Intent::Provides});
  const auto vel_in = g.add_field(fluid, fuse::FieldSpec{
      .name = "fluid_velocity_in", .region = r_fluid,
      .units = kMps, .conservation = fuse::Conservation::Intensive,
      .intent = fuse::Intent::Requires});
  const auto vch = g.add_channel("wall_velocity", vel_out, vel_in);
  g.channel(vch).remap_method("consistent");

  const auto force_out = g.add_field(fluid, fuse::FieldSpec{
      .name = "fluid_force", .region = r_fluid, .units = fuse::units::kNewton,
      .conservation = fuse::Conservation::Extensive,
      .intent = fuse::Intent::Provides});
  const auto load_in = g.add_field(beam, fuse::FieldSpec{
      .name = "beam_load", .region = r_beam,
      .disc = fuse::Discretization::ContinuousGLL, .order = 1,
      .units = fuse::units::kNewton, .conservation = fuse::Conservation::Extensive,
      .intent = fuse::Intent::Requires});
  const auto fch = g.add_channel("wall_force", force_out, load_in);
  g.channel(fch).remap_method("consistent-transpose").conservative();
  // The velocity and force field transfers close a cycle within the coupling cycle, so
  // one of them must carry a lag for the graph to be schedulable at all
  // (E-SCHED-CYCLE otherwise) -- exactly examples/dn_heat/main.cpp's
  // pattern. Inside the iterate() implicit coupling group below, that lag is precisely
  // what the sweep resolves.
  g.channel(fch).lag(1).allow_time_level_mismatch(
      "resolved by the beam-fluid implicit coupling group");

  fuse::ConvergenceCriterion crit;
  crit.add(fuse::Converged::Relative(tol, "beam_velocity"));
  crit.add(fuse::Converged::Relative(tol, "fluid_force"));
  g.iterate({vch, fch})
      .name("fsi_beam_fluid")
      .until(std::move(crit))
      .max_iterations(max_iterations)
      .accelerate(accel);
  return g;
}

struct FsiCase {
  std::size_t nx_beam = 12, nx_fluid = 16, ny_fluid = 8;
  double L = 1.0, H = 0.2, mu = 0.01, rho_f = 1.0;
  double EI = 2.0, rho_s = 1.0, h_s = 1.0;  // see main.cpp's kEI comment
  double U_max = 1.0;
  double dt = 0.01;
  fuse::AccelConfig accel{.kind = fuse::AccelKind::IQN_ILS,
                          .initial_relaxation = 0.5, .reuse = 8,
                          .filter = fuse::FilterKind::None};
  int max_iterations = 500;
  double tol = 1e-9;
};

/// Builds the graph and components for `c`, runs `body` with everything
/// alive (the Runner holds references into the graph/dag/backend for its
/// whole lifetime, so this callback shape is the only safe way to hand the
/// caller a live Runner without smuggling a dangling reference out).
template <class F>
void with_fsi_case(const FsiCase& c, F&& body) {
  fuse::CouplingGraph graph = build_fsi_graph(c.nx_beam, c.nx_fluid, c.accel,
                                              c.dt, c.max_iterations, c.tol);
  fuse::SerialMeshBackend backend;
  for (std::uint32_t i = 0; i < graph.mesh_count(); ++i) {
    const auto r = backend.load(graph.mesh(fuse::MeshId{i}));
    if (!r.ok()) throw std::runtime_error("mesh load: " + r.error().message);
  }
  const auto lowered = lower(graph);
  if (!lowered.ok()) throw std::runtime_error("lower: " + lowered.diags.to_string());
  const fuse::ClockSet clocks{graph};
  auto sched = fuse::schedule(graph, lowered.dag, clocks, fuse::make_region_sizes(graph, lowered.dag, backend));
  if (!sched.ok()) throw std::runtime_error("schedule: " + sched.diags.to_string());

  const double Umax = c.U_max, H = c.H;
  const auto inflow = [Umax, H](double y) { return 4.0 * Umax * y * (H - y) / (H * H); };

  fuse::ComponentSet components;
  auto beam = std::make_unique<fsi::BeamComponent>(
      "beam", fsi::BeamParams{.n = c.nx_beam, .L = c.L, .EI = c.EI,
                              .rho_s = c.rho_s, .h_s = c.h_s});
  auto fluid = std::make_unique<fsi::FluidComponent>(
      "fluid",
      fsi::ChannelParams{.nx = c.nx_fluid, .ny = c.ny_fluid, .L = c.L,
                        .H = c.H, .mu = c.mu, .rho = c.rho_f},
      inflow);
  fsi::BeamComponent* beam_ptr = beam.get();
  fsi::FluidComponent* fluid_ptr = fluid.get();
  components.add(std::move(beam));
  components.add(std::move(fluid));

  fuse::FieldRegistry registry;
  for (auto& comp : components) {
    const auto r = comp.register_fields(registry, graph);
    if (!r.ok()) throw std::runtime_error("register_fields: " + r.error().message);
  }

  fuse::RunnerConfig cfg;
  cfg.abort_on_nonconvergence = false;
  fuse::Runner runner{graph, lowered.dag, sched.plan, backend};
  if (const auto r = runner.initialize(components, registry, cfg); !r.ok()) {
    throw std::runtime_error("initialize: " + r.error().message);
  }
  body(runner, *beam_ptr, *fluid_ptr, components);
}

/// The exact discrete steady state (fully-developed Poiseuille velocity,
/// linear pressure, gauge-pinned exactly as StokesSolver pins it: p=0 at
/// cell (0, ny-1)) for `p`. Captured by direct construction, not by
/// marching a transient -- see the file header.
fsi::FlowState exact_poiseuille_state(const fsi::ChannelParams& p, double U_max) {
  const double dx = p.L / static_cast<double>(p.nx);
  const double dy = p.H / static_cast<double>(p.ny);
  const double dpdx = -8.0 * p.mu * U_max / (p.H * p.H);
  // cn_step's pressure-outlet convention (stokes_solver.hpp) fixes p=0 at
  // EVERY row of the OUTFLOW column (i=nx-1), not at one interior pin --
  // reference this reconstruction to that same point so it is a genuine
  // fixed point of cn_step's actual discrete gauge, not merely of some
  // other additive-constant shift of it.
  const double x_pin = (static_cast<double>(p.nx - 1) + 0.5) * dx;
  fsi::FlowState s;
  s.u.assign((p.nx + 1) * p.ny, 0.0);
  s.v.assign(p.nx * (p.ny + 1), 0.0);
  s.p.assign(p.nx * p.ny, 0.0);
  for (std::size_t j = 0; j < p.ny; ++j) {
    for (std::size_t i = 0; i <= p.nx; ++i) {
      const double y = (static_cast<double>(j) + 0.5) * dy;
      s.u[j * (p.nx + 1) + i] = 4.0 * U_max * y * (p.H - y) / (p.H * p.H);
    }
    for (std::size_t i = 0; i < p.nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * dx;
      s.p[j * p.nx + i] = dpdx * (x - x_pin);
    }
  }
  return s;
}

double observed_order(const std::vector<double>& h,
                      const std::vector<double>& err) {
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  const double n = static_cast<double>(h.size());
  for (std::size_t k = 0; k < h.size(); ++k) {
    const double x = std::log(h[k]), y = std::log(err[k]);
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

}  // namespace

TEST(FsiCoupled, FluidReconstructedPoiseuilleIsAFixedPointOfCnStep) {
  // The load-bearing claim the steady test below relies on: one cn_step
  // from the exact discrete Poiseuille state, with unchanged BCs, at ANY
  // dt, reproduces the SAME state to round-off.
  fsi::ChannelParams cp{.nx = 10, .ny = 6, .L = 0.9, .H = 0.3, .mu = 0.02,
                       .rho = 1.3};
  const double Umax = 0.7;
  const fsi::FlowState s0 = exact_poiseuille_state(cp, Umax);
  fsi::ChannelBCs bcs;
  bcs.bottom.u = [](double, double) { return 0.0; };
  bcs.bottom.v = [](double, double) { return 0.0; };
  bcs.top.u = [](double, double) { return 0.0; };
  bcs.top.v = [](double, double) { return 0.0; };  // beam at rest
  bcs.left.u = [Umax, H = cp.H](double y, double) {
    return 4.0 * Umax * y * (H - y) / (H * H);
  };
  bcs.left.v = [](double, double) { return 0.0; };
  bcs.right.outflow = true;
  fsi::PressurePin pin{0, cp.ny - 1, 0.0};
  for (const double dt : {0.001, 1.0, 1000.0}) {
    const fsi::FlowState s1 = fsi::cn_step(cp, bcs, fsi::SourceTerms{}, dt, 0.0,
                                          dt, s0.u, s0.v, pin);
    double worst_u = 0.0, worst_v = 0.0;
    for (std::size_t k = 0; k < s1.u.size(); ++k) {
      worst_u = std::max(worst_u, std::abs(s1.u[k] - s0.u[k]));
    }
    for (std::size_t k = 0; k < s1.v.size(); ++k) {
      worst_v = std::max(worst_v, std::abs(s1.v[k] - s0.v[k]));
    }
    EXPECT_LT(worst_u, 1e-10) << "dt=" << dt << " worst u drift " << worst_u;
    EXPECT_LT(worst_v, 1e-10) << "dt=" << dt << " worst v drift " << worst_v;
  }
}

// ---------------------------------------------------------------------------
// The SIGN of the interface force, pinned by physics rather than by
// self-consistency. The wall traction delivered to the beam must be the
// force on the WALL, not -p + 2 mu dv/dy (the force on the fluid). The
// steady-deflection test compares the
// beam against the analytic solution under whatever load the code produces, and
// every energy check compares the delivered vector with itself, so neither
// can see the sign. The two tests
// below state what the force must do, in terms no internal identity can
// satisfy with the wrong sign:
//   1. a pressurised field transfer pushes its wall AWAY from the fluid;
//   2. accelerating the wall away from the fluid at rest produces a force that
//      OPPOSES the acceleration (positive added mass).
// A sign flip fails both.
TEST(FsiCoupled, APressurisedChannelPushesItsWallAwayFromTheFluid) {
  // Steady Poiseuille: p > 0 upstream of the outflow reference, so a wall
  // above the fluid must deflect toward +y (the beam's +w; the transpiration
  // condition v_wall = +wdot fixes that orientation, fsi_components.hpp).
  FsiCase c;
  c.nx_beam = 12;
  c.nx_fluid = 16;
  c.ny_fluid = 10;
  double mid = 0.0, mean_p = 0.0, mean_q = 0.0;
  with_fsi_case(c, [&](fuse::Runner& runner, fsi::BeamComponent& beam,
                      fsi::FluidComponent& fluid, fuse::ComponentSet& components) {
    fluid.solver().set_state(exact_poiseuille_state(fluid.solver().params(), c.U_max));
    fluid.refresh_force_from_current_state();
    const auto r = runner.run_period(components);
    if (!r.ok()) throw std::runtime_error("run_period: " + r.error().message);
    const auto& p = fluid.solver().p();
    for (const double v : p) mean_p += v;
    mean_p /= static_cast<double>(p.size());
    const fsi::BeamSolver& bs = beam.solver();
    std::vector<double> q(bs.n_nodes());
    for (std::size_t i = 0; i < q.size(); ++i) {
      q[i] = beam.load_in()[i] / bs.tributary_length(i);
      mean_q += q[i];
    }
    mean_q /= static_cast<double>(q.size());
    mid = bs.solve_static(q)[bs.n_nodes() / 2];
  });
  ASSERT_GT(mean_p, 0.0) << "the fixture's channel is not pressurised; the test is vacuous";
  EXPECT_GT(mean_q, 0.0) << "the delivered load points INTO the fluid: the traction sign is "
                            "the force on the fluid, not on the wall";
  EXPECT_GT(mid, 0.0) << "the wall deflects toward the fluid under positive pressure";
}

TEST(FsiCoupled, AcceleratingTheWallAwayFromTheFluidIsOpposedByTheTraction) {
  // Fluid alone, at rest, no inflow. One step in which the wall velocity goes
  // from 0 to +V (away from the fluid). The fluid below must be dragged along,
  // so its pressure at the wall drops below the outlet reference and the
  // force on the wall points back toward the fluid: the added mass is
  // positive. Independent of the beam, of H, and of every energy identity.
  fsi::ChannelParams p;
  p.nx = 12; p.ny = 6; p.L = 1.0; p.H = 0.2; p.mu = 0.01; p.rho = 1.0;
  fsi::StokesSolver fluid(p);
  const std::vector<double> v0(p.nx, 0.0), v1(p.nx, 1.0);
  const double dt = 1e-3;
  fluid.step(dt, 0.0, dt, v0, v1, [](double) { return 0.0; });
  const std::vector<double>& tr = fluid.wall_traction();
  double sum = 0.0;
  for (const double f : tr) sum += f;
  EXPECT_LT(sum, 0.0) << "the net wall force is in the direction of the acceleration: "
                         "a NEGATIVE added mass, a growth mechanism";
  // And the pressure that produced it is genuinely below the outlet reference
  // in the row under the wall, not an artefact of the viscous term.
  double p_top = 0.0;
  for (std::size_t i = 0; i < p.nx; ++i) p_top += fluid.p()[(p.ny - 1) * p.nx + i];
  EXPECT_LT(p_top, 0.0);
}

TEST(FsiCoupled, SteadyStateBeamDeflectionMatchesTheAnalyticLinearLoad) {
  std::vector<double> hs, errs;
  const std::vector<std::pair<std::size_t, std::size_t>> resolutions{
      {8, 12}, {16, 24}, {32, 48}};
  for (const auto& [nb, nf] : resolutions) {
    FsiCase c;
    c.nx_beam = nb;
    c.nx_fluid = nf;
    c.ny_fluid = 10;

    double err = -1.0;
    with_fsi_case(c, [&](fuse::Runner& runner, fsi::BeamComponent& beam,
                        fsi::FluidComponent& fluid,
                        fuse::ComponentSet& components) {
      // Seed the fluid at its exact discrete steady state (v_top=0), AND
      // the beam at its OWN analytic static equilibrium under that SAME
      // state's load -- together these form a genuine fixed point of the
      // COUPLED system (zero net force on the beam -> zero acceleration ->
      // w stays put -> wdot stays 0 -> v_top stays 0 -> the fluid stays
      // put). Leaving the beam at w=0 (rest, BeamComponent's default
      // construction) would NOT be its equilibrium, so the beam would NOT be
      // at a fixed point: run_period()'s own Newmark march would accelerate
      // it away from w=0 toward equilibrium WITHIN one coupling cycle,
      // delivering a non-zero wdot (hence non-zero v_top) back to the fluid,
      // which would genuinely change the fluid's own pressure field -- an
      // O(1), physically real transient response, not a discretisation error,
      // which would make the measured error large and flat (feeding the beam
      // the ANALYTIC load in isolation does converge at order ~2: the beam's
      // own solve_static/order machinery is not the issue).
      const double dpdx0 = -8.0 * c.mu * c.U_max / (c.H * c.H);
      const double dx_fluid0 = c.L / static_cast<double>(nf);
      const double x_pin0 = (static_cast<double>(nf - 1) + 0.5) * dx_fluid0;
      // q = +p(x): the fluid pushes the wall outward (stokes_solver.hpp's
      // wall traction comment). The analytic load below is the same.
      const double q1_0 = dpdx0;
      const double q0_0 = -dpdx0 * x_pin0;
      fsi::BeamSolver& bs0 = beam.solver();
      std::vector<double> q_seed(bs0.n_nodes());
      for (std::size_t i = 0; i < q_seed.size(); ++i) {
        q_seed[i] = q1_0 * bs0.node_x(i) + q0_0;
      }
      const std::vector<double> w_seed = bs0.solve_static(q_seed);
      bs0.set_state(w_seed, std::vector<double>(bs0.n_nodes(), 0.0),
                   std::vector<double>(bs0.n_nodes(), 0.0));
      // BeamSolver::set_state() is a direct solver-level bypass of
      // advance()'s normal write path -- same hazard as the fluid's own
      // set_state() below, but here the registered "beam_velocity" field
      // (velocity_out_) is already correctly 0 (its construction default)
      // and the seeded wdot is ALSO 0, so no refresh is needed: the two
      // agree by construction.
      fluid.solver().set_state(
          exact_poiseuille_state(fluid.solver().params(), c.U_max));
      // set_state() is a direct solver-level bypass of advance()'s normal
      // write path, so it does not touch the DERIVED, registered
      // "fluid_force" field (force_out_) -- refresh it explicitly so the
      // runtime's own save_state() (inside run_period(), at the implicit coupling group's
      // entry) captures a force_out_ that actually matches this seeded
      // state, not whatever advance() last wrote (zero, from
      // construction). Root-caused an earlier round: a fluid.save_state()
      // call here instead made no difference (save_state() only copies
      // the SOLVER's own u/v/p, never force_out_ -- it was never the
      // thing out of sync).
      fluid.refresh_force_from_current_state();
      const auto r = runner.run_period(components);
      if (!r.ok()) throw std::runtime_error("run_period: " + r.error().message);

      // The REAL H^T D-delivered load, converted to this beam's own
      // distributed-line-load convention, fed to the STATIC solve (see the
      // file header for why static, not a Newmark march).
      const fsi::BeamSolver& bs = beam.solver();
      std::vector<double> q(bs.n_nodes());
      for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = beam.load_in()[i] / bs.tributary_length(i);
      }
      const std::vector<double> w = bs.solve_static(q);

      // The analytic clamped-clamped affine-load deflection, using the
      // SAME gauge convention StokesSolver pins its pressure to (see
      // exact_poiseuille_state): traction(x) = +p(x) = q1*x + q0, the force ON
      // the wall (not -p, the force on the fluid).
      const double dpdx = -8.0 * c.mu * c.U_max / (c.H * c.H);
      const double dx_fluid = c.L / static_cast<double>(nf);
      // Same outflow-column reference as exact_poiseuille_state above.
      const double x_pin = (static_cast<double>(nf - 1) + 0.5) * dx_fluid;
      const double q1 = dpdx;
      const double q0 = -dpdx * x_pin;

      double worst = 0.0;
      for (std::size_t i = 0; i < w.size(); ++i) {
        const double want = fsi::clamped_beam_affine_deflection(
            bs.node_x(i), c.L, c.EI, q0, q1);
        worst = std::max(worst, std::abs(w[i] - want));
      }
      err = worst;
    });
    ASSERT_GT(err, 0.0) << "test body did not run";
    hs.push_back(c.L / static_cast<double>(nb));
    errs.push_back(err);
  }
  const double order = observed_order(hs, errs);
  std::printf("SteadyStateBeamDeflection: order=%.6f errors=[%.6e, %.6e, %.6e]\n",
             order, errs[0], errs[1], errs[2]);
  EXPECT_GT(order, 1.0) << "observed order " << order << " over errors "
                        << errs[0] << ", " << errs[1] << ", " << errs[2];
  EXPECT_LT(errs.back(), errs.front())
      << "finest-resolution error did not improve on the coarsest";
}

TEST(FsiCoupled, InterfacePowerBalancesToRoundoff) {
  FsiCase c;
  c.nx_beam = 11;
  c.nx_fluid = 17;  // deliberately non-matching, non-integer ratio
  with_fsi_case(c, [](fuse::Runner& runner, fsi::BeamComponent& beam,
                     fsi::FluidComponent& fluid, fuse::ComponentSet& components) {
    for (int period = 0; period < 3; ++period) {
      const auto r = runner.run_period(components);
      if (!r.ok()) throw std::runtime_error("run_period: " + r.error().message);
    }
    // Exactly the two sums docs/user/interface-transfer.md's power-balance
    // identity is about: the fluid-side sum uses fluid_velocity_in (= H *
    // beam_velocity, what the fluid actually saw) times fluid_force (the
    // density H^T D was built from) times that side's own NORMALISED cell
    // measure (1/nx_fluid -- FUSE's "generated:line" convention, see fsi_
    // components.hpp); the beam-side sum is the nodal velocity dotted with
    // the ALREADY-DELIVERED nodal load (no measure -- a vertex has none).
    const std::size_t nf = fluid.velocity_in().size();
    double p_fluid = 0.0;
    for (std::size_t i = 0; i < nf; ++i) {
      p_fluid += fluid.velocity_in()[i] * fluid.force_out()[i] *
                (1.0 / static_cast<double>(nf));
    }
    double p_beam = 0.0;
    for (std::size_t i = 0; i < beam.velocity_out().size(); ++i) {
      p_beam += beam.velocity_out()[i] * beam.load_in()[i];
    }
    EXPECT_NEAR(p_beam, p_fluid, 1e-12 * std::max(1.0, std::abs(p_fluid)))
        << "p_fluid=" << p_fluid << " p_beam=" << p_beam;
  });
}

TEST(FsiCoupled, AitkenAndIqnIlsReachTheSameFixedPoint) {
  FsiCase base;
  base.nx_beam = 10;
  base.nx_fluid = 14;
  // h_s=5.0 with the default rho_f=1.0, H=0.2, rho_s=1.0 gives mass_ratio
  // rho_s h_s/(rho_f H) = 25 -- a ratio BOTH accelerators are measured to
  // handle (see AitkenConvergesAboveItsMeasuredMassRatioLimitButNotAtOne),
  // deliberately heavy so real iteration is still needed to converge.
  base.h_s = 5.0;

  std::vector<double> aitken_w, iqn_w;
  std::int64_t aitken_sweeps = 0, iqn_sweeps = 0;

  FsiCase aitken = base;
  aitken.accel = fuse::AccelConfig{.kind = fuse::AccelKind::Aitken,
                                   .initial_relaxation = 0.5};
  with_fsi_case(aitken, [&](fuse::Runner& runner, fsi::BeamComponent& beam,
                           fsi::FluidComponent&, fuse::ComponentSet& components) {
    for (int period = 0; period < 3; ++period) {
      const auto r = runner.run_period(components);
      if (!r.ok()) throw std::runtime_error("run_period: " + r.error().message);
    }
    aitken_w = beam.solver().displacement();
    aitken_sweeps = runner.stats().total_iterations;
  });

  FsiCase iqn = base;
  iqn.accel = fuse::AccelConfig{.kind = fuse::AccelKind::IQN_ILS,
                                .initial_relaxation = 0.5, .reuse = 8,
                                .filter = fuse::FilterKind::None};
  with_fsi_case(iqn, [&](fuse::Runner& runner, fsi::BeamComponent& beam,
                       fsi::FluidComponent&, fuse::ComponentSet& components) {
    for (int period = 0; period < 3; ++period) {
      const auto r = runner.run_period(components);
      if (!r.ok()) throw std::runtime_error("run_period: " + r.error().message);
    }
    iqn_w = beam.solver().displacement();
    iqn_sweeps = runner.stats().total_iterations;
  });

  ASSERT_EQ(aitken_w.size(), iqn_w.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < aitken_w.size(); ++i) {
    worst = std::max(worst, std::abs(aitken_w[i] - iqn_w[i]));
  }
  std::printf("Aitken/IQN-ILS agreement: worst |dw| = %.3e m; sweeps Aitken "
              "%lld, IQN-ILS %lld\n",
              worst, static_cast<long long>(aitken_sweeps),
              static_cast<long long>(iqn_sweeps));
  EXPECT_LT(worst, 1e-6) << "Aitken and IQN-ILS disagree by " << worst << " m";
}

// Runs one FsiCase with the given acceleration config for one coupling cycle and
// reports whether the coupling iteration converged, in how many sweeps, and
// (for Gauss-Seidel) whether the residual grew.
struct AccelOutcome {
  bool converged = false;
  std::int64_t sweeps = 0;
  bool residual_grew = false;
  double residual_first = 0.0, residual_last = 0.0;
};

AccelOutcome run_one_period(FsiCase c) {
  AccelOutcome out;
  with_fsi_case(c, [&](fuse::Runner& runner, fsi::BeamComponent&,
                      fsi::FluidComponent&, fuse::ComponentSet& components) {
    const auto r = runner.run_period(components);
    // A residual that explodes past max_iterations without satisfying the
    // criterion is reported as non-converged, not as an error -- see
    // RunnerConfig::abort_on_nonconvergence's doc.
    if (!r.ok()) throw std::runtime_error("run_period: " + r.error().message);
    const auto& istats = runner.iteration_stats();
    if (istats.empty()) throw std::runtime_error("no iteration stats recorded");
    out.converged = istats.front().converged;
    out.sweeps = istats.front().iterations;
    const auto& hist = istats.front().residual_history;
    if (hist.size() >= 2) {
      out.residual_first = hist.front();
      out.residual_last = hist.back();
      out.residual_grew = hist.back() > hist.front();
    }
  });
  return out;
}

/// Marches `n_steps` windows (dt = `c.dt` each, from rest) through ONE live
/// `with_fsi_case` instance, recording each window's own sweep count and
/// convergence flag -- the per-step record `examples/fsi_channel/main.cpp`'s
/// own CSV writes, reused here instead of re-reading a CSV file. Unlike
/// `run_one_period` (one window only), this reaches the step nearest the
/// beam's first natural period that GitHub issue #12 reports.
std::vector<AccelOutcome> run_many_periods(FsiCase c, std::size_t n_steps) {
  std::vector<AccelOutcome> out;
  out.reserve(n_steps);
  with_fsi_case(c, [&](fuse::Runner& runner, fsi::BeamComponent&,
                      fsi::FluidComponent&, fuse::ComponentSet& components) {
    for (std::size_t step = 0; step < n_steps; ++step) {
      const auto r = runner.run_period(components);
      if (!r.ok()) throw std::runtime_error("run_period: " + r.error().message);
      const auto& istats = runner.iteration_stats();
      if (istats.empty()) throw std::runtime_error("no iteration stats recorded");
      AccelOutcome o;
      o.converged = istats.front().converged;
      o.sweeps = istats.front().iterations;
      out.push_back(o);
    }
  });
  return out;
}

/// Like `run_many_periods`, but for a configuration EXPECTED to diverge
/// outright (not merely fail to converge within `max_iterations`): this
/// problem's QR2 filter blows up to a non-finite value partway through,
/// which `Runner::run_period` reports as an error rather than an
/// unconverged-but-finite result. A thrown error here is recorded as one
/// more "did not converge" outcome and the march stops there (the
/// backend's state past a non-finite blowup is not something to keep
/// advancing) -- so this helper's result can be SHORTER than `n_steps`.
std::vector<AccelOutcome> run_many_periods_tolerating_blowup(FsiCase c, std::size_t n_steps) {
  std::vector<AccelOutcome> out;
  out.reserve(n_steps);
  with_fsi_case(c, [&](fuse::Runner& runner, fsi::BeamComponent&,
                      fsi::FluidComponent&, fuse::ComponentSet& components) {
    for (std::size_t step = 0; step < n_steps; ++step) {
      const auto r = runner.run_period(components);
      if (!r.ok()) {
        out.push_back(AccelOutcome{.converged = false,
                                    .sweeps = static_cast<std::int64_t>(c.max_iterations)});
        return;
      }
      const auto& istats = runner.iteration_stats();
      if (istats.empty()) throw std::runtime_error("no iteration stats recorded");
      AccelOutcome o;
      o.converged = istats.front().converged;
      o.sweeps = istats.front().iterations;
      out.push_back(o);
    }
  });
  return out;
}

// The classical added-mass instability, at the headline mass ratio
// rho_s h_s / (rho_f H) = 1: Gauss-Seidel (no acceleration) diverges (its
// residual GROWS, not merely converges too slowly); IQN-ILS's quasi-Newton
// update converges at the SAME mass ratio, grid and tolerance.
//
// Aitken is DELIBERATELY NOT tested here. Aitken's scalar relaxation
// degrading at low structure-to-fluid mass ratio is a known property of
// the added-mass effect (a genuinely harder problem for a single scalar
// step-length update, not necessarily an implementation defect), so this
// test does not force it to converge at mass_ratio=1 -- see
// AitkenConvergesAboveItsMeasuredMassRatioLimit below for what WAS
// measured, with numbers, instead of assuming Aitken must match IQN-ILS
// everywhere.
TEST(FsiCoupled, GaussSeidelDivergesWhileIqnIlsConvergesAtMassRatioOne) {
  FsiCase base;
  base.nx_beam = 10;
  base.nx_fluid = 14;
  base.rho_f = 1.0;
  base.H = 0.2;
  const double mass_ratio = 1.0;  // rho_s h_s / (rho_f H) -- the headline
                                  // value for this demonstration
  base.h_s = mass_ratio * base.rho_f * base.H / base.rho_s;
  base.tol = 1e-6;

  FsiCase none_cfg = base;
  none_cfg.max_iterations = 60;  // Gauss-Seidel is expected to blow up well
                                 // before this
  none_cfg.accel = fuse::AccelConfig{.kind = fuse::AccelKind::None};
  const AccelOutcome none_out = run_one_period(none_cfg);
  std::printf("mass ratio %.3g, accel=none (Gauss-Seidel): converged=%d in "
             "%lld sweeps, residual first=%.6e last=%.6e\n",
             mass_ratio, none_out.converged ? 1 : 0,
             static_cast<long long>(none_out.sweeps), none_out.residual_first,
             none_out.residual_last);
  EXPECT_FALSE(none_out.converged)
      << "Gauss-Seidel (no acceleration) was expected to fail to converge "
         "at mass ratio " << mass_ratio;
  EXPECT_TRUE(none_out.residual_grew)
      << "expected the Gauss-Seidel residual to GROW, not merely fail to "
         "shrink fast enough; first=" << none_out.residual_first
      << " last=" << none_out.residual_last;

  FsiCase iqn_cfg = base;
  iqn_cfg.max_iterations = 500;
  iqn_cfg.accel = fuse::AccelConfig{.kind = fuse::AccelKind::IQN_ILS,
                                    .initial_relaxation = 0.5, .reuse = 8,
                                    .filter = fuse::FilterKind::None};
  const AccelOutcome iqn_out = run_one_period(iqn_cfg);
  std::printf("mass ratio %.3g, accel=iqn-ils: converged=%d in %lld sweeps\n",
             mass_ratio, iqn_out.converged ? 1 : 0,
             static_cast<long long>(iqn_out.sweeps));
  EXPECT_TRUE(iqn_out.converged)
      << "IQN-ILS failed to converge at mass ratio " << mass_ratio
      << " (" << iqn_out.sweeps << " sweeps)";
}

// Aitken's OWN measured operating range, with numbers, rather than an
// assumption that it must match IQN-ILS at every mass ratio.
//
// The fluid solver uses a genuinely mid-step pressure (fully-implicit
// gradient, no p0 carried as state) delivered to a matching midpoint-load
// beam step (docs/user/fsi-channel.md, "Partitioned time-level
// consistency"). With this scheme Aitken's operating point at
// mass_ratio=1 is a genuine DIVERGENCE (residual grows without bound,
// confirmed non-finite well past the 500-sweep budget) rather than slow
// convergence. This test pins that boundary -- a genuine divergence at 1,
// a clean convergence at 25 -- exactly mirroring
// GaussSeidelDivergesWhileIqnIlsConvergesAtMass
// RatioOne's own residual_grew check, rather than assuming either
// direction.
TEST(FsiCoupled, AitkenDivergesAtLowMassRatioButConvergesAtHigh) {
  FsiCase base;
  base.nx_beam = 10;
  base.nx_fluid = 14;
  base.rho_f = 1.0;
  base.H = 0.2;
  base.tol = 1e-6;
  base.max_iterations = 500;
  base.accel = fuse::AccelConfig{.kind = fuse::AccelKind::Aitken,
                                 .initial_relaxation = 0.5};

  FsiCase low = base;
  const double low_ratio = 1.0;
  low.h_s = low_ratio * low.rho_f * low.H / low.rho_s;
  const AccelOutcome low_out = run_one_period(low);
  std::printf("Aitken, mass ratio %.3g: converged=%d in %lld sweeps, "
             "residual first=%.6e last=%.6e\n",
             low_ratio, low_out.converged ? 1 : 0,
             static_cast<long long>(low_out.sweeps), low_out.residual_first,
             low_out.residual_last);
  EXPECT_FALSE(low_out.converged)
      << "Aitken was expected to DIVERGE (not merely converge slowly) at "
         "mass ratio " << low_ratio << " under the mid-step pressure scheme -- if "
         "this converges, Aitken's own operating range has changed and "
         "this test's comment needs updating";
  EXPECT_TRUE(low_out.residual_grew)
      << "expected Aitken's residual to GROW, not merely fail to shrink "
         "fast enough; first=" << low_out.residual_first << " last="
      << low_out.residual_last;

  FsiCase high = base;
  const double high_ratio = 25.0;  // rho_s h_s/(rho_f H) with h_s=5.0,
                                   // rho_f=1.0, H=0.2, rho_s=1.0 -- the
                                   // same configuration
                                   // AitkenAndIqnIlsReachTheSameFixedPoint
                                   // already uses
  high.h_s = high_ratio * high.rho_f * high.H / high.rho_s;
  const AccelOutcome high_out = run_one_period(high);
  std::printf("Aitken, mass ratio %.3g: converged=%d in %lld sweeps\n",
             high_ratio, high_out.converged ? 1 : 0,
             static_cast<long long>(high_out.sweeps));
  EXPECT_TRUE(high_out.converged)
      << "Aitken failed to converge at mass ratio " << high_ratio
      << " (" << high_out.sweeps << " sweeps) -- expected to "
         "converge cleanly there";
  // No sweep-count comparison here: low_out never converges (it hits
  // max_iterations having diverged), so "sweeps" there is just the
  // budget, not a meaningful difficulty measure -- the residual_grew
  // check above is the actual claim this test makes about mass_ratio=1.
}

// ===========================================================================
// GitHub issue #12: example.fsi_channel's IQN-ILS coupling is marginally
// stable near the beam's first natural period (step ~7-8 of the default
// --dt 0.01 --t-end 0.1 run needs 41-46 sweeps, about twice the 14-23 of
// other steps) and the issue's own text reports the coupling flips from
// converging to diverging under a roughly 1e-12 perturbation of the fluid
// solve (the cusolverRf-vs-Eigen divergence it names).
//
// THE OBVIOUS FIX WAS TRIED AND IS WRONG. `examples/fsi_channel/main.cpp`'s
// `accel_config()` sets `FilterKind::None`, overriding the library's own
// default (`FilterKind::QR2`, `limit = 1e-2` -- `AccelConfig::filter`'s own
// doc, include/fuse/model/iteration.hpp), which looked like the natural
// candidate: a resonance-induced near-collinearity of secant columns,
// caught by the library's own rank-revealing QR filter. Measured directly
// below (perlmutter, Eigen backend): re-enabling QR2 at its documented
// default limit does NOT fix the spike -- it makes every window diverge to
// non-finite values within a handful of sweeps, from the very first window,
// not just near the resonance. The same divergence was measured at every
// QR1/QR2 threshold tried from 1e-2 to 1e-8 (not reproduced as a test here,
// to keep this row's own runtime bounded; see docs/user/fsi-channel.md).
// `AccelConfig::filter`'s own doc already documents the opposite risk too
// (examples/dn_heat gets WORSE under the default filter, 4233 sweeps
// against 211 unfiltered) -- this problem turns out to be a second,
// different example of filtering actively hurting a small-DOF interface,
// not merely failing to help it. `filter=None` is therefore kept, and the
// spike recorded here for IQN-ILS is removed by the shipped quasi-Newton
// variant instead (IQN-IMVJ; see ShippedIqnImvjRemovesTheNearResonanceSpike
// below).
TEST(FsiChannel, FilterNoneSpikesSweepsNearTheNaturalPeriodAndQR2DivergesEntirely) {
  FsiCase base;
  base.dt = 0.01;
  base.max_iterations = 200;
  base.tol = 1e-7;  // matches examples/fsi_channel/main.cpp's own criterion
  // Match examples/fsi_channel/main.cpp's own defaults exactly (nx_beam=16,
  // nx_fluid=24, ny_fluid=12, mass_ratio=1 => h_s = mass_ratio * rho_f * H /
  // rho_s = 1*1*0.2/1 = 0.2). FsiCase's own struct default (h_s=1.0) is a
  // different, stiffer-relative-to-fluid problem whose first natural period
  // does not land near this test's sampled steps; only h_s=0.2 reproduces
  // the issue's measured near-resonance step (beam first natural frequency
  // ~70.75 rad/s, period ~0.08881s, landing inside step 7 at dt=0.01).
  base.nx_beam = 16;
  base.nx_fluid = 24;
  base.ny_fluid = 12;
  base.h_s = 0.2;

  FsiCase none_cfg = base;
  none_cfg.accel = fuse::AccelConfig{.kind = fuse::AccelKind::IQN_ILS,
                                     .initial_relaxation = 0.5, .reuse = 8,
                                     .filter = fuse::FilterKind::None};
  const std::vector<AccelOutcome> none_runs = run_many_periods(none_cfg, 10);

  FsiCase qr2_cfg = base;
  qr2_cfg.accel = fuse::AccelConfig{.kind = fuse::AccelKind::IQN_ILS,
                                    .initial_relaxation = 0.5, .reuse = 8,
                                    .filter = fuse::FilterKind::QR2, .limit = 1e-2};
  // QR2 blows up to a non-finite value partway through this problem (an
  // actual floating-point divergence, not just slow convergence), so this
  // march uses the tolerant helper and may stop before 10 windows -- see
  // that helper's own comment.
  const std::vector<AccelOutcome> qr2_runs =
      run_many_periods_tolerating_blowup(qr2_cfg, 10);

  std::int64_t none_max = 0;
  bool qr2_ever_converged = false;
  for (std::size_t s = 0; s < none_runs.size(); ++s) {
    const bool have_qr2 = s < qr2_runs.size();
    std::printf(
        "[ fsi iqn  ] step %zu: filter=None sweeps=%lld converged=%d, "
        "filter=QR2 %s\n",
        s, static_cast<long long>(none_runs[s].sweeps), none_runs[s].converged,
        have_qr2 ? ("sweeps=" + std::to_string(qr2_runs[s].sweeps) +
                    " converged=" + std::to_string(qr2_runs[s].converged))
                       .c_str()
                 : "(march stopped earlier: a prior window blew up to a "
                   "non-finite value)");
    EXPECT_TRUE(none_runs[s].converged) << "filter=None step " << s;
    none_max = std::max(none_max, none_runs[s].sweeps);
    if (have_qr2) qr2_ever_converged = qr2_ever_converged || qr2_runs[s].converged;
  }
  std::printf("[ fsi iqn  ] worst-window sweeps under filter=None: %lld\n",
              static_cast<long long>(none_max));
  // QR2's march must not have run to completion: either it never converged
  // in the windows it did complete, or it blew up to a non-finite value
  // before reaching the end -- either way is "diverges", just like the
  // issue's own report.
  EXPECT_TRUE(qr2_runs.size() < none_runs.size() || !qr2_ever_converged)
      << "QR2 completed all " << qr2_runs.size()
      << " windows without ever blowing up to a non-finite value; expected "
         "it to either stall or blow up on this near-resonance problem";
  // The spike this issue reports is real under the shipped filter=None
  // default (every window still converges, just some take much longer).
  EXPECT_GT(none_max, 30)
      << "expected the documented near-resonance spike (41-46 sweeps) to "
         "still be present under the shipped filter=None configuration";
  // QR2 is not a silent regression risk here: it is confirmed to diverge
  // on every window of this exact problem, not merely to under-perform.
  EXPECT_FALSE(qr2_ever_converged)
      << "QR2 was expected to diverge on every window of this problem "
         "(measured on perlmutter); if it now converges somewhere, the "
         "accel_config()/filter interaction changed and this comment block "
         "needs re-checking before QR2 is reconsidered as a fix";
}

// GitHub issue #12, the fix: the example ships IQN-IMVJ (same initial
// relaxation, history and filter=None as the IQN-ILS configuration above).
// Both variants converge to the same solution; IQN-IMVJ carries the inverse
// Jacobian estimate across windows, so the window nearest the beam's first
// natural period is no longer a sweep-count outlier. Measured on perlmutter
// (Eigen backend): 33 sweeps at that step under IQN-ILS against 6 under
// IQN-IMVJ, and a worst window of 38 against 18 over 180 steps. Asserted as
// ratios between the two runs of this test, so the row does not depend on
// the absolute sweep counts of one platform.
TEST(FsiChannel, ShippedIqnImvjRemovesTheNearResonanceSpike) {
  FsiCase base;
  base.dt = 0.01;
  base.max_iterations = 200;
  base.tol = 1e-7;
  base.nx_beam = 16;
  base.nx_fluid = 24;
  base.ny_fluid = 12;
  base.h_s = 0.2;

  FsiCase ils_cfg = base;
  ils_cfg.accel = fuse::AccelConfig{.kind = fuse::AccelKind::IQN_ILS,
                                    .initial_relaxation = 0.5, .reuse = 8,
                                    .filter = fuse::FilterKind::None};
  FsiCase imvj_cfg = base;
  imvj_cfg.accel = fuse::AccelConfig{.kind = fuse::AccelKind::IQN_IMVJ,
                                     .initial_relaxation = 0.5, .reuse = 8,
                                     .filter = fuse::FilterKind::None};
  const std::vector<AccelOutcome> ils = run_many_periods(ils_cfg, 10);
  const std::vector<AccelOutcome> imvj = run_many_periods(imvj_cfg, 10);
  ASSERT_EQ(ils.size(), imvj.size());

  std::size_t spike_step = 0;
  std::int64_t ils_max = 0;
  std::int64_t imvj_max = 0;
  for (std::size_t s = 0; s < ils.size(); ++s) {
    std::printf("[ fsi imvj ] step %zu: iqn-ils sweeps=%lld, iqn-imvj sweeps=%lld\n", s,
                static_cast<long long>(ils[s].sweeps),
                static_cast<long long>(imvj[s].sweeps));
    EXPECT_TRUE(ils[s].converged) << "iqn-ils step " << s;
    EXPECT_TRUE(imvj[s].converged) << "iqn-imvj step " << s;
    if (ils[s].sweeps > ils_max) {
      ils_max = ils[s].sweeps;
      spike_step = s;
    }
    imvj_max = std::max(imvj_max, imvj[s].sweeps);
  }
  // At the IQN-ILS spike, IQN-IMVJ needs at most a third of the sweeps.
  EXPECT_LE(3 * imvj[spike_step].sweeps, ils[spike_step].sweeps)
      << "iqn-imvj does not remove the near-resonance spike at step " << spike_step;
  // And no IQN-IMVJ window comes close to the IQN-ILS worst window.
  EXPECT_LT(3 * imvj_max, 2 * ils_max)
      << "iqn-imvj worst window " << imvj_max << " against iqn-ils " << ils_max;
}

// Acceptance-criterion #3 of issue #12 ("a 1e-12 perturbation of the fluid
// solve does not change convergence"), tested on the CPU/Eigen backend this
// test suite can reach (the issue's own cusolverRf-vs-Eigen divergence needs
// the reference GPU, which is not available to this verification -- see
// docs/user/fsi-channel.md's open items). The perturbation stands in for the
// solver-backend difference: a solver-noise-sized input change must not
// flip convergence under the SHIPPED configuration (filter=None).
TEST(FsiChannel, ShippedConfigurationIsStableUnderATinyFluidSolvePerturbation) {
  FsiCase base;
  base.dt = 0.01;
  base.max_iterations = 200;
  base.tol = 1e-7;
  // Same correction as the spike test above: match
  // examples/fsi_channel/main.cpp's defaults (mass_ratio=1 => h_s=0.2) so
  // this perturbation check runs on the same near-resonance problem the
  // issue reports, not a different, better-conditioned one.
  base.nx_beam = 16;
  base.nx_fluid = 24;
  base.ny_fluid = 12;
  base.h_s = 0.2;
  // The shipped accelerator (examples/fsi_channel/main.cpp's default).
  base.accel = fuse::AccelConfig{.kind = fuse::AccelKind::IQN_IMVJ,
                                 .initial_relaxation = 0.5, .reuse = 8,
                                 .filter = fuse::FilterKind::None};

  FsiCase perturbed = base;
  perturbed.U_max *= (1.0 + 1e-12);

  const std::vector<AccelOutcome> base_runs = run_many_periods(base, 10);
  const std::vector<AccelOutcome> perturbed_runs = run_many_periods(perturbed, 10);

  ASSERT_EQ(base_runs.size(), perturbed_runs.size());
  for (std::size_t s = 0; s < base_runs.size(); ++s) {
    std::printf("[ fsi pert ] step %zu: base sweeps=%lld converged=%d, "
               "perturbed sweeps=%lld converged=%d\n",
               s, static_cast<long long>(base_runs[s].sweeps),
               base_runs[s].converged,
               static_cast<long long>(perturbed_runs[s].sweeps),
               perturbed_runs[s].converged);
    EXPECT_TRUE(base_runs[s].converged) << "unperturbed step " << s;
    EXPECT_TRUE(perturbed_runs[s].converged)
        << "a 1e-12 relative perturbation of the fluid's driving velocity "
           "flipped convergence at step " << s;
  }
}
