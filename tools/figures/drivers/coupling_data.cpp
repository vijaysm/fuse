// SPDX-License-Identifier: BSD-3-Clause
// Standalone data drivers for the FUSE documentation's coupling-algorithm
// figures (docs/user/convergence.md, coupling-windows.md, dn-heat.md). Each
// driver links the built library through its public headers only (fuse::
// Component, fuse::WindowCoupler, fuse::Runner, fuse::CouplingGraph) and
// reuses the two verified example models already shipped in the tree:
//
//   examples/dn_heat/dn_component.hpp   (DirichletSlab, NeumannSlab)
//   test/runtime/window_coupler_test.cpp's own LinearOdeComponent, a
//   closed-form linear ODE pair, reproduced here from its public-API-only
//   construction (no test internals are linked; this file does not depend
//   on gtest or on the test binary).
//
// No library source, test or example file is modified by this program; it
// is new tooling under tools/figures/drivers/, read by the scripts under
// tools/figures/ that turn its CSV output into the documentation's PNGs.
//
// Usage: fuse_figure_driver_coupling <mode> <output.csv>
//   window-convergence   WindowCoupler self-convergence: error vs step size
//                        and fitted order, for four Fixed/Adjustable policy
//                        combinations of an incommensurate (7:13) pair.
//   predictor-compare    Newton-Krylov coupled iterations per coupling
//                        period on dn_heat's own graph, for the three
//                        declarable predictors (AdvanceOnce, PreviousWindow-
//                        Value, Extrapolate), residual_path = Direct.
//   dn-heat-residuals    Full residual history of dn_heat's own final
//                        coupling period, for Picard, Aitken, IQN-ILS and
//                        Newton (the shipped example truncates this printout
//                        to six head values and one tail value).

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include <fuse/backend/serial_backend.hpp>
#include <fuse/ir/lowering.hpp>
#include <fuse/model/coupling_graph.hpp>
#include <fuse/model/iteration.hpp>
#include <fuse/model/validate.hpp>
#include <fuse/runtime/runner.hpp>
#include <fuse/runtime/window_coupler.hpp>
#include <fuse/schedule/clock.hpp>

#include "dn_component.hpp"  // examples/dn_heat/ -- added to this target's include path

namespace {

// ---------------------------------------------------------------------
// window-convergence
// ---------------------------------------------------------------------
// Reproduces, through WindowCoupler's public API alone, the shape
// test/runtime/window_coupler_test.cpp's ErrorConvergesAtOrderTwo* family
// measures: dx/dt = -a*x + b*y, dy/dt = -c*y + d*x, run through a sequence
// of windows, compared with the closed-form two-eigenvalue solution.
class LinearOdeComponent final : public fuse::Component {
 public:
  LinearOdeComponent(std::string name, double a, double b, double x0)
      : name_(std::move(name)), a_(a), b_(b), x_(x0), provided_(x0) {}
  std::string name() const override { return name_; }
  fuse::Result<void> register_fields(fuse::FieldRegistry&, const fuse::CouplingGraph&) override {
    return fuse::Result<void>::success();  // WindowCoupler binds fields directly
  }
  fuse::Result<void> advance(const fuse::StepContext& ctx) override {
    const double h = ctx.dt().to_double();
    const double e = std::exp(-a_ * h);
    x_ = x_ * e + b_ * required_ * (1.0 - e) / a_;
    provided_ = x_;
    return fuse::Result<void>::success();
  }
  fuse::Result<void> save_state() override { saved_ = x_; return fuse::Result<void>::success(); }
  fuse::Result<void> restore_state() override {
    x_ = saved_; provided_ = x_; return fuse::Result<void>::success();
  }
  std::uint64_t capabilities() const override { return fuse::kCapabilityRollback; }
  double* provided_ptr() { return &provided_; }
  double* required_ptr() { return &required_; }
  double x() const { return x_; }

 private:
  std::string name_;
  double a_, b_, x_, provided_, required_ = 0.0, saved_ = 0.0;
};

constexpr double kA = 1.3, kB = 0.7, kC = 0.9, kD = 0.5;
constexpr double kX0 = 1.0, kY0 = 0.2;

struct ExactSolution { double x, y; };

ExactSolution exact_reference(double t) {
  const double trace = -kA - kC;
  const double det = kA * kC - kB * kD;
  const double disc = trace * trace - 4.0 * det;
  const double lam1 = (trace + std::sqrt(disc)) / 2.0;
  const double lam2 = (trace - std::sqrt(disc)) / 2.0;
  const double c2 = (kY0 - kX0 * (kA + lam1) / kB) / (lam2 - lam1);
  const double c1 = kX0 / kB - c2;
  const double e1 = std::exp(lam1 * t);
  const double e2 = std::exp(lam2 * t);
  return {kB * (c1 * e1 + c2 * e2), c1 * (kA + lam1) * e1 + c2 * (kA + lam2) * e2};
}

struct RunResult { double xA = 0.0, xB = 0.0; };

RunResult run_two_member(fuse::Rational Tc, fuse::Rational hB, int n_windows,
                         fuse::DtPolicy pol_a, fuse::DtPolicy pol_b) {
  auto comp_a = std::make_unique<LinearOdeComponent>("A", kA, kB, kX0);
  auto comp_b = std::make_unique<LinearOdeComponent>("B", kC, kD, kY0);

  fuse::WindowMember mA;
  mA.component = comp_a.get(); mA.name = "A"; mA.interval = Tc; mA.policy = pol_a;
  mA.provided = comp_a->provided_ptr(); mA.required = comp_a->required_ptr(); mA.length = 1;
  fuse::WindowMember mB;
  mB.component = comp_b.get(); mB.name = "B"; mB.interval = hB; mB.policy = pol_b;
  mB.provided = comp_b->provided_ptr(); mB.required = comp_b->required_ptr(); mB.length = 1;

  const std::vector<fuse::WindowChannel> channels = {
      {.provider = 0, .consumer = 1, .lagged = false},
      {.provider = 1, .consumer = 0, .lagged = false}};

  fuse::WindowCouplerConfig cfg;
  cfg.window_length = Tc;
  cfg.max_iterations = 300;
  cfg.acceleration = fuse::AccelConfig{.kind = fuse::AccelKind::Aitken};
  cfg.order = 2;
  cfg.waveform_capacity = 4096;
  cfg.iteration = fuse::WaveformIteration::Jacobi;

  auto created = fuse::WindowCoupler::create({mA, mB}, channels, cfg);
  if (!created.ok()) { std::fprintf(stderr, "create: %s\n", created.error().message.c_str()); return {}; }
  std::unique_ptr<fuse::WindowCoupler> coupler = std::move(created.value());
  for (int w = 0; w < n_windows; ++w) {
    if (const auto r = coupler->run_window(); !r.ok()) {
      std::fprintf(stderr, "run_window: %s\n", r.error().message.c_str());
      return {};
    }
  }
  return {comp_a->x(), comp_b->x()};
}

// Same phase-aligned refinement family window_coupler_test.cpp's own
// asymptotic_refinements() uses (see that file's comment for the derivation
// of why d starts at 70, not 35, and why n_windows must hold T_total fixed):
// d = 35*m, Tc = 13/d, hB = 7/d, n_windows = 7*m, for m in {2,4,8,16,32}.
void run_window_convergence(std::FILE* out) {
  std::fprintf(out, "case,m,Tc,step_size,error,order\n");
  const struct { const char* name; fuse::DtPolicy a, b; } cases[] = {
      {"adjustable_adjustable", fuse::DtPolicy::Adjustable, fuse::DtPolicy::Adjustable},
      {"fixed_fixed", fuse::DtPolicy::Fixed, fuse::DtPolicy::Fixed},
      {"fixed_a_adjustable_b", fuse::DtPolicy::Fixed, fuse::DtPolicy::Adjustable},
      {"adjustable_a_fixed_b", fuse::DtPolicy::Adjustable, fuse::DtPolicy::Fixed},
  };
  for (const auto& c : cases) {
    std::vector<double> errs;
    std::vector<double> steps;
    std::vector<std::int64_t> ms = {2, 4, 8, 16, 32};
    for (const std::int64_t m : ms) {
      const std::int64_t d = 35 * m;
      const fuse::Rational Tc{13, d};
      const fuse::Rational hB{7, d};
      const int n_windows = static_cast<int>(7 * m);
      const RunResult res = run_two_member(Tc, hB, n_windows, c.a, c.b);
      const ExactSolution ex = exact_reference(2.6);
      errs.push_back(std::hypot(res.xA - ex.x, res.xB - ex.y));
      steps.push_back(Tc.to_double());
    }
    for (std::size_t i = 0; i < errs.size(); ++i) {
      const double order = (i + 1 < errs.size())
          ? std::log(errs[i] / errs[i + 1]) / std::log(2.0)
          : std::nan("");
      std::fprintf(out, "%s,%lld,%.10g,%.10g,%.10g,%.6g\n", c.name,
                   static_cast<long long>(ms[i]), steps[i], steps[i], errs[i], order);
    }
  }
}

// ---------------------------------------------------------------------
// predictor-compare and dn-heat-residuals
// ---------------------------------------------------------------------
// Reproduces examples/dn_heat/main.cpp's build_graph() exactly (same
// constants, same field/channel declarations), parameterised by the
// accelerator or, for Newton, by predictor/residual_path, so this file
// never includes or edits examples/dn_heat/main.cpp.
constexpr std::size_t kStations = 32;
constexpr std::int64_t kPeriodDen = 20;
constexpr double kTol = 1.0e-8;
constexpr int kPeriods = 20;

fuse::CouplingGraph build_dn_graph_accel(fuse::AccelConfig accel, int max_iterations) {
  fuse::CouplingGraph g;
  const std::string src = "generated:line:" + std::to_string(kStations);
  const auto m1 = g.add_mesh(fuse::MeshDecl{.name = "iface_1", .source = src});
  const auto m2 = g.add_mesh(fuse::MeshDecl{.name = "iface_2", .source = src});
  const auto r1 = g.add_region(fuse::Region{.name = "iface_1", .mesh = m1, .dimension = 1});
  const auto r2 = g.add_region(fuse::Region{.name = "iface_2", .mesh = m2, .dimension = 1});
  const auto cd = g.add_component(fuse::ComponentDecl{
      .name = "dirichlet", .ranks = {0, 1}, .interval = fuse::Rational{1, kPeriodDen}});
  const auto cn = g.add_component(fuse::ComponentDecl{
      .name = "neumann", .ranks = {1, 1}, .interval = fuse::Rational{1, kPeriodDen}});
  const auto q_out = g.add_field(cd, fuse::FieldSpec{
      .name = "q_wall", .region = r1, .units = fuse::units::kHeatFluxDensity,
      .conservation = fuse::Conservation::Extensive, .intent = fuse::Intent::Provides});
  const auto u_in = g.add_field(cd, fuse::FieldSpec{
      .name = "u_wall_in", .region = r1, .units = fuse::units::kKelvin,
      .conservation = fuse::Conservation::Intensive, .intent = fuse::Intent::Requires});
  const auto q_in = g.add_field(cn, fuse::FieldSpec{
      .name = "q_wall_in", .region = r2, .units = fuse::units::kHeatFluxDensity,
      .conservation = fuse::Conservation::Extensive, .intent = fuse::Intent::Requires});
  const auto u_out = g.add_field(cn, fuse::FieldSpec{
      .name = "u_wall", .region = r2, .units = fuse::units::kKelvin,
      .conservation = fuse::Conservation::Intensive, .intent = fuse::Intent::Provides});
  const auto flux = g.add_channel("flux", q_out, q_in);
  g.channel(flux).conservative();
  const auto temp = g.add_channel("wall_temperature", u_out, u_in);
  g.channel(temp).lag(1).allow_time_level_mismatch(
      "resolved by the Dirichlet-Neumann implicit coupling group");
  fuse::ConvergenceCriterion crit;
  crit.add(fuse::Converged::Relative(kTol, "u_wall"));
  crit.add(fuse::Converged::Relative(kTol, "q_wall"));
  g.iterate({flux, temp}).name("dirichlet_neumann").until(std::move(crit))
      .max_iterations(max_iterations).accelerate(accel);
  return g;
}

fuse::CouplingGraph build_dn_graph_newton(fuse::NewtonConfig cfg, int max_iterations,
                                          fuse::IterationPredictor predictor,
                                          int predictor_order) {
  fuse::CouplingGraph g;
  const std::string src = "generated:line:" + std::to_string(kStations);
  const auto m1 = g.add_mesh(fuse::MeshDecl{.name = "iface_1", .source = src});
  const auto m2 = g.add_mesh(fuse::MeshDecl{.name = "iface_2", .source = src});
  const auto r1 = g.add_region(fuse::Region{.name = "iface_1", .mesh = m1, .dimension = 1});
  const auto r2 = g.add_region(fuse::Region{.name = "iface_2", .mesh = m2, .dimension = 1});
  const auto cd = g.add_component(fuse::ComponentDecl{
      .name = "dirichlet", .ranks = {0, 1}, .interval = fuse::Rational{1, kPeriodDen}});
  const auto cn = g.add_component(fuse::ComponentDecl{
      .name = "neumann", .ranks = {1, 1}, .interval = fuse::Rational{1, kPeriodDen}});
  const auto q_out = g.add_field(cd, fuse::FieldSpec{
      .name = "q_wall", .region = r1, .units = fuse::units::kHeatFluxDensity,
      .conservation = fuse::Conservation::Extensive, .intent = fuse::Intent::Provides});
  const auto u_in = g.add_field(cd, fuse::FieldSpec{
      .name = "u_wall_in", .region = r1, .units = fuse::units::kKelvin,
      .conservation = fuse::Conservation::Intensive, .intent = fuse::Intent::Requires});
  const auto q_in = g.add_field(cn, fuse::FieldSpec{
      .name = "q_wall_in", .region = r2, .units = fuse::units::kHeatFluxDensity,
      .conservation = fuse::Conservation::Extensive, .intent = fuse::Intent::Requires});
  const auto u_out = g.add_field(cn, fuse::FieldSpec{
      .name = "u_wall", .region = r2, .units = fuse::units::kKelvin,
      .conservation = fuse::Conservation::Intensive, .intent = fuse::Intent::Provides});
  const auto flux = g.add_channel("flux", q_out, q_in);
  g.channel(flux).conservative();
  const auto temp = g.add_channel("wall_temperature", u_out, u_in);
  g.channel(temp).lag(1).allow_time_level_mismatch(
      "resolved by the Dirichlet-Neumann implicit coupling group");
  fuse::ConvergenceCriterion crit;
  crit.add(fuse::Converged::Relative(kTol, "u_wall"));
  crit.add(fuse::Converged::Relative(kTol, "q_wall"));
  g.iterate({flux, temp}).name("dirichlet_neumann").until(std::move(crit))
      .max_iterations(max_iterations).newton(cfg).predictor(predictor, predictor_order);
  return g;
}

struct DnOutcome {
  bool ok = false;
  std::string error;
  std::vector<std::vector<double>> per_period_history;  // one residual_history per period
  std::int64_t checkpoint_verifications = 0;  // cumulative over the whole run
};

DnOutcome run_dn(fuse::CouplingGraph graph, int periods) {
  DnOutcome o;
  fuse::SerialMeshBackend backend;
  for (std::uint32_t i = 0; i < graph.mesh_count(); ++i) {
    const auto r = backend.load(graph.mesh(fuse::MeshId{i}));
    if (!r.ok()) { o.error = "mesh load: " + r.error().message; return o; }
  }
  if (const auto d = fuse::validate(graph); d.has_errors()) { o.error = d.to_string(); return o; }
  const auto lowered = fuse::lower(graph);
  if (!lowered.ok()) { o.error = lowered.diags.to_string(); return o; }
  const fuse::ClockSet clocks{graph};
  const auto sched = fuse::schedule(graph, lowered.dag, clocks,
                                    fuse::make_region_sizes(graph, lowered.dag, backend));
  if (!sched.ok()) { o.error = sched.diags.to_string(); return o; }

  fuse::ComponentSet components;
  auto dirichlet = std::make_unique<dn::DirichletSlab>("dirichlet", kStations, dn::Wiring::Connected);
  auto neumann = std::make_unique<dn::NeumannSlab>("neumann", kStations, dn::Wiring::Connected);
  components.add(std::move(dirichlet));
  components.add(std::move(neumann));
  fuse::FieldRegistry registry;
  for (auto& c : components) {
    const auto r = c.register_fields(registry, graph);
    if (!r.ok()) { o.error = "register_fields: " + r.error().message; return o; }
  }
  fuse::Runner runner{graph, lowered.dag, sched.plan, backend};
  if (const auto r = runner.initialize(components, registry); !r.ok()) {
    o.error = "initialize: " + r.error().message; return o;
  }
  for (int p = 0; p < periods; ++p) {
    if (const auto r = runner.run(components, 1); !r.ok()) {
      o.error = "run: " + r.error().message; return o;
    }
    if (!runner.iteration_stats().empty()) {
      o.per_period_history.push_back(runner.iteration_stats().front().residual_history);
    } else {
      o.per_period_history.emplace_back();
    }
  }
  o.checkpoint_verifications = runner.stats().checkpoint_verifications;
  o.ok = true;
  return o;
}

void run_predictor_compare(std::FILE* out) {
  std::fprintf(out, "predictor,period,newton_steps,checkpoint_verifications_total\n");
  const struct { const char* name; fuse::IterationPredictor predictor; int order; } cases[] = {
      {"AdvanceOnce", fuse::IterationPredictor::AdvanceOnce, 1},
      {"PreviousWindowValue", fuse::IterationPredictor::PreviousWindowValue, 1},
      {"Extrapolate", fuse::IterationPredictor::Extrapolate, 2},
  };
  for (const auto& c : cases) {
    fuse::NewtonConfig cfg;
    cfg.residual_path = fuse::NewtonResidualPath::Direct;
    const fuse::CouplingGraph graph = build_dn_graph_newton(cfg, 50, c.predictor, c.order);
    const DnOutcome o = run_dn(graph, kPeriods);
    if (!o.ok) { std::fprintf(stderr, "%s: %s\n", c.name, o.error.c_str()); continue; }
    for (std::size_t p = 0; p < o.per_period_history.size(); ++p) {
      std::fprintf(out, "%s,%zu,%zu,%lld\n", c.name, p, o.per_period_history[p].size(),
                   static_cast<long long>(o.checkpoint_verifications));
    }
  }
}

void run_dn_heat_residuals(std::FILE* out) {
  std::fprintf(out, "accelerator,sweep,residual\n");
  {
    const fuse::CouplingGraph graph = build_dn_graph_accel(
        fuse::AccelConfig{.kind = fuse::AccelKind::None}, 20000);
    const DnOutcome o = run_dn(graph, kPeriods);
    if (o.ok && !o.per_period_history.empty()) {
      const auto& h = o.per_period_history.back();
      for (std::size_t s = 0; s < h.size(); ++s) std::fprintf(out, "picard,%zu,%.10e\n", s, h[s]);
    } else { std::fprintf(stderr, "picard: %s\n", o.error.c_str()); }
  }
  {
    const fuse::CouplingGraph graph = build_dn_graph_accel(
        fuse::AccelConfig{.kind = fuse::AccelKind::Aitken, .initial_relaxation = 0.5}, 2000);
    const DnOutcome o = run_dn(graph, kPeriods);
    if (o.ok && !o.per_period_history.empty()) {
      const auto& h = o.per_period_history.back();
      for (std::size_t s = 0; s < h.size(); ++s) std::fprintf(out, "aitken,%zu,%.10e\n", s, h[s]);
    } else { std::fprintf(stderr, "aitken: %s\n", o.error.c_str()); }
  }
  {
    const fuse::CouplingGraph graph = build_dn_graph_accel(
        fuse::AccelConfig{.kind = fuse::AccelKind::IQN_ILS, .initial_relaxation = 0.5,
                          .reuse = 8, .filter = fuse::FilterKind::None}, 200);
    const DnOutcome o = run_dn(graph, kPeriods);
    if (o.ok && !o.per_period_history.empty()) {
      const auto& h = o.per_period_history.back();
      for (std::size_t s = 0; s < h.size(); ++s) std::fprintf(out, "iqn-ils,%zu,%.10e\n", s, h[s]);
    } else { std::fprintf(stderr, "iqn-ils: %s\n", o.error.c_str()); }
  }
  {
    fuse::NewtonConfig cfg;  // defaults: Advance residual path, AdvanceOnce predictor
    const fuse::CouplingGraph graph = build_dn_graph_newton(
        cfg, 50, fuse::IterationPredictor::AdvanceOnce, 1);
    const DnOutcome o = run_dn(graph, kPeriods);
    if (o.ok && !o.per_period_history.empty()) {
      const auto& h = o.per_period_history.back();
      for (std::size_t s = 0; s < h.size(); ++s) std::fprintf(out, "newton,%zu,%.10e\n", s, h[s]);
    } else { std::fprintf(stderr, "newton: %s\n", o.error.c_str()); }
  }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <window-convergence|predictor-compare|dn-heat-residuals> <out.csv>\n",
                 argv[0]);
    return 1;
  }
  const std::string mode = argv[1];
  std::FILE* out = std::fopen(argv[2], "w");
  if (!out) { std::fprintf(stderr, "cannot open %s for writing\n", argv[2]); return 1; }
  if (mode == "window-convergence") run_window_convergence(out);
  else if (mode == "predictor-compare") run_predictor_compare(out);
  else if (mode == "dn-heat-residuals") run_dn_heat_residuals(out);
  else { std::fprintf(stderr, "unknown mode '%s'\n", mode.c_str()); std::fclose(out); return 1; }
  std::fclose(out);
  return 0;
}
