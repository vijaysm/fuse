// SPDX-License-Identifier: BSD-3-Clause
/// The direct-residual-path test:
/// `NewtonConfig::residual_path = Advance|Direct`. Same two-fixture
/// convention test/runtime/newton_norm_test.cpp's own top comment
/// states: `make_newton_setup()`/`NewtonDnHeatFixture` are duplicated
/// from test/runtime/newton_region_test.cpp (this file needs the
/// `mutate_before_init` hook that file's own copy carries, to bolt a
/// bare window scope on for the E-NEWTON-DIRECT-WINDOW test, so it is
/// duplicated here rather than the newton_norm_test.cpp copy that
/// dropped it); a second, synthetic fixture (`RollbackGateFixture`)
/// is new, built to control ONE thing newton_region_test.cpp's own
/// dn_heat components cannot: `capabilities()`'s own rollback bit.
#include <gtest/gtest.h>
#include <fuse/base/units.hpp>
#include <fuse/backend/serial_backend.hpp>
#include <fuse/ir/lowering.hpp>
#include <fuse/model/iteration.hpp>
#include <fuse/runtime/component.hpp>
#include <fuse/runtime/runner.hpp>

#include "dn_component.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using fuse::ComponentSet;
using fuse::ConvergenceCriterion;
using fuse::CouplingGraph;
using fuse::NewtonConfig;
using fuse::NewtonResidualPath;
using fuse::Rational;

namespace {

constexpr std::size_t kNewtonN = dn::kStrips;

struct NewtonDnHeatFixture {
  fuse::CouplingGraph        graph;
  fuse::SerialMeshBackend    backend;
  fuse::ComponentSet         components;
  dn::DirichletSlab*         dirichlet = nullptr;
  dn::NeumannSlab*           neumann = nullptr;
  fuse::FieldRegistry        registry;
  std::unique_ptr<fuse::Runner> runner;
  fuse::Result<void> init = fuse::Result<void>::success();
};

/// Mirrors test/runtime/newton_region_test.cpp's own `make_newton_setup()`
/// exactly (same graph, same two dn_heat components, same
/// `mutate_before_init` hook for bolting on a bare window scope).
NewtonDnHeatFixture make_newton_setup(
    int max_iterations, fuse::NewtonConfig cfg = {},
    fuse::RunnerConfig rcfg = {}, double beta = 0.0,
    const std::function<void(fuse::CouplingGraph&)>& mutate_before_init = nullptr) {
  NewtonDnHeatFixture s;
  fuse::CouplingGraph& g = s.graph;
  const std::string src = "generated:line:" + std::to_string(kNewtonN);
  const auto m1 = g.add_mesh(fuse::MeshDecl{.name = "iface_1", .source = src});
  const auto m2 = g.add_mesh(fuse::MeshDecl{.name = "iface_2", .source = src});
  const auto r1 = g.add_region(fuse::Region{.name = "iface_1", .mesh = m1, .dimension = 1});
  const auto r2 = g.add_region(fuse::Region{.name = "iface_2", .mesh = m2, .dimension = 1});

  const auto cd = g.add_component(fuse::ComponentDecl{
      .name = "dirichlet", .ranks = {0, 1}, .interval = fuse::Rational{1}});
  const auto cn = g.add_component(fuse::ComponentDecl{
      .name = "neumann", .ranks = {1, 1}, .interval = fuse::Rational{1}});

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
  const auto temp = g.add_channel("wall_temperature", u_out, u_in);
  g.channel(temp).lag(1).allow_time_level_mismatch(
      "resolved by the Dirichlet-Neumann implicit coupling group");

  ConvergenceCriterion crit;
  crit.add(fuse::Converged::Relative(1e-6, "u_wall"));
  crit.add(fuse::Converged::Relative(1e-6, "q_wall"));

  g.iterate({flux, temp})
      .name("dirichlet_neumann")
      .until(std::move(crit))
      .max_iterations(max_iterations)
      .newton(cfg);

  for (std::uint32_t i = 0; i < g.mesh_count(); ++i) {
    const auto r = s.backend.load(g.mesh(fuse::MeshId{i}));
    if (!r.ok()) { ADD_FAILURE() << "mesh load: " << r.error().message; return s; }
  }
  const auto lowered = lower(g);
  if (!lowered.ok()) { ADD_FAILURE() << lowered.diags.to_string(); return s; }
  const fuse::ClockSet clocks{g};
  auto sched = schedule(g, lowered.dag, clocks, fuse::make_region_sizes(g, lowered.dag, s.backend));
  if (!sched.ok()) { ADD_FAILURE() << sched.diags.to_string(); return s; }

  auto dirichlet = std::make_unique<dn::DirichletSlab>(
      "dirichlet", kNewtonN, dn::Wiring::Connected, beta);
  auto neumann = std::make_unique<dn::NeumannSlab>("neumann", kNewtonN, dn::Wiring::Connected);
  s.dirichlet = dirichlet.get();
  s.neumann = neumann.get();
  s.components.add(std::move(dirichlet));
  s.components.add(std::move(neumann));
  for (auto& c : s.components) {
    const auto r = c.register_fields(s.registry, g);
    if (!r.ok()) ADD_FAILURE() << "register_fields: " << r.error().message;
  }

  s.runner = std::make_unique<fuse::Runner>(g, lowered.dag, sched.plan, s.backend);
  if (mutate_before_init) mutate_before_init(g);
  s.init = s.runner->initialize(s.components, s.registry, rcfg);
  return s;
}

}  // namespace

// ---------------------------------------------------------------------------
// (1) F(x) is bit-identical between Advance and Direct, at several x, on
// both the affine (beta = 0) and the nonlinear k(T) (beta != 0) variant.
// dn_heat's own DirichletSlab::evaluate_residual()/NeumannSlab::evaluate_
// residual() (examples/dn_heat/dn_component.hpp) already compute the SAME
// formula advance() does, just without the save/restore bracket -- this
// test proves that at the Runner level, not only by inspection.
// ---------------------------------------------------------------------------
TEST(NewtonDirect, FMatchesAdvanceBitIdenticallyOnTheAffineMap) {
  // residual_path: Direct -- NOT because this test runs a Direct solve
  // (it calls neither run_period() nor run_region_newton() at all), but
  // because resolve_regions() only resolves RegionRuntime::newton_direct_
  // members for a region actually configured for Direct (this file's own
  // sibling, src/runtime/iteration.cpp); region_fixed_point_residual_
  // direct() refuses E-RT-REGION otherwise (its own doc comment,
  // fuse/runtime/runner.hpp). region_fixed_point_residual() (Advance) is
  // unaffected by this setting either way -- it is what this test
  // compares Direct against.
  NewtonConfig cfg;
  cfg.residual_path = NewtonResidualPath::Direct;
  NewtonDnHeatFixture s = make_newton_setup(/*max_iterations=*/30, cfg, /*rcfg=*/{}, /*beta=*/0.0);
  ASSERT_TRUE(s.init.ok()) << s.init.error().message;

  const auto advance_fpr = s.runner->region_fixed_point_residual(0, s.components);
  ASSERT_TRUE(advance_fpr.ok()) << advance_fpr.error().message;
  const auto direct_fpr = s.runner->region_fixed_point_residual_direct(0, s.components);
  ASSERT_TRUE(direct_fpr.ok()) << direct_fpr.error().message;
  ASSERT_EQ(advance_fpr.value().n, direct_fpr.value().n);
  const std::size_t n = advance_fpr.value().n;

  // Several x, none of them the trivial all-zero vector: the all-ones
  // vector, a per-entry ramp, and a negative vector (q/u has no sign
  // constraint in this affine model).
  const std::vector<std::vector<double>> xs = {
      std::vector<double>(n, 1.0),
      [n] { std::vector<double> v(n); for (std::size_t i = 0; i < n; ++i) v[i] = 10.0 + i; return v; }(),
      std::vector<double>(n, -3.5),
  };
  for (const std::vector<double>& x : xs) {
    std::vector<double> f_advance(n, 0.0), f_direct(n, 0.0);
    ASSERT_TRUE(advance_fpr.value().evaluate(x, f_advance).ok());
    ASSERT_TRUE(direct_fpr.value().evaluate(x, f_direct).ok());
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_EQ(f_advance[i], f_direct[i])
          << "entry " << i << " of F(x) disagrees between Advance and Direct "
          << "(x[" << i << "]=" << x[i] << ")";
    }
  }
}

TEST(NewtonDirect, FMatchesAdvanceBitIdenticallyOnTheNonlinearConductivity) {
  // Same reason as FMatchesAdvanceBitIdenticallyOnTheAffineMap above:
  // residual_path: Direct is what makes RegionRuntime::newton_direct_
  // members resolve at all.
  NewtonConfig cfg;
  cfg.residual_path = NewtonResidualPath::Direct;
  NewtonDnHeatFixture s = make_newton_setup(/*max_iterations=*/30, cfg, /*rcfg=*/{}, /*beta=*/0.1);
  ASSERT_TRUE(s.init.ok()) << s.init.error().message;

  const auto advance_fpr = s.runner->region_fixed_point_residual(0, s.components);
  ASSERT_TRUE(advance_fpr.ok()) << advance_fpr.error().message;
  const auto direct_fpr = s.runner->region_fixed_point_residual_direct(0, s.components);
  ASSERT_TRUE(direct_fpr.ok()) << direct_fpr.error().message;
  const std::size_t n = advance_fpr.value().n;

  const std::vector<std::vector<double>> xs = {
      std::vector<double>(n, 1.0),
      [n] { std::vector<double> v(n); for (std::size_t i = 0; i < n; ++i) v[i] = 10.0 + i; return v; }(),
  };
  for (const std::vector<double>& x : xs) {
    std::vector<double> f_advance(n, 0.0), f_direct(n, 0.0);
    ASSERT_TRUE(advance_fpr.value().evaluate(x, f_advance).ok());
    ASSERT_TRUE(direct_fpr.value().evaluate(x, f_direct).ok());
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_EQ(f_advance[i], f_direct[i])
          << "entry " << i << " of F(x) disagrees between Advance and Direct "
          << "(nonlinear conductivity, x[" << i << "]=" << x[i] << ")";
    }
  }
}

// ---------------------------------------------------------------------------
// (2) The full Newton trajectory (iterates/residual history/GMRES counts)
// is identical whichever seam the solve itself uses, since each F
// evaluation agrees bit for bit (test (1) above) and the substrate's own
// algebra is otherwise unchanged -- MFFD/GMRES/line-search see the IDENTICAL
// ResidualFn behaviour, just reached through a different code path.
// ---------------------------------------------------------------------------
TEST(NewtonDirect, FullNewtonTrajectoryIsIdenticalBetweenAdvanceAndDirect) {
  NewtonConfig advance_cfg;
  advance_cfg.residual_path = NewtonResidualPath::Advance;
  NewtonDnHeatFixture advance_s = make_newton_setup(/*max_iterations=*/30, advance_cfg);
  ASSERT_TRUE(advance_s.init.ok()) << advance_s.init.error().message;
  ASSERT_TRUE(advance_s.runner->run_period(advance_s.components).ok());

  NewtonConfig direct_cfg;
  direct_cfg.residual_path = NewtonResidualPath::Direct;
  NewtonDnHeatFixture direct_s = make_newton_setup(/*max_iterations=*/30, direct_cfg);
  ASSERT_TRUE(direct_s.init.ok()) << direct_s.init.error().message;
  ASSERT_TRUE(direct_s.runner->run_period(direct_s.components).ok());

  const fuse::IterationStats& advance_st = advance_s.runner->iteration_stats()[0];
  const fuse::IterationStats& direct_st = direct_s.runner->iteration_stats()[0];
  EXPECT_TRUE(advance_st.converged);
  EXPECT_TRUE(direct_st.converged);
  EXPECT_EQ(advance_st.iterations, direct_st.iterations);
  ASSERT_EQ(advance_st.residual_history.size(), direct_st.residual_history.size());
  for (std::size_t k = 0; k < advance_st.residual_history.size(); ++k) {
    EXPECT_EQ(advance_st.residual_history[k], direct_st.residual_history[k])
        << "residual_history[" << k << "] disagrees";
  }
  // The committing verification sweep always advances real state through
  // advance() for BOTH paths (run_region_newton()'s own comment) -- the
  // persisted q/u at the converged iterate must therefore agree too.
  for (std::size_t i = 0; i < kNewtonN; ++i) {
    EXPECT_EQ(advance_s.dirichlet->q()[i], direct_s.dirichlet->q()[i]) << "q[" << i << "]";
    EXPECT_EQ(advance_s.neumann->u()[i], direct_s.neumann->u()[i]) << "u[" << i << "]";
  }
}

// ---------------------------------------------------------------------------
// (3) E-NEWTON-DIRECT-WINDOW: a window-scoped region selecting
// residual_path: Direct is refused at setup. Reuses newton_region_test.cpp's
// own "bare CouplingWindowScope" trick (AWindowScopedRegionWithNoConfigured
// WindowMembersIsANoOp) -- R.window_scoped becomes true from this alone,
// which is all THIS refusal (resolve_regions(), checked before window
// members are even resolved) reads.
// ---------------------------------------------------------------------------
TEST(NewtonDirect, AWindowScopedRegionSelectingDirectIsRefusedAtSetup) {
  NewtonConfig cfg;
  cfg.residual_path = NewtonResidualPath::Direct;
  NewtonDnHeatFixture s = make_newton_setup(
      /*max_iterations=*/30, cfg, /*rcfg=*/{}, /*beta=*/0.0,
      [](fuse::CouplingGraph& g) {
        fuse::CouplingWindowScope scope;
        scope.explicit_interval = fuse::Rational{1};
        const_cast<fuse::IterationRegionDecl&>(
            g.iteration_region(fuse::IterationRegionIdx{0}))
            .window_scope = std::move(scope);
      });
  ASSERT_FALSE(s.init.ok());
  EXPECT_EQ(s.init.error().code, "E-NEWTON-DIRECT-WINDOW") << s.init.error().message;
  EXPECT_NE(s.init.error().message.find("dirichlet_neumann"), std::string::npos)
      << s.init.error().message;
}

// ---------------------------------------------------------------------------
// (4) The rollback gate, now predictor-specific. With the DEFAULT
// predictor (`IterationPredictor::AdvanceOnce`), a component without
// rollback still cannot run Newton on Direct -- NOT because Direct itself
// demands rollback (it does not save or restore component state at all),
// but because `verify_rollback_support()` (src/runtime/checkpoint_
// support.cpp) refuses E-ITER-NOROLLBACK for every CHECKPOINTED member of
// ANY iteration region whose predictor is AdvanceOnce, at the single call
// site inside `resolve_regions()`, BEFORE any Newton-specific code
// (Advance's own setup, Direct's own build_newton_direct_members()) is
// ever reached. The SAME refusal, by the SAME code, fires for Advance too
// -- proved below by firing it both ways, rather than asserting it fires
// for Direct alone and leaving the comparison unverified. A region whose
// predictor is `PreviousWindowValue`/`Extrapolate`, paired with Direct,
// is exactly the combination that admits a rollback-free member instead
// (the convergence-equivalence test below).
// ---------------------------------------------------------------------------

/// A synthetic one-field, affine component with a CALLER-CHOSEN rollback
/// bit -- dn_heat's own DirichletSlab/NeumannSlab hardcode `rollback=true`
/// (examples/dn_heat/dn_component.hpp), so this finding needs its own
/// minimal component, the same reason test/runtime/newton_norm_test.cpp's
/// own `DiagonalComponent` needed its own (independently-controllable
/// field scale there; independently-controllable rollback bit here).
/// `rollback` is a constructor parameter (default `false`, this class's
/// own original purpose) rather than hardcoded, so the SAME physics
/// (`out = 0.5 * in + 1`) can build both the rollback-capable reference
/// run and the rollback-free test run the predictor track's own
/// convergence-equivalence test compares.
class NoRollbackComponent final : public fuse::Component, public fuse::ImplicitComponent {
 public:
  NoRollbackComponent(std::string name, std::size_t n, bool rollback = false)
      : name_(std::move(name)), n_(n), rollback_(rollback), out_(n, 0.0), in_(n, 0.0) {}

  [[nodiscard]] std::string name() const override { return name_; }

  fuse::Result<void> register_fields(fuse::FieldRegistry& reg,
                                     const fuse::CouplingGraph& g) override {
    const auto cid = g.find_component(name_);
    if (!cid.has_value()) {
      return fuse::Failure{"E-EX-COMP", "component '" + name_ + "' not in graph"};
    }
    for (const fuse::FieldId f : g.component(*cid).fields) {
      const bool provides = g.field(f).intent == fuse::Intent::Provides;
      double* base = provides ? out_.data() : in_.data();
      auto r = reg.bind(f, fuse::FieldRef{base, fuse::Layout{.stride = 1, .count = n_},
                                          fuse::MemorySpace::Host});
      if (!r.ok()) return r;
    }
    return fuse::Result<void>::success();
  }

  fuse::Result<void> advance(const fuse::StepContext&) override {
    for (std::size_t i = 0; i < n_; ++i) out_[i] = 0.5 * in_[i] + 1.0;
    return fuse::Result<void>::success();
  }
  // `rollback_ == false` (this class's own original, default-constructed
  // purpose): a plain no-op, identical to not overriding these at all --
  // supports_rollback() reports false, so nothing that first checks that
  // bit ever calls these. `rollback_ == true` (the convergence-
  // equivalence test's own reference run): a REAL save/restore of `out_`,
  // the only state `advance()` mutates -- enough to make
  // supports_rollback()'s own promise genuine, not merely declared.
  fuse::Result<void> save_state() override {
    if (rollback_) saved_out_ = out_;
    return fuse::Result<void>::success();
  }
  fuse::Result<void> restore_state() override {
    if (rollback_) out_ = saved_out_;
    return fuse::Result<void>::success();
  }
  [[nodiscard]] std::uint64_t capabilities() const override {
    return fuse::make_capabilities(rollback_, fuse::DeterminismLevel::Bitwise,
                                   /*hidden_state=*/false) |
           fuse::kCapabilityResidual;
  }
  fuse::Result<void> evaluate_residual(const fuse::StepContext&,
                                       std::span<const double> interface_in,
                                       std::span<double> residual_out) override {
    for (std::size_t i = 0; i < n_; ++i) residual_out[i] = 0.5 * interface_in[i] + 1.0;
    return fuse::Result<void>::success();
  }
  [[nodiscard]] fuse::ImplicitComponent* implicit() override { return this; }

  /// This member's own registered Provides storage, read back by the
  /// convergence-equivalence test after a period has run.
  [[nodiscard]] const std::vector<double>& out() const { return out_; }

 private:
  std::string name_;
  std::size_t n_;
  bool rollback_;
  std::vector<double> out_;
  std::vector<double> saved_out_;
  std::vector<double> in_;
};

struct RollbackGateFixture {
  fuse::CouplingGraph graph;
  fuse::SerialMeshBackend backend;
  fuse::ComponentSet components;
  fuse::FieldRegistry registry;
  std::unique_ptr<fuse::Runner> runner;
  fuse::Result<void> init = fuse::Result<void>::success();
  NoRollbackComponent* a = nullptr;
  NoRollbackComponent* b = nullptr;
};

/// A trivial two-component, one-channel-each-way region. `residual_path`
/// and `predictor` are what the predictor track's own tests vary;
/// `rollback` (default `false`, every pre-existing call site's own
/// behaviour) builds both members with a REAL save/restore pair when
/// `true`, for the convergence-equivalence test's own reference run.
RollbackGateFixture make_rollback_gate_setup(
    NewtonResidualPath path,
    fuse::IterationPredictor predictor = fuse::IterationPredictor::AdvanceOnce,
    bool rollback = false) {
  RollbackGateFixture s;
  CouplingGraph& g = s.graph;
  constexpr std::size_t n = 4;
  const std::string src = "generated:line:" + std::to_string(n);
  const auto m = g.add_mesh(fuse::MeshDecl{.name = "iface", .source = src});
  const auto r = g.add_region(fuse::Region{.name = "iface", .mesh = m, .dimension = 1});

  const auto c_a = g.add_component(
      fuse::ComponentDecl{.name = "a", .ranks = {0, 1}, .interval = Rational{1}});
  const auto c_b = g.add_component(
      fuse::ComponentDecl{.name = "b", .ranks = {1, 1}, .interval = Rational{1}});

  const auto a_out = g.add_field(c_a, fuse::FieldSpec{
      .name = "a_out", .region = r, .units = fuse::units::kDimensionless,
      .intent = fuse::Intent::Provides});
  const auto b_in = g.add_field(c_a, fuse::FieldSpec{
      .name = "b_in", .region = r, .units = fuse::units::kDimensionless,
      .intent = fuse::Intent::Requires});
  const auto a_in = g.add_field(c_b, fuse::FieldSpec{
      .name = "a_in", .region = r, .units = fuse::units::kDimensionless,
      .intent = fuse::Intent::Requires});
  const auto b_out = g.add_field(c_b, fuse::FieldSpec{
      .name = "b_out", .region = r, .units = fuse::units::kDimensionless,
      .intent = fuse::Intent::Provides});

  const auto a2b = g.add_channel("a2b", a_out, a_in);
  const auto b2a = g.add_channel("b2a", b_out, b_in);
  g.channel(b2a).lag(1).allow_time_level_mismatch("implicit coupling group");

  ConvergenceCriterion crit;
  crit.add(fuse::Converged::Relative(1e-6, "a_out"));
  crit.add(fuse::Converged::Relative(1e-6, "b_out"));

  NewtonConfig cfg;
  cfg.residual_path = path;
  g.iterate({a2b, b2a})
      .name("a_b")
      .until(std::move(crit))
      .max_iterations(30)
      .newton(cfg)
      .predictor(predictor);

  for (std::uint32_t i = 0; i < g.mesh_count(); ++i) {
    const auto lr = s.backend.load(g.mesh(fuse::MeshId{i}));
    if (!lr.ok()) { ADD_FAILURE() << "mesh load: " << lr.error().message; return s; }
  }
  const auto lowered = lower(g);
  if (!lowered.ok()) { ADD_FAILURE() << lowered.diags.to_string(); return s; }
  const fuse::ClockSet clocks{g};
  auto sched = schedule(g, lowered.dag, clocks, fuse::make_region_sizes(g, lowered.dag, s.backend));
  if (!sched.ok()) { ADD_FAILURE() << sched.diags.to_string(); return s; }

  auto a_comp = std::make_unique<NoRollbackComponent>("a", n, rollback);
  auto b_comp = std::make_unique<NoRollbackComponent>("b", n, rollback);
  s.a = a_comp.get();
  s.b = b_comp.get();
  s.components.add(std::move(a_comp));
  s.components.add(std::move(b_comp));
  for (auto& c : s.components) {
    const auto rr = c.register_fields(s.registry, g);
    if (!rr.ok()) ADD_FAILURE() << "register_fields: " << rr.error().message;
  }

  s.runner = std::make_unique<fuse::Runner>(g, lowered.dag, sched.plan, s.backend);
  s.init = s.runner->initialize(s.components, s.registry, fuse::RunnerConfig{});
  return s;
}

// Predictor-specific: this is the AdvanceOnce predictor's own refusal
// (the default -- every call site before the predictor track existed).
// PreviousWindowValue/Extrapolate, below, is the opposite finding.
TEST(NewtonDirect, AMemberWithoutRollbackRefusesNewtonOnDirectWithTheAdvanceOncePredictor) {
  RollbackGateFixture s = make_rollback_gate_setup(
      NewtonResidualPath::Direct, fuse::IterationPredictor::AdvanceOnce);
  ASSERT_FALSE(s.init.ok());
  EXPECT_EQ(s.init.error().code, "E-ITER-NOROLLBACK") << s.init.error().message;
}

// This test's own purpose: confirm that the IDENTICAL refusal, for the
// IDENTICAL reason, fires when the same no-rollback component instead
// selects residual_path: Advance, AT THE SAME (AdvanceOnce) predictor --
// `Advance residual path -> rollback required` regardless of predictor
// (the derivation verify_iteration_region() applies, src/runtime/
// checkpoint_support.cpp), so this refusal is not something introduced
// by, or specific to, Direct. The refusal is by name, rather than
// claiming the benefit of running without rollback; this test's own
// PASSED/FAILED result, not this comment, is the check.
TEST(NewtonDirect, TheSameRefusalFiresForAdvanceTooWithTheAdvanceOncePredictor) {
  RollbackGateFixture s = make_rollback_gate_setup(
      NewtonResidualPath::Advance, fuse::IterationPredictor::AdvanceOnce);
  ASSERT_FALSE(s.init.ok());
  EXPECT_EQ(s.init.error().code, "E-ITER-NOROLLBACK") << s.init.error().message;
}

// ---------------------------------------------------------------------------
// (4b) The relief itself: Direct paired with PreviousWindowValue admits a
// member with NO rollback support at all -- the SAME NoRollbackComponent,
// the SAME graph, the ONLY thing that changed from the refusal above is
// the predictor.
// ---------------------------------------------------------------------------
TEST(NewtonDirect, ARollbackFreeMemberIsAdmittedOnDirectWithThePreviousWindowValuePredictor) {
  RollbackGateFixture s = make_rollback_gate_setup(
      NewtonResidualPath::Direct, fuse::IterationPredictor::PreviousWindowValue,
      /*rollback=*/false);
  ASSERT_TRUE(s.init.ok()) << s.init.error().message;
}

// Convergence equivalence: a rollback-free member on Direct with the
// PreviousWindowValue predictor converges to the SAME solution a
// rollback-capable member reaches on Direct with the default (AdvanceOnce)
// predictor. Tolerance: 1e-6, the exact relative tolerance this fixture's
// own convergence criterion (`Converged::Relative(1e-6, ...)` on both
// "a_out" and "b_out") already guarantees each run's own converged values
// satisfy -- not bit-identical, because the two runs seed x_0 differently
// (a real generic-tick advance vs. the previous period's raw, zero-
// initialized value) and Newton's own line search/GMRES can take a
// different trajectory to the SAME fixed point. The fixed point itself is
// known exactly for this affine pair (`out = 0.5 * in + 1` both ways,
// one channel lagged by one iteration): solving `x = 0.5*(0.5*x+1)+1`
// gives `x = 2` for every entry of both components, so both runs are also
// checked against that closed form directly, not only against each other.
TEST(NewtonDirect, ARollbackFreeMemberOnDirectConvergesToTheSameSolutionAsTheRollbackCapableRun) {
  constexpr double kTol = 1e-6;

  RollbackGateFixture reference = make_rollback_gate_setup(
      NewtonResidualPath::Direct, fuse::IterationPredictor::AdvanceOnce,
      /*rollback=*/true);
  ASSERT_TRUE(reference.init.ok()) << reference.init.error().message;
  ASSERT_TRUE(reference.runner->run_period(reference.components).ok());
  EXPECT_TRUE(reference.runner->iteration_stats()[0].converged);

  RollbackGateFixture test = make_rollback_gate_setup(
      NewtonResidualPath::Direct, fuse::IterationPredictor::PreviousWindowValue,
      /*rollback=*/false);
  ASSERT_TRUE(test.init.ok()) << test.init.error().message;
  ASSERT_TRUE(test.runner->run_period(test.components).ok());
  EXPECT_TRUE(test.runner->iteration_stats()[0].converged);

  ASSERT_EQ(reference.a->out().size(), test.a->out().size());
  for (std::size_t i = 0; i < reference.a->out().size(); ++i) {
    EXPECT_NEAR(reference.a->out()[i], 2.0, kTol) << "reference a_out[" << i << "]";
    EXPECT_NEAR(test.a->out()[i], 2.0, kTol) << "test (rollback-free) a_out[" << i << "]";
    EXPECT_NEAR(reference.a->out()[i], test.a->out()[i], kTol)
        << "a_out[" << i << "] disagrees between the rollback-capable "
        << "reference and the rollback-free test";
  }
  ASSERT_EQ(reference.b->out().size(), test.b->out().size());
  for (std::size_t i = 0; i < reference.b->out().size(); ++i) {
    EXPECT_NEAR(reference.b->out()[i], 2.0, kTol) << "reference b_out[" << i << "]";
    EXPECT_NEAR(test.b->out()[i], 2.0, kTol) << "test (rollback-free) b_out[" << i << "]";
    EXPECT_NEAR(reference.b->out()[i], test.b->out()[i], kTol)
        << "b_out[" << i << "] disagrees between the rollback-capable "
        << "reference and the rollback-free test";
  }
}

// ---------------------------------------------------------------------------
// (5) Cost: one F evaluation, Advance vs Direct, median of >= 7 repetitions
// after a warm-up call (JIT/cache effects, the SAME discipline this
// project's own benchmark code -- examples/*/main.cpp's own timing
// sections -- already follows). This test reports whatever ratio it measures and
// flags NOISY rather than asserting a specific speed relationship, since
// a loaded host can move either number around.
// ---------------------------------------------------------------------------
TEST(NewtonDirect, OneFEvaluationIsTimedBothWaysAndReportedWhicheverWayItFalls) {
  // residual_path: Direct, the same reason the bit-identity tests above
  // need it -- region_fixed_point_residual_direct() refuses E-RT-REGION
  // otherwise.
  NewtonConfig cfg;
  cfg.residual_path = NewtonResidualPath::Direct;
  NewtonDnHeatFixture s = make_newton_setup(/*max_iterations=*/30, cfg, /*rcfg=*/{}, /*beta=*/0.0);
  ASSERT_TRUE(s.init.ok()) << s.init.error().message;

  const auto advance_fpr = s.runner->region_fixed_point_residual(0, s.components);
  ASSERT_TRUE(advance_fpr.ok()) << advance_fpr.error().message;
  const auto direct_fpr = s.runner->region_fixed_point_residual_direct(0, s.components);
  ASSERT_TRUE(direct_fpr.ok()) << direct_fpr.error().message;
  const std::size_t n = advance_fpr.value().n;
  std::vector<double> x(n, 1.0), f(n, 0.0);

  constexpr int kReps = 11;  // >= 7
  const auto time_one = [&](const fuse::FixedPointResidual& fpr) {
    // Warm-up (not timed): first call on a fresh fixture pays one-time
    // allocation/cache costs (std::vector growth inside evaluate_region_
    // residual{,_direct}()'s own save/restore snapshots) a later call does
    // not -- timing it would measure that, not the steady-state cost this
    // test wants.
    (void)fpr.evaluate(x, f);
    std::vector<double> samples(kReps);
    for (int k = 0; k < kReps; ++k) {
      const auto t0 = std::chrono::steady_clock::now();
      const auto r = fpr.evaluate(x, f);
      const auto t1 = std::chrono::steady_clock::now();
      if (!r.ok()) { ADD_FAILURE() << r.error().message; return 0.0; }
      samples[k] = std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];  // median
  };

  const double advance_ns = time_one(advance_fpr.value());
  const double direct_ns = time_one(direct_fpr.value());

  // `load1` (1-minute load average, POSIX getloadavg()): the
  // disclosure for a timing measurement taken on a host that may be busy
  // with other builds. >kNoisyLoadThreshold flags the result NOISY
  // rather than silently reporting a number a loaded host may have
  // distorted.
  double load[3] = {0.0, 0.0, 0.0};
  const bool have_load = getloadavg(load, 3) == 3;
  // NOT this host's own core count (12) -- a fixed threshold picked
  // between the two load1 values observed while measuring this
  // comparison: 6.72 (not noisy, ratio=0.9923) and 8.41 (noisy,
  // ratio=1.1485), so a result
  // taken under a load similar to the second is flagged rather than
  // silently reported as clean.
  constexpr double kNoisyLoadThreshold = 8.0;
  const bool noisy = !have_load || load[0] > kNoisyLoadThreshold;

  fprintf(stderr,
         "[NewtonDirect] median F evaluation (n=%zu, %d reps): advance=%.1fns "
         "direct=%.1fns ratio(direct/advance)=%.4f load1=%.2f %s\n",
         n, kReps, advance_ns, direct_ns, direct_ns / advance_ns,
         have_load ? load[0] : -1.0, noisy ? "[NOISY]" : "");

  // Both must be positive, finite measurements -- the only thing actually
  // ASSERTED; the ratio itself is reported above, not gated on here, exactly
  // because a loaded 12-core host can move it either direction.
  EXPECT_GT(advance_ns, 0.0);
  EXPECT_GT(direct_ns, 0.0);
}

// ---------------------------------------------------------------------------
// (6) `E-NEWTON-DIRECT-MUTATION`: evaluate_region_residual_direct()'s own
// byte-comparison check (src/runtime/fixed_point_residual.cpp) catches a
// Direct member whose evaluate_residual() breaks its own contract by
// ALSO writing into its own registered Provides storage directly, not
// only into the caller-supplied residual_out buffer -- the mutation
// `ImplicitComponent::evaluate_residual()`'s own doc comment forbids.
// kCapabilityRollback IS set here (rollback=true), so the pre-existing
// rollback gate never fires; this is a different refusal entirely.
// ---------------------------------------------------------------------------
namespace {

class MutatingDirectComponent final : public fuse::Component, public fuse::ImplicitComponent {
 public:
  MutatingDirectComponent(std::string name, std::size_t n)
      : name_(std::move(name)), n_(n), out_(n, 0.0), in_(n, 0.0) {}

  [[nodiscard]] std::string name() const override { return name_; }

  fuse::Result<void> register_fields(fuse::FieldRegistry& reg,
                                     const fuse::CouplingGraph& g) override {
    const auto cid = g.find_component(name_);
    if (!cid.has_value()) {
      return fuse::Failure{"E-EX-COMP", "component '" + name_ + "' not in graph"};
    }
    for (const fuse::FieldId f : g.component(*cid).fields) {
      const bool provides = g.field(f).intent == fuse::Intent::Provides;
      double* base = provides ? out_.data() : in_.data();
      auto r = reg.bind(f, fuse::FieldRef{base, fuse::Layout{.stride = 1, .count = n_},
                                          fuse::MemorySpace::Host});
      if (!r.ok()) return r;
    }
    return fuse::Result<void>::success();
  }

  fuse::Result<void> advance(const fuse::StepContext&) override {
    for (std::size_t i = 0; i < n_; ++i) out_[i] = 0.5 * in_[i] + 1.0;
    return fuse::Result<void>::success();
  }
  fuse::Result<void> save_state() override {
    saved_out_ = out_;
    return fuse::Result<void>::success();
  }
  fuse::Result<void> restore_state() override {
    out_ = saved_out_;
    return fuse::Result<void>::success();
  }
  [[nodiscard]] std::uint64_t capabilities() const override {
    return fuse::make_capabilities(/*rollback=*/true, fuse::DeterminismLevel::Bitwise,
                                   /*hidden_state=*/false) |
           fuse::kCapabilityResidual;
  }
  fuse::Result<void> evaluate_residual(const fuse::StepContext&,
                                       std::span<const double> interface_in,
                                       std::span<double> residual_out) override {
    for (std::size_t i = 0; i < n_; ++i) residual_out[i] = 0.5 * interface_in[i] + 1.0;
    // THE DEFECT: also writes directly into the registered Provides
    // storage -- evaluate_residual()'s own contract (fuse/model/
    // iteration.hpp's NewtonResidualPath::Direct doc) forbids mutating
    // anything but the caller-supplied residual_out buffer.
    for (std::size_t i = 0; i < n_; ++i) out_[i] = -999.0;
    return fuse::Result<void>::success();
  }
  [[nodiscard]] fuse::ImplicitComponent* implicit() override { return this; }

 private:
  std::string name_;
  std::size_t n_;
  std::vector<double> out_;
  std::vector<double> saved_out_;
  std::vector<double> in_;
};

}  // namespace

TEST(NewtonDirect, EvaluateResidualMutatingItsOwnProvidesStorageIsRefused) {
  CouplingGraph g;
  constexpr std::size_t n = 4;
  const std::string src = "generated:line:" + std::to_string(n);
  const auto m = g.add_mesh(fuse::MeshDecl{.name = "iface", .source = src});
  const auto r = g.add_region(fuse::Region{.name = "iface", .mesh = m, .dimension = 1});

  const auto c_a = g.add_component(
      fuse::ComponentDecl{.name = "a", .ranks = {0, 1}, .interval = Rational{1}});
  const auto c_b = g.add_component(
      fuse::ComponentDecl{.name = "b", .ranks = {1, 1}, .interval = Rational{1}});

  const auto a_out = g.add_field(c_a, fuse::FieldSpec{
      .name = "a_out", .region = r, .units = fuse::units::kDimensionless,
      .intent = fuse::Intent::Provides});
  const auto b_in = g.add_field(c_a, fuse::FieldSpec{
      .name = "b_in", .region = r, .units = fuse::units::kDimensionless,
      .intent = fuse::Intent::Requires});
  const auto a_in = g.add_field(c_b, fuse::FieldSpec{
      .name = "a_in", .region = r, .units = fuse::units::kDimensionless,
      .intent = fuse::Intent::Requires});
  const auto b_out = g.add_field(c_b, fuse::FieldSpec{
      .name = "b_out", .region = r, .units = fuse::units::kDimensionless,
      .intent = fuse::Intent::Provides});

  const auto a2b = g.add_channel("a2b", a_out, a_in);
  const auto b2a = g.add_channel("b2a", b_out, b_in);
  g.channel(b2a).lag(1).allow_time_level_mismatch("implicit coupling group");

  ConvergenceCriterion crit;
  crit.add(fuse::Converged::Relative(1e-6, "a_out"));
  crit.add(fuse::Converged::Relative(1e-6, "b_out"));

  NewtonConfig cfg;
  cfg.residual_path = NewtonResidualPath::Direct;
  g.iterate({a2b, b2a}).name("a_b").until(std::move(crit)).max_iterations(30).newton(cfg);

  fuse::SerialMeshBackend backend;
  for (std::uint32_t i = 0; i < g.mesh_count(); ++i) {
    const auto lr = backend.load(g.mesh(fuse::MeshId{i}));
    ASSERT_TRUE(lr.ok()) << lr.error().message;
  }
  const auto lowered = lower(g);
  ASSERT_TRUE(lowered.ok()) << lowered.diags.to_string();
  const fuse::ClockSet clocks{g};
  auto sched = schedule(g, lowered.dag, clocks, fuse::make_region_sizes(g, lowered.dag, backend));
  ASSERT_TRUE(sched.ok()) << sched.diags.to_string();

  fuse::ComponentSet components;
  components.add(std::make_unique<MutatingDirectComponent>("a", n));
  components.add(std::make_unique<MutatingDirectComponent>("b", n));
  fuse::FieldRegistry registry;
  for (auto& c : components) {
    const auto rr = c.register_fields(registry, g);
    ASSERT_TRUE(rr.ok()) << rr.error().message;
  }

  fuse::Runner runner(g, lowered.dag, sched.plan, backend);
  const auto init = runner.initialize(components, registry, fuse::RunnerConfig{});
  ASSERT_TRUE(init.ok()) << init.error().message;

  const auto r_period = runner.run_period(components);
  ASSERT_FALSE(r_period.ok())
      << "a Direct member mutating its own Provides storage inside "
         "evaluate_residual() should have been refused";
  EXPECT_EQ(r_period.error().code, "E-NEWTON-DIRECT-MUTATION") << r_period.error().message;
}
