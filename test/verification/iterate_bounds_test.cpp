// SPDX-License-Identifier: BSD-3-Clause
// IterationRegionDecl::bounds (fuse/model/iteration.hpp, FieldBounds): the
// accelerated iterate stays in the declared interval widened to what the
// components returned, so a component is never fed a violation only the
// accelerator made, and a declaration that is wrong cannot move the answer.

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/backend/serial_backend.hpp"
#include "fuse/ir/lowering.hpp"
#include "fuse/model/coupling_graph.hpp"
#include "fuse/runtime/runner.hpp"

namespace {

using fuse::AccelConfig;
using fuse::AccelKind;
using fuse::CouplingGraph;
using fuse::Rational;
using fuse::Result;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::size_t kCells = 3;

/// out[i] = f(in[i], i), stateless. `f` may refuse its input.
class Map final : public fuse::Component {
 public:
  using F = std::function<Result<double>(double, std::size_t)>;
  Map(std::string name, F f) : name_(std::move(name)), f_(std::move(f)) {}
  [[nodiscard]] std::string name() const override { return name_; }
  Result<void> register_fields(fuse::FieldRegistry& reg, const CouplingGraph& g) override {
    for (const fuse::FieldId f : g.component(*g.find_component(name_)).fields) {
      auto& buf = g.field(f).intent == fuse::Intent::Provides ? out : in;
      const auto r = reg.bind(f, fuse::FieldRef{buf.data(),
                                                fuse::Layout{.stride = 1, .count = buf.size()},
                                                fuse::MemorySpace::Host});
      if (!r.ok()) return r;
    }
    return Result<void>::success();
  }
  Result<void> advance(const fuse::StepContext&) override {
    for (std::size_t i = 0; i < in.size(); ++i) {
      const Result<double> v = f_(in[i], i);
      if (!v.ok()) return v.error();
      out[i] = v.value();
      lowest_input = std::min(lowest_input, in[i]);
    }
    return Result<void>::success();
  }
  Result<void> save_state() override {
    saved_ = {in, out};
    return Result<void>::success();
  }
  Result<void> restore_state() override {
    std::copy(saved_.first.begin(), saved_.first.end(), in.begin());
    std::copy(saved_.second.begin(), saved_.second.end(), out.begin());
    return Result<void>::success();
  }
  [[nodiscard]] std::uint64_t capabilities() const override { return fuse::kCapabilityRollback; }

  std::vector<double> in = std::vector<double>(kCells, 0.0);
  std::vector<double> out = std::vector<double>(kCells, 0.0);
  double lowest_input = 0.0;

 private:
  std::string name_;
  F f_;
  std::pair<std::vector<double>, std::vector<double>> saved_;
};

struct Outcome {
  Result<void> result = Result<void>::success();
  bool converged = false;
  int sweeps = 0;
  std::size_t clipped = 0;
  std::vector<double> flux, conc;
  double lowest_conc_fed = 0.0;
};

/// "uptake" turns a concentration into a flux, "supply" the flux into a
/// concentration; `declare` adds the bounds to the region.
[[nodiscard]] Outcome solve(Map::F uptake, Map::F supply, AccelKind kind,
                            const std::function<void(fuse::IterationBuilder&)>& declare) {
  CouplingGraph g;
  const auto m = g.add_mesh(fuse::MeshDecl{.name = "m", .source = "generated:line:3"});
  const auto r = g.add_region(fuse::Region{.name = "r", .mesh = m, .dimension = 1});
  const auto a = g.add_component(
      fuse::ComponentDecl{.name = "uptake", .ranks = {0, 1}, .interval = Rational{1}});
  const auto b = g.add_component(
      fuse::ComponentDecl{.name = "supply", .ranks = {0, 1}, .interval = Rational{1}});
  const auto field = [&](fuse::ComponentId c, const char* name, fuse::Intent intent) {
    return g.add_field(c, fuse::FieldSpec{.name = name, .region = r,
                                          .units = fuse::units::kDimensionless,
                                          .intent = intent});
  };
  const auto flux = field(a, "flux", fuse::Intent::Provides);
  const auto conc_in = field(a, "conc_in", fuse::Intent::Requires);
  const auto conc = field(b, "conc", fuse::Intent::Provides);
  const auto flux_in = field(b, "flux_in", fuse::Intent::Requires);
  const auto a2b = g.add_channel("a2b", flux, flux_in);
  const auto b2a = g.add_channel("b2a", conc, conc_in);
  g.channel(b2a).lag(1).allow_time_level_mismatch("iterated");
  auto region = g.iterate({a2b, b2a});
  region.name("uptake")
      .until(fuse::Converged::Relative(1e-10, "a2b") & fuse::Converged::Relative(1e-10, "b2a"))
      .max_iterations(100)
      .accelerate(AccelConfig{.kind = kind});
  declare(region);

  Outcome out;
  fuse::SerialMeshBackend backend;
  EXPECT_TRUE(backend.load(g.mesh(m)).ok());
  const auto lowered = lower(g);
  EXPECT_TRUE(lowered.ok()) << lowered.diags.to_string();
  const fuse::ClockSet clocks{g};
  const auto sched =
      schedule(g, lowered.dag, clocks, fuse::make_region_sizes(g, lowered.dag, backend));
  EXPECT_TRUE(sched.ok()) << sched.diags.to_string();
  fuse::ComponentSet components;
  auto pa = std::make_unique<Map>("uptake", std::move(uptake));
  auto pb = std::make_unique<Map>("supply", std::move(supply));
  const Map* ma = pa.get();
  const Map* mb = pb.get();
  components.add(std::move(pa));
  components.add(std::move(pb));
  fuse::FieldRegistry registry;
  for (auto& c : components) EXPECT_TRUE(c.register_fields(registry, g).ok());
  fuse::Runner runner{g, lowered.dag, sched.plan, backend};
  out.result = runner.initialize(components, registry);
  if (!out.result.ok()) return out;
  out.result = runner.run_period(components);
  out.converged = runner.iteration_stats()[0].converged;
  out.sweeps = runner.iteration_stats()[0].iterations;
  out.clipped = runner.iteration_stats()[0].clipped_entries;
  out.flux = ma->out;
  out.conc = mb->out;
  out.lowest_conc_fed = ma->lowest_input;
  return out;
}

// flux = V sqrt(c), c = c0 / (1 + flux): each map returns non-negative values
// for any admissible input, and the fixed point is positive.
constexpr double kV = 10.0;
Result<double> sqrt_uptake(double c, std::size_t) {
  if (c < 0.0) return fuse::Failure{"E-TEST-NEGATIVE", "negative concentration"};
  return kV * std::sqrt(c);
}
Result<double> supply(double q, std::size_t i) {
  return (1.0 + static_cast<double>(i)) / (1.0 + q);
}

const auto kNoBounds = [](fuse::IterationBuilder&) {};

TEST(IterateBounds, AnAcceleratorAloneFeedsTheComponentAValueNoComponentReturned) {
  const Outcome o = solve(sqrt_uptake, supply, AccelKind::IQN_ILS, kNoBounds);
  ASSERT_FALSE(o.result.ok());
  EXPECT_NE(o.result.error().message.find("negative concentration"), std::string::npos)
      << o.result.error().message;
}

TEST(IterateBounds, TheDeclaredBoundKeepsTheIterateAdmissibleAndTheRegionConverges) {
  for (const char* name : {"conc", "conc_in", "b2a"}) {
    // Both fields: a negative flux would make `supply` itself return a
    // negative concentration, which the widened interval then admits.
    const Outcome o =
        solve(sqrt_uptake, supply, AccelKind::IQN_ILS, [&](fuse::IterationBuilder& b) {
          b.bounded(name, 0.0, kInf).bounded("flux", 0.0, kInf);
        });
    ASSERT_TRUE(o.result.ok()) << o.result.error().message;
    EXPECT_TRUE(o.converged);
    EXPECT_GT(o.clipped, 0u);
    EXPECT_GE(o.lowest_conc_fed, 0.0);
    for (std::size_t i = 0; i < kCells; ++i) {
      const double c = o.conc[i];
      EXPECT_NEAR(c * (1.0 + kV * std::sqrt(c)), 1.0 + static_cast<double>(i), 1e-8);
    }
    std::printf("[iterate bounds] '%s': %d sweeps, %zu entries clipped\n", name, o.sweeps,
                o.clipped);
  }
}

// flux = 1 + c/2, c = 2 + 0.4 flux: fixed point flux 2.5, c 3. A declared
// interval that does not contain it must not hold the region away from it.
TEST(IterateBounds, AnIntervalThatExcludesTheSolutionDoesNotMoveIt) {
  const auto a = [](double c, std::size_t) -> Result<double> { return 1.0 + 0.5 * c; };
  const auto b = [](double q, std::size_t) -> Result<double> { return 2.0 + 0.4 * q; };
  for (const AccelKind kind : {AccelKind::None, AccelKind::Aitken, AccelKind::Steffensen,
                               AccelKind::IQN_ILS, AccelKind::IQN_IMVJ}) {
    const Outcome o = solve(a, b, kind, [](fuse::IterationBuilder& r) {
      r.bounded("flux", 0.0, 1.0).bounded("conc", 5.0, 9.0);
    });
    ASSERT_TRUE(o.result.ok()) << o.result.error().message;
    EXPECT_TRUE(o.converged) << fuse::to_cstring(kind);
    EXPECT_NEAR(o.flux[0], 2.5, 1e-8) << fuse::to_cstring(kind);
    EXPECT_NEAR(o.conc[0], 3.0, 1e-8) << fuse::to_cstring(kind);
  }
}

// Where the accelerator stays inside, the declaration changes no bit.
TEST(IterateBounds, BoundsThatAreNeverReachedLeaveEveryBitAlone) {
  const auto a = [](double c, std::size_t) -> Result<double> { return 1.0 + 0.5 * c; };
  const auto b = [](double q, std::size_t) -> Result<double> { return 2.0 + 0.4 * q; };
  for (const AccelKind kind : {AccelKind::None, AccelKind::Aitken, AccelKind::IQN_ILS}) {
    const Outcome plain = solve(a, b, kind, kNoBounds);
    const Outcome bounded = solve(a, b, kind, [](fuse::IterationBuilder& r) {
      r.bounded("flux", -100.0, 100.0).bounded("conc", -100.0, 100.0);
    });
    EXPECT_EQ(plain.sweeps, bounded.sweeps);
    EXPECT_EQ(plain.flux, bounded.flux);
    EXPECT_EQ(plain.conc, bounded.conc);
    EXPECT_EQ(bounded.clipped, 0u);
  }
}

TEST(IterateBounds, RefusesADeclarationItCannotHonour) {
  const auto refused = [](AccelKind kind, const std::function<void(fuse::IterationBuilder&)>& d,
                          const char* why) {
    const Outcome o = solve(sqrt_uptake, supply, kind, d);
    ASSERT_FALSE(o.result.ok()) << why;
    EXPECT_EQ(o.result.error().code, "E-ITER-BOUNDS") << why;
  };
  using B = fuse::IterationBuilder;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  refused(AccelKind::None, [](B& b) { b.bounded("temperature", 0.0, 1.0); }, "unknown field");
  refused(AccelKind::None, [](B& b) { b.bounded("conc", 1.0, 0.0); }, "lower above upper");
  refused(AccelKind::None, [&](B& b) { b.bounded("conc", nan, 1.0); }, "NaN");
  refused(AccelKind::None, [](B& b) { b.bounded("conc", -kInf, kInf); }, "no finite end");
  refused(AccelKind::None,
          [](B& b) { b.bounded("conc", 0.0, 1.0).bounded("conc_in", 0.0, 2.0); }, "bound twice");
  refused(AccelKind::Newton, [](B& b) { b.bounded("conc", 0.0, kInf); }, "Newton");
}

}  // namespace
