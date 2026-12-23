// SPDX-License-Identifier: BSD-3-Clause
// RemapFlags::Limited through the Runner. The one signed map this build has
// without MOAB is moving least squares, which is not conservative, so the
// clip is checked on it and the assured sum's own checks are
// test/num/remap_limiter_test.cpp; here the conservative path is checked to
// leave a bounded map's values alone.

#include <algorithm>
#include <cstddef>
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

using fuse::Conservation;
using fuse::CouplingGraph;
using fuse::RemapFlags;
using fuse::Result;

class Holder final : public fuse::Component {
 public:
  Holder(std::string name, std::vector<double> v) : values(std::move(v)), name_(std::move(name)) {}
  [[nodiscard]] std::string name() const override { return name_; }
  Result<void> register_fields(fuse::FieldRegistry& reg, const CouplingGraph& g) override {
    for (const fuse::FieldId f : g.component(*g.find_component(name_)).fields) {
      const auto r = reg.bind(f, fuse::FieldRef{values.data(),
                                                fuse::Layout{.stride = 1, .count = values.size()},
                                                fuse::MemorySpace::Host});
      if (!r.ok()) return r;
    }
    return Result<void>::success();
  }
  Result<void> advance(const fuse::StepContext&) override { return Result<void>::success(); }
  std::vector<double> values;

 private:
  std::string name_;
};

struct Outcome {
  Result<void> result = Result<void>::success();
  std::vector<double> delivered;
  fuse::RunStats stats;
};

constexpr std::size_t kSrc = 40, kTgt = 66;

[[nodiscard]] Outcome transfer(RemapFlags flags, const std::string& method,
                               Conservation conservation, fuse::RankSet target_ranks = {0, 1},
                               fuse::RunnerConfig cfg = {}) {
  CouplingGraph g;
  const auto ms = g.add_mesh(fuse::MeshDecl{.name = "ms", .source = "generated:line:40"});
  const auto mt = g.add_mesh(fuse::MeshDecl{.name = "mt", .source = "generated:line:66"});
  const auto rs = g.add_region(fuse::Region{.name = "rs", .mesh = ms, .dimension = 1});
  const auto rt = g.add_region(fuse::Region{.name = "rt", .mesh = mt, .dimension = 1});
  const auto a = g.add_component(fuse::ComponentDecl{.name = "a", .ranks = {0, 1}});
  const auto b = g.add_component(fuse::ComponentDecl{.name = "b", .ranks = target_ranks});
  const auto out = g.add_field(a, fuse::FieldSpec{.name = "out", .region = rs,
                                                  .units = fuse::units::kDimensionless,
                                                  .conservation = conservation,
                                                  .intent = fuse::Intent::Provides});
  const auto in = g.add_field(b, fuse::FieldSpec{.name = "in", .region = rt,
                                                 .units = fuse::units::kDimensionless,
                                                 .conservation = conservation,
                                                 .intent = fuse::Intent::Requires});
  const auto ch = g.add_channel("fraction", out, in);
  g.channel(ch).remap(flags);
  if (!method.empty()) g.channel(ch).remap_method(method);

  std::vector<double> step(kSrc, 0.0);
  for (std::size_t i = kSrc / 2; i < kSrc; ++i) step[i] = 1.0;
  Outcome o;
  fuse::SerialMeshBackend backend;
  EXPECT_TRUE(backend.load(g.mesh(ms)).ok());
  EXPECT_TRUE(backend.load(g.mesh(mt)).ok());
  const auto lowered = lower(g);
  EXPECT_TRUE(lowered.ok()) << lowered.diags.to_string();
  const fuse::ClockSet clocks{g};
  const auto sched =
      schedule(g, lowered.dag, clocks, fuse::make_region_sizes(g, lowered.dag, backend));
  EXPECT_TRUE(sched.ok()) << sched.diags.to_string();
  fuse::ComponentSet components;
  components.add(std::make_unique<Holder>("a", step));
  auto pb = std::make_unique<Holder>("b", std::vector<double>(kTgt, 0.0));
  const Holder* b_ptr = pb.get();
  components.add(std::move(pb));
  fuse::FieldRegistry registry;
  for (auto& c : components) EXPECT_TRUE(c.register_fields(registry, g).ok());
  fuse::Runner runner{g, lowered.dag, sched.plan, backend};
  o.result = runner.initialize(components, registry, cfg);
  if (!o.result.ok()) return o;
  o.result = runner.run_period(components);
  o.delivered = b_ptr->values;
  o.stats = runner.stats();
  return o;
}

const std::string kMls = "mls:degree=2,k=5,radial=wendland2";

TEST(RemapLimited, ASignedMapOvershootsAStepAndTheLimiterStopsIt) {
  const Outcome raw = transfer(RemapFlags::None, kMls, Conservation::None);
  ASSERT_TRUE(raw.result.ok()) << raw.result.error().message;
  const auto [rlo, rhi] = std::minmax_element(raw.delivered.begin(), raw.delivered.end());
  EXPECT_LT(*rlo, -1e-2);
  EXPECT_GT(*rhi, 1.0 + 1e-2);
  EXPECT_EQ(raw.stats.remap_values_limited, 0);

  const Outcome lim = transfer(RemapFlags::Limited, kMls, Conservation::None);
  ASSERT_TRUE(lim.result.ok()) << lim.result.error().message;
  EXPECT_GT(lim.stats.remap_values_limited, 0);
  for (std::size_t j = 0; j < kTgt; ++j) {
    EXPECT_GE(lim.delivered[j], 0.0);
    EXPECT_LE(lim.delivered[j], 1.0);
    if (raw.delivered[j] > 1e-12 && raw.delivered[j] < 1.0 - 1e-12) {
      EXPECT_EQ(lim.delivered[j], raw.delivered[j]) << "a value within its bounds moved";
    }
  }
  std::printf("[remap limited] mls degree 2 on a step: [%.4f, %.4f], limited [%.4f, %.4f], %lld of %zu values clipped\n",
              *rlo, *rhi, *std::min_element(lim.delivered.begin(), lim.delivered.end()),
              *std::max_element(lim.delivered.begin(), lim.delivered.end()),
              static_cast<long long>(lim.stats.remap_values_limited), kTgt);
}

TEST(RemapLimited, ABoundedConservativeMapIsLeftAloneAndStaysConservative) {
  const Outcome plain = transfer(RemapFlags::Conservative, "", Conservation::Intensive);
  fuse::RunnerConfig cfg;
  cfg.check_conservation = true;
  const Outcome lim = transfer(RemapFlags::Conservative | RemapFlags::Limited, "",
                               Conservation::Intensive, {0, 1}, cfg);
  ASSERT_TRUE(plain.result.ok()) << plain.result.error().message;
  ASSERT_TRUE(lim.result.ok()) << lim.result.error().message;
  for (std::size_t j = 0; j < kTgt; ++j) EXPECT_NEAR(lim.delivered[j], plain.delivered[j], 1e-13);
  EXPECT_EQ(lim.stats.conservation_violations, 0);
}

TEST(RemapLimited, RefusesWhereTheBoundsWouldMeanNothing) {
  const auto refused = [](const Outcome& o, const char* part) {
    ASSERT_FALSE(o.result.ok()) << part;
    EXPECT_EQ(o.result.error().code, "E-REMAP-LIMIT") << o.result.error().message;
    EXPECT_NE(o.result.error().message.find(part), std::string::npos) << o.result.error().message;
  };
  refused(transfer(RemapFlags::Conservative | RemapFlags::Limited, "", Conservation::Extensive),
          "Extensive");
  fuse::RunnerConfig dd;
  dd.accumulation_type = fuse::AccumulationType::DoubleDouble;
  refused(transfer(RemapFlags::Limited, kMls, Conservation::None, {0, 1}, dd), "binary64");
  refused(transfer(RemapFlags::Conservative | RemapFlags::Limited, "", Conservation::Intensive,
                   {0, 2}),
          "several ranks");
}

}  // namespace
