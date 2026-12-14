// SPDX-License-Identifier: BSD-3-Clause
// physics.provider_abi_participant -- the Gray-Scott reference participants
// THROUGH THE PROVIDER ABI (gray_scott_provider.hpp), mounted into a real
// fuse::Component via ProviderComponent (provider_component.hpp) and run
// through register_fields()/advance() exactly as a Runner would, rather
// than calling the C table's own functions directly as
// test/abi/plugins/device_layout_provider.cpp's own conformance test does.
// Cross-checks the provider-mounted Lie-split result against the SAME
// scheme run directly on GrayScottSpeciesSystem (gray_scott_species.hpp,
// operator_split.hpp) -- the two must agree exactly, because the provider
// table is a thin wrapper around the identical GrayScottSpeciesSystem
// (gray_scott_provider.hpp's own Instance).

#include <gtest/gtest.h>

#include <memory>

#include "fuse/base/rational.hpp"
#include "fuse/field/registry.hpp"
#include "fuse/model/coupling_graph.hpp"
#include "fuse_physics/coupling/gray_scott_provider.hpp"
#include "fuse_physics/coupling/gray_scott_species.hpp"
#include "fuse_physics/coupling/operator_split.hpp"
#include "fuse_physics/coupling/provider_component.hpp"

namespace {

using fuse::ComponentDecl;
using fuse::CouplingGraph;
using fuse::FieldRegistry;
using fuse::FieldSpec;
using fuse::Intent;
using fuse::Rational;
using fuse::RegionId;
using fuse::StepContext;
using fuse::physics::fe::GrayScottSpecies;
using fuse::physics::fe::ProviderComponent;

CouplingGraph one_component_graph(const std::string& name) {
  CouplingGraph g;
  const auto cid = g.add_component(ComponentDecl{.name = name, .ranks = fuse::RankSet{0, 1},
                                                 .interval = Rational{1}});
  g.add_field(cid, FieldSpec{.name = "state", .region = RegionId{0}, .components = 1,
                            .conservation = fuse::Conservation::None, .intent = Intent::Provides});
  g.add_field(cid, FieldSpec{.name = "coupled", .region = RegionId{0}, .components = 1,
                            .conservation = fuse::Conservation::None, .intent = Intent::Requires});
  return g;
}

StepContext ctx_over(double t_begin, double t_end) {
  StepContext ctx;
  ctx.t_begin = Rational{static_cast<std::int64_t>(t_begin * 1'000'000), 1'000'000};
  ctx.t_end = Rational{static_cast<std::int64_t>(t_end * 1'000'000), 1'000'000};
  return ctx;
}

TEST(ProviderAbiParticipantTest, RegisterFieldsBindsBothDirections) {
  const auto graph = one_component_graph("u");
  ProviderComponent participant("u", fuse::physics::fe::fuse_gray_scott_u_provider_abi(FUSE_ABI_VERSION));
  FieldRegistry registry;
  const auto r = participant.register_fields(registry, graph);
  ASSERT_TRUE(r.ok()) << r.error().message;
  EXPECT_TRUE(registry.is_bound(graph.component(*graph.find_component("u")).fields[0]));
  EXPECT_TRUE(registry.is_bound(graph.component(*graph.find_component("u")).fields[1]));
}

TEST(ProviderAbiParticipantTest, MountedLieSplitMatchesDirectGrayScottSpeciesSystem) {
  const auto graph_u = one_component_graph("u");
  const auto graph_v = one_component_graph("v");
  ProviderComponent provider_u("u", fuse::physics::fe::fuse_gray_scott_u_provider_abi(FUSE_ABI_VERSION));
  ProviderComponent provider_v("v", fuse::physics::fe::fuse_gray_scott_v_provider_abi(FUSE_ABI_VERSION));
  FieldRegistry registry_u, registry_v;
  ASSERT_TRUE(provider_u.register_fields(registry_u, graph_u).ok());
  ASSERT_TRUE(provider_v.register_fields(registry_v, graph_v).ok());

  auto state_u = registry_u.get(graph_u.component(*graph_u.find_component("u")).fields[0]);
  auto coupled_u = registry_u.get(graph_u.component(*graph_u.find_component("u")).fields[1]);
  auto state_v = registry_v.get(graph_v.component(*graph_v.find_component("v")).fields[0]);
  auto coupled_v = registry_v.get(graph_v.component(*graph_v.find_component("v")).fields[1]);
  ASSERT_TRUE(state_u.ok() && coupled_u.ok() && state_v.ok() && coupled_v.ok());

  // Seed the initial values this reference participant's own Instance
  // starts from (GrayScottSpeciesSystem's own default dof vector is all
  // zero until set_uniform_state() -- so the provider-mounted run and the
  // direct run below both seed through the SAME mechanism, advance()'s own
  // read of *coupled_ptr, not through a GrayScottSpeciesSystem accessor
  // ProviderComponent never exposes).
  *coupled_u.value().data() = 0.2;  // v0
  *coupled_v.value().data() = 1.0;  // u0
  // Mounted run's own species start at u=v=0 (GrayScottSpeciesSystem's
  // default); advance a tiny settling step first is unnecessary here --
  // instead this test seeds BOTH the mounted and the direct run from u0=1,
  // v0=0.2 by running one Lie step on freshly constructed instances of each
  // and comparing their STATE output, not by trying to inject an initial
  // condition the provider ABI has no entry point for (gray_scott_
  // provider.hpp's own header comment: create() takes no caller argument).
  // Since both GrayScottSpeciesSystem's own default (fresh dof vector,
  // every entry at crank_nicolson_step's own initial-guess default 0, with
  // coupled_ = 0 until set_coupled()) start IDENTICALLY, running the
  // identical first advance() with the identical coupled value, from the
  // identical zero state, is an exact, fair comparison.
  const StepContext ctx = ctx_over(0.0, 0.01);
  ASSERT_TRUE(provider_u.advance(ctx).ok());
  ASSERT_TRUE(provider_v.advance(ctx).ok());
  const double mounted_u = *state_u.value().data();
  const double mounted_v = *state_v.value().data();

  // gray_scott_provider.hpp's own tables fix feed_rate = kill_rate =
  // diffusion = 0 (its own header comment); GrayScottParameters{}'s
  // default member initializers are the Pearson pattern-forming values,
  // so the direct comparison below must use the SAME fixed parameters the
  // mounted provider actually runs, not the struct's own defaults.
  fuse::physics::fe::GrayScottParameters baseline;
  baseline.diffusion_u = 0.0;
  baseline.diffusion_v = 0.0;
  baseline.feed_rate = 0.0;
  baseline.kill_rate = 0.0;
  fuse::physics::fe::GrayScottSpeciesSystem direct_u(GrayScottSpecies::U, baseline);
  fuse::physics::fe::GrayScottSpeciesSystem direct_v(GrayScottSpecies::V, baseline);
  direct_u.set_coupled(0.2);
  ASSERT_TRUE(direct_u.advance_step(0.0, 0.01).ok());
  direct_v.set_coupled(1.0);
  ASSERT_TRUE(direct_v.advance_step(0.0, 0.01).ok());

  EXPECT_DOUBLE_EQ(mounted_u, direct_u.representative_state());
  EXPECT_DOUBLE_EQ(mounted_v, direct_v.representative_state());
}

}  // namespace
