// SPDX-License-Identifier: BSD-3-Clause
/// Issue #17: a restart point can only be taken at a period boundary
/// (docs/dev/restart.md Section 1.1), because a suspended externally
/// driven participant's coroutine frame has no serializable form. This
/// file drives an externally driven participant through
/// `Runner::resume_period()` directly (no MPI, no participant ABI: the
/// suspension itself is the thing under test, not how a real ABI caller
/// reaches it), attempts both a write and a restore while it is
/// suspended mid-period and checks the refusal (E-RESTART-MID-PERIOD),
/// then finishes the period and checks that both succeed.
#include <gtest/gtest.h>
#include <fuse/ir/lowering.hpp>
#include <fuse/backend/serial_backend.hpp>
#include <fuse/runtime/runner.hpp>
#include <fuse/runtime/restart.hpp>
#include <fuse/restart_io/hdf5_restart_io.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

/// A trivial in-process component: binds one field, writes or reads a
/// single value, no private state worth checkpointing.
class PlainComponent final : public fuse::Component {
 public:
  PlainComponent(std::string name, bool provides) : name_(std::move(name)), provides_(provides) {}
  [[nodiscard]] std::string name() const override { return name_; }
  fuse::Result<void> register_fields(fuse::FieldRegistry& registry,
                                     const fuse::CouplingGraph& graph) override {
    const auto id = graph.find_component(name_);
    if (!id.has_value()) {
      return fuse::Failure{"E-TEST", "component not found"};
    }
    for (const fuse::FieldId f : graph.component(*id).fields) {
      const fuse::Result<void> r =
          registry.bind(f, fuse::FieldRef(value_.data(), fuse::Layout{.count = 1}, fuse::MemorySpace::Host));
      if (!r.ok()) return r;
    }
    return fuse::Result<void>::success();
  }
  fuse::Result<void> advance(const fuse::StepContext& ctx) override {
    if (provides_) value_[0] = 42.0 + static_cast<double>(ctx.step);
    return fuse::Result<void>::success();
  }

 private:
  std::string name_;
  bool provides_;
  std::array<double, 1> value_{0.0};
};

/// Same shape as `PlainComponent`, but `is_externally_driven()` is true:
/// `Runner::resume_period()` suspends at this component's own `advance()`
/// point instead of calling it in-process.
class ExternalComponent final : public fuse::Component {
 public:
  explicit ExternalComponent(std::string name) : name_(std::move(name)) {}
  [[nodiscard]] std::string name() const override { return name_; }
  fuse::Result<void> register_fields(fuse::FieldRegistry& registry,
                                     const fuse::CouplingGraph& graph) override {
    const auto id = graph.find_component(name_);
    if (!id.has_value()) {
      return fuse::Failure{"E-TEST", "component not found"};
    }
    for (const fuse::FieldId f : graph.component(*id).fields) {
      const fuse::Result<void> r =
          registry.bind(f, fuse::FieldRef(value_.data(), fuse::Layout{.count = 1}, fuse::MemorySpace::Host));
      if (!r.ok()) return r;
    }
    return fuse::Result<void>::success();
  }
  fuse::Result<void> advance(const fuse::StepContext& ctx) override {
    value_[0] = 7.0 + static_cast<double>(ctx.step);
    return fuse::Result<void>::success();
  }
  [[nodiscard]] bool is_externally_driven() const noexcept override { return true; }

 private:
  std::string name_;
  std::array<double, 1> value_{0.0};
};

struct SuspendedFixture {
  fuse::CouplingGraph graph;
  fuse::SerialMeshBackend backend;
  fuse::ComponentSet components;
  fuse::FieldRegistry registry;
  std::unique_ptr<fuse::Runner> runner;
};

/// One mesh, one plain channel ("ext" -> "home"), no iteration region, no
/// lag: the simplest graph that gives `resume_period()` something to
/// suspend on.
std::unique_ptr<SuspendedFixture> make_suspended_fixture() {
  auto s = std::make_unique<SuspendedFixture>();
  fuse::CouplingGraph& g = s->graph;
  const auto mesh = g.add_mesh(fuse::MeshDecl{.name = "iface", .source = "generated:line:1"});
  const auto region =
      g.add_region(fuse::Region{.name = "iface", .mesh = mesh, .dimension = 1});
  const auto ext = g.add_component(fuse::ComponentDecl{
      .name = "ext", .ranks = {0, 1}, .interval = fuse::Rational{1}});
  const auto home = g.add_component(fuse::ComponentDecl{
      .name = "home", .ranks = {0, 1}, .interval = fuse::Rational{1}});
  const auto ext_out = g.add_field(
      ext, fuse::FieldSpec{.name = "ext_out", .region = region, .units = fuse::units::kKelvin,
                          .intent = fuse::Intent::Provides});
  const auto home_in = g.add_field(
      home, fuse::FieldSpec{.name = "home_in", .region = region, .units = fuse::units::kKelvin,
                            .intent = fuse::Intent::Requires});
  g.add_channel("link", ext_out, home_in);

  for (std::uint32_t i = 0; i < g.mesh_count(); ++i) {
    const auto r = s->backend.load(g.mesh(fuse::MeshId{i}));
    if (!r.ok()) { ADD_FAILURE() << "mesh load: " << r.error().message; return s; }
  }
  const auto lowered = fuse::lower(g);
  if (!lowered.ok()) { ADD_FAILURE() << lowered.diags.to_string(); return s; }
  const fuse::ClockSet clocks{g};
  auto sched = fuse::schedule(g, lowered.dag, clocks,
                              fuse::make_region_sizes(g, lowered.dag, s->backend));
  if (!sched.ok()) { ADD_FAILURE() << sched.diags.to_string(); return s; }

  s->components.add(std::make_unique<ExternalComponent>("ext"));
  s->components.add(std::make_unique<PlainComponent>("home", /*provides=*/false));
  for (auto& c : s->components) {
    const auto r = c.register_fields(s->registry, g);
    if (!r.ok()) ADD_FAILURE() << "register_fields: " << r.error().message;
  }

  s->runner = std::make_unique<fuse::Runner>(g, lowered.dag, sched.plan, s->backend);
  const auto r = s->runner->initialize(s->components, s->registry, fuse::RunnerConfig{});
  if (!r.ok()) ADD_FAILURE() << "initialize: " << r.error().message;
  return s;
}

std::string temp_dir_path(const std::string& leaf) {
  return std::string(::testing::TempDir()) + "fuse_restart_suspended_test_" + leaf;
}

fuse::Result<void> attempt_write(SuspendedFixture& s, const std::string& path) {
  fuse::restart_io::Provenance prov;
  prov.format_version = fuse::restart_io::kFormatVersion;
  prov.fuse_version = "test";
  prov.descriptor_hash = fuse::restart_descriptor_hash(s.graph);
  prov.written_by_rank_count = 1;
  auto pw = fuse::restart_io::create_restart_point(
      fuse::restart_io::FileLayout::SeparateMeshAndPoints, path, prov, "");
  if (!pw.ok()) return pw.error();
  const fuse::Result<void> r = fuse::write_restart_point(*s.runner, s.components,
                                                         pw.value()->writer(),
                                                         fuse::Rational{0}, 0);
  if (!r.ok()) return r;
  // PointWriter::finish()'s own doc comment: a point does not exist on disk until this
  // returns success (destroying the PointWriter without calling it leaves only the
  // temporary file, or nothing at all) -- a caller that skips this and only checks
  // write_restart_point()'s own result sees the write "succeed" and then finds nothing to
  // open later, exactly what this helper's own first (unfixed) version did.
  return pw.value()->finish();
}

fuse::Result<void> attempt_restore(SuspendedFixture& s, const std::string& path) {
  auto pr = fuse::restart_io::open_restart_point(
      fuse::restart_io::FileLayout::SeparateMeshAndPoints, path, "");
  if (!pr.ok()) return pr.error();
  fuse::Rational t;
  std::int64_t pidx = 0;
  bool any_reset = false;
  return fuse::restore_restart_point(*s.runner, s.components, pr.value()->reader(),
                                     /*allow_accelerator_reset_on_mismatch=*/false, any_reset,
                                     t, pidx);
}

}  // namespace

TEST(RestartSuspended, WriteRefusedWhilePeriodCoroutineOutstanding) {
  auto s = make_suspended_fixture();
  ASSERT_FALSE(s->runner->has_suspended_period());

  // First resume_period(): runs every instruction up to (not including)
  // "ext"'s own advance() and suspends there, returning its request.
  const auto req = s->runner->resume_period(s->components);
  ASSERT_TRUE(req.ok()) << req.error().code << ": " << req.error().message;
  ASSERT_TRUE(req.value().has_value());
  EXPECT_EQ(req.value()->component, "ext");
  ASSERT_TRUE(s->runner->has_suspended_period());

  const std::string path = temp_dir_path("write_mid_period.h5");
  std::remove(path.c_str());
  const fuse::Result<void> w = attempt_write(*s, path);
  ASSERT_FALSE(w.ok());
  EXPECT_EQ(w.error().code, "E-RESTART-MID-PERIOD");
  std::remove(path.c_str());

  // Resuming a second time actually calls "ext"'s advance() and, with no
  // other externally driven component in this graph, runs the rest of the
  // period to completion.
  const auto req2 = s->runner->resume_period(s->components);
  ASSERT_TRUE(req2.ok()) << req2.error().code << ": " << req2.error().message;
  EXPECT_FALSE(req2.value().has_value());
  EXPECT_FALSE(s->runner->has_suspended_period());

  const fuse::Result<void> w2 = attempt_write(*s, path);
  EXPECT_TRUE(w2.ok()) << w2.error().code << ": " << w2.error().message;
  std::remove(path.c_str());
}

TEST(RestartSuspended, RestoreRefusedWhilePeriodCoroutineOutstandingThenSucceeds) {
  // Write a valid point from a FRESH, non-suspended fixture first: the
  // refusal under test fires before restore_restart_point() ever reads
  // the file, so the file's own content need only be valid, not current.
  auto writer_fixture = make_suspended_fixture();
  const std::string path = temp_dir_path("restore_mid_period.h5");
  std::remove(path.c_str());
  const fuse::Result<void> w = attempt_write(*writer_fixture, path);
  ASSERT_TRUE(w.ok()) << w.error().code << ": " << w.error().message;

  auto s = make_suspended_fixture();
  const auto req = s->runner->resume_period(s->components);
  ASSERT_TRUE(req.ok());
  ASSERT_TRUE(req.value().has_value());
  ASSERT_TRUE(s->runner->has_suspended_period());

  const fuse::Result<void> r = attempt_restore(*s, path);
  ASSERT_FALSE(r.ok());
  EXPECT_EQ(r.error().code, "E-RESTART-MID-PERIOD");

  const auto req2 = s->runner->resume_period(s->components);
  ASSERT_TRUE(req2.ok());
  EXPECT_FALSE(req2.value().has_value());
  EXPECT_FALSE(s->runner->has_suspended_period());

  const fuse::Result<void> r2 = attempt_restore(*s, path);
  EXPECT_TRUE(r2.ok()) << r2.error().code << ": " << r2.error().message;
  std::remove(path.c_str());
}

namespace {

std::unique_ptr<fuse::restart_io::PointWriter> make_point_writer(SuspendedFixture& s,
                                                                 const std::string& path) {
  fuse::restart_io::Provenance prov;
  prov.format_version = fuse::restart_io::kFormatVersion;
  prov.fuse_version = "test";
  prov.descriptor_hash = fuse::restart_descriptor_hash(s.graph);
  prov.written_by_rank_count = 1;
  auto pw = fuse::restart_io::create_restart_point(
      fuse::restart_io::FileLayout::SeparateMeshAndPoints, path, prov, "");
  if (!pw.ok()) {
    ADD_FAILURE() << pw.error().code << ": " << pw.error().message;
    return nullptr;
  }
  return std::move(pw.value());
}

}  // namespace

TEST(RestartSuspended, RequestAtBoundaryWritesImmediately) {
  auto s = make_suspended_fixture();
  const std::string path = temp_dir_path("request_now.h5");
  std::remove(path.c_str());
  auto pw = make_point_writer(*s, path);
  ASSERT_NE(pw, nullptr);
  const auto st = fuse::request_restart_point(*s->runner, s->components, pw->writer());
  ASSERT_TRUE(st.ok()) << st.error().code << ": " << st.error().message;
  EXPECT_EQ(st.value(), fuse::RestartRequestStatus::Written);
  EXPECT_FALSE(s->runner->has_deferred_boundary_action());
  ASSERT_TRUE(pw->finish().ok());
  std::remove(path.c_str());
}

TEST(RestartSuspended, RequestMidPeriodIsDeferredToBoundary) {
  auto s = make_suspended_fixture();
  const auto req = s->runner->resume_period(s->components);
  ASSERT_TRUE(req.ok());
  ASSERT_TRUE(req.value().has_value());
  ASSERT_TRUE(s->runner->has_suspended_period());

  const std::string path = temp_dir_path("request_deferred.h5");
  std::remove(path.c_str());
  auto pw = make_point_writer(*s, path);
  ASSERT_NE(pw, nullptr);
  const auto st = fuse::request_restart_point(*s->runner, s->components, pw->writer());
  ASSERT_TRUE(st.ok()) << st.error().code << ": " << st.error().message;
  EXPECT_EQ(st.value(), fuse::RestartRequestStatus::Deferred);
  EXPECT_TRUE(s->runner->has_deferred_boundary_action());

  // A second request while the first is pending is refused.
  const auto again = fuse::request_restart_point(*s->runner, s->components, pw->writer());
  ASSERT_FALSE(again.ok());
  EXPECT_EQ(again.error().code, "E-RESTART-REQUEST-PENDING");

  // Completing the period runs the deferred write.
  const auto req2 = s->runner->resume_period(s->components);
  ASSERT_TRUE(req2.ok()) << req2.error().code << ": " << req2.error().message;
  EXPECT_FALSE(req2.value().has_value());
  EXPECT_FALSE(s->runner->has_deferred_boundary_action());
  ASSERT_TRUE(pw->finish().ok());
  pw.reset();

  // The point records the boundary it was actually taken at: period 1.
  auto fresh = make_suspended_fixture();
  auto pr = fuse::restart_io::open_restart_point(
      fuse::restart_io::FileLayout::SeparateMeshAndPoints, path, "");
  ASSERT_TRUE(pr.ok()) << pr.error().code << ": " << pr.error().message;
  fuse::Rational t;
  std::int64_t pidx = -1;
  bool any_reset = false;
  const auto r = fuse::restore_restart_point(*fresh->runner, fresh->components,
                                             pr.value()->reader(), false, any_reset, t, pidx);
  ASSERT_TRUE(r.ok()) << r.error().code << ": " << r.error().message;
  EXPECT_EQ(pidx, 1);
  EXPECT_EQ(t, fresh->runner->boundary_time());
  std::remove(path.c_str());
}
