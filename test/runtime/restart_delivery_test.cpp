// SPDX-License-Identifier: BSD-3-Clause
// Explicit, not transitive: the feature macros are read below (docs/dev/invariants.md).
#include "fuse/base/config.hpp"

// Issue #34: a restart point keeps what each channel delivered.
//
// A channel's Sink writes the consumer's Requires array at the end of a
// period, and the consumer reads it in its first advance() of the next one.
// A consumer that checkpoints only its own state, not that array, used to
// read 0 in the first period after a restore. These tests restart across
// such a channel through an in-memory restart point and compare against an
// uninterrupted run bit for bit.

#include <gtest/gtest.h>

#include "fuse_test_main.hpp"
#include <fuse/backend/serial_backend.hpp>
#include <fuse/ir/lowering.hpp>
#include <fuse/runtime/restart.hpp>
#include <fuse/runtime/runner.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

using fuse::Rational;

constexpr std::size_t kCells = 6;

// ---------------------------------------------------------------- storage

struct Stored {
  std::vector<std::int64_t> ids;
  fuse::ElementType type{};
  int components = 0;
  std::vector<std::byte> bytes;
};

/// A restart point held in memory: fields by name, scalars by name.
class MemoryWriter final : public fuse::RestartWriter {
 public:
  std::map<std::string, Stored> fields;
  std::map<std::string, std::vector<std::byte>> scalars;
  std::map<std::string, Rational> rationals;

  fuse::Result<void> put_field_bytes(std::string_view name,
                                     std::span<const std::int64_t> ids,
                                     fuse::ElementType type,
                                     std::span<const std::byte> values,
                                     int components,
                                     std::int64_t declared) override {
    if (declared != static_cast<std::int64_t>(ids.size())) {
      return fuse::Failure{"E-TEST-SIZE", "declared size is not the row count"};
    }
    fields[std::string(name)] = {{ids.begin(), ids.end()}, type, components,
                                 {values.begin(), values.end()}};
    return fuse::Result<void>::success();
  }
  fuse::Result<void> put_scalar_bytes(std::string_view name, fuse::ElementType,
                                      std::span<const std::byte> value) override {
    scalars[std::string(name)] = {value.begin(), value.end()};
    return fuse::Result<void>::success();
  }
  fuse::Result<void> put_scalar_rational(std::string_view name,
                                         const Rational& value) override {
    rationals.insert_or_assign(std::string(name), value);
    return fuse::Result<void>::success();
  }
  fuse::Result<void> put_blob(std::string_view, std::span<const std::byte>,
                              std::uint32_t) override {
    return fuse::Result<void>::success();
  }
  fuse::Result<void> finish_point() override { return fuse::Result<void>::success(); }
  fuse::Result<std::vector<std::int64_t>> recorded_ids(
      std::string_view name) const override {
    const auto it = fields.find(std::string(name));
    if (it == fields.end()) return fuse::Failure{"E-TEST-NOFIELD", "no such field"};
    return it->second.ids;
  }
};

/// Reads a MemoryWriter back, row by row by id.
class MemoryReader final : public fuse::RestartReader {
 public:
  explicit MemoryReader(const MemoryWriter& w) : w_(w) {}

  fuse::Result<fuse::ReadConversionReport> get_field_bytes(
      std::string_view name, std::span<const std::int64_t> ids,
      fuse::ElementType requested, std::span<std::byte> out, int components,
      fuse::ReadConversion) override {
    const auto it = w_.fields.find(std::string(name));
    if (it == w_.fields.end()) {
      return fuse::Failure{"E-RESTART-MISSING-FIELD",
                           "no field '" + std::string(name) + "'"};
    }
    const Stored& s = it->second;
    if (s.type != requested || s.components != components) {
      return fuse::Failure{"E-TEST-SHAPE", "stored type or components differ"};
    }
    const std::size_t row = static_cast<std::size_t>(components) *
                            fuse::element_type_info(requested).byte_size;
    if (out.size() != ids.size() * row) {
      return fuse::Failure{"E-TEST-SHAPE", "output size is not ids * row"};
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::size_t k = 0;
      while (k < s.ids.size() && s.ids[k] != ids[i]) ++k;
      if (k == s.ids.size()) {
        return fuse::Failure{"E-RESTART-MISSING-ID", "id " + std::to_string(ids[i])};
      }
      std::memcpy(out.data() + i * row, s.bytes.data() + k * row, row);
    }
    return fuse::ReadConversionReport{};
  }
  fuse::Result<fuse::ReadConversionReport> get_scalar_bytes(
      std::string_view name, fuse::ElementType, std::span<std::byte> out,
      fuse::ReadConversion) override {
    const auto it = w_.scalars.find(std::string(name));
    if (it == w_.scalars.end() || it->second.size() != out.size()) {
      return fuse::Failure{"E-RESTART-MISSING-FIELD",
                           "no scalar '" + std::string(name) + "'"};
    }
    std::memcpy(out.data(), it->second.data(), out.size());
    return fuse::ReadConversionReport{};
  }
  fuse::Result<Rational> get_scalar_rational(std::string_view name) override {
    const auto it = w_.rationals.find(std::string(name));
    if (it == w_.rationals.end()) {
      return fuse::Failure{"E-RESTART-MISSING-FIELD", "no rational"};
    }
    return it->second;
  }
  fuse::Result<std::vector<std::byte>> get_blob(std::string_view,
                                                std::uint32_t&) override {
    return fuse::Failure{"E-TEST-NOBLOB", "no blobs here"};
  }
  fuse::Result<bool> has_id(std::string_view name, std::int64_t id) override {
    const auto it = w_.fields.find(std::string(name));
    if (it == w_.fields.end()) return false;
    for (const std::int64_t k : it->second.ids) {
      if (k == id) return true;
    }
    return false;
  }

 private:
  const MemoryWriter& w_;
};

// ------------------------------------------------------------- components

std::vector<std::int64_t> local_ids() {
  std::vector<std::int64_t> ids(kCells);
  for (std::size_t i = 0; i < kCells; ++i) ids[i] = static_cast<std::int64_t>(i);
  return ids;
}

fuse::Result<void> bind_all(const std::string& name, fuse::FieldRegistry& reg,
                            const fuse::CouplingGraph& g, std::vector<double>& data) {
  const auto cid = g.find_component(name);
  for (const fuse::FieldId f : g.component(*cid).fields) {
    auto r = reg.bind(f, fuse::FieldRef{data.data(), fuse::Layout{.count = kCells},
                                        fuse::MemorySpace::Host});
    if (!r.ok()) return r;
  }
  return fuse::Result<void>::success();
}

/// Writes a value that changes every step, and checkpoints all of it.
class Producer final : public fuse::Component {
 public:
  [[nodiscard]] std::string name() const override { return "producer"; }
  fuse::Result<void> register_fields(fuse::FieldRegistry& reg,
                                     const fuse::CouplingGraph& g) override {
    return bind_all(name(), reg, g, out_);
  }
  fuse::Result<void> advance(const fuse::StepContext&) override {
    ++steps_;
    for (std::size_t i = 0; i < kCells; ++i) {
      out_[i] = 1.5 * static_cast<double>(steps_) + 0.125 * static_cast<double>(i);
    }
    return fuse::Result<void>::success();
  }
  [[nodiscard]] std::uint64_t capabilities() const override {
    return fuse::kCapabilityRestartFormA;
  }
  fuse::Result<void> write_restart(fuse::RestartWriter& w) override {
    const std::vector<std::int64_t> ids = local_ids();
    fuse::Result<void> r = w.put_field<double>("out", ids, out_, 1,
                                               static_cast<std::int64_t>(kCells));
    if (!r.ok()) return r;
    return w.put_scalar("steps", steps_);
  }
  fuse::Result<void> read_restart(fuse::RestartReader& rd) override {
    const std::vector<std::int64_t> ids = local_ids();
    const auto r = rd.get_field<double>("out", ids, out_, 1);
    if (!r.ok()) return r.error();
    const auto s = rd.get_scalar("steps", steps_);
    if (!s.ok()) return s.error();
    return fuse::Result<void>::success();
  }

 private:
  std::vector<double> out_ = std::vector<double>(kCells, 0.0);
  std::int64_t steps_ = 0;
};

/// Folds what it is delivered into its own state, and checkpoints only that
/// state unless `saves_input` -- never the Requires array the channel fills.
class Consumer final : public fuse::Component {
 public:
  explicit Consumer(bool saves_input) : saves_input_(saves_input) {}
  [[nodiscard]] std::string name() const override { return "consumer"; }
  fuse::Result<void> register_fields(fuse::FieldRegistry& reg,
                                     const fuse::CouplingGraph& g) override {
    return bind_all(name(), reg, g, in_);
  }
  fuse::Result<void> advance(const fuse::StepContext&) override {
    for (std::size_t i = 0; i < kCells; ++i) acc_[i] = 0.75 * acc_[i] + in_[i];
    return fuse::Result<void>::success();
  }
  [[nodiscard]] std::uint64_t capabilities() const override {
    return fuse::kCapabilityRestartFormA;
  }
  fuse::Result<void> write_restart(fuse::RestartWriter& w) override {
    const std::vector<std::int64_t> ids = local_ids();
    fuse::Result<void> r = w.put_field<double>("acc", ids, acc_, 1,
                                               static_cast<std::int64_t>(kCells));
    if (!r.ok() || !saves_input_) return r;
    return w.put_field<double>("in", ids, in_, 1, static_cast<std::int64_t>(kCells));
  }
  fuse::Result<void> read_restart(fuse::RestartReader& rd) override {
    const std::vector<std::int64_t> ids = local_ids();
    auto r = rd.get_field<double>("acc", ids, acc_, 1);
    if (!r.ok()) return r.error();
    if (saves_input_) {
      r = rd.get_field<double>("in", ids, in_, 1);
      if (!r.ok()) return r.error();
    }
    return fuse::Result<void>::success();
  }
  [[nodiscard]] const std::vector<double>& acc() const { return acc_; }

 private:
  bool saves_input_;
  std::vector<double> in_ = std::vector<double>(kCells, 0.0);
  std::vector<double> acc_ = std::vector<double>(kCells, 0.0);
};

// ---------------------------------------------------------------- harness

struct Options {
  /// Put the consumer on a rank of its own, so the channel carries a
  /// Transport and an Epoch rather than reading the producer's arc directly.
  bool separate_ranks = false;
  bool consumer_saves_input = false;
};

struct Setup {
  fuse::CouplingGraph graph;
  fuse::SerialMeshBackend backend;
  fuse::ComponentSet components;
  fuse::FieldRegistry registry;
  std::unique_ptr<fuse::Runner> runner;

  [[nodiscard]] const Consumer& consumer() {
    return *dynamic_cast<Consumer*>(components.find("consumer"));
  }
};

std::unique_ptr<Setup> make_setup(const Options& o) {
  auto s = std::make_unique<Setup>();
  auto& g = s->graph;
  const auto m = g.add_mesh(fuse::MeshDecl{
      .name = "m", .source = "generated:line:" + std::to_string(kCells)});
  const auto r = g.add_region(fuse::Region{.name = "r", .mesh = m, .dimension = 1});
  const auto p = g.add_component(fuse::ComponentDecl{
      .name = "producer", .ranks = fuse::RankSet{0, 1}, .interval = Rational{1}});
  const auto c = g.add_component(fuse::ComponentDecl{
      .name = "consumer", .ranks = fuse::RankSet{o.separate_ranks ? 1 : 0, 1},
      .interval = Rational{1}});
  const auto f_out = g.add_field(
      p, fuse::FieldSpec{.name = "out", .region = r, .units = fuse::units::kKelvin,
                         .intent = fuse::Intent::Provides});
  const auto f_in = g.add_field(
      c, fuse::FieldSpec{.name = "in", .region = r, .units = fuse::units::kKelvin,
                         .intent = fuse::Intent::Requires});
  g.add_channel("link", f_out, f_in);
  EXPECT_TRUE(s->backend.load(g.mesh(m)).ok());

  const auto lowered = lower(g);
  EXPECT_TRUE(lowered.ok()) << lowered.diags.to_string();
  const fuse::ClockSet clocks{g};
  auto sched = schedule(g, lowered.dag, clocks,
                        fuse::make_region_sizes(g, lowered.dag, s->backend));
  EXPECT_TRUE(sched.ok()) << sched.diags.to_string();

  s->components.add(std::make_unique<Producer>());
  s->components.add(std::make_unique<Consumer>(o.consumer_saves_input));
  for (auto& comp : s->components) {
    const auto rr = comp.register_fields(s->registry, g);
    EXPECT_TRUE(rr.ok()) << rr.error().message;
  }
  // The DAG goes out of scope when this returns, as it does for a caller
  // that lowers in a helper: the Runner must not need it after initialize().
  s->runner = std::make_unique<fuse::Runner>(g, lowered.dag, sched.plan, s->backend);
  const auto ir = s->runner->initialize(s->components, s->registry, fuse::RunnerConfig{});
  EXPECT_TRUE(ir.ok()) << ir.error().message;
  return s;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

/// Runs 5 periods straight, and 3 + restore + 2, and compares.
void expect_restart_reproduces(const Options& o, MemoryWriter& point) {
  auto reference = make_setup(o);
  ASSERT_TRUE(reference->runner->run(reference->components, 5).ok());

  auto first = make_setup(o);
  ASSERT_TRUE(first->runner->run(first->components, 3).ok());
  const auto w = fuse::write_restart_point(*first->runner, first->components, point,
                                           Rational{3}, 3);
  ASSERT_TRUE(w.ok()) << w.error().code << ": " << w.error().message;

  auto second = make_setup(o);
  MemoryReader reader(point);
  bool reset = false;
  Rational time{0};
  std::int64_t period = 0;
  const auto rr = fuse::restore_restart_point(*second->runner, second->components,
                                              reader, false, reset, time, period);
  ASSERT_TRUE(rr.ok()) << rr.error().code << ": " << rr.error().message;
  EXPECT_FALSE(reset);
  ASSERT_TRUE(second->runner->run(second->components, 2).ok());

  EXPECT_TRUE(same_bits(second->consumer().acc(), reference->consumer().acc()))
      << "consumer state after the restart differs from the uninterrupted run; "
         "element 0: "
      << second->consumer().acc()[0] << " vs " << reference->consumer().acc()[0];
}

TEST(RestartDelivery, IdentityChannelRoundTripsTheDeliveredValue) {
  MemoryWriter point;
  expect_restart_reproduces(Options{}, point);
  EXPECT_EQ(point.fields.count("__delivery/consumer/in"), 1u);
}

TEST(RestartDelivery, TransportedChannelRoundTripsTheDeliveredValue) {
  MemoryWriter point;
  expect_restart_reproduces(Options{.separate_ranks = true}, point);
  EXPECT_EQ(point.fields.count("__delivery/consumer/in"), 1u);
}

TEST(RestartDelivery, ConsumerThatSavesItsInputIsNotSavedTwice) {
  MemoryWriter point;
  expect_restart_reproduces(Options{.consumer_saves_input = true}, point);
  EXPECT_EQ(point.fields.count("consumer/in"), 1u);
  EXPECT_EQ(point.fields.count("__delivery/consumer/in"), 0u);
}

TEST(RestartDelivery, MissingDeliveryRefusesByName) {
  auto first = make_setup(Options{});
  ASSERT_TRUE(first->runner->run(first->components, 2).ok());
  MemoryWriter point;
  ASSERT_TRUE(fuse::write_restart_point(*first->runner, first->components, point,
                                        Rational{2}, 2).ok());
  point.fields.erase("__delivery/consumer/in");

  auto second = make_setup(Options{});
  MemoryReader reader(point);
  bool reset = false;
  Rational time{0};
  std::int64_t period = 0;
  const auto rr = fuse::restore_restart_point(*second->runner, second->components,
                                              reader, false, reset, time, period);
  ASSERT_FALSE(rr.ok());
  EXPECT_EQ(rr.error().code, "E-RESTART-MISSING-FIELD");
}

}  // namespace
