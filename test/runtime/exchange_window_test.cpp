// SPDX-License-Identifier: BSD-3-Clause
#include "fuse/runtime/exchange_window.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "fuse/num/explicit_integrator.hpp"

// Allocation counting, as in test/num/accelerator_test.cpp.
namespace {
std::size_t g_allocations = 0;
bool        g_counting    = false;
}  // namespace

void* operator new(std::size_t n) {
  // The device guards are explained in test/num/accelerator_test.cpp.
#ifndef __CUDA_ARCH__
  if (g_counting) ++g_allocations;
#endif
  void* p = std::malloc(n == 0 ? 1 : n);
#ifdef __CUDA_ARCH__
  if (p == nullptr) __trap();  // the device pass cannot throw (and never runs this)
#else
  if (p == nullptr) throw std::bad_alloc();  // the standard contract, on the host
#endif
  return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
#ifndef __CUDA_ARCH__
  if (g_counting) ++g_allocations;
#endif
  return std::malloc(n == 0 ? 1 : n);
}
void* operator new[](std::size_t n, const std::nothrow_t& t) noexcept {
  return ::operator new(n, t);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept {
  std::free(p);
}

namespace {
using namespace fuse;

/// Three bodies in a loop. Body i computes the flux K (T_i - T_j) for j > i and receives it for
/// j < i; both sides integrate what crossed with their own Runge Kutta weights.
constexpr double kK = 1.0;
constexpr std::array<double, 3> kCap{1.0, 1.5, 4.0};

class Body final : public Component {
 public:
  Body(int id, double t0) : id_(id), y_{t0} {
    for (auto& i : in) i = SlabInput(1);
  }
  [[nodiscard]] std::string name() const override { return "body" + std::to_string(id_); }
  Result<void> register_fields(FieldRegistry&, const CouplingGraph&) override {
    return Result<void>::success();
  }
  Result<void> advance(const StepContext& ctx) override {
    // The integrator below allocates; only what the window and its inputs do is counted.
    const bool counting = std::exchange(g_counting, false);
    const double h = ctx.dt().to_double();
    num::TemporalProblem<double> p;
    p.dimension = 4;
    p.rhs = [&](double s, std::span<const double> y, std::span<double> o) {
      o[0] = 0.0;
      for (int j = 0; j < 3; ++j) {
        double v = 0.0;
        g_counting = counting;
        if (j != id_) in[static_cast<std::size_t>(j)].evaluate(s / h, &v);
        g_counting = false;
        const double q = j == id_ ? 0.0 : j > id_ ? kK * (y[0] - v) : v;
        o[static_cast<std::size_t>(j) + 1] = q;
        o[0] += (j > id_ ? -q : q) / kCap[static_cast<std::size_t>(id_)];
      }
      return Result<void>::success();
    };
    std::array<double, 4> y{y_[0], 0.0, 0.0, 0.0};
    num::ExplicitIntegrator<double> rk(num::kutta44_tableau());
    if (const auto r = rk.step(p, 0.0, h, y); !r.ok()) return r.error();
    y_[0] = y[0];
    for (std::size_t j = 0; j < 3; ++j) { step[j] = y[j + 1]; total[j] += y[j + 1]; }
    g_counting = counting;
    return Result<void>::success();
  }
  Result<void> save_state() override { s_ = y_; st_ = total; return Result<void>::success(); }
  Result<void> restore_state() override { y_ = s_; total = st_; return Result<void>::success(); }
  [[nodiscard]] std::uint64_t capabilities() const override { return rollback ? kCapabilityRollback : 0; }
  [[nodiscard]] double& temperature() { return y_[0]; }

  bool rollback = true;
  std::array<SlabInput, 3> in;
  std::array<double, 3> step{}, total{};

 private:
  int id_;
  std::array<double, 1> y_, s_{};
  std::array<double, 3> st_{};
};

struct Loop {
  Body a{0, 3.0}, b{1, 1.0}, c{2, 0.0};
  std::array<Body*, 3> body{&a, &b, &c};
  std::vector<ExchangeMember> members;
  std::vector<ExchangeChannel> channels;
  ExchangeWindowConfig cfg;

  explicit Loop(Rational window) {
    cfg.window_length = window;
    cfg.tolerance = 1e-15;
    const std::array<std::int64_t, 3> n{11, 4, 7};
    for (std::size_t i = 0; i < 3; ++i) {
      members.push_back({body[i], body[i]->name(), window / Rational{n[i]}});
    }
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = i + 1; j < 3; ++j) {
        ExchangeChannel flux;
        flux.name = "flux";
        flux.provider = i; flux.consumer = j;
        flux.data = ExchangeData::Integrals;
        flux.source = &body[i]->step[j]; flux.source_size = 1;
        flux.input = &body[j]->in[i];
        ExchangeChannel state;
        state.name = "state";
        state.provider = j; state.consumer = i; state.lagged = true;
        state.source = &body[j]->temperature(); state.source_size = 1;
        state.input = &body[i]->in[j];
        channels.push_back(flux);
        channels.push_back(state);
      }
    }
  }
  [[nodiscard]] double worst_pair() const {
    double w = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = i + 1; j < 3; ++j) {
        w = std::max(w, std::fabs(body[i]->total[j] - body[j]->total[i]) / std::fabs(body[i]->total[j]));
      }
    }
    return w;
  }
  void run(int windows) {
    auto w = ExchangeWindow::create(members, channels, cfg);
    ASSERT_TRUE(w.ok()) << w.error().message;
    for (int k = 0; k < windows; ++k) {
      const auto r = w.value()->run_window();
      ASSERT_TRUE(r.ok()) << r.error().message;
    }
  }
};

/// exp(A) by a Taylor series on 64 parts.
std::array<double, 3> exact(double t) {
  std::array<double, 3> y{3.0, 1.0, 0.0};
  for (int part = 0; part < 64; ++part) {
    auto z = y;
    for (int m = 1; m < 20; ++m) {
      const double s = z[0] + z[1] + z[2];
      for (std::size_t i = 0; i < 3; ++i) {
        z[i] = kK * (s - 3.0 * z[i]) / kCap[i] * t / 64.0 / m;
        y[i] += z[i];
      }
    }
  }
  return y;
}

TEST(ExchangeWindow, ThreeBodiesConserveEveryPairAndConvergeAtOrderFour) {
  std::array<double, 2> err{};
  for (int k = 0; k < 2; ++k) {
    const int n = 4 << k;
    Loop s(Rational{2, n});
    s.run(n);
    EXPECT_LT(s.worst_pair(), 2e-14);
    const auto y = exact(2.0);
    for (std::size_t i = 0; i < 3; ++i) {
      err[static_cast<std::size_t>(k)] = std::max(err[static_cast<std::size_t>(k)], std::fabs(s.body[i]->temperature() - y[i]));
    }
  }
  EXPECT_LT(err[1], 1e-6);
  const double order = std::log2(err[0] / err[1]);
  EXPECT_GT(order, 3.7);
  EXPECT_LT(order, 4.6);
}

// A line per receiver step is enough for order four: what the projection drops is orthogonal to
// lines. It is the smallest delivery that does, so a degree one too low anywhere shows here.
TEST(ExchangeWindow, TotalAndFirstMomentAreEnoughForOrderFour) {
  std::array<double, 2> err{};
  for (int k = 0; k < 2; ++k) {
    Loop s(Rational{1, 4 << k});
    for (auto& c : s.channels) if (c.data == ExchangeData::Integrals) { c.degree = 2; c.delivered_degree = 1; }
    s.run(8 << k);
    EXPECT_LT(s.worst_pair(), 2e-14);
    err[static_cast<std::size_t>(k)] = std::fabs(s.c.temperature() - exact(2.0)[2]);
  }
  EXPECT_LT(err[1], err[0] / 13.0);
}

// One polynomial per window conserves as well, and needs no knowledge of the receiver's steps.
TEST(ExchangeWindow, OnePolynomialPerWindowConservesAndConverges) {
  std::array<double, 2> err{};
  for (int k = 0; k < 2; ++k) {
    Loop s(Rational{1, 2 << k});
    for (auto& c : s.channels) if (c.data == ExchangeData::Integrals) c.delivery = ExchangeDelivery::Window;
    s.run(4 << k);
    EXPECT_LT(s.worst_pair(), 2e-14);
    err[static_cast<std::size_t>(k)] = std::fabs(s.c.temperature() - exact(2.0)[2]);
  }
  EXPECT_LT(err[1], err[0] / 10.0);
  EXPECT_LT(err[1], 1e-7);
}

// One sweep, nowhere near converged: a flux read fresh is still delivered exactly.
TEST(ExchangeWindow, FreshFluxesConserveAfterASingleSweep) {
  Loop s(Rational{1, 2});
  s.cfg.max_iterations = 1;
  s.cfg.abort_on_nonconvergence = false;
  s.run(3);
  EXPECT_LT(s.worst_pair(), 2e-14);
}

// The two controls: without the projection, or with a degree the receiver's weights cannot
// integrate, the same run does not conserve.
TEST(ExchangeWindow, SampledOrTooHighADegreeDoesNotConserve) {
  Loop sampled(Rational{1, 2});
  for (auto& c : sampled.channels) c.delivery = ExchangeDelivery::Sampled;
  sampled.run(4);
  EXPECT_GT(sampled.worst_pair(), 1e-9);
  Loop high(Rational{1, 2});
  for (auto& c : high.channels) c.degree = c.delivered_degree = 6;
  high.run(4);
  EXPECT_GT(high.worst_pair(), 1e-13);
}

TEST(ExchangeWindow, ACarriedDefectStaysInFlight) {
  std::array<double, 2> defect{};
  for (int carry = 0; carry < 2; ++carry) {
    Loop s(Rational{1, 4});
    s.cfg.max_iterations = 1;
    s.cfg.abort_on_nonconvergence = false;
    for (auto& c : s.channels) {
      if (c.data != ExchangeData::Integrals) continue;
      c.lagged = true;
      if (carry != 0) c.applied = &s.body[c.consumer]->step[c.provider];
    }
    for (auto& c : s.channels) if (c.data == ExchangeData::Samples) c.lagged = true;
    s.run(40);
    defect[static_cast<std::size_t>(carry)] = s.worst_pair();
  }
  EXPECT_GT(defect[0], 1e-2);
  EXPECT_LT(defect[1], 1e-3 * defect[0]);
}

TEST(ExchangeWindow, KeptHistoryRaisesTheOrderOfOneStepWindows) {
  std::array<double, 2> err{};
  for (int h = 0; h < 2; ++h) {
    Loop s(Rational{1, 32});
    s.members[1].interval = Rational{1, 32};
    s.cfg.history = h * 12;
    s.run(64);
    EXPECT_LT(s.worst_pair(), 2e-14);
    err[static_cast<std::size_t>(h)] = std::fabs(s.b.temperature() - exact(2.0)[1]);
  }
  EXPECT_LT(err[1], 0.1 * err[0]);
}

// I5. With no accelerator nothing is allocated from the first window on, also while the kept
// history is still filling. An accelerator fills its own history first (Accelerator::update()).
TEST(ExchangeWindow, AWindowAllocatesNothing) {
  const auto count = [](ExchangeDelivery delivery, int history, AccelKind kind, int before) {
    Loop s(Rational{1, 4});
    s.cfg.history = history;
    s.cfg.acceleration.kind = kind;
    s.cfg.tolerance = 1e-12;
    for (auto& c : s.channels) {
      c.delivery = delivery;
      if (c.data == ExchangeData::Integrals) c.applied = &s.body[c.consumer]->step[c.provider];
    }
    auto w = ExchangeWindow::create(s.members, s.channels, s.cfg);
    bool ok = w.ok();
    for (int k = 0; k < before; ++k) ok = w.value()->run_window().ok() && ok;
    g_allocations = 0;
    g_counting = true;
    for (int k = 0; k < 8; ++k) ok = w.value()->run_window().ok() && ok;
    g_counting = false;
    EXPECT_TRUE(ok);
    return g_allocations;
  };
  for (const auto d : {ExchangeDelivery::Mean, ExchangeDelivery::Sampled, ExchangeDelivery::Projected,
                       ExchangeDelivery::Window}) {
    for (const int history : {0, 9, 25}) {
      EXPECT_EQ(count(d, history, AccelKind::None, 0), 0u) << static_cast<int>(d) << " " << history;
      EXPECT_EQ(count(d, history, AccelKind::Aitken, 1), 0u) << static_cast<int>(d) << " " << history;
      EXPECT_EQ(count(d, history, AccelKind::IQN_ILS, 4), 0u) << static_cast<int>(d) << " " << history;
    }
  }
}

TEST(ExchangeWindow, RefusesWhatItCannotRun) {
  const auto code = [](auto&& change) {
    Loop s(Rational{1});
    change(s);
    const auto w = ExchangeWindow::create(s.members, s.channels, s.cfg);
    return w.ok() ? std::string("accepted") : w.error().code;
  };
  EXPECT_EQ(code([](Loop&) {}), "accepted");
  EXPECT_EQ(code([](Loop& s) { s.channels.clear(); }), "E-RT-XWINDOW-EMPTY");
  EXPECT_EQ(code([](Loop& s) { s.members[0].component = nullptr; }), "E-RT-XWINDOW-NULL");
  EXPECT_EQ(code([](Loop& s) { s.channels[0].input = nullptr; }), "E-RT-XWINDOW-NULL");
  EXPECT_EQ(code([](Loop& s) { s.members[1].interval = Rational{0}; }), "E-RT-XWINDOW-INTERVAL");
  EXPECT_EQ(code([](Loop& s) { s.cfg.window_length = Rational{0}; }), "E-RT-XWINDOW-INTERVAL");
  EXPECT_EQ(code([](Loop& s) { s.channels[0].provider = 9; }), "E-RT-XWINDOW-CHANNEL");
  EXPECT_EQ(code([](Loop& s) { s.channels[1].degree = 0; }), "E-RT-XWINDOW-DEGREE");
  EXPECT_EQ(code([](Loop& s) { s.channels[1].degree = 15; }), "E-RT-XWINDOW-DEGREE");
  EXPECT_EQ(code([](Loop& s) { s.channels[1].applied = &s.a.step[1]; }), "E-RT-XWINDOW-DEGREE");
  EXPECT_EQ(code([](Loop& s) { s.a.rollback = false; }), "E-RT-XWINDOW-ROLLBACK");
  EXPECT_EQ(code([](Loop& s) { s.channels[1].lagged = false; }), "E-RT-XWINDOW-CYCLE");
  Loop s(Rational{1, 2});
  s.cfg.max_iterations = 2;
  auto w = ExchangeWindow::create(s.members, s.channels, s.cfg);
  ASSERT_TRUE(w.ok());
  const auto r = w.value()->run_window();
  ASSERT_FALSE(r.ok());
  EXPECT_EQ(r.error().code, "E-RT-XWINDOW-NOCONVERGE");
}
}  // namespace
