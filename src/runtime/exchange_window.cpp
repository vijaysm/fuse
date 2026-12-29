// SPDX-License-Identifier: BSD-3-Clause
#include "fuse/runtime/exchange_window.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

#include "fuse/num/knot_spline.hpp"
#include "fuse/runtime/window_coupler.hpp"

namespace fuse {

void SlabInput::evaluate(double theta, double* out) const {
  if (sampled_) {
    sampled_(theta, out);
    return;
  }
  std::vector<double> p(n_ == 0 ? 1 : coef_.size() / n_);
  num::KnotSpline::legendre(2.0 * theta - 1.0, p);
  std::fill(out, out + n_, 0.0);
  for (std::size_t k = 0; k < p.size(); ++k) {
    const double* c = coef_.data() + k * n_;
    for (std::size_t e = 0; e < n_; ++e) out[e] += p[k] * c[e];
  }
}

/// One channel's data in time, already on the target mesh. `rows` holds one row per knot
/// (Samples) or per interval between knots (Integrals), oldest first; the first `kept` rows come
/// from earlier windows and are never iterated on.
struct ExchangeWindow::Track {
  std::vector<Rational>           knots;
  std::size_t                     kept = 0;
  std::vector<double>             rows, fresh;
  std::optional<num::KnotSpline>  spline;
  std::vector<double>             carry, applied_sum;
};

namespace {

constexpr const char* kPrefix = "ExchangeWindow::create: ";

std::optional<std::vector<std::size_t>> sweep_order(std::size_t n,
                                                    const std::vector<ExchangeChannel>& ch) {
  std::vector<std::size_t> indeg(n, 0), order;
  std::vector<bool> done(n, false);
  for (const auto& c : ch) if (!c.lagged) ++indeg[c.consumer];
  while (order.size() < n) {
    std::size_t pick = n;
    for (std::size_t i = 0; i < n && pick == n; ++i) if (!done[i] && indeg[i] == 0) pick = i;
    if (pick == n) return std::nullopt;
    done[pick] = true;
    order.push_back(pick);
    for (const auto& c : ch) if (!c.lagged && c.provider == pick) --indeg[c.consumer];
  }
  return order;
}

/// Weights on running totals -> weights on the interval integrals they are sums of.
void totals_to_intervals(const std::vector<double>& w, std::size_t rows, std::size_t knots,
                         std::vector<double>& out) {
  const std::size_t m = knots - 1;
  out.assign(rows * m, 0.0);
  for (std::size_t k = 0; k < rows; ++k) {
    double tail = 0.0;
    for (std::size_t i = m; i-- > 0;) {
      tail += w[k * knots + i + 1];
      out[k * m + i] = tail;
    }
  }
}

/// Moments on the step [a, b] of the projection on the window [t0, t1]: the same polynomial,
/// expanded about another interval, so nothing is lost.
void window_weights(const num::KnotSpline& s, double t0, double t1, double a, double b, int der,
                    int deg, double* w) {
  const std::size_t rows = static_cast<std::size_t>(deg) + 1, m = s.size();
  std::vector<double> whole(rows * m), knots(rows), p(rows);
  s.moment_weights(t0, t1, der, deg, whole.data());
  // Interpolate the window polynomial at rows points of the step: a spline of degree rows - 1.
  if (rows == 1) {
    std::copy(whole.begin(), whole.end(), w);
    return;
  }
  for (std::size_t i = 0; i < rows; ++i) {
    knots[i] = a + (b - a) * static_cast<double>(i) / static_cast<double>(rows - 1);
  }
  const num::KnotSpline poly(knots, deg);
  std::vector<double> back(rows * rows);
  poly.moment_weights(a, b, 0, deg, back.data());
  std::fill(w, w + rows * m, 0.0);
  for (std::size_t i = 0; i < rows; ++i) {
    num::KnotSpline::legendre(2.0 * (knots[i] - t0) / (t1 - t0) - 1.0, p);
    for (std::size_t k = 0; k < rows; ++k) {
      for (std::size_t l = 0; l < rows; ++l) {
        const double c = back[k * rows + i] * p[l];
        for (std::size_t j = 0; j < m; ++j) w[k * m + j] += c * whole[l * m + j];
      }
    }
  }
}

}  // namespace

ExchangeWindow::ExchangeWindow(std::vector<ExchangeMember> m, std::vector<ExchangeChannel> c,
                               ExchangeWindowConfig cfg, std::vector<std::size_t> order)
    : members_(std::move(m)), channels_(std::move(c)), cfg_(std::move(cfg)),
      order_(std::move(order)), track_(channels_.size()) {
  for (std::size_t i = 0; i < channels_.size(); ++i) {
    const ExchangeChannel& ch = channels_[i];
    Track& tr = track_[i];
    const std::size_t nt = ch.input->size();
    tr.knots = {Rational{0}};
    tr.carry.assign(nt, 0.0);
    tr.applied_sum.assign(nt, 0.0);
    if (ch.data == ExchangeData::Samples) {
      tr.rows.assign(nt, 0.0);
      if (ch.map) ch.map(ch.source, tr.rows.data());
      else std::copy(ch.source, ch.source + nt, tr.rows.begin());
    }
  }
}
ExchangeWindow::~ExchangeWindow() = default;

Result<std::unique_ptr<ExchangeWindow>> ExchangeWindow::create(
    std::vector<ExchangeMember> members, std::vector<ExchangeChannel> channels,
    ExchangeWindowConfig cfg) {
  if (members.empty() || channels.empty()) {
    return Failure{"E-RT-XWINDOW-EMPTY", std::string(kPrefix) + "needs a member and a channel"};
  }
  if (!(cfg.window_length > Rational{0}) || cfg.max_iterations < 1 || cfg.history < 0) {
    return Failure{"E-RT-XWINDOW-INTERVAL",
                   std::string(kPrefix) + "window_length and max_iterations must be positive and "
                   "history must not be negative"};
  }
  for (const auto& m : members) {
    if (m.component == nullptr) {
      return Failure{"E-RT-XWINDOW-NULL", std::string(kPrefix) + "'" + m.name + "' is null"};
    }
    if (!(m.interval > Rational{0})) {
      return Failure{"E-RT-XWINDOW-INTERVAL",
                     std::string(kPrefix) + "'" + m.name + "' has a non-positive interval"};
    }
    if (!m.component->supports_rollback()) {
      return Failure{"E-RT-XWINDOW-ROLLBACK",
                     std::string(kPrefix) + "'" + m.name + "' cannot be rolled back"};
    }
  }
  for (const auto& c : channels) {
    if (c.provider >= members.size() || c.consumer >= members.size()) {
      return Failure{"E-RT-XWINDOW-CHANNEL",
                     std::string(kPrefix) + "channel '" + c.name + "' names no such member"};
    }
    if (c.source == nullptr || c.input == nullptr ||
        (!c.map && c.source_size != c.input->size())) {
      return Failure{"E-RT-XWINDOW-NULL",
                     std::string(kPrefix) + "channel '" + c.name + "' has no source, no input, or "
                     "needs a map between two sizes"};
    }
    const bool integrals = c.data == ExchangeData::Integrals;
    if (c.degree < (integrals ? 0 : 1) || c.delivered_degree < 0) {
      return Failure{"E-RT-XWINDOW-DEGREE",
                     std::string(kPrefix) + "channel '" + c.name + "' has an unusable degree"};
    }
    if (c.applied != nullptr && !integrals) {
      return Failure{"E-RT-XWINDOW-DEGREE",
                     std::string(kPrefix) + "channel '" + c.name + "' carries a defect but its "
                     "provider reports samples, which define no total to compare with"};
    }
  }
  auto order = sweep_order(members.size(), channels);
  if (!order) {
    return Failure{"E-RT-XWINDOW-CYCLE",
                   std::string(kPrefix) + "the channels that are not lagged close a loop"};
  }
  return std::unique_ptr<ExchangeWindow>(new ExchangeWindow(
      std::move(members), std::move(channels), std::move(cfg), std::move(*order)));
}

void ExchangeWindow::fill_input(std::size_t c, Rational a, Rational b) {
  const ExchangeChannel& ch = channels_[c];
  Track& tr = track_[c];
  SlabInput& in = *ch.input;
  const std::size_t nt = in.size();
  const std::size_t m = tr.spline->size();
  const bool integrals = ch.data == ExchangeData::Integrals;
  const std::size_t n_rows = integrals ? m - 1 : m;
  const int der = integrals ? 1 : 0;
  const Rational origin = tr.knots.front();
  const double ta = (a - origin).to_double(), tb = (b - origin).to_double();
  const double carry_rate = 1.0 / cfg_.window_length.to_double();

  const auto combine = [&tr, nt, n_rows](const double* w, double* out) {
    std::fill(out, out + nt, 0.0);
    for (std::size_t r = 0; r < n_rows; ++r) {
      if (w[r] == 0.0) continue;
      const double* row = tr.rows.data() + r * nt;
      for (std::size_t e = 0; e < nt; ++e) out[e] += w[r] * row[e];
    }
  };
  if (ch.delivery == ExchangeDelivery::Sampled) {
    in.sampled_ = [&tr, combine, ta, tb, m, integrals, der, nt, carry_rate](double th, double* out) {
      std::vector<double> w(m), wi;
      tr.spline->value_weights(ta + th * (tb - ta), der, w.data());
      if (integrals) totals_to_intervals(w, 1, m, wi);
      combine(integrals ? wi.data() : w.data(), out);
      for (std::size_t e = 0; e < nt; ++e) out[e] += tr.carry[e] * carry_rate;
    };
  }
  const bool window = ch.delivery == ExchangeDelivery::Window;
  const int deg = window || ch.delivery == ExchangeDelivery::Projected ? ch.delivered_degree : 0;
  const std::size_t rows = static_cast<std::size_t>(deg) + 1;
  std::vector<double> w(rows * m), wi;
  if (window) {
    const Rational T0 = cfg_.window_length * Rational{window_index_};
    window_weights(*tr.spline, (T0 - origin).to_double(),
                   (T0 + cfg_.window_length - origin).to_double(), ta, tb, der, deg, w.data());
  } else {
    tr.spline->moment_weights(ta, tb, der, deg, w.data());
  }
  if (integrals) totals_to_intervals(w, rows, m, wi);
  in.coef_.assign(rows * nt, 0.0);
  for (std::size_t k = 0; k < rows; ++k) {
    combine((integrals ? wi.data() : w.data()) + k * n_rows, in.coef_.data() + k * nt);
  }
  for (std::size_t e = 0; e < nt; ++e) in.coef_[e] += tr.carry[e] * carry_rate;
}

Result<void> ExchangeWindow::run_window() {
  const Rational T0 = cfg_.window_length * Rational{window_index_};
  const Rational T1 = T0 + cfg_.window_length;
  if (accel_ == nullptr) {
    auto a = make_accelerator(cfg_.acceleration);
    if (!a.ok()) return a.error();
    accel_ = std::move(a.value());
  }
  accel_->reset();
  stats_.sweeps = 0;
  stats_.converged = false;
  stats_.residual_history.clear();
  stats_.values_stored = 0;

  std::vector<std::vector<detail::WindowSubstep>> steps(members_.size());
  for (std::size_t i = 0; i < members_.size(); ++i) {
    if (const auto s = members_[i].component->save_state(); !s.ok()) return s;
    steps[i] = detail::plan_substeps(T0, members_[i].interval, T1, DtPolicy::Adjustable).first;
  }

  // Lay out this window's knots after the kept ones and guess the lagged data by persistence.
  std::size_t lagged_total = 0;
  for (std::size_t c = 0; c < channels_.size(); ++c) {
    const ExchangeChannel& ch = channels_[c];
    Track& tr = track_[c];
    const std::size_t nt = ch.input->size();
    const bool integrals = ch.data == ExchangeData::Integrals;
    const auto& st = steps[ch.provider];
    const std::size_t points = tr.knots.size();
    const auto keep = std::min<std::size_t>(static_cast<std::size_t>(cfg_.history), points - 1);
    const std::size_t old_rows = tr.rows.size() / std::max<std::size_t>(nt, 1);
    const std::size_t keep_rows = integrals ? keep : keep + 1;
    tr.rows.erase(tr.rows.begin(),
                  tr.rows.begin() + static_cast<std::ptrdiff_t>((old_rows - keep_rows) * nt));
    std::vector<double> rate(nt, 0.0);
    if (!integrals) {
      std::copy(tr.rows.end() - static_cast<std::ptrdiff_t>(nt), tr.rows.end(), rate.begin());
    } else if (keep_rows > 0) {
      const double dt = (tr.knots[points - 1] - tr.knots[points - 2]).to_double();
      for (std::size_t e = 0; e < nt; ++e) rate[e] = tr.rows[(keep_rows - 1) * nt + e] / dt;
    }
    tr.knots.erase(tr.knots.begin(), tr.knots.end() - static_cast<std::ptrdiff_t>(keep + 1));
    tr.kept = keep_rows;
    for (const auto& s : st) {
      const double f = integrals ? (s.t1 - s.t0).to_double() : 1.0;
      for (std::size_t e = 0; e < nt; ++e) tr.rows.push_back(rate[e] * f);
      tr.knots.push_back(s.t1);
    }
    std::vector<double> x;
    for (const Rational& k : tr.knots) x.push_back((k - tr.knots.front()).to_double());
    tr.spline.emplace(std::move(x), integrals ? ch.degree + 1 : ch.degree);
    tr.fresh = tr.rows;
    stats_.values_stored += tr.rows.size();
    if (ch.lagged) lagged_total += st.size() * nt;
  }

  std::vector<double> x_old(lagged_total), x_new(lagged_total), x_out(lagged_total);
  for (int k = 0; k < cfg_.max_iterations; ++k) {
    for (auto& m : members_) {
      if (const auto r = m.component->restore_state(); !r.ok()) return r;
    }
    for (auto& tr : track_) std::fill(tr.applied_sum.begin(), tr.applied_sum.end(), 0.0);
    for (const std::size_t i : order_) {
      for (std::size_t s = 0; s < steps[i].size(); ++s) {
        const auto& sub = steps[i][s];
        for (std::size_t c = 0; c < channels_.size(); ++c) {
          if (channels_[c].consumer == i) fill_input(c, sub.t0, sub.t1);
        }
        StepContext ctx;
        ctx.t_begin = sub.t0;
        ctx.t_end = sub.t1;
        ctx.step = window_index_;
        ctx.iteration = k;
        if (const auto r = members_[i].component->advance(ctx); !r.ok()) return r;
        for (std::size_t c = 0; c < channels_.size(); ++c) {
          const ExchangeChannel& ch = channels_[c];
          Track& tr = track_[c];
          const std::size_t nt = ch.input->size();
          if (ch.provider == i) {
            double* row = tr.fresh.data() + (tr.kept + s) * nt;
            if (ch.map) ch.map(ch.source, row);
            else std::copy(ch.source, ch.source + nt, row);
            ++stats_.map_applications;
            stats_.values_sent += ch.source_size;
          }
          if (ch.consumer == i && ch.applied != nullptr) {
            for (std::size_t e = 0; e < nt; ++e) tr.applied_sum[e] += ch.applied[e];
          }
        }
      }
      for (std::size_t c = 0; c < channels_.size(); ++c) {
        if (channels_[c].provider == i && !channels_[c].lagged) track_[c].rows = track_[c].fresh;
      }
    }

    double worst = 0.0;
    std::size_t at = 0;
    for (std::size_t c = 0; c < channels_.size(); ++c) {
      if (!channels_[c].lagged) continue;
      const Track& tr = track_[c];
      double d2 = 0.0, r2 = 0.0;
      for (std::size_t j = tr.kept * channels_[c].input->size(); j < tr.rows.size(); ++j, ++at) {
        x_old[at] = tr.rows[j];
        x_new[at] = tr.fresh[j];
        d2 += (tr.fresh[j] - tr.rows[j]) * (tr.fresh[j] - tr.rows[j]);
        r2 += tr.fresh[j] * tr.fresh[j];
      }
      worst = std::max(worst, r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2));
    }
    stats_.residual_history.push_back(worst);
    stats_.sweeps = k + 1;
    ++stats_.total_sweeps;
    if (!(worst > cfg_.tolerance)) {
      stats_.converged = std::isfinite(worst);
      break;
    }
    if (k + 1 == cfg_.max_iterations) break;
    if (const auto r = accel_->update(x_old.data(), x_new.data(), x_out.data(), lagged_total, k);
        !r.ok()) {
      return r.error();
    }
    at = 0;
    for (std::size_t c = 0; c < channels_.size(); ++c) {
      if (!channels_[c].lagged) continue;
      Track& tr = track_[c];
      for (std::size_t j = tr.kept * channels_[c].input->size(); j < tr.rows.size(); ++j) {
        tr.rows[j] = x_out[at++];
      }
    }
  }
  if (!stats_.converged && cfg_.abort_on_nonconvergence) {
    return Failure{"E-RT-XWINDOW-NOCONVERGE",
                   "exchange window [" + T0.to_string() + ", " + T1.to_string() + ") ran " +
                       std::to_string(stats_.sweeps) + " sweeps without converging"};
  }

  for (std::size_t c = 0; c < channels_.size(); ++c) {
    const ExchangeChannel& ch = channels_[c];
    Track& tr = track_[c];
    tr.rows = tr.fresh;
    if (ch.applied == nullptr) continue;
    const std::size_t nt = ch.input->size();
    for (std::size_t e = 0; e < nt; ++e) tr.carry[e] -= tr.applied_sum[e];
    for (std::size_t j = tr.kept * nt; j < tr.rows.size(); ++j) tr.carry[j % nt] += tr.rows[j];
  }
  ++window_index_;
  return Result<void>::success();
}

}  // namespace fuse
