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
  if (sampler_ != nullptr) {
    sampler_->sample(channel_, step_, theta, out);
    return;
  }
  std::fill(out, out + n_, 0.0);
  const std::size_t rows = n_ == 0 ? 0 : coef_.size() / n_;
  const double xi = 2.0 * theta - 1.0;
  double p = 1.0, before = 0.0;  // P_k and P_{k-1}
  for (std::size_t k = 0; k < rows; ++k) {
    const double* c = coef_.data() + k * n_;
    for (std::size_t e = 0; e < n_; ++e) out[e] += p * c[e];
    const double kk = static_cast<double>(k + 1);
    const double next = k == 0 ? xi : ((2 * kk - 1) * xi * p - (kk - 1) * before) / kk;
    before = p;
    p = next;
  }
}

/// One channel's data in time, already on the target mesh. `rows` holds one row per knot
/// (Samples) or per interval between knots (Integrals), oldest first; the first rows, `kept` of
/// them, come from earlier windows and are never iterated on.
struct ExchangeWindow::Track {
  /// What depends only on how many earlier intervals are kept. Every window has the same steps, so
  /// this grows for the first few windows and is then the same for the rest of the run.
  struct Plan {
    std::size_t         kept = 0;    ///< rows
    std::size_t         points = 0;  ///< knots
    std::vector<double> begin, end;  ///< the consumer's steps on the spline's axis
    std::vector<double> weights;     ///< per consumer step, delivered row and data row
    std::optional<num::KnotSpline> spline;  ///< kept for ExchangeDelivery::Sampled only
  };
  std::vector<Plan>   plans;
  std::size_t         now = 0;           ///< the plan of the current window
  std::size_t         delivered = 1;     ///< rows handed over
  std::vector<double> interval;          ///< length of each provider step; 1 for Samples
  double              last_step = 1.0;
  std::vector<double> rows, fresh, rate, carry, applied_sum, work;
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
void totals_to_intervals(const double* w, std::size_t rows, std::size_t knots, double* out) {
  const std::size_t m = knots - 1;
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
                               ExchangeWindowConfig cfg, std::vector<std::size_t> order,
                               std::unique_ptr<Accelerator> accel)
    : members_(std::move(m)), channels_(std::move(c)), cfg_(std::move(cfg)),
      order_(std::move(order)), track_(channels_.size()), accel_(std::move(accel)) {
  for (const auto& mem : members_) {
    steps_.emplace_back();
    const auto plan = detail::plan_substeps(Rational{0}, mem.interval, cfg_.window_length,
                                            DtPolicy::Adjustable);
    for (const auto& s : plan.first) steps_.back().emplace_back(s.t0, s.t1);
  }
  std::size_t lagged = 0;
  for (std::size_t i = 0; i < channels_.size(); ++i) {
    plan_channel(i);
    if (channels_[i].lagged) {
      lagged += steps_[channels_[i].provider].size() * channels_[i].input->size();
    }
  }
  x_old_.resize(lagged);
  x_new_.resize(lagged);
  x_out_.resize(lagged);
  stats_.residual_history.reserve(
      static_cast<std::size_t>(std::min(cfg_.max_iterations, 1024)));
}

void ExchangeWindow::plan_channel(std::size_t c) {
  const ExchangeChannel& ch = channels_[c];
  Track& tr = track_[c];
  SlabInput& in = *ch.input;
  const std::size_t nt = in.size();
  const bool integrals = ch.data == ExchangeData::Integrals;
  const bool window = ch.delivery == ExchangeDelivery::Window;
  const auto& st = steps_[ch.provider];
  const auto& to = steps_[ch.consumer];
  const int der = integrals ? 1 : 0;
  const int deg = window || ch.delivery == ExchangeDelivery::Projected ? ch.delivered_degree : 0;
  const auto history = static_cast<std::size_t>(cfg_.history);
  tr.delivered = static_cast<std::size_t>(deg) + 1;
  for (const auto& s : st) tr.interval.push_back(integrals ? (s.second - s.first).to_double() : 1.0);
  tr.last_step = (st.back().second - st.back().first).to_double();

  std::vector<Rational> knots{Rational{0}};  // from the window start
  std::vector<double> x, w, wi;
  std::size_t most = 0;
  for (bool more = true; more;) {
    const std::size_t keep = std::min(history, knots.size() - 1);
    knots.erase(knots.begin(), knots.end() - static_cast<std::ptrdiff_t>(keep + 1));
    for (const auto& s : st) knots.push_back(s.second);
    const std::size_t m = knots.size(), n_rows = integrals ? m - 1 : m;
    const Rational origin = knots.front();
    x.clear();
    for (const Rational& k : knots) x.push_back((k - origin).to_double());
    const num::KnotSpline spline(x, integrals ? ch.degree + 1 : ch.degree);
    Track::Plan plan;
    plan.kept = integrals ? keep : keep + 1;
    plan.points = m;
    if (ch.delivery == ExchangeDelivery::Sampled) plan.spline = spline;
    w.resize(tr.delivered * m);
    for (const auto& s : to) {
      const double ta = (s.first - origin).to_double(), tb = (s.second - origin).to_double();
      plan.begin.push_back(ta);
      plan.end.push_back(tb);
      if (window) {
        window_weights(spline, (Rational{0} - origin).to_double(),
                       (cfg_.window_length - origin).to_double(), ta, tb, der, deg, w.data());
      } else {
        spline.moment_weights(ta, tb, der, deg, w.data());
      }
      wi.resize(tr.delivered * n_rows);
      if (integrals) totals_to_intervals(w.data(), tr.delivered, m, wi.data());
      const std::vector<double>& row = integrals ? wi : w;
      plan.weights.insert(plan.weights.end(), row.begin(),
                          row.begin() + static_cast<std::ptrdiff_t>(tr.delivered * n_rows));
    }
    tr.plans.push_back(std::move(plan));
    most = std::max(most, m);
    more = keep < history;
    for (Rational& k : knots) k = k - cfg_.window_length;
  }

  tr.rows.reserve(most * nt);
  tr.fresh.reserve(most * nt);
  tr.rate.assign(nt, 0.0);
  tr.carry.assign(nt, 0.0);
  tr.applied_sum.assign(nt, 0.0);
  if (!integrals) {
    tr.rows.assign(nt, 0.0);
    if (ch.map) ch.map(ch.source, tr.rows.data());
    else std::copy(ch.source, ch.source + nt, tr.rows.begin());
  }
  in.coef_.assign(tr.delivered * nt, 0.0);
  const bool sampled = ch.delivery == ExchangeDelivery::Sampled;
  in.sampler_ = sampled ? this : nullptr;
  in.channel_ = c;
  if (sampled) tr.work.resize(2 * most);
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
    if (c.degree < (integrals ? 0 : 1) || c.degree >= num::KnotSpline::kMaxDegree ||
        c.delivered_degree < 0) {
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
  auto accel = make_accelerator(cfg.acceleration);
  if (!accel.ok()) return accel.error();
  return std::unique_ptr<ExchangeWindow>(
      new ExchangeWindow(std::move(members), std::move(channels), std::move(cfg),
                         std::move(*order), std::move(accel.value())));
}

namespace {
void combine(const double* w, std::size_t n_rows, const double* rows, std::size_t nt, double* out) {
  std::fill(out, out + nt, 0.0);
  for (std::size_t r = 0; r < n_rows; ++r) {
    if (w[r] == 0.0) continue;
    const double* row = rows + r * nt;
    for (std::size_t e = 0; e < nt; ++e) out[e] += w[r] * row[e];
  }
}
}  // namespace

void ExchangeWindow::fill_input(std::size_t c, std::size_t step) {
  Track& tr = track_[c];
  SlabInput& in = *channels_[c].input;
  const Track::Plan& plan = tr.plans[tr.now];
  const std::size_t nt = in.size();
  const std::size_t n_rows = plan.points - (channels_[c].data == ExchangeData::Integrals ? 1 : 0);
  const double carry_rate = 1.0 / cfg_.window_length.to_double();
  in.step_ = step;
  const double* w = plan.weights.data() + step * tr.delivered * n_rows;
  for (std::size_t k = 0; k < tr.delivered; ++k) {
    combine(w + k * n_rows, n_rows, tr.rows.data(), nt, in.coef_.data() + k * nt);
  }
  for (std::size_t e = 0; e < nt; ++e) in.coef_[e] += tr.carry[e] * carry_rate;
}

void ExchangeWindow::sample(std::size_t c, std::size_t step, double theta, double* out) {
  Track& tr = track_[c];
  const Track::Plan& plan = tr.plans[tr.now];
  const std::size_t nt = channels_[c].input->size(), m = plan.points;
  const bool integrals = channels_[c].data == ExchangeData::Integrals;
  const double carry_rate = 1.0 / cfg_.window_length.to_double();
  double* w = tr.work.data();
  plan.spline->value_weights(plan.begin[step] + theta * (plan.end[step] - plan.begin[step]),
                            integrals ? 1 : 0, w);
  if (integrals) totals_to_intervals(w, 1, m, w + m);
  combine(integrals ? w + m : w, integrals ? m - 1 : m, tr.rows.data(), nt, out);
  for (std::size_t e = 0; e < nt; ++e) out[e] += tr.carry[e] * carry_rate;
}

Result<void> ExchangeWindow::run_window() {
  const Rational T0 = cfg_.window_length * Rational{window_index_};
  accel_->reset();
  stats_.sweeps = 0;
  stats_.converged = false;
  stats_.residual_history.clear();
  stats_.values_stored = 0;
  for (auto& m : members_) {
    if (const auto s = m.component->save_state(); !s.ok()) return s;
  }

  // Lay out this window's rows after the kept ones and guess the lagged data by persistence.
  for (std::size_t c = 0; c < channels_.size(); ++c) {
    Track& tr = track_[c];
    const std::size_t nt = channels_[c].input->size();
    const bool integrals = channels_[c].data == ExchangeData::Integrals;
    tr.now = std::min(static_cast<std::size_t>(window_index_), tr.plans.size() - 1);
    const std::size_t kept = tr.plans[tr.now].kept;
    tr.rows.erase(tr.rows.begin(), tr.rows.end() - static_cast<std::ptrdiff_t>(kept * nt));
    std::fill(tr.rate.begin(), tr.rate.end(), 0.0);
    if (kept > 0) {
      for (std::size_t e = 0; e < nt; ++e) {
        const double last = tr.rows[(kept - 1) * nt + e];
        tr.rate[e] = integrals ? last / tr.last_step : last;
      }
    }
    for (const double f : tr.interval) {
      for (std::size_t e = 0; e < nt; ++e) tr.rows.push_back(tr.rate[e] * f);
    }
    tr.fresh = tr.rows;
    stats_.values_stored += tr.rows.size();
  }

  for (int k = 0; k < cfg_.max_iterations; ++k) {
    for (auto& m : members_) {
      if (const auto r = m.component->restore_state(); !r.ok()) return r;
    }
    for (auto& tr : track_) std::fill(tr.applied_sum.begin(), tr.applied_sum.end(), 0.0);
    for (const std::size_t i : order_) {
      for (std::size_t s = 0; s < steps_[i].size(); ++s) {
        for (std::size_t c = 0; c < channels_.size(); ++c) {
          if (channels_[c].consumer == i) fill_input(c, s);
        }
        StepContext ctx;
        ctx.t_begin = T0 + steps_[i][s].first;
        ctx.t_end = T0 + steps_[i][s].second;
        ctx.step = window_index_;
        ctx.iteration = k;
        if (const auto r = members_[i].component->advance(ctx); !r.ok()) return r;
        for (std::size_t c = 0; c < channels_.size(); ++c) {
          const ExchangeChannel& ch = channels_[c];
          Track& tr = track_[c];
          const std::size_t nt = ch.input->size();
          if (ch.provider == i) {
            double* row = tr.fresh.data() + (tr.plans[tr.now].kept + s) * nt;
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
      for (std::size_t j = tr.plans[tr.now].kept * channels_[c].input->size(); j < tr.rows.size(); ++j, ++at) {
        x_old_[at] = tr.rows[j];
        x_new_[at] = tr.fresh[j];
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
    if (const auto r = accel_->update(x_old_.data(), x_new_.data(), x_out_.data(), x_old_.size(), k);
        !r.ok()) {
      return r.error();
    }
    at = 0;
    for (std::size_t c = 0; c < channels_.size(); ++c) {
      if (!channels_[c].lagged) continue;
      Track& tr = track_[c];
      for (std::size_t j = tr.plans[tr.now].kept * channels_[c].input->size(); j < tr.rows.size(); ++j) {
        tr.rows[j] = x_out_[at++];
      }
    }
  }
  if (!stats_.converged && cfg_.abort_on_nonconvergence) {
    return Failure{"E-RT-XWINDOW-NOCONVERGE",
                   "exchange window [" + T0.to_string() + ", " + (T0 + cfg_.window_length).to_string() + ") ran " +
                       std::to_string(stats_.sweeps) + " sweeps without converging"};
  }

  for (std::size_t c = 0; c < channels_.size(); ++c) {
    const ExchangeChannel& ch = channels_[c];
    Track& tr = track_[c];
    tr.rows = tr.fresh;
    if (ch.applied == nullptr) continue;
    const std::size_t nt = ch.input->size();
    for (std::size_t e = 0; e < nt; ++e) tr.carry[e] -= tr.applied_sum[e];
    for (std::size_t j = tr.plans[tr.now].kept * nt; j < tr.rows.size(); ++j) tr.carry[j % nt] += tr.rows[j];
  }
  ++window_index_;
  return Result<void>::success();
}

}  // namespace fuse
