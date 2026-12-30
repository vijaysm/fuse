// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fuse/base/rational.hpp"
#include "fuse/base/result.hpp"
#include "fuse/num/accelerator.hpp"
#include "fuse/runtime/component.hpp"

/// A coupling window whose exchanges are POLYNOMIALS IN TIME, for any number of components.
///
/// `WindowCoupler` hands each `advance()` one value per field, the mean of the partner over the
/// step, which limits the exchange to second order. `ExchangeWindow` hands it a `SlabInput`, a
/// polynomial over exactly the interval `advance()` was asked to cover, whose zeroth coefficient is
/// that same mean. A flux channel built from the provider's own per step INTEGRALS conserves
/// exactly: the polynomials handed to a consumer over adjoining steps integrate to the provider's
/// total, whatever the two step sizes are, and a Runge Kutta method of order q integrates a
/// polynomial of degree q - 1 on its own step (or on any internal subdivision of it) exactly.
///
/// The coupler cannot see q: a `delivered_degree` above q - 1 is accepted and does not conserve.
/// A flux conserves after ANY number of sweeps when its channel is not lagged, that is when its
/// provider runs before its consumer; a lagged flux conserves only at convergence.
///
/// Driven directly, like `WindowCoupler`: not reachable from a `CouplingGraph`, YAML or the
/// `Runner`, one process, host memory.
///
/// ALLOCATION: `create()` computes every weight and sizes every buffer, so `run_window()` allocates
/// nothing (I5, docs/dev/invariants.md). Three things are outside that: the message of a failure,
/// an accelerator that is still filling its history (`Accelerator::update()`), and the residual
/// history of a window past its 1024th sweep.
namespace fuse {

/// What a provider reports at the end of each `advance()`.
enum class ExchangeData {
  Samples,   ///< the value at the end of the step
  Integrals  ///< the time integral over the step, by the provider's own quadrature
};

/// What a consumer is handed for one step.
enum class ExchangeDelivery {
  Mean,       ///< the mean over the step (the `WindowCoupler` contract)
  Sampled,    ///< the spline itself, evaluated at the time asked for; does NOT conserve in general
  Projected,  ///< the L2 projection of the spline on the step
  Window      ///< its L2 projection on the whole window, one polynomial for every step; its fit is
              ///< limited by the window, not by the consumer's step
};

class ExchangeWindow;

/// Owned by the consuming component, filled by `ExchangeWindow` before every `advance()`.
class SlabInput {
 public:
  explicit SlabInput(std::size_t n = 0) : n_(n), coef_(n, 0.0) {}
  [[nodiscard]] std::size_t size() const noexcept { return n_; }
  [[nodiscard]] const double* mean() const noexcept { return coef_.data(); }
  /// Value at t_begin + theta * dt. Under ExchangeDelivery::Sampled it uses a buffer of the window
  /// that filled this input: one caller at a time, and not after that window is gone.
  void evaluate(double theta, double* out) const;

 private:
  friend class ExchangeWindow;
  std::size_t         n_ = 0;
  std::vector<double> coef_;               ///< Legendre rows on the step, n_ each
  ExchangeWindow*     sampler_ = nullptr;  ///< set for ExchangeDelivery::Sampled only
  std::size_t         channel_ = 0, step_ = 0;
};

struct ExchangeMember {
  Component*  component = nullptr;
  std::string name;
  Rational    interval{1};  ///< the last step of a window is shortened to end on it
};

struct ExchangeChannel {
  std::string      name;
  std::size_t      provider = 0, consumer = 0;
  ExchangeData     data = ExchangeData::Samples;
  ExchangeDelivery delivery = ExchangeDelivery::Projected;
  int              degree = 3;           ///< degree in time of the reconstruction, at most 14
  int              delivered_degree = 3; ///< degree handed over (Projected, Window); at most q - 1
  bool             lagged = false;       ///< read from the previous sweep
  const double*    source = nullptr;     ///< `source_size` doubles, valid after advance()
  std::size_t      source_size = 0;
  SlabInput*       input = nullptr;
  /// Spatial map, source mesh to target mesh. Must be linear. Empty means identity.
  std::function<void(const double*, double*)> map;
  /// Integrals only: the consumer's own integral, over its last step, of what it applied. When
  /// set, what a window failed to deliver is added to the next one, evenly in time.
  const double*    applied = nullptr;
};

struct ExchangeWindowConfig {
  Rational    window_length{1};
  int         max_iterations = 50;
  double      tolerance = 1e-12;    ///< relative change of the lagged data between sweeps
  bool        abort_on_nonconvergence = true;
  int         history = 0;          ///< provider steps kept from earlier windows as extra data
  AccelConfig acceleration{.kind = AccelKind::None};
};

struct ExchangeWindowStats {
  int                 sweeps = 0;
  bool                converged = false;
  std::vector<double> residual_history;
  std::size_t         total_sweeps = 0;
  std::size_t         map_applications = 0;
  std::size_t         values_sent = 0;      ///< doubles leaving a provider
  std::size_t         values_stored = 0;    ///< doubles held at once for all channels
};

class ExchangeWindow {
 public:
  /// Refuses E-RT-XWINDOW-EMPTY, -NULL, -INTERVAL, -CHANNEL, -DEGREE, -ROLLBACK, and -CYCLE when
  /// the channels that are not lagged close a loop.
  [[nodiscard]] static Result<std::unique_ptr<ExchangeWindow>> create(
      std::vector<ExchangeMember> members, std::vector<ExchangeChannel> channels,
      ExchangeWindowConfig cfg);

  /// One window, swept until the lagged data stop changing. E-RT-XWINDOW-NOCONVERGE otherwise.
  [[nodiscard]] Result<void> run_window();
  [[nodiscard]] const ExchangeWindowStats& stats() const noexcept { return stats_; }
  [[nodiscard]] Rational next_window_start() const noexcept {
    return window_index_ * cfg_.window_length;
  }

 private:
  friend class SlabInput;
  struct Track;
  ExchangeWindow(std::vector<ExchangeMember> m, std::vector<ExchangeChannel> c,
                 ExchangeWindowConfig cfg, std::vector<std::size_t> order,
                 std::unique_ptr<Accelerator> accel);
 public:
  ~ExchangeWindow();
 private:
  void plan_channel(std::size_t c);
  void fill_input(std::size_t c, std::size_t step);
  void sample(std::size_t c, std::size_t step, double theta, double* out);

  std::vector<ExchangeMember>  members_;
  std::vector<ExchangeChannel> channels_;
  ExchangeWindowConfig         cfg_;
  std::vector<std::size_t>     order_;
  std::vector<std::vector<std::pair<Rational, Rational>>> steps_;  ///< per member, from the window start
  std::vector<Track>           track_;
  std::vector<double>          x_old_, x_new_, x_out_;             ///< the lagged data, stacked
  std::unique_ptr<Accelerator> accel_;
  ExchangeWindowStats          stats_;
  std::int64_t                 window_index_ = 0;
};

}  // namespace fuse
