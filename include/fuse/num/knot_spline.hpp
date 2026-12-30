// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "fuse/base/error.hpp"

namespace fuse::num {

/// Interpolating spline on arbitrary knots, exposed as WEIGHTS on the data.
///
/// `S` is the spline of degree `degree()` through `(x_j, y_j)`, j = 0..n, with its breaks at a
/// subset of the `x_j` (not-a-knot ends). Every quantity below is linear in `y`, so it is returned
/// as one weight per data point. A coupler then applies one small weight row to whole fields, and
/// the same row serves every element.
///
/// Two uses:
///   - point data: `y_j` are samples of a state and `der = 0`;
///   - integral data: `y_j` is the running total of a flux at `x_j` and `der = 1`. `S'` then has
///     exactly the reported integral on every data interval (histopolation), and
///     `moment_weights()` returns a mean that equals `(S(b) - S(a)) / (b - a)`, so means over
///     adjoining slabs add up to the total to round-off WHATEVER the slabs are.
///
/// The degree is lowered to the number of intervals when there is too little data; `degree()`
/// reports what was built. `value_weights()` allocates nothing; the constructor and
/// `moment_weights()` do, and belong in a caller's setup.
class KnotSpline {
 public:
  static constexpr int kMaxDegree = 15;

  KnotSpline(std::vector<double> x, int degree) : x_(std::move(x)) {
    if (x_.size() < 2 || degree < 1 || degree > kMaxDegree) {
      FUSE_THROW(InvalidArgument, "{}", "KnotSpline: needs two knots and a degree in 1..15");
    }
    for (std::size_t j = 1; j < x_.size(); ++j) {
      if (!(x_[j] > x_[j - 1])) {
        FUSE_THROW(InvalidArgument, "{}", "KnotSpline: knots must increase strictly");
      }
    }
    const std::size_t n = x_.size() - 1;
    d_ = static_cast<std::size_t>(std::min<std::size_t>(static_cast<std::size_t>(degree), n));
    const std::size_t drop = d_ - 1, left = (drop + 1) / 2, right = drop - left;
    t_.assign(d_ + 1, x_.front());
    for (std::size_t j = 1 + left; j + right < n; ++j) t_.push_back(x_[j]);
    t_.insert(t_.end(), d_ + 1, x_.back());
    invert_collocation();
  }

  [[nodiscard]] int degree() const noexcept { return static_cast<int>(d_); }
  [[nodiscard]] std::size_t size() const noexcept { return x_.size(); }

  /// D^der S(t) = sum_j w[j] y_j, der in {0, 1}. `t` is not restricted to the data range; past it
  /// the end polynomial continues.
  void value_weights(double t, int der, double* w) const {
    const std::size_t m = size();
    double b[kMaxDegree + 1];
    const std::size_t first = basis(t, der, b);
    for (std::size_t j = 0; j < m; ++j) {
      double s = 0.0;
      for (std::size_t r = 0; r <= d_; ++r) s += b[r] * inv_[(first + r) * m + j];
      w[j] = s;
    }
  }

  /// Legendre coefficients of the L2 projection of D^der S onto polynomials of degree `deg` on
  /// [a, b]: c_k = sum_j w[k * size() + j] y_j, the projection being sum_k c_k P_k(2 theta - 1).
  void moment_weights(double a, double b, int der, int deg, double* w) const {
    const std::size_t m = size();
    const std::size_t rows = static_cast<std::size_t>(deg) + 1;
    std::fill(w, w + rows * m, 0.0);
    std::vector<double> edge{a};
    for (double tk : t_) {
      if (tk > edge.back() && tk < b) edge.push_back(tk);
    }
    edge.push_back(b);
    std::vector<double> v(m), pk(rows);
    for (std::size_t s = 0; s + 1 < edge.size(); ++s) {
      const double half = 0.5 * (edge[s + 1] - edge[s]), mid = 0.5 * (edge[s + 1] + edge[s]);
      for (int g = 0; g < 5; ++g) {
        const double t = mid + half * kGaussX[g];
        value_weights(t, der, v.data());
        legendre(2.0 * (t - a) / (b - a) - 1.0, pk);
        for (std::size_t k = 0; k < rows; ++k) {
          const double c = half * kGaussW[g] * pk[k] * (2.0 * static_cast<double>(k) + 1.0) / (b - a);
          for (std::size_t j = 0; j < m; ++j) w[k * m + j] += c * v[j];
        }
      }
    }
    if (der == 1) {  // the mean is a difference of totals: exact, not a quadrature
      std::vector<double> lo(m);
      value_weights(a, 0, lo.data());
      value_weights(b, 0, v.data());
      for (std::size_t j = 0; j < m; ++j) w[j] = (v[j] - lo[j]) / (b - a);
    }
  }

  /// P_0..P_{size-1} at xi in [-1, 1].
  static void legendre(double xi, std::vector<double>& p) {
    for (std::size_t k = 0; k < p.size(); ++k) {
      const double kk = static_cast<double>(k);
      p[k] = k == 0 ? 1.0 : k == 1 ? xi : ((2 * kk - 1) * xi * p[k - 1] - (kk - 1) * p[k - 2]) / kk;
    }
  }

 private:
  static constexpr double kGaussX[5] = {-0.90617984593866399280, -0.53846931010568309104, 0.0,
                                        0.53846931010568309104, 0.90617984593866399280};
  static constexpr double kGaussW[5] = {0.23692688505618908751, 0.47862867049936646804,
                                        0.56888888888888888889, 0.47862867049936646804,
                                        0.23692688505618908751};

  /// The degree + 1 nonzero B-splines (or their first derivatives) at t; returns the first's index.
  std::size_t basis(double t, int der, double* n) const {
    const std::size_t m = size();
    std::size_t s = d_;
    while (s + 1 < m && t >= t_[s + 1]) ++s;
    double low[kMaxDegree];
    n[0] = 1.0;
    for (std::size_t q = 1; q <= d_; ++q) {
      if (q == d_) std::copy(n, n + d_, low);
      double saved = 0.0;
      for (std::size_t r = 0; r < q; ++r) {
        const double hi = t_[s + r + 1], lo = t_[s + 1 + r - q];
        const double tmp = n[r] / (hi - lo);
        n[r] = saved + (hi - t) * tmp;
        saved = (t - lo) * tmp;
      }
      n[q] = saved;
    }
    if (der == 1) {
      const double dd = static_cast<double>(d_);
      for (std::size_t r = 0; r <= d_; ++r) {
        double v = 0.0;
        if (r > 0) v += dd * low[r - 1] / (t_[s + r] - t_[s + r - d_]);
        if (r < d_) v -= dd * low[r] / (t_[s + r + 1] - t_[s + r + 1 - d_]);
        n[r] = v;
      }
    }
    return s - d_;
  }

  /// inv_ = (B_i(x_j))^-1 by Gauss-Jordan with partial pivoting; the matrix is n+1 square, n being
  /// the substep count of a coupling window.
  void invert_collocation() {
    const std::size_t m = size();
    std::vector<double> a(m * m, 0.0);
    double b[kMaxDegree + 1];
    for (std::size_t j = 0; j < m; ++j) {
      const std::size_t first = basis(x_[j], 0, b);
      std::copy(b, b + d_ + 1, a.begin() + static_cast<std::ptrdiff_t>(j * m + first));
    }
    inv_.assign(m * m, 0.0);
    for (std::size_t i = 0; i < m; ++i) inv_[i * m + i] = 1.0;
    for (std::size_t c = 0; c < m; ++c) {
      std::size_t p = c;
      for (std::size_t r = c + 1; r < m; ++r) {
        if (std::fabs(a[r * m + c]) > std::fabs(a[p * m + c])) p = r;
      }
      FUSE_ASSERT(a[p * m + c] != 0.0, "KnotSpline: singular collocation matrix");
      for (std::size_t k = 0; k < m; ++k) {
        std::swap(a[p * m + k], a[c * m + k]);
        std::swap(inv_[p * m + k], inv_[c * m + k]);
      }
      const double piv = 1.0 / a[c * m + c];
      for (std::size_t k = 0; k < m; ++k) { a[c * m + k] *= piv; inv_[c * m + k] *= piv; }
      for (std::size_t r = 0; r < m; ++r) {
        const double f = a[r * m + c];
        if (r == c || f == 0.0) continue;
        for (std::size_t k = 0; k < m; ++k) {
          a[r * m + k] -= f * a[c * m + k];
          inv_[r * m + k] -= f * inv_[c * m + k];
        }
      }
    }
  }

  std::vector<double> x_, t_, inv_;
  std::size_t         d_ = 1;
};

}  // namespace fuse::num
