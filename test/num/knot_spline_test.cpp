// SPDX-License-Identifier: BSD-3-Clause
#include "fuse/num/knot_spline.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace {
using fuse::num::KnotSpline;

double apply(const std::vector<double>& w, std::size_t row, const std::vector<double>& y) {
  double s = 0.0;
  for (std::size_t j = 0; j < y.size(); ++j) s += w[row * y.size() + j] * y[j];
  return s;
}
const std::vector<double> kX{0.0, 0.3, 0.5, 0.9, 1.0, 1.6, 2.0};

TEST(KnotSpline, ReproducesPolynomialsUpToItsDegree) {
  for (int d = 1; d <= 5; ++d) {
    const KnotSpline s(kX, d);
    std::vector<double> y, w(kX.size());
    for (double x : kX) y.push_back(std::pow(x - 0.4, d));
    for (double t : {0.0, 0.11, 0.5, 1.3, 2.0}) {
      s.value_weights(t, 0, w.data());
      EXPECT_NEAR(apply(w, 0, y), std::pow(t - 0.4, d), 1e-13) << "degree " << d;
      s.value_weights(t, 1, w.data());
      EXPECT_NEAR(apply(w, 0, y), d * std::pow(t - 0.4, d - 1), 1e-12) << "degree " << d;
    }
  }
}

// Running totals in, means over slabs that match no knot out: they add up to the total.
TEST(KnotSpline, MeansOverAnySlabsAddUpToTheTotal) {
  const std::vector<double> total{0.0, 1.0, -0.5, 4.0, 4.1, 2.0, 7.25};
  for (int d : {1, 3, 4}) {
    const KnotSpline s(kX, d);
    const std::vector<double> slab{0.0, 0.41, 0.77, 1.9, 2.0};
    double sum = 0.0;
    for (std::size_t i = 0; i + 1 < slab.size(); ++i) {
      std::vector<double> w(3 * kX.size());
      s.moment_weights(slab[i], slab[i + 1], 1, 2, w.data());
      sum += apply(w, 0, total) * (slab[i + 1] - slab[i]);
    }
    EXPECT_NEAR(sum, 7.25, 1e-14) << "degree " << d;
  }
}

TEST(KnotSpline, MomentsAreThoseOfTheProjection) {
  const KnotSpline s(kX, 3);
  std::vector<double> y, w(4 * kX.size());
  for (double x : kX) y.push_back(x * x * x);
  s.moment_weights(0.2, 1.7, 0, 3, w.data());
  std::vector<double> p(4);
  for (double t : {0.2, 0.8, 1.7}) {  // a cubic is its own projection
    KnotSpline::legendre(2.0 * (t - 0.2) / 1.5 - 1.0, p);
    double v = 0.0;
    for (std::size_t k = 0; k < 4; ++k) v += p[k] * apply(w, k, y);
    EXPECT_NEAR(v, t * t * t, 1e-13);
  }
}

TEST(KnotSpline, LowersTheDegreeWhenDataAreFew) {
  EXPECT_EQ(KnotSpline({0.0, 1.0}, 4).degree(), 1);
  EXPECT_EQ(KnotSpline({0.0, 1.0, 2.0}, 4).degree(), 2);
}

TEST(KnotSpline, RefusesUnusableKnots) {
  EXPECT_ANY_THROW(KnotSpline({0.0}, 1));
  EXPECT_ANY_THROW(KnotSpline({0.0, 1.0, 1.0}, 1));
  EXPECT_ANY_THROW(KnotSpline({0.0, 1.0}, 0));
}
}  // namespace
