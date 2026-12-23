// SPDX-License-Identifier: BSD-3-Clause
// num::limit_remap (fuse/num/remap_limiter.hpp) on a second-order conservative
// 1D map, whose weights are signed by construction: piecewise linear
// reconstruction on the source cells, integrated exactly over the overlaps.

#include "fuse/num/remap_limiter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <numbers>
#include <vector>

#include <gtest/gtest.h>

namespace {

struct Map {
  std::vector<std::size_t> row{0}, col;
  std::vector<double> val;
  std::vector<double> src_m, tgt_m;

  [[nodiscard]] std::vector<double> apply(const std::vector<double>& s, std::size_t nc = 1) const {
    std::vector<double> t(tgt_m.size() * nc, 0.0);
    for (std::size_t j = 0; j < tgt_m.size(); ++j)
      for (std::size_t k = row[j]; k < row[j + 1]; ++k)
        for (std::size_t c = 0; c < nc; ++c) t[j * nc + c] += val[k] * s[col[k] * nc + c];
    return t;
  }
};

/// Cells of the unit interval, alternately wide and narrow.
[[nodiscard]] std::vector<double> edges(std::size_t n, double wobble) {
  std::vector<double> x(n + 1);
  for (std::size_t i = 0; i <= n; ++i) {
    x[i] = (static_cast<double>(i) + (i % 2 == 1 ? wobble : 0.0)) / static_cast<double>(n);
  }
  x[n] = 1.0;
  return x;
}

[[nodiscard]] Map linear_reconstruction_map(std::size_t n_src, std::size_t n_tgt) {
  const auto xs = edges(n_src, 0.2), xt = edges(n_tgt, -0.1);
  Map m;
  for (std::size_t i = 0; i < n_src; ++i) m.src_m.push_back(xs[i + 1] - xs[i]);
  const auto centre = [&](std::size_t i) { return 0.5 * (xs[i] + xs[i + 1]); };
  for (std::size_t j = 0; j < n_tgt; ++j) {
    m.tgt_m.push_back(xt[j + 1] - xt[j]);
    std::map<std::size_t, double> w;
    for (std::size_t i = 0; i < n_src; ++i) {
      const double a = std::max(xs[i], xt[j]), b = std::min(xs[i + 1], xt[j + 1]);
      if (b <= a) continue;
      w[i] += (b - a) / m.tgt_m[j];
      if (i == 0 || i + 1 == n_src) continue;  // constant in the end cells
      const double lever = (b - a) * (0.5 * (a + b) - centre(i)) /
                           (centre(i + 1) - centre(i - 1)) / m.tgt_m[j];
      w[i + 1] += lever;
      w[i - 1] -= lever;
    }
    for (const auto& [i, v] : w) {
      m.col.push_back(i);
      m.val.push_back(v);
    }
    m.row.push_back(m.col.size());
  }
  return m;
}

[[nodiscard]] double integral(const std::vector<double>& m, const std::vector<double>& f) {
  double s = 0.0;
  for (std::size_t i = 0; i < m.size(); ++i) s += m[i] * f[i];
  return s;
}

/// A block and a hill: values in [0, 1], with jumps.
[[nodiscard]] std::vector<double> block_and_hill(std::size_t n) {
  std::vector<double> f(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double x = (static_cast<double>(i) + 0.5) / static_cast<double>(n);
    f[i] = x > 0.2 && x < 0.4 ? 1.0
           : x > 0.6 && x < 0.9
               ? std::pow(std::sin((x - 0.6) / 0.3 * std::numbers::pi), 2)
               : 0.0;
  }
  return f;
}

TEST(RemapLimiter, TheMapIsConservativeAndOvershootsWithoutIt) {
  const Map m = linear_reconstruction_map(40, 66);
  EXPECT_LT(*std::min_element(m.val.begin(), m.val.end()), 0.0);
  const auto s = block_and_hill(40);
  const auto t = m.apply(s);
  EXPECT_NEAR(integral(m.tgt_m, t), integral(m.src_m, s), 1e-14);
  EXPECT_LT(*std::min_element(t.begin(), t.end()), -1e-2);
  EXPECT_GT(*std::max_element(t.begin(), t.end()), 1.0 + 1e-2);
}

TEST(RemapLimiter, ClipAndAssuredSumIsBoundedAndConservative) {
  for (const auto& [ns, nt] : std::vector<std::pair<std::size_t, std::size_t>>{
           {40, 66}, {66, 40}, {40, 40}, {17, 200}, {200, 17}}) {
    const Map m = linear_reconstruction_map(ns, nt);
    const auto s = block_and_hill(ns);
    const auto raw = m.apply(s);
    auto t = raw;
    const auto r = fuse::num::limit_remap(m.row, m.col, s, t, 1, m.tgt_m);
    ASSERT_TRUE(r.ok()) << r.error().message;
    EXPECT_NEAR(integral(m.tgt_m, t), integral(m.src_m, s), 1e-14);
    for (std::size_t j = 0; j < nt; ++j) {
      double lo = 2.0, hi = -2.0;
      for (std::size_t k = m.row[j]; k < m.row[j + 1]; ++k) {
        lo = std::min(lo, s[m.col[k]]);
        hi = std::max(hi, s[m.col[k]]);
      }
      EXPECT_GE(t[j], lo) << ns << "->" << nt << " cell " << j;
      EXPECT_LE(t[j], hi) << ns << "->" << nt << " cell " << j;
    }
  }
}

TEST(RemapLimiter, WithoutAMeasureItClipsOnlyAndTheIntegralMoves) {
  const Map m = linear_reconstruction_map(40, 66);
  // One-sided on purpose: a field that only overshoots upwards loses mass.
  std::vector<double> s(40, 0.0);
  for (std::size_t i = 20; i < 40; ++i) s[i] = 1.0;
  s[19] = 0.4;
  const auto raw = m.apply(s);
  auto t = raw;
  const auto r = fuse::num::limit_remap(m.row, m.col, s, t, 1);
  ASSERT_TRUE(r.ok());
  std::size_t changed = 0;
  for (std::size_t j = 0; j < t.size(); ++j) {
    EXPECT_GE(t[j], 0.0);
    EXPECT_LE(t[j], 1.0);
    if (std::abs(t[j] - raw[j]) > 1e-12) ++changed;
  }
  EXPECT_EQ(changed, r.value().clipped);
  EXPECT_GT(std::abs(integral(m.tgt_m, t) - integral(m.src_m, s)), 1e-5);
}

// A field the map leaves within its bounds is not touched, so the limiter
// costs a smooth monotone field none of the map's accuracy.
TEST(RemapLimiter, AFieldWithinItsBoundsKeepsEveryBit) {
  const Map m = linear_reconstruction_map(40, 66);
  std::vector<double> s(40);
  const auto xs = edges(40, 0.2);
  for (std::size_t i = 0; i < 40; ++i) s[i] = 1.0 + 0.5 * (xs[i] + xs[i + 1]);
  const auto raw = m.apply(s);
  auto t = raw;
  const auto r = fuse::num::limit_remap(m.row, m.col, s, t, 1, m.tgt_m);
  ASSERT_TRUE(r.ok());
  if (r.value().clipped == 0) {
    EXPECT_EQ(t, raw);
  } else {
    // The end cells are first order; only they may be at a bound.
    EXPECT_LE(r.value().clipped, 2u);
    EXPECT_NEAR(integral(m.tgt_m, t), integral(m.src_m, s), 1e-14);
  }
}

TEST(RemapLimiter, AConstantLeavesNoRoomAndIsReturned) {
  const Map m = linear_reconstruction_map(40, 66);
  const std::vector<double> s(40, 0.1);
  auto t = m.apply(s);
  const auto r = fuse::num::limit_remap(m.row, m.col, s, t, 1, m.tgt_m);
  ASSERT_TRUE(r.ok()) << r.error().message;
  for (const double v : t) EXPECT_EQ(v, 0.1);
}

TEST(RemapLimiter, ComponentsAreLimitedOnTheirOwn) {
  const Map m = linear_reconstruction_map(40, 66);
  const auto a = block_and_hill(40);
  std::vector<double> both(80), measure(132);
  for (std::size_t i = 0; i < 40; ++i) {
    both[2 * i] = a[i];
    both[2 * i + 1] = 100.0 - 7.0 * a[i];
  }
  for (std::size_t j = 0; j < 66; ++j) measure[2 * j] = measure[2 * j + 1] = m.tgt_m[j];
  auto t2 = m.apply(both, 2);
  ASSERT_TRUE(fuse::num::limit_remap(m.row, m.col, both, t2, 2, measure).ok());
  auto t = m.apply(a);
  ASSERT_TRUE(fuse::num::limit_remap(m.row, m.col, a, t, 1, m.tgt_m).ok());
  for (std::size_t j = 0; j < 66; ++j) {
    EXPECT_EQ(t2[2 * j], t[j]);
    EXPECT_NEAR(t2[2 * j + 1], 100.0 - 7.0 * t[j], 1e-11);
  }
}

// A target the source does not cover: the mass has nowhere to go.
TEST(RemapLimiter, ANanStaysInItsOwnEntry) {
  const Map m = linear_reconstruction_map(20, 33);
  std::vector<double> s(20);
  for (std::size_t i = 0; i < s.size(); ++i) s[i] = static_cast<double>(i * i);
  std::vector<double> t = m.apply(s);
  t[7] = std::nan("");
  std::vector<double> clipped = t;
  ASSERT_TRUE(fuse::num::limit_remap(m.row, m.col, s, clipped, 1).ok());
  ASSERT_TRUE(fuse::num::limit_remap(m.row, m.col, s, t, 1, m.tgt_m).ok());
  for (std::size_t j = 0; j < t.size(); ++j) {
    if (j == 7) {
      EXPECT_TRUE(std::isnan(t[j]));
    } else {
      EXPECT_EQ(t[j], clipped[j]) << j;
    }
  }
}

TEST(RemapLimiter, RefusesWhenTheMassHasNoRoom) {
  const std::vector<std::size_t> row{0, 1, 2}, col{0, 1};
  const std::vector<double> s{1.0, 1.0}, measure{0.5, 0.5};
  std::vector<double> t{1.5, 1.0};
  const auto r = fuse::num::limit_remap(row, col, s, t, 1, measure);
  ASSERT_FALSE(r.ok());
  EXPECT_EQ(r.error().code, "E-REMAP-LIMIT-ROOM");
}

TEST(RemapLimiter, RefusesSizesThatDisagree) {
  const Map m = linear_reconstruction_map(8, 5);
  const std::vector<double> s(8, 1.0);
  std::vector<double> t(4);
  EXPECT_EQ(fuse::num::limit_remap(m.row, m.col, s, t, 1).error().code, "E-REMAP-ARG");
}

}  // namespace
