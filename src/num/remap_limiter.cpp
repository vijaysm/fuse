// SPDX-License-Identifier: BSD-3-Clause
#include "fuse/num/remap_limiter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace fuse::num {
namespace {

struct Bounds {
  double lo = std::numeric_limits<double>::infinity();
  double hi = -std::numeric_limits<double>::infinity();
};

}  // namespace

Result<RemapLimiterReport> limit_remap(std::span<const std::size_t> row_begin,
                                       std::span<const std::size_t> col,
                                       std::span<const double> src, std::span<double> dst,
                                       std::size_t components, std::span<const double> measure) {
  const std::size_t n_rows = row_begin.empty() ? 0 : row_begin.size() - 1;
  if (components == 0 || dst.size() != n_rows * components ||
      (!measure.empty() && measure.size() != dst.size())) {
    return Failure{"E-REMAP-ARG", "limit_remap: " + std::to_string(dst.size()) + " values and " +
                                      std::to_string(measure.size()) + " measures for " +
                                      std::to_string(n_rows) + " rows of " +
                                      std::to_string(components) + " components"};
  }
  const auto bounds = [&](std::size_t j, std::size_t c) {
    Bounds b;
    for (std::size_t k = row_begin[j]; k < row_begin[j + 1]; ++k) {
      const double v = src[col[k] * components + c];
      b.lo = std::min(b.lo, v);
      b.hi = std::max(b.hi, v);
    }
    return b;
  };

  RemapLimiterReport report;
  for (std::size_t c = 0; c < components; ++c) {
    double removed = 0.0;           // mass the clip took out (negative: put in)
    double room_up = 0.0, room_down = 0.0;
    double scale = 0.0;             // the size of the sums, for what rounding explains
    for (std::size_t j = 0; j < n_rows; ++j) {
      if (row_begin[j] == row_begin[j + 1]) continue;
      const Bounds b = bounds(j, c);
      double& v = dst[j * components + c];
      const double clipped = std::clamp(v, b.lo, b.hi);
      const double size = std::max(std::abs(b.lo), std::abs(b.hi));
      if (std::abs(clipped - v) > 1e-12 * size) ++report.clipped;
      if (!measure.empty()) {
        const double m = measure[j * components + c];
        removed += m * (v - clipped);
        room_up += m * (b.hi - clipped);
        room_down += m * (clipped - b.lo);
        scale += m * size;
      }
      v = clipped;
    }
    if (removed == 0.0) continue;

    const double room = removed > 0.0 ? room_up : room_down;
    // A constant source leaves no room and a rounding-level mass to place.
    constexpr double kRounding = 1e-13;
    if (std::abs(removed) > room + kRounding * scale) {
      return Failure{"E-REMAP-LIMIT-ROOM",
                     "limit_remap: the clip removed " + std::to_string(removed) +
                         " of the integral and the target values have room for only " +
                         std::to_string(room) +
                         " within their bounds. The map is not conservative over this target, or "
                         "the source does not cover it, so no field is both bounded and conserved"};
    }
    // Also when the room is NaN, as it is once the map returned one: the NaN
    // stays in its entry, and spreading it would move the values that are sound.
    if (!(room > 0.0)) continue;
    const double fraction = std::min(1.0, std::abs(removed) / room);
    for (std::size_t j = 0; j < n_rows; ++j) {
      if (row_begin[j] == row_begin[j + 1] || measure[j * components + c] == 0.0) continue;
      const Bounds b = bounds(j, c);
      double& v = dst[j * components + c];
      const double limit = removed > 0.0 ? b.hi : b.lo;
      v = std::clamp(v + fraction * (limit - v), b.lo, b.hi);
    }
  }
  return report;
}

}  // namespace fuse::num
