// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <span>

#include "fuse/base/result.hpp"

/// The limiter a map with negative weights needs (`RemapFlags::Limited`).
///
/// No linear map is conservative, second order and bound preserving at once
/// (src/backend/tempest_weights.cpp refuses the combination), so a high-order
/// map overshoots at a sharp gradient: a fraction above one, a negative
/// concentration. This is the nonlinear step after the map that removes it.
namespace fuse::num {

struct RemapLimiterReport {
  /// Target values the map put outside their bounds by more than rounding
  /// (1e-12 of the larger bound's magnitude). Rounding is clipped too, and
  /// not counted: a weighted sum of ones is rarely exactly one.
  std::size_t clipped = 0;
};

/// Limits `dst = W src`, computed from the CSR structure `row_begin`/`col`,
/// in place. `src` and `dst` hold `components` values per entity, component
/// fastest; every component is limited on its own.
///
/// THE BOUNDS of target `j` are the least and the greatest source value in
/// row `j`'s stencil. They are taken from the data at every call, so nothing
/// is declared and a new extremum is what "out of bounds" means. A row with no
/// entries has none and is left alone.
///
/// `measure` EMPTY: each value is clipped to its bounds. Pointwise; what the
/// clip removes is lost, so the integral changes.
///
/// `measure` OF SIZE n_rows * components: the clip, and then the mass it
/// removed is spread over the targets in proportion to the room each has left
/// (clip and assured sum: Bradley, Bosler, Guba, Taylor, Barnett, SISC 41(3),
/// 2019, https://doi.org/10.1137/18M1165414). Afterwards every value is
/// within its bounds and `sum_j measure_j dst_j` is what it was on entry, to
/// rounding. A measure of zero takes an entity out of the sum (a ghost).
///
/// The room is always enough for a conservative map whose stencils hold the
/// source cells the target cell overlaps: `measure_j` times the greatest
/// value is at least the integral of the piecewise constant source over the
/// cell, and those add up to the conserved integral; likewise below. When it
/// is not (a target only partly covered by the source), the call fails with
/// `E-REMAP-LIMIT-ROOM` rather than breaking one of the two properties.
///
/// A NaN stays in its own entry. The integral is then NaN too, so its
/// component is clipped and nothing is spread.
///
/// The sum runs over the values of ONE process. A map whose target spans
/// several needs a global sum, which this does not do.
///
/// Serial loops in index order, so the result does not depend on a thread
/// count. Allocates nothing.
[[nodiscard]] Result<RemapLimiterReport> limit_remap(std::span<const std::size_t> row_begin,
                                                     std::span<const std::size_t> col,
                                                     std::span<const double> src,
                                                     std::span<double> dst,
                                                     std::size_t components,
                                                     std::span<const double> measure = {});

}  // namespace fuse::num
