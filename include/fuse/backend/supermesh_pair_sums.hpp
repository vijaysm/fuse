// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// Sums the supermesh's per-pair measures into one entry per (target cell,
/// source cell), in exactly the order a sequential `std::map` accumulation
/// adds them, so the result is bitwise that of the host loop on any Kokkos
/// execution space (GitHub issue #15).
///
/// The sequential reference visits target simplices `t` in order and, within
/// each, its CSR slots in order, adding every positive measure into
/// `acc[{parent(t), parent(s)}]`, which starts at 0.0. Two facts make that
/// order reproducible without a sort or an atomic:
///   * lifting stores the simplices of one cell contiguously, so target cell
///     `J` owns the simplex range `[row_simplex_offsets(J),
///     row_simplex_offsets(J + 1))`, and one thread can own row `J`;
///   * a CSR row lists its sources in ascending simplex order, hence in
///     non-decreasing source-cell order, so each simplex's slots form one
///     sorted run.
/// The thread for `J` merges the runs of its simplices: it takes the
/// smallest source cell `I` among the run heads, then walks the runs in
/// simplex order, adding that run's slots for `I` in slot order. That is the
/// sequential order for the key `(J, I)`. Rows come out with their source
/// cells ascending, the order `std::map` iterates in.

#include <cstddef>
#include <cstdint>

#include <Kokkos_Core.hpp>

namespace fuse::device {

/// One row per target cell: row `J`'s entries are
/// `[row_offsets(J), row_offsets(J + 1))` of `cols` (source cell, ascending)
/// and `sums` (summed measure).
template <class Space>
struct PairSums {
  Kokkos::View<std::size_t*, Space> row_offsets;  ///< size n_rows + 1
  Kokkos::View<int*, Space> cols;
  Kokkos::View<double*, Space> sums;
};

namespace pair_sums_detail {

/// The merge for one row; `Write == false` only counts the row's entries.
template <class Space, class OffsetView, class IndexView, bool Write>
struct RowMerge {
  Kokkos::View<const std::size_t*, Space> row_simplex_offsets;
  OffsetView offsets;
  IndexView src_index;
  Kokkos::View<const int*, Space> src_parent;
  Kokkos::View<const double*, Space> measures;
  Kokkos::View<std::size_t*, Space> head;  ///< one cursor per target simplex
  Kokkos::View<std::size_t*, Space> counts;
  Kokkos::View<const std::size_t*, Space> row_offsets;
  Kokkos::View<int*, Space> cols;
  Kokkos::View<double*, Space> sums;

  /// The sequential loop skips a pair with `m <= 0.0` (and keeps a NaN).
  KOKKOS_INLINE_FUNCTION std::size_t skip(std::size_t h, std::size_t end) const {
    while (h < end && measures(h) <= 0.0) ++h;
    return h;
  }

  KOKKOS_INLINE_FUNCTION void operator()(const std::int64_t row) const {
    const std::size_t tb = row_simplex_offsets(row);
    const std::size_t te = row_simplex_offsets(row + 1);
    for (std::size_t t = tb; t < te; ++t) {
      head(t) = skip(static_cast<std::size_t>(offsets(t)), static_cast<std::size_t>(offsets(t + 1)));
    }
    std::size_t out = Write ? row_offsets(row) : 0;
    for (;;) {
      bool any = false;
      int cell = 0;
      for (std::size_t t = tb; t < te; ++t) {
        if (head(t) < static_cast<std::size_t>(offsets(t + 1))) {
          const int c = src_parent(src_index(head(t)));
          if (!any || c < cell) {
            cell = c;
            any = true;
          }
        }
      }
      if (!any) break;
      double sum = 0.0;
      for (std::size_t t = tb; t < te; ++t) {
        const auto end = static_cast<std::size_t>(offsets(t + 1));
        std::size_t h = head(t);
        while (h < end && src_parent(src_index(h)) == cell) {
          sum += measures(h);
          h = skip(h + 1, end);
        }
        head(t) = h;
      }
      if constexpr (Write) {
        cols(out) = cell;
        sums(out) = sum;
      }
      ++out;
    }
    if constexpr (!Write) counts(row) = out;
  }
};

}  // namespace pair_sums_detail

/// `row_simplex_offsets` (size n_rows + 1) gives each target cell's simplex
/// range; `offsets`/`src_index` is the candidate CSR (ascending within each
/// target simplex), `src_parent` maps a source simplex to its cell, and
/// `measures` holds one value per CSR slot (`clip_measures`).
template <class Space, class OffsetView, class IndexView>
[[nodiscard]] PairSums<Space> pair_sums(const Kokkos::View<const std::size_t*, Space>& row_simplex_offsets,
                                        const OffsetView& offsets, const IndexView& src_index,
                                        const Kokkos::View<const int*, Space>& src_parent,
                                        const Kokkos::View<const double*, Space>& measures) {
  using ExecSpace = typename Space::execution_space;
  using Policy = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::int64_t>>;
  const auto n_rows = static_cast<std::int64_t>(row_simplex_offsets.extent(0)) - 1;
  const std::size_t nt = offsets.extent(0) == 0 ? 0 : offsets.extent(0) - 1;

  PairSums<Space> out;
  out.row_offsets = Kokkos::View<std::size_t*, Space>("fuse::device::supermesh_row_offsets",
                                                      static_cast<std::size_t>(n_rows + 1));
  Kokkos::View<std::size_t*, Space> head(
      Kokkos::view_alloc("fuse::device::supermesh_merge_head", Kokkos::WithoutInitializing), nt);
  Kokkos::View<std::size_t*, Space> counts(
      Kokkos::view_alloc("fuse::device::supermesh_row_counts", Kokkos::WithoutInitializing),
      static_cast<std::size_t>(n_rows));

  pair_sums_detail::RowMerge<Space, OffsetView, IndexView, false> count{
      row_simplex_offsets, offsets, src_index, src_parent, measures, head, counts, {}, {}, {}};
  Kokkos::parallel_for("fuse::device::supermesh_row_count", Policy(0, n_rows), count);

  auto row_offsets = out.row_offsets;
  Kokkos::parallel_scan(
      "fuse::device::supermesh_row_scan", Policy(0, n_rows),
      KOKKOS_LAMBDA(const std::int64_t r, std::size_t& running, const bool final_pass) {
        running += counts(r);
        if (final_pass) row_offsets(r + 1) = running;
      });
  std::size_t total = 0;
  Kokkos::deep_copy(total, Kokkos::subview(row_offsets, static_cast<std::size_t>(n_rows)));

  out.cols = Kokkos::View<int*, Space>(
      Kokkos::view_alloc("fuse::device::supermesh_pair_cols", Kokkos::WithoutInitializing), total);
  out.sums = Kokkos::View<double*, Space>(
      Kokkos::view_alloc("fuse::device::supermesh_pair_sums", Kokkos::WithoutInitializing), total);
  pair_sums_detail::RowMerge<Space, OffsetView, IndexView, true> write{
      row_simplex_offsets, offsets, src_index, src_parent, measures, head, counts,
      row_offsets, out.cols, out.sums};
  Kokkos::parallel_for("fuse::device::supermesh_row_write", Policy(0, n_rows), write);
  return out;
}

}  // namespace fuse::device
