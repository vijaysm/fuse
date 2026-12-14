// SPDX-License-Identifier: BSD-3-Clause
// fuse::device::pair_sums (include/fuse/backend/supermesh_pair_sums.hpp):
// the supermesh's per-(target cell, source cell) summation, checked on Host
// and Device spaces against the sequential std::map loop it replaces, bit
// for bit. The random CSRs give each target cell up to six simplices and
// each simplex up to a dozen sorted candidates, with zero, negative and NaN
// measures mixed in, so the order of every addition is exercised.

#include "fuse/backend/supermesh_pair_sums.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <type_traits>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

constexpr bool kHasDeviceBackend =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    true;
#else
    false;
#endif

std::uint64_t bits(double x) {
  std::uint64_t b = 0;
  std::memcpy(&b, &x, sizeof b);
  return b;
}

template <class Space>
void check_matches_sequential_map(int n_rows, int n_src_cells, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> per_cell(1, 6);
  std::uniform_int_distribution<int> per_src_cell(1, 5);
  std::uniform_int_distribution<int> n_cand(0, 12);
  std::uniform_real_distribution<double> value(1e-3, 1.0);
  std::uniform_int_distribution<int> kind(0, 19);

  // Source simplices, grouped by cell as `lift` emits them.
  std::vector<int> src_parent;
  for (int c = 0; c < n_src_cells; ++c) {
    const int k = per_src_cell(rng);
    for (int i = 0; i < k; ++i) src_parent.push_back(c);
  }
  const int ns = static_cast<int>(src_parent.size());

  std::vector<std::size_t> row_simplices{0};
  std::vector<int> t_parent;
  for (int r = 0; r < n_rows; ++r) {
    const int k = per_cell(rng);
    for (int i = 0; i < k; ++i) t_parent.push_back(r);
    row_simplices.push_back(t_parent.size());
  }
  const std::size_t nt = t_parent.size();

  std::vector<std::size_t> offsets{0};
  std::vector<std::size_t> indices;
  std::vector<double> measures;
  std::uniform_int_distribution<int> pick(0, ns > 0 ? ns - 1 : 0);
  for (std::size_t t = 0; t < nt; ++t) {
    std::vector<int> c;
    const int k = ns > 0 ? n_cand(rng) : 0;
    for (int i = 0; i < k; ++i) c.push_back(pick(rng));
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    for (const int s : c) {
      indices.push_back(static_cast<std::size_t>(s));
      const int kd = kind(rng);
      measures.push_back(kd == 0   ? 0.0
                         : kd == 1 ? -value(rng)
                         : kd == 2 ? std::numeric_limits<double>::quiet_NaN()
                                   : value(rng));
    }
    offsets.push_back(indices.size());
  }

  // The sequential reference: build_supermesh_weights's own loop.
  std::map<std::pair<int, int>, double> acc;
  for (std::size_t t = 0; t < nt; ++t) {
    for (std::size_t slot = offsets[t]; slot < offsets[t + 1]; ++slot) {
      const double m = measures[slot];
      if (m <= 0.0) continue;
      acc[{t_parent[t], src_parent[indices[slot]]}] += m;
    }
  }

  const auto to_view = [](const auto& v, const char* label) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    Kokkos::View<T*, Space> d(label, v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
    Kokkos::deep_copy(d, h);
    return d;
  };
  const auto rows_d = to_view(row_simplices, "rows");
  const auto offsets_d = to_view(offsets, "offsets");
  const auto indices_d = to_view(indices, "indices");
  const auto parent_d = to_view(src_parent, "src_parent");
  const auto measures_d = to_view(measures, "measures");

  const auto got = fuse::device::pair_sums<Space>(rows_d, offsets_d, indices_d, parent_d, measures_d);
  auto row_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, got.row_offsets);
  auto cols_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, got.cols);
  auto sums_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, got.sums);

  ASSERT_EQ(row_h.extent(0), static_cast<std::size_t>(n_rows) + 1);
  ASSERT_EQ(cols_h.extent(0), acc.size());
  std::size_t k = 0;
  for (const auto& [key, sum] : acc) {
    ASSERT_GE(key.first, 0);
    EXPECT_GE(k, row_h(static_cast<std::size_t>(key.first)));
    EXPECT_LT(k, row_h(static_cast<std::size_t>(key.first) + 1));
    EXPECT_EQ(cols_h(k), key.second) << "entry " << k;
    EXPECT_EQ(bits(sums_h(k)), bits(sum)) << "entry " << k << " (" << key.first << ", "
                                          << key.second << ")";
    ++k;
  }
}

TEST(SupermeshPairSumsHost, MatchesTheSequentialMapBitwise) {
  check_matches_sequential_map<Kokkos::HostSpace>(200, 150, 7);
  check_matches_sequential_map<Kokkos::HostSpace>(37, 5, 11);
}

TEST(SupermeshPairSumsHost, EmptyInputsGiveEmptyRows) {
  check_matches_sequential_map<Kokkos::HostSpace>(0, 0, 3);
  check_matches_sequential_map<Kokkos::HostSpace>(9, 0, 3);
}

using DeviceMemSpace = Kokkos::DefaultExecutionSpace::memory_space;

TEST(SupermeshPairSumsDevice, MatchesTheSequentialMapBitwise) {
  if (!kHasDeviceBackend) GTEST_SKIP() << "no Cuda/HIP/SYCL backend in this build";
  check_matches_sequential_map<DeviceMemSpace>(200, 150, 7);
  check_matches_sequential_map<DeviceMemSpace>(37, 5, 11);
}

TEST(SupermeshPairSumsDevice, EmptyInputsGiveEmptyRows) {
  if (!kHasDeviceBackend) GTEST_SKIP() << "no Cuda/HIP/SYCL backend in this build";
  check_matches_sequential_map<DeviceMemSpace>(0, 0, 3);
  check_matches_sequential_map<DeviceMemSpace>(9, 0, 3);
}

}  // namespace
