// SPDX-License-Identifier: BSD-3-Clause
// Tier 1: BasicDistVector<float>'s reductions (dot/norm2/norm_inf,
// widened to double per dist_vector.hpp's own VectorAlgebraElement
// comment), over a REAL MPI_COMM_WORLD. The same pattern and derived
// bound as test/linalg/basic_dist_vector_algebra_test.cpp's emulated-rank
// row, over make_mpi_exchanger()/make_mpi_reducer() instead of the
// emulated ones -- built here (FUSE_ENABLE_MPI), never run here (MPI
// cannot start in this environment, docs/dev/testing.md); run on the
// host.
//
// Registered with fuse_add_mpi_test, RANKS 2 3.

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "fuse_test_main.hpp"

namespace {

using fuse::linalg::BasicDistVector;
using fuse::linalg::GhostPattern;

// Same derivation as test/linalg/dist_vector_test.cpp and
// test/linalg/basic_dist_vector_algebra_test.cpp (Higham, "Accuracy and
// Stability of Numerical Algorithms", 2nd ed., secs. 3.1/4.2): the bound
// depends only on the total term count and the sum of magnitudes, not on
// how the terms are grouped across ranks before the final reduction.
double forward_error_bound(std::size_t n, double sum_abs_terms, double u) {
  const double nu = static_cast<double>(n) * u;
  const double gamma_n = nu / (1.0 - nu);
  return 2.0 * gamma_n * sum_abs_terms;
}
constexpr double kDoubleU = 0x1p-53;

TEST(BasicDistVectorAlgebraMpi, FloatDotNorm2NormInfOverRealMpi) {
  const int size = fuse::testing::size();
  if (size != 2 && size != 3) {
    GTEST_SKIP() << "this row is registered for RANKS 2 3 only, have " << size;
  }
  const int rank = fuse::testing::rank();
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);

  // The SAME global data (same seed) and n (divisible by 2 and 3) as
  // test/linalg/basic_dist_vector_algebra_test.cpp's emulated-rank row.
  constexpr std::size_t kTotal = 4098;
  std::mt19937 rng(42u);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<float> a(kTotal), b(kTotal);
  for (float& v : a) v = u(rng);
  for (float& v : b) v = u(rng);

  double expect_dot_ab = 0.0, sum_abs_ab = 0.0;
  double expect_dot_aa = 0.0, sum_abs_aa = 0.0;
  double expect_max = 0.0;
  for (std::size_t i = 0; i < kTotal; ++i) {
    const double ai = static_cast<double>(a[i]);
    const double bi = static_cast<double>(b[i]);
    expect_dot_ab += ai * bi;
    sum_abs_ab += std::fabs(ai * bi);
    expect_dot_aa += ai * ai;
    sum_abs_aa += std::fabs(ai * ai);
    expect_max = std::max(expect_max, std::fabs(ai));
  }
  const double bound_ab = forward_error_bound(kTotal, sum_abs_ab, kDoubleU);
  const double bound_aa = forward_error_bound(kTotal, sum_abs_aa, kDoubleU);

  ASSERT_EQ(kTotal % static_cast<std::size_t>(size), 0u);
  const std::size_t block = kTotal / static_cast<std::size_t>(size);
  const std::size_t offset = static_cast<std::size_t>(rank) * block;

  auto reducer = fuse::linalg::make_mpi_reducer(comm_f);
  auto exchanger = fuse::linalg::make_mpi_exchanger(comm_f, GhostPattern{}, block);
  BasicDistVector<float> va(block, exchanger, reducer);
  BasicDistVector<float> vb(block, fuse::linalg::make_mpi_exchanger(comm_f, GhostPattern{}, block),
                            reducer);
  for (std::size_t i = 0; i < block; ++i) va.data()[i] = a[offset + i];
  for (std::size_t i = 0; i < block; ++i) vb.data()[i] = b[offset + i];

  const double measured_dot_ab = va.dot(vb);
  const double measured_dot_aa = va.dot(va);
  const double measured_norm2 = va.norm2();
  const double measured_max = va.norm_inf();

  const double diff_ab = std::fabs(measured_dot_ab - expect_dot_ab);
  const double ratio_ab = (bound_ab > 0.0) ? diff_ab / bound_ab : 0.0;
  std::printf(
      "[ fp_policy ] basic_dist_vector_algebra_mpi float dot(vb) size=%d rank=%d: "
      "observed=%.3e bound=%.3e ratio=%.6f\n",
      size, rank, diff_ab, bound_ab, ratio_ab);
  EXPECT_LE(diff_ab, bound_ab);

  const double diff_aa = std::fabs(measured_dot_aa - expect_dot_aa);
  const double ratio_aa = (bound_aa > 0.0) ? diff_aa / bound_aa : 0.0;
  std::printf(
      "[ fp_policy ] basic_dist_vector_algebra_mpi float dot(va,va) size=%d rank=%d: "
      "observed=%.3e bound=%.3e ratio=%.6f\n",
      size, rank, diff_aa, bound_aa, ratio_aa);
  EXPECT_LE(diff_aa, bound_aa);
  EXPECT_EQ(measured_norm2, std::sqrt(measured_dot_aa));
  EXPECT_EQ(measured_max, expect_max);
}

}  // namespace
