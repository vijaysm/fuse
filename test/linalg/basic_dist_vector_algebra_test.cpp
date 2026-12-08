// SPDX-License-Identifier: BSD-3-Clause
// BasicDistVector<T> vector algebra: double (unchanged, confirmed against
// fixed data below) and float (reductions widened to double, per
// dist_vector.hpp's own VectorAlgebraElement comment; axpy/scale stay
// elementwise in float). Every comparison here is either exact (fixed,
// exactly-representable data) or bounded by a DERIVED forward-error bound
// (never a tolerance picked after a failure), with the measured margin
// printed.

#include "fuse/linalg/dist_vector.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/linalg/comm.hpp"
#include "emulated_ranks.hpp"

namespace {

using fuse::linalg::BasicDistVector;
using fuse::linalg::DistVector;
using fuse::linalg::GhostPattern;
using fuse::linalg::make_serial_exchanger;
using fuse::linalg::make_serial_reducer;

// The standard forward-error bound for recursive summation of n
// floating-point products (Higham, "Accuracy and Stability of Numerical
// Algorithms", 2nd ed., secs. 3.1/4.2), reused from
// test/linalg/dist_vector_test.cpp's own derivation: any two IEEE-754
// evaluations of sum_i x_i -- in particular a single recursive sum and a
// GROUPED one (partial sums per partition, then combined: still exactly
// n-1 additions total, just differently associated, which the bound does
// not depend on the shape of) -- differ from the exact sum by at most
// gamma_n * sum_i|x_i|, gamma_n = n*u/(1-n*u). Two such evaluations
// therefore differ from EACH OTHER by at most 2*gamma_n*sum_i|x_i|
// (triangle inequality through the exact value). n and the sum of
// magnitudes both come from the code under test below, never adjusted to
// make an observed ratio come out under 1.
double forward_error_bound(std::size_t n, double sum_abs_terms, double u) {
  const double nu = static_cast<double>(n) * u;
  const double gamma_n = nu / (1.0 - nu);
  return 2.0 * gamma_n * sum_abs_terms;
}
constexpr double kDoubleU = 0x1p-53;  // the double-precision unit roundoff, 2^-53

// ---------------------------------------------------------------------
// The double path is UNCHANGED: dot/norm2/norm_inf on fixed, exactly
// representable data (binary fractions with few bits, so every product
// and every sum is exact -- no FMA-contraction ambiguity to work around,
// unlike dist_vector_test.cpp's own random-data case, which needs an
// #if FUSE_FP_REPRODUCIBLE split for exactly that reason). Reimplements
// HEAD's own formula (a plain product-sum loop, no cast) inline: for
// T = double, dist_vector.hpp's own static_cast<double>(storage_[i]) is
// the identity, so this must agree bit for bit.
// ---------------------------------------------------------------------

TEST(BasicDistVectorDoubleAlgebraUnchanged, DotNorm2NormInfMatchHeadsFormulaOnFixedData) {
  const std::vector<double> a = {1.5, -2.25, 3.0, 0.125, -4.75};
  const std::vector<double> b = {0.5, 2.0, -1.25, 8.0, -0.5};
  const std::size_t n = a.size();

  DistVector va(n, make_serial_exchanger(), make_serial_reducer());
  DistVector vb(n, make_serial_exchanger(), make_serial_reducer());
  for (std::size_t i = 0; i < n; ++i) va.data()[i] = a[i];
  for (std::size_t i = 0; i < n; ++i) vb.data()[i] = b[i];

  double expect_dot_ab = 0.0;
  for (std::size_t i = 0; i < n; ++i) expect_dot_ab += a[i] * b[i];
  double expect_dot_aa = 0.0;
  for (std::size_t i = 0; i < n; ++i) expect_dot_aa += a[i] * a[i];
  double expect_max = 0.0;
  for (std::size_t i = 0; i < n; ++i) expect_max = std::max(expect_max, std::fabs(a[i]));

  EXPECT_EQ(va.dot(vb), expect_dot_ab);
  EXPECT_EQ(va.dot(va), expect_dot_aa);
  EXPECT_EQ(va.norm2(), std::sqrt(expect_dot_aa));
  EXPECT_EQ(va.norm_inf(), expect_max);

  const double alpha = 2.5;  // exact in binary (2 + 0.5)
  std::vector<double> axpy_ref = a;
  for (std::size_t i = 0; i < n; ++i) axpy_ref[i] += alpha * b[i];
  va.axpy(alpha, vb);
  for (std::size_t i = 0; i < n; ++i) EXPECT_EQ(va.data()[i], axpy_ref[i]) << "axpy i=" << i;

  const double beta = 1.75;  // exact in binary (1 + 0.5 + 0.25)
  for (double& v : axpy_ref) v *= beta;
  va.scale(beta);
  for (std::size_t i = 0; i < n; ++i) EXPECT_EQ(va.data()[i], axpy_ref[i]) << "scale i=" << i;
}

// ---------------------------------------------------------------------
// Float axpy/scale, elementwise in float: data chosen so every product
// and sum is exact in BOTH float and double, so this cannot by itself
// distinguish "computed in float" from "promoted through double and
// narrowed back" -- dist_vector.hpp's own axpy/scale comment states that
// equivalence is the reason no such mutation row exists for them.
// ---------------------------------------------------------------------

TEST(BasicDistVectorFloatAlgebra, AxpyAndScaleAgainstAHandComputedExactResult) {
  const std::vector<float> a = {1.5f, -2.25f, 3.0f, 0.125f, -4.75f};
  const std::vector<float> b = {0.5f, 2.0f, -1.25f, 8.0f, -0.5f};
  const std::size_t n = a.size();

  BasicDistVector<float> va(n, make_serial_exchanger(), make_serial_reducer());
  BasicDistVector<float> vb(n, make_serial_exchanger(), make_serial_reducer());
  for (std::size_t i = 0; i < n; ++i) va.data()[i] = a[i];
  for (std::size_t i = 0; i < n; ++i) vb.data()[i] = b[i];

  const float alpha = 2.5f;
  std::vector<float> axpy_ref = a;
  for (std::size_t i = 0; i < n; ++i) axpy_ref[i] += alpha * b[i];
  va.axpy(alpha, vb);
  for (std::size_t i = 0; i < n; ++i) EXPECT_EQ(va.data()[i], axpy_ref[i]) << "axpy i=" << i;

  const float beta = 1.75f;
  for (float& v : axpy_ref) v *= beta;
  va.scale(beta);
  for (std::size_t i = 0; i < n; ++i) EXPECT_EQ(va.data()[i], axpy_ref[i]) << "scale i=" << i;
}

// ---------------------------------------------------------------------
// Float dot/norm2/norm_inf: a derived bound against a double reference,
// on 1, 2 and 3 emulated ranks (a REAL Reducer::sum/max collective, not a
// fake) -- the SAME derived bound at every rank count (the Higham bound
// above does not depend on the summation tree's shape, only on the total
// term count n and sum_abs_terms, both fixed by the GLOBAL data, never by
// how many ranks grouped it), so this is also the partition-independence
// check: three different reduction trees (1-way, 2-way, 3-way) must each
// land within the SAME bound of the SAME reference. n = 4098 (divisible
// by 1, 2 and 3) gives each rank, even at size 3 (1366 local terms), well
// over a thousand local additions. Two changes to dot() are caught here,
// with these measured ratios of error to bound (the unchanged code: at
// most 0.0065):
//   a `float` accumulator in place of `double`: 1.2e4 to 2.0e4 for dot(a,b)
//     and 2.1e5 to 1.1e6 for dot(a,a);
//   the product formed in `float` and widened afterwards: 5.9 for dot(a,b)
//     and 473 for dot(a,a), the same on every rank count, since each
//     product is rounded before any sum.
// ---------------------------------------------------------------------

void run_float_reduction_pattern(int size) {
  constexpr std::size_t kTotal = 4098;
  std::mt19937 rng(42u);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<float> a(kTotal), b(kTotal);
  for (float& v : a) v = u(rng);
  for (float& v : b) v = u(rng);

  // Ground truth: the whole global vector, summed once in ascending index
  // order -- the SAME reference regardless of how many ranks will later
  // group it, since the bound below does not depend on that grouping.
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

  ASSERT_EQ(kTotal % static_cast<std::size_t>(size), 0u)
      << "kTotal must split evenly across " << size << " ranks";
  const std::size_t block = kTotal / static_cast<std::size_t>(size);

  const auto outcome = fuse::test::run_emulated_ranks(
      size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        auto exchanger_factory = fuse::test::emulated_exchanger_factory(reducer);
        auto exchanger = exchanger_factory(GhostPattern{}, block);  // no ghosts: reduction only
        BasicDistVector<float> va(block, exchanger, reducer);
        BasicDistVector<float> vb(block, exchanger_factory(GhostPattern{}, block), reducer);
        const std::size_t offset = static_cast<std::size_t>(rank) * block;
        for (std::size_t i = 0; i < block; ++i) va.data()[i] = a[offset + i];
        for (std::size_t i = 0; i < block; ++i) vb.data()[i] = b[offset + i];

        const double measured_dot_ab = va.dot(vb);
        const double measured_dot_aa = va.dot(va);
        const double measured_norm2 = va.norm2();
        const double measured_max = va.norm_inf();

        const double diff_ab = std::fabs(measured_dot_ab - expect_dot_ab);
        const double ratio_ab = (bound_ab > 0.0) ? diff_ab / bound_ab : 0.0;
        std::printf(
            "[ fp_policy ] basic_dist_vector_algebra float dot(vb) size=%d rank=%d: "
            "observed=%.3e bound=%.3e ratio=%.6f\n",
            size, rank, diff_ab, bound_ab, ratio_ab);
        EXPECT_LE(diff_ab, bound_ab) << "size=" << size << " rank=" << rank
                                     << " dot(vb): observed=" << diff_ab << " bound=" << bound_ab
                                     << " ratio=" << ratio_ab;

        const double diff_aa = std::fabs(measured_dot_aa - expect_dot_aa);
        const double ratio_aa = (bound_aa > 0.0) ? diff_aa / bound_aa : 0.0;
        std::printf(
            "[ fp_policy ] basic_dist_vector_algebra float dot(va,va) size=%d rank=%d: "
            "observed=%.3e bound=%.3e ratio=%.6f\n",
            size, rank, diff_aa, bound_aa, ratio_aa);
        EXPECT_LE(diff_aa, bound_aa) << "size=" << size << " rank=" << rank
                                     << " dot(va,va): observed=" << diff_aa << " bound=" << bound_aa
                                     << " ratio=" << ratio_aa;
        EXPECT_EQ(measured_norm2, std::sqrt(measured_dot_aa));

        // norm_inf: a maximum of exactly widened values, with no rounding
        // at any partition count, so the comparison is equality.
        EXPECT_EQ(measured_max, expect_max) << "size=" << size << " rank=" << rank;
      });
  ASSERT_TRUE(outcome.ok()) << outcome.describe();
}

TEST(BasicDistVectorFloatAlgebra, DotNorm2NormInfOnOneEmulatedRank) {
  run_float_reduction_pattern(1);
}
TEST(BasicDistVectorFloatAlgebra, DotNorm2NormInfPartitionIndependentOnTwoEmulatedRanks) {
  run_float_reduction_pattern(2);
}
TEST(BasicDistVectorFloatAlgebra, DotNorm2NormInfPartitionIndependentOnThreeEmulatedRanks) {
  run_float_reduction_pattern(3);
}

}  // namespace
