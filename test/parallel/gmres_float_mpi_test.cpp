// SPDX-License-Identifier: BSD-3-Clause
// Tier 1: gmres() over BasicDistVector<float>, the SAME power-of-two
// diagonal problem and derived bounds as
// test/linalg/gmres_pcg_float_test.cpp's own
// KrylovFloatPartitionIndependence rows, over make_mpi_exchanger()/
// make_mpi_reducer() instead of the emulated ones -- built here
// (FUSE_ENABLE_MPI), never run here (MPI cannot start in this
// environment, docs/dev/testing.md); run on the host.
//
// Registered with fuse_add_mpi_test, RANKS 2 3.

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"
#include "fuse/linalg/gmres.hpp"
#include "fuse/linalg/operator.hpp"
#include "fuse/linalg/preconditioner.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "fuse_test_main.hpp"

namespace {

using fuse::Result;
using fuse::linalg::BasicDistVector;
using fuse::linalg::BasicIdentityPreconditioner;
using fuse::linalg::BasicMatrixFreeOperator;
using fuse::linalg::default_rel_tol;
using fuse::linalg::GhostPattern;
using fuse::linalg::GmresOptions;

// Same forward-error-bound derivation as
// test/linalg/gmres_pcg_float_test.cpp: the residual, evaluated fully in
// double from the float iterate, against the tolerance plus the
// rounding the float evaluation of that SAME residual carries; the
// solution's own distance from the double-exact answer against kappa
// times that bound.
double residual_rounding_bound(double rel_tol) {
  constexpr double u_float = 0x1p-24;
  return rel_tol + 2.0 * u_float * (1.0 + rel_tol);
}

TEST(GmresFloatMpi, PowerOfTwoDiagonalWithinDerivedBoundsOverRealMpi) {
  const int size = fuse::testing::size();
  if (size != 2 && size != 3) {
    GTEST_SKIP() << "this row is registered for RANKS 2 3 only, have " << size;
  }
  const int rank = fuse::testing::rank();
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);

  // Same global data (same seed/construction) and n (divisible by 2 and
  // 3), kappa = 256 (exponents mod 9), as
  // test/linalg/gmres_pcg_float_test.cpp's own emulated-rank row.
  constexpr int kTotal = 18, kPeriod = 9;
  constexpr double kKappa = 256.0;
  std::vector<double> diag_d(kTotal), b_d(kTotal);
  for (int i = 0; i < kTotal; ++i) {
    diag_d[i] = std::pow(2.0, i % kPeriod);
    b_d[i] = 1.0 + 0.1 * static_cast<double>(i);
  }

  ASSERT_EQ(kTotal % size, 0);
  const int block = kTotal / size;
  const int offset = rank * block;

  std::vector<float> local_diag(block);
  for (int i = 0; i < block; ++i) local_diag[i] = static_cast<float>(diag_d[offset + i]);
  auto local_diag_ptr = std::make_shared<const std::vector<float>>(std::move(local_diag));
  BasicMatrixFreeOperator<float> op(
      [local_diag_ptr](BasicDistVector<float>& x, BasicDistVector<float>& y) -> Result<void> {
        for (std::size_t i = 0; i < x.owned_size(); ++i) y.data()[i] = (*local_diag_ptr)[i] * x.data()[i];
        return Result<void>::success();
      });

  auto reducer = fuse::linalg::make_mpi_reducer(comm_f);
  auto exchanger = fuse::linalg::make_mpi_exchanger(comm_f, GhostPattern{}, static_cast<std::size_t>(block));
  BasicDistVector<float> b(static_cast<std::size_t>(block), exchanger, reducer);
  for (int i = 0; i < block; ++i) b.data()[i] = static_cast<float>(b_d[offset + i]);
  BasicDistVector<float> x(static_cast<std::size_t>(block), exchanger, reducer);
  x.set_zero();

  const double rel_tol = default_rel_tol<float>();
  GmresOptions opt;
  opt.rel_tol = rel_tol;
  const auto result = gmres(op, BasicIdentityPreconditioner<float>{}, x, b, opt);
  ASSERT_TRUE(result.ok()) << "rank " << rank << ": " << (result.ok() ? "" : result.error().message);

  // Recomputed residual, in double, from this rank's own block of the
  // float iterate (globally correct since the operator is diagonal: no
  // off-process coupling, so this rank's own block alone determines its
  // own rows' residual entries).
  double sum_sq_r = 0.0, sum_sq_b_local = 0.0;
  for (int i = 0; i < block; ++i) {
    const double xi = static_cast<double>(x.data()[i]);
    const double ri = b_d[offset + i] - diag_d[offset + i] * xi;
    sum_sq_r += ri * ri;
    sum_sq_b_local += b_d[offset + i] * b_d[offset + i];
  }
  double sum_sq_r_global = reducer->sum(sum_sq_r);
  double sum_sq_b_global = reducer->sum(sum_sq_b_local);
  const double r_double = std::sqrt(sum_sq_r_global) / std::sqrt(sum_sq_b_global);
  const double bound = residual_rounding_bound(rel_tol);
  std::printf("[ gmres_float_mpi rank=%d size=%d ] r_double/||b||=%.3e bound=%.3e\n", rank, size, r_double, bound);
  EXPECT_LE(r_double, bound);

  double x_exact_err_sq = 0.0, x_exact_sq = 0.0;
  for (int i = 0; i < block; ++i) {
    const double x_exact_i = b_d[offset + i] / diag_d[offset + i];
    const double diff = x_exact_i - static_cast<double>(x.data()[i]);
    x_exact_err_sq += diff * diff;
    x_exact_sq += x_exact_i * x_exact_i;
  }
  const double fwd_err = std::sqrt(reducer->sum(x_exact_err_sq)) / std::sqrt(reducer->sum(x_exact_sq));
  const double fwd_bound = kKappa * bound;
  EXPECT_LE(fwd_err, fwd_bound);
}

}  // namespace
