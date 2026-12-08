// SPDX-License-Identifier: BSD-3-Clause
// Tier 1: fuse::linalg::BasicDistSparseMatrix<float> (dist_sparse_matrix.hpp),
// the X4 stage of the S8 linalg track, over a REAL MPI_COMM_WORLD --
// test/linalg/dist_sparse_matrix_float_test.cpp's own emulated-rank rows,
// run here through make_mpi_reducer/make_mpi_exchanger
// (src/linalg/comm_mpi.cpp) instead of the emulated ones. Built here
// (FUSE_ENABLE_MPI), never run here (MPI cannot start in this
// environment, docs/dev/testing.md); run on the host.
//
// Registered with fuse_add_mpi_test, RANKS 2 3.

#include "fuse/linalg/dist_sparse_matrix.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"
#include "fuse/linalg/krylov_defaults.hpp"
#include "fuse/linalg/pcg.hpp"
#include "fuse/linalg/preconditioner.hpp"

#include "fuse_test_main.hpp"

namespace {

using fuse::linalg::BasicDistSparseMatrix;
using fuse::linalg::BasicDistVector;
using fuse::linalg::BasicJacobiPreconditioner;
using fuse::linalg::BasicSsorPreconditioner;
using fuse::linalg::default_rel_tol;
using fuse::linalg::PcgOptions;
using fuse::linalg::RowOwnership;
using fuse::linalg::Triplet;

double g(std::int64_t i) { return std::sin(1.7 * static_cast<double>(i) + 0.4); }

double residual_rounding_bound(double rel_tol) {
  constexpr double u_float = 0x1p-24;
  return rel_tol + 2.0 * u_float * (1.0 + rel_tol);
}

std::vector<Triplet> periodic_laplacian_rows(std::int64_t row_lo, std::int64_t row_hi,
                                             std::int64_t global_n) {
  std::vector<Triplet> t;
  for (std::int64_t r = row_lo; r < row_hi; ++r) {
    t.push_back({r, r, 3.0});
    t.push_back({r, (r - 1 + global_n) % global_n, -1.0});
    t.push_back({r, (r + 1) % global_n, -1.0});
  }
  return t;
}

TEST(DistSparseMatrixFloatMpi, SsorPcgConvergesOnThePeriodicLaplacianOverRealMpi) {
  const int size = fuse::testing::size();
  if (size != 2 && size != 3) {
    GTEST_SKIP() << "this row is registered for RANKS 2 3 only, have " << size;
  }
  const int rank = fuse::testing::rank();
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);

  constexpr std::int64_t kGlobalN = 24;  // divisible by 2 and 3
  const std::int64_t block = kGlobalN / size;
  const std::int64_t row_lo = static_cast<std::int64_t>(rank) * block;
  const std::int64_t row_hi = row_lo + block;
  const auto t = periodic_laplacian_rows(row_lo, row_hi, kGlobalN);

  RowOwnership owners;
  for (int r = 0; r < size; ++r) owners.row_lo.push_back(static_cast<std::int64_t>(r) * block);

  auto reducer = fuse::linalg::make_mpi_reducer(comm_f);
  auto m = BasicDistSparseMatrix<float>::from_triplets(row_lo, row_hi, kGlobalN, t, reducer, owners);
  ASSERT_TRUE(m.ok()) << m.error().message;

  const auto owned_n = static_cast<std::size_t>(row_hi - row_lo);
  auto exchanger = fuse::linalg::make_mpi_exchanger(comm_f, m.value().ghost_pattern(), owned_n);
  BasicDistVector<float> b(owned_n, exchanger, reducer);
  for (std::size_t i = 0; i < owned_n; ++i) b.data()[i] = static_cast<float>(g(row_lo + static_cast<std::int64_t>(i)));
  BasicDistVector<float> x(owned_n, exchanger, reducer);
  x.set_zero();

  auto precond = BasicSsorPreconditioner<float>::from_matrix(m.value());
  ASSERT_TRUE(precond.ok()) << precond.error().message;

  PcgOptions opt;
  opt.rel_tol = default_rel_tol<float>();
  opt.max_iterations = 2000;
  auto result = fuse::linalg::pcg(m.value(), precond.value(), x, b, opt);
  ASSERT_TRUE(result.ok()) << result.error().message;
  EXPECT_TRUE(result.value().converged);

  // Recomputed residual, fully in double, via a fresh apply() against
  // THIS matrix (not a hand-written stencil): checks apply() itself
  // across real MPI ghost exchange, not just the solve.
  BasicDistVector<float> ax(owned_n, exchanger, reducer);
  ASSERT_TRUE(m.value().apply(x, ax).ok());
  BasicDistVector<float> r(owned_n, exchanger, reducer);
  r.copy_from(b);
  r.axpy(-1.0f, ax);
  const double r_double = r.norm2() / b.norm2();
  const double bound = residual_rounding_bound(default_rel_tol<float>());
  EXPECT_LE(r_double, bound);
}

}  // namespace
