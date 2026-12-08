// SPDX-License-Identifier: BSD-3-Clause
// Tier 0: fuse::linalg::BasicDistSparseMatrix<float> (dist_sparse_matrix.hpp),
// the X4 stage of the S8 linalg track -- a GENUINELY DISTRIBUTED,
// NON-DIAGONAL operator (the periodic 1-D discrete Laplacian, tridiag(-1,
// 3, -1)), assembled with a real GhostPattern over 1, 2 and 3 emulated
// ranks (fuse::test::run_emulated_ranks, test/support/emulated_ranks.hpp),
// never a diagonal matrix-free stand-in.
//
// WHY A SECOND FLOAT TEST, NEXT TO gmres_pcg_float_test.cpp's OWN DIAGONAL
// ROWS. Those rows (KrylovFloatPartitionIndependence) and
// test/parallel/gmres_float_mpi_test.cpp's own MPI row both use a diagonal
// BasicMatrixFreeOperator<float> -- deliberately, to isolate solve
// precision from operator representation (each row's own header comment
// says so). A diagonal operator never calls update_ghosts() with a
// non-empty pattern and trivially makes BasicJacobiPreconditioner<float>
// and BasicSsorPreconditioner<float> exact (M = A), so neither exercises
// ghost exchange nor a genuine approximate preconditioner. This file is
// the pairing those rows' own comments call for: a real, distributed,
// non-diagonal SPD BasicDistSparseMatrix<float>, built directly (no
// double matrix anywhere), with BasicJacobiPreconditioner<float> and
// BasicSsorPreconditioner<float> built FROM IT (preconditioner.hpp's own
// "a matrix matching T" design, the X4 change).
//
// PARTITION INDEPENDENCE. Run once per rank count (1, 2, 3); each run's
// own converged iterate is checked against its own derived forward-error
// bound (test/linalg/gmres_pcg_float_test.cpp's own residual_rounding_bound),
// not against another run's iterate directly -- the reduction tree
// differs per partition, so the rounding path to the same tolerance
// differs too.

#include "fuse/linalg/dist_sparse_matrix.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"
#include "fuse/linalg/krylov_defaults.hpp"
#include "fuse/linalg/pcg.hpp"
#include "fuse/linalg/preconditioner.hpp"

#include "emulated_ranks.hpp"

namespace {

using fuse::linalg::BasicDistSparseMatrix;
using fuse::linalg::BasicDistVector;
using fuse::linalg::BasicJacobiPreconditioner;
using fuse::linalg::BasicSsorPreconditioner;
using fuse::linalg::default_rel_tol;
using fuse::linalg::PcgOptions;
using fuse::linalg::Reducer;
using fuse::linalg::RowOwnership;
using fuse::linalg::Triplet;

/// Periodic 1-D discrete Laplacian, SPD (strictly diagonally dominant by
/// Gershgorin at the SAME 3 > 1 + 1 margin test/parallel/krylov_mpi_test.cpp's
/// own PCG row uses -- the bare graph Laplacian, diagonal 2, is singular
/// and not usable here): row r has diagonal 3 and neighbours -1 at
/// (r-1) mod n and (r+1) mod n. Every rank builds triplets for its own
/// row range alone, closed-form, no communication.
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

/// A smooth, bounded, pure function of the GLOBAL index -- the same
/// closed-form right-hand side test/parallel/krylov_mpi_test.cpp's own
/// `g` is, so every rank builds its own slice of `b` with no
/// communication at all.
double g(std::int64_t i) { return std::sin(1.7 * static_cast<double>(i) + 0.4); }

double residual_rounding_bound(double rel_tol) {
  constexpr double u_float = 0x1p-24;
  return rel_tol + 2.0 * u_float * (1.0 + rel_tol);
}

/// Solves the periodic Laplacian with PCG, T = float, over `size` emulated
/// ranks, with either Jacobi or SSOR built directly from the float matrix
/// (the X4 preconditioner.hpp change), and checks the gathered global
/// iterate's recomputed (double) relative residual against the derived
/// float rounding bound.
void run_dist_sparse_matrix_float_case(int size, bool use_ssor) {
  constexpr std::int64_t kGlobalN = 24;  // divisible by 1, 2, 3
  ASSERT_EQ(kGlobalN % size, 0);
  const std::int64_t block = kGlobalN / size;

  std::vector<float> x_global(static_cast<std::size_t>(kGlobalN), 0.0f);
  std::size_t iters_total = 0;

  RowOwnership owners;
  for (int r = 0; r < size; ++r) owners.row_lo.push_back(static_cast<std::int64_t>(r) * block);

  const auto outcome = fuse::test::run_emulated_ranks(
      size, [&](int rank, const std::shared_ptr<const Reducer>& reducer) {
        const std::int64_t row_lo = static_cast<std::int64_t>(rank) * block;
        const std::int64_t row_hi = row_lo + block;
        const auto t = periodic_laplacian_rows(row_lo, row_hi, kGlobalN);

        auto m = BasicDistSparseMatrix<float>::from_triplets(row_lo, row_hi, kGlobalN, t, reducer, owners);
        ASSERT_TRUE(m.ok()) << m.error().message;

        const auto owned_n = static_cast<std::size_t>(row_hi - row_lo);
        auto exchanger_factory = fuse::test::emulated_exchanger_factory(reducer);
        auto exchanger = exchanger_factory(m.value().ghost_pattern(), owned_n);

        BasicDistVector<float> b(owned_n, exchanger, reducer);
        for (std::size_t i = 0; i < owned_n; ++i) {
          b.data()[i] = static_cast<float>(g(row_lo + static_cast<std::int64_t>(i)));
        }
        BasicDistVector<float> x(owned_n, exchanger, reducer);
        x.set_zero();

        PcgOptions opt;
        opt.rel_tol = default_rel_tol<float>();
        opt.max_iterations = 2000;

        if (use_ssor) {
          auto precond = BasicSsorPreconditioner<float>::from_matrix(m.value());
          ASSERT_TRUE(precond.ok()) << precond.error().message;
          auto r = fuse::linalg::pcg(m.value(), precond.value(), x, b, opt);
          ASSERT_TRUE(r.ok()) << "rank " << rank << ": " << (r.ok() ? "" : r.error().message);
          iters_total += r.value().iterations;
        } else {
          auto precond = BasicJacobiPreconditioner<float>::from_matrix(m.value());
          ASSERT_TRUE(precond.ok()) << precond.error().message;
          auto r = fuse::linalg::pcg(m.value(), precond.value(), x, b, opt);
          ASSERT_TRUE(r.ok()) << "rank " << rank << ": " << (r.ok() ? "" : r.error().message);
          iters_total += r.value().iterations;
        }

        for (std::size_t i = 0; i < owned_n; ++i) {
          x_global[static_cast<std::size_t>(row_lo) + i] = x.data()[i];
        }
      });
  EXPECT_TRUE(outcome.ok()) << outcome.describe();

  // Recompute the residual fully in double from the gathered global float
  // iterate -- the closed-form periodic Laplacian applied by hand, the
  // same "recompute independently" discipline every Krylov test in this
  // track uses.
  double sum_sq_r = 0.0, sum_sq_b = 0.0;
  for (std::int64_t r = 0; r < kGlobalN; ++r) {
    const double xi = static_cast<double>(x_global[static_cast<std::size_t>(r)]);
    const double x_left = static_cast<double>(x_global[static_cast<std::size_t>((r - 1 + kGlobalN) % kGlobalN)]);
    const double x_right = static_cast<double>(x_global[static_cast<std::size_t>((r + 1) % kGlobalN)]);
    const double ax = 3.0 * xi - x_left - x_right;
    const double ri = g(r) - ax;
    sum_sq_r += ri * ri;
    sum_sq_b += g(r) * g(r);
  }
  const double r_double = std::sqrt(sum_sq_r) / std::sqrt(sum_sq_b);
  const double bound = residual_rounding_bound(default_rel_tol<float>());
  std::printf("[ dist_sparse_matrix_float size=%d ssor=%d ] r_double/||b||=%.3e bound=%.3e iters_total=%zu\n",
             size, static_cast<int>(use_ssor), r_double, bound, iters_total);
  EXPECT_LE(r_double, bound);
}

TEST(DistSparseMatrixFloat, JacobiOneEmulatedRank) { run_dist_sparse_matrix_float_case(1, false); }
TEST(DistSparseMatrixFloat, JacobiTwoEmulatedRanks) { run_dist_sparse_matrix_float_case(2, false); }
TEST(DistSparseMatrixFloat, JacobiThreeEmulatedRanks) { run_dist_sparse_matrix_float_case(3, false); }
TEST(DistSparseMatrixFloat, SsorOneEmulatedRank) { run_dist_sparse_matrix_float_case(1, true); }
TEST(DistSparseMatrixFloat, SsorTwoEmulatedRanks) { run_dist_sparse_matrix_float_case(2, true); }
TEST(DistSparseMatrixFloat, SsorThreeEmulatedRanks) { run_dist_sparse_matrix_float_case(3, true); }

// Sanity check that apply() itself -- not just a converged solve -- is
// partition-independent: the same global Laplacian, applied to the same
// global vector, must produce the same global y regardless of how many
// ranks the rows were split across (the off-diagonal columns a 2- or
// 3-way split turns into ghost entries are exactly the columns a 1-rank
// build keeps in its own diagonal block).
TEST(DistSparseMatrixFloat, ApplyMatchesTheClosedFormReferenceAcrossPartitions) {
  for (const int size : {1, 2, 3}) {
    constexpr std::int64_t kGlobalN = 24;
    const std::int64_t block = kGlobalN / size;
    RowOwnership owners;
    for (int r = 0; r < size; ++r) owners.row_lo.push_back(static_cast<std::int64_t>(r) * block);

    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const Reducer>& reducer) {
          const std::int64_t row_lo = static_cast<std::int64_t>(rank) * block;
          const std::int64_t row_hi = row_lo + block;
          const auto t = periodic_laplacian_rows(row_lo, row_hi, kGlobalN);
          auto m = BasicDistSparseMatrix<float>::from_triplets(row_lo, row_hi, kGlobalN, t, reducer, owners);
          ASSERT_TRUE(m.ok()) << m.error().message;

          const auto owned_n = static_cast<std::size_t>(row_hi - row_lo);
          auto exchanger_factory = fuse::test::emulated_exchanger_factory(reducer);
          auto exchanger = exchanger_factory(m.value().ghost_pattern(), owned_n);

          BasicDistVector<float> x(owned_n, exchanger, reducer);
          for (std::size_t i = 0; i < owned_n; ++i) {
            x.data()[i] = static_cast<float>(g(row_lo + static_cast<std::int64_t>(i)));
          }
          BasicDistVector<float> y(owned_n, exchanger, reducer);
          ASSERT_TRUE(m.value().apply(x, y).ok());

          for (std::int64_t r = row_lo; r < row_hi; ++r) {
            // Matches apply()'s own precision path exactly: x's entries
            // are already rounded to float (the vector this ran against),
            // the matrix's coefficients (3.0, -1.0, -1.0) round to float
            // with no error, the product-accumulate happens in double,
            // and the row sum is cast back to float exactly once.
            const double xi = static_cast<double>(static_cast<float>(g(r)));
            const double x_left = static_cast<double>(static_cast<float>(g((r - 1 + kGlobalN) % kGlobalN)));
            const double x_right = static_cast<double>(static_cast<float>(g((r + 1) % kGlobalN)));
            const float expect = static_cast<float>(3.0 * xi - x_left - x_right);
            EXPECT_FLOAT_EQ(y.data()[static_cast<std::size_t>(r - row_lo)], expect) << "size " << size << " row " << r;
          }
        });
    EXPECT_TRUE(outcome.ok()) << outcome.describe();
  }
}

// apply()'s own row accumulator must widen every product to double and
// cast back to T only once (dist_sparse_matrix.hpp's own top comment) --
// not accumulate in T directly. The iterative-solve rows above cannot
// prove this on their own: a row with only two or three terms never
// accumulates enough rounding to clear the PCG forward-error bound
// (residual_rounding_bound's own slack absorbs a few ULPs either way).
// This row is built so the two accumulation orders give EXACTLY
// different, widely-separated float32 results: one term at 1.0e8 next
// to 127 terms at 1.0 each. Accumulating in double and casting once
// gives 1.0e8 + 127 = 100000127, which rounds to the float32
// 100000128.0f. Accumulating in float32 directly rounds every
// intermediate sum back down near 1.0e8 (float32's ULP there is 8, so
// adding 1.0 one at a time is absorbed every single time) and never
// moves past 100000000.0f -- a 128.0f gap, 16 float32 ULPs apart, well
// past EXPECT_FLOAT_EQ's own 4-ULP "almost equal" tolerance (the
// original, narrower version of this test used 31 terms for a 4-ULP
// gap -- exactly AT that tolerance's own boundary, so EXPECT_FLOAT_EQ
// called it a pass either way). Compared with EXPECT_EQ, not
// EXPECT_FLOAT_EQ: both values are deterministic bit patterns, nothing
// here is "almost".
TEST(DistSparseMatrixFloat, ApplyAccumulatesEachRowProductInDoubleNotInTheElementType) {
  constexpr std::int64_t kN = 128;
  std::vector<Triplet> t;
  t.push_back({0, 0, 1.0e8});
  for (std::int64_t c = 1; c < kN; ++c) t.push_back({0, c, 1.0});
  // Every other row just needs its own structurally-present diagonal;
  // apply()'s row 0 is the only one this test reads.
  for (std::int64_t r = 1; r < kN; ++r) t.push_back({r, r, 1.0});

  auto reducer = fuse::linalg::make_serial_reducer();
  RowOwnership rows;
  rows.row_lo = {0};
  auto m = BasicDistSparseMatrix<float>::from_triplets(0, kN, kN, t, reducer, rows);
  ASSERT_TRUE(m.ok()) << m.error().message;

  // A single, non-distributed rank: make_serial_reducer() is the SAME
  // reducer small_float_matrix() below uses to build its own matrices,
  // but this row also calls apply(), so it additionally needs a real
  // exchanger -- make_serial_exchanger() (not the emulated-ranks
  // factory, which requires an EmulatedReducer), which small_float_matrix()
  // itself never needs (its own refusal checks never call apply()).
  auto exchanger = fuse::linalg::make_serial_exchanger();
  BasicDistVector<float> x(static_cast<std::size_t>(kN), exchanger, reducer);
  for (std::int64_t c = 0; c < kN; ++c) x.data()[static_cast<std::size_t>(c)] = 1.0f;
  BasicDistVector<float> y(static_cast<std::size_t>(kN), exchanger, reducer);
  ASSERT_TRUE(m.value().apply(x, y).ok());

  // Recompute row 0 by hand with apply()'s own documented rule: widen
  // every product to double, accumulate in double, cast to float once.
  double expected_double = 0.0;
  expected_double += 1.0e8 * 1.0;
  for (std::int64_t c = 1; c < kN; ++c) expected_double += 1.0 * 1.0;
  const float expected = static_cast<float>(expected_double);

  EXPECT_EQ(y.data()[0], expected)
      << "row 0 must equal 1.0e8 + 127 cast to float ONCE (100000128.0f), not a running "
         "float32 sum that absorbs every +1.0 term near that magnitude (100000000.0f)";
}

// ---------------------------------------------------------------------
// BasicJacobiPreconditioner<float>/BasicSsorPreconditioner<float> refusals,
// built from a BasicDistSparseMatrix<float> directly (the X4 "a matrix
// matching T" design, preconditioner.hpp's own top comment) -- paired with
// test/linalg/preconditioner_test.cpp's own SsorRefusals.* rows at
// T = double, so the SAME refusal is proved at both element types the
// closed list (VectorAlgebraElement) admits this pass, not only the one
// every pre-existing test already names.
// ---------------------------------------------------------------------

namespace {

/// A single-rank, local 3x3 matrix -- the refusal checks below need no
/// distribution at all, only `BasicDistSparseMatrix<float>`'s own CSR
/// construction.
fuse::linalg::BasicDistSparseMatrix<float> small_float_matrix(const std::vector<Triplet>& t) {
  auto reducer = fuse::linalg::make_serial_reducer();
  RowOwnership rows;
  rows.row_lo = {0};
  auto built = fuse::linalg::BasicDistSparseMatrix<float>::from_triplets(0, 3, 3, t, reducer, rows);
  return std::move(built.value());
}

}  // namespace

TEST(DistSparseMatrixFloat, SsorRefusesOmegaAtOrBeyondTheConvergenceBound) {
  // tridiag(-1, 2, -1): the SAME SPD test matrix
  // test/linalg/preconditioner_test.cpp's own SsorRefusals.OmegaOutOfRangeIsRefused
  // uses, here built directly as a BasicDistSparseMatrix<float>.
  const std::vector<Triplet> t = {{0, 0, 2.0}, {0, 1, -1.0}, {1, 0, -1.0}, {1, 1, 2.0},
                                  {1, 2, -1.0}, {2, 1, -1.0}, {2, 2, 2.0}};
  auto a = small_float_matrix(t);
  // The open interval's own boundary, exactly: omega = 2.0 is NOT in
  // (0, 2) and must be refused -- the one value a widened upper bound
  // (omega < 3.0, say) would wrongly admit. Checked in isolation, not
  // only as one row of a sweep, so a mutation widening this bound cannot
  // survive by this row alone being absorbed into a loop's aggregate
  // outcome.
  {
    auto prec = fuse::linalg::BasicSsorPreconditioner<float>::from_matrix(a, 2.0);
    ASSERT_FALSE(prec.ok()) << "omega = 2.0 must be refused (SOR convergence needs the OPEN "
                              "interval (0, 2))";
    EXPECT_EQ(prec.error().code, "E-LINALG-SSOR-OMEGA-RANGE");
  }
  // A value a widened-to-3.0 upper bound would ALSO wrongly admit.
  {
    auto prec = fuse::linalg::BasicSsorPreconditioner<float>::from_matrix(a, 2.5);
    ASSERT_FALSE(prec.ok()) << "omega = 2.5 must be refused";
    EXPECT_EQ(prec.error().code, "E-LINALG-SSOR-OMEGA-RANGE");
  }
  // The interior stays legal -- the refusal is the (0, 2) bound, not a
  // blanket rejection.
  {
    auto prec = fuse::linalg::BasicSsorPreconditioner<float>::from_matrix(a, 1.0);
    EXPECT_TRUE(prec.ok()) << (prec.ok() ? "" : prec.error().message);
  }
}

TEST(DistSparseMatrixFloat, SsorRefusesAZeroDiagonalEntry) {
  // Row 1 has no diagonal triplet at all -- a structurally absent entry,
  // the same fixture test/linalg/preconditioner_test.cpp's own
  // SsorRefusals.ZeroDiagonalEntryIsRefused uses.
  const std::vector<Triplet> t = {{0, 0, 2.0}, {0, 1, -1.0}, {1, 0, -1.0}, {1, 2, -1.0}, {2, 1, -1.0}, {2, 2, 2.0}};
  auto a = small_float_matrix(t);
  auto prec = fuse::linalg::BasicSsorPreconditioner<float>::from_matrix(a);
  ASSERT_FALSE(prec.ok()) << "a structurally absent diagonal entry must be refused";
  EXPECT_EQ(prec.error().code, "E-LINALG-ZERO-DIAGONAL");
}

TEST(DistSparseMatrixFloat, JacobiRefusesAZeroDiagonalEntry) {
  const std::vector<Triplet> t = {{0, 0, 2.0}, {0, 1, -1.0}, {1, 0, -1.0}, {1, 2, -1.0}, {2, 1, -1.0}, {2, 2, 2.0}};
  auto a = small_float_matrix(t);
  auto prec = fuse::linalg::BasicJacobiPreconditioner<float>::from_matrix(a);
  ASSERT_FALSE(prec.ok()) << "a structurally absent diagonal entry must be refused";
  EXPECT_EQ(prec.error().code, "E-LINALG-ZERO-DIAGONAL");
}

}  // namespace
