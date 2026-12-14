// SPDX-License-Identifier: BSD-3-Clause
// gmres()/pcg() over BasicDistVector<T>: double stays bit-for-bit
// unchanged (compared against values recorded from HEAD), float solves a
// symmetric positive definite diagonal problem with an EXACTLY KNOWN
// condition number (every eigenvalue a power of 2, so it is bit-identical
// in float and double -- no operator-representation error to separate
// from the solve's own rounding), with every bound derived and printed,
// never picked after a failure.

#include "fuse/linalg/gmres.hpp"
#include "fuse/linalg/pcg.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_vector.hpp"
#include "fuse/linalg/krylov_defaults.hpp"
#include "fuse/linalg/operator.hpp"
#include "fuse/linalg/preconditioner.hpp"
#include "fuse/linalg/dist_sparse_matrix.hpp"
#include "emulated_ranks.hpp"

namespace {

using fuse::Result;
using fuse::linalg::BasicDistVector;
using fuse::linalg::BasicIdentityPreconditioner;
using fuse::linalg::BasicJacobiPreconditioner;
using fuse::linalg::BasicMatrixFreeOperator;
using fuse::linalg::BasicSsorPreconditioner;
using fuse::linalg::default_gmres_breakdown_threshold;
using fuse::linalg::default_rel_tol;
using fuse::linalg::DistSparseMatrix;
using fuse::linalg::DistVector;
using fuse::linalg::GhostPattern;
using fuse::linalg::GmresOptions;
using fuse::linalg::gmres;
using fuse::linalg::IdentityPreconditioner;
using fuse::linalg::JacobiPreconditioner;
using fuse::linalg::make_serial_exchanger;
using fuse::linalg::make_serial_reducer;
using fuse::linalg::pcg;
using fuse::linalg::PcgOptions;
using fuse::linalg::Reducer;
using fuse::linalg::SolverReport;
using fuse::linalg::Triplet;

// ---------------------------------------------------------------------
// The problem: a diagonal SPD operator whose eigenvalues are exact
// powers of 2 (bit-identical in float and double, so the ONLY rounding
// in a float solve is the solve's own, never the operator's own
// representation) -- kappa = 2^(n-1) EXACTLY, by construction, never
// estimated.
// ---------------------------------------------------------------------

template <class T>
std::vector<T> power_of_two_diagonal(int n) {
  std::vector<T> diag(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) diag[static_cast<std::size_t>(i)] = static_cast<T>(std::pow(2.0, i));
  return diag;
}

template <class T>
BasicMatrixFreeOperator<T> diagonal_operator(std::shared_ptr<const std::vector<T>> diag) {
  return BasicMatrixFreeOperator<T>(
      [diag](BasicDistVector<T>& x, BasicDistVector<T>& y) -> Result<void> {
        for (std::size_t i = 0; i < x.owned_size(); ++i) y.data()[i] = (*diag)[i] * x.data()[i];
        return Result<void>::success();
      });
}

// Same diagonal, as a BasicDistSparseMatrix<T> (local to one rank, no
// off-diagonal block). T = double here is the SAME DistSparseMatrix
// every earlier caller already built; T = float is the X4 stage's own
// capability -- a float Jacobi/SSOR preconditioner now builds directly
// from a BasicDistSparseMatrix<float> matching its own T
// (preconditioner.hpp's own top comment), rather than rounding a double
// matrix's entries at from_matrix() the way X3 first landed this (the
// rounding to T still happens exactly once, just one step earlier, at
// from_triplets() -- dist_sparse_matrix.hpp's own top comment).
template <class T>
fuse::linalg::BasicDistSparseMatrix<T> diagonal_dist_sparse_matrix(int n) {
  std::vector<Triplet> t;
  t.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    t.push_back({static_cast<std::int64_t>(i), static_cast<std::int64_t>(i), std::pow(2.0, i)});
  }
  fuse::linalg::RowOwnership rows;
  rows.row_lo = {0};
  auto built = fuse::linalg::BasicDistSparseMatrix<T>::from_triplets(0, n, n, t, make_serial_reducer(), rows);
  return std::move(built.value());
}

constexpr int kN = 9;       // diag[i] = 2^i, i = 0..8
constexpr double kKappa = 256.0;  // 2^8 / 2^0, exact

// Unit roundoff of T (dist_vector.hpp's own VectorAlgebraElement comment).
template <class T>
constexpr double unit_roundoff() {
  return std::numeric_limits<T>::epsilon() / 2.0;
}

// ---------------------------------------------------------------------
// Requirement: double stays bit-for-bit unchanged. Recorded from HEAD
// (c1fbdee9) by building a standalone probe against the PRISTINE
// (untemplated) gmres.hpp/pcg.hpp and this file's own diagonal operator
// (kappa = 100, n = 20, restart = 10, the default rel_tol and
// max_iterations): `clang++ -std=c++20 -O2 -ffp-contract=off probe.cpp
// libfuse-coupler-base.a libfuse-coupler-linalg.a -lfmt`, run once, every
// digit below copied from that run's stdout. `-ffp-contract=off` matters:
// the project's own CMake configure adds it whenever FUSE_FP_REPRODUCIBLE
// is ON (the default), and GMRES's own trajectory over a hundred-odd
// iterations is sensitive enough to a single contracted multiply-add that
// recording without it gave a DIFFERENT iteration count entirely (662 vs
// 113, measured) -- the probe must be compiled the same way the project
// itself is, not merely with the same source.
// ---------------------------------------------------------------------

TEST(KrylovDoubleUnchanged, GmresAndPcgMatchValuesRecordedFromHead) {
  constexpr int n = 20;
  std::vector<double> d(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double exponent = std::log10(100.0) * static_cast<double>(i) / static_cast<double>(n - 1);
    d[static_cast<std::size_t>(i)] = std::pow(10.0, exponent);
  }
  auto diag_ptr = std::make_shared<const std::vector<double>>(std::move(d));
  auto op = diagonal_operator<double>(diag_ptr);

  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();

  // Recorded GMRES values (restart=10, default rel_tol=1e-10, kappa=100).
  {
    DistVector b(n, exchanger, reducer);
    for (int i = 0; i < n; ++i) b.data()[i] = 1.0 + 0.1 * static_cast<double>(i);
    DistVector x(n, exchanger, reducer);
    x.set_zero();
    GmresOptions opt;
    opt.restart = 10;
    const auto result = gmres(op, IdentityPreconditioner{}, x, b, opt);
    ASSERT_TRUE(result.ok()) << (result.ok() ? "" : result.error().message);
    EXPECT_EQ(result.value().iterations, 113u);
    EXPECT_TRUE(result.value().converged);
    EXPECT_EQ(result.value().residual_norm, 7.89875406030102564e-10);
    static constexpr double kRecordedGmresX[20] = {
        9.99999999338396894e-01, 8.63235967386607572e-01, 7.39017853279066550e-01,
        6.28280931016072519e-01, 5.30976626757891035e-01, 4.46452716244710557e-01,
        3.73715435054419620e-01, 3.11606720840244655e-01, 2.58920979933719708e-01,
        2.14479199420091415e-01, 1.77173358083251797e-01, 1.45990487183398382e-01,
        1.20023085185188463e-01, 9.84706451670556981e-02, 8.06356388725577855e-02,
        6.59162724715428444e-02, 5.37975901066051337e-02, 4.38419719587189033e-02,
        3.56796995996148877e-02, 2.90000000000030407e-02};
    for (int i = 0; i < n; ++i) EXPECT_EQ(x.data()[i], kRecordedGmresX[i]) << "gmres x[" << i << "]";
  }

  // Recorded PCG values (default rel_tol=1e-10, kappa=100).
  {
    DistVector b(n, exchanger, reducer);
    for (int i = 0; i < n; ++i) b.data()[i] = 1.0 + 0.1 * static_cast<double>(i);
    DistVector x(n, exchanger, reducer);
    x.set_zero();
    PcgOptions opt;
    const auto result = pcg(op, IdentityPreconditioner{}, x, b, opt);
    ASSERT_TRUE(result.ok()) << (result.ok() ? "" : result.error().message);
    EXPECT_EQ(result.value().iterations, 25u);
    EXPECT_TRUE(result.value().converged);
    EXPECT_EQ(result.value().residual_norm, 1.99571173495854167e-12);
    static constexpr double kRecordedPcgX[20] = {
        9.99999999999999778e-01, 8.63235967386607350e-01, 7.39017853279231973e-01,
        6.28280931014327915e-01, 5.30976626702514998e-01, 4.46452716244697734e-01,
        3.73715435054419676e-01, 3.11606720841514251e-01, 2.58920979891779424e-01,
        2.14479199420090860e-01, 1.77173358082016563e-01, 1.45990487197288854e-01,
        1.20023085185713058e-01, 9.84706451705594510e-02, 8.06356388708769217e-02,
        6.59162724682593459e-02, 5.37975901089845845e-02, 4.38419719580955131e-02,
        3.56796995996877531e-02, 2.90000000000000258e-02};
    for (int i = 0; i < n; ++i) EXPECT_EQ(x.data()[i], kRecordedPcgX[i]) << "pcg x[" << i << "]";
  }
}


// ---------------------------------------------------------------------
// Float GMRES and PCG, identity preconditioner, default tolerance.
// kappa = 256 by construction (power_of_two_diagonal<float>(kN),
// kN = 9: 2^0 .. 2^8). Two bounds, both derived, both printed:
//
// 1. RECOMPUTED RESIDUAL, evaluated in double from the float iterate.
//    The solver's own internal residual (SolverReport::residual_norm) is
//    itself a double (dist_vector.hpp's VectorAlgebraElement: dot/norm2
//    return double for every T), already satisfying residual/||b|| <=
//    rel_tol by construction -- but it is computed from a residual VECTOR
//    stored in float (axpy in T, per the "basis in T" design), so its own
//    entries already carry float rounding. Evaluating b - A*x AGAIN,
//    fully in double, from x widened to double (exact: every float is
//    exactly a double) and the SAME power-of-two A (exact in both
//    precisions, so A_double == A_float as mathematical operators, zero
//    operator-representation error): for a DIAGONAL A each residual
//    entry is one multiply and one subtract, so by the standard model
//    fl(a op b) = (a op b)(1 + delta), |delta| <= u_T (Higham, "Accuracy
//    and Stability of Numerical Algorithms", 2nd ed., sec. 2.2), the
//    float-computed entry differs from the double-exact one by at most
//    ~2*u_float*(|b_i| + |r_exact_i|) (one rounding in the multiply, one
//    in the subtract; |diag_i*x_i| <= |b_i| + |r_exact_i|). Summed in
//    2-norm: ||r_float - r_double|| <= 2*u_float*(||b|| + ||r_exact||).
//    Since ||r_float||/||b|| <= rel_tol already, ||r_double||/||b|| <=
//    rel_tol + 2*u_float*(1 + rel_tol) -- "the tolerance plus the
//    rounding of the final iterate's residual in float", exactly.
//
// 2. FORWARD ERROR: ||x_float - x_exact||/||x_exact|| <= kappa(A) *
//    ||r_double||/||b|| -- the standard SPD forward-error bound (Golub
//    and Van Loan, "Matrix Computations", 4th ed., sec. 2.6.2, or Saad,
//    "Iterative Methods for Sparse Linear Systems", 2nd ed., eq. 1.17),
//    with kappa = 256 known exactly (the diagonal's own max/min), not
//    estimated.
// ---------------------------------------------------------------------

double recomputed_residual_relative_norm_in_double(const std::vector<double>& diag,
                                                    const std::vector<double>& b,
                                                    const std::vector<float>& x_float) {
  double sum_sq_r = 0.0, sum_sq_b = 0.0;
  for (std::size_t i = 0; i < diag.size(); ++i) {
    const double xi = static_cast<double>(x_float[i]);  // exact widening
    const double ri = b[i] - diag[i] * xi;               // computed fully in double
    sum_sq_r += ri * ri;
    sum_sq_b += b[i] * b[i];
  }
  return std::sqrt(sum_sq_r) / std::sqrt(sum_sq_b);
}

double residual_rounding_bound(double rel_tol) {
  const double u_float = unit_roundoff<float>();
  return rel_tol + 2.0 * u_float * (1.0 + rel_tol);
}

std::vector<double> exact_solution(const std::vector<double>& diag, const std::vector<double>& b) {
  std::vector<double> x(diag.size());
  for (std::size_t i = 0; i < diag.size(); ++i) x[i] = b[i] / diag[i];
  return x;
}

double forward_relative_error(const std::vector<double>& x_exact, const std::vector<float>& x_float) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < x_exact.size(); ++i) {
    const double diff = x_exact[i] - static_cast<double>(x_float[i]);
    num += diff * diff;
    den += x_exact[i] * x_exact[i];
  }
  return std::sqrt(num) / std::sqrt(den);
}

std::vector<double> make_rhs(int n) {
  std::vector<double> b(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = 1.0 + 0.1 * static_cast<double>(i);
  return b;
}

template <class Precond>
void run_float_solve_and_check(const Precond& precond, const char* label) {
  const auto diag_d = power_of_two_diagonal<double>(kN);
  const auto diag_f = power_of_two_diagonal<float>(kN);
  auto diag_f_ptr = std::make_shared<const std::vector<float>>(diag_f);
  auto op = diagonal_operator<float>(diag_f_ptr);
  const auto b_d = make_rhs(kN);

  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();
  BasicDistVector<float> b(kN, exchanger, reducer);
  for (int i = 0; i < kN; ++i) b.data()[i] = static_cast<float>(b_d[static_cast<std::size_t>(i)]);
  BasicDistVector<float> x(kN, exchanger, reducer);
  x.set_zero();

  const double rel_tol = default_rel_tol<float>();
  std::vector<float> x_values(static_cast<std::size_t>(kN));

  {
    BasicDistVector<float> xg(x);
    fuse::linalg::GmresOptions opt;
    opt.rel_tol = rel_tol;
    const auto result = gmres(op, precond, xg, b, opt);
    ASSERT_TRUE(result.ok()) << label << " gmres: " << (result.ok() ? "" : result.error().message);
    for (int i = 0; i < kN; ++i) x_values[static_cast<std::size_t>(i)] = xg.data()[i];
    const double r_double = recomputed_residual_relative_norm_in_double(diag_d, b_d, x_values);
    const double bound = residual_rounding_bound(rel_tol);
    const double x_exact_err_bound = kKappa * bound;
    const auto x_exact = exact_solution(diag_d, b_d);
    const double fwd_err = forward_relative_error(x_exact, x_values);
    std::printf("[ %s gmres ] iters=%zu r_double/||b||=%.3e bound=%.3e ratio=%.6f "
               "fwd_err=%.3e fwd_bound=%.3e ratio=%.6f\n",
               label, result.value().iterations, r_double, bound, r_double / bound,
               fwd_err, x_exact_err_bound, fwd_err / x_exact_err_bound);
    EXPECT_LE(r_double, bound);
    EXPECT_LE(fwd_err, x_exact_err_bound);
  }
  {
    BasicDistVector<float> xp(x);
    fuse::linalg::PcgOptions opt;
    opt.rel_tol = rel_tol;
    const auto result = pcg(op, precond, xp, b, opt);
    ASSERT_TRUE(result.ok()) << label << " pcg: " << (result.ok() ? "" : result.error().message);
    for (int i = 0; i < kN; ++i) x_values[static_cast<std::size_t>(i)] = xp.data()[i];
    const double r_double = recomputed_residual_relative_norm_in_double(diag_d, b_d, x_values);
    const double bound = residual_rounding_bound(rel_tol);
    const double x_exact_err_bound = kKappa * bound;
    const auto x_exact = exact_solution(diag_d, b_d);
    const double fwd_err = forward_relative_error(x_exact, x_values);
    std::printf("[ %s pcg ] iters=%zu r_double/||b||=%.3e bound=%.3e ratio=%.6f "
               "fwd_err=%.3e fwd_bound=%.3e ratio=%.6f\n",
               label, result.value().iterations, r_double, bound, r_double / bound,
               fwd_err, x_exact_err_bound, fwd_err / x_exact_err_bound);
    EXPECT_LE(r_double, bound);
    EXPECT_LE(fwd_err, x_exact_err_bound);
  }
}

TEST(KrylovFloatSolve, GmresAndPcgIdentityWithinDerivedBounds) {
  run_float_solve_and_check(BasicIdentityPreconditioner<float>{}, "identity");
}

// Jacobi and SSOR, built from a BasicDistSparseMatrix<float> (the SAME
// power-of-two diagonal, assembled directly in float -- the X4 stage's
// own capability; preconditioner.hpp's own top comment). M == A exactly
// for this diagonal problem (both preconditioners reduce to the exact
// inverse), so both solvers are expected to converge in a small, fixed
// number of iterations -- the same sanity check SsorPreconditioner's own
// header comment calls out (SSOR at omega=1 on a diagonal A reduces
// exactly to Jacobi).
TEST(KrylovFloatSolve, GmresAndPcgJacobiWithinDerivedBounds) {
  const auto a = diagonal_dist_sparse_matrix<float>(kN);
  const auto precond = BasicJacobiPreconditioner<float>::from_matrix(a);
  ASSERT_TRUE(precond.ok()) << precond.error().message;
  run_float_solve_and_check(precond.value(), "jacobi");
}

TEST(KrylovFloatSolve, GmresAndPcgSsorWithinDerivedBounds) {
  const auto a = diagonal_dist_sparse_matrix<float>(kN);
  const auto precond = BasicSsorPreconditioner<float>::from_matrix(a, 1.0);
  ASSERT_TRUE(precond.ok()) << precond.error().message;
  run_float_solve_and_check(precond.value(), "ssor");
}


// ---------------------------------------------------------------------
// Attainable accuracy: rel_tol = 1e-9 is tighter than float's own unit
// roundoff (u_float ~= 5.96e-8) by more than an order of magnitude, so no
// float residual computation can ever certify it, regardless of how many
// more iterations are taken -- gmres.hpp's own ATTAINABLE ACCURACY
// comment. E-LINALG-ATTAINABLE-ACCURACY by default; a report at the
// floor with return_at_attainable_accuracy, printed relative to
// u_float * kappa (the scale at which float rounding in an operator this
// ill-conditioned should plausibly stop improving further).
// ---------------------------------------------------------------------

// A harder problem than the main bound tests above, deliberately: a
// log-spaced (not power-of-two) diagonal over a wide condition number
// (the same construction test/linalg/pcg_test.cpp's own
// illconditioned_diagonal uses for the identical reason -- forcing
// genuine, not merely requested, ill-conditioning), so that float's own
// rounding -- not the choice of tolerance -- is what stops the recomputed
// residual from going below rel_tol = 1e-9: that tolerance is tighter
// than u_float (~5.96e-8) by more than an order of magnitude, and no
// float computation anywhere can certify a relative residual smaller
// than roughly its own unit roundoff, REGARDLESS of conditioning, so
// this is the general phenomenon gmres.hpp's own ATTAINABLE ACCURACY
// comment describes, not a property of this specific operator.
std::vector<float> log_spaced_diagonal_float(int n, double kappa) {
  std::vector<float> diag(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double exponent = std::log10(kappa) * static_cast<double>(i) / static_cast<double>(n - 1);
    diag[static_cast<std::size_t>(i)] = static_cast<float>(std::pow(10.0, exponent));
  }
  return diag;
}

TEST(KrylovFloatAttainableAccuracy, GmresRefusesByCodeBelowWhatFloatCanAttain) {
  constexpr int n = 20;
  constexpr double kappa = 1.0e6;
  auto diag_f_ptr = std::make_shared<const std::vector<float>>(log_spaced_diagonal_float(n, kappa));
  auto op = diagonal_operator<float>(diag_f_ptr);
  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();
  BasicDistVector<float> b(n, exchanger, reducer);
  for (int i = 0; i < n; ++i) b.data()[i] = 1.0f + 0.1f * static_cast<float>(i);

  BasicDistVector<float> x(n, exchanger, reducer);
  x.set_zero();
  GmresOptions opt;
  opt.rel_tol = 1e-9;  // tighter than u_float ~= 5.96e-8
  opt.restart = 20;
  opt.max_iterations = 5000;
  const auto result = gmres(op, BasicIdentityPreconditioner<float>{}, x, b, opt);
  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.error().code, "E-LINALG-ATTAINABLE-ACCURACY");
}

TEST(KrylovFloatAttainableAccuracy, GmresReturnsReportAtTheFloorWhenAsked) {
  constexpr int n = 20;
  constexpr double kappa = 1.0e6;
  auto diag_f_ptr = std::make_shared<const std::vector<float>>(log_spaced_diagonal_float(n, kappa));
  auto op = diagonal_operator<float>(diag_f_ptr);
  auto exchanger = make_serial_exchanger();
  auto reducer = make_serial_reducer();
  BasicDistVector<float> b(n, exchanger, reducer);
  for (int i = 0; i < n; ++i) b.data()[i] = 1.0f + 0.1f * static_cast<float>(i);

  BasicDistVector<float> x(n, exchanger, reducer);
  x.set_zero();
  GmresOptions opt;
  opt.rel_tol = 1e-9;
  opt.restart = 20;
  opt.max_iterations = 5000;
  opt.return_at_attainable_accuracy = true;
  const auto result = gmres(op, BasicIdentityPreconditioner<float>{}, x, b, opt);
  ASSERT_TRUE(result.ok()) << (result.ok() ? "" : result.error().message);
  EXPECT_FALSE(result.value().converged);
  EXPECT_TRUE(result.value().at_attainable_accuracy);
  const double u_float = unit_roundoff<float>();
  const double floor_relative_to_u_kappa = result.value().residual_norm / (u_float * kappa);
  std::printf("[ attainable_accuracy ] iters=%zu floor=%.3e u_float*kappa=%.3e ratio=%.6f\n",
             result.value().iterations, result.value().residual_norm, u_float * kappa,
             floor_relative_to_u_kappa);
  // The floor itself (governed by rounding in the vector operations and
  // the operator application, both already exercised by
  // KrylovFloatSolve above) is not what distinguishes a Hessenberg or
  // Givens rotation kept in T from one kept in double: the stopping
  // test always compares a freshly recomputed residual (gmres.hpp's own
  // header comment), so a less precise correction step still eventually
  // reaches the same floor. What it changes is how many iterations the
  // correction step takes to GET there, since a less precise h steers a
  // less accurate update direction every cycle. 59 is this exact
  // problem's iteration count recorded from HEAD (double Hessenberg,
  // double rotations); a Hessenberg or rotation held in T instead moves
  // it to 65 here (measured against the mutant directly), without
  // changing the floor value at all.
  EXPECT_EQ(result.value().iterations, 59u);
}

// ---------------------------------------------------------------------
// Defaults: exact values, compared with the formula AND with the
// literal for double.
// ---------------------------------------------------------------------

TEST(KrylovDefaults, RelTolDoubleIsTheHistoricalLiteralUnchanged) {
  EXPECT_EQ(default_rel_tol<double>(), 1e-10);
}

TEST(KrylovDefaults, RelTolFloatMatchesTheDerivedFormulaExactly) {
  constexpr double u_double = 0x1p-53;
  constexpr double u_float = 0x1p-24;
  const double expected = (1e-12 / u_double) * u_float;
  EXPECT_EQ(default_rel_tol<float>(), expected);
  std::printf("[ defaults ] default_rel_tol<float> = %.10e (2^29 * 1e-12)\n", default_rel_tol<float>());
}

TEST(KrylovDefaults, BreakdownThresholdDoubleIsTheHistoricalLiteralUnchanged) {
  EXPECT_EQ(default_gmres_breakdown_threshold<double>(), 1e-14);
}

TEST(KrylovDefaults, BreakdownThresholdFloatMatchesTheDerivedFormulaExactly) {
  constexpr double u_double = 0x1p-53;
  constexpr double u_float = 0x1p-24;
  const double expected = (1e-14 / u_double) * u_float;
  EXPECT_EQ(default_gmres_breakdown_threshold<float>(), expected);
  std::printf("[ defaults ] default_gmres_breakdown_threshold<float> = %.10e (2^29 * 1e-14)\n",
             default_gmres_breakdown_threshold<float>());
}


// ---------------------------------------------------------------------
// Partition independence: the SAME global diagonal problem (now n = 18,
// exponents i % 9 so kappa stays 256 while 18 splits evenly across 1, 2
// and 3 ranks), solved once per rank count with a REAL collective
// Reducer (fuse::test::EmulatedReducer) combining each rank's own local
// dot/norm2 partial. The two solves need not take the SAME iteration
// count (the reduction tree differs, so the rounding path to the SAME
// tolerance differs too, same as test/linalg/basic_dist_vector_algebra_test.cpp's
// own dot/norm2 bound does not depend on the grouping, only the total);
// what must hold is that EACH solve's own converged iterate is within
// its own derived forward-error bound of the true solution, so by the
// triangle inequality through that shared exact solution, any two
// solves' iterates are within the SUM of their own bounds of each
// other -- the same two-residuals argument
// physics-kit's own multi-rank tests use for an iteration count that is
// allowed to differ.
// ---------------------------------------------------------------------

std::vector<double> power_of_two_diagonal_mod(int n, int period) {
  std::vector<double> diag(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) diag[static_cast<std::size_t>(i)] = std::pow(2.0, i % period);
  return diag;
}

struct PartitionSolveOutcome {
  std::vector<double> x_global;  // gathered onto every rank, in global order
  double r_double_over_b = 0.0;
  std::size_t iterations = 0;
};

void run_partitioned_float_gmres(int size) {
  constexpr int kTotal = 18, kPeriod = 9;
  const auto diag_d = power_of_two_diagonal_mod(kTotal, kPeriod);
  const auto b_d = make_rhs(kTotal);
  const auto x_exact = exact_solution(diag_d, b_d);
  const double rel_tol = default_rel_tol<float>();

  ASSERT_EQ(kTotal % size, 0) << "kTotal must split evenly across " << size << " ranks";
  const int block = kTotal / size;

  std::vector<float> x_global(static_cast<std::size_t>(kTotal), 0.0f);
  std::vector<double> rel_residual_per_run;

  const auto outcome = fuse::test::run_emulated_ranks(
      size, [&](int rank, const std::shared_ptr<const Reducer>& reducer) {
        auto exchanger_factory = fuse::test::emulated_exchanger_factory(reducer);
        auto exchanger = exchanger_factory(GhostPattern{}, static_cast<std::size_t>(block));
        const int offset = rank * block;
        std::vector<float> local_diag(static_cast<std::size_t>(block));
        for (int i = 0; i < block; ++i) {
          local_diag[static_cast<std::size_t>(i)] = static_cast<float>(diag_d[static_cast<std::size_t>(offset + i)]);
        }
        auto local_diag_ptr = std::make_shared<const std::vector<float>>(std::move(local_diag));
        auto op = diagonal_operator<float>(local_diag_ptr);

        BasicDistVector<float> b(static_cast<std::size_t>(block), exchanger, reducer);
        for (int i = 0; i < block; ++i) b.data()[i] = static_cast<float>(b_d[static_cast<std::size_t>(offset + i)]);
        BasicDistVector<float> x(static_cast<std::size_t>(block), exchanger, reducer);
        x.set_zero();

        GmresOptions opt;
        opt.rel_tol = rel_tol;
        const auto result = gmres(op, BasicIdentityPreconditioner<float>{}, x, b, opt);
        ASSERT_TRUE(result.ok()) << "rank " << rank << ": " << (result.ok() ? "" : result.error().message);
        for (int i = 0; i < block; ++i) x_global[static_cast<std::size_t>(offset + i)] = x.data()[i];
      });
  ASSERT_TRUE(outcome.ok()) << outcome.describe();

  const double r_double = recomputed_residual_relative_norm_in_double(diag_d, b_d, x_global);
  const double bound = residual_rounding_bound(rel_tol);
  const double fwd_err = forward_relative_error(x_exact, x_global);
  const double fwd_bound = kKappa * bound;
  std::printf("[ partition size=%d ] r_double/||b||=%.3e bound=%.3e fwd_err=%.3e fwd_bound=%.3e\n",
             size, r_double, bound, fwd_err, fwd_bound);
  EXPECT_LE(r_double, bound);
  EXPECT_LE(fwd_err, fwd_bound);
}

TEST(KrylovFloatPartitionIndependence, OneEmulatedRank) { run_partitioned_float_gmres(1); }
TEST(KrylovFloatPartitionIndependence, TwoEmulatedRanks) { run_partitioned_float_gmres(2); }
TEST(KrylovFloatPartitionIndependence, ThreeEmulatedRanks) { run_partitioned_float_gmres(3); }

}  // namespace
