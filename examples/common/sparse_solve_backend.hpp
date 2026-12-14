// SPDX-License-Identifier: BSD-3-Clause
#pragma once
/// \file sparse_solve_backend.hpp
/// One sparse direct LU solver for the examples, with the same five calls
/// `Eigen::SparseLU` exposes -- `analyzePattern`, `factorize`, `compute`,
/// `solve`, `info` -- so `StokesSolver`'s `CnStepLuCache::lu` and
/// `MonolithicGrayScott`'s `jac_solver_` can hold one with no other call-site
/// change.
///
/// Two builds of the same class:
///
/// * `FUSE_HAVE_CUSPARSE == 0` (the default, `cmake -DFUSE_ENABLE_CUSPARSE=OFF`):
///   a one-member wrapper around `Eigen::SparseLU<Eigen::SparseMatrix<double>>`.
///   Every call forwards to the same Eigen method the call sites used to call
///   directly, on the same object type, so results are bit for bit what they
///   were before the swap (`test/verification/sparse_solve_backend_test.cpp`
///   checks exactly that against a bare `Eigen::SparseLU`).
///
/// * `FUSE_HAVE_CUSPARSE == 1` (`-DFUSE_ENABLE_CUSPARSE=ON`, needs a CUDA
///   Kokkos): the numeric factorisation runs in cusolverRf on the device;
///   the two triangular solves run on the HOST (GitHub issue #13 -- see
///   "Why the solve moved to the host" below). cusolverRf is NVIDIA's
///   *re*-factorisation API -- it takes a first LU (with its pivoting
///   permutations) computed elsewhere and then, for any later matrix with
///   the same pattern, redoes only the numeric factorisation on the GPU,
///   reusing the pivot sequence. That is precisely the shape of both call
///   sites: one pattern, repeated `factorize()` with new values. The seed LU
///   comes from cusolverSp's host LU (`cusolverSp_LOWLEVEL_PREVIEW.h`), run
///   once per pattern, after an AMD fill-reducing symmetric permutation
///   computed with Eigen's own `AMDOrdering` (cusolverSp's host LU does no
///   reordering of its own; on a 2D grid Jacobian that would mean banded
///   fill). Results are NOT bitwise Eigen's -- different pivot sequence,
///   different ordering -- the example tests' own tolerances are the
///   acceptance bound for THAT comparison; but two runs of this class on the
///   SAME input are bitwise identical to each other (see below), which is
///   the property GitHub issue #13 asks for and Eigen's own path already
///   has.
///
/// ### Why the solve moved to the host (GitHub issue #13)
///
/// `cusolverRfSolve`'s parallel triangular solve is not run-to-run bitwise
/// reproducible when embedded in a full coupled run: two runs of one
/// flag-on binary agreed through period 71 of the 480-period FSI energy
/// test and then differed by about 1.4e-12 relative, enough to push a
/// marginally stable coupling over the edge (11 of 15 runs stalled in the
/// IQN-ILS region at period 140). Ruled out before this fix: uninitialised
/// reads, code layout, and the host path itself (Eigen's own path is
/// bitwise reproducible over all 480 periods). What remained was the device
/// SOLVE kernel's own block/warp scheduling, which a GPU is free to vary
/// run to run for a parallel reduction/solve, unlike a single-threaded host
/// loop over a fixed CSR, which performs the SAME operations in the SAME
/// order on every call by construction. The refactorisation itself
/// (`cusolverRfResetValues`/`cusolverRfRefactor`) stays on the device --
/// nothing in the issue's own measurements implicates it, and it is the
/// numerically dominant cost at these sizes -- only the two triangular
/// solves (the primary solve and the iterative-refinement correction below)
/// move to the host, via `cusolverRfExtractSplitFactorsHost`'s L/U factors
/// and a hand-written forward/backward CSR substitution
/// (`forward_solve_lower`/`backward_solve_upper`). The permutation algebra
/// (`P`, `Q` from `cusolverSpDcsrluExtractHost`, the same arrays already fed
/// to `cusolverRfSetupHost`) follows cuSOLVER's own documented relation
/// `P A Q^T = L U`: solving `A x = f` is `c = P f` (gather), `L y = c`
/// (forward), `U w = y` (backward), `x = Q^T w` i.e. `x[Q[i]] = w[i]`
/// (scatter). A WRONG permutation direction would not degrade accuracy
/// gracefully -- it would produce an O(1) relative residual against
/// `A x = b` -- so `sparse_solve_backend_test.cpp`'s existing
/// roundoff-residual checks (a nonsymmetric convection-diffusion operator, a
/// zero-diagonal-block saddle point, the real 196- and 900-unknown Stokes
/// systems) are the regression guard on this permutation algebra, not merely
/// on the determinism it was added for. Cost: one extra host<->host copy of
/// L's and U's nonzeros per `factorize()` call (the sizes this header's own
/// callers build -- 128 to a few thousand unknowns -- make this negligible
/// next to the refactorisation kernel launch it replaces nothing of).
///
/// Honest expectation for the matrices the examples actually build (a
/// 128-unknown Gray-Scott Jacobian at `kN = 8`; a few-thousand-unknown Stokes
/// saddle point): each cusolverRf call is a handful of kernel launches plus
/// two host<->device copies, which costs more than Eigen's whole host
/// factorisation at these sizes. The device path is here to be measured, not
/// assumed faster; `docs/dev/runner-device-dispatch.md` carries the numbers.

#include <Eigen/OrderingMethods>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#include <string_view>

#include "fuse/base/config.hpp"

#if FUSE_HAVE_CUSPARSE
#include <cuda_runtime.h>
#include <cusolverRf.h>
#include <cusolverSp.h>
#include <cusolverSp_LOWLEVEL_PREVIEW.h>
#include <cusparse.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#endif

namespace fuse_examples {

#if !FUSE_HAVE_CUSPARSE

class SparseLuBackend {
 public:
  using Matrix = Eigen::SparseMatrix<double>;

  [[nodiscard]] static constexpr std::string_view name() noexcept { return "Eigen::SparseLU"; }

  void analyzePattern(const Matrix& A) { lu_.analyzePattern(A); }
  void factorize(const Matrix& A) { lu_.factorize(A); }
  void compute(const Matrix& A) { lu_.compute(A); }
  [[nodiscard]] Eigen::VectorXd solve(const Eigen::VectorXd& b) const { return lu_.solve(b); }
  [[nodiscard]] Eigen::ComputationInfo info() const { return lu_.info(); }

 private:
  Eigen::SparseLU<Matrix> lu_;
};

#else  // FUSE_HAVE_CUSPARSE

class SparseLuBackend {
 public:
  using Matrix = Eigen::SparseMatrix<double>;

  [[nodiscard]] static constexpr std::string_view name() noexcept { return "cusolverRf"; }

  SparseLuBackend() = default;
  SparseLuBackend(const SparseLuBackend&) = delete;
  SparseLuBackend& operator=(const SparseLuBackend&) = delete;
  ~SparseLuBackend() { release_all(); }

  /// Fixes the pattern: the AMD permutation and the permuted CSR structure.
  /// Any cusolverRf state from a previous pattern is discarded.
  void analyzePattern(const Matrix& A) {
    release_rf();
    n_ = static_cast<int>(A.rows());
    if (A.rows() != A.cols() || n_ == 0) {
      pattern_ok_ = false;
      info_ = Eigen::InvalidInput;
      return;
    }
    Eigen::AMDOrdering<int> ordering;
    ordering(A, perm_);  // symmetrises the pattern itself (A + A^T)
    permute_to_csr(A);
    row_.assign(csr_.outerIndexPtr(), csr_.outerIndexPtr() + n_ + 1);
    col_.assign(csr_.innerIndexPtr(), csr_.innerIndexPtr() + csr_.nonZeros());
    pattern_ok_ = true;
    info_ = Eigen::InvalidInput;  // no numeric factors yet
  }

  /// Numeric factorisation of A on the pattern fixed by analyzePattern().
  /// First call per pattern: cusolverSp host LU -> cusolverRf setup; later
  /// calls: cusolverRfResetValues + cusolverRfRefactor on the device, THEN
  /// (GitHub issue #13) `cusolverRfExtractSplitFactorsHost` pulls this
  /// refactorisation's L/U nonzero VALUES back to the host, where `solve()`
  /// below does the two triangular solves deterministically -- see this
  /// header's own top comment, "Why the solve moved to the host".
  void factorize(const Matrix& A) {
    if (!pattern_ok_ || A.rows() != n_ || A.cols() != n_) {
      info_ = Eigen::InvalidInput;
      return;
    }
    permute_to_csr(A);
    if (!same_pattern()) {
      // The caller changed the structure under us (explicit zeros pruned
      // differently, say): the only safe thing is a fresh seed.
      release_rf();
      row_.assign(csr_.outerIndexPtr(), csr_.outerIndexPtr() + n_ + 1);
      col_.assign(csr_.innerIndexPtr(), csr_.innerIndexPtr() + csr_.nonZeros());
    }
    if (!rf_ok_ && !seed_from_host_lu()) return;  // info_ already set
    const int nnz = static_cast<int>(csr_.nonZeros());
    cuda_check(cudaMemcpy(d_val_, csr_.valuePtr(), sizeof(double) * nnz, cudaMemcpyHostToDevice),
               "cudaMemcpy(values)");
    cusolverStatus_t st = cusolverRfResetValues(n_, nnz, d_row_, d_col_, d_val_, d_P_, d_Q_, rf_);
    if (st != CUSOLVER_STATUS_SUCCESS) { numeric_failure(st, "cusolverRfResetValues"); return; }
    st = cusolverRfRefactor(rf_);
    if (st != CUSOLVER_STATUS_SUCCESS) { numeric_failure(st, "cusolverRfRefactor"); return; }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(refactor)");
    if (!extract_split_factors()) return;  // info_ already set
    info_ = Eigen::Success;
  }

  /// Pulls THIS refactorisation's L and U nonzero values (and pattern) back
  /// to the host, in the SAME format `cusolverRfSetMatrixFormat` fixed at
  /// seed time (`l_diag_stored_`) -- cusolverRf's own documented contract
  /// for `cusolverRfExtractSplitFactorsHost`. The returned pointers are
  /// cusolverRf's own internal host buffers (valid until the next
  /// `cusolverRfRefactor`/`cusolverRfDestroy`); copied here into this
  /// object's own vectors rather than freed or retained past this call.
  [[nodiscard]] bool extract_split_factors() {
    int nnzL = 0, nnzU = 0;
    int* rowL_p = nullptr; int* colL_p = nullptr; double* valL_p = nullptr;
    int* rowU_p = nullptr; int* colU_p = nullptr; double* valU_p = nullptr;
    const cusolverStatus_t st = cusolverRfExtractSplitFactorsHost(
        rf_, &nnzL, &rowL_p, &colL_p, &valL_p, &nnzU, &rowU_p, &colU_p, &valU_p);
    if (st != CUSOLVER_STATUS_SUCCESS) {
      numeric_failure(st, "cusolverRfExtractSplitFactorsHost");
      return false;
    }
    row_L_.assign(rowL_p, rowL_p + n_ + 1);
    col_L_.assign(colL_p, colL_p + nnzL);
    val_L_.assign(valL_p, valL_p + nnzL);
    row_U_.assign(rowU_p, rowU_p + n_ + 1);
    col_U_.assign(colU_p, colU_p + nnzU);
    val_U_.assign(valU_p, valU_p + nnzU);
    return true;
  }

  void compute(const Matrix& A) {
    analyzePattern(A);
    if (pattern_ok_) factorize(A);
  }

  /// x = A^{-1} b. Requires a successful factorize(); otherwise returns a
  /// zero vector and leaves info() reporting the earlier failure.
  ///
  /// GitHub issue #13: both triangular solves below (`rf_triangular_solve`)
  /// run on the HOST against the L/U factors `factorize()` extracted, not on
  /// the device `cusolverRfSolve` the previous version of this file called
  /// -- a single-threaded loop over a fixed CSR performs the same
  /// operations in the same order every call, which a GPU solve kernel's
  /// own block/warp scheduling is not obligated to (see this header's top
  /// comment). The REFACTORISATION stays on the device; only the solves
  /// moved.
  [[nodiscard]] Eigen::VectorXd solve(const Eigen::VectorXd& b) const {
    if (info_ != Eigen::Success || !rf_ok_ || b.size() != n_) {
      if (info_ == Eigen::Success) info_ = Eigen::InvalidInput;
      return Eigen::VectorXd::Zero(n_);
    }
    // B = P A P^T with B y = P b, x = P^T y.
    const Eigen::VectorXd pb = perm_ * b;
    const Eigen::VectorXd y = rf_triangular_solve(pb);
    // One step of iterative refinement: r = Pb - B y in extended precision,
    // dy = B^{-1} r (the same host triangular solve), y += dy. Why: the raw
    // cusolverRf-factored solve is backward-stable to ~5e-16 on the Stokes
    // saddle points, same as Eigen, but its FORWARD error is a different
    // kappa*eps-sized number than Eigen's (the two solutions differed by up
    // to 1e-8 relative over 24,519 real fsi_transient solves). A fixed-point
    // coupling iteration converges through a deterministic rounding floor
    // and stalls on one that moves (fsi_transient's fluid_force criterion
    // stuck at 2.3e-9 vs 1e-9). Refinement with an extended-precision
    // residual pins the answer to the exact solution rather than to either
    // solver's rounding: on the real 196- and 900-unknown systems the result
    // is within 3.7e-17 / 1.4e-16 of a long-double reference (Eigen double:
    // 2.7e-14 / 3.4e-14), and fsi_transient passes with the flag on. Now
    // that both solves are the SAME deterministic host loop every call, the
    // "~4% of same-rhs repeats differed when other solves ran in between"
    // in-situ symptom this comment used to carry has no mechanism left to
    // reproduce it through (GitHub issue #13's own acceptance criterion).
    {
      // The residual in extended precision (x86 long double: 64-bit mantissa).
      // Computed in double it would itself carry rounding of order eps*|B||y|
      // that depends on y's jittering low bits, and kappa amplifies that back
      // to ~1e-8 -- fsi_transient passed with a double residual, the energy
      // budget and example.fsi_channel did not. Mixed-precision refinement is
      // the textbook remedy: the limit is kappa*eps_ld, four orders lower.
      Eigen::VectorXd r(n_);
      const int*    rp = csr_.outerIndexPtr();
      const int*    ci = csr_.innerIndexPtr();
      const double* va = csr_.valuePtr();
      for (int i = 0; i < n_; ++i) {
        long double acc = static_cast<long double>(pb[i]);
        for (int k = rp[i]; k < rp[i + 1]; ++k) {
          acc -= static_cast<long double>(va[k]) * static_cast<long double>(y[ci[k]]);
        }
        r[i] = static_cast<double>(acc);
      }
      const Eigen::VectorXd dy = rf_triangular_solve(r);
      return perm_.inverse() * (y + dy);
    }
  }

  [[nodiscard]] Eigen::ComputationInfo info() const { return info_; }

 private:
  using Perm = Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>;
  using Csr = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;

  void permute_to_csr(const Matrix& A) {
    const Matrix PA = perm_ * A;
    const Matrix B = PA * perm_.inverse();
    csr_ = B;  // ColMajor -> RowMajor: cusolverRf wants CSR
    csr_.makeCompressed();
  }

  [[nodiscard]] bool same_pattern() const {
    const int nnz = static_cast<int>(csr_.nonZeros());
    return static_cast<int>(col_.size()) == nnz &&
           std::equal(row_.begin(), row_.end(), csr_.outerIndexPtr()) &&
           std::equal(col_.begin(), col_.end(), csr_.innerIndexPtr());
  }

  static void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
      throw std::runtime_error(std::string("SparseLuBackend: ") + what + ": " +
                               cudaGetErrorString(e));
    }
  }
  static void solver_check(cusolverStatus_t s, const char* what) {
    if (s != CUSOLVER_STATUS_SUCCESS) {
      throw std::runtime_error(std::string("SparseLuBackend: ") + what +
                               " failed with cusolverStatus_t " + std::to_string(static_cast<int>(s)));
    }
  }
  static void sparse_check(cusparseStatus_t s, const char* what) {
    if (s != CUSPARSE_STATUS_SUCCESS) {
      throw std::runtime_error(std::string("SparseLuBackend: ") + what +
                               " failed with cusparseStatus_t " + std::to_string(static_cast<int>(s)));
    }
  }
  void numeric_failure(cusolverStatus_t s, const char* what) {
    // A zero pivot is a property of the matrix, reported through info() like
    // Eigen does; anything else is an infrastructure failure and throws.
    if (s == CUSOLVER_STATUS_ZERO_PIVOT) {
      info_ = Eigen::NumericalIssue;
      return;
    }
    solver_check(s, what);
  }

  /// One host LU of the current csr_ with cusolverSp (partial pivoting,
  /// threshold 1.0), then hand L, U, P, Q to a fresh cusolverRf handle and
  /// upload the pattern. Returns false (with info_ set) on a zero pivot.
  bool seed_from_host_lu() {
    // A previous seed may have thrown (an infrastructure failure past
    // cusolverRfCreate or mid-way through the cudaMallocs) and left rf_ and
    // some d_* non-null with rf_ok_ false. A caller that catches and retries
    // on the same object would otherwise leak them; release first. On the
    // normal path everything here is already null and this is a no-op.
    release_rf();
    const int n = n_;
    const int nnz = static_cast<int>(csr_.nonZeros());
    if (sp_ == nullptr) solver_check(cusolverSpCreate(&sp_), "cusolverSpCreate");
    if (descr_ == nullptr) {
      sparse_check(cusparseCreateMatDescr(&descr_), "cusparseCreateMatDescr");
      cusparseSetMatType(descr_, CUSPARSE_MATRIX_TYPE_GENERAL);
      cusparseSetMatIndexBase(descr_, CUSPARSE_INDEX_BASE_ZERO);
    }

    csrluInfoHost_t lu_info = nullptr;
    solver_check(cusolverSpCreateCsrluInfoHost(&lu_info), "cusolverSpCreateCsrluInfoHost");
    struct InfoGuard {
      csrluInfoHost_t h;
      ~InfoGuard() { if (h) cusolverSpDestroyCsrluInfoHost(h); }
    } info_guard{lu_info};

    solver_check(cusolverSpXcsrluAnalysisHost(sp_, n, nnz, descr_, row_.data(), col_.data(), lu_info),
                 "cusolverSpXcsrluAnalysisHost");
    std::size_t internal_bytes = 0, workspace_bytes = 0;
    solver_check(cusolverSpDcsrluBufferInfoHost(sp_, n, nnz, descr_, csr_.valuePtr(), row_.data(),
                                                col_.data(), lu_info, &internal_bytes, &workspace_bytes),
                 "cusolverSpDcsrluBufferInfoHost");
    std::vector<char> workspace(std::max<std::size_t>(workspace_bytes, 1));
    solver_check(cusolverSpDcsrluFactorHost(sp_, n, nnz, descr_, csr_.valuePtr(), row_.data(),
                                            col_.data(), lu_info, /*pivot_threshold=*/1.0,
                                            workspace.data()),
                 "cusolverSpDcsrluFactorHost");
    int singular_at = -1;
    const cusolverStatus_t zp = cusolverSpDcsrluZeroPivotHost(sp_, lu_info, /*tol=*/0.0, &singular_at);
    if (zp == CUSOLVER_STATUS_ZERO_PIVOT || singular_at >= 0) {
      info_ = Eigen::NumericalIssue;
      return false;
    }
    solver_check(zp, "cusolverSpDcsrluZeroPivotHost");

    int nnzL = 0, nnzU = 0;
    solver_check(cusolverSpXcsrluNnzHost(sp_, &nnzL, &nnzU, lu_info), "cusolverSpXcsrluNnzHost");
    std::vector<int> P(n), Q(n), rowL(n + 1), colL(nnzL), rowU(n + 1), colU(nnzU);
    std::vector<double> valL(nnzL), valU(nnzU);
    solver_check(cusolverSpDcsrluExtractHost(sp_, P.data(), Q.data(),
                                             descr_, valL.data(), rowL.data(), colL.data(),
                                             descr_, valU.data(), rowU.data(), colU.data(),
                                             lu_info, workspace.data()),
                 "cusolverSpDcsrluExtractHost");

    // Does the extracted L carry its unit diagonal explicitly? Decide from the
    // data rather than from documentation, and from every row rather than
    // the first: cusolverRf takes ONE diagonal convention for the whole
    // factor, so an L that stored its diagonal in some rows and not others
    // could not be described to it at all and is refused here rather than
    // silently misread as either convention.
    int rows_with_diag = 0;
    for (int i = 0; i < n; ++i) {
      for (int k = rowL[i]; k < rowL[i + 1]; ++k) {
        if (colL[k] == i) { ++rows_with_diag; break; }
      }
    }
    if (rows_with_diag != 0 && rows_with_diag != n) {
      throw std::runtime_error("SparseLuBackend: cusolverSp's L factor stores its unit diagonal in " +
                               std::to_string(rows_with_diag) + " of " + std::to_string(n) +
                               " rows; cusolverRf needs one convention for the whole factor");
    }
    l_diag_stored_ = rows_with_diag == n;

    solver_check(cusolverRfCreate(&rf_), "cusolverRfCreate");
    solver_check(cusolverRfSetMatrixFormat(rf_, CUSOLVERRF_MATRIX_FORMAT_CSR,
                                           l_diag_stored_ ? CUSOLVERRF_UNIT_DIAGONAL_STORED_L
                                                          : CUSOLVERRF_UNIT_DIAGONAL_ASSUMED_L),
                 "cusolverRfSetMatrixFormat");
    // Values are not const in cusolverRf's signature; it reads them only.
    std::vector<double> valA(csr_.valuePtr(), csr_.valuePtr() + nnz);
    solver_check(cusolverRfSetupHost(n, nnz, row_.data(), col_.data(), valA.data(),
                                     nnzL, rowL.data(), colL.data(), valL.data(),
                                     nnzU, rowU.data(), colU.data(), valU.data(),
                                     P.data(), Q.data(), rf_),
                 "cusolverRfSetupHost");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(setup)");
    solver_check(cusolverRfAnalyze(rf_), "cusolverRfAnalyze");

    cuda_check(cudaMalloc(&d_row_, sizeof(int) * (n + 1)), "cudaMalloc(row)");
    cuda_check(cudaMalloc(&d_col_, sizeof(int) * std::max(nnz, 1)), "cudaMalloc(col)");
    cuda_check(cudaMalloc(&d_val_, sizeof(double) * std::max(nnz, 1)), "cudaMalloc(val)");
    cuda_check(cudaMalloc(&d_P_, sizeof(int) * n), "cudaMalloc(P)");
    cuda_check(cudaMalloc(&d_Q_, sizeof(int) * n), "cudaMalloc(Q)");
    cuda_check(cudaMemcpy(d_row_, row_.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice), "cudaMemcpy(row)");
    cuda_check(cudaMemcpy(d_col_, col_.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice), "cudaMemcpy(col)");
    cuda_check(cudaMemcpy(d_P_, P.data(), sizeof(int) * n, cudaMemcpyHostToDevice), "cudaMemcpy(P)");
    cuda_check(cudaMemcpy(d_Q_, Q.data(), sizeof(int) * n, cudaMemcpyHostToDevice), "cudaMemcpy(Q)");
    // P_/Q_ (GitHub issue #13): the SAME permutation arrays just uploaded to
    // the device for cusolverRfSetupHost, kept on the host too for
    // rf_triangular_solve()'s own gather/scatter -- fixed for the lifetime
    // of this pattern, exactly like d_P_/d_Q_ are.
    P_ = std::move(P);
    Q_ = std::move(Q);
    rf_ok_ = true;
    return true;
  }

  /// Port of cuSOLVER's documented `P A Q^T = L U` relation to a host
  /// solve of `A x = f` (the un-permuted-by-FUSE's-own-AMD-`perm_` system,
  /// i.e. `csr_`/`B`'s own coordinates -- `solve()` above applies `perm_`
  /// before and after): `c = P f` (gather), `L y = c` (forward), `U w = y`
  /// (backward), `x[Q[i]] = w[i]` (scatter). A wrong gather/scatter
  /// direction would not degrade accuracy gracefully -- it would produce an
  /// O(1) relative residual against A x = b -- so `sparse_solve_backend_test.cpp`'s
  /// existing roundoff-residual checks (`SolvesANonsymmetricSystemToRoundoff`,
  /// `SolvesASaddlePointSystemWithAZeroDiagonalBlock`, the real-Stokes forward-error
  /// rows) are already the regression guard on this permutation algebra, not
  /// merely on its determinism, on every build with `FUSE_ENABLE_CUSPARSE=ON`.
  [[nodiscard]] Eigen::VectorXd rf_triangular_solve(const Eigen::VectorXd& f) const {
    Eigen::VectorXd c(n_);
    for (int i = 0; i < n_; ++i) c[i] = f[P_[static_cast<std::size_t>(i)]];
    forward_solve_lower(n_, row_L_, col_L_, val_L_, l_diag_stored_, c);  // c now holds y
    backward_solve_upper(n_, row_U_, col_U_, val_U_, c);                 // c now holds w
    Eigen::VectorXd x(n_);
    for (int i = 0; i < n_; ++i) x[Q_[static_cast<std::size_t>(i)]] = c[i];
    return x;
  }

  /// Forward substitution against a (unit, if `diag_stored` is false) lower
  /// triangular CSR: solves `L x = x` in place. A single pass, row by row,
  /// increasing `i` -- the SAME order on every call, independent of any GPU
  /// kernel's thread/block scheduling (GitHub issue #13's own determinism
  /// requirement). Correct regardless of each row's own internal nonzero
  /// order: every `j < i` referenced was already finalised by this loop's
  /// own monotonic `i`, whichever order a row stores its entries in.
  static void forward_solve_lower(int n, const std::vector<int>& row,
                                  const std::vector<int>& col,
                                  const std::vector<double>& val, bool diag_stored,
                                  Eigen::VectorXd& x) {
    for (int i = 0; i < n; ++i) {
      double acc = x[i];
      double diag = 1.0;
      for (int k = row[i]; k < row[i + 1]; ++k) {
        const int j = col[k];
        if (j < i) {
          acc -= val[k] * x[j];
        } else if (j == i && diag_stored) {
          diag = val[k];
        }
      }
      x[i] = acc / diag;
    }
  }

  /// Backward substitution against an upper triangular CSR (U always
  /// stores its own diagonal -- cusolverRf's factored-form convention):
  /// solves `U x = x` in place, row by row, DECREASING `i`.
  static void backward_solve_upper(int n, const std::vector<int>& row,
                                   const std::vector<int>& col,
                                   const std::vector<double>& val, Eigen::VectorXd& x) {
    for (int i = n - 1; i >= 0; --i) {
      double acc = x[i];
      double diag = 0.0;
      for (int k = row[i]; k < row[i + 1]; ++k) {
        const int j = col[k];
        if (j > i) {
          acc -= val[k] * x[j];
        } else if (j == i) {
          diag = val[k];
        }
      }
      x[i] = acc / diag;
    }
  }

  void release_rf() {
    if (rf_) { cusolverRfDestroy(rf_); rf_ = nullptr; }
    for (void** p : {reinterpret_cast<void**>(&d_row_), reinterpret_cast<void**>(&d_col_),
                     reinterpret_cast<void**>(&d_val_), reinterpret_cast<void**>(&d_P_),
                     reinterpret_cast<void**>(&d_Q_)}) {
      if (*p) { cudaFree(*p); *p = nullptr; }
    }
    P_.clear();
    Q_.clear();
    row_L_.clear(); col_L_.clear(); val_L_.clear();
    row_U_.clear(); col_U_.clear(); val_U_.clear();
    rf_ok_ = false;
  }
  void release_all() {
    release_rf();
    if (descr_) { cusparseDestroyMatDescr(descr_); descr_ = nullptr; }
    if (sp_) { cusolverSpDestroy(sp_); sp_ = nullptr; }
  }

  int n_ = 0;
  bool pattern_ok_ = false;
  bool rf_ok_ = false;
  bool l_diag_stored_ = false;
  mutable Eigen::ComputationInfo info_ = Eigen::InvalidInput;

  Perm perm_;                 // B = perm_ * A * perm_^T
  Csr csr_;                   // B in CSR, values refreshed per factorize()
  std::vector<int> row_, col_;  // B's pattern as seeded into cusolverRf
  std::vector<int> P_, Q_;      // cuSOLVER's P A Q^T = L U permutation arrays

  // L/U factors (GitHub issue #13): re-extracted from the device after
  // every factorize()'s cusolverRfRefactor, read by rf_triangular_solve()
  // on the host.
  std::vector<int> row_L_, col_L_;
  std::vector<double> val_L_;
  std::vector<int> row_U_, col_U_;
  std::vector<double> val_U_;

  cusolverSpHandle_t sp_ = nullptr;
  cusparseMatDescr_t descr_ = nullptr;
  cusolverRfHandle_t rf_ = nullptr;
  int* d_row_ = nullptr;
  int* d_col_ = nullptr;
  double* d_val_ = nullptr;
  int* d_P_ = nullptr;
  int* d_Q_ = nullptr;
};

#endif  // FUSE_HAVE_CUSPARSE

}  // namespace fuse_examples
