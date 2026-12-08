// SPDX-License-Identifier: BSD-3-Clause
// Figure driver for docs/user/linear-algebra.md: records the relative
// residual at every iteration of pcg() and gmres() on the periodic 1-D
// Laplacian (the same row-distributed operator
// test/parallel/dist_sparse_matrix_float_mpi_test.cpp builds, but as a
// stand-alone program outside the test suite), for T = double and T =
// float, run at 1, 2 and 4 MPI ranks. No change to any library source,
// test or example: this links an already-built, installed FUSE through
// find_package(fuse-coupler), the external-consumer path
// docs/user/physics-kit.md describes.
//
// Usage: srun -n <ranks> ./solvers_gmres_pcg_driver <global_n> <out_csv>
//
// Output columns: ranks,element_type,solver,preconditioner,iteration,relative_residual

#include <Kokkos_Core.hpp>

#include "fuse/base/error.hpp"
#include "fuse/linalg/comm.hpp"
#include "fuse/linalg/dist_sparse_matrix.hpp"
#include "fuse/linalg/dist_vector.hpp"
#include "fuse/linalg/gmres.hpp"
#include "fuse/linalg/krylov_defaults.hpp"
#include "fuse/linalg/pcg.hpp"
#include "fuse/linalg/preconditioner.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <mpi.h>
#include <string>
#include <vector>

using fuse::linalg::BasicDistSparseMatrix;
using fuse::linalg::BasicDistVector;
using fuse::linalg::BasicJacobiPreconditioner;
using fuse::linalg::BasicSsorPreconditioner;
using fuse::linalg::default_rel_tol;
using fuse::linalg::GmresOptions;
using fuse::linalg::PcgOptions;
using fuse::linalg::RowOwnership;
using fuse::linalg::Triplet;

double rhs_value(std::int64_t i) { return std::sin(1.7 * static_cast<double>(i) + 0.4); }

// Periodic 5-point (1-D) Laplacian rows [row_lo, row_hi) of a global_n x
// global_n system, symmetric positive definite by diagonal dominance
// (diag 3, two off-diagonals -1): the SAME construction
// test/parallel/dist_sparse_matrix_float_mpi_test.cpp uses.
std::vector<Triplet> periodic_laplacian_rows(std::int64_t row_lo, std::int64_t row_hi, std::int64_t global_n) {
  std::vector<Triplet> t;
  for (std::int64_t r = row_lo; r < row_hi; ++r) {
    t.push_back({r, r, 3.0});
    t.push_back({r, (r - 1 + global_n) % global_n, -1.0});
    t.push_back({r, (r + 1) % global_n, -1.0});
  }
  return t;
}

template <class T>
void run_one(int rank, int size, int comm_f, std::int64_t global_n, std::int64_t row_lo, std::int64_t row_hi,
             std::ofstream& out) {
  const auto t = periodic_laplacian_rows(row_lo, row_hi, global_n);
  RowOwnership owners;
  const std::int64_t block = global_n / size;
  for (int r = 0; r < size; ++r) owners.row_lo.push_back(static_cast<std::int64_t>(r) * block);

  auto reducer = fuse::linalg::make_mpi_reducer(comm_f);
  auto m = BasicDistSparseMatrix<T>::from_triplets(row_lo, row_hi, global_n, t, reducer, owners);
  if (!m.ok()) {
    std::fprintf(stderr, "rank %d: from_triplets failed: %s\n", rank, m.error().message.c_str());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  const auto owned_n = static_cast<std::size_t>(row_hi - row_lo);
  auto exchanger = fuse::linalg::make_mpi_exchanger(comm_f, m.value().ghost_pattern(), owned_n);

  const char* type_name = std::is_same_v<T, float> ? "float" : "double";

  // --- PCG, SSOR-preconditioned ---
  {
    BasicDistVector<T> b(owned_n, exchanger, reducer);
    for (std::size_t i = 0; i < owned_n; ++i) b.data()[i] = static_cast<T>(rhs_value(row_lo + static_cast<std::int64_t>(i)));
    BasicDistVector<T> x(owned_n, exchanger, reducer);
    x.set_zero();
    auto precond = BasicSsorPreconditioner<T>::from_matrix(m.value(), /*omega=*/1.0);
    if (!precond.ok()) {
      std::fprintf(stderr, "rank %d: SSOR from_matrix failed: %s\n", rank, precond.error().message.c_str());
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    PcgOptions opt;
    opt.rel_tol = default_rel_tol<T>();
    opt.max_iterations = 500;
    if (rank == 0) {
      opt.monitor = [&](std::size_t it, double r) {
        out << size << "," << type_name << ",pcg,ssor," << it << "," << r << "\n";
      };
    }
    auto result = fuse::linalg::pcg(m.value(), precond.value(), x, b, opt);
    if (rank == 0) {
      if (result.ok()) {
        std::printf("[rank0] pcg  ranks=%d T=%s iterations=%zu converged=%d residual=%.3e\n", size, type_name,
                    result.value().iterations, result.value().converged, result.value().residual_norm);
      } else {
        std::printf("[rank0] pcg  ranks=%d T=%s FAILED: %s\n", size, type_name, result.error().message.c_str());
      }
    }
  }

  // --- GMRES, Jacobi-preconditioned ---
  {
    BasicDistVector<T> b(owned_n, exchanger, reducer);
    for (std::size_t i = 0; i < owned_n; ++i) b.data()[i] = static_cast<T>(rhs_value(row_lo + static_cast<std::int64_t>(i)));
    BasicDistVector<T> x(owned_n, exchanger, reducer);
    x.set_zero();
    auto jac = BasicJacobiPreconditioner<T>::from_matrix(m.value());
    if (!jac.ok()) {
      std::fprintf(stderr, "rank %d: Jacobi from_matrix failed: %s\n", rank, jac.error().message.c_str());
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    GmresOptions opt;
    opt.rel_tol = default_rel_tol<T>();
    opt.restart = 30;
    opt.max_iterations = 500;
    if (rank == 0) {
      opt.monitor = [&](std::size_t it, double r) {
        out << size << "," << type_name << ",gmres,jacobi," << it << "," << r << "\n";
      };
    }
    auto result = fuse::linalg::gmres(m.value(), jac.value(), x, b, opt);
    if (rank == 0) {
      if (result.ok()) {
        std::printf("[rank0] gmres ranks=%d T=%s iterations=%zu converged=%d residual=%.3e\n", size, type_name,
                    result.value().iterations, result.value().converged, result.value().residual_norm);
      } else {
        std::printf("[rank0] gmres ranks=%d T=%s FAILED: %s\n", size, type_name, result.error().message.c_str());
      }
    }
  }
}

int main(int argc, char** argv) {
  fuse::initialize();
  Kokkos::ScopeGuard kokkos_guard(argc, argv);
  MPI_Init(&argc, &argv);

  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const int comm_f = MPI_Comm_c2f(MPI_COMM_WORLD);

  const std::int64_t global_n = (argc > 1) ? std::atoll(argv[1]) : 240;
  const std::string out_path = (argc > 2) ? argv[2] : "gmres_pcg_residuals.csv";

  if (global_n % size != 0) {
    if (rank == 0) std::fprintf(stderr, "global_n=%lld must be divisible by ranks=%d\n", (long long)global_n, size);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  const std::int64_t block = global_n / size;
  const std::int64_t row_lo = static_cast<std::int64_t>(rank) * block;
  const std::int64_t row_hi = row_lo + block;

  std::ofstream out;
  if (rank == 0) {
    out.open(out_path, std::ios::out | std::ios::trunc);
    out << "ranks,element_type,solver,preconditioner,iteration,relative_residual\n";
  }

  run_one<double>(rank, size, comm_f, global_n, row_lo, row_hi, out);
  run_one<float>(rank, size, comm_f, global_n, row_lo, row_hi, out);

  MPI_Finalize();
  return 0;
}
