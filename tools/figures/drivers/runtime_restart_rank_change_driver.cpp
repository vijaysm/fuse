// SPDX-License-Identifier: BSD-3-Clause
// tools/figures/drivers/runtime_restart_rank_change_driver.cpp
//
// Figure driver for docs/user/restart.md ("Change the rank count between write and restore"):
// measures the restart file's restore-by-global-id property directly, at several combinations of
// how many real MPI ranks wrote the point collectively and how many partitions later read it back.
//
// This is a standalone driver under tools/figures/drivers/ that links the built fuse-restart-io
// library; it is not a change to any library source, test or example. It reuses the same
// disjoint-range partition convention as test/parallel/brusselator_restart_mpi_test.cpp (the
// same chunk-and-remainder rule read_and_verify()/disjoint_range() there use), with its own
// deterministic per-id value function (a sine plus a linear term, chosen to be a visibly
// non-trivial curve in the companion figure rather than the test's plain linear one) -- a
// driver that reports the measured difference as data rather than a pass/fail assertion.
//
// Usage:
//   write mode (run under an MPI launcher with W real ranks):
//     srun -n <W> ./runtime_restart_rank_change_driver write <path> <global_n>
//   read mode (single process, no MPI launcher needed -- the restart reader resolves every row
//   by id through an ordinary, independent file open, so "reading at R ranks" is simulated here
//   by partitioning the SAME global id range R ways in one process and reading each partition
//   back, exactly mirroring what R independent reading processes would each see on their own):
//     ./runtime_restart_rank_change_driver read <path> <global_n> <write_ranks> <csv_out> [append]
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "fuse/restart_io/hdf5_restart_io.hpp"
#include "fuse/restart_io/hdf5_restart_io_mpi.hpp"

namespace {

constexpr char kFieldName[] = "driver/value";

double expected_value(std::int64_t id) {
  // A smooth, non-trivial deterministic function of the id alone, so any partition can
  // recompute "what should be here" without needing the writer's own in-memory values.
  return 100.0 + std::sin(0.037 * static_cast<double>(id)) * 25.0 + 0.5 * static_cast<double>(id);
}

std::pair<std::int64_t, std::int64_t> disjoint_range(int rank, int size,
                                                       std::int64_t global_n) {
  const std::int64_t chunk = global_n / size;
  const std::int64_t lo = static_cast<std::int64_t>(rank) * chunk;
  const std::int64_t hi = (rank == size - 1) ? global_n : lo + chunk;
  return {lo, hi};
}

int write_mode(const std::string& path, std::int64_t global_n) {
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0, size = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  fuse::restart_io::Provenance prov;
  prov.format_version = fuse::restart_io::kFormatVersion;
  prov.fuse_version = "runtime-restart-rank-change-driver";
  prov.mesh_checksum = 0;
  prov.written_by_rank_count = static_cast<std::uint32_t>(size);
  const int comm_f = MPI_Comm_c2f(comm);
  auto pw = fuse::restart_io::create_restart_point_collective(
      fuse::restart_io::FileLayout::SeparateMeshAndPoints, path, prov, comm_f);
  if (!pw.ok()) {
    if (rank == 0) std::fprintf(stderr, "write: %s: %s\n", pw.error().code.c_str(),
                                pw.error().message.c_str());
    MPI_Abort(comm, 1);
  }
  const auto [lo, hi] = disjoint_range(rank, size, global_n);
  std::vector<std::int64_t> ids;
  std::vector<double> values;
  for (std::int64_t id = lo; id < hi; ++id) {
    ids.push_back(id);
    values.push_back(expected_value(id));
  }
  auto wf = pw.value()->writer().put_field<double>(kFieldName, ids, std::span<const double>(values),
                                                    1, global_n);
  if (!wf.ok()) {
    if (rank == 0) std::fprintf(stderr, "put_field: %s: %s\n", wf.error().code.c_str(),
                                wf.error().message.c_str());
    MPI_Abort(comm, 1);
  }
  auto fin = pw.value()->finish();
  if (!fin.ok()) {
    if (rank == 0) std::fprintf(stderr, "finish: %s: %s\n", fin.error().code.c_str(),
                                fin.error().message.c_str());
    MPI_Abort(comm, 1);
  }
  if (rank == 0) std::printf("wrote %s: %lld ids collectively over %d real MPI ranks\n",
                             path.c_str(), static_cast<long long>(global_n), size);
  return 0;
}

int read_mode(const std::string& path, std::int64_t global_n, int write_ranks,
              const std::string& csv_out, bool append) {
  auto pr = fuse::restart_io::open_restart_point(fuse::restart_io::FileLayout::SeparateMeshAndPoints,
                                                  path);
  if (!pr.ok()) {
    std::fprintf(stderr, "open: %s: %s\n", pr.error().code.c_str(), pr.error().message.c_str());
    return 1;
  }
  std::ofstream out(csv_out, append ? std::ios::app : std::ios::trunc);
  if (!append) {
    out << "# runtime_restart_rank_change_driver: write collectively at write_ranks real MPI\n";
    out << "# ranks (create_restart_point_collective), restore by global id simulated at\n";
    out << "# read_ranks independent partitions of the SAME file in one process.\n";
    out << "write_ranks,read_ranks,global_n,max_abs_diff\n";
  }
  for (int read_ranks : {1, 2, 3, 4, 6, 8, 12, 16, 24}) {
    double max_abs_diff = 0.0;
    for (int r = 0; r < read_ranks; ++r) {
      const auto [lo, hi] = disjoint_range(r, read_ranks, global_n);
      std::vector<std::int64_t> ids;
      for (std::int64_t id = lo; id < hi; ++id) ids.push_back(id);
      if (ids.empty()) continue;
      std::vector<double> values(ids.size());
      auto rr = pr.value()->reader().get_field<double>(kFieldName, ids, std::span<double>(values), 1);
      if (!rr.ok()) {
        std::fprintf(stderr, "get_field at read_ranks=%d rank=%d: %s: %s\n", read_ranks, r,
                     rr.error().code.c_str(), rr.error().message.c_str());
        return 1;
      }
      for (std::size_t i = 0; i < ids.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff, std::fabs(values[i] - expected_value(ids[i])));
      }
    }
    out << write_ranks << "," << read_ranks << "," << global_n << "," << max_abs_diff << "\n";
    std::printf("write_ranks=%d read_ranks=%d max_abs_diff=%.17g\n", write_ranks, read_ranks,
               max_abs_diff);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s write <path> <global_n> | read <path> <global_n> "
                         "<write_ranks> <csv_out> [append]\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  if (mode == "write") {
    MPI_Init(&argc, &argv);
    const std::string path = argv[2];
    const std::int64_t global_n = std::atoll(argv[3]);
    const int rc = write_mode(path, global_n);
    MPI_Finalize();
    return rc;
  }
  if (mode == "read") {
    const std::string path = argv[2];
    const std::int64_t global_n = std::atoll(argv[3]);
    const int write_ranks = std::atoi(argv[4]);
    const std::string csv_out = argv[5];
    const bool append = argc > 6 && std::string(argv[6]) == "append";
    return read_mode(path, global_n, write_ranks, csv_out, append);
  }
  std::fprintf(stderr, "unknown mode '%s'\n", mode.c_str());
  return 2;
}
