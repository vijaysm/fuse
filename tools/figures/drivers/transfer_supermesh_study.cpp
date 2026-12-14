// SPDX-License-Identifier: BSD-3-Clause
// Measures two things about the lowest-order conservative supermesh remap
// (fuse::build_supermesh_weights, src/backend/supermesh.cpp), using meshes
// generated at the driver's own request, through the real builder -- no
// synthetic numbers anywhere:
//
//   (1) the observed order of accuracy in 2D and 3D, on a non-matching
//       pair refined together (same method already used by the 1D and 3D
//       tests in test/backend/supermesh_test.cpp -- a separable smooth
//       field with a closed-form per-axis cell average), written to
//       transfer-supermesh-order.csv.
//   (2) the host broad-phase candidate search time with the default
//       spatial index (fuse::search::BoxIndex) against the
//       FUSE_SUPERMESH_HOST_BRUTE_FORCE nested-loop reference, over
//       increasing mesh size, written to transfer-supermesh-broadphase.csv.
//
// Built and run exactly as documented in docs/user/geometry.md and
// docs/user/meshes.md: the native backend for the 2D quad case (the serial
// backend's generated grammar has no "quad" kind), the serial backend for
// the 3D box case (matching Supermesh.ThreeDimensionalObservedOrderOnA
// NonMatchingPairIsAtLeastOne in test/backend/supermesh_test.cpp exactly).
//
// Command that produced the data in this repository:
//   fuse_driver_transfer_supermesh_study
// (built by the Release/Ninja configuration in docs/dev/build.md, run on
// one rank; see this page's own figure caption for the job record.)

#include "fuse/backend/native_backend.hpp"
#include "fuse/backend/serial_backend.hpp"
#include "fuse/backend/supermesh.hpp"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double exact_mean_1d(double a, double b) {
  constexpr double two_pi = 6.283185307179586476925287;
  return (std::cos(two_pi * a) - std::cos(two_pi * b)) / (two_pi * (b - a));
}

std::pair<double, double> cell_bounds(std::size_t idx, std::size_t n) {
  return {static_cast<double>(idx) / static_cast<double>(n),
          static_cast<double>(idx + 1) / static_cast<double>(n)};
}

double observed_order(const std::vector<double>& hs, const std::vector<double>& errs) {
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  const auto n = static_cast<double>(hs.size());
  for (std::size_t k = 0; k < hs.size(); ++k) {
    const double x = std::log(hs[k]), y = std::log(errs[k]);
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

// ---------------------------------------------------------------------
// 2D order study: native backend "generated:quad:NxM", a separable field
// (product of the same closed-form 1D sine average used by the existing
// 1D and 3D tests), ratio 5/3 (deliberately non-integer).
// ---------------------------------------------------------------------
struct OrderRow {
  int dim;
  std::size_t ns, nt;
  double h, l2;
};

std::vector<OrderRow> order_study_2d() {
  std::vector<OrderRow> rows;
  for (const std::size_t ns : {9u, 18u, 36u, 72u}) {
    const std::size_t nt = ns * 5 / 3;
    fuse::native::NativeMeshBackend backend(0, 1);
    if (!backend.load({.name = "s", .source = "generated:quad:" + std::to_string(ns) + "x" + std::to_string(ns)}).ok()) continue;
    if (!backend.load({.name = "t", .source = "generated:quad:" + std::to_string(nt) + "x" + std::to_string(nt)}).ok()) continue;
    const auto* src = backend.view(backend.mesh_id("s").value()).value();
    const auto* tgt = backend.view(backend.mesh_id("t").value()).value();
    const auto r = fuse::build_supermesh_weights(*src, *tgt, 2);
    if (!r.ok()) { std::fprintf(stderr, "2D build failed: %s\n", r.error().message.c_str()); continue; }
    const fuse::RemapWeights& w = r.value();

    std::vector<double> f(w.n_cols, 0.0);
    for (std::size_t i = 0; i < w.n_cols; ++i) {
      const std::size_t sx = i % ns, sy = i / ns;
      const auto [x0, x1] = cell_bounds(sx, ns);
      const auto [y0, y1] = cell_bounds(sy, ns);
      f[i] = exact_mean_1d(x0, x1) * exact_mean_1d(y0, y1);
    }
    std::vector<double> g(w.n_rows, 0.0);
    for (std::size_t k = 0; k < w.val.size(); ++k) g[w.row[k]] += w.val[k] * f[w.col[k]];

    double l2 = 0.0;
    for (std::size_t j = 0; j < w.n_rows; ++j) {
      const std::size_t tx = j % nt, ty = j / nt;
      const auto [x0, x1] = cell_bounds(tx, nt);
      const auto [y0, y1] = cell_bounds(ty, nt);
      const double want = exact_mean_1d(x0, x1) * exact_mean_1d(y0, y1);
      const double e = g[j] - want;
      l2 += e * e * tgt->measure(2, j);
    }
    rows.push_back({2, ns, nt, 1.0 / static_cast<double>(ns), std::sqrt(l2)});
  }
  return rows;
}

// ---------------------------------------------------------------------
// 3D order study: identical to
// Supermesh.ThreeDimensionalObservedOrderOnANonMatchingPairIsAtLeastOne
// (test/backend/supermesh_test.cpp), reproduced here so the driver owns
// its own copy of the data it plots rather than parsing ctest output.
// ---------------------------------------------------------------------
std::vector<OrderRow> order_study_3d() {
  std::vector<OrderRow> rows;
  for (const std::size_t ns : {3u, 6u, 9u, 12u}) {
    const std::size_t nt = ns * 5 / 3;
    fuse::SerialMeshBackend backend;
    const std::string ssrc = "generated:box:" + std::to_string(ns) + "x" + std::to_string(ns) + "x" + std::to_string(ns);
    const std::string stgt = "generated:box:" + std::to_string(nt) + "x" + std::to_string(nt) + "x" + std::to_string(nt);
    if (!backend.load({.name = "s", .source = ssrc}).ok()) continue;
    if (!backend.load({.name = "t", .source = stgt}).ok()) continue;
    const auto* src = backend.view(backend.mesh_id("s").value()).value();
    const auto* tgt = backend.view(backend.mesh_id("t").value()).value();
    const auto r = fuse::build_supermesh_weights(*src, *tgt, 3);
    if (!r.ok()) { std::fprintf(stderr, "3D build failed: %s\n", r.error().message.c_str()); continue; }
    const fuse::RemapWeights& w = r.value();

    std::vector<double> f(w.n_cols, 0.0);
    for (std::size_t i = 0; i < w.n_cols; ++i) {
      const std::size_t si[3] = {i % ns, (i / ns) % ns, i / (ns * ns)};
      const auto [x0, x1] = cell_bounds(si[0], ns);
      const auto [y0, y1] = cell_bounds(si[1], ns);
      const auto [z0, z1] = cell_bounds(si[2], ns);
      f[i] = exact_mean_1d(x0, x1) * exact_mean_1d(y0, y1) * exact_mean_1d(z0, z1);
    }
    std::vector<double> g(w.n_rows, 0.0);
    for (std::size_t k = 0; k < w.val.size(); ++k) g[w.row[k]] += w.val[k] * f[w.col[k]];

    double l2 = 0.0;
    for (std::size_t j = 0; j < w.n_rows; ++j) {
      const std::size_t tj[3] = {j % nt, (j / nt) % nt, j / (nt * nt)};
      const auto [x0, x1] = cell_bounds(tj[0], nt);
      const auto [y0, y1] = cell_bounds(tj[1], nt);
      const auto [z0, z1] = cell_bounds(tj[2], nt);
      const double want = exact_mean_1d(x0, x1) * exact_mean_1d(y0, y1) * exact_mean_1d(z0, z1);
      const double e = g[j] - want;
      l2 += e * e * tgt->measure(3, j);
    }
    rows.push_back({3, ns, nt, 1.0 / static_cast<double>(ns), std::sqrt(l2)});
  }
  return rows;
}

// ---------------------------------------------------------------------
// Broad-phase timing: the same pairs, built once with the default
// (indexed) host candidate search and once with
// FUSE_SUPERMESH_HOST_BRUTE_FORCE=1 forcing the O(n_t * n_s) nested-loop
// reference (src/backend/supermesh.cpp's own host_brute_force_forced()).
// ---------------------------------------------------------------------
struct TimingRow {
  int dim;
  std::size_t ns, nt;
  double indexed_ms;
  double brute_ms;  // NaN when not measured (skipped: too slow to be worth the wait)
};

double time_build_ms(const fuse::MeshView& src, const fuse::MeshView& tgt, int dim) {
  const auto t0 = Clock::now();
  const auto r = fuse::build_supermesh_weights(src, tgt, dim);
  const auto t1 = Clock::now();
  if (!r.ok()) { std::fprintf(stderr, "timing build failed: %s\n", r.error().message.c_str()); return -1.0; }
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<TimingRow> broadphase_timing() {
  std::vector<TimingRow> rows;

  // 2D, native quad meshes, ratio 5/3.
  const std::vector<std::size_t> ns2d = {10, 20, 40, 80, 160};
  const std::size_t brute_cutoff_2d = 80;  // brute force measured up to and including this ns
  for (const std::size_t ns : ns2d) {
    const std::size_t nt = ns * 5 / 3;
    fuse::native::NativeMeshBackend backend(0, 1);
    if (!backend.load({.name = "s", .source = "generated:quad:" + std::to_string(ns) + "x" + std::to_string(ns)}).ok()) continue;
    if (!backend.load({.name = "t", .source = "generated:quad:" + std::to_string(nt) + "x" + std::to_string(nt)}).ok()) continue;
    const auto* src = backend.view(backend.mesh_id("s").value()).value();
    const auto* tgt = backend.view(backend.mesh_id("t").value()).value();

    unsetenv("FUSE_SUPERMESH_HOST_BRUTE_FORCE");
    const double indexed = time_build_ms(*src, *tgt, 2);

    double brute = std::nan("");
    if (ns <= brute_cutoff_2d) {
      setenv("FUSE_SUPERMESH_HOST_BRUTE_FORCE", "1", 1);
      brute = time_build_ms(*src, *tgt, 2);
      unsetenv("FUSE_SUPERMESH_HOST_BRUTE_FORCE");
    }
    rows.push_back({2, ns, nt, indexed, brute});
    std::fprintf(stderr, "[2D timing] ns=%zu nt=%zu indexed=%.2fms brute=%.2fms\n", ns, nt, indexed, brute);
  }

  // 3D, serial box meshes, ratio 5/3 (same pairs as the order study).
  const std::vector<std::size_t> ns3d = {3, 6, 9, 12};
  for (const std::size_t ns : ns3d) {
    const std::size_t nt = ns * 5 / 3;
    fuse::SerialMeshBackend backend;
    const std::string ssrc = "generated:box:" + std::to_string(ns) + "x" + std::to_string(ns) + "x" + std::to_string(ns);
    const std::string stgt = "generated:box:" + std::to_string(nt) + "x" + std::to_string(nt) + "x" + std::to_string(nt);
    if (!backend.load({.name = "s", .source = ssrc}).ok()) continue;
    if (!backend.load({.name = "t", .source = stgt}).ok()) continue;
    const auto* src = backend.view(backend.mesh_id("s").value()).value();
    const auto* tgt = backend.view(backend.mesh_id("t").value()).value();

    unsetenv("FUSE_SUPERMESH_HOST_BRUTE_FORCE");
    const double indexed = time_build_ms(*src, *tgt, 3);

    setenv("FUSE_SUPERMESH_HOST_BRUTE_FORCE", "1", 1);
    const double brute = time_build_ms(*src, *tgt, 3);
    unsetenv("FUSE_SUPERMESH_HOST_BRUTE_FORCE");

    rows.push_back({3, ns, nt, indexed, brute});
    std::fprintf(stderr, "[3D timing] ns=%zu nt=%zu indexed=%.2fms brute=%.2fms\n", ns, nt, indexed, brute);
  }

  return rows;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);

  std::vector<OrderRow> order_rows = order_study_2d();
  {
    const auto rows3d = order_study_3d();
    order_rows.insert(order_rows.end(), rows3d.begin(), rows3d.end());
  }

  {
    std::ofstream out("transfer-supermesh-order.csv");
    out << "dim,ns,nt,h,l2_error\n";
    for (const auto& r : order_rows) {
      out << r.dim << "," << r.ns << "," << r.nt << "," << r.h << "," << r.l2 << "\n";
    }
  }
  for (const int dim : {2, 3}) {
    std::vector<double> hs, errs;
    for (const auto& r : order_rows) {
      if (r.dim == dim) { hs.push_back(r.h); errs.push_back(r.l2); }
    }
    if (hs.size() >= 2) {
      std::printf("[ order %dD ] observed %.4f   finest L2 %.6e\n", dim, observed_order(hs, errs), errs.back());
    }
  }

  const auto timing_rows = broadphase_timing();
  {
    std::ofstream out("transfer-supermesh-broadphase.csv");
    out << "dim,ns,nt,indexed_ms,brute_ms\n";
    for (const auto& r : timing_rows) {
      out << r.dim << "," << r.ns << "," << r.nt << "," << r.indexed_ms << ",";
      if (std::isnan(r.brute_ms)) out << ""; else out << r.brute_ms;
      out << "\n";
    }
  }

  std::printf("wrote transfer-supermesh-order.csv (%zu rows) and transfer-supermesh-broadphase.csv (%zu rows)\n",
              order_rows.size(), timing_rows.size());
  return 0;
}
