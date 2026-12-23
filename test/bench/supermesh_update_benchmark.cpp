// SPDX-License-Identifier: BSD-3-Clause
// SupermeshUpdater against a full build_supermesh_weights, end to end.
//
// Each timed update is the whole call on a new MeshView: lifting the changed
// mesh, finding which cells changed, clipping, copying the entries kept and
// the audit. The full build it is compared with runs on the same two views,
// and the two maps are compared byte for byte after every step, so a time is
// only printed for a map that is the full build's. Prints one CSV row per
// case, each time the median of --repeat runs.
//
//   fuse_bench_supermesh_update [--n2 200] [--n3 16] [--repeat 5]

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "fuse/backend/native_mesh.hpp"
#include "fuse/backend/supermesh.hpp"
#include "fuse/backend/supermesh_update.hpp"

namespace {

using View = std::unique_ptr<fuse::native::NativeMeshView>;
using Move = std::function<void(std::array<double, 3>&)>;

template <class T>
[[nodiscard]] T value_or_exit(fuse::Result<T> r) {
  if (!r.ok()) {
    std::fprintf(stderr, "%s: %s\n", r.error().code.c_str(), r.error().message.c_str());
    std::exit(1);
  }
  return std::move(r).value();
}

/// An n^dim grid on the unit box with jittered interior vertices, `move`
/// applied to each of them.
[[nodiscard]] View grid(int dim, std::size_t n, double phase, const Move& move) {
  const std::size_t m = n + 1;
  const std::size_t nk = dim == 3 ? m : 1;
  const double h = 1.0 / static_cast<double>(n);
  fuse::native::NativeMeshBuilder b(dim);
  for (std::size_t k = 0; k < nk; ++k) {
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t i = 0; i < m; ++i) {
        std::array<double, 3> p{h * static_cast<double>(i), h * static_cast<double>(j),
                                dim == 3 ? h * static_cast<double>(k) : 0.0};
        const auto inside = [&](std::size_t q) { return q > 0 && q < n; };
        if (inside(i) && inside(j) && (dim == 2 || inside(k))) {
          const double a = phase + static_cast<double>(i + 3 * j + 7 * k);
          p[0] += 0.15 * h * std::sin(2.1 * a);
          p[1] += 0.15 * h * std::cos(3.7 * a);
          if (dim == 3) p[2] += 0.15 * h * std::sin(5.3 * a);
          move(p);
        }
        (void)b.add_vertex(static_cast<std::int64_t>(i + m * (j + m * k)), p[0], p[1], p[2], 0,
                           true);
      }
    }
  }
  for (std::size_t k = 0; k < (dim == 3 ? n : 1); ++k) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t i = 0; i < n; ++i) {
        const auto v = [&](std::size_t di, std::size_t dj, std::size_t dk) {
          return static_cast<int>((i + di) + m * ((j + dj) + m * (k + dk)));
        };
        std::vector<int> corners{v(0, 0, 0), v(1, 0, 0), v(1, 1, 0), v(0, 1, 0)};
        if (dim == 3) {
          for (const int q : {v(0, 0, 1), v(1, 0, 1), v(1, 1, 1), v(0, 1, 1)}) corners.push_back(q);
        }
        (void)b.add_cell(dim == 2 ? fuse::native::CellType::Quad : fuse::native::CellType::Hex,
                         corners, static_cast<std::int64_t>(i + n * (j + n * k)), 0, true);
      }
    }
  }
  return value_or_exit(fuse::native::NativeMeshView::create_from_host(value_or_exit(b.build()), 0));
}

[[nodiscard]] bool same_bytes(const fuse::RemapWeights& a, const fuse::RemapWeights& b) {
  return a.n_rows == b.n_rows && a.n_cols == b.n_cols && a.row == b.row && a.col == b.col &&
         a.val.size() == b.val.size() &&
         std::memcmp(a.val.data(), b.val.data(), a.val.size() * sizeof(double)) == 0;
}

template <class F>
[[nodiscard]] double ms(F&& f) {
  const auto t0 = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

[[nodiscard]] double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void run_case(int dim, std::size_t n_src, bool target, double radius, int repeat) {
  const std::size_t n_tgt = n_src * 5 / 3;
  const std::size_t n_moving = target ? n_tgt : n_src;
  const double step = 0.1 / static_cast<double>(n_moving);
  // Step `s` displaces the vertices within `radius` of the box's centre by a
  // tenth of a cell in a direction that turns with `s`.
  const auto moved = [&](int s) -> Move {
    return [=](std::array<double, 3>& p) {
      const double r2 = (p[0] - 0.5) * (p[0] - 0.5) + (p[1] - 0.5) * (p[1] - 0.5) +
                        (dim == 3 ? (p[2] - 0.5) * (p[2] - 0.5) : 0.0);
      if (s == 0 || r2 > radius * radius) return;
      p[0] += step * std::cos(1.3 * s);
      p[1] += step * std::sin(1.3 * s);
    };
  };
  const auto still = [](std::array<double, 3>&) {};
  const View fixed = target ? grid(dim, n_src, 0.3, still) : grid(dim, n_tgt, 1.1, still);
  const auto moving = [&](int s) {
    return target ? grid(dim, n_tgt, 1.1, moved(s)) : grid(dim, n_src, 0.3, moved(s));
  };
  const View start = moving(0);
  fuse::SupermeshUpdater u =
      value_or_exit(target ? fuse::SupermeshUpdater::build(*fixed, *start, dim)
                           : fuse::SupermeshUpdater::build(*start, *fixed, dim));
  std::vector<double> t_update, t_full;
  fuse::SupermeshUpdateStats stats;
  // Step 1 is not timed: update_source builds the target's index on first use.
  for (int s = 1; s <= repeat + 1; ++s) {
    const View now = moving(s);
    const double a = ms([&] {
      stats = value_or_exit(target ? u.update_target(*now) : u.update_source(*now));
    });
    fuse::RemapWeights w;
    const double b = ms([&] {
      w = value_or_exit(target ? fuse::build_supermesh_weights(*fixed, *now, dim)
                               : fuse::build_supermesh_weights(*now, *fixed, dim));
    });
    if (!same_bytes(u.weights(), w)) {
      std::fprintf(stderr, "the updated map is not the full build's\n");
      std::exit(1);
    }
    if (s == 1) continue;
    t_update.push_back(a);
    t_full.push_back(b);
  }
  const double cells = static_cast<double>(stats.cells_rebuilt + stats.cells_kept);
  std::printf("%d,%s,%zu,%zu,%.2f,%.3f,%.3f,%.2f\n", dim, target ? "target" : "source", n_src,
              n_tgt, 100.0 * static_cast<double>(stats.cells_rebuilt) / cells, median(t_update),
              median(t_full), median(t_full) / median(t_update));
}

}  // namespace

int main(int argc, char** argv) {
  std::size_t n2 = 200, n3 = 16;
  int repeat = 5;
  for (int k = 1; k + 1 < argc; k += 2) {
    const std::string flag = argv[k];
    const int v = std::atoi(argv[k + 1]);
    if (v < 1) return 2;
    if (flag == "--n2") n2 = static_cast<std::size_t>(v);
    else if (flag == "--n3") n3 = static_cast<std::size_t>(v);
    else if (flag == "--repeat") repeat = v;
    else return 2;
  }
  const Kokkos::ScopeGuard guard(argc, argv);
  std::printf("dim,moved,ns,nt,cells_moved_pct,update_ms,full_ms,ratio\n");
  for (const int dim : {2, 3}) {
    for (const bool target : {true, false}) {
      for (const double radius : {dim == 2 ? 0.1 : 0.2, 0.25, 2.0}) {
        run_case(dim, dim == 2 ? n2 : n3, target, radius, repeat);
      }
    }
  }
  return 0;
}
