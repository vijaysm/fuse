// SPDX-License-Identifier: BSD-3-Clause
// SupermeshUpdater (fuse/backend/supermesh_update.hpp): after every change of
// one mesh, the updated map must be the full build's map on the two current
// meshes, byte for byte -- triplets, their order, and the audit fields. The
// reference is always a fresh build_supermesh_weights, never a stored number.

#include "fuse/backend/supermesh_update.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/backend/native_mesh.hpp"
#include "fuse/backend/supermesh.hpp"

namespace {

using View = std::unique_ptr<fuse::native::NativeMeshView>;
using Move = std::function<void(std::array<double, 3>&)>;

/// How a grid's cells are listed: `cells[c]` is the grid cell stored as local
/// cell `c`. Global ids stay those of the grid cells.
using Listing = std::vector<std::size_t>;

[[nodiscard]] Listing all_cells(int dim, std::size_t n) {
  Listing l(dim == 2 ? n * n : n * n * n);
  std::iota(l.begin(), l.end(), std::size_t{0});
  return l;
}

/// An n^dim grid of quadrilaterals or hexahedra on the unit box, interior
/// vertices jittered by a fixed amount, so no two resolutions share a line.
/// `move` displaces vertices; a cell is changed when one of its vertices is.
[[nodiscard]] View grid(int dim, std::size_t n, double phase, const Move& move = nullptr,
                        Listing cells = {}) {
  if (cells.empty()) cells = all_cells(dim, n);
  const std::size_t m = n + 1;
  const std::size_t nk = dim == 3 ? m : 1;
  fuse::native::NativeMeshBuilder b(dim);
  for (std::size_t k = 0; k < nk; ++k) {
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t i = 0; i < m; ++i) {
        const double h = 1.0 / static_cast<double>(n);
        std::array<double, 3> p{h * static_cast<double>(i), h * static_cast<double>(j),
                                dim == 3 ? h * static_cast<double>(k) : 0.0};
        const auto inside = [&](std::size_t q) { return q > 0 && q < n; };
        if (inside(i) && inside(j) && (dim == 2 || inside(k))) {
          const double a = phase + static_cast<double>(i + 3 * j + 7 * k);
          p[0] += 0.15 * h * std::sin(2.1 * a);
          p[1] += 0.15 * h * std::cos(3.7 * a);
          if (dim == 3) p[2] += 0.15 * h * std::sin(5.3 * a);
          if (move) move(p);
        }
        (void)b.add_vertex(static_cast<std::int64_t>(i + m * (j + m * k)), p[0], p[1], p[2], 0,
                           true);
      }
    }
  }
  for (const std::size_t c : cells) {
    const std::size_t i = c % n, j = (c / n) % n, k = c / (n * n);
    const auto v = [&](std::size_t di, std::size_t dj, std::size_t dk) {
      return static_cast<int>((i + di) + m * ((j + dj) + m * (k + dk)));
    };
    std::vector<int> corners{v(0, 0, 0), v(1, 0, 0), v(1, 1, 0), v(0, 1, 0)};
    if (dim == 3) {
      for (const int q : {v(0, 0, 1), v(1, 0, 1), v(1, 1, 1), v(0, 1, 1)}) corners.push_back(q);
    }
    (void)b.add_cell(dim == 2 ? fuse::native::CellType::Quad : fuse::native::CellType::Hex,
                     corners, static_cast<std::int64_t>(c), 0, true);
  }
  auto arrays = b.build();
  EXPECT_TRUE(arrays.ok()) << (arrays.ok() ? "" : arrays.error().message);
  auto view = fuse::native::NativeMeshView::create_from_host(arrays.value(), 0);
  EXPECT_TRUE(view.ok()) << (view.ok() ? "" : view.error().message);
  return std::move(view).value();
}

/// Shifts the vertices within `r` of (cx, cy) in the plane by (dx, dy).
[[nodiscard]] Move shift_near(double cx, double cy, double r, double dx, double dy) {
  return [=](std::array<double, 3>& p) {
    if (std::hypot(p[0] - cx, p[1] - cy) < r) {
      p[0] += dx;
      p[1] += dy;
    }
  };
}

template <class T>
void expect_same_bytes(const std::vector<T>& a, const std::vector<T>& b, const char* what) {
  ASSERT_EQ(a.size(), b.size()) << what;
  EXPECT_TRUE(a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0) << what;
}

void expect_full_build(const fuse::RemapWeights& got, const fuse::MeshView& src,
                       const fuse::MeshView& tgt, int dim,
                       fuse::Conservation conservation = fuse::Conservation::None) {
  const auto full = fuse::build_supermesh_weights(src, tgt, dim, conservation);
  ASSERT_TRUE(full.ok()) << full.error().code << ": " << full.error().message;
  const fuse::RemapWeights& want = full.value();
  expect_same_bytes(got.row, want.row, "row");
  expect_same_bytes(got.col, want.col, "col");
  expect_same_bytes(got.val, want.val, "val");
  EXPECT_EQ(got.n_rows, want.n_rows);
  EXPECT_EQ(got.n_cols, want.n_cols);
  EXPECT_EQ(got.order, want.order);
  EXPECT_EQ(got.monotone, want.monotone);
  EXPECT_EQ(got.src_measure_total, want.src_measure_total);
  EXPECT_EQ(got.tgt_measure_total, want.tgt_measure_total);
  EXPECT_EQ(got.min_src_coverage, want.min_src_coverage);
  EXPECT_EQ(got.min_tgt_coverage, want.min_tgt_coverage);
  EXPECT_EQ(got.max_row_defect, want.max_row_defect);
  EXPECT_EQ(got.max_col_defect, want.max_col_defect);
  EXPECT_EQ(got.max_col_defect_native, want.max_col_defect_native);
  EXPECT_EQ(got.min_weight, want.min_weight);
}

[[nodiscard]] fuse::SupermeshUpdater updater(const fuse::MeshView& src, const fuse::MeshView& tgt,
                                             int dim,
                                             fuse::Conservation c = fuse::Conservation::None) {
  auto u = fuse::SupermeshUpdater::build(src, tgt, dim, c);
  EXPECT_TRUE(u.ok()) << (u.ok() ? "" : u.error().message);
  return std::move(u).value();
}

}  // namespace

TEST(SupermeshUpdate, BuildIsTheFullBuild) {
  for (const int dim : {2, 3}) {
    const View src = grid(dim, 9, 0.0);
    const View tgt = grid(dim, 7, 1.0);
    const fuse::SupermeshUpdater u = updater(*src, *tgt, dim);
    expect_full_build(u.weights(), *src, *tgt, dim);
  }
}

TEST(SupermeshUpdate, AMovedTargetPatchRebuildsOnlyItsRows) {
  for (const int dim : {2, 3}) {
    const std::size_t n = dim == 2 ? 20 : 8;
    const View src = grid(dim, n + 3, 0.0);
    const View tgt = grid(dim, n, 1.0);
    fuse::SupermeshUpdater u = updater(*src, *tgt, dim);
    // Several steps, each from the last: an error left behind would accumulate.
    for (int step = 1; step <= 4; ++step) {
      const View moved = grid(dim, n, 1.0, shift_near(0.4, 0.4, 0.2, 0.004 * step, -0.003 * step));
      const auto s = u.update_target(*moved);
      ASSERT_TRUE(s.ok()) << s.error().code << ": " << s.error().message;
      EXPECT_GT(s.value().cells_rebuilt, 0u);
      EXPECT_LT(s.value().cells_rebuilt, moved->cell_count() / 2);
      EXPECT_EQ(s.value().cells_rebuilt + s.value().cells_kept, moved->cell_count());
      EXPECT_EQ(s.value().entries_rebuilt + s.value().entries_kept, u.weights().nnz());
      expect_full_build(u.weights(), *src, *moved, dim);
    }
  }
}

TEST(SupermeshUpdate, AMovedSourcePatchRebuildsOnlyItsColumns) {
  for (const int dim : {2, 3}) {
    const std::size_t n = dim == 2 ? 20 : 8;
    const View src = grid(dim, n, 0.0);
    const View tgt = grid(dim, n + 3, 1.0);
    fuse::SupermeshUpdater u = updater(*src, *tgt, dim);
    for (int step = 1; step <= 4; ++step) {
      const View moved = grid(dim, n, 0.0, shift_near(0.6, 0.5, 0.2, -0.004 * step, 0.002 * step));
      const auto s = u.update_source(*moved);
      ASSERT_TRUE(s.ok()) << s.error().code << ": " << s.error().message;
      EXPECT_GT(s.value().cells_rebuilt, 0u);
      EXPECT_LT(s.value().cells_rebuilt, moved->cell_count() / 2);
      EXPECT_EQ(s.value().entries_rebuilt + s.value().entries_kept, u.weights().nnz());
      expect_full_build(u.weights(), *moved, *tgt, dim);
    }
  }
}

TEST(SupermeshUpdate, ACellMovedPastItsOldNeighboursFindsTheNewOnes) {
  // The source is four times finer, so a shift of 0.35 target cells carries
  // every moved target cell past source cells it never touched. Taking the
  // previous columns as the candidate set would lose their overlaps.
  const View src = grid(2, 48, 0.0);
  const View tgt = grid(2, 12, 1.0);
  fuse::SupermeshUpdater u = updater(*src, *tgt, 2);
  const View moved = grid(2, 12, 1.0, shift_near(0.5, 0.5, 0.3, 0.35 / 12.0, 0.0));
  ASSERT_TRUE(u.update_target(*moved).ok());
  EXPECT_NEAR(u.weights().min_tgt_coverage, 1.0, 1e-12);
  expect_full_build(u.weights(), *src, *moved, 2);

  fuse::SupermeshUpdater v = updater(*tgt, *src, 2);
  ASSERT_TRUE(v.update_source(*moved).ok());
  expect_full_build(v.weights(), *moved, *src, 2);
}

TEST(SupermeshUpdate, BothMeshesInTurnAndBothConventions) {
  for (const auto c : {fuse::Conservation::Intensive, fuse::Conservation::Extensive}) {
    const View src = grid(2, 15, 0.0);
    const View tgt = grid(2, 11, 1.0);
    fuse::SupermeshUpdater u = updater(*src, *tgt, 2, c);
    const View src1 = grid(2, 15, 0.0, shift_near(0.3, 0.6, 0.25, 0.01, 0.006));
    const View tgt1 = grid(2, 11, 1.0, shift_near(0.7, 0.4, 0.25, -0.009, 0.008));
    const View tgt2 = grid(2, 11, 1.0, shift_near(0.5, 0.5, 2.0, 0.005, 0.005));
    ASSERT_TRUE(u.update_source(*src1).ok());
    expect_full_build(u.weights(), *src1, *tgt, 2, c);
    ASSERT_TRUE(u.update_target(*tgt1).ok());
    expect_full_build(u.weights(), *src1, *tgt1, 2, c);
    ASSERT_TRUE(u.update_target(*tgt2).ok());
    expect_full_build(u.weights(), *src1, *tgt2, 2, c);
    ASSERT_TRUE(u.update_source(*src).ok());
    expect_full_build(u.weights(), *src, *tgt2, 2, c);
  }
}

TEST(SupermeshUpdate, AnUnchangedMeshCopiesEverything) {
  const View src = grid(2, 10, 0.0);
  const View tgt = grid(2, 8, 1.0);
  fuse::SupermeshUpdater u = updater(*src, *tgt, 2);
  const std::size_t nnz = u.weights().nnz();
  const auto t = u.update_target(*grid(2, 8, 1.0));
  const auto s = u.update_source(*grid(2, 10, 0.0));
  ASSERT_TRUE(t.ok() && s.ok());
  EXPECT_EQ(t.value().cells_rebuilt, 0u);
  EXPECT_EQ(s.value().cells_rebuilt, 0u);
  EXPECT_EQ(t.value().entries_kept, nnz);
  EXPECT_EQ(s.value().entries_kept, nnz);
  expect_full_build(u.weights(), *src, *tgt, 2);
}

TEST(SupermeshUpdate, CellsAddedRemovedAndRenumberedKeepTheirRowsAndColumns) {
  // Local numbering reversed, a block of cells gone, then back again: only
  // the cells that were absent are rebuilt, on either side.
  const std::size_t n = 12;
  Listing part;
  for (std::size_t c = n * n; c-- > 0;) {
    if (c % n >= 3 || c / n >= 4) part.push_back(c);
  }
  const std::size_t absent = n * n - part.size();
  ASSERT_EQ(absent, 12u);
  const View other = grid(2, 9, 0.5);
  const View whole = grid(2, n, 0.0);
  const View holed = grid(2, n, 0.0, nullptr, part);

  fuse::SupermeshUpdater rows = updater(*other, *whole, 2);
  auto r = rows.update_target(*holed);
  ASSERT_TRUE(r.ok()) << r.error().message;
  EXPECT_EQ(r.value().cells_rebuilt, 0u);
  expect_full_build(rows.weights(), *other, *holed, 2);
  r = rows.update_target(*whole);
  ASSERT_TRUE(r.ok());
  EXPECT_EQ(r.value().cells_rebuilt, absent);
  expect_full_build(rows.weights(), *other, *whole, 2);

  fuse::SupermeshUpdater cols = updater(*whole, *other, 2);
  r = cols.update_source(*holed);
  ASSERT_TRUE(r.ok()) << r.error().message;
  EXPECT_EQ(r.value().cells_rebuilt, 0u);
  expect_full_build(cols.weights(), *holed, *other, 2);
  r = cols.update_source(*whole);
  ASSERT_TRUE(r.ok());
  EXPECT_EQ(r.value().cells_rebuilt, absent);
  expect_full_build(cols.weights(), *whole, *other, 2);
}

TEST(SupermeshUpdate, ARefusedUpdateKeepsThePreviousMap) {
  const View src = grid(2, 6, 0.0);
  const View tgt = grid(2, 5, 1.0);
  fuse::SupermeshUpdater u = updater(*src, *tgt, 2);
  const View lifted = grid(2, 5, 1.0, [](std::array<double, 3>& p) { p[2] = 0.1; });
  const auto t = u.update_target(*lifted);
  ASSERT_FALSE(t.ok());
  EXPECT_EQ(t.error().code, "E-REMAP-NONPLANAR");
  const auto s = u.update_source(*lifted);
  ASSERT_FALSE(s.ok());
  EXPECT_EQ(s.error().code, "E-REMAP-NONPLANAR");
  expect_full_build(u.weights(), *src, *tgt, 2);
}

TEST(SupermeshUpdate, RefusesDimensionOne) {
  const View src = grid(2, 3, 0.0);
  const auto u = fuse::SupermeshUpdater::build(*src, *src, 1);
  ASSERT_FALSE(u.ok());
  EXPECT_EQ(u.error().code, "E-REMAP-DIM");
}
