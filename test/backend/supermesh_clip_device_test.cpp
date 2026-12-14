// SPDX-License-Identifier: BSD-3-Clause
// fuse::supermesh_clip::pair_measure (include/fuse/backend/supermesh_clip.hpp),
// the FUSE-owned r3d/r2d clip the host path and the device kernel share
// (GitHub issue #15). Checked against CLOSED-FORM references: every expected
// value below was cross-checked with an independent half-space-intersection +
// convex-hull-volume computation (scipy's `HalfspaceIntersection`/`ConvexHull`,
// a different algorithm from r3d's incremental edge clip) and, for the one
// non-trivial case, against a 4-million-sample Monte Carlo estimate. Each case
// runs the function on the host, then inside a one-element
// `Kokkos::parallel_for` on Kokkos::HostSpace and (on a GPU build) on the
// device; under FUSE_FP_REPRODUCIBLE the kernel results must equal the host
// result exactly.

#include "fuse/backend/supermesh_clip.hpp"
#include "fuse/base/config.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

namespace {

constexpr bool kHasDeviceBackend =
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    true;
#else
    false;
#endif

/// Flat 12-double layout (4 vertices x 3 coordinates): a rank-1 Kokkos::View
/// has the SAME default layout on every execution space, unlike a rank >= 2
/// view (whose layout differs between host and device mirrors) -- so no `create_mirror_view` dance is needed just to move one
/// pair's vertices to a device buffer for this test.
template <class Space>
double device_pair_measure(const double t[4][3], const double s[4][3], int dim) {
  using ExecSpace = typename Space::execution_space;
  Kokkos::View<double[12], Space> t_d("t_d"), s_d("s_d");
  Kokkos::View<double, Space> out_d("out_d");
  auto t_h = Kokkos::create_mirror_view(t_d);
  auto s_h = Kokkos::create_mirror_view(s_d);
  for (int v = 0; v < 4; ++v)
    for (int k = 0; k < 3; ++k) {
      t_h(v * 3 + k) = t[v][k];
      s_h(v * 3 + k) = s[v][k];
    }
  Kokkos::deep_copy(t_d, t_h);
  Kokkos::deep_copy(s_d, s_h);
  Kokkos::parallel_for(
      "supermesh_clip_device_test_pair_measure", Kokkos::RangePolicy<ExecSpace>(0, 1),
      KOKKOS_LAMBDA(const int) {
        double tv[4][3], sv[4][3];
        for (int v = 0; v < 4; ++v)
          for (int k = 0; k < 3; ++k) {
            tv[v][k] = t_d(v * 3 + k);
            sv[v][k] = s_d(v * 3 + k);
          }
        out_d() = fuse::supermesh_clip::pair_measure(tv, sv, dim);
      });
  auto out_h = Kokkos::create_mirror_view(out_d);
  Kokkos::deep_copy(out_h, out_d);
  return out_h();
}

void pad3(double dst[4][3], const double src[][3], int n) {
  for (int v = 0; v < n; ++v)
    for (int k = 0; k < 3; ++k) dst[v][k] = src[v][k];
  for (int v = n; v < 4; ++v)
    for (int k = 0; k < 3; ++k) dst[v][k] = 0.0;
}

using DeviceMemSpace = Kokkos::DefaultExecutionSpace::memory_space;

// The host call is checked against the closed form within `tol`. The same
// function run as a kernel on Kokkos::HostSpace and, on a GPU build, on the
// device must give the host's bits under FUSE_FP_REPRODUCIBLE (no
// contraction anywhere, --fmad=false under nvcc); without it, contraction may
// differ between the two compilations, so they are held to the closed form
// with the same `tol` instead.
void expect_measure(const double t[4][3], const double s[4][3], int dim, double expected,
                    double tol) {
  const double host = fuse::supermesh_clip::pair_measure(t, s, dim);
  EXPECT_NEAR(host, expected, tol);
  const double on_host_space = device_pair_measure<Kokkos::HostSpace>(t, s, dim);
#if FUSE_FP_REPRODUCIBLE
  EXPECT_EQ(on_host_space, host);
#else
  EXPECT_NEAR(on_host_space, expected, tol);
#endif
  if (kHasDeviceBackend) {
    const double on_device = device_pair_measure<DeviceMemSpace>(t, s, dim);
#if FUSE_FP_REPRODUCIBLE
    EXPECT_EQ(on_device, host);
#else
    EXPECT_NEAR(on_device, expected, tol);
#endif
  }
}

// Fills the stack below the caller with 1-bytes (a valid `true`). Called just
// before measure_on_dirty_stack(), whose frame starts at the same depth, so a
// clip flag the kernel failed to reset reads as `true` on every compiler.
[[gnu::noinline]] void dirty_stack() {
  volatile unsigned char junk[32768];
  for (unsigned i = 0; i < sizeof(junk); ++i) junk[i] = 1;
}

[[gnu::noinline]] double measure_on_dirty_stack(const double t[4][3], const double s[4][3], int dim) {
  return fuse::supermesh_clip::pair_measure(t, s, dim);
}

// --- 3D: tetrahedron-tetrahedron --------------------------------------------

TEST(SupermeshClipDevice3D, IdenticalTetGivesItsOwnVolume) {
  const double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const double expected = 1.0 / 6.0;
  expect_measure(A, A, 3, expected, 1e-13);
}

TEST(SupermeshClipDevice3D, ContainedTetGivesTheContainedVolume) {
  const double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const double B[4][3] = {{0, 0, 0}, {0.5, 0, 0}, {0, 0.5, 0}, {0, 0, 0.5}};
  const double expected = 1.0 / 48.0;  // B's own volume: (0.5^3)/6
  expect_measure(A, B, 3, expected, 1e-13);
}

TEST(SupermeshClipDevice3D, DisjointTetsGiveZero) {
  const double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const double Far[4][3] = {{10, 10, 10}, {11, 10, 10}, {10, 11, 10}, {10, 10, 11}};
  expect_measure(A, Far, 3, 0.0, 1e-13);
}

TEST(SupermeshClipDevice3D, GenuinePartialOverlapMatchesClosedForm) {
  // A shifted by (0.3, 0, 0) along x: neither contains the other, and the
  // clip loop genuinely bisects edges (unlike the contained case above,
  // where every plane test is satisfied trivially and no vertex is ever
  // inserted) -- this is the test that exercises clip_3d's edge-splitting
  // and re-linking logic. Reference: scipy HalfspaceIntersection +
  // ConvexHull.volume gives 343/6000 exactly (cross-checked against a
  // 4,000,000-sample Monte Carlo estimate, which agreed to its own ~0.1%
  // statistical precision).
  const double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const double B[4][3] = {{0.3, 0, 0}, {1.3, 0, 0}, {0.3, 1, 0}, {0.3, 0, 1}};
  const double expected = 343.0 / 6000.0;
  expect_measure(A, B, 3, expected, 1e-12);
}

// Far from the origin. Every coordinate below is exactly representable (a
// shift of 0.25 and offsets that are powers of two), so the closed form
// (1 - 0.25)^3 / 6 = 27/384 is the exact measure of the stored pair, and any
// error is the clip's own. Summing the fan volumes in absolute coordinates
// loses everything here (the earlier device port returned 0 at this offset,
// and already at 2^20); translating to the target's first vertex and summing
// about the centroid (supermesh_clip.hpp, points 1 and 2) gives it exactly.
TEST(SupermeshClipDevice3D, PairFarFromTheOriginKeepsItsAccuracy) {
  double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double B[4][3] = {{0.25, 0, 0}, {1.25, 0, 0}, {0.25, 1, 0}, {0.25, 0, 1}};
  const double shift[3] = {1073741824.0, -2147483648.0, 536870912.0};  // 2^30, -2^31, 2^29
  for (int v = 0; v < 4; ++v) {
    for (int k = 0; k < 3; ++k) {
      A[v][k] += shift[k];
      B[v][k] += shift[k];
    }
  }
  const double expected = 27.0 / 384.0;
  expect_measure(A, B, 3, expected, 4.0 * std::numeric_limits<double>::epsilon() * expected);
}

// --- 2D: triangle-triangle ---------------------------------------------

TEST(SupermeshClipDevice2D, IdenticalTriangleGivesItsOwnArea) {
  const double t2[3][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  double A[4][3];
  pad3(A, t2, 3);
  expect_measure(A, A, 2, 0.5, 1e-13);
}

TEST(SupermeshClipDevice2D, ContainedTriangleGivesTheContainedArea) {
  const double a2[3][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  const double b2[3][3] = {{0, 0, 0}, {0.5, 0, 0}, {0, 0.5, 0}};
  double A[4][3], B[4][3];
  pad3(A, a2, 3);
  pad3(B, b2, 3);
  expect_measure(A, B, 2, 0.125, 1e-13);
}

TEST(SupermeshClipDevice2D, DisjointTrianglesGiveZero) {
  const double a2[3][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  const double far2[3][3] = {{10, 10, 0}, {11, 10, 0}, {10, 11, 0}};
  double A[4][3], Far[4][3];
  pad3(A, a2, 3);
  pad3(Far, far2, 3);
  expect_measure(A, Far, 2, 0.0, 1e-13);
}

TEST(SupermeshClipDevice2D, GenuinePartialOverlapMatchesClosedForm) {
  // Same shift-by-0.3 idea as the 3D case above, and for the same reason:
  // a contained triangle never trims (every edge test is already satisfied),
  // so this is the row that exercises clip_2d's own edge-splitting.
  // Reference: scipy HalfspaceIntersection + ConvexHull.volume (2D ==
  // polygon area) gives 49/200 = 0.245 exactly.
  const double a2[3][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  const double b2[3][3] = {{0.3, 0, 0}, {1.3, 0, 0}, {0.3, 1, 0}};
  double A[4][3], B[4][3];
  pad3(A, a2, 3);
  pad3(B, b2, 3);
  const double expected = 49.0 / 200.0;
  expect_measure(A, B, 2, expected, 1e-13);
}

// The 2D twin of PairFarFromTheOriginKeepsItsAccuracy: closed form
// (1 - 0.25)^2 / 2 = 0.28125, exact for these exactly representable inputs.
// Upstream r2d (which never compiles its SHIFT_POLY block) and the earlier
// port returned 0 here.
TEST(SupermeshClipDevice2D, PairFarFromTheOriginKeepsItsAccuracy) {
  double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 0}};
  double B[4][3] = {{0.25, 0, 0}, {1.25, 0, 0}, {0.25, 1, 0}, {0, 0, 0}};
  const double shift[2] = {1073741824.0, -2147483648.0};  // 2^30, -2^31
  for (int v = 0; v < 3; ++v) {
    for (int k = 0; k < 2; ++k) {
      A[v][k] += shift[k];
      B[v][k] += shift[k];
    }
  }
  const double expected = 0.28125;
  expect_measure(A, B, 2, expected, 4.0 * std::numeric_limits<double>::epsilon() * expected);
}

// Translation invariance, bit for bit. Vertices lie on a 2^-10 grid in
// [0, 1] (from a fixed linear congruential generator, so the inputs are the
// same on every platform), and the offset is a power of two, so the shifted
// coordinates are exact and pair_measure's own translation to the target's
// first vertex recovers the unshifted problem exactly. Without that
// translation the relative change reached 8.7e-5 at this offset.
std::uint32_t lcg_next(std::uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return state >> 8;
}

void expect_translation_invariant(int dim) {
  std::uint32_t state = 12345u;
  const double shift[3] = {1073741824.0, -2147483648.0, 536870912.0};  // 2^30, -2^31, 2^29
  int checked = 0;
  for (int trial = 0; trial < 200; ++trial) {
    double t[4][3] = {}, s[4][3] = {};
    for (int v = 0; v <= dim; ++v) {
      for (int k = 0; k < dim; ++k) {
        t[v][k] = static_cast<double>(lcg_next(state) % 1025u) / 1024.0;
        s[v][k] = static_cast<double>(lcg_next(state) % 1025u) / 1024.0;
      }
    }
    const double at_origin = fuse::supermesh_clip::pair_measure(t, s, dim);
    if (at_origin == 0.0) continue;
    ++checked;
    for (int v = 0; v <= dim; ++v) {
      for (int k = 0; k < dim; ++k) {
        t[v][k] += shift[k];
        s[v][k] += shift[k];
      }
    }
    EXPECT_EQ(fuse::supermesh_clip::pair_measure(t, s, dim), at_origin) << "trial " << trial;
#if FUSE_FP_REPRODUCIBLE
    EXPECT_EQ(device_pair_measure<Kokkos::HostSpace>(t, s, dim), at_origin) << "trial " << trial;
    if (kHasDeviceBackend) {
      EXPECT_EQ(device_pair_measure<DeviceMemSpace>(t, s, dim), at_origin) << "trial " << trial;
    }
#endif
  }
  EXPECT_GT(checked, 50) << "too few overlapping pairs to test anything";
}

TEST(SupermeshClipDevice3D, TranslationByAnExactOffsetLeavesTheMeasureUnchanged) {
  expect_translation_invariant(3);
}

TEST(SupermeshClipDevice2D, TranslationByAnExactOffsetLeavesTheMeasureUnchanged) {
  expect_translation_invariant(2);
}

// Regression: clip_3d/clip_2d once cleared their clipped flags only for the
// vertices present before each plane, so a vertex inserted on that plane was
// dropped whenever stale stack memory under its flag read as true; the
// contained case then indexed vertex -1431655766 (segmentation fault) or
// looped in the neighbour walk. The result must not depend on stack contents.
TEST(SupermeshClipDevice, ResultDoesNotDependOnStaleStackContents) {
  const double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const double B[4][3] = {{0, 0, 0}, {0.5, 0, 0}, {0, 0.5, 0}, {0, 0, 0.5}};
  const double C[4][3] = {{0.3, 0, 0}, {1.3, 0, 0}, {0.3, 1, 0}, {0.3, 0, 1}};
  const double a2[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 0}};
  const double b2[4][3] = {{0, 0, 0}, {0.5, 0, 0}, {0, 0.5, 0}, {0, 0, 0}};
  const double c2[4][3] = {{0.3, 0, 0}, {1.3, 0, 0}, {0.3, 1, 0}, {0, 0, 0}};
  dirty_stack();
  EXPECT_NEAR(measure_on_dirty_stack(A, B, 3), 1.0 / 48.0, 1e-13);
  dirty_stack();
  EXPECT_NEAR(measure_on_dirty_stack(A, C, 3), 343.0 / 6000.0, 1e-12);
  dirty_stack();
  EXPECT_NEAR(measure_on_dirty_stack(a2, b2, 2), 0.125, 1e-13);
  dirty_stack();
  EXPECT_NEAR(measure_on_dirty_stack(a2, c2, 2), 0.245, 1e-12);
}

}  // namespace
