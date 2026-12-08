// SPDX-License-Identifier: BSD-3-Clause
// fuse::device::pair_measure/clip_measures (include/fuse/backend/
// supermesh_clip_device.hpp), GitHub issue #15's hand-ported, device-callable
// r3d/r2d clip. Checked here against CLOSED-FORM references independent of
// supermesh.cpp's own private intersect() (which is translation-unit-local,
// the same reason supermesh_candidates_device_test.cpp builds its own
// from-scratch reference rather than reaching into supermesh.cpp): every
// expected value below was cross-checked with an independent
// half-space-intersection + convex-hull-volume computation (scipy's
// `HalfspaceIntersection`/`ConvexHull`, a different algorithm from r3d's
// incremental edge-clip) and, for the one non-trivial case, additionally
// against a 4-million-sample Monte Carlo estimate; see this file's own
// history for the derivation. `pair_measure` is a plain `KOKKOS_INLINE_FUNCTION`
// (not itself templated on a Kokkos execution space), so it is called
// directly on the host for the Host rows below and wrapped in a one-element
// `Kokkos::parallel_for` for the Device rows -- the same two-space split
// `supermesh_candidates_device_test.cpp` uses for `candidate_pairs`.

#include "fuse/backend/supermesh_clip_device.hpp"

#include <cmath>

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
/// view (supermesh.cpp's own `device_candidate_pairs` comment documents that
/// pitfall) -- so no `create_mirror_view` dance is needed just to move one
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
        out_d() = fuse::device::pair_measure(tv, sv, dim);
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

// Fills the stack below the caller with 1-bytes (a valid `true`). Called just
// before measure_on_dirty_stack(), whose frame starts at the same depth, so a
// clip flag the kernel failed to reset reads as `true` on every compiler.
[[gnu::noinline]] void dirty_stack() {
  volatile unsigned char junk[32768];
  for (unsigned i = 0; i < sizeof(junk); ++i) junk[i] = 1;
}

[[gnu::noinline]] double measure_on_dirty_stack(const double t[4][3], const double s[4][3], int dim) {
  return fuse::device::pair_measure(t, s, dim);
}

// --- 3D: tetrahedron-tetrahedron --------------------------------------------

TEST(SupermeshClipDevice3D, IdenticalTetGivesItsOwnVolume) {
  const double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const double expected = 1.0 / 6.0;
  EXPECT_NEAR(fuse::device::pair_measure(A, A, 3), expected, 1e-13);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, A, 3), expected, 1e-13);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, A, 3), expected, 1e-10);
  }
}

TEST(SupermeshClipDevice3D, ContainedTetGivesTheContainedVolume) {
  const double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const double B[4][3] = {{0, 0, 0}, {0.5, 0, 0}, {0, 0.5, 0}, {0, 0, 0.5}};
  const double expected = 1.0 / 48.0;  // B's own volume: (0.5^3)/6
  EXPECT_NEAR(fuse::device::pair_measure(A, B, 3), expected, 1e-13);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, B, 3), expected, 1e-13);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, B, 3), expected, 1e-10);
  }
}

TEST(SupermeshClipDevice3D, DisjointTetsGiveZero) {
  const double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const double Far[4][3] = {{10, 10, 10}, {11, 10, 10}, {10, 11, 10}, {10, 10, 11}};
  EXPECT_NEAR(fuse::device::pair_measure(A, Far, 3), 0.0, 1e-13);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, Far, 3), 0.0, 1e-13);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, Far, 3), 0.0, 1e-10);
  }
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
  EXPECT_NEAR(fuse::device::pair_measure(A, B, 3), expected, 1e-12);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, B, 3), expected, 1e-12);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, B, 3), expected, 1e-9);
  }
}

// The same pair moved far from the origin. Volume is translation invariant,
// but a fan volume formed in absolute coordinates is a difference of triple
// products of size |x|^3: without the vertex-centroid shift r3d_reduce
// applies (SHIFT_POLY), the relative error at this offset is about 1.6e-7;
// with it, about 2e-13.
TEST(SupermeshClipDevice3D, TranslatedPartialOverlapKeepsItsAccuracy) {
  double A[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double B[4][3] = {{0.3, 0, 0}, {1.3, 0, 0}, {0.3, 1, 0}, {0.3, 0, 1}};
  const double shift[3] = {1000.0, -2000.0, 500.0};
  for (int v = 0; v < 4; ++v) {
    for (int k = 0; k < 3; ++k) {
      A[v][k] += shift[k];
      B[v][k] += shift[k];
    }
  }
  const double expected = 343.0 / 6000.0;
  EXPECT_NEAR(fuse::device::pair_measure(A, B, 3), expected, 1e-10 * expected);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, B, 3), expected, 1e-10 * expected);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, B, 3), expected, 1e-10 * expected);
  }
}

// --- 2D: triangle-triangle ---------------------------------------------

TEST(SupermeshClipDevice2D, IdenticalTriangleGivesItsOwnArea) {
  const double t2[3][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  double A[4][3];
  pad3(A, t2, 3);
  EXPECT_NEAR(fuse::device::pair_measure(A, A, 2), 0.5, 1e-13);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, A, 2), 0.5, 1e-13);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, A, 2), 0.5, 1e-10);
  }
}

TEST(SupermeshClipDevice2D, ContainedTriangleGivesTheContainedArea) {
  const double a2[3][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  const double b2[3][3] = {{0, 0, 0}, {0.5, 0, 0}, {0, 0.5, 0}};
  double A[4][3], B[4][3];
  pad3(A, a2, 3);
  pad3(B, b2, 3);
  EXPECT_NEAR(fuse::device::pair_measure(A, B, 2), 0.125, 1e-13);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, B, 2), 0.125, 1e-13);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, B, 2), 0.125, 1e-10);
  }
}

TEST(SupermeshClipDevice2D, DisjointTrianglesGiveZero) {
  const double a2[3][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  const double far2[3][3] = {{10, 10, 0}, {11, 10, 0}, {10, 11, 0}};
  double A[4][3], Far[4][3];
  pad3(A, a2, 3);
  pad3(Far, far2, 3);
  EXPECT_NEAR(fuse::device::pair_measure(A, Far, 2), 0.0, 1e-13);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, Far, 2), 0.0, 1e-13);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, Far, 2), 0.0, 1e-10);
  }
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
  EXPECT_NEAR(fuse::device::pair_measure(A, B, 2), expected, 1e-13);
  EXPECT_NEAR(device_pair_measure<Kokkos::HostSpace>(A, B, 2), expected, 1e-13);
  if (kHasDeviceBackend) {
    EXPECT_NEAR(device_pair_measure<DeviceMemSpace>(A, B, 2), expected, 1e-10);
  }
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
