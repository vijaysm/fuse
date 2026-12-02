#pragma once

/// The supermesh's candidate-pair broad phase
/// (docs/dev/device-resident-arcs.md: "last the supermesh
/// intersection"), as a Kokkos device kernel: `build_supermesh_weights`
/// (src/backend/supermesh.cpp) uses it for 2D and 3D pairs when the resolved
/// execution space is Device.
///
/// `build_supermesh_weights`'s own brute-force box test -- "O(n_t * n_s)
/// box tests ... the honest starting point" (supermesh.cpp's own comment)
/// -- is exactly the quadratic step this header accelerates: given every
/// target simplex's and every source simplex's axis-aligned bounding box
/// (already lifted from a `MeshView` on the host, since `MeshView::
/// simplex_points` is a host-only, polymorphic, non-device-callable
/// interface -- docs/dev/native-mesh.md's own rule), `candidate_pairs`
/// returns, as a CSR, every (target, source) simplex PAIR whose boxes
/// overlap, using the IDENTICAL per-axis test `boxes_overlap` (anonymous
/// namespace, supermesh.cpp) applies: `dim` is deliberately `int`, not a
/// compile-time count, because the 2D/3D split happens the same way it
/// does there, by how many axes the caller passes in.
///
/// This header is the broad phase only. The clip itself (the exact measure of
/// each candidate pair's intersection) is fuse::supermesh_clip::pair_measure
/// in supermesh_clip.hpp, a FUSE-owned port of r3d/r2d that the host path and
/// the device kernel `fuse::device::clip_measures` share.

#include <cstddef>

#include <Kokkos_Core.hpp>

namespace fuse::device {

template <class Space>
KOKKOS_INLINE_FUNCTION bool boxes_overlap_on_space(const Kokkos::View<double* [3], Space>& t_lo,
                                                    const Kokkos::View<double* [3], Space>& t_hi,
                                                    int t,
                                                    const Kokkos::View<double* [3], Space>& s_lo,
                                                    const Kokkos::View<double* [3], Space>& s_hi,
                                                    int s, int dim) {
  for (int k = 0; k < dim; ++k) {
    if (t_hi(t, k) < s_lo(s, k) || s_hi(s, k) < t_lo(t, k)) return false;
  }
  return true;
}

template <class Space>
struct CandidatePairs {
  Kokkos::View<int*, Space> offsets;     ///< size n_t + 1
  Kokkos::View<int*, Space> src_index;   ///< size offsets(n_t); CSR columns
};

/// Count-then-fill CSR broad phase: `result.offsets(t)..offsets(t+1)`
/// names every source simplex index `s` (into `s_lo`/`s_hi`) whose box
/// overlaps target simplex `t`'s, dim-limited exactly as `boxes_overlap`
/// (supermesh.cpp) is. O(n_t * n_s) box tests, same complexity as the host
/// brute force -- this is a parallelization of that loop, not a different
/// (e.g. spatially indexed) algorithm, matching the host code: a spatial index is a
/// performance optimisation, and replacing the brute force before it is
/// measured would replace something correct with something unmeasured.
template <class Space>
[[nodiscard]] CandidatePairs<Space> candidate_pairs(const Kokkos::View<double* [3], Space>& t_lo,
                                                     const Kokkos::View<double* [3], Space>& t_hi,
                                                     const Kokkos::View<double* [3], Space>& s_lo,
                                                     const Kokkos::View<double* [3], Space>& s_hi,
                                                     int dim) {
  using ExecSpace = typename Space::execution_space;
  const int nt = static_cast<int>(t_lo.extent(0));
  const int ns = static_cast<int>(s_lo.extent(0));

  Kokkos::View<int*, Space> counts("fuse::device::supermesh_counts", nt);
  Kokkos::parallel_for(
      "fuse::device::supermesh_count", Kokkos::RangePolicy<ExecSpace>(0, nt),
      KOKKOS_LAMBDA(const int t) {
        int cnt = 0;
        for (int s = 0; s < ns; ++s) {
          if (boxes_overlap_on_space<Space>(t_lo, t_hi, t, s_lo, s_hi, s, dim)) ++cnt;
        }
        counts(t) = cnt;
      });

  Kokkos::View<int*, Space> offsets("fuse::device::supermesh_offsets", nt + 1);
  Kokkos::parallel_scan(
      "fuse::device::supermesh_scan", Kokkos::RangePolicy<ExecSpace>(0, nt),
      KOKKOS_LAMBDA(const int t, int& running, const bool final_pass) {
        if (final_pass) offsets(t) = running;
        running += counts(t);
      });
  int total = 0;
  Kokkos::parallel_reduce(
      "fuse::device::supermesh_total", Kokkos::RangePolicy<ExecSpace>(0, nt),
      KOKKOS_LAMBDA(const int t, int& acc) { acc += counts(t); }, total);
  Kokkos::deep_copy(Kokkos::subview(offsets, nt), total);

  CandidatePairs<Space> out;
  out.src_index = Kokkos::View<int*, Space>(
      Kokkos::view_alloc("fuse::device::supermesh_src_index", Kokkos::WithoutInitializing), total);
  auto src_index = out.src_index;
  Kokkos::parallel_for(
      "fuse::device::supermesh_fill", Kokkos::RangePolicy<ExecSpace>(0, nt),
      KOKKOS_LAMBDA(const int t) {
        int w = offsets(t);
        for (int s = 0; s < ns; ++s) {
          if (boxes_overlap_on_space<Space>(t_lo, t_hi, t, s_lo, s_hi, s, dim)) {
            src_index(w) = s;
            ++w;
          }
        }
      });
  out.offsets = offsets;
  return out;
}

}  // namespace fuse::device
