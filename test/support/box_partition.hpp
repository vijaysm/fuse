// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// A deterministic partition of a structured box mesh (2-D Quad4, 3-D
// Hex8) into `world_size` slabs of elements, for the emulated-rank
// harness (emulated_ranks.hpp) and, under FUSE_ENABLE_MPI, a real
// communicator alike. Generalises physics-kit/test/physics_assembly_
// mpi_test.cpp's own build_local_slab (a 3-D Hex8 slab split along z)
// from exactly kElementsPerAxis=2 elements per rank to an arbitrary
// elements_per_axis_per_rank, and adds the 2-D Quad4 case (split
// along y, the only axis a 2-D domain has besides x).
//
// GLOBAL IDS MATCH THE SINGLE-RANK GENERATOR. fuse_physics::spatial::
// Mesh::generate_box/generate_2d_box number a vertex at grid index
// (i, j, k) as k*py*px + j*px + i + 1 (Mesh::add_vertex's own default
// gid is the 1-based insertion handle, and both generators insert
// vertices in exactly k, j, i nested order starting from handle 1) and
// an element at (i, j, k) as its own 1-based insertion index in the
// same nested order. This partitioner uses the IDENTICAL formulas, with
// k (3-D) or j (2-D) read as the GLOBAL layer index (this rank's own
// local layer plus its own first-layer offset), so a vertex or element
// this partitioner places at a given grid position carries the SAME
// global id the single-rank generator would assign it -- the premise
// BoxPartitionSelfTest's own GlobalIdsAndCoordinatesAgreeWithTheSingle
// RankMesh measures directly, not assumed.
//
// OWNERSHIP. For a GLOBAL layer index k_global and a split axis of
// world_size * elements_per_axis_per_rank (= n) elements, the OWNING
// rank is owner_of_global_layer(k_global, n, world_size) =
// min(k_global / n, world_size - 1) (integer division): the rank whose
// own slab STARTS at that layer, except at the domain's own far edge
// (k_global == world_size * n), which the LAST rank owns since no
// further rank exists to start a slab there. Every rank owns element
// layers [rank*n, (rank+1)*n) and vertex layers [rank*n, (rank+1)*n]
// inclusive, with the TOP vertex layer a ghost (owned by rank+1) unless
// rank is the last one -- physics_assembly_mpi_test.cpp's own
// convention, generalised from n=kElementsPerAxis=2 to any n and
// restated here as the one formula every vertex and ghost-element layer
// below uses, instead of the per-rank special case it replaces.
//
// GHOST ELEMENTS (spec.include_ghost_elements). With it set, this
// rank's local mesh also carries ONE layer of ghost ELEMENTS from each
// neighbouring part that exists (the previous rank's own TOP owned
// element layer below this rank's own slab, the next rank's own BOTTOM
// owned element layer above it) -- `is_owned = false`, `owner` the
// neighbour's own rank, their FAR vertices (not already present as this
// rank's own vertex layers) added the same way with the SAME owner.
// This turns a partition-interface side that is topologically boundary
// in a GHOST-ELEMENT-FREE local mesh (`Mesh::is_boundary_side`, which
// reads adjacency from whichever cells this rank's own `NativeMeshView`
// holds) into a genuinely interior one, matching what a one-layer MPI
// halo exchange would hand a real communicator.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "fuse/backend/native_mesh.hpp"
#include "fuse_physics/geometry.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace fuse::test {

struct BoxPartitionSpec {
  unsigned dimension = 3;                    // 2 or 3
  unsigned elements_per_axis_per_rank = 2;   // along the SPLIT axis, this rank's own share
  unsigned elements_per_axis_lateral = 2;    // every OTHER axis, the same for every rank
  bool include_ghost_elements = false;       // one layer of ghost elements from each neighbour, see above
};

// The GLOBAL box's own extent along the split axis: world_size *
// elements_per_axis_per_rank elements, read by a caller that needs the
// global element/vertex counts to check this partition's own premises
// (a global-id comparison, a global count) without reconstructing a
// global mesh.
[[nodiscard]] inline unsigned global_split_axis_elements(int world_size, const BoxPartitionSpec& spec) {
  return static_cast<unsigned>(world_size) * spec.elements_per_axis_per_rank;
}

// owner_of_global_layer: this header's own OWNERSHIP formula above,
// exposed so a self-test can state an EXPECTED ghost-element owner (or
// a vertex layer's owner) without re-deriving it.
[[nodiscard]] inline int owner_of_global_layer(unsigned k_global, unsigned n_split_local, int world_size) {
  const unsigned m = k_global / n_split_local;
  return static_cast<int>(std::min<unsigned>(m, static_cast<unsigned>(world_size - 1)));
}

// This rank's own local mesh: a slab of spec.elements_per_axis_per_rank
// layers along the split axis (z in 3-D, y in 2-D), the full
// spec.elements_per_axis_lateral extent along every other axis, with
// vertex/element global ids matching the single-rank generator exactly
// (this header's own comment above), and, if spec.include_ghost_elements,
// one ghost element layer from each neighbouring rank that exists.
[[nodiscard]] inline fuse::physics::spatial::Mesh build_box_slab(int rank, int world_size,
                                                                   const BoxPartitionSpec& spec) {
  if (rank < 0 || world_size <= 0 || rank >= world_size)
    throw std::invalid_argument("build_box_slab: rank must be in [0, world_size)");
  if (spec.dimension != 2 && spec.dimension != 3)
    throw std::invalid_argument("build_box_slab: dimension must be 2 or 3");
  if (spec.elements_per_axis_per_rank == 0 || spec.elements_per_axis_lateral == 0)
    throw std::invalid_argument("build_box_slab: every axis needs at least one element");

  const unsigned n_split_local = spec.elements_per_axis_per_rank;  // elements this rank owns along the split axis
  const unsigned lo_split_global = static_cast<unsigned>(rank) * n_split_local;
  const bool ghost_below = spec.include_ghost_elements && rank > 0;
  const bool ghost_above = spec.include_ghost_elements && rank < world_size - 1;

  // Global layer range this rank's own local mesh holds vertices for:
  // [k_lo, k_hi] inclusive, extended by one layer below/above the
  // owned-plus-shared-top range [lo_split_global, lo_split_global +
  // n_split_local] whenever a ghost element needs a FAR vertex layer
  // there (this header's own GHOST ELEMENTS comment above).
  const unsigned k_lo = lo_split_global - (ghost_below ? 1u : 0u);
  const unsigned k_hi = lo_split_global + n_split_local + (ghost_above ? 1u : 0u);
  const unsigned n_layers_local = k_hi - k_lo + 1;

  fuse::native::NativeMeshBuilder builder(static_cast<int>(spec.dimension));

  if (spec.dimension == 3) {
    const unsigned nx = spec.elements_per_axis_lateral, ny = spec.elements_per_axis_lateral;
    const unsigned px = nx + 1, py = ny + 1;
    const double global_nz = static_cast<double>(world_size) * n_split_local;

    // local_vertex[k_local][j][i] -- this rank's own builder-local vertex
    // handle, keyed by its own (k_local, j, i), k_local = k_global - k_lo.
    std::vector<std::vector<std::vector<int>>> local_vertex(
        n_layers_local, std::vector<std::vector<int>>(py, std::vector<int>(px, -1)));
    for (unsigned k_local = 0; k_local < n_layers_local; ++k_local) {
      const unsigned k_global = k_lo + k_local;
      const int owner_rank = owner_of_global_layer(k_global, n_split_local, world_size);
      const bool owned_layer = (owner_rank == rank);
      for (unsigned j = 0; j < py; ++j) {
        for (unsigned i = 0; i < px; ++i) {
          const double x = static_cast<double>(i) / nx;
          const double y = static_cast<double>(j) / ny;
          const double z = static_cast<double>(k_global) / global_nz;
          // Mesh::generate_box's own vertex gid: k*py*px + j*px + i + 1
          // (1-based, generate_box's own insertion-order default).
          const std::int64_t gid =
              static_cast<std::int64_t>(k_global) * py * px + static_cast<std::int64_t>(j) * px + i + 1;
          local_vertex[k_local][j][i] = builder.add_vertex(gid, x, y, z, owner_rank, owned_layer);
        }
      }
    }
    // Element layers: one per pair of consecutive vertex layers in
    // [k_lo, k_hi). A layer is OWNED iff its lower vertex layer's own
    // global index falls in this rank's own [lo_split_global,
    // lo_split_global + n_split_local) share; every other layer present
    // (only when include_ghost_elements) is a ghost from whichever
    // neighbour owns it.
    for (unsigned k_local = 0; k_local < n_layers_local - 1; ++k_local) {
      const unsigned k_global = k_lo + k_local;
      const bool owned_element = (k_global >= lo_split_global) && (k_global < lo_split_global + n_split_local);
      const int element_owner = owned_element ? rank : (k_global < lo_split_global ? rank - 1 : rank + 1);
      for (unsigned j = 0; j < ny; ++j) {
        for (unsigned i = 0; i < nx; ++i) {
          // Mesh::generate_box's own element gid: the 1-based insertion
          // index of (i, j, k_global) in its own k, j, i nested loop --
          // exactly k_global*ny*nx + j*nx + i + 1.
          const std::int64_t gid =
              static_cast<std::int64_t>(k_global) * ny * nx + static_cast<std::int64_t>(j) * nx + i + 1;
          const std::vector<int> corners = {
              local_vertex[k_local][j][i],             local_vertex[k_local][j][i + 1],
              local_vertex[k_local][j + 1][i + 1],     local_vertex[k_local][j + 1][i],
              local_vertex[k_local + 1][j][i],         local_vertex[k_local + 1][j][i + 1],
              local_vertex[k_local + 1][j + 1][i + 1], local_vertex[k_local + 1][j + 1][i]};
          builder.add_cell(fuse::native::CellType::Hex, corners, gid, element_owner, owned_element);
        }
      }
    }
  } else {
    const unsigned nx = spec.elements_per_axis_lateral;
    const unsigned px = nx + 1;
    const double global_ny = static_cast<double>(world_size) * n_split_local;

    // local_vertex[j_local][i] -- this rank's own builder-local vertex
    // handle, keyed by its own (j_local, i), j_local = j_global - k_lo.
    std::vector<std::vector<int>> local_vertex(n_layers_local, std::vector<int>(px, -1));
    for (unsigned j_local = 0; j_local < n_layers_local; ++j_local) {
      const unsigned j_global = k_lo + j_local;
      const int owner_rank = owner_of_global_layer(j_global, n_split_local, world_size);
      const bool owned_layer = (owner_rank == rank);
      for (unsigned i = 0; i < px; ++i) {
        const double x = static_cast<double>(i) / nx;
        const double y = static_cast<double>(j_global) / global_ny;
        // Mesh::generate_2d_box's own vertex gid: j*px + i + 1.
        const std::int64_t gid = static_cast<std::int64_t>(j_global) * px + i + 1;
        local_vertex[j_local][i] = builder.add_vertex(gid, x, y, 0.0, owner_rank, owned_layer);
      }
    }
    for (unsigned j_local = 0; j_local < n_layers_local - 1; ++j_local) {
      const unsigned j_global = k_lo + j_local;
      const bool owned_element = (j_global >= lo_split_global) && (j_global < lo_split_global + n_split_local);
      const int element_owner = owned_element ? rank : (j_global < lo_split_global ? rank - 1 : rank + 1);
      for (unsigned i = 0; i < nx; ++i) {
        // Mesh::generate_2d_box's own element gid: the 1-based insertion
        // index of (i, j_global) -- j_global*nx + i + 1.
        const std::int64_t gid = static_cast<std::int64_t>(j_global) * nx + i + 1;
        const std::vector<int> corners = {local_vertex[j_local][i], local_vertex[j_local][i + 1],
                                          local_vertex[j_local + 1][i + 1], local_vertex[j_local + 1][i]};
        builder.add_cell(fuse::native::CellType::Quad, corners, gid, element_owner, owned_element);
      }
    }
  }

  const auto built = builder.build();
  if (!built.ok()) throw std::runtime_error("build_box_slab: NativeMeshBuilder::build: " + built.error().message);
  const auto view = fuse::native::NativeMeshView::create(built.value(), rank);
  if (!view.ok()) throw std::runtime_error("build_box_slab: NativeMeshView::create: " + view.error().message);
  return fuse::physics::spatial::Mesh::from_mesh_view(*view.value());
}

// The physical position of global vertex at grid index (i, j, k) (k
// unused in 2-D) of the SAME global box build_box_slab partitions,
// independent of any one rank's own mesh -- the single-rank generator's
// own coordinate formula, exposed so a test can state an EXPECTED
// position without constructing the single-rank mesh at all.
[[nodiscard]] inline fuse::physics::Point global_box_vertex_position(unsigned i, unsigned j, unsigned k,
                                                                      int world_size, const BoxPartitionSpec& spec) {
  const unsigned nx = spec.elements_per_axis_lateral;
  if (spec.dimension == 2) {
    const double global_ny = static_cast<double>(world_size) * spec.elements_per_axis_per_rank;
    return fuse::physics::Point(static_cast<double>(i) / nx, static_cast<double>(j) / global_ny, 0.0);
  }
  const unsigned ny = spec.elements_per_axis_lateral;
  const double global_nz = static_cast<double>(world_size) * spec.elements_per_axis_per_rank;
  return fuse::physics::Point(static_cast<double>(i) / nx, static_cast<double>(j) / ny,
                               static_cast<double>(k) / global_nz);
}

}  // namespace fuse::test
