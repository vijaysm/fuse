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
// OWNERSHIP. The split axis (z in 3-D, y in 2-D) is divided into
// `world_size` consecutive layers of `elements_per_axis_per_rank`
// elements each; rank r owns layers [r*n, (r+1)*n) and vertex layers
// [r*n, (r+1)*n] inclusive, with the TOP vertex layer a ghost (owned by
// rank r+1) unless r is the last rank -- physics_assembly_mpi_test.cpp's
// own convention, generalised from n=kElementsPerAxis=2 to any n. Every
// rank owns the FULL extent of every other axis, so this is a slab, not
// a block, decomposition: the only ghost vertices are the one shared
// top layer, and every vertex this rank holds, ghost or owned, is
// visible only because some OWNED element of this rank has it as a
// corner.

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
};

// The GLOBAL box's own extent along the split axis: world_size *
// elements_per_axis_per_rank elements, read by a caller that needs the
// global element/vertex counts to check this partition's own premises
// (a global-id comparison, a global count) without reconstructing a
// global mesh.
[[nodiscard]] inline unsigned global_split_axis_elements(int world_size, const BoxPartitionSpec& spec) {
  return static_cast<unsigned>(world_size) * spec.elements_per_axis_per_rank;
}

// This rank's own local mesh: a slab of spec.elements_per_axis_per_rank
// layers along the split axis (z in 3-D, y in 2-D), the full
// spec.elements_per_axis_lateral extent along every other axis, with
// vertex/element global ids matching the single-rank generator exactly
// (this header's own comment above).
[[nodiscard]] inline fuse::physics::spatial::Mesh build_box_slab(int rank, int world_size,
                                                                   const BoxPartitionSpec& spec) {
  if (rank < 0 || world_size <= 0 || rank >= world_size)
    throw std::invalid_argument("build_box_slab: rank must be in [0, world_size)");
  if (spec.dimension != 2 && spec.dimension != 3)
    throw std::invalid_argument("build_box_slab: dimension must be 2 or 3");
  if (spec.elements_per_axis_per_rank == 0 || spec.elements_per_axis_lateral == 0)
    throw std::invalid_argument("build_box_slab: every axis needs at least one element");

  const bool last_rank = (rank == world_size - 1);
  const unsigned n_split_local = spec.elements_per_axis_per_rank;  // elements this rank owns along the split axis
  const unsigned lo_split_global = static_cast<unsigned>(rank) * n_split_local;
  const unsigned n_layers_local = n_split_local + 1;  // vertex layers this rank holds along the split axis

  fuse::native::NativeMeshBuilder builder(static_cast<int>(spec.dimension));

  if (spec.dimension == 3) {
    const unsigned nx = spec.elements_per_axis_lateral, ny = spec.elements_per_axis_lateral;
    const unsigned px = nx + 1, py = ny + 1;
    const double global_nz = static_cast<double>(world_size) * n_split_local;

    // local_vertex[k_local][j][i] -- this rank's own builder-local vertex
    // handle, keyed by its own (k_local, j, i).
    std::vector<std::vector<std::vector<int>>> local_vertex(
        n_layers_local, std::vector<std::vector<int>>(py, std::vector<int>(px, -1)));
    for (unsigned k_local = 0; k_local < n_layers_local; ++k_local) {
      const unsigned k_global = lo_split_global + k_local;
      const bool owned_layer = (k_local < n_split_local) || last_rank;
      const int owner_rank = owned_layer ? rank : rank + 1;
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
    for (unsigned k_local = 0; k_local < n_split_local; ++k_local) {
      const unsigned k_global = lo_split_global + k_local;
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
          builder.add_cell(fuse::native::CellType::Hex, corners, gid, rank, /*is_owned=*/true);
        }
      }
    }
  } else {
    const unsigned nx = spec.elements_per_axis_lateral;
    const unsigned px = nx + 1;
    const double global_ny = static_cast<double>(world_size) * n_split_local;

    // local_vertex[j_local][i] -- this rank's own builder-local vertex
    // handle, keyed by its own (j_local, i).
    std::vector<std::vector<int>> local_vertex(n_layers_local, std::vector<int>(px, -1));
    for (unsigned j_local = 0; j_local < n_layers_local; ++j_local) {
      const unsigned j_global = lo_split_global + j_local;
      const bool owned_layer = (j_local < n_split_local) || last_rank;
      const int owner_rank = owned_layer ? rank : rank + 1;
      for (unsigned i = 0; i < px; ++i) {
        const double x = static_cast<double>(i) / nx;
        const double y = static_cast<double>(j_global) / global_ny;
        // Mesh::generate_2d_box's own vertex gid: j*px + i + 1.
        const std::int64_t gid = static_cast<std::int64_t>(j_global) * px + i + 1;
        local_vertex[j_local][i] = builder.add_vertex(gid, x, y, 0.0, owner_rank, owned_layer);
      }
    }
    for (unsigned j_local = 0; j_local < n_split_local; ++j_local) {
      const unsigned j_global = lo_split_global + j_local;
      for (unsigned i = 0; i < nx; ++i) {
        // Mesh::generate_2d_box's own element gid: the 1-based insertion
        // index of (i, j_global) -- j_global*nx + i + 1.
        const std::int64_t gid = static_cast<std::int64_t>(j_global) * nx + i + 1;
        const std::vector<int> corners = {local_vertex[j_local][i], local_vertex[j_local][i + 1],
                                          local_vertex[j_local + 1][i + 1], local_vertex[j_local + 1][i]};
        builder.add_cell(fuse::native::CellType::Quad, corners, gid, rank, /*is_owned=*/true);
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
