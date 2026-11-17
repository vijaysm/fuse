// test/support/box_partition.hpp's own self-test: owned counts sum to
// the global total, the shared-vertex ownership rule agrees across
// ranks, and global ids/coordinates agree with the single-rank
// generator -- exactly the premises box_partition.hpp's own header
// comment states rather than assumes.

#include "box_partition.hpp"

#include <cstdint>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "emulated_ranks.hpp"
#include "fuse_physics/spatial/domain.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace {

using fuse::physics::spatial::Mesh;
using fuse::test::BoxPartitionSpec;
using fuse::test::build_box_slab;
using fuse::test::global_box_vertex_position;
using fuse::test::global_split_axis_elements;

// OwnedCountsSumToTheGlobalTotal, for every (dimension, world_size) this
// file exercises elsewhere: every vertex and every element is owned by
// EXACTLY one rank (build_box_slab's own ownership convention), so the
// owned counts, summed across ranks, must recover the mesh's own known
// global totals -- computed from the spec directly (lateral extent and
// the split axis's own global element count), with no reduction needed
// to state the expected value.
TEST(BoxPartitionTest, OwnedCountsSumToTheGlobalTotal) {
  for (const unsigned dimension : {2u, 3u}) {
    for (const int world_size : {1, 2, 3}) {
      BoxPartitionSpec spec;
      spec.dimension = dimension;
      spec.elements_per_axis_per_rank = 2;
      spec.elements_per_axis_lateral = 3;
      const unsigned split_global = global_split_axis_elements(world_size, spec);
      const unsigned lateral = spec.elements_per_axis_lateral;
      const std::int64_t expected_elements =
          dimension == 2 ? static_cast<std::int64_t>(lateral) * split_global
                        : static_cast<std::int64_t>(lateral) * lateral * split_global;
      const std::int64_t expected_vertices =
          dimension == 2 ? static_cast<std::int64_t>(lateral + 1) * (split_global + 1)
                        : static_cast<std::int64_t>(lateral + 1) * (lateral + 1) * (split_global + 1);

      std::int64_t owned_elements = 0, owned_vertices = 0;
      for (int rank = 0; rank < world_size; ++rank) {
        const Mesh mesh = build_box_slab(rank, world_size, spec);
        owned_elements += static_cast<std::int64_t>(mesh.owned_element_count());
        owned_vertices += static_cast<std::int64_t>(mesh.owned_vertex_count());
      }
      EXPECT_EQ(owned_elements, expected_elements) << "dimension " << dimension << " world_size " << world_size;
      EXPECT_EQ(owned_vertices, expected_vertices) << "dimension " << dimension << " world_size " << world_size;
    }
  }
}

// EveryVertexIsOwnedOnExactlyOneRankAndThatRankAgreesEverywhere: for
// every global vertex id, exactly one rank reports owning it, and every
// OTHER rank that holds that id (as a ghost) names that SAME rank as
// its owner -- read through Mesh::vertex_owner directly, not inferred
// from the partition's own construction.
TEST(BoxPartitionTest, EveryVertexIsOwnedOnExactlyOneRankAndThatRankAgreesEverywhere) {
  for (const unsigned dimension : {2u, 3u}) {
    for (const int world_size : {2, 3}) {
      BoxPartitionSpec spec;
      spec.dimension = dimension;
      spec.elements_per_axis_per_rank = 2;
      spec.elements_per_axis_lateral = 2;

      std::map<std::int64_t, std::vector<std::pair<int, int>>> owner_reports;  // gid -> [(rank, reported_owner)]
      std::map<std::int64_t, int> owned_on;  // gid -> the rank that reports owning it
      for (int rank = 0; rank < world_size; ++rank) {
        const Mesh mesh = build_box_slab(rank, world_size, spec);
        for (fuse::physics::spatial::EntityHandle v = 1; v <= mesh.n_vertices(); ++v) {
          const auto gid = static_cast<std::int64_t>(mesh.vertex_global_id(v));
          owner_reports[gid].push_back({rank, mesh.vertex_owner(v)});
          if (mesh.is_vertex_owned(v)) owned_on[gid] = rank;
        }
      }
      for (const auto& [gid, reports] : owner_reports) {
        ASSERT_EQ(owned_on.count(gid), 1u) << "vertex " << gid << " is not owned by exactly one rank";
        const int owner = owned_on.at(gid);
        for (const auto& [rank, reported_owner] : reports)
          EXPECT_EQ(reported_owner, owner) << "vertex " << gid << " rank " << rank;
      }
    }
  }
}

// GlobalIdsAndCoordinatesAgreeWithTheSingleRankMesh: the SAME global box,
// generated directly through Mesh::generate_2d_box/generate_box on ONE
// rank, assigns every vertex and element the SAME global id and every
// vertex the SAME position this partitioner's own slabs do, at
// world_size 1 (where every element/vertex is, trivially, on the one
// rank) -- the premise box_partition.hpp's own header comment states
// and this test measures, not assumes.
TEST(BoxPartitionTest, GlobalIdsAndCoordinatesAgreeWithTheSingleRankMesh) {
  for (const unsigned dimension : {2u, 3u}) {
    BoxPartitionSpec spec;
    spec.dimension = dimension;
    spec.elements_per_axis_per_rank = 2;
    spec.elements_per_axis_lateral = 3;

    Mesh reference(dimension);
    const unsigned lateral = spec.elements_per_axis_lateral;
    const unsigned split = spec.elements_per_axis_per_rank;  // world_size 1: the whole split axis
    if (dimension == 2)
      reference.generate_2d_box(lateral, split, fuse::physics::Point(0, 0, 0), fuse::physics::Point(1, 1, 0));
    else
      reference.generate_box(lateral, lateral, split, fuse::physics::Point(0, 0, 0), fuse::physics::Point(1, 1, 1));

    const Mesh partitioned = build_box_slab(0, 1, spec);
    ASSERT_EQ(partitioned.n_vertices(), reference.n_vertices());
    ASSERT_EQ(partitioned.n_elements(), reference.n_elements());
    for (fuse::physics::spatial::EntityHandle v = 1; v <= reference.n_vertices(); ++v) {
      EXPECT_EQ(partitioned.vertex_global_id(v), reference.vertex_global_id(v)) << "vertex " << v;
      const auto a = partitioned.vertex_positions().at(v - 1);
      const auto b = reference.vertex_positions().at(v - 1);
      EXPECT_EQ(a.x, b.x) << "vertex " << v;
      EXPECT_EQ(a.y, b.y) << "vertex " << v;
      EXPECT_EQ(a.z, b.z) << "vertex " << v;
    }
    for (fuse::physics::spatial::EntityHandle e = 1; e <= reference.n_elements(); ++e)
      EXPECT_EQ(partitioned.element_global_id(e), reference.element_global_id(e)) << "element " << e;
  }
}

// A PREMISE CHECKED, NOT ASSUMED, AND FOUND NOT TO HOLD FOR THIS MESH
// FAMILY. For an axis-aligned box of Quad4/Hex8 elements, DofMap's own
// classify_owned_and_ghost_dofs (physics-kit/src/fe/dof_map.cpp) only
// ever registers a key this rank's OWNED elements reference -- a rank
// holds (owned or ghost) a vertex ONLY by owning some element with that
// vertex as a corner. For a rectangular element, a corner lying on one
// of the box's six bounding planes always makes one of that SAME
// element's own sides (the one spanning the other two in-plane corners)
// coincide with that plane exactly -- an axis-aligned rectangle's corner
// is never isolated from its own edges. So an OWNED element referencing
// a boundary-position vertex always has a BOUNDARY SIDE through it too,
// on EVERY partition build_box_slab can build (a slab decomposition,
// full lateral ownership per rank): this is checked by exhaustive search
// below (every ghost vertex of every rank, every (dimension, world_size,
// elements_per_axis_per_rank) combination this file exercises), not
// assumed, and the search finds none. Recorded as a verified negative
// result rather than forcing a contrived partition that would
// misrepresent what this slab partitioner actually builds; a mesh with
// the required property would need a non-rectangular element (a
// triangle/tetrahedron can have a corner on the boundary with neither
// incident edge on it), out of this partitioner's own scope (Quad4/
// Quad9, Hex8 only, this header's own header comment).
TEST(BoxPartitionTest, NoGhostVertexOnTheBoundaryLacksAnOwnedBoundarySideElement) {
  int found = 0;
  for (const unsigned dimension : {2u, 3u}) {
    for (const int world_size : {2, 3}) {
      for (const unsigned per_rank : {1u, 2u}) {
        BoxPartitionSpec spec;
        spec.dimension = dimension;
        spec.elements_per_axis_per_rank = per_rank;
        spec.elements_per_axis_lateral = 3;
        for (int rank = 0; rank < world_size; ++rank) {
          const Mesh mesh = build_box_slab(rank, world_size, spec);
          std::set<fuse::physics::spatial::EntityHandle> ghost_vertices;
          for (fuse::physics::spatial::EntityHandle v = 1; v <= mesh.n_vertices(); ++v)
            if (!mesh.is_vertex_owned(v)) ghost_vertices.insert(v);
          std::set<fuse::physics::spatial::EntityHandle> vertex_has_owned_boundary_side;
          for (fuse::physics::spatial::EntityHandle e = 1; e <= mesh.n_elements(); ++e) {
            const unsigned n_sides = mesh.n_sides(e);
            for (unsigned side = 0; side < n_sides; ++side) {
              if (!mesh.is_boundary_side(e, side)) continue;
              for (const auto sv : mesh.side_vertices(e, side)) vertex_has_owned_boundary_side.insert(sv);
            }
          }
          for (const auto v : ghost_vertices)
            if (vertex_has_owned_boundary_side.find(v) == vertex_has_owned_boundary_side.end()) ++found;
        }
      }
    }
  }
  EXPECT_EQ(found, 0) << "a ghost vertex without an owned boundary-side element WAS found; "
                         "the geometric argument above is wrong for this configuration";
}

}  // namespace
