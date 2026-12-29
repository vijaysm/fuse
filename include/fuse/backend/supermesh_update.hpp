// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// Updating a supermesh map when one of its two meshes changes.
///
/// `build_supermesh_weights` (fuse/backend/supermesh.hpp) intersects every
/// target cell with every source cell it touches. When only some cells of one
/// mesh move, appear or disappear, most of those intersections are the ones
/// already computed. `SupermeshUpdater` keeps the map and rebuilds only what
/// changed:
///
///   * the TARGET mesh changes: the rows of the changed target cells are
///     rebuilt and every other row is copied (`update_target`);
///   * the SOURCE mesh changes: the columns of the changed source cells are
///     rebuilt and every other entry is copied (`update_source`).
///
/// THE RESULT IS THE FULL BUILD'S, BIT FOR BIT. A row (a column) depends only
/// on its own cell's simplices and on those of the other mesh, and the update
/// clips and sums the changed pairs in the order the full build does. So
/// `weights()` after an update has the same triplets, in the same order, and
/// the same audit fields as `build_supermesh_weights` on the two current
/// meshes (test/backend/supermesh_update_test.cpp compares the bytes).
///
/// WHICH CELLS CHANGED IS MEASURED, NOT DECLARED. A cell is unchanged when the
/// previous mesh held a cell with the same global id whose simplices are
/// bitwise the same; anything else is rebuilt. The caller passes no list of
/// moved cells, so it cannot pass a wrong one. Cells may be added, removed or
/// renumbered locally: global ids carry the identity.
///
/// CANDIDATE PAIRS COME FROM AN INDEX OVER THE MESH THAT DID NOT CHANGE, which
/// is kept between updates. The previous columns of a row are not used as the
/// candidate set, because a moved cell can reach a cell it did not touch
/// before; the index finds those, so no assumption on the size of the motion
/// is made.
///
/// Dimension 2 and 3. Always on the host: the weights do not depend on the
/// execution space (supermesh.hpp).

#include <cstddef>
#include <memory>

#include "fuse/backend/mesh_view.hpp"
#include "fuse/backend/remap_plan.hpp"
#include "fuse/base/result.hpp"

namespace fuse {

/// What one update did.
struct SupermeshUpdateStats {
  std::size_t cells_rebuilt = 0;    ///< changed or new cells of the updated mesh
  std::size_t cells_kept = 0;       ///< cells whose row or column was copied
  std::size_t entries_rebuilt = 0;  ///< matrix entries computed by clipping
  std::size_t entries_kept = 0;     ///< matrix entries copied
};

class SupermeshUpdater {
 public:
  /// The full build, kept for later updates. Refuses exactly what
  /// `build_supermesh_weights` refuses, and `E-REMAP-DIM` for dimension 1.
  /// The views are read during the call and not kept.
  [[nodiscard]] static Result<SupermeshUpdater> build(
      const MeshView& src, const MeshView& tgt, int dim,
      Conservation conservation = Conservation::None);

  SupermeshUpdater(SupermeshUpdater&&) noexcept;
  SupermeshUpdater& operator=(SupermeshUpdater&&) noexcept;
  SupermeshUpdater(const SupermeshUpdater&) = delete;
  SupermeshUpdater& operator=(const SupermeshUpdater&) = delete;
  ~SupermeshUpdater();

  /// `tgt` replaces the target mesh; the source mesh is the one last given.
  /// On an error the previous map is kept unchanged.
  [[nodiscard]] Result<SupermeshUpdateStats> update_target(const MeshView& tgt);

  /// `src` replaces the source mesh; the target mesh is the one last given.
  /// On an error the previous map is kept unchanged.
  [[nodiscard]] Result<SupermeshUpdateStats> update_source(const MeshView& src);

  /// The map between the two current meshes.
  [[nodiscard]] const RemapWeights& weights() const noexcept;

 private:
  struct Impl;
  explicit SupermeshUpdater(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fuse
