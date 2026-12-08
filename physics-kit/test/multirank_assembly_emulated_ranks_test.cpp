// SPDX-License-Identifier: BSD-3-Clause
// The shared bodies of physics_mesh_mpi_test.cpp, physics_dof_map_mpi_
// test.cpp and physics_assembly_mpi_test.cpp (multirank_shared_bodies.hpp),
// run on 2 and 3 EMULATED ranks (test/support/emulated_ranks.hpp) rather
// than a real communicator -- the SAME assertions those three MPI-only
// files register as build-only, now genuinely executed at tier 0. Also:
// the mass matrix applied to the nodal values of a fixed polynomial
// agrees between 1, 2 and 3 ranks, dof by dof, matched by the dof's own
// GLOBAL key (DofMap::local_index_of_global's own inverse of
// local_to_global()).

#include <cmath>
#include <cstdint>
#include <limits>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "emulated_ranks.hpp"
#include "multirank_shared_bodies.hpp"

namespace {

using fuse::physics::fe::AlgebraicSystem;
using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::CellFamily;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::element_mass_matrix;
using fuse::physics::fe::FEBase;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::GeometryVariant;
using fuse::physics::fe::ParallelEnvironment;
using fuse::physics::fe::Variable;
using fuse::physics::spatial::EntityHandle;
using fuse::physics::spatial::Mesh;
using fuse::linalg::Triplet;
using fuse::test::BoxPartitionSpec;
using fuse::test::build_box_slab;

ParallelEnvironment assembling_environment_of(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = fuse::test::emulated_exchanger_factory(reducer);
  return environment;
}

TEST(MultirankAssemblyEmulatedRanksTest, MeshOwnershipMatchesTheGlobalBoxOn2And3Ranks) {
  for (const int size : {2, 3}) {
    for (const unsigned dimension : {2u, 3u}) {
      BoxPartitionSpec spec;
      spec.dimension = dimension;
      spec.elements_per_axis_per_rank = 2;
      spec.elements_per_axis_lateral = 2;
      const auto outcome = fuse::test::run_emulated_ranks(
          size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
            fuse::test::mesh_ownership_body(rank, size, spec, reducer);
          });
      ASSERT_TRUE(outcome.ok()) << "size " << size << " dimension " << dimension << "\n" << outcome.describe();
    }
  }
}

TEST(MultirankAssemblyEmulatedRanksTest, DofMapGhostResolutionWithUnequalOwnedCountsOn2And3Ranks) {
  for (const int size : {2, 3}) {
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          fuse::test::dof_map_ghost_resolution_body(rank, size, assembling_environment_of(reducer));
        });
    ASSERT_TRUE(outcome.ok()) << "size " << size << "\n" << outcome.describe();
  }
}

TEST(MultirankAssemblyEmulatedRanksTest, GlobalMassMatrixIdentityOn2And3RanksIn2DAnd3D) {
  for (const int size : {2, 3}) {
    for (const unsigned dimension : {2u, 3u}) {
      BoxPartitionSpec spec;
      spec.dimension = dimension;
      spec.elements_per_axis_per_rank = 2;
      spec.elements_per_axis_lateral = 2;
      const auto outcome = fuse::test::run_emulated_ranks(
          size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
            fuse::test::mass_matrix_global_identity_body(rank, size, spec, assembling_environment_of(reducer));
          });
      ASSERT_TRUE(outcome.ok()) << "size " << size << " dimension " << dimension << "\n" << outcome.describe();
    }
  }
}

// MassMatrixAppliedToANodalFunctionAgreesAcross1And2And3Ranks -- the
// product M v at every dof, v the nodal values of sin(x + 2y + 3z), on the
// same global box split into 1, 2 and 3 slabs, matched between partitions
// by the global index of the dof (the partitions number the vertices of
// the global box identically, asserted by physics.box_partition).
//
// BOUND. Every element matrix is computed from the same vertex coordinates
// by the same operations in every partition, so the element entries
// m^e_ij are identical; only the order of the sums differs. The value at
// dof i is sum_j (sum_e m^e_ij) v_j: an entry is a sum over at most E
// elements (E = 4 for bilinear quadrilaterals, 8 for trilinear hexahedra:
// the elements sharing a vertex), one product, and a sum over at most R
// columns (R = 9 and 27: the vertices of those elements). With u the unit
// roundoff, a sum of k terms in any order has an error of at most
// (k - 1) u / (1 - (k - 1) u) times the sum of the magnitudes of its terms
// (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
// section 4.2), so each computed value is within p u / (1 - p u) of the
// exact one times S_i = sum_j sum_e |m^e_ij| |v_j|, with
// p = (E - 1) + 1 + (R - 1), and two partitions differ by at most twice
// that. The entries of the mass matrix of these elements are positive, so
// S_i is the product of M with the nodal values |v_j|, computed here on
// one rank (its own rounding changes the bound by a factor 1 + O(p u)).
double smooth_value(const fuse::physics::Point& p) { return std::sin(p.x + 2.0 * p.y + 3.0 * p.z); }

std::map<std::int64_t, double> run_mass_apply(int size, unsigned dimension, bool magnitudes = false) {
  // The GLOBAL box stays the SAME size at every rank count (6 elements
  // along the split axis, divisible by 1, 2 and 3) -- box_partition.hpp's
  // own elements_per_axis_per_rank is a PER-RANK share, so it must shrink
  // as size grows for the global box being compared to stay fixed.
  constexpr unsigned kGlobalSplitElements = 6;
  BoxPartitionSpec spec;
  spec.dimension = dimension;
  spec.elements_per_axis_per_rank = kGlobalSplitElements / static_cast<unsigned>(size);
  spec.elements_per_axis_lateral = 2;
  std::vector<std::map<std::int64_t, double>> per_rank(static_cast<std::size_t>(size));
  const auto outcome = fuse::test::run_emulated_ranks(
      size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        const Mesh mesh = build_box_slab(rank, size, spec);
        BasisRegistry registry;
        const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
        const auto environment = assembling_environment_of(reducer);
        const DofMap dof_map(mesh, {u}, registry, environment);
        const AlgebraicSystem system(mesh, dof_map, environment);

        const auto cell_family = dimension == 2 ? CellFamily::Quadrilateral : CellFamily::Hexahedron;
        const auto geometry_variant = dimension == 2 ? GeometryVariant::Quad4 : GeometryVariant::Hex8;
        const auto basis = registry.create({cell_family, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
        FEBase fe(mesh, geometry_variant, basis, /*quadrature_degree=*/4);

        const auto matrix = system.assemble_matrix(
            [&](EntityHandle element, const std::vector<std::int64_t>& indices, std::vector<Triplet>& out) {
              const auto local = element_mass_matrix(fe, element);
              const std::size_t n = indices.size();
              for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) out.push_back(Triplet{indices[i], indices[j], local[i * n + j]});
            });
        if (!matrix.ok()) throw std::runtime_error("assemble_matrix: " + matrix.error().message);

        auto v = system.new_vector_for(matrix.value());
        v.set_zero();
        // dof_indices() gives the GLOBAL index of each element's own
        // local dofs directly, in the SAME order as the element's own
        // vertex connectivity (a single-variable P1 basis's one dof
        // per vertex); DofMap::local_index_of_global translates each
        // to where this rank's own DistVector stores it, so v is filled
        // by the dof's own PHYSICAL position (Mesh::vertex_positions())
        // with no assumption that vertex order equals dof order beyond
        // what dof_indices() states.
        std::vector<std::int64_t> indices;
        for (fuse::physics::spatial::EntityHandle element = 1; element <= mesh.n_elements(); ++element) {
          dof_map.dof_indices(element, indices);
          const auto& connectivity = mesh.element_connectivity(element);
          for (std::size_t k = 0; k < indices.size(); ++k) {
            const auto local_index = dof_map.local_index_of_global(indices[k]);
            const auto p = mesh.vertex_positions().at(connectivity[k] - 1);
            v.data()[static_cast<std::size_t>(local_index)] = magnitudes ? std::fabs(smooth_value(p)) : smooth_value(p);
          }
        }

        auto mv = system.new_vector_for(matrix.value());
        const auto applied = matrix.value().apply(v, mv);
        if (!applied.ok()) throw std::runtime_error("apply: " + applied.error().message);

        for (std::size_t i = 0; i < mv.owned_size(); ++i) {
          const auto global = dof_map.first_owned_dof() + static_cast<std::int64_t>(i);
          per_rank[static_cast<std::size_t>(rank)][global] = mv.data()[i];
        }
      });
  if (!outcome.ok()) throw std::runtime_error("run_mass_apply(size=" + std::to_string(size) + "): " + outcome.describe());
  std::map<std::int64_t, double> merged;
  for (const auto& m : per_rank)
    for (const auto& [gid, value] : m) merged[gid] = value;
  return merged;
}

TEST(MultirankAssemblyEmulatedRanksTest, MassMatrixAppliedToANodalFunctionAgreesAcross1And2And3Ranks) {
  for (const unsigned dimension : {2u, 3u}) {
    const auto reference = run_mass_apply(1, dimension);
    const auto magnitude = run_mass_apply(1, dimension, /*magnitudes=*/true);
    const double sharing = dimension == 2 ? 4.0 : 8.0;
    const double columns = dimension == 2 ? 9.0 : 27.0;
    const double p = (sharing - 1.0) + 1.0 + (columns - 1.0);
    const double u = 0.5 * std::numeric_limits<double>::epsilon();
    for (const int size : {2, 3}) {
      const auto candidate = run_mass_apply(size, dimension);
      ASSERT_EQ(candidate.size(), reference.size()) << "dimension " << dimension << " size " << size;
      double largest_ratio = 0.0;
      for (const auto& [gid, ref_value] : reference) {
        ASSERT_TRUE(candidate.count(gid)) << "dimension " << dimension << " size " << size << " gid " << gid;
        const double bound = 2.0 * p * u / (1.0 - p * u) * magnitude.at(gid);
        const double difference = std::fabs(candidate.at(gid) - ref_value);
        EXPECT_LE(difference, bound) << "dimension " << dimension << " size " << size << " gid " << gid;
        if (bound > 0.0) largest_ratio = std::max(largest_ratio, difference / bound);
      }
      std::cout << "[ PARTITION ] dimension " << dimension << ", " << size << " ranks: largest difference / bound = "
                << largest_ratio << " over " << reference.size() << " dofs\n";
    }
  }
}

}  // namespace
