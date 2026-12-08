// SPDX-License-Identifier: BSD-3-Clause
// fuse_physics::fe::DiffusionReactionSystem, STEADY part, on 1, 2 and 3
// emulated ranks (test/support/emulated_ranks.hpp): assemble_residual's
// identity-row override and the accumulated spatial operator are LOCAL-
// indexed throughout (DofMap::local_index_of_global); a Dirichlet dof's
// own identity row (assemble_approximate_jacobian) is emitted once
// GLOBALLY, by the rank that OWNS it; l2_error's quadrature sum is
// reduced across ranks before the square root; the steady manufactured-
// solution study of diffusion_reaction_steady_order_test.cpp's own
// problem reaches the same discrete solution on 1, 2 and 3 ranks, with and
// without Jacobi and SSOR preconditioners built from the distributed
// Jacobian, whose Dirichlet rows are exact identity rows; the TRANSIENT
// entry points (rhs, mass, explicit_rhs, as_temporal_problem, as_
// explicit_form_temporal_problem) and the std::vector overloads of
// l2_error/project_initial_condition refuse E-PHYSICS-DRS-SPAN-MPI-
// NOT-SUPPORTED, agreed across every rank, on more than one rank.

#include "fuse_physics/fe/diffusion_reaction_system.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "fuse/base/error.hpp"

#include "box_partition.hpp"
#include "diffusion_reaction_steady_order.hpp"
#include "emulated_ranks.hpp"
#include "fuse/linalg/preconditioner.hpp"
#include "fuse/num/newton_krylov.hpp"
#include "fuse_physics/fe/basis.hpp"

namespace {

using fuse::physics::Point;
using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::BoundaryCondition;
using fuse::physics::fe::BoundaryId;
using fuse::physics::fe::CellFamily;
using fuse::physics::fe::DiffusionReactionCoefficients;
using fuse::physics::fe::DiffusionReactionSystem;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::GeometryVariant;
using fuse::physics::fe::ParallelEnvironment;
using fuse::physics::fe::Variable;
using fuse::physics::spatial::Domain;
using fuse::physics::spatial::Mesh;
using fuse::physics::spatial::Shape;
using fuse::test::BoxPartitionSpec;
using fuse::test::build_box_slab;

ParallelEnvironment environment_of(const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
  ParallelEnvironment environment;
  environment.reducer = reducer;
  environment.make_exchanger = fuse::test::emulated_exchanger_factory(reducer);
  return environment;
}

constexpr double kPi = 3.14159265358979323846;
constexpr double kAlpha = 0.5;

// -Laplacian(u) + alpha u^2 = f, u = 0 on the whole boundary,
// u = prod_k sin(pi x_k) -- diffusion_reaction_steady_order.hpp's own
// problem, degree 1 only (box_partition.hpp builds Quad4/Hex8 meshes,
// one dof per vertex).
double exact(unsigned dimension, const Point& p) {
  double u = std::sin(kPi * p.x) * std::sin(kPi * p.y);
  if (dimension == 3) u *= std::sin(kPi * p.z);
  return u;
}

struct MultirankLevelResult {
  double l2_error = 0.0;
  /// steady_order_study::algebraic_l2_bound for the state the solve stopped
  /// at: the L2 distance to the exact discrete solution is at most this.
  double algebraic_bound = 0.0;
  fuse::num::NewtonResult newton;
};

// Builds and solves the steady problem on `rank` of `size` emulated
// ranks, over a box_partition.hpp slab whose GLOBAL split-axis element
// count is `global_split` regardless of `size` (so 1, 2 and 3 ranks
// solve the IDENTICAL global discretisation, matching
// multirank_assembly_emulated_ranks_test.cpp's own convention).
// `kind` selects no preconditioner, Jacobi, or SSOR.
enum class PrecondKind { None, Jacobi, Ssor };

// Total GMRES iterations across every Newton step -- NewtonResult's own
// `trace` of per-step NewtonIterationRecord, each carrying its own
// `gmres_iterations`.
int total_gmres_iterations(const fuse::num::NewtonResult& newton) {
  int total = 0;
  for (const auto& step : newton.trace) total += static_cast<int>(step.gmres_iterations);
  return total;
}

/// Called with the initialised system in place of the solve, when given.
using SystemProbe = std::function<void(DiffusionReactionSystem&, const DofMap&)>;

MultirankLevelResult solve_level_multirank(unsigned dimension, unsigned global_split, int rank, int size,
                                            const std::shared_ptr<const fuse::linalg::Reducer>& reducer,
                                            PrecondKind kind, const SystemProbe& probe = {}) {
  BoxPartitionSpec spec;
  spec.dimension = dimension;
  spec.elements_per_axis_per_rank = global_split / static_cast<unsigned>(size);
  // The LATERAL extent is every rank's own FULL share (this partitioner's
  // own slab convention: no rank splits it), so it must stay FIXED at
  // the global split count regardless of how many ranks divide the
  // SPLIT axis -- deriving it from elements_per_axis_per_rank instead
  // would shrink the GLOBAL mesh's own lateral resolution as size grows,
  // comparing different discretisations instead of the SAME one.
  spec.elements_per_axis_lateral = global_split;
  if (spec.elements_per_axis_per_rank == 0) throw std::invalid_argument("global_split must be a multiple of size");
  const Mesh mesh = build_box_slab(rank, size, spec);
  const auto environment = environment_of(reducer);

  BasisRegistry registry;
  const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
  const DofMap dof_map(mesh, {u}, registry, environment);
  const Domain domain(dimension, dimension == 2 ? Shape::Square : Shape::Cube, 1.0, 1.0, dimension == 2 ? 0.0 : 1.0,
                      false);
  const auto cell_family = dimension == 2 ? CellFamily::Quadrilateral : CellFamily::Hexahedron;
  const auto basis = registry.create({cell_family, FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG});
  DiffusionReactionSystem system(mesh, domain, dof_map, basis,
                                 dimension == 2 ? GeometryVariant::Quad4 : GeometryVariant::Hex8,
                                 /*quadrature_degree=*/4, environment);
  DiffusionReactionCoefficients coefficients;
  coefficients.reaction = [](const Point&, double v) { return kAlpha * v * v; };
  coefficients.reaction_derivative = [](const Point&, double v) { return 2.0 * kAlpha * v; };
  system.set_coefficients(coefficients);
  system.set_forcing([dimension](const Point& p, double) {
    const double v = exact(dimension, p);
    return dimension * kPi * kPi * v + kAlpha * v * v;
  });
  std::vector<BoundaryId> sides{BoundaryId::XMin, BoundaryId::XMax, BoundaryId::YMin, BoundaryId::YMax};
  if (dimension == 3) sides.insert(sides.end(), {BoundaryId::ZMin, BoundaryId::ZMax});
  for (const auto id : sides)
    system.set_boundary_condition(id, BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
  system.initialize();
  if (probe) {
    probe(system, dof_map);
    return {};
  }

  auto x = system.new_vector();
  x.set_zero();
  fuse::num::NewtonKrylovOptions options;
  options.rtol = 1e-10;
  options.gmres.restart = 200;
  options.gmres.max_iterations = 4000;

  std::optional<fuse::linalg::JacobiPreconditioner> jacobi;
  std::optional<fuse::linalg::SsorPreconditioner> ssor;
  const fuse::num::RefreshPreconditionerFn refresh = [&](const fuse::linalg::DistVector& xv,
                                                          const fuse::linalg::DistVector&) -> fuse::Result<void> {
    if (kind == PrecondKind::None) return fuse::Result<void>::success();
    auto jacobian = system.assemble_approximate_jacobian(xv);
    if (!jacobian.ok()) return jacobian.error();
    if (kind == PrecondKind::Jacobi) {
      auto built = fuse::linalg::JacobiPreconditioner::from_matrix(jacobian.value());
      if (!built.ok()) return built.error();
      jacobi = std::move(built.value());
    } else {
      auto built = fuse::linalg::SsorPreconditioner::from_matrix(jacobian.value(), /*omega=*/1.0);
      if (!built.ok()) return built.error();
      ssor = std::move(built.value());
    }
    return fuse::Result<void>::success();
  };
  const fuse::num::PreconditionerApplyFn apply = [&](fuse::linalg::DistVector& r,
                                                      fuse::linalg::DistVector& z) -> fuse::Result<void> {
    if (kind == PrecondKind::Jacobi) return jacobi->apply(r, z);
    if (kind == PrecondKind::Ssor) return ssor->apply(r, z);
    z.copy_from(r);
    return fuse::Result<void>::success();
  };

  const auto solved = fuse::num::solve(
      [&](fuse::linalg::DistVector& xv, fuse::linalg::DistVector& fv) { return system.assemble_residual(xv, fv); }, x,
      apply, refresh, options);
  if (!solved.ok()) throw std::runtime_error("steady solve failed: " + solved.error().message);

  MultirankLevelResult out;
  out.newton = solved.value();
  EXPECT_TRUE(fuse::num::is_converged(out.newton.status))
      << "rank " << rank << " of " << size << ": " << fuse::num::to_cstring(out.newton.status);
  out.l2_error = system.l2_error(x, 0.0, [dimension](const Point& p, double) { return exact(dimension, p); });
  // The premise of the algebraic bound that the Dirichlet values of the
  // state are exactly zero, on the dofs this rank owns, and the largest
  // nodal magnitude over all ranks.
  const std::size_t owned = x.owned_size();
  for (const auto& d : system.boundary_conditions().dirichlet_dofs()) {
    const std::size_t local = dof_map.local_index_of_global(d.dof);
    if (local < owned) EXPECT_EQ(x.data()[local], 0.0) << "Dirichlet dof " << d.dof;
  }
  double max_nodal = 0.0;
  for (std::size_t i = 0; i < owned; ++i) max_nodal = std::max(max_nodal, std::fabs(x.data()[i]));
  max_nodal = reducer->max(max_nodal);
  out.algebraic_bound = steady_order_study::algebraic_l2_bound(dimension, /*degree=*/1, 1.0 / global_split,
                                                               out.newton.final_residual_norm, max_nodal);
  return out;
}

// SteadyMmsL2ErrorAgreesAcross1And2And3RanksWithRecordedNewtonAndGmresCounts
// -- the manufactured problem of diffusion_reaction_steady_order.hpp on one
// global mesh, solved on 1, 2 and 3 ranks. The discrete problem is the same
// for every partition, so the L2 errors differ only by how far each
// Newton iteration stopped from the exact discrete solution u_h: with e_p
// the error of the p-rank state x_p against the exact solution u,
//   |e_p - e_1| <= ||x_p - x_1|| <= ||x_p - u_h|| + ||x_1 - u_h||
//               <= algebraic_l2_bound(x_p) + algebraic_l2_bound(x_1),
// each bound computed from that solve's final residual norm. (The rounding
// of the residual evaluation itself is not in the bound; it is of the
// order of the unit roundoff against a bound of the order of the Newton
// tolerance, and the measured ratio printed below shows the margin.)
// Newton and GMRES counts are printed, not asserted: the reductions of a
// partitioned vector round differently, and the counts can differ by one.
TEST(DiffusionReactionSystemEmulatedRanksTest,
     SteadyMmsL2ErrorAgreesAcross1And2And3RanksWithRecordedNewtonAndGmresCounts) {
  for (const unsigned dimension : {2u, 3u}) {
    constexpr unsigned kGlobalSplit = 6;
    double reference_l2 = 0.0, reference_bound = 0.0;
    for (const int size : {1, 2, 3}) {
      std::vector<double> local_l2(static_cast<std::size_t>(size), 0.0), local_bound(static_cast<std::size_t>(size), 0.0);
      std::vector<int> local_newton(static_cast<std::size_t>(size), 0), local_gmres(static_cast<std::size_t>(size), 0);
      const auto outcome = fuse::test::run_emulated_ranks(
          size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
            const auto result = solve_level_multirank(dimension, kGlobalSplit, rank, size, reducer, PrecondKind::None);
            local_l2[static_cast<std::size_t>(rank)] = result.l2_error;
            local_bound[static_cast<std::size_t>(rank)] = result.algebraic_bound;
            local_newton[static_cast<std::size_t>(rank)] = result.newton.iterations;
            local_gmres[static_cast<std::size_t>(rank)] = total_gmres_iterations(result.newton);
          });
      ASSERT_TRUE(outcome.ok()) << "dimension " << dimension << " size " << size << "\n" << outcome.describe();
      // l2_error is already the GLOBAL (reduced) value on every rank;
      // every rank's own copy must agree exactly (same reduction, same
      // inputs, computed identically everywhere).
      for (int r = 1; r < size; ++r)
        ASSERT_EQ(local_l2[static_cast<std::size_t>(r)], local_l2[0]) << "dimension " << dimension << " size " << size;
      std::cout << "[ MMS multirank ] dimension " << dimension << " size " << size << " l2_error=" << local_l2[0]
                << " newton(rank0)=" << local_newton[0] << " gmres(rank0)=" << local_gmres[0] << "\n";
      if (size == 1) {
        reference_l2 = local_l2[0];
        reference_bound = local_bound[0];
      } else {
        const double bound = local_bound[0] + reference_bound;
        const double difference = std::fabs(local_l2[0] - reference_l2);
        EXPECT_LE(difference, bound) << "dimension " << dimension << " size " << size;
        std::cout << "[ MMS multirank ] dimension " << dimension << " size " << size
                  << " |l2_error - l2_error(1 rank)| = " << difference << ", bound " << bound << "\n";
      }
    }
  }
}

std::string gmres_counts(const fuse::num::NewtonResult& newton) {
  std::string text;
  for (const auto& step : newton.trace) text += " " + std::to_string(step.gmres_iterations);
  return text;
}

// JacobiAndSsorPreconditionedSolvesReachTheUnpreconditionedSolutionOn2And3Ranks
// -- the 3-D problem above with a Jacobi and an SSOR preconditioner built
// from assemble_approximate_jacobian on 2 and 3 ranks. JacobiPreconditioner
// scales each owned row by its diagonal entry and is the same operator on
// any partition. SsorPreconditioner sweeps over the diagonal block of each
// rank only, so across ranks it is block Jacobi with SSOR inside each
// block, a different operator for each partition.
//
// A right preconditioner does not change the solution of the linear
// system, so each preconditioned solve stops near the same discrete
// solution as the unpreconditioned one; the assertion is the bound of the
// test above, between the preconditioned and the unpreconditioned state on
// the same partition. GMRES counts per Newton step are printed, not
// asserted. On this mesh (125 interior dofs) they do not order the
// preconditioners: the forcing term of the inexact Newton iteration
// depends on how far each linear solve overshoots its tolerance, and the
// iteration takes three steps in some cases and four in others (measured:
// SSOR on 3 ranks takes 2, 4, 9 and 29 iterations over four steps where
// the unpreconditioned solve takes 1, 5 and 12 over three).
TEST(DiffusionReactionSystemEmulatedRanksTest,
     JacobiAndSsorPreconditionedSolvesReachTheUnpreconditionedSolutionOn2And3Ranks) {
  constexpr unsigned kGlobalSplit = 6;
  for (const int size : {2, 3}) {
    MultirankLevelResult baseline;
    const auto baseline_outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          const auto result = solve_level_multirank(3u, kGlobalSplit, rank, size, reducer, PrecondKind::None);
          if (rank == 0) baseline = result;
        });
    ASSERT_TRUE(baseline_outcome.ok()) << "size " << size << "\n" << baseline_outcome.describe();
    for (const auto kind : {PrecondKind::Jacobi, PrecondKind::Ssor}) {
      MultirankLevelResult preconditioned;
      const auto outcome = fuse::test::run_emulated_ranks(
          size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
            const auto result = solve_level_multirank(3u, kGlobalSplit, rank, size, reducer, kind);
            if (rank == 0) preconditioned = result;
          });
      ASSERT_TRUE(outcome.ok()) << "size " << size << " kind " << static_cast<int>(kind) << "\n" << outcome.describe();
      const double bound = preconditioned.algebraic_bound + baseline.algebraic_bound;
      const double difference = std::fabs(preconditioned.l2_error - baseline.l2_error);
      EXPECT_LE(difference, bound) << "size " << size << " kind " << static_cast<int>(kind);
      std::cout << "[ PRECOND multirank ] size " << size << (kind == PrecondKind::Jacobi ? " Jacobi" : " SSOR")
                << ": gmres per Newton step" << gmres_counts(preconditioned.newton) << " (unpreconditioned"
                << gmres_counts(baseline.newton) << "); |l2_error difference| = " << difference << ", bound " << bound
                << "\n";
    }
  }
}

// TheAssembledJacobianHasExactlyTheIdentityRowAtEveryDirichletDof -- the
// row of a Dirichlet dof in assemble_approximate_jacobian is the identity
// row, emitted once by the rank that owns the dof. A rank that sees the
// dof as a ghost emits nothing for it, and no element contributes to the
// row. The product J v at an owned Dirichlet dof is then 1.0 * v there,
// exactly; a second identity entry, from another rank or another element,
// would double it. v is 1 + (g mod 7) / 4 at global dof g: nonzero
// everywhere, so a doubled entry cannot hide behind a zero operand (a
// projection of a function would be zero at these dofs, where the
// boundary value is). The number of Dirichlet dofs checked, summed over
// the ranks, is the number of vertices on the boundary of the 6 x 6 x 6
// box, 7^3 - 5^3 = 218, so the check does not pass on an empty set.
TEST(DiffusionReactionSystemEmulatedRanksTest, TheAssembledJacobianHasExactlyTheIdentityRowAtEveryDirichletDof) {
  for (const int size : {1, 2, 3}) {
    std::mutex mutex;
    std::size_t checked = 0, wrong = 0;
    const auto outcome = fuse::test::run_emulated_ranks(
        size, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
          (void)solve_level_multirank(
              3u, 6, rank, size, reducer, PrecondKind::None, [&](DiffusionReactionSystem& system, const DofMap& dof_map) {
                auto x = system.new_vector(), product = system.new_vector();
                system.project_initial_condition([](const Point& p) { return 0.3 + std::sin(p.x + 2 * p.y + 3 * p.z); }, x);
                auto jacobian = system.assemble_approximate_jacobian(x);
                if (!jacobian.ok()) throw std::runtime_error(jacobian.error().message);
                // The operand carries the ghost pattern of the matrix, which
                // is not that of the dof map: a row owned here can couple to
                // a dof no element of this rank touches.
                const auto environment = environment_of(reducer);
                const std::size_t owned = x.owned_size();
                fuse::linalg::DistVector operand(
                    owned, environment.make_exchanger(jacobian.value().ghost_pattern(), owned), environment.reducer);
                std::vector<double> v(owned);
                for (std::size_t i = 0; i < owned; ++i) {
                  v[i] = 1.0 + 0.25 * static_cast<double>((dof_map.first_owned_dof() + static_cast<std::int64_t>(i)) % 7);
                  operand.data()[i] = v[i];
                }
                if (auto r = jacobian.value().apply(operand, product); !r.ok()) throw std::runtime_error(r.error().message);
                std::size_t my_checked = 0, my_wrong = 0;
                for (const auto& d : system.boundary_conditions().dirichlet_dofs()) {
                  const std::size_t local = dof_map.local_index_of_global(d.dof);
                  if (local >= owned) continue;
                  ++my_checked;
                  if (product.data()[local] != v[local]) ++my_wrong;
                }
                std::lock_guard<std::mutex> lock(mutex);
                checked += my_checked;
                wrong += my_wrong;
              });
        });
    ASSERT_TRUE(outcome.ok()) << "size " << size << "\n" << outcome.describe();
    EXPECT_EQ(checked, 218u) << "size " << size;
    EXPECT_EQ(wrong, 0u) << "size " << size;
  }
}

// TransientEntryPointsRefuseByCodeOnEveryRankWhenTheDofMapSpansMoreThanOne
// -- rhs, mass, explicit_rhs, as_temporal_problem and as_explicit_form_
// temporal_problem each refuse E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED,
// agreed (fuse::linalg::agree_outcome) so no rank is left waiting in a
// later collective call, on a DofMap spanning more than one rank; the
// std::vector overloads of l2_error and project_initial_condition
// refuse identically, for the SAME underlying reason (a GLOBAL-sized
// flat buffer addressed by a GLOBAL dof number is not a per-rank handle
// at all on more than one rank).
TEST(DiffusionReactionSystemEmulatedRanksTest, TransientEntryPointsRefuseByCodeOnEveryRankWhenTheDofMapSpansMoreThanOne) {
  constexpr int kSize = 2;
  BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = 2;
  spec.elements_per_axis_lateral = 2;
  const auto outcome = fuse::test::run_emulated_ranks(
      kSize, [&](int rank, const std::shared_ptr<const fuse::linalg::Reducer>& reducer) {
        const Mesh mesh = build_box_slab(rank, kSize, spec);
        const auto environment = environment_of(reducer);
        BasisRegistry registry;
        const Variable u{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
        const DofMap dof_map(mesh, {u}, registry, environment);
        const Domain domain(2, Shape::Square, 1.0, 1.0, 0.0, false);
        const auto basis = registry.create({CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1,
                                            BasisContinuity::cG});
        DiffusionReactionSystem system(mesh, domain, dof_map, basis, GeometryVariant::Quad4, 4, environment);
        system.set_boundary_condition(BoundaryId::XMin,
                                      BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        system.set_boundary_condition(BoundaryId::XMax,
                                      BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        system.set_boundary_condition(BoundaryId::YMin,
                                      BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        system.set_boundary_condition(BoundaryId::YMax,
                                      BoundaryCondition::steady_dirichlet([](const Point&, double) { return 0.0; }));
        system.initialize();

        std::vector<double> y(static_cast<std::size_t>(dof_map.n_dofs()), 0.0), out(y.size(), 0.0), projected;
        auto refusal_of = [](const std::function<void()>& f) -> std::string {
          try {
            f();
          } catch (const fuse::InvalidArgument& e) {
            return e.what();
          }
          return "";
        };
        const std::vector<std::string> refusals{
            refusal_of([&] { (void)system.rhs(0.0, y, out); }),
            refusal_of([&] { (void)system.mass(y, out); }),
            refusal_of([&] { (void)system.explicit_rhs(0.0, y, out); }),
            refusal_of([&] { (void)system.as_temporal_problem(); }),
            refusal_of([&] { (void)system.as_explicit_form_temporal_problem(); }),
            refusal_of([&] { (void)system.l2_error(y, 0.0, [](const Point&, double) { return 0.0; }); }),
            refusal_of([&] { system.project_initial_condition([](const Point&) { return 0.0; }, projected); }),
        };
        for (std::size_t i = 0; i < refusals.size(); ++i)
          EXPECT_NE(refusals[i].find("E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED"), std::string::npos)
              << "rank " << rank << " call " << i << ": " << refusals[i];
      });
  EXPECT_TRUE(outcome.communicator_failure.empty()) << outcome.communicator_failure;
  for (int rank = 0; rank < kSize; ++rank) EXPECT_TRUE(outcome.error[static_cast<std::size_t>(rank)].empty());
}

}  // namespace
