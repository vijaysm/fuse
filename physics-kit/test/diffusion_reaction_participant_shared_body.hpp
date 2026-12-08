// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// The ONE body diffusion_reaction_participant_emulated_ranks_test.cpp (tier
// 0, run_emulated_ranks) and diffusion_reaction_participant_mpi_test.cpp
// (RANKS 2 3, a real communicator) both call -- the SAME shared-body split
// physics_assembly_mpi_test.cpp/multirank_assembly_emulated_ranks_test.cpp
// already use for the global mass matrix check. Builds the SAME global
// partition (box_partition.hpp) DiffusionReactionParticipant's own steady
// evaluate_residual() is checked against, and bounds how much two
// independently rank-partitioned solves of the IDENTICAL discrete problem
// may legitimately disagree.
//
// THE BOUND. evaluate_residual()'s own `residual_out[0]` is mean(x), the
// arithmetic mean of the converged dof vector x -- a EUCLIDEAN inner
// product with the all-ones vector divided by n_dofs, so by Cauchy-Schwarz
// |mean(e)| <= ||e||_2 / sqrt(n_dofs) for the error e = x - x_exact. Since
// x solves the assembled SPD system K x = b to within a Newton-Krylov
// residual (K x - b =: F(x), ||F(x)||_2 the converged `final_residual_norm`)
// and K x_exact = b exactly, e = K^{-1} F(x), so ||e||_2 <=
// ||F(x)||_2 / lambda_min(K) -- lambda_min(K) the smallest ALGEBRAIC
// (Euclidean) eigenvalue of the assembled matrix, bounded below by
// (CONTINUOUS coercivity constant) * (Q1 mass matrix's own smallest
// algebraic eigenvalue), the generalised-eigenvalue argument standard to
// FEM a priori error analysis. The mass-matrix factor
// (c*h)^dimension, c = 1/3 for degree 1 -- reused verbatim from
// diffusion_reaction_steady_order.hpp's own algebraic_l2_bound(), since it
// is a property of the Q1 MASS MATRIX alone, independent of this
// problem's own reaction/boundary data.
//
// THE CONTINUOUS COERCIVITY CONSTANT is this problem's own: a unit square,
// homogeneous Dirichlet on two opposite sides (YMin, YMax) and one more
// (XMin), homogeneous Robin (diffusion * du/dn + robin_coefficient * u = 0)
// on the fourth (XMax, this test's own `coupling_boundary`) -- the equation
// the error e itself satisfies, `coupled_`'s inhomogeneous reference
// cancelling out of e = x - x_exact. Separating variables, the Y factor is
// the familiar all-Dirichlet sin(n pi y), smallest eigenvalue pi^2; the X
// factor solves X(0) = 0, X'(1) + robin_coefficient * X(1) = 0 (diffusion
// = 1), giving X(x) = sin(sqrt(mu) x) with sqrt(mu) cos(sqrt(mu)) +
// robin_coefficient sin(sqrt(mu)) = 0, i.e. tan(sqrt(mu)) =
// -sqrt(mu)/robin_coefficient -- SOLVED HERE BY BISECTION on its one root
// in (pi/2, pi) (tan(k) -> -infinity as k -> pi/2+, tan(k) -> 0- as
// k -> pi-, so f(k) = tan(k) + k/robin_coefficient crosses zero exactly
// once there for any robin_coefficient > 0), not asserted from a table.

#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "box_partition.hpp"
#include "fuse/base/rational.hpp"
#include "fuse_physics/coupling/diffusion_reaction_participant.hpp"

namespace fuse::test {

constexpr double kParticipantPi = 3.14159265358979323846;

/// The smallest root of tan(k) = -k / robin_coefficient in (pi/2, pi):
/// the X-direction eigenvalue of the Dirichlet(x=0)/Robin(x=1,
/// coefficient robin_coefficient, diffusion 1) Sturm-Liouville problem.
inline double robin_dirichlet_x_eigenvalue(double robin_coefficient) {
  if (!(robin_coefficient > 0.0)) throw std::invalid_argument("robin_coefficient must be positive");
  const auto f = [&](double k) { return std::tan(k) + k / robin_coefficient; };
  double lo = kParticipantPi / 2.0 + 1e-9, hi = kParticipantPi - 1e-9;
  double f_lo = f(lo);
  for (int iteration = 0; iteration < 200; ++iteration) {
    const double mid = 0.5 * (lo + hi);
    const double f_mid = f(mid);
    if ((f_mid > 0.0) == (f_lo > 0.0)) {
      lo = mid;
      f_lo = f_mid;
    } else {
      hi = mid;
    }
  }
  const double k = 0.5 * (lo + hi);
  return k * k;
}

/// The 2-D mixed Dirichlet/Robin coercivity constant this test's own
/// boundary conditions give (this file's own header comment above).
inline double participant_coercivity_2d(double robin_coefficient) {
  return robin_dirichlet_x_eigenvalue(robin_coefficient) + kParticipantPi * kParticipantPi;
}

/// Bound on |mean(x) - mean(x_exact)| for a converged solve with the given
/// `residual_norm`, element size `h` and `n_dofs` global degrees of
/// freedom -- this file's own header comment derives it.
inline double participant_mean_bound(double residual_norm, double h, std::int64_t n_dofs, double robin_coefficient) {
  constexpr double kQ1MassEigenvalueConstant = 1.0 / 3.0;  // degree 1 -- diffusion_reaction_steady_order.hpp's own c
  const double coercivity = participant_coercivity_2d(robin_coefficient);
  const double lambda_min_mass = (kQ1MassEigenvalueConstant * h) * (kQ1MassEigenvalueConstant * h);  // dimension 2
  const double lambda_min_k = coercivity * lambda_min_mass;
  const double e_l2 = residual_norm / lambda_min_k;
  return e_l2 / std::sqrt(static_cast<double>(n_dofs));
}

inline fuse::physics::fe::DiffusionReactionParticipantConfig participant_shared_config() {
  fuse::physics::fe::DiffusionReactionParticipantConfig cfg;
  cfg.diffusion = 1.0;
  cfg.reaction_rate = 0.0;
  cfg.coupling_boundary = fuse::physics::fe::BoundaryId::XMax;
  cfg.robin_coefficient = 1.0;
  cfg.dirichlet_value = 0.0;
  return cfg;
}

struct ParticipantResidualResult {
  double mean = 0.0;
  double bound = 0.0;  ///< this rank count's own algebraic error bound on `mean`
};

/// Builds this `rank`-of-`size` slab of the SAME global partition
/// (box_partition.hpp) for `global_split` elements per axis, solves
/// evaluate_residual() with `interface_in = 2.0` and returns the
/// converged mean together with its own algebraic error bound.
inline ParticipantResidualResult participant_residual_body(int rank, int size, unsigned global_split,
                                                            const fuse::physics::fe::ParallelEnvironment& environment) {
  BoxPartitionSpec spec;
  spec.dimension = 2;
  spec.elements_per_axis_per_rank = global_split / static_cast<unsigned>(size);
  spec.elements_per_axis_lateral = global_split;
  const auto mesh = build_box_slab(rank, size, spec);

  const auto config = participant_shared_config();
  fuse::physics::fe::DiffusionReactionParticipant participant("p", config, mesh, environment);
  fuse::StepContext ctx;
  ctx.t_begin = fuse::Rational{0, 1};
  ctx.t_end = fuse::Rational{1, 1};
  double residual = 0.0;
  const double interface_in = 2.0;
  const auto r = participant.evaluate_residual(ctx, std::span<const double>(&interface_in, 1),
                                               std::span<double>(&residual, 1));
  if (!r.ok()) {
    throw std::runtime_error("evaluate_residual failed on rank " + std::to_string(rank) + " of " +
                             std::to_string(size) + ": " + r.error().message);
  }

  ParticipantResidualResult out;
  out.mean = residual;
  const double h = 1.0 / static_cast<double>(global_split);
  out.bound = participant_mean_bound(participant.last_residual_norm(), h, participant.dof_map().n_dofs(),
                                     config.robin_coefficient);
  return out;
}

}  // namespace fuse::test
