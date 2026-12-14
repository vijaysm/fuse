// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// One Gray-Scott species (U or V) as a single-field
/// fuse_physics::fe::DiffusionReactionSystem, coupled to its partner species
/// through a single externally-supplied scalar (set_coupled()) rather than
/// through a second DofMap variable -- the SAME split
/// diffusion_reaction_system.hpp's own header comment names:
/// "DiffusionReactionSystem...must carry exactly one scalar variable...a
/// vector-valued or multi-field DiffusionReactionSystem is out of scope
/// (gray_scott_model.h's own two-field u/v extension would be a SEPARATE
/// CLASS with this one's same shape, not built here)". This is that
/// separate class, one instance per species, exactly mirroring KARMA's own
/// architecture: upstream/karma's TransientReactionDiffusionNativeAdapter
/// wraps one TransientReactionDiffusionComponent per species, with the
/// partner's value delivered as a "coupled" input the reaction law reads
/// (karma_transient_reaction_diffusion_adapter.h, gray_scott_model.h).
///
/// REACTION LAW (Pearson 1993, as upstream/karma's GrayScottModel::reaction
/// states it):
///   reaction_u(u, v) = -u v^2 + F (1 - u)
///   reaction_v(u, v) =  u v^2 - (F + k) v
/// With the partner species frozen at its own last delivered value during
/// one call to advance_step() (the operator-splitting premise -- see
/// operator_split.hpp), reaction_u is AFFINE in u and reaction_v is
/// quadratic in v; both coefficients below carry the EXACT analytic
/// derivative (never a finite difference), matching
/// DiffusionReactionCoefficients::reaction_derivative's own contract.
///
/// MESH AND BOUNDARY. A small generated box (default 2x2 Quad4), zero-flux
/// (homogeneous Neumann) on every side: the natural condition, chosen so a
/// SPATIALLY UNIFORM initial state stays uniform under this system's own
/// semi-discrete operator for any mesh (every row of the consistent mass
/// matrix M satisfies sum_j M_ij = integral(phi_i) dV = v_i > 0 by
/// partition of unity, and the stiffness matrix's own rows sum to zero for
/// a uniform field), so sum_j M_ij u'_j = f_i(t, u) reduces EXACTLY to the
/// scalar ODE u' = reaction(u, v) at every dof, independent of the mesh --
/// this is what lets representative_state() (the dof-vector MEAN) reproduce
/// KARMA's own homogeneous_reference() (an RK4 integration of the SAME
/// scalar ODE) to the temporal discretisation's own order, with no spatial
/// discretisation error in the way. A non-uniform (spatially resolved)
/// Gray-Scott run needs a genuine two-mesh field transfer between species,
/// which the FE transfer maps track owns (not built here -- see
/// docs/dev/physics-kit.md's own "Known limits").
///
/// TIME STEPPING. advance_step() is exactly one crank_nicolson_step()
/// (crank_nicolson_step.hpp) -- the SAME trapezoidal discretisation KARMA's
/// own assemble_transient_reaction_diffusion applies, so a caller
/// replicating KARMA's own problem data (feed/kill rates, dt, final time)
/// reproduces KARMA's own TransientReactionDiffusionComponent::advance() to
/// round-off, not merely to the same temporal order.

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "fuse/base/result.hpp"
#include "fuse_physics/coupling/crank_nicolson_step.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/diffusion_reaction_system.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/spatial/domain.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace fuse::physics::fe {

enum class GrayScottSpecies { U, V };

struct GrayScottParameters {
  double diffusion_u = 0.16;
  double diffusion_v = 0.08;
  double feed_rate = 0.060;
  double kill_rate = 0.062;
};

/// One species (U or V) of the Gray-Scott system, on a single-rank mesh,
/// coupled to its partner through set_coupled(). Default-constructible
/// state: construct, then initial_state_mean() may be seeded with
/// set_uniform_state(), then advance_step() repeatedly.
class GrayScottSpeciesSystem {
 public:
  /// `elements_per_axis`: the generated box's own resolution (any value
  /// >= 1 reproduces the SAME scalar ODE for a uniform field -- see this
  /// file's own header comment -- so the default is small only to keep a
  /// single CrankNicolsonStep's dense Newton cheap).
  GrayScottSpeciesSystem(GrayScottSpecies species, GrayScottParameters parameters,
                         unsigned elements_per_axis = 2);

  /// Sets every dof to `value` and marks the system initialised (the
  /// uniform-field premise this class's own header comment derives from).
  void set_uniform_state(double value);

  /// This species' own partner value, held fixed until the next call: the
  /// operator-splitting premise (each half-step freezes the OTHER species
  /// at its last committed value). Must be called before the first
  /// advance_step().
  void set_coupled(double value);

  /// Advances this species alone from `t_old` to `t_new` by one
  /// crank_nicolson_step(). Refuses whatever crank_nicolson_step() itself
  /// refuses (E-PHYSICS-CN-*); the dof vector is left at its last Newton
  /// iterate regardless (crank_nicolson_step's own contract).
  [[nodiscard]] Result<CrankNicolsonStepResult> advance_step(double t_old, double t_new);

  /// The quantity KARMA's own gray_scott_operator_split_test.C measures
  /// through its exact_constant_exchange hook: the GLOBAL MEAN of the dof
  /// vector (VecSum/VecGetSize there; a plain arithmetic mean here). Exact
  /// for a uniform field's own representative value up to the Crank-
  /// Nicolson Newton solve's own residual tolerance and round-off -- see
  /// this file's own header comment for why a uniform field's mean equals
  /// the scalar ODE's own state exactly, mesh-independent.
  [[nodiscard]] double representative_state() const;

  /// The full dof vector (for save_state()/restore_state() in an
  /// enclosing Component, or for a caller measuring a non-uniform run).
  [[nodiscard]] const std::vector<double>& state() const { return u_; }
  void set_state(const std::vector<double>& u);

  [[nodiscard]] const DiffusionReactionSystem& system() const { return *system_; }
  [[nodiscard]] GrayScottSpecies species() const noexcept { return species_; }
  [[nodiscard]] const GrayScottParameters& parameters() const noexcept { return parameters_; }

 private:
  GrayScottSpecies species_;
  GrayScottParameters parameters_;
  double coupled_ = 0.0;

  BasisRegistry basis_registry_;
  spatial::Mesh mesh_;
  spatial::Domain domain_;
  DofMap dof_map_;
  Basis basis_;
  std::optional<DiffusionReactionSystem> system_;
  std::vector<double> u_;
};

}  // namespace fuse::physics::fe
