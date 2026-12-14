// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// Runs one fuse_physics::fe::DiffusionReactionSystem as a FUSE participant:
/// fuse::Component (advance(), save_state()/restore_state() with
/// supports_rollback(), register_fields()) and
/// fuse::ImplicitComponent (evaluate_residual()) -- docs/dev/
/// physics-kit.md's own "Known limits" names exactly this as missing
/// ("No Component/ImplicitComponent adapter couples two
/// DiffusionReactionSystem instances"); this class is that adapter.
///
/// COUPLING QUANTITY: a single scalar per participant, the MEAN of its own
/// dof vector over the dofs it owns -- the same reduction
/// examples/petsc_reaction_diffusion/reaction_diffusion_component.hpp's own
/// header comment states for ITS adapter ("n = 1 STATION (one shared
/// interface, no lateral parallelism)") and gray_scott_species.hpp uses for
/// its own representative_state(). A spatially RESOLVED boundary-dof trace
/// (many scalars, one per interface dof, gathered into a contiguous buffer
/// before register_fields() and scattered back after advance() --
/// docs/dev/physics-kit.md's own "Known limits" names the gather/scatter
/// this would need) is the natural next step and is NOT built here; see
/// this file's own class-level comment below for what is.
///
/// BOUNDARY CONDITIONS: Dirichlet on every outer face but ONE (a
/// caller-supplied exact value, so the participant has a genuinely
/// non-uniform 2-D steady state, not the homogeneous reduction
/// gray_scott_species.hpp relies on), Robin on the remaining
/// `coupling_boundary` face with reference value `coupled_` (the
/// partner's own last delivered mean) and a caller-supplied positive
/// coefficient -- a Robin-Robin (optimised Schwarz / Lions 1990)
/// substructuring coupling: both sides impose the SAME kind of condition
/// referencing the partner's own trace, so no flux computation is needed
/// on either side (contrast the classical Dirichlet-Neumann pairing
/// examples/dn_heat/dn_component.hpp's own header comment derives, which
/// needs one side to report a computed flux).
///
/// TWO CODE PATHS, EACH USING THE DiffusionReactionSystem ENTRY POINT THAT
/// ACTUALLY SUPPORTS IT (docs/dev/physics-kit.md's own "MULTI-RANK, STEADY
/// PART ONLY" section):
///  - Component::advance() is ONE crank_nicolson_step() (single-rank only,
///    inherited from rhs()/mass() themselves -- refuses
///    E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED on more than one rank, the SAME
///    refusal DiffusionReactionSystem itself would give).
///  - ImplicitComponent::evaluate_residual() is ONE steady
///    assemble_residual() evaluation (any rank count -- the multi-rank row
///    this class's own test exercises on 1, 2 and 3 emulated ranks,
///    diffusion_reaction_participant_emulated_ranks_test.cpp). It is a pure
///    function of (interface_in, ctx) on a SCRATCH copy of the dof vector,
///    never the live one advance() mutates, per Component::ImplicitComponent's
///    own purity contract.
/// No kCapabilityLinearization: linearization() returns nullptr (an honest
/// answer, not a weak one -- Component::implicit()'s own header comment
/// states the alternative, a matrix-free directional derivative, is always
/// legal).

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "fuse/linalg/comm.hpp"
#include "fuse/runtime/component.hpp"
#include "fuse_physics/coupling/crank_nicolson_step.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/boundary_condition.hpp"
#include "fuse_physics/fe/diffusion_reaction_system.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/spatial/domain.hpp"
#include "fuse_physics/spatial/mesh.hpp"

namespace fuse::physics::fe {

struct DiffusionReactionParticipantConfig {
  unsigned elements_per_axis = 4;
  double diffusion = 1.0;
  double reaction_rate = 0.0;  ///< R(u) = reaction_rate * u (linear; exact Jacobian)
  BoundaryId coupling_boundary = BoundaryId::XMax;
  double robin_coefficient = 1.0;  ///< > 0, this participant's own Robin coefficient
  /// Exact Dirichlet data on every outer face except `coupling_boundary`;
  /// defaults to a constant, giving a well-posed steady problem with no
  /// manufactured-solution machinery required.
  double dirichlet_value = 0.0;
};

class DiffusionReactionParticipant final : public fuse::Component, public fuse::ImplicitComponent {
 public:
  DiffusionReactionParticipant(std::string name, DiffusionReactionParticipantConfig config);

  /// The seam test/support/emulated_ranks.hpp (and a real MPI build) drives:
  /// builds this participant's own DiffusionReactionSystem over an
  /// ALREADY-PARTITIONED `mesh` (this rank's own slab -- test/support/
  /// box_partition.hpp's own convention, the same one
  /// diffusion_reaction_system_emulated_ranks_test.cpp builds for the
  /// system directly) and an already-resolved `environment` (the
  /// collective STEADY path), rather than generating a single-rank box
  /// internally. advance() on such an instance refuses
  /// E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED (inherited unchanged from
  /// DiffusionReactionSystem itself); evaluate_residual() is unaffected --
  /// this is the constructor the multi-rank row uses.
  DiffusionReactionParticipant(std::string name, DiffusionReactionParticipantConfig config,
                               spatial::Mesh mesh, ParallelEnvironment environment);

  [[nodiscard]] std::string name() const override { return name_; }

  fuse::Result<void> register_fields(fuse::FieldRegistry& registry,
                                     const fuse::CouplingGraph& graph) override;
  fuse::Result<void> advance(const fuse::StepContext& ctx) override;
  fuse::Result<void> save_state() override;
  fuse::Result<void> restore_state() override;
  [[nodiscard]] std::uint64_t capabilities() const override;
  [[nodiscard]] fuse::ImplicitComponent* implicit() override { return this; }

  fuse::Result<void> evaluate_residual(const fuse::StepContext& ctx,
                                       std::span<const double> interface_in,
                                       std::span<double> residual_out) override;

  void set_coupled(double value) { coupled_ = value; }
  [[nodiscard]] double coupled() const { return coupled_; }
  [[nodiscard]] double mean_state() const;
  [[nodiscard]] const std::vector<double>& state() const { return u_; }
  [[nodiscard]] const DiffusionReactionSystem& system() const { return *system_; }
  [[nodiscard]] const DofMap& dof_map() const { return dof_map_; }
  /// The 2-norm of `assemble_residual()`'s own output at the state the
  /// most recent `evaluate_residual()` call's Newton-Krylov solve
  /// converged to (`fuse::num::NewtonResult::final_residual_norm`); 0.0
  /// before the first call. The algebraic-error bound a caller comparing
  /// two independently-converged solves of the SAME discrete problem
  /// needs (diffusion_reaction_participant_mpi_test.cpp's own use).
  [[nodiscard]] double last_residual_norm() const { return last_residual_norm_; }

 private:
  void build_system();
  [[nodiscard]] double mean_of(const linalg::DistVector& x) const;

  std::string name_;
  DiffusionReactionParticipantConfig config_;
  double coupled_ = 0.0;
  double provided_mean_ = 0.0;  ///< this participant's own Provides storage
  double last_residual_norm_ = 0.0;  ///< last evaluate_residual()'s own converged Newton residual 2-norm

  BasisRegistry basis_registry_;
  spatial::Mesh mesh_;
  spatial::Domain domain_;
  DofMap dof_map_;
  Basis basis_;
  std::optional<DiffusionReactionSystem> system_;
  /// The SAME reducer the DofMap/DiffusionReactionSystem constructor was
  /// given (fuse::linalg::make_serial_reducer() for the single-rank
  /// constructor, `environment.reducer` for the multi-rank one) -- neither
  /// DofMap nor DiffusionReactionSystem exposes its own copy back, so
  /// mean_of()'s own collective sum keeps one here instead.
  std::shared_ptr<const linalg::Reducer> reducer_;

  std::vector<double> u_;         ///< single-rank transient state (advance() path)
  std::vector<double> saved_u_;
  bool has_checkpoint_ = false;
  bool multirank_ = false;
};

}  // namespace fuse::physics::fe
