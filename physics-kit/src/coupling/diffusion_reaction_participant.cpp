// SPDX-License-Identifier: BSD-3-Clause
#include "fuse_physics/coupling/diffusion_reaction_participant.hpp"

#include <algorithm>
#include <span>

#include "fuse/linalg/dist_vector.hpp"
#include "fuse/num/newton_krylov.hpp"
#include "fuse_physics/refuse.hpp"

namespace fuse::physics::fe {

namespace {

spatial::Mesh make_square_mesh(unsigned elements_per_axis) {
  spatial::Mesh mesh(2);
  mesh.generate_2d_box(elements_per_axis, elements_per_axis, Point{0.0, 0.0}, Point{1.0, 1.0});
  return mesh;
}

std::vector<BoundaryId> other_outer_faces(BoundaryId coupling_boundary) {
  std::vector<BoundaryId> faces;
  for (const BoundaryId id : {BoundaryId::XMin, BoundaryId::XMax, BoundaryId::YMin, BoundaryId::YMax}) {
    if (id != coupling_boundary) faces.push_back(id);
  }
  return faces;
}

}  // namespace

DiffusionReactionParticipant::DiffusionReactionParticipant(std::string name,
                                                           DiffusionReactionParticipantConfig config)
    : name_(std::move(name)),
      config_(config),
      basis_registry_(),
      mesh_(make_square_mesh(config.elements_per_axis)),
      domain_(/*dimension=*/2, spatial::Shape::Square, /*length_x=*/1.0, /*length_y=*/1.0,
             /*length_z=*/0.0, /*symmetric=*/false),
      dof_map_(mesh_, {Variable{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1}},
              basis_registry_),
      basis_(basis_registry_.create({CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1,
                                     BasisContinuity::cG})),
      reducer_(linalg::make_serial_reducer()),
      multirank_(false) {
  build_system();
}

DiffusionReactionParticipant::DiffusionReactionParticipant(std::string name,
                                                           DiffusionReactionParticipantConfig config,
                                                           spatial::Mesh mesh,
                                                           ParallelEnvironment environment)
    : name_(std::move(name)),
      config_(config),
      basis_registry_(),
      mesh_(std::move(mesh)),
      domain_(/*dimension=*/2, spatial::Shape::Square, /*length_x=*/1.0, /*length_y=*/1.0,
             /*length_z=*/0.0, /*symmetric=*/false),
      dof_map_(mesh_, {Variable{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1}},
              basis_registry_, environment),
      basis_(basis_registry_.create({CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1,
                                     BasisContinuity::cG})),
      reducer_(environment.reducer),
      multirank_(true) {
  system_.emplace(mesh_, domain_, dof_map_, basis_, GeometryVariant::Quad4, /*quadrature_degree=*/4,
                 environment);
  build_system();
}

void DiffusionReactionParticipant::build_system() {
  if (!system_.has_value()) {
    system_.emplace(mesh_, domain_, dof_map_, basis_, GeometryVariant::Quad4, /*quadrature_degree=*/4);
  }

  DiffusionReactionCoefficients coefficients;
  const double diffusion = config_.diffusion;
  coefficients.diffusion = [diffusion](const Point&, double) { return diffusion; };
  const double rate = config_.reaction_rate;
  coefficients.reaction = [rate](const Point&, double u) { return rate * u; };
  coefficients.reaction_derivative = [rate](const Point&, double) { return rate; };
  system_->set_coefficients(coefficients);

  const double dirichlet_value = config_.dirichlet_value;
  for (const BoundaryId id : other_outer_faces(config_.coupling_boundary)) {
    system_->set_boundary_condition(
        id, BoundaryCondition::steady_dirichlet([dirichlet_value](const Point&, double) { return dirichlet_value; }));
  }
  BoundaryCondition robin;
  robin.kind = BoundaryConditionKind::Robin;
  robin.robin_coefficient = config_.robin_coefficient;
  robin.value = [this](const Point&, double) { return coupled_; };
  system_->set_boundary_condition(config_.coupling_boundary, robin);
  system_->initialize();

  u_.assign(static_cast<std::size_t>(dof_map_.n_dofs()), config_.dirichlet_value);
  saved_u_ = u_;
}

double DiffusionReactionParticipant::mean_state() const {
  double sum = 0.0;
  for (const double v : u_) sum += v;
  return u_.empty() ? 0.0 : sum / static_cast<double>(u_.size());
}

double DiffusionReactionParticipant::mean_of(const linalg::DistVector& x) const {
  double local_sum = 0.0;
  const std::size_t owned = x.owned_size();
  for (std::size_t i = 0; i < owned; ++i) local_sum += x.data()[i];
  const double global_sum = reducer_->sum(local_sum);
  const double global_count = reducer_->sum(static_cast<double>(owned));
  return global_count > 0 ? global_sum / global_count : 0.0;
}

fuse::Result<void> DiffusionReactionParticipant::register_fields(fuse::FieldRegistry& registry,
                                                                 const fuse::CouplingGraph& graph) {
  const auto cid = graph.find_component(name_);
  if (!cid.has_value()) {
    return fuse::Failure{"E-PHYSICS-PARTICIPANT-COMPONENT",
                        "DiffusionReactionParticipant: component '" + name_ + "' not in graph"};
  }
  for (const fuse::FieldId f : graph.component(*cid).fields) {
    const bool provides = graph.field(f).intent == fuse::Intent::Provides;
    double* base = provides ? &provided_mean_ : &coupled_;
    auto bound = registry.bind(f, fuse::FieldRef{base, fuse::Layout{.stride = 1, .count = 1},
                                                 fuse::MemorySpace::Host});
    if (!bound.ok()) return bound;
  }
  return fuse::Result<void>::success();
}

fuse::Result<void> DiffusionReactionParticipant::advance(const fuse::StepContext& ctx) {
  if (multirank_) {
    return fuse::Failure{"E-PHYSICS-DRS-SPAN-MPI-NOT-SUPPORTED",
                        "DiffusionReactionParticipant '" + name_ +
                            "': Component::advance() (the transient Crank-Nicolson path) is "
                            "single-rank only, inherited from DiffusionReactionSystem::rhs()/"
                            "mass(); use evaluate_residual() (the steady path) on more than one "
                            "rank"};
  }
  const std::vector<double> u_old = u_;
  const auto stepped =
      crank_nicolson_step(*system_, ctx.t_begin.to_double(), ctx.t_end.to_double(), u_old, u_);
  if (!stepped.ok()) return stepped.error();
  provided_mean_ = mean_state();
  return fuse::Result<void>::success();
}

fuse::Result<void> DiffusionReactionParticipant::save_state() {
  saved_u_ = u_;
  has_checkpoint_ = true;
  return fuse::Result<void>::success();
}

fuse::Result<void> DiffusionReactionParticipant::restore_state() {
  if (!has_checkpoint_) {
    return fuse::Failure{"E-PHYSICS-PARTICIPANT-NO-CHECKPOINT",
                        "DiffusionReactionParticipant '" + name_ +
                            "': restore_state() called before any save_state()"};
  }
  u_ = saved_u_;
  provided_mean_ = mean_state();
  return fuse::Result<void>::success();
}

std::uint64_t DiffusionReactionParticipant::capabilities() const {
  return fuse::make_capabilities(/*rollback=*/true, fuse::DeterminismLevel::Bitwise,
                                 /*hidden_state=*/true) |
        fuse::kCapabilityResidual;
}

fuse::Result<void> DiffusionReactionParticipant::evaluate_residual(const fuse::StepContext& ctx,
                                                                   std::span<const double> interface_in,
                                                                   std::span<double> residual_out) {
  if (interface_in.size() != 1 || residual_out.size() != 1) {
    return fuse::Failure{"E-PHYSICS-PARTICIPANT-RESIDUAL-SHAPE",
                        "DiffusionReactionParticipant '" + name_ + "'::evaluate_residual: expected "
                        "1 in/out (the single mean-trace scalar), got " +
                            std::to_string(interface_in.size()) + "/" +
                            std::to_string(residual_out.size())};
  }
  (void)ctx;  // the steady form has no time axis (DiffusionReactionSystem::assemble_residual's own contract)

  // G_i(x): this participant's own steady solve with the Robin reference
  // set to the PARTNER's delivered value `interface_in[0]`, reported as
  // the mean of the dof vector it settles at -- the same quantity
  // provided_mean_ carries on the live (advance()) path.
  //
  // build_system()'s own Robin condition already reads `coupled_` through
  // a `this`-capturing closure re-evaluated on every assemble_residual()
  // call (BoundaryConditionManager's Robin reference is a (position, t) ->
  // value callable, not cached at initialize() time -- "t is fixed at 0.0
  // for every boundary/forcing evaluation", DiffusionReactionSystem::
  // assemble_residual's own header comment, but the CALL itself still
  // happens per assemble), so this function swaps `coupled_` to
  // `interface_in[0]` for the duration of the solve and restores it
  // afterward, success or failure alike, rather than registering a SECOND
  // boundary condition on the same face -- BoundaryConditionManager::set()
  // refuses a second condition on one boundary id (E-PHYSICS-BC-DUPLICATE),
  // and DiffusionReactionSystem has no "replace" entry point. The live
  // u_ is never touched (only read, to seed the scratch solve's initial
  // guess) -- the purity contract ImplicitComponent::evaluate_residual()
  // states (component.hpp's own header comment): the same inputs must
  // give the same output every call, with no mutation of anything
  // save_state() would need.
  const double live_coupled = coupled_;
  coupled_ = interface_in[0];

  auto x = system_->new_vector();
  const std::size_t n = u_.size();
  for (std::size_t i = 0; i < n && i < x.owned_size(); ++i) x.data()[i] = u_[i];
  x.update_ghosts();

  fuse::num::NewtonKrylovOptions options;
  options.rtol = 1e-10;
  options.gmres.restart = 200;
  options.gmres.max_iterations = 2000;
  const auto solved = fuse::num::solve(
      [&](fuse::linalg::DistVector& xv, fuse::linalg::DistVector& fv) {
        return system_->assemble_residual(xv, fv);
      },
      x, nullptr, nullptr, options);

  double result_mean = 0.0;
  if (solved.ok() && fuse::num::is_converged(solved.value().status)) {
    result_mean = mean_of(x);
    last_residual_norm_ = solved.value().final_residual_norm;
  }

  coupled_ = live_coupled;  // restore before returning, success or failure alike

  if (!solved.ok()) return solved.error();
  if (!fuse::num::is_converged(solved.value().status)) {
    return fuse::Failure{"E-PHYSICS-PARTICIPANT-RESIDUAL-DIVERGED",
                        "DiffusionReactionParticipant '" + name_ +
                            "'::evaluate_residual: the steady Newton solve did not converge"};
  }
  residual_out[0] = result_mean;
  return fuse::Result<void>::success();
}

}  // namespace fuse::physics::fe
