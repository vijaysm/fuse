// SPDX-License-Identifier: BSD-3-Clause
#include "fuse_physics/coupling/gray_scott_species.hpp"

#include <algorithm>

#include "fuse_physics/fe/boundary_condition.hpp"
#include "fuse_physics/refuse.hpp"

namespace fuse::physics::fe {

namespace {

spatial::Mesh make_square_mesh(unsigned elements_per_axis) {
  spatial::Mesh mesh(2);
  mesh.generate_2d_box(elements_per_axis, elements_per_axis, Point{0.0, 0.0}, Point{1.0, 1.0});
  return mesh;
}

}  // namespace

GrayScottSpeciesSystem::GrayScottSpeciesSystem(GrayScottSpecies species, GrayScottParameters parameters,
                                               unsigned elements_per_axis)
    : species_(species),
      parameters_(parameters),
      basis_registry_(),
      mesh_(make_square_mesh(elements_per_axis)),
      domain_(/*dimension=*/2, spatial::Shape::Square, /*length_x=*/1.0, /*length_y=*/1.0,
             /*length_z=*/0.0, /*symmetric=*/false),
      dof_map_(mesh_, {Variable{"u", FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1}},
              basis_registry_),
      basis_(basis_registry_.create({CellFamily::Quadrilateral, FieldBasisFamily::LagrangeNodal, 1,
                                     BasisContinuity::cG})) {
  system_.emplace(mesh_, domain_, dof_map_, basis_, GeometryVariant::Quad4, /*quadrature_degree=*/4);

  // DiffusionReactionSystem's own governing equation is
  //   du/dt = diffusion * Laplacian(u) - R(x, u) + forcing
  // (diffusion_reaction_system.hpp's own header comment: "du/dt =
  // div(k(x,u) grad(u)) - R(x,u) + f(x, t)" -- R is SUBTRACTED), while
  // upstream/karma's own GrayScottModel::reaction is ADDED:
  //   du/dt = diffusion_u * Laplacian(u) + reaction_u(u, v)
  // (gray_scott_model.C: GrayScottReaction{ -u v^2 + F(1-u), u v^2 -
  // (F+k) v }). Reproducing KARMA's own equation through this class's own
  // "- R" convention therefore needs R(x, u) = -reaction_karma(u, v):
  //   R_u(u)  =  u v^2 + F(1-u) ... negated ...  = (v^2 + F) u - F
  //   R_v(v)  = -(u v^2 - (F+k) v)                = -u v^2 + (F+k) v
  // (v, u respectively frozen at `coupled_` -- the operator-splitting
  // premise, this file's own header comment).
  DiffusionReactionCoefficients coefficients;
  const double diffusion = (species_ == GrayScottSpecies::U) ? parameters_.diffusion_u : parameters_.diffusion_v;
  coefficients.diffusion = [diffusion](const Point&, double) { return diffusion; };
  if (species_ == GrayScottSpecies::U) {
    const double feed = parameters_.feed_rate;
    coefficients.reaction = [this, feed](const Point&, double u) {
      return (coupled_ * coupled_ + feed) * u - feed;
    };
    coefficients.reaction_derivative = [this, feed](const Point&, double) {
      return coupled_ * coupled_ + feed;
    };
  } else {
    const double feed = parameters_.feed_rate;
    const double kill = parameters_.kill_rate;
    coefficients.reaction = [this, feed, kill](const Point&, double v) {
      return -coupled_ * v * v + (feed + kill) * v;
    };
    coefficients.reaction_derivative = [this, feed, kill](const Point&, double v) {
      return -2.0 * coupled_ * v + (feed + kill);
    };
  }
  system_->set_coefficients(coefficients);

  // Zero-flux (homogeneous Neumann) on every side of the square: the
  // natural condition that leaves a spatially uniform field uniform under
  // this system's own semi-discrete operator -- this file's own header
  // comment.
  BoundaryCondition zero_flux;
  zero_flux.kind = BoundaryConditionKind::Neumann;
  zero_flux.value = [](const Point&, double) { return 0.0; };
  for (const BoundaryId id : {BoundaryId::XMin, BoundaryId::XMax, BoundaryId::YMin, BoundaryId::YMax}) {
    system_->set_boundary_condition(id, zero_flux);
  }
  system_->initialize();

  u_.assign(static_cast<std::size_t>(dof_map_.n_dofs()), 0.0);
}

void GrayScottSpeciesSystem::set_uniform_state(double value) {
  std::fill(u_.begin(), u_.end(), value);
}

void GrayScottSpeciesSystem::set_coupled(double value) { coupled_ = value; }

Result<CrankNicolsonStepResult> GrayScottSpeciesSystem::advance_step(double t_old, double t_new) {
  const std::vector<double> u_old = u_;
  return crank_nicolson_step(*system_, t_old, t_new, u_old, u_);
}

double GrayScottSpeciesSystem::representative_state() const {
  double sum = 0.0;
  for (const double v : u_) sum += v;
  return u_.empty() ? 0.0 : sum / static_cast<double>(u_.size());
}

void GrayScottSpeciesSystem::set_state(const std::vector<double>& u) {
  if (u.size() != u_.size()) {
    refuse("GrayScottSpeciesSystem::set_state: expected size " + std::to_string(u_.size()) +
          ", got " + std::to_string(u.size()));
  }
  u_ = u;
}

}  // namespace fuse::physics::fe
