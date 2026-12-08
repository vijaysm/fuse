// SPDX-License-Identifier: BSD-3-Clause
// Compares the three physics-kit FE field-transfer operators
// (fuse_physics/fe/fe_transfer.hpp) on a non-matching pair of generated
// 2D box meshes: CONSISTENT (pointwise sampling, not conservative),
// CONSERVATIVE (row-lumped Galerkin, exact for the row-sum-one reason
// fe_transfer.hpp's own header proves), and GALERKIN PROJECTION (the
// consistent-mass L2 projection solved by PCG, fe_transfer.hpp's
// `project_cg` port). For each method and mesh resolution it measures:
//
//   - the RMS error against the true (non-polynomial) smooth test field,
//     at the target's own vertices (the same error definition
//     physics-kit/test/fe_transfer_convergence_test.cpp already uses for
//     the first two methods);
//   - a conservation error: the relative difference between the total
//     integral of the SOURCE field and the total integral of the
//     TRANSFERRED field on the target mesh, each integral computed by
//     this driver's own exact-for-bilinear quadrature (area times the
//     mean of the four corner values -- exact for the Q1 field FUSE's P1
//     mesh generator produces, not an approximation of it).
//
// Also dumps one modest resolution's source and target vertex positions
// and field values (before, and after the CONSERVATIVE transfer) for a
// before/after figure.
//
// Built and run as documented in docs/dev/build.md and
// docs/user/interface-transfer.md; see this page's own figure caption
// for the exact job record that produced the committed CSVs.

#include "fuse_physics/fe/fe_transfer.hpp"

#include <Kokkos_Core.hpp>

#include "fuse/backend/weights_operator.hpp"
#include "fuse/base/error.hpp"
#include "fuse_physics/fe/basis.hpp"
#include "fuse_physics/fe/dof_map.hpp"
#include "fuse_physics/spatial/mesh.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {

using fuse::WeightsOperator;
using fuse::physics::Point;
using fuse::physics::fe::BasisContinuity;
using fuse::physics::fe::BasisRegistry;
using fuse::physics::fe::build_fe_consistent_transfer_weights;
using fuse::physics::fe::build_fe_conservative_transfer_weights;
using fuse::physics::fe::build_fe_galerkin_projection_operator;
using fuse::physics::fe::DofMap;
using fuse::physics::fe::FieldBasisFamily;
using fuse::physics::fe::make_fe_field_source;
using fuse::physics::fe::Variable;
using fuse::physics::spatial::Mesh;

Variable scalar_p1(std::string name) {
  return Variable{std::move(name), FieldBasisFamily::LagrangeNodal, 1, BasisContinuity::cG, 1};
}

std::vector<double> sample_p1_field(const Mesh& mesh, const std::function<double(const Point&)>& f) {
  std::vector<double> values(mesh.n_vertices());
  const auto& positions = mesh.vertex_positions();
  for (std::size_t i = 0; i < positions.size(); ++i) values[i] = f(positions[i]);
  return values;
}

// Smooth, non-polynomial, no hidden symmetry -- same field
// fe_transfer_support.hpp's own smooth_field uses, reproduced here so this
// driver carries its own copy of the data it plots.
double smooth_field(const Point& p) {
  return 0.3 + 0.5 * p.x - 0.2 * p.y + 0.1 * p.z +
         0.25 * std::sin(2.0 * M_PI * p.x) * std::sin(1.5 * M_PI * p.y);
}

// Exact-for-bilinear quadrature: area times the mean of the element's own
// corner values. Exact for the Q1 (bilinear) field a P1 Lagrange dof array
// on a Quad4 mesh represents -- not an approximation of the discrete field,
// only of nothing (the field already IS bilinear on each element).
double mesh_integral(const Mesh& mesh, const std::vector<double>& vertex_values) {
  double total = 0.0;
  std::array<Point, 4> coords{};
  for (fuse::physics::spatial::EntityHandle e = 1; e <= mesh.n_elements(); ++e) {
    const std::size_t n = mesh.element_coordinates(e, coords);
    if (n != 4) continue;  // Quad4 only, this driver's own scope
    // Shoelace area of the 4 corners in their stored (cyclic) order.
    double area2 = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
      const Point& a = coords[i];
      const Point& b = coords[(i + 1) % 4];
      area2 += a.x * b.y - b.x * a.y;
    }
    const double area = std::abs(area2) * 0.5;

    // Values are looked up by nearest vertex position (element_coordinates
    // already gives this element's own 4 corner POSITIONS; sample the field
    // array using the same self-generated identity-numbering invariant
    // fe_transfer_support.hpp's own sample_p1_field relies on is not
    // available here without the dof map, so instead this driver re-reads
    // the stored per-vertex array directly through the mesh's own vertex
    // list order, matched by position).
    double mean = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
      // Find the vertex index for this corner by linear scan against the
      // mesh's own vertex list (small meshes in this study; correctness
      // over speed).
      const auto& verts = mesh.vertex_positions();
      double best_d2 = 1e300;
      std::size_t best = 0;
      for (std::size_t v = 0; v < verts.size(); ++v) {
        const double dx = verts[v].x - coords[i].x, dy = verts[v].y - coords[i].y, dz = verts[v].z - coords[i].z;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) { best_d2 = d2; best = v; }
      }
      mean += vertex_values[best];
    }
    mean *= 0.25;
    total += area * mean;
  }
  return total;
}

struct MethodRow {
  std::string method;
  unsigned nb, nf;
  double h, rms_error, conservation_rel_error;
};

}  // namespace

int main(int argc, char** argv) {
  fuse::initialize(0);
  Kokkos::ScopeGuard kokkos(argc, argv);

  std::vector<MethodRow> rows;

  for (const unsigned nb : {8u, 16u, 32u, 48u}) {
    const unsigned nf = nb * 11 / 7;  // deliberately non-matching, same ratio every level

    Mesh source_mesh(2);
    source_mesh.generate_2d_box(nb, nb, Point(0, 0, 0), Point(1, 1, 0));
    BasisRegistry registry;
    DofMap source_dof_map(source_mesh, {scalar_p1("u")}, registry);
    auto source = make_fe_field_source(source_mesh, source_dof_map, 0, registry).value();
    const auto source_values = sample_p1_field(source_mesh, smooth_field);
    const double source_integral = mesh_integral(source_mesh, source_values);

    Mesh target_mesh(2);
    target_mesh.generate_2d_box(nf, nf, Point(0, 0, 0), Point(1, 1, 0));
    DofMap target_dof_map(target_mesh, {scalar_p1("u")}, registry);
    auto target = make_fe_field_source(target_mesh, target_dof_map, 0, registry).value();
    const auto& target_positions = target_mesh.vertex_positions();

    // ---- CONSISTENT: pointwise sampling at the target's own vertices.
    {
      std::vector<Point> pts(target_positions.begin(), target_positions.end());
      auto built = build_fe_consistent_transfer_weights(source, pts);
      if (!built.ok()) { std::fprintf(stderr, "consistent build failed: %s\n", built.error().message.c_str()); continue; }
      WeightsOperator op(built.value());
      std::vector<double> y(op.rows(), 0.0);
      (void)op.apply(source_values, y, 1);
      double sq = 0.0;
      for (std::size_t j = 0; j < target_positions.size(); ++j) {
        const double e = y[j] - smooth_field(target_positions[j]);
        sq += e * e;
      }
      const double rms = std::sqrt(sq / static_cast<double>(target_positions.size()));
      const double target_integral = mesh_integral(target_mesh, y);
      const double cons_err = std::abs(target_integral - source_integral) / std::abs(source_integral);
      rows.push_back({"consistent", nb, nf, 1.0 / nb, rms, cons_err});
    }

    // ---- CONSERVATIVE: row-lumped Galerkin, target dof <- source dof.
    {
      auto built = build_fe_conservative_transfer_weights(source, target, /*quadrature_degree=*/4);
      if (!built.ok()) { std::fprintf(stderr, "conservative build failed: %s\n", built.error().message.c_str()); continue; }
      WeightsOperator op(built.value());
      std::vector<double> y(op.rows(), 0.0);
      (void)op.apply(source_values, y, 1);
      double sq = 0.0;
      for (std::size_t i = 0; i < target_positions.size(); ++i) {
        const double e = y[i] - smooth_field(target_positions[i]);
        sq += e * e;
      }
      const double rms = std::sqrt(sq / static_cast<double>(target_positions.size()));
      const double target_integral = mesh_integral(target_mesh, y);
      const double cons_err = std::abs(target_integral - source_integral) / std::abs(source_integral);
      rows.push_back({"conservative", nb, nf, 1.0 / nb, rms, cons_err});

      // Field snapshot, at one modest resolution only.
      if (nb == 16) {
        std::ofstream snap("transfer-fe-field-snapshot.csv");
        snap << "mesh,x,y,value\n";
        const auto& src_pos = source_mesh.vertex_positions();
        for (std::size_t i = 0; i < src_pos.size(); ++i) {
          snap << "source," << src_pos[i].x << "," << src_pos[i].y << "," << source_values[i] << "\n";
        }
        for (std::size_t i = 0; i < target_positions.size(); ++i) {
          snap << "target," << target_positions[i].x << "," << target_positions[i].y << "," << y[i] << "\n";
        }
        std::fprintf(stderr, "wrote transfer-fe-field-snapshot.csv at nb=%u nf=%u\n", nb, nf);
      }
    }

    // ---- GALERKIN PROJECTION: u_t = M_t^{-1} M_ts u_s, PCG-solved.
    {
      fuse::linalg::PcgOptions pcg_opts;
      pcg_opts.rel_tol = 1e-13;
      auto built = build_fe_galerkin_projection_operator(source, target, /*quadrature_degree=*/4, pcg_opts);
      if (!built.ok()) { std::fprintf(stderr, "galerkin build failed: %s\n", built.error().message.c_str()); continue; }
      std::vector<double> y(built.value()->rows(), 0.0);
      const auto applied = built.value()->apply(source_values, y, 1);
      if (!applied.ok()) { std::fprintf(stderr, "galerkin apply failed: %s\n", applied.error().message.c_str()); continue; }
      double sq = 0.0;
      for (std::size_t i = 0; i < target_positions.size(); ++i) {
        const double e = y[i] - smooth_field(target_positions[i]);
        sq += e * e;
      }
      const double rms = std::sqrt(sq / static_cast<double>(target_positions.size()));
      const double target_integral = mesh_integral(target_mesh, y);
      const double cons_err = std::abs(target_integral - source_integral) / std::abs(source_integral);
      rows.push_back({"galerkin", nb, nf, 1.0 / nb, rms, cons_err});
      std::fprintf(stderr, "[galerkin] nb=%u iters=%zu residual=%.3e converged=%d\n", nb,
                   built.value()->last_solve().iterations, built.value()->last_solve().residual_norm,
                   built.value()->last_solve().converged);
    }
  }

  std::ofstream out("transfer-fe-methods.csv");
  out << "method,nb,nf,h,rms_error,conservation_rel_error\n";
  for (const auto& r : rows) {
    out << r.method << "," << r.nb << "," << r.nf << "," << r.h << "," << r.rms_error << ","
        << r.conservation_rel_error << "\n";
  }
  std::printf("wrote transfer-fe-methods.csv (%zu rows)\n", rows.size());
  return 0;
}
