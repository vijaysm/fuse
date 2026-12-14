// SPDX-License-Identifier: BSD-3-Clause
// Regenerates python/tests/golden/newton_descriptor_reference.bin, the
// reference python/tests/test_newton.py's
// TestDescriptorMatchesNativeReference compares a Python-authored descriptor
// against. Run BY A HUMAN, deliberately, whenever kGraphVersion is bumped or
// the descriptor layout changes -- never by a test, and never in CI: a golden
// file a test can rewrite is not a golden file.
//
//   fuse_write_newton_descriptor_reference python/tests/golden/newton_descriptor_reference.bin
//
// The graph is built here from the C++ API, call for call the one the Python
// test builds, so the comparison checks the bindings against the C++ API, not
// Python against itself. NewtonConfig starts from the C++ defaults and sets
// only what the Python test sets; a Python-side default that drifted from the
// C++ one shows up as a mismatch.
#include <fstream>
#include <iostream>

#include "fuse/base/units.hpp"
#include "fuse/model/coupling_graph.hpp"
#include "fuse/model/descriptor.hpp"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: fuse_write_newton_descriptor_reference <path>\n";
    return 2;
  }
  fuse::CouplingGraph g;
  const auto m1 = g.add_mesh(fuse::MeshDecl{"fluid_mesh", "generated:box:8x8x8"});
  const auto m2 = g.add_mesh(fuse::MeshDecl{"solid_mesh", "generated:box:5x5x5"});
  const auto r1 = g.add_region(fuse::Region{"fluid_wall", m1, "wall", 2});
  const auto r2 = g.add_region(fuse::Region{"solid_wall", m2, "wall", 2});

  fuse::ComponentDecl fluid_decl{};
  fluid_decl.name = "fluid";
  fluid_decl.ranks = fuse::RankSet(0, 2);
  fluid_decl.interval = fuse::Rational(1, 2);
  const auto fluid = g.add_component(std::move(fluid_decl));

  fuse::ComponentDecl solid_decl{};
  solid_decl.name = "solid";
  solid_decl.ranks = fuse::RankSet(2, 2);
  solid_decl.interval = fuse::Rational(1);
  const auto solid = g.add_component(std::move(solid_decl));

  const auto field = [](std::string name, fuse::RegionId region, fuse::Intent intent) {
    fuse::FieldSpec f{};
    f.name = std::move(name);
    f.region = region;
    f.disc = fuse::Discretization::FV;
    f.order = 0;
    f.components = 1;
    f.units = fuse::units::kHeatFluxDensity;
    f.conservation = fuse::Conservation::Extensive;
    f.intent = intent;
    return f;
  };
  const auto src = g.add_field(fluid, field("heat_flux", r1, fuse::Intent::Provides));
  const auto dst = g.add_field(solid, field("q_wall", r2, fuse::Intent::Requires));
  const auto ch = g.add_channel("flux", src, dst);
  g.channel(ch)
      .accumulate(fuse::AccumOp::Mean, fuse::Window::coupling_period())
      .remap(fuse::RemapFlags::Conservative | fuse::RemapFlags::Monotone)
      .remap_method("conservative")
      .spacetime(fuse::TemporalBasis::DG, 2, fuse::Window::explicit_length(fuse::Rational(2, 5)))
      .relax(0.7);

  fuse::NewtonConfig cfg{};
  cfg.rtol = 1e-9;
  cfg.max_nonlinear_iterations = 30;
  g.iterate({ch}).until(fuse::Converged::Relative(1e-8, "q_wall")).newton(cfg);

  const auto bytes = fuse::serialize(g);
  std::ofstream out(argv[1], std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  std::cerr << "wrote " << bytes.size() << " bytes to " << argv[1] << "\n";
  return out ? 0 : 1;
}
