# SPDX-License-Identifier: BSD-3-Clause
# physics-kit -- the optional finite-element component (docs/dev/physics-kit.md).
#
# A separate optional component, not a fuse:: layer (docs/dev/layering.md):
# it depends on FUSE and FUSE never depends on it back. tools/check-layering.py's
# physics-kit check enforces the "never back" half (nothing under include/fuse/,
# src/, python/ or examples/ may include a fuse_physics/ header or link
# fuse::physics_kit); this file enforces the "depends on FUSE" half, by
# linking only fuse:: targets below.
#
# Tier 0: needs nothing beyond what
# fuse::runtime, fuse::backend, fuse::num and fuse::linalg already need
# (Kokkos, fmt). FUSE_ENABLE_PETSC is OPTIONAL, read through the existing
# FUSE_HAVE_PETSC define (fuse/base/config.hpp) -- no new find_package(PETSc)
# call here, the same posture examples/CMakeLists.txt already takes for
# fuse_example_dn_heat and fuse_example_petsc_reaction_diffusion (link
# fuse::petsc only under FUSE_ENABLE_PETSC; a #if FUSE_HAVE_PETSC call site
# reaches the macro either way through config.hpp, which fuse::runtime's
# PUBLIC link chain already carries down to fuse::base).

add_library(fuse_physics_kit
  src/version.cpp
  src/fe/reference_topology.cpp
  src/fe/quadrature.cpp
  src/fe/basis.cpp
  src/fe/geometry_map.cpp
  src/fe/fe_base.cpp
  src/spatial/domain.cpp
  src/spatial/mesh.cpp
  src/spatial/mesh_utils.cpp
  src/fe/parallel_environment.cpp
  src/fe/dof_map.cpp
  src/fe/algebraic_system.cpp
  src/fe/generic_operators.cpp
  src/fe/boundary_condition.cpp
  src/fe/diffusion_reaction_system.cpp
  src/fe/point_locator.cpp
  src/fe/fe_transfer.cpp
  src/coupling/crank_nicolson_step.cpp
  src/coupling/diffusion_reaction_participant.cpp
  src/coupling/gray_scott_species.cpp
  src/coupling/gray_scott_provider.cpp
  src/coupling/provider_component.cpp
  src/coupling/operator_split.cpp
)
add_library(fuse::physics_kit ALIAS fuse_physics_kit)

target_compile_features(fuse_physics_kit PUBLIC cxx_std_20)

target_include_directories(fuse_physics_kit PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(fuse_physics_kit PUBLIC
  fuse::runtime fuse::backend fuse::num fuse::linalg
)

if(FUSE_ENABLE_PETSC)
  # No physics-kit source calls into fuse::petsc yet (nothing here is
  # Newton-coupled). Linked ahead of need, PRIVATE, the same way the two
  # PETSc-gated examples link it unconditionally once FUSE_ENABLE_PETSC is
  # on, so a later "#if FUSE_HAVE_PETSC" call site never discovers the
  # target missing.
  target_link_libraries(fuse_physics_kit PRIVATE fuse::petsc)
endif()

set_target_properties(fuse_physics_kit PROPERTIES
  EXPORT_NAME physics_kit
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)

# AFTER test/'s own add_subdirectory at the root (root CMakeLists.txt orders
# add_subdirectory(physics-kit) after its FUSE_ENABLE_TESTS block for exactly
# this reason): test/CMakeLists.txt defines fuse_add_gtest and friends, and
# this is the first caller of that machinery from OUTSIDE test/'s own
# directory tree -- see test/CMakeLists.txt's fuse_add_gtest SRC_DIR
# argument and physics-kit/test/CMakeLists.txt's own comment.
# Install and export. The main export set,
# fuse-coupler-targets, is closed inside src/CMakeLists.txt before this
# directory is added, so physics-kit ships in its OWN export set, written
# beside the main one. cmake/fuse-couplerConfig.cmake.in includes it only
# when the install was configured with FUSE_ENABLE_PHYSICS_KIT, and exposes
# it as the find_package component `physics_kit`:
#   find_package(fuse-coupler CONFIG REQUIRED COMPONENTS physics_kit)
#   target_link_libraries(app PRIVATE fuse::physics_kit)
# Every target this library links PUBLIC (fuse::runtime, fuse::backend,
# fuse::num, fuse::linalg) and PRIVATE (fuse::petsc, which a static build
# carries as $<LINK_ONLY:...>) is in fuse-coupler-targets, which the config
# file includes first; CMake checks that closure at generate time.
include(GNUInstallDirs)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/fuse_physics
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING PATTERN "*.hpp"
)
install(TARGETS fuse_physics_kit
  EXPORT fuse-physics-kit-targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(EXPORT fuse-physics-kit-targets
  FILE fuse-physics-kit-targets.cmake
  NAMESPACE fuse::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/fuse-coupler
)

if(FUSE_ENABLE_TESTS)
  add_subdirectory(test)
endif()
