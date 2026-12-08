# SPDX-License-Identifier: BSD-3-Clause
# physics-kit/test/ -- the skeleton's own test registration.
#
# Calls test/CMakeLists.txt's own fuse_add_gtest directly, with its new
# SRC_DIR argument (see that function's header comment for why one is
# needed here and not in test/partition/, the only other caller outside
# test/<layer>/): fuse_add_gtest is defined while test/CMakeLists.txt
# executes, and is visible here because CMake functions, unlike variables,
# are not scoped to the directory that defines them -- only ORDER matters,
# and root CMakeLists.txt's own add_subdirectory(physics-kit) runs after
# its FUSE_ENABLE_TESTS block's add_subdirectory(test) for exactly this
# reason.
#
# NO_LAYER_LIB + explicit LIBS: the ctest name is
# "physics.skeleton" (fuse::physics is the component's NAMESPACE), but the
# CMake target alias is "fuse::physics_kit" -- the two are deliberately different, so fuse_add_gtest's default
# "fuse::${layer}" link (which would look for a nonexistent "fuse::physics"
# target) is turned off and the real target named explicitly.
#
# These tests are NOT swept by test/CMakeLists.txt's own end-of-file audit
# (file(GLOB_RECURSE ... ${CMAKE_CURRENT_SOURCE_DIR}/*/*_test.cpp) globs
# relative to test/ and never descends into physics-kit/), so this file
# runs the same audit over its own directory at its end.
fuse_add_gtest(physics skeleton SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)

# numerics/fe, numerics/spatial: the five ported test rows
# (see docs/dev/physics-kit.md), plus the spatial
# layer's own domain/mesh tests. Same NO_LAYER_LIB + explicit LIBS pattern
# as physics.skeleton above, for the same reason (fuse::physics_kit is the
# CMake target; fuse::physics is only the C++ namespace).
fuse_add_gtest(physics fe_reference_topology SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics fe_quadrature SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics fe_basis SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics fe_geometry_map SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics fe SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics fe_face SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics spatial_mesh SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics spatial_domain SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)

# numerics/fe's dof map: see docs/dev/physics-kit.md's own
# tolerance-provenance table for this test's assertions.
fuse_add_gtest(physics dof_map SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics dof_map_emulated_ranks SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics box_partition SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics multirank_assembly_emulated_ranks SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics dof_map_ghost_elements SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics algebraic_system SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics mass_assembly SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics diffusion_assembly SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics transient_reaction_diffusion_assembly SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics linear_layer SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics steady_reaction_diffusion_mms SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics boundary_condition SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics boundary_condition_emulated_ranks SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics diffusion_reaction_system_emulated_ranks SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics diffusion_reaction_system SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit THROWS)
fuse_add_gtest(physics diffusion_reaction_transient SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics diffusion_reaction_steady_order SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics diffusion_reaction_steady_order_fine SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)

# S8.1/S8.2 FE transfer: the point locator, the consistent/conservative/
# Galerkin-projection transfer builders (fe_transfer.hpp), their
# convergence under mesh refinement, and partition independence on 2 and
# 3 EMULATED ranks (all three variants, round-2: the conservative and
# Galerkin rows previously had none).
fuse_add_gtest(physics fe_point_locator SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics fe_transfer SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics fe_transfer_convergence SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics fe_transfer_galerkin SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics fe_transfer_emulated_ranks SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)

# S8.2: the Component/ImplicitComponent adapter (coupling/
# diffusion_reaction_participant.hpp) and the Gray-Scott reference
# participants through the provider ABI (coupling/gray_scott_provider.hpp,
# coupling/operator_split.hpp). fuse::runtime is needed directly here (the
# Component/CouplingGraph/FieldRegistry types), on top of fuse::physics_kit.
fuse_add_gtest(physics diffusion_reaction_participant SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit fuse::runtime THROWS)
fuse_add_gtest(physics diffusion_reaction_participant_emulated_ranks SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit fuse::runtime)
fuse_add_gtest(physics gray_scott_operator_split SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit)
fuse_add_gtest(physics provider_abi_participant SRC_DIR . NO_LAYER_LIB LIBS fuse::physics_kit fuse::runtime)

# The REAL multi-rank row for DiffusionReactionParticipant::evaluate_residual
# and save_state()/restore_state() -- the SAME shared body (diffusion_
# reaction_participant_shared_body.hpp) diffusion_reaction_participant_
# emulated_ranks_test.cpp runs on emulated ranks, now under an ACTUAL
# communicator. Same gating convention as physics_mesh_mpi_test.cpp above;
# never run in this environment.
fuse_tests_gated_by(FUSE_ENABLE_MPI diffusion_reaction_participant_mpi_test.cpp)
if(FUSE_ENABLE_MPI)
  fuse_add_mpi_test(parallel diffusion_reaction_participant_mpi SRC_DIR . RANKS 2 3
                    LIBS fuse::physics_kit fuse::runtime fuse::field)
endif()

# The collective mesh contract over a real communicator: owned
# counts sum to the global total and a ghost vertex's global id agrees with its
# owner's; refusals through fuse::agree_outcome. Registered HERE, where
# fuse::physics_kit exists, rather than compiling physics-kit sources into a
# fuse-side test executable; host-only (the environment cannot launch MPI).
fuse_tests_gated_by(FUSE_ENABLE_MPI physics_mesh_mpi_test.cpp)
if(FUSE_ENABLE_MPI)
  fuse_add_mpi_test(parallel physics_mesh_mpi SRC_DIR . RANKS 2 3 LIBS fuse::physics_kit fuse::field)
endif()

# The GLOBAL assembled mass matrix over a real,
# multi-rank partitioned 3-D box -- physics_assembly_mpi_test.cpp's own
# header comment. Same gating convention as physics_mesh_mpi_test.cpp
# above; never run in this environment.
fuse_tests_gated_by(FUSE_ENABLE_MPI physics_assembly_mpi_test.cpp)
if(FUSE_ENABLE_MPI)
  fuse_add_mpi_test(parallel physics_assembly_mpi SRC_DIR . RANKS 2 3 LIBS fuse::physics_kit fuse::field)
endif()

# DofMap's own ghost resolution (dof_map.cpp
# pass 3) over a partition with UNEQUAL owned-dof counts per rank --
# the shape that breaks a padded allgather -- resolved point-to-point. Same gating convention as physics_mesh_mpi_test.cpp
# above; never run in this environment.
fuse_tests_gated_by(FUSE_ENABLE_MPI physics_dof_map_mpi_test.cpp)
if(FUSE_ENABLE_MPI)
  fuse_add_mpi_test(parallel physics_dof_map_mpi SRC_DIR . RANKS 2 3 LIBS fuse::physics_kit fuse::field)
endif()

# fe_transfer's own partition independence over a real communicator -- the
# same body (fe_transfer_shared_bodies.hpp) fe_transfer_emulated_ranks_
# test.cpp runs on emulated ranks at tier 0. Same gating convention as
# physics_mesh_mpi_test.cpp above; never run in this environment.
fuse_tests_gated_by(FUSE_ENABLE_MPI physics_fe_transfer_mpi_test.cpp)
if(FUSE_ENABLE_MPI)
  fuse_add_mpi_test(parallel physics_fe_transfer_mpi SRC_DIR . RANKS 2 3 LIBS fuse::physics_kit fuse::field)
endif()

# The same audit test/CMakeLists.txt runs over test/<layer>/: a *_test.cpp in
# this directory that is neither registered above nor declared gated would
# run nowhere, silently. fuse_add_gtest / fuse_add_mpi_test record the
# relative source path ("./<name>_test.cpp" with SRC_DIR .), and
# fuse_tests_gated_by records what it is given, so both spellings are
# accepted here.
file(GLOB _fuse_physics_test_files RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp)
get_property(_fuse_physics_registered GLOBAL PROPERTY FUSE_REGISTERED_TEST_SOURCES)
get_property(_fuse_physics_gated GLOBAL PROPERTY FUSE_GATED_TEST_SOURCES)
set(_fuse_physics_unregistered "")
foreach(f IN LISTS _fuse_physics_test_files)
  if(NOT f IN_LIST _fuse_physics_registered AND NOT "./${f}" IN_LIST _fuse_physics_registered
     AND NOT f IN_LIST _fuse_physics_gated AND NOT "./${f}" IN_LIST _fuse_physics_gated)
    list(APPEND _fuse_physics_unregistered ${f})
  endif()
endforeach()
if(_fuse_physics_unregistered)
  list(JOIN _fuse_physics_unregistered "\n    " _fuse_physics_unregistered_text)
  message(FATAL_ERROR "fuse physics-kit: test source(s) registered nowhere, so they would run nowhere:\n"
                      "    ${_fuse_physics_unregistered_text}\n"
                      "  Register each with fuse_add_gtest / fuse_add_mpi_test (SRC_DIR .), or declare it "
                      "gated with fuse_tests_gated_by(<option> <file>).")
endif()
list(LENGTH _fuse_physics_test_files _n_physics_files)
message(STATUS "fuse physics-kit: ${_n_physics_files} test source(s) on disk, every one registered or gated")

# The `slow` label is a directory-scoped test property (cmake/
# FuseSlowTests.cmake), so it is applied here for the rows this directory
# registers.
fuse_label_slow_tests()
