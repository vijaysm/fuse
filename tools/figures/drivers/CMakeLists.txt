# SPDX-License-Identifier: BSD-3-Clause
# Figure-data drivers for docs/user, built with -DFUSE_BUILD_FIGURE_DRIVERS=ON.
# Tools, not tests or examples: each is run by hand, and the matching script
# under tools/figures/ turns the CSV it writes into the figure under
# docs/user/figures/. They use only the libraries' public headers (the
# coupling driver also includes examples/dn_heat/dn_component.hpp).

add_executable(fuse_figure_driver_coupling coupling_data.cpp)
target_link_libraries(fuse_figure_driver_coupling PRIVATE fuse::runtime fuse::backend)
target_include_directories(fuse_figure_driver_coupling PRIVATE
    ${CMAKE_SOURCE_DIR}/examples/dn_heat)

add_executable(fuse_driver_transfer_supermesh_study transfer_supermesh_study.cpp)
target_link_libraries(fuse_driver_transfer_supermesh_study PRIVATE fuse::backend)

if(FUSE_ENABLE_PHYSICS_KIT)
  add_executable(fuse_driver_transfer_fe_methods transfer_fe_methods.cpp)
  target_link_libraries(fuse_driver_transfer_fe_methods PRIVATE fuse::physics_kit fuse::backend)
endif()

# Restart at a different rank count (docs/user/restart.md). Needs the HDF5
# restart writer with MPI-IO; links the build tree's fuse::restart_io, which
# the installed package does not export.
if(TARGET fuse::restart_io AND FUSE_ENABLE_MPI)
  add_executable(runtime_restart_rank_change_driver runtime_restart_rank_change_driver.cpp)
  target_link_libraries(runtime_restart_rank_change_driver PRIVATE fuse::restart_io MPI::MPI_CXX)
endif()

# Solver and physics-kit figures (docs/user/linear-algebra.md, integrators.md,
# physics-kit.md).
if(FUSE_ENABLE_PHYSICS_KIT)
  add_executable(solvers_gmres_pcg_driver gmres_pcg_residuals.cpp)
  add_executable(solvers_newton_krylov_driver newton_krylov_residuals.cpp)
  add_executable(solvers_temporal_order_driver temporal_order.cpp)
  add_executable(solvers_gray_scott_splitting_driver gray_scott_splitting.cpp)
  foreach(t solvers_gmres_pcg_driver solvers_newton_krylov_driver
            solvers_temporal_order_driver solvers_gray_scott_splitting_driver)
    target_link_libraries(${t} PRIVATE fuse::physics_kit)
  endforeach()
endif()
