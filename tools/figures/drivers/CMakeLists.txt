# Standalone CMake project for the documentation figure drivers under
# tools/figures/drivers. These programs link against an ALREADY BUILT and
# installed FUSE (find_package(fuse-coupler), the external-consumer path
# docs/user/physics-kit.md and docs/user/quickstart.md describe) and are
# not part of the main FUSE build: no change to the library's own
# CMakeLists.txt, source, tests or examples is needed to build them.
#
# Configure and build, pointed at an installed FUSE:
#   cmake -S tools/figures/drivers -B build-drivers -Dfuse-coupler_DIR=<install>/lib/cmake/fuse-coupler
#   cmake --build build-drivers -j
cmake_minimum_required(VERSION 3.20)
project(fuse_docs_figure_drivers CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(fuse-coupler CONFIG REQUIRED COMPONENTS physics_kit)

add_executable(solvers_gmres_pcg_driver gmres_pcg_residuals.cpp)
target_link_libraries(solvers_gmres_pcg_driver PRIVATE fuse::physics_kit)

add_executable(solvers_newton_krylov_driver newton_krylov_residuals.cpp)
target_link_libraries(solvers_newton_krylov_driver PRIVATE fuse::physics_kit)

add_executable(solvers_temporal_order_driver temporal_order.cpp)
target_link_libraries(solvers_temporal_order_driver PRIVATE fuse::physics_kit)

add_executable(solvers_gray_scott_splitting_driver gray_scott_splitting.cpp)
target_link_libraries(solvers_gray_scott_splitting_driver PRIVATE fuse::physics_kit)
