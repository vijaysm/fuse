# SPDX-License-Identifier: BSD-3-Clause
# Standalone consumer project for the Fortran install/find_package() smoke
# test (ABI-FORTRAN-CONSUMER, build-evidence/abi-matrix.toml), modelled on
# test/install_consumer/CMakeLists.txt: NOT part of
# the main superbuild -- test/CMakeLists.txt's "abi.install_consumer_fortran"
# registration configures this as its own independent project, against an
# install prefix, exactly the way a real downstream Fortran code would.
cmake_minimum_required(VERSION 3.24)
# CXX is enabled alongside Fortran even though this project compiles no C++
# source of its own: fuse-coupler-targets.cmake's find_dependency(Kokkos)
# probes OpenMP_CXX, which CMake's FindOpenMP cannot do in a project that
# never enabled the CXX language at all (confirmed by running this exact
# configure without it: "Could NOT find OpenMP (missing: OpenMP_CXX_FOUND
# CXX)"). fuse::abi-fortran and fuse::abi-static are the only things this
# consumer links; neither needs the consumer to WRITE any C++.
project(fuse_install_consumer_fortran LANGUAGES Fortran CXX)

# fuse::abi-fortran is STATIC, and CMake records a static target's PRIVATE
# link dependencies (fortran/CMakeLists.txt links Threads::Threads PRIVATE,
# for the shim's pthread_once) into the IMPORTED target's own interface --
# the archive cannot carry that dependency the way a .so would, so the
# importing project must be able to resolve Threads::Threads itself too.
# Confirmed by configuring without this line: "the target was not found"
# against fuse::abi-fortran's link interface.
find_package(Threads REQUIRED)
find_package(fuse-coupler CONFIG REQUIRED)

# fuse::abi-fortran's only undefined symbol, fuse_coupler_abi, is defined in
# the table library itself, not in the Fortran shim -- the Fortran binding
# is a deliberate SECOND ABI library specifically so libfuse-abi keeps
# exactly one exported symbol (docs/dev/abi-design.md, "The costs"), which
# means a Fortran participant always links two ABI libraries where a C one
# links one.
#
# fuse::abi (SHARED), not fuse::abi-static: tried static first (matching
# "no extra .so to ship", src/CMakeLists.txt's own stated reason for
# building fuse-abi-static alongside the shared fuse-abi) and it failed at
# this consumer's own final link with undefined YAML::*/_r2d_*/_r3d_*
# symbols -- yaml-cpp and r3d are linked PRIVATE several STATIC-library
# layers down (fuse-coupler-model, fuse-coupler-backend), and that chain is
# not what `install(EXPORT)` forwards to an installed STATIC consumer. The
# shared variant has no such gap because a .so bakes its own PRIVATE
# dependencies into itself at ITS build time, nothing for an installed
# consumer to re-resolve -- confirmed by test/abi/install_consumer/
# CMakeLists.txt (the C sibling) linking fuse::abi for the identical reason.
# Each program opens its graph by its bare relative name, so the fixtures must sit next to the
# built executables, in this build directory. They are copied once, at configure time, rather than
# by a POST_BUILD step per executable: consumer_fortran and adjoint_consumer_fortran read the same
# two_component.yaml, and two POST_BUILD copies to one destination raced under a parallel build
# ("Error copying file", seen in CI).
foreach(_fuse_fixture IN ITEMS two_component.yaml dd_two_component.yaml posit_two_component.yaml)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${_fuse_fixture}
                 ${CMAKE_CURRENT_BINARY_DIR}/${_fuse_fixture} COPYONLY)
endforeach()

add_executable(consumer_fortran ../consumer.f90)
target_link_libraries(consumer_fortran PRIVATE fuse::abi-fortran fuse::abi)

# The double-double and gradient program (arithmetic_consumer.f90) is linked and run the same way,
# with its own two-channel graph (dd_two_component.yaml). It checks its values itself and exits 1
# on a mismatch.
add_executable(arithmetic_consumer_fortran ../arithmetic_consumer.f90)
target_link_libraries(arithmetic_consumer_fortran PRIVATE fuse::abi-fortran fuse::abi)

# The posit program (posit_consumer.f90): the patterns of posit16 and posit32 fields, and a
# binary64 field rounded to posit16 on delivery, with its own graph (posit_two_component.yaml).
add_executable(posit_consumer_fortran ../posit_consumer.f90)
target_link_libraries(posit_consumer_fortran PRIVATE fuse::abi-fortran fuse::abi)

# The reverse sweep program (adjoint_consumer.f90): the adjoint arrays of a coupling the caller steps
# itself, reversed between begin_adjoint_step and end_adjoint_step, checked by the adjoint identity.
# It reads two_component.yaml, like consumer_fortran.
add_executable(adjoint_consumer_fortran ../adjoint_consumer.f90)
target_link_libraries(adjoint_consumer_fortran PRIVATE fuse::abi-fortran fuse::abi)
