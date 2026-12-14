# SPDX-License-Identifier: BSD-3-Clause
# Driver for the "install.consumer_find_package" ctest entry.
# ctest's add_test COMMAND runs one program; this is that
# program -- a `cmake -P` script, since the check is itself three separate
# cmake invocations (install, configure a second project, build it), not one
# executable.
#
# Required -D arguments: FUSE_BUILD_DIR, FUSE_INSTALL_PREFIX, CONSUMER_SRC_DIR,
# CONSUMER_BUILD_DIR, CMAKE_COMMAND, CMAKE_GENERATOR, CMAKE_PREFIX_PATH.
foreach(_fuse_required FUSE_BUILD_DIR FUSE_INSTALL_PREFIX CONSUMER_SRC_DIR
                        CONSUMER_BUILD_DIR CMAKE_COMMAND CMAKE_GENERATOR)
  if(NOT DEFINED ${_fuse_required})
    message(FATAL_ERROR "run-smoke-test.cmake: -D${_fuse_required}=... is required")
  endif()
endforeach()

file(REMOVE_RECURSE "${FUSE_INSTALL_PREFIX}" "${CONSUMER_BUILD_DIR}")

message(STATUS "install.consumer_find_package: cmake --install ${FUSE_BUILD_DIR}")
execute_process(
  COMMAND "${CMAKE_COMMAND}" --install "${FUSE_BUILD_DIR}" --prefix "${FUSE_INSTALL_PREFIX}"
  RESULT_VARIABLE _fuse_rc)
if(NOT _fuse_rc EQUAL 0)
  message(FATAL_ERROR "cmake --install failed (${_fuse_rc})")
endif()

# The install prefix itself goes first on the consumer's search path: a
# dependency this build FETCHED (Kokkos, fmt, ... on a FUSE_ALLOW_FETCH=ON
# configure, every CI leg) has no prefix of its own to forward, but
# `cmake --install` above put its package config into this same prefix, so
# the consumer finds that copy -- the one fuse-coupler was built against.
# An installed dependency still resolves through the <pkg>_DIR forwarded in
# FUSE_CONSUMER_DEP_ARGS, which find_package consults before any prefix.
set(_fuse_consumer_prefix_path "${FUSE_INSTALL_PREFIX}" ${CMAKE_PREFIX_PATH})

message(STATUS "install.consumer_find_package: configuring the consumer against the install prefix")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -S "${CONSUMER_SRC_DIR}" -B "${CONSUMER_BUILD_DIR}"
          -G "${CMAKE_GENERATOR}"
          "-Dfuse-coupler_DIR=${FUSE_INSTALL_PREFIX}/lib/cmake/fuse-coupler"
          "-DCMAKE_PREFIX_PATH=${_fuse_consumer_prefix_path}"
          "-DWITH_PHYSICS_KIT=${FUSE_WITH_PHYSICS_KIT}"
          "-DWITH_RESTART_IO=${FUSE_WITH_RESTART_IO}"
          "-DWITH_PETSC=${FUSE_WITH_PETSC}"
          # <pkg>_DIR for every package this build's configure found, so the
          # consumer resolves the same ones (test/CMakeLists.txt, optional).
          ${FUSE_CONSUMER_DEP_ARGS}
          # This build's own C/C++ (and Fortran, where enabled) compiler(s)
          # (test/CMakeLists.txt, optional -- empty on a caller that
          # predates this argument): without it, this nested configure
          # falls back to CMake's own default compiler for the invoking
          # shell rather than the one this build actually used, which
          # fails the consumer's cxx_std_20 requirement on a host whose
          # default c++ predates C++20.
          ${FUSE_CONSUMER_COMPILER_ARGS}
  RESULT_VARIABLE _fuse_rc)
if(NOT _fuse_rc EQUAL 0)
  message(FATAL_ERROR "configuring the install consumer failed (${_fuse_rc}) -- "
                      "find_package(fuse-coupler) does not work")
endif()

message(STATUS "install.consumer_find_package: building the consumer")
execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${CONSUMER_BUILD_DIR}"
  RESULT_VARIABLE _fuse_rc)
if(NOT _fuse_rc EQUAL 0)
  message(FATAL_ERROR "building the install consumer failed (${_fuse_rc})")
endif()

message(STATUS "install.consumer_find_package: running the consumer")
execute_process(
  COMMAND "${CONSUMER_BUILD_DIR}/consumer"
  RESULT_VARIABLE _fuse_rc)
if(NOT _fuse_rc EQUAL 0)
  message(FATAL_ERROR "the installed-and-linked consumer exited ${_fuse_rc}")
endif()
if(FUSE_WITH_PHYSICS_KIT)
  message(STATUS "install.consumer_find_package: running the physics_kit consumer")
  execute_process(
    COMMAND "${CONSUMER_BUILD_DIR}/consumer_physics"
    RESULT_VARIABLE _fuse_rc)
  if(NOT _fuse_rc EQUAL 0)
    message(FATAL_ERROR "the installed-and-linked physics_kit consumer exited ${_fuse_rc}")
  endif()
endif()
if(FUSE_WITH_RESTART_IO)
  message(STATUS "install.consumer_find_package: running the restart_io consumer")
  execute_process(
    COMMAND "${CONSUMER_BUILD_DIR}/consumer_restart"
    WORKING_DIRECTORY "${CONSUMER_BUILD_DIR}"
    RESULT_VARIABLE _fuse_rc)
  if(NOT _fuse_rc EQUAL 0)
    message(FATAL_ERROR "the installed-and-linked restart_io consumer exited ${_fuse_rc}")
  endif()
endif()
