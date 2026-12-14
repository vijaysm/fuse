# SPDX-License-Identifier: BSD-3-Clause
# pybind11 module `_pfuse`, gated by FUSE_ENABLE_PYTHON (cmake/FuseDependencies.cmake, default
# OFF). See docs/dev/python-surface.md for the design this implements.
#
# pybind11_DIR is read from the chosen interpreter's own pybind11.get_cmake_dir() -- never
# hand-searched -- so find_package(pybind11) below resolves against exactly the interpreter the
# caller built for.
find_package(pybind11 REQUIRED)

pybind11_add_module(_pfuse MODULE
  src/module.cpp
  src/base_bindings.cpp
  src/model_bindings.cpp
  src/field_bindings.cpp
  src/component_bindings.cpp
  src/restart_bindings.cpp
)

target_link_libraries(_pfuse PRIVATE
  fuse::model
  fuse::runtime
  fuse::backend
  fuse::ir
  fuse::schedule
)

# No PETSc, no Fortran. MPI and restart-to-disk ride on whatever this fuse build already
# turned on (docs/dev/python-surface.md, "MPI", "Restart"):
#   - fuse::runtime/fuse::backend already carry MPI support when FUSE_ENABLE_MPI=ON (the SAME
#     libraries a native driver links), so RunnerConfig.base_communicator/force_this_process
#     are ALWAYS bound (component_bindings.cpp) -- they are plain MPI_Comm_c2f ints, never
#     mpi.h, so the binding compiles either way; a Runner.initialize() with one set on a build
#     without MPI refuses with E-RT-TRANSPORT-NOMPI, the same refusal a native caller gets.
#   - fuse::native::NativeMeshBackend (fuse::backend, unconditional -- src/CMakeLists.txt's own
#     comment: "built in every configuration") is selectable as Session(graph, backend="native").
#   - fuse::restart_io (FileLayout/create_restart_point/open_restart_point and the MPI
#     collective writer) is linked, and PFUSE_HAVE_RESTART_IO defined, only under
#     FUSE_ENABLE_HDF5; Session.write_restart_point()/restore_restart_point() raise a plain
#     TypeError naming the missing option otherwise. fuse::MoabBackend and a Python Component's
#     own ImplicitComponent are NOT bound in this version -- see docs/dev/python-surface.md,
#     "What this does not expose" for the recorded scope decision.
if(FUSE_ENABLE_HDF5)
  target_link_libraries(_pfuse PRIVATE fuse::restart_io)
  target_compile_definitions(_pfuse PRIVATE PFUSE_HAVE_RESTART_IO=1)
endif()

# Built in-tree, not installed: the module lands at <build>/python/_pfuse*.so, and
# pfuse/__init__.py is copied alongside it so `PYTHONPATH=<build>/python python -c "import
# pfuse"` works directly from a configured build tree without an install step.
add_custom_command(TARGET _pfuse POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory
          ${CMAKE_CURRENT_SOURCE_DIR}/pfuse
          $<TARGET_FILE_DIR:_pfuse>/pfuse
  COMMAND ${CMAKE_COMMAND} -E copy
          $<TARGET_FILE:_pfuse>
          $<TARGET_FILE_DIR:_pfuse>/pfuse/$<TARGET_FILE_NAME:_pfuse>
  COMMENT "pfuse: staging pfuse/ package next to the built extension"
)

# pip install (pyproject.toml, scikit-build-core): the package directory and the
# extension inside it, in the `pfuse` component that the wheel installs alone.
# SKBUILD is set only by scikit-build-core, so a plain `cmake --install` of FUSE
# does not write a Python package into the C++ prefix.
if(SKBUILD)
  install(DIRECTORY pfuse/ DESTINATION pfuse COMPONENT pfuse
          FILES_MATCHING PATTERN "*.py")
  install(TARGETS _pfuse LIBRARY DESTINATION pfuse COMPONENT pfuse)
endif()

if(FUSE_ENABLE_TESTS)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  # One ctest row per acceptance test file, so a failure names the file without the whole
  # suite needing to run to isolate it (docs/dev/python-surface.md, "Build/CMake integration").
  # PYTHONPATH points at the staged pfuse/ package directory created above.
  foreach(_pfuse_test IN ITEMS buffers graph yaml runtime newton dn_heat_rows analytic_problem
                              restart native_backend)
    # test_restart.py writes and reads real restart points, which pfuse can do
    # only in a build with restart I/O (FUSE_ENABLE_HDF5).
    if(_pfuse_test STREQUAL "restart" AND NOT FUSE_ENABLE_HDF5)
      continue()
    endif()
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_${_pfuse_test}.py)
      add_test(NAME python.${_pfuse_test}
               COMMAND ${CMAKE_COMMAND} -E env
                       PYTHONPATH=$<TARGET_FILE_DIR:_pfuse>
                       ${Python3_EXECUTABLE} -m pytest -q
                       ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_${_pfuse_test}.py)
      set_tests_properties(python.${_pfuse_test} PROPERTIES LABELS "python")
    endif()
  endforeach()

  # The MPI-restart round trip: genuinely multi-process (srun/mpirun -n 2), not something a
  # single-process `pytest` row can exercise -- mirrors the C++ side's own
  # fuse_add_mpi_test()/MPIEXEC_EXECUTABLE pattern (test/CMakeLists.txt), rather than inventing a
  # second launch mechanism for Python. Registered only when both an MPI-enabled build AND
  # restart I/O are present; skipped at the top of test_restart_mpi.py (mpi4py import, rank
  # count) if run outside this registration for any reason.
  if(FUSE_ENABLE_MPI AND FUSE_ENABLE_HDF5 AND
     EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_restart_mpi.py)
    add_test(NAME python.restart_mpi
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                     ${CMAKE_COMMAND} -E env
                     PYTHONPATH=$<TARGET_FILE_DIR:_pfuse>
                     ${Python3_EXECUTABLE} -m pytest -q
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_restart_mpi.py)
    set_tests_properties(python.restart_mpi PROPERTIES LABELS "python;mpi")
  endif()
endif()
