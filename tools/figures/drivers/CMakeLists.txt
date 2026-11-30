# Figure-data drivers for docs/user, built with -DFUSE_BUILD_FIGURE_DRIVERS=ON.
# Tools, not tests or examples: each is run by hand, and the matching script
# under tools/figures/ turns the CSV it writes into the figure under
# docs/user/figures/. No library source, test or example file is linked
# into it beyond the public headers fuse::runtime/fuse::backend already
# export, plus examples/dn_heat/dn_component.hpp (header-only, unmodified).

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
