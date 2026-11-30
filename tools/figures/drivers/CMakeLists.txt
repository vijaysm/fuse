# Figure-data drivers for docs/user (see tools/figures/drivers/coupling_data.cpp
# for what each mode measures). A tool, not a test or example: it is built
# unconditionally alongside fuse_write_golden_descriptor and run manually, by
# the matching script under tools/figures/, to produce the CSV behind a
# documentation figure. No library source, test or example file is linked
# into it beyond the public headers fuse::runtime/fuse::backend already
# export, plus examples/dn_heat/dn_component.hpp (header-only, unmodified).

add_executable(fuse_figure_driver_coupling coupling_data.cpp)
target_link_libraries(fuse_figure_driver_coupling PRIVATE fuse::runtime fuse::backend)
target_include_directories(fuse_figure_driver_coupling PRIVATE
    ${CMAKE_SOURCE_DIR}/examples/dn_heat)
