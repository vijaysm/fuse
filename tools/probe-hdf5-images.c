/* SPDX-License-Identifier: BSD-3-Clause */
// A reproducer for the two-HDF5-image hazard (docs/user/lowfive.md):
// a binary that links both MOAB and LowFive may load TWO independent
// `libhdf5` images -- one through each library's own linkage -- because
// MOAB's HDF5 dependency is recorded as an absolute path while LowFive's may
// resolve, via its own LC_RPATH (macOS) / RPATH (Linux), to a different
// prefix. dyld/ld.so then treat them as two distinct shared objects, each
// with its own copy of HDF5's process-wide state (the property-list table,
// the VOL connector registry, free lists, ...), and a handle minted by one
// image is meaningless to the other.
//
// Despite the `.c` name (kept for historical reasons), this is a
// C++ translation unit: both MOAB's and LowFive's public APIs are C++
// classes with no C binding, so a probe that actually links against them
// cannot be written in C. tools/probe-hdf5-images.sh compiles it with a C++
// compiler (`-x c++`) rather than renaming the file.
//
// This file only has to link against both libraries and exercise one real,
// non-inlinable call through each; tools/probe-hdf5-images.sh does the
// counting, by running the resulting binary under a library-loader trace
// (DYLD_PRINT_LIBRARIES=1 on macOS, LD_DEBUG=libs on Linux) and counting the
// distinct resolved paths that match `libhdf5` / `libhdf5_hl`.
//
// WHY A SEPARATE H5Pcreate CALL IN main(), NOT JUST THE TWO LIBRARY CALLS.
// dyld maps every directly and transitively linked dylib at process launch
// whether or not any of its symbols are ever referenced, so the image count
// alone does not need a live call to appear. The H5Pcreate/H5Pclose pair
// below exists to reproduce the SILENT form of the hazard, not just the
// image count: it creates a file-access property list through whichever
// HDF5 this translation unit was linked against (the .sh wrapper's
// `--hdf5-prefix`, meant to mirror whatever `find_package(HDF5)` resolves to
// for the LowFive feature) and hands that property-list id to LowFive's
// `H5VOLProperty::apply()`, exactly as `fuse::LowFiveTransport::build_plan()`
// does (src/transport/lowfive_transport.cpp). When the two libraries are
// bound to different HDF5 images, `H5VOLProperty::apply()`'s own
// `H5Pset_vol` reports "not a file VOL ID" -- a property-list id from one
// image's id table is not a valid id in the other's -- even though the
// process links without error and nothing crashes. That silence, measured
// directly (see docs/user/lowfive.md), is the hazard this probe exists to
// catch before it reaches a coupled run.
// BLIND SPOT THIS FILE ALSO COVERS (issue #16): the image count above only
// sees an HDF5 whose symbols live in a file matching `libhdf5`/`libhdf5_hl`
// by NAME. A library that statically links HDF5 into itself -- an earlier
// MOAB install here defined roughly 3600 `H5*` symbols directly in
// `libMOAB.{dylib,so}` and listed no `libhdf5` dependency at all -- carries
// the exact same hazard (two independent definitions of HDF5's process-wide
// state) while the name-matching count still reports a clean "one image of
// each", because the embedded copy is invisible to it. `dladdr()` on
// `dlsym(RTLD_DEFAULT, "H5open")` answers a different question than the
// loader trace: not "which files got mapped", but "which one the dynamic
// linker actually resolves this symbol to", so it sees an embedded copy the
// path count cannot. `probe-hdf5-images.sh` compares this file's path
// against the same `libhdf5`/`libhdf5_hl` paths it already counts, and
// fails the probe if they disagree -- the mismatch is exactly what an
// embedded, un-counted HDF5 looks like.
//
// dladdr()/Dl_info are a glibc (GNU) extension on Linux, not declared by
// <dlfcn.h> under glibc's default feature-test macros (macOS's libc
// declares them unconditionally); _GNU_SOURCE must be defined before the
// first system header is included to have any effect, hence ahead of
// hdf5.h/moab/lowfive below despite being needed only for the dlfcn.h
// include further down.
#define _GNU_SOURCE

#include <hdf5.h>
#include <moab/Core.hpp>
#include <lowfive/vol-metadata.hpp>
#include <lowfive/H5VOLProperty.hpp>

#include <dlfcn.h>

#include <cstdio>

int main(void) {
  // Forces linkage through MOAB's own copy of libhdf5 (every MOAB build in
  // this codebase's tier 2 links HDF5 unconditionally for mesh I/O).
  moab::Core core;
  (void)core;

  // Forces linkage through LowFive's own copy: constructing the VOL
  // singleton and applying it to a property list is exactly
  // fuse::LowFiveTransport's own sequence.
  LowFive::MetadataVOL& vol = LowFive::MetadataVOL::create_MetadataVOL();
  LowFive::H5VOLProperty prop(vol);

  const hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
  if (fapl < 0) {
    std::fprintf(stderr, "probe: H5Pcreate(H5P_FILE_ACCESS) failed\n");
    return 2;
  }
  prop.apply(fapl);

  // Read the connector back off the property list and compare it with the
  // one just registered -- not "the call returned 0", exactly the check
  // LowFiveTransport::build_plan() makes before trusting the connector is
  // live (E-TRANSPORT-LF-VOL).
  hid_t on_list = H5I_INVALID_HID;
  const herr_t got = H5Pget_vol_id(fapl, &on_list);
  const int matches = (got >= 0) && (on_list == prop.vol_id);
  if (on_list >= 0) H5VLclose(on_list);
  H5Pclose(fapl);

  std::printf("probe: vol_id=%lld fapl_vol_matches=%s\n",
              (long long)prop.vol_id, matches ? "yes" : "NO");

  // Which image actually DEFINES the symbol the loader resolves "H5open"
  // to -- see this file's own header comment on why this answers a
  // different question than the path-matching image count above.
  // probe-hdf5-images.sh greps this exact line and compares the path
  // against the `libhdf5`/`libhdf5_hl` paths it already found.
  void* const h5open = dlsym(RTLD_DEFAULT, "H5open");
  Dl_info info;
  if (h5open != nullptr && dladdr(h5open, &info) != 0 && info.dli_fname != nullptr) {
    std::printf("probe: h5open_image=%s\n", info.dli_fname);
  } else {
    std::printf("probe: h5open_image=NOTFOUND\n");
  }

  return matches ? 0 : 1;
}
