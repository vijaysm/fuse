#!/usr/bin/env bash
# tools/probe-hdf5-images-selftest.sh -- exercises the H5open-image check
# tools/probe-hdf5-images.c and tools/probe-hdf5-images.sh added for issue
# #16, WITHOUT needing a real MOAB/LowFive/HDF5 install: the question under
# test is only "does dladdr() on dlsym(RTLD_DEFAULT, 'H5open') correctly
# tell apart a normal shared libhdf5 from HDF5 embedded in a differently
# named library", and that question is answerable with two tiny stub
# libraries built from tools/hdf5-image-selftest/*.c by any C compiler.
#
# Two cases, both exercised and both required to classify correctly:
#   GOOD -- the harness links only a stub shaped like libhdf5 (by name).
#           H5open must resolve to that same image: no hazard.
#   EMBEDDED -- the harness ALSO links a stub whose name does NOT match
#           libhdf5/libhdf5_hl but which also defines H5open, loaded so the
#           dynamic linker resolves H5open there instead -- the issue #16
#           scenario. H5open must resolve to an image absent from the
#           libhdf5-by-name count: hazard detected.
#
# This script does not call tools/probe-hdf5-images.sh (that script is
# wired specifically to build probe-hdf5-images.c against a real
# MOAB+LowFive+HDF5 installation); it duplicates only the small
# path-matching comparison, clearly marked below, so this selftest needs no
# such installation. Exits 0 iff both cases were classified correctly.
#
# Platform note: which of two libraries defining the same global symbol
# "wins" dlsym(RTLD_DEFAULT, ...) is a property of the platform's dynamic
# linker and load order. This selftest controls load order via link order
# (the EMBEDDED case links the non-hdf5-named stub first); measured PASS on
# macOS (dyld, flat-namespace dlsym resolution) -- confirm it also passes
# with the glibc ld.so on a Linux host before trusting it there.

set -u -o pipefail

die() { echo "probe-hdf5-images-selftest.sh: $*" >&2; exit 2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$HERE/hdf5-image-selftest"
[ -f "$SRC_DIR/harness.c" ] || die "cannot find $SRC_DIR/harness.c"

CC=${CC:-cc}
command -v "$CC" >/dev/null 2>&1 || die "C compiler '$CC' not found (set CC)"

BUILD_DIR=${FUSE_PROBE_SELFTEST_BUILD_DIR:-}
if [ -z "$BUILD_DIR" ]; then
  BUILD_DIR=$(mktemp -d 2>/dev/null) || BUILD_DIR="./.fuse-probe-selftest-build-$$"
fi
mkdir -p "$BUILD_DIR" || die "cannot create build directory '$BUILD_DIR'"
cleanup() { [ "${FUSE_PROBE_SELFTEST_KEEP_BUILD:-0}" = "1" ] || rm -rf "$BUILD_DIR"; }
trap cleanup EXIT

UNAME_S=$(uname -s)
if [ "$UNAME_S" = "Darwin" ]; then
  SOEXT=dylib
  HDF5NAME="libhdf5.900.$SOEXT"      # matches probe-hdf5-images.sh's own macOS regex
  SHARED_FLAGS=(-dynamiclib)
else
  SOEXT=so
  HDF5NAME="libhdf5.$SOEXT.900"      # matches probe-hdf5-images.sh's own Linux regex
  SHARED_FLAGS=(-shared -fPIC)
fi
OTHERNAME="libfakemoab.$SOEXT"        # deliberately NOT matching libhdf5*

"$CC" "${SHARED_FLAGS[@]}" -o "$BUILD_DIR/$HDF5NAME" "$SRC_DIR/fake_hdf5.c" \
  || die "failed to build the libhdf5 stub"
"$CC" "${SHARED_FLAGS[@]}" -o "$BUILD_DIR/$OTHERNAME" "$SRC_DIR/fake_embedded.c" \
  || die "failed to build the embedded-HDF5 stub"

RPATH_FLAGS=(-Wl,-rpath,"$BUILD_DIR")

# GOOD case: harness links only the libhdf5-shaped stub.
"$CC" -o "$BUILD_DIR/good" "$SRC_DIR/harness.c" \
  "$BUILD_DIR/$HDF5NAME" "${RPATH_FLAGS[@]}" \
  || die "failed to build the GOOD harness"

# EMBEDDED case: harness links the non-hdf5-named stub FIRST (link order
# decides load order, which decides which H5open glibc's ld.so resolves
# dlsym(RTLD_DEFAULT, ...) to), then the libhdf5-shaped stub second.
"$CC" -o "$BUILD_DIR/embedded" "$SRC_DIR/harness.c" \
  "$BUILD_DIR/$OTHERNAME" "$BUILD_DIR/$HDF5NAME" "${RPATH_FLAGS[@]}" \
  || die "failed to build the EMBEDDED harness"

run_and_get_h5open_image() {
  local bin=$1 log=$2
  if [ "$UNAME_S" = "Darwin" ]; then
    env DYLD_PRINT_LIBRARIES=1 "$bin" >"$log" 2>&1
  else
    env LD_DEBUG=libs "$bin" >"$log" 2>&1
  fi
  grep -oE '^probe: h5open_image=.*' "$log" | sed 's/^probe: h5open_image=//' | tail -1
}

get_hdf5_named_images() {
  local log=$1
  if [ "$UNAME_S" = "Darwin" ]; then
    grep -oE '/[^[:space:]]*/libhdf5\.[0-9][0-9A-Za-z.]*\.dylib' "$log" | sort -u
  else
    # See probe-hdf5-images.sh's own comment on why both forms are needed:
    # "trying file=" is absent when an RPATH with exactly one directory
    # resolves on the first attempt (measured with THIS selftest).
    grep -oE '(file=|calling (init|fini): )[^[:space:];]*/libhdf5\.so[0-9.]*' "$log" \
      | sed -E 's/^(file=|calling (init|fini): )//' | sort -u
  fi
}

FAIL=0

GOOD_LOG="$BUILD_DIR/good.run.log"
GOOD_H5OPEN=$(run_and_get_h5open_image "$BUILD_DIR/good" "$GOOD_LOG")
GOOD_HDF5_PATHS=$(get_hdf5_named_images "$GOOD_LOG")
echo "probe-hdf5-images-selftest.sh: GOOD case: h5open_image='$GOOD_H5OPEN'"
echo "probe-hdf5-images-selftest.sh: GOOD case: libhdf5-named image(s):"
printf '%s\n' "$GOOD_HDF5_PATHS" | sed 's/^/  /'
if [ -n "$GOOD_H5OPEN" ] && printf '%s\n' "$GOOD_HDF5_PATHS" | grep -qxF "$GOOD_H5OPEN"; then
  echo "probe-hdf5-images-selftest.sh: GOOD case classified correctly (no hazard)."
else
  echo "probe-hdf5-images-selftest.sh: GOOD case MISCLASSIFIED -- expected H5open to match a counted libhdf5 image." >&2
  FAIL=1
fi

EMBEDDED_LOG="$BUILD_DIR/embedded.run.log"
EMBEDDED_H5OPEN=$(run_and_get_h5open_image "$BUILD_DIR/embedded" "$EMBEDDED_LOG")
EMBEDDED_HDF5_PATHS=$(get_hdf5_named_images "$EMBEDDED_LOG")
echo "probe-hdf5-images-selftest.sh: EMBEDDED case: h5open_image='$EMBEDDED_H5OPEN'"
echo "probe-hdf5-images-selftest.sh: EMBEDDED case: libhdf5-named image(s):"
printf '%s\n' "$EMBEDDED_HDF5_PATHS" | sed 's/^/  /'
if [ -n "$EMBEDDED_H5OPEN" ] && ! printf '%s\n' "$EMBEDDED_HDF5_PATHS" | grep -qxF "$EMBEDDED_H5OPEN"; then
  echo "probe-hdf5-images-selftest.sh: EMBEDDED case classified correctly (hazard detected)."
else
  echo "probe-hdf5-images-selftest.sh: EMBEDDED case MISCLASSIFIED -- expected H5open to resolve OUTSIDE the counted libhdf5 image(s), simulating an embedded copy." >&2
  FAIL=1
fi

if [ "$FAIL" -eq 0 ]; then
  echo "probe-hdf5-images-selftest.sh: PASS -- both cases classified correctly."
  exit 0
fi
echo "probe-hdf5-images-selftest.sh: FAIL -- see above." >&2
exit 1
