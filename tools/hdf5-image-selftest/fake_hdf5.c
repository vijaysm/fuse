/* SPDX-License-Identifier: BSD-3-Clause */
/* Stands in for a real libhdf5: defines H5open with nothing else, so the
 * selftest's harness.c (tools/hdf5-image-selftest/harness.c) can dlsym it
 * without linking the real library. Not used directly by
 * tools/probe-hdf5-images.sh -- see tools/probe-hdf5-images-selftest.sh's
 * own header comment for what this directory tests and why. */
int H5open(void) { return 0; }
