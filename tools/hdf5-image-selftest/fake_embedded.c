/* SPDX-License-Identifier: BSD-3-Clause */
/* Stands in for an HDF5 implementation embedded inside another library
 * (issue #16's real-world case: an earlier MOAB install defined H5open and
 * about 3600 other H5* symbols directly in libMOAB, with no libhdf5
 * dependency of its own). Compiled into a library whose NAME does not
 * match libhdf5/libhdf5_hl, so tools/probe-hdf5-images.sh's path-matching
 * image count cannot see it -- exactly the blind spot the dladdr() check
 * in tools/probe-hdf5-images.c closes. */
int H5open(void) { return 1; }
