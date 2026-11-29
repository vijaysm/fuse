/* The exact mechanism tools/probe-hdf5-images.c's own H5open check uses
 * (dladdr() on dlsym(RTLD_DEFAULT, "H5open")), isolated from the real
 * MOAB/LowFive/HDF5 dependencies so tools/probe-hdf5-images-selftest.sh can
 * exercise it with nothing but a C compiler. Prints the exact same
 * "probe: h5open_image=..." line the real probe prints, so the selftest
 * script's parsing is identical to probe-hdf5-images.sh's own. */
#include <dlfcn.h>
#include <stdio.h>

int main(void) {
  void* const h5open = dlsym(RTLD_DEFAULT, "H5open");
  Dl_info info;
  if (h5open != 0 && dladdr(h5open, &info) != 0 && info.dli_fname != 0) {
    printf("probe: h5open_image=%s\n", info.dli_fname);
  } else {
    printf("probe: h5open_image=NOTFOUND\n");
  }
  return 0;
}
