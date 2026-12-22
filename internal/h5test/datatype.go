// Package h5test provides native HDF5 diagnostics for tests.
package h5test

/*
#cgo linux,!arm64 CFLAGS: -I/usr/lib/x86_64-linux-gnu/hdf5/serial/include
#cgo linux,arm64 CFLAGS: -I/usr/lib/aarch64-linux-gnu/hdf5/serial/include
#include "hdf5.h"

#if H5_VERSION_GE(1,12,0)
static herr_t count_id(hid_t id, void *count) {
    ++*(int *)count;
    return 0;
}
#endif

static int datatype_count(void) {
#if H5_VERSION_GE(1,12,0)
    int count = 0;
    if (H5Iiterate(H5I_DATATYPE, count_id, &count) < 0)
        return -1;
    return count;
#else
    return -1;
#endif
}
*/
import "C"

// DatatypeCount returns the number of open datatype IDs, or -1 on failure
// or when H5Iiterate is unavailable (HDF5 before 1.12).
func DatatypeCount() int {
	return int(C.datatype_count())
}
