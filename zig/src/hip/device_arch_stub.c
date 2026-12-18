// Host-only HIP modules have no installed property ABI and cannot identify a physical device.
#include <stddef.h>
int tf_hip_device_arch(void *properties, int device, char *out, size_t capacity) {
    (void)properties; (void)device; (void)out; (void)capacity;
    return -1;
}
