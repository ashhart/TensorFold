// Planted faults of the Inkling 2 experts contract: the decode kernels with one rounding, order or input rule changed.
#define EXPERTS_NO_KERNELS
#include "experts.cl"

// NVFP4 gate_up: 1 drops a NaN x, 2 writes an input, 3 loses a group, 4 sums in half precision
NV_KERNEL(tf_ctl_ink2_nvfp4_nan, 1, 1)
NV_KERNEL(tf_ctl_ink2_nvfp4_write, 1, 2)
NV_KERNEL(tf_ctl_ink2_nvfp4_tail, 1, 3)
NV_KERNEL(tf_ctl_ink2_nvfp4_half, 1, 4)
NV_KERNEL(tf_ctl_ink2_nvfp4_order, 1, 5)
NV_KERNEL(tf_ctl_ink2_nvfp4_trunc, 1, 6)
// MXFP8 gate_up: the blocks of eight k groups summed last to first.
MX_KERNEL(tf_ctl_ink2_mxfp8_order, 1, 1)

// Run before every repetition of a contract case: leaves NaN, infinity and denormal patterns in the registers.
KERNEL(64) void tf_parasite(global uint *junk, uint n) {
  const uint id = get_global_id(0);
  uint8 r = (uint8)(0x7fc00001u + id);
  float8 acc = (float8)(as_float(0xff800000u));
  for (uint i = 0; i < n; i++) {
    r = r * 33u + i;
    acc = acc * as_float8(r) + as_float8(r ^ (uint8)(0x00000001u));
  }
  junk[id % 1024] = as_uint(acc.s0) ^ r.s0;
}
