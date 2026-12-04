// Inkling 2 image tower on Xe2: widths.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define WG 256

#ifndef SUM_AT  // the order the 16 sub-group partials of a work-group are added in
#define SUM_AT(i, n) (i)
#endif
#ifndef OUT_BF  // the rounding of a stored value to bf16
#define OUT_BF(x) to_bf(x)
#endif
#ifndef K_AT  // the order a GEMM's 16-wide K blocks are chained in
#define K_AT(i, n) (i)
#endif
#ifndef D_AT  // the order a score's dot walks the head dimension in
#define D_AT(i, n) (i)
#endif
#ifndef PAIR_SIGN  // the sign of the partner term of a rotated element: -1 on even indices, +1 on odd
#define PAIR_SIGN(odd) ((odd) ? 1.0f : -1.0f)
#endif
#ifndef MERGE_BF  // the rounding of the merger's activation to bf16
#define MERGE_BF(x) to_bf(x)
#endif
#ifndef POS_BF  // the rounding of the summed position taps to bf16, before the patch row is added
#define POS_BF(x) bfr(x)
#endif

static inline float bf(ushort v) { return as_float((uint)v << 16); }
static inline ushort to_bf(float f) {
  uint u = as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}
static inline float bfr(float f) { return bf(to_bf(f)); }

// A sum over the work-group: each sub-group's 16 lanes by the hardware's reduce, then the 16 partials in order.
static inline float blk_sum(float v, local float *sh) {
  v = sub_group_reduce_add(v);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_local_id() == 0) sh[get_sub_group_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float s = 0.0f;
  for (int i = 0; i < (int)get_num_sub_groups(); i++) s += sh[SUM_AT(i, (int)get_num_sub_groups())];
  return s;
}

// A work-group's largest value, a NaN ignored (fmax), the 256 items taken in index order by the first one.
static inline float blk_max(float v, local float *sh) {
  barrier(CLK_LOCAL_MEM_FENCE);
  sh[get_local_id(0)] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_local_id(0) == 0) {
    float m = sh[0];
    for (int i = 1; i < WG; i++) m = fmax(m, sh[i]);
    sh[0] = m;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  return sh[0];
}
