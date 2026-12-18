// Inkling 2 glue on Xe2, shared by its images; geometry from -DHIDDEN= -DKV_WIDTH= (Mini's by default).
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#ifndef HIDDEN
#define HIDDEN 2304  // the model width: rows are held 256 work-items a column slice, 16 lanes of 8 a 128-column chunk
#endif
#ifndef KV_WIDTH
#define KV_WIDTH 1024  // key (and value) conv width: kv heads * head_dim
#endif
#if HIDDEN % 128 != 0 || HIDDEN > 3072
#error "HIDDEN must be a multiple of 128 and at most 3072"
#endif
#define WG 256
#define MAXPT ((HIDDEN + WG - 1) / WG)  // columns a work-item holds of a row
#define NCH (HIDDEN / 128)  // chunks of 128 columns in a row
#define MAXQ 3
#define MAXN 9  // blocks plus the partial: the host parser's max_blocks (8) + 1
#define PRE 3  // columns a work-item asks for before the scores are known
#define CLW HIDDEN  // the conv log's row stride (the widest conv)
#define CONV_LOG 19  // rows of a conv log: three inputs before the window and 16 rows of it
#define E_MAX 128  // experts ink2_topk holds: 8 chunks of 16 scores a lane

#ifndef BETTER  // the contract plants a tie rule that takes the higher id
#define BETTER(v, i, bv, bi) ((v) > (bv) || ((v) == (bv) && (i) < (bi)))
#endif
#ifndef SUM_AT  // the order the sub-group partials of a work-group are added in
#define SUM_AT(i, n) (i)
#endif
#ifndef SLICE_AT  // the order the K slices of a projection (and the partials of ink2_dense) are added in
#define SLICE_AT(i, n) (i)
#endif
#ifndef OUT_BF  // the rounding of a normed row to bf16
#define OUT_BF(x) to_bf(x)
#endif
#ifndef BFR_Y  // the conv's rounding of its output to bf16 before the residual add
#define BFR_Y(y) bfr(y)
#endif
#ifndef DIV_BY  // the soft cap's divide of a logit by its cap
#define DIV_BY(v, d) ((v) / (d))
#endif

static inline float bf(ushort v) { return as_float((uint)v << 16); }
static inline ushort to_bf(float f) {
  uint u = as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}
static inline float bfr(float f) { return bf(to_bf(f)); }
static inline float8 ld8(global const ushort *p) { return as_float8(convert_uint8(vload8(0, p)) << 16); }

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
