// Qwen3.8 Flash Next fast Q4-G32 kernels for Intel Xe2 (XPU_FAST_Q4=1): BF16 magic-bias unpack

#pragma OPENCL FP_CONTRACT OFF

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#if defined(FN_QWEN4_FP8) || defined(FN_SHAPE_35)
#define FN_D 2048
#define FN_WIDE 8192
#define FN_LOW 256
#define FN_EXPERTS 256
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_WIDE_GROUPS 256
#define FN_LOW_GROUPS 8
#define FN_ROUTER_NB 17
#define FN_MOE_W 512
#define FN_MOE_TILES 32
#define FN_MOE_GROUPS 16
#else
#define FN_D 2560
#define FN_WIDE 10240
#define FN_LOW 320
#define FN_EXPERTS 512
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_WIDE_GROUPS 320
#define FN_LOW_GROUPS 10
#define FN_ROUTER_NB 33
#define FN_MOE_W 640
#define FN_MOE_TILES 40
#define FN_MOE_GROUPS 20
#endif

// Load batch: 4 groups (35B) or 5 groups (125B). Every per-sub-group count below is QB or 2 * QB.
#define QB (FN_D_GROUPS / 16)
#define QB_MAX 5
#define QB_HALF ((QB + 1) / 2)
// K partitions (sub-groups per output tile). Each one fixes the bits of its projection.
#define HCD_KS 32                            // hc_down: 32 x (8 | 10) of FN_WIDE_GROUPS
#define HCU_KS 2                             // hc_upmix: 2 x (4 | 5) of FN_LOW_GROUPS per stream
#define SH_KS 16                             // shared gate/up: 16 x (4 | 5) of FN_D_GROUPS each
#define RT_KS 32                             // router: 32 x (4 | 5) of FN_D_TILES 16-wide K blocks
#define MU_KS 8                              // routed gate/up: 8 x (8 | 10) of FN_D_GROUPS each
#define MD_KS 4                              // routed down: 4 x (4 | 5) of FN_MOE_GROUPS
#if (FN_WIDE_GROUPS != HCD_KS * 2 * QB) || (FN_LOW_GROUPS != HCU_KS * QB) || (FN_D_GROUPS != SH_KS * QB) || \
    (FN_D_TILES != RT_KS * QB) || (FN_D_GROUPS != MU_KS * 2 * QB) || (FN_MOE_GROUPS != MD_KS * QB) || (QB > QB_MAX)
#error "fn_q4_fast.cl partition does not divide the shape"
#endif

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float bsilu(float x) { return rbf(x / (1.0f + exp(-x))); }
INLINE float bsig(float x) { return rbf(1.0f / (1.0f + exp(-x))); }

INLINE float dpas32_1(short a0, short a1, int8 b0, int8 b1) {
  const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, 0.0f);
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

INLINE float8 dpas32_8(short8 a0, short8 a1, int8 b0, int8 b1) {
  const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

// Two nibbles (K 2p, 2p+1) -> BF16 pair (128 + q) via the exponent-2^7 magic bias, no int->float convert.
INLINE int q4_pair(uint w, int p) {
  const uint b = w >> (8 * p);
  return (int)(((b & 0x0Fu) | ((b & 0xF0u) << 12)) | Q4_MAGIC);
}

// One 32-K group of a 16-column tile (words K 0-7, 8-15, 16-23, 24-31) -> DPAS B operands for K 0-15 and 16-31.
INLINE void q4_unpack(uint4 w, int8 *b0, int8 *b1) {
  int8 lo, hi;
  __attribute__((opencl_unroll_hint)) for (int p = 0; p < 4; p++) {
    lo[p] = q4_pair(w.s0, p);
    lo[p + 4] = q4_pair(w.s1, p);
    hi[p] = q4_pair(w.s2, p);
    hi[p + 4] = q4_pair(w.s3, p);
  }
  *b0 = lo;
  *b1 = hi;
}

// Packed tile group tg (= tile * groups + g): 256 B of words, then one BF16 scale and bias per lane.
INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }

// One row: q += groups [g0, g0 + n) of tile base tgb against row xr. All n loads issue before any math.
INLINE float q4_run1(float q, global const uint *W, global const ushort *S, global const ushort *B, int tgb,
                     global const ushort *xr, int g0, const int n) {
  const int lane = get_sub_group_local_id();
  uint4 wv[QB_MAX];
  ushort sv[QB_MAX], bv[QB_MAX];
  short al[QB_MAX], ah[QB_MAX];
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < n; j++) {
    const int g = g0 + j;
    wv[j] = q4_w(W, tgb + g);
    sv[j] = q4_s(S, tgb + g);
    bv[j] = q4_s(B, tgb + g);
    al[j] = (short)xr[g * 32 + lane];
    ah[j] = (short)xr[g * 32 + 16 + lane];
  }
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < n; j++) {
    int8 b0, b1;
    q4_unpack(wv[j], &b0, &b1);
    const float sc = bf(sv[j]);
    const float bi_adj = fma(-128.0f, sc, bf(bv[j]));
    const float xs = dpas32_1(al[j], ah[j], ONES_BF16, ONES_BF16);
    const float d = dpas32_1(al[j], ah[j], b0, b1);
    q = fma(xs, bi_adj, fma(d, sc, q));
  }
  return q;
}

// Runtime group count: batches of 4, then single groups (same ascending fma chain).
INLINE float q4_runn(float q, global const uint *W, global const ushort *S, global const ushort *B, int tgb,
                     global const ushort *xr, int g0, int n) {
  int j = 0;
  for (; j + 4 <= n; j += 4) q = q4_run1(q, W, S, B, tgb, xr, g0 + j, 4);
  for (; j < n; j++) q = q4_run1(q, W, S, B, tgb, xr, g0 + j, 1);
  return q;
}

// Up to 16 rows share each weight load: rows 0-7 accumulate in q0, rows 8-15 in q1
#define Q4_RUN_MR(q0, q1, W, S, B, TGB, G0, NG, XROW, M)                                                     \
  do {                                                                                                       \
    uint4 wv_[QB_MAX];                                                                                       \
    ushort sv_[QB_MAX], bv_[QB_MAX];                                                                         \
    __attribute__((opencl_unroll_hint)) for (int j_ = 0; j_ < (NG); j_++) {                                  \
      const int tg_ = (TGB) + (G0) + j_;                                                                     \
      wv_[j_] = q4_w((W), tg_);                                                                              \
      sv_[j_] = q4_s((S), tg_);                                                                              \
      bv_[j_] = q4_s((B), tg_);                                                                              \
    }                                                                                                        \
    __attribute__((opencl_unroll_hint)) for (int j_ = 0; j_ < (NG); j_++) {                                  \
      const int k_ = ((G0) + j_) * 32;                                                                       \
      int8 b0_, b1_;                                                                                         \
      q4_unpack(wv_[j_], &b0_, &b1_);                                                                        \
      const float sc_ = bf(sv_[j_]);                                                                         \
      const float ba_ = fma(-128.0f, sc_, bf(bv_[j_]));                                                      \
      if ((M) == 1) {                                                                                        \
        global const ushort *x_ = XROW(0) + k_;                                                              \
        const short al_ = (short)x_[lane], ah_ = (short)x_[16 + lane];                                       \
        const float xs_ = dpas32_1(al_, ah_, ONES_BF16, ONES_BF16);                                          \
        const float d_ = dpas32_1(al_, ah_, b0_, b1_);                                                       \
        q0.s0 = fma(xs_, ba_, fma(d_, sc_, q0.s0));                                                          \
      } else {                                                                                               \
        short8 al_, ah_;                                                                                     \
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) {                                 \
          global const ushort *x_ = XROW(min(r_, (M) - 1)) + k_;                                             \
          al_[r_] = (short)x_[lane];                                                                         \
          ah_[r_] = (short)x_[16 + lane];                                                                    \
        }                                                                                                    \
        const float8 xs_ = dpas32_8(al_, ah_, ONES_BF16, ONES_BF16);                                         \
        const float8 d_ = dpas32_8(al_, ah_, b0_, b1_);                                                      \
        __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) q0[r_] = fma(xs_[r_], ba_, fma(d_[r_], sc_, q0[r_])); \
        if ((M) > 8) {                                                                                       \
          __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) {                               \
            global const ushort *x_ = XROW(min(8 + r_, (M) - 1)) + k_;                                       \
            al_[r_] = (short)x_[lane];                                                                       \
            ah_[r_] = (short)x_[16 + lane];                                                                  \
          }                                                                                                  \
          const float8 xs1_ = dpas32_8(al_, ah_, ONES_BF16, ONES_BF16);                                      \
          const float8 d1_ = dpas32_8(al_, ah_, b0_, b1_);                                                   \
          __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) q1[r_] = fma(xs1_[r_], ba_, fma(d1_[r_], sc_, q1[r_])); \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  } while (0)

// Left fold over n sub-group partials: ((p0 + p1) + p2) + ...
INLINE float fold(local const float *p, const int n, const int stride) {
  float s = p[0];
  for (int k = 1; k < n; k++) s += p[k * stride];
  return s;
}

// Multi-row partials: kp[sg][row][lane] (256 floats per sub-group).
INLINE void mr_put(local float *kp, int sg, int lane, float8 q0, float8 q1, int m) {
  local float *p = kp + sg * 256 + lane;
  __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) p[r * 16] = q0[r];
  if (m > 8) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) p[(8 + r) * 16] = q1[r];
  }
}

// ---------------------------------------------------------------------------------------------------------------

INLINE void hcd_store(float sum, int r, int col, global ushort *ACT, global ushort *INJ, int has_inj) {
  const float y = rbf(rbf(sum) * 0.25f);
  if (col < FN_LOW) ACT[(long)r * FN_LOW + col] = to_bf(bsilu(y));
  else if (has_inj) INJ[(long)r * 4 + (col - FN_LOW)] = to_bf(2.0f * bsig(y));
}

KERNEL(512) void fn_hc_down_1_fast(global const ushort *X, global const uint *W, global const ushort *S,
                                   global const ushort *B, global ushort *ACT, global ushort *INJ, int N, int has_inj) {
  local float kp[HCD_KS * 16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb = (int)get_group_id(0);
  const int tgb = nb * FN_WIDE_GROUPS, g0 = sg * (2 * QB);
  float q = q4_run1(0.0f, W, S, B, tgb, X, g0, QB);
  q = q4_run1(q, W, S, B, tgb, X, g0 + QB, QB);
  kp[sg * 16 + lane] = q;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) {
    const int col = nb * 16 + lid;
    if (col < N) hcd_store(fold(kp + lid, HCD_KS, 16), 0, col, ACT, INJ, has_inj);
  }
}

KERNEL(512) void fn_hc_down_mr(global const ushort *X, global const uint *W, global const ushort *S,
                               global const ushort *B, global ushort *ACT, global ushort *INJ, int N, int has_inj, int R) {
  local float kp[HCD_KS * 256];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb = (int)get_group_id(0), m = min(R, 16);
  const int tgb = nb * FN_WIDE_GROUPS, g0 = sg * (2 * QB);
  float8 q0 = 0.0f, q1 = 0.0f;
#define XROW(j) (X + (long)(j) * FN_WIDE)
  Q4_RUN_MR(q0, q1, W, S, B, tgb, g0, QB, XROW, m);
  Q4_RUN_MR(q0, q1, W, S, B, tgb, g0 + QB, QB, XROW, m);
#undef XROW
  mr_put(kp, sg, lane, q0, q1, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int it = lid; it < m * 16; it += 512) {
    const int r = it >> 4, l = it & 15, col = nb * 16 + l;
    if (col < N) hcd_store(fold(kp + r * 16 + l, HCD_KS, 256), r, col, ACT, INJ, has_inj);
  }
}

// ---------------------------------------------------------------------------------------------------------------

INLINE ushort hcu_mix(local const float *p, const int stride, global const ushort *nr, int col) {
  float total = 0.0f;
  for (int s = 0; s < 4; s++) {
    const float acc = p[(2 * s) * stride] + p[(2 * s + 1) * stride];
    total += rbf(bsig(rbf(acc)) * bf(nr[(long)s * FN_D + col]));
  }
  return to_bf(total * 0.25f);
}

KERNEL(128) void fn_hc_upmix_1_fast(global const ushort *ACT, global const ushort *NORM, global const uint *W,
                                    global const ushort *S, global const ushort *B, global ushort *MIXED) {
  local float kp[8 * 16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb0 = (int)get_group_id(0);
  const int tgb = ((sg >> 1) * FN_D_TILES + nb0) * FN_LOW_GROUPS;
  kp[sg * 16 + lane] = q4_run1(0.0f, W, S, B, tgb, ACT, (sg & 1) * QB, QB);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) {
    const int col = nb0 * 16 + lid;
    MIXED[col] = hcu_mix(kp + lid, 16, NORM, col);
  }
}

KERNEL(128) void fn_hc_upmix_mr(global const ushort *ACT, global const ushort *NORM, global const uint *W,
                                global const ushort *S, global const ushort *B, global ushort *MIXED, int R) {
  local float kp[8 * 256];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb0 = (int)get_group_id(0), m = min(R, 16);
  const int tgb = ((sg >> 1) * FN_D_TILES + nb0) * FN_LOW_GROUPS, g0 = (sg & 1) * QB;
  float8 q0 = 0.0f, q1 = 0.0f;
#define XROW(j) (ACT + (long)(j) * FN_LOW)
  Q4_RUN_MR(q0, q1, W, S, B, tgb, g0, QB, XROW, m);
#undef XROW
  mr_put(kp, sg, lane, q0, q1, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int it = lid; it < m * 16; it += 128) {
    const int r = it >> 4, l = it & 15, col = nb0 * 16 + l;
    MIXED[(long)r * FN_D + col] = hcu_mix(kp + r * 16 + l, 256, NORM + (long)r * FN_WIDE, col);
  }
}

// ---------------------------------------------------------------------------------------------------------------

INLINE ushort swiglu(float g, float u) { return to_bf(bsilu(rbf(g)) * rbf(u)); }

KERNEL(512) void fn_moe_sh_up_1_fast(global const ushort *X,
                                     global const uint *GW, global const ushort *GS, global const ushort *GB,
                                     global const uint *UW, global const ushort *US, global const ushort *UB,
                                     global ushort *SH_ACT, int sh_w) {
  local float kp[2 * SH_KS * 16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb = (int)get_group_id(0);
  if (nb >= sh_w / 16) return;
  const bool up = sg >= SH_KS;
  const int tgb = nb * FN_D_GROUPS, g0 = (sg & (SH_KS - 1)) * QB;
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  kp[sg * 16 + lane] = q4_run1(0.0f, W, S, B, tgb, X, g0, QB);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) {
    SH_ACT[nb * 16 + lid] = swiglu(fold(kp + lid, SH_KS, 16), fold(kp + SH_KS * 16 + lid, SH_KS, 16));
  }
}

KERNEL(512) void fn_moe_sh_up_mr(global const ushort *X,
                                 global const uint *GW, global const ushort *GS, global const ushort *GB,
                                 global const uint *UW, global const ushort *US, global const ushort *UB,
                                 global ushort *SH_ACT, int sh_w, int R) {
  local float kp[2 * SH_KS * 256];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb = (int)get_group_id(0), m = min(R, 16);
  if (nb >= sh_w / 16) return;
  const bool up = sg >= SH_KS;
  const int tgb = nb * FN_D_GROUPS, g0 = (sg & (SH_KS - 1)) * QB;
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  float8 q0 = 0.0f, q1 = 0.0f;
#define XROW(j) (X + (long)(j) * FN_D)
  Q4_RUN_MR(q0, q1, W, S, B, tgb, g0, QB, XROW, m);
#undef XROW
  mr_put(kp, sg, lane, q0, q1, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int it = lid; it < m * 16; it += 512) {
    const int r = it >> 4, l = it & 15;
    SH_ACT[(long)r * sh_w + nb * 16 + l] = swiglu(fold(kp + r * 16 + l, SH_KS, 256), fold(kp + SH_KS * 256 + r * 16 + l, SH_KS, 256));
  }
}

// ---------------------------------------------------------------------------------------------------------------

INLINE int8 rt_b(global const int *W, int nb, int kb) {
  return as_int8(intel_sub_group_block_read8((global const uint *)(W + ((long)nb * FN_D_TILES + kb) * 128)));
}

KERNEL(512) void fn_router_1_fast(global const ushort *X, global const int *W, global float *OUT) {
  local float kp[RT_KS * 16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb = (int)get_group_id(0), kb0 = sg * QB;
  int8 b[QB_MAX];
  short a[QB_MAX];
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < QB; j++) {
    b[j] = rt_b(W, nb, kb0 + j);
    a[j] = (short)X[(kb0 + j) * 16 + lane];
  }
  float q = 0.0f;
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < QB; j++) q = intel_sub_group_bf16_bf16_matrix_mad_k16(a[j], b[j], q);
  kp[sg * 16 + lane] = q;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) {
    const int col = nb * 16 + lid;
    if (col < FN_EXPERTS + 1) OUT[col] = fold(kp + lid, RT_KS, 16);
  }
}

KERNEL(512) void fn_router_mr(global const ushort *X, global const int *W, global float *OUT, int R) {
  local float kp[RT_KS * 256];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb = (int)get_group_id(0), kb0 = sg * QB, m = min(R, 16);
  int8 b[QB_MAX];
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < QB; j++) b[j] = rt_b(W, nb, kb0 + j);
  float8 q0 = 0.0f, q1 = 0.0f;
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < QB; j++) {
    const int k = (kb0 + j) * 16 + lane;
    if (m == 1) {
      q0.s0 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)X[k], b[j], q0.s0);
    } else {
      short8 a;
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) a[r] = (short)X[(long)min(r, m - 1) * FN_D + k];
      q0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b[j], q0);
      if (m > 8) {
        __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) a[r] = (short)X[(long)min(8 + r, m - 1) * FN_D + k];
        q1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b[j], q1);
      }
    }
  }
  mr_put(kp, sg, lane, q0, q1, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int it = lid; it < m * 16; it += 512) {
    const int r = it >> 4, l = it & 15, col = nb * 16 + l;
    if (col < FN_EXPERTS + 1) OUT[(long)r * (FN_EXPERTS + 1) + col] = fold(kp + r * 16 + l, RT_KS, 256);
  }
}

// ---------------------------------------------------------------------------------------------------------------

#define FN_QMV1_FAST_BODY(STORE)                                                                             \
  local float kp[8 * 16];                                                                                    \
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);                 \
  const int lg = 31 - clz(ks), T = 8 >> lg;                                                                  \
  const int groups = K >> 5, nbt = (N + 15) >> 4, gps = groups >> lg;                                        \
  const int nb = (int)get_group_id(0) * T + (sg >> lg);                                                      \
  float q = 0.0f;                                                                                            \
  if (nb < nbt) q = q4_runn(0.0f, W, S, B, nb * groups, X, (sg & (ks - 1)) * gps, gps);                      \
  kp[sg * 16 + lane] = q;                                                                                    \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
  if (lid < T * 16) {                                                                                        \
    const int tt = lid >> 4, l = lid & 15;                                                                   \
    const int col = ((int)get_group_id(0) * T + tt) * 16 + l;                                                \
    if (col < N) {                                                                                           \
      const float val = fold(kp + tt * ks * 16 + l, ks, 16);                                                 \
      const long idx = col;                                                                                  \
      STORE;                                                                                                 \
    }                                                                                                        \
  }

#define FN_QMV16_FAST_BODY(STORE)                                                                            \
  local float kp[8 * 256];                                                                                   \
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);                 \
  const int lg = 31 - clz(ks), T = 8 >> lg, m = min(R, 16);                                                  \
  const int groups = K >> 5, nbt = (N + 15) >> 4, gps = groups >> lg;                                        \
  const int nb = (int)get_group_id(0) * T + (sg >> lg);                                                      \
  float8 q0 = 0.0f, q1 = 0.0f;                                                                               \
  if (nb < nbt) {                                                                                            \
    const int tgb = nb * groups, g0 = (sg & (ks - 1)) * gps;                                                 \
    int j = 0;                                                                                               \
    for (; j + 4 <= gps; j += 4) Q4_RUN_MR(q0, q1, W, S, B, tgb, g0 + j, 4, XROW, m);                        \
    for (; j < gps; j++) Q4_RUN_MR(q0, q1, W, S, B, tgb, g0 + j, 1, XROW, m);                                \
  }                                                                                                          \
  mr_put(kp, sg, lane, q0, q1, m);                                                                           \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
  for (int it = lid; it < T * m * 16; it += 128) {                                                           \
    const int l = it & 15, rest = it >> 4, r = rest % m, tt = rest / m;                                      \
    const int col = ((int)get_group_id(0) * T + tt) * 16 + l;                                                \
    if (col < N) {                                                                                           \
      const float val = fold(kp + tt * ks * 256 + r * 16 + l, ks, 256);                                      \
      const long idx = (long)r * N + col;                                                                    \
      STORE;                                                                                                 \
    }                                                                                                        \
  }

KERNEL(128) void fn_qmv1_bf16_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                   global const ushort *X, global ushort *Y, int K, int N, int ks) {
  FN_QMV1_FAST_BODY(Y[idx] = to_bf(val))
}

KERNEL(128) void fn_qmv1_f32_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                  global const ushort *X, global float *Y, int K, int N, int ks) {
  FN_QMV1_FAST_BODY(Y[idx] = val)
}

#define XROW(j) (X + (long)(j) * K)
KERNEL(128) void fn_qmv16_bf16_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                    global const ushort *X, global ushort *Y, int K, int N, int R, int ks) {
  FN_QMV16_FAST_BODY(Y[idx] = to_bf(val))
}

KERNEL(128) void fn_qmv16_f32_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                   global const ushort *X, global float *Y, int K, int N, int R, int ks) {
  FN_QMV16_FAST_BODY(Y[idx] = val)
}
#undef XROW

// ---------------------------------------------------------------------------------------------------------------

KERNEL(256) void fn_moe_up_1_fast(global const ushort *X, global const int *ACTIVE, global const int *N_ACT,
                                  global const uint *GW, global const ushort *GS, global const ushort *GB,
                                  global const uint *UW, global const ushort *US, global const ushort *UB,
                                  global ushort *MOE_ACT) {
  local float kp[2 * MU_KS * 16];
  const int pair_idx = (int)get_group_id(1);
  if (pair_idx >= N_ACT[1]) return;
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int pk = ACTIVE[pair_idx];
  const int row_i = (pk >> 14) & 0x3FFF, le = pk & 0x3FF;
  const int nb_col = (int)get_group_id(0);
  const bool up = sg >= MU_KS;
  const int tgb = (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS, g0 = (sg & (MU_KS - 1)) * (2 * QB);
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  global const ushort *xr = X + (long)row_i * FN_D;
  float q = q4_run1(0.0f, W, S, B, tgb, xr, g0, QB);
  q = q4_run1(q, W, S, B, tgb, xr, g0 + QB, QB);
  kp[sg * 16 + lane] = q;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) {
    MOE_ACT[(long)pair_idx * FN_MOE_W + nb_col * 16 + lid] = swiglu(fold(kp + lid, MU_KS, 16), fold(kp + MU_KS * 16 + lid, MU_KS, 16));
  }
}

// Expert-grouped: grid (FN_MOE_TILES, groups), one EXP_GRP entry (expert le, m pairs from p0) per work-group
KERNEL(256) void fn_moe_up_mr(global const ushort *X, global const int *ACTIVE, global const int *EXP_GRP,
                              global const int *N_ACT,
                              global const uint *GW, global const ushort *GS, global const ushort *GB,
                              global const uint *UW, global const ushort *US, global const ushort *UB,
                              global ushort *MOE_ACT) {
  local float kp[2 * MU_KS * 256];
  local int rows_s[32];
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  if (lid < m) rows_s[lid] = (ACTIVE[p0 + lid] >> 14) & 0x3FFF;
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nb_col = (int)get_group_id(0);
  const bool up = sg >= MU_KS;
  const int tgb = (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS, g0 = (sg & (MU_KS - 1)) * (2 * QB);
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  for (int j0 = 0; j0 < m; j0 += 16) {
    const int mm = min(16, m - j0);
    float8 q0 = 0.0f, q1 = 0.0f;
#define XROW(j) (X + (long)rows_s[j0 + (j)] * FN_D)
    // half batches (2 | 3 groups): the full 5-group batch spills on 125B; the fma order is unchanged
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < 2 * QB; h += QB_HALF) {
      Q4_RUN_MR(q0, q1, W, S, B, tgb, g0 + h, min(QB_HALF, 2 * QB - h), XROW, mm);
    }
#undef XROW
    mr_put(kp, sg, lane, q0, q1, mm);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = lid; it < mm * 16; it += 256) {
      const int r = it >> 4, l = it & 15;
      MOE_ACT[(long)(p0 + j0 + r) * FN_MOE_W + nb_col * 16 + l] =
          swiglu(fold(kp + r * 16 + l, MU_KS, 256), fold(kp + MU_KS * 256 + r * 16 + l, MU_KS, 256));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ---------------------------------------------------------------------------------------------------------------

KERNEL(64) void fn_moe_down_1_fast(global const ushort *MOE_ACT, global const int *ACTIVE, global const int *N_ACT,
                                   global const uint *DW, global const ushort *DS, global const ushort *DB,
                                   global float *MOE_DOWN) {
  local float kp[MD_KS * 16];
  const int pair_idx = (int)get_group_id(1);
  if (pair_idx >= N_ACT[1]) return;
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int le = ACTIVE[pair_idx] & 0x3FF, nb_col = (int)get_group_id(0);
  const int tgb = (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS;
  kp[sg * 16 + lane] = q4_run1(0.0f, DW, DS, DB, tgb, MOE_ACT + (long)pair_idx * FN_MOE_W, sg * QB, QB);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) MOE_DOWN[(long)pair_idx * FN_D + nb_col * 16 + lid] = fold(kp + lid, MD_KS, 16);
}

KERNEL(64) void fn_moe_down_mr(global const ushort *MOE_ACT, global const int *EXP_GRP, global const int *N_ACT,
                               global const uint *DW, global const ushort *DS, global const ushort *DB,
                               global float *MOE_DOWN) {
  local float kp[MD_KS * 256];
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb_col = (int)get_group_id(0);
  const int tgb = (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS;
  for (int j0 = 0; j0 < m; j0 += 16) {
    const int mm = min(16, m - j0);
    float8 q0 = 0.0f, q1 = 0.0f;
#define XROW(j) (MOE_ACT + (long)(p0 + j0 + (j)) * FN_MOE_W)
    Q4_RUN_MR(q0, q1, DW, DS, DB, tgb, sg * QB, QB, XROW, mm);
#undef XROW
    mr_put(kp, sg, lane, q0, q1, mm);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = lid; it < mm * 16; it += 64) {
      const int r = it >> 4, l = it & 15;
      MOE_DOWN[(long)(p0 + j0 + r) * FN_D + nb_col * 16 + l] = fold(kp + r * 16 + l, MD_KS, 256);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
