// Qwen3.8 Flash Next / Qwen4-35B fused MoE step kernels for Intel Xe2 (XPU_FUSE_STEP=1), 1..16 rows

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#if defined(FN_QWEN4_FP8) || defined(FN_SHAPE_35)
#define FN_D 2048
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_MOE_W 512
#define FN_MOE_TILES 32
#define FN_MOE_GROUPS 16
#else
#define FN_D 2560
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_MOE_W 640
#define FN_MOE_TILES 40
#define FN_MOE_GROUPS 20
#endif

// Load batch and K partitions of fn_q4_fast.cl.
#define QB (FN_D_GROUPS / 16)
#define QB_MAX 5
#define QB_HALF ((QB + 1) / 2)
#define SH_KS 16 // shared gate/up: 16 x QB of FN_D_GROUPS each
#define MU_KS 8  // routed gate/up: 8 x 2 * QB of FN_D_GROUPS each
#define MD_KS 4  // routed down: 4 x QB of FN_MOE_GROUPS
#define QMV_KS_MAX 8 // the shared down's split-K (qmvPlan: 1, 2, 4 or 8)
#if (FN_D_GROUPS != SH_KS * QB) || (FN_D_GROUPS != MU_KS * 2 * QB) || (FN_MOE_GROUPS != MD_KS * QB) || (QB > QB_MAX)
#error "fn_fuse_fast.cl partition does not divide the shape"
#endif

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float bsilu(float x) { return rbf(x / (1.0f + exp(-x))); }
INLINE float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

INLINE float dpas32_1(short a0, short a1, int8 b0, int8 b1) {
  const float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, 0.0f);
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

INLINE float8 dpas32_8(short8 a0, short8 a1, int8 b0, int8 b1) {
  const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

INLINE int q4_pair(uint w, int p) {
  const uint b = w >> (8 * p);
  return (int)(((b & 0x0Fu) | ((b & 0xF0u) << 12)) | Q4_MAGIC);
}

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

INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }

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

INLINE float q4_runn(float q, global const uint *W, global const ushort *S, global const ushort *B, int tgb,
                     global const ushort *xr, int g0, int n) {
  int j = 0;
  for (; j + 4 <= n; j += 4) q = q4_run1(q, W, S, B, tgb, xr, g0 + j, 4);
  for (; j < n; j++) q = q4_run1(q, W, S, B, tgb, xr, g0 + j, 1);
  return q;
}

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

INLINE ushort swiglu(float g, float u) { return to_bf(bsilu(rbf(g)) * rbf(u)); }

// ---------------------------------------------------------------------------------------------------------------

// fn_route_topk_fast for row r in one sub-group: PICK/WTS row r (slots 0..FN_TOPK-1, then the shared expert)
INLINE int topk_row(global const float *L, int r, int lane, global int *PICK, global float *WTS) {
  global const float *row = L + (long)r * (FN_EXPERTS + 1);
  float v[FN_EXPERTS / 16];
  __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) v[j] = row[j * 16 + lane];
  const float shared_logit = row[FN_EXPERTS];
  float top = 0.0f, total = 0.0f, mine = 0.0f;
  int my_pick = 0;
  for (int k = 0; k < FN_TOPK; k++) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) {
      const int idx = j * 16 + lane;
      if (v[j] > bv || (v[j] == bv && idx < bi)) {
        bv = v[j];
        bi = idx;
      }
    }
    const float win_v = sub_group_reduce_max(bv);
    const int win_i = sub_group_reduce_min(bv == win_v ? bi : 0x7fffffff);
    if (k == 0) top = win_v;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < FN_EXPERTS / 16; j++) {
      if (j * 16 + lane == win_i) v[j] = -INFINITY;
    }
    const float ex = exp(win_v - top);
    total += ex;
    if (lane == k) {
      mine = ex;
      my_pick = win_i;
    }
  }
  if (lane < FN_TOPK) {
    PICK[(long)r * FN_SLOTS + lane] = my_pick;
    WTS[(long)r * FN_SLOTS + lane] = rbf(mine / total);
  }
  if (lane == 0) {
    PICK[(long)r * FN_SLOTS + FN_TOPK] = FN_EXPERTS;
    WTS[(long)r * FN_SLOTS + FN_TOPK] = rbf(tf_sigmoid(rbf(shared_logit)));
  }
  return my_pick;
}

// One row: top-k, then the R == 1 compaction of fn_moe_compact_fast from the picks in registers
KERNEL(16) void fn_route_topk_compact_1_fast(global const float *restrict L, global int *restrict PICK,
                                             global float *restrict WTS, global int *restrict ACTIVE,
                                             global int *restrict EXP_GRP, global int *restrict N_ACT,
                                             global int *restrict ROW_LIST, int first_e, int local_e) {
  const int lane = get_sub_group_local_id();
  const int pick = topk_row(L, 0, lane, PICK, WTS);
  const int le = lane < FN_TOPK ? pick - first_e : -1;
  const int ok = (lane < FN_TOPK && le >= 0 && le < local_e) ? 1 : 0;
  const int rc = sub_group_scan_exclusive_add(ok);
  const int n = sub_group_reduce_add(ok);
  if (ok) {
    ACTIVE[rc] = (lane << 10) | le;
    EXP_GRP[rc] = (le << 22) | (1 << 16) | rc;
    ROW_LIST[rc] = rc;
  }
  if (lane == 0) {
    ROW_LIST[n] = -1;
    N_ACT[0] = n;
    N_ACT[1] = n;
  }
}

// 2..16 rows: sub-group r runs the top-k of row r, then the work-group runs the R = 2..16 compaction of
#define FN_E_PER ((FN_EXPERTS + 255) / 256)
KERNEL(256) void fn_route_topk_compact_mr_fast(global const float *restrict L, global int *restrict PICK,
                                               global float *restrict WTS, global int *restrict ACTIVE,
                                               global int *restrict EXP_GRP, global int *restrict N_ACT,
                                               global int *restrict ROW_LIST, int R, int first_e, int local_e) {
  local int spick[16 * FN_TOPK];
  local uint emask[FN_EXPERTS];
  local int estart[FN_EXPERTS];
  local uint rmask[16];
  local int sg_c[16], sg_g[16];
  const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  for (int e = tid; e < FN_EXPERTS; e += 256) emask[e] = 0u;
  if (tid < 16) rmask[tid] = 0u;
  if (sg < R) {
    const int pick = topk_row(L, sg, lane, PICK, WTS);
    if (lane < FN_TOPK) spick[sg * FN_TOPK + lane] = pick;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int picks = R * FN_TOPK;
  const int pr = tid / FN_TOPK, ps = tid - pr * FN_TOPK;
  int ple = -1;
  if (tid < picks) {
    ple = spick[pr * FN_TOPK + ps] - first_e;
    if (ple >= 0 && ple < local_e) {
      atomic_or(&emask[ple], 1u << pr);
      atomic_or(&rmask[pr], 1u << ps);
    } else {
      ple = -1;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int c[FN_E_PER];
  int cs = 0, gs = 0;
  for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    c[i] = e < local_e ? popcount(emask[e]) : 0;
    cs += c[i];
    gs += c[i] > 0 ? 1 : 0;
  }
  const int c_ex = sub_group_scan_exclusive_add(cs), g_ex = sub_group_scan_exclusive_add(gs);
  const int c_sg = sub_group_reduce_add(cs), g_sg = sub_group_reduce_add(gs);
  if (lane == 0) {
    sg_c[sg] = c_sg;
    sg_g[sg] = g_sg;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int p0 = c_ex, g0 = g_ex, p_all = 0, g_all = 0;
  for (int i = 0; i < 16; i++) {
    if (i < sg) {
      p0 += sg_c[i];
      g0 += sg_g[i];
    }
    p_all += sg_c[i];
    g_all += sg_g[i];
  }
  for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    if (c[i] > 0) {
      EXP_GRP[g0] = (e << 22) | (c[i] << 16) | p0;
      estart[e] = p0;
      p0 += c[i];
      g0 += 1;
    }
  }
  if (tid == 0) {
    N_ACT[0] = g_all;
    N_ACT[1] = p_all;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ple >= 0) {
    const int pair = estart[ple] + popcount(emask[ple] & ((1u << pr) - 1u));
    ACTIVE[pair] = (pr << 14) | (ps << 10) | ple;
    ROW_LIST[(long)pr * FN_SLOTS + popcount(rmask[pr] & ((1u << ps) - 1u))] = pair;
  }
  if (tid < R) ROW_LIST[(long)tid * FN_SLOTS + popcount(rmask[tid])] = -1;
}

// ---------------------------------------------------------------------------------------------------------------

// 1 row. Grid: (FN_MOE_TILES, pairs + 1).
KERNEL(256) void fn_moe_up_all_1_fast(global const ushort *X, global const int *ACTIVE, global const int *N_ACT,
                                      global const uint *GW, global const ushort *GS, global const ushort *GB,
                                      global const uint *UW, global const ushort *US, global const ushort *UB,
                                      global ushort *MOE_ACT,
                                      global const uint *SGW, global const ushort *SGS, global const ushort *SGB,
                                      global const uint *SUW, global const ushort *SUS, global const ushort *SUB,
                                      global ushort *SH_ACT, int sh_w) {
  local float kp[2 * SH_KS * 16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb_col = (int)get_group_id(0);
  const int pair_idx = (int)get_group_id(1);
  if (pair_idx == (int)get_num_groups(1) - 1) {
    if (nb_col >= sh_w / 16) return;
    const int tgb = nb_col * FN_D_GROUPS, g0 = sg * QB;
    kp[sg * 16 + lane] = q4_run1(0.0f, SGW, SGS, SGB, tgb, X, g0, QB);
    kp[(SH_KS + sg) * 16 + lane] = q4_run1(0.0f, SUW, SUS, SUB, tgb, X, g0, QB);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
      SH_ACT[nb_col * 16 + lid] = swiglu(fold(kp + lid, SH_KS, 16), fold(kp + SH_KS * 16 + lid, SH_KS, 16));
    }
    return;
  }
  if (pair_idx >= N_ACT[1]) return;
  const int pk = ACTIVE[pair_idx];
  const int row_i = (pk >> 14) & 0x3FFF, le = pk & 0x3FF;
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

// 2..16 rows. Grid: (FN_MOE_TILES, experts + 1). The shared work-group folds the gate before it reuses the SLM for
KERNEL(256) void fn_moe_up_all_mr_fast(global const ushort *X, global const int *ACTIVE, global const int *EXP_GRP,
                                       global const int *N_ACT,
                                       global const uint *GW, global const ushort *GS, global const ushort *GB,
                                       global const uint *UW, global const ushort *US, global const ushort *UB,
                                       global ushort *MOE_ACT,
                                       global const uint *SGW, global const ushort *SGS, global const ushort *SGB,
                                       global const uint *SUW, global const ushort *SUS, global const ushort *SUB,
                                       global ushort *SH_ACT, int sh_w, int R) {
  local float kp[2 * MU_KS * 256];
  local int rows_s[32];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb_col = (int)get_group_id(0);
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx == (int)get_num_groups(1) - 1) {
    const int m = min(R, 16);
    if (nb_col >= sh_w / 16) return;
    const int tgb = nb_col * FN_D_GROUPS, g0 = sg * QB;
#define XROW(j) (X + (long)(j) * FN_D)
    float8 q0 = 0.0f, q1 = 0.0f;
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < QB; h += QB_HALF) {
      Q4_RUN_MR(q0, q1, SGW, SGS, SGB, tgb, g0 + h, min(QB_HALF, QB - h), XROW, m);
    }
    mr_put(kp, sg, lane, q0, q1, m);
    barrier(CLK_LOCAL_MEM_FENCE);
    float g = 0.0f;
    if (lid < m * 16) g = fold(kp + (lid >> 4) * 16 + (lid & 15), SH_KS, 256);
    barrier(CLK_LOCAL_MEM_FENCE);
    q0 = 0.0f;
    q1 = 0.0f;
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < QB; h += QB_HALF) {
      Q4_RUN_MR(q0, q1, SUW, SUS, SUB, tgb, g0 + h, min(QB_HALF, QB - h), XROW, m);
    }
#undef XROW
    mr_put(kp, sg, lane, q0, q1, m);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < m * 16) {
      const int r = lid >> 4, l = lid & 15;
      SH_ACT[(long)r * sh_w + nb_col * 16 + l] = swiglu(g, fold(kp + r * 16 + l, SH_KS, 256));
    }
    return;
  }
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
  if (lid < m) rows_s[lid] = (ACTIVE[p0 + lid] >> 14) & 0x3FFF;
  barrier(CLK_LOCAL_MEM_FENCE);
  const bool up = sg >= MU_KS;
  const int tgb = (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS, g0 = (sg & (MU_KS - 1)) * (2 * QB);
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  for (int j0 = 0; j0 < m; j0 += 16) {
    const int mm = min(16, m - j0);
    float8 q0 = 0.0f, q1 = 0.0f;
#define XROW(j) (X + (long)rows_s[j0 + (j)] * FN_D)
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

INLINE float combine_row(local const float *kp, local const float *shp, int sh_stride, global const int *ACTIVE,
                         global const int *ROW_LIST, global const float *WTS, int r, int l, int sh_ks, int has_sh) {
  float total = 0.0f;
  for (int c = 0; c < FN_TOPK; c++) {
    const int pair = ROW_LIST[(long)r * FN_SLOTS + c];
    if (pair < 0) break;
    const int slot = (ACTIVE[pair] >> 10) & 0xF;
    const float md = fold(kp + pair * (MD_KS * 16) + l, MD_KS, 16);
    total = fma(md, WTS[(long)r * FN_SLOTS + slot], total);
  }
  if (has_sh) total = fma(fold(shp + r * 16 + l, sh_ks, sh_stride), WTS[(long)r * FN_SLOTS + FN_TOPK], total);
  return total;
}

// 1 row. Grid: (FN_D / 16), WG = 16 * MD_KS * (FN_TOPK + 1): sub-group set p < FN_TOPK is pair p
#define DC1_WG (16 * MD_KS * (FN_TOPK + 1))
KERNEL(DC1_WG) void fn_moe_down_combine_1_fast(global const ushort *MOE_ACT, global const int *ACTIVE,
                                               global const int *N_ACT, global const int *ROW_LIST,
                                               global const float *WTS,
                                               global const uint *DW, global const ushort *DS, global const ushort *DB,
                                               global const ushort *SH_ACT,
                                               global const uint *SW, global const ushort *SS, global const ushort *SB,
                                               global float *OUT, int sh_k, int sh_ks, int has_sh) {
  local float kp[FN_TOPK * MD_KS * 16];
  local float shp[QMV_KS_MAX * 16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb_col = (int)get_group_id(0);
  const int set = sg / MD_KS, ks = sg % MD_KS;
  if (set < FN_TOPK) {
    if (set < N_ACT[1]) {
      const int le = ACTIVE[set] & 0x3FF;
      const int tgb = (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS;
      kp[(set * MD_KS + ks) * 16 + lane] = q4_run1(0.0f, DW, DS, DB, tgb, MOE_ACT + (long)set * FN_MOE_W, ks * QB, QB);
    }
  } else if (has_sh) {
    const int groups = sh_k >> 5, gps = groups / sh_ks;
    for (int p = ks; p < sh_ks; p += MD_KS) {
      shp[p * 16 + lane] = q4_runn(0.0f, SW, SS, SB, nb_col * groups, SH_ACT, p * gps, gps);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) OUT[nb_col * 16 + lid] = combine_row(kp, shp, 16, ACTIVE, ROW_LIST, WTS, 0, lid, sh_ks, has_sh);
}

// 2..16 rows. Grid: (FN_D / 16), WG = 512: 8 sets of MD_KS sub-groups take the expert groups g = set, set + 8,
#define DCM_SETS 8
#define DCM_WG (16 * MD_KS * DCM_SETS)
KERNEL(DCM_WG) void fn_moe_down_combine_mr_fast(global const ushort *MOE_ACT, global const int *ACTIVE,
                                                global const int *EXP_GRP, global const int *N_ACT,
                                                global const int *ROW_LIST, global const float *WTS,
                                                global const uint *DW, global const ushort *DS, global const ushort *DB,
                                                global const ushort *SH_ACT,
                                                global const uint *SW, global const ushort *SS, global const ushort *SB,
                                                global float *OUT, int sh_k, int sh_ks, int has_sh, int R) {
  local float kp[16 * FN_TOPK * MD_KS * 16];
  local float shp[QMV_KS_MAX * 256];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const int nb_col = (int)get_group_id(0), m_rows = min(R, 16);
  const int set = sg / MD_KS, ks = sg % MD_KS;
  const int sp = DCM_SETS * MD_KS - 1 - sg;
  if (has_sh && sp < sh_ks) {
    const int groups = sh_k >> 5, gps = groups / sh_ks;
    const int tgb = nb_col * groups, g0 = sp * gps;
    float8 q0 = 0.0f, q1 = 0.0f;
#define XROW(j) (SH_ACT + (long)(j) * sh_k)
    int j = 0;
    for (; j + 4 <= gps; j += 4) Q4_RUN_MR(q0, q1, SW, SS, SB, tgb, g0 + j, 4, XROW, m_rows);
    for (; j < gps; j++) Q4_RUN_MR(q0, q1, SW, SS, SB, tgb, g0 + j, 1, XROW, m_rows);
#undef XROW
    mr_put(shp, sp, lane, q0, q1, m_rows);
  }
  const int ng = N_ACT[0];
  for (int gi = set; gi < ng; gi += DCM_SETS) {
    const uint grp = (uint)EXP_GRP[gi];
    const int le = (int)((grp >> 22) & 0x1FFu), m = (int)((grp >> 16) & 0x3Fu), p0 = (int)(grp & 0xFFFFu);
    const int tgb = (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS;
    float8 q0 = 0.0f, q1 = 0.0f;
#define XROW(j) (MOE_ACT + (long)(p0 + (j)) * FN_MOE_W)
    Q4_RUN_MR(q0, q1, DW, DS, DB, tgb, ks * QB, QB, XROW, m);
#undef XROW
    local float *p = kp + ((long)p0 * MD_KS + ks) * 16 + lane;
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      if (r < m) p[r * (MD_KS * 16)] = q0[r];
    }
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      if (8 + r < m) p[(8 + r) * (MD_KS * 16)] = q1[r];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < m_rows * 16) {
    const int r = lid >> 4, l = lid & 15;
    OUT[(long)r * FN_D + nb_col * 16 + l] = combine_row(kp, shp, 256, ACTIVE, ROW_LIST, WTS, r, l, sh_ks, has_sh);
  }
}
