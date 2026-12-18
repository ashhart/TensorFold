// Qwen3.8 Flash Next / Qwen4-35B fast Q4-G32 prefill GEMM kernels for Intel Xe2 (XPU_FAST_PREFILL=1 BF16

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#if defined(FN_QWEN4_FP8) || defined(FN_SHAPE_35)
#define FN_D 2048
#define FN_WIDE 8192
#define FN_LOW 256
#define FN_D_GROUPS 64
#define FN_D_TILES 128
#define FN_WIDE_GROUPS 256
#define FN_LOW_GROUPS 8
#define FN_MOE_W 512
#define FN_MOE_TILES 32
#define FN_MOE_GROUPS 16
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
#else
#define FN_D 2560
#define FN_WIDE 10240
#define FN_LOW 320
#define FN_D_GROUPS 80
#define FN_D_TILES 160
#define FN_WIDE_GROUPS 320
#define FN_LOW_GROUPS 10
#define FN_MOE_W 640
#define FN_MOE_TILES 40
#define FN_MOE_GROUPS 20
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#endif

// Work-group shapes: column tiles (sub-groups) per work-group and DPAS row blocks per tile.
#define RB_WIDE 8                         // row-tiled kernels: 64-row tiles
#define QMM_T 8                           // qmm: 8 column tiles (128 columns)
#define QMM_SWZ 8                         // qmm: row tiles per band of the L2 swizzle
#define HCD_T ((FN_LOW / 16 + 1 + 2) / 3) // hc_down: 6 (35B) or 7 (125B), so 3 work-groups cover N = FN_LOW + 4
#define HCU_CT 2                          // hc_upmix: 2 column tiles x 4 streams
#define MU_CT 4                           // routed gate/up: 4 column tiles x {gate, up}
#define MD_T 8                            // routed down: 8 column tiles
#define SH_CT 4                           // shared gate/up: 4 column tiles x {gate, up}
#if (FN_MOE_TILES % MU_CT) || (FN_D_TILES % MD_T) || (FN_D_TILES % HCU_CT) || (3 * HCD_T < FN_LOW / 16 + 1)
#error "fn_prefill_fast.cl work-group shape does not divide the shape"
#endif

// A chunk: PF_KC groups x RB slots x 2 halves x (8 rows x 16 lanes) ushorts; xs: PF_KC groups x 64 rows floats.
#define PF_KC 2
#define PF_CHUNK(RB) (PF_KC * (RB) * 256)
#define PF_XS (PF_KC * 64)
#define XL_IDX(gl, blk, h, RB) ((((gl) * (RB) + (blk)) * 2 + (h)) * 128)
// K slot of A lane l in a 16-K half: the unpack below puts (K 8j + i, K 8j + i + 4) in DPAS pair 4j + i.
#define PF_KPERM(l) ((((l) >> 3) << 3) | (((l) & 1) << 2) | (((l) & 7) >> 1))

// EXP_GRP64 entry of fn_moe_compact64 (uint): expert le << 23 | pairs m (1..64) << 16 | first pair p0.
#define G64_LE(g) ((int)((g) >> 23))
#define G64_M(g) ((int)(((g) >> 16) & 0x7Fu))
#define G64_P0(g) ((int)((g) & 0xFFFFu))

#define ONES_BF16 ((int8)(0x3f803f80))
#define Q4_MAGIC 0x43004300u
#define Q4_PAIR_MASK 0x000F000Fu

INLINE float bf(ushort h) { return as_float((uint)h << 16); }
INLINE ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
INLINE float rbf(float f) { return bf(to_bf(f)); }
INLINE float bsilu(float x) { return rbf(x / (1.0f + exp(-x))); }
INLINE float bsig(float x) { return rbf(1.0f / (1.0f + exp(-x))); }
INLINE ushort swiglu(float g, float u) { return to_bf(bsilu(rbf(g)) * rbf(u)); }

INLINE float8 dpas32_8(short8 a0, short8 a1, int8 b0, int8 b1) {
  const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
  return intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d);
}

// Nibbles i and i + 4 of a word (K 8j + i, 8j + i + 4) -> BF16 pair (128 + q) via the exponent-2^7 magic bias.
INLINE int q4_pair(uint w, int i) { return (int)(((w >> (4 * i)) & Q4_PAIR_MASK) | Q4_MAGIC); }

// One 32-K group of a 16-column tile (words K 0-7, 8-15, 16-23, 24-31) -> DPAS B operands for K 0-15 and 16-31.
INLINE void q4_unpack(uint4 w, int8 *b0, int8 *b1) {
  int8 lo, hi;
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < 4; i++) {
    lo[i] = q4_pair(w.s0, i);
    lo[i + 4] = q4_pair(w.s1, i);
    hi[i] = q4_pair(w.s2, i);
    hi[i + 4] = q4_pair(w.s3, i);
  }
  *b0 = lo;
  *b1 = hi;
}

// Packed tile group tg (= tile * groups + g): 256 B of words, then one BF16 scale and bias per lane.
INLINE uint4 q4_w(global const uint *W, int tg) { return intel_sub_group_block_read4(W + (long)tg * 64); }
INLINE ushort q4_s(global const ushort *S, int tg) { return intel_sub_group_block_read_us(S + (long)tg * 16); }
// The same three reads as an L1 prefetch, into no registers.
INLINE void q4_prefetch(global const uint *W, global const ushort *S, global const ushort *B, int tg) {
  intel_sub_group_block_prefetch_ui4(W + (long)tg * 64);
  intel_sub_group_block_prefetch_us(S + (long)tg * 16);
  intel_sub_group_block_prefetch_us(B + (long)tg * 16);
}

// fn_q4_fast.cl hcd_store: the hyper-connection down epilogue of one (row, column).
INLINE void hcd_store(float sum, int r, int col, global ushort *ACT, global ushort *INJ, int has_inj) {
  const float y = rbf(rbf(sum) * 0.25f);
  if (col < FN_LOW) ACT[(long)r * FN_LOW + col] = to_bf(bsilu(y));
  else if (has_inj) INJ[(long)r * 4 + (col - FN_LOW)] = to_bf(2.0f * bsig(y));
}

// fn_q4_fast.cl hc_upmix: the term of one stream, a BF16 value.
INLINE float hcu_term(float acc, ushort norm) { return rbf(bsig(rbf(acc)) * bf(norm)); }

INLINE ushort8 to_bf8(float8 v) {
  return (ushort8)(to_bf(v.s0), to_bf(v.s1), to_bf(v.s2), to_bf(v.s3), to_bf(v.s4), to_bf(v.s5), to_bf(v.s6),
                   to_bf(v.s7));
}

// qmm L2 swizzle: work-groups launch in x-major order; bands of QMM_SWZ row tiles walk the column tiles
INLINE int2 qmm_tile(void) {
  const int nx = (int)get_num_groups(0), ny = (int)get_num_groups(1);
  const int id = (int)get_group_id(1) * nx + (int)get_group_id(0);
  const int band = id / (QMM_SWZ * nx), rows = min(QMM_SWZ, ny - band * QMM_SWZ);
  const int in = id - band * QMM_SWZ * nx;
  return (int2)(in / rows, band * QMM_SWZ + in % rows);
}

// Stage rows blk * 8 .. blk * 8 + 7 of group g (K g * 32
#define PF_STAGE(xb, xsb, gl, blk, g, gok, RB, ROWP, ROWOK)                                                  \
  do {                                                                                                       \
    short8 sa0_ = (short8)(0), sa1_ = (short8)(0);                                                           \
    __attribute__((opencl_unroll_hint)) for (int r_ = 0; r_ < 8; r_++) {                                     \
      const int j_ = (blk) * 8 + r_;                                                                         \
      if ((gok) && ROWOK(j_)) {                                                                              \
        const ushort2 v_ = intel_sub_group_block_read_us2(ROWP(j_) + (long)(g) * 32);                        \
        sa0_[r_] = (short)intel_sub_group_shuffle(v_.s0, (uint)kl);                                          \
        sa1_[r_] = (short)intel_sub_group_shuffle(v_.s1, (uint)kl);                                          \
      }                                                                                                      \
    }                                                                                                        \
    intel_sub_group_block_write_us8((xb) + XL_IDX(gl, blk, 0, RB), as_ushort8(sa0_));                        \
    intel_sub_group_block_write_us8((xb) + XL_IDX(gl, blk, 1, RB), as_ushort8(sa1_));                        \
    const float8 sxs_ = dpas32_8(sa0_, sa1_, ONES_BF16, ONES_BF16);                                          \
    if (lane == 0) vstore8(sxs_, 0, (xsb) + (gl) * 64 + (blk) * 8);                                          \
  } while (0)

// q[k] += A block k of chunk slot gl times one unpacked weight group, for the blocks k < NB (a constant)
#define PF_GROUP(q, xb, xsb, gl, wv, sv, bv, NB, RB)                                                         \
  do {                                                                                                       \
    int8 b0_, b1_;                                                                                           \
    q4_unpack((wv), &b0_, &b1_);                                                                             \
    const float sc_ = bf(sv);                                                                                \
    const float ba_ = fma(-128.0f, sc_, bf(bv));                                                             \
    __attribute__((opencl_unroll_hint)) for (int k_ = 0; k_ < (NB); k_++) {                                  \
      const short8 a0_ = as_short8(intel_sub_group_block_read_us8((xb) + XL_IDX(gl, k_, 0, RB)));            \
      const short8 a1_ = as_short8(intel_sub_group_block_read_us8((xb) + XL_IDX(gl, k_, 1, RB)));            \
      q[k_] = fma(vload8(0, (xsb) + (gl) * 64 + k_ * 8), (float8)(ba_), q[k_]);                              \
      q[k_] = fma(dpas32_8(a0_, a1_, b0_, b1_), (float8)(sc_), q[k_]);                                       \
    }                                                                                                        \
  } while (0)

// Group gb + gl of a chunk: take the loaded weights, load group + 1 and prefetch group + 2, then PF_GROUP
#define PF_STEP(q, W, S, B, tgb, ng, xb, xsb, gb, gl, NB, RB)                                                \
  do {                                                                                                       \
    const uint4 wv_ = wn_;                                                                                   \
    const ushort sv_ = sn_, bv_ = bn_;                                                                       \
    const int g_ = (gb) + (gl);                                                                              \
    if (g_ + 1 < (ng)) {                                                                                     \
      wn_ = q4_w((W), (tgb) + g_ + 1);                                                                       \
      sn_ = q4_s((S), (tgb) + g_ + 1);                                                                       \
      bn_ = q4_s((B), (tgb) + g_ + 1);                                                                       \
    }                                                                                                        \
    if (g_ + 2 < (ng)) q4_prefetch((W), (S), (B), (tgb) + g_ + 2);                                           \
    PF_GROUP(q, xb, xsb, gl, wv_, sv_, bv_, NB, RB);                                                         \
  } while (0)

// The K loop of a work-group of NSG sub-groups over ng groups, in chunks of PF_KC groups and NB row blocks
#define PF_KLOOP(q, W, S, B, tgb, active, ng, NB, NSG, RB, ROWP, ROWOK)                                      \
  {                                                                                                          \
    uint4 wn_ = (uint4)(0);                                                                                  \
    ushort sn_ = 0, bn_ = 0;                                                                                 \
    if (active) {                                                                                            \
      wn_ = q4_w((W), (tgb));                                                                                \
      sn_ = q4_s((S), (tgb));                                                                                \
      bn_ = q4_s((B), (tgb));                                                                                \
      if ((ng) > 1) q4_prefetch((W), (S), (B), (tgb) + 1);                                                   \
    }                                                                                                        \
    const int nch_ = ((ng) + PF_KC - 1) / PF_KC;                                                             \
    for (int c_ = 0; c_ < nch_; c_++) {                                                                      \
      local ushort *xb_ = xl + (c_ & 1) * PF_CHUNK(RB);                                                      \
      local float *xsb_ = xsl + (c_ & 1) * PF_XS;                                                            \
      const int gb_ = c_ * PF_KC;                                                                            \
      for (int t_ = sg; t_ < PF_KC * (NB); t_ += (NSG)) {                                                    \
        const int tg_ = t_ / (NB), tb_ = t_ % (NB);                                                          \
        PF_STAGE(xb_, xsb_, tg_, tb_, gb_ + tg_, gb_ + tg_ < (ng), RB, ROWP, ROWOK);                         \
      }                                                                                                      \
      if (c_ + 1 < nch_) {                                                                                   \
        for (int t_ = sg; t_ < PF_KC * (NB); t_ += (NSG)) {                                                  \
          const int gn_ = gb_ + PF_KC + t_ / (NB), j_ = (t_ % (NB)) * 8 + lane;                              \
          if (lane < 8 && gn_ < (ng) && ROWOK(j_)) prefetch(ROWP(j_) + (long)gn_ * 32, 32);                  \
        }                                                                                                    \
      }                                                                                                      \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
      if (active) {                                                                                          \
        __attribute__((opencl_unroll_hint)) for (int gl_ = 0; gl_ < PF_KC; gl_++)                            \
          PF_STEP(q, W, S, B, tgb, ng, xb_, xsb_, gb_, gl_, NB, RB);                                         \
      }                                                                                                      \
    }                                                                                                        \
  }

// The K loop of a 64-row tile: 8, 4 or 2 row blocks, whichever covers nblk (a work-group constant).
#define PF_KLOOP_WIDE(q, W, S, B, tgb, active, ng, NSG, ROWP, ROWOK)                                         \
  if (nblk > 4) {                                                                                            \
    PF_KLOOP(q, W, S, B, tgb, active, ng, 8, NSG, RB_WIDE, ROWP, ROWOK)                                      \
  } else if (nblk > 2) {                                                                                     \
    PF_KLOOP(q, W, S, B, tgb, active, ng, 4, NSG, RB_WIDE, ROWP, ROWOK)                                      \
  } else {                                                                                                   \
    PF_KLOOP(q, W, S, B, tgb, active, ng, 2, NSG, RB_WIDE, ROWP, ROWOK)                                      \
  }

// SLM of every kernel: two A chunk buffers and two xs buffers. The epilogues reuse the A buffers.
#define PF_SLM(RB)                                                                                           \
  local ushort xl[2 * PF_CHUNK(RB)] __attribute__((aligned(64)));                                            \
  local float xsl[2 * PF_XS] __attribute__((aligned(64)));

#define PF_IDS                                                                                               \
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();                                        \
  const int kl = PF_KPERM(lane);

// Sums of a tile, zero before the K loop.
#define PF_SUMS(RB)                                                                                          \
  float8 q[RB];                                                                                              \
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < (RB); k++) q[k] = (float8)(0.0f);

// Generic Q4 linear for rows > 16 (any K multiple of 32, any N): grid (ceil(ceil(N / 16) / 8), ceil(R / 64))

#define FN_QMM_FAST_BODY(STORE)                                                                              \
  PF_SLM(RB_WIDE)                                                                                            \
  PF_IDS                                                                                                     \
  const int2 tile = qmm_tile();                                                                              \
  const int m0 = tile.y * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;                              \
  const int groups = K >> 5, nbt = (N + 15) >> 4;                                                            \
  const int nb = tile.x * QMM_T + sg;                                                                        \
  const bool active = nb < nbt;                                                                              \
  PF_SUMS(RB_WIDE)                                                                                           \
  PF_KLOOP_WIDE(q, W, S, B, nb * groups, active, groups, QMM_T, ROWP, ROWOK)                                 \
  const int col = nb * 16 + lane;                                                                            \
  if (active && col < N) {                                                                                   \
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {                                  \
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {                                      \
        const int j = k * 8 + r;                                                                             \
        if (j < vrows) {                                                                                     \
          const long idx = (long)(m0 + j) * N + col;                                                         \
          const float val = q[k][r];                                                                         \
          STORE;                                                                                             \
        }                                                                                                    \
      }                                                                                                      \
    }                                                                                                        \
  }

#define ROWP(j) (X + (long)(m0 + (j)) * K)
#define ROWOK(j) ((j) < vrows)
KERNEL(16 * QMM_T) void fn_qmm_bf16_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                         global const ushort *X, global ushort *Y, int K, int N, int R) {
  FN_QMM_FAST_BODY(Y[idx] = to_bf(val))
}

KERNEL(16 * QMM_T) void fn_qmm_f32_fast(global const uint *W, global const ushort *S, global const ushort *B,
                                        global const ushort *X, global float *Y, int K, int N, int R) {
  FN_QMM_FAST_BODY(Y[idx] = val)
}
#undef ROWP
#undef ROWOK

// Hyper-connection down (K = FN_WIDE, N = FN_LOW or FN_LOW + 4) for rows > 16: grid (ceil(ceil(N / 16) / HCD_T)

KERNEL(16 * HCD_T) void fn_hc_down_wide_fast(global const ushort *X, global const uint *W, global const ushort *S,
                                             global const ushort *B, global ushort *ACT, global ushort *INJ,
                                             int R, int N, int has_inj) {
  PF_SLM(RB_WIDE)
  PF_IDS
  const int m0 = (int)get_group_id(1) * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;
  const int nb = (int)get_group_id(0) * HCD_T + sg;
  const bool active = nb < ((N + 15) >> 4);
  PF_SUMS(RB_WIDE)
#define ROWP(j) (X + (long)(m0 + (j)) * FN_WIDE)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP_WIDE(q, W, S, B, nb * FN_WIDE_GROUPS, active, FN_WIDE_GROUPS, HCD_T, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  const int col = nb * 16 + lane;
  if (active && col < N) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) hcd_store(q[k][r], m0 + j, col, ACT, INJ, has_inj);
      }
    }
  }
}

// Hyper-connection up-mix (K = FN_LOW, 4 streams x FN_D) for rows > 16: grid (FN_D_TILES / 2, ceil(R / 64))

KERNEL(64 * HCU_CT) void fn_hc_upmix_dpas_fast(global const ushort *ACT, global const ushort *NORM, global const uint *W,
                                               global const ushort *S, global const ushort *B, global ushort *MIXED,
                                               int R) {
  PF_SLM(RB_WIDE)
  PF_IDS
  const int s = sg & 3, ct = sg >> 2;
  const int m0 = (int)get_group_id(1) * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;
  const int nb0 = (int)get_group_id(0) * HCU_CT + ct;
  PF_SUMS(RB_WIDE)
#define ROWP(j) (ACT + (long)(m0 + (j)) * FN_LOW)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP_WIDE(q, W, S, B, (s * FN_D_TILES + nb0) * FN_LOW_GROUPS, true, FN_LOW_GROUPS, 4 * HCU_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  global const ushort *nrm = NORM + (long)m0 * FN_WIDE + s * FN_D + nb0 * 16 + lane;
  // Over both A buffers once every sub-group is done: [column tile][stream 1..3][block][row][lane] BF16 terms
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s > 0) {
    local ushort *ex = xl + (ct * 3 + s - 1) * RB_WIDE * 128;
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      ushort8 t = (ushort8)(0);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) t[r] = to_bf(hcu_term(q[k][r], nrm[(long)j * FN_WIDE]));
      }
      intel_sub_group_block_write_us8(ex + k * 128, t);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s == 0) {
    local const ushort *ex = xl + ct * 3 * RB_WIDE * 128;
    global ushort *out = MIXED + (long)m0 * FN_D + nb0 * 16 + lane;
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      const ushort8 t1 = intel_sub_group_block_read_us8(ex + (0 * RB_WIDE + k) * 128);
      const ushort8 t2 = intel_sub_group_block_read_us8(ex + (1 * RB_WIDE + k) * 128);
      const ushort8 t3 = intel_sub_group_block_read_us8(ex + (2 * RB_WIDE + k) * 128);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) {
          float total = 0.0f;
          total += hcu_term(q[k][r], nrm[(long)j * FN_WIDE]);
          total += bf(t1[r]);
          total += bf(t2[r]);
          total += bf(t3[r]);
          out[(long)j * FN_D] = to_bf(total * 0.25f);
        }
      }
    }
  }
}

// Routed gate + up, expert-grouped, for rows > 16: grid (FN_MOE_TILES / 4, groups)

KERNEL(32 * MU_CT) void fn_moe_up_dpas_fast(global const ushort *XG, global const int *EXP_GRP, global const int *N_ACT,
                                            global const uint *GW, global const ushort *GS, global const ushort *GB,
                                            global const uint *UW, global const ushort *US, global const ushort *UB,
                                            global ushort *MOE_ACT) {
  PF_SLM(RB_WIDE)
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = G64_LE(grp), m = G64_M(grp), p0 = G64_P0(grp);
  PF_IDS
  const bool up = sg >= MU_CT;
  const int ct = sg & (MU_CT - 1), nb_col = (int)get_group_id(0) * MU_CT + ct, nblk = (m + 7) >> 3;
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  PF_SUMS(RB_WIDE)
#define ROWP(j) (XG + (long)(p0 + (j)) * FN_D)
#define ROWOK(j) ((j) < m)
  PF_KLOOP_WIDE(q, W, S, B, (le * FN_MOE_TILES + nb_col) * FN_D_GROUPS, true, FN_D_GROUPS, 2 * MU_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  local ushort *ex = xl + (((FN_D_GROUPS + PF_KC - 1) / PF_KC) & 1) * PF_CHUNK(RB_WIDE);
  if (up) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++)
      intel_sub_group_block_write_us8(ex + (ct * RB_WIDE + k) * 128, to_bf8(q[k]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!up) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      const ushort8 u = intel_sub_group_block_read_us8(ex + (ct * RB_WIDE + k) * 128);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < m) MOE_ACT[(long)(p0 + j) * FN_MOE_W + nb_col * 16 + lane] = swiglu(q[k][r], bf(u[r]));
      }
    }
  }
}

// Routed down, expert-grouped, for rows > 16 (K = FN_MOE_W, N = FN_D): grid (FN_D_TILES / 8, groups), WG = 128

KERNEL(16 * MD_T) void fn_moe_down_dpas_fast(global const ushort *MOE_ACT, global const int *EXP_GRP, global const int *N_ACT,
                                             global const uint *DW, global const ushort *DS, global const ushort *DB,
                                             global float *MOE_DOWN) {
  PF_SLM(RB_WIDE)
  const int grp_idx = (int)get_group_id(1);
  if (grp_idx >= N_ACT[0]) return;
  const uint grp = (uint)EXP_GRP[grp_idx];
  const int le = G64_LE(grp), m = G64_M(grp), p0 = G64_P0(grp);
  PF_IDS
  const int nb_col = (int)get_group_id(0) * MD_T + sg, nblk = (m + 7) >> 3;
  PF_SUMS(RB_WIDE)
#define ROWP(j) (MOE_ACT + (long)(p0 + (j)) * FN_MOE_W)
#define ROWOK(j) ((j) < m)
  PF_KLOOP_WIDE(q, DW, DS, DB, (le * FN_D_TILES + nb_col) * FN_MOE_GROUPS, true, FN_MOE_GROUPS, MD_T, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  const int col = nb_col * 16 + lane;
  __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
      const int j = k * 8 + r;
      if (j < m) MOE_DOWN[(long)(p0 + j) * FN_D + col] = q[k][r];
    }
  }
}

// Shared expert gate + up (K = FN_D, N = sh_w) for rows > 16: grid (ceil(sh_w / 16 / 4), ceil(R / 64))

KERNEL(32 * SH_CT) void fn_moe_sh_up_dpas_fast(global const ushort *X,
                                               global const uint *GW, global const ushort *GS, global const ushort *GB,
                                               global const uint *UW, global const ushort *US, global const ushort *UB,
                                               global ushort *SH_ACT, int sh_w, int R) {
  PF_SLM(RB_WIDE)
  PF_IDS
  const int m0 = (int)get_group_id(1) * 64, vrows = min(64, R - m0), nblk = (vrows + 7) >> 3;
  const bool up = sg >= SH_CT;
  const int ct = sg & (SH_CT - 1), nb = (int)get_group_id(0) * SH_CT + ct;
  const bool active = nb < (sh_w >> 4);
  global const uint *W = up ? UW : GW;
  global const ushort *S = up ? US : GS;
  global const ushort *B = up ? UB : GB;
  PF_SUMS(RB_WIDE)
#define ROWP(j) (X + (long)(m0 + (j)) * FN_D)
#define ROWOK(j) ((j) < vrows)
  PF_KLOOP_WIDE(q, W, S, B, nb * FN_D_GROUPS, active, FN_D_GROUPS, 2 * SH_CT, ROWP, ROWOK)
#undef ROWP
#undef ROWOK
  local ushort *ex = xl + (((FN_D_GROUPS + PF_KC - 1) / PF_KC) & 1) * PF_CHUNK(RB_WIDE);
  if (up && active) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++)
      intel_sub_group_block_write_us8(ex + (ct * RB_WIDE + k) * 128, to_bf8(q[k]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!up && active) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < RB_WIDE; k++) {
      const ushort8 u = intel_sub_group_block_read_us8(ex + (ct * RB_WIDE + k) * 128);
      __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
        const int j = k * 8 + r;
        if (j < vrows) SH_ACT[(long)(m0 + j) * sh_w + nb * 16 + lane] = swiglu(q[k][r], bf(u[r]));
      }
    }
  }
}

// MoE plumbing of both modes (XPU_FAST_PREFILL=1 and 2): 64-pair expert tiles, one gather of the pair rows

// Expert compaction for R = 17..2048 into 64-pair tiles. Grid: (1), WG = 256
#define FN_E_PER ((FN_EXPERTS + 255) / 256)
KERNEL(256) void fn_moe_compact64(global const int *PICK, global int *ACTIVE, global int *EXP_GRP, global int *N_ACT,
                                  global int *ROW_LIST, int R, int first_e, int local_e) {
  local int e_cnt[FN_EXPERTS];
  local int e_cur[FN_EXPERTS];
  local int sg_c[16], sg_g[16];
  const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  for (int e = tid; e < FN_EXPERTS; e += 256) e_cnt[e] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = tid; r < R; r += 256) {
    global const int *pr = PICK + (long)r * FN_SLOTS;
    for (int s = 0; s < FN_TOPK; s++) {
      const int le = pr[s] - first_e;
      if (le >= 0 && le < local_e) atomic_inc(&e_cnt[le]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int c[FN_E_PER];
  int cs = 0, gs = 0;
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    c[i] = e < local_e ? e_cnt[e] : 0;
    cs += c[i];
    gs += (c[i] + 63) >> 6;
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
  __attribute__((opencl_unroll_hint)) for (int i = 0; i < FN_E_PER; i++) {
    const int e = tid * FN_E_PER + i;
    if (c[i] > 0) {
      e_cur[e] = p0;
      for (int t = 0; t * 64 < c[i]; t++) {
        const uint mt = (uint)min(64, c[i] - t * 64);
        EXP_GRP[g0 + t] = as_int(((uint)e << 23) | (mt << 16) | (uint)(p0 + t * 64));
      }
      g0 += (c[i] + 63) >> 6;
      p0 += c[i];
    }
  }
  if (tid == 0) {
    N_ACT[0] = g_all;
    N_ACT[1] = p_all;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = tid; r < R; r += 256) {
    global const int *pr = PICK + (long)r * FN_SLOTS;
    int rc = 0;
    for (int s = 0; s < FN_TOPK; s++) {
      const int le = pr[s] - first_e;
      if (le >= 0 && le < local_e) {
        const int pair = atomic_inc(&e_cur[le]);
        ACTIVE[pair] = (r << 14) | (s << 10) | le;
        ROW_LIST[(long)r * FN_SLOTS + rc++] = pair;
      }
    }
    ROW_LIST[(long)r * FN_SLOTS + rc] = -1;
  }
}

// XG[p] = X[row of pair p] for the N_ACT[1] pairs: one contiguous BF16 row per pair
KERNEL(64) void fn_moe_gather_bf16(global const ushort *X, global const int *ACTIVE, global const int *N_ACT,
                                   global ushort *XG) {
  const int p = (int)get_group_id(0);
  if (p >= N_ACT[1]) return;
  const int row = (ACTIVE[p] >> 14) & 0x3FFF;
  global const uint4 *src = (global const uint4 *)(X + (long)row * FN_D);
  global uint4 *dst = (global uint4 *)(XG + (long)p * FN_D);
  for (int i = (int)get_local_id(0); i < FN_D / 8; i += 64) dst[i] = src[i];
}

// Zero-SLM zero-barrier 128-row BF16 DPAS router (4-quarter K reduction matching fn_router_dpas_mm): WG=256.
KERNEL(256) void fn_router_dpas_v2(global const ushort *X, global const int *W, global float *OUT, int R) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int sg_m = sg >> 2, sg_n = sg & 3;
  const int m0 = (int)get_group_id(1) * 128 + sg_m * 32;
  const int nb = (int)get_group_id(0) * 4 + sg_n;
  const int router_nb = FN_EXPERTS / 16 + 1;
  if (m0 >= R || nb >= router_nb) return;
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
  for (int q = 0; q < 4; q++) {
    float8 q0 = (float8)(0.0f), q1 = (float8)(0.0f), q2 = (float8)(0.0f), q3 = (float8)(0.0f);
    for (int kb = q * (FN_D_TILES / 4); kb < (q + 1) * (FN_D_TILES / 4); kb += 2) {
      ushort ab[64];
      intel_sub_group_2d_block_read_16b_32r16x2c((global void *)X, FN_D * 2, R, FN_D * 2, (int2)(kb * 16, m0), ab);
      global const uint *wp0 = (global const uint *)(W + ((long)nb * FN_D_TILES + kb) * 128);
      const int8 b0 = as_int8(intel_sub_group_block_read8(wp0));
      const int8 b1 = as_int8(intel_sub_group_block_read8(wp0 + 128));
      if (kb + 2 < FN_D_TILES) intel_sub_group_block_prefetch_ui8(wp0 + 256);
      q0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 0)), b0, q0);
      q0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 32)), b1, q0);
      q1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 8)), b0, q1);
      q1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 40)), b1, q1);
      q2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 16)), b0, q2);
      q2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 48)), b1, q2);
      q3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 24)), b0, q3);
      q3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, ab + 56)), b1, q3);
    }
    acc0 = (q == 0) ? q0 : (acc0 + q0);
    acc1 = (q == 0) ? q1 : (acc1 + q1);
    acc2 = (q == 0) ? q2 : (acc2 + q2);
    acc3 = (q == 0) ? q3 : (acc3 + q3);
  }
  const int col = nb * 16 + lane;
  if (col < FN_EXPERTS + 1) {
    const float8 av[4] = {acc0, acc1, acc2, acc3};
    for (int blk = 0; blk < 4; blk++) {
      for (int r = 0; r < 8; r++) {
        const int row = m0 + blk * 8 + r;
        if (row < R) OUT[(long)row * (FN_EXPERTS + 1) + col] = av[blk][r];
      }
    }
  }
}
