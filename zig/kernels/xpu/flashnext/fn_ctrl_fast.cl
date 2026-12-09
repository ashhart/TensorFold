// Bit-exact fast control kernels (QSA radix top-512, 1-subgroup route_topk, 1..16-row compact, vec4 combine).

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

#if defined(FN_QWEN4_FP8) || defined(FN_SHAPE_35)
#define FN_D 2048
#define FN_EXPERTS 256
#define FN_TOPK 8
#define FN_SLOTS 9
#else
#define FN_D 2560
#define FN_EXPERTS 512
#define FN_TOPK 10
#define FN_SLOTS 11
#endif

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

KERNEL(16) void fn_route_topk_fast(global const float *restrict L, global int *restrict PICK,
                                   global float *restrict WTS) {
  const int r = get_group_id(0), lane = get_sub_group_local_id();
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
}

// 3. Expert compaction for R = 1..16 (the per-pair fn_moe_up_1 / fn_moe_down_1 path). Grid: (1), WG = 256.
#define FN_E_PER ((FN_EXPERTS + 255) / 256)
KERNEL(256) void fn_moe_compact_fast(global const int *restrict PICK, global int *restrict ACTIVE,
                                     global int *restrict EXP_GRP, global int *restrict N_ACT,
                                     global int *restrict ROW_LIST, int R, int first_e, int local_e) {
  local uint emask[FN_EXPERTS];
  local int estart[FN_EXPERTS];
  local uint rmask[16];
  local int sg_c[16], sg_g[16];
  const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (R == 1) {
    if (sg != 0) return;
    const int le = lane < FN_TOPK ? PICK[lane] - first_e : -1;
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
    return;
  }
  for (int e = tid; e < FN_EXPERTS; e += 256) emask[e] = 0u;
  if (tid < 16) rmask[tid] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);
  const int picks = R * FN_TOPK;
  const int pr = tid / FN_TOPK, ps = tid - pr * FN_TOPK;
  int ple = -1;
  if (tid < picks) {
    ple = PICK[(long)pr * FN_SLOTS + ps] - first_e;
    if (ple >= 0 && ple < local_e) {
      atomic_or(&emask[ple], 1u << pr);
      atomic_or(&rmask[pr], 1u << ps);
    } else {
      ple = -1;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // Experts [tid * FN_E_PER, tid * FN_E_PER + FN_E_PER) in ascending order: pair and group offsets by one scan.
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

// 4. MoE combine in exact ascending slot order, 4 columns a thread. Grid: (FN_D / 256, R), WG = 64.

KERNEL(64) void fn_moe_combine_fast(global const float *restrict MOE_DOWN, global const float *restrict SH_OUT,
                                    global const int *restrict ACTIVE, global const int *restrict ROW_LIST,
                                    global const float *restrict WTS, global float *restrict OUT, int has_sh, int R) {
  const int col = ((int)get_group_id(0) * 64 + (int)get_local_id(0)) * 4;
  const int r = (int)get_group_id(1);
  if (col >= FN_D || r >= R) return;
  int pair[FN_TOPK];
  bool live[FN_TOPK];
  bool on = true;
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) pair[c] = ROW_LIST[(long)r * FN_SLOTS + c];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    on = on && pair[c] >= 0;
    live[c] = on;
    if (!on) pair[c] = 0;
  }
  float w[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    const int slot = (ACTIVE[pair[c]] >> 10) & 0xF;
    w[c] = WTS[(long)r * FN_SLOTS + (live[c] ? slot : 0)];
  }
  float4 md[FN_TOPK];
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    md[c] = vload4(0, MOE_DOWN + (long)pair[c] * FN_D + col);
  }
  float4 total = (float4)(0.0f);
  __attribute__((opencl_unroll_hint)) for (int c = 0; c < FN_TOPK; c++) {
    if (live[c]) total = fma(md[c], (float4)(w[c]), total);
  }
  if (has_sh) {
    const float4 sh = vload4(0, SH_OUT + (long)r * FN_D + col);
    total = fma(sh, (float4)(WTS[(long)r * FN_SLOTS + FN_TOPK]), total);
  }
  vstore4(total, 0, OUT + (long)r * FN_D + col);
}

#define QSA_TOP 512
#define QSA_IDW 2052
#define UNROLL __attribute__((opencl_unroll_hint))

static inline uint qsa_order_key(uint bits) {
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

static inline uint qsa_bin(uint key) {
  return (key & 0x80000000u) ? ((key >> 20) & 0x7FFu) : 0u;
}

// Pair-aggregated SLM histogram increment (SIMD16). Every lane calls; inactive lanes pass 0xFFFFFFFFu.
static inline void qsa_hist1(local uint *hist, uint bin) {
  const uint lane = (uint)get_sub_group_local_id();
  const uint nb = intel_sub_group_shuffle_xor(bin, 1);
  if (bin != 0xFFFFFFFFu) {
    if (nb == bin) {
      if ((lane & 1u) == 0u) atomic_add(hist + bin, 2u);
    } else {
      atomic_inc(hist + bin);
    }
  }
}

// Single-launch SLM top-512 QSA block selector matching fn_qsa_select bit-for-bit (gt ascending, then eq ascending).
KERNEL(256) void fn_qsa_topk512_select(global const float *restrict SC, int pos0, global int *restrict IDS,
                                       global int *restrict NKR, global int *restrict SPR, int NB) {
  local uint hist[2048];
  local uint cand_keys[2048];
  local int cand_g[2048];
  local uint sg_cnt[16];
  local uint sg_eq_cnt[16];
  local uint win_bin_s, prefix_s, rem_need_s, hi_total_s, cand_cnt_s, total_gt_s, blk_any_s;

  const int r = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int end = pos0 + r + 1;
  const int comp = end / 4;
  if (comp <= QSA_TOP) {
    if (lid == 0) {
      NKR[r] = end;
      SPR[r] = 0;
    }
    return;
  }

  global const float *row = SC + (long)r * NB;
  global int *out = IDS + (long)r * QSA_IDW;
  if (lid < 4) {
    const int tail = 4 * comp + lid;
    if (tail < end) out[QSA_TOP * 4 + lid] = tail;
  }
  if (lid == 0) {
    NKR[r] = QSA_TOP * 4 + (end - 4 * comp);
    SPR[r] = 1;
    win_bin_s = 0u;
    prefix_s = 0u;
    rem_need_s = 512u;
    hi_total_s = 0u;
    cand_cnt_s = 0u;
  }

  UNROLL for (int i = 0; i < 8; i++) hist[i * 256 + lid] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  const bool aligned4 = ((NB & 3) == 0);
  const int n4 = comp >> 2;
  if (aligned4) {
    global const uint4 *row4 = (global const uint4 *)row;
    const int nwave = (n4 + 255) >> 8;
    for (int w = 0; w < nwave; w++) {
      const int idx4 = w * 256 + lid;
      const uint act = (uint)(idx4 < n4);
      const uint4 v = act ? row4[idx4] : (uint4)(0u);
      qsa_hist1(hist, act ? qsa_bin(qsa_order_key(v.x)) : 0xFFFFFFFFu);
      qsa_hist1(hist, act ? qsa_bin(qsa_order_key(v.y)) : 0xFFFFFFFFu);
      qsa_hist1(hist, act ? qsa_bin(qsa_order_key(v.z)) : 0xFFFFFFFFu);
      qsa_hist1(hist, act ? qsa_bin(qsa_order_key(v.w)) : 0xFFFFFFFFu);
    }
    const int tail = (n4 << 2) + lid;
    const uint ta = (uint)(tail < comp);
    const uint tb = ta ? as_uint(row[tail]) : 0u;
    qsa_hist1(hist, ta ? qsa_bin(qsa_order_key(tb)) : 0xFFFFFFFFu);
  } else {
    const int nwave = (comp + 255) >> 8;
    for (int w = 0; w < nwave; w++) {
      const int g = w * 256 + lid;
      const uint act = (uint)(g < comp);
      const uint b = act ? as_uint(row[g]) : 0u;
      qsa_hist1(hist, act ? qsa_bin(qsa_order_key(b)) : 0xFFFFFFFFu);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint bin8_sum = 0u;
  const int b_start = 2047 - lid * 8;
  UNROLL for (int k = 0; k < 8; k++) bin8_sum += hist[b_start - k];
  const uint in_sg0 = sub_group_scan_exclusive_add(bin8_sum);
  if (lane == 15) sg_cnt[sg] = in_sg0 + bin8_sum;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) sg_cnt[lane] = sub_group_scan_exclusive_add(sg_cnt[lane]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint acc0 = sg_cnt[sg] + in_sg0;
  if (acc0 < 512u && acc0 + bin8_sum >= 512u) {
    uint cur = acc0;
    for (int k = 0; k < 8; k++) {
      const uint bin = (uint)(b_start - k);
      const uint c = hist[bin];
      if (cur < 512u && cur + c >= 512u) {
        win_bin_s = bin;
        prefix_s = bin > 0u ? ((0x800u | bin) << 20) : 0u;
        rem_need_s = bin > 0u ? (512u - cur) : 512u;
        hi_total_s = cur + c;
        break;
      }
      cur += c;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint win_bin = win_bin_s, thresh_hi = prefix_s, n_hi_tot = hi_total_s;
  const int pass_n = (win_bin > 0u) ? 2 : 3;

  // Fast path: <= 2048 candidates pass coarse threshold; refine and sort strictly in SLM.
  if (n_hi_tot <= 2048u) {
    uint my = 0u;
    if (aligned4) {
      global const uint4 *row4 = (global const uint4 *)row;
      for (int idx4 = lid; idx4 < n4; idx4 += 256) {
        const uint4 v = row4[idx4];
        my += (uint)(qsa_order_key(v.x) >= thresh_hi) + (uint)(qsa_order_key(v.y) >= thresh_hi) +
              (uint)(qsa_order_key(v.z) >= thresh_hi) + (uint)(qsa_order_key(v.w) >= thresh_hi);
      }
      const int tail = (n4 << 2) + lid;
      if (tail < comp && qsa_order_key(as_uint(row[tail])) >= thresh_hi) my += 1u;
    } else {
      for (int g = lid; g < comp; g += 256) {
        if (qsa_order_key(as_uint(row[g])) >= thresh_hi) my += 1u;
      }
    }
    const uint in_sg = sub_group_scan_exclusive_add(my);
    if (lane == 15) sg_cnt[sg] = in_sg + my;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      const uint sv = sg_cnt[lane];
      const uint ex = sub_group_scan_exclusive_add(sv);
      sg_cnt[lane] = ex;
      if (lane == 15) cand_cnt_s = min(ex + sv, 2048u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint slot = sg_cnt[sg] + in_sg;
    if (aligned4) {
      global const uint4 *row4 = (global const uint4 *)row;
      for (int idx4 = lid; idx4 < n4; idx4 += 256) {
        const uint4 v = row4[idx4];
        const int g0 = idx4 << 2;
        const uint k0 = qsa_order_key(v.x), k1 = qsa_order_key(v.y), k2 = qsa_order_key(v.z), k3 = qsa_order_key(v.w);
        if (k0 >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = k0; cand_g[slot] = g0 + 0; } slot++; }
        if (k1 >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = k1; cand_g[slot] = g0 + 1; } slot++; }
        if (k2 >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = k2; cand_g[slot] = g0 + 2; } slot++; }
        if (k3 >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = k3; cand_g[slot] = g0 + 3; } slot++; }
      }
      const int tail = (n4 << 2) + lid;
      if (tail < comp) {
        const uint kt = qsa_order_key(as_uint(row[tail]));
        if (kt >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = kt; cand_g[slot] = tail; } slot++; }
      }
    } else {
      for (int g = lid; g < comp; g += 256) {
        const uint kg = qsa_order_key(as_uint(row[g]));
        if (kg >= thresh_hi) { if (slot < 2048u) { cand_keys[slot] = kg; cand_g[slot] = g; } slot++; }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int nc = (int)cand_cnt_s;
    uint cur_prefix = thresh_hi, need = rem_need_s;
    for (int pass = 0; pass < pass_n; pass++) {
      const bool wide11 = (pass_n == 3 && pass < 2);
      const int shift = (pass_n == 2) ? (pass == 0 ? 10 : 0) : (pass == 0 ? 21 : (pass == 1 ? 10 : 0));
      const uint pmask = (pass_n == 2) ? (pass == 0 ? 0xFFF00000u : 0xFFFFFC00u)
                                       : (pass == 0 ? 0x00000000u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u));
      const uint bmask = wide11 ? 0x7FFu : 0x3FFu;
      const int per_t = wide11 ? 8 : 4;
      for (int i = 0; i < per_t; i++) hist[i * 256 + lid] = 0u;
      barrier(CLK_LOCAL_MEM_FENCE);
      for (int i = lid; i < nc; i += 256) {
        const uint k = cand_keys[i];
        if ((k & pmask) == cur_prefix) atomic_inc(&hist[(k >> shift) & bmask]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      uint b_sum = 0u;
      const int bs = (wide11 ? 2047 : 1023) - lid * per_t;
      for (int k = 0; k < per_t; k++) b_sum += hist[bs - k];
      const uint isg = sub_group_scan_exclusive_add(b_sum);
      if (lane == 15) sg_cnt[sg] = isg + b_sum;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (sg == 0) sg_cnt[lane] = sub_group_scan_exclusive_add(sg_cnt[lane]);
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint a = sg_cnt[sg] + isg;
      if (a < need && a + b_sum >= need) {
        uint cur = a;
        for (int k = 0; k < per_t; k++) {
          const uint bin = (uint)(bs - k);
          const uint c = hist[bin];
          if (cur < need && cur + c >= need) {
            prefix_s = cur_prefix | (bin << shift);
            rem_need_s = need - cur;
            break;
          }
          cur += c;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      cur_prefix = prefix_s;
      need = rem_need_s;
    }

    if (lid == 0) {
      total_gt_s = 0u;
      cand_cnt_s = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lid; i < nc; i += 256) {
      const uint k = cand_keys[i];
      const int g = cand_g[i];
      if (k > cur_prefix) {
        const uint s = atomic_inc(&total_gt_s);
        if (s < 512u) hist[s] = (uint)g;
      } else if (k == cur_prefix) {
        const uint s = atomic_inc(&cand_cnt_s);
        if (s < 2048u) hist[2047u - s] = (uint)g;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint n_gt = min(total_gt_s, 512u);
    const uint n_eq = min(cand_cnt_s, 2048u);
    const uint need_eq = (n_gt < 512u) ? (512u - n_gt) : 0u;

    // Copy equal-key blocks out of hist[2047 - i] into cand_g before sorting hist[0..511].
    if (need_eq > 0u) {
      const uint n_pow2 = (n_eq > 1024u) ? 2048u : ((n_eq > 512u) ? 1024u : 512u);
      for (uint i = (uint)lid; i < n_pow2; i += 256u) cand_g[i] = (i < n_eq) ? (int)hist[2047u - i] : 0x7FFFFFFF;
      barrier(CLK_LOCAL_MEM_FENCE);
      const uint half_n = n_pow2 >> 1;
      for (uint k = 2u; k <= n_pow2; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
          for (uint p = (uint)lid; p < half_n; p += 256u) {
            const uint lo = p & (j - 1u);
            const uint i1 = ((p - lo) << 1) + lo;
            const uint i2 = i1 + j;
            const int v1 = cand_g[i1], v2 = cand_g[i2];
            if ((v1 > v2) == ((i1 & k) == 0u)) {
              cand_g[i1] = v2;
              cand_g[i2] = v1;
            }
          }
          barrier(CLK_LOCAL_MEM_FENCE);
        }
      }
    }

    // Sort strictly-greater blocks in hist[0..n_gt-1] ascending, then append sorted equal blocks at hist[n_gt..511].
    if (n_gt > 1u) {
      for (uint i = (uint)lid; i < 512u; i += 256u) {
        if (i >= n_gt) hist[i] = 0x7FFFFFFFu;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint k = 2u; k <= 512u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
          const uint p = (uint)lid;
          const uint lo = p & (j - 1u);
          const uint i1 = ((p - lo) << 1) + lo;
          const uint i2 = i1 + j;
          const uint v1 = hist[i1], v2 = hist[i2];
          if ((v1 > v2) == ((i1 & k) == 0u)) {
            hist[i1] = v2;
            hist[i2] = v1;
          }
          barrier(CLK_LOCAL_MEM_FENCE);
        }
      }
    }
    if (need_eq > 0u) {
      for (uint i = (uint)lid; i < need_eq; i += 256u) hist[n_gt + i] = (uint)cand_g[i];
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int b0 = (int)hist[lid], b1 = (int)hist[lid + 256];
    vstore4((int4)(4 * b0, 4 * b0 + 1, 4 * b0 + 2, 4 * b0 + 3), lid, out);
    vstore4((int4)(4 * b1, 4 * b1 + 1, 4 * b1 + 2, 4 * b1 + 3), lid + 256, out);
    return;
  }

  // Fallback path: > 2048 blocks pass coarse threshold; exact radix passes and ordered streaming emit.
  uint cur_prefix = thresh_hi, need = rem_need_s;
  for (int pass = 0; pass < pass_n; pass++) {
    const bool wide11 = (pass_n == 3 && pass < 2);
    const int shift = (pass_n == 2) ? (pass == 0 ? 10 : 0) : (pass == 0 ? 21 : (pass == 1 ? 10 : 0));
    const uint pmask = (pass_n == 2) ? (pass == 0 ? 0xFFF00000u : 0xFFFFFC00u)
                                     : (pass == 0 ? 0x00000000u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u));
    const uint bmask = wide11 ? 0x7FFu : 0x3FFu;
    const int per_t = wide11 ? 8 : 4;
    for (int i = 0; i < per_t; i++) hist[i * 256 + lid] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int g = lid; g < comp; g += 256) {
      const uint k = qsa_order_key(as_uint(row[g]));
      if ((k & pmask) == cur_prefix) atomic_inc(&hist[(k >> shift) & bmask]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint b_sum = 0u;
    const int bs = (wide11 ? 2047 : 1023) - lid * per_t;
    for (int k = 0; k < per_t; k++) b_sum += hist[bs - k];
    const uint isg = sub_group_scan_exclusive_add(b_sum);
    if (lane == 15) sg_cnt[sg] = isg + b_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) sg_cnt[lane] = sub_group_scan_exclusive_add(sg_cnt[lane]);
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint a = sg_cnt[sg] + isg;
    if (a < need && a + b_sum >= need) {
      uint cur = a;
      for (int k = 0; k < per_t; k++) {
        const uint bin = (uint)(bs - k);
        const uint c = hist[bin];
        if (cur < need && cur + c >= need) {
          prefix_s = cur_prefix | (bin << shift);
          rem_need_s = need - cur;
          break;
        }
        cur += c;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    cur_prefix = prefix_s;
    need = rem_need_s;
  }

  uint my_gt = 0u;
  for (int g = lid; g < comp; g += 256) {
    if (qsa_order_key(as_uint(row[g])) > cur_prefix) my_gt += 1u;
  }
  my_gt = sub_group_reduce_add(my_gt);
  if (lane == 0) sg_cnt[sg] = my_gt;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    const uint t = sub_group_reduce_add(sg_cnt[lane]);
    if (lane == 0) total_gt_s = t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint total_gt = total_gt_s;
  const uint need_eq = (total_gt < 512u) ? (512u - total_gt) : 0u;

  uint run_gt = 0u, run_eq = 0u;
  for (int g_base = 0; g_base < comp && (run_gt < total_gt || run_eq < need_eq); g_base += 256) {
    const int g = g_base + lid;
    const uint key = (g < comp) ? qsa_order_key(as_uint(row[g])) : 0u;
    const uint is_gt = (g < comp && key > cur_prefix) ? 1u : 0u;
    const uint is_eq = (g < comp && key == cur_prefix) ? 1u : 0u;

    if (lid == 0) blk_any_s = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_group_any(is_gt | is_eq)) {
      if (lane == 0) blk_any_s = 1u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (blk_any_s == 0u) continue;

    const uint gt_in_sg = sub_group_scan_exclusive_add(is_gt);
    const uint gt_tot_sg = sub_group_reduce_add(is_gt);
    const uint eq_in_sg = sub_group_scan_exclusive_add(is_eq);
    const uint eq_tot_sg = sub_group_reduce_add(is_eq);
    if (lane == 0) {
      sg_cnt[sg] = gt_tot_sg;
      sg_eq_cnt[sg] = eq_tot_sg;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      const uint gv = sg_cnt[lane], gex = sub_group_scan_exclusive_add(gv);
      sg_cnt[lane] = gex;
      if (lane == 15) hist[0] = gex + gv;
      const uint ev = sg_eq_cnt[lane], eex = sub_group_scan_exclusive_add(ev);
      sg_eq_cnt[lane] = eex;
      if (lane == 15) hist[1] = eex + ev;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint gt_slot = run_gt + sg_cnt[sg] + gt_in_sg;
    const uint eq_rank = run_eq + sg_eq_cnt[sg] + eq_in_sg;
    if (is_gt && gt_slot < total_gt) {
      vstore4((int4)(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3), (int)gt_slot, out);
    } else if (is_eq && eq_rank < need_eq) {
      vstore4((int4)(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3), (int)(total_gt + eq_rank), out);
    }
    run_gt += hist[0];
    run_eq += hist[1];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
