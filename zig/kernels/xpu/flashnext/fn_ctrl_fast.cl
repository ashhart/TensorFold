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


#define QSA_P 16
#define QSA_NB 2048
#define QSA_TOP 512
#define QSA_IDW 2052
#define QSA_SEG 4096

static inline uint qsa_order_key(float v) {
  const uint bits = as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Order-preserving coarse bin: the 8 exponent bits and 3 mantissa bits of a non-negative score; every negative
static inline uint qsa_bin(uint key) { return (key & 0x80000000u) ? ((key >> 20) & 0x7FFu) : 0u; }

// Histogram increment with one SLM atomic per subgroup when the active lanes share a bin. Every lane must call.
static inline void qsa_hist_add(local int *hist, uint h, int active) {
  const int n = sub_group_reduce_add(active ? 1 : 0);
  const uint h0 = sub_group_broadcast(h, 0);
  if (sub_group_all(!active || h == h0)) {
    if (get_sub_group_local_id() == 0 && n > 0) atomic_add(&hist[h0], n);
  } else if (active) {
    atomic_inc(&hist[h]);
  }
}

static inline int qsa_chunk_of(local const int *cpre, int j) {
  int p = 0;
  if (cpre[p + 8] <= j) p += 8;
  if (cpre[p + 4] <= j) p += 4;
  if (cpre[p + 2] <= j) p += 2;
  if (cpre[p + 1] <= j) p += 1;
  return p;
}

KERNEL(256) void fn_qsa_fast_hist(global const float *restrict SC, int pos0, global int *restrict GH, int NB) {
  local int hist[QSA_NB];
  const int p = get_group_id(0), r = get_group_id(1), t = get_local_id(0);
  const int complete = (pos0 + r + 1) / 4;
  if (complete <= QSA_TOP) return;
  const int clen = (complete + QSA_P - 1) / QSA_P;
  const int lo = min(complete, p * clen), hi = min(complete, lo + clen);
  for (int i = t; i < QSA_NB; i += 256) hist[i] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  global const float *row = SC + (long)r * NB;
  for (int b0 = lo; b0 < hi; b0 += 256) {
    const int b = b0 + t;
    const int act = b < hi;
    const uint key = act ? qsa_order_key(row[b]) : 0u;
    qsa_hist_add(hist, qsa_bin(key), act);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = t; i < QSA_NB; i += 256) {
    const int v = hist[i];
    if (v != 0) atomic_add(&GH[(long)r * QSA_NB + i], v);
  }
}

KERNEL(256) void fn_qsa_fast_collect(global const float *restrict SC, int pos0, global const int *restrict GH,
                                     global uint *restrict CAND, global int *restrict CNT, global int *restrict WIN,
                                     int NB) {
  local int red[16];
  local int win_s, above_s, ccount;
  const int p = get_group_id(0), r = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int complete = (pos0 + r + 1) / 4;
  if (complete <= QSA_TOP) return;
  // The bin holding the 512th largest key: thread t owns bins 8t .. 8t + 7, counted from the top.
  const int8 hv = vload8(t, GH + (long)r * QSA_NB);
  const int v[8] = {hv.s0, hv.s1, hv.s2, hv.s3, hv.s4, hv.s5, hv.s6, hv.s7};
  int s = 0;
  for (int i = 0; i < 8; i++) s += v[i];
  const int s_tot = sub_group_reduce_add(s);
  int above = s_tot - sub_group_scan_inclusive_add(s);
  if (lane == 0) red[sg] = s_tot;
  if (t == 0) ccount = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = sg + 1; i < 16; i++) above += red[i];
  for (int i = 7; i >= 0; i--) {
    if (above < QSA_TOP && above + v[i] >= QSA_TOP) {
      win_s = t * 8 + i;
      above_s = above;
    }
    above += v[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint win = (uint)win_s;
  if (p == 0 && t == 0) {
    WIN[r * 2 + 0] = win_s;
    WIN[r * 2 + 1] = above_s;
  }
  const int clen = (complete + QSA_P - 1) / QSA_P;
  const int lo = min(complete, p * clen), hi = min(complete, lo + clen);
  const int CS = (NB + QSA_P - 1) / QSA_P;
  global const float *row = SC + (long)r * NB;
  global uint *cand = CAND + ((long)r * QSA_P + p) * CS;
  int gt = 0;
  for (int b0 = lo; b0 < hi; b0 += 256) {
    const int b = b0 + t;
    const int act = b < hi;
    const uint key = act ? qsa_order_key(row[b]) : 0u;
    const uint h = qsa_bin(key);
    gt += (act && h > win) ? 1 : 0;
    const int isc = (act && h == win) ? 1 : 0;
    const int ex = sub_group_scan_exclusive_add(isc);
    const int n = sub_group_reduce_add(isc);
    int at = 0;
    if (lane == 0 && n > 0) at = atomic_add(&ccount, n);
    at = sub_group_broadcast(at, 0);
    if (isc) cand[at + ex] = key;
  }
  gt = sub_group_reduce_add(gt);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0) red[sg] = gt;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    int tot = 0;
    for (int i = 0; i < 16; i++) tot += red[i];
    CNT[((long)r * QSA_P + p) * 2 + 0] = tot;
    CNT[((long)r * QSA_P + p) * 2 + 1] = ccount;
  }
}

KERNEL(256) void fn_qsa_fast_refine(int pos0, global int *restrict GH, global const uint *restrict CAND,
                                    global const int *restrict CNT, global const int *restrict WIN,
                                    global uint *restrict META, global int *restrict OFF, int NB) {
  local int hist[256];
  local int red[16];
  local int cpre[QSA_P + 1];
  local int gt1[QSA_P], gtc[QSA_P], eqc[QSA_P];
  local uint cut_s;
  local int need_s;
  const int r = get_group_id(0), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int complete = (pos0 + r + 1) / 4;
  if (complete <= QSA_TOP) return;
  const int CS = (NB + QSA_P - 1) / QSA_P;
  if (sg == 0) {
    const int g = CNT[((long)r * QSA_P + lane) * 2 + 0];
    const int e = CNT[((long)r * QSA_P + lane) * 2 + 1];
    const int ex = sub_group_scan_exclusive_add(e);
    cpre[lane] = ex;
    if (lane == QSA_P - 1) cpre[QSA_P] = ex + e;
    gt1[lane] = g;
    gtc[lane] = 0;
    eqc[lane] = 0;
  }
  const uint win = (uint)WIN[r * 2 + 0];
  const int above = WIN[r * 2 + 1];
  barrier(CLK_LOCAL_MEM_FENCE);
  const int n_cand = cpre[QSA_P];
  global const uint *cand = CAND + (long)r * QSA_P * CS;
  // Radix select of the (512 - above)-th largest candidate key. A nonzero bin fixes the top 12 key bits.
  uint cut = win != 0u ? ((0x800u | win) << 20) : 0u;
  int need = QSA_TOP - above;
  const int passes = win != 0u ? 3 : 4;
  for (int pass = 0; pass < passes; pass++) {
    const int sh = win != 0u ? (pass == 0 ? 12 : (pass == 1 ? 4 : 0)) : 24 - 8 * pass;
    const int wd = (win != 0u && pass == 2) ? 4 : 8;
    const uint dmask = (1u << wd) - 1u;
    const int top = sh + wd;
    hist[t] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j0 = 0; j0 < n_cand; j0 += 256) {
      const int jx = j0 + t;
      int act = jx < n_cand;
      uint key = 0u;
      if (act) {
        const int pc = qsa_chunk_of(cpre, jx);
        key = cand[(long)pc * CS + (jx - cpre[pc])];
      }
      act = act && (top >= 32 || (key >> top) == (cut >> top));
      qsa_hist_add(hist, (key >> sh) & dmask, act);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int hc = hist[t];
    const int h_tot = sub_group_reduce_add(hc);
    int ab = h_tot - sub_group_scan_inclusive_add(hc);
    if (lane == 0) red[sg] = h_tot;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = sg + 1; i < 16; i++) ab += red[i];
    if (ab < need && ab + hc >= need) {
      cut_s = cut | ((uint)t << sh);
      need_s = need - ab;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    cut = cut_s;
    need = need_s;
  }
  const int rem = need;
  const int high = QSA_TOP - rem;
  // Per-chunk counts of candidates above and at the cut.
  for (int j0 = 0; j0 < n_cand; j0 += 256) {
    const int jx = j0 + t;
    const int act = jx < n_cand;
    int pc = 0;
    uint key = 0u;
    if (act) {
      pc = qsa_chunk_of(cpre, jx);
      key = cand[(long)pc * CS + (jx - cpre[pc])];
    }
    const int g = (act && key > cut) ? 1 : 0;
    const int e = (act && key == cut) ? 1 : 0;
    const int pc0 = sub_group_broadcast(pc, 0);
    if (sub_group_all(!act || pc == pc0)) {
      const int gs = sub_group_reduce_add(g), es = sub_group_reduce_add(e);
      if (lane == 0) {
        if (gs) atomic_add(&gtc[pc0], gs);
        if (es) atomic_add(&eqc[pc0], es);
      }
    } else if (act) {
      if (g) atomic_inc(&gtc[pc]);
      if (e) atomic_inc(&eqc[pc]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    const int gp = gt1[lane] + gtc[lane], ep = eqc[lane];
    OFF[((long)r * QSA_P + lane) * 2 + 0] = sub_group_scan_exclusive_add(gp);
    OFF[((long)r * QSA_P + lane) * 2 + 1] = sub_group_scan_exclusive_add(ep);
    if (lane == 0) {
      META[r * 4 + 0] = cut;
      META[r * 4 + 1] = (uint)high;
      META[r * 4 + 2] = (uint)rem;
      META[r * 4 + 3] = 0u;
    }
  }
  vstore8((int8)(0), t, GH + (long)r * QSA_NB);
}

KERNEL(256) void fn_qsa_fast_emit(global const float *restrict SC, int pos0, global const uint *restrict META,
                                  global const int *restrict OFF, global int *restrict IDS, global int *restrict NKR,
                                  global int *restrict SPR, int NB) {
  local int tile_tot[16 * 16];
  local int tile_off[16 * 16];
  local int seg_tot_s;
  const int p = get_group_id(0), r = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int end = pos0 + r + 1, complete = end / 4;
  if (complete <= QSA_TOP) {
    if (p == 0 && t == 0) {
      NKR[r] = end;
      SPR[r] = 0;
    }
    return;
  }
  global int *out = IDS + (long)r * QSA_IDW;
  if (p == 0) {
    if (t < 4) {
      const int tail = 4 * complete + t;
      if (tail < end) out[QSA_TOP * 4 + t] = tail;
    }
    if (t == 0) {
      NKR[r] = QSA_TOP * 4 + (end - 4 * complete);
      SPR[r] = 1;
    }
  }
  const uint cut = META[r * 4 + 0];
  const int high = (int)META[r * 4 + 1], rem = (int)META[r * 4 + 2];
  int gt_at = OFF[((long)r * QSA_P + p) * 2 + 0];
  int eq_at = OFF[((long)r * QSA_P + p) * 2 + 1];
  const int clen = (complete + QSA_P - 1) / QSA_P;
  const int lo = min(complete, p * clen), hi = min(complete, lo + clen);
  global const float *row = SC + (long)r * NB;
  for (int seg = lo; seg < hi; seg += QSA_SEG) {
    const int seg_hi = min(hi, seg + QSA_SEG);
    const int nt = (seg_hi - seg + 255) / 256;
    uint key[16];
    int pre[16];
    // Packed counts: low 16 bits = keys above the cut, high 16 bits = keys at the cut (a segment has <= 4096 keys).
    for (int i = 0; i < 16; i++) {
      if (i < nt) {
        const int b = seg + i * 256 + t;
        const int act = b < seg_hi;
        const uint k = act ? qsa_order_key(row[b]) : 0u;
        key[i] = k;
        const int f = act ? (k > cut ? 1 : (k == cut ? 0x10000 : 0)) : 0;
        pre[i] = sub_group_scan_exclusive_add(f);
        const int tt = sub_group_reduce_add(f);
        if (lane == 0) tile_tot[i * 16 + sg] = tt;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
      // Lane l scans tile l's 16 subgroup totals; tiles in order, subgroups in order within a tile.
      int part[16];
      int sum = 0;
      for (int jj = 0; jj < 16; jj++) {
        part[jj] = sum;
        sum += lane < nt ? tile_tot[lane * 16 + jj] : 0;
      }
      const int base = sub_group_scan_exclusive_add(sum);
      if (lane < nt)
        for (int jj = 0; jj < 16; jj++) tile_off[lane * 16 + jj] = base + part[jj];
      const int all = sub_group_reduce_add(sum);
      if (lane == 0) seg_tot_s = all;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = 0; i < 16; i++) {
      if (i < nt) {
        const int b = seg + i * 256 + t;
        if (b < seg_hi) {
          const int o = tile_off[i * 16 + sg] + pre[i];
          const uint k = key[i];
          const int4 ids = (int4)(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
          if (k > cut) {
            vstore4(ids, gt_at + (o & 0xFFFF), out);
          } else if (k == cut) {
            const int e = eq_at + (o >> 16);
            if (e < rem) vstore4(ids, high + e, out);
          }
        }
      }
    }
    const int st = seg_tot_s;
    gt_at += st & 0xFFFF;
    eq_at += st >> 16;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
