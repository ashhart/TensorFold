// RadixArk/Qwen4-35B-A3B-Dflash2 drafter (z-lab/dflash DFlash2DraftModel) on Intel Xe2 for the FlashNext engine.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

#define DF_D 2048
#define DF_HD 128
#define DF_HALF 64
#define DF_NH 16
#define DF_KVH 2
#define DF_GQA 8
#define DF_KV 256    // DF_KVH * DF_HD: one K or V row of a token
#define DF_QKV 2560  // q 2048 | k 256 | v 256
#define DF_DYN 512   // kernel_projection row: [prepare, finish] x [2 taps] x [128 groups]
#define DF_GROUPS 128
#define DF_CONV_G 16
#define DF_TAPS 2
#define DF_RANK 256
#define DF_TOPK 16
#define DF_CHUNK 128 // keys a fn_df2_attend work-group
#define DF_TILE 16   // keys a local-memory tile
#define DF_KPAD 136  // key tile row pitch (ushort): 16-byte stagger across banks
#define DF_PART 136  // partial floats a (row, head, chunk): m, l, 6 pad, o[128]
#define DF_TK_WG 32  // fn_df2_topk16_stage1 work-groups a row
#define DF_TK_SLICE 8192
#define DF_SCALE 0.12751743074f // log2(e) / sqrt(128): scores in base 2

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float8 bf8(ushort8 h) { return as_float8(convert_uint8(h) << 16); }
static inline ushort8 to_bf8(float8 f) {
  return (ushort8)(to_bf(f.s0), to_bf(f.s1), to_bf(f.s2), to_bf(f.s3), to_bf(f.s4), to_bf(f.s5), to_bf(f.s6), to_bf(f.s7));
}
static inline float8 rbf8(float8 f) { return bf8(to_bf8(f)); }

// The same total in every thread of a 256-thread work-group: sub-group sums, then the 16 partials in order.
static inline float wg_sum256(float v, local float *red) {
  const float s = sub_group_reduce_add(v);
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < 16; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

// Target taps. Slot `tap` of TAPS [rows, ntaps, 2048] for rows row0 .. rows - 1; grid (rows - row0, 2048 / 256).

// The mean of the four mHC streams of H [rows, 4, 2048]: the completed output of the layer before.
KERNEL(256) void fn_df2_tap_hc_mean(global const ushort *H, global ushort *TAPS, int tap, int ntaps, int row0) {
  const long r = get_group_id(0) + row0;
  const int d = get_group_id(1) * 256 + get_local_id(0);
  global const ushort *h = H + r * 4 * DF_D + d;
  const float s = ((bf(h[0]) + bf(h[DF_D])) + bf(h[2 * DF_D])) + bf(h[3 * DF_D]);
  TAPS[(r * ntaps + tap) * DF_D + d] = to_bf(0.25f * s);
}

// A copy of X [rows, 2048] (XPU_DFLASH2_TAP_MODE=mixed: the attention input of the next layer).
KERNEL(256) void fn_df2_tap_copy(global const ushort *X, global ushort *TAPS, int tap, int ntaps, int row0) {
  const long r = get_group_id(0) + row0;
  const int d = get_group_id(1) * 256 + get_local_id(0);
  TAPS[(r * ntaps + tap) * DF_D + d] = X[r * DF_D + d];
}

// The noise block: row 0 the anchor token, rows 1 .. block - 1 the mask token; grid (block, 2048 / 256).

KERNEL(256) void fn_df2_embed_bf16(global const ushort *E, global ushort *OUT, int anchor, int mask_id) {
  const int r = get_group_id(0);
  const int d = get_group_id(1) * 256 + get_local_id(0);
  const long tok = r == 0 ? anchor : mask_id;
  OUT[r * DF_D + d] = E[tok * DF_D + d];
}

// MLX affine 4-bit group-32 rows (fn_embed_q4's dequantization).
KERNEL(256) void fn_df2_embed_q4(global const uint *W, global const ushort *S, global const ushort *B, global ushort *OUT,
                                 int anchor, int mask_id) {
  const int r = get_group_id(0);
  const int d = get_group_id(1) * 256 + get_local_id(0);
  const long tok = r == 0 ? anchor : mask_id;
  const uint w = W[tok * (DF_D / 8) + d / 8];
  const float q = (float)((w >> (4 * (d & 7))) & 15u);
  const long g = tok * (DF_D / 32) + d / 32;
  OUT[r * DF_D + d] = to_bf(q * bf(S[g]) + bf(B[g]));
}

// Norms over 2048 channels, a row a work-group (8 channels a thread).

static inline void df_norm_row(float8 v, global const ushort *W, global ushort *y, float eps, local float *red) {
  const int lid = get_local_id(0);
  const float8 sq = v * v;
  const float ss = ((sq.s0 + sq.s1) + (sq.s2 + sq.s3)) + ((sq.s4 + sq.s5) + (sq.s6 + sq.s7));
  const float tot = wg_sum256(ss, red);
  const float inv = rsqrt(tot / (float)DF_D + eps);
  vstore8(to_bf8(bf8(vload8(lid, W)) * rbf8(v * inv)), lid, y);
}

// Y = RMSNorm(X) * W; grid rows.
KERNEL(256) void fn_df2_rmsnorm(global const ushort *X, global const ushort *W, global ushort *Y, float eps) {
  local float red[16];
  const long r = get_group_id(0);
  const float8 v = bf8(vload8(get_local_id(0), X + r * DF_D));
  df_norm_row(v, W, Y + r * DF_D, eps, red);
}

// X = X + A (the residual, in place), then Y = RMSNorm(X) * W; grid rows.
KERNEL(256) void fn_df2_add_rmsnorm(global ushort *X, global const ushort *A, global const ushort *W, global ushort *Y,
                                    float eps) {
  local float red[16];
  const long r = get_group_id(0);
  const int lid = get_local_id(0);
  const float8 v = rbf8(bf8(vload8(lid, X + r * DF_D)) + bf8(vload8(lid, A + r * DF_D)));
  vstore8(to_bf8(v), lid, X + r * DF_D);
  df_norm_row(v, W, Y + r * DF_D, eps, red);
}

// GroupedDynamicCausalConv over the block rows: Y[r][c] = sum over taps o of base[which][o][c] * X[r - o][c], then
KERNEL(256) void fn_df2_conv(global const ushort *X, global const ushort *DYN, global const ushort *BASE, global ushort *Y,
                             int which) {
  const int r = get_group_id(0);
  const int c = get_group_id(1) * 256 + get_local_id(0);
  const int g = c / DF_CONV_G;
  float o = 0.0f;
  for (int t = 0; t < DF_TAPS; t++) {
    if (r >= t) {
      const float v = bf(X[(r - t) * DF_D + c]);
      const float k = bf(BASE[(which * DF_TAPS + t) * DF_D + c]);
      o = rbf(o + rbf(k * v));
      const float dy = bf(DYN[r * DF_DYN + which * (DF_TAPS * DF_GROUPS) + t * DF_GROUPS + g]);
      o = rbf(fma(dy, v, o));
    }
  }
  Y[r * DF_D + c] = to_bf(o);
}

// Per-head RMSNorm and NeoX RoPE of one 128-wide head; lane l holds channels l + 16 j (j < 4: the first half).

static inline void df_norm_rope(global const ushort *src, global const ushort *W, global const float *INV, long pos,
                                float eps, float o[8]) {
  const int lane = get_sub_group_local_id();
  float x[8];
  float ss = 0.0f;
  for (int j = 0; j < 8; j++) {
    x[j] = bf(src[lane + 16 * j]);
    ss = fma(x[j], x[j], ss);
  }
  const float inv = rsqrt(sub_group_reduce_add(ss) / (float)DF_HD + eps);
  for (int j = 0; j < 8; j++) x[j] = rbf(bf(W[lane + 16 * j]) * rbf(x[j] * inv));
  for (int j = 0; j < 4; j++) {
    const float a = (float)pos * INV[lane + 16 * j];
    const float cs = rbf(cos(a)), sn = rbf(sin(a));
    o[j] = rbf(rbf(x[j] * cs) - rbf(x[j + 4] * sn));
    o[j + 4] = rbf(rbf(x[j + 4] * cs) + rbf(x[j] * sn));
  }
}

// The context rows' K and V into the ring: KV [n, 512] (k | v), row i at position pos0 + i, ring row pos % ring.
KERNEL(16) void fn_df2_ctx_kv(global const ushort *KV, global const ushort *KNW, global const float *INV, global ushort *RK,
                              global ushort *RV, int pos0, int ring, float eps) {
  const long i = get_group_id(0);
  const int h = get_group_id(1);
  const int lane = get_sub_group_local_id();
  const long pos = pos0 + i;
  const long slot = pos % ring;
  float o[8];
  df_norm_rope(KV + i * (2 * DF_KV) + h * DF_HD, KNW, INV, pos, eps, o);
  for (int j = 0; j < 8; j++) {
    const int d = lane + 16 * j;
    RK[slot * DF_KV + h * DF_HD + d] = to_bf(o[j]);
    RV[slot * DF_KV + h * DF_HD + d] = KV[i * (2 * DF_KV) + DF_KV + h * DF_HD + d];
  }
}

// The block's Q, K and V from QKV [rows, 2560]: heads 0 .. 15 of Q, then K heads 16 and 17 (V copied beside them).
KERNEL(16) void fn_df2_block_qkv(global const ushort *QKV, global const ushort *QNW, global const ushort *KNW,
                                 global const float *INV, global ushort *QB, global ushort *KB, global ushort *VB, int pos0,
                                 float eps) {
  const long r = get_group_id(0);
  const int hh = get_group_id(1);
  const int lane = get_sub_group_local_id();
  float o[8];
  if (hh < DF_NH) {
    df_norm_rope(QKV + r * DF_QKV + hh * DF_HD, QNW, INV, pos0 + r, eps, o);
    for (int j = 0; j < 8; j++) QB[r * DF_D + hh * DF_HD + lane + 16 * j] = to_bf(o[j]);
  } else {
    const int h = hh - DF_NH;
    df_norm_rope(QKV + r * DF_QKV + DF_D + h * DF_HD, KNW, INV, pos0 + r, eps, o);
    for (int j = 0; j < 8; j++) {
      const int d = lane + 16 * j;
      KB[r * DF_KV + h * DF_HD + d] = to_bf(o[j]);
      VB[r * DF_KV + h * DF_HD + d] = QKV[r * DF_QKV + DF_D + DF_KV + h * DF_HD + d];
    }
  }
}

// Block attention, first pass. Grid (2 KV heads, block rows, chunks); a work-group of 8 sub-groups, sub-group s the
KERNEL(128) void fn_df2_attend(global const ushort *QB, global const ushort *KB, global const ushort *VB,
                               global const ushort *RK, global const ushort *RV, global float *PART, int committed, int first,
                               int ctx_end, int ring, int window, int block, int causal, int chunks) {
  const int kv = get_group_id(0), qi = get_group_id(1), chunk = get_group_id(2);
  const int tid = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int head = kv * DF_GQA + sg;
  local float qs[DF_GQA][DF_HD];
  local ushort ks[DF_TILE][DF_KPAD];
  local ushort vs[DF_TILE][DF_HD];

  for (int e = 0; e < 8; e++) {
    const int idx = tid + 128 * e;
    const int a = idx / DF_HD, d = idx % DF_HD;
    qs[a][d] = bf(QB[qi * DF_D + (kv * DF_GQA + a) * DF_HD + d]) * DF_SCALE;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const int nctx = ctx_end > first ? ctx_end - first : 0;
  const int nk = nctx + block;
  const int start = chunk * DF_CHUNK;
  const int len = min(DF_CHUNK, nk - min(nk, start));
  const int qpos = committed + qi;
  float m = -INFINITY, l = 0.0f;
  float8 o = (float8)(0.0f);

  for (int base = 0; base < len; base += DF_TILE) {
    for (int e = 0; e < 2; e++) {
      const int idx = tid + 128 * e;
      const int u = idx >> 4, part = idx & 15;
      const int j = start + base + u;
      ushort8 kk = (ushort8)(0), vv = (ushort8)(0);
      if (base + u < len) {
        if (j < nctx) {
          const long at = (long)((first + j) % ring) * DF_KV + kv * DF_HD + part * 8;
          kk = vload8(0, RK + at);
          vv = vload8(0, RV + at);
        } else {
          const long at = (long)(j - nctx) * DF_KV + kv * DF_HD + part * 8;
          kk = vload8(0, KB + at);
          vv = vload8(0, VB + at);
        }
      }
      vstore8(kk, 0, &ks[u][part * 8]);
      vstore8(vv, 0, &vs[u][part * 8]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int j = start + base + lane;
    bool live = base + lane < len;
    if (live) live = j < nctx ? (qpos - (first + j)) < window : (causal == 0 || (j - nctx) <= qi);
    float sc = -INFINITY;
    if (live) {
      float8 acc = (float8)(0.0f);
      for (int c = 0; c < DF_HD / 8; c++) acc = fma(vload8(0, &qs[sg][c * 8]), bf8(vload8(0, &ks[lane][c * 8])), acc);
      sc = ((acc.s0 + acc.s1) + (acc.s2 + acc.s3)) + ((acc.s4 + acc.s5) + (acc.s6 + acc.s7));
    }
    const float tmax = sub_group_reduce_max(sc);
    if (tmax != -INFINITY) {
      const float nm = fmax(m, tmax);
      const float alpha = m == -INFINITY ? 0.0f : native_exp2(m - nm);
      const float p = sc == -INFINITY ? 0.0f : native_exp2(sc - nm);
      l = l * alpha + sub_group_reduce_add(p);
      o *= alpha;
      m = nm;
      for (int u = 0; u < DF_TILE; u++) o = fma((float8)(sub_group_broadcast(p, u)), bf8(vload8(0, &vs[u][lane * 8])), o);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  global float *out = PART + ((long)(qi * DF_NH + head) * chunks + chunk) * DF_PART;
  if (lane == 0) {
    out[0] = m;
    out[1] = l;
  }
  vstore8(o, 0, out + 8 + lane * 8);
}

// Second pass: the chunks' partials of (head, row) merged into OUT [rows, 2048] BF16. Grid (16, rows).
KERNEL(16) void fn_df2_attend_merge(global const float *PART, global ushort *OUT, int chunks) {
  const int h = get_group_id(0), qi = get_group_id(1);
  const int lane = get_sub_group_local_id();
  global const float *base = PART + (long)(qi * DF_NH + h) * chunks * DF_PART;
  float mx = -INFINITY;
  for (int c = 0; c < chunks; c++) mx = fmax(mx, base[c * DF_PART]);
  float den = 0.0f;
  float8 acc = (float8)(0.0f);
  for (int c = 0; c < chunks; c++) {
    const float mc = base[c * DF_PART];
    if (mc == -INFINITY) continue;
    const float w = native_exp2(mc - mx);
    den = fma(w, base[c * DF_PART + 1], den);
    acc = fma((float8)(w), vload8(0, base + c * DF_PART + 8 + lane * 8), acc);
  }
  const float8 v = den > 0.0f ? acc / den : (float8)(0.0f);
  vstore8(to_bf8(v), 0, OUT + qi * DF_D + h * DF_HD + lane * 8);
}

// The MLP activation: GU [rows, 2 * inter] (gate | up) to OUT [rows, inter] = silu(gate) * up. Grid (rows, inter /
KERNEL(256) void fn_df2_silu_mul(global const ushort *GU, global ushort *OUT, int inter) {
  const long r = get_group_id(0);
  const int c = get_group_id(1) * 256 + get_local_id(0);
  const float g = bf(GU[r * 2 * inter + c]);
  const float u = bf(GU[r * 2 * inter + inter + c]);
  OUT[r * inter + c] = to_bf(rbf(g / (1.0f + exp(-g))) * u);
}

// Top 16 of each draft row's logits, in descending order, the lower id first among equal values. A NaN logit counts

static inline bool df_beats(float av, int ai, float bv, int bi) { return av > bv || (av == bv && ai < bi); }

static inline float df_logit(ushort x, float mult, float softcap) {
  float v = bf(x);
  if (mult != 1.0f) v = rbf(v * mult);
  if (softcap > 0.0f) v = rbf(tanh(v / softcap) * softcap);
  return isnan(v) ? -INFINITY : v;
}

// The best (value, id) of a 256-thread work-group into every thread.
static inline void df_wg_best(float *bv, int *bi, local float *rv, local int *ri) {
  const float sm = sub_group_reduce_max(*bv);
  const int si = sub_group_reduce_min(*bv == sm ? *bi : INT_MAX);
  if (get_sub_group_local_id() == 0) {
    rv[get_sub_group_id()] = sm;
    ri[get_sub_group_id()] = si;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float wv = -INFINITY;
  int wi = INT_MAX;
  for (int s = 0; s < 16; s++)
    if (df_beats(rv[s], ri[s], wv, wi)) {
      wv = rv[s];
      wi = ri[s];
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  *bv = wv;
  *bi = wi;
}

// Stage 1: grid (32, rows); work-group w scans ids [w * per, (w + 1) * per) of its row (per = ceil(vocab / 32) <=
KERNEL(256) void fn_df2_topk16_stage1(global const ushort *LOGITS, int vocab, float mult, float softcap, global float *PV,
                                      global int *PI) {
  local float vals[DF_TK_SLICE];
  local float rv[16];
  local int ri[16];
  const int w = get_group_id(0), row = get_group_id(1);
  const int lid = get_local_id(0);
  const int per = (vocab + DF_TK_WG - 1) / DF_TK_WG;
  const int lo = w * per;
  const int n = max(0, min(vocab, lo + per) - lo);
  global const ushort *x = LOGITS + (long)row * vocab + lo;
  for (int i = lid; i < n; i += 256) vals[i] = df_logit(x[i], mult, softcap);
  barrier(CLK_LOCAL_MEM_FENCE);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < DF_TOPK; k++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = lid; i < n; i += 256) {
      const float v = vals[i];
      const int id = lo + i;
      if (df_beats(pv, pi, v, id) && df_beats(v, id, bv, bi)) {
        bv = v;
        bi = id;
      }
    }
    df_wg_best(&bv, &bi, rv, ri);
    if (lid == 0) {
      PV[(row * DF_TK_WG + w) * DF_TOPK + k] = bv;
      PI[(row * DF_TK_WG + w) * DF_TOPK + k] = bi;
    }
    pv = bv;
    pi = bi;
  }
}

// Stage 2: grid rows; the 512 stage-1 picks of a row to its top 16, TV and TI [rows, 16].
KERNEL(256) void fn_df2_topk16_stage2(global const float *PV, global const int *PI, global float *TV, global int *TI) {
  local float rv[16];
  local int ri[16];
  const int row = get_group_id(0);
  const int lid = get_local_id(0);
  const float v0 = PV[row * 512 + lid], v1 = PV[row * 512 + 256 + lid];
  const int i0 = PI[row * 512 + lid], i1 = PI[row * 512 + 256 + lid];
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < DF_TOPK; k++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    if (df_beats(pv, pi, v0, i0) && df_beats(v0, i0, bv, bi)) {
      bv = v0;
      bi = i0;
    }
    if (df_beats(pv, pi, v1, i1) && df_beats(v1, i1, bv, bi)) {
      bv = v1;
      bi = i1;
    }
    df_wg_best(&bv, &bi, rv, ri);
    if (lid == 0) {
      TV[row * DF_TOPK + k] = bv;
      TI[row * DF_TOPK + k] = bi;
    }
    pv = bv;
    pi = bi;
  }
}

// The CandidateSelector walk, greedy: grid 1, 256 threads, sub-group k candidate k. Step e = 0 .. rows - 1 in order:
KERNEL(256) void fn_df2_walk(global const float *TV, global const int *TI, global const ushort *HID, global const ushort *PCB,
                             global const ushort *SCB, int anchor, int rows, int vocab, global int *OUT_ID,
                             global float *OUT_P) {
  local float sc[DF_TOPK];
  local int pred_s;
  const int lid = get_local_id(0);
  const int k = get_sub_group_id(), lane = get_sub_group_local_id();
  if (lid == 0) pred_s = anchor;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int e = 0; e < rows; e++) {
    const long pred = pred_s;
    const int cand = TI[e * DF_TOPK + k];
    const float un = TV[e * DF_TOPK + k];
    const bool valid = cand >= 0 && cand < vocab;
    float acc = 0.0f;
    if (valid) {
      for (int j = 0; j < DF_RANK / 16; j++) {
        const int r = lane + 16 * j;
        const float ph = rbf(bf(PCB[pred * DF_RANK + r]) * bf(HID[e * DF_RANK + r]));
        acc = fma(ph, bf(SCB[(long)cand * DF_RANK + r]), acc);
      }
    }
    const float dot = sub_group_reduce_add(acc);
    if (lane == 0) sc[k] = valid ? rbf(un + rbf(dot)) : -INFINITY;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
      float best = -INFINITY;
      int bk = -1;
      for (int c = 0; c < DF_TOPK; c++)
        if (sc[c] > best) {
          best = sc[c];
          bk = c;
        }
      int tok = (int)pred;
      float prob = 0.0f;
      if (bk >= 0) {
        float den = 0.0f;
        for (int c = 0; c < DF_TOPK; c++)
          if (sc[c] != -INFINITY) den += exp(sc[c] - best);
        tok = TI[e * DF_TOPK + bk];
        prob = 1.0f / den;
      }
      OUT_ID[e] = tok;
      OUT_P[e] = prob;
      pred_s = tok;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// Offset-aware top-16 stage 1: grid (32, rows) scans [0, n_cols) and emits global IDs id_offset + col.
KERNEL(256) void fn_df2_topk16_stage1_off(global const ushort *LOGITS, int n_cols, int id_offset, float mult,
                                          float softcap, global float *PV, global int *PI) {
  local float vals[DF_TK_SLICE];
  local float rv[16];
  local int ri[16];
  const int w = get_group_id(0), row = get_group_id(1);
  const int lid = get_local_id(0);
  const int per = (n_cols + DF_TK_WG - 1) / DF_TK_WG;
  const int lo = w * per;
  const int n = max(0, min(n_cols, lo + per) - lo);
  global const ushort *x = LOGITS + (long)row * n_cols + lo;
  for (int i = lid; i < n; i += 256) vals[i] = df_logit(x[i], mult, softcap);
  barrier(CLK_LOCAL_MEM_FENCE);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < DF_TOPK; k++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = lid; i < n; i += 256) {
      const float v = vals[i];
      const int id = id_offset + lo + i;
      if (df_beats(pv, pi, v, id) && df_beats(v, id, bv, bi)) {
        bv = v;
        bi = id;
      }
    }
    df_wg_best(&bv, &bi, rv, ri);
    if (lid == 0) {
      PV[(row * DF_TK_WG + w) * DF_TOPK + k] = bv;
      PI[(row * DF_TK_WG + w) * DF_TOPK + k] = bi;
    }
    pv = bv;
    pi = bi;
  }
}

// Merge n_sources (<= 16) top-16 lists [n_sources, stride_rows, 16] per row into TV, TI [rows, 16].
KERNEL(256) void fn_df2_topk16_merge(global const float *V_IN, global const int *I_IN, int n_sources, int stride_rows,
                                     global float *TV, global int *TI) {
  local float rv[16];
  local int ri[16];
  const int row = get_group_id(0);
  const int lid = get_local_id(0);
  const int n_items = n_sources * DF_TOPK;
  float v0 = -INFINITY;
  int i0 = INT_MAX;
  if (lid < n_items) {
    const int src = lid / DF_TOPK;
    const int c = lid % DF_TOPK;
    const long idx = ((long)src * stride_rows + row) * DF_TOPK + c;
    v0 = V_IN[idx];
    i0 = I_IN[idx];
  }
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < DF_TOPK; k++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    if (df_beats(pv, pi, v0, i0) && df_beats(v0, i0, bv, bi)) {
      bv = v0;
      bi = i0;
    }
    df_wg_best(&bv, &bi, rv, ri);
    if (lid == 0) {
      TV[row * DF_TOPK + k] = bv;
      TI[row * DF_TOPK + k] = bi;
    }
    pv = bv;
    pi = bi;
  }
}
