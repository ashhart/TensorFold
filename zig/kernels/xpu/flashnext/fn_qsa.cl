// 6. Sparse Block-Indexed Attention (QSA: 512 blocks of 4 keys + tail)

static inline int partner_dim(int d, int half_d) {
  return d < half_d ? d + half_d : (d < 2 * half_d ? d - half_d : d);
}

static inline float apply_rope(float xn, float xpn, int d, int half_d, int pos, global const float *inv) {
  if (d >= 2 * half_d) return xn;
  const int i = d < half_d ? d : d - half_d;
  const float ang = (float)pos * inv[i];
#ifdef FN_QWEN4_TFQ_ULTRA
  const float c = native_cos(ang), s = native_sin(ang);
#else
  const float c = cos(ang), s = sin(ang);
#endif
  return d < half_d ? (xn * c - xpn * s) : (xpn * s + xn * c);
}

// Grid: (R, NQ + NKV + 5), WG = 256. (NI = 4, IHD = 128, HD = 256, HALF = 32; head NQ+NKV+4 writes IKC).
KERNEL(256) void fn_attn_prep(global const ushort *P, int pos0, global const float *QW, global const float *KW,
                              global const float *IW, global const float *INV, global ushort *Q,
                              global ushort *KC, global ushort *VC, global ushort *IQ, global ushort *IKC,
                              float eps, int PW, int NQ, int NKV) {
  local float red[FN_RED(16)];
  const int r = get_group_id(0), head = get_group_id(1), d = get_local_id(0);
  const int NI = 4, IHD = 128, HD = 256, HALF = 32;
  const int pos = pos0 + r;
  const long row = (long)r * PW;
  if (head >= NQ + NKV + NI) {
    if (d < IHD) IKC[(long)pos * IHD + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
    return;
  }
  const bool index = head >= NQ + NKV;
  const int width = index ? IHD : HD;
  const bool live = d < width;
  const long src = row + (head < NQ ? head * 2 * HD
                                    : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                       : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
  global const float *w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
  const float x = live ? bf(P[src + d]) : 0.0f;
  const float tot = wg_sum(x * x, red, 16);
#ifdef FN_QWEN4_TFQ_ULTRA
  const float rinv = native_rsqrt(tot / (float)width + eps);
#else
  const float rinv = rsqrt(tot / (float)width + eps);
#endif
  if (!live) return;
  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * w[d]);
  const float xpn = rbf((bf(P[src + p]) * rinv) * w[p]);
  const ushort out = to_bf(apply_rope(xn, xpn, d, HALF, pos, INV));
  if (head < NQ) {
    Q[((long)r * NQ + head) * HD + d] = out;
  } else if (!index) {
    const long at = ((long)pos * NKV + (head - NQ)) * HD;
    KC[at + d] = out;
    VC[at + d] = P[row + NQ * 2 * HD + NKV * HD + (head - NQ) * HD + d];
  } else {
    IQ[((long)r * NI + (head - NQ - NKV)) * IHD + d] = out;
  }
}

// Pool completed blocks of 4 indexer keys: grid ((pos0 + R)/4 - pos0/4 + 1), WG = 128.
KERNEL(128) void fn_qsa_pool(global const ushort *IKC, global ushort *POOLED, int pos0, global const float *W,
                             global const float *INV, float eps, int R) {
  local float red[FN_RED(8)];
  local float xs[128];
  const int DI = 128, HALF = 32, RATIO = 4;
  const int b = pos0 / RATIO + get_group_id(0), d = get_local_id(0);
  if (RATIO * b + RATIO > pos0 + R) return;
  const long first = (long)RATIO * b;
  float acc = bf(IKC[first * DI + d]);
  for (int k = 1; k < RATIO; k++) acc += bf(IKC[(first + k) * DI + d]);
  const float x = rbf(acc * 0.25f);
  xs[d] = x;
  const float tot = wg_sum(x * x, red, 8);
#ifdef FN_QWEN4_TFQ_ULTRA
  const float rinv = native_rsqrt(tot / (float)DI + eps);
#else
  const float rinv = rsqrt(tot / (float)DI + eps);
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * W[d]);
  const float xpn = rbf((xs[p] * rinv) * W[p]);
  POOLED[(long)b * DI + d] = to_bf(apply_rope(xn, xpn, d, HALF, RATIO * b, INV));
}

// Score blocks past TOP=512: grid ((R + 15) / 16, (complete_max + 63) / 64), WG=256 (64 blocks x 16 queries).
KERNEL(256) void fn_qsa_scores(global const ushort *IQ, global const ushort *POOLED, int pos0, global float *SC,
                               int NB, int R) {
  local ushort qs[16][512];
  const int r0 = (int)get_group_id(0) * 16, j = (int)get_group_id(1), lid = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (r0 >= R) return;
  const int m_rows = min(16, R - r0);
  const int complete_max = (pos0 + r0 + m_rows) / 4;
  if (complete_max <= 512 || j * 64 >= complete_max) return;
  for (int e = lid; e < m_rows * 512; e += 256) qs[e >> 9][e & 511] = IQ[(long)r0 * 512 + e];
  barrier(CLK_LOCAL_MEM_FENCE);
  const float scale = sqrt(128.0f);
  for (int bs = 0; bs < 4; bs++) {
    const int b = j * 64 + bs * 16 + sg;
    if (b >= complete_max) break;
#ifdef FN_QWEN4_TFQ_ULTRA
    const uint first = lane * 4;
    float4 key_lo = as_float4(convert_uint4(vload4(0, POOLED + (long)b * 128 + first)) << 16);
    float4 key_hi = as_float4(convert_uint4(vload4(0, POOLED + (long)b * 128 + first + 64)) << 16);
#else
    ushort8 kb = vload8(0, POOLED + (long)b * 128 + lane * 8);
    float k8[8];
    for (int i = 0; i < 8; i++) k8[i] = bf(kb[i]);
#endif
    for (int rr = 0; rr < m_rows; rr++) {
      const int r = r0 + rr;
      const int complete_r = (pos0 + r + 1) / 4;
      if (complete_r <= 512 || b >= complete_r) continue;
      float total = 0.0f;
      for (int h = 0; h < 4; h++) {
#ifdef FN_QWEN4_TFQ_ULTRA
        float lo = 0.0f, hi = 0.0f;
        for (int i = 0; i < 4; ++i) {
          const int col = h * 128 + first + i;
          lo = fma(bf(qs[rr][col]), key_lo[i], lo);
          hi = fma(bf(qs[rr][col + 64]), key_hi[i], hi);
        }
        total += fmax(ultra_sum32(lo, hi), 0.0f);
#else
        float part = 0.0f;
        for (int i = 0; i < 8; i++) part = fma(k8[i], bf(qs[rr][h * 128 + lane * 8 + i]), part);
        total += fmax(sub_group_reduce_add(part), 0.0f);
#endif
      }
      if (lane == 0) SC[(long)r * NB + b] = total / scale;
    }
  }
}

static inline uint qsa_order_key(float v) {
  const uint bits = as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Select top-512 blocks of 4 keys + tail: grid (R), WG = 256.
KERNEL(256) void fn_qsa_select(global const float *SC, int pos0, global int *IDS, global int *NKR, global int *SPR,
                               int NB) {
  local int hist[256];
  local uint cut_s;
  local int need_s;
  local int scan_gt[256], scan_eq[256], high_s;
  const int r = get_group_id(0), t = get_local_id(0);
  const int IDW = 2052, TOP = 512, RATIO = 4;
  const int end = pos0 + r + 1;
  const int complete = end / RATIO;
  if (complete <= TOP) {
    if (t == 0) {
      NKR[r] = end;
      SPR[r] = 0;
    }
    return;
  }
  global const float *row = SC + (long)r * NB;
  global int *out = IDS + (long)r * IDW;
  uint cut = 0;
  int need = TOP;
  for (int p = 0; p < 4; p++) {
    const int shift = 24 - 8 * p;
    hist[t] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = t; b < complete; b += 256) {
      const uint k = qsa_order_key(row[b]);
      if (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8))) {
        atomic_inc(&hist[(k >> shift) & 0xFFu]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t == 0) {
      int s = 0, best = 0, rest = need;
      bool found = false;
      for (int d = 255; d >= 1; d--) {
        if (!found && s + hist[d] >= need) {
          best = d;
          rest = need - s;
          found = true;
          break;
        }
        s += hist[d];
      }
      if (!found) {
        best = 0;
        rest = need - s;
      }
      cut_s = cut | ((uint)best << shift);
      need_s = rest;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    cut = cut_s;
    need = need_s;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  // Contiguous slice per thread to preserve block order for ties!
  const int per = (complete + 255) / 256;
  const int lo = t * per, hi = min(complete, lo + per);
  int gt = 0, eq = 0;
  for (int b = lo; b < hi; b++) {
    const uint k = qsa_order_key(row[b]);
    if (k > cut) gt++;
    else if (k == cut) eq++;
  }
  scan_gt[t] = gt;
  scan_eq[t] = eq;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0) {
    int sg_acc = 0, sq_acc = 0;
    for (int i = 0; i < 256; i++) {
      const int g0 = scan_gt[i], e0 = scan_eq[i];
      scan_gt[i] = sg_acc;
      scan_eq[i] = sq_acc;
      sg_acc += g0;
      sq_acc += e0;
    }
    high_s = sg_acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int high = high_s, rem_need = TOP - high;
#ifdef FN_QWEN4_TFQ_ULTRA
  // Keep cache order and fill the cutoff with the earliest tied blocks.
  int seen_equal = scan_eq[t];
  int write_at = scan_gt[t] + min(seen_equal, rem_need);
  for (int b = lo; b < hi; ++b) {
    const uint key = qsa_order_key(row[b]);
    if (key > cut || (key == cut && seen_equal++ < rem_need)) {
      for (int j = 0; j < RATIO; ++j) out[write_at * RATIO + j] = b * RATIO + j;
      ++write_at;
    }
  }
#else
  int at_gt = scan_gt[t], at_eq = scan_eq[t];
  for (int b = lo; b < hi; b++) {
    const uint k = qsa_order_key(row[b]);
    if (k > cut) {
      for (int j = 0; j < RATIO; j++) out[at_gt * RATIO + j] = b * RATIO + j;
      at_gt++;
    } else if (k == cut && at_eq < rem_need) {
      for (int j = 0; j < RATIO; j++) out[(high + at_eq) * RATIO + j] = b * RATIO + j;
      at_eq++;
    }
  }
#endif
  if (t < RATIO) {
    const int tail = RATIO * complete + t;
    if (tail < end) out[TOP * RATIO + t] = tail;
  }
  if (t == 0) {
    NKR[r] = TOP * RATIO + (end - RATIO * complete);
    SPR[r] = 1;
  }
}

#ifdef FN_QWEN4_TFQ_ULTRA
// Each SIMD16 subgroup evaluates a logical 32-lane dot within one of 16 key partitions.
KERNEL(128) void fn_attn_sparse(global const ushort *Q, global const ushort *KC, global const ushort *VC,
                                global const int *IDS, global const int *NKR, global const int *SPR,
                                global float *PM, global float *PL, global float *PO, int NS, int NQ, int NKV) {
  const uint part = get_group_id(0), head = get_group_id(1), row = get_group_id(2);
  const uint group = get_sub_group_id(), lane = get_sub_group_local_id(), tid = get_local_id(0);
  const uint count = NKR[row], begin = part * count / NS, end = (part + 1) * count / NS;
  const uint qbase = (row * NQ + head) * 256, kvhead = head / (NQ / NKV);
  float query[16], value[16] = {0};
  for (uint i = 0; i < 16; ++i) {
    uint c = lane * 8 + (i & 7) + (i / 8) * 128;
    query[i] = bf(Q[qbase + c]) * 0.0625f;
  }
  float high = -INFINITY, total = 0.0f;
  for (uint j = begin + group; j < end; j += 8) {
    uint key = SPR[row] ? IDS[row * 2052 + j] : j;
    uint base = (key * NKV + kvhead) * 256 + lane * 8;
    float lo = 0.0f, hi = 0.0f;
    for (uint i = 0; i < 8; ++i) {
      lo = fma(query[i], bf(KC[base + i]), lo);
      hi = fma(query[i + 8], bf(KC[base + 128 + i]), hi);
    }
    float score = ultra_sum32(lo, hi), next = fmax(high, score);
    float old = ultra_exp(high - next), weight = ultra_exp(score - next);
    total = fma(total, old, weight);
    for (uint i = 0; i < 16; ++i) {
      uint off = (i & 7) + (i / 8) * 128;
      value[i] = fma(weight, bf(VC[base + off]), value[i] * old);
    }
    high = next;
  }
  local float maxima[8], totals[8], tile[8][256];
  if (lane == 0) { maxima[group] = high; totals[group] = total; }
  barrier(CLK_LOCAL_MEM_FENCE);
  float top = -INFINITY;
  for (uint g = 0; g < 8; ++g) top = fmax(top, maxima[g]);
  float weight = high == -INFINITY ? 0.0f : ultra_exp(high - top);
  for (uint i = 0; i < 16; ++i) tile[group][lane * 8 + (i & 7) + (i / 8) * 128] = value[i] * weight;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint at = (row * NQ + head) * NS + part;
  for (uint col = tid; col < 256; col += 128) {
    float sum = 0.0f;
    for (uint g = 0; g < 8; ++g) sum += tile[g][col];
    PO[at * 256 + col] = sum;
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (uint g = 0; g < 8; ++g) if (maxima[g] != -INFINITY) sum += totals[g] * ultra_exp(maxima[g] - top);
    PM[at] = top;
    PL[at] = sum;
  }
}

KERNEL(16) void fn_attn_merge(global const float *PM, global const float *PL, global const float *PO,
                              global const int *NKR, global ushort *AO, int NS, int NQ) {
  const uint head = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();
  const uint base = (row * NQ + head) * NS;
  float top = -INFINITY, num[16] = {0}, den = 0.0f;
  for (int i = 0; i < NS; ++i) top = fmax(top, PM[base + i]);
  for (int i = 0; i < NS; ++i) {
    float m = PM[base + i], w = m == -INFINITY ? 0.0f : ultra_exp(m - top);
    den = fma(PL[base + i], w, den);
    for (uint j = 0; j < 16; ++j) num[j] = fma(PO[(base + i) * 256 + j * 16 + lane], w, num[j]);
  }
  for (uint j = 0; j < 16; ++j) AO[(row * NQ + head) * 256 + j * 16 + lane] = to_bf(num[j] * native_recip(den));
}
#else
// Sparse/dense attention over key slices of SPLIT=32 keys (at most 65 slices since NKR <= 2051!). One subgroup (16
KERNEL(16) void fn_attn_sparse(global const ushort *Q, global const ushort *KC, global const ushort *VC,
                               global const int *IDS, global const int *NKR, global const int *SPR,
                               global float *PM, global float *PL, global float *PO,
                               int NS, int NQ, int NKV) {
  const int sp = get_group_id(0), qh = get_group_id(1), r = get_group_id(2), lane = get_sub_group_local_id();
  const int GQA = NQ / NKV, hk = qh / GQA;
  const int nkeys = NKR[r], sparse = SPR[r];
  const int j0 = sp * 32, j1 = min(j0 + 32, nkeys);
  const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
  float q[16], o[16];
  for (int i = 0; i < 16; i++) {
    q[i] = bf(Q[((long)r * NQ + qh) * 256 + i * 16 + lane]);
    o[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  for (int j = j0; j < j1; j++) {
    const long key = sparse ? (long)IDS[(long)r * 2052 + j] : (long)j;
    const long kbase = (key * NKV + hk) * 256;
    float d = 0.0f;
    for (int i = 0; i < 16; i++) d += q[i] * bf(KC[kbase + i * 16 + lane]);
    const float sc = sub_group_reduce_add(d) * scale;
    const float mn = fmax(m, sc);
    const float al = (m == -INFINITY) ? 0.0f : exp(m - mn);
    const float p = exp(sc - mn);
    l = l * al + p;
    for (int i = 0; i < 16; i++) o[i] = o[i] * al + p * bf(VC[kbase + i * 16 + lane]);
    m = mn;
  }
  const long base = ((long)r * NQ + qh) * NS + sp;
  if (lane == 0) {
    PM[base] = m;
    PL[base] = l;
  }
  for (int i = 0; i < 16; i++) PO[base * 256 + i * 16 + lane] = o[i];
}

// Merge key slices in ascending order: Grid: (NQ, R), WG = 16.
KERNEL(16) void fn_attn_merge(global const float *PM, global const float *PL, global const float *PO,
                              global const int *NKR, global ushort *AO, int NS, int NQ) {
  const int qh = get_group_id(0), r = get_group_id(1), lane = get_sub_group_local_id();
  const int used = (NKR[r] + 31) / 32;
  const long base = ((long)r * NQ + qh) * NS;
  float m = -INFINITY;
  for (int s = 0; s < used; s++) m = fmax(m, PM[base + s]);
  float l = 0.0f, o[16];
  for (int i = 0; i < 16; i++) o[i] = 0.0f;
  for (int s = 0; s < used; s++) {
    const float pm = PM[base + s];
    if (pm == -INFINITY) continue;
    const float w = exp(pm - m);
    l += PL[base + s] * w;
    for (int i = 0; i < 16; i++) o[i] += PO[(base + s) * 256 + i * 16 + lane] * w;
  }
  const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
  for (int i = 0; i < 16; i++) AO[((long)r * NQ + qh) * 256 + i * 16 + lane] = to_bf(rbf(o[i] * inv));
}

#endif

// Attention sigmoid gate: OUT[r, qh*256 + d] = bf16(AO / (1 + e^-gate)). Grid: (R, NQ), WG = 256.
KERNEL(256) void fn_attn_gate(global const ushort *AO, global const ushort *P, global ushort *OUT, int PW, int NQ) {
  const int r = get_group_id(0), h = get_group_id(1), d = get_local_id(0);
  const float o = bf(AO[((long)r * NQ + h) * 256 + d]);
  const float g = bf(P[(long)r * PW + h * 512 + 256 + d]);
#ifdef FN_QWEN4_TFQ_ULTRA
  OUT[(long)r * (NQ * 256) + h * 256 + d] = to_bf(o * bsig(g));
#else
  OUT[(long)r * (NQ * 256) + h * 256 + d] = to_bf(o * tf_sigmoid(g));
#endif
}
