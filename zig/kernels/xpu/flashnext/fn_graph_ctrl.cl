// Device-position BF16 QSA pool, scores, and select for Level Zero recorded replay (bit-exact with fn_mixers.cl).

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }

static inline float wg_sum(float v, local float *red, int nsg) {
  const float s = sub_group_reduce_add(v);
  const int sg = get_sub_group_id();
  if (get_sub_group_local_id() == 0) red[sg] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < nsg; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

static inline int partner_dim(int d, int half_d) {
  return d < half_d ? d + half_d : (d < 2 * half_d ? d - half_d : d);
}

static inline float apply_rope(float xn, float xpn, int d, int half_d, int pos, global const float *inv) {
  if (d >= 2 * half_d) return xn;
  const int i = d < half_d ? d : d - half_d;
  const float ang = (float)pos * inv[i];
  const float c = cos(ang), s = sin(ang);
  return d < half_d ? (xn * c - xpn * s) : (xpn * s + xn * c);
}

// Exact copy of fn_qsa_pool reading pos0 from DPOS[0]. Grid: ((R + 3) / 4 + 1), WG = 128.
KERNEL(128) void fn_qsa_pool_dpos(global const ushort *IKC, global ushort *POOLED, global const int *DPOS,
                                  global const float *W, global const float *INV, float eps, int R) {
  local float red[8];
  local float xs[128];
  const int DI = 128, HALF = 32, RATIO = 4;
  const int pos0 = DPOS[0];
  const int b = pos0 / RATIO + get_group_id(0), d = get_local_id(0);
  if (RATIO * b + RATIO > pos0 + R) return;
  const long first = (long)RATIO * b;
  float acc = bf(IKC[first * DI + d]);
  for (int k = 1; k < RATIO; k++) acc += bf(IKC[(first + k) * DI + d]);
  const float x = rbf(acc * 0.25f);
  xs[d] = x;
  const float tot = wg_sum(x * x, red, 8);
  const float rinv = rsqrt(tot / (float)DI + eps);
  barrier(CLK_LOCAL_MEM_FENCE);
  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * W[d]);
  const float xpn = rbf((xs[p] * rinv) * W[p]);
  POOLED[(long)b * DI + d] = to_bf(apply_rope(xn, xpn, d, HALF, RATIO * b, INV));
}

// Exact copy of fn_qsa_scores reading pos0 from DPOS[0]. Grid: ((R + 15) / 16, bucket_cols), WG = 256.
KERNEL(256) void fn_qsa_scores_dpos(global const ushort *IQ, global const ushort *POOLED, global const int *DPOS,
                                    global float *SC, int NB, int R) {
  local ushort qs[16][512];
  const int r0 = (int)get_group_id(0) * 16, j = (int)get_group_id(1), lid = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  if (r0 >= R) return;
  const int pos0 = DPOS[0];
  const int m_rows = min(16, R - r0);
  const int complete_max = (pos0 + r0 + m_rows) / 4;
  if (complete_max <= 512 || j * 64 >= complete_max) return;
  for (int e = lid; e < m_rows * 512; e += 256) qs[e >> 9][e & 511] = IQ[(long)r0 * 512 + e];
  barrier(CLK_LOCAL_MEM_FENCE);
  const float scale = sqrt(128.0f);
  for (int bs = 0; bs < 4; bs++) {
    const int b = j * 64 + bs * 16 + sg;
    if (b >= complete_max) break;
    ushort8 kb = vload8(0, POOLED + (long)b * 128 + lane * 8);
    float k8[8];
    for (int i = 0; i < 8; i++) k8[i] = bf(kb[i]);
    for (int rr = 0; rr < m_rows; rr++) {
      const int r = r0 + rr;
      const int complete_r = (pos0 + r + 1) / 4;
      if (complete_r <= 512 || b >= complete_r) continue;
      float total = 0.0f;
      for (int h = 0; h < 4; h++) {
        float part = 0.0f;
        for (int i = 0; i < 8; i++) part = fma(k8[i], bf(qs[rr][h * 128 + lane * 8 + i]), part);
        total += fmax(sub_group_reduce_add(part), 0.0f);
      }
      if (lane == 0) SC[(long)r * NB + b] = total / scale;
    }
  }
}

static inline uint qsa_order_key(float v) {
  const uint bits = as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exact copy of fn_qsa_select reading pos0 from DPOS[0]. Grid: (R), WG = 256.
KERNEL(256) void fn_qsa_select_dpos(global const float *SC, global const int *DPOS, global int *IDS,
                                    global int *NKR, global int *SPR, int NB) {
  local int hist[256];
  local uint cut_s;
  local int need_s;
  local int scan_gt[256], scan_eq[256], high_s;
  const int r = get_group_id(0), t = get_local_id(0);
  const int IDW = 2052, TOP = 512, RATIO = 4;
  const int end = DPOS[0] + r + 1;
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
  if (t < RATIO) {
    const int tail = RATIO * complete + t;
    if (tail < end) out[TOP * RATIO + t] = tail;
  }
  if (t == 0) {
    NKR[r] = TOP * RATIO + (end - RATIO * complete);
    SPR[r] = 1;
  }
}
