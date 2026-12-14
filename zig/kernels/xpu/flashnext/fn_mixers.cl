// Qwen3.8 Flash Next Layer 1 PLE and Gated DeltaNet kernels.

// The Engram gate and its convolution consume the same normalized BF16 values.
static inline float ple_rinv(float ss, float width, float eps) {
#ifdef FN_QWEN4_TFQ_ULTRA
  return native_rsqrt(ss / width + eps);
#else
  return 1.0f / sqrt(ss / width + eps);
#endif
}

// Grid: (R), WG = 512 (32 subgroups).
KERNEL(512) void fn_ple_gate(global const ushort *KEYS, global const ushort *VALS, global const ushort *H,
                             global const float *NK, global const float *NQ, global ushort *GATED,
                             global float *PSS, float eps) {
  local float red[FN_RED(32)];
  const int r = get_group_id(0), lid = get_local_id(0);
  const int D = FN_HIDDEN, S = 4;
  const float fd = (float)D;
  for (int s = 0; s < S; s++) {
    const long row = (long)r * (S * D) + (long)s * D;
    float kss = 0.0f, qss = 0.0f;
    for (int d = lid; d < D; d += 512) {
      const float kv = bf(KEYS[row + d]), hv = bf(H[row + d]);
      kss = fma(kv, kv, kss);
      qss = fma(hv, hv, qss);
    }
    kss = wg_sum(kss, red, 32);
    qss = wg_sum(qss, red, 32);
#ifdef FN_QWEN4_TFQ_ULTRA
    const float krinv = ple_rinv(kss, fd, eps);
    const float qrinv = ple_rinv(qss, fd, eps);
#else
    const float krinv = rsqrt(kss / fd + eps);
    const float qrinv = rsqrt(qss / fd + eps);
#endif
    float dot = 0.0f;
    for (int d = lid; d < D; d += 512) {
      const float kn = rbf((bf(KEYS[row + d]) * krinv) * NK[s * D + d]);
      const float qn = rbf((bf(H[row + d]) * qrinv) * NQ[s * D + d]);
      dot += rbf(kn * qn);
    }
    dot = wg_sum(dot, red, 32);
#ifdef FN_QWEN4_TFQ_ULTRA
    volatile float root = native_sqrt(fd);
    float gate = rbf(rbf(dot) * native_recip(root));
    const float mag = native_sqrt(fmax(fabs(gate), 1e-6f));
#else
    float gate = rbf(dot / sqrt(fd));
    const float mag = sqrt(fmax(fabs(gate), 1e-6f));
#endif
    gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
    const float sg = bsig(gate);
    float gss = 0.0f;
    for (int d = lid; d < D; d += 512) {
      const float gv = rbf(sg * bf(VALS[(long)r * D + d]));
      GATED[row + d] = to_bf(gv);
      gss = fma(gv, gv, gss);
    }
    gss = wg_sum(gss, red, 32);
    if (lid == 0) PSS[(long)r * S + s] = gss;
  }
}

// Grid: (R, 20), WG = 512 (20 * 512 = 10240 = WIDE). TAPS = 4, DIL = 3, nt = 9.
KERNEL(512) void fn_ple_conv(global const ushort *GATED, global const float *PSS, global const float *NC,
                             global const ushort *TAIL, global const ushort *CW, global ushort *H,
                             global ushort *NROW, float eps) {
  const int r = get_group_id(0), e = get_group_id(1) * 512 + get_local_id(0);
  const int D = FN_HIDDEN, S = 4, w = FN_WIDE, TAPS = 4, DIL = 3, nt = 9;
  if (e >= w) return;
  const int s = e / D;
  const float fd = (float)D;
  float acc = 0.0f;
  for (int t = 0; t < TAPS; t++) {
    const int at = r + t * DIL;
    float xv;
    if (at < nt) {
      xv = bf(TAIL[(long)at * w + e]);
    } else {
      const int rr = at - nt;
      const float rinv = ple_rinv(PSS[rr * S + s], fd, eps);
      xv = rbf((bf(GATED[(long)rr * w + e]) * rinv) * NC[e]);
    }
    acc = fma(bf(CW[(long)e * TAPS + t]), xv, acc);
  }
  const float act = bsilu(rbf(acc));
  const float g = bf(GATED[(long)r * w + e]);
  const float ple = rbf(g + act);
  const long at = (long)r * w + e;
  H[at] = to_bf(bf(H[at]) + ple);
  const float rinv = ple_rinv(PSS[r * S + s], fd, eps);
  NROW[at] = to_bf((g * rinv) * NC[e]);
}

// Shift history window [taps, C] bf16 past `n` rows of stride `stride` (taps <= 16). Grid: ((C + 255) / 256).
KERNEL(256) void fn_shift_window(global ushort *WIN, global const ushort *ROWS, long stride, int n, int taps, int C) {
  const int ch = get_global_id(0);
  if (ch >= C) return;
  ushort next[16];
  for (int j = 0; j < taps; j++) {
    const int src = j + n;
    next[j] = src < taps ? WIN[(long)src * C + ch] : ROWS[(long)(src - taps) * stride + ch];
  }
  for (int j = 0; j < taps; j++) WIN[(long)j * C + ch] = next[j];
}

// 5. Gated DeltaNet (Parameterized by rank's NK, NV: full 16/48, TP=2 8/24, TP=4 4/12)

static inline float gdn_conv_act(global const ushort *P, global const ushort *cs, global const ushort *cw,
                                 int r, int c, int C, int PW) {
  float acc = 0.0f;
  for (int tap = 0; tap < 4; tap++) {
    const int at = r + tap;
    const float x = at < 3 ? bf(cs[(long)at * C + c]) : bf(P[(long)(at - 3) * PW + c]);
    acc += bf(cw[(long)c * 4 + tap]) * x;
  }
#ifdef FN_QWEN4_TFQ_ULTRA
  return bsilu(rbf(acc));
#else
  return rbf(acc * tf_sigmoid(acc));
#endif
}

#ifdef FN_QWEN4_TFQ_ULTRA
// One SIMD16 lane owns the corresponding low and high lanes of the 32-wide reference.
static inline float ultra_sum32(float lo, float hi) {
  float v = lo + hi;
  for (uint step=8; step; step>>=1) v += intel_sub_group_shuffle(v, (get_sub_group_local_id()+step) & 15);
  return intel_sub_group_shuffle(v, 0);
}
static inline int ultra_gdn_col(int lane, int i) { return (lane + (i/4)*16)*4 + i%4; }
#endif

// Grid: (R, NK + NV), WG = 256.
KERNEL(256) void fn_gdn_front(global const ushort *P, global const ushort *cs, global const ushort *cw,
                              global const float *a_log, global const float *dt_bias,
                              global float *qn, global float *kn, global float *v, global float *gb,
                              int NK, int NV) {
  local float x[2][128];
  local float red[FN_RED(8)];
  const int r = get_group_id(0), u = get_group_id(1), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  if (u < NK) {
    const int hk = u;
    x[t / 128][t % 128] = gdn_conv_act(P, cs, cw, r, t < 128 ? hk * 128 + t : NK * 128 + hk * 128 + (t - 128), C, PW);
    barrier(CLK_LOCAL_MEM_FENCE);
    // Subgroup 0 norms q (128 floats, 8 per lane), subgroup 1 norms k (128 floats, 8 per lane).
    if (sg < 2) {
      float v8[8], ss = 0.0f;
#ifdef FN_QWEN4_TFQ_ULTRA
      float subtotal[2] = {0.0f, 0.0f};
      for (int i=0; i<8; ++i) {
        v8[i] = x[sg][ultra_gdn_col(lane,i)];
        subtotal[i/4] += v8[i]*v8[i];
      }
      ss = ultra_sum32(subtotal[0],subtotal[1]);
      float inv = native_rsqrt(ss + 1e-6f);
      if (sg == 0) inv *= 1.0f/sqrt(128.0f);
      global float *dst = (sg == 0) ? (qn + ((long)r*NK+hk)*128) : (kn + ((long)r*NK+hk)*128);
      for (int i=0;i<8;++i) dst[ultra_gdn_col(lane,i)] = v8[i]*inv;
#else
      for (int i = 0; i < 8; i++) {
        v8[i] = x[sg][lane * 8 + i];
        ss += v8[i] * v8[i];
      }
      ss = sub_group_reduce_add(ss);
      float inv = rsqrt(ss + 1e-6f);
      if (sg == 0) inv *= rsqrt(128.0f);
      global float *dst = (sg == 0) ? (qn + ((long)r * NK + hk) * 128) : (kn + ((long)r * NK + hk) * 128);
      for (int i = 0; i < 8; i++) dst[lane * 8 + i] = v8[i] * inv;
#endif
    }
    (void)red;
  } else {
    const int hv = u - NK;
    if (t < 128) {
      v[((long)r * NV + hv) * 128 + t] = gdn_conv_act(P, cs, cw, r, 2 * NK * 128 + hv * 128 + t, C, PW);
    } else if (t == 128) {
      const float b = bf(P[(long)r * PW + C + NV * 128 + hv]);
      const float a = bf(P[(long)r * PW + C + NV * 128 + NV + hv]);
#ifdef FN_QWEN4_TFQ_ULTRA
      gb[((long)r * NV + hv) * 2] = ultra_decay(a_log[hv], a + dt_bias[hv]);
#else
      gb[((long)r * NV + hv) * 2] = exp(-exp(a_log[hv]) * softplus_f(a + dt_bias[hv]));
#endif
      gb[((long)r * NV + hv) * 2 + 1] = rbf(tf_sigmoid(b));
    }
  }
}

// Recurrence over `rows` tokens: 1 subgroup (16 lanes) per (8 V-rows, V-head), 8 K-cols/lane. Grid: (16, NV).
#ifdef FN_QWEN4_TFQ_ULTRA
KERNEL(16) void fn_gdn_rows(global const float *qn, global const float *kn, global const float *v,
                            global const float *gb, global const float *state_in, global float *state_out,
                            int rows, global float *ys_out, int NK, int NV) {
  const int vb = get_group_id(0), hv = get_group_id(1), lane = get_sub_group_local_id();
  const int hk = hv / (NV / NK), v0 = vb * 8;
  const long sbase = (long)hv * (128 * 128);
  int col[8];
  for (int i=0;i<8;++i) {
#ifdef FN_QWEN4_TFQ_ULTRA
    col[i]=ultra_gdn_col(lane,i);
#else
    col[i]=i*16+lane;
#endif
  }
  float s[8][8];
  for (int j = 0; j < 8; j++)
    for (int i = 0; i < 8; i++)
      s[j][i] = state_in[sbase + (long)(v0 + j) * 128 + col[i]];

  for (int r = 0; r < rows; r++) {
    float q8[8], k8[8];
    for (int i = 0; i < 8; i++) {
      q8[i] = qn[((long)r * NK + hk) * 128 + col[i]];
      k8[i] = kn[((long)r * NK + hk) * 128 + col[i]];
    }
    const float g = gb[((long)r * NV + hv) * 2 + 0];
    const float beta = gb[((long)r * NV + hv) * 2 + 1];
    for (int j = 0; j < 8; j++) {
      float kv = 0.0f;
#ifdef FN_QWEN4_TFQ_ULTRA
      float kv_hi = 0.0f;
#endif
      for (int i = 0; i < 8; i++) {
        s[j][i] *= g;
#ifdef FN_QWEN4_TFQ_ULTRA
        if (i>=4) kv_hi += s[j][i] * k8[i]; else
#endif
        kv += s[j][i] * k8[i];
      }
#ifdef FN_QWEN4_TFQ_ULTRA
      kv = ultra_sum32(kv,kv_hi);
#else
      kv = sub_group_reduce_add(kv);
#endif
      const float delta = (v[((long)r * NV + hv) * 128 + v0 + j] - kv) * beta;
      float o = 0.0f;
#ifdef FN_QWEN4_TFQ_ULTRA
      float o_hi = 0.0f;
#endif
      for (int i = 0; i < 8; i++) {
        s[j][i] += k8[i] * delta;
#ifdef FN_QWEN4_TFQ_ULTRA
        if (i>=4) o_hi += s[j][i] * q8[i]; else
#endif
        o += s[j][i] * q8[i];
      }
#ifdef FN_QWEN4_TFQ_ULTRA
      o = rbf(ultra_sum32(o,o_hi));
#else
      o = rbf(sub_group_reduce_add(o));
#endif
      if (lane == 0) ys_out[((long)r * NV + hv) * 128 + v0 + j] = o;
    }
  }
  for (int j = 0; j < 8; j++)
    for (int i = 0; i < 8; i++)
      state_out[sbase + (long)(v0 + j) * 128 + col[i]] = s[j][i];
}
#else
// One subgroup owns TILE independent value channels and preserves their recurrent update order.
#define GDN_ROWS(NAME, TILE) \
KERNEL(16) void NAME(global const float *qn, global const float *kn, global const float *v, \
                            global const float *gb, global const float *state_in, global float *state_out, \
                            int rows, global float *ys_out, int NK, int NV) { \
  const int vb = get_group_id(0), hv = get_group_id(1), lane = get_sub_group_local_id(); \
  const int hk = hv / (NV / NK), v0 = vb * TILE; \
  const long sbase = (long)hv * (128 * 128); \
  float s[TILE][8]; \
  for (int j = 0; j < TILE; j++) \
    for (int i = 0; i < 8; i++) \
      s[j][i] = state_in[sbase + (long)(v0 + j) * 128 + i * 16 + lane]; \
 \
  for (int r = 0; r < rows; r++) { \
    float q8[8], k8[8]; \
    for (int i = 0; i < 8; i++) { \
      q8[i] = qn[((long)r * NK + hk) * 128 + i * 16 + lane]; \
      k8[i] = kn[((long)r * NK + hk) * 128 + i * 16 + lane]; \
    } \
    const float g = gb[((long)r * NV + hv) * 2 + 0]; \
    const float beta = gb[((long)r * NV + hv) * 2 + 1]; \
    for (int j = 0; j < TILE; j++) { \
      float kv = 0.0f; \
      for (int i = 0; i < 8; i++) { \
        s[j][i] *= g; \
        kv += s[j][i] * k8[i]; \
      } \
      kv = sub_group_reduce_add(kv); \
      const float delta = (v[((long)r * NV + hv) * 128 + v0 + j] - kv) * beta; \
      float o = 0.0f; \
      for (int i = 0; i < 8; i++) { \
        s[j][i] += k8[i] * delta; \
        o += s[j][i] * q8[i]; \
      } \
      o = rbf(sub_group_reduce_add(o)); \
      if (lane == 0) ys_out[((long)r * NV + hv) * 128 + v0 + j] = o; \
    } \
  } \
  for (int j = 0; j < TILE; j++) \
    for (int i = 0; i < 8; i++) \
      state_out[sbase + (long)(v0 + j) * 128 + i * 16 + lane] = s[j][i]; \
}

GDN_ROWS(fn_gdn_rows, 8)
#ifdef FN_QWEN4_FP8
GDN_ROWS(fn_gdn_rows_prefill, 2)
#endif
#undef GDN_ROWS
#endif

// GDN output RMSNorm + sigmoid(z) gate (FlashNext output_gate_type = "sigmoid"!): Grid: (R, NV), WG = 128 (8
KERNEL(128) void fn_gdn_norm(global const float *ys_in, global const ushort *P, global const ushort *norm_w,
                             float eps, global ushort *out, int NK, int NV) {
  local float red[FN_RED(8)];
  const int r = get_group_id(0), hv = get_group_id(1), t = get_local_id(0);
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  const float y = ys_in[((long)r * NV + hv) * 128 + t];
#ifdef FN_QWEN4_TFQ_ULTRA
  float subtotal = 0.0f;
  if (t < 32) for (int i=0; i<4; ++i) {
    float v = ys_in[((long)r*NV+hv)*128 + t*4+i];
    subtotal += v*v;
  }
  const float rinv = native_rsqrt(wg_sum(subtotal, red, 8) / 128.0f + eps);
#else
  const float tot = wg_sum(y*y, red, 8);
  const float rinv = rsqrt(tot/128.0f+eps);
#endif
  const float yn = rbf(rbf(y * rinv) * bf(norm_w[t]));
  const float z = bf(P[(long)r * PW + C + hv * 128 + t]);
  const float o = rbf(yn * tf_sigmoid(z));
  out[((long)r * NV + hv) * 128 + t] = to_bf(o);
}

#ifndef FN_QWEN4_TFQ_ULTRA
static inline ushort8 gdn_conv_row8(global const ushort *P, global const ushort *cs, int ai, int c0, int C, int PW) {
  const long off = ai < 3 ? (long)ai * C : (long)(ai - 3) * PW;
  return intel_sub_group_block_read_us8((ai < 3 ? cs : P) + off + c0);
}

// Opt-in 128-GRF zero-SLM GDN prefill front (rolling 4-tap register conv window): Grid ((R+15)/16, (2*NK+NV+7)/8).
KERNEL(128) void fn_gdn_front_fast(global const ushort *P, global const ushort *cs, global const ushort *cw,
                                   global const float *a_log, global const float *dt_bias,
                                   global float *qn, global float *kn, global float *v, global float *gb,
                                   int R, int NK, int NV) {
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  const int NS = 2 * NK + NV;
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int strip = (int)get_group_id(1) * 8 + sg;
  if (strip >= NS) return;
  const int c0 = strip * 128;
  const int r0 = (int)get_group_id(0) * 16;
  const int r_end = min(R, r0 + 16);
  float w[8][4], act[8];
  for (int j = 0; j < 8; j++) {
    const int c = c0 + j * 16 + lane;
    w[j][0] = bf(cw[(long)c * 4 + 0]);
    w[j][1] = bf(cw[(long)c * 4 + 1]);
    w[j][2] = bf(cw[(long)c * 4 + 2]);
    w[j][3] = bf(cw[(long)c * 4 + 3]);
  }
  float x0[8], x1[8], x2[8], xn[8];
  for (int t = 0; t < 3; t++) {
    float *xv = t == 0 ? x0 : (t == 1 ? x1 : x2);
    const ushort8 rv = gdn_conv_row8(P, cs, r0 + t, c0, C, PW);
    for (int j = 0; j < 8; j++) xv[j] = bf(rv[j]);
  }
  if (strip < 2 * NK) {
    const int hk = strip - (strip < NK ? 0 : NK);
    const float extra = strip < NK ? rsqrt(128.0f) : 1.0f;
    global float *dst = strip < NK ? qn : kn;
    for (int r = r0; r < r_end; r++) {
      const ushort8 v3 = gdn_conv_row8(P, cs, r + 3, c0, C, PW);
      float ss = 0.0f;
      for (int j = 0; j < 8; j++) {
        const float x3 = bf(v3[j]);
        const float acc = ((w[j][0] * x0[j] + w[j][1] * x1[j]) + w[j][2] * x2[j]) + w[j][3] * x3;
        act[j] = rbf(acc * tf_sigmoid(acc));
        ss += act[j] * act[j];
        xn[j] = x3;
      }
      const float inv = rsqrt(sub_group_reduce_add(ss) + 1e-6f) * extra;
      global float *row = dst + ((long)r * NK + hk) * 128;
      for (int j = 0; j < 8; j++) row[j * 16 + lane] = act[j] * inv;
      for (int j = 0; j < 8; j++) { x0[j] = x1[j]; x1[j] = x2[j]; x2[j] = xn[j]; }
    }
  } else {
    const int hv = strip - 2 * NK;
    const float alog = a_log[hv], dtb = dt_bias[hv];
    for (int r = r0; r < r_end; r++) {
      const ushort8 v3 = gdn_conv_row8(P, cs, r + 3, c0, C, PW);
      for (int j = 0; j < 8; j++) {
        const float x3 = bf(v3[j]);
        const float acc = ((w[j][0] * x0[j] + w[j][1] * x1[j]) + w[j][2] * x2[j]) + w[j][3] * x3;
        v[((long)r * NV + hv) * 128 + j * 16 + lane] = rbf(acc * tf_sigmoid(acc));
        xn[j] = x3;
      }
      if (lane == 0) {
        const float a = bf(P[(long)r * PW + C + NV * 128 + NV + hv]);
        const float b = bf(P[(long)r * PW + C + NV * 128 + hv]);
        gb[((long)r * NV + hv) * 2 + 0] = exp(-exp(alog) * softplus_f(a + dtb));
        gb[((long)r * NV + hv) * 2 + 1] = rbf(tf_sigmoid(b));
      }
      for (int j = 0; j < 8; j++) { x0[j] = x1[j]; x1[j] = x2[j]; x2[j] = xn[j]; }
    }
  }
}

// Opt-in 128-GRF zero-SLM GDN output RMSNorm + sigmoid(z) gate: Grid ((R+31)/32, NV), WG = 128 (4 rows/SG).
KERNEL(128) void fn_gdn_norm_fast(global const float *ys_in, global const ushort *P, global const ushort *norm_w,
                                  float eps, global ushort *out, int R, int NK, int NV) {
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  const int hv = (int)get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int r_base = (int)get_group_id(0) * 32 + sg * 4;
  float nw[8];
  for (int j = 0; j < 8; j++) nw[j] = bf(norm_w[j * 16 + lane]);
  for (int dr = 0; dr < 4; dr++) {
    const int r = r_base + dr;
    if (r >= R) break;
    const long rowoff = ((long)r * NV + hv) * 128;
    const float8 y8 = as_float8(intel_sub_group_block_read8((const global uint *)(ys_in + rowoff)));
    float ss = 0.0f;
    for (int j = 0; j < 8; j++) ss += y8[j] * y8[j];
    const float rinv = rsqrt(sub_group_reduce_add(ss) / 128.0f + eps);
    const ushort8 gv = intel_sub_group_block_read_us8(P + (long)r * PW + C + hv * 128);
    ushort8 ob;
    for (int j = 0; j < 8; j++) {
      const float yn = rbf(rbf(y8[j] * rinv) * nw[j]);
      ob[j] = to_bf(rbf(yn * tf_sigmoid(bf(gv[j]))));
    }
    intel_sub_group_block_write_us8(out + rowoff, ob);
  }
}
#endif
