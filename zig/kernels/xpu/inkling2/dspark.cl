// DSpark drafter of Inkling 2 Mini on Xe2: the small kernels around ink2_proj's GEMMs (bf16 tensors, fp32 sums).
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define C 2304
#define HD 128
#define VOCAB 201024
#define NVOC 200058
#define RANK 256
#define PER 9 // columns of a row a work-item of 256 holds

// Hooks the contract's planted faults replace (contract_inkling2_dspark_controls.cl); these are the product rules.
#ifndef SG_AT
#define SG_AT(i, n) (i) // the order a work-group's sub-group partials are added in
#endif
#ifndef ADD_OUT
#define ADD_OUT(x) to_bf(x) // the residual sum's bf16 rounding
#endif
#ifndef SILU_R
#define SILU_R(v) bfr(v) // the rounding of silu before it meets the up half
#endif
#ifndef ONE_MINUS
#define ONE_MINUS(g) bfr(1.0f - (g)) // the gate's complement as bf16
#endif
#ifndef BETTER
#define BETTER(v, i, bv, bi) ((v) > (bv) || ((v) == (bv) && (i) < (bi))) // a tie goes to the lowest id
#endif
#ifndef SPLIT_AT
#define SPLIT_AT(s, n) (s) // the order the attention chunks' partials are folded in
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

// A sum over the work-group: each sub-group's lanes by the hardware's reduce, then the partials in order.
static inline float blk_sum(float v, local float *sh) {
  v = sub_group_reduce_add(v);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_local_id() == 0) sh[get_sub_group_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float s = 0.0f;
  for (int i = 0; i < (int)get_num_sub_groups(); i++) s += sh[SG_AT(i, (int)get_num_sub_groups())];
  return s;
}

// out[r] = bf16(rmsnorm(sum_t alpha[t] * tap_t[r]) * w): tap t of row r at taps[(t * tstride + r) * C]; grid {rows}.
KERNEL(256) void dsp_mix(global const ushort *taps, int tstride, global const float *alpha, global const ushort *w, global ushort *out, float eps) {
  local float sh[16];
  const int r = get_group_id(0), l = get_local_id(0);
  float m[PER];
  float s = 0.0f;
  for (int i = 0; i < PER; i++) {
    const int c = l + 256 * i;
    float v = bf(taps[(long)r * C + c]) * alpha[0];
    for (int t = 1; t < 4; t++) v += bf(taps[((long)t * tstride + r) * C + c]) * alpha[t];
    m[i] = v;
    s += v * v;
  }
  s = blk_sum(s, sh);
  const float inv = rsqrt(s / C + eps);
  for (int i = 0; i < PER; i++) {
    const int c = l + 256 * i;
    out[(long)r * C + c] = to_bf(m[i] * inv * bf(w[c]));
  }
}

// Residual add and norm: add ? resid = bf16(x + resid) : resid = x; a = bf16(rmsnorm(resid) * w); grid {rows}.
KERNEL(256) void dsp_addnorm(global const ushort *x, global ushort *resid, global const ushort *w, global ushort *a, int add, float eps) {
  local float sh[16];
  const int r = get_group_id(0), l = get_local_id(0);
  float v[PER];
  float s = 0.0f;
  for (int i = 0; i < PER; i++) {
    const long at = (long)r * C + l + 256 * i;
    ushort b = x[at];
    if (add) b = ADD_OUT(bf(b) + bf(resid[at]));
    resid[at] = b;
    v[i] = bf(b);
    s += v[i] * v[i];
  }
  s = blk_sum(s, sh);
  const float inv = rsqrt(s / C + eps);
  for (int i = 0; i < PER; i++) {
    const int c = l + 256 * i;
    a[(long)r * C + c] = to_bf(v[i] * inv * bf(w[c]));
  }
}

// The block's input rows: row 0 the anchor's embed_norm row, rows 1..7 the mask embedding; grid {8}.
KERNEL(256) void dsp_embed(global const int *tok, global const ushort *table, global const ushort *nw, global const ushort *mask, global ushort *out, float eps) {
  local float sh[16];
  const int r = get_group_id(0), l = get_local_id(0);
  if (r > 0) {
    for (int c = l; c < C; c += 256) out[(long)r * C + c] = mask[c];
    return;
  }
  global const ushort *e = table + (long)tok[0] * C;
  float s = 0.0f;
  for (int c = l; c < C; c += 256) s += bf(e[c]) * bf(e[c]);
  s = blk_sum(s, sh);
  const float inv = rsqrt(s / C + eps);
  for (int c = l; c < C; c += 256) out[c] = to_bf(bf(nw[c]) * (bf(e[c]) * inv));
}

// Per-head norm and neox rope of nq query and 8 key heads, V copied, K and V stored at pos % ring; grid {rows, nq+16}.
KERNEL(64) void dsp_prep(global const ushort *qin, global const ushort *kin, global const ushort *vin, global const ushort *qw, global const ushort *kw,
                         global ushort *qout, global ushort *kc, global ushort *vc, int pos0, int ring, int nq, int keep_from, float eps) {
  local float sh[4];
  const int r = get_group_id(0), hq = get_group_id(1), t = get_local_id(0);
  const int pos = pos0 + r;
  if (hq >= nq + 8) {
    if (pos < keep_from) return;
    const int h = hq - nq - 8;
    global ushort *dst = vc + ((long)h * ring + pos % ring) * HD;
    dst[t] = vin[(long)r * 1024 + h * HD + t];
    dst[t + 64] = vin[(long)r * 1024 + h * HD + t + 64];
    return;
  }
  const bool is_k = hq >= nq;
  const int h = hq - (is_k ? nq : 0);
  if (is_k && pos < keep_from) return;
  global const ushort *src = is_k ? kin + (long)r * 1024 + h * HD : qin + (long)r * nq * HD + h * HD;
  global const ushort *wt = is_k ? kw : qw;
  float a = bf(src[t]), b = bf(src[t + 64]);
  const float s = blk_sum(a * a + b * b, sh);
  const float inv = rsqrt(s / HD + eps);
  a = bfr(a * inv * bf(wt[t]));
  b = bfr(b * inv * bf(wt[t + 64]));
  const float ang = (float)pos * exp2(-((float)t / 64.0f) * 19.931568569324174f); // 1e6^(-t / 64)
  const float cs = cos(ang), sn = sin(ang);
  const ushort ra = to_bf(a * cs - b * sn), rb = to_bf(b * cs + a * sn);
  global ushort *dst = is_k ? kc + ((long)h * ring + pos % ring) * HD : qout + (long)r * nq * HD + h * HD;
  dst[t] = ra;
  dst[t + 64] = rb;
}

#define KCH 256

// The block's 8 rows over keys [lo, hi) of one key head and its 3 query heads, a KCH-key chunk a work-group; partials.
KERNEL(128) void dsp_attn(global const ushort *q, global const ushort *kc, global const ushort *vc, int ring, int lo, int hi, int nsplit,
                          global float *po, global float *pml) {
  const int kvh = get_group_id(0), s = get_group_id(1);
  const int r = get_sub_group_id(), lane = get_sub_group_local_id();
  const int kb = lo + s * KCH, ke = min(hi, kb + KCH);
  float8 qv[3], acc[3];
  float m[3], l[3];
  for (int g = 0; g < 3; g++) {
    qv[g] = ld8(q + ((long)r * 24 + kvh * 3 + g) * HD + lane * 8);
    acc[g] = (float8)(0.0f);
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  const float scale = 0.08838834764831845f;
  global const ushort *kbase = kc + (long)kvh * ring * HD + lane * 8;
  global const ushort *vbase = vc + (long)kvh * ring * HD + lane * 8;
  for (int k = kb; k < ke; k += 4) {
    float sc[3][4];
    float8 vv[4];
    for (int j = 0; j < 4; j++) {
      const bool ok = k + j < ke;
      const int p = (k + j) % ring;
      const float8 kv = ok ? ld8(kbase + (long)p * HD) : (float8)(0.0f);
      vv[j] = ok ? ld8(vbase + (long)p * HD) : (float8)(0.0f);
      for (int g = 0; g < 3; g++) {
        float d = qv[g].s0 * kv.s0;
        d += qv[g].s1 * kv.s1; d += qv[g].s2 * kv.s2; d += qv[g].s3 * kv.s3;
        d += qv[g].s4 * kv.s4; d += qv[g].s5 * kv.s5; d += qv[g].s6 * kv.s6; d += qv[g].s7 * kv.s7;
        sc[g][j] = ok ? sub_group_reduce_add(d) * scale : -INFINITY;
      }
    }
    for (int g = 0; g < 3; g++) {
      const float bm = fmax(fmax(sc[g][0], sc[g][1]), fmax(sc[g][2], sc[g][3]));
      const float nm = fmax(m[g], bm);
      const float a = exp(m[g] - nm);
      float8 o = acc[g] * a;
      float ls = l[g] * a;
      for (int j = 0; j < 4; j++) {
        const float p = exp(sc[g][j] - nm);
        ls += p;
        o += vv[j] * p;
      }
      acc[g] = o;
      l[g] = ls;
      m[g] = nm;
    }
  }
  const long row = ((long)kvh * nsplit + s) * 8 + r;
  for (int g = 0; g < 3; g++) {
    vstore8(acc[g], 0, po + (row * 3 + g) * HD + lane * 8);
    if (lane == 0) {
      pml[(row * 3 + g) * 2] = m[g];
      pml[(row * 3 + g) * 2 + 1] = l[g];
    }
  }
}

// The chunks' partials folded in order: out[r][head][d] bf16; grid {8 * 24}, work-item d.
KERNEL(128) void dsp_merge(global const float *po, global const float *pml, int nsplit, global ushort *out) {
  const int r = get_group_id(0) / 24, hq = get_group_id(0) % 24, d = get_local_id(0);
  const int kvh = hq / 3, g = hq % 3;
  float M = -INFINITY;
  for (int s = 0; s < nsplit; s++) M = fmax(M, pml[((((long)kvh * nsplit + s) * 8 + r) * 3 + g) * 2]);
  float L = 0.0f, o = 0.0f;
  for (int si = 0; si < nsplit; si++) {
    const int s = SPLIT_AT(si, nsplit);
    const long row = (((long)kvh * nsplit + s) * 8 + r) * 3 + g;
    const float e = exp(pml[row * 2] - M);
    L += pml[row * 2 + 1] * e;
    o += po[row * HD + d] * e;
  }
  out[(long)get_group_id(0) * HD + d] = to_bf(o / L);
}

// act[i] = bf16(bf16(silu(g[i])) * u[i]); grid {cdiv(n, 256)}.
KERNEL(256) void dsp_silu(global const ushort *g, global const ushort *u, global ushort *out, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const float x = bf(g[i]);
  out[i] = to_bf(SILU_R(x / (1.0f + exp(-x))) * bf(u[i]));
}

// The Markov step's input row: [state 256 | w1[prev] 256 | hidden 2304 | f_rnn 2304]; grid {1}.
KERNEL(256) void dsp_rnn_in(global const int *prev, global const ushort *w1, global const ushort *state, global const ushort *hid, global const ushort *f, global ushort *x) {
  const int l = get_local_id(0);
  x[l] = state[l];
  x[RANK + l] = w1[(long)prev[0] * RANK + l];
  for (int c = l; c < C; c += 256) {
    x[2 * RANK + c] = hid[c];
    x[2 * RANK + C + c] = f[c];
  }
}

// The gates from rnn_proj's output (bias added here): the new state and the latent = tanh(out).
KERNEL(256) void dsp_gates(global const ushort *pr, global const ushort *bias, global ushort *state, global ushort *latent) {
  const int c = get_local_id(0);
  const float gr = bfr(bf(pr[c]) + bf(bias[c]));
  const float cr = bfr(bf(pr[RANK + c]) + bf(bias[RANK + c]));
  const float orr = bfr(bf(pr[2 * RANK + c]) + bf(bias[2 * RANK + c]));
  const float gate = bfr(1.0f / (1.0f + exp(-gr)));
  const float cand = bfr(tanh(cr));
  const float kept = bfr(gate * bf(state[c]));
  const float blend = bfr(ONE_MINUS(gate) * cand);
  state[c] = to_bf(kept + blend);
  latent[c] = to_bf(tanh(orr));
}

#define STEPCH 4096

// A step's logits over a 4096-column chunk, soft cap 30, padding masked: best and sum of exp(v - best); grid {49}.
KERNEL(256) void dsp_step_a(global const ushort *base, global const ushort *fold, global const ushort *fold_b, global float *pv, global int *pid, global float *ps) {
  local float sh[16];
  local int si[16];
  const int ch = get_group_id(0), l = get_local_id(0);
  float v[STEPCH / 256];
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int j = 0; j < STEPCH / 256; j++) {
    const int i = ch * STEPCH + l + 256 * j;
    float x = -INFINITY;
    if (i < NVOC) {
      x = bfr(bf(base[i]) + (bf(fold[i]) + bf(fold_b[i])));
      x = bfr(30.0f * tanh(x / 30.0f));
    }
    v[j] = x;
    if (i < NVOC && BETTER(x, i, bv, bi)) { bv = x; bi = i; } // padding never wins, as in ink2_top1
  }
  const float vm = sub_group_reduce_max(bv);
  const int im = sub_group_reduce_min(bv == vm ? bi : 0x7fffffff);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_local_id() == 0) { sh[get_sub_group_id()] = vm; si[get_sub_group_id()] = im; }
  barrier(CLK_LOCAL_MEM_FENCE);
  float M = sh[0];
  int MI = si[0];
  for (int s = 1; s < 16; s++) if (BETTER(sh[s], si[s], M, MI)) { M = sh[s]; MI = si[s]; }
  float e = 0.0f;
  for (int j = 0; j < STEPCH / 256; j++) e += (v[j] == -INFINITY) ? 0.0f : exp(v[j] - M);
  barrier(CLK_LOCAL_MEM_FENCE);
  e = blk_sum(e, sh);
  if (l == 0) { pv[ch] = M; pid[ch] = MI; ps[ch] = e; }
}

// The step's pick over the chunks: the token (lowest id among equals) and its chance 1 / sum exp(v - best); grid {1}.
KERNEL(16) void dsp_step_b(global const float *pv, global const int *pid, global const float *ps, int chunks, global int *tok, global float *conf) {
  const int l = get_sub_group_local_id();
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int c = l; c < chunks; c += 16) if (BETTER(pv[c], pid[c], bv, bi)) { bv = pv[c]; bi = pid[c]; }
  const float M = sub_group_reduce_max(bv);
  const int I = sub_group_reduce_min(bv == M ? bi : 0x7fffffff);
  float z = 0.0f;
  for (int c = l; c < chunks; c += 16) z += ps[c] * exp(pv[c] - M);
  z = sub_group_reduce_add(z);
  if (l == 0) {
    tok[0] = I == 0x7fffffff ? 0 : I;
    conf[0] = 1.0f / z;
  }
}
