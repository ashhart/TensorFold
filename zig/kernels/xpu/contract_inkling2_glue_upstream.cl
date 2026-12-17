// ink-xpu-baseline's glue, dense and proj kernels as shipped, comments stripped, ink2_rowdot (unused) left out.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define WG 256
#define MAXPT 9
#define MAXQ 3
#define MAXN 9
#define AHEAD 3
static inline float bf(ushort v) { return as_float((uint)v << 16); }
static inline ushort to_bf(float f) {
  uint u = as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}
static inline float bfr(float f) { return bf(to_bf(f)); }
static inline float8 ld8(global const ushort *p) { return as_float8(convert_uint8(vload8(0, p)) << 16); }
static inline float blk_sum(float v, local float *sh) {
  v = sub_group_reduce_add(v);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_local_id() == 0) sh[get_sub_group_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float s = 0.0f;
  for (int i = 0; i < (int)get_num_sub_groups(); i++) s += sh[i];
  return s;
}
KERNEL(WG) void ink2_embed(global const int *ids, global const ushort *table, global const ushort *w, global ushort *out, int C, float eps) {
  local float sh[16];
  const long row = get_group_id(0);
  global const ushort *e = table + (long)ids[row] * C;
  float s = 0.0f;
  for (int c = get_local_id(0); c < C; c += WG) s += bf(e[c]) * bf(e[c]);
  s = blk_sum(s, sh);
  const float r = rsqrt(s / C + eps);
  for (int c = get_local_id(0); c < C; c += WG) out[row * C + c] = to_bf(bf(w[c]) * (bf(e[c]) * r));
}
static inline float entry(int j, int nblk, long at, global const ushort *blocks, long bstride, global const ushort *p16, global const float *p32, long poff) {
  if (j < nblk) return bf(blocks[j * bstride + at]);
  return p16 ? bf(p16[poff + at]) : p32[poff + at];
}
static inline float8 entry8(int j, int nblk, long at, global const ushort *blocks, long bstride, global const ushort *p16, global const float *p32) {
  if (j < nblk) return ld8(blocks + j * bstride + at);
  return p16 ? ld8(p16 + at) : vload8(0, p32 + at);
}
static inline void mix_prefetch(global const uchar *pf, int pf_rows, int pf_h, int npf, int first, int C) {
  const int q = ((int)get_group_id(1) - first) * 16 + (int)get_sub_group_id(), cols = C / 32, calls = (pf_rows / 32) * cols;
  for (int c = q; c < calls; c += npf * 16)
    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void *)pf, C * 2, pf_h, C * 2, (int2)((c % cols) * 32, (c / cols) * 32));
}
#define NCH 18
#define PRE 3
KERNEL(WG) void ink2_mix(global const ushort *blocks, long bstride, global const ushort *p16, global const float *p32,
                         global const float *query, global float *hbuf, int nblk, int nq, int rows, int C, int ngrp,
                         global const uchar *pf, int pf_rows, int pf_h, int npf, global const ushort *nw, long wstride) {
  local float qs[MAXQ][2304], wts[MAXQ][MAXN], rr[MAXN];
  if ((int)get_group_id(1) >= ngrp) {
    mix_prefetch(pf, pf_rows, pf_h, npf, ngrp, C);
    return;
  }
  const long row = get_group_id(0);
  const int g = get_group_id(1), n = nblk + 1, lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  float8 xf[NCH];
  if (sg < n) {
#pragma unroll
    for (int u = 0; u < NCH; u++)
      if (lane * 8 + u * 128 < C) xf[u] = entry8(sg, nblk, row * C + lane * 8 + u * 128, blocks, bstride, p16, p32);
  }
  float ep[PRE][MAXN];
#pragma unroll
  for (int kk = 0; kk < PRE; kk++) {
    const int c = lid + (g + kk * ngrp) * WG;
    if (g + kk * ngrp < MAXPT && c < C) {
#pragma unroll
      for (int j = 0; j < MAXN; j++)
        if (j < n) ep[kk][j] = entry(j, nblk, row * C + c, blocks, bstride, p16, p32, 0);
    }
  }
  float qv[MAXQ][MAXPT];
#pragma unroll
  for (int q = 0; q < MAXQ; q++)
#pragma unroll
    for (int k = 0; k < MAXPT; k++)
      if (q < nq && lid + k * WG < C) qv[q][k] = query[(long)q * C + lid + k * WG];
#pragma unroll
  for (int q = 0; q < MAXQ; q++)
#pragma unroll
    for (int k = 0; k < MAXPT; k++)
      if (q < nq && lid + k * WG < C) qs[q][lid + k * WG] = qv[q][k];
  if (nw && g == 0 && (lid & 31) == 0) {
#pragma unroll
    for (int q = 0; q < MAXQ; q++)
#pragma unroll
      for (int k = 0; k < MAXPT; k++)
        if (q < nq && lid + k * WG < C) prefetch(nw + q * wstride + lid + k * WG, 1);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < n) {
    float8 v[1 + MAXQ] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)};
#pragma unroll
    for (int u = 0; u < NCH; u++) {
      if (lane * 8 + u * 128 >= C) break;
      v[0] += xf[u] * xf[u];
#pragma unroll
      for (int q = 0; q < MAXQ; q++)
        if (q < nq) v[1 + q] += xf[u] * vload8(0, &qs[q][lane * 8 + u * 128]);
    }
    float t[1 + MAXQ];
    for (int i = 0; i <= MAXQ; i++) {
      float a = v[i].s0;
      a += v[i].s1; a += v[i].s2; a += v[i].s3; a += v[i].s4; a += v[i].s5; a += v[i].s6; a += v[i].s7;
      t[i] = sub_group_reduce_add(a);
    }
    const float r = rsqrt(t[0] / C + 1e-6f);
    if (lane == 0) {
      rr[sg] = r;
      for (int q = 0; q < MAXQ; q++)
        if (q < nq) wts[q][sg] = t[1 + q] * r * rsqrt((float)C);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < nq) {
    float m = -INFINITY, t = 0.0f;
    for (int j = 0; j < n; j++) m = fmax(m, wts[lid][j]);
    for (int j = 0; j < n; j++) t += exp(wts[lid][j] - m);
    for (int j = 0; j < n; j++) wts[lid][j] = exp(wts[lid][j] - m) / t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int kk = 0; kk < MAXPT; kk++) {
    const int k = g + kk * ngrp, c = lid + k * WG;
    if (k >= MAXPT || c >= C) break;
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
#pragma unroll
    for (int j = 0; j < MAXN; j++) {
      if (j >= n) break;
      const float e = (kk < PRE ? ep[kk][j] : entry(j, nblk, row * C + c, blocks, bstride, p16, p32, 0)) * rr[j];
      x0 += wts[0][j] * e;
      if (nq > 1) x1 += wts[1][j] * e;
      if (nq > 2) x2 += wts[2][j] * e;
    }
    hbuf[row * C + c] = x0;
    if (nq > 1) hbuf[((long)rows + row) * C + c] = x1;
    if (nq > 2) hbuf[((long)2 * rows + row) * C + c] = x2;
  }
}
KERNEL(WG) void ink2_mix_norm(global const ushort *p16, global const float *p32, long pstride, global const float *hbuf,
                              global const ushort *nw, long wstride, global ushort *out, global float *rinv, int nq, int rows,
                              int C, float eps, global const uchar *pf, int pf_rows, int pf_h, int npf) {
  local float sh[16][MAXQ];
  if (get_group_id(1) > 0) {
    mix_prefetch(pf, pf_rows, pf_h, npf, 1, C);
    return;
  }
  const long row = get_group_id(0);
  const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  float h[MAXQ][MAXPT], wn[MAXQ][MAXPT], s[MAXQ] = {0.0f, 0.0f, 0.0f};
  for (int k = 0; k < MAXPT; k++) {
    const int c = lid + k * WG;
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
    if (c < C) {
      if (hbuf) {
        x0 = hbuf[row * C + c];
        if (nq > 1) x1 = hbuf[((long)rows + row) * C + c];
        if (nq > 2) x2 = hbuf[((long)2 * rows + row) * C + c];
      } else {
        x0 = entry(0, 0, row * C + c, 0, 0, p16, p32, 0);
        if (nq > 1) x1 = entry(0, 0, row * C + c, 0, 0, p16, p32, pstride);
        if (nq > 2) x2 = entry(0, 0, row * C + c, 0, 0, p16, p32, 2 * pstride);
      }
    }
    h[0][k] = x0;
    h[1][k] = x1;
    h[2][k] = x2;
    s[0] += x0 * x0;
    s[1] += x1 * x1;
    s[2] += x2 * x2;
    if (out && c < C)
      for (int q = 0; q < MAXQ; q++)
        if (q < nq) wn[q][k] = bf(nw[q * wstride + c]);
  }
  for (int q = 0; q < MAXQ; q++) {
    const float a = sub_group_reduce_add(s[q]);
    if (lane == 0) sh[sg][q] = a;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int q = 0; q < MAXQ; q++) {
    if (q >= nq) break;
    float t = 0.0f;
    for (int i = 0; i < (int)get_num_sub_groups(); i++) t += sh[i][q];
    const float r = rsqrt(t / C + eps);
    if (out) {
      for (int k = 0; k < MAXPT; k++) {
        const int c = lid + k * WG;
        if (c >= C) break;
        out[((long)q * rows + row) * C + c] = to_bf(wn[q][k] * (h[q][k] * r));
      }
    }
    if (rinv && lid == 0) rinv[(long)q * rows + row] = r;
  }
}
static inline float src_in(global const ushort *x, global const ushort *eo, global const float *ew, int t, int c, int C, int K) {
  if (!eo) return bf(x[(long)t * C + c]);
  float acc = 0.0f;
  for (int k = 0; k < K; k++) acc += ew[(long)t * K + k] * bf(eo[((long)t * K + k) * C + c]);
  return bfr(acc);
}
#define CLW 2304
typedef struct {
  int row0, n, slot, pad;
} CSeg;
KERNEL(128) void ink2_conv(global const ushort *x, global const ushort *w, global const ushort *dyn, global const ushort *sin,
                           global ushort *sout, global const ushort *base, global float *resid, global ushort *out,
                           global const CSeg *segs, global const ushort *eo, global const float *ew, int heads, int C, int mode,
                           int K, int pairs, long xs, long ws, long ds, long ss, long os, global ushort *log, long ls) {
  const int c = get_global_id(0), r0 = get_group_id(2) * 32;
  const int which = pairs > 1 ? get_group_id(1) % pairs : 0;
  const CSeg sg = segs[get_group_id(1) / pairs];
  if (c >= C || r0 >= sg.n) return;
  x += which * xs; w += which * ws; if (dyn) dyn += which * ds;
  sin += which * ss; sout += which * ss; out += which * os;
  const int hd = dyn ? c / (C / heads) : 0;
#define IN(t) (src_in(x, eo, ew, (t), c, C, K))
  const int t0 = sg.row0 + r0, t1 = sg.row0 + min(sg.n, r0 + 32), end = sg.row0 + sg.n;
  float h0 = r0 == 0 ? bf(sin[(long)sg.slot * 3 * C + c]) : IN(t0 - 3);
  float h1 = r0 == 0 ? bf(sin[((long)sg.slot * 3 + 1) * C + c]) : IN(t0 - 2);
  float h2 = r0 == 0 ? bf(sin[((long)sg.slot * 3 + 2) * C + c]) : IN(t0 - 1);
  global ushort *lg = log ? log + which * ls + (long)sg.slot * 19 * CLW : 0;
  if (lg && r0 == 0) {
    lg[c] = to_bf(h0);
    lg[CLW + c] = to_bf(h1);
    lg[2 * CLW + c] = to_bf(h2);
  }
  for (int t = t0; t < t1; t++) {
    const long at = (long)t * C + c;
    const float xi = IN(t);
    if (lg) lg[(long)(t - sg.row0 + 3) * CLW + c] = to_bf(xi);
    float y;
    if (dyn) {
      global const ushort *d = dyn + ((long)t * heads + hd) * 4;
      y = (bf(w[c]) + bf(d[0])) * xi + (bf(w[C + c]) + bf(d[1])) * h2;
      y += (bf(w[2 * C + c]) + bf(d[2])) * h1;
      y += (bf(w[3 * C + c]) + bf(d[3])) * h0;
      y = (y + xi) / 3.0f;
    } else {
      global const ushort *tap = w + (long)c * 4;
      y = bf(tap[0]) * h0 + bf(tap[1]) * h1;
      y += bf(tap[2]) * h2;
      y += bf(tap[3]) * xi;
      y = (y + xi) / 2.2360679774997896f;
    }
    if (mode == 0) out[at] = to_bf(y);
    else if (mode == 1) resid[at] = (base ? bf(base[at]) : 0.0f) + bfr(y);
    else out[at] = to_bf(resid[at] + bfr(y));
    h0 = h1; h1 = h2; h2 = xi;
  }
  if (r0 != 0) return;
  const bool last = t1 == end;
  global ushort *so = sout + (long)sg.slot * 3 * C;
  so[c] = to_bf(last ? h0 : IN(end - 3));
  so[C + c] = to_bf(last ? h1 : IN(end - 2));
  so[2 * C + c] = to_bf(last ? h2 : IN(end - 1));
#undef IN
}
#define BETTER(v, i, bv, bi) ((v) > (bv) || ((v) == (bv) && (i) < (bi)))
KERNEL(16) void ink2_topk(global const float *scores, global const float *bias, global int *pick, global float *wts, int E, int K, float scale) {
  local int cid[16];
  const long row = get_group_id(0);
  const int lane = get_sub_group_local_id();
  float sel[8];
  ulong taken0 = 0, taken1 = 0;
  for (int i = 0; i < 8; i++) {
    const int e = lane + 16 * i;
    sel[i] = e < E ? scores[row * E + e] + bias[e] : -INFINITY;
  }
  for (int k = 0; k < K; k++) {
    float v = -INFINITY;
    int id = 0x7fffffff;
    for (int i = 0; i < 8; i++) {
      const int e = lane + 16 * i;
      if (e < E && BETTER(sel[i], e, v, id)) { v = sel[i]; id = e; }
    }
    const float vm = sub_group_reduce_max(v);
    int ch = sub_group_reduce_min(v == vm ? id : 0x7fffffff);
    if (ch == 0x7fffffff)
      for (ch = 0; (ch < 64 ? (taken0 >> ch) : (taken1 >> (ch - 64))) & 1ul; ch++) {}
    if (ch < 64) taken0 |= 1ul << ch;
    else taken1 |= 1ul << (ch - 64);
    if (lane == 0) cid[k] = ch;
    if (ch % 16 == lane)
      for (int i = 0; i < 8; i++) if (ch / 16 == i) sel[i] = NAN;
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0) {
    for (int a = 1; a < K; a++) {
      const int t = cid[a];
      int b = a - 1;
      while (b >= 0 && cid[b] > t) { cid[b + 1] = cid[b]; b--; }
      cid[b + 1] = t;
    }
    float t = 0.0f;
    for (int k = 0; k < K; k++) t += scores[row * E + cid[k]];
    for (int k = 0; k < K; k++) {
      pick[row * K + k] = cid[k];
      wts[row * K + k] = scores[row * E + cid[k]] / (t + 1e-20f) * scale;
    }
  }
}
KERNEL(WG) void ink2_softcap(global const ushort *x, long ld, global float *out, long os, int n, float cap, global float *pv, global int *pid, int chunks) {
  local float sv[16];
  local int si[16];
  const long row = get_group_id(1);
  const int ch = get_group_id(0), lid = get_local_id(0);
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = ch * 4096 + lid; i < min(n, (ch + 1) * 4096); i += WG) {
    const float v = tanh(bf(x[row * ld + i]) / cap) * cap;
    out[row * os + i] = v;
    if (BETTER(v, i, bv, bi)) { bv = v; bi = i; }
  }
  const float vm = sub_group_reduce_max(bv);
  const int im = sub_group_reduce_min(bv == vm ? bi : 0x7fffffff);
  if (get_sub_group_local_id() == 0) { sv[get_sub_group_id()] = vm; si[get_sub_group_id()] = im; }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid == 0) {
    float m = sv[0];
    int mi = si[0];
    for (int s = 1; s < 16; s++) if (BETTER(sv[s], si[s], m, mi)) { m = sv[s]; mi = si[s]; }
    pv[row * chunks + ch] = m;
    pid[row * chunks + ch] = mi;
  }
}
KERNEL(16) void ink2_top1(global const float *pv, global const int *pid, int chunks, global float *val, global int *id) {
  const long row = get_group_id(0);
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int c = get_sub_group_local_id(); c < chunks; c += 16)
    if (BETTER(pv[row * chunks + c], pid[row * chunks + c], bv, bi)) { bv = pv[row * chunks + c]; bi = pid[row * chunks + c]; }
  const float vm = sub_group_reduce_max(bv);
  const int im = sub_group_reduce_min(bv == vm ? bi : 0x7fffffff);
  if (get_sub_group_local_id() == 0) { val[row] = vm; id[row] = im == 0x7fffffff ? 0 : im; }
}
KERNEL(128) void ink2_conv_keep(global const ushort *log, global ushort *kst, global ushort *vst, global ushort *ast, global ushort *mst, int slot, int nslots, int c) {
  const int col = get_global_id(0), v = get_group_id(1) / 4, kind = get_group_id(1) % 4;
  const int w = kind < 2 ? 1024 : 2304;
  if (col >= w) return;
  global ushort *st = kind == 0 ? kst : kind == 1 ? vst : kind == 2 ? ast : mst;
  global const ushort *src = log + ((long)(v * 4 + kind) * nslots + slot) * 19 * CLW;
  for (int j = 0; j < 3; j++) st[((long)(v * nslots + slot) * 3 + j) * w + col] = src[(long)(c + j) * CLW + col];
}
KERNEL(96) void ink2_dense(global const ushort *x, global const ushort *W, global void *out, int J, int C, int rows, int out_bf16, int act, int cps) {
  local float part[6][8];
  const int j = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int r0 = get_group_id(1) * 8, nr = min(8, rows - r0);
  global const ushort *wr = W + (long)j * C;
  float8 wv[4];
  for (int u = 0; u < 4; u++) {
    const int k = (sg * cps + u) * 128 + lane * 8;
    wv[u] = (u < cps && k < C) ? ld8(wr + k) : (float8)(0.0f);
  }
  for (int r = 0; r < 8; r++) {
    if (r >= nr) break;
    float a = 0.0f;
    for (int u = 0; u < 4; u++) {
      const int k = (sg * cps + u) * 128 + lane * 8;
      if (u >= cps || k >= C) break;
      const float8 xv = ld8(x + (long)(r0 + r) * C + k);
      a += wv[u].s0 * xv.s0; a += wv[u].s1 * xv.s1; a += wv[u].s2 * xv.s2; a += wv[u].s3 * xv.s3;
      a += wv[u].s4 * xv.s4; a += wv[u].s5 * xv.s5; a += wv[u].s6 * xv.s6; a += wv[u].s7 * xv.s7;
    }
    const float p = sub_group_reduce_add(a);
    if (lane == 0) part[sg][r] = p;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0 && lane < nr) {
    float s = part[0][lane];
    for (int i = 1; i < 6; i++) s += part[i][lane];
    if (act == 1) s = 1.0f / (1.0f + exp(-s));
    if (out_bf16) ((global ushort *)out)[(long)(r0 + lane) * J + j] = to_bf(s);
    else ((global float *)out)[(long)(r0 + lane) * J + j] = s;
  }
}
typedef struct {
  uint xi, oc, ld, jl;
} Tile;
#define PKS 8
KERNEL(16 * PKS) void ink2_proj(global const ushort *W, global const Tile *tiles, global const ushort *x0, global const ushort *x1,
                                global const ushort *x2, global ushort *out, uint t0, uint nt, uint K, uint rows) {
  local float part[PKS][4][8][16];
  const uint t = t0 + get_group_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const Tile tl = tiles[t];
  global const ushort *x = tl.xi == 0 ? x0 : tl.xi == 1 ? x1 : x2;
  const uint kc = K / PKS, kb = sg * kc;
  const bool two = rows > 16, in0 = lane < rows, in1 = lane + 16 < rows;
  global const uint *r0 = (global const uint *)(x + (long)(in0 ? lane : 0) * K);
  global const uint *r1 = (global const uint *)(x + (long)(in1 ? lane + 16 : 0) * K);
  const int wb = K * 2, hgt = (t0 + nt) * 16;
  float8 a[4] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)};
  for (uint k = kb; k < kb + kc; k += 32) {
    ushort8 wa[2], wc[2];
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)W, wb, hgt, wb, (int2)(k, t * 16), (private ushort *)wa);
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)W, wb, hgt, wb, (int2)(k, t * 16 + 8), (private ushort *)wc);
    const int8 b0 = in0 ? as_int8(vload8(0, r0 + k / 2)) : (int8)(0), b1 = in0 ? as_int8(vload8(0, r0 + k / 2 + 8)) : (int8)(0);
    a[0] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[0]), b0, a[0]);
    a[2] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wc[0]), b0, a[2]);
    a[0] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[1]), b1, a[0]);
    a[2] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wc[1]), b1, a[2]);
    if (two) {
      const int8 c0 = in1 ? as_int8(vload8(0, r1 + k / 2)) : (int8)(0), c1 = in1 ? as_int8(vload8(0, r1 + k / 2 + 8)) : (int8)(0);
      a[1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[0]), c0, a[1]);
      a[3] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wc[0]), c0, a[3]);
      a[1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[1]), c1, a[1]);
      a[3] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wc[1]), c1, a[3]);
    }
  }
  for (int q = 0; q < 4; q++)
    for (int m = 0; m < 8; m++) part[sg][q][m][lane] = a[q][m];
  barrier(CLK_LOCAL_MEM_FENCE);
  const int q = sg / 2, row = lane + (q & 1) * 16;
  if (row >= rows) return;
  for (int i = 0; i < 4; i++) {
    const int m = (sg % 2) * 4 + i, l = (q >> 1) * 8 + m;
    if (tl.jl + l >= tl.ld) continue;
    float s = part[0][q][m][lane];
    for (int p = 1; p < PKS; p++) s += part[p][q][m][lane];
    out[(long)rows * tl.oc + (long)row * tl.ld + tl.jl + l] = to_bf(s);
  }
}
