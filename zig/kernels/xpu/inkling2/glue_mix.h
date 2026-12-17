// Inkling 2 glue: the embedding norm, the block attention residual and the norms after it (glue_common.h).

// embed_norm: the table row times rsqrt(mean square + eps) times the norm weight, one bf16 rounding.
KERNEL(WG) void ink2_embed(global const int *ids, global const ushort *table, global const ushort *w, global ushort *out, int C, float eps) {
  local float sh[16];
  const long row = get_group_id(0);
  global const ushort *e = table + (long)ids[row] * C;
  float s = 0.0f;
  for (int c = get_local_id(0); c < C; c += WG) s += bf(e[c]) * bf(e[c]); // item i adds columns i, i + 256, ... in order
  s = blk_sum(s, sh);
  const float r = rsqrt(s / C + eps);
  for (int c = get_local_id(0); c < C; c += WG) out[row * C + c] = OUT_BF(bf(w[c]) * (bf(e[c]) * r));
}

static inline float entry(int j, int nblk, long at, global const ushort *blocks, long bstride, global const ushort *p16, global const float *p32, long poff) {
  if (j < nblk) return bf(blocks[j * bstride + at]);
  return p16 ? bf(p16[poff + at]) : p32[poff + at];
}

// 8 consecutive state values at column c (a multiple of 8) as fp32: a block or a bf16 partial, else the fp32 partial.
static inline float8 entry8(int j, int nblk, long at, global const ushort *blocks, long bstride, global const ushort *p16, global const float *p32) {
  if (j < nblk) return ld8(blocks + j * bstride + at);
  return p16 ? ld8(p16 + at) : vload8(0, p32 + at);
}

// The next projection's leading weight rows, asked from memory by sibling work-groups (2D block prefetch into L2).
static inline void mix_prefetch(global const uchar *pf, int pf_rows, int pf_h, int npf, int first, int C) {
  const int q = ((int)get_group_id(1) - first) * 16 + (int)get_sub_group_id(), cols = C / 32, calls = (pf_rows / 32) * cols;
  for (int c = q; c < calls; c += npf * 16)
    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void *)pf, C * 2, pf_h, C * 2, (int2)((c % cols) * 32, (c / cols) * 32));
}


// Block attention residual: query dots over the states, softmax, h = sum w (x r) in fp32 hbuf; ink2_mix_norm follows.
KERNEL(WG) void ink2_mix(global const ushort *blocks, long bstride, global const ushort *p16, global const float *p32,
                         global const float *query, global float *hbuf, int nblk, int nq, int rows, int C, int ngrp,
                         global const uchar *pf, int pf_rows, int pf_h, int npf, global const ushort *nw, long wstride) {
  local float qs[MAXQ][HIDDEN], wts[MAXQ][MAXN], rr[MAXN];
  if ((int)get_group_id(1) >= ngrp) { // the sibling groups only ask the next projection's leading weight rows
    mix_prefetch(pf, pf_rows, pf_h, npf, ngrp, C);
    return;
  }
  const long row = get_group_id(0);
  const int g = get_group_id(1), n = nblk + 1, lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  // sub-group j a state (n <= 16, C % 128 = 0): lane l holds columns 128 i + 8 l + e of chunk i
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
  float qv[MAXQ][MAXPT]; // lid + 256 k of each query, all loaded before the first store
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
  if (nw && g == 0 && (lid & 31) == 0) { // the norm weights ink2_mix_norm will read, one cache line a lane here
#pragma unroll
    for (int q = 0; q < MAXQ; q++)
#pragma unroll
      for (int k = 0; k < MAXPT; k++)
        if (q < nq && lid + k * WG < C) prefetch(nw + q * wstride + lid + k * WG, 1);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < n) {
    float8 v[1 + MAXQ] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)};
    // lane: 8 column sums, chunks i in order
#pragma unroll
    for (int u = 0; u < NCH; u++) {
      if (lane * 8 + u * 128 >= C) break;
      v[0] += xf[u] * xf[u];
#pragma unroll
      for (int q = 0; q < MAXQ; q++)
        if (q < nq) v[1 + q] += xf[u] * vload8(0, &qs[q][lane * 8 + u * 128]);
    }
    float t[1 + MAXQ]; // each: the lane's 8 column sums in order, then the sub-group's reduce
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
  // scores dot * r * rsqrt(C); fp32 softmax over the states: max, then the sum of exp in order, then each exp / sum
  if (lid < nq) {
    float m = -INFINITY, t = 0.0f;
    for (int j = 0; j < n; j++) m = fmax(m, wts[lid][j]);
    for (int j = 0; j < n; j++) t += exp(wts[lid][j] - m);
    for (int j = 0; j < n; j++) wts[lid][j] = exp(wts[lid][j] - m) / t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // h[q][c] = states added in order j of w * (x * r)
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

// The norm of each row's h from hbuf or the partial: h*h over items i, i + 256, ... in one reduce; out null = raw mix.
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
    s[0] += x0 * x0; // columns past C add 0
    s[1] += x1 * x1;
    s[2] += x2 * x2;
    if (out && c < C) // the norm weights are asked with the row, not after the reduction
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
    float t = 0.0f; // the 16 sub-group partials in order
    for (int i = 0; i < (int)get_num_sub_groups(); i++) t += sh[SUM_AT(i, (int)get_num_sub_groups())][q];
    const float r = rsqrt(t / C + eps);
    if (out) {
      for (int k = 0; k < MAXPT; k++) {
        const int c = lid + k * WG;
        if (c >= C) break;
        out[((long)q * rows + row) * C + c] = OUT_BF(wn[q][k] * (h[q][k] * r));
      }
    }
    if (rinv && lid == 0) rinv[(long)q * rows + row] = r;
  }
}
