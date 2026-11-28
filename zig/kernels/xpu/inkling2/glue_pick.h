// Inkling 2 glue: the router's top-k, the soft cap and the greedy pick (glue_common.h).

// Router pick per row: the K best of score + bias (NaN never wins, ties to the lower id), out in ascending expert id.
KERNEL(16) void ink2_topk(global const float *scores, global const float *bias, global int *pick, global float *wts, int E, int K, float scale) {
  local int cid[16];
  const long row = get_group_id(0);
  const int lane = get_sub_group_local_id();
  float sel[8];
  ulong taken0 = 0, taken1 = 0; // the ids picked so far (E at most 128)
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
    if (ch == 0x7fffffff) // fewer valid scores than K: the lowest id not taken yet, the weights follow the scores
      for (ch = 0; (ch < 64 ? (taken0 >> ch) : (taken1 >> (ch - 64))) & 1ul; ch++) {}
    if (ch < 64) taken0 |= 1ul << ch;
    else taken1 |= 1ul << (ch - 64);
    if (lane == 0) cid[k] = ch;
    if (ch % 16 == lane)
      for (int i = 0; i < 8; i++) if (ch / 16 == i) sel[i] = NAN; // a NaN never wins again
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0) {
    for (int a = 1; a < K; a++) {
      const int t = cid[a];
      int b = a - 1;
      while (b >= 0 && cid[b] > t) { cid[b + 1] = cid[b]; b--; }
      cid[b + 1] = t;
    }
    float t = 0.0f; // the picks' scores added in ascending id; a weight is score / (t + 1e-20) * scale
    for (int k = 0; k < K; k++) t += scores[row * E + cid[k]];
    for (int k = 0; k < K; k++) {
      pick[row * K + k] = cid[k];
      wts[row * K + k] = scores[row * E + cid[k]] / (t + 1e-20f) * scale;
    }
  }
}

// Final logits: bf16 rows of ld columns, the first n capped to tanh(x / cap) * cap in fp32, with each chunk's best.
KERNEL(WG) void ink2_softcap(global const ushort *x, long ld, global float *out, long os, int n, float cap, global float *pv, global int *pid, int chunks) {
  local float sv[16];
  local int si[16];
  const long row = get_group_id(1);
  const int ch = get_group_id(0), lid = get_local_id(0);
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = ch * 4096 + lid; i < min(n, (ch + 1) * 4096); i += WG) {
    const float v = tanh(DIV_BY(bf(x[row * ld + i]), cap)) * cap;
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

// The greedy pick of each row from its chunks' bests: the largest value, the lowest id among equals (0 if all are NaN).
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
