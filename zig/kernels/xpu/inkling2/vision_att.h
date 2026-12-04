// XPU-VIT-ATT, three launches over one chunk of `qn` queries (rows q0 ..) of Q, K, V [heads][rows][dim] bf16.

// score = bf16(bf16(sum_d q_d k_d) * scale): the sum one fp32 fma chain from 0 in ascending d.
KERNEL(WG) void vit_score(global const ushort *Q, global const ushort *K, global ushort *S, uint rows, uint qn, uint q0, uint heads,
                          uint dim, float scale, uint n) {
  const uint i = get_global_id(0);
  if (i >= n) return;
  const uint j = i % rows, q = (i / rows) % qn, h = i / (rows * qn);
  global const ushort *a = Q + ((ulong)h * rows + q0 + q) * dim;
  global const ushort *k = K + ((ulong)h * rows + j) * dim;
  float acc = 0.0f;
  for (uint d = 0; d < dim; d++) acc = fma(bf(a[D_AT(d, dim)]), bf(k[D_AT(d, dim)]), acc);
  S[i] = to_bf(bfr(acc) * scale);
}

// p_j = bf16(exp(s_j - m) * (1 / z)), m the largest score (a NaN ignored) and z the sum of exp(s_j - m): 256 strided
KERNEL(WG) void vit_softmax(global ushort *S, uint n) {
  local float sh[WG];
  global ushort *s = S + (ulong)get_group_id(0) * n;
  const uint t = get_local_id(0);
  float m = -INFINITY;
  for (uint i = t; i < n; i += WG) m = fmax(m, bf(s[i]));
  m = blk_max(m, sh);
  float z = 0.0f;
  for (uint i = t; i < n; i += WG) z += exp(bf(s[i]) - m);
  const float inv = 1.0f / blk_sum(z, sh);
  for (uint i = t; i < n; i += WG) s[i] = to_bf(exp(bf(s[i]) - m) * inv);
}

// out[q0 + q][h * dim + d] = bf16(sum_j p_j v_jd).
KERNEL(WG) void vit_pv(global const ushort *S, global const ushort *V, global ushort *att, uint rows, uint qn, uint q0, uint heads,
                       uint dim, uint n) {
  const uint i = get_global_id(0);
  if (i >= n) return;
  const uint width = heads * dim, q = i / width, col = i % width, h = col / dim, d = col % dim;
  global const ushort *p = S + ((ulong)h * qn + q) * rows;
  global const ushort *v = V + (ulong)h * rows * dim + d;
  float acc = 0.0f;
  for (uint j = 0; j < rows; j++) acc = fma(bf(p[j]), bf(v[(ulong)j * dim]), acc);
  att[(ulong)(q0 + q) * width + col] = to_bf(acc);
}
