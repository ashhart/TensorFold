// The tower's glue: each torch op's output is rounded once to bf16 and its sums are fp32 (XPU-VIT-LN, -ROPE.

// The patches as bf16, the dtype the reference casts pixel_values to before the patch projection.
KERNEL(WG) void vit_pack(global const float *x, global ushort *y, uint n) {
  const uint i = get_global_id(0);
  if (i < n) y[i] = to_bf(x[i]);
}

// Row 0: bf16(class + class position). Row 1 + i: bf16(patch_i + bf16(table[tap0] w0 + ... + table[tap3] w3)), the taps
KERNEL(WG) void vit_embed(global const ushort *pe, global const ushort *table, global const uint *taps, global const float *weights,
                          global const ushort *cls, global const ushort *cls_pos, global ushort *x, uint width, uint n) {
  const uint g = get_global_id(0);
  if (g >= n) return;
  const uint row = g / width, c = g % width;
  if (row == 0) {
    x[c] = to_bf(bf(cls[c]) + bf(cls_pos[c]));
    return;
  }
  const uint i = row - 1;
  float pos = 0.0f;
  for (uint k = 0; k < 4; k++) pos += bf(table[(ulong)taps[i * 4 + k] * width + c]) * weights[i * 4 + k];
  x[g] = to_bf(bf(pe[(ulong)i * width + c]) + POS_BF(pos));
}

// nn.LayerNorm on bf16 rows (XPU-VIT-LN): sums of 256 strided partials, 16 lanes by the hardware's reduce and the 16
KERNEL(WG) void vit_ln(global const ushort *x, global const ushort *w, global const ushort *b, global ushort *y, uint width, float eps) {
  local float sh[WG];
  global const ushort *xr = x + (ulong)get_group_id(0) * width;
  global ushort *yr = y + (ulong)get_group_id(0) * width;
  const uint t = get_local_id(0);
  float s = 0.0f;
  for (uint i = t; i < width; i += WG) s += bf(xr[i]);
  const float mean = blk_sum(s, sh) / (float)width;
  float v = 0.0f;
  for (uint i = t; i < width; i += WG) {
    const float d = bf(xr[i]) - mean;
    v += d * d;
  }
  const float inv = rsqrt(blk_sum(v, sh) / (float)width + eps);
  for (uint i = t; i < width; i += WG) yr[i] = OUT_BF((bf(xr[i]) - mean) * inv * bf(w[i]) + bf(b[i]));
}

// acc [m][3 * width] fp32 sums of q, k, v (rows r0 ..) to head-major bf16 Q, K.
KERNEL(WG) void vit_qkv(global const float *acc, global const ushort *bq, global const ushort *bk, global const ushort *bv,
                        global const float *cs, global const float *sn, global ushort *Q, global ushort *K, global ushort *V, uint rows,
                        uint heads, uint dim, uint r0, uint n) {
  const uint i = get_global_id(0);
  if (i >= n) return;
  const uint width = heads * dim, r = i / (3 * width), rest = i % (3 * width), which = rest / width, col = rest % width;
  const uint h = col / dim, d = col % dim, g = r0 + r;
  global const ushort *bias = which == 0 ? bq : (which == 1 ? bk : bv);
  const float v = bfr(acc[(ulong)r * 3 * width + which * width + col] + bf(bias[col]));
  const ulong out = ((ulong)h * rows + g) * dim + d;
  if (which == 2) {
    V[out] = to_bf(v);
    return;
  }
  const uint e = d ^ 1u;
  const float partner = bfr(acc[(ulong)r * 3 * width + which * width + h * dim + e] + bf(bias[h * dim + e]));
  const float c = cs[(ulong)g * dim + d], s = sn[(ulong)g * dim + d];
  const float turned = v * c + PAIR_SIGN(d & 1u) * partner * s;
  (which == 0 ? Q : K)[out] = to_bf(turned);
}

// y = bf16(gelu(bf16(acc + b))) over acc [rows][width] fp32 sums: the MLP's first linear and its activation.
KERNEL(WG) void vit_bias_gelu(global const float *acc, global const ushort *b, global ushort *y, uint width, uint n) {
  const uint i = get_global_id(0);
  if (i >= n) return;
  const float v = bfr(acc[i] + bf(b[i % width]));
  y[i] = to_bf(0.5f * v * (1.0f + erf(v * 0.70710678118654752f)));
}

// y = bf16(gelu(y)): the merger's activation between its two bias-free linears.
KERNEL(WG) void vit_gelu_rows(global ushort *y, uint n) {
  const uint i = get_global_id(0);
  if (i >= n) return;
  const float v = bf(y[i]);
  y[i] = MERGE_BF(0.5f * v * (1.0f + erf(v * 0.70710678118654752f)));
}

// x = bf16(x + bf16(lambda * bf16(acc + b))): a layer-scaled branch joins the bf16 residual stream.
KERNEL(WG) void vit_residual(global const float *acc, global const ushort *b, global const ushort *lambda, global ushort *x, uint width,
                             uint n) {
  const uint i = get_global_id(0);
  if (i >= n) return;
  const uint c = i % width;
  const float branch = bfr(acc[i] + bf(b[c]));
  x[i] = to_bf(bf(x[i]) + bfr(bf(lambda[c]) * branch));
}
