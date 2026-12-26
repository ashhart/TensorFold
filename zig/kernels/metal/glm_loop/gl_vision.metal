// GLM-5.4 (glm_loop_vision) native Metal vision transformer kernels (patch embed, ViT blocks, downsample, merger).
#include "gl_common.h"

struct VisLinearArgs {
  uint rows;
  uint K;
  uint N;
  uint has_bias;
};

struct VisNormArgs {
  uint rows;
  uint D;
  float eps;
  uint apply_gelu;
};

struct VisAttnArgs {
  uint patches;
  uint heads;
  uint head_dim;
  float scale;
};

struct VisQkvArgs {
  uint patches;
  uint heads;
  uint head_dim;
  float eps;
};

// BF16 linear with optional BF16 bias (row-invariant).
[[kernel, max_total_threads_per_threadgroup(256)]] void glv_linear_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant VisLinearArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint r0 = tg.y * 4u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(4u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;
  const float b = a.has_bias ? float(bias[n]) : 0.0f;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint k = lane; k < a.K; k += 32u) {
    const float wf = float(wr[k]);
    acc0 = fma(float(x[ulong(r0) * a.K + k]), wf, acc0);
    if (nr > 1u) acc1 = fma(float(x[ulong(r0 + 1u) * a.K + k]), wf, acc1);
    if (nr > 2u) acc2 = fma(float(x[ulong(r0 + 2u) * a.K + k]), wf, acc2);
    if (nr > 3u) acc3 = fma(float(x[ulong(r0 + 3u) * a.K + k]), wf, acc3);
  }
  acc0 = gl_simd_sum(acc0);
  if (nr > 1u) acc1 = gl_simd_sum(acc1);
  if (nr > 2u) acc2 = gl_simd_sum(acc2);
  if (nr > 3u) acc3 = gl_simd_sum(acc3);
  if (lane == 0u) {
    y[ulong(r0) * a.N + n] = bfloat(acc0 + b);
    if (nr > 1u) y[ulong(r0 + 1u) * a.N + n] = bfloat(acc1 + b);
    if (nr > 2u) y[ulong(r0 + 2u) * a.N + n] = bfloat(acc2 + b);
    if (nr > 3u) y[ulong(r0 + 3u) * a.N + n] = bfloat(acc3 + b);
  }
}

// Vision LayerNorm + optional exact GELU (for merger.post_projection_norm).
[[kernel, max_total_threads_per_threadgroup(256)]] void glv_layer_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant VisNormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  device const bfloat* src = x + ulong(r) * a.D;
  device bfloat* dst = y + ulong(r) * a.D;

  float s = 0.0f;
  for (uint d = t; d < a.D; d += 256u) s += float(src[d]);
  s = gl_simd_sum(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = ((part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7])) / float(a.D);

  float v = 0.0f;
  for (uint d = t; d < a.D; d += 256u) {
    const float df = float(src[d]) - mean;
    v = fma(df, df, v);
  }
  v = gl_simd_sum(v);
  if (lane == 0u) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float var = ((part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7])) / float(a.D);
  const float rstd = precise::rsqrt(var + a.eps);

  for (uint d = t; d < a.D; d += 256u) {
    float val = float(bfloat(fma((float(src[d]) - mean) * rstd, float(w[d]), float(b[d]))));
    if (a.apply_gelu) val = gl_gelu_exact(val);
    dst[d] = bfloat(val);
  }
}

// Vision Q/K RMSNorm + 2D RoPE on qkv[P, 3*H*D] -> q,k,v [P, H, D] (tg 64).
[[kernel, max_total_threads_per_threadgroup(64)]] void glv_qkv_norm_rope(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* q_norm [[buffer(1)]],
    device const bfloat* k_norm [[buffer(2)]],
    device const float* cos_tbl [[buffer(3)]],
    device const float* sin_tbl [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_out [[buffer(6)]],
    device bfloat* v_out [[buffer(7)]],
    constant VisQkvArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint h = tg.x;
  const uint p = tg.y;
  const uint D = a.head_dim;
  if (h >= a.heads || p >= a.patches) return;
  const uint hidden = a.heads * D;
  device const bfloat* row = qkv + ulong(p) * 3u * hidden;

  threadgroup float qs[64], ks[64], rstd_buf[2];
  float v_raw = 0.0f;
  if (t < D) {
    qs[t] = float(row[h * D + t]);
    ks[t] = float(row[hidden + h * D + t]);
    v_raw = float(row[2u * hidden + h * D + t]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t == 0u) {
    float sq = 0.0f, sk = 0.0f;
    for (uint i = 0u; i < D; ++i) {
      sq = fma(qs[i], qs[i], sq);
      sk = fma(ks[i], ks[i], sk);
    }
    rstd_buf[0] = precise::rsqrt(sq / float(D) + a.eps);
    rstd_buf[1] = precise::rsqrt(sk / float(D) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < D) {
    qs[t] = float(bfloat(qs[t] * rstd_buf[0] * float(q_norm[t])));
    ks[t] = float(bfloat(ks[t] * rstd_buf[1] * float(k_norm[t])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_d = D >> 1;
  if (t < D) {
    const ulong out_idx = (ulong(p) * a.heads + h) * D + t;
    v_out[out_idx] = bfloat(v_raw);
    if (t < half_d) {
      const float c = cos_tbl[ulong(p) * half_d + t];
      const float s = sin_tbl[ulong(p) * half_d + t];
      q_out[out_idx] = bfloat(qs[t] * c - qs[t + half_d] * s);
      q_out[out_idx + half_d] = bfloat(qs[t + half_d] * c + qs[t] * s);
      k_out[out_idx] = bfloat(ks[t] * c - ks[t + half_d] * s);
      k_out[out_idx + half_d] = bfloat(ks[t + half_d] * c + ks[t] * s);
    }
  }
}

// Vision full bidirectional attention over one image's patches (grid (heads, patches)).
[[kernel, max_total_threads_per_threadgroup(64)]] void glv_attn_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint h = tg.x;
  const uint p = tg.y;
  const uint D = a.head_dim;
  if (h >= a.heads || p >= a.patches) return;
  threadgroup float qv[64], kv[64], sc_buf[2];
  if (t < D) qv[t] = float(q[(ulong(p) * a.heads + h) * D + t]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m = -INFINITY;
  float l = 0.0f;
  float acc = 0.0f;
  for (uint j = 0u; j < a.patches; ++j) {
    if (t < D) kv[t] = float(k[(ulong(j) * a.heads + h) * D + t]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float dot_v = 0.0f;
      for (uint d = 0u; d < D; ++d) dot_v = fma(qv[d], kv[d], dot_v);
      sc_buf[0] = dot_v * a.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < D) {
      const float sc = sc_buf[0];
      const float mn = max(m, sc);
      const float corr = precise::exp(m - mn);
      const float e = precise::exp(sc - mn);
      l = fma(l, corr, e);
      acc = fma(e, float(v[(ulong(j) * a.heads + h) * D + t]), acc * corr);
      m = mn;
    }
  }
  if (t < D) out[(ulong(p) * a.heads + h) * D + t] = bfloat(precise::divide(acc, l));
}

// Reorder 2x2 merged patches [T_tok, 2, 2, H] -> [T_tok, H, 2, 2] for Conv2d(k=2, s=2) downsample linear.
[[kernel, max_total_threads_per_threadgroup(256)]] void glv_merge_reorder_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint tok = tg.y;
  const uint idx = tg.x * 256u + t;
  const uint width = dims.y * dims.z;
  if (tok >= dims.x || idx >= width) return;
  const uint h = idx / dims.z;
  const uint m = idx % dims.z;
  dst[ulong(tok) * width + idx] = src[(ulong(tok) * dims.z + m) * dims.y + h];
}
