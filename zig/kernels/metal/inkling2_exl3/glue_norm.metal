//! Exact sp_norm RMSNorm from BF16 and register-cached fused ungated AR -> RMSNorm (<= 200 B TG).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant float INKN_EPS = 1e-6f;
constant float INKN_AR_SCALE = 0x1.555556p-6f;
constant uint INKN_H = 2304u;

struct InkNormBf16Args { uint rows; };
struct InkArNormArgs { uint sources, queries, rows; };
struct InkAttnPartialArNormArgs { uint rows, sources, boundary; };
struct InkMlpPartialArNormArgs { uint rows, sources; };

inline float inkn_norm_inv(float ss, uint t, uint lane, threadgroup float* part) {
  const float reduced = simd_sum(ss);
  if (lane == 0u) part[t / 32u] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  return precise::rsqrt(precise::divide(total, 2304.0f) + INKN_EPS);
}

inline void inkn_ar_softmax(uint sources, uint t, threadgroup const float* dots, threadgroup float* weights) {
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < sources; ++s) {
      float dot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot += dots[s * 8u + j];
      weights[s] = dot * INKN_AR_SCALE;
      peak = max(peak, weights[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < sources; ++s) {
      weights[s] = precise::exp(weights[s] - peak);
      den += weights[s];
    }
    for (uint s = 0u; s < sources; ++s) weights[s] = precise::divide(weights[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Finishes AR dot, softmax, mix, and sp_norm directly from register-staged blocks and partial (0 extra reads).
inline void inkn_finish_ar_norm_regs(
    const thread bfloat blk_regs[4][9], thread float partial_regs[9],
    const device float* query, const device bfloat* norm_w, device bfloat* out,
    uint sources, uint t, uint lane,
    threadgroup float* red, threadgroup float* means, threadgroup float* weights) {
  float dot_acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float qv = query[d];
    for (uint s = 0u; s + 1u < sources; ++s) dot_acc[s] += qv * (float(blk_regs[s][k]) * means[s]);
    dot_acc[sources - 1u] += qv * (partial_regs[k] * means[sources - 1u]);
  }
  for (uint s = 0u; s < sources; ++s) {
    const float reduced = simd_sum(dot_acc[s]);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inkn_ar_softmax(sources, t, red, weights);
  float ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    float acc = 0.0f;
    for (uint s = 0u; s + 1u < sources; ++s) acc += weights[s] * (float(blk_regs[s][k]) * means[s]);
    acc += weights[sources - 1u] * (partial_regs[k] * means[sources - 1u]);
    partial_regs[k] = acc;
    ss = fma(acc, acc, ss);
  }
  const float inv = inkn_norm_inv(ss, t, lane, red);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    out[d] = bfloat(float(norm_w[d]) * (partial_regs[k] * inv));
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_norm_bf16(
    const device bfloat* x [[buffer(0)]], const device bfloat* norm_w [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant InkNormBf16Args& a [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device bfloat* x_row = x + size_t(row) * INKN_H;
  device bfloat* out_row = out + size_t(row) * INKN_H;
  float norm_vals[9];
  float ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const float v = float(x_row[t + k * 256u]);
    norm_vals[k] = v;
    ss = fma(v, v, ss);
  }
  threadgroup float red[8];
  const float norm_inv = inkn_norm_inv(ss, t, lane, red);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    out_row[d] = bfloat(float(norm_w[d]) * (norm_vals[k] * norm_inv));
  }
}

// Single-pass register-staged AR -> RMSNorm: 1 read of blocks, partial, and query across all rows (1..2048).
template <typename P>
inline void inkn_ar_norm_t(
    const device bfloat* all_blocks, const device P* all_partial, const device float* queries,
    const device bfloat* nw0, const device bfloat* nw1, const device bfloat* nw2,
    device bfloat* out0, device bfloat* out1, device bfloat* out2,
    constant InkArNormArgs& a, uint t, uint2 tg, uint lane,
    threadgroup float* red, threadgroup float* means, threadgroup float* weights) {
  const uint q = tg.x, row = tg.y;
  if (q >= a.queries || row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * INKN_H;
  const device P* partial = all_partial + size_t(row) * INKN_H;
  bfloat blk_regs[4][9];
  float partial_regs[9];
  for (uint s = 0u; s + 1u < a.sources; ++s) {
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const bfloat bv = blocks[size_t(s) * INKN_H + t + k * 256u];
      blk_regs[s][k] = bv;
      const float v = float(bv);
      ss += v * v;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  {
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float v = float(partial[t + k * 256u]);
      partial_regs[k] = v;
      ss += v * v;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[(a.sources - 1u) * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < a.sources; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
      means[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKN_EPS);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* query = queries + size_t(q) * INKN_H;
  const device bfloat* nw = (q == 0u) ? nw0 : ((q == 1u) ? nw1 : nw2);
  device bfloat* out = ((q == 0u) ? out0 : ((q == 1u) ? out1 : out2)) + size_t(row) * INKN_H;
  inkn_finish_ar_norm_regs(blk_regs, partial_regs, query, nw, out, a.sources, t, lane, red, means, weights);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_norm_reg(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]], device bfloat* out2 [[buffer(8)]],
    constant InkArNormArgs& a [[buffer(9)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[40], means[5], weights[5];
  inkn_ar_norm_t<float>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, tg, lane, red, means, weights);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_bf16_norm_reg(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]], device bfloat* out2 [[buffer(8)]],
    constant InkArNormArgs& a [[buffer(9)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[40], means[5], weights[5];
  inkn_ar_norm_t<bfloat>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, tg, lane, red, means, weights);
}

// Fuses attention_partial + single-query AR + RMSNorm when attn_conv is materialized (FUSE_MLP_POST=0).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_attn_partial_ar_norm(
    const device bfloat* p [[buffer(0)]], const device bfloat* attn_conv [[buffer(1)]],
    device bfloat* blocks [[buffer(2)]], device float* partial [[buffer(3)]],
    const device float* query [[buffer(4)]], const device bfloat* norm_w [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant InkAttnPartialArNormArgs& a [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 5u || a.boundary > 4u) return;
  const device bfloat* p_row = p + size_t(row) * INKN_H;
  const device bfloat* x_row = attn_conv + size_t(row) * INKN_H;
  device bfloat* blocks_row = blocks + size_t(row) * 4u * INKN_H;
  device float* partial_row = partial + size_t(row) * INKN_H;
  device bfloat* out_row = out + size_t(row) * INKN_H;
  bfloat blk_regs[4][9];
  float partial_regs[9];
  threadgroup float red[40], means[5], weights[5];
  float part_ss = 0.0f;
  float block_ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float x = float(x_row[d]);
    float val;
    if (a.boundary != 0u) {
      const bfloat pb = p_row[d];
      blk_regs[a.boundary - 1u][k] = pb;
      blocks_row[size_t(a.boundary - 1u) * INKN_H + d] = pb;
      const float pv = float(pb);
      block_ss += pv * pv;
      val = x;
    } else {
      val = float(p_row[d]) + x;
    }
    partial_row[d] = val;
    partial_regs[k] = val;
    part_ss += val * val;
  }
  for (uint s = 0u; s + 1u < a.sources; ++s) {
    if (a.boundary != 0u && s == a.boundary - 1u) {
      const float reduced = simd_sum(block_ss);
      if (lane == 0u) red[s * 8u + t / 32u] = reduced;
      continue;
    }
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const bfloat bv = blocks_row[size_t(s) * INKN_H + t + k * 256u];
      blk_regs[s][k] = bv;
      const float v = float(bv);
      ss += v * v;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  {
    const float reduced = simd_sum(part_ss);
    if (lane == 0u) red[(a.sources - 1u) * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < a.sources; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
      means[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKN_EPS);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inkn_finish_ar_norm_regs(blk_regs, partial_regs, query, norm_w, out_row, a.sources, t, lane, red, means, weights);
}

// Fuses mlp_partial + single-query AR + RMSNorm when mlp_conv is materialized (FUSE_MLP_POST=0).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_mlp_partial_ar_norm(
    const device float* partial_in [[buffer(0)]], const device bfloat* mlp_conv [[buffer(1)]],
    const device bfloat* blocks [[buffer(2)]], const device float* query [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]], device bfloat* p_out [[buffer(5)]],
    device bfloat* norm_out [[buffer(6)]], constant InkMlpPartialArNormArgs& a [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device float* pin = partial_in + size_t(row) * INKN_H;
  const device bfloat* conv = mlp_conv + size_t(row) * INKN_H;
  const device bfloat* blocks_row = blocks + size_t(row) * 4u * INKN_H;
  device bfloat* p_row = p_out + size_t(row) * INKN_H;
  device bfloat* out_row = norm_out + size_t(row) * INKN_H;
  bfloat blk_regs[4][9];
  float partial_regs[9];
  threadgroup float red[40], means[5], weights[5];
  for (uint s = 0u; s + 1u < a.sources; ++s) {
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const bfloat bv = blocks_row[size_t(s) * INKN_H + t + k * 256u];
      blk_regs[s][k] = bv;
      const float v = float(bv);
      ss += v * v;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  {
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = t + k * 256u;
      const bfloat next_p = bfloat(pin[d] + float(conv[d]));
      const float widened = float(next_p);
      p_row[d] = next_p;
      partial_regs[k] = widened;
      ss += widened * widened;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[(a.sources - 1u) * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < a.sources; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
      means[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKN_EPS);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inkn_finish_ar_norm_regs(blk_regs, partial_regs, query, norm_w, out_row, a.sources, t, lane, red, means, weights);
}
