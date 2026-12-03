//! Wide-prompt direct static attn-conv + partial + AR (+ ungated norm) kernels (200 B TG, 0-ULP).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant float INKCR_EPS = 1e-6f;
constant float INKCR_AR_SCALE = 0x1.555556p-6f;
constant uint INKCR_H = 2304u;

struct InkConvResArgs { uint rows, sources, boundary, pad; };

inline bfloat inkcr_tap(const device bfloat* hist, const device bfloat* raw, uint idx, uint c) {
  return idx < 3u ? hist[size_t(idx) * INKCR_H + c] : raw[size_t(idx - 3u) * INKCR_H + c];
}

inline float inkcr_norm_inv(float ss, uint t, uint lane, threadgroup float* part) {
  const float reduced = simd_sum(ss);
  if (lane == 0u) part[t / 32u] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  return precise::rsqrt(precise::divide(total, 2304.0f) + INKCR_EPS);
}

inline void inkcr_ar_softmax(uint sources, uint t, threadgroup const float* dots, threadgroup float* weights) {
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < sources; ++s) {
      float dot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot += dots[s * 8u + j];
      weights[s] = dot * INKCR_AR_SCALE;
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

// Computes direct 4-tap attn conv + partial (+ boundary block) in registers and reduces all source norms.
inline void inkcr_conv_partial_stage(
    const device bfloat* hist, const device bfloat* raw, const device bfloat* conv_w,
    const device bfloat* p_row, device bfloat* blocks_row, device float* partial_row,
    uint row, uint sources, uint boundary, uint t, uint lane,
    thread bfloat blk_regs[4][9], thread float partial_regs[9],
    threadgroup float* red, threadgroup float* means) {
  const float inv_s5 = precise::sqrt(5.0f);
  float part_ss = 0.0f;
  float block_ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const bfloat t0 = inkcr_tap(hist, raw, row + 0u, d);
    const bfloat t1 = inkcr_tap(hist, raw, row + 1u, d);
    const bfloat t2 = inkcr_tap(hist, raw, row + 2u, d);
    const bfloat t3 = raw[size_t(row) * INKCR_H + d];
    float sum = float(t3);
    sum += float(conv_w[size_t(d) * 4u + 0u]) * float(t0);
    sum += float(conv_w[size_t(d) * 4u + 1u]) * float(t1);
    sum += float(conv_w[size_t(d) * 4u + 2u]) * float(t2);
    sum += float(conv_w[size_t(d) * 4u + 3u]) * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, inv_s5));
    const float x = float(conv_bf);
    float val;
    if (boundary != 0u) {
      const bfloat pb = p_row[d];
      blk_regs[boundary - 1u][k] = pb;
      blocks_row[size_t(boundary - 1u) * INKCR_H + d] = pb;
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
  for (uint s = 0u; s + 1u < sources; ++s) {
    if (boundary != 0u && s == boundary - 1u) {
      const float reduced = simd_sum(block_ss);
      if (lane == 0u) red[s * 8u + t / 32u] = reduced;
      continue;
    }
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const bfloat bv = blocks_row[size_t(s) * INKCR_H + t + k * 256u];
      blk_regs[s][k] = bv;
      const float v = float(bv);
      ss += v * v;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  {
    const float reduced = simd_sum(part_ss);
    if (lane == 0u) red[(sources - 1u) * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < sources; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
      means[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKCR_EPS);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fuses direct attn conv + attention_partial + single-query AR + mlp_norm on ungated wide prefill visits (200 B TG).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_conv_direct_attn_partial_ar_norm(
    const device bfloat* hist [[buffer(0)]], const device bfloat* raw [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]], const device bfloat* p_in [[buffer(3)]],
    device bfloat* blocks [[buffer(4)]], device float* partial [[buffer(5)]],
    const device float* query [[buffer(6)]], const device bfloat* norm_w [[buffer(7)]],
    device bfloat* norm_out [[buffer(8)]], constant InkConvResArgs& a [[buffer(9)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device bfloat* p_row = p_in + size_t(row) * INKCR_H;
  device bfloat* blocks_row = blocks + size_t(row) * 4u * INKCR_H;
  device float* partial_row = partial + size_t(row) * INKCR_H;
  device bfloat* out_row = norm_out + size_t(row) * INKCR_H;
  bfloat blk_regs[4][9];
  float partial_regs[9];
  threadgroup float red[40], means[5], weights[5];
  inkcr_conv_partial_stage(hist, raw, conv_w, p_row, blocks_row, partial_row, row, a.sources, a.boundary,
                           t, lane, blk_regs, partial_regs, red, means);
  float dot_acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float qv = query[d];
    for (uint s = 0u; s + 1u < a.sources; ++s) dot_acc[s] += qv * (float(blk_regs[s][k]) * means[s]);
    dot_acc[a.sources - 1u] += qv * (partial_regs[k] * means[a.sources - 1u]);
  }
  for (uint s = 0u; s < a.sources; ++s) {
    const float reduced = simd_sum(dot_acc[s]);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inkcr_ar_softmax(a.sources, t, red, weights);
  float ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    float acc = 0.0f;
    for (uint s = 0u; s + 1u < a.sources; ++s) acc += weights[s] * (float(blk_regs[s][k]) * means[s]);
    acc += weights[a.sources - 1u] * (partial_regs[k] * means[a.sources - 1u]);
    partial_regs[k] = acc;
    ss = fma(acc, acc, ss);
  }
  const float inv = inkcr_norm_inv(ss, t, lane, red);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    out_row[d] = bfloat(float(norm_w[d]) * (partial_regs[k] * inv));
  }
}

// Fuses direct attn conv + attention_partial + single-query AR on gated wide prefill visits (200 B TG).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_conv_direct_attn_partial_ar(
    const device bfloat* hist [[buffer(0)]], const device bfloat* raw [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]], const device bfloat* p_in [[buffer(3)]],
    device bfloat* blocks [[buffer(4)]], device float* partial [[buffer(5)]],
    const device float* query [[buffer(6)]], device float* ar_out [[buffer(7)]],
    constant InkConvResArgs& a [[buffer(8)]], uint t [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device bfloat* p_row = p_in + size_t(row) * INKCR_H;
  device bfloat* blocks_row = blocks + size_t(row) * 4u * INKCR_H;
  device float* partial_row = partial + size_t(row) * INKCR_H;
  device float* out_row = ar_out + size_t(row) * INKCR_H;
  bfloat blk_regs[4][9];
  float partial_regs[9];
  threadgroup float red[40], means[5], weights[5];
  inkcr_conv_partial_stage(hist, raw, conv_w, p_row, blocks_row, partial_row, row, a.sources, a.boundary,
                           t, lane, blk_regs, partial_regs, red, means);
  float dot_acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float qv = query[d];
    for (uint s = 0u; s + 1u < a.sources; ++s) dot_acc[s] += qv * (float(blk_regs[s][k]) * means[s]);
    dot_acc[a.sources - 1u] += qv * (partial_regs[k] * means[a.sources - 1u]);
  }
  for (uint s = 0u; s < a.sources; ++s) {
    const float reduced = simd_sum(dot_acc[s]);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  inkcr_ar_softmax(a.sources, t, red, weights);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    float acc = 0.0f;
    for (uint s = 0u; s + 1u < a.sources; ++s) acc += weights[s] * (float(blk_regs[s][k]) * means[s]);
    acc += weights[a.sources - 1u] * (partial_regs[k] * means[a.sources - 1u]);
    out_row[d] = acc;
  }
}
