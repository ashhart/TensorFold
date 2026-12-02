//! High-grid decode attention prep kernels: Q=1/3 arMix, ungated arBf16Norm, layer0 norm, fused gates (0-ULP).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint P10_H = 2304u;
constant constexpr float P10_EPS = 1e-6f;
constant constexpr float P10_AR_SCALE = 0x1.555556p-6f;

struct InkW10PrepArArgs {
  uint sources, queries, rows, vec4;
};

struct InkW10PrepGateArgs {
  uint sources, queries, rows, m_stride;
  uint scratch_stride, pad0, pad1, pad2;
};

// Single-read AR source stats for Q=1 or Q=3 (256 thr, 100 B TG, (sources, rows) TGs, 0-ULP).
template <typename P>
inline void p10_ar_src_t(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float* queries, device float2* cells,
    constant InkW10PrepArArgs& a, uint t, uint2 tg, uint lane,
    threadgroup float* red, threadgroup float* mean_s) {
  const uint s = tg.x, row = tg.y;
  if (s >= a.sources || row >= a.rows || a.sources > 5u) return;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * P10_H;
  const device P* partial = all_partial + size_t(row) * P10_H;
  float val[9];
  float ss = 0.0f;
  const bool is_part = (s + 1u == a.sources);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float x = is_part ? float(partial[d]) : float(blocks[size_t(s) * P10_H + d]);
    val[k] = x;
    ss += x * x;
  }
  const float r0 = simd_sum(ss);
  if (lane == 0u) red[t >> 5u] = r0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[j];
    mean_s[0] = precise::rsqrt(precise::divide(tot, 2304.0f) + P10_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m = mean_s[0];
  if (a.queries == 1u) {
    float d0 = 0.0f;
    for (uint k = 0u; k < 9u; ++k) d0 += queries[t + k * 256u] * (val[k] * m);
    const float rd = simd_sum(d0);
    if (lane == 0u) red[t >> 5u] = rd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float tot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) tot += red[j];
      cells[size_t(row) * 5u + s] = float2(m, tot * P10_AR_SCALE);
    }
    return;
  }
  const device float* q0 = queries;
  const device float* q1 = queries + P10_H;
  const device float* q2 = queries + 2u * P10_H;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float z = val[k] * m;
    d0 += q0[d] * z;
    d1 += q1[d] * z;
    d2 += q2[d] * z;
  }
  const float rd0 = simd_sum(d0), rd1 = simd_sum(d1), rd2 = simd_sum(d2);
  if (lane == 0u) { red[t >> 5u] = rd0; red[8u + (t >> 5u)] = rd1; red[16u + (t >> 5u)] = rd2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 3u) {
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[t * 8u + j];
    cells[(size_t(t) * a.rows + row) * 5u + s] = float2(m, tot * P10_AR_SCALE);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_w10_ar_src(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float2* cells [[buffer(3)]],
    constant InkW10PrepArArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[24], mean_s[1];
  p10_ar_src_t<float>(all_blocks, all_partial, queries, cells, a, t, tg, lane, red, mean_s);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_w10_ar_src_bf16(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float2* cells [[buffer(3)]],
    constant InkW10PrepArArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[24], mean_s[1];
  p10_ar_src_t<bfloat>(all_blocks, all_partial, queries, cells, a, t, tg, lane, red, mean_s);
}

// High-grid vectorized Q=1 AR mix (32 thr, 0 B TG, (72,rows) scalar or (18,rows) vec4, 0-ULP).
template <typename P>
inline void p10_ar_mix_q1_t(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float2* cells, device float* all_out,
    constant InkW10PrepArArgs& a, uint2 tg, uint lane) {
  const uint row = tg.y;
  if (row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device float2* cell = cells + size_t(row) * 5u;
  float means[5], wts[5];
  if (lane == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      means[s] = cell[s].x;
      wts[s] = cell[s].y;
      peak = max(peak, wts[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) { wts[s] = precise::exp(wts[s] - peak); den += wts[s]; }
    for (uint s = 0u; s < a.sources; ++s) wts[s] = precise::divide(wts[s], den);
  }
  for (uint s = 0u; s < a.sources; ++s) {
    means[s] = simd_broadcast(means[s], 0u);
    wts[s] = simd_broadcast(wts[s], 0u);
  }
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * P10_H;
  const device P* partial = all_partial + size_t(row) * P10_H;
  device float* dst = all_out + size_t(row) * P10_H;
  if (a.vec4 != 0u) {
    const uint d0 = tg.x * 128u + lane * 4u;
    if (d0 >= P10_H) return;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s + 1u < a.sources; ++s) {
      const float4 x = float4(*(const device bfloat4*)(blocks + size_t(s) * P10_H + d0)) * means[s];
      acc += wts[s] * x;
    }
    const float4 xp = float4(*(const device vec<P, 4>*)(partial + d0)) * means[a.sources - 1u];
    acc += wts[a.sources - 1u] * xp;
    *(device float4*)(dst + d0) = acc;
    return;
  }
  const uint d = tg.x * 32u + lane;
  if (d >= P10_H) return;
  float acc = 0.0f;
  for (uint s = 0u; s + 1u < a.sources; ++s) acc += wts[s] * (float(blocks[size_t(s) * P10_H + d]) * means[s]);
  acc += wts[a.sources - 1u] * (float(partial[d]) * means[a.sources - 1u]);
  dst[d] = acc;
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_ar_mix_q1(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkW10PrepArArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  p10_ar_mix_q1_t<float>(all_blocks, all_partial, cells, all_out, a, tg, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_ar_mix_q1_bf16(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkW10PrepArArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  p10_ar_mix_q1_t<bfloat>(all_blocks, all_partial, cells, all_out, a, tg, lane);
}

// High-grid fused Q=3 AR mix: reads blocks+partial ONCE for all 3 queries (32 thr, 0 B TG, 3x less DRAM, 0-ULP).
template <typename P>
inline void p10_ar_mix_q3_t(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float2* cells, device float* all_out,
    constant InkW10PrepArArgs& a, uint2 tg, uint lane) {
  const uint row = tg.y;
  if (row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  float lm[5], lw[5];
  if (lane < 3u) {
    const device float2* cell = cells + (size_t(lane) * a.rows + row) * 5u;
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      lm[s] = cell[s].x;
      lw[s] = cell[s].y;
      peak = max(peak, lw[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) { lw[s] = precise::exp(lw[s] - peak); den += lw[s]; }
    for (uint s = 0u; s < a.sources; ++s) lw[s] = precise::divide(lw[s], den);
  }
  float means[5], w0[5], w1[5], w2[5];
  for (uint s = 0u; s < a.sources; ++s) {
    means[s] = simd_broadcast(lm[s], 0u);
    w0[s] = simd_broadcast(lw[s], 0u);
    w1[s] = simd_broadcast(lw[s], 1u);
    w2[s] = simd_broadcast(lw[s], 2u);
  }
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * P10_H;
  const device P* partial = all_partial + size_t(row) * P10_H;
  device float* out0 = all_out + size_t(row) * P10_H;
  device float* out1 = all_out + (size_t(a.rows) + row) * P10_H;
  device float* out2 = all_out + (size_t(2u) * a.rows + row) * P10_H;
  if (a.vec4 != 0u) {
    const uint d0 = tg.x * 128u + lane * 4u;
    if (d0 >= P10_H) return;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f);
    for (uint s = 0u; s + 1u < a.sources; ++s) {
      const float4 x = float4(*(const device bfloat4*)(blocks + size_t(s) * P10_H + d0)) * means[s];
      acc0 += w0[s] * x;
      acc1 += w1[s] * x;
      acc2 += w2[s] * x;
    }
    const float4 xp = float4(*(const device vec<P, 4>*)(partial + d0)) * means[a.sources - 1u];
    acc0 += w0[a.sources - 1u] * xp;
    acc1 += w1[a.sources - 1u] * xp;
    acc2 += w2[a.sources - 1u] * xp;
    *(device float4*)(out0 + d0) = acc0;
    *(device float4*)(out1 + d0) = acc1;
    *(device float4*)(out2 + d0) = acc2;
    return;
  }
  const uint d = tg.x * 32u + lane;
  if (d >= P10_H) return;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
  for (uint s = 0u; s + 1u < a.sources; ++s) {
    const float x = float(blocks[size_t(s) * P10_H + d]) * means[s];
    acc0 += w0[s] * x;
    acc1 += w1[s] * x;
    acc2 += w2[s] * x;
  }
  const float xp = float(partial[d]) * means[a.sources - 1u];
  acc0 += w0[a.sources - 1u] * xp;
  acc1 += w1[a.sources - 1u] * xp;
  acc2 += w2[a.sources - 1u] * xp;
  out0[d] = acc0;
  out1[d] = acc1;
  out2[d] = acc2;
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_ar_mix_q3(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkW10PrepArArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  p10_ar_mix_q3_t<float>(all_blocks, all_partial, cells, all_out, a, tg, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_ar_mix_q3_bf16(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkW10PrepArArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  p10_ar_mix_q3_t<bfloat>(all_blocks, all_partial, cells, all_out, a, tg, lane);
}

// 1-launch parallel-source ungated AR(BF16) + RMSNorm for Q=1,3 (560 B TG, 1024 thr, 0-ULP).
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_w10_ar_bf16_norm_par(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]],
    device bfloat* out2 [[buffer(8)]], constant InkW10PrepArArgs& a [[buffer(9)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 5u || a.queries == 0u || a.queries > 3u) return;
  threadgroup float tg_buf[140];
  threadgroup float* red = tg_buf;
  threadgroup float* means = tg_buf + 120u;
  threadgroup float* w_ar = tg_buf + 125u;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * P10_H;
  const device bfloat* partial = all_partial + size_t(row) * P10_H;
  const uint s_grp = t >> 8u;
  const uint lt = t & 255u;
  const uint lsg = sg & 7u;
  float val[9];
  if (s_grp < a.sources) {
    float ss = 0.0f;
    const bool is_part = (s_grp + 1u == a.sources);
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      const float v = is_part ? float(partial[d]) : float(blocks[size_t(s_grp) * P10_H + d]);
      val[k] = v;
      ss += v * v;
    }
    const float r = simd_sum(ss);
    if (lane == 0u) red[s_grp * 8u + lsg] = r;
  }
  float val4[9];
  if (a.sources == 5u && s_grp == 0u) {
    float ss4 = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float v = float(partial[lt + k * 256u]);
      val4[k] = v;
      ss4 += v * v;
    }
    const float r4 = simd_sum(ss4);
    if (lane == 0u) red[4u * 8u + lsg] = r4;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < a.sources) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += red[t * 8u + j];
    means[t] = precise::rsqrt(precise::divide(ss, 2304.0f) + P10_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp < a.sources) {
    const float m = means[s_grp];
    for (uint q = 0u; q < a.queries; ++q) {
      const device float* qr = queries + size_t(q) * P10_H;
      float dt = 0.0f;
      for (uint k = 0u; k < 9u; ++k) dt += qr[lt + k * 256u] * (val[k] * m);
      const float r = simd_sum(dt);
      if (lane == 0u) red[(q * 5u + s_grp) * 8u + lsg] = r;
    }
  }
  if (a.sources == 5u && s_grp == 0u) {
    const float m = means[4u];
    for (uint q = 0u; q < a.queries; ++q) {
      const device float* qr = queries + size_t(q) * P10_H;
      float dt = 0.0f;
      for (uint k = 0u; k < 9u; ++k) dt += qr[lt + k * 256u] * (val4[k] * m);
      const float r = simd_sum(dt);
      if (lane == 0u) red[(q * 5u + 4u) * 8u + lsg] = r;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < a.queries) {
    const uint q = t;
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      float dot_s = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot_s += red[(q * 5u + s) * 8u + j];
      w_ar[q * 5u + s] = dot_s * P10_AR_SCALE;
      peak = max(peak, w_ar[q * 5u + s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) {
      w_ar[q * 5u + s] = precise::exp(w_ar[q * 5u + s] - peak);
      den += w_ar[q * 5u + s];
    }
    for (uint s = 0u; s < a.sources; ++s) w_ar[q * 5u + s] = precise::divide(w_ar[q * 5u + s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mix_v[9];
  if (s_grp < a.queries) {
    const uint q = s_grp;
    const threadgroup float* wq = w_ar + q * 5u;
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      float acc = 0.0f;
      for (uint s = 0u; s + 1u < a.sources; ++s) {
        const float sv = (s == s_grp) ? val[k] : float(blocks[size_t(s) * P10_H + d]);
        acc += wq[s] * (sv * means[s]);
      }
      const float pv = (a.sources == 5u && s_grp == 0u) ? val4[k] : ((s_grp + 1u == a.sources) ? val[k] : float(partial[d]));
      acc += wq[a.sources - 1u] * (pv * means[a.sources - 1u]);
      mix_v[k] = acc;
      ss = fma(acc, acc, ss);
    }
    const float r = simd_sum(ss);
    if (lane == 0u) red[q * 8u + lsg] = r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp < a.queries) {
    const uint q = s_grp;
    float total = 0.0f;
    for (uint j = 0u; j < 8u; ++j) total += red[q * 8u + j];
    const float inv = precise::rsqrt(precise::divide(total, 2304.0f) + P10_EPS);
    const device bfloat* nw = (q == 0u) ? nw0 : ((q == 1u) ? nw1 : nw2);
    device bfloat* yr = ((q == 0u) ? out0 : ((q == 1u) ? out1 : out2)) + size_t(row) * P10_H;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      yr[d] = bfloat(float(nw[d]) * (mix_v[k] * inv));
    }
  }
}

// Layer-0 BF16 -> BF16 RMSNorm (32 B TG, 256 thr, rows TGs, 0-ULP).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_w10_norm_bf16(
    const device bfloat* x [[buffer(0)]], const device bfloat* nw [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant InkW10PrepArArgs& a [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device bfloat* xr = x + size_t(row) * P10_H;
  device bfloat* yr = out + size_t(row) * P10_H;
  float val[9];
  float ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const float v = float(xr[t + k * 256u]);
    val[k] = v;
    ss = fma(v, v, ss);
  }
  threadgroup float part[8];
  const float red = simd_sum(ss);
  if (lane == 0u) part[t >> 5u] = red;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  const float inv = precise::rsqrt(precise::divide(total, 2304.0f) + P10_EPS);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    yr[d] = bfloat(float(nw[d]) * (val[k] * inv));
  }
}

// 1-launch parallel-source gated attn AR(BF16) + s.ar + h & m0..2 RMSNorm into loop.normalized (560 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_w10_ar_mix_gates_par(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    device float* ar_out [[buffer(6)]], device bfloat* normalized [[buffer(7)]],
    constant InkW10PrepGateArgs& a [[buffer(8)]], uint t [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 5u || (a.queries != 1u && a.queries != 3u)) return;
  threadgroup float tg_buf[140];
  threadgroup float* red = tg_buf;
  threadgroup float* means = tg_buf + 120u;
  threadgroup float* w_ar = tg_buf + 125u;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * P10_H;
  const device bfloat* partial = all_partial + size_t(row) * P10_H;
  const uint s_grp = t >> 8u;
  const uint lt = t & 255u;
  const uint lsg = sg & 7u;
  float val[9];
  if (s_grp < a.sources) {
    float ss = 0.0f;
    const bool is_part = (s_grp + 1u == a.sources);
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      const float v = is_part ? float(partial[d]) : float(blocks[size_t(s_grp) * P10_H + d]);
      val[k] = v;
      ss += v * v;
    }
    const float r = simd_sum(ss);
    if (lane == 0u) red[s_grp * 8u + lsg] = r;
  }
  float val4[9];
  if (a.sources == 5u && s_grp == 0u) {
    float ss4 = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float v = float(partial[lt + k * 256u]);
      val4[k] = v;
      ss4 += v * v;
    }
    const float r4 = simd_sum(ss4);
    if (lane == 0u) red[4u * 8u + lsg] = r4;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < a.sources) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += red[t * 8u + j];
    means[t] = precise::rsqrt(precise::divide(ss, 2304.0f) + P10_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp < a.sources) {
    const float m = means[s_grp];
    for (uint q = 0u; q < a.queries; ++q) {
      const device float* qr = queries + size_t(q) * P10_H;
      float dt = 0.0f;
      for (uint k = 0u; k < 9u; ++k) dt += qr[lt + k * 256u] * (val[k] * m);
      const float r = simd_sum(dt);
      if (lane == 0u) red[(q * 5u + s_grp) * 8u + lsg] = r;
    }
  }
  if (a.sources == 5u && s_grp == 0u) {
    const float m = means[4u];
    for (uint q = 0u; q < a.queries; ++q) {
      const device float* qr = queries + size_t(q) * P10_H;
      float dt = 0.0f;
      for (uint k = 0u; k < 9u; ++k) dt += qr[lt + k * 256u] * (val4[k] * m);
      const float r = simd_sum(dt);
      if (lane == 0u) red[(q * 5u + 4u) * 8u + lsg] = r;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < a.queries) {
    const uint q = t;
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      float dot_s = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot_s += red[(q * 5u + s) * 8u + j];
      w_ar[q * 5u + s] = dot_s * P10_AR_SCALE;
      peak = max(peak, w_ar[q * 5u + s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) {
      w_ar[q * 5u + s] = precise::exp(w_ar[q * 5u + s] - peak);
      den += w_ar[q * 5u + s];
    }
    for (uint s = 0u; s < a.sources; ++s) w_ar[q * 5u + s] = precise::divide(w_ar[q * 5u + s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.queries == 1u) {
    float reg[9];
    if (s_grp == 0u) {
      device float* ar_dst = ar_out + size_t(row) * P10_H;
      float h_ss = 0.0f;
      for (uint k = 0u; k < 9u; ++k) {
        const uint d = lt + k * 256u;
        float acc = w_ar[0] * (val[k] * means[0]);
        for (uint s = 1u; s + 1u < a.sources; ++s) acc += w_ar[s] * (float(blocks[size_t(s) * P10_H + d]) * means[s]);
        if (a.sources > 1u) {
          const float pv = (a.sources == 5u) ? val4[k] : float(partial[d]);
          acc += w_ar[a.sources - 1u] * (pv * means[a.sources - 1u]);
        }
        ar_dst[d] = acc;
        reg[k] = acc;
        h_ss += acc * acc;
      }
      const float hr = simd_sum(h_ss);
      if (lane == 0u) red[lsg] = hr;
    } else {
      const uint role = s_grp - 1u;
      const device float* mr = ((role == 0u) ? m0 : ((role == 1u) ? m1 : m2)) + size_t(row) * a.m_stride;
      float m_ss = 0.0f;
      for (uint k = 0u; k < 9u; ++k) {
        const float mx = mr[lt + k * 256u];
        reg[k] = mx;
        m_ss += mx * mx;
      }
      const float mr_s = simd_sum(m_ss);
      if (lane == 0u) red[s_grp * 8u + lsg] = mr_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[s_grp * 8u + j];
    const float inv = precise::rsqrt(precise::divide(tot, 2304.0f) + P10_EPS);
    if (s_grp == 0u) {
      device bfloat* y0 = normalized + size_t(row) * (2u * P10_H);
      device bfloat* y1 = y0 + size_t(a.scratch_stride);
      device bfloat* y2 = y1 + size_t(a.scratch_stride);
      for (uint k = 0u; k < 9u; ++k) {
        const uint d = lt + k * 256u;
        const bfloat nh = bfloat(reg[k] * inv);
        y0[d] = nh; y1[d] = nh; y2[d] = nh;
      }
    } else {
      const uint role = s_grp - 1u;
      device bfloat* ym = normalized + size_t(role) * a.scratch_stride + size_t(row) * (2u * P10_H) + P10_H;
      for (uint k = 0u; k < 9u; ++k) ym[lt + k * 256u] = bfloat(reg[k] * inv);
    }
    return;
  }
  float hv[9];
  if (s_grp < 3u) {
    const uint q = s_grp;
    const threadgroup float* wq = w_ar + q * 5u;
    device float* ar_dst = ar_out + (size_t(q) * a.rows + row) * P10_H;
    float h_ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = lt + k * 256u;
      float acc = 0.0f;
      for (uint s = 0u; s + 1u < a.sources; ++s) {
        const float sv = (s == s_grp) ? val[k] : float(blocks[size_t(s) * P10_H + d]);
        acc += wq[s] * (sv * means[s]);
      }
      const float pv = (a.sources == 5u && s_grp == 0u) ? val4[k] : ((s_grp + 1u == a.sources) ? val[k] : float(partial[d]));
      acc += wq[a.sources - 1u] * (pv * means[a.sources - 1u]);
      ar_dst[d] = acc;
      hv[k] = acc;
      h_ss += acc * acc;
    }
    const float hr = simd_sum(h_ss);
    if (lane == 0u) red[q * 8u + lsg] = hr;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp < 3u) {
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[s_grp * 8u + j];
    const float inv = precise::rsqrt(precise::divide(tot, 2304.0f) + P10_EPS);
    device bfloat* yh = normalized + size_t(s_grp) * a.scratch_stride + size_t(row) * (2u * P10_H);
    for (uint k = 0u; k < 9u; ++k) yh[lt + k * 256u] = bfloat(hv[k] * inv);
    const device float* mr = ((s_grp == 0u) ? m0 : ((s_grp == 1u) ? m1 : m2)) + size_t(row) * a.m_stride;
    float m_ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float mx = mr[lt + k * 256u];
      hv[k] = mx;
      m_ss += mx * mx;
    }
    const float mr_s = simd_sum(m_ss);
    if (lane == 0u) red[24u + s_grp * 8u + lsg] = mr_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s_grp < 3u) {
    float tot = 0.0f;
    for (uint j = 0u; j < 8u; ++j) tot += red[24u + s_grp * 8u + j];
    const float inv = precise::rsqrt(precise::divide(tot, 2304.0f) + P10_EPS);
    device bfloat* ym = normalized + size_t(s_grp) * a.scratch_stride + size_t(row) * (2u * P10_H) + P10_H;
    for (uint k = 0u; k < 9u; ++k) ym[lt + k * 256u] = bfloat(hv[k] * inv);
  }
}
