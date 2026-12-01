//! Single-TG register-cached AR, 3-way F32 RMSNorm, and wide router scorer for prefill (0-ULP FP32 exact).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint ONE_H = 2304u;
constant float ONE_EPS = 1e-6f;
constant float ONE_AR_SCALE = 0x1.555556p-6f;

struct InkOneArArgs { uint sources, queries, rows; };
struct InkOneNormArgs { uint rows, roles; };
struct InkOneRouteArgs { uint rows; };

inline float one_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline float one_norm_inv(float ss, uint t, uint lane, threadgroup float* part) {
  const float red = simd_sum(ss);
  if (lane == 0u) part[t / 32u] = red;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  return precise::rsqrt(precise::divide(total, 2304.0f) + ONE_EPS);
}

// Zero-alloca S-specialized single-TG AR (packed bfloat4 block cache, 200 B TG, 0-ULP exact).
template <typename P, uint S>
static inline __attribute__((always_inline)) void one_ar_fixed(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float* queries, device float* all_out,
    constant InkOneArArgs& a, uint t, uint row, uint lane,
    threadgroup float* red, threadgroup float* means, threadgroup float* weights) {
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * ONE_H + t;
  const device P* partial = all_partial + size_t(row) * ONE_H + t;
  const uint sg = t >> 5;
  bfloat4 bk0 = 0, bk1 = 0, bk2 = 0, bk3 = 0, bk4 = 0, bk5 = 0, bk6 = 0, bk7 = 0, bk8 = 0;
  if (S > 1u) {
    const device bfloat* b = blocks;
    float ss = 0.0f;
    #define ONE_LD0(k, bk) do { const bfloat bv = b[(k) * 256u]; bk.x = bv; const float v = float(bv); ss += v * v; } while (0)
    ONE_LD0(0u, bk0); ONE_LD0(1u, bk1); ONE_LD0(2u, bk2); ONE_LD0(3u, bk3); ONE_LD0(4u, bk4);
    ONE_LD0(5u, bk5); ONE_LD0(6u, bk6); ONE_LD0(7u, bk7); ONE_LD0(8u, bk8);
    #undef ONE_LD0
    const float rs = simd_sum(ss);
    if (lane == 0u) red[0u * 8u + sg] = rs;
  }
  if (S > 2u) {
    const device bfloat* b = blocks + ONE_H;
    float ss = 0.0f;
    #define ONE_LD1(k, bk) do { const bfloat bv = b[(k) * 256u]; bk.y = bv; const float v = float(bv); ss += v * v; } while (0)
    ONE_LD1(0u, bk0); ONE_LD1(1u, bk1); ONE_LD1(2u, bk2); ONE_LD1(3u, bk3); ONE_LD1(4u, bk4);
    ONE_LD1(5u, bk5); ONE_LD1(6u, bk6); ONE_LD1(7u, bk7); ONE_LD1(8u, bk8);
    #undef ONE_LD1
    const float rs = simd_sum(ss);
    if (lane == 0u) red[1u * 8u + sg] = rs;
  }
  if (S > 3u) {
    const device bfloat* b = blocks + 2u * ONE_H;
    float ss = 0.0f;
    #define ONE_LD2(k, bk) do { const bfloat bv = b[(k) * 256u]; bk.z = bv; const float v = float(bv); ss += v * v; } while (0)
    ONE_LD2(0u, bk0); ONE_LD2(1u, bk1); ONE_LD2(2u, bk2); ONE_LD2(3u, bk3); ONE_LD2(4u, bk4);
    ONE_LD2(5u, bk5); ONE_LD2(6u, bk6); ONE_LD2(7u, bk7); ONE_LD2(8u, bk8);
    #undef ONE_LD2
    const float rs = simd_sum(ss);
    if (lane == 0u) red[2u * 8u + sg] = rs;
  }
  if (S > 4u) {
    const device bfloat* b = blocks + 3u * ONE_H;
    float ss = 0.0f;
    #define ONE_LD3(k, bk) do { const bfloat bv = b[(k) * 256u]; bk.w = bv; const float v = float(bv); ss += v * v; } while (0)
    ONE_LD3(0u, bk0); ONE_LD3(1u, bk1); ONE_LD3(2u, bk2); ONE_LD3(3u, bk3); ONE_LD3(4u, bk4);
    ONE_LD3(5u, bk5); ONE_LD3(6u, bk6); ONE_LD3(7u, bk7); ONE_LD3(8u, bk8);
    #undef ONE_LD3
    const float rs = simd_sum(ss);
    if (lane == 0u) red[3u * 8u + sg] = rs;
  }
  const float p0 = float(partial[0u]), p1 = float(partial[256u]), p2 = float(partial[512u]);
  const float p3 = float(partial[768u]), p4 = float(partial[1024u]), p5 = float(partial[1280u]);
  const float p6 = float(partial[1536u]), p7 = float(partial[1792u]), p8 = float(partial[2048u]);
  {
    float ss = 0.0f;
    ss += p0 * p0; ss += p1 * p1; ss += p2 * p2; ss += p3 * p3; ss += p4 * p4;
    ss += p5 * p5; ss += p6 * p6; ss += p7 * p7; ss += p8 * p8;
    const float rs = simd_sum(ss);
    if (lane == 0u) red[(S - 1u) * 8u + sg] = rs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < S) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += red[t * 8u + j];
    means[t] = precise::rsqrt(precise::divide(ss, 2304.0f) + ONE_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m0 = (S > 1u) ? means[0] : 0.0f;
  const float m1 = (S > 2u) ? means[1] : 0.0f;
  const float m2 = (S > 3u) ? means[2] : 0.0f;
  const float m3 = (S > 4u) ? means[3] : 0.0f;
  const float mp = means[S - 1u];
  for (uint q = 0u; q < a.queries; ++q) {
    const device float* qr = queries + size_t(q) * ONE_H + t;
    device float* out = all_out + (size_t(q) * a.rows + row) * ONE_H + t;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, dp = 0.0f;
    #define ONE_DOT(k, bk, pk) do { \
      const float qv = qr[(k) * 256u]; \
      if (S > 1u) d0 += qv * (float(bk.x) * m0); \
      if (S > 2u) d1 += qv * (float(bk.y) * m1); \
      if (S > 3u) d2 += qv * (float(bk.z) * m2); \
      if (S > 4u) d3 += qv * (float(bk.w) * m3); \
      dp += qv * ((pk) * mp); \
    } while (0)
    ONE_DOT(0u, bk0, p0); ONE_DOT(1u, bk1, p1); ONE_DOT(2u, bk2, p2);
    ONE_DOT(3u, bk3, p3); ONE_DOT(4u, bk4, p4); ONE_DOT(5u, bk5, p5);
    ONE_DOT(6u, bk6, p6); ONE_DOT(7u, bk7, p7); ONE_DOT(8u, bk8, p8);
    #undef ONE_DOT
    if (S > 1u) { const float rs = simd_sum(d0); if (lane == 0u) red[0u * 8u + sg] = rs; }
    if (S > 2u) { const float rs = simd_sum(d1); if (lane == 0u) red[1u * 8u + sg] = rs; }
    if (S > 3u) { const float rs = simd_sum(d2); if (lane == 0u) red[2u * 8u + sg] = rs; }
    if (S > 4u) { const float rs = simd_sum(d3); if (lane == 0u) red[3u * 8u + sg] = rs; }
    { const float rs = simd_sum(dp); if (lane == 0u) red[(S - 1u) * 8u + sg] = rs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float peak = -INFINITY;
      for (uint s = 0u; s < S; ++s) {
        float dot = 0.0f;
        for (uint j = 0u; j < 8u; ++j) dot += red[s * 8u + j];
        weights[s] = dot * ONE_AR_SCALE;
        peak = max(peak, weights[s]);
      }
      float den = 0.0f;
      for (uint s = 0u; s < S; ++s) {
        weights[s] = precise::exp(weights[s] - peak);
        den += weights[s];
      }
      for (uint s = 0u; s < S; ++s) weights[s] = precise::divide(weights[s], den);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float w0 = (S > 1u) ? weights[0] : 0.0f;
    const float w1 = (S > 2u) ? weights[1] : 0.0f;
    const float w2 = (S > 3u) ? weights[2] : 0.0f;
    const float w3 = (S > 4u) ? weights[3] : 0.0f;
    const float wp = weights[S - 1u];
    #define ONE_OUT(k, bk, pk) do { \
      float acc = 0.0f; \
      if (S > 1u) acc += w0 * (float(bk.x) * m0); \
      if (S > 2u) acc += w1 * (float(bk.y) * m1); \
      if (S > 3u) acc += w2 * (float(bk.z) * m2); \
      if (S > 4u) acc += w3 * (float(bk.w) * m3); \
      acc += wp * ((pk) * mp); \
      out[(k) * 256u] = acc; \
    } while (0)
    ONE_OUT(0u, bk0, p0); ONE_OUT(1u, bk1, p1); ONE_OUT(2u, bk2, p2);
    ONE_OUT(3u, bk3, p3); ONE_OUT(4u, bk4, p4); ONE_OUT(5u, bk5, p5);
    ONE_OUT(6u, bk6, p6); ONE_OUT(7u, bk7, p7); ONE_OUT(8u, bk8, p8);
    #undef ONE_OUT
    if (q + 1u < a.queries) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <typename P>
static inline __attribute__((always_inline)) void one_ar_dispatch(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float* queries, device float* all_out,
    constant InkOneArArgs& a, uint t, uint row, uint lane,
    threadgroup float* red, threadgroup float* means, threadgroup float* weights) {
  if (row >= a.rows) return;
  switch (a.sources) {
    case 1u: one_ar_fixed<P, 1u>(all_blocks, all_partial, queries, all_out, a, t, row, lane, red, means, weights); break;
    case 2u: one_ar_fixed<P, 2u>(all_blocks, all_partial, queries, all_out, a, t, row, lane, red, means, weights); break;
    case 3u: one_ar_fixed<P, 3u>(all_blocks, all_partial, queries, all_out, a, t, row, lane, red, means, weights); break;
    case 4u: one_ar_fixed<P, 4u>(all_blocks, all_partial, queries, all_out, a, t, row, lane, red, means, weights); break;
    case 5u: one_ar_fixed<P, 5u>(all_blocks, all_partial, queries, all_out, a, t, row, lane, red, means, weights); break;
    default: break;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_reg(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkOneArArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[40], means[5], weights[5];
  one_ar_dispatch<float>(all_blocks, all_partial, queries, all_out, a, t, row, lane, red, means, weights);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_bf16_reg(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkOneArArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[40], means[5], weights[5];
  one_ar_dispatch<bfloat>(all_blocks, all_partial, queries, all_out, a, t, row, lane, red, means, weights);
}

// Single-pass zero-alloca FP32->BF16 RMSNorm over 1 or 3 roles (32 B TG, 0-ULP match to sp_norm).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_norm_f32_reg(
    const device float* in0 [[buffer(0)]], const device float* in1 [[buffer(1)]],
    const device float* in2 [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]],
    device bfloat* out2 [[buffer(8)]], constant InkOneNormArgs& a [[buffer(9)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint role = tg.x, row = tg.y;
  if (role >= a.roles || row >= a.rows) return;
  const device float* xr = ((role == 0u) ? in0 : ((role == 1u) ? in1 : in2)) + size_t(row) * ONE_H + t;
  const device bfloat* nw = ((role == 0u) ? nw0 : ((role == 1u) ? nw1 : nw2)) + t;
  device bfloat* out_r = ((role == 0u) ? out0 : ((role == 1u) ? out1 : out2)) + size_t(row) * ONE_H + t;
  const float v0 = xr[0u], v1 = xr[256u], v2 = xr[512u], v3 = xr[768u], v4 = xr[1024u];
  const float v5 = xr[1280u], v6 = xr[1536u], v7 = xr[1792u], v8 = xr[2048u];
  float ss = 0.0f;
  ss = fma(v0, v0, ss); ss = fma(v1, v1, ss); ss = fma(v2, v2, ss);
  ss = fma(v3, v3, ss); ss = fma(v4, v4, ss); ss = fma(v5, v5, ss);
  ss = fma(v6, v6, ss); ss = fma(v7, v7, ss); ss = fma(v8, v8, ss);
  threadgroup float red[8];
  const float inv = one_norm_inv(ss, t, lane, red);
  out_r[0u]    = bfloat(float(nw[0u])    * (v0 * inv));
  out_r[256u]  = bfloat(float(nw[256u])  * (v1 * inv));
  out_r[512u]  = bfloat(float(nw[512u])  * (v2 * inv));
  out_r[768u]  = bfloat(float(nw[768u])  * (v3 * inv));
  out_r[1024u] = bfloat(float(nw[1024u]) * (v4 * inv));
  out_r[1280u] = bfloat(float(nw[1280u]) * (v5 * inv));
  out_r[1536u] = bfloat(float(nw[1536u]) * (v6 * inv));
  out_r[1792u] = bfloat(float(nw[1792u]) * (v7 * inv));
  out_r[2048u] = bfloat(float(nw[2048u]) * (v8 * inv));
}

// 16-row-per-TG portable router scorer (0 B TG, 0-ULP match to tf_inkling2_router_scores).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_router_scores_wide16(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkOneRouteArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg.y * 16u;
  if (row0 >= a.rows) return;
  const uint nr = min(16u, a.rows - row0);
  const uint e = sg + 8u * tg.x;
  const device bfloat* w = weight + size_t(e) * ONE_H;
  const device bfloat* xb = x + size_t(row0) * ONE_H;
  float acc[16];
  for (uint r = 0u; r < 16u; ++r) acc[r] = 0.0f;
  if (nr == 16u) {
    for (uint i = 8u * lane; i < ONE_H; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      for (uint r = 0u; r < 16u; ++r) {
        const device bfloat* vr = xb + size_t(r) * ONE_H + i;
        const float4 v0 = float4(*(const device bfloat4*)vr);
        const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
        acc[r] += dot(w0, v0) + dot(w1, v1);
      }
    }
  } else {
    for (uint i = 8u * lane; i < ONE_H; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      for (uint r = 0u; r < nr; ++r) {
        const device bfloat* vr = xb + size_t(r) * ONE_H + i;
        const float4 v0 = float4(*(const device bfloat4*)vr);
        const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
        acc[r] += dot(w0, v0) + dot(w1, v1);
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0u) scores[size_t(row0 + r) * 128u + e] = one_sigmoid(s);
  }
}

// 8-row x 32-expert 0 B TG router scorer (8 SGs x 4 experts, static 8-row unroll, 0-ULP match).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_router_scores_8x32(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkOneRouteArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg.y * 8u;
  if (row0 >= a.rows) return;
  const uint nr = min(8u, a.rows - row0);
  const uint e0 = tg.x * 32u + sg * 4u;
  const device bfloat* xb = x + size_t(row0) * ONE_H;
  float acc[4][8];
  for (uint e = 0u; e < 4u; ++e) for (uint r = 0u; r < 8u; ++r) acc[e][r] = 0.0f;
  if (nr == 8u) {
    for (uint i = 8u * lane; i < ONE_H; i += 256u) {
      float4 w0[4], w1[4];
      #pragma clang loop unroll(full)
      for (uint e = 0u; e < 4u; ++e) {
        const device bfloat* wp = weight + size_t(e0 + e) * ONE_H + i;
        w0[e] = float4(*(const device bfloat4*)wp);
        w1[e] = float4(*(const device bfloat4*)(wp + 4u));
      }
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 8u; ++r) {
        const device bfloat* vr = xb + size_t(r) * ONE_H + i;
        const float4 v0 = float4(*(const device bfloat4*)vr);
        const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 4u; ++e) acc[e][r] += dot(w0[e], v0) + dot(w1[e], v1);
      }
    }
  } else {
    for (uint i = 8u * lane; i < ONE_H; i += 256u) {
      float4 w0[4], w1[4];
      #pragma clang loop unroll(full)
      for (uint e = 0u; e < 4u; ++e) {
        const device bfloat* wp = weight + size_t(e0 + e) * ONE_H + i;
        w0[e] = float4(*(const device bfloat4*)wp);
        w1[e] = float4(*(const device bfloat4*)(wp + 4u));
      }
      for (uint r = 0u; r < nr; ++r) {
        const device bfloat* vr = xb + size_t(r) * ONE_H + i;
        const float4 v0 = float4(*(const device bfloat4*)vr);
        const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 4u; ++e) acc[e][r] += dot(w0[e], v0) + dot(w1[e], v1);
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    device float* dst = scores + size_t(row0 + r) * 128u + e0;
    for (uint e = 0u; e < 4u; ++e) {
      const float s = simd_sum(acc[e][r]);
      if (lane == 0u) dst[e] = one_sigmoid(s);
    }
  }
}


// Zero-alloca S-specialized fused multi-query AR + RMSNorm (256 thr, 200 B TG, 0-ULP exact).
template <uint S>
static inline __attribute__((always_inline)) void one_ar_norm_fixed(
    const device bfloat* all_blocks, const device bfloat* all_partial,
    const device float* queries, const device bfloat* nw0, const device bfloat* nw1,
    const device bfloat* nw2, device bfloat* out0, device bfloat* out1, device bfloat* out2,
    constant InkOneArArgs& a, uint t, uint row, uint lane,
    threadgroup float* red, threadgroup float* means, threadgroup float* weights) {
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * ONE_H + t;
  const device bfloat* partial = all_partial + size_t(row) * ONE_H + t;
  const uint sg = t >> 5;
  bfloat4 bk0 = 0, bk1 = 0, bk2 = 0, bk3 = 0, bk4 = 0, bk5 = 0, bk6 = 0, bk7 = 0, bk8 = 0;
  if (S > 1u) {
    const device bfloat* b = blocks;
    float ss = 0.0f;
    #define ON_LD0(k, bk) do { const bfloat bv = b[(k) * 256u]; bk.x = bv; const float v = float(bv); ss += v * v; } while (0)
    ON_LD0(0u, bk0); ON_LD0(1u, bk1); ON_LD0(2u, bk2); ON_LD0(3u, bk3); ON_LD0(4u, bk4);
    ON_LD0(5u, bk5); ON_LD0(6u, bk6); ON_LD0(7u, bk7); ON_LD0(8u, bk8);
    #undef ON_LD0
    const float rs = simd_sum(ss);
    if (lane == 0u) red[0u * 8u + sg] = rs;
  }
  if (S > 2u) {
    const device bfloat* b = blocks + ONE_H;
    float ss = 0.0f;
    #define ON_LD1(k, bk) do { const bfloat bv = b[(k) * 256u]; bk.y = bv; const float v = float(bv); ss += v * v; } while (0)
    ON_LD1(0u, bk0); ON_LD1(1u, bk1); ON_LD1(2u, bk2); ON_LD1(3u, bk3); ON_LD1(4u, bk4);
    ON_LD1(5u, bk5); ON_LD1(6u, bk6); ON_LD1(7u, bk7); ON_LD1(8u, bk8);
    #undef ON_LD1
    const float rs = simd_sum(ss);
    if (lane == 0u) red[1u * 8u + sg] = rs;
  }
  if (S > 3u) {
    const device bfloat* b = blocks + 2u * ONE_H;
    float ss = 0.0f;
    #define ON_LD2(k, bk) do { const bfloat bv = b[(k) * 256u]; bk.z = bv; const float v = float(bv); ss += v * v; } while (0)
    ON_LD2(0u, bk0); ON_LD2(1u, bk1); ON_LD2(2u, bk2); ON_LD2(3u, bk3); ON_LD2(4u, bk4);
    ON_LD2(5u, bk5); ON_LD2(6u, bk6); ON_LD2(7u, bk7); ON_LD2(8u, bk8);
    #undef ON_LD2
    const float rs = simd_sum(ss);
    if (lane == 0u) red[2u * 8u + sg] = rs;
  }
  if (S > 4u) {
    const device bfloat* b = blocks + 3u * ONE_H;
    float ss = 0.0f;
    #define ON_LD3(k, bk) do { const bfloat bv = b[(k) * 256u]; bk.w = bv; const float v = float(bv); ss += v * v; } while (0)
    ON_LD3(0u, bk0); ON_LD3(1u, bk1); ON_LD3(2u, bk2); ON_LD3(3u, bk3); ON_LD3(4u, bk4);
    ON_LD3(5u, bk5); ON_LD3(6u, bk6); ON_LD3(7u, bk7); ON_LD3(8u, bk8);
    #undef ON_LD3
    const float rs = simd_sum(ss);
    if (lane == 0u) red[3u * 8u + sg] = rs;
  }
  const float p0 = float(partial[0u]), p1 = float(partial[256u]), p2 = float(partial[512u]);
  const float p3 = float(partial[768u]), p4 = float(partial[1024u]), p5 = float(partial[1280u]);
  const float p6 = float(partial[1536u]), p7 = float(partial[1792u]), p8 = float(partial[2048u]);
  {
    float ss = 0.0f;
    ss += p0 * p0; ss += p1 * p1; ss += p2 * p2; ss += p3 * p3; ss += p4 * p4;
    ss += p5 * p5; ss += p6 * p6; ss += p7 * p7; ss += p8 * p8;
    const float rs = simd_sum(ss);
    if (lane == 0u) red[(S - 1u) * 8u + sg] = rs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < S) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += red[t * 8u + j];
    means[t] = precise::rsqrt(precise::divide(ss, 2304.0f) + ONE_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m0 = (S > 1u) ? means[0] : 0.0f;
  const float m1 = (S > 2u) ? means[1] : 0.0f;
  const float m2 = (S > 3u) ? means[2] : 0.0f;
  const float m3 = (S > 4u) ? means[3] : 0.0f;
  const float mp = means[S - 1u];
  for (uint q = 0u; q < a.queries; ++q) {
    const device float* qr = queries + size_t(q) * ONE_H + t;
    const device bfloat* nw = ((q == 0u) ? nw0 : ((q == 1u) ? nw1 : nw2)) + t;
    device bfloat* out = ((q == 0u) ? out0 : ((q == 1u) ? out1 : out2)) + size_t(row) * ONE_H + t;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, dp = 0.0f;
    #define ON_DOT(k, bk, pk) do { \
      const float qv = qr[(k) * 256u]; \
      if (S > 1u) d0 += qv * (float(bk.x) * m0); \
      if (S > 2u) d1 += qv * (float(bk.y) * m1); \
      if (S > 3u) d2 += qv * (float(bk.z) * m2); \
      if (S > 4u) d3 += qv * (float(bk.w) * m3); \
      dp += qv * ((pk) * mp); \
    } while (0)
    ON_DOT(0u, bk0, p0); ON_DOT(1u, bk1, p1); ON_DOT(2u, bk2, p2);
    ON_DOT(3u, bk3, p3); ON_DOT(4u, bk4, p4); ON_DOT(5u, bk5, p5);
    ON_DOT(6u, bk6, p6); ON_DOT(7u, bk7, p7); ON_DOT(8u, bk8, p8);
    #undef ON_DOT
    if (S > 1u) { const float rs = simd_sum(d0); if (lane == 0u) red[0u * 8u + sg] = rs; }
    if (S > 2u) { const float rs = simd_sum(d1); if (lane == 0u) red[1u * 8u + sg] = rs; }
    if (S > 3u) { const float rs = simd_sum(d2); if (lane == 0u) red[2u * 8u + sg] = rs; }
    if (S > 4u) { const float rs = simd_sum(d3); if (lane == 0u) red[3u * 8u + sg] = rs; }
    { const float rs = simd_sum(dp); if (lane == 0u) red[(S - 1u) * 8u + sg] = rs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float peak = -INFINITY;
      for (uint s = 0u; s < S; ++s) {
        float dot = 0.0f;
        for (uint j = 0u; j < 8u; ++j) dot += red[s * 8u + j];
        weights[s] = dot * ONE_AR_SCALE;
        peak = max(peak, weights[s]);
      }
      float den = 0.0f;
      for (uint s = 0u; s < S; ++s) {
        weights[s] = precise::exp(weights[s] - peak);
        den += weights[s];
      }
      for (uint s = 0u; s < S; ++s) weights[s] = precise::divide(weights[s], den);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float w0 = (S > 1u) ? weights[0] : 0.0f;
    const float w1 = (S > 2u) ? weights[1] : 0.0f;
    const float w2 = (S > 3u) ? weights[2] : 0.0f;
    const float w3 = (S > 4u) ? weights[3] : 0.0f;
    const float wp = weights[S - 1u];
    float ss_n = 0.0f;
    #define ON_MIX(v, bk, pk) \
      float v = 0.0f; \
      if (S > 1u) v += w0 * (float(bk.x) * m0); \
      if (S > 2u) v += w1 * (float(bk.y) * m1); \
      if (S > 3u) v += w2 * (float(bk.z) * m2); \
      if (S > 4u) v += w3 * (float(bk.w) * m3); \
      v += wp * ((pk) * mp); \
      ss_n = fma(v, v, ss_n)
    ON_MIX(v0, bk0, p0); ON_MIX(v1, bk1, p1); ON_MIX(v2, bk2, p2);
    ON_MIX(v3, bk3, p3); ON_MIX(v4, bk4, p4); ON_MIX(v5, bk5, p5);
    ON_MIX(v6, bk6, p6); ON_MIX(v7, bk7, p7); ON_MIX(v8, bk8, p8);
    #undef ON_MIX
    const float inv = one_norm_inv(ss_n, t, lane, red);
    out[0u]    = bfloat(float(nw[0u])    * (v0 * inv));
    out[256u]  = bfloat(float(nw[256u])  * (v1 * inv));
    out[512u]  = bfloat(float(nw[512u])  * (v2 * inv));
    out[768u]  = bfloat(float(nw[768u])  * (v3 * inv));
    out[1024u] = bfloat(float(nw[1024u]) * (v4 * inv));
    out[1280u] = bfloat(float(nw[1280u]) * (v5 * inv));
    out[1536u] = bfloat(float(nw[1536u]) * (v6 * inv));
    out[1792u] = bfloat(float(nw[1792u]) * (v7 * inv));
    out[2048u] = bfloat(float(nw[2048u]) * (v8 * inv));
    if (q + 1u < a.queries) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_bf16_norm_reg(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]],
    device bfloat* out2 [[buffer(8)]], constant InkOneArArgs& a [[buffer(9)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float red[40], means[5], weights[5];
  switch (a.sources) {
    case 1u: one_ar_norm_fixed<1u>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, row, lane, red, means, weights); break;
    case 2u: one_ar_norm_fixed<2u>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, row, lane, red, means, weights); break;
    case 3u: one_ar_norm_fixed<3u>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, row, lane, red, means, weights); break;
    case 4u: one_ar_norm_fixed<4u>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, row, lane, red, means, weights); break;
    case 5u: one_ar_norm_fixed<5u>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, row, lane, red, means, weights); break;
    default: break;
  }
}
