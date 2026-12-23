// GLM-5.4 (glm_loop) row-invariant MXFP8 (1x32 UE8M0) and BF16 linear and grouped MoE expert kernels.
#include "gl_common.h"

struct LinearArgs {
  uint rows, K, N, x_stride, y_stride, scale_cols, pad0, pad1;
};

struct MoeJob {
  uint pair_offset, count, slab_gw_uw, slab_dw;
  ulong gate_w_off, gate_s_off, up_w_off, up_s_off, down_w_off, down_s_off;
};

struct MoeArgs {
  uint num_jobs, hidden, inter, topk;
};

inline device const uchar* gl_slab_ptr(
    uint s, device const uchar* s0, device const uchar* s1, device const uchar* s2, device const uchar* s3,
    device const uchar* s4, device const uchar* s5, device const uchar* s6, device const uchar* s7) {
  switch (s) {
    case 0u: return s0; case 1u: return s1; case 2u: return s2; case 3u: return s3;
    case 4u: return s4; case 5u: return s5; case 6u: return s6; default: return s7;
  }
}

inline float gl_fma4(float4 a, float4 b, float acc) {
  return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}

// Row-invariant MXFP8 (1x32 UE8M0) linear -> BF16 (grid (ceil(N/8), ceil(rows/8)), tg 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_linear_mxfp8_bf16(
    device const bfloat* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]], constant LinearArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint r0 = tg.y * 8u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  const uint nblks = a.K >> 5;
  device const uchar* wr = w + ulong(n) * a.K;
  device const uchar* sr = s + ulong(n) * a.scale_cols;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;

  if ((a.K & 127u) == 0u) {
    const uint sub = lane >> 3, off = (lane & 7u) << 2, steps = a.K >> 7;
    if (nr == 1u) {
      float a0 = 0.0f;
      for (uint st = 0u; st < steps; ++st) {
        const uint blk = (st << 2) + sub, col = (blk << 5) + off;
        const float4 wf = gl_e4m3x4(gl_load_u4(wr + col), gl_e8m0(sr[blk]));
        a0 = gl_fma4(gl_load_bf4(xr0 + col), wf, a0);
      }
      a0 = gl_simd_sum(a0);
      if (lane == 0u) y[ulong(r0) * a.y_stride + n] = bfloat(a0);
      return;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (nr == 8u) {
      for (uint st = 0u; st < steps; ++st) {
        const uint blk = (st << 2) + sub, col = (blk << 5) + off;
        const float4 wf = gl_e4m3x4(gl_load_u4(wr + col), gl_e8m0(sr[blk]));
        a0 = gl_fma4(gl_load_bf4(xr0 + col), wf, a0);
        a1 = gl_fma4(gl_load_bf4(xr0 + xs + col), wf, a1);
        a2 = gl_fma4(gl_load_bf4(xr0 + 2u * xs + col), wf, a2);
        a3 = gl_fma4(gl_load_bf4(xr0 + 3u * xs + col), wf, a3);
        a4 = gl_fma4(gl_load_bf4(xr0 + 4u * xs + col), wf, a4);
        a5 = gl_fma4(gl_load_bf4(xr0 + 5u * xs + col), wf, a5);
        a6 = gl_fma4(gl_load_bf4(xr0 + 6u * xs + col), wf, a6);
        a7 = gl_fma4(gl_load_bf4(xr0 + 7u * xs + col), wf, a7);
      }
    } else {
      for (uint st = 0u; st < steps; ++st) {
        const uint blk = (st << 2) + sub, col = (blk << 5) + off;
        const float4 wf = gl_e4m3x4(gl_load_u4(wr + col), gl_e8m0(sr[blk]));
        a0 = gl_fma4(gl_load_bf4(xr0 + col), wf, a0);
        if (nr > 1u) a1 = gl_fma4(gl_load_bf4(xr0 + xs + col), wf, a1);
        if (nr > 2u) a2 = gl_fma4(gl_load_bf4(xr0 + 2u * xs + col), wf, a2);
        if (nr > 3u) a3 = gl_fma4(gl_load_bf4(xr0 + 3u * xs + col), wf, a3);
        if (nr > 4u) a4 = gl_fma4(gl_load_bf4(xr0 + 4u * xs + col), wf, a4);
        if (nr > 5u) a5 = gl_fma4(gl_load_bf4(xr0 + 5u * xs + col), wf, a5);
        if (nr > 6u) a6 = gl_fma4(gl_load_bf4(xr0 + 6u * xs + col), wf, a6);
      }
    }
    a0 = gl_simd_sum(a0);
    if (nr > 1u) a1 = gl_simd_sum(a1); if (nr > 2u) a2 = gl_simd_sum(a2);
    if (nr > 3u) a3 = gl_simd_sum(a3); if (nr > 4u) a4 = gl_simd_sum(a4);
    if (nr > 5u) a5 = gl_simd_sum(a5); if (nr > 6u) a6 = gl_simd_sum(a6);
    if (nr > 7u) a7 = gl_simd_sum(a7);
    if (lane == 0u) {
      y[ulong(r0) * a.y_stride + n] = bfloat(a0);
      if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = bfloat(a1);
      if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = bfloat(a2);
      if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = bfloat(a3);
      if (nr > 4u) y[ulong(r0 + 4u) * a.y_stride + n] = bfloat(a4);
      if (nr > 5u) y[ulong(r0 + 5u) * a.y_stride + n] = bfloat(a5);
      if (nr > 6u) y[ulong(r0 + 6u) * a.y_stride + n] = bfloat(a6);
      if (nr > 7u) y[ulong(r0 + 7u) * a.y_stride + n] = bfloat(a7);
    }
    return;
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint blk = 0u; blk < nblks; ++blk) {
    const uint col = (blk << 5) + lane;
    const float wf = gl_e4m3(wr[col]) * gl_e8m0(sr[blk]);
    a0 = fma(float(xr0[col]), wf, a0);
    if (nr > 1u) a1 = fma(float(xr0[xs + col]), wf, a1);
    if (nr > 2u) a2 = fma(float(xr0[2u * xs + col]), wf, a2);
    if (nr > 3u) a3 = fma(float(xr0[3u * xs + col]), wf, a3);
    if (nr > 4u) a4 = fma(float(xr0[4u * xs + col]), wf, a4);
    if (nr > 5u) a5 = fma(float(xr0[5u * xs + col]), wf, a5);
    if (nr > 6u) a6 = fma(float(xr0[6u * xs + col]), wf, a6);
    if (nr > 7u) a7 = fma(float(xr0[7u * xs + col]), wf, a7);
  }
  a0 = gl_simd_sum(a0);
  if (nr > 1u) a1 = gl_simd_sum(a1); if (nr > 2u) a2 = gl_simd_sum(a2);
  if (nr > 3u) a3 = gl_simd_sum(a3); if (nr > 4u) a4 = gl_simd_sum(a4);
  if (nr > 5u) a5 = gl_simd_sum(a5); if (nr > 6u) a6 = gl_simd_sum(a6);
  if (nr > 7u) a7 = gl_simd_sum(a7);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = bfloat(a0);
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = bfloat(a1);
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = bfloat(a2);
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = bfloat(a3);
    if (nr > 4u) y[ulong(r0 + 4u) * a.y_stride + n] = bfloat(a4);
    if (nr > 5u) y[ulong(r0 + 5u) * a.y_stride + n] = bfloat(a5);
    if (nr > 6u) y[ulong(r0 + 6u) * a.y_stride + n] = bfloat(a6);
    if (nr > 7u) y[ulong(r0 + 7u) * a.y_stride + n] = bfloat(a7);
  }
}

// Row-invariant BF16 linear -> BF16 output (grid (ceil(N/8), ceil(rows/8)), tg 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_linear_bf16_bf16(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, r0 = tg.y * 8u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if ((a.K & 127u) == 0u) {
    if (nr == 1u) {
      for (uint k = lane << 2; k < a.K; k += 128u) a0 = gl_fma4(gl_load_bf4(xr0 + k), gl_load_bf4(wr + k), a0);
      a0 = gl_simd_sum(a0);
      if (lane == 0u) y[ulong(r0) * a.y_stride + n] = bfloat(a0);
      return;
    }
    for (uint k = lane << 2; k < a.K; k += 128u) {
      const float4 wf = gl_load_bf4(wr + k);
      a0 = gl_fma4(gl_load_bf4(xr0 + k), wf, a0);
      if (nr > 1u) a1 = gl_fma4(gl_load_bf4(xr0 + xs + k), wf, a1);
      if (nr > 2u) a2 = gl_fma4(gl_load_bf4(xr0 + 2u * xs + k), wf, a2);
      if (nr > 3u) a3 = gl_fma4(gl_load_bf4(xr0 + 3u * xs + k), wf, a3);
      if (nr > 4u) a4 = gl_fma4(gl_load_bf4(xr0 + 4u * xs + k), wf, a4);
      if (nr > 5u) a5 = gl_fma4(gl_load_bf4(xr0 + 5u * xs + k), wf, a5);
      if (nr > 6u) a6 = gl_fma4(gl_load_bf4(xr0 + 6u * xs + k), wf, a6);
      if (nr > 7u) a7 = gl_fma4(gl_load_bf4(xr0 + 7u * xs + k), wf, a7);
    }
  } else {
    for (uint k = lane; k < a.K; k += 32u) {
      const float wf = float(wr[k]);
      a0 = fma(float(xr0[k]), wf, a0);
      if (nr > 1u) a1 = fma(float(xr0[xs + k]), wf, a1);
      if (nr > 2u) a2 = fma(float(xr0[2u * xs + k]), wf, a2);
      if (nr > 3u) a3 = fma(float(xr0[3u * xs + k]), wf, a3);
      if (nr > 4u) a4 = fma(float(xr0[4u * xs + k]), wf, a4);
      if (nr > 5u) a5 = fma(float(xr0[5u * xs + k]), wf, a5);
      if (nr > 6u) a6 = fma(float(xr0[6u * xs + k]), wf, a6);
      if (nr > 7u) a7 = fma(float(xr0[7u * xs + k]), wf, a7);
    }
  }
  a0 = gl_simd_sum(a0);
  if (nr > 1u) a1 = gl_simd_sum(a1); if (nr > 2u) a2 = gl_simd_sum(a2);
  if (nr > 3u) a3 = gl_simd_sum(a3); if (nr > 4u) a4 = gl_simd_sum(a4);
  if (nr > 5u) a5 = gl_simd_sum(a5); if (nr > 6u) a6 = gl_simd_sum(a6);
  if (nr > 7u) a7 = gl_simd_sum(a7);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = bfloat(a0);
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = bfloat(a1);
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = bfloat(a2);
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = bfloat(a3);
    if (nr > 4u) y[ulong(r0 + 4u) * a.y_stride + n] = bfloat(a4);
    if (nr > 5u) y[ulong(r0 + 5u) * a.y_stride + n] = bfloat(a5);
    if (nr > 6u) y[ulong(r0 + 6u) * a.y_stride + n] = bfloat(a6);
    if (nr > 7u) y[ulong(r0 + 7u) * a.y_stride + n] = bfloat(a7);
  }
}

// Row-invariant BF16 linear -> FP32 output (lm_head, MoE router, indexer weights_proj).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_linear_bf16_f32(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, r0 = tg.y * 8u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if ((a.K & 127u) == 0u) {
    if (nr == 1u) {
      for (uint k = lane << 2; k < a.K; k += 128u) a0 = gl_fma4(gl_load_bf4(xr0 + k), gl_load_bf4(wr + k), a0);
      a0 = gl_simd_sum(a0);
      if (lane == 0u) y[ulong(r0) * a.y_stride + n] = a0;
      return;
    }
    for (uint k = lane << 2; k < a.K; k += 128u) {
      const float4 wf = gl_load_bf4(wr + k);
      a0 = gl_fma4(gl_load_bf4(xr0 + k), wf, a0);
      if (nr > 1u) a1 = gl_fma4(gl_load_bf4(xr0 + xs + k), wf, a1);
      if (nr > 2u) a2 = gl_fma4(gl_load_bf4(xr0 + 2u * xs + k), wf, a2);
      if (nr > 3u) a3 = gl_fma4(gl_load_bf4(xr0 + 3u * xs + k), wf, a3);
      if (nr > 4u) a4 = gl_fma4(gl_load_bf4(xr0 + 4u * xs + k), wf, a4);
      if (nr > 5u) a5 = gl_fma4(gl_load_bf4(xr0 + 5u * xs + k), wf, a5);
      if (nr > 6u) a6 = gl_fma4(gl_load_bf4(xr0 + 6u * xs + k), wf, a6);
      if (nr > 7u) a7 = gl_fma4(gl_load_bf4(xr0 + 7u * xs + k), wf, a7);
    }
  } else {
    for (uint k = lane; k < a.K; k += 32u) {
      const float wf = float(wr[k]);
      a0 = fma(float(xr0[k]), wf, a0);
      if (nr > 1u) a1 = fma(float(xr0[xs + k]), wf, a1);
      if (nr > 2u) a2 = fma(float(xr0[2u * xs + k]), wf, a2);
      if (nr > 3u) a3 = fma(float(xr0[3u * xs + k]), wf, a3);
      if (nr > 4u) a4 = fma(float(xr0[4u * xs + k]), wf, a4);
      if (nr > 5u) a5 = fma(float(xr0[5u * xs + k]), wf, a5);
      if (nr > 6u) a6 = fma(float(xr0[6u * xs + k]), wf, a6);
      if (nr > 7u) a7 = fma(float(xr0[7u * xs + k]), wf, a7);
    }
  }
  a0 = gl_simd_sum(a0);
  if (nr > 1u) a1 = gl_simd_sum(a1); if (nr > 2u) a2 = gl_simd_sum(a2);
  if (nr > 3u) a3 = gl_simd_sum(a3); if (nr > 4u) a4 = gl_simd_sum(a4);
  if (nr > 5u) a5 = gl_simd_sum(a5); if (nr > 6u) a6 = gl_simd_sum(a6);
  if (nr > 7u) a7 = gl_simd_sum(a7);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = a0;
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = a1;
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = a2;
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = a3;
    if (nr > 4u) y[ulong(r0 + 4u) * a.y_stride + n] = a4;
    if (nr > 5u) y[ulong(r0 + 5u) * a.y_stride + n] = a5;
    if (nr > 6u) y[ulong(r0 + 6u) * a.y_stride + n] = a6;
    if (nr > 7u) y[ulong(r0 + 7u) * a.y_stride + n] = a7;
  }
}

// Grouped MXFP8 MoE gate+up+SwiGLU (pure register 4-token tile + 1-token fast path, zero spill).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_mxfp8_gu_silu(
    device const bfloat* x [[buffer(0)]], device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* act [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, j = tg.y;
  if (n >= a.inter || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint nblks = a.hidden >> 5;
  device const uchar* gw = gl_slab_ptr(job.slab_gw_uw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_w_off + ulong(n) * a.hidden;
  device const uchar* gs = gl_slab_ptr((job.slab_gw_uw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_s_off + ulong(n) * nblks;
  device const uchar* uw = gl_slab_ptr((job.slab_gw_uw >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_w_off + ulong(n) * a.hidden;
  device const uchar* us = gl_slab_ptr((job.slab_gw_uw >> 24) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_s_off + ulong(n) * nblks;

  if ((a.hidden & 127u) == 0u) {
    const uint sub = lane >> 3, off = (lane & 7u) << 2, steps = a.hidden >> 7;
    if (job.count == 1u) {
      const uint pk = pairs[job.pair_offset];
      const uint r0 = pk >> 16, p0 = pk & 0xFFFFu;
      device const bfloat* x0 = x + ulong(r0) * a.hidden;
      float g0 = 0.0f, u0 = 0.0f;
      for (uint st = 0u; st < steps; ++st) {
        const uint blk = (st << 2) + sub, col = (blk << 5) + off;
        const float4 wfg = gl_e4m3x4(gl_load_u4(gw + col), gl_e8m0(gs[blk]));
        const float4 wfu = gl_e4m3x4(gl_load_u4(uw + col), gl_e8m0(us[blk]));
        const float4 xv = gl_load_bf4(x0 + col);
        g0 = gl_fma4(xv, wfg, g0);
        u0 = gl_fma4(xv, wfu, u0);
      }
      g0 = gl_simd_sum(g0); u0 = gl_simd_sum(u0);
      if (lane == 0u) act[ulong(p0) * a.inter + n] = bfloat(gl_silu(float(bfloat(g0))) * float(bfloat(u0)));
      return;
    }
    for (uint m = 0u; m < job.count; m += 4u) {
      const uint nm = min(4u, job.count - m);
      const uint k0 = pairs[job.pair_offset + m];
      const uint k1 = nm > 1u ? pairs[job.pair_offset + m + 1u] : 0u;
      const uint k2 = nm > 2u ? pairs[job.pair_offset + m + 2u] : 0u;
      const uint k3 = nm > 3u ? pairs[job.pair_offset + m + 3u] : 0u;
      device const bfloat* x0 = x + ulong(k0 >> 16) * a.hidden;
      device const bfloat* x1 = x + ulong(k1 >> 16) * a.hidden;
      device const bfloat* x2 = x + ulong(k2 >> 16) * a.hidden;
      device const bfloat* x3 = x + ulong(k3 >> 16) * a.hidden;
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
      for (uint st = 0u; st < steps; ++st) {
        const uint blk = (st << 2) + sub, col = (blk << 5) + off;
        const float4 wfg = gl_e4m3x4(gl_load_u4(gw + col), gl_e8m0(gs[blk]));
        const float4 wfu = gl_e4m3x4(gl_load_u4(uw + col), gl_e8m0(us[blk]));
        const float4 v0 = gl_load_bf4(x0 + col);
        g0 = gl_fma4(v0, wfg, g0); u0 = gl_fma4(v0, wfu, u0);
        if (nm > 1u) { const float4 v1 = gl_load_bf4(x1 + col); g1 = gl_fma4(v1, wfg, g1); u1 = gl_fma4(v1, wfu, u1); }
        if (nm > 2u) { const float4 v2 = gl_load_bf4(x2 + col); g2 = gl_fma4(v2, wfg, g2); u2 = gl_fma4(v2, wfu, u2); }
        if (nm > 3u) { const float4 v3 = gl_load_bf4(x3 + col); g3 = gl_fma4(v3, wfg, g3); u3 = gl_fma4(v3, wfu, u3); }
      }
      g0 = gl_simd_sum(g0); u0 = gl_simd_sum(u0);
      if (nm > 1u) { g1 = gl_simd_sum(g1); u1 = gl_simd_sum(u1); }
      if (nm > 2u) { g2 = gl_simd_sum(g2); u2 = gl_simd_sum(u2); }
      if (nm > 3u) { g3 = gl_simd_sum(g3); u3 = gl_simd_sum(u3); }
      if (lane == 0u) {
        act[ulong(k0 & 0xFFFFu) * a.inter + n] = bfloat(gl_silu(float(bfloat(g0))) * float(bfloat(u0)));
        if (nm > 1u) act[ulong(k1 & 0xFFFFu) * a.inter + n] = bfloat(gl_silu(float(bfloat(g1))) * float(bfloat(u1)));
        if (nm > 2u) act[ulong(k2 & 0xFFFFu) * a.inter + n] = bfloat(gl_silu(float(bfloat(g2))) * float(bfloat(u2)));
        if (nm > 3u) act[ulong(k3 & 0xFFFFu) * a.inter + n] = bfloat(gl_silu(float(bfloat(g3))) * float(bfloat(u3)));
      }
    }
    return;
  }

  for (uint m = 0u; m < job.count; m += 4u) {
    const uint nm = min(4u, job.count - m);
    const uint k0 = pairs[job.pair_offset + m];
    const uint k1 = nm > 1u ? pairs[job.pair_offset + m + 1u] : 0u;
    const uint k2 = nm > 2u ? pairs[job.pair_offset + m + 2u] : 0u;
    const uint k3 = nm > 3u ? pairs[job.pair_offset + m + 3u] : 0u;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint blk = 0u; blk < nblks; ++blk) {
      const uint col = (blk << 5) + lane;
      const float wfg = gl_e4m3(gw[col]) * gl_e8m0(gs[blk]);
      const float wfu = gl_e4m3(uw[col]) * gl_e8m0(us[blk]);
      const float v0 = float(x[ulong(k0 >> 16) * a.hidden + col]);
      g0 = fma(v0, wfg, g0); u0 = fma(v0, wfu, u0);
      if (nm > 1u) { const float v1 = float(x[ulong(k1 >> 16) * a.hidden + col]); g1 = fma(v1, wfg, g1); u1 = fma(v1, wfu, u1); }
      if (nm > 2u) { const float v2 = float(x[ulong(k2 >> 16) * a.hidden + col]); g2 = fma(v2, wfg, g2); u2 = fma(v2, wfu, u2); }
      if (nm > 3u) { const float v3 = float(x[ulong(k3 >> 16) * a.hidden + col]); g3 = fma(v3, wfg, g3); u3 = fma(v3, wfu, u3); }
    }
    g0 = gl_simd_sum(g0); u0 = gl_simd_sum(u0);
    if (nm > 1u) { g1 = gl_simd_sum(g1); u1 = gl_simd_sum(u1); }
    if (nm > 2u) { g2 = gl_simd_sum(g2); u2 = gl_simd_sum(u2); }
    if (nm > 3u) { g3 = gl_simd_sum(g3); u3 = gl_simd_sum(u3); }
    if (lane == 0u) {
      act[ulong(k0 & 0xFFFFu) * a.inter + n] = bfloat(gl_silu(float(bfloat(g0))) * float(bfloat(u0)));
      if (nm > 1u) act[ulong(k1 & 0xFFFFu) * a.inter + n] = bfloat(gl_silu(float(bfloat(g1))) * float(bfloat(u1)));
      if (nm > 2u) act[ulong(k2 & 0xFFFFu) * a.inter + n] = bfloat(gl_silu(float(bfloat(g2))) * float(bfloat(u2)));
      if (nm > 3u) act[ulong(k3 & 0xFFFFu) * a.inter + n] = bfloat(gl_silu(float(bfloat(g3))) * float(bfloat(u3)));
    }
  }
}

// Grouped MXFP8 MoE down_proj -> routed[pair, h] (pure register 8-token tile + 1-token fast path, zero spill).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_mxfp8_down(
    device const bfloat* act [[buffer(0)]], device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* routed [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, j = tg.y;
  if (n >= a.hidden || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint nblks = a.inter >> 5;
  device const uchar* dw = gl_slab_ptr(job.slab_dw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_w_off + ulong(n) * a.inter;
  device const uchar* ds = gl_slab_ptr((job.slab_dw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_s_off + ulong(n) * nblks;

  if ((a.inter & 127u) == 0u) {
    const uint sub = lane >> 3, off = (lane & 7u) << 2, steps = a.inter >> 7;
    if (job.count == 1u) {
      const uint p0 = pairs[job.pair_offset] & 0xFFFFu;
      device const bfloat* a0p = act + ulong(p0) * a.inter;
      float d0 = 0.0f;
      for (uint st = 0u; st < steps; ++st) {
        const uint blk = (st << 2) + sub, col = (blk << 5) + off;
        const float4 wf = gl_e4m3x4(gl_load_u4(dw + col), gl_e8m0(ds[blk]));
        d0 = gl_fma4(gl_load_bf4(a0p + col), wf, d0);
      }
      d0 = gl_simd_sum(d0);
      if (lane == 0u) routed[ulong(p0) * a.hidden + n] = bfloat(d0);
      return;
    }
    for (uint m = 0u; m < job.count; m += 4u) {
      const uint nm = min(4u, job.count - m);
      const uint p0 = pairs[job.pair_offset + m] & 0xFFFFu;
      const uint p1 = nm > 1u ? (pairs[job.pair_offset + m + 1u] & 0xFFFFu) : 0u;
      const uint p2 = nm > 2u ? (pairs[job.pair_offset + m + 2u] & 0xFFFFu) : 0u;
      const uint p3 = nm > 3u ? (pairs[job.pair_offset + m + 3u] & 0xFFFFu) : 0u;
      device const bfloat* x0 = act + ulong(p0) * a.inter;
      device const bfloat* x1 = act + ulong(p1) * a.inter;
      device const bfloat* x2 = act + ulong(p2) * a.inter;
      device const bfloat* x3 = act + ulong(p3) * a.inter;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      for (uint st = 0u; st < steps; ++st) {
        const uint blk = (st << 2) + sub, col = (blk << 5) + off;
        const float4 wf = gl_e4m3x4(gl_load_u4(dw + col), gl_e8m0(ds[blk]));
        d0 = gl_fma4(gl_load_bf4(x0 + col), wf, d0);
        if (nm > 1u) d1 = gl_fma4(gl_load_bf4(x1 + col), wf, d1);
        if (nm > 2u) d2 = gl_fma4(gl_load_bf4(x2 + col), wf, d2);
        if (nm > 3u) d3 = gl_fma4(gl_load_bf4(x3 + col), wf, d3);
      }
      d0 = gl_simd_sum(d0);
      if (nm > 1u) d1 = gl_simd_sum(d1); if (nm > 2u) d2 = gl_simd_sum(d2); if (nm > 3u) d3 = gl_simd_sum(d3);
      if (lane == 0u) {
        routed[ulong(p0) * a.hidden + n] = bfloat(d0);
        if (nm > 1u) routed[ulong(p1) * a.hidden + n] = bfloat(d1);
        if (nm > 2u) routed[ulong(p2) * a.hidden + n] = bfloat(d2);
        if (nm > 3u) routed[ulong(p3) * a.hidden + n] = bfloat(d3);
      }
    }
    return;
  }

  for (uint m = 0u; m < job.count; m += 4u) {
    const uint nm = min(4u, job.count - m);
    const uint p0 = pairs[job.pair_offset + m] & 0xFFFFu;
    const uint p1 = nm > 1u ? (pairs[job.pair_offset + m + 1u] & 0xFFFFu) : 0u;
    const uint p2 = nm > 2u ? (pairs[job.pair_offset + m + 2u] & 0xFFFFu) : 0u;
    const uint p3 = nm > 3u ? (pairs[job.pair_offset + m + 3u] & 0xFFFFu) : 0u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint blk = 0u; blk < nblks; ++blk) {
      const uint col = (blk << 5) + lane;
      const float wf = gl_e4m3(dw[col]) * gl_e8m0(ds[blk]);
      d0 = fma(float(act[ulong(p0) * a.inter + col]), wf, d0);
      if (nm > 1u) d1 = fma(float(act[ulong(p1) * a.inter + col]), wf, d1);
      if (nm > 2u) d2 = fma(float(act[ulong(p2) * a.inter + col]), wf, d2);
      if (nm > 3u) d3 = fma(float(act[ulong(p3) * a.inter + col]), wf, d3);
    }
    d0 = gl_simd_sum(d0);
    if (nm > 1u) d1 = gl_simd_sum(d1); if (nm > 2u) d2 = gl_simd_sum(d2); if (nm > 3u) d3 = gl_simd_sum(d3);
    if (lane == 0u) {
      routed[ulong(p0) * a.hidden + n] = bfloat(d0);
      if (nm > 1u) routed[ulong(p1) * a.hidden + n] = bfloat(d1);
      if (nm > 2u) routed[ulong(p2) * a.hidden + n] = bfloat(d2);
      if (nm > 3u) routed[ulong(p3) * a.hidden + n] = bfloat(d3);
    }
  }
}

// Grouped BF16 MoE gate + up + SwiGLU (used by BF16 checkpoints and synthetic parity tests).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_bf16_gu_silu(
    device const bfloat* x [[buffer(0)]], device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* act [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, j = tg.y;
  if (n >= a.inter || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  device const bfloat* gw = reinterpret_cast<device const bfloat*>(gl_slab_ptr(job.slab_gw_uw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_w_off) + ulong(n) * a.hidden;
  device const bfloat* uw = reinterpret_cast<device const bfloat*>(gl_slab_ptr((job.slab_gw_uw >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_w_off) + ulong(n) * a.hidden;
  for (uint m = 0u; m < job.count; ++m) {
    const uint pk = pairs[job.pair_offset + m], r = pk >> 16, p = pk & 0xFFFFu;
    float g = 0.0f, u = 0.0f;
    for (uint k = lane; k < a.hidden; k += 32u) {
      const float xv = float(x[ulong(r) * a.hidden + k]);
      g = fma(xv, float(gw[k]), g); u = fma(xv, float(uw[k]), u);
    }
    g = gl_simd_sum(g); u = gl_simd_sum(u);
    if (lane == 0u) act[ulong(p) * a.inter + n] = bfloat(gl_silu(float(bfloat(g))) * float(bfloat(u)));
  }
}

// Grouped BF16 MoE down_proj (used by BF16 checkpoints and synthetic parity tests).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_bf16_down(
    device const bfloat* act [[buffer(0)]], device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* routed [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg, j = tg.y;
  if (n >= a.hidden || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  device const bfloat* dw = reinterpret_cast<device const bfloat*>(gl_slab_ptr(job.slab_dw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_w_off) + ulong(n) * a.inter;
  for (uint m = 0u; m < job.count; ++m) {
    const uint p = pairs[job.pair_offset + m] & 0xFFFFu;
    float d = 0.0f;
    for (uint k = lane; k < a.inter; k += 32u) d = fma(float(act[ulong(p) * a.inter + k]), float(dw[k]), d);
    d = gl_simd_sum(d);
    if (lane == 0u) routed[ulong(p) * a.hidden + n] = bfloat(d);
  }
}
