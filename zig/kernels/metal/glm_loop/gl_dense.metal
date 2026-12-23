// GLM-5.4 (glm_loop) row-invariant MXFP8 (1x32 UE8M0) and BF16 linear and grouped MoE expert kernels.
#include "gl_common.h"

struct LinearArgs {
  uint rows;
  uint K;
  uint N;
  uint x_stride;
  uint y_stride;
  uint scale_cols;
  uint pad0;
  uint pad1;
};

struct MoeJob {
  uint pair_offset;
  uint count;
  uint slab_gw_uw;
  uint slab_dw;
  ulong gate_w_off;
  ulong gate_s_off;
  ulong up_w_off;
  ulong up_s_off;
  ulong down_w_off;
  ulong down_s_off;
};

struct MoeArgs {
  uint num_jobs;
  uint hidden;
  uint inter;
  uint topk;
};

inline device const uchar* gl_slab_ptr(
    uint slab_idx,
    device const uchar* s0,
    device const uchar* s1,
    device const uchar* s2,
    device const uchar* s3,
    device const uchar* s4,
    device const uchar* s5,
    device const uchar* s6,
    device const uchar* s7) {
  switch (slab_idx) {
    case 0u: return s0;
    case 1u: return s1;
    case 2u: return s2;
    case 3u: return s3;
    case 4u: return s4;
    case 5u: return s5;
    case 6u: return s6;
    default: return s7;
  }
}

// Row-invariant MXFP8 (1x32 UE8M0) linear -> BF16 (grid (ceil(N/8), ceil(rows/4)), tg 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_linear_mxfp8_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint r0 = tg.y * 4u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(4u, a.rows - r0);
  const uint nblks = a.K >> 5;
  device const uchar* wr = w + ulong(n) * a.K;
  device const uchar* sr = s + ulong(n) * a.scale_cols;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint blk = 0u; blk < nblks; ++blk) {
    const uint col = (blk << 5) + lane;
    const float sc = gl_e8m0(sr[blk]);
    const float wf = gl_e4m3(wr[col]) * sc;
    acc0 = fma(float(x[ulong(r0) * a.x_stride + col]), wf, acc0);
    if (nr > 1u) acc1 = fma(float(x[ulong(r0 + 1u) * a.x_stride + col]), wf, acc1);
    if (nr > 2u) acc2 = fma(float(x[ulong(r0 + 2u) * a.x_stride + col]), wf, acc2);
    if (nr > 3u) acc3 = fma(float(x[ulong(r0 + 3u) * a.x_stride + col]), wf, acc3);
  }
  acc0 = gl_simd_sum(acc0);
  if (nr > 1u) acc1 = gl_simd_sum(acc1);
  if (nr > 2u) acc2 = gl_simd_sum(acc2);
  if (nr > 3u) acc3 = gl_simd_sum(acc3);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = bfloat(acc0);
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = bfloat(acc1);
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = bfloat(acc2);
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = bfloat(acc3);
  }
}

// Row-invariant BF16 linear -> BF16 output (works for any K >= 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_linear_bf16_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint r0 = tg.y * 4u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(4u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint k = lane; k < a.K; k += 32u) {
    const float wf = float(wr[k]);
    acc0 = fma(float(x[ulong(r0) * a.x_stride + k]), wf, acc0);
    if (nr > 1u) acc1 = fma(float(x[ulong(r0 + 1u) * a.x_stride + k]), wf, acc1);
    if (nr > 2u) acc2 = fma(float(x[ulong(r0 + 2u) * a.x_stride + k]), wf, acc2);
    if (nr > 3u) acc3 = fma(float(x[ulong(r0 + 3u) * a.x_stride + k]), wf, acc3);
  }
  acc0 = gl_simd_sum(acc0);
  if (nr > 1u) acc1 = gl_simd_sum(acc1);
  if (nr > 2u) acc2 = gl_simd_sum(acc2);
  if (nr > 3u) acc3 = gl_simd_sum(acc3);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = bfloat(acc0);
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = bfloat(acc1);
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = bfloat(acc2);
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = bfloat(acc3);
  }
}

// Row-invariant BF16 linear -> FP32 output (lm_head, MoE router, indexer weights_proj).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_linear_bf16_f32(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint r0 = tg.y * 4u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(4u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint k = lane; k < a.K; k += 32u) {
    const float wf = float(wr[k]);
    acc0 = fma(float(x[ulong(r0) * a.x_stride + k]), wf, acc0);
    if (nr > 1u) acc1 = fma(float(x[ulong(r0 + 1u) * a.x_stride + k]), wf, acc1);
    if (nr > 2u) acc2 = fma(float(x[ulong(r0 + 2u) * a.x_stride + k]), wf, acc2);
    if (nr > 3u) acc3 = fma(float(x[ulong(r0 + 3u) * a.x_stride + k]), wf, acc3);
  }
  acc0 = gl_simd_sum(acc0);
  if (nr > 1u) acc1 = gl_simd_sum(acc1);
  if (nr > 2u) acc2 = gl_simd_sum(acc2);
  if (nr > 3u) acc3 = gl_simd_sum(acc3);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = acc0;
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = acc1;
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = acc2;
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = acc3;
  }
}

// Grouped MXFP8 MoE gate+up+SwiGLU (4-token tiles, grid (ceil(inter/8), num_jobs)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_mxfp8_gu_silu(
    device const bfloat* x [[buffer(0)]],
    device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]],
    device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]],
    device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]],
    device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]],
    device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint j = tg.y;
  if (n >= a.inter || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint nblks = a.hidden >> 5;
  device const uchar* gw = gl_slab_ptr(job.slab_gw_uw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_w_off + ulong(n) * a.hidden;
  device const uchar* gs = gl_slab_ptr((job.slab_gw_uw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_s_off + ulong(n) * nblks;
  device const uchar* uw = gl_slab_ptr((job.slab_gw_uw >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_w_off + ulong(n) * a.hidden;
  device const uchar* us = gl_slab_ptr((job.slab_gw_uw >> 24) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_s_off + ulong(n) * nblks;

  for (uint m = 0u; m < job.count; m += 4u) {
    const uint nm = min(4u, job.count - m);
    uint r0 = pairs[job.pair_offset + m] >> 16;
    uint p0 = pairs[job.pair_offset + m] & 0xFFFFu;
    uint r1 = nm > 1u ? (pairs[job.pair_offset + m + 1u] >> 16) : 0u;
    uint p1 = nm > 1u ? (pairs[job.pair_offset + m + 1u] & 0xFFFFu) : 0u;
    uint r2 = nm > 2u ? (pairs[job.pair_offset + m + 2u] >> 16) : 0u;
    uint p2 = nm > 2u ? (pairs[job.pair_offset + m + 2u] & 0xFFFFu) : 0u;
    uint r3 = nm > 3u ? (pairs[job.pair_offset + m + 3u] >> 16) : 0u;
    uint p3 = nm > 3u ? (pairs[job.pair_offset + m + 3u] & 0xFFFFu) : 0u;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint blk = 0u; blk < nblks; ++blk) {
      const uint col = (blk << 5) + lane;
      const float wf_g = gl_e4m3(gw[col]) * gl_e8m0(gs[blk]);
      const float wf_u = gl_e4m3(uw[col]) * gl_e8m0(us[blk]);
      const float x0 = float(x[ulong(r0) * a.hidden + col]);
      g0 = fma(x0, wf_g, g0);
      u0 = fma(x0, wf_u, u0);
      if (nm > 1u) {
        const float x1 = float(x[ulong(r1) * a.hidden + col]);
        g1 = fma(x1, wf_g, g1);
        u1 = fma(x1, wf_u, u1);
      }
      if (nm > 2u) {
        const float x2 = float(x[ulong(r2) * a.hidden + col]);
        g2 = fma(x2, wf_g, g2);
        u2 = fma(x2, wf_u, u2);
      }
      if (nm > 3u) {
        const float x3 = float(x[ulong(r3) * a.hidden + col]);
        g3 = fma(x3, wf_g, g3);
        u3 = fma(x3, wf_u, u3);
      }
    }
    g0 = gl_simd_sum(g0); u0 = gl_simd_sum(u0);
    if (nm > 1u) { g1 = gl_simd_sum(g1); u1 = gl_simd_sum(u1); }
    if (nm > 2u) { g2 = gl_simd_sum(g2); u2 = gl_simd_sum(u2); }
    if (nm > 3u) { g3 = gl_simd_sum(g3); u3 = gl_simd_sum(u3); }
    if (lane == 0u) {
      act[ulong(p0) * a.inter + n] = bfloat(gl_silu(float(bfloat(g0))) * float(bfloat(u0)));
      if (nm > 1u) act[ulong(p1) * a.inter + n] = bfloat(gl_silu(float(bfloat(g1))) * float(bfloat(u1)));
      if (nm > 2u) act[ulong(p2) * a.inter + n] = bfloat(gl_silu(float(bfloat(g2))) * float(bfloat(u2)));
      if (nm > 3u) act[ulong(p3) * a.inter + n] = bfloat(gl_silu(float(bfloat(g3))) * float(bfloat(u3)));
    }
  }
}

// Grouped MXFP8 MoE down_proj -> routed[pair, h] (grid (ceil(hidden/8), num_jobs)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_mxfp8_down(
    device const bfloat* act [[buffer(0)]],
    device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]],
    device bfloat* routed [[buffer(3)]],
    constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]],
    device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]],
    device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]],
    device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]],
    device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint j = tg.y;
  if (n >= a.hidden || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint nblks = a.inter >> 5;
  device const uchar* dw = gl_slab_ptr(job.slab_dw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_w_off + ulong(n) * a.inter;
  device const uchar* ds = gl_slab_ptr((job.slab_dw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_s_off + ulong(n) * nblks;

  for (uint m = 0u; m < job.count; m += 4u) {
    const uint nm = min(4u, job.count - m);
    uint p0 = pairs[job.pair_offset + m] & 0xFFFFu;
    uint p1 = nm > 1u ? (pairs[job.pair_offset + m + 1u] & 0xFFFFu) : 0u;
    uint p2 = nm > 2u ? (pairs[job.pair_offset + m + 2u] & 0xFFFFu) : 0u;
    uint p3 = nm > 3u ? (pairs[job.pair_offset + m + 3u] & 0xFFFFu) : 0u;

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
    if (nm > 1u) d1 = gl_simd_sum(d1);
    if (nm > 2u) d2 = gl_simd_sum(d2);
    if (nm > 3u) d3 = gl_simd_sum(d3);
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
    device const bfloat* x [[buffer(0)]],
    device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]],
    device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]],
    device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]],
    device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]],
    device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint j = tg.y;
  if (n >= a.inter || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  device const uchar* gbase = gl_slab_ptr(job.slab_gw_uw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_w_off;
  device const uchar* ubase = gl_slab_ptr((job.slab_gw_uw >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_w_off;
  device const bfloat* gw = reinterpret_cast<device const bfloat*>(gbase) + ulong(n) * a.hidden;
  device const bfloat* uw = reinterpret_cast<device const bfloat*>(ubase) + ulong(n) * a.hidden;

  for (uint m = 0u; m < job.count; ++m) {
    const uint r = pairs[job.pair_offset + m] >> 16;
    const uint p = pairs[job.pair_offset + m] & 0xFFFFu;
    float g = 0.0f, u = 0.0f;
    for (uint k = lane; k < a.hidden; k += 32u) {
      const float xv = float(x[ulong(r) * a.hidden + k]);
      g = fma(xv, float(gw[k]), g);
      u = fma(xv, float(uw[k]), u);
    }
    g = gl_simd_sum(g);
    u = gl_simd_sum(u);
    if (lane == 0u) {
      act[ulong(p) * a.inter + n] = bfloat(gl_silu(float(bfloat(g))) * float(bfloat(u)));
    }
  }
}

// Grouped BF16 MoE down_proj.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_bf16_down(
    device const bfloat* act [[buffer(0)]],
    device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]],
    device bfloat* routed [[buffer(3)]],
    constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]],
    device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]],
    device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]],
    device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]],
    device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  const uint j = tg.y;
  if (n >= a.hidden || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  device const uchar* dbase = gl_slab_ptr(job.slab_dw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_w_off;
  device const bfloat* dw = reinterpret_cast<device const bfloat*>(dbase) + ulong(n) * a.inter;

  for (uint m = 0u; m < job.count; ++m) {
    const uint p = pairs[job.pair_offset + m] & 0xFFFFu;
    float d = 0.0f;
    for (uint k = lane; k < a.inter; k += 32u) {
      d = fma(float(act[ulong(p) * a.inter + k]), float(dw[k]), d);
    }
    d = gl_simd_sum(d);
    if (lane == 0u) {
      routed[ulong(p) * a.hidden + n] = bfloat(d);
    }
  }
}
