// GLM-5.4 (glm_loop) 4-SG 32B/lane full-block MXFP8 (half2) and BF16 linear + grouped MoE kernels.
#include "gl_common.h"

struct LinearArgs { uint rows, K, N, x_stride, y_stride, scale_cols, pad0, pad1; };
struct MoeJob {
  uint pair_offset, count, slab_gw_uw, slab_dw;
  ulong gate_w_off, gate_s_off, up_w_off, up_s_off, down_w_off, down_s_off;
};
struct MoeArgs { uint num_jobs, hidden, inter, topk; };

inline device const uchar* gl_slab_ptr(
    uint s, device const uchar* s0, device const uchar* s1, device const uchar* s2, device const uchar* s3,
    device const uchar* s4, device const uchar* s5, device const uchar* s6, device const uchar* s7) {
  switch (s) {
    case 0u: return s0; case 1u: return s1; case 2u: return s2; case 3u: return s3;
    case 4u: return s4; case 5u: return s5; case 6u: return s6; default: return s7;
  }
}

inline float gl_bf16x16_dot(uint4 w0, uint4 w1, uint4 x0, uint4 x1, float acc) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const float2 wf0 = float2(as_type<bfloat2>(w0[j])), xf0 = float2(as_type<bfloat2>(x0[j]));
    const float2 wf1 = float2(as_type<bfloat2>(w1[j])), xf1 = float2(as_type<bfloat2>(x1[j]));
    acc = fma(xf0.x, wf0.x, acc); acc = fma(xf0.y, wf0.y, acc);
    acc = fma(xf1.x, wf1.x, acc); acc = fma(xf1.y, wf1.y, acc);
  }
  return acc;
}

// 4-SG 32B/lane MXFP8 linear -> BF16 (grid (ceil(N/4), ceil(rows/4)), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_linear_mxfp8_bf16(
    device const bfloat* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uchar* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]], constant LinearArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, r0 = tg.y * 4u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(4u, a.rows - r0), nblks = a.K >> 5;
  device const uchar* wr = w + ulong(n) * a.K;
  device const uchar* sr = s + ulong(n) * a.scale_cols;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;

  if (nr == 1u) {
    float a0 = 0.0f;
    for (uint g = lane; g < nblks; g += 32u) {
      const uint4 w0 = gl_load_u32x4(wr + (g << 5)), w1 = gl_load_u32x4(wr + (g << 5) + 16u);
      device const uchar* xp = reinterpret_cast<device const uchar*>(xr0 + (g << 5));
      a0 = gl_block32_dot(w0, w1, sr[g], gl_load_u32x4(xp), gl_load_u32x4(xp + 16u),
                          gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), a0);
    }
    a0 = gl_simd_sum(a0);
    if (lane == 0u) y[ulong(r0) * a.y_stride + n] = bfloat(a0);
    return;
  }
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint g = lane; g < nblks; g += 32u) {
    const uint4 w0 = gl_load_u32x4(wr + (g << 5)), w1 = gl_load_u32x4(wr + (g << 5) + 16u);
    const uchar sc = sr[g];
    device const uchar* xp0 = reinterpret_cast<device const uchar*>(xr0 + (g << 5));
    a0 = gl_block32_dot(w0, w1, sc, gl_load_u32x4(xp0), gl_load_u32x4(xp0 + 16u), gl_load_u32x4(xp0 + 32u), gl_load_u32x4(xp0 + 48u), a0);
    if (nr > 1u) { device const uchar* xp = xp0 + xs * 2u; a1 = gl_block32_dot(w0, w1, sc, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), a1); }
    if (nr > 2u) { device const uchar* xp = xp0 + xs * 4u; a2 = gl_block32_dot(w0, w1, sc, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), a2); }
    if (nr > 3u) { device const uchar* xp = xp0 + xs * 6u; a3 = gl_block32_dot(w0, w1, sc, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), a3); }
  }
  a0 = gl_simd_sum(a0);
  if (nr > 1u) a1 = gl_simd_sum(a1); if (nr > 2u) a2 = gl_simd_sum(a2); if (nr > 3u) a3 = gl_simd_sum(a3);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = bfloat(a0);
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = bfloat(a1);
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = bfloat(a2);
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = bfloat(a3);
  }
}

// 4-SG 32B/lane BF16 linear -> BF16 (grid (ceil(N/4), ceil(rows/4)), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_linear_bf16_bf16(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, r0 = tg.y * 4u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(4u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((a.K & 15u) == 0u) {
    const uint n16 = a.K >> 4;
    if (nr == 1u) {
      for (uint g = lane; g < n16; g += 32u) {
        device const uchar* wp = reinterpret_cast<device const uchar*>(wr + (g << 4));
        device const uchar* xp = reinterpret_cast<device const uchar*>(xr0 + (g << 4));
        a0 = gl_bf16x16_dot(gl_load_u32x4(wp), gl_load_u32x4(wp + 16u), gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), a0);
      }
      a0 = gl_simd_sum(a0);
      if (lane == 0u) y[ulong(r0) * a.y_stride + n] = bfloat(a0);
      return;
    }
    for (uint g = lane; g < n16; g += 32u) {
      device const uchar* wp = reinterpret_cast<device const uchar*>(wr + (g << 4));
      const uint4 w0 = gl_load_u32x4(wp), w1 = gl_load_u32x4(wp + 16u);
      device const uchar* xp0 = reinterpret_cast<device const uchar*>(xr0 + (g << 4));
      a0 = gl_bf16x16_dot(w0, w1, gl_load_u32x4(xp0), gl_load_u32x4(xp0 + 16u), a0);
      if (nr > 1u) a1 = gl_bf16x16_dot(w0, w1, gl_load_u32x4(xp0 + xs * 2u), gl_load_u32x4(xp0 + xs * 2u + 16u), a1);
      if (nr > 2u) a2 = gl_bf16x16_dot(w0, w1, gl_load_u32x4(xp0 + xs * 4u), gl_load_u32x4(xp0 + xs * 4u + 16u), a2);
      if (nr > 3u) a3 = gl_bf16x16_dot(w0, w1, gl_load_u32x4(xp0 + xs * 6u), gl_load_u32x4(xp0 + xs * 6u + 16u), a3);
    }
  } else {
    for (uint k = lane; k < a.K; k += 32u) {
      const float wf = float(wr[k]);
      a0 = fma(float(xr0[k]), wf, a0);
      if (nr > 1u) a1 = fma(float(xr0[xs + k]), wf, a1);
      if (nr > 2u) a2 = fma(float(xr0[2u * xs + k]), wf, a2);
      if (nr > 3u) a3 = fma(float(xr0[3u * xs + k]), wf, a3);
    }
  }
  a0 = gl_simd_sum(a0);
  if (nr > 1u) a1 = gl_simd_sum(a1); if (nr > 2u) a2 = gl_simd_sum(a2); if (nr > 3u) a3 = gl_simd_sum(a3);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = bfloat(a0);
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = bfloat(a1);
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = bfloat(a2);
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = bfloat(a3);
  }
}

// 4-SG 32B/lane BF16 linear -> FP32 (lm_head, router, indexer weights_proj).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_linear_bf16_f32(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, r0 = tg.y * 4u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(4u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if ((a.K & 15u) == 0u) {
    const uint n16 = a.K >> 4;
    if (nr == 1u) {
      for (uint g = lane; g < n16; g += 32u) {
        device const uchar* wp = reinterpret_cast<device const uchar*>(wr + (g << 4));
        device const uchar* xp = reinterpret_cast<device const uchar*>(xr0 + (g << 4));
        a0 = gl_bf16x16_dot(gl_load_u32x4(wp), gl_load_u32x4(wp + 16u), gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), a0);
      }
      a0 = gl_simd_sum(a0);
      if (lane == 0u) y[ulong(r0) * a.y_stride + n] = a0;
      return;
    }
    for (uint g = lane; g < n16; g += 32u) {
      device const uchar* wp = reinterpret_cast<device const uchar*>(wr + (g << 4));
      const uint4 w0 = gl_load_u32x4(wp), w1 = gl_load_u32x4(wp + 16u);
      device const uchar* xp0 = reinterpret_cast<device const uchar*>(xr0 + (g << 4));
      a0 = gl_bf16x16_dot(w0, w1, gl_load_u32x4(xp0), gl_load_u32x4(xp0 + 16u), a0);
      if (nr > 1u) a1 = gl_bf16x16_dot(w0, w1, gl_load_u32x4(xp0 + xs * 2u), gl_load_u32x4(xp0 + xs * 2u + 16u), a1);
      if (nr > 2u) a2 = gl_bf16x16_dot(w0, w1, gl_load_u32x4(xp0 + xs * 4u), gl_load_u32x4(xp0 + xs * 4u + 16u), a2);
      if (nr > 3u) a3 = gl_bf16x16_dot(w0, w1, gl_load_u32x4(xp0 + xs * 6u), gl_load_u32x4(xp0 + xs * 6u + 16u), a3);
    }
  } else {
    for (uint k = lane; k < a.K; k += 32u) {
      const float wf = float(wr[k]);
      a0 = fma(float(xr0[k]), wf, a0);
      if (nr > 1u) a1 = fma(float(xr0[xs + k]), wf, a1);
      if (nr > 2u) a2 = fma(float(xr0[2u * xs + k]), wf, a2);
      if (nr > 3u) a3 = fma(float(xr0[3u * xs + k]), wf, a3);
    }
  }
  a0 = gl_simd_sum(a0);
  if (nr > 1u) a1 = gl_simd_sum(a1); if (nr > 2u) a2 = gl_simd_sum(a2); if (nr > 3u) a3 = gl_simd_sum(a3);
  if (lane == 0u) {
    y[ulong(r0) * a.y_stride + n] = a0;
    if (nr > 1u) y[ulong(r0 + 1u) * a.y_stride + n] = a1;
    if (nr > 2u) y[ulong(r0 + 2u) * a.y_stride + n] = a2;
    if (nr > 3u) y[ulong(r0 + 3u) * a.y_stride + n] = a3;
  }
}

// 4-SG 32B/lane grouped MXFP8 MoE gate+up+SwiGLU (grid (ceil(inter/4), num_jobs), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_moe_mxfp8_gu_silu(
    device const bfloat* x [[buffer(0)]], device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* act [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, j = tg.y;
  if (n >= a.inter || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint nblks = a.hidden >> 5;
  device const uchar* gw = gl_slab_ptr(job.slab_gw_uw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_w_off + ulong(n) * a.hidden;
  device const uchar* gs = gl_slab_ptr((job.slab_gw_uw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_s_off + ulong(n) * nblks;
  device const uchar* uw = gl_slab_ptr((job.slab_gw_uw >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_w_off + ulong(n) * a.hidden;
  device const uchar* us = gl_slab_ptr((job.slab_gw_uw >> 24) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_s_off + ulong(n) * nblks;

  if (job.count == 1u) {
    const uint pk = pairs[job.pair_offset], r0 = pk >> 16, p0 = pk & 0xFFFFu;
    device const bfloat* x0p = x + ulong(r0) * a.hidden;
    float g0 = 0.0f, u0 = 0.0f;
    for (uint g = lane; g < nblks; g += 32u) {
      const uint off = g << 5;
      device const uchar* xp = reinterpret_cast<device const uchar*>(x0p + off);
      const uint4 x0 = gl_load_u32x4(xp), x1 = gl_load_u32x4(xp + 16u), x2 = gl_load_u32x4(xp + 32u), x3 = gl_load_u32x4(xp + 48u);
      g0 = gl_block32_dot(gl_load_u32x4(gw + off), gl_load_u32x4(gw + off + 16u), gs[g], x0, x1, x2, x3, g0);
      u0 = gl_block32_dot(gl_load_u32x4(uw + off), gl_load_u32x4(uw + off + 16u), us[g], x0, x1, x2, x3, u0);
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
    device const bfloat* x0p = x + ulong(k0 >> 16) * a.hidden;
    device const bfloat* x1p = x + ulong(k1 >> 16) * a.hidden;
    device const bfloat* x2p = x + ulong(k2 >> 16) * a.hidden;
    device const bfloat* x3p = x + ulong(k3 >> 16) * a.hidden;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint g = lane; g < nblks; g += 32u) {
      const uint off = g << 5;
      const uint4 gw0 = gl_load_u32x4(gw + off), gw1 = gl_load_u32x4(gw + off + 16u);
      const uint4 uw0 = gl_load_u32x4(uw + off), uw1 = gl_load_u32x4(uw + off + 16u);
      const uchar gsc = gs[g], usc = us[g];
      { device const uchar* xp = reinterpret_cast<device const uchar*>(x0p + off);
        const uint4 x0 = gl_load_u32x4(xp), x1 = gl_load_u32x4(xp + 16u), x2 = gl_load_u32x4(xp + 32u), x3 = gl_load_u32x4(xp + 48u);
        g0 = gl_block32_dot(gw0, gw1, gsc, x0, x1, x2, x3, g0); u0 = gl_block32_dot(uw0, uw1, usc, x0, x1, x2, x3, u0); }
      if (nm > 1u) { device const uchar* xp = reinterpret_cast<device const uchar*>(x1p + off);
        const uint4 x0 = gl_load_u32x4(xp), x1 = gl_load_u32x4(xp + 16u), x2 = gl_load_u32x4(xp + 32u), x3 = gl_load_u32x4(xp + 48u);
        g1 = gl_block32_dot(gw0, gw1, gsc, x0, x1, x2, x3, g1); u1 = gl_block32_dot(uw0, uw1, usc, x0, x1, x2, x3, u1); }
      if (nm > 2u) { device const uchar* xp = reinterpret_cast<device const uchar*>(x2p + off);
        const uint4 x0 = gl_load_u32x4(xp), x1 = gl_load_u32x4(xp + 16u), x2 = gl_load_u32x4(xp + 32u), x3 = gl_load_u32x4(xp + 48u);
        g2 = gl_block32_dot(gw0, gw1, gsc, x0, x1, x2, x3, g2); u2 = gl_block32_dot(uw0, uw1, usc, x0, x1, x2, x3, u2); }
      if (nm > 3u) { device const uchar* xp = reinterpret_cast<device const uchar*>(x3p + off);
        const uint4 x0 = gl_load_u32x4(xp), x1 = gl_load_u32x4(xp + 16u), x2 = gl_load_u32x4(xp + 32u), x3 = gl_load_u32x4(xp + 48u);
        g3 = gl_block32_dot(gw0, gw1, gsc, x0, x1, x2, x3, g3); u3 = gl_block32_dot(uw0, uw1, usc, x0, x1, x2, x3, u3); }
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

// 4-SG 32B/lane grouped MXFP8 MoE down_proj (grid (ceil(hidden/4), num_jobs), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_moe_mxfp8_down(
    device const bfloat* act [[buffer(0)]], device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* routed [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, j = tg.y;
  if (n >= a.hidden || j >= a.num_jobs) return;
  const MoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint nblks = a.inter >> 5;
  device const uchar* dw = gl_slab_ptr(job.slab_dw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_w_off + ulong(n) * a.inter;
  device const uchar* ds = gl_slab_ptr((job.slab_dw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_s_off + ulong(n) * nblks;

  if (job.count == 1u) {
    const uint p0 = pairs[job.pair_offset] & 0xFFFFu;
    device const bfloat* a0p = act + ulong(p0) * a.inter;
    float d0 = 0.0f;
    for (uint g = lane; g < nblks; g += 32u) {
      const uint off = g << 5;
      device const uchar* xp = reinterpret_cast<device const uchar*>(a0p + off);
      d0 = gl_block32_dot(gl_load_u32x4(dw + off), gl_load_u32x4(dw + off + 16u), ds[g],
                          gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), d0);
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
    device const bfloat* x0p = act + ulong(p0) * a.inter;
    device const bfloat* x1p = act + ulong(p1) * a.inter;
    device const bfloat* x2p = act + ulong(p2) * a.inter;
    device const bfloat* x3p = act + ulong(p3) * a.inter;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint g = lane; g < nblks; g += 32u) {
      const uint off = g << 5;
      const uint4 w0 = gl_load_u32x4(dw + off), w1 = gl_load_u32x4(dw + off + 16u);
      const uchar sc = ds[g];
      { device const uchar* xp = reinterpret_cast<device const uchar*>(x0p + off);
        d0 = gl_block32_dot(w0, w1, sc, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), d0); }
      if (nm > 1u) { device const uchar* xp = reinterpret_cast<device const uchar*>(x1p + off);
        d1 = gl_block32_dot(w0, w1, sc, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), d1); }
      if (nm > 2u) { device const uchar* xp = reinterpret_cast<device const uchar*>(x2p + off);
        d2 = gl_block32_dot(w0, w1, sc, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), d2); }
      if (nm > 3u) { device const uchar* xp = reinterpret_cast<device const uchar*>(x3p + off);
        d3 = gl_block32_dot(w0, w1, sc, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u), d3); }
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

// Grouped BF16 MoE gate + up + SwiGLU (grid (ceil(inter/4), num_jobs), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_moe_bf16_gu_silu(
    device const bfloat* x [[buffer(0)]], device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* act [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, j = tg.y;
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

// Grouped BF16 MoE down_proj (grid (ceil(hidden/4), num_jobs), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_moe_bf16_down(
    device const bfloat* act [[buffer(0)]], device const MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* routed [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, j = tg.y;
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
