//! High-grid decode multi-row loop controllers (<=5.44KB TG, 0-ULP, rows<=64).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint LW8_H = 2304u;
constant constexpr uint LW8_RANK = 64u;
constant constexpr float LW8_EPS = 1e-6f;

struct InkLw8LoopArgs {
  uint rows, stride, roles, scratch_stride;
};

struct InkLw8NormArgs {
  uint rows, roles, pad0, pad1;
};

inline float lw8_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

// Register-buffered loop_gates for rows <= 64 (72 B TG, 1 DRAM read of h and m, 0-ULP to tf_inkling2_loop_gates).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_loop_gates_w8(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    device bfloat* normalized [[buffer(6)]], constant InkLw8LoopArgs& a [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x, role = tg.z;
  if (row >= a.rows || role >= a.roles) return;
  const device float* h = ((role == 0u) ? h0 : ((role == 1u) ? h1 : h2)) + size_t(row) * LW8_H;
  const device float* m = ((role == 0u) ? m0 : ((role == 1u) ? m1 : m2)) + size_t(row) * a.stride;
  float hv[9], mv[9];
  float h_ss = 0.0f, m_ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float hx = h[d], mx = m[d];
    hv[k] = hx; mv[k] = mx;
    h_ss += hx * hx; m_ss += mx * mx;
  }
  threadgroup float sums[16], inverse[2];
  const float hr = simd_sum(h_ss), mr = simd_sum(m_ss);
  if (lane == 0u) { sums[t / 32u] = hr; sums[8u + t / 32u] = mr; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < 2u; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += sums[s * 8u + j];
      inverse[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + LW8_EPS);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* y = normalized + size_t(role) * a.scratch_stride + size_t(row) * (2u * LW8_H);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    y[d] = bfloat(hv[k] * inverse[0]);
    y[LW8_H + d] = bfloat(mv[k] * inverse[1]);
  }
}

// High-grid 8-row-reuse zeta down-projection (64 TGs/role at rows=1..8, 0 B TG, 0-ULP to tf_inkling2_loop_zeta).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_loop_zeta_w8(
    const device bfloat* normalized [[buffer(0)]], const device bfloat* down0 [[buffer(1)]],
    const device bfloat* down1 [[buffer(2)]], const device bfloat* down2 [[buffer(3)]],
    device bfloat* zeta [[buffer(4)]], constant InkLw8LoopArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, row0 = tg.y * 8u, role = tg.z;
  if (r >= LW8_RANK || row0 >= a.rows || role >= a.roles) return;
  const uint nr = min(8u, a.rows - row0);
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  const device bfloat* w = down + size_t(r) * (2u * LW8_H);
  const device bfloat* xb = normalized + size_t(role) * a.scratch_stride + size_t(row0) * (2u * LW8_H);
  device bfloat* zb = zeta + size_t(role) * a.scratch_stride + size_t(row0) * LW8_RANK + r;
  constexpr uint W_DIM = 2u * LW8_H;
  if (nr == 1u) {
    float a0 = 0.0f;
    for (uint i = 8u * lane; i < W_DIM; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      a0 += dot(w0, float4(*(const device bfloat4*)(xb + i))) + dot(w1, float4(*(const device bfloat4*)(xb + i + 4u)));
    }
    const float s0 = simd_sum(a0);
    if (lane == 0u) zb[0] = bfloat(s0);
    return;
  }
  if (nr == 2u) {
    const device bfloat* x1 = xb + W_DIM;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = 8u * lane; i < W_DIM; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      a0 += dot(w0, float4(*(const device bfloat4*)(xb + i))) + dot(w1, float4(*(const device bfloat4*)(xb + i + 4u)));
      a1 += dot(w0, float4(*(const device bfloat4*)(x1 + i))) + dot(w1, float4(*(const device bfloat4*)(x1 + i + 4u)));
    }
    const float s0 = simd_sum(a0), s1 = simd_sum(a1);
    if (lane == 0u) { zb[0] = bfloat(s0); zb[LW8_RANK] = bfloat(s1); }
    return;
  }
  if (nr <= 4u) {
    const device bfloat* xp[4] = {
      xb, xb + size_t(min(1u, nr - 1u)) * W_DIM,
      xb + size_t(min(2u, nr - 1u)) * W_DIM, xb + size_t(min(3u, nr - 1u)) * W_DIM,
    };
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = 8u * lane; i < W_DIM; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        acc[j] += dot(w0, float4(*(const device bfloat4*)(xp[j] + i))) +
                  dot(w1, float4(*(const device bfloat4*)(xp[j] + i + 4u)));
      }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float sj = simd_sum(acc[j]);
      if (lane == 0u && j < nr) zb[size_t(j) * LW8_RANK] = bfloat(sj);
    }
    return;
  }
  const device bfloat* xp[8] = {
    xb, xb + size_t(min(1u, nr - 1u)) * W_DIM, xb + size_t(min(2u, nr - 1u)) * W_DIM,
    xb + size_t(min(3u, nr - 1u)) * W_DIM, xb + size_t(min(4u, nr - 1u)) * W_DIM,
    xb + size_t(min(5u, nr - 1u)) * W_DIM, xb + size_t(min(6u, nr - 1u)) * W_DIM,
    xb + size_t(min(7u, nr - 1u)) * W_DIM,
  };
  float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint i = 8u * lane; i < W_DIM; i += 256u) {
    const float4 w0 = float4(*(const device bfloat4*)(w + i));
    const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      acc[j] += dot(w0, float4(*(const device bfloat4*)(xp[j] + i))) +
                dot(w1, float4(*(const device bfloat4*)(xp[j] + i + 4u)));
    }
  }
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    const float sj = simd_sum(acc[j]);
    if (lane == 0u && j < nr) zb[size_t(j) * LW8_RANK] = bfloat(sj);
  }
}

// High-grid 8-row-reuse coalesced-weight loop_blend (144 TGs/role, 128 thr, 5.44 KB TG, 0-ULP).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_loop_blend_tile_w8(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* zeta [[buffer(6)]], const device bfloat* forget0 [[buffer(7)]],
    const device bfloat* forget1 [[buffer(8)]], const device bfloat* forget2 [[buffer(9)]],
    const device bfloat* gain0 [[buffer(10)]], const device bfloat* gain1 [[buffer(11)]],
    const device bfloat* gain2 [[buffer(12)]], device float* out0 [[buffer(13)]],
    device float* out1 [[buffer(14)]], device float* out2 [[buffer(15)]],
    constant InkLw8LoopArgs& a [[buffer(16)]], uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint d0 = tg.x * 16u, row0 = tg.y * 8u, role = tg.z;
  if (d0 >= LW8_H || row0 >= a.rows || role >= a.roles) return;
  const uint nr = min(8u, a.rows - row0);
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* forget = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
  const device bfloat* gain = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
  device float* out = (role == 0u) ? out0 : ((role == 1u) ? out1 : out2);
  const device bfloat* zb = zeta + size_t(role) * a.scratch_stride + size_t(row0) * LW8_RANK;
  threadgroup bfloat sz[8][68];
  threadgroup bfloat sf[16][68];
  threadgroup bfloat sg_w[16][68];
  const uint lr = t >> 3, lc = (t & 7u) * 8u;
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  if (lr < 8u) {
    *(threadgroup bfloat4*)(&sz[lr][lc]) = lr < nr ? *(const device bfloat4*)(zb + size_t(lr) * LW8_RANK + lc) : z4;
    *(threadgroup bfloat4*)(&sz[lr][lc + 4u]) = lr < nr ? *(const device bfloat4*)(zb + size_t(lr) * LW8_RANK + lc + 4u) : z4;
  }
  const uint gd = d0 + lr;
  *(threadgroup bfloat4*)(&sf[lr][lc]) = gd < LW8_H ? *(const device bfloat4*)(forget + size_t(gd) * LW8_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sf[lr][lc + 4u]) = gd < LW8_H ? *(const device bfloat4*)(forget + size_t(gd) * LW8_RANK + lc + 4u) : z4;
  *(threadgroup bfloat4*)(&sg_w[lr][lc]) = gd < LW8_H ? *(const device bfloat4*)(gain + size_t(gd) * LW8_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sg_w[lr][lc + 4u]) = gd < LW8_H ? *(const device bfloat4*)(gain + size_t(gd) * LW8_RANK + lc + 4u) : z4;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint dl = t & 15u, rl = t >> 4;
  const uint d = d0 + dl;
  if (d >= LW8_H || rl >= nr) return;
  float fdot = 0.0f, gdot = 0.0f;
  for (uint k = 0u; k < LW8_RANK; k += 4u) {
    const float4 fv = float4(*(threadgroup bfloat4*)(&sf[dl][k]));
    const float4 gv = float4(*(threadgroup bfloat4*)(&sg_w[dl][k]));
    const float4 zv = float4(*(threadgroup bfloat4*)(&sz[rl][k]));
    fdot += fv.x * zv.x; fdot += fv.y * zv.y; fdot += fv.z * zv.z; fdot += fv.w * zv.w;
    gdot += gv.x * zv.x; gdot += gv.y * zv.y; gdot += gv.z * zv.z; gdot += gv.w * zv.w;
  }
  const float f = precise::tanh(fdot);
  const float g = precise::tanh(gdot);
  const float keep = 1.0f - f;
  const uint row = row0 + rl;
  const float left = keep * h[size_t(row) * LW8_H + d];
  const float right = g * m[size_t(row) * a.stride + d];
  out[size_t(row) * LW8_H + d] = left + right;
}

// Single-launch F32 -> BF16 RMSNorm across 1..3 roles (32 B TG, 256 thr, 0-ULP to sp_norm).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_norm_roles_w8(
    const device float* x0 [[buffer(0)]], const device float* x1 [[buffer(1)]],
    const device float* x2 [[buffer(2)]], const device bfloat* w0 [[buffer(3)]],
    const device bfloat* w1 [[buffer(4)]], const device bfloat* w2 [[buffer(5)]],
    device bfloat* y0 [[buffer(6)]], device bfloat* y1 [[buffer(7)]],
    device bfloat* y2 [[buffer(8)]], constant InkLw8NormArgs& a [[buffer(9)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x, role = tg.y;
  if (row >= a.rows || role >= a.roles) return;
  const device float* xr = ((role == 0u) ? x0 : ((role == 1u) ? x1 : x2)) + size_t(row) * LW8_H;
  const device bfloat* wr = (role == 0u) ? w0 : ((role == 1u) ? w1 : w2);
  device bfloat* yr = ((role == 0u) ? y0 : ((role == 1u) ? y1 : y2)) + size_t(row) * LW8_H;
  float val[9];
  float ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const float v = xr[t + k * 256u];
    val[k] = v;
    ss = fma(v, v, ss);
  }
  threadgroup float part[8];
  const float red = simd_sum(ss);
  if (lane == 0u) part[t / 32u] = red;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  const float inv = precise::rsqrt(precise::divide(total, 2304.0f) + LW8_EPS);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    yr[d] = bfloat(float(wr[d]) * (val[k] * inv));
  }
}
