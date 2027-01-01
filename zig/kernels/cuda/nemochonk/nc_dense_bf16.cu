// Exact native BF16 roofline GEMV (r=1,2,3,4,5,8), fused Gate+Down, fused LM-head argmax, and ReLU^2 activation.
#include "nc_dense_common.cuh"

__device__ __forceinline__ float nc_bf16_dot8(uint4 xv, uint4 wv, float acc) {
  const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
  const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
  const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
  const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
  acc = fmaf(x0.x, w0.x, acc);
  acc = fmaf(x0.y, w0.y, acc);
  acc = fmaf(x0.z, w0.z, acc);
  acc = fmaf(x0.w, w0.w, acc);
  acc = fmaf(x1.x, w1.x, acc);
  acc = fmaf(x1.y, w1.y, acc);
  acc = fmaf(x1.z, w1.z, acc);
  acc = fmaf(x1.w, w1.w, acc);
  return acc;
}

__device__ __forceinline__ float nc_bf16_dot8_f(float4 x0, float4 x1, uint4 wv, float acc) {
  const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
  const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
  acc = fmaf(x0.x, w0.x, acc);
  acc = fmaf(x0.y, w0.y, acc);
  acc = fmaf(x0.z, w0.z, acc);
  acc = fmaf(x0.w, w0.w, acc);
  acc = fmaf(x1.x, w1.x, acc);
  acc = fmaf(x1.y, w1.y, acc);
  acc = fmaf(x1.z, w1.z, acc);
  acc = fmaf(x1.w, w1.w, acc);
  return acc;
}

// Identical 8-lane reduction path for K <= 768 across all RB so r=1 and r=2..8 match bit-for-bit.
template <typename OutT, int RB>
__device__ __forceinline__ void nc_bf16_gemv_k768_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    DenseArgs a) {
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t n = blockIdx.x * 16u + (tid >> 3);
  const uint32_t sl = tid & 7u;
  const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n < a.N ? n : 0u) * a.K);
  const uint32_t blocks = a.K >> 3;
  const uint64_t pol = tf_common::ld_nc_evict_pol();
  qmm_frag::grid_wait();
  if (n >= a.N) return;
  for (uint32_t r0 = 0; r0 < a.rows; r0 += RB) {
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (r0 + static_cast<uint32_t>(r) < a.rows) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.x_stride);
    }
    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint32_t b = sl; b < blocks; b += 8u) {
      const uint4 wv = tf_common::ld_nc_evict(wr + b, pol);
#pragma unroll
      for (int r = 0; r < RB; ++r) acc[r] = nc_bf16_dot8(xp[r][b], wv, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      float v = nc_tree8(acc[r]);
      if (sl == 0u && r0 + static_cast<uint32_t>(r) < a.rows) {
        if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
        Y[static_cast<uint64_t>(r0 + static_cast<uint32_t>(r)) * a.y_stride + n] = nc_cast_out<OutT>(v);
      }
    }
  }
}

// Single-row BF16 GEMV (K > 768): 4 rows/warp = 16 rows/block, reusing X 4x and issuing 4x uint4 MLP.
template <typename OutT>
__device__ __forceinline__ void nc_bf16_gemv_r1_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    DenseArgs a) {
  if (a.K <= 768u) {
    nc_bf16_gemv_k768_impl<OutT, 1>(X, W, Y, a);
    return;
  }
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 4u;
  const bool live = (n0 < a.N);
  const uint32_t blocks = a.K >> 3;
  const uint4* xq = reinterpret_cast<const uint4*>(X);
  const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(live ? n0 : 0u) * a.K);
  const bool h1 = live && (n0 + 1u < a.N), h2 = live && (n0 + 2u < a.N), h3 = live && (n0 + 3u < a.N);
  const uint4* w1 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h1 ? (n0 + 1u) : (live ? n0 : 0u)) * a.K);
  const uint4* w2 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h2 ? (n0 + 2u) : (live ? n0 : 0u)) * a.K);
  const uint4* w3 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h3 ? (n0 + 3u) : (live ? n0 : 0u)) * a.K);
  const uint64_t pol = tf_common::ld_nc_evict_pol();
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  uint4 q0, q1, q2, q3;
  if (live && lane < blocks) {
    q0 = tf_common::ld_nc_evict(w0 + lane, pol);
    if (h1) q1 = tf_common::ld_nc_evict(w1 + lane, pol);
    if (h2) q2 = tf_common::ld_nc_evict(w2 + lane, pol);
    if (h3) q3 = tf_common::ld_nc_evict(w3 + lane, pol);
  }
  qmm_frag::grid_wait();
  if (!live) return;
  for (uint32_t b = lane; b < blocks; b += 32u) {
    const uint4 xv = xq[b];
    const uint32_t bn = b + 32u;
    uint4 n0v, n1v, n2v, n3v;
    if (bn < blocks) {
      n0v = tf_common::ld_nc_evict(w0 + bn, pol);
      if (h1) n1v = tf_common::ld_nc_evict(w1 + bn, pol);
      if (h2) n2v = tf_common::ld_nc_evict(w2 + bn, pol);
      if (h3) n3v = tf_common::ld_nc_evict(w3 + bn, pol);
    }
    const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
    const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
    a0 = nc_bf16_dot8_f(x0, x1, q0, a0);
    if (h1) a1 = nc_bf16_dot8_f(x0, x1, q1, a1);
    if (h2) a2 = nc_bf16_dot8_f(x0, x1, q2, a2);
    if (h3) a3 = nc_bf16_dot8_f(x0, x1, q3, a3);
    if (bn < blocks) { q0 = n0v; q1 = n1v; q2 = n2v; q3 = n3v; }
  }
  float v0 = nc_warp_sum(a0);
  float v1 = h1 ? nc_warp_sum(a1) : 0.0f;
  float v2 = h2 ? nc_warp_sum(a2) : 0.0f;
  float v3 = h3 ? nc_warp_sum(a3) : 0.0f;
  if (lane == 0u) {
    if (a.clamp_scale > 0.0f) {
      v0 = nc_clamped_relu2(v0, a.clamp_scale);
      if (h1) v1 = nc_clamped_relu2(v1, a.clamp_scale);
      if (h2) v2 = nc_clamped_relu2(v2, a.clamp_scale);
      if (h3) v3 = nc_clamped_relu2(v3, a.clamp_scale);
    }
    Y[n0] = nc_cast_out<OutT>(v0);
    if (h1) Y[n0 + 1u] = nc_cast_out<OutT>(v1);
    if (h2) Y[n0 + 2u] = nc_cast_out<OutT>(v2);
    if (h3) Y[n0 + 3u] = nc_cast_out<OutT>(v3);
  }
}

// Multi-row BF16 GEMV (r=2,3,4,5): 2 rows/warp = 8 rows/block for K > 768 (16 rows/block for K <= 768).
template <typename OutT, int RB>
__device__ __forceinline__ void nc_bf16_gemv_2rw_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    DenseArgs a) {
  if (a.K <= 768u) {
    nc_bf16_gemv_k768_impl<OutT, RB>(X, W, Y, a);
    return;
  }
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  const uint32_t blocks = a.K >> 3;
  const uint64_t pol = tf_common::ld_nc_evict_pol();
  qmm_frag::grid_wait();
  if (n0 >= a.N) return;
  const bool h1 = (n0 + 1u < a.N);
  const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0) * a.K);
  const uint4* w1 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h1 ? (n0 + 1u) : n0) * a.K);
  for (uint32_t r0 = 0; r0 < a.rows; r0 += RB) {
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (r0 + static_cast<uint32_t>(r) < a.rows) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.x_stride);
    }
    float a0[RB], a1[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint32_t b = lane; b < blocks; b += 32u) {
      const uint4 q0 = tf_common::ld_nc_evict(w0 + b, pol);
      const uint4 q1 = tf_common::ld_nc_evict(w1 + b, pol);
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xp[r][b];
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        a0[r] = nc_bf16_dot8_f(x0, x1, q0, a0[r]);
        if (h1) a1[r] = nc_bf16_dot8_f(x0, x1, q1, a1[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      float v0 = nc_warp_sum(a0[r]);
      float v1 = h1 ? nc_warp_sum(a1[r]) : 0.0f;
      if (lane == 0u && r0 + static_cast<uint32_t>(r) < a.rows) {
        const uint64_t row_off = static_cast<uint64_t>(r0 + static_cast<uint32_t>(r)) * a.y_stride;
        if (a.clamp_scale > 0.0f) {
          v0 = nc_clamped_relu2(v0, a.clamp_scale);
          if (h1) v1 = nc_clamped_relu2(v1, a.clamp_scale);
        }
        Y[row_off + n0] = nc_cast_out<OutT>(v0);
        if (h1) Y[row_off + n0 + 1u] = nc_cast_out<OutT>(v1);
      }
    }
  }
}

// Wide multi-row BF16 GEMV (r=6..15): 1 row/warp = 4 rows/block for K > 768 (16 rows/block for K <= 768).
template <typename OutT, int RB>
__device__ __forceinline__ void nc_bf16_gemv_1rw_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    DenseArgs a) {
  if (a.K <= 768u) {
    nc_bf16_gemv_k768_impl<OutT, RB>(X, W, Y, a);
    return;
  }
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n = blockIdx.x * 4u + sg;
  const uint32_t blocks = a.K >> 3;
  const uint64_t pol = tf_common::ld_nc_evict_pol();
  qmm_frag::grid_wait();
  if (n >= a.N) return;
  const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n) * a.K);
  for (uint32_t r0 = 0; r0 < a.rows; r0 += RB) {
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (r0 + static_cast<uint32_t>(r) < a.rows) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.x_stride);
    }
    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint32_t b = lane; b < blocks; b += 32u) {
      const uint4 wv = tf_common::ld_nc_evict(wr + b, pol);
#pragma unroll
      for (int r = 0; r < RB; ++r) acc[r] = nc_bf16_dot8(xp[r][b], wv, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      float v = nc_warp_sum(acc[r]);
      if (lane == 0u && r0 + static_cast<uint32_t>(r) < a.rows) {
        if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
        Y[static_cast<uint64_t>(r0 + static_cast<uint32_t>(r)) * a.y_stride + n] = nc_cast_out<OutT>(v);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_bf16_gemv_bf16_r1(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Y, DenseArgs a) {
  nc_bf16_gemv_r1_impl<__nv_bfloat16>(X, W, Y, a);
}
extern "C" __global__ void __launch_bounds__(128) nc_bf16_gemv_f32_r1(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Y, DenseArgs a) {
  nc_bf16_gemv_r1_impl<float>(X, W, Y, a);
}

#define NC_BF16_2RW_DEF(SYM, T, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W, T* __restrict__ Y, DenseArgs a) { \
    nc_bf16_gemv_2rw_impl<T, RB>(X, W, Y, a); \
  }
NC_BF16_2RW_DEF(nc_bf16_gemv_bf16_r2, __nv_bfloat16, 2) NC_BF16_2RW_DEF(nc_bf16_gemv_bf16_r3, __nv_bfloat16, 3)
NC_BF16_2RW_DEF(nc_bf16_gemv_bf16_r4, __nv_bfloat16, 4) NC_BF16_2RW_DEF(nc_bf16_gemv_bf16_r5, __nv_bfloat16, 5)
NC_BF16_2RW_DEF(nc_bf16_gemv_f32_r2, float, 2) NC_BF16_2RW_DEF(nc_bf16_gemv_f32_r3, float, 3)
NC_BF16_2RW_DEF(nc_bf16_gemv_f32_r4, float, 4) NC_BF16_2RW_DEF(nc_bf16_gemv_f32_r5, float, 5)

extern "C" __global__ void __launch_bounds__(128) nc_bf16_gemv_bf16_r8(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Y, DenseArgs a) {
  nc_bf16_gemv_1rw_impl<__nv_bfloat16, 8>(X, W, Y, a);
}
extern "C" __global__ void __launch_bounds__(128) nc_bf16_gemv_f32_r8(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Y, DenseArgs a) {
  nc_bf16_gemv_1rw_impl<float, 8>(X, W, Y, a);
}

// Fused exact BF16 router gate (F32) + latent down_proj (BF16) in 1 launch (K = 3072).
__device__ __forceinline__ void nc_gd_store(
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down, GateDownArgs a, uint32_t rr, uint32_t n, float v) {
  if (n < a.N_gate) {
    Y_gate[static_cast<uint64_t>(rr) * a.N_gate + n] = v;
  } else {
    Y_down[static_cast<uint64_t>(rr) * a.N_down + (n - a.N_gate)] = __float2bfloat16(v);
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_bf16_gate_down_r1(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_gate,
    __nv_bfloat16* __restrict__ Y_down,
    GateDownArgs a) {
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t total_N = a.N_gate + a.N_down;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 4u;
  const bool live = (n0 < total_N);
  const uint32_t blocks = a.K >> 3;
  const uint4* xq = reinterpret_cast<const uint4*>(X);
  const bool h1 = live && (n0 + 1u < total_N), h2 = live && (n0 + 2u < total_N), h3 = live && (n0 + 3u < total_N);
  const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(live ? n0 : 0u) * a.K);
  const uint4* w1 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h1 ? (n0 + 1u) : (live ? n0 : 0u)) * a.K);
  const uint4* w2 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h2 ? (n0 + 2u) : (live ? n0 : 0u)) * a.K);
  const uint4* w3 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h3 ? (n0 + 3u) : (live ? n0 : 0u)) * a.K);
  const uint64_t pol = tf_common::ld_nc_evict_pol();
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  uint4 q0, q1, q2, q3;
  if (live && lane < blocks) {
    q0 = tf_common::ld_nc_evict(w0 + lane, pol);
    if (h1) q1 = tf_common::ld_nc_evict(w1 + lane, pol);
    if (h2) q2 = tf_common::ld_nc_evict(w2 + lane, pol);
    if (h3) q3 = tf_common::ld_nc_evict(w3 + lane, pol);
  }
  qmm_frag::grid_wait();
  if (!live) return;
  for (uint32_t b = lane; b < blocks; b += 32u) {
    const uint4 xv = xq[b];
    const uint32_t bn = b + 32u;
    uint4 n0v, n1v, n2v, n3v;
    if (bn < blocks) {
      n0v = tf_common::ld_nc_evict(w0 + bn, pol);
      if (h1) n1v = tf_common::ld_nc_evict(w1 + bn, pol);
      if (h2) n2v = tf_common::ld_nc_evict(w2 + bn, pol);
      if (h3) n3v = tf_common::ld_nc_evict(w3 + bn, pol);
    }
    const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
    const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
    a0 = nc_bf16_dot8_f(x0, x1, q0, a0);
    if (h1) a1 = nc_bf16_dot8_f(x0, x1, q1, a1);
    if (h2) a2 = nc_bf16_dot8_f(x0, x1, q2, a2);
    if (h3) a3 = nc_bf16_dot8_f(x0, x1, q3, a3);
    if (bn < blocks) { q0 = n0v; q1 = n1v; q2 = n2v; q3 = n3v; }
  }
  const float v0 = nc_warp_sum(a0);
  const float v1 = h1 ? nc_warp_sum(a1) : 0.0f;
  const float v2 = h2 ? nc_warp_sum(a2) : 0.0f;
  const float v3 = h3 ? nc_warp_sum(a3) : 0.0f;
  if (lane == 0u) {
    nc_gd_store(Y_gate, Y_down, a, 0u, n0, v0);
    if (h1) nc_gd_store(Y_gate, Y_down, a, 0u, n0 + 1u, v1);
    if (h2) nc_gd_store(Y_gate, Y_down, a, 0u, n0 + 2u, v2);
    if (h3) nc_gd_store(Y_gate, Y_down, a, 0u, n0 + 3u, v3);
  }
}

template <int RB>
__device__ __forceinline__ void nc_bf16_gd_2rw_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_gate,
    __nv_bfloat16* __restrict__ Y_down,
    GateDownArgs a) {
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t total_N = a.N_gate + a.N_down;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  const uint32_t blocks = a.K >> 3;
  const uint64_t pol = tf_common::ld_nc_evict_pol();
  qmm_frag::grid_wait();
  if (n0 >= total_N) return;
  const bool h1 = (n0 + 1u < total_N);
  const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0) * a.K);
  const uint4* w1 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h1 ? (n0 + 1u) : n0) * a.K);
  for (uint32_t r0 = 0; r0 < a.rows; r0 += RB) {
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (r0 + static_cast<uint32_t>(r) < a.rows) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.K);
    }
    float a0[RB], a1[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint32_t b = lane; b < blocks; b += 32u) {
      const uint4 q0 = tf_common::ld_nc_evict(w0 + b, pol);
      const uint4 q1 = tf_common::ld_nc_evict(w1 + b, pol);
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xp[r][b];
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        a0[r] = nc_bf16_dot8_f(x0, x1, q0, a0[r]);
        if (h1) a1[r] = nc_bf16_dot8_f(x0, x1, q1, a1[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const float v0 = nc_warp_sum(a0[r]);
      const float v1 = h1 ? nc_warp_sum(a1[r]) : 0.0f;
      if (lane == 0u && r0 + static_cast<uint32_t>(r) < a.rows) {
        const uint32_t rr = r0 + static_cast<uint32_t>(r);
        nc_gd_store(Y_gate, Y_down, a, rr, n0, v0);
        if (h1) nc_gd_store(Y_gate, Y_down, a, rr, n0 + 1u, v1);
      }
    }
  }
}

#define NC_BF16_GD_DEF(SYM, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W, \
      float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down, GateDownArgs a) { \
    nc_bf16_gd_2rw_impl<RB>(X, W, Y_gate, Y_down, a); \
  }
NC_BF16_GD_DEF(nc_bf16_gate_down_r2, 2) NC_BF16_GD_DEF(nc_bf16_gate_down_r3, 3) NC_BF16_GD_DEF(nc_bf16_gate_down_r4, 4)
NC_BF16_GD_DEF(nc_bf16_gate_down_r5, 5) NC_BF16_GD_DEF(nc_bf16_gate_down_r8, 8)

// Exact fused BF16 LM-head + argmax (r=1, K <= 4096): stages FP32 X bank-conflict-free, streams 2 rows/warp.
struct ArgmaxPartOut {
  float val;
  uint32_t idx;
};

__device__ __forceinline__ bool nc_better_pair(float v, uint32_t i, float bv, uint32_t bi) {
  return (v > bv) || (v == bv && i < bi);
}

extern "C" __global__ void __launch_bounds__(256) nc_bf16_lmhead_argmax_r1(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    ArgmaxPartOut* __restrict__ part,
    DenseArgs a,
    uint32_t row_off) {
  __shared__ float4 s_x[16][2][32];
  __shared__ float s_bv[8];
  __shared__ uint32_t s_bi[8];
  qmm_frag::grid_launch();

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t blocks = a.K >> 3;
  const uint32_t steps = (blocks + 31u) >> 5;
  const uint64_t pol = tf_common::ld_nc_evict_pol();

  const uint4* xq = reinterpret_cast<const uint4*>(X);
  qmm_frag::grid_wait();
  for (uint32_t b = tid; b < blocks; b += 256u) {
    const uint4 xv = xq[b];
    const uint32_t st = b >> 5;
    const uint32_t ln = b & 31u;
    s_x[st][0][ln] = nc_bf16x4(make_uint2(xv.x, xv.y));
    s_x[st][1][ln] = nc_bf16x4(make_uint2(xv.z, xv.w));
  }
  __syncthreads();

  const uint32_t blk_rows = (a.N + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < a.N) ? (row_beg + blk_rows) : a.N;

  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;

  for (uint32_t n0 = row_beg + sg * 2u; n0 < row_end; n0 += 16u) {
    const uint32_t n1 = n0 + 1u;
    const bool h1 = (n1 < row_end);
    const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0) * a.K);
    const uint4* w1 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(h1 ? n1 : n0) * a.K);
    float acc0 = 0.0f, acc1 = 0.0f;
    uint4 q0, q1;
    if (lane < blocks) {
      q0 = tf_common::ld_nc_evict(w0 + lane, pol);
      if (h1) q1 = tf_common::ld_nc_evict(w1 + lane, pol);
    }
    for (uint32_t st = 0; st < steps; ++st) {
      const uint32_t b = (st << 5) | lane;
      const uint32_t bn = b + 32u;
      uint4 n0v, n1v;
      if (bn < blocks) {
        n0v = tf_common::ld_nc_evict(w0 + bn, pol);
        if (h1) n1v = tf_common::ld_nc_evict(w1 + bn, pol);
      }
      if (b < blocks) {
        const float4 x0 = s_x[st][0][lane];
        const float4 x1 = s_x[st][1][lane];
        acc0 = nc_bf16_dot8_f(x0, x1, q0, acc0);
        if (h1) acc1 = nc_bf16_dot8_f(x0, x1, q1, acc1);
      }
      if (bn < blocks) { q0 = n0v; q1 = n1v; }
    }
    const float v0 = nc_warp_sum(acc0);
    const float v1 = h1 ? nc_warp_sum(acc1) : -INFINITY;
    if (lane == 0u) {
      if (nc_better_pair(v0, row_off + n0, bv, bi)) { bv = v0; bi = row_off + n0; }
      if (h1 && nc_better_pair(v1, row_off + n1, bv, bi)) { bv = v1; bi = row_off + n1; }
    }
  }

  if (lane == 0u) { s_bv[sg] = bv; s_bi[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_bv[0];
    uint32_t ri = s_bi[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      if (nc_better_pair(s_bv[w], s_bi[w], rv, ri)) { rv = s_bv[w]; ri = s_bi[w]; }
    }
    part[blockIdx.x] = { rv, ri };
  }
}

// Vectorized in-place clamped squared ReLU on BF16 tensor (used after cuBLAS BF16 GEMM during prefill).
extern "C" __global__ void __launch_bounds__(256) nc_clamped_relu2_inplace(
    __nv_bfloat16* Y,
    uint32_t total_elems,
    float clamp_scale) {
  qmm_frag::grid_launch();
  const uint32_t vec_idx = blockIdx.x * 256u + threadIdx.x;
  const uint32_t vec_n = total_elems >> 3;
  qmm_frag::grid_wait();
  if (vec_idx >= vec_n) return;
  uint4* p = reinterpret_cast<uint4*>(Y) + vec_idx;
  const uint4 v = *p;
  float4 a = nc_bf16x4(make_uint2(v.x, v.y));
  float4 b = nc_bf16x4(make_uint2(v.z, v.w));
  a.x = nc_clamped_relu2(a.x, clamp_scale);
  a.y = nc_clamped_relu2(a.y, clamp_scale);
  a.z = nc_clamped_relu2(a.z, clamp_scale);
  a.w = nc_clamped_relu2(a.w, clamp_scale);
  b.x = nc_clamped_relu2(b.x, clamp_scale);
  b.y = nc_clamped_relu2(b.y, clamp_scale);
  b.z = nc_clamped_relu2(b.z, clamp_scale);
  b.w = nc_clamped_relu2(b.w, clamp_scale);
  const uint2 pa = nc_pack_bf4(a);
  const uint2 pb = nc_pack_bf4(b);
  *p = make_uint4(pa.x, pa.y, pb.x, pb.y);
}
