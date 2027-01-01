// Bit-exact LBF11 (11.3-bit lossless BF16) roofline GEMV (r=1,2,3,4,5,8), fused Gate+Down, and fused LM-head argmax.
#include "nc_dense_common.cuh"

// Single-row LBF11 GEMV: 2 rows/warp overlapped + g+1 pipelined streaming decode (identical reduction to r=2..8).
template <typename OutT>
__device__ __forceinline__ void nc_lbf11_gemv_r1_impl(
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y,
    DenseArgs a,
    uint32_t e_base) {
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  const bool live = (n0 < a.N);
  const bool h1 = live && (n0 + 1u < a.N);
  const uint32_t G = a.K >> 8;
  const uint64_t b0_base = static_cast<uint64_t>(live ? n0 : 0u) * G;
  const uint64_t b1_base = static_cast<uint64_t>(h1 ? (n0 + 1u) : (live ? n0 : 0u)) * G;
  NcLbf11Raw r0, r1;
  if (live && G > 0u) {
    r0 = nc_lbf11_fetch_raw(sm, bp, b0_base, lane);
    r1 = h1 ? nc_lbf11_fetch_raw(sm, bp, b1_base, lane) : r0;
  }
  qmm_frag::grid_wait();
  if (!live) return;
  const uint4* xq = reinterpret_cast<const uint4*>(X);
  float a0 = 0.0f, a1 = 0.0f;
  if (G > 0u) {
    uint4 xv = xq[lane];
    for (uint32_t g = 0u; g < G; ++g) {
      uint4 xv_n;
      NcLbf11Raw r0_n, r1_n;
      const bool has_nxt = (g + 1u < G);
      if (has_nxt) {
        xv_n = xq[(g + 1u) * 32u + lane];
        r0_n = nc_lbf11_fetch_raw(sm, bp, b0_base + g + 1u, lane);
        if (h1) r1_n = nc_lbf11_fetch_raw(sm, bp, b1_base + g + 1u, lane);
      }
      const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
      const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
      const uint4 wv0 = nc_lbf11_unpack_u4(r0, esc_off, esc, b0_base + g, lane, e_base);
      a0 = nc_lbf11_dot8_u4(x0, x1, wv0, a0);
      if (h1) {
        const uint4 wv1 = nc_lbf11_unpack_u4(r1, esc_off, esc, b1_base + g, lane, e_base);
        a1 = nc_lbf11_dot8_u4(x0, x1, wv1, a1);
      }
      if (has_nxt) {
        xv = xv_n;
        r0 = r0_n;
        if (h1) r1 = r1_n;
      }
    }
  }
  float v0 = nc_warp_sum(a0);
  float v1 = h1 ? nc_warp_sum(a1) : 0.0f;
  if (lane == 0u) {
    if (a.clamp_scale > 0.0f) {
      v0 = nc_clamped_relu2(v0, a.clamp_scale);
      if (h1) v1 = nc_clamped_relu2(v1, a.clamp_scale);
    }
    Y[n0] = nc_cast_out<OutT>(v0);
    if (h1) Y[n0 + 1u] = nc_cast_out<OutT>(v1);
  }
}

// Multi-row LBF11 GEMV (r=2,3,4,5): 2 rows/warp overlapped streaming decode, exact same reduction order as r=1.
template <typename OutT, int RB>
__device__ __forceinline__ void nc_lbf11_gemv_2rw_impl(
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y,
    DenseArgs a,
    uint32_t e_base) {
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  qmm_frag::grid_wait();
  if (n0 >= a.N) return;
  const bool h1 = (n0 + 1u < a.N);
  const uint32_t G = a.K >> 8;
  const uint64_t b0_base = static_cast<uint64_t>(n0) * G;
  const uint64_t b1_base = static_cast<uint64_t>(h1 ? (n0 + 1u) : n0) * G;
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
    for (uint32_t g = 0u; g < G; ++g) {
      const NcLbf11Raw raw0 = nc_lbf11_fetch_raw(sm, bp, b0_base + g, lane);
      const NcLbf11Raw raw1 = h1 ? nc_lbf11_fetch_raw(sm, bp, b1_base + g, lane) : raw0;
      const uint4 wv0 = nc_lbf11_unpack_u4(raw0, esc_off, esc, b0_base + g, lane, e_base);
      const uint4 wv1 = h1 ? nc_lbf11_unpack_u4(raw1, esc_off, esc, b1_base + g, lane, e_base) : wv0;
      const float4 w0a = nc_bf16x4(make_uint2(wv0.x, wv0.y));
      const float4 w0b = nc_bf16x4(make_uint2(wv0.z, wv0.w));
      const float4 w1a = h1 ? nc_bf16x4(make_uint2(wv1.x, wv1.y)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float4 w1b = h1 ? nc_bf16x4(make_uint2(wv1.z, wv1.w)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xp[r][g * 32u + lane];
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        a0[r] = nc_lbf11_dot8_f4(x0, x1, w0a, w0b, a0[r]);
        if (h1) a1[r] = nc_lbf11_dot8_f4(x0, x1, w1a, w1b, a1[r]);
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

// Wide multi-row LBF11 GEMV (r=6..15, tree verify M=7..12): 1 row/warp = 4 rows/block, g+1 pipelined.
template <typename OutT, int RB>
__device__ __forceinline__ void nc_lbf11_gemv_1rw_impl(
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y,
    DenseArgs a,
    uint32_t e_base) {
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n = blockIdx.x * 4u + sg;
  qmm_frag::grid_wait();
  if (n >= a.N) return;
  const uint32_t G = a.K >> 8;
  const uint64_t b_base = static_cast<uint64_t>(n) * G;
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
    if (G > 0u) {
      NcLbf11Raw raw = nc_lbf11_fetch_raw(sm, bp, b_base, lane);
      for (uint32_t g = 0u; g < G; ++g) {
        NcLbf11Raw raw_n;
        const bool has_nxt = (g + 1u < G);
        if (has_nxt) raw_n = nc_lbf11_fetch_raw(sm, bp, b_base + g + 1u, lane);
        const uint4 wv = nc_lbf11_unpack_u4(raw, esc_off, esc, b_base + g, lane, e_base);
        const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
        const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
#pragma unroll
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = xp[r][g * 32u + lane];
          const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
          const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
          acc[r] = nc_lbf11_dot8_f4(x0, x1, w0, w1, acc[r]);
        }
        if (has_nxt) raw = raw_n;
      }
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

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gemv_bf16_r1(
    const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, __nv_bfloat16* __restrict__ Y,
    DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_r1_impl<__nv_bfloat16>(X, sm, bp, eo, esc, Y, a, e_base); }

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gemv_f32_r1(
    const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, float* __restrict__ Y,
    DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_r1_impl<float>(X, sm, bp, eo, esc, Y, a, e_base); }

#define NC_LBF11_2RW_DEF(SYM, T, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, T* __restrict__ Y, \
      DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_2rw_impl<T, RB>(X, sm, bp, eo, esc, Y, a, e_base); }
NC_LBF11_2RW_DEF(nc_lbf11_gemv_bf16_r2, __nv_bfloat16, 2) NC_LBF11_2RW_DEF(nc_lbf11_gemv_bf16_r3, __nv_bfloat16, 3)
NC_LBF11_2RW_DEF(nc_lbf11_gemv_bf16_r4, __nv_bfloat16, 4) NC_LBF11_2RW_DEF(nc_lbf11_gemv_bf16_r5, __nv_bfloat16, 5)
NC_LBF11_2RW_DEF(nc_lbf11_gemv_f32_r2, float, 2) NC_LBF11_2RW_DEF(nc_lbf11_gemv_f32_r3, float, 3)
NC_LBF11_2RW_DEF(nc_lbf11_gemv_f32_r4, float, 4) NC_LBF11_2RW_DEF(nc_lbf11_gemv_f32_r5, float, 5)

#define NC_LBF11_1RW_DEF(SYM, T, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, T* __restrict__ Y, \
      DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_1rw_impl<T, RB>(X, sm, bp, eo, esc, Y, a, e_base); }
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r1, __nv_bfloat16, 1) NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r2, __nv_bfloat16, 2)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r3, __nv_bfloat16, 3) NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r4, __nv_bfloat16, 4)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r5, __nv_bfloat16, 5)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r1, float, 1) NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r2, float, 2)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r3, float, 3) NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r4, float, 4)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r5, float, 5)

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gemv_bf16_r8(
    const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, __nv_bfloat16* __restrict__ Y,
    DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_1rw_impl<__nv_bfloat16, 8>(X, sm, bp, eo, esc, Y, a, e_base); }

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gemv_f32_r8(
    const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, float* __restrict__ Y,
    DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_1rw_impl<float, 8>(X, sm, bp, eo, esc, Y, a, e_base); }

// Fused bit-exact LBF11 router gate (F32) + latent down_proj (BF16) in 1 launch (2 rows/warp = 8 rows/block).
__device__ __forceinline__ void nc_lbf11_gd_store(
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down, GateDownArgs a, uint32_t rr, uint32_t n, float v) {
  if (n < a.N_gate) {
    Y_gate[static_cast<uint64_t>(rr) * a.N_gate + n] = v;
  } else {
    Y_down[static_cast<uint64_t>(rr) * a.N_down + (n - a.N_gate)] = __float2bfloat16(v);
  }
}

template <int RB>
__device__ __forceinline__ void nc_lbf11_gd_impl(
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc,
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down,
    GateDownArgs a, uint32_t e_base) {
  qmm_frag::grid_launch();
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t total_N = a.N_gate + a.N_down;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  qmm_frag::grid_wait();
  if (n0 >= total_N) return;
  const bool h1 = (n0 + 1u < total_N);
  const uint32_t G = a.K >> 8;
  const uint64_t b0_base = static_cast<uint64_t>(n0) * G;
  const uint64_t b1_base = static_cast<uint64_t>(h1 ? (n0 + 1u) : n0) * G;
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
    for (uint32_t g = 0u; g < G; ++g) {
      const NcLbf11Raw raw0 = nc_lbf11_fetch_raw(sm, bp, b0_base + g, lane);
      const NcLbf11Raw raw1 = h1 ? nc_lbf11_fetch_raw(sm, bp, b1_base + g, lane) : raw0;
      const uint4 wv0 = nc_lbf11_unpack_u4(raw0, eo, esc, b0_base + g, lane, e_base);
      const uint4 wv1 = h1 ? nc_lbf11_unpack_u4(raw1, eo, esc, b1_base + g, lane, e_base) : wv0;
      const float4 w0a = nc_bf16x4(make_uint2(wv0.x, wv0.y));
      const float4 w0b = nc_bf16x4(make_uint2(wv0.z, wv0.w));
      const float4 w1a = h1 ? nc_bf16x4(make_uint2(wv1.x, wv1.y)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float4 w1b = h1 ? nc_bf16x4(make_uint2(wv1.z, wv1.w)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xp[r][g * 32u + lane];
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        a0[r] = nc_lbf11_dot8_f4(x0, x1, w0a, w0b, a0[r]);
        if (h1) a1[r] = nc_lbf11_dot8_f4(x0, x1, w1a, w1b, a1[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const float v0 = nc_warp_sum(a0[r]);
      const float v1 = h1 ? nc_warp_sum(a1[r]) : 0.0f;
      if (lane == 0u && r0 + static_cast<uint32_t>(r) < a.rows) {
        const uint32_t rr = r0 + static_cast<uint32_t>(r);
        nc_lbf11_gd_store(Y_gate, Y_down, a, rr, n0, v0);
        if (h1) nc_lbf11_gd_store(Y_gate, Y_down, a, rr, n0 + 1u, v1);
      }
    }
  }
}

#define NC_LBF11_GD_DEF(SYM, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, \
      float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down, \
      GateDownArgs a, uint32_t e_base) { nc_lbf11_gd_impl<RB>(X, sm, bp, eo, esc, Y_gate, Y_down, a, e_base); }
NC_LBF11_GD_DEF(nc_lbf11_gate_down_r1, 1) NC_LBF11_GD_DEF(nc_lbf11_gate_down_r2, 2) NC_LBF11_GD_DEF(nc_lbf11_gate_down_r3, 3)
NC_LBF11_GD_DEF(nc_lbf11_gate_down_r4, 4) NC_LBF11_GD_DEF(nc_lbf11_gate_down_r5, 5) NC_LBF11_GD_DEF(nc_lbf11_gate_down_r8, 8)

// Exact fused LBF11 LM-head + argmax (r=1, K <= 4096) with optional ASCII_32K draft-to-vocab LUT.
struct ArgmaxPartOut {
  float val;
  uint32_t idx;
};

__device__ __forceinline__ bool nc_lbf11_better(float v, uint32_t i, float bv, uint32_t bi) {
  return (v > bv) || (v == bv && i < bi);
}

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_lmhead_argmax_r1(
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ row_lut,
    ArgmaxPartOut* __restrict__ part,
    DenseArgs a,
    uint32_t e_base,
    uint32_t row_off) {
  qmm_frag::grid_launch();
  __shared__ float s_bv[4];
  __shared__ uint32_t s_bi[4];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t G = a.K >> 8;
  const uint4* xq = reinterpret_cast<const uint4*>(X);

  const uint32_t blk_rows = (a.N + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < a.N) ? (row_beg + blk_rows) : a.N;
  qmm_frag::grid_wait();

  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;

  for (uint32_t n0 = row_beg + sg * 2u; n0 < row_end; n0 += 8u) {
    const uint32_t n1 = n0 + 1u;
    const bool h1 = (n1 < row_end);
    const uint64_t b0_base = static_cast<uint64_t>(n0) * G;
    const uint64_t b1_base = static_cast<uint64_t>(h1 ? n1 : n0) * G;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (G > 0u) {
      uint4 xv = xq[lane];
      NcLbf11Raw r0 = nc_lbf11_fetch_raw(sm, bp, b0_base, lane);
      NcLbf11Raw r1 = h1 ? nc_lbf11_fetch_raw(sm, bp, b1_base, lane) : r0;
      for (uint32_t g = 0u; g < G; ++g) {
        uint4 xv_n;
        NcLbf11Raw r0_n, r1_n;
        const bool has_nxt = (g + 1u < G);
        if (has_nxt) {
          xv_n = xq[(g + 1u) * 32u + lane];
          r0_n = nc_lbf11_fetch_raw(sm, bp, b0_base + g + 1u, lane);
          if (h1) r1_n = nc_lbf11_fetch_raw(sm, bp, b1_base + g + 1u, lane);
        }
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        const uint4 wv0 = nc_lbf11_unpack_u4(r0, esc_off, esc, b0_base + g, lane, e_base);
        acc0 = nc_lbf11_dot8_u4(x0, x1, wv0, acc0);
        if (h1) {
          const uint4 wv1 = nc_lbf11_unpack_u4(r1, esc_off, esc, b1_base + g, lane, e_base);
          acc1 = nc_lbf11_dot8_u4(x0, x1, wv1, acc1);
        }
        if (has_nxt) {
          xv = xv_n;
          r0 = r0_n;
          if (h1) r1 = r1_n;
        }
      }
    }
    const float v0 = nc_warp_sum(acc0);
    const float v1 = h1 ? nc_warp_sum(acc1) : -INFINITY;
    if (lane == 0u) {
      const uint32_t id0 = (row_lut != nullptr) ? __ldg(row_lut + n0) : (row_off + n0);
      if (nc_lbf11_better(v0, id0, bv, bi)) { bv = v0; bi = id0; }
      if (h1) {
        const uint32_t id1 = (row_lut != nullptr) ? __ldg(row_lut + n1) : (row_off + n1);
        if (nc_lbf11_better(v1, id1, bv, bi)) { bv = v1; bi = id1; }
      }
    }
  }

  if (lane == 0u) { s_bv[sg] = bv; s_bi[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_bv[0];
    uint32_t ri = s_bi[0];
    for (uint32_t w = 1u; w < 4u; ++w) {
      if (nc_lbf11_better(s_bv[w], s_bi[w], rv, ri)) { rv = s_bv[w]; ri = s_bi[w]; }
    }
    part[blockIdx.x] = { rv, ri };
  }
}

extern "C" __global__ void __launch_bounds__(256) nc_lbf11_lmhead_argmax_join(
    const ArgmaxPartOut* parts,
    uint32_t* __restrict__ out_tok,
    uint32_t n_parts) {
  qmm_frag::grid_launch();
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  qmm_frag::grid_wait();
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t i = tid; i < n_parts; i += 256u) {
    const ArgmaxPartOut p = parts[i];
    if (nc_lbf11_better(p.val, p.idx, bv, bi)) { bv = p.val; bi = p.idx; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (nc_lbf11_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      if (nc_lbf11_better(s_v[w], s_i[w], rv, ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    out_tok[0] = ri;
  }
}

struct DraftTop4Out {
  uint32_t ids[4];
  float probs[4];
};

__device__ __forceinline__ void nc_top4_insert(float (&tv)[4], uint32_t (&ti)[4], float v, uint32_t id) {
  if (!nc_lbf11_better(v, id, tv[3], ti[3])) return;
  int pos = 3;
  while (pos > 0 && nc_lbf11_better(v, id, tv[pos - 1], ti[pos - 1])) {
    tv[pos] = tv[pos - 1];
    ti[pos] = ti[pos - 1];
    --pos;
  }
  tv[pos] = v;
  ti[pos] = id;
}

// Exact top-4 softmax over ASCII_32K draft logits for `rows` parallel tree nodes (grid.x = rows).
extern "C" __global__ void __launch_bounds__(256) nc_draft_top4_softmax(
    const float* logits,
    const uint32_t* __restrict__ row_lut,
    DraftTop4Out* __restrict__ out,
    uint32_t V,
    uint32_t stride) {
  qmm_frag::grid_launch();
  __shared__ float s_tv[256][4];
  __shared__ uint32_t s_ti[256][4];
  __shared__ float s_sum[8];
  __shared__ float s_max;

  const uint32_t r = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const float* row = logits + static_cast<uint64_t>(r) * stride;
  qmm_frag::grid_wait();

  float tv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  uint32_t ti[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
  for (uint32_t i = tid; i < V; i += 256u) {
    const float v = row[i];
    const uint32_t id = (row_lut != nullptr) ? __ldg(row_lut + i) : i;
    nc_top4_insert(tv, ti, v, id);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) { s_tv[tid][k] = tv[k]; s_ti[tid][k] = ti[k]; }
  __syncthreads();

  for (uint32_t step = 128u; step > 0u; step >>= 1) {
    if (tid < step) {
#pragma unroll
      for (int k = 0; k < 4; ++k) nc_top4_insert(tv, ti, s_tv[tid + step][k], s_ti[tid + step][k]);
#pragma unroll
      for (int k = 0; k < 4; ++k) { s_tv[tid][k] = tv[k]; s_ti[tid][k] = ti[k]; }
    }
    __syncthreads();
  }
  if (tid == 0u) s_max = s_tv[0][0];
  __syncthreads();

  const float mv = s_max;
  float sum = 0.0f;
  for (uint32_t i = tid; i < V; i += 256u) {
    sum += expf(row[i] - mv);
  }
  sum = nc_warp_sum(sum);
  if (lane == 0u) s_sum[sg] = sum;
  __syncthreads();

  if (tid == 0u) {
    float z = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) z += s_sum[w];
    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
    DraftTop4Out res;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      res.ids[k] = s_ti[0][k];
      res.probs[k] = expf(s_tv[0][k] - mv) * inv_z;
    }
    out[r] = res;
  }
}
