// NemoChonk SM12.1 4.0/3.0 bpw EXL3 (mcg) dense rotations, decode MMA, and FP16 dequantizer.
#include "nc_common.cuh"
#include "../exl3_decode.cuh"

using namespace tf_exl3;

struct NcExl3RotInArgs {
  uint32_t rows, k, x_stride, pad;
};

struct NcExl3RotOutArgs {
  uint32_t rows, n, y_stride, splits;
};

struct NcExl3Relu2RotArgs {
  uint32_t rows, n, splits, pad;
  float clamp_scale;
};

struct NcExl3DenseArgs {
  uint32_t rows, n, k, splits;
  uint64_t ks, ns;
};

// Rotate BF16 X [rows, x_stride] * FP16 suh [k] -> FWHT128 -> FP16 rotated [rows, k].
extern "C" __global__ void __launch_bounds__(128) nc_exl3_rot_in(
    const __nv_bfloat16* __restrict__ x,
    const half* __restrict__ suh,
    half* __restrict__ rotated,
    NcExl3RotInArgs a) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.k) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const float4 xv = nc_bf16x4(__ldg(reinterpret_cast<const uint2*>(x + static_cast<uint64_t>(row) * a.x_stride + col)));
  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  float v[4] = { xv.x * s0.x, xv.y * s0.y, xv.z * s1.x, xv.w * s1.y };
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(rotated + static_cast<uint64_t>(row) * a.k + col) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

// Sum splits FP32 partial outputs -> FWHT128 -> * FP16 svh -> BF16 Y [rows, y_stride].
extern "C" __global__ void __launch_bounds__(128) nc_exl3_rot_out(
    const float* __restrict__ sums,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    NcExl3RotOutArgs a) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.n) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const uint64_t stride = static_cast<uint64_t>(a.rows) * a.n;
  const uint64_t off = static_cast<uint64_t>(row) * a.n + col;
  float4 acc = *reinterpret_cast<const float4*>(sums + off);
  for (uint32_t s = 1u; s < a.splits; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(sums + off + static_cast<uint64_t>(s) * stride);
    acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
  }
  float v[4] = { acc.x, acc.y, acc.z, acc.w };
  fwht128(v, static_cast<int>(lane));
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(svh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const float4 out4 = make_float4(
      (v[0] * HAD_SCALE) * s0.x,
      (v[1] * HAD_SCALE) * s0.y,
      (v[2] * HAD_SCALE) * s1.x,
      (v[3] * HAD_SCALE) * s1.y);
  *reinterpret_cast<uint2*>(y + static_cast<uint64_t>(row) * a.y_stride + col) = nc_pack_bf4(out4);
}

// Fused W1 rot_out -> nc_clamped_relu2 -> W2 rot_in for DenseFFN & Shared experts.
extern "C" __global__ void __launch_bounds__(128) nc_exl3_rot_out_relu2_rot_in(
    const float* __restrict__ sums,
    const half* __restrict__ svh_w1,
    const half* __restrict__ suh_w2,
    half* __restrict__ act_rot,
    NcExl3Relu2RotArgs a) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.n) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const uint64_t stride = static_cast<uint64_t>(a.rows) * a.n;
  const uint64_t off = static_cast<uint64_t>(row) * a.n + col;
  float4 acc = *reinterpret_cast<const float4*>(sums + off);
  for (uint32_t s = 1u; s < a.splits; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(sums + off + static_cast<uint64_t>(s) * stride);
    acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
  }
  float v[4] = { acc.x, acc.y, acc.z, acc.w };
  fwht128(v, static_cast<int>(lane));
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(svh_w1 + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh_w2 + col));
  const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  const float sv[4] = { s0.x, s0.y, s1.x, s1.y };
  const float su[4] = { u0.x, u0.y, u1.x, u1.y };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x = nc_bf16_round((v[j] * HAD_SCALE) * sv[j]);
    const float act = nc_bf16_round(nc_clamped_relu2(x, a.clamp_scale));
    v[j] = act * su[j];
  }
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(act_rot + off) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

// Prefill FP16-input rot_out: reads FP16 cuBLAS output -> FWHT128 -> * FP16 svh -> BF16 Y.
extern "C" __global__ void __launch_bounds__(128) nc_exl3_rot_out_f16(
    const half* __restrict__ sums_f16,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ y,
    NcExl3RotOutArgs a) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.n) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const uint64_t off = static_cast<uint64_t>(row) * a.n + col;
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(sums_f16 + off));
  const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  float v[4] = { a0.x, a0.y, a1.x, a1.y };
  fwht128(v, static_cast<int>(lane));
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(svh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const float4 out4 = make_float4(
      (v[0] * HAD_SCALE) * s0.x,
      (v[1] * HAD_SCALE) * s0.y,
      (v[2] * HAD_SCALE) * s1.x,
      (v[3] * HAD_SCALE) * s1.y);
  *reinterpret_cast<uint2*>(y + static_cast<uint64_t>(row) * a.y_stride + col) = nc_pack_bf4(out4);
}

// Prefill FP16-input fused W1 rot_out -> nc_clamped_relu2 -> W2 rot_in.
extern "C" __global__ void __launch_bounds__(128) nc_exl3_rot_out_relu2_rot_in_f16(
    const half* __restrict__ sums_f16,
    const half* __restrict__ svh_w1,
    const half* __restrict__ suh_w2,
    half* __restrict__ act_rot,
    NcExl3Relu2RotArgs a) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t row = blockIdx.y;
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= a.rows || blk * 128u >= a.n) return;
  const uint32_t col = blk * 128u + lane * 4u;
  const uint64_t off = static_cast<uint64_t>(row) * a.n + col;
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(sums_f16 + off));
  const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  float v[4] = { a0.x, a0.y, a1.x, a1.y };
  fwht128(v, static_cast<int>(lane));
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(svh_w1 + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh_w2 + col));
  const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  const float sv[4] = { s0.x, s0.y, s1.x, s1.y };
  const float su[4] = { u0.x, u0.y, u1.x, u1.y };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x = nc_bf16_round((v[j] * HAD_SCALE) * sv[j]);
    const float act = nc_bf16_round(nc_clamped_relu2(x, a.clamp_scale));
    v[j] = act * su[j];
  }
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(act_rot + off) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

// 3.0/4.0 bpw mcg dense Tensor Core MMA matmul for 1..16 rows with fixed K-split across MAX_R=4,8,16.
template <int K2, uint32_t MAX_R>
__device__ __forceinline__ void nc_exl3_small_impl(
    const half* __restrict__ X,
    const uint8_t* __restrict__ trellis,
    float* __restrict__ sums,
    NcExl3DenseArgs a) {
  __shared__ float part[4][MAX_R][32];
  const uint32_t w0 = blockIdx.x * 32u;
  const uint32_t split_id = blockIdx.z;
  if (w0 >= a.n || split_id >= a.splits) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t k_tiles = a.k >> 4;
  const uint32_t n_parts = a.splits * 4u;
  const uint32_t my_p = split_id * 4u + warp;
  const uint32_t kt0 = (k_tiles * my_p) / n_parts;
  const uint32_t kt1 = (k_tiles * (my_p + 1u)) / n_parts;

  const bool live0 = g < a.rows;
  const bool live1 = (MAX_R > 8u) && ((g + 8u) < a.rows);
  const half* x0 = X + static_cast<uint64_t>(live0 ? g : 0u) * a.k + kt0 * 16u + 2u * t;
  const half* x1 = X + static_cast<uint64_t>(live1 ? (g + 8u) : 0u) * a.k + kt0 * 16u + 2u * t;
  const uint8_t* r0 = trellis + static_cast<uint64_t>(kt0) * a.ks + static_cast<uint64_t>(w0 / 16u) * a.ns;

  float d0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

  // 1-stage software-pipelined trellis prefetch hides DRAM latency behind decode_lane + mma16816.
  if (kt0 < kt1) {
    uint32_t w_lo[lane_words<K2>()], w_hi[lane_words<K2>()];
    ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), w_lo);
    ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0 + a.ns), static_cast<int>(lane), w_hi);
    r0 += a.ks;

    for (uint32_t kt = kt0; kt < kt1; ++kt) {
      uint32_t af[4];
      af[0] = live0 ? *reinterpret_cast<const uint32_t*>(x0) : 0u;
      af[1] = live1 ? *reinterpret_cast<const uint32_t*>(x1) : 0u;
      af[2] = live0 ? *reinterpret_cast<const uint32_t*>(x0 + 8u) : 0u;
      af[3] = live1 ? *reinterpret_cast<const uint32_t*>(x1 + 8u) : 0u;
      x0 += 16u;
      x1 += 16u;

      uint32_t nw_lo[lane_words<K2>()], nw_hi[lane_words<K2>()];
      if (kt + 1u < kt1) {
        ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), nw_lo);
        ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0 + a.ns), static_cast<int>(lane), nw_hi);
        r0 += a.ks;
      }

      uint32_t b0[2], b1[2], b2[2], b3[2];
      decode_lane<K2, CB_MCG>(w_lo, static_cast<int>(lane), b0, b1);
      decode_lane<K2, CB_MCG>(w_hi, static_cast<int>(lane), b2, b3);
      mma16816(d0, af, b0);
      mma16816(d1, af, b1);
      mma16816(d2, af, b2);
      mma16816(d3, af, b3);

      if (kt + 1u < kt1) {
#pragma unroll
        for (int i = 0; i < lane_words<K2>(); ++i) { w_lo[i] = nw_lo[i]; w_hi[i] = nw_hi[i]; }
      }
    }
  }

  if (live0) {
    part[warp][g][0u + 2u * t] = d0[0]; part[warp][g][1u + 2u * t] = d0[1];
    part[warp][g][8u + 2u * t] = d1[0]; part[warp][g][9u + 2u * t] = d1[1];
    part[warp][g][16u + 2u * t] = d2[0]; part[warp][g][17u + 2u * t] = d2[1];
    part[warp][g][24u + 2u * t] = d3[0]; part[warp][g][25u + 2u * t] = d3[1];
  }
  if (live1) {
    part[warp][g + 8u][0u + 2u * t] = d0[2]; part[warp][g + 8u][1u + 2u * t] = d0[3];
    part[warp][g + 8u][8u + 2u * t] = d1[2]; part[warp][g + 8u][9u + 2u * t] = d1[3];
    part[warp][g + 8u][16u + 2u * t] = d2[2]; part[warp][g + 8u][17u + 2u * t] = d2[3];
    part[warp][g + 8u][24u + 2u * t] = d3[2]; part[warp][g + 8u][25u + 2u * t] = d3[3];
  }
  __syncthreads();

  for (uint32_t r = warp; r < a.rows; r += 4u) {
    const float v = part[0][r][lane] + part[1][r][lane] + part[2][r][lane] + part[3][r][lane];
    const uint64_t dst_row = static_cast<uint64_t>(split_id) * a.rows + r;
    sums[dst_row * a.n + w0 + lane] = v;
  }
}

#define NC_EXL3_SMALL_DEF(SYM, K2, MR) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const half* __restrict__ X, const uint8_t* __restrict__ trellis, float* __restrict__ sums, NcExl3DenseArgs a) { \
    nc_exl3_small_impl<K2, MR>(X, trellis, sums, a); \
  }

NC_EXL3_SMALL_DEF(nc_exl3_k4_small_m4, 8, 4u)
NC_EXL3_SMALL_DEF(nc_exl3_k4_small_m8, 8, 8u)
NC_EXL3_SMALL_DEF(nc_exl3_k4_small, 8, 16u)
NC_EXL3_SMALL_DEF(nc_exl3_k3_small_m4, 6, 4u)
NC_EXL3_SMALL_DEF(nc_exl3_k3_small_m8, 6, 8u)
NC_EXL3_SMALL_DEF(nc_exl3_k3_small, 6, 16u)

// Dequantize 3.0/4.0 bpw mcg trellis -> FP16 row-major W [N, K] with coalesced 16B stores.
template <int K2>
__device__ __forceinline__ void nc_exl3_deq_f16_impl(
    const uint8_t* __restrict__ trellis,
    half* __restrict__ W,
    NcExl3DenseArgs a) {
  __shared__ uint32_t sm[4][16][8];
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t nt = blockIdx.x;
  const uint32_t kt = blockIdx.y * 4u + warp;
  const uint32_t n0 = nt * 16u;
  const uint32_t k0 = kt * 16u;
  if (n0 >= a.n || k0 >= a.k) return;

  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint8_t* tile = trellis + static_cast<uint64_t>(kt) * a.ks + static_cast<uint64_t>(nt) * a.ns;
  uint32_t w[lane_words<K2>()];
  ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(tile), static_cast<int>(lane), w);
  uint32_t b0[2], b1[2];
  decode_lane<K2, CB_MCG>(w, static_cast<int>(lane), b0, b1);

  sm[warp][g][t] = b0[0];
  sm[warp][g][t + 4u] = b0[1];
  sm[warp][g + 8u][t] = b1[0];
  sm[warp][g + 8u][t + 4u] = b1[1];
  __syncwarp();

  const uint32_t wr = lane >> 1;
  const uint32_t wc = (lane & 1u) << 2;
  const uint4 out = make_uint4(
      sm[warp][wr][wc],
      sm[warp][wr][wc + 1u],
      sm[warp][wr][wc + 2u],
      sm[warp][wr][wc + 3u]);
  *reinterpret_cast<uint4*>(W + static_cast<uint64_t>(n0 + wr) * a.k + k0 + (wc << 1)) = out;
}

extern "C" __global__ void __launch_bounds__(128) nc_exl3_k4_deq_f16(
    const uint8_t* __restrict__ trellis,
    half* __restrict__ W,
    NcExl3DenseArgs a) {
  nc_exl3_deq_f16_impl<8>(trellis, W, a);
}

extern "C" __global__ void __launch_bounds__(128) nc_exl3_k3_deq_f16(
    const uint8_t* __restrict__ trellis,
    half* __restrict__ W,
    NcExl3DenseArgs a) {
  nc_exl3_deq_f16_impl<6>(trellis, W, a);
}
