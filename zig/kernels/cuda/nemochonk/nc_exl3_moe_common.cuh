// Shared ABI structs and fused FWHT128 epilogue for NemoChonk SM12.1 EXL3 MoE kernels.
#pragma once
#include "nc_common.cuh"
#include "../exl3_decode.cuh"

using namespace tf_exl3;

// Streaming L1::no_allocate + L2::evict_first EXL3 / FITQ 2.0 tile lane-word load.
template <int K2>
__device__ __forceinline__ void nc_exl3_ldg_lane_evict(
    const uint32_t* tile, int lane, uint32_t (&w)[lane_words<K2>()]) {
  if constexpr (K2 > FITQ) {
    ldg_lane_words<K2>(tile, lane, w);
    return;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  int word, offset;
  lane_start<K2>(lane, word, offset);
#pragma unroll
  for (int i = 0; i < lane_words<K2>(); ++i) {
    w[i] = tf_common::ld_nc_evict_first32(tile + (word + i) % tile_words<K2>());
  }
#else
  ldg_lane_words<K2>(tile, lane, w);
#endif
}

struct NcExl3Expert {
  const uint8_t* w1_trellis;
  const uint8_t* w2_trellis;
  const half* w1_svh;
  const half* w2_suh;
  const half* w2_svh;
  uint32_t active_i;
  uint32_t padded_i;
  uint64_t w1_n_stride;
  uint64_t w2_n_stride;
};

struct NcExl3Bucket {
  uint32_t local_e;
  uint32_t offset;
  uint32_t count;
  uint32_t pad;
};

struct NcExl3MoeArgs {
  uint32_t rows;
  uint32_t latent;
  uint32_t max_inter;
  uint32_t experts;
  uint32_t topk;
  uint32_t e_lo;
  uint32_t e_count;
  float clamp_scale;
};

// Fused 128-col FWHT epilogue operating on smem ep[MAX_R][132] -> act_rot (IS_W1) or xp_out (!IS_W1).
template <bool IS_W1, uint32_t N_WARPS, uint32_t MAX_R>
__device__ __forceinline__ void nc_xp_exl3_fused_epilogue(
    const float (&ep)[MAX_R][132],
    const NcExl3Expert* __restrict__ d,
    void* __restrict__ out_ptr,
    uint32_t col0,
    uint32_t row_base,
    uint32_t r_cnt,
    uint32_t out_stride,
    float clamp_scale,
    uint32_t warp,
    uint32_t lane) {
  const uint32_t c_loc = lane * 4u;
  const uint32_t col = col0 + c_loc;
  if constexpr (IS_W1) {
    const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w1_svh + col));
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
    const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(d->w2_suh + col));
    const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
    const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
    const float svh[4] = { s0.x, s0.y, s1.x, s1.y };
    const float suh[4] = { u0.x, u0.y, u1.x, u1.y };
    const uint32_t active_i = d->active_i;
    half* dst_base = reinterpret_cast<half*>(out_ptr);
    for (uint32_t r = warp; r < r_cnt; r += N_WARPS) {
      float v[4] = { ep[r][c_loc], ep[r][c_loc + 1u], ep[r][c_loc + 2u], ep[r][c_loc + 3u] };
      fwht128(v, static_cast<int>(lane));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float act = 0.0f;
        if (col + static_cast<uint32_t>(j) < active_i) {
          const float x = nc_bf16_round((v[j] * HAD_SCALE) * svh[j]);
          act = nc_bf16_round(nc_clamped_relu2(x, clamp_scale));
        }
        v[j] = act * suh[j];
      }
      fwht128(v, static_cast<int>(lane));
      const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
      const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
      *reinterpret_cast<uint2*>(dst_base + static_cast<uint64_t>(row_base + r) * out_stride + col) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    }
  } else {
    const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w2_svh + col));
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
    __nv_bfloat16* dst_base = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    for (uint32_t r = warp; r < r_cnt; r += N_WARPS) {
      float v[4] = { ep[r][c_loc], ep[r][c_loc + 1u], ep[r][c_loc + 2u], ep[r][c_loc + 3u] };
      fwht128(v, static_cast<int>(lane));
      const float4 out4 = make_float4(
          (v[0] * HAD_SCALE) * s0.x,
          (v[1] * HAD_SCALE) * s0.y,
          (v[2] * HAD_SCALE) * s1.x,
          (v[3] * HAD_SCALE) * s1.y);
      *reinterpret_cast<uint2*>(dst_base + static_cast<uint64_t>(row_base + r) * out_stride + col) = nc_pack_bf4(out4);
    }
  }
}

// FITQ 2.0 MoE finish: * |fq2_svh| -> FWHT128 -> * copysign(HAD_SCALE, fq2_svh).
__device__ __forceinline__ void nc_xp_fq2_finish(float (&v)[4], int lane, const float* svh_f32_col) {
  const float4 s4 = __ldg(reinterpret_cast<const float4*>(svh_f32_col));
  const float s[4] = { s4.x, s4.y, s4.z, s4.w };
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], fabsf(s[j]));
  fwht128(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = __fmul_rn(__int_as_float(__float_as_int(HAD_SCALE) | (__float_as_int(s[j]) & 0x80000000)), v[j]);
  }
}

// Fused 128-col FITQ 2.0 MoE epilogue on smem ep[MAX_R][132] -> act_rot (IS_W1) or xp_out (!IS_W1).
template <bool IS_W1, uint32_t N_WARPS, uint32_t MAX_R>
__device__ __forceinline__ void nc_xp_fq2_fused_epilogue(
    const float (&ep)[MAX_R][132],
    const NcExl3Expert* __restrict__ d,
    void* __restrict__ out_ptr,
    uint32_t col0,
    uint32_t row_base,
    uint32_t r_cnt,
    uint32_t out_stride,
    float clamp_scale,
    uint32_t warp,
    uint32_t lane) {
  const uint32_t c_loc = lane * 4u;
  const uint32_t col = col0 + c_loc;
  if constexpr (IS_W1) {
    const float* svh_ptr = reinterpret_cast<const float*>(d->w1_svh) + col;
    const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(d->w2_suh + col));
    const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
    const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
    const float suh[4] = { u0.x, u0.y, u1.x, u1.y };
    const uint32_t active_i = d->active_i;
    half* dst_base = reinterpret_cast<half*>(out_ptr);
    for (uint32_t r = warp; r < r_cnt; r += N_WARPS) {
      float v[4] = { ep[r][c_loc], ep[r][c_loc + 1u], ep[r][c_loc + 2u], ep[r][c_loc + 3u] };
      nc_xp_fq2_finish(v, static_cast<int>(lane), svh_ptr);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float act = 0.0f;
        if (col + static_cast<uint32_t>(j) < active_i) {
          const float x = nc_bf16_round(v[j]);
          act = nc_bf16_round(nc_clamped_relu2(x, clamp_scale));
        }
        v[j] = act * suh[j];
      }
      fwht128(v, static_cast<int>(lane));
      const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
      const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
      *reinterpret_cast<uint2*>(dst_base + static_cast<uint64_t>(row_base + r) * out_stride + col) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    }
  } else {
    const float* svh_ptr = reinterpret_cast<const float*>(d->w2_svh) + col;
    __nv_bfloat16* dst_base = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    for (uint32_t r = warp; r < r_cnt; r += N_WARPS) {
      float v[4] = { ep[r][c_loc], ep[r][c_loc + 1u], ep[r][c_loc + 2u], ep[r][c_loc + 3u] };
      nc_xp_fq2_finish(v, static_cast<int>(lane), svh_ptr);
      const float4 out4 = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<uint2*>(dst_base + static_cast<uint64_t>(row_base + r) * out_stride + col) = nc_pack_bf4(out4);
    }
  }
}
