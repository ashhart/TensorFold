// Shared EXL3 codebook math, tile placement, and circular bit-packing primitives for CUDA quantizer kernels.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>
#include "common/l2_policy.cuh"

__device__ __forceinline__ void tf_exl3q_pdl_enter() {
  tf_common::pdl_launch();
  tf_common::pdl_wait();
}

struct TfExl3qFwhtArgs {
  uint32_t k;
  uint32_t n;
  uint32_t scale_mode;
  uint32_t pad0;
};

struct TfExl3qLdlqArgs {
  uint32_t k;
  uint32_t n;
  uint32_t block_k;
  uint32_t hat_row;
  uint32_t row_start;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};

struct TfExl3qViterbiArgs {
  uint32_t n;
  uint32_t strip_row;
  uint32_t hat_row;
  uint32_t tile_n_start;
  uint32_t batch_tiles;
  uint32_t halves;
  uint32_t q_stride;
  uint32_t trellis_base;
  uint32_t write_deq;
  uint32_t codebook;
  uint32_t pred_pack_shift;
  uint32_t flags;
};

// Exact EXL3 codebook arithmetic with a single FP16 round per state, bit-identical to exl3_format.zig.
template <uint32_t Cb>
__device__ __forceinline__ __half tf_exl3q_value_cb(uint16_t state) {
  uint32_t x = static_cast<uint32_t>(state) * (Cb == 2u ? 0x83DCD12Du : Cb == 1u ? 0xCBAC1FEDu : 89226354u);
  if constexpr (Cb == 2u) {
    const uint32_t h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
    const float sc = __half2float(__ushort_as_half(0x1EEEu));
    const float of = __half2float(__ushort_as_half(0xC931u));
    return __float2half_rn(fmaf(static_cast<float>(h), sc, of));
  }
  if constexpr (Cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const float lo = __half2float(__ushort_as_half(static_cast<uint16_t>(x & 0xFFFFu)));
  const float hi = __half2float(__ushort_as_half(static_cast<uint16_t>(x >> 16)));
  return __float2half_rn(lo + hi);
}

__device__ __forceinline__ __half tf_exl3q_value(uint16_t state, uint32_t codebook) {
  if (codebook == 2u) return tf_exl3q_value_cb<2u>(state);
  if (codebook == 1u) return tf_exl3q_value_cb<1u>(state);
  return tf_exl3q_value_cb<0u>(state);
}

__device__ __forceinline__ uint32_t tf_exl3q_step_bits(uint32_t halves, uint32_t p) {
  return (halves & 1u) ? (((halves - 1u) >> 1) + (p & 1u)) : (halves >> 1);
}

__device__ __forceinline__ float tf_exl3q_warp_min(float v) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, d));
  }
  return v;
}

__device__ __forceinline__ void tf_exl3q_resolve_tile(
    const TfExl3qViterbiArgs& a, uint32_t bid, uint32_t& trellis_idx,
    uint32_t& row_base, uint32_t& hat_row_base, uint32_t& col_base) {
  trellis_idx = a.trellis_base + bid;
  if (a.strip_row == 0xFFFFFFFFu) {
    const uint32_t tiles_n = a.n >> 4;
    const uint32_t tk = trellis_idx / tiles_n;
    const uint32_t tn = trellis_idx - tk * tiles_n;
    row_base = tk << 4;
    hat_row_base = row_base;
    col_base = tn << 4;
  } else {
    row_base = a.strip_row;
    hat_row_base = a.hat_row;
    col_base = (a.tile_n_start + bid) << 4;
  }
}

__device__ __forceinline__ void tf_exl3q_store_pred_warp(
    uint8_t* pred_row, uint32_t q_base, uint32_t lane, uint32_t best_u, uint32_t pred_pack_shift) {
  if (pred_pack_shift == 2u) {
    const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, best_u, 1);
    const uint32_t u2 = __shfl_down_sync(0xFFFFFFFFu, best_u, 2);
    const uint32_t u3 = __shfl_down_sync(0xFFFFFFFFu, best_u, 3);
    const uint32_t b = (best_u & 3u) | ((u1 & 3u) << 2) | ((u2 & 3u) << 4) | ((u3 & 3u) << 6);
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b, 4);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b, 8);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b, 12);
    if ((lane & 15u) == 0u) {
      reinterpret_cast<uint32_t*>(pred_row)[(q_base + lane) >> 4] = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  } else if (pred_pack_shift == 1u) {
    const uint32_t p2 = (best_u & 0xFu) | ((__shfl_down_sync(0xFFFFFFFFu, best_u, 1) & 0xFu) << 4);
    const uint32_t p4 = p2 | (__shfl_down_sync(0xFFFFFFFFu, p2, 2) << 8);
    const uint32_t p8 = p4 | (__shfl_down_sync(0xFFFFFFFFu, p4, 4) << 16);
    if ((lane & 7u) == 0u) {
      reinterpret_cast<uint32_t*>(pred_row)[(q_base + lane) >> 3] = p8;
    }
  } else {
    const uint32_t p2 = (best_u & 0xFFu) | ((__shfl_down_sync(0xFFFFFFFFu, best_u, 1) & 0xFFu) << 8);
    const uint32_t p4 = p2 | (__shfl_down_sync(0xFFFFFFFFu, p2, 2) << 16);
    if ((lane & 3u) == 0u) {
      reinterpret_cast<uint32_t*>(pred_row)[(q_base + lane) >> 2] = p4;
    }
  }
}

// Parallel MSB-first bit-packer and dequantization scatter for integer width K in 1..8.
template <uint32_t K>
__device__ __forceinline__ void tf_exl3q_pack_fixed_k(
    float* w_hat, int16_t* trellis_out, const TfExl3qViterbiArgs& a,
    const uint16_t* sh_emitted, uint32_t* sh_words32,
    uint32_t trellis_idx, uint32_t hat_row_base, uint32_t p_row, uint32_t p_col, uint32_t col_base, uint32_t tid) {
  constexpr uint32_t n_u32 = K * 8u;
  constexpr uint32_t mask = (1u << K) - 1u;
  if (tid < n_u32) {
    const uint32_t w_start = tid << 5;
    const uint32_t w_end = w_start + 32u;
    const uint32_t p_first = w_start / K;
    const uint32_t p_last = min(255u, (w_end - 1u) / K);
    uint32_t w32 = 0u;
    for (uint32_t p = p_first; p <= p_last; ++p) {
      const uint32_t p_start = p * K;
      const uint32_t p_end = p_start + K;
      const uint32_t chunk = static_cast<uint32_t>(sh_emitted[p]) & mask;
      if (p_start >= w_start) {
        w32 |= (p_end <= w_end) ? (chunk << (w_end - p_end)) : (chunk >> (p_end - w_end));
      } else {
        const uint32_t keep = p_end - w_start;
        w32 |= (chunk & ((1u << keep) - 1u)) << (32u - keep);
      }
    }
    sh_words32[tid] = w32;
    const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * static_cast<uint64_t>(K * 16u);
    trellis_out[out_base + 2ull * tid] = static_cast<int16_t>(static_cast<uint16_t>(w32 & 0xFFFFu));
    trellis_out[out_base + 2ull * tid + 1ull] = static_cast<int16_t>(static_cast<uint16_t>(w32 >> 16));
  }
  __syncthreads();
  if (a.write_deq != 0u && tid < 256u) {
    constexpr uint32_t ring = 256u * K;
    const uint32_t end = (tid + 1u) * K;
    const uint32_t start = (end + ring - 16u) % ring;
    const uint32_t wi = start >> 5;
    const uint32_t off = start & 31u;
    const uint32_t lo = sh_words32[wi];
    uint16_t s16;
    if (off <= 16u) {
      s16 = static_cast<uint16_t>(lo >> (16u - off));
    } else {
      const uint32_t hi = sh_words32[(wi + 1u) % n_u32];
      s16 = static_cast<uint16_t>((lo << (off - 16u)) | (hi >> (48u - off)));
    }
    w_hat[static_cast<uint64_t>(hat_row_base + p_row) * static_cast<uint64_t>(a.n) + static_cast<uint64_t>(col_base + p_col)] =
        __half2float(tf_exl3q_value(s16, a.codebook));
  }
}
