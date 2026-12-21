// Full-SRAM exact 65,536-state tail-biting Viterbi kernels on CUDA for all EXL3 widths (1.0..8.0 bpw).
#include "exl3_quant_common.cuh"
#include <math.h>

__device__ __forceinline__ uint32_t tf_exl3q_swiz(uint32_t q) {
  return q + (q >> 8);
}

template <uint32_t Warps>
__device__ __forceinline__ void tf_exl3q_warp_argmin(
    float best_v, uint32_t best_q, float* sh_warp_min, uint32_t* sh_warp_arg, uint32_t warp, uint32_t lane) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    const uint32_t oq = __shfl_xor_sync(0xFFFFFFFFu, best_q, d);
    if (ov < best_v || (ov == best_v && oq < best_q)) {
      best_v = ov;
      best_q = oq;
    }
  }
  if (lane == 0u) {
    sh_warp_min[warp] = best_v;
    sh_warp_arg[warp] = best_q;
  }
  __syncthreads();
}

template <uint32_t Warps>
__device__ __forceinline__ uint32_t tf_exl3q_reduce_warps_argmin(const float* sh_warp_min, const uint32_t* sh_warp_arg) {
  uint32_t q = sh_warp_arg[0];
  float gbest = sh_warp_min[0];
  #pragma unroll
  for (uint32_t i = 1u; i < Warps; ++i) {
    if (sh_warp_min[i] < gbest || (sh_warp_min[i] == gbest && sh_warp_arg[i] < q)) {
      gbest = sh_warp_min[i];
      q = sh_warp_arg[i];
    }
  }
  return q;
}

// One single-buffered exact DP step for integer width K in 1..3 (FP16 cost storage, L2-cached LUT).
template <uint32_t TgThreads, uint32_t K, bool RecordPred>
__device__ __forceinline__ void tf_exl3q_sram_lowk_step(
    __half* sh_cost, float* sh_warp_min, uint8_t* pred_row, const float* __restrict__ lut,
    float target, float sqrt_w, float& prev_min, uint32_t warp, uint32_t lane, uint32_t pshift) {
  constexpr uint32_t Q = 1u << (16u - K);
  constexpr uint32_t Branch = 1u << K;
  constexpr uint32_t Warps = TgThreads / 32u;
  constexpr uint32_t GCount = Q / TgThreads;
  constexpr uint32_t ShiftHi = 16u - 2u * K;
  constexpr uint32_t RMask = Branch - 1u;

  const float abs_t = fabsf(target);
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w) : 0.0f;
  const float neg_sw = -sqrt_w;
  const float sw_t = target * sqrt_w;
  const uint32_t r = lane & RMask;

  __half out_c[GCount];
  float local_min = INFINITY;

  #pragma unroll 1
  for (uint32_t g = 0u; g < GCount; ++g) {
    const uint32_t s_base = g * TgThreads + (warp << 5);
    const uint32_t q_next = s_base + lane;
    const uint32_t q_hi = q_next >> K;
    const float raw_pc = __half2float(sh_cost[tf_exl3q_swiz((r << ShiftHi) | q_hi)]);
    const float my_pc = isfinite(raw_pc) ? (raw_pc - prev_min) : INFINITY;

    float best_f = INFINITY;
    uint32_t best_u = 0u;
    #pragma unroll 4
    for (uint32_t u = 0u; u < Branch; ++u) {
      const float pc = __shfl_sync(0xFFFFFFFFu, my_pc, u, Branch);
      const float val = lut[(u << (16u - K)) | q_next];
      const float diff = fmaf(val, neg_sw, sw_t);
      const float tot = fmaf(diff, diff, pc);
      if (tot < best_f) {
        best_f = tot;
        best_u = u;
      }
    }
    if constexpr (RecordPred) {
      tf_exl3q_store_pred_warp(pred_row, s_base, lane, best_u, pshift);
    }
    const float adj = best_f - ob;
    const float clamped = isfinite(adj) ? fminf(fmaxf(adj, 0.0f), 60000.0f) : INFINITY;
    out_c[g] = __float2half_rn(clamped);
    local_min = fminf(local_min, clamped);
  }

  const float wmin = tf_exl3q_warp_min(local_min);
  if (lane == 0u) sh_warp_min[warp] = wmin;
  __syncthreads();

  #pragma unroll
  for (uint32_t g = 0u; g < GCount; ++g) {
    const uint32_t q_next = g * TgThreads + (warp << 5) + lane;
    sh_cost[tf_exl3q_swiz(q_next)] = out_c[g];
  }
  float step_min = sh_warp_min[0];
  #pragma unroll
  for (uint32_t i = 1u; i < Warps; ++i) step_min = fminf(step_min, sh_warp_min[i]);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  __syncthreads();
}

// One single-buffered exact DP step for integer width K in 4..8 (exact FP32 cost storage, L2-cached LUT).
template <uint32_t TgThreads, uint32_t K, bool RecordPred>
__device__ __forceinline__ void tf_exl3q_sram_highk_step(
    float* sh_cost, float* sh_warp_min, uint8_t* pred_row, const float* __restrict__ lut,
    float target, float sqrt_w, float& prev_min, uint32_t warp, uint32_t lane) {
  constexpr uint32_t Q = 1u << (16u - K);
  constexpr uint32_t Branch = 1u << K;
  constexpr uint32_t Warps = TgThreads / 32u;
  constexpr uint32_t GCount = Q / TgThreads;
  constexpr uint32_t ShiftHi = (16u >= 2u * K) ? (16u - 2u * K) : 0u;
  constexpr uint32_t PShift = (K == 4u) ? 1u : 0u;

  const float neg_sw = -sqrt_w;
  const float sw_t = target * sqrt_w;
  float out_c[GCount];
  float local_min = INFINITY;

  #pragma unroll 1
  for (uint32_t g = 0u; g < GCount; ++g) {
    const uint32_t s_base = g * TgThreads + (warp << 5);
    const uint32_t q_next = s_base + lane;
    const uint32_t q_hi = (K < 8u) ? (q_next >> K) : 0u;
    float best_f = INFINITY;
    uint32_t best_u = 0u;

    if constexpr (K == 4u) {
      const uint32_t r = lane & 15u;
      const float raw_pc = sh_cost[tf_exl3q_swiz((r << 8) | q_hi)];
      const float my_pc = isfinite(raw_pc) ? (raw_pc - prev_min) : INFINITY;
      #pragma unroll 4
      for (uint32_t u = 0u; u < 16u; ++u) {
        const float pc = __shfl_sync(0xFFFFFFFFu, my_pc, u, 16);
        const float val = lut[(u << 12) | q_next];
        const float diff = fmaf(val, neg_sw, sw_t);
        const float tot = fmaf(diff, diff, pc);
        if (tot < best_f) {
          best_f = tot;
          best_u = u;
        }
      }
    } else if constexpr (K == 5u) {
      const float raw_pc = sh_cost[(lane << ShiftHi) | q_hi];
      const float my_pc = isfinite(raw_pc) ? (raw_pc - prev_min) : INFINITY;
      #pragma unroll 4
      for (uint32_t u = 0u; u < 32u; ++u) {
        const float pc = __shfl_sync(0xFFFFFFFFu, my_pc, u);
        const float val = lut[(u << 11) | q_next];
        const float diff = fmaf(val, neg_sw, sw_t);
        const float tot = fmaf(diff, diff, pc);
        if (tot < best_f) {
          best_f = tot;
          best_u = u;
        }
      }
    } else {
      #pragma unroll 4
      for (uint32_t u = 0u; u < Branch; ++u) {
        const float raw_pc = sh_cost[(u << ShiftHi) | q_hi];
        const float pc = isfinite(raw_pc) ? (raw_pc - prev_min) : INFINITY;
        const float val = lut[(u << (16u - K)) | q_next];
        const float diff = fmaf(val, neg_sw, sw_t);
        const float tot = fmaf(diff, diff, pc);
        if (tot < best_f) {
          best_f = tot;
          best_u = u;
        }
      }
    }
    if constexpr (RecordPred) {
      tf_exl3q_store_pred_warp(pred_row, s_base, lane, best_u, PShift);
    }
    out_c[g] = best_f;
    local_min = fminf(local_min, best_f);
  }

  const float wmin = tf_exl3q_warp_min(local_min);
  if (lane == 0u) sh_warp_min[warp] = wmin;
  __syncthreads();

  #pragma unroll
  for (uint32_t g = 0u; g < GCount; ++g) {
    const uint32_t q_next = g * TgThreads + (warp << 5) + lane;
    sh_cost[(K == 4u) ? tf_exl3q_swiz(q_next) : q_next] = out_c[g];
  }
  float step_min = sh_warp_min[0];
  #pragma unroll
  for (uint32_t i = 1u; i < Warps; ++i) step_min = fminf(step_min, sh_warp_min[i]);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  __syncthreads();
}

template <uint32_t TgThreads, uint32_t K>
__device__ __forceinline__ void tf_exl3q_sram_fixed_impl(
    const float* __restrict__ w_in, float* __restrict__ w_hat, int16_t* __restrict__ trellis_out,
    const float* __restrict__ lut, uint8_t* __restrict__ pred_buf, const float* __restrict__ row_weights,
    const TfExl3qViterbiArgs& a) {
  const uint32_t bid = blockIdx.x;
  if (bid >= a.batch_tiles) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  constexpr uint32_t Q = 1u << (16u - K);
  constexpr uint32_t Warps = TgThreads / 32u;
  constexpr uint32_t PShift = (K <= 2u) ? 2u : ((K <= 4u) ? 1u : 0u);
  constexpr uint32_t QStrideBytes = Q >> PShift;

  extern __shared__ uint8_t dyn_smem[];
  __shared__ float sh_target[256];
  __shared__ float sh_row_sw[16];
  __shared__ float sh_warp_min[Warps];
  __shared__ uint32_t sh_warp_arg[Warps];

  uint32_t trellis_idx, row_base, hat_row_base, col_base;
  tf_exl3q_resolve_tile(a, bid, trellis_idx, row_base, hat_row_base, col_base);
  const uint32_t pl = tid >> 3;
  const uint32_t pj = tid & 7u;
  const uint32_t p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
  const uint32_t p_col = (pl >> 2) + 8u * (pj >> 2);
  if (tid < 256u) {
    sh_target[tid] = w_in[static_cast<uint64_t>(row_base + p_row) * static_cast<uint64_t>(a.n) + static_cast<uint64_t>(col_base + p_col)];
  }
  if (tid < 16u) {
    const float rw = ((a.flags & 1u) && row_weights != nullptr) ? fminf(fmaxf(row_weights[row_base + tid], 0.25f), 4.0f) : 1.0f;
    sh_row_sw[tid] = sqrtf(rw);
  }
  uint8_t* pred_tile = pred_buf + static_cast<uint64_t>(bid) * 256ull * static_cast<uint64_t>(QStrideBytes);

  if constexpr (K <= 3u) {
    __half* sh_cost = reinterpret_cast<__half*>(dyn_smem);
    for (uint32_t q = tid; q < Q; q += TgThreads) sh_cost[tf_exl3q_swiz(q)] = __float2half_rn(0.0f);
    __syncthreads();

    // Pass 1 two-sided seam warmup: 16 steps before seam (240..255) + 16 steps across seam (0..15).
    constexpr uint32_t PreSteps = 16u;
    constexpr uint32_t PostSteps = 16u;
    float prev_min = 0.0f;
    for (uint32_t p = 256u - PreSteps; p < 256u; ++p) {
      const uint32_t pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
      tf_exl3q_sram_lowk_step<TgThreads, K, false>(sh_cost, sh_warp_min, pred_tile, lut, sh_target[p], sh_row_sw[pr], prev_min, warp, lane, PShift);
    }
    for (uint32_t p = 0u; p < PostSteps; ++p) {
      const uint32_t pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
      uint8_t* pred_row = pred_tile + static_cast<uint64_t>(p) * static_cast<uint64_t>(QStrideBytes);
      tf_exl3q_sram_lowk_step<TgThreads, K, true>(sh_cost, sh_warp_min, pred_row, lut, sh_target[p], sh_row_sw[pr], prev_min, warp, lane, PShift);
    }

    float best_v = INFINITY;
    uint32_t best_q = 0u;
    for (uint32_t q = tid; q < Q; q += TgThreads) {
      const float c = __half2float(sh_cost[tf_exl3q_swiz(q)]);
      if (c < best_v || (c == best_v && q < best_q)) {
        best_v = c;
        best_q = q;
      }
    }
    tf_exl3q_warp_argmin<Warps>(best_v, best_q, sh_warp_min, sh_warp_arg, warp, lane);
    if (tid == 0u) {
      uint32_t q = tf_exl3q_reduce_warps_argmin<Warps>(sh_warp_min, sh_warp_arg);
      for (int step = static_cast<int>(PostSteps) - 1; step >= 0; --step) {
        const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * static_cast<uint64_t>(QStrideBytes) + (q >> PShift)];
        const uint32_t u = (PShift == 2u) ? ((pb >> ((q & 3u) << 1)) & 3u) : ((pb >> ((q & 1u) << 2)) & 0xFu);
        q = ((u << (16u - K)) | q) >> K;
      }
      sh_warp_arg[0] = q;
    }
    __syncthreads();
    const uint32_t anchor = sh_warp_arg[0];

    for (uint32_t q = tid; q < Q; q += TgThreads) {
      sh_cost[tf_exl3q_swiz(q)] = __float2half_rn((q == anchor) ? 0.0f : INFINITY);
    }
    __syncthreads();

    prev_min = 0.0f;
    for (uint32_t p = 0u; p < 256u; ++p) {
      const uint32_t pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
      uint8_t* pred_row = pred_tile + static_cast<uint64_t>(p) * static_cast<uint64_t>(QStrideBytes);
      tf_exl3q_sram_lowk_step<TgThreads, K, true>(sh_cost, sh_warp_min, pred_row, lut, sh_target[p], sh_row_sw[pr], prev_min, warp, lane, PShift);
    }

    uint16_t* sh_emitted = reinterpret_cast<uint16_t*>(dyn_smem);
    uint32_t* sh_words32 = reinterpret_cast<uint32_t*>(dyn_smem + 512u);
    if (tid == 0u) {
      uint32_t q = anchor;
      constexpr uint32_t mask = (1u << K) - 1u;
      for (uint32_t rev = 0u; rev < 256u; ++rev) {
        const uint32_t step = 255u - rev;
        const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * static_cast<uint64_t>(QStrideBytes) + (q >> PShift)];
        const uint32_t u = (PShift == 2u) ? ((pb >> ((q & 3u) << 1)) & 3u) : ((pb >> ((q & 1u) << 2)) & 0xFu);
        const uint32_t s = (u << (16u - K)) | q;
        sh_emitted[step] = static_cast<uint16_t>(s & mask);
        q = s >> K;
      }
    }
    __syncthreads();
    tf_exl3q_pack_fixed_k<K>(w_hat, trellis_out, a, sh_emitted, sh_words32, trellis_idx, hat_row_base, p_row, p_col, col_base, tid);
  } else {
    float* sh_cost = reinterpret_cast<float*>(dyn_smem);
    for (uint32_t q = tid; q < Q; q += TgThreads) sh_cost[(K == 4u) ? tf_exl3q_swiz(q) : q] = 0.0f;
    __syncthreads();

    // Pass 1 two-sided seam warmup: 16+16 steps for K=4, 12+12 steps for K>=5.
    constexpr uint32_t PreSteps = (K == 4u) ? 16u : 12u;
    constexpr uint32_t PostSteps = (K == 4u) ? 16u : 12u;
    float prev_min = 0.0f;
    for (uint32_t p = 256u - PreSteps; p < 256u; ++p) {
      const uint32_t pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
      tf_exl3q_sram_highk_step<TgThreads, K, false>(sh_cost, sh_warp_min, pred_tile, lut, sh_target[p], sh_row_sw[pr], prev_min, warp, lane);
    }
    for (uint32_t p = 0u; p < PostSteps; ++p) {
      const uint32_t pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
      uint8_t* pred_row = pred_tile + static_cast<uint64_t>(p) * static_cast<uint64_t>(QStrideBytes);
      tf_exl3q_sram_highk_step<TgThreads, K, true>(sh_cost, sh_warp_min, pred_row, lut, sh_target[p], sh_row_sw[pr], prev_min, warp, lane);
    }

    float best_v = INFINITY;
    uint32_t best_q = 0u;
    for (uint32_t q = tid; q < Q; q += TgThreads) {
      const float c = sh_cost[(K == 4u) ? tf_exl3q_swiz(q) : q];
      if (c < best_v || (c == best_v && q < best_q)) {
        best_v = c;
        best_q = q;
      }
    }
    tf_exl3q_warp_argmin<Warps>(best_v, best_q, sh_warp_min, sh_warp_arg, warp, lane);
    if (tid == 0u) {
      uint32_t q = tf_exl3q_reduce_warps_argmin<Warps>(sh_warp_min, sh_warp_arg);
      for (int step = static_cast<int>(PostSteps) - 1; step >= 0; --step) {
        const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * static_cast<uint64_t>(QStrideBytes) + (q >> PShift)];
        const uint32_t u = (K == 4u) ? ((pb >> ((q & 1u) << 2)) & 0xFu) : static_cast<uint32_t>(pb);
        q = ((u << (16u - K)) | q) >> K;
      }
      sh_warp_arg[0] = q;
    }
    __syncthreads();
    const uint32_t anchor = sh_warp_arg[0];

    for (uint32_t q = tid; q < Q; q += TgThreads) sh_cost[(K == 4u) ? tf_exl3q_swiz(q) : q] = (q == anchor) ? 0.0f : INFINITY;
    __syncthreads();

    prev_min = 0.0f;
    for (uint32_t p = 0u; p < 256u; ++p) {
      const uint32_t pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
      uint8_t* pred_row = pred_tile + static_cast<uint64_t>(p) * static_cast<uint64_t>(QStrideBytes);
      tf_exl3q_sram_highk_step<TgThreads, K, true>(sh_cost, sh_warp_min, pred_row, lut, sh_target[p], sh_row_sw[pr], prev_min, warp, lane);
    }

    uint16_t* sh_emitted = reinterpret_cast<uint16_t*>(dyn_smem);
    uint32_t* sh_words32 = reinterpret_cast<uint32_t*>(dyn_smem + 512u);
    if (tid == 0u) {
      uint32_t q = anchor;
      constexpr uint32_t mask = (1u << K) - 1u;
      for (uint32_t rev = 0u; rev < 256u; ++rev) {
        const uint32_t step = 255u - rev;
        const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * static_cast<uint64_t>(QStrideBytes) + (q >> PShift)];
        const uint32_t u = (K == 4u) ? ((pb >> ((q & 1u) << 2)) & 0xFu) : static_cast<uint32_t>(pb);
        const uint32_t s = (u << (16u - K)) | q;
        sh_emitted[step] = static_cast<uint16_t>(s & mask);
        q = s >> K;
      }
    }
    __syncthreads();
    tf_exl3q_pack_fixed_k<K>(w_hat, trellis_out, a, sh_emitted, sh_words32, trellis_idx, hat_row_base, p_row, p_col, col_base, tid);
  }
}

// One double-buffered full-SRAM exact DP step for alternating half-bit widths (mul1 1.5, 2.5, 3.5 bpw).
template <uint32_t TgThreads, uint32_t KCur, uint32_t KNxt, bool RecordPred>
__device__ __forceinline__ void tf_exl3q_sram_half_step(
    const __half* sh_in, __half* sh_out, float* sh_warp_min, uint8_t* pred_row,
    float target, float sqrt_w, float& prev_min, uint32_t warp, uint32_t lane, uint32_t pshift) {
  constexpr uint32_t QOut = 1u << (16u - KNxt);
  constexpr uint32_t Branch = 1u << KNxt;
  constexpr uint32_t Warps = TgThreads / 32u;
  constexpr uint32_t ShiftHi = 16u - KCur - KNxt;
  const float abs_t = fabsf(target);
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w) : 0.0f;
  const float neg_sw = -sqrt_w;
  const float sw_t = target * sqrt_w;
  float local_min = INFINITY;

  for (uint32_t q_base = warp << 5; q_base < QOut; q_base += TgThreads) {
    const uint32_t q_out = q_base + lane;
    const uint32_t q_hi = q_out >> KCur;
    float best_f = INFINITY;
    uint32_t best_u = 0u;
    #pragma unroll
    for (uint32_t u = 0u; u < Branch; ++u) {
      const float raw_pc = __half2float(sh_in[(u << ShiftHi) | q_hi]);
      const float pc = isfinite(raw_pc) ? (raw_pc - prev_min) : INFINITY;
      const uint16_t st = static_cast<uint16_t>((u << (16u - KNxt)) | q_out);
      const float val = __half2float(tf_exl3q_value_cb<2u>(st));
      const float diff = fmaf(val, neg_sw, sw_t);
      const float tot = fmaf(diff, diff, pc);
      if (tot < best_f) {
        best_f = tot;
        best_u = u;
      }
    }
    if constexpr (RecordPred) {
      tf_exl3q_store_pred_warp(pred_row, q_base, lane, best_u, pshift);
    }
    const float adj = best_f - ob;
    const float clamped = isfinite(adj) ? fminf(fmaxf(adj, 0.0f), 60000.0f) : INFINITY;
    sh_out[q_out] = __float2half_rn(clamped);
    local_min = fminf(local_min, clamped);
  }
  const float wmin = tf_exl3q_warp_min(local_min);
  if (lane == 0u) sh_warp_min[warp] = wmin;
  __syncthreads();
  float step_min = sh_warp_min[0];
  #pragma unroll
  for (uint32_t i = 1u; i < Warps; ++i) step_min = fminf(step_min, sh_warp_min[i]);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  __syncthreads();
}

template <uint32_t TgThreads, uint32_t Halves>
__device__ __forceinline__ void tf_exl3q_sram_half_impl(
    const float* __restrict__ w_in, float* __restrict__ w_hat, int16_t* __restrict__ trellis_out,
    uint8_t* __restrict__ pred_buf, const float* __restrict__ row_weights, const TfExl3qViterbiArgs& a) {
  const uint32_t bid = blockIdx.x;
  if (bid >= a.batch_tiles) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  constexpr uint32_t K0 = (Halves - 1u) >> 1;
  constexpr uint32_t K1 = K0 + 1u;
  constexpr uint32_t Q0 = 1u << (16u - K0);
  constexpr uint32_t Warps = TgThreads / 32u;
  constexpr uint32_t PShift = (K1 <= 2u) ? 2u : 1u;
  constexpr uint32_t QStrideBytes = Q0 >> PShift;

  extern __shared__ uint8_t dyn_smem[];
  __half* sh_a = reinterpret_cast<__half*>(dyn_smem);
  __half* sh_b = sh_a + Q0;
  __shared__ float sh_target[256];
  __shared__ float sh_row_sw[16];
  __shared__ float sh_warp_min[Warps];
  __shared__ uint32_t sh_warp_arg[Warps];

  uint32_t trellis_idx, row_base, hat_row_base, col_base;
  tf_exl3q_resolve_tile(a, bid, trellis_idx, row_base, hat_row_base, col_base);
  const uint32_t pl = tid >> 3;
  const uint32_t pj = tid & 7u;
  const uint32_t p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
  const uint32_t p_col = (pl >> 2) + 8u * (pj >> 2);
  if (tid < 256u) {
    sh_target[tid] = w_in[static_cast<uint64_t>(row_base + p_row) * static_cast<uint64_t>(a.n) + static_cast<uint64_t>(col_base + p_col)];
  }
  if (tid < 16u) {
    const float rw = ((a.flags & 1u) && row_weights != nullptr) ? fminf(fmaxf(row_weights[row_base + tid], 0.25f), 4.0f) : 1.0f;
    sh_row_sw[tid] = sqrtf(rw);
  }
  uint8_t* pred_tile = pred_buf + static_cast<uint64_t>(bid) * 256ull * static_cast<uint64_t>(QStrideBytes);

  for (uint32_t q = tid; q < Q0; q += TgThreads) sh_a[q] = __float2half_rn(0.0f);
  __syncthreads();

  // Pass 1 two-sided seam warmup: 16 steps before seam (240..255) + 16 steps across seam (0..15).
  constexpr uint32_t PreSteps = 16u;
  constexpr uint32_t PostSteps = 16u;
  float prev_min = 0.0f;
  for (uint32_t p = 256u - PreSteps; p < 256u; p += 2u) {
    const uint32_t pr0 = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    const uint32_t pr1 = 2u * (((p + 1u) >> 3) & 3u) + ((p + 1u) & 1u) + 8u * (((p + 1u) >> 1) & 1u);
    tf_exl3q_sram_half_step<TgThreads, K0, K1, false>(sh_a, sh_b, sh_warp_min, pred_tile, sh_target[p], sh_row_sw[pr0], prev_min, warp, lane, PShift);
    tf_exl3q_sram_half_step<TgThreads, K1, K0, false>(sh_b, sh_a, sh_warp_min, pred_tile, sh_target[p + 1u], sh_row_sw[pr1], prev_min, warp, lane, PShift);
  }
  for (uint32_t p = 0u; p < PostSteps; p += 2u) {
    const uint32_t pr0 = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    const uint32_t pr1 = 2u * (((p + 1u) >> 3) & 3u) + ((p + 1u) & 1u) + 8u * (((p + 1u) >> 1) & 1u);
    uint8_t* r0 = pred_tile + static_cast<uint64_t>(p) * static_cast<uint64_t>(QStrideBytes);
    uint8_t* r1 = pred_tile + static_cast<uint64_t>(p + 1u) * static_cast<uint64_t>(QStrideBytes);
    tf_exl3q_sram_half_step<TgThreads, K0, K1, true>(sh_a, sh_b, sh_warp_min, r0, sh_target[p], sh_row_sw[pr0], prev_min, warp, lane, PShift);
    tf_exl3q_sram_half_step<TgThreads, K1, K0, true>(sh_b, sh_a, sh_warp_min, r1, sh_target[p + 1u], sh_row_sw[pr1], prev_min, warp, lane, PShift);
  }

  float best_v = INFINITY;
  uint32_t best_q = 0u;
  for (uint32_t q = tid; q < Q0; q += TgThreads) {
    const float c = __half2float(sh_a[q]);
    if (c < best_v || (c == best_v && q < best_q)) {
      best_v = c;
      best_q = q;
    }
  }
  tf_exl3q_warp_argmin<Warps>(best_v, best_q, sh_warp_min, sh_warp_arg, warp, lane);
  if (tid == 0u) {
    uint32_t q = tf_exl3q_reduce_warps_argmin<Warps>(sh_warp_min, sh_warp_arg);
    for (int step = static_cast<int>(PostSteps) - 1; step >= 0; --step) {
      const uint32_t kc = (step & 1) ? K1 : K0;
      const uint32_t kn = (step & 1) ? K0 : K1;
      const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * static_cast<uint64_t>(QStrideBytes) + (q >> PShift)];
      const uint32_t u = (PShift == 2u) ? ((pb >> ((q & 3u) << 1)) & 3u) : ((pb >> ((q & 1u) << 2)) & 0xFu);
      q = ((u << (16u - kn)) | q) >> kc;
    }
    sh_warp_arg[0] = q;
  }
  __syncthreads();
  const uint32_t anchor = sh_warp_arg[0];

  for (uint32_t q = tid; q < Q0; q += TgThreads) sh_a[q] = __float2half_rn((q == anchor) ? 0.0f : INFINITY);
  __syncthreads();

  prev_min = 0.0f;
  for (uint32_t p = 0u; p < 256u; p += 2u) {
    const uint32_t pr0 = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    const uint32_t pr1 = 2u * (((p + 1u) >> 3) & 3u) + ((p + 1u) & 1u) + 8u * (((p + 1u) >> 1) & 1u);
    uint8_t* r0 = pred_tile + static_cast<uint64_t>(p) * static_cast<uint64_t>(QStrideBytes);
    uint8_t* r1 = pred_tile + static_cast<uint64_t>(p + 1u) * static_cast<uint64_t>(QStrideBytes);
    tf_exl3q_sram_half_step<TgThreads, K0, K1, true>(sh_a, sh_b, sh_warp_min, r0, sh_target[p], sh_row_sw[pr0], prev_min, warp, lane, PShift);
    tf_exl3q_sram_half_step<TgThreads, K1, K0, true>(sh_b, sh_a, sh_warp_min, r1, sh_target[p + 1u], sh_row_sw[pr1], prev_min, warp, lane, PShift);
  }

  __syncthreads();
  uint16_t* sh_emitted = reinterpret_cast<uint16_t*>(dyn_smem);
  float* sh_deq = reinterpret_cast<float*>(dyn_smem + 512u);
  uint32_t* sh_words32 = reinterpret_cast<uint32_t*>(dyn_smem + 1536u);
  if (tid == 0u) {
    uint32_t q = anchor;
    for (uint32_t rev = 0u; rev < 256u; ++rev) {
      const uint32_t step = 255u - rev;
      const uint32_t kc = (step & 1u) ? K1 : K0;
      const uint32_t kn = (step & 1u) ? K0 : K1;
      const uint8_t pb = pred_tile[static_cast<uint64_t>(step) * static_cast<uint64_t>(QStrideBytes) + (q >> PShift)];
      const uint32_t u = (PShift == 2u) ? ((pb >> ((q & 3u) << 1)) & 3u) : ((pb >> ((q & 1u) << 2)) & 0xFu);
      const uint32_t s = (u << (16u - kn)) | q;
      sh_emitted[step] = static_cast<uint16_t>(s & ((1u << kc) - 1u));
      if (a.write_deq != 0u) sh_deq[step] = __half2float(tf_exl3q_value_cb<2u>(static_cast<uint16_t>(s)));
      q = s >> kc;
    }
    constexpr uint32_t n_u32 = Halves * 4u;
    for (uint32_t i = 0u; i < n_u32; ++i) sh_words32[i] = 0u;
    uint32_t bit_pos = 0u;
    for (uint32_t p = 0u; p < 256u; ++p) {
      const uint32_t kc = (p & 1u) ? K1 : K0;
      const uint32_t chunk = static_cast<uint32_t>(sh_emitted[p]) & ((1u << kc) - 1u);
      for (uint32_t b = 0u; b < kc; ++b) {
        const uint32_t bit = (chunk >> (kc - 1u - b)) & 1u;
        sh_words32[bit_pos >> 5] |= bit << (31u - (bit_pos & 31u));
        bit_pos += 1u;
      }
    }
    const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * static_cast<uint64_t>(Halves * 8u);
    for (uint32_t i = 0u; i < n_u32; ++i) {
      const uint32_t w32 = sh_words32[i];
      trellis_out[out_base + 2ull * i] = static_cast<int16_t>(static_cast<uint16_t>(w32 & 0xFFFFu));
      trellis_out[out_base + 2ull * i + 1ull] = static_cast<int16_t>(static_cast<uint16_t>(w32 >> 16));
    }
  }
  __syncthreads();
  if (a.write_deq != 0u && tid < 256u) {
    w_hat[static_cast<uint64_t>(hat_row_base + p_row) * static_cast<uint64_t>(a.n) + static_cast<uint64_t>(col_base + p_col)] = sh_deq[tid];
  }
}

#define TF_EXL3Q_DEF_FIXED(NAME, THREADS, K) \
  extern "C" __global__ void __launch_bounds__(THREADS) NAME( \
      const float* __restrict__ w_in, float* __restrict__ w_hat, int16_t* __restrict__ trellis_out, \
      const float* __restrict__ lut, uint8_t* __restrict__ pred_buf, const float* __restrict__ row_weights, \
      TfExl3qViterbiArgs a) { \
    tf_exl3q_sram_fixed_impl<THREADS, K>(w_in, w_hat, trellis_out, lut, pred_buf, row_weights, a); \
  }

#define TF_EXL3Q_DEF_HALF(NAME, THREADS, HALVES) \
  extern "C" __global__ void __launch_bounds__(THREADS) NAME( \
      const float* __restrict__ w_in, float* __restrict__ w_hat, int16_t* __restrict__ trellis_out, \
      const float* __restrict__ lut, uint8_t* __restrict__ pred_buf, const float* __restrict__ row_weights, \
      TfExl3qViterbiArgs a) { \
    (void)lut; \
    tf_exl3q_sram_half_impl<THREADS, HALVES>(w_in, w_hat, trellis_out, pred_buf, row_weights, a); \
  }

TF_EXL3Q_DEF_FIXED(tf_exl3q_viterbi_sram_k1, 512, 1)
TF_EXL3Q_DEF_FIXED(tf_exl3q_viterbi_sram_k2, 512, 2)
TF_EXL3Q_DEF_FIXED(tf_exl3q_viterbi_sram_k3, 512, 3)
TF_EXL3Q_DEF_FIXED(tf_exl3q_viterbi_sram_k4, 512, 4)
TF_EXL3Q_DEF_FIXED(tf_exl3q_viterbi_sram_k5, 256, 5)
TF_EXL3Q_DEF_FIXED(tf_exl3q_viterbi_sram_k6, 256, 6)
TF_EXL3Q_DEF_FIXED(tf_exl3q_viterbi_sram_k7, 256, 7)
TF_EXL3Q_DEF_FIXED(tf_exl3q_viterbi_sram_k8, 256, 8)
TF_EXL3Q_DEF_HALF(tf_exl3q_viterbi_sram_h3, 512, 3)
TF_EXL3Q_DEF_HALF(tf_exl3q_viterbi_sram_h5, 512, 5)
TF_EXL3Q_DEF_HALF(tf_exl3q_viterbi_sram_h7, 512, 7)
