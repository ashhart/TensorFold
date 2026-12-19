// CUDA Bitonic Island Beam-Viterbi (M=1024) with deterministic hash dedup and optional intra-tile row weights.
#include "exl3_quant_common.cuh"
#include <math.h>

__device__ __forceinline__ uint32_t tf_exl3q_beam_pack32(__half cost, uint32_t meta) {
  return (static_cast<uint32_t>(__half_as_ushort(cost)) << 16) | (meta & 0xFFFFu);
}

__device__ __forceinline__ void tf_exl3q_beam_cswap32(uint32_t& a, uint32_t& b) {
  const uint32_t lo = min(a, b);
  const uint32_t hi = max(a, b);
  a = lo;
  b = hi;
}

__device__ __forceinline__ void tf_exl3q_beam_sort4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  tf_exl3q_beam_cswap32(a0, a1);
  tf_exl3q_beam_cswap32(a2, a3);
  tf_exl3q_beam_cswap32(a0, a2);
  tf_exl3q_beam_cswap32(a1, a3);
  tf_exl3q_beam_cswap32(a1, a2);
}

__device__ __forceinline__ void tf_exl3q_beam_merge4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
  a0 = min(a0, b3);
  a1 = min(a1, b2);
  a2 = min(a2, b1);
  a3 = min(a3, b0);
  tf_exl3q_beam_cswap32(a0, a2);
  tf_exl3q_beam_cswap32(a1, a3);
  tf_exl3q_beam_cswap32(a0, a1);
  tf_exl3q_beam_cswap32(a2, a3);
}

__device__ __forceinline__ void tf_exl3q_beam_group4_top8(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t lane, uint32_t& r0, uint32_t& r1) {
  const bool hi_half = (lane & 1u) != 0u;
  const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, a3, 1);
  const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, a2, 1);
  const uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFu, a1, 1);
  const uint32_t p3 = __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
  uint32_t m0 = hi_half ? max(a0, p0) : min(a0, p0);
  uint32_t m1 = hi_half ? max(a1, p1) : min(a1, p1);
  uint32_t m2 = hi_half ? max(a2, p2) : min(a2, p2);
  uint32_t m3 = hi_half ? max(a3, p3) : min(a3, p3);
  tf_exl3q_beam_cswap32(m0, m2);
  tf_exl3q_beam_cswap32(m1, m3);
  tf_exl3q_beam_cswap32(m0, m1);
  tf_exl3q_beam_cswap32(m2, m3);
  r0 = min(m0, __shfl_xor_sync(0xFFFFFFFFu, m3, 3));
  r1 = min(m1, __shfl_xor_sync(0xFFFFFFFFu, m2, 3));
}

template <uint32_t TgThreads>
struct TfExl3qBeamShared {
  static constexpr uint32_t Warps = TgThreads / 32u;
  union {
    struct {
      uint32_t beam_cs[2][1024];
    } dp;
    struct {
      uint16_t sh_emitted[256];
      uint32_t sh_words32[64];
      float sh_deq[256];
    } pk;
  } u;
  uint32_t dedup_ht[1024];
  float sh_target[256];
  float sh_row_sw[16];
  float sh_warp_min[Warps];
  uint32_t sh_warp_arg[Warps];
};

template <uint32_t K, uint32_t MetaShift, uint32_t Cb, bool TailStep>
__device__ __forceinline__ void tf_exl3q_beam_expand_top4(
    uint32_t pidx, uint32_t cur_n, uint32_t cs_word, float prev_min, float ob,
    uint32_t fixed_mask, uint32_t fixed_val, float neg_sw, float sw_t,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
  constexpr uint32_t Branch = 1u << K;
  const float raw_c = (pidx < cur_n) ? __half2float(__ushort_as_half(static_cast<uint16_t>(cs_word >> 16))) : INFINITY;
  const float pc = isfinite(raw_c) ? fmaxf(raw_c - prev_min, 0.0f) : INFINITY;
  const uint16_t base_s = static_cast<uint16_t>((cs_word & 0xFFFFu) << K);
  const uint32_t p_hi = pidx << MetaShift;
  const __half inf_h = __ushort_as_half(0x7C00u);

  o0 = 0x7C00FFFFu;
  o1 = 0x7C00FFFFu;
  o2 = 0x7C00FFFFu;
  o3 = 0x7C00FFFFu;

  #pragma unroll
  for (uint32_t eb = 0u; eb < Branch; eb += 4u) {
    uint32_t b[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      const uint32_t e = eb + j;
      if (TailStep && ((e & fixed_mask) != fixed_val)) {
        b[j] = tf_exl3q_beam_pack32(inf_h, p_hi | e);
      } else if (!isfinite(pc)) {
        b[j] = tf_exl3q_beam_pack32(inf_h, p_hi | e);
      } else {
        const float val = __half2float(tf_exl3q_value_cb<Cb>(static_cast<uint16_t>(base_s | e)));
        const float diff = fmaf(val, neg_sw, sw_t);
        const float tot = fminf(fmaxf(fmaf(diff, diff, pc) - ob, 0.0f), 60000.0f);
        b[j] = tf_exl3q_beam_pack32(__float2half_rn(tot), p_hi | e);
      }
    }
    tf_exl3q_beam_sort4(b[0], b[1], b[2], b[3]);
    if (eb == 0u) {
      o0 = b[0];
      o1 = b[1];
      o2 = b[2];
      o3 = b[3];
    } else {
      tf_exl3q_beam_merge4(o0, o1, o2, o3, b[0], b[1], b[2], b[3]);
    }
  }
}

template <uint32_t TgThreads, uint32_t K, uint32_t MetaShift, uint32_t Cb, bool RecordPred, bool TailStep>
__device__ __forceinline__ void tf_exl3q_beam1024_step(
    TfExl3qBeamShared<TgThreads>& sh, uint32_t buf_in, uint32_t buf_out,
    uint16_t* pred_row, float target, float sqrt_w,
    uint32_t fixed_mask, uint32_t fixed_val, uint32_t cur_n, uint32_t& next_n,
    float& prev_min, uint32_t step_p, uint32_t tid, uint32_t warp, uint32_t lane) {
  constexpr uint32_t M = 1024u;
  constexpr uint32_t Warps = TgThreads / 32u;
  constexpr uint32_t PerThread = M / TgThreads;
  constexpr uint32_t Branch = 1u << K;
  constexpr uint32_t WarpStride = M / Warps;

  const float abs_t = fabsf(target);
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w) : 0.0f;
  const float neg_sw = -sqrt_w;
  const float sw_t = target * sqrt_w;
  const uint32_t e_mask = (1u << MetaShift) - 1u;
  const uint32_t out_n = min(M, cur_n * Branch);
  float local_min = INFINITY;

  if (!TailStep && cur_n * Branch <= M) {
    for (uint32_t slot = tid; slot < out_n; slot += TgThreads) {
      const uint32_t pidx = slot >> K;
      const uint32_t e = slot & (Branch - 1u);
      const uint32_t cs_w = sh.u.dp.beam_cs[buf_in][pidx];
      const float raw_c = __half2float(__ushort_as_half(static_cast<uint16_t>(cs_w >> 16)));
      const float pc = isfinite(raw_c) ? fmaxf(raw_c - prev_min, 0.0f) : INFINITY;
      const uint16_t st = static_cast<uint16_t>(((cs_w & 0xFFFFu) << K) | e);
      float tot = INFINITY;
      if (isfinite(pc)) {
        const float val = __half2float(tf_exl3q_value_cb<Cb>(st));
        const float diff = fmaf(val, neg_sw, sw_t);
        tot = fminf(fmaxf(fmaf(diff, diff, pc) - ob, 0.0f), 60000.0f);
      }
      sh.u.dp.beam_cs[buf_out][slot] = tf_exl3q_beam_pack32(__float2half_rn(tot), st);
      if constexpr (RecordPred) pred_row[slot] = static_cast<uint16_t>((pidx << MetaShift) | e);
      local_min = fminf(local_min, tot);
    }
    const float wmin = tf_exl3q_warp_min(local_min);
    if (lane == 0u) sh.sh_warp_min[warp] = wmin;
    __syncthreads();
    float step_min = sh.sh_warp_min[0];
    #pragma unroll
    for (uint32_t i = 1u; i < Warps; ++i) step_min = fminf(step_min, sh.sh_warp_min[i]);
    prev_min = isfinite(step_min) ? step_min : 0.0f;
    next_n = out_n;
    return;
  }

  // Deterministic zero-false-drop 1024-bucket dedup every 4th step kills duplicate 16-bit states before expansion.
  if (cur_n == M && ((step_p & 3u) == 0u)) {
    for (uint32_t i = tid; i < M; i += TgThreads) sh.dedup_ht[i] = 0xFFFFFFFFu;
    __syncthreads();
    const uint32_t h_salt = step_p * 0x9E3779B9u;
    for (uint32_t i = tid; i < M; i += TgThreads) {
      const uint32_t w = sh.u.dp.beam_cs[buf_in][i];
      if ((w >> 16) < 0x7C00u) {
        const uint32_t h = ((((w & 0xFFFFu) * 40503u) ^ h_salt) >> 22) & 1023u;
        atomicMin(&sh.dedup_ht[h], (w & 0xFFFF0000u) | i);
      }
    }
    __syncthreads();
    for (uint32_t i = tid; i < M; i += TgThreads) {
      const uint32_t w = sh.u.dp.beam_cs[buf_in][i];
      if ((w >> 16) < 0x7C00u) {
        const uint32_t st = w & 0xFFFFu;
        const uint32_t h = (((st * 40503u) ^ h_salt) >> 22) & 1023u;
        const uint32_t win_i = sh.dedup_ht[h] & 1023u;
        if (win_i != i && (sh.u.dp.beam_cs[buf_in][win_i] & 0xFFFFu) == st) {
          sh.u.dp.beam_cs[buf_in][i] = 0x7C000000u;
        }
      }
    }
    __syncthreads();
  }

  const uint32_t rot = step_p & (Warps - 1u);
  const uint32_t dst_lane_base = ((lane / Warps) + (warp * (32u / Warps))) & 31u;
  #pragma unroll
  for (uint32_t sub = 0u; sub < (PerThread >> 1); ++sub) {
    const uint32_t p0 = warp * WarpStride + (sub * 64u) + lane;
    const uint32_t p1 = p0 + 32u;
    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
    tf_exl3q_beam_expand_top4<K, MetaShift, Cb, TailStep>(
        p0, cur_n, sh.u.dp.beam_cs[buf_in][p0], prev_min, ob, fixed_mask, fixed_val, neg_sw, sw_t, a0, a1, a2, a3);
    tf_exl3q_beam_expand_top4<K, MetaShift, Cb, TailStep>(
        p1, cur_n, sh.u.dp.beam_cs[buf_in][p1], prev_min, ob, fixed_mask, fixed_val, neg_sw, sw_t, b0, b1, b2, b3);
    tf_exl3q_beam_merge4(a0, a1, a2, a3, b0, b1, b2, b3);

    uint32_t w0, w1;
    tf_exl3q_beam_group4_top8(a0, a1, a2, a3, lane, w0, w1);

    const uint32_t m0 = w0 & 0xFFFFu;
    const uint32_t m1 = w1 & 0xFFFFu;
    const uint32_t s0 = (((sh.u.dp.beam_cs[buf_in][m0 >> MetaShift] & 0xFFFFu) << K) | (m0 & e_mask)) & 0xFFFFu;
    const uint32_t s1 = (((sh.u.dp.beam_cs[buf_in][m1 >> MetaShift] & 0xFFFFu) << K) | (m1 & e_mask)) & 0xFFFFu;
    local_min = fminf(local_min, __half2float(__ushort_as_half(static_cast<uint16_t>(w0 >> 16))));
    local_min = fminf(local_min, __half2float(__ushort_as_half(static_cast<uint16_t>(w1 >> 16))));

    const uint32_t dst_w0 = (lane + rot) & (Warps - 1u);
    const uint32_t dst_w1 = (lane + rot + 1u) & (Warps - 1u);
    const uint32_t slot0 = dst_w0 * WarpStride + sub * 64u + dst_lane_base;
    const uint32_t slot1 = dst_w1 * WarpStride + (sub ^ ((PerThread >> 1) - 1u)) * 64u + 32u + (dst_lane_base ^ 13u);

    sh.u.dp.beam_cs[buf_out][slot0] = (w0 & 0xFFFF0000u) | s0;
    sh.u.dp.beam_cs[buf_out][slot1] = (w1 & 0xFFFF0000u) | s1;
    if constexpr (RecordPred) {
      pred_row[slot0] = static_cast<uint16_t>(m0);
      pred_row[slot1] = static_cast<uint16_t>(m1);
    }
  }

  const float wmin = tf_exl3q_warp_min(local_min);
  if (lane == 0u) sh.sh_warp_min[warp] = wmin;
  __syncthreads();
  float step_min = sh.sh_warp_min[0];
  #pragma unroll
  for (uint32_t i = 1u; i < Warps; ++i) step_min = fminf(step_min, sh.sh_warp_min[i]);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  next_n = M;
}

template <uint32_t TgThreads, uint32_t Halves>
__device__ __forceinline__ void tf_exl3q_beam1024_impl(
    const float* __restrict__ w_in, float* __restrict__ w_hat, int16_t* __restrict__ trellis_out,
    uint8_t* __restrict__ pred_buf, const float* __restrict__ row_weights, const TfExl3qViterbiArgs& a) {
  const uint32_t bid = blockIdx.x;
  if (bid >= a.batch_tiles) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  constexpr uint32_t M = 1024u;
  constexpr uint32_t Warps = TgThreads / 32u;
  constexpr uint32_t K0 = (Halves & 1u) ? ((Halves - 1u) >> 1) : (Halves >> 1);
  constexpr uint32_t K1 = (Halves & 1u) ? (K0 + 1u) : K0;
  constexpr uint32_t MetaShift = K1;
  constexpr uint32_t PStepWords = M;

  __shared__ TfExl3qBeamShared<TgThreads> sh;
  uint32_t trellis_idx, row_base, hat_row_base, col_base;
  tf_exl3q_resolve_tile(a, bid, trellis_idx, row_base, hat_row_base, col_base);
  const uint32_t pl = tid >> 3;
  const uint32_t pj = tid & 7u;
  const uint32_t p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
  const uint32_t p_col = (pl >> 2) + 8u * (pj >> 2);
  if (tid < 256u) {
    sh.sh_target[tid] = w_in[static_cast<uint64_t>(row_base + p_row) * static_cast<uint64_t>(a.n) + static_cast<uint64_t>(col_base + p_col)];
  }
  if (tid < 16u) {
    const float rw = ((a.flags & 1u) && row_weights != nullptr) ? fminf(fmaxf(row_weights[row_base + tid], 0.25f), 4.0f) : 1.0f;
    sh.sh_row_sw[tid] = sqrtf(rw);
  }
  uint16_t* pred_tile = reinterpret_cast<uint16_t*>(pred_buf) + static_cast<uint64_t>(bid) * 256ull * static_cast<uint64_t>(PStepWords);

  // Pass 1 warm-up: 32 steps from 1024 evenly spaced states to pick a strong cyclic anchor state.
  for (uint32_t i = tid; i < M; i += TgThreads) {
    sh.u.dp.beam_cs[0][i] = (i * 64u) & 0xFFFFu;
  }
  __syncthreads();

  uint32_t cur_buf = 0u;
  uint32_t cur_n = M;
  float prev_min = 0.0f;
  for (uint32_t p = 224u; p < 256u; ++p) {
    const uint32_t pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    uint32_t next_n = cur_n;
    if ((p & 1u) == 0u || K0 == K1) {
      if (a.codebook == 2u) {
        tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 2u, false, false>(sh, cur_buf, cur_buf ^ 1u, pred_tile, sh.sh_target[p], sh.sh_row_sw[pr], 0u, 0u, cur_n, next_n, prev_min, p, tid, warp, lane);
      } else if (a.codebook == 1u) {
        tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 1u, false, false>(sh, cur_buf, cur_buf ^ 1u, pred_tile, sh.sh_target[p], sh.sh_row_sw[pr], 0u, 0u, cur_n, next_n, prev_min, p, tid, warp, lane);
      } else {
        tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 0u, false, false>(sh, cur_buf, cur_buf ^ 1u, pred_tile, sh.sh_target[p], sh.sh_row_sw[pr], 0u, 0u, cur_n, next_n, prev_min, p, tid, warp, lane);
      }
    } else {
      tf_exl3q_beam1024_step<TgThreads, K1, MetaShift, 2u, false, false>(sh, cur_buf, cur_buf ^ 1u, pred_tile, sh.sh_target[p], sh.sh_row_sw[pr], 0u, 0u, cur_n, next_n, prev_min, p, tid, warp, lane);
    }
    cur_buf ^= 1u;
    cur_n = next_n;
  }

  float best_v = INFINITY;
  uint32_t best_st = 0u;
  for (uint32_t i = tid; i < cur_n; i += TgThreads) {
    const uint32_t w = sh.u.dp.beam_cs[cur_buf][i];
    const float c = __half2float(__ushort_as_half(static_cast<uint16_t>(w >> 16)));
    const uint32_t st = w & 0xFFFFu;
    if (c < best_v || (c == best_v && st < best_st)) {
      best_v = c;
      best_st = st;
    }
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, best_st, d);
    if (ov < best_v || (ov == best_v && os < best_st)) {
      best_v = ov;
      best_st = os;
    }
  }
  if (lane == 0u) {
    sh.sh_warp_min[warp] = best_v;
    sh.sh_warp_arg[warp] = best_st;
  }
  __syncthreads();
  uint32_t anchor = sh.sh_warp_arg[0];
  float gbest = sh.sh_warp_min[0];
  #pragma unroll
  for (uint32_t i = 1u; i < Warps; ++i) {
    if (sh.sh_warp_min[i] < gbest || (sh.sh_warp_min[i] == gbest && sh.sh_warp_arg[i] < anchor)) {
      gbest = sh.sh_warp_min[i];
      anchor = sh.sh_warp_arg[i];
    }
  }

  // Pass 2 tail-biting beam: pin s_init = anchor and force the final 16 bits to close back to anchor.
  for (uint32_t i = tid; i < M; i += TgThreads) {
    sh.u.dp.beam_cs[0][i] = (i == 0u) ? (anchor & 0xFFFFu) : 0x7C000000u;
  }
  __syncthreads();

  cur_buf = 0u;
  cur_n = 1u;
  prev_min = 0.0f;
  constexpr uint32_t TotalBits = 128u * Halves;
  uint32_t bit_pos = 0u;
  for (uint32_t p = 0u; p < 256u; ++p) {
    const uint32_t k = ((p & 1u) == 0u || K0 == K1) ? K0 : K1;
    const uint32_t pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    const uint32_t rem_after = TotalBits - (bit_pos + k);
    uint32_t fmask = 0u;
    uint32_t fval = 0u;
    if (rem_after < 16u) {
      const uint32_t overlap = min(k, 16u - rem_after);
      fmask = (1u << overlap) - 1u;
      fval = (anchor >> rem_after) & fmask;
    }
    uint16_t* pred_row = pred_tile + static_cast<uint64_t>(p) * static_cast<uint64_t>(PStepWords);
    uint32_t next_n = cur_n;
    const bool is_tail = (fmask != 0u);
    if ((p & 1u) == 0u || K0 == K1) {
      if (is_tail) {
        if (a.codebook == 2u) {
          tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 2u, true, true>(sh, cur_buf, cur_buf ^ 1u, pred_row, sh.sh_target[p], sh.sh_row_sw[pr], fmask, fval, cur_n, next_n, prev_min, p, tid, warp, lane);
        } else if (a.codebook == 1u) {
          tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 1u, true, true>(sh, cur_buf, cur_buf ^ 1u, pred_row, sh.sh_target[p], sh.sh_row_sw[pr], fmask, fval, cur_n, next_n, prev_min, p, tid, warp, lane);
        } else {
          tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 0u, true, true>(sh, cur_buf, cur_buf ^ 1u, pred_row, sh.sh_target[p], sh.sh_row_sw[pr], fmask, fval, cur_n, next_n, prev_min, p, tid, warp, lane);
        }
      } else {
        if (a.codebook == 2u) {
          tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 2u, true, false>(sh, cur_buf, cur_buf ^ 1u, pred_row, sh.sh_target[p], sh.sh_row_sw[pr], 0u, 0u, cur_n, next_n, prev_min, p, tid, warp, lane);
        } else if (a.codebook == 1u) {
          tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 1u, true, false>(sh, cur_buf, cur_buf ^ 1u, pred_row, sh.sh_target[p], sh.sh_row_sw[pr], 0u, 0u, cur_n, next_n, prev_min, p, tid, warp, lane);
        } else {
          tf_exl3q_beam1024_step<TgThreads, K0, MetaShift, 0u, true, false>(sh, cur_buf, cur_buf ^ 1u, pred_row, sh.sh_target[p], sh.sh_row_sw[pr], 0u, 0u, cur_n, next_n, prev_min, p, tid, warp, lane);
        }
      }
    } else {
      if (is_tail) {
        tf_exl3q_beam1024_step<TgThreads, K1, MetaShift, 2u, true, true>(sh, cur_buf, cur_buf ^ 1u, pred_row, sh.sh_target[p], sh.sh_row_sw[pr], fmask, fval, cur_n, next_n, prev_min, p, tid, warp, lane);
      } else {
        tf_exl3q_beam1024_step<TgThreads, K1, MetaShift, 2u, true, false>(sh, cur_buf, cur_buf ^ 1u, pred_row, sh.sh_target[p], sh.sh_row_sw[pr], 0u, 0u, cur_n, next_n, prev_min, p, tid, warp, lane);
      }
    }
    cur_buf ^= 1u;
    cur_n = next_n;
    bit_pos += k;
  }

  // Pick lowest-cost closing slot in final beam and trace back to emit MSB-first trellis words.
  best_v = INFINITY;
  uint32_t best_slot = 0u;
  for (uint32_t i = tid; i < cur_n; i += TgThreads) {
    const uint32_t w = sh.u.dp.beam_cs[cur_buf][i];
    const float c = __half2float(__ushort_as_half(static_cast<uint16_t>(w >> 16)));
    if (c < best_v || (c == best_v && i < best_slot)) {
      best_v = c;
      best_slot = i;
    }
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_slot, d);
    if (ov < best_v || (ov == best_v && oi < best_slot)) {
      best_v = ov;
      best_slot = oi;
    }
  }
  if (lane == 0u) {
    sh.sh_warp_min[warp] = best_v;
    sh.sh_warp_arg[warp] = best_slot;
  }
  __syncthreads();
  uint32_t slot = sh.sh_warp_arg[0];
  gbest = sh.sh_warp_min[0];
  #pragma unroll
  for (uint32_t i = 1u; i < Warps; ++i) {
    if (sh.sh_warp_min[i] < gbest || (sh.sh_warp_min[i] == gbest && sh.sh_warp_arg[i] < slot)) {
      gbest = sh.sh_warp_min[i];
      slot = sh.sh_warp_arg[i];
    }
  }

  if (tid == 0u) {
    const uint32_t e_mask = (1u << MetaShift) - 1u;
    for (uint32_t rev = 0u; rev < 256u; ++rev) {
      const uint32_t step = 255u - rev;
      const uint32_t meta = pred_tile[static_cast<uint64_t>(step) * static_cast<uint64_t>(PStepWords) + slot];
      sh.u.pk.sh_emitted[step] = static_cast<uint16_t>(meta & e_mask);
      slot = meta >> MetaShift;
    }
    constexpr uint32_t n_u32 = Halves * 4u;
    for (uint32_t i = 0u; i < n_u32; ++i) sh.u.pk.sh_words32[i] = 0u;
    uint32_t bp = 0u;
    uint32_t st_cur = anchor & 0xFFFFu;
    for (uint32_t p = 0u; p < 256u; ++p) {
      const uint32_t kc = ((p & 1u) == 0u || K0 == K1) ? K0 : K1;
      const uint32_t chunk = static_cast<uint32_t>(sh.u.pk.sh_emitted[p]) & ((1u << kc) - 1u);
      st_cur = ((st_cur << kc) | chunk) & 0xFFFFu;
      if (a.write_deq != 0u) sh.u.pk.sh_deq[p] = __half2float(tf_exl3q_value(static_cast<uint16_t>(st_cur), a.codebook));
      for (uint32_t b = 0u; b < kc; ++b) {
        const uint32_t bit = (chunk >> (kc - 1u - b)) & 1u;
        sh.u.pk.sh_words32[bp >> 5] |= bit << (31u - (bp & 31u));
        bp += 1u;
      }
    }
    const uint64_t out_base = static_cast<uint64_t>(trellis_idx) * static_cast<uint64_t>(Halves * 8u);
    for (uint32_t i = 0u; i < n_u32; ++i) {
      const uint32_t w32 = sh.u.pk.sh_words32[i];
      trellis_out[out_base + 2ull * i] = static_cast<int16_t>(static_cast<uint16_t>(w32 & 0xFFFFu));
      trellis_out[out_base + 2ull * i + 1ull] = static_cast<int16_t>(static_cast<uint16_t>(w32 >> 16));
    }
  }
  __syncthreads();
  if (a.write_deq != 0u && tid < 256u) {
    w_hat[static_cast<uint64_t>(hat_row_base + p_row) * static_cast<uint64_t>(a.n) + static_cast<uint64_t>(col_base + p_col)] = sh.u.pk.sh_deq[tid];
  }
}

#define TF_EXL3Q_DEF_BEAM(NAME, HALVES) \
  extern "C" __global__ void __launch_bounds__(256) NAME( \
      const float* __restrict__ w_in, float* __restrict__ w_hat, int16_t* __restrict__ trellis_out, \
      const float* __restrict__ lut, uint8_t* __restrict__ pred_buf, const float* __restrict__ row_weights, \
      TfExl3qViterbiArgs a) { \
    (void)lut; \
    tf_exl3q_beam1024_impl<256, HALVES>(w_in, w_hat, trellis_out, pred_buf, row_weights, a); \
  }

TF_EXL3Q_DEF_BEAM(tf_exl3q_viterbi_beam_h4, 4)
TF_EXL3Q_DEF_BEAM(tf_exl3q_viterbi_beam_h5, 5)
TF_EXL3Q_DEF_BEAM(tf_exl3q_viterbi_beam_h6, 6)
TF_EXL3Q_DEF_BEAM(tf_exl3q_viterbi_beam_h7, 7)
TF_EXL3Q_DEF_BEAM(tf_exl3q_viterbi_beam_h8, 8)
TF_EXL3Q_DEF_BEAM(tf_exl3q_viterbi_beam_h10, 10)
