// Single-buffered bank-swizzled TG-SRAM exact 65,536-state tail-biting Viterbi (2..8 bpw + 2.5/3.5 half-bit).

inline uint tf_exl3q_sram_idx(uint q) {
  return q + (q >> 8);
}

// Bijective zero-padding XOR swizzle on [0, 16384): bits 13..8 untouched, bits 5..0 XORed with bits 13..8.
inline uint tf_exl3q_sram_xor14(uint q) {
  return q ^ (q >> 8);
}

inline uint tf_exl3q_sram_p_row(uint p) {
  return 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
}

inline uint tf_exl3q_sram_p_col(uint p) {
  return (p >> 5) + 8u * ((p >> 2) & 1u);
}

// Evaluates 4 mul1 codebook byte-sums as exact half4(1024 + byte_sum(x)) without int-to-float conversion.
inline half4 tf_exl3q_sram_mul1_h4(uint4 x) {
  const uint4 t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  const ushort4 h = ushort4(t + (t >> 16));
  return as_type<half4>(ushort4(0x6400u) | h);
}

template <uint Cb>
inline half4 tf_exl3q_sram_diff4_h(uint base_x, uint4 u_step, half4 h_scale4, half4 h_off4,
                                   half4 h_neg_sw4, half4 h_sw_t4) {
  if (Cb == 2u) {
    return fma(tf_exl3q_sram_mul1_h4(uint4(base_x) + u_step), h_scale4, h_off4);
  }
  uint4 x = uint4(base_x) + u_step;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half4 val4 = as_type<half4>(ushort4(x)) + as_type<half4>(ushort4(x >> 16));
  return fma(val4, h_neg_sw4, h_sw_t4);
}

template <uint Cb>
inline float4 tf_exl3q_sram_val4_f(uint base_x, uint4 u_step) {
  if (Cb == 2u) {
    const half4 v = fma(tf_exl3q_sram_mul1_h4(uint4(base_x) + u_step),
                        half4(as_type<half>(ushort(0x1EEEu))),
                        half4(as_type<half>(ushort(0xC931u))));
    return float4(v);
  }
  uint4 x = uint4(base_x) + u_step;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const float4 lo = float4(as_type<half4>(ushort4(x)));
  const float4 hi = float4(as_type<half4>(ushort4(x >> 16)));
  return float4(half4(lo + hi));
}

inline void tf_exl3q_sram_store_crumbs(device uchar* pred_row, uint s_base, uint lane, uint best_u) {
  const uint p2 = (best_u & 3u) | ((simd_shuffle_down(best_u, 1u) & 3u) << 2);
  const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 4);
  const uint p8 = p4 | (simd_shuffle_down(p4, 4u) << 8);
  const uint p16 = p8 | (simd_shuffle_down(p8, 8u) << 16);
  const uint q1 = simd_shuffle_down(p16, 16u);
  if (lane == 0u) ((device uint2*)pred_row)[s_base >> 5] = uint2(p16, q1);
}

inline void tf_exl3q_sram_store_nibbles(device uchar* pred_row, uint s_base, uint lane, uint best_u) {
  const uint p2 = (best_u & 0xFu) | ((simd_shuffle_down(best_u, 1u) & 0xFu) << 4);
  const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 8);
  const uint p8 = p4 | (simd_shuffle_down(p4, 4u) << 16);
  const uint q1 = simd_shuffle_down(p8, 8u);
  const uint q2 = simd_shuffle_down(p8, 16u);
  const uint q3 = simd_shuffle_down(p8, 24u);
  if (lane == 0u) ((device uint4*)pred_row)[s_base >> 5] = uint4(p8, q1, q2, q3);
}

inline void tf_exl3q_sram_store_bytes(device uchar* pred_row, uint s_base, uint lane, uint best_u) {
  const uint p2 = (best_u & 0xFFu) | ((simd_shuffle_down(best_u, 1u) & 0xFFu) << 8);
  const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 16);
  const uint q1 = simd_shuffle_down(p4, 4u);
  const uint q2 = simd_shuffle_down(p4, 8u);
  const uint q3 = simd_shuffle_down(p4, 12u);
  if ((lane & 15u) == 0u) ((device uint4*)pred_row)[(s_base + lane) >> 4] = uint4(p4, q1, q2, q3);
}

template <typename CostT, uint CostLen>
struct TfExl3qSramShared {
  union {
    CostT cost[CostLen];
    struct {
      ushort emitted[256];
      uint words32[64];
    } pk;
  } u;
  float target[256];
  float row_sw[16];
  float sg_min[32];
  uint sg_arg[32];
};

template <uint TgThreads, uint K>
inline void tf_exl3q_sram_pack_and_deq(
    device float* w_hat, device short* trellis_out, constant TfExl3qViterbiArgs& a,
    threadgroup ushort* tg_emitted, threadgroup uint* tg_words32,
    uint trellis_idx, uint hat_row_base, uint p_row, uint p_col, uint col_base, uint tid) {
  constexpr uint n_u32 = K * 8u;
  constexpr uint mask = (1u << K) - 1u;
  if (tid < n_u32) {
    const uint w_start = tid << 5;
    const uint w_end = w_start + 32u;
    const uint p_first = w_start / K;
    const uint p_last = min(255u, (w_end - 1u) / K);
    uint w32 = 0u;
    for (uint p = p_first; p <= p_last; ++p) {
      const uint p_start = p * K;
      const uint p_end = p_start + K;
      const uint chunk = uint(tg_emitted[p]) & mask;
      if (p_start >= w_start) {
        w32 |= (p_end <= w_end) ? (chunk << (w_end - p_end)) : (chunk >> (p_end - w_end));
      } else {
        const uint keep = p_end - w_start;
        w32 |= (chunk & ((1u << keep) - 1u)) << (32u - keep);
      }
    }
    tg_words32[tid] = w32;
    const ulong out_base = ulong(trellis_idx) * ulong(K * 16u);
    trellis_out[out_base + 2ul * tid] = as_type<short>(ushort(w32 & 0xFFFFu));
    trellis_out[out_base + 2ul * tid + 1ul] = as_type<short>(ushort(w32 >> 16));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.write_deq != 0u && tid < 256u) {
    constexpr uint ring = 256u * K;
    const uint end = (tid + 1u) * K;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start >> 5;
    const uint off = start & 31u;
    const uint lo = tg_words32[wi];
    ushort s16;
    if (off <= 16u) {
      s16 = ushort(lo >> (16u - off));
    } else {
      const uint hi = tg_words32[(wi + 1u) % n_u32];
      s16 = ushort((lo << (off - 16u)) | (hi >> (48u - off)));
    }
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] =
        float(tf_exl3q_value(s16, a.codebook));
  }
}

template <uint TgThreads, uint Halves>
inline void tf_exl3q_sram_pack_and_deq_half(
    device float* w_hat, device short* trellis_out, constant TfExl3qViterbiArgs& a,
    threadgroup ushort* tg_emitted, threadgroup uint* tg_words32,
    uint trellis_idx, uint hat_row_base, uint p_row, uint p_col, uint col_base, uint tid) {
  constexpr uint K0 = (Halves - 1u) >> 1;
  constexpr uint K1 = K0 + 1u;
  constexpr uint n_u32 = Halves * 4u;
  if (tid < n_u32) {
    const uint w_start = tid << 5;
    const uint w_end = w_start + 32u;
    const uint p_first = (w_start / Halves) * 2u;
    const uint p_last = min(255u, ((w_end - 1u) / Halves) * 2u + 1u);
    uint w32 = 0u;
    for (uint p = p_first; p <= p_last; ++p) {
      const uint kc = (p & 1u) ? K1 : K0;
      const uint p_start = (p >> 1) * Halves + ((p & 1u) ? K0 : 0u);
      const uint p_end = p_start + kc;
      if (p_end <= w_start || p_start >= w_end) continue;
      const uint chunk = uint(tg_emitted[p]) & ((1u << kc) - 1u);
      if (p_start >= w_start) {
        w32 |= (p_end <= w_end) ? (chunk << (w_end - p_end)) : (chunk >> (p_end - w_end));
      } else {
        const uint keep = p_end - w_start;
        w32 |= (chunk & ((1u << keep) - 1u)) << (32u - keep);
      }
    }
    tg_words32[tid] = w32;
    const ulong out_base = ulong(trellis_idx) * ulong(Halves * 8u);
    trellis_out[out_base + 2ul * tid] = as_type<short>(ushort(w32 & 0xFFFFu));
    trellis_out[out_base + 2ul * tid + 1ul] = as_type<short>(ushort(w32 >> 16));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.write_deq != 0u && tid < 256u) {
    constexpr uint ring = 128u * Halves;
    const uint end = ((tid + 1u) * Halves - ((tid + 1u) & 1u)) >> 1;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start >> 5;
    const uint off = start & 31u;
    const uint lo = tg_words32[wi];
    ushort s16;
    if (off <= 16u) {
      s16 = ushort(lo >> (16u - off));
    } else {
      const uint hi = tg_words32[(wi + 1u) % n_u32];
      s16 = ushort((lo << (off - 16u)) | (hi >> (48u - off)));
    }
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] =
        float(tf_exl3q_value_cb<2u>(s16));
  }
}
