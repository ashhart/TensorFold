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

template <uint TgThreads, bool RecordPred, uint Cb>
inline void tf_exl3q_sram_k3_step(
    threadgroup half* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 8192u / TgThreads;
  constexpr uint Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);
  constexpr uint Step = Mult << 13;
  const float abs_t = fabs(target);
  const uint r = lane & 7u;
  const uint4 u03_step = uint4(r ^ 0u, r ^ 1u, r ^ 2u, r ^ 3u) * Step;
  const uint4 u47_step = uint4(r ^ 4u, r ^ 5u, r ^ 6u, r ^ 7u) * Step;

  half out_c[GCount];
  half local_min = half(INFINITY);

  if (abs_t <= 4.5f) {
    const half h_prev = half(fmin(prev_min, 60000.0f));
    const half4 h_scale4 = half4(half(float(as_type<half>(ushort(0x1EEEu))) * sqrt_w));
    const half4 h_off4 = half4(half((float(as_type<half>(ushort(0xC931u))) - target) * sqrt_w));
    const half4 h_neg_sw4 = half4(half(-sqrt_w));
    const half4 h_sw_t4 = half4(half(target * sqrt_w));

    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint q_next = s_base + lane;
      const uint q_hi = q_next >> 3;
      const half raw_pc = tg_cost[tf_exl3q_sram_idx((r << 10) | q_hi)];
      const half my_pc = (raw_pc < half(INFINITY)) ? fmax(raw_pc - h_prev, half(0.0h)) : half(INFINITY);
      const half4 pc0 = half4(simd_shuffle_xor(my_pc, ushort(0u)), simd_shuffle_xor(my_pc, ushort(1u)),
                              simd_shuffle_xor(my_pc, ushort(2u)), simd_shuffle_xor(my_pc, ushort(3u)));
      const half4 pc1 = half4(simd_shuffle_xor(my_pc, ushort(4u)), simd_shuffle_xor(my_pc, ushort(5u)),
                              simd_shuffle_xor(my_pc, ushort(6u)), simd_shuffle_xor(my_pc, ushort(7u)));
      const uint base_x = q_next * Mult + ((Cb == 0u) ? 64248484u : 0u);
      const half4 d0 = tf_exl3q_sram_diff4_h<Cb>(base_x, u03_step, h_scale4, h_off4, h_neg_sw4, h_sw_t4);
      const half4 d1 = tf_exl3q_sram_diff4_h<Cb>(base_x, u47_step, h_scale4, h_off4, h_neg_sw4, h_sw_t4);
      const half4 t0 = fma(d0, d0, pc0);
      const half4 t1 = fma(d1, d1, pc1);
      half best_total;
      if (!RecordPred) {
        const half4 m4 = fmin(t0, t1);
        const half2 m2 = fmin(m4.xy, m4.zw);
        best_total = fmin(m2.x, m2.y);
      } else {
        const ushort4 u0 = as_type<ushort4>(t0);
        const ushort4 u1 = as_type<ushort4>(t1);
        const uint b0 = min((uint(u0.x) << 3) | 0u, (uint(u1.x) << 3) | 4u);
        const uint b1 = min((uint(u0.y) << 3) | 1u, (uint(u1.y) << 3) | 5u);
        const uint b2 = min((uint(u0.z) << 3) | 2u, (uint(u1.z) << 3) | 6u);
        const uint b3 = min((uint(u0.w) << 3) | 3u, (uint(u1.w) << 3) | 7u);
        const uint best_xy = min(min(b0, b1), min(b2, b3));
        best_total = as_type<half>(ushort(best_xy >> 3));
        tf_exl3q_sram_store_nibbles(pred_row, s_base, lane, r ^ (best_xy & 7u));
      }
      const half h_stored = (best_total < half(INFINITY)) ? fmin(best_total, half(60000.0h)) : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  } else {
    const float ob = (abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w;
    const float4 neg_sw4 = float4(-sqrt_w);
    const float4 sw_t4 = float4(target * sqrt_w);
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint q_next = s_base + lane;
      const uint q_hi = q_next >> 3;
      const float raw_pc = float(tg_cost[tf_exl3q_sram_idx((r << 10) | q_hi)]);
      const float my_pc = (raw_pc < INFINITY) ? (raw_pc - prev_min) : INFINITY;
      const float4 pc0 = float4(simd_shuffle_xor(my_pc, ushort(0u)), simd_shuffle_xor(my_pc, ushort(1u)),
                                simd_shuffle_xor(my_pc, ushort(2u)), simd_shuffle_xor(my_pc, ushort(3u)));
      const float4 pc1 = float4(simd_shuffle_xor(my_pc, ushort(4u)), simd_shuffle_xor(my_pc, ushort(5u)),
                                simd_shuffle_xor(my_pc, ushort(6u)), simd_shuffle_xor(my_pc, ushort(7u)));
      const uint base_x = q_next * Mult + ((Cb == 0u) ? 64248484u : 0u);
      const float4 d0 = fma(tf_exl3q_sram_val4_f<Cb>(base_x, u03_step), neg_sw4, sw_t4);
      const float4 d1 = fma(tf_exl3q_sram_val4_f<Cb>(base_x, u47_step), neg_sw4, sw_t4);
      const float4 t0 = fma(d0, d0, pc0);
      const float4 t1 = fma(d1, d1, pc1);
      float best_f;
      if (!RecordPred) {
        const float4 m4 = fmin(t0, t1);
        const float2 m2 = fmin(m4.xy, m4.zw);
        best_f = fmin(m2.x, m2.y);
      } else {
        float b0 = t0.x; uint i0 = 0u;
        if (t1.x < b0) { b0 = t1.x; i0 = 4u; }
        float b1 = t0.y; uint i1 = 1u;
        if (t1.y < b1) { b1 = t1.y; i1 = 5u; }
        float b2 = t0.z; uint i2 = 2u;
        if (t1.z < b2) { b2 = t1.z; i2 = 6u; }
        float b3 = t0.w; uint i3 = 3u;
        if (t1.w < b3) { b3 = t1.w; i3 = 7u; }
        if (b1 < b0) { b0 = b1; i0 = i1; }
        if (b3 < b2) { b2 = b3; i2 = i3; }
        if (b2 < b0) { b0 = b2; i0 = i2; }
        best_f = b0;
        tf_exl3q_sram_store_nibbles(pred_row, s_base, lane, r ^ i0);
      }
      const half h_stored = (best_f < INFINITY) ? half(fmin(fmax(best_f - ob, 0.0f), 60000.0f)) : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  }

  const float smin = simd_min(float(local_min));
  if (lane == 0u) tg_sg_min[sg] = smin;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = 0u; g < GCount; ++g) {
    const uint q_next = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_sram_idx(q_next)] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? tg_sg_min[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TgThreads, bool RecordPred>
inline void tf_exl3q_sram_k4_step(
    threadgroup half* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row, const device half4* lut_cb,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 4096u / TgThreads;
  const float abs_t = fabs(target);
  const uint r = lane & 15u;
  half out_c[GCount];
  half local_min = half(INFINITY);

  if (abs_t <= 4.5f) {
    const half h_prev = half(fmin(prev_min, 60000.0f));
    const half4 h_neg_sw4 = half4(half(-sqrt_w));
    const half4 h_sw_t4 = half4(half(target * sqrt_w));
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint q_next = s_base + lane;
      const uint q_hi = q_next >> 4;
      const half raw_pc = tg_cost[tf_exl3q_sram_idx((r << 8) | q_hi)];
      const half my_pc = (raw_pc < half(INFINITY)) ? fmax(raw_pc - h_prev, half(0.0h)) : half(INFINITY);
      const device half4* lut_blk = lut_cb + ((q_next >> 8) << 10) + (q_next & 255u);
      half best_total;
      if (!RecordPred) {
        half4 best4 = half4(INFINITY);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const half4 pc4 = half4(simd_shuffle_xor(my_pc, ushort(4u * j + 0u)),
                                  simd_shuffle_xor(my_pc, ushort(4u * j + 1u)),
                                  simd_shuffle_xor(my_pc, ushort(4u * j + 2u)),
                                  simd_shuffle_xor(my_pc, ushort(4u * j + 3u)));
          const half4 diff4 = fma(lut_blk[j << 8], h_neg_sw4, h_sw_t4);
          best4 = fmin(best4, fma(diff4, diff4, pc4));
        }
        const half2 m2 = fmin(best4.xy, best4.zw);
        best_total = fmin(m2.x, m2.y);
      } else {
        uint b0 = 0x7C000u, b1 = 0x7C000u, b2 = 0x7C000u, b3 = 0x7C000u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const half4 pc4 = half4(simd_shuffle_xor(my_pc, ushort(4u * j + 0u)),
                                  simd_shuffle_xor(my_pc, ushort(4u * j + 1u)),
                                  simd_shuffle_xor(my_pc, ushort(4u * j + 2u)),
                                  simd_shuffle_xor(my_pc, ushort(4u * j + 3u)));
          const half4 diff4 = fma(lut_blk[j << 8], h_neg_sw4, h_sw_t4);
          const ushort4 u4 = as_type<ushort4>(fma(diff4, diff4, pc4));
          b0 = min(b0, (uint(u4.x) << 4) | (4u * j + 0u));
          b1 = min(b1, (uint(u4.y) << 4) | (4u * j + 1u));
          b2 = min(b2, (uint(u4.z) << 4) | (4u * j + 2u));
          b3 = min(b3, (uint(u4.w) << 4) | (4u * j + 3u));
        }
        const uint best_xy = min(min(b0, b1), min(b2, b3));
        best_total = as_type<half>(ushort(best_xy >> 4));
        tf_exl3q_sram_store_nibbles(pred_row, s_base, lane, r ^ (best_xy & 0xFu));
      }
      const half h_stored = (best_total < half(INFINITY)) ? fmin(best_total, half(60000.0h)) : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  } else {
    const float ob = (abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w;
    const float4 neg_sw4 = float4(-sqrt_w);
    const float4 sw_t4 = float4(target * sqrt_w);
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint q_next = s_base + lane;
      const uint q_hi = q_next >> 4;
      const float raw_pc = float(tg_cost[tf_exl3q_sram_idx((r << 8) | q_hi)]);
      const float my_pc = (raw_pc < INFINITY) ? (raw_pc - prev_min) : INFINITY;
      const device half4* lut_blk = lut_cb + ((q_next >> 8) << 10) + (q_next & 255u);
      float best_f;
      if (!RecordPred) {
        float4 best4 = float4(INFINITY);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const float4 pc4 = float4(simd_shuffle_xor(my_pc, ushort(4u * j + 0u)),
                                    simd_shuffle_xor(my_pc, ushort(4u * j + 1u)),
                                    simd_shuffle_xor(my_pc, ushort(4u * j + 2u)),
                                    simd_shuffle_xor(my_pc, ushort(4u * j + 3u)));
          const float4 diff4 = fma(float4(lut_blk[j << 8]), neg_sw4, sw_t4);
          best4 = fmin(best4, fma(diff4, diff4, pc4));
        }
        const float2 m2 = fmin(best4.xy, best4.zw);
        best_f = fmin(m2.x, m2.y);
      } else {
        float b0 = INFINITY, b1 = INFINITY, b2 = INFINITY, b3 = INFINITY;
        uint i0 = 0u, i1 = 1u, i2 = 2u, i3 = 3u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const float4 pc4 = float4(simd_shuffle_xor(my_pc, ushort(4u * j + 0u)),
                                    simd_shuffle_xor(my_pc, ushort(4u * j + 1u)),
                                    simd_shuffle_xor(my_pc, ushort(4u * j + 2u)),
                                    simd_shuffle_xor(my_pc, ushort(4u * j + 3u)));
          const float4 diff4 = fma(float4(lut_blk[j << 8]), neg_sw4, sw_t4);
          const float4 t4 = fma(diff4, diff4, pc4);
          if (t4.x < b0) { b0 = t4.x; i0 = 4u * j + 0u; }
          if (t4.y < b1) { b1 = t4.y; i1 = 4u * j + 1u; }
          if (t4.z < b2) { b2 = t4.z; i2 = 4u * j + 2u; }
          if (t4.w < b3) { b3 = t4.w; i3 = 4u * j + 3u; }
        }
        if (b1 < b0) { b0 = b1; i0 = i1; }
        if (b3 < b2) { b2 = b3; i2 = i3; }
        if (b2 < b0) { b0 = b2; i0 = i2; }
        best_f = b0;
        tf_exl3q_sram_store_nibbles(pred_row, s_base, lane, r ^ i0);
      }
      const half h_stored = (best_f < INFINITY) ? half(fmin(fmax(best_f - ob, 0.0f), 60000.0f)) : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  }

  const float smin = simd_min(float(local_min));
  if (lane == 0u) tg_sg_min[sg] = smin;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = 0u; g < GCount; ++g) {
    const uint q_next = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_sram_idx(q_next)] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? tg_sg_min[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TgThreads, uint K, bool RecordPred, uint Cb>
inline void tf_exl3q_sram_ge5_step(
    threadgroup float* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint Q = 1u << (16u - K);
  constexpr uint U_SHIFT = 16u - K;
  constexpr uint U_PREV_SHIFT = 16u - 2u * K;
  constexpr uint GCount = Q / TgThreads;
  constexpr uint UChunks = (1u << K) / 32u;
  constexpr uint Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);
  constexpr uint UStep = Mult << U_SHIFT;
  const uint4 u_step03 = uint4(0u, UStep, 2u * UStep, 3u * UStep);
  const float4 neg_sw4 = float4(-sqrt_w);
  const float4 sw_t4 = float4(target * sqrt_w);
  const float4 mul1_scale4 = float4(float(as_type<half>(ushort(0x1EEEu))) * sqrt_w);
  const float4 mul1_off4 = float4((float(as_type<half>(ushort(0xC931u))) - target) * sqrt_w);

  float out_c[GCount];
  float local_min = INFINITY;
  for (uint g = 0u; g < GCount; ++g) {
    const uint s_base = g * TgThreads + (sg << 5);
    const uint q_next = s_base + lane;
    const uint q_hi = q_next >> K;
    uint cur_x = q_next * Mult + ((Cb == 0u) ? 64248484u : 0u);
    float best_c;
    if (!RecordPred) {
      float4 best4 = float4(INFINITY);
      for (uint ch = 0u; ch < UChunks; ++ch) {
        const uint u_lane = (ch << 5) + lane;
        const float raw_pc = tg_cost[(u_lane << U_PREV_SHIFT) | q_hi];
        const float my_pc = (raw_pc < INFINITY) ? (raw_pc - prev_min) : INFINITY;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          const float4 pc4 = float4(simd_shuffle(my_pc, ushort(4u * j + 0u)),
                                    simd_shuffle(my_pc, ushort(4u * j + 1u)),
                                    simd_shuffle(my_pc, ushort(4u * j + 2u)),
                                    simd_shuffle(my_pc, ushort(4u * j + 3u)));
          float4 diff4;
          if (Cb == 2u) {
            diff4 = fma(float4(tf_exl3q_sram_mul1_h4(uint4(cur_x) + u_step03)), mul1_scale4, mul1_off4);
          } else {
            uint4 x4 = uint4(cur_x) + u_step03;
            x4 = (x4 & 0x8FFF8FFFu) ^ 0x3B603B60u;
            const float4 val4 = float4(as_type<half4>(ushort4(x4)) + as_type<half4>(ushort4(x4 >> 16)));
            diff4 = fma(val4, neg_sw4, sw_t4);
          }
          cur_x += 4u * UStep;
          best4 = fmin(best4, fma(diff4, diff4, pc4));
        }
      }
      const float2 m2 = fmin(best4.xy, best4.zw);
      best_c = fmin(m2.x, m2.y);
    } else {
      float4 best4 = float4(INFINITY);
      uint4 arg4 = uint4(0u, 1u, 2u, 3u);
      for (uint ch = 0u; ch < UChunks; ++ch) {
        const uint u_lane = (ch << 5) + lane;
        const float raw_pc = tg_cost[(u_lane << U_PREV_SHIFT) | q_hi];
        const float my_pc = (raw_pc < INFINITY) ? (raw_pc - prev_min) : INFINITY;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          const uint ub = (ch << 5) + (j << 2);
          const float4 pc4 = float4(simd_shuffle(my_pc, ushort(4u * j + 0u)),
                                    simd_shuffle(my_pc, ushort(4u * j + 1u)),
                                    simd_shuffle(my_pc, ushort(4u * j + 2u)),
                                    simd_shuffle(my_pc, ushort(4u * j + 3u)));
          float4 diff4;
          if (Cb == 2u) {
            diff4 = fma(float4(tf_exl3q_sram_mul1_h4(uint4(cur_x) + u_step03)), mul1_scale4, mul1_off4);
          } else {
            uint4 x4 = uint4(cur_x) + u_step03;
            x4 = (x4 & 0x8FFF8FFFu) ^ 0x3B603B60u;
            const float4 val4 = float4(as_type<half4>(ushort4(x4)) + as_type<half4>(ushort4(x4 >> 16)));
            diff4 = fma(val4, neg_sw4, sw_t4);
          }
          cur_x += 4u * UStep;
          const float4 t4 = fma(diff4, diff4, pc4);
          const bool4 lt = t4 < best4;
          best4 = select(best4, t4, lt);
          arg4 = select(arg4, uint4(ub, ub + 1u, ub + 2u, ub + 3u), lt);
        }
      }
      const bool lt01 = best4.y < best4.x;
      const float b01 = lt01 ? best4.y : best4.x;
      const uint a01 = lt01 ? arg4.y : arg4.x;
      const bool lt23 = best4.w < best4.z;
      const float b23 = lt23 ? best4.w : best4.z;
      const uint a23 = lt23 ? arg4.w : arg4.z;
      const bool lt_f = b23 < b01;
      best_c = lt_f ? b23 : b01;
      const uint best_u = lt_f ? a23 : a01;
      tf_exl3q_sram_store_bytes(pred_row, s_base, lane, best_u);
    }
    out_c[g] = best_c;
    local_min = fmin(local_min, best_c);
  }
  const float smin = simd_min(local_min);
  if (lane == 0u) tg_sg_min[sg] = smin;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = 0u; g < GCount; ++g) {
    tg_cost[g * TgThreads + (sg << 5) + lane] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? tg_sg_min[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename CostT, uint TgThreads, uint K, bool RecordPred>
struct TfExl3qSramDispatch {
  static inline void run(threadgroup CostT* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row,
                         const device half4* lut_cb, float target, float sqrt_w, thread float& prev_min,
                         uint codebook, uint sg, uint lane) {
    (void)lut_cb;
    if (codebook == 2u) {
      tf_exl3q_sram_ge5_step<TgThreads, K, RecordPred, 2u>((threadgroup float*)tg_cost, tg_sg_min, pred_row, target, sqrt_w, prev_min, sg, lane);
    } else if (codebook == 1u) {
      tf_exl3q_sram_ge5_step<TgThreads, K, RecordPred, 1u>((threadgroup float*)tg_cost, tg_sg_min, pred_row, target, sqrt_w, prev_min, sg, lane);
    } else {
      tf_exl3q_sram_ge5_step<TgThreads, K, RecordPred, 0u>((threadgroup float*)tg_cost, tg_sg_min, pred_row, target, sqrt_w, prev_min, sg, lane);
    }
  }
};

template <uint TgThreads, bool RecordPred>
struct TfExl3qSramDispatch<half, TgThreads, 3u, RecordPred> {
  static inline void run(threadgroup half* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row,
                         const device half4* lut_cb, float target, float sqrt_w, thread float& prev_min,
                         uint codebook, uint sg, uint lane) {
    (void)lut_cb;
    if (codebook == 2u) {
      tf_exl3q_sram_k3_step<TgThreads, RecordPred, 2u>(tg_cost, tg_sg_min, pred_row, target, sqrt_w, prev_min, sg, lane);
    } else if (codebook == 1u) {
      tf_exl3q_sram_k3_step<TgThreads, RecordPred, 1u>(tg_cost, tg_sg_min, pred_row, target, sqrt_w, prev_min, sg, lane);
    } else {
      tf_exl3q_sram_k3_step<TgThreads, RecordPred, 0u>(tg_cost, tg_sg_min, pred_row, target, sqrt_w, prev_min, sg, lane);
    }
  }
};

template <uint TgThreads, bool RecordPred>
struct TfExl3qSramDispatch<half, TgThreads, 4u, RecordPred> {
  static inline void run(threadgroup half* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row,
                         const device half4* lut_cb, float target, float sqrt_w, thread float& prev_min,
                         uint codebook, uint sg, uint lane) {
    (void)codebook;
    tf_exl3q_sram_k4_step<TgThreads, RecordPred>(tg_cost, tg_sg_min, pred_row, lut_cb, target, sqrt_w, prev_min, sg, lane);
  }
};
