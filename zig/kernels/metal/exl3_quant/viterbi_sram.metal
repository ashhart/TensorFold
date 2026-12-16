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

template <typename CostT, uint TgThreads, uint K, uint CostLen>
inline void tf_exl3q_viterbi_sram_v3_impl(
    const device float* w_in, device float* w_hat, device short* trellis_out, device uchar* pred_buf,
    constant TfExl3qViterbiArgs& a, const device half4* lut_fast, const device float* row_weights,
    threadgroup TfExl3qSramShared<CostT, CostLen>& sh, uint tid, uint lane, uint sg, uint tg) {
  if (tg >= a.batch_tiles) return;
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint Q = 1u << (16u - K);
  constexpr uint U_SHIFT = 16u - K;
  constexpr bool Swiz = (K <= 4u);

  const uint trellis_idx = a.trellis_base + tg;
  uint row_base;
  uint hat_row_base;
  uint col_base;
  if (a.strip_row == 0xFFFFFFFFu) {
    const uint tiles_n = a.n >> 4;
    const uint tk = trellis_idx / tiles_n;
    const uint tn = trellis_idx - tk * tiles_n;
    row_base = tk << 4;
    hat_row_base = row_base;
    col_base = tn << 4;
  } else {
    row_base = a.strip_row;
    hat_row_base = a.hat_row;
    col_base = (a.tile_n_start + tg) << 4;
  }

  uint p_row = 0u;
  uint p_col = 0u;
  if (tid < 256u) {
    p_row = tf_exl3q_sram_p_row(tid);
    p_col = tf_exl3q_sram_p_col(tid);
    sh.target[tid] = w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)];
  }
  if (tid < 16u) {
    const float rw = (a.flags & 1u) ? clamp(row_weights[row_base + tid], 0.25f, 4.0f) : 1.0f;
    sh.row_sw[tid] = sqrt(rw);
  }

  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);
  const device half4* lut_cb = lut_fast + ulong(a.codebook) * 32768ul;

  for (uint q = tid; q < Q; q += TgThreads) {
    sh.u.cost[Swiz ? tf_exl3q_sram_idx(q) : q] = CostT(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float prev_min = 0.0f;
  constexpr uint PreSteps = (K <= 4u) ? 16u : 12u;
  constexpr uint PostSteps = (K <= 4u) ? 16u : 12u;
  // Pass 1 two-sided seam warmup: PreSteps before seam (p=256-Pre..255) + PostSteps across seam (p=0..Post-1).
  for (uint p = 256u - PreSteps; p < 256u; ++p) {
    TfExl3qSramDispatch<CostT, TgThreads, K, false>::run(
        sh.u.cost, sh.sg_min, pred_tile, lut_cb, sh.target[p], sh.row_sw[tf_exl3q_sram_p_row(p)],
        prev_min, a.codebook, sg, lane);
  }
  for (uint p = 0u; p < PostSteps; ++p) {
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    TfExl3qSramDispatch<CostT, TgThreads, K, true>::run(
        sh.u.cost, sh.sg_min, pred_row, lut_cb, sh.target[p], sh.row_sw[tf_exl3q_sram_p_row(p)],
        prev_min, a.codebook, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Deterministic argmin over Q states at p=PostSteps-1, then trace back PostSteps to optimal seam anchor q at p=255.
  CostT t_best = CostT(INFINITY);
  uint t_arg = 0u;
  for (uint q = tid; q < Q; q += TgThreads) {
    const CostT c = sh.u.cost[Swiz ? tf_exl3q_sram_idx(q) : q];
    if (c < t_best) {
      t_best = c;
      t_arg = q;
    }
  }
  const float sg_best = simd_min(float(t_best));
  const uint sg_arg = simd_min((float(t_best) == sg_best) ? t_arg : 0xFFFFFFFFu);
  if (lane == 0u) {
    sh.sg_min[sg] = sg_best;
    sh.sg_arg[sg] = sg_arg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float l_ov = (lane < SgCount) ? sh.sg_min[lane] : INFINITY;
  const uint l_oi = (lane < SgCount) ? sh.sg_arg[lane] : 0xFFFFFFFFu;
  const float g_best = simd_min(l_ov);
  const uint q_end = simd_min((l_ov == g_best) ? l_oi : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint q = q_end;
    for (int step = int(PostSteps) - 1; step >= 0; --step) {
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> a.pred_pack_shift)];
      const uint u = (K <= 4u) ? uint((pb >> ((q & 1u) << 2)) & 0xFu) : uint(pb);
      const uint s = (u << U_SHIFT) | q;
      q = s >> K;
    }
    sh.sg_arg[0] = q;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint anchor = sh.sg_arg[0];

  // Pass 2 (tail-biting): pin q_in(0) = anchor, run p=0..255 recording pred_tile[p], close at q_out(255) = anchor.
  for (uint q = tid; q < Q; q += TgThreads) {
    sh.u.cost[Swiz ? tf_exl3q_sram_idx(q) : q] = (q == anchor) ? CostT(0.0f) : CostT(INFINITY);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prev_min = 0.0f;
  for (uint p = 0u; p < 256u; ++p) {
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    TfExl3qSramDispatch<CostT, TgThreads, K, true>::run(
        sh.u.cost, sh.sg_min, pred_row, lut_cb, sh.target[p], sh.row_sw[tf_exl3q_sram_p_row(p)],
        prev_min, a.codebook, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint q = anchor;
    constexpr uint mask = (1u << K) - 1u;
    for (uint rev = 0u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> a.pred_pack_shift)];
      const uint u = (K <= 4u) ? uint((pb >> ((q & 1u) << 2)) & 0xFu) : uint(pb);
      const uint s = (u << U_SHIFT) | q;
      sh.u.pk.emitted[step] = ushort(s & mask);
      q = s >> K;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3q_sram_pack_and_deq<TgThreads, K>(
      w_hat, trellis_out, a, sh.u.pk.emitted, sh.u.pk.words32, trellis_idx, hat_row_base, p_row, p_col, col_base, tid);
}

// h7 (3.5 bpw, mul1) even step: k_cur=3, k_nxt=4, Q_in=8192 -> Q_out=4096, Branch=16, XOR-ordered lut_cb.
template <uint TgThreads, bool RecordPred>
inline void tf_exl3q_sram_h7_even_step(
    threadgroup half* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row, const device half4* lut_cb,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 4096u / TgThreads;
  const float abs_t = fabs(target);
  const uint r16 = lane & 15u;
  half out_c[GCount];
  half local_min = half(INFINITY);

  if (abs_t <= 4.5f) {
    const half h_prev = half(fmin(prev_min, 60000.0f));
    const half4 h_neg_sw4 = half4(half(-sqrt_w));
    const half4 h_sw_t4 = half4(half(target * sqrt_w));
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint q_out = s_base + lane;
      const uint q_hi = q_out >> 3;
      const half raw_lo = tg_cost[tf_exl3q_sram_idx((r16 << 9) | q_hi)];
      const half raw_hi = tg_cost[tf_exl3q_sram_idx(((r16 ^ 8u) << 9) | q_hi)];
      const half my_lo = (raw_lo < half(INFINITY)) ? fmax(raw_lo - h_prev, half(0.0h)) : half(INFINITY);
      const half my_hi = (raw_hi < half(INFINITY)) ? fmax(raw_hi - h_prev, half(0.0h)) : half(INFINITY);
      const device half4* lut_blk = lut_cb + ((q_out >> 8) << 10) + (q_out & 255u);
      half best_total;
      if (!RecordPred) {
        half4 best4 = half4(INFINITY);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          const half4 pc4 = half4(simd_shuffle_xor(my_lo, ushort(4u * j + 0u)),
                                  simd_shuffle_xor(my_lo, ushort(4u * j + 1u)),
                                  simd_shuffle_xor(my_lo, ushort(4u * j + 2u)),
                                  simd_shuffle_xor(my_lo, ushort(4u * j + 3u)));
          const half4 diff4 = fma(lut_blk[j << 8], h_neg_sw4, h_sw_t4);
          best4 = fmin(best4, fma(diff4, diff4, pc4));
        }
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          const half4 pc4 = half4(simd_shuffle_xor(my_hi, ushort(4u * j + 0u)),
                                  simd_shuffle_xor(my_hi, ushort(4u * j + 1u)),
                                  simd_shuffle_xor(my_hi, ushort(4u * j + 2u)),
                                  simd_shuffle_xor(my_hi, ushort(4u * j + 3u)));
          const half4 diff4 = fma(lut_blk[(j + 2u) << 8], h_neg_sw4, h_sw_t4);
          best4 = fmin(best4, fma(diff4, diff4, pc4));
        }
        const half2 m2 = fmin(best4.xy, best4.zw);
        best_total = fmin(m2.x, m2.y);
      } else {
        uint b0 = 0x7C000u, b1 = 0x7C000u, b2 = 0x7C000u, b3 = 0x7C000u;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          const half4 pc4 = half4(simd_shuffle_xor(my_lo, ushort(4u * j + 0u)),
                                  simd_shuffle_xor(my_lo, ushort(4u * j + 1u)),
                                  simd_shuffle_xor(my_lo, ushort(4u * j + 2u)),
                                  simd_shuffle_xor(my_lo, ushort(4u * j + 3u)));
          const half4 diff4 = fma(lut_blk[j << 8], h_neg_sw4, h_sw_t4);
          const ushort4 u4 = as_type<ushort4>(fma(diff4, diff4, pc4));
          b0 = min(b0, (uint(u4.x) << 4) | (4u * j + 0u));
          b1 = min(b1, (uint(u4.y) << 4) | (4u * j + 1u));
          b2 = min(b2, (uint(u4.z) << 4) | (4u * j + 2u));
          b3 = min(b3, (uint(u4.w) << 4) | (4u * j + 3u));
        }
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          const half4 pc4 = half4(simd_shuffle_xor(my_hi, ushort(4u * j + 0u)),
                                  simd_shuffle_xor(my_hi, ushort(4u * j + 1u)),
                                  simd_shuffle_xor(my_hi, ushort(4u * j + 2u)),
                                  simd_shuffle_xor(my_hi, ushort(4u * j + 3u)));
          const half4 diff4 = fma(lut_blk[(j + 2u) << 8], h_neg_sw4, h_sw_t4);
          const ushort4 u4 = as_type<ushort4>(fma(diff4, diff4, pc4));
          const uint c_base = 8u + 4u * j;
          b0 = min(b0, (uint(u4.x) << 4) | (c_base + 0u));
          b1 = min(b1, (uint(u4.y) << 4) | (c_base + 1u));
          b2 = min(b2, (uint(u4.z) << 4) | (c_base + 2u));
          b3 = min(b3, (uint(u4.w) << 4) | (c_base + 3u));
        }
        const uint best_xy = min(min(b0, b1), min(b2, b3));
        best_total = as_type<half>(ushort(best_xy >> 4));
        tf_exl3q_sram_store_nibbles(pred_row, s_base, lane, r16 ^ (best_xy & 0xFu));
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
      const uint q_out = s_base + lane;
      const uint q_hi = q_out >> 3;
      const float raw_lo = float(tg_cost[tf_exl3q_sram_idx((r16 << 9) | q_hi)]);
      const float raw_hi = float(tg_cost[tf_exl3q_sram_idx(((r16 ^ 8u) << 9) | q_hi)]);
      const float my_lo = (raw_lo < INFINITY) ? (raw_lo - prev_min) : INFINITY;
      const float my_hi = (raw_hi < INFINITY) ? (raw_hi - prev_min) : INFINITY;
      const device half4* lut_blk = lut_cb + ((q_out >> 8) << 10) + (q_out & 255u);
      float best_f;
      if (!RecordPred) {
        float4 best4 = float4(INFINITY);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          const float4 pc4 = float4(simd_shuffle_xor(my_lo, ushort(4u * j + 0u)),
                                    simd_shuffle_xor(my_lo, ushort(4u * j + 1u)),
                                    simd_shuffle_xor(my_lo, ushort(4u * j + 2u)),
                                    simd_shuffle_xor(my_lo, ushort(4u * j + 3u)));
          const float4 diff4 = fma(float4(lut_blk[j << 8]), neg_sw4, sw_t4);
          best4 = fmin(best4, fma(diff4, diff4, pc4));
        }
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          const float4 pc4 = float4(simd_shuffle_xor(my_hi, ushort(4u * j + 0u)),
                                    simd_shuffle_xor(my_hi, ushort(4u * j + 1u)),
                                    simd_shuffle_xor(my_hi, ushort(4u * j + 2u)),
                                    simd_shuffle_xor(my_hi, ushort(4u * j + 3u)));
          const float4 diff4 = fma(float4(lut_blk[(j + 2u) << 8]), neg_sw4, sw_t4);
          best4 = fmin(best4, fma(diff4, diff4, pc4));
        }
        const float2 m2 = fmin(best4.xy, best4.zw);
        best_f = fmin(m2.x, m2.y);
      } else {
        float b0 = INFINITY, b1 = INFINITY, b2 = INFINITY, b3 = INFINITY;
        uint i0 = 0u, i1 = 1u, i2 = 2u, i3 = 3u;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          const float4 pc4 = float4(simd_shuffle_xor(my_lo, ushort(4u * j + 0u)),
                                    simd_shuffle_xor(my_lo, ushort(4u * j + 1u)),
                                    simd_shuffle_xor(my_lo, ushort(4u * j + 2u)),
                                    simd_shuffle_xor(my_lo, ushort(4u * j + 3u)));
          const float4 diff4 = fma(float4(lut_blk[j << 8]), neg_sw4, sw_t4);
          const float4 t4 = fma(diff4, diff4, pc4);
          if (t4.x < b0) { b0 = t4.x; i0 = 4u * j + 0u; }
          if (t4.y < b1) { b1 = t4.y; i1 = 4u * j + 1u; }
          if (t4.z < b2) { b2 = t4.z; i2 = 4u * j + 2u; }
          if (t4.w < b3) { b3 = t4.w; i3 = 4u * j + 3u; }
        }
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          const float4 pc4 = float4(simd_shuffle_xor(my_hi, ushort(4u * j + 0u)),
                                    simd_shuffle_xor(my_hi, ushort(4u * j + 1u)),
                                    simd_shuffle_xor(my_hi, ushort(4u * j + 2u)),
                                    simd_shuffle_xor(my_hi, ushort(4u * j + 3u)));
          const float4 diff4 = fma(float4(lut_blk[(j + 2u) << 8]), neg_sw4, sw_t4);
          const float4 t4 = fma(diff4, diff4, pc4);
          const uint c_base = 8u + 4u * j;
          if (t4.x < b0) { b0 = t4.x; i0 = c_base + 0u; }
          if (t4.y < b1) { b1 = t4.y; i1 = c_base + 1u; }
          if (t4.z < b2) { b2 = t4.z; i2 = c_base + 2u; }
          if (t4.w < b3) { b3 = t4.w; i3 = c_base + 3u; }
        }
        if (b1 < b0) { b0 = b1; i0 = i1; }
        if (b3 < b2) { b2 = b3; i2 = i3; }
        if (b2 < b0) { b0 = b2; i0 = i2; }
        best_f = b0;
        tf_exl3q_sram_store_nibbles(pred_row, s_base, lane, r16 ^ i0);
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
    const uint q_out = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_sram_idx(q_out)] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? tg_sg_min[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// h7 (3.5 bpw, mul1) odd step: k_cur=4, k_nxt=3, Q_in=4096 -> Q_out=8192, Branch=8, fused mul1 half4.
template <uint TgThreads, bool RecordPred>
inline void tf_exl3q_sram_h7_odd_step(
    threadgroup half* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 8192u / TgThreads;
  constexpr uint Step = 0x83DCD12Du << 13;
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
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint q_out = s_base + lane;
      const uint q_hi = q_out >> 4;
      const half raw_pc = tg_cost[tf_exl3q_sram_idx((r << 9) | q_hi)];
      const half my_pc = (raw_pc < half(INFINITY)) ? fmax(raw_pc - h_prev, half(0.0h)) : half(INFINITY);
      const half4 pc0 = half4(simd_shuffle_xor(my_pc, ushort(0u)), simd_shuffle_xor(my_pc, ushort(1u)),
                              simd_shuffle_xor(my_pc, ushort(2u)), simd_shuffle_xor(my_pc, ushort(3u)));
      const half4 pc1 = half4(simd_shuffle_xor(my_pc, ushort(4u)), simd_shuffle_xor(my_pc, ushort(5u)),
                              simd_shuffle_xor(my_pc, ushort(6u)), simd_shuffle_xor(my_pc, ushort(7u)));
      const uint base_x = q_out * 0x83DCD12Du;
      const half4 d0 = fma(tf_exl3q_sram_mul1_h4(uint4(base_x) + u03_step), h_scale4, h_off4);
      const half4 d1 = fma(tf_exl3q_sram_mul1_h4(uint4(base_x) + u47_step), h_scale4, h_off4);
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
      const uint q_out = s_base + lane;
      const uint q_hi = q_out >> 4;
      const float raw_pc = float(tg_cost[tf_exl3q_sram_idx((r << 9) | q_hi)]);
      const float my_pc = (raw_pc < INFINITY) ? (raw_pc - prev_min) : INFINITY;
      const float4 pc0 = float4(simd_shuffle_xor(my_pc, ushort(0u)), simd_shuffle_xor(my_pc, ushort(1u)),
                                simd_shuffle_xor(my_pc, ushort(2u)), simd_shuffle_xor(my_pc, ushort(3u)));
      const float4 pc1 = float4(simd_shuffle_xor(my_pc, ushort(4u)), simd_shuffle_xor(my_pc, ushort(5u)),
                                simd_shuffle_xor(my_pc, ushort(6u)), simd_shuffle_xor(my_pc, ushort(7u)));
      const uint base_x = q_out * 0x83DCD12Du;
      const float4 d0 = fma(tf_exl3q_sram_val4_f<2u>(base_x, u03_step), neg_sw4, sw_t4);
      const float4 d1 = fma(tf_exl3q_sram_val4_f<2u>(base_x, u47_step), neg_sw4, sw_t4);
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
    const uint q_out = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_sram_idx(q_out)] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? tg_sg_min[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TgThreads>
inline void tf_exl3q_viterbi_sram_h7_impl(
    const device float* w_in, device float* w_hat, device short* trellis_out, device uchar* pred_buf,
    constant TfExl3qViterbiArgs& a, const device half4* lut_fast, const device float* row_weights,
    threadgroup TfExl3qSramShared<half, 8224>& sh, uint tid, uint lane, uint sg, uint tg) {
  if (tg >= a.batch_tiles) return;
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint Q0 = 8192u;

  const uint trellis_idx = a.trellis_base + tg;
  uint row_base;
  uint hat_row_base;
  uint col_base;
  if (a.strip_row == 0xFFFFFFFFu) {
    const uint tiles_n = a.n >> 4;
    const uint tk = trellis_idx / tiles_n;
    const uint tn = trellis_idx - tk * tiles_n;
    row_base = tk << 4;
    hat_row_base = row_base;
    col_base = tn << 4;
  } else {
    row_base = a.strip_row;
    hat_row_base = a.hat_row;
    col_base = (a.tile_n_start + tg) << 4;
  }

  uint p_row = 0u;
  uint p_col = 0u;
  if (tid < 256u) {
    p_row = tf_exl3q_sram_p_row(tid);
    p_col = tf_exl3q_sram_p_col(tid);
    sh.target[tid] = w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)];
  }
  if (tid < 16u) {
    const float rw = (a.flags & 1u) ? clamp(row_weights[row_base + tid], 0.25f, 4.0f) : 1.0f;
    sh.row_sw[tid] = sqrt(rw);
  }

  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);
  const device half4* lut_cb = lut_fast + ulong(2u) * 32768ul;

  for (uint q = tid; q < Q0; q += TgThreads) {
    sh.u.cost[tf_exl3q_sram_idx(q)] = half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float prev_min = 0.0f;
  // Pass 1 two-sided seam warmup: 16 pre (p=240..255) + 16 post (p=0..15), even counts preserve Q0=8192 parity.
  for (uint p = 240u; p < 256u; p += 2u) {
    tf_exl3q_sram_h7_even_step<TgThreads, false>(
        sh.u.cost, sh.sg_min, pred_tile, lut_cb, sh.target[p], sh.row_sw[tf_exl3q_sram_p_row(p)], prev_min, sg, lane);
    tf_exl3q_sram_h7_odd_step<TgThreads, false>(
        sh.u.cost, sh.sg_min, pred_tile, sh.target[p + 1u], sh.row_sw[tf_exl3q_sram_p_row(p + 1u)], prev_min, sg, lane);
  }
  for (uint p = 0u; p < 16u; p += 2u) {
    device uchar* r0 = pred_tile + ulong(p) * ulong(q_stride_bytes);
    device uchar* r1 = pred_tile + ulong(p + 1u) * ulong(q_stride_bytes);
    tf_exl3q_sram_h7_even_step<TgThreads, true>(
        sh.u.cost, sh.sg_min, r0, lut_cb, sh.target[p], sh.row_sw[tf_exl3q_sram_p_row(p)], prev_min, sg, lane);
    tf_exl3q_sram_h7_odd_step<TgThreads, true>(
        sh.u.cost, sh.sg_min, r1, sh.target[p + 1u], sh.row_sw[tf_exl3q_sram_p_row(p + 1u)], prev_min, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  half t_best = half(INFINITY);
  uint t_arg = 0u;
  for (uint q = tid; q < Q0; q += TgThreads) {
    const half c = sh.u.cost[tf_exl3q_sram_idx(q)];
    if (c < t_best) {
      t_best = c;
      t_arg = q;
    }
  }
  const float sg_best = simd_min(float(t_best));
  const uint sg_arg = simd_min((float(t_best) == sg_best) ? t_arg : 0xFFFFFFFFu);
  if (lane == 0u) {
    sh.sg_min[sg] = sg_best;
    sh.sg_arg[sg] = sg_arg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float l_ov = (lane < SgCount) ? sh.sg_min[lane] : INFINITY;
  const uint l_oi = (lane < SgCount) ? sh.sg_arg[lane] : 0xFFFFFFFFu;
  const float g_best = simd_min(l_ov);
  const uint q_end = simd_min((l_ov == g_best) ? l_oi : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint q = q_end;
    for (int step = 15; step >= 0; --step) {
      const uint kc = (step & 1) ? 4u : 3u;
      const uint kn = (step & 1) ? 3u : 4u;
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> 1)];
      const uint u = uint((pb >> ((q & 1u) << 2)) & 0xFu);
      const uint s = (u << (16u - kn)) | q;
      q = s >> kc;
    }
    sh.sg_arg[0] = q;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint anchor = sh.sg_arg[0];

  for (uint q = tid; q < Q0; q += TgThreads) {
    sh.u.cost[tf_exl3q_sram_idx(q)] = (q == anchor) ? half(0.0h) : half(INFINITY);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prev_min = 0.0f;
  for (uint p = 0u; p < 256u; p += 2u) {
    device uchar* r0 = pred_tile + ulong(p) * ulong(q_stride_bytes);
    device uchar* r1 = pred_tile + ulong(p + 1u) * ulong(q_stride_bytes);
    tf_exl3q_sram_h7_even_step<TgThreads, true>(
        sh.u.cost, sh.sg_min, r0, lut_cb, sh.target[p], sh.row_sw[tf_exl3q_sram_p_row(p)], prev_min, sg, lane);
    tf_exl3q_sram_h7_odd_step<TgThreads, true>(
        sh.u.cost, sh.sg_min, r1, sh.target[p + 1u], sh.row_sw[tf_exl3q_sram_p_row(p + 1u)], prev_min, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint q = anchor;
    for (uint rev = 0u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint kc = (step & 1u) ? 4u : 3u;
      const uint kn = (step & 1u) ? 3u : 4u;
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> 1)];
      const uint u = uint((pb >> ((q & 1u) << 2)) & 0xFu);
      const uint s = (u << (16u - kn)) | q;
      sh.u.pk.emitted[step] = ushort(s & ((1u << kc) - 1u));
      q = s >> kc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3q_sram_pack_and_deq_half<TgThreads, 7u>(
      w_hat, trellis_out, a, sh.u.pk.emitted, sh.u.pk.words32, trellis_idx, hat_row_base, p_row, p_col, col_base, tid);
}

// h5 (2.5 bpw, mul1) even step: k_cur=2, k_nxt=3, Q_in=16384 -> Q_out=8192, Branch=8, exact 32 KiB TG SRAM.
template <uint TgThreads, bool RecordPred>
inline void tf_exl3q_sram_h5_even_step(
    threadgroup half* tg_cost, device float* my_sg_slot, device uchar* pred_row,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 8192u / TgThreads;
  constexpr uint Step = 0x83DCD12Du << 13;
  const float abs_t = fabs(target);
  const uint r = lane & 3u;
  const uint4 u03 = uint4(r ^ 0u, r ^ 1u, r ^ 2u, r ^ 3u);
  const uint4 u03_step = u03 * Step;
  const uint4 u47_step = (u03 | 4u) * Step;
  half out_c[GCount];
  half local_min = half(INFINITY);

  if (abs_t <= 4.5f) {
    const half h_prev = half(fmin(prev_min, 60000.0f));
    const half4 h_scale4 = half4(half(float(as_type<half>(ushort(0x1EEEu))) * sqrt_w));
    const half4 h_off4 = half4(half((float(as_type<half>(ushort(0xC931u))) - target) * sqrt_w));
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint q_out = s_base + lane;
      const uint q_hi = q_out >> 2;
      const half raw0 = tg_cost[tf_exl3q_sram_xor14((r << 11) | q_hi)];
      const half raw1 = tg_cost[tf_exl3q_sram_xor14(((r | 4u) << 11) | q_hi)];
      const half my0 = (raw0 < half(INFINITY)) ? fmax(raw0 - h_prev, half(0.0h)) : half(INFINITY);
      const half my1 = (raw1 < half(INFINITY)) ? fmax(raw1 - h_prev, half(0.0h)) : half(INFINITY);
      const half4 pc0 = half4(simd_shuffle_xor(my0, ushort(0u)), simd_shuffle_xor(my0, ushort(1u)),
                              simd_shuffle_xor(my0, ushort(2u)), simd_shuffle_xor(my0, ushort(3u)));
      const half4 pc1 = half4(simd_shuffle_xor(my1, ushort(0u)), simd_shuffle_xor(my1, ushort(1u)),
                              simd_shuffle_xor(my1, ushort(2u)), simd_shuffle_xor(my1, ushort(3u)));
      const uint base_x = q_out * 0x83DCD12Du;
      const half4 d0 = fma(tf_exl3q_sram_mul1_h4(uint4(base_x) + u03_step), h_scale4, h_off4);
      const half4 d1 = fma(tf_exl3q_sram_mul1_h4(uint4(base_x) + u47_step), h_scale4, h_off4);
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
      const uint q_out = s_base + lane;
      const uint q_hi = q_out >> 2;
      const float raw0 = float(tg_cost[tf_exl3q_sram_xor14((r << 11) | q_hi)]);
      const float raw1 = float(tg_cost[tf_exl3q_sram_xor14(((r | 4u) << 11) | q_hi)]);
      const float my0 = (raw0 < INFINITY) ? (raw0 - prev_min) : INFINITY;
      const float my1 = (raw1 < INFINITY) ? (raw1 - prev_min) : INFINITY;
      const float4 pc0 = float4(simd_shuffle_xor(my0, ushort(0u)), simd_shuffle_xor(my0, ushort(1u)),
                                simd_shuffle_xor(my0, ushort(2u)), simd_shuffle_xor(my0, ushort(3u)));
      const float4 pc1 = float4(simd_shuffle_xor(my1, ushort(0u)), simd_shuffle_xor(my1, ushort(1u)),
                                simd_shuffle_xor(my1, ushort(2u)), simd_shuffle_xor(my1, ushort(3u)));
      const uint base_x = q_out * 0x83DCD12Du;
      const float4 d0 = fma(tf_exl3q_sram_val4_f<2u>(base_x, u03_step), neg_sw4, sw_t4);
      const float4 d1 = fma(tf_exl3q_sram_val4_f<2u>(base_x, u47_step), neg_sw4, sw_t4);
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
  if (lane == 0u) my_sg_slot[sg] = smin;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (uint g = 0u; g < GCount; ++g) {
    const uint q_out = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_sram_xor14(q_out)] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? my_sg_slot[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// h5 (2.5 bpw, mul1) odd step: k_cur=3, k_nxt=2, Q_in=8192 -> Q_out=16384, Branch=4, exact 32 KiB TG SRAM.
template <uint TgThreads, bool RecordPred>
inline void tf_exl3q_sram_h5_odd_step(
    threadgroup half* tg_cost, device float* my_sg_slot, device uchar* pred_row,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 16384u / TgThreads;
  constexpr uint Step = 0x83DCD12Du << 14;
  const float abs_t = fabs(target);
  const uint r = lane & 3u;
  const uint4 u03_step = uint4(r ^ 0u, r ^ 1u, r ^ 2u, r ^ 3u) * Step;
  half out_c[GCount];
  half local_min = half(INFINITY);

  if (abs_t <= 4.5f) {
    const half h_prev = half(fmin(prev_min, 60000.0f));
    const half4 h_scale4 = half4(half(float(as_type<half>(ushort(0x1EEEu))) * sqrt_w));
    const half4 h_off4 = half4(half((float(as_type<half>(ushort(0xC931u))) - target) * sqrt_w));
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint q_out = s_base + lane;
      const uint q_hi = q_out >> 3;
      const half raw_pc = tg_cost[tf_exl3q_sram_xor14((r << 11) | q_hi)];
      const half my_pc = (raw_pc < half(INFINITY)) ? fmax(raw_pc - h_prev, half(0.0h)) : half(INFINITY);
      const half4 pc4 = half4(simd_shuffle_xor(my_pc, ushort(0u)), simd_shuffle_xor(my_pc, ushort(1u)),
                              simd_shuffle_xor(my_pc, ushort(2u)), simd_shuffle_xor(my_pc, ushort(3u)));
      const uint base_x = q_out * 0x83DCD12Du;
      const half4 d0 = fma(tf_exl3q_sram_mul1_h4(uint4(base_x) + u03_step), h_scale4, h_off4);
      const half4 t0 = fma(d0, d0, pc4);
      half best_total;
      if (!RecordPred) {
        const half2 m2 = fmin(t0.xy, t0.zw);
        best_total = fmin(m2.x, m2.y);
      } else {
        const ushort4 u0 = as_type<ushort4>(t0);
        const uint b01 = min((uint(u0.x) << 2) | 0u, (uint(u0.y) << 2) | 1u);
        const uint b23 = min((uint(u0.z) << 2) | 2u, (uint(u0.w) << 2) | 3u);
        const uint best_xy = min(b01, b23);
        best_total = as_type<half>(ushort(best_xy >> 2));
        tf_exl3q_sram_store_nibbles(pred_row, s_base, lane, r ^ (best_xy & 3u));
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
      const uint q_out = s_base + lane;
      const uint q_hi = q_out >> 3;
      const float raw_pc = float(tg_cost[tf_exl3q_sram_xor14((r << 11) | q_hi)]);
      const float my_pc = (raw_pc < INFINITY) ? (raw_pc - prev_min) : INFINITY;
      const float4 pc4 = float4(simd_shuffle_xor(my_pc, ushort(0u)), simd_shuffle_xor(my_pc, ushort(1u)),
                                simd_shuffle_xor(my_pc, ushort(2u)), simd_shuffle_xor(my_pc, ushort(3u)));
      const uint base_x = q_out * 0x83DCD12Du;
      const float4 d0 = fma(tf_exl3q_sram_val4_f<2u>(base_x, u03_step), neg_sw4, sw_t4);
      const float4 t0 = fma(d0, d0, pc4);
      float best_f;
      if (!RecordPred) {
        const float2 m2 = fmin(t0.xy, t0.zw);
        best_f = fmin(m2.x, m2.y);
      } else {
        float b0 = t0.x; uint i0 = 0u;
        if (t0.y < b0) { b0 = t0.y; i0 = 1u; }
        float b2 = t0.z; uint i2 = 2u;
        if (t0.w < b2) { b2 = t0.w; i2 = 3u; }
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
  if (lane == 0u) my_sg_slot[sg] = smin;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (uint g = 0u; g < GCount; ++g) {
    const uint q_out = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_sram_xor14(q_out)] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? my_sg_slot[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TgThreads>
inline void tf_exl3q_viterbi_sram_h5_impl(
    const device float* w_in, device float* w_hat, device short* trellis_out, device uchar* pred_buf,
    constant TfExl3qViterbiArgs& a, const device float* row_weights, device float* sg_scratch,
    threadgroup half* tg_cost, uint tid, uint lane, uint sg, uint tg) {
  if (tg >= a.batch_tiles) return;
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint Q0 = 16384u;

  const uint trellis_idx = a.trellis_base + tg;
  uint row_base;
  uint hat_row_base;
  uint col_base;
  if (a.strip_row == 0xFFFFFFFFu) {
    const uint tiles_n = a.n >> 4;
    const uint tk = trellis_idx / tiles_n;
    const uint tn = trellis_idx - tk * tiles_n;
    row_base = tk << 4;
    hat_row_base = row_base;
    col_base = tn << 4;
  } else {
    row_base = a.strip_row;
    hat_row_base = a.hat_row;
    col_base = (a.tile_n_start + tg) << 4;
  }

  const uint p_row = (tid < 256u) ? tf_exl3q_sram_p_row(tid) : 0u;
  const uint p_col = (tid < 256u) ? tf_exl3q_sram_p_col(tid) : 0u;
  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);
  device float* my_sg = sg_scratch + ulong(tg) * 64ul;
  device uint* my_sg_arg = (device uint*)(my_sg + 32u);
  const bool use_rw = (a.flags & 1u) != 0u;

  for (uint q = tid; q < Q0; q += TgThreads) {
    tg_cost[tf_exl3q_sram_xor14(q)] = half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float prev_min = 0.0f;
  // Pass 1 two-sided seam warmup: 24 pre (p=232..255) + 24 post (p=0..23), even counts preserve Q0=16384 parity.
  for (uint p = 232u; p < 256u; p += 2u) {
    const uint pr0 = tf_exl3q_sram_p_row(p);
    const uint pc0 = tf_exl3q_sram_p_col(p);
    const float t0 = w_in[ulong(row_base + pr0) * ulong(a.n) + ulong(col_base + pc0)];
    const float sw0 = use_rw ? sqrt(clamp(row_weights[row_base + pr0], 0.25f, 4.0f)) : 1.0f;
    tf_exl3q_sram_h5_even_step<TgThreads, false>(tg_cost, my_sg, pred_tile, t0, sw0, prev_min, sg, lane);

    const uint pr1 = tf_exl3q_sram_p_row(p + 1u);
    const uint pc1 = tf_exl3q_sram_p_col(p + 1u);
    const float t1 = w_in[ulong(row_base + pr1) * ulong(a.n) + ulong(col_base + pc1)];
    const float sw1 = use_rw ? sqrt(clamp(row_weights[row_base + pr1], 0.25f, 4.0f)) : 1.0f;
    tf_exl3q_sram_h5_odd_step<TgThreads, false>(tg_cost, my_sg + 32u, pred_tile, t1, sw1, prev_min, sg, lane);
  }
  for (uint p = 0u; p < 24u; p += 2u) {
    const uint pr0 = tf_exl3q_sram_p_row(p);
    const uint pc0 = tf_exl3q_sram_p_col(p);
    const float t0 = w_in[ulong(row_base + pr0) * ulong(a.n) + ulong(col_base + pc0)];
    const float sw0 = use_rw ? sqrt(clamp(row_weights[row_base + pr0], 0.25f, 4.0f)) : 1.0f;
    device uchar* r0 = pred_tile + ulong(p) * ulong(q_stride_bytes);
    tf_exl3q_sram_h5_even_step<TgThreads, true>(tg_cost, my_sg, r0, t0, sw0, prev_min, sg, lane);

    const uint pr1 = tf_exl3q_sram_p_row(p + 1u);
    const uint pc1 = tf_exl3q_sram_p_col(p + 1u);
    const float t1 = w_in[ulong(row_base + pr1) * ulong(a.n) + ulong(col_base + pc1)];
    const float sw1 = use_rw ? sqrt(clamp(row_weights[row_base + pr1], 0.25f, 4.0f)) : 1.0f;
    device uchar* r1 = pred_tile + ulong(p + 1u) * ulong(q_stride_bytes);
    tf_exl3q_sram_h5_odd_step<TgThreads, true>(tg_cost, my_sg + 32u, r1, t1, sw1, prev_min, sg, lane);
  }

  half t_best = half(INFINITY);
  uint t_arg = 0u;
  for (uint q = tid; q < Q0; q += TgThreads) {
    const half c = tg_cost[tf_exl3q_sram_xor14(q)];
    if (c < t_best) {
      t_best = c;
      t_arg = q;
    }
  }
  const float sg_best = simd_min(float(t_best));
  const uint sg_arg = simd_min((float(t_best) == sg_best) ? t_arg : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lane == 0u) {
    my_sg[sg] = sg_best;
    my_sg_arg[sg] = sg_arg;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const float l_ov = (lane < SgCount) ? my_sg[lane] : INFINITY;
  const uint l_oi = (lane < SgCount) ? my_sg_arg[lane] : 0xFFFFFFFFu;
  const float g_best = simd_min(l_ov);
  const uint q_end = simd_min((l_ov == g_best) ? l_oi : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint q = q_end;
    for (int step = 23; step >= 0; --step) {
      const uint kc = (step & 1) ? 3u : 2u;
      const uint kn = (step & 1) ? 2u : 3u;
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> 1)];
      const uint u = uint((pb >> ((q & 1u) << 2)) & 0xFu);
      const uint s = (u << (16u - kn)) | q;
      q = s >> kc;
    }
    my_sg_arg[0] = q;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const uint anchor = my_sg_arg[0];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  for (uint q = tid; q < Q0; q += TgThreads) {
    tg_cost[tf_exl3q_sram_xor14(q)] = (q == anchor) ? half(0.0h) : half(INFINITY);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prev_min = 0.0f;
  for (uint p = 0u; p < 256u; p += 2u) {
    const uint pr0 = tf_exl3q_sram_p_row(p);
    const uint pc0 = tf_exl3q_sram_p_col(p);
    const float t0 = w_in[ulong(row_base + pr0) * ulong(a.n) + ulong(col_base + pc0)];
    const float sw0 = use_rw ? sqrt(clamp(row_weights[row_base + pr0], 0.25f, 4.0f)) : 1.0f;
    device uchar* r0 = pred_tile + ulong(p) * ulong(q_stride_bytes);
    tf_exl3q_sram_h5_even_step<TgThreads, true>(tg_cost, my_sg, r0, t0, sw0, prev_min, sg, lane);

    const uint pr1 = tf_exl3q_sram_p_row(p + 1u);
    const uint pc1 = tf_exl3q_sram_p_col(p + 1u);
    const float t1 = w_in[ulong(row_base + pr1) * ulong(a.n) + ulong(col_base + pc1)];
    const float sw1 = use_rw ? sqrt(clamp(row_weights[row_base + pr1], 0.25f, 4.0f)) : 1.0f;
    device uchar* r1 = pred_tile + ulong(p + 1u) * ulong(q_stride_bytes);
    tf_exl3q_sram_h5_odd_step<TgThreads, true>(tg_cost, my_sg + 32u, r1, t1, sw1, prev_min, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  threadgroup ushort* tg_emitted = (threadgroup ushort*)tg_cost;
  threadgroup uint* tg_words32 = (threadgroup uint*)(tg_cost + 256);
  if (tid == 0u) {
    uint q = anchor;
    for (uint rev = 0u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint kc = (step & 1u) ? 3u : 2u;
      const uint kn = (step & 1u) ? 2u : 3u;
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> 1)];
      const uint u = uint((pb >> ((q & 1u) << 2)) & 0xFu);
      const uint s = (u << (16u - kn)) | q;
      tg_emitted[step] = ushort(s & ((1u << kc) - 1u));
      q = s >> kc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3q_sram_pack_and_deq_half<TgThreads, 5u>(
      w_hat, trellis_out, a, tg_emitted, tg_words32, trellis_idx, hat_row_base, p_row, p_col, col_base, tid);
}

// k2 (2.0 bpw, all 3 codebooks) exact DP step: K=2, Q=16384, Branch=4, exact 32 KiB TG SRAM.
template <uint TgThreads, bool RecordPred, uint Cb>
inline void tf_exl3q_sram_k2_step(
    threadgroup half* tg_cost, device float* my_sg_slot, device uchar* pred_row,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 16384u / TgThreads;
  constexpr uint Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);
  constexpr uint Step = Mult << 14;
  const float abs_t = fabs(target);
  const uint r = lane & 3u;
  const uint4 u03_step = uint4(r ^ 0u, r ^ 1u, r ^ 2u, r ^ 3u) * Step;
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
      const uint q_hi = q_next >> 2;
      const half raw_pc = tg_cost[tf_exl3q_sram_xor14((r << 12) | q_hi)];
      const half my_pc = (raw_pc < half(INFINITY)) ? fmax(raw_pc - h_prev, half(0.0h)) : half(INFINITY);
      const half4 pc4 = half4(simd_shuffle_xor(my_pc, ushort(0u)), simd_shuffle_xor(my_pc, ushort(1u)),
                              simd_shuffle_xor(my_pc, ushort(2u)), simd_shuffle_xor(my_pc, ushort(3u)));
      const uint base_x = q_next * Mult + ((Cb == 0u) ? 64248484u : 0u);
      const half4 d0 = tf_exl3q_sram_diff4_h<Cb>(base_x, u03_step, h_scale4, h_off4, h_neg_sw4, h_sw_t4);
      const half4 t0 = fma(d0, d0, pc4);
      half best_total;
      if (!RecordPred) {
        const half2 m2 = fmin(t0.xy, t0.zw);
        best_total = fmin(m2.x, m2.y);
      } else {
        const ushort4 u0 = as_type<ushort4>(t0);
        const uint b01 = min((uint(u0.x) << 2) | 0u, (uint(u0.y) << 2) | 1u);
        const uint b23 = min((uint(u0.z) << 2) | 2u, (uint(u0.w) << 2) | 3u);
        const uint best_xy = min(b01, b23);
        best_total = as_type<half>(ushort(best_xy >> 2));
        tf_exl3q_sram_store_crumbs(pred_row, s_base, lane, r ^ (best_xy & 3u));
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
      const uint q_hi = q_next >> 2;
      const float raw_pc = float(tg_cost[tf_exl3q_sram_xor14((r << 12) | q_hi)]);
      const float my_pc = (raw_pc < INFINITY) ? (raw_pc - prev_min) : INFINITY;
      const float4 pc4 = float4(simd_shuffle_xor(my_pc, ushort(0u)), simd_shuffle_xor(my_pc, ushort(1u)),
                                simd_shuffle_xor(my_pc, ushort(2u)), simd_shuffle_xor(my_pc, ushort(3u)));
      const uint base_x = q_next * Mult + ((Cb == 0u) ? 64248484u : 0u);
      const float4 d0 = fma(tf_exl3q_sram_val4_f<Cb>(base_x, u03_step), neg_sw4, sw_t4);
      const float4 t0 = fma(d0, d0, pc4);
      float best_f;
      if (!RecordPred) {
        const float2 m2 = fmin(t0.xy, t0.zw);
        best_f = fmin(m2.x, m2.y);
      } else {
        float b0 = t0.x; uint i0 = 0u;
        if (t0.y < b0) { b0 = t0.y; i0 = 1u; }
        float b2 = t0.z; uint i2 = 2u;
        if (t0.w < b2) { b2 = t0.w; i2 = 3u; }
        if (b2 < b0) { b0 = b2; i0 = i2; }
        best_f = b0;
        tf_exl3q_sram_store_crumbs(pred_row, s_base, lane, r ^ i0);
      }
      const half h_stored = (best_f < INFINITY) ? half(fmin(fmax(best_f - ob, 0.0f), 60000.0f)) : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  }

  const float smin = simd_min(float(local_min));
  if (lane == 0u) my_sg_slot[sg] = smin;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (uint g = 0u; g < GCount; ++g) {
    const uint q_next = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_sram_xor14(q_next)] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? my_sg_slot[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TgThreads, uint Cb>
inline void tf_exl3q_viterbi_sram_k2_impl(
    const device float* w_in, device float* w_hat, device short* trellis_out, device uchar* pred_buf,
    constant TfExl3qViterbiArgs& a, const device float* row_weights, device float* sg_scratch,
    threadgroup half* tg_cost, uint tid, uint lane, uint sg, uint tg) {
  if (tg >= a.batch_tiles) return;
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint Q = 16384u;

  const uint trellis_idx = a.trellis_base + tg;
  uint row_base;
  uint hat_row_base;
  uint col_base;
  if (a.strip_row == 0xFFFFFFFFu) {
    const uint tiles_n = a.n >> 4;
    const uint tk = trellis_idx / tiles_n;
    const uint tn = trellis_idx - tk * tiles_n;
    row_base = tk << 4;
    hat_row_base = row_base;
    col_base = tn << 4;
  } else {
    row_base = a.strip_row;
    hat_row_base = a.hat_row;
    col_base = (a.tile_n_start + tg) << 4;
  }

  const uint p_row = (tid < 256u) ? tf_exl3q_sram_p_row(tid) : 0u;
  const uint p_col = (tid < 256u) ? tf_exl3q_sram_p_col(tid) : 0u;
  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);
  device float* my_sg = sg_scratch + ulong(tg) * 64ul;
  device uint* my_sg_arg = (device uint*)(my_sg + 32u);
  const bool use_rw = (a.flags & 1u) != 0u;

  for (uint q = tid; q < Q; q += TgThreads) {
    tg_cost[tf_exl3q_sram_xor14(q)] = half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float prev_min = 0.0f;
  // Pass 1 two-sided seam warmup: 24 pre (p=232..255) + 24 post (p=0..23).
  for (uint p = 232u; p < 256u; ++p) {
    const uint pr = tf_exl3q_sram_p_row(p);
    const uint pc = tf_exl3q_sram_p_col(p);
    const float t = w_in[ulong(row_base + pr) * ulong(a.n) + ulong(col_base + pc)];
    const float sw = use_rw ? sqrt(clamp(row_weights[row_base + pr], 0.25f, 4.0f)) : 1.0f;
    tf_exl3q_sram_k2_step<TgThreads, false, Cb>(tg_cost, my_sg + (p & 1u) * 32u, pred_tile, t, sw, prev_min, sg, lane);
  }
  for (uint p = 0u; p < 24u; ++p) {
    const uint pr = tf_exl3q_sram_p_row(p);
    const uint pc = tf_exl3q_sram_p_col(p);
    const float t = w_in[ulong(row_base + pr) * ulong(a.n) + ulong(col_base + pc)];
    const float sw = use_rw ? sqrt(clamp(row_weights[row_base + pr], 0.25f, 4.0f)) : 1.0f;
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    tf_exl3q_sram_k2_step<TgThreads, true, Cb>(tg_cost, my_sg + (p & 1u) * 32u, pred_row, t, sw, prev_min, sg, lane);
  }

  half t_best = half(INFINITY);
  uint t_arg = 0u;
  for (uint q = tid; q < Q; q += TgThreads) {
    const half c = tg_cost[tf_exl3q_sram_xor14(q)];
    if (c < t_best) {
      t_best = c;
      t_arg = q;
    }
  }
  const float sg_best = simd_min(float(t_best));
  const uint sg_arg = simd_min((float(t_best) == sg_best) ? t_arg : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lane == 0u) {
    my_sg[sg] = sg_best;
    my_sg_arg[sg] = sg_arg;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const float l_ov = (lane < SgCount) ? my_sg[lane] : INFINITY;
  const uint l_oi = (lane < SgCount) ? my_sg_arg[lane] : 0xFFFFFFFFu;
  const float g_best = simd_min(l_ov);
  const uint q_end = simd_min((l_ov == g_best) ? l_oi : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint q = q_end;
    for (int step = 23; step >= 0; --step) {
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> 2)];
      const uint u = uint((pb >> ((q & 3u) << 1)) & 3u);
      const uint s = (u << 14) | q;
      q = s >> 2;
    }
    my_sg_arg[0] = q;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const uint anchor = my_sg_arg[0];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  for (uint q = tid; q < Q; q += TgThreads) {
    tg_cost[tf_exl3q_sram_xor14(q)] = (q == anchor) ? half(0.0h) : half(INFINITY);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prev_min = 0.0f;
  for (uint p = 0u; p < 256u; ++p) {
    const uint pr = tf_exl3q_sram_p_row(p);
    const uint pc = tf_exl3q_sram_p_col(p);
    const float t = w_in[ulong(row_base + pr) * ulong(a.n) + ulong(col_base + pc)];
    const float sw = use_rw ? sqrt(clamp(row_weights[row_base + pr], 0.25f, 4.0f)) : 1.0f;
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    tf_exl3q_sram_k2_step<TgThreads, true, Cb>(tg_cost, my_sg + (p & 1u) * 32u, pred_row, t, sw, prev_min, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  threadgroup ushort* tg_emitted = (threadgroup ushort*)tg_cost;
  threadgroup uint* tg_words32 = (threadgroup uint*)(tg_cost + 256);
  if (tid == 0u) {
    uint q = anchor;
    for (uint rev = 0u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> 2)];
      const uint u = uint((pb >> ((q & 3u) << 1)) & 3u);
      const uint s = (u << 14) | q;
      tg_emitted[step] = ushort(s & 3u);
      q = s >> 2;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3q_sram_pack_and_deq<TgThreads, 2u>(
      w_hat, trellis_out, a, tg_emitted, tg_words32, trellis_idx, hat_row_base, p_row, p_col, col_base, tid);
}

#define TF_EXL3Q_SRAM_KERNEL(NAME, COST_T, TG, K_BITS, COST_LEN) \
  [[kernel, max_total_threads_per_threadgroup(TG)]] void NAME( \
      const device float* w_in [[buffer(0)]], device float* w_hat [[buffer(1)]], \
      device short* trellis_out [[buffer(2)]], device uchar* pred_buf [[buffer(3)]], \
      constant TfExl3qViterbiArgs& a [[buffer(4)]], const device half4* lut_fast [[buffer(5)]], \
      const device float* row_weights [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint tg [[threadgroup_position_in_grid]]) { \
    threadgroup TfExl3qSramShared<COST_T, COST_LEN> sh; \
    tf_exl3q_viterbi_sram_v3_impl<COST_T, TG, K_BITS, COST_LEN>( \
        w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, sh, tid, lane, sg, tg); \
  }

TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k3_512,  half,   512u, 3u, 8224)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k3_1024, half,  1024u, 3u, 8224)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k4_256,  half,   256u, 4u, 4112)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k4_512,  half,   512u, 4u, 4112)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k4_1024, half,  1024u, 4u, 4112)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k5_256,  float,  256u, 5u, 2064)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k5_512,  float,  512u, 5u, 2064)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k6,      float,  256u, 6u, 1040)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k6_512,  float,  512u, 6u, 1040)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k7,      float,  256u, 7u,  528)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k7_512,  float,  512u, 7u,  528)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k8,      float,  256u, 8u,  272)
#undef TF_EXL3Q_SRAM_KERNEL

#define TF_EXL3Q_SRAM_H7_KERNEL(NAME, TG) \
  [[kernel, max_total_threads_per_threadgroup(TG)]] void NAME( \
      const device float* w_in [[buffer(0)]], device float* w_hat [[buffer(1)]], \
      device short* trellis_out [[buffer(2)]], device uchar* pred_buf [[buffer(3)]], \
      constant TfExl3qViterbiArgs& a [[buffer(4)]], const device half4* lut_fast [[buffer(5)]], \
      const device float* row_weights [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint tg [[threadgroup_position_in_grid]]) { \
    threadgroup TfExl3qSramShared<half, 8224> sh; \
    tf_exl3q_viterbi_sram_h7_impl<TG>( \
        w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, sh, tid, lane, sg, tg); \
  }

TF_EXL3Q_SRAM_H7_KERNEL(tf_exl3q_viterbi_sram_h7_512,   512u)
TF_EXL3Q_SRAM_H7_KERNEL(tf_exl3q_viterbi_sram_h7_1024, 1024u)
#undef TF_EXL3Q_SRAM_H7_KERNEL

#define TF_EXL3Q_SRAM_H5_KERNEL(NAME, TG) \
  [[kernel, max_total_threads_per_threadgroup(TG)]] void NAME( \
      const device float* w_in [[buffer(0)]], device float* w_hat [[buffer(1)]], \
      device short* trellis_out [[buffer(2)]], device uchar* pred_buf [[buffer(3)]], \
      constant TfExl3qViterbiArgs& a [[buffer(4)]], const device half4* lut_fast [[buffer(5)]], \
      const device float* row_weights [[buffer(6)]], device float* sg_scratch [[buffer(7)]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    (void)lut_fast; \
    threadgroup half tg_cost[16384]; \
    tf_exl3q_viterbi_sram_h5_impl<TG>( \
        w_in, w_hat, trellis_out, pred_buf, a, row_weights, sg_scratch, tg_cost, tid, lane, sg, tg); \
  }

TF_EXL3Q_SRAM_H5_KERNEL(tf_exl3q_viterbi_sram_h5_512,   512u)
TF_EXL3Q_SRAM_H5_KERNEL(tf_exl3q_viterbi_sram_h5_1024, 1024u)
#undef TF_EXL3Q_SRAM_H5_KERNEL

#define TF_EXL3Q_SRAM_K2_KERNEL(NAME, TG) \
  [[kernel, max_total_threads_per_threadgroup(TG)]] void NAME( \
      const device float* w_in [[buffer(0)]], device float* w_hat [[buffer(1)]], \
      device short* trellis_out [[buffer(2)]], device uchar* pred_buf [[buffer(3)]], \
      constant TfExl3qViterbiArgs& a [[buffer(4)]], const device half4* lut_fast [[buffer(5)]], \
      const device float* row_weights [[buffer(6)]], device float* sg_scratch [[buffer(7)]], \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    (void)lut_fast; \
    threadgroup half tg_cost[16384]; \
    if (a.codebook == 2u) { \
      tf_exl3q_viterbi_sram_k2_impl<TG, 2u>( \
          w_in, w_hat, trellis_out, pred_buf, a, row_weights, sg_scratch, tg_cost, tid, lane, sg, tg); \
    } else if (a.codebook == 1u) { \
      tf_exl3q_viterbi_sram_k2_impl<TG, 1u>( \
          w_in, w_hat, trellis_out, pred_buf, a, row_weights, sg_scratch, tg_cost, tid, lane, sg, tg); \
    } else { \
      tf_exl3q_viterbi_sram_k2_impl<TG, 0u>( \
          w_in, w_hat, trellis_out, pred_buf, a, row_weights, sg_scratch, tg_cost, tid, lane, sg, tg); \
    } \
  }

TF_EXL3Q_SRAM_K2_KERNEL(tf_exl3q_viterbi_sram_k2_512,   512u)
TF_EXL3Q_SRAM_K2_KERNEL(tf_exl3q_viterbi_sram_k2_1024, 1024u)
#undef TF_EXL3Q_SRAM_K2_KERNEL
