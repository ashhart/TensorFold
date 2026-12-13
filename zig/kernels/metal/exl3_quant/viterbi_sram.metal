// Single-buffered bank-swizzled TG-SRAM exact 65,536-state tail-biting Viterbi (3..8 bpw) with optional row weights.

template <uint Cb>
inline half tf_exl3q_sram_val(ushort state) {
  if (Cb == 2u) {
    const uint x = uint(state) * 0x83DCD12Du;
    const uint t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    const uint h = (t + (t >> 16)) & 0xFFFFu;
    return fma(as_type<half>(ushort(0x6400u | h)), as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
  }
  return tf_exl3q_value_cb<Cb>(state);
}

inline uint tf_exl3q_sram_idx(uint q) {
  return q + (q >> 8);
}

template <uint Cb>
inline float4 tf_exl3q_sram_k3_val4(uint q_next, uint4 u4) {
  const uint4 s4 = (u4 << 13) | uint4(q_next);
  if (Cb == 2u) {
    const uint4 x = s4 * 0x83DCD12Du;
    const uint4 t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    const ushort4 h = ushort4((t + (t >> 16)) & 0xFFFFu);
    const half4 v = fma(as_type<half4>(ushort4(0x6400u) | h),
                        half4(as_type<half>(ushort(0x1EEEu))),
                        half4(as_type<half>(ushort(0xC931u))));
    return float4(v);
  }
  uint4 x = s4 * ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);
  if (Cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const float4 lo = float4(as_type<half4>(ushort4(x & 0xFFFFu)));
  const float4 hi = float4(as_type<half4>(ushort4(x >> 16)));
  return float4(half4(lo + hi));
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
  if ((lane & 3u) == 0u) ((device uint*)pred_row)[(s_base + lane) >> 2] = p4;
}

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

template <uint TgThreads, bool RecordPred, uint Cb>
inline void tf_exl3q_sram_k3_step(
    threadgroup half* tg_cost, threadgroup float* tg_sg_min, device uchar* pred_row,
    float target, float sqrt_w, thread float& prev_min, uint sg, uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 8192u / TgThreads;
  const float abs_t = fabs(target);
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w) : 0.0f;
  const float4 neg_sw4 = float4(-sqrt_w);
  const float4 sw_t4 = float4(target * sqrt_w);

  const uint r = lane & 7u;
  const uint4 u03 = uint4(r ^ 0u, r ^ 1u, r ^ 2u, r ^ 3u);
  const uint4 u47 = uint4(r ^ 4u, r ^ 5u, r ^ 6u, r ^ 7u);
  half out_c[GCount];
  half local_min = half(INFINITY);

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
    const float4 d0 = fma(tf_exl3q_sram_k3_val4<Cb>(q_next, u03), neg_sw4, sw_t4);
    const float4 d1 = fma(tf_exl3q_sram_k3_val4<Cb>(q_next, u47), neg_sw4, sw_t4);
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
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w) : 0.0f;
  const float4 neg_sw4 = float4(-sqrt_w);
  const float4 sw_t4 = float4(target * sqrt_w);

  const uint r = lane & 15u;
  half out_c[GCount];
  half local_min = half(INFINITY);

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
  const float neg_sw = -sqrt_w;
  const float sw_t = target * sqrt_w;

  float out_c[GCount];
  float local_min = INFINITY;
  for (uint g = 0u; g < GCount; ++g) {
    const uint s_base = g * TgThreads + (sg << 5);
    const uint q_next = s_base + lane;
    const uint q_hi = q_next >> K;
    float best_c = INFINITY;
    uint best_u = 0u;
    for (uint ch = 0u; ch < UChunks; ++ch) {
      const uint u_lane = (ch << 5) + lane;
      const float raw_pc = tg_cost[(u_lane << U_PREV_SHIFT) | q_hi];
      const float my_pc = (raw_pc < INFINITY) ? (raw_pc - prev_min) : INFINITY;
      #pragma unroll
      for (uint ui = 0u; ui < 32u; ++ui) {
        const float pc = simd_shuffle(my_pc, ushort(ui));
        if (pc < best_c) {
          const uint u = (ch << 5) + ui;
          const float diff = fma(float(tf_exl3q_sram_val<Cb>(ushort((u << U_SHIFT) | q_next))), neg_sw, sw_t);
          const float total = fma(diff, diff, pc);
          if (total < best_c) {
            best_c = total;
            best_u = u;
          }
        }
      }
    }
    out_c[g] = best_c;
    local_min = fmin(local_min, best_c);
    if (RecordPred) tf_exl3q_sram_store_bytes(pred_row, s_base, lane, best_u);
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

template <typename CostT, uint TgThreads, uint K>
inline void tf_exl3q_viterbi_sram_v3_impl(
    const device float* w_in, device float* w_hat, device short* trellis_out, device uchar* pred_buf,
    constant TfExl3qViterbiArgs& a, const device half4* lut_fast, const device float* row_weights,
    threadgroup CostT* tg_cost, threadgroup float* tg_target, threadgroup float* tg_sqrt_w,
    threadgroup float* tg_sg_min, threadgroup uint* tg_sg_arg, threadgroup ushort* tg_emitted,
    threadgroup uint* tg_words32, uint tid, uint lane, uint sg, uint tg) {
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
    const uint pl = tid >> 3;
    const uint pj = tid & 7u;
    p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
    p_col = (pl >> 2) + 8u * (pj >> 2);
    tg_target[tid] = w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)];
    const float rw = (a.flags & 1u) ? clamp(row_weights[row_base + p_row], 0.25f, 4.0f) : 1.0f;
    tg_sqrt_w[tid] = sqrt(rw);
  }

  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);
  const device half4* lut_cb = lut_fast + ulong(a.codebook) * 32768ul;

  for (uint q = tid; q < Q; q += TgThreads) {
    tg_cost[Swiz ? tf_exl3q_sram_idx(q) : q] = CostT(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float prev_min = 0.0f;
  constexpr uint p_start = (K <= 4u) ? 128u : 192u;
  for (uint p = p_start; p < 255u; ++p) {
    TfExl3qSramDispatch<CostT, TgThreads, K, false>::run(
        tg_cost, tg_sg_min, pred_tile, lut_cb, tg_target[p], tg_sqrt_w[p], prev_min, a.codebook, sg, lane);
  }

  // Final Pass 1 step p=255 -> deterministic argmin anchor across all 65,536 states.
  const float t255 = tg_target[255];
  const float sw255 = tg_sqrt_w[255];
  const float abs255 = fabs(t255);
  const float ob255 = (Swiz && abs255 > 4.5f) ? ((abs255 - 4.5f) * (abs255 - 4.5f) * sw255 * sw255) : 0.0f;
  CostT t_best = CostT(INFINITY);
  uint t_arg = 0u;
  for (uint s = tid; s < 65536u; s += TgThreads) {
    const uint qp = s >> K;
    const float bc = float(tg_cost[Swiz ? tf_exl3q_sram_idx(qp) : qp]);
    if (bc < INFINITY) {
      const float diff = (t255 - float(tf_exl3q_value(ushort(s), a.codebook))) * sw255;
      const float total = fma(diff, diff, bc - prev_min) - ob255;
      const CostT c = Swiz ? CostT(half(fmin(total, 60000.0f))) : CostT(total);
      if (c < t_best) {
        t_best = c;
        t_arg = s;
      }
    }
  }
  const float sg_best = simd_min(float(t_best));
  const uint sg_arg = simd_min((float(t_best) == sg_best) ? t_arg : 0xFFFFFFFFu);
  if (lane == 0u) {
    tg_sg_min[sg] = sg_best;
    tg_sg_arg[sg] = sg_arg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float l_ov = (lane < SgCount) ? tg_sg_min[lane] : INFINITY;
  const uint l_oi = (lane < SgCount) ? tg_sg_arg[lane] : 0xFFFFFFFFu;
  const float g_best = simd_min(l_ov);
  const uint anchor = simd_min((l_ov == g_best) ? l_oi : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2 (tail-biting): pin s_init = anchor -> seed q_init and pred_tile[0], then run p=0..254.
  const uint q_init = anchor & (Q - 1u);
  const uint u_init = anchor >> U_SHIFT;
  constexpr uint GCount = Q / TgThreads;
  for (uint g = 0u; g < GCount; ++g) {
    const uint s_base = g * TgThreads + (sg << 5);
    const uint q = s_base + lane;
    tg_cost[Swiz ? tf_exl3q_sram_idx(q) : q] = (q == q_init) ? CostT(0.0f) : CostT(INFINITY);
    const uint u_val = (q == q_init) ? u_init : 0u;
    if (K <= 4u) {
      tf_exl3q_sram_store_nibbles(pred_tile, s_base, lane, u_val);
    } else {
      tf_exl3q_sram_store_bytes(pred_tile, s_base, lane, u_val);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prev_min = 0.0f;
  for (uint p = 0u; p < 255u; ++p) {
    device uchar* pred_row = pred_tile + ulong(p + 1u) * ulong(q_stride_bytes);
    TfExl3qSramDispatch<CostT, TgThreads, K, true>::run(
        tg_cost, tg_sg_min, pred_row, lut_cb, tg_target[p], tg_sqrt_w[p], prev_min, a.codebook, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint state = anchor;
    constexpr uint mask = (1u << K) - 1u;
    for (uint rev = 0u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint q = state >> K;
      tg_emitted[step] = ushort(state & mask);
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> a.pred_pack_shift)];
      const uint u = (K <= 4u) ? uint((pb >> ((q & 1u) << 2)) & 0xFu) : uint(pb);
      state = q | (u << U_SHIFT);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3q_sram_pack_and_deq<TgThreads, K>(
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
    threadgroup COST_T tg_cost[COST_LEN]; \
    threadgroup float tg_target[256]; \
    threadgroup float tg_sqrt_w[256]; \
    threadgroup float tg_sg_min[32]; \
    threadgroup uint tg_sg_arg[32]; \
    threadgroup ushort tg_emitted[256]; \
    threadgroup uint tg_words32[64]; \
    tf_exl3q_viterbi_sram_v3_impl<COST_T, TG, K_BITS>( \
        w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, \
        tg_cost, tg_target, tg_sqrt_w, tg_sg_min, tg_sg_arg, tg_emitted, tg_words32, tid, lane, sg, tg); \
  }

TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k3_512,  half,   512u, 3u, 8224)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k3_1024, half,  1024u, 3u, 8224)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k4_256,  half,   256u, 4u, 4112)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k4_512,  half,   512u, 4u, 4112)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k4_1024, half,  1024u, 4u, 4112)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k5_256,  float,  256u, 5u, 2064)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k5_512,  float,  512u, 5u, 2064)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k6,      float,  256u, 6u, 1040)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k7,      float,  256u, 7u,  528)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k8,      float,  256u, 8u,  272)
#undef TF_EXL3Q_SRAM_KERNEL
