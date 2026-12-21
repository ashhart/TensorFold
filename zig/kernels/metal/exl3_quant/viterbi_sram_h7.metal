// Lossless TG-SRAM exact 65,536-state tail-biting Viterbi kernels for 3.5 bpw (h7).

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
