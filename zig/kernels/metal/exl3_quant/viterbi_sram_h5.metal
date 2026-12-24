// Lossless TG-SRAM exact 65,536-state tail-biting Viterbi kernels for 2.5 bpw (h5).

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
