// Lossless TG-SRAM exact 65,536-state tail-biting Viterbi kernels for integer widths 2..8 bpw.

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
