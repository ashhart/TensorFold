// Lossless Threadgroup-SRAM exact 65,536-state tail-biting Viterbi (4..8 bpw) fusing emission into 2^(16-k) states.

// 0-ULP exact mul1 codebook via FP16 exponent bit-trick (identical to tf_exl3q_value_cb<2> for all 65,536 states).
template <uint Cb>
inline half tf_exl3q_sram_val(ushort state) {
  if (Cb == 2u) {
    const uint x = uint(state) * 0x83DCD12Du;
    const uint t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    const uint h = (t + (t >> 16)) & 0xFFFFu;
    return fma(as_type<half>(ushort(0x6400u | h)), as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
  } else {
    return tf_exl3q_value_cb<Cb>(state);
  }
}

template <typename CostT, uint K, uint Cb, bool RecordPred>
inline float tf_exl3q_sram_step_cb(const threadgroup CostT* cur,
                                   threadgroup CostT* nxt,
                                   device uchar* pred_row,
                                   float target,
                                   float prev_min,
                                   uint pred_pack_shift,
                                   uint sg,
                                   uint lane) {
  constexpr uint Q = 1u << (16u - K);
  constexpr uint B = 1u << K;
  constexpr uint U_SHIFT = 16u - K;
  const float abs_t = fabs(target);
  const float ob = (sizeof(CostT) == 2 && abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
  float local_min = INFINITY;

  for (uint q_group = 0u; q_group < Q; q_group += 256u) {
    const uint q_base = q_group + sg * 32u;
    const uint q_next = q_base + lane;
    CostT best_raw = CostT(INFINITY);
    uint best_u = 0u;
    for (uint u = 0u; u < B; ++u) {
      const uint s = (u << U_SHIFT) | q_next;
      const float bc = float(cur[s >> K]);
      if (bc < INFINITY) {
        const float diff = target - float(tf_exl3q_sram_val<Cb>(ushort(s)));
        const float total = fma(diff, diff, bc - prev_min) - ob;
        const CostT c = (sizeof(CostT) == 2) ? CostT(half(fmin(total, 60000.0f))) : CostT(total);
        if (c < best_raw) {
          best_raw = c;
          best_u = u;
        }
      }
    }
    nxt[q_next] = best_raw;
    local_min = fmin(local_min, float(best_raw));
    if (RecordPred) {
      tf_exl3q_store_pred(pred_row, q_base, lane, best_u, pred_pack_shift);
    }
  }
  return local_min;
}

template <typename CostT, uint K, bool RecordPred>
inline float tf_exl3q_sram_step(const threadgroup CostT* cur,
                                threadgroup CostT* nxt,
                                device uchar* pred_row,
                                float target,
                                float prev_min,
                                uint codebook,
                                uint pred_pack_shift,
                                uint sg,
                                uint lane) {
  if (codebook == 2u) {
    return tf_exl3q_sram_step_cb<CostT, K, 2u, RecordPred>(
        cur, nxt, pred_row, target, prev_min, pred_pack_shift, sg, lane);
  }
  if (codebook == 1u) {
    return tf_exl3q_sram_step_cb<CostT, K, 1u, RecordPred>(
        cur, nxt, pred_row, target, prev_min, pred_pack_shift, sg, lane);
  }
  return tf_exl3q_sram_step_cb<CostT, K, 0u, RecordPred>(
      cur, nxt, pred_row, target, prev_min, pred_pack_shift, sg, lane);
}

template <typename CostT, uint K, uint Cb>
inline void tf_exl3q_sram_anchor_cb(const threadgroup CostT* cur,
                                    float target,
                                    float prev_min,
                                    uint tid,
                                    thread CostT& best_out,
                                    thread uint& arg_out) {
  const float abs_t = fabs(target);
  const float ob = (sizeof(CostT) == 2 && abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
  CostT t_best = CostT(INFINITY);
  uint t_arg = 0u;
  for (uint s = tid; s < 65536u; s += 256u) {
    const float bc = float(cur[s >> K]);
    if (bc < INFINITY) {
      const float diff = target - float(tf_exl3q_sram_val<Cb>(ushort(s)));
      const float total = fma(diff, diff, bc - prev_min) - ob;
      const CostT c = (sizeof(CostT) == 2) ? CostT(half(fmin(total, 60000.0f))) : CostT(total);
      if (c < t_best) {
        t_best = c;
        t_arg = s;
      }
    }
  }
  best_out = t_best;
  arg_out = t_arg;
}

template <typename CostT, uint K>
inline void tf_exl3q_viterbi_sram_impl(const device float* w_in,
                                       device float* w_hat,
                                       device short* trellis_out,
                                       device uchar* pred_buf,
                                       constant TfExl3qViterbiArgs& a,
                                       uint tid,
                                       uint lane,
                                       uint sg,
                                       uint tg,
                                       threadgroup CostT* cost_a,
                                       threadgroup CostT* cost_b,
                                       threadgroup float* tg_target,
                                       threadgroup float* tg_sg_min,
                                       threadgroup float* tg_val,
                                       threadgroup uint* tg_idx,
                                       threadgroup ushort* tg_emitted,
                                       threadgroup uint* tg_words32) {
  if (tg >= a.batch_tiles) return;
  constexpr uint Q = 1u << (16u - K);
  constexpr uint U_SHIFT = 16u - K;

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

  const uint pl = tid >> 3;
  const uint pj = tid & 7u;
  const uint p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
  const uint p_col = (pl >> 2) + 8u * (pj >> 2);
  tg_target[tid] = w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)];

  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);

  // Pass 1 warm-tail: 128 steps (p=128..255) for FP16 4b, 64 steps (p=192..255) for FP32 5..8b.
  for (uint q = tid; q < Q; q += 256u) cost_a[q] = CostT(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup CostT* cur = cost_a;
  threadgroup CostT* nxt = cost_b;
  float prev_min = 0.0f;
  const uint p_start = (sizeof(CostT) == 2) ? 128u : 192u;
  for (uint p = p_start; p < 255u; ++p) {
    const float lmin = tf_exl3q_sram_step<CostT, K, false>(
        cur, nxt, pred_tile, tg_target[p], prev_min, a.codebook, a.pred_pack_shift, sg, lane);
    const float smin = simd_min(lmin);
    const uint slot = (p & 1u) * 8u;
    if (lane == 0u) tg_sg_min[slot + sg] = smin;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float step_min = tg_sg_min[slot];
    for (uint i = 1u; i < 8u; ++i) step_min = fmin(step_min, tg_sg_min[slot + i]);
    prev_min = isfinite(step_min) ? step_min : 0.0f;
    threadgroup CostT* tmp = cur;
    cur = nxt;
    nxt = tmp;
  }

  // Final Pass 1 step p=255 -> deterministic argmin anchor across all 65,536 states.
  CostT t_best = CostT(INFINITY);
  uint t_arg = 0u;
  if (a.codebook == 2u) tf_exl3q_sram_anchor_cb<CostT, K, 2u>(cur, tg_target[255], prev_min, tid, t_best, t_arg);
  else if (a.codebook == 1u) tf_exl3q_sram_anchor_cb<CostT, K, 1u>(cur, tg_target[255], prev_min, tid, t_best, t_arg);
  else tf_exl3q_sram_anchor_cb<CostT, K, 0u>(cur, tg_target[255], prev_min, tid, t_best, t_arg);

  tg_val[tid] = float(t_best);
  tg_idx[tid] = t_arg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const float ov = tg_val[tid + stride];
      const uint oi = tg_idx[tid + stride];
      if (ov < tg_val[tid] || (ov == tg_val[tid] && oi < tg_idx[tid])) {
        tg_val[tid] = ov;
        tg_idx[tid] = oi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint anchor = tg_idx[0];

  // Pass 2 (tail-biting): pin s_init = anchor -> seed q_init and pred_tile[0], then run p=0..254 -> pred_tile[1..255].
  const uint q_init = anchor & (Q - 1u);
  const uint u_init = anchor >> U_SHIFT;
  for (uint q_group = 0u; q_group < Q; q_group += 256u) {
    const uint q_base = q_group + sg * 32u;
    const uint q = q_base + lane;
    cost_a[q] = (q == q_init) ? CostT(0.0f) : CostT(INFINITY);
    tf_exl3q_store_pred(pred_tile, q_base, lane, (q == q_init) ? u_init : 0u, a.pred_pack_shift);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  cur = cost_a;
  nxt = cost_b;
  prev_min = 0.0f;
  for (uint p = 0u; p < 255u; ++p) {
    device uchar* pred_row = pred_tile + ulong(p + 1u) * ulong(q_stride_bytes);
    const float lmin = tf_exl3q_sram_step<CostT, K, true>(
        cur, nxt, pred_row, tg_target[p], prev_min, a.codebook, a.pred_pack_shift, sg, lane);
    const float smin = simd_min(lmin);
    const uint slot = (p & 1u) * 8u;
    if (lane == 0u) tg_sg_min[slot + sg] = smin;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float step_min = tg_sg_min[slot];
    for (uint i = 1u; i < 8u; ++i) step_min = fmin(step_min, tg_sg_min[slot + i]);
    prev_min = isfinite(step_min) ? step_min : 0.0f;
    threadgroup CostT* tmp = cur;
    cur = nxt;
    nxt = tmp;
  }
  threadgroup_barrier(mem_flags::mem_device);

  // Thread 0 traces back from anchor and packs emitted bit chunks into circular MSB-first int16 words.
  if (tid == 0u) {
    uint state = anchor;
    constexpr uint mask = (1u << K) - 1u;
    for (uint rev = 0u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint q = state >> K;
      tg_emitted[step] = ushort(state & mask);
      if (a.write_deq != 0u) tg_val[step] = float(tf_exl3q_value(ushort(state), a.codebook));
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> a.pred_pack_shift)];
      const uint u = (a.pred_pack_shift == 1u) ? uint((pb >> ((q & 1u) << 2)) & 0xFu) : uint(pb);
      state = q | (u << U_SHIFT);
    }
    const uint n_u32 = K * 8u;
    for (uint i = 0u; i < n_u32; ++i) tg_words32[i] = 0u;
    uint bit_pos = 0u;
    for (uint p = 0u; p < 256u; ++p) {
      const uint chunk = uint(tg_emitted[p]) & mask;
      for (uint b = 0u; b < K; ++b) {
        const uint bit = (chunk >> (K - 1u - b)) & 1u;
        tg_words32[bit_pos >> 5] |= bit << (31u - (bit_pos & 31u));
        bit_pos += 1u;
      }
    }
    const ulong out_base = ulong(trellis_idx) * ulong(K * 16u);
    for (uint i = 0u; i < n_u32; ++i) {
      const uint w32 = tg_words32[i];
      trellis_out[out_base + 2ul * i] = as_type<short>(ushort(w32 & 0xFFFFu));
      trellis_out[out_base + 2ul * i + 1ul] = as_type<short>(ushort(w32 >> 16));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.write_deq != 0u) {
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] = tg_val[tid];
  }
}

// Lossless SRAM-fused exact 65,536-state Viterbi entry points sized per width for max occupancy.
#define TF_EXL3Q_SRAM_KERNEL(NAME, COST_T, K_BITS, Q_SZ)                                                                \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                         \
      const device float* w_in [[buffer(0)]], device float* w_hat [[buffer(1)]],                                        \
      device short* trellis_out [[buffer(2)]], device uchar* pred_buf [[buffer(3)]],                                    \
      constant TfExl3qViterbiArgs& a [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],                           \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint tg [[threadgroup_position_in_grid]]) {                                                                       \
    threadgroup COST_T cost_a[Q_SZ];                                                                                    \
    threadgroup COST_T cost_b[Q_SZ];                                                                                    \
    threadgroup float tg_target[256];                                                                                   \
    threadgroup float tg_sg_min[16];                                                                                    \
    threadgroup float tg_val[256];                                                                                      \
    threadgroup uint tg_idx[256];                                                                                       \
    threadgroup ushort tg_emitted[256];                                                                                 \
    threadgroup uint tg_words32[64];                                                                                    \
    tf_exl3q_viterbi_sram_impl<COST_T, K_BITS>(w_in, w_hat, trellis_out, pred_buf, a, tid, lane, sg, tg,                \
        cost_a, cost_b, tg_target, tg_sg_min, tg_val, tg_idx, tg_emitted, tg_words32);                                  \
  }

TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k4, half,  4u, 4096)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k5, float, 5u, 2048)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k6, float, 6u, 1024)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k7, float, 7u, 512)
TF_EXL3Q_SRAM_KERNEL(tf_exl3q_viterbi_sram_k8, float, 8u, 256)
#undef TF_EXL3Q_SRAM_KERNEL

// Exact 4-state vectorized codebook evaluation (0-ULP identical to tf_exl3q_sram_val<Cb>).
template <uint Cb>
inline half4 tf_exl3q_sram_val4(uint base_x, uint4 e_mul4) {
  if (Cb == 2u) {
    const uint4 x = uint4(base_x) + e_mul4;
    const uint4 t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    const ushort4 h = ushort4((t + (t >> 16)) & 0xFFFFu);
    return fma(as_type<half4>(ushort4(0x6400u) | h),
               half4(as_type<half>(ushort(0x1EEEu))),
               half4(as_type<half>(ushort(0xC931u))));
  }
  uint4 x = uint4(base_x) + e_mul4;
  if (Cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half4 lo = as_type<half4>(ushort4(x & 0xFFFFu));
  const half4 hi = as_type<half4>(ushort4(x >> 16));
  return lo + hi;
}

inline float tf_exl3q_load_target(const device float* w_in, uint row_base, uint col_base, uint n, uint p) {
  const uint pl = p >> 3;
  const uint pj = p & 7u;
  const uint p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
  const uint p_col = (pl >> 2) + 8u * (pj >> 2);
  return w_in[ulong(row_base + p_row) * ulong(n) + ulong(col_base + p_col)];
}

// One exact 65,536-state K=2 (2.0 bpw) radix-4 in-place SRAM step (1024 threads, 32 KiB TG-SRAM, 4 half4 regs/thread).
template <uint Cb, bool RecordPred>
inline void tf_exl3q_sram_k2_step_cb(threadgroup half4* cost4, device uchar* pred_row, float target,
                                     bool recenter, uint tid, uint sg, uint lane) {
  const threadgroup half* cost = (const threadgroup half*)cost4;
  constexpr half kDead = half(64000.0h);
  constexpr half kMaxValid = half(60000.0h);
  constexpr uint kDeadPack = uint(0x7BC0u) << 2; // as_type<ushort>(half(64000.0h)) << 2
  const float abs_t = fabs(target);
  const bool has_ob = (abs_t > 4.5f);
  const half4 target_h4 = half4(half(target));
  constexpr uint Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);
  constexpr uint StrideU = 16384u * Mult;
  const uint4 e03 = uint4(0u, Mult, 2u * Mult, 3u * Mult);

  half lmin = kDead;
  half4 nxt[4];
  if (!has_ob) {
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
      const uint r = g * 1024u + tid;
      const uint r_mul = (r << 2) * Mult;
      const half bcs[4] = { cost[r], cost[4096u + r], cost[8192u + r], cost[12288u + r] };
      if (!RecordPred) {
        half4 best_c = half4(kDead);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
          const half bc = bcs[u];
          if (bc < half(63000.0h)) {
            const half4 d = tf_exl3q_sram_val4<Cb>(r_mul + u * StrideU, e03) - target_h4;
            best_c = fmin(best_c, fmin(fma(d, d, half4(bc)), half4(kMaxValid)));
          }
        }
        nxt[g] = best_c;
        if (recenter) lmin = fmin(lmin, fmin(fmin(best_c.x, best_c.y), fmin(best_c.z, best_c.w)));
      } else {
        uint4 best_p = uint4(kDeadPack);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
          const half bc = bcs[u];
          if (bc < half(63000.0h)) {
            const half4 d = tf_exl3q_sram_val4<Cb>(r_mul + u * StrideU, e03) - target_h4;
            const half4 c = fmin(fma(d, d, half4(bc)), half4(kMaxValid));
            best_p = min(best_p, (uint4(as_type<ushort4>(c)) << 2) | uint4(u));
          }
        }
        const half4 best_c = as_type<half4>(ushort4(best_p >> 2));
        nxt[g] = best_c;
        if (recenter) lmin = fmin(lmin, fmin(fmin(best_c.x, best_c.y), fmin(best_c.z, best_c.w)));
        const uint4 bu = best_p & 3u;
        pred_row[r] = uchar(bu.x | (bu.y << 2) | (bu.z << 4) | (bu.w << 6));
      }
    }
  } else {
    const float ob = (abs_t - 4.5f) * (abs_t - 4.5f);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
      const uint r = g * 1024u + tid;
      const uint r_mul = (r << 2) * Mult;
      const half bcs[4] = { cost[r], cost[4096u + r], cost[8192u + r], cost[12288u + r] };
      uint4 best_p = uint4(kDeadPack);
      #pragma unroll
      for (uint u = 0u; u < 4u; ++u) {
        const half bc = bcs[u];
        if (bc < half(63000.0h)) {
          const half4 v4 = tf_exl3q_sram_val4<Cb>(r_mul + u * StrideU, e03);
          const float4 df = float4(target) - float4(v4);
          const half4 c = half4(clamp(fma(df, df, float4(float(bc))) - float4(ob), float4(0.0f), float4(60000.0f)));
          best_p = min(best_p, (uint4(as_type<ushort4>(c)) << 2) | uint4(u));
        }
      }
      const half4 best_c = as_type<half4>(ushort4(best_p >> 2));
      nxt[g] = best_c;
      if (recenter) lmin = fmin(lmin, fmin(fmin(best_c.x, best_c.y), fmin(best_c.z, best_c.w)));
      if (RecordPred) {
        const uint4 bu = best_p & 3u;
        pred_row[r] = uchar(bu.x | (bu.y << 2) | (bu.z << 4) | (bu.w << 6));
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (recenter) {
    const float smin = simd_min(float(lmin));
    threadgroup half* cost_w = (threadgroup half*)cost4;
    if (lane == 0u) cost_w[sg] = half(smin);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmin_f = simd_min(float(cost_w[lane]));
    const half4 h_gmin = half4((gmin_f < 63000.0f) ? half(gmin_f) : half(0.0h));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
      const half4 v = nxt[g];
      cost4[g * 1024u + tid] = select(v, fmax(v - h_gmin, half4(0.0h)), v < half4(63000.0h));
    }
  } else {
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
      cost4[g * 1024u + tid] = nxt[g];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint Cb>
inline void tf_exl3q_viterbi_sram_k2_cb(const device float* w_in, device float* w_hat, device short* trellis_out,
                                        device uchar* pred_buf, constant TfExl3qViterbiArgs& a,
                                        threadgroup half4* cost4, uint tid, uint lane, uint sg, uint tg) {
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

  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);

  // Pass 1 warm-tail (64 steps = 8x full 16-bit trellis memory at K=2) over all 16,384 Q-states in 32 KiB TG-SRAM.
  #pragma unroll
  for (uint g = 0u; g < 4u; ++g) cost4[g * 1024u + tid] = half4(0.0h);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = 192u; p < 255u; ++p) {
    const float t = tf_exl3q_load_target(w_in, row_base, col_base, a.n, p);
    tf_exl3q_sram_k2_step_cb<Cb, false>(cost4, pred_tile, t, (p & 7u) == 7u || p == 254u, tid, sg, lane);
  }

  // Final Pass 1 step p = 255 -> deterministic argmin anchor across all 65,536 states.
  const float t255 = tf_exl3q_load_target(w_in, row_base, col_base, a.n, 255u);
  const float abs_t = fabs(t255);
  const bool has_ob = (abs_t > 4.5f);
  const float ob = has_ob ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
  const threadgroup half* cost_r = (const threadgroup half*)cost4;
  constexpr uint Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);
  constexpr uint StrideU = 16384u * Mult;
  const uint4 e03 = uint4(0u, Mult, 2u * Mult, 3u * Mult);

  float t_best = 1.0e30f;
  uint t_arg = 0u;
  #pragma unroll
  for (uint g = 0u; g < 4u; ++g) {
    const uint r = g * 1024u + tid;
    const uint r_mul = (r << 2) * Mult;
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
      const float bc = float(cost_r[(u << 12) | r]);
      if (bc < 63000.0f) {
        const uint base_s = (u << 14) | (r << 2);
        const half4 v4 = tf_exl3q_sram_val4<Cb>(r_mul + u * StrideU, e03);
        const float4 df = float4(t255) - float4(v4);
        const float4 c4 = clamp(fma(df, df, float4(bc)) - float4(ob), float4(0.0f), float4(60000.0f));
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
          const float cv = float(half(c4[c]));
          const uint s = base_s + c;
          if (cv < t_best || (cv == t_best && s < t_arg)) {
            t_best = cv;
            t_arg = s;
          }
        }
      }
    }
  }
  const float sg_b = simd_min(t_best);
  const uint sg_a = simd_min((t_best == sg_b) ? t_arg : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* tg_val = (threadgroup float*)cost4;
  threadgroup uint* tg_idx = (threadgroup uint*)(cost4 + 128);
  if (lane == 0u) {
    tg_val[sg] = sg_b;
    tg_idx[sg] = sg_a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ov = tg_val[lane];
  const uint oi = tg_idx[lane];
  const float gb = simd_min(ov);
  const uint anchor = simd_min((ov == gb) ? oi : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2 (tail-biting): pin s_init = anchor -> seed q_init and pred_tile[0], then run p = 0..254.
  const uint q_init = anchor & 0x3FFFu;
  const uint u_init = anchor >> 14;
  const uint r_init = q_init >> 2;
  const uint c_init = q_init & 3u;
  #pragma unroll
  for (uint g = 0u; g < 4u; ++g) {
    const uint r = g * 1024u + tid;
    if (r == r_init) {
      half4 iv = half4(64000.0h);
      iv[c_init] = half(0.0h);
      cost4[r] = iv;
      pred_tile[r] = uchar(u_init << (c_init << 1));
    } else {
      cost4[r] = half4(64000.0h);
      pred_tile[r] = uchar(0u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = 0u; p < 255u; ++p) {
    device uchar* pred_row = pred_tile + ulong(p + 1u) * ulong(q_stride_bytes);
    const float t = tf_exl3q_load_target(w_in, row_base, col_base, a.n, p);
    tf_exl3q_sram_k2_step_cb<Cb, true>(cost4, pred_row, t, (p & 7u) == 7u, tid, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Thread 0 traces back from anchor and packs emitted 2-bit chunks into circular MSB-first int16 words.
  threadgroup ushort* tg_emitted = (threadgroup ushort*)(cost4 + 128);
  threadgroup uint* tg_words32 = (threadgroup uint*)(cost4 + 192);
  if (tid == 0u) {
    uint state = anchor;
    for (uint rev = 0u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint q = state >> 2;
      tg_emitted[step] = ushort(state & 3u);
      if (a.write_deq != 0u) tg_val[step] = float(tf_exl3q_sram_val<Cb>(ushort(state)));
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (q >> 2)];
      const uint u = uint((pb >> ((q & 3u) << 1)) & 3u);
      state = q | (u << 14);
    }
    for (uint i = 0u; i < 16u; ++i) tg_words32[i] = 0u;
    uint bit_pos = 0u;
    for (uint p = 0u; p < 256u; ++p) {
      const uint chunk = uint(tg_emitted[p]) & 3u;
      tg_words32[bit_pos >> 5] |= ((chunk >> 1) & 1u) << (31u - (bit_pos & 31u));
      bit_pos += 1u;
      tg_words32[bit_pos >> 5] |= (chunk & 1u) << (31u - (bit_pos & 31u));
      bit_pos += 1u;
    }
    const ulong out_base = ulong(trellis_idx) * 32ul;
    for (uint i = 0u; i < 16u; ++i) {
      const uint w32 = tg_words32[i];
      trellis_out[out_base + 2ul * i] = as_type<short>(ushort(w32 & 0xFFFFu));
      trellis_out[out_base + 2ul * i + 1ul] = as_type<short>(ushort(w32 >> 16));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.write_deq != 0u && tid < 256u) {
    const uint pl = tid >> 3;
    const uint pj = tid & 7u;
    const uint p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
    const uint p_col = (pl >> 2) + 8u * (pj >> 2);
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] = tg_val[tid];
  }
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_exl3q_viterbi_sram_k2(
    const device float* w_in [[buffer(0)]], device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]], device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qViterbiArgs& a [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  if (tg >= a.batch_tiles) return;
  threadgroup half4 cost4[4096];
  if (a.codebook == 2u) tf_exl3q_viterbi_sram_k2_cb<2u>(w_in, w_hat, trellis_out, pred_buf, a, cost4, tid, lane, sg, tg);
  else if (a.codebook == 1u) tf_exl3q_viterbi_sram_k2_cb<1u>(w_in, w_hat, trellis_out, pred_buf, a, cost4, tid, lane, sg, tg);
  else tf_exl3q_viterbi_sram_k2_cb<0u>(w_in, w_hat, trellis_out, pred_buf, a, cost4, tid, lane, sg, tg);
}
