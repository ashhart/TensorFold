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
