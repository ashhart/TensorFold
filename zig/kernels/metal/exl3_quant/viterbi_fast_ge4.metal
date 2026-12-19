// Specialized 12-bit SRAM DDFSE Viterbi kernels for k >= 4 using L1-tiled half4 LUTs and branchless packed argmin.

// Single-buffered bank-swizzled DP step for k >= 4 with adaptive threadgroup size (256/512/1024 threads).
template <uint TgThreads, bool RecordPred, uint FixedK>
inline void tf_exl3q_fast_dp_step_ge4(threadgroup half* tg_cost,
                                      threadgroup float* tg_sg_min,
                                      device uchar* pred_row,
                                      const device half4* lut_cb,
                                      float target,
                                      float sqrt_w,
                                      thread float& prev_min,
                                      uint k_dyn,
                                      uint pred_pack_shift,
                                      uint sg,
                                      uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 4096u / TgThreads;
  const uint k = (FixedK != 0u) ? FixedK : k_dyn;
  const float abs_t = fabs(target);
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w) : 0.0f;
  const half h_prev = half(fmin(prev_min, 60000.0f));
  const half h_ob = half(fmin(ob, 60000.0f));
  const float ct = clamp(target, -120.0f, 120.0f);
  const half4 h_neg_sw4 = half4(half(-sqrt_w));
  const half4 h_sw_t4 = half4(half(ct * sqrt_w));

  half out_c[GCount];
  half local_min = half(INFINITY);

  if (k == 4u) {
    const uint r = lane & 15u;
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint s12 = s_base + lane;
      const uint q = s12 >> 4;
      const half raw_pc = tg_cost[tf_exl3q_cost_idx(q | (r << 8))];
      const half my_pc = (raw_pc < half(INFINITY)) ? fmax(raw_pc - h_prev, half(0.0h)) : half(INFINITY);
      const device half4* lut_blk = lut_cb + ((s12 >> 8) << 10) + (s12 & 255u);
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
        const uint best_u = r ^ (best_xy & 0xFu);
        const uint p2 = (best_u & 0xFu) | ((simd_shuffle_down(best_u, 1u) & 0xFu) << 4);
        const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 8);
        const uint p8 = p4 | (simd_shuffle_down(p4, 4u) << 16);
        const uint q1 = simd_shuffle_down(p8, 8u);
        const uint q2 = simd_shuffle_down(p8, 16u);
        const uint q3 = simd_shuffle_down(p8, 24u);
        if (lane == 0u) {
          ((device uint4*)pred_row)[s_base >> 5] = uint4(p8, q1, q2, q3);
        }
      }
      const half h_stored = (best_total < half(INFINITY))
                                ? fmin(fmax(best_total - h_ob, half(0.0h)), half(60000.0h))
                                : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  } else {
    const uint q_count = 1u << (12u - k);
    const uint branch = 1u << k;
    const uint h_lane = lane & 15u;
    for (uint g = 0u; g < GCount; ++g) {
      const uint s_base = g * TgThreads + (sg << 5);
      const uint s12 = s_base + lane;
      const uint q = s12 >> k;
      half my_ph = half(INFINITY);
      uint my_hu = h_lane;
      if (k == 5u) {
        const half c0 = tg_cost[tf_exl3q_cost_idx(q + lane * 128u)];
        const half c1 = simd_shuffle_down(c0, 16u);
        const bool take1 = (c1 < c0);
        const half best_c = take1 ? c1 : c0;
        my_hu = take1 ? (lane + 16u) : lane;
        my_ph = (best_c < half(INFINITY)) ? fmax(best_c - h_prev, half(0.0h)) : half(INFINITY);
      } else if (lane < 16u) {
        for (uint u = h_lane; u < branch; u += 16u) {
          const half c = tg_cost[tf_exl3q_cost_idx(q + u * q_count)];
          if (c < my_ph) {
            my_ph = c;
            my_hu = u;
          }
        }
        my_ph = (my_ph < half(INFINITY)) ? fmax(my_ph - h_prev, half(0.0h)) : half(INFINITY);
      }
      const device half4* lut_blk = lut_cb + ((s12 >> 8) << 10) + (s12 & 255u);
      half best_total;
      if (!RecordPred) {
        half4 best4 = half4(INFINITY);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const half4 pc4 = half4(simd_shuffle(my_ph, ushort(4u * j + 0u)),
                                  simd_shuffle(my_ph, ushort(4u * j + 1u)),
                                  simd_shuffle(my_ph, ushort(4u * j + 2u)),
                                  simd_shuffle(my_ph, ushort(4u * j + 3u)));
          const half4 diff4 = fma(lut_blk[j << 8], h_neg_sw4, h_sw_t4);
          best4 = fmin(best4, fma(diff4, diff4, pc4));
        }
        const half2 m2 = fmin(best4.xy, best4.zw);
        best_total = fmin(m2.x, m2.y);
      } else {
        uint b0 = 0x7C000u, b1 = 0x7C000u, b2 = 0x7C000u, b3 = 0x7C000u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          const half4 pc4 = half4(simd_shuffle(my_ph, ushort(4u * j + 0u)),
                                  simd_shuffle(my_ph, ushort(4u * j + 1u)),
                                  simd_shuffle(my_ph, ushort(4u * j + 2u)),
                                  simd_shuffle(my_ph, ushort(4u * j + 3u)));
          const half4 diff4 = fma(lut_blk[j << 8], h_neg_sw4, h_sw_t4);
          const ushort4 u4 = as_type<ushort4>(fma(diff4, diff4, pc4));
          b0 = min(b0, (uint(u4.x) << 4) | (4u * j + 0u));
          b1 = min(b1, (uint(u4.y) << 4) | (4u * j + 1u));
          b2 = min(b2, (uint(u4.z) << 4) | (4u * j + 2u));
          b3 = min(b3, (uint(u4.w) << 4) | (4u * j + 3u));
        }
        const uint best_xy = min(min(b0, b1), min(b2, b3));
        best_total = as_type<half>(ushort(best_xy >> 4));
        const uint best_u = simd_shuffle(my_hu, ushort(best_xy & 0xFu));
        if (k == 5u) {
          const uint p2 = (best_u & 0xFFu) | ((simd_shuffle_down(best_u, 1u) & 0xFFu) << 8);
          const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 16);
          if ((lane & 3u) == 0u) {
            ((device uint*)pred_row)[(s_base + lane) >> 2] = p4;
          }
        } else {
          tf_exl3q_fast_store_pred(pred_row, s_base, lane, best_u, pred_pack_shift);
        }
      }
      const half h_stored = (best_total < half(INFINITY))
                                ? fmin(fmax(best_total - h_ob, half(0.0h)), half(60000.0h))
                                : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  }

  const float smin = simd_min(float(local_min));
  if (lane == 0u) tg_sg_min[sg] = smin;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = 0u; g < GCount; ++g) {
    const uint s12 = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_cost_idx(s12)] = out_c[g];
  }
  const float step_min = simd_min((lane < SgCount) ? tg_sg_min[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct TfExl3qFastGe4Shared {
  union {
    half tg_cost[4112];
    struct {
      ushort tg_emitted[256];
      uint tg_words32[64];
    } pk;
  } u;
  float tg_target[256];
  float tg_row_sw[16];
  float tg_sg_min[32];
  uint tg_sg_arg[32];
};

// Templated 12-bit SRAM DDFSE Viterbi for k >= 4 (9,568 B SRAM, 3 TGs/core, 2 barriers/step, 32-step Pass 1 warmup).
template <uint TgThreads, uint FixedK>
inline void tf_exl3q_viterbi_ge4_impl(
    const device float* w_in,
    device float* w_hat,
    device short* trellis_out,
    device uchar* pred_buf,
    constant TfExl3qFastViterbiArgs& a,
    const device half4* lut_fast,
    const device float* row_weights,
    threadgroup TfExl3qFastGe4Shared& sh,
    uint tid,
    uint lane,
    uint sg,
    uint tg) {
  if (tg >= a.batch_tiles) return;
  constexpr uint SgCount = TgThreads / 32u;

  threadgroup half* tg_cost = sh.u.tg_cost;
  threadgroup float* tg_target = sh.tg_target;
  threadgroup float* tg_row_sw = sh.tg_row_sw;
  threadgroup float* tg_sg_min = sh.tg_sg_min;
  threadgroup uint* tg_sg_arg = sh.tg_sg_arg;
  threadgroup ushort* tg_emitted = sh.u.pk.tg_emitted;
  threadgroup uint* tg_words32 = sh.u.pk.tg_words32;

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
  }
  if (tid < 16u) {
    tg_row_sw[tid] = (a.flags & 1u) ? sqrt(clamp(row_weights[row_base + tid], 0.25f, 4.0f)) : 1.0f;
  }

  const uint k = (FixedK != 0u) ? FixedK : (a.halves >> 1);
  const uint cb = a.codebook;
  const uint pshift = (FixedK == 4u) ? 1u : ((FixedK >= 5u) ? 0u : a.pred_pack_shift);
  const uint q_stride_bytes = a.q_stride >> pshift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);
  const device half4* lut_cb = lut_fast + ulong(cb) * 32768ul + ((k == 4u) ? 0ul : 16384ul);

  for (uint s12 = tid; s12 < 4096u; s12 += TgThreads) {
    tg_cost[tf_exl3q_cost_idx(s12)] = half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float prev_min = 0.0f;
  // Pass 1 two-sided circular seam warmup: 16 pre (p=240..255) + 16 post (p=0..15) with traceback to seam at p=255.
  for (uint p = 240u; p < 256u; ++p) {
    const uint pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    tf_exl3q_fast_dp_step_ge4<TgThreads, false, FixedK>(
        tg_cost, tg_sg_min, pred_tile, lut_cb, tg_target[p], tg_row_sw[pr], prev_min, k, pshift, sg, lane);
  }
  for (uint p = 0u; p < 16u; ++p) {
    const uint pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    tf_exl3q_fast_dp_step_ge4<TgThreads, true, FixedK>(
        tg_cost, tg_sg_min, pred_row, lut_cb, tg_target[p], tg_row_sw[pr], prev_min, k, pshift, sg, lane);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  half t_best = half(INFINITY);
  uint t_arg = 0u;
  for (uint s12 = tid; s12 < 4096u; s12 += TgThreads) {
    const half c = tg_cost[tf_exl3q_cost_idx(s12)];
    if (c < t_best) {
      t_best = c;
      t_arg = s12;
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
  const uint s12_end = simd_min((l_ov == g_best) ? l_oi : 0xFFFFFFFFu);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint s12 = s12_end;
    for (int step = 15; step >= 0; --step) {
      const uint q = s12 >> k;
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (s12 >> pshift)];
      const uint u = (pshift == 1u) ? uint((pb >> ((s12 & 1u) << 2)) & 0xFu) : uint(pb);
      s12 = (q | (u << (12u - k))) & 0xFFFu;
    }
    tg_sg_arg[0] = s12;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint anchor12 = tg_sg_arg[0];

  for (uint s12 = tid; s12 < 4096u; s12 += TgThreads) {
    tg_cost[tf_exl3q_cost_idx(s12)] = (s12 == anchor12) ? half(0.0h) : half(INFINITY);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prev_min = 0.0f;
  for (uint p = 0u; p < 255u; ++p) {
    const uint pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    tf_exl3q_fast_dp_step_ge4<TgThreads, true, FixedK>(
        tg_cost, tg_sg_min, pred_row, lut_cb, tg_target[p], tg_row_sw[pr], prev_min, k, pshift, sg, lane);
  }

  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint s12 = anchor12;
    {
      const uint q = s12 >> k;
      const uint q_count = 1u << (12u - k);
      const uint branch = 1u << k;
      float best_any_c = INFINITY;
      uint best_any_u = 0u;
      for (uint u = 0u; u < branch; ++u) {
        const uint bp = q + u * q_count;
        const float pc = float(tg_cost[tf_exl3q_cost_idx(bp)]);
        if (pc >= INFINITY) continue;
        const uint nh4 = u & 0xFu;
        const uint s16 = (nh4 << 12) | s12;
        const float diff = (tg_target[255] - float(tf_exl3q_fast_value(ushort(s16), cb))) * tg_row_sw[15];
        const float total = fma(diff, diff, pc - prev_min);
        if (total < best_any_c) {
          best_any_c = total;
          best_any_u = u;
        }
      }
      tg_emitted[255] = ushort(s12 & ((1u << k) - 1u));
      s12 = (q | (best_any_u << (12u - k))) & 0xFFFu;
    }
    const uint mask = (1u << k) - 1u;
    for (uint rev = 1u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint q = s12 >> k;
      tg_emitted[step] = ushort(s12 & mask);
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (s12 >> pshift)];
      const uint u = (pshift == 1u) ? uint((pb >> ((s12 & 1u) << 2)) & 0xFu) : uint(pb);
      s12 = (q | (u << (12u - k))) & 0xFFFu;
    }

    if (FixedK != 4u && FixedK != 5u) {
      const uint n_u32 = a.halves * 4u;
      for (uint i = 0u; i < n_u32; ++i) tg_words32[i] = 0u;
      uint bit_pos = 0u;
      for (uint p = 0u; p < 256u; ++p) {
        const uint chunk = uint(tg_emitted[p]) & mask;
        for (uint b = 0u; b < k; ++b) {
          const uint bit = (chunk >> (k - 1u - b)) & 1u;
          const uint wi = bit_pos >> 5;
          const uint shift = 31u - (bit_pos & 31u);
          tg_words32[wi] |= bit << shift;
          bit_pos += 1u;
        }
      }
      const ulong out_base = ulong(trellis_idx) * ulong(a.halves * 8u);
      for (uint i = 0u; i < n_u32; ++i) {
        const uint w32 = tg_words32[i];
        trellis_out[out_base + 2ul * i] = as_type<short>(ushort(w32 & 0xFFFFu));
        trellis_out[out_base + 2ul * i + 1ul] = as_type<short>(ushort(w32 >> 16));
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (FixedK == 4u) {
    if (tid < 32u) {
      const uint base = tid << 3;
      const uint w32 = (uint(tg_emitted[base + 0u]) << 28) | (uint(tg_emitted[base + 1u]) << 24) |
                       (uint(tg_emitted[base + 2u]) << 20) | (uint(tg_emitted[base + 3u]) << 16) |
                       (uint(tg_emitted[base + 4u]) << 12) | (uint(tg_emitted[base + 5u]) << 8) |
                       (uint(tg_emitted[base + 6u]) << 4) | uint(tg_emitted[base + 7u]);
      tg_words32[tid] = w32;
      const ulong out_base = ulong(trellis_idx) * 64ul;
      trellis_out[out_base + 2ul * tid] = as_type<short>(ushort(w32 & 0xFFFFu));
      trellis_out[out_base + 2ul * tid + 1ul] = as_type<short>(ushort(w32 >> 16));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (FixedK == 5u) {
    if (tid < 40u) {
      const uint w_start = tid << 5;
      const uint w_end = w_start + 32u;
      const uint p_first = w_start / 5u;
      const uint p_last = min(255u, (w_end - 1u) / 5u);
      uint w32 = 0u;
      for (uint p = p_first; p <= p_last; ++p) {
        const uint p_start = p * 5u;
        const uint p_end = p_start + 5u;
        const uint chunk = uint(tg_emitted[p]) & 31u;
        if (p_start >= w_start) {
          w32 |= (p_end <= w_end) ? (chunk << (w_end - p_end)) : (chunk >> (p_end - w_end));
        } else {
          const uint keep = p_end - w_start;
          w32 |= (chunk & ((1u << keep) - 1u)) << (32u - keep);
        }
      }
      tg_words32[tid] = w32;
      const ulong out_base = ulong(trellis_idx) * 80ul;
      trellis_out[out_base + 2ul * tid] = as_type<short>(ushort(w32 & 0xFFFFu));
      trellis_out[out_base + 2ul * tid + 1ul] = as_type<short>(ushort(w32 >> 16));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (a.write_deq != 0u && tid < 256u) {
    const uint ring = 128u * a.halves;
    const uint end = ((tid + 1u) * a.halves) >> 1;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start >> 5;
    const uint off = start & 31u;
    const uint lo = tg_words32[wi];
    ushort s16;
    if (off <= 16u) {
      s16 = ushort(lo >> (16u - off));
    } else {
      const uint hi = tg_words32[(wi + 1u) % (a.halves * 4u)];
      s16 = ushort((lo << (off - 16u)) | (hi >> (48u - off)));
    }
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] =
        float(tf_exl3q_fast_value(s16, cb));
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles_fast_ge4(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    const device half4* lut_fast [[buffer(5)]],
    const device float* row_weights [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<256u, 0u>(w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, sh, tid, lane, sg, tg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles_fast_k4_256(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    const device half4* lut_fast [[buffer(5)]],
    const device float* row_weights [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<256u, 4u>(w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, sh, tid, lane, sg, tg);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_exl3q_viterbi_tiles_fast_k4_512(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    const device half4* lut_fast [[buffer(5)]],
    const device float* row_weights [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<512u, 4u>(w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, sh, tid, lane, sg, tg);
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_exl3q_viterbi_tiles_fast_k4_1024(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    const device half4* lut_fast [[buffer(5)]],
    const device float* row_weights [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<1024u, 4u>(w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, sh, tid, lane, sg, tg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles_fast_k5_256(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    const device half4* lut_fast [[buffer(5)]],
    const device float* row_weights [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<256u, 5u>(w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, sh, tid, lane, sg, tg);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_exl3q_viterbi_tiles_fast_k5_512(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    const device half4* lut_fast [[buffer(5)]],
    const device float* row_weights [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<512u, 5u>(w_in, w_hat, trellis_out, pred_buf, a, lut_fast, row_weights, sh, tid, lane, sg, tg);
}
