// 1-barrier 32-bit uint Bitonic Island Beam-Viterbi (M=1024, 16-bit full states, 2.0-5.0 bpw, all codebooks).

template <uint Cb>
inline half4 tf_exl3q_beam_val4(uint base_x, uint4 e_mul4) {
  if (Cb == 2u) {
    const uint4 x = uint4(base_x) + e_mul4;
    const uint4 t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    const ushort4 h = ushort4(t + (t >> 16));
    return fma(as_type<half4>(ushort4(0x6400u) | h),
               half4(as_type<half>(ushort(0x1EEEu))),
               half4(as_type<half>(ushort(0xC931u))));
  }
  uint4 x = uint4(base_x) + e_mul4;
  if (Cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return as_type<half4>(ushort4(x)) + as_type<half4>(ushort4(x >> 16));
}

template <uint Cb>
inline half4 tf_exl3q_beam_diff4(uint base_x, uint4 e_mul4, half4 h_scale4, half4 h_off4) {
  if (Cb == 2u) {
    const uint4 x = uint4(base_x) + e_mul4;
    const uint4 t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    const ushort4 h = ushort4(t + (t >> 16));
    return fma(as_type<half4>(ushort4(0x6400u) | h), h_scale4, h_off4);
  }
  uint4 x = uint4(base_x) + e_mul4;
  if (Cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half4 lo = as_type<half4>(ushort4(x));
  const half4 hi = as_type<half4>(ushort4(x >> 16));
  return fma(lo + hi, h_scale4, h_off4);
}

template <uint Cb>
inline half4 tf_exl3q_beam_cost4_ob(uint base_x, uint4 e_mul4, half pc, float target, float sqrt_w, float ob) {
  if (pc >= half(INFINITY)) return half4(INFINITY);
  const float4 v = float4(tf_exl3q_beam_val4<Cb>(base_x, e_mul4));
  const float4 d = fma(v, float4(sqrt_w), float4(-target * sqrt_w));
  const float4 c = fma(d, d, float4(float(pc))) - float4(ob);
  return half4(fmin(fmax(c, float4(0.0f)), float4(60000.0f)));
}

inline uint tf_exl3q_beam_pack32(half cost, uint meta) {
  return (uint(as_type<ushort>(cost)) << 16) | (meta & 0xFFFFu);
}

inline void tf_exl3q_beam_cswap32(thread uint& a, thread uint& b) {
  const uint lo = min(a, b);
  const uint hi = max(a, b);
  a = lo;
  b = hi;
}

inline void tf_exl3q_beam_sort4(thread uint& a0, thread uint& a1, thread uint& a2, thread uint& a3) {
  tf_exl3q_beam_cswap32(a0, a1);
  tf_exl3q_beam_cswap32(a2, a3);
  tf_exl3q_beam_cswap32(a0, a2);
  tf_exl3q_beam_cswap32(a1, a3);
  tf_exl3q_beam_cswap32(a1, a2);
}

inline void tf_exl3q_beam_merge4(thread uint& a0, thread uint& a1, thread uint& a2, thread uint& a3,
                                 uint b0, uint b1, uint b2, uint b3) {
  a0 = min(a0, b3);
  a1 = min(a1, b2);
  a2 = min(a2, b1);
  a3 = min(a3, b0);
  tf_exl3q_beam_cswap32(a0, a2);
  tf_exl3q_beam_cswap32(a1, a3);
  tf_exl3q_beam_cswap32(a0, a1);
  tf_exl3q_beam_cswap32(a2, a3);
}

inline void tf_exl3q_beam_group4_top8(uint a0, uint a1, uint a2, uint a3,
                                      uint lane, thread uint& r0, thread uint& r1) {
  const bool hi_half = (lane & 1u) != 0u;
  const uint p0 = simd_shuffle_xor(a3, ushort(1u));
  const uint p1 = simd_shuffle_xor(a2, ushort(1u));
  const uint p2 = simd_shuffle_xor(a1, ushort(1u));
  const uint p3 = simd_shuffle_xor(a0, ushort(1u));
  uint m0 = hi_half ? max(a0, p0) : min(a0, p0);
  uint m1 = hi_half ? max(a1, p1) : min(a1, p1);
  uint m2 = hi_half ? max(a2, p2) : min(a2, p2);
  uint m3 = hi_half ? max(a3, p3) : min(a3, p3);
  tf_exl3q_beam_cswap32(m0, m2);
  tf_exl3q_beam_cswap32(m1, m3);
  tf_exl3q_beam_cswap32(m0, m1);
  tf_exl3q_beam_cswap32(m2, m3);
  r0 = min(m0, simd_shuffle_xor(m3, ushort(3u)));
  r1 = min(m1, simd_shuffle_xor(m2, ushort(3u)));
}

// 10,848 B total for TgThreads=256 (<= 10,922 B -> 3 TGs/core): aliases beam_at[buf_out] for dedup and stages pred_row.
template <uint TgThreads>
struct alignas(16) TfExl3qBeam1024Shared {
  enum : uint { SgCount = TgThreads / 32u };
  union {
    struct {
      uint beam_cs[2][1024];
    } dp;
    struct {
      atomic_uint beam_at[2][1024];
    } at;
    struct {
      ushort tg_emitted[256];
      uint tg_words32[64];
    } pk;
  } u;
  ushort tg_pred_stage[1024];
  half tg_target[256];
  half tg_row_sw[16];
  float tg_sg_min[SgCount];
  uint tg_sg_arg[SgCount];
};

template <uint K, uint MetaShift, uint Cb, bool TailStep>
inline void tf_exl3q_beam_expand_top4(uint pidx, uint cur_n, uint cs_word, half h_prev,
                                      bool has_ob, float target, float sqrt_w, float ob,
                                      uint fixed_mask, uint fixed_val,
                                      half4 h_scale4, half4 h_off4,
                                      thread uint& o0, thread uint& o1, thread uint& o2, thread uint& o3) {
  constexpr uint Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);
  constexpr uint Chunks = 1u << (K - 2u);
  const half raw_c = (pidx < cur_n) ? as_type<half>(ushort(cs_word >> 16)) : half(INFINITY);
  const half pc = (raw_c < half(INFINITY)) ? fmax(raw_c - h_prev, half(0.0h)) : half(INFINITY);
  const ushort base_s = ushort((cs_word & 0xFFFFu) << K);
  const uint base_x = uint(base_s) * Mult;
  const uint p_hi = pidx << MetaShift;
  const uint4 e03 = uint4(0u, Mult, 2u * Mult, 3u * Mult);

  half4 t0;
  if (!has_ob) {
    const half4 d0 = tf_exl3q_beam_diff4<Cb>(base_x, e03, h_scale4, h_off4);
    t0 = fma(d0, d0, half4(pc));
  } else {
    t0 = tf_exl3q_beam_cost4_ob<Cb>(base_x, e03, pc, target, sqrt_w, ob);
  }
  if (TailStep) {
    o0 = tf_exl3q_beam_pack32(((0u & fixed_mask) == fixed_val) ? t0.x : half(INFINITY), p_hi | 0u);
    o1 = tf_exl3q_beam_pack32(((1u & fixed_mask) == fixed_val) ? t0.y : half(INFINITY), p_hi | 1u);
    o2 = tf_exl3q_beam_pack32(((2u & fixed_mask) == fixed_val) ? t0.z : half(INFINITY), p_hi | 2u);
    o3 = tf_exl3q_beam_pack32(((3u & fixed_mask) == fixed_val) ? t0.w : half(INFINITY), p_hi | 3u);
  } else {
    o0 = tf_exl3q_beam_pack32(t0.x, p_hi | 0u);
    o1 = tf_exl3q_beam_pack32(t0.y, p_hi | 1u);
    o2 = tf_exl3q_beam_pack32(t0.z, p_hi | 2u);
    o3 = tf_exl3q_beam_pack32(t0.w, p_hi | 3u);
  }
  tf_exl3q_beam_sort4(o0, o1, o2, o3);

  #pragma unroll
  for (uint ch = 1u; ch < Chunks; ++ch) {
    const uint eb = ch * 4u;
    half4 tc;
    if (!has_ob) {
      const half4 dc = tf_exl3q_beam_diff4<Cb>(base_x + eb * Mult, e03, h_scale4, h_off4);
      tc = fma(dc, dc, half4(pc));
    } else {
      tc = tf_exl3q_beam_cost4_ob<Cb>(base_x + eb * Mult, e03, pc, target, sqrt_w, ob);
    }
    uint b0, b1, b2, b3;
    if (TailStep) {
      b0 = tf_exl3q_beam_pack32((((eb + 0u) & fixed_mask) == fixed_val) ? tc.x : half(INFINITY), p_hi | (eb + 0u));
      b1 = tf_exl3q_beam_pack32((((eb + 1u) & fixed_mask) == fixed_val) ? tc.y : half(INFINITY), p_hi | (eb + 1u));
      b2 = tf_exl3q_beam_pack32((((eb + 2u) & fixed_mask) == fixed_val) ? tc.z : half(INFINITY), p_hi | (eb + 2u));
      b3 = tf_exl3q_beam_pack32((((eb + 3u) & fixed_mask) == fixed_val) ? tc.w : half(INFINITY), p_hi | (eb + 3u));
    } else {
      b0 = tf_exl3q_beam_pack32(tc.x, p_hi | (eb + 0u));
      b1 = tf_exl3q_beam_pack32(tc.y, p_hi | (eb + 1u));
      b2 = tf_exl3q_beam_pack32(tc.z, p_hi | (eb + 2u));
      b3 = tf_exl3q_beam_pack32(tc.w, p_hi | (eb + 3u));
    }
    tf_exl3q_beam_sort4(b0, b1, b2, b3);
    tf_exl3q_beam_merge4(o0, o1, o2, o3, b0, b1, b2, b3);
  }
}

template <uint TgThreads, uint K, uint MetaShift, uint Cb, bool RecordPred, bool TailStep>
inline void tf_exl3q_beam1024_step(
    threadgroup TfExl3qBeam1024Shared<TgThreads>& sh,
    uint buf_in, uint buf_out,
    device ushort* pred_row,
    half target_h,
    half sqrt_w_h,
    uint fixed_mask, uint fixed_val,
    uint cur_n, thread uint& next_n,
    thread float& prev_min,
    uint step_p, uint tid, uint sg, uint lane) {
  constexpr uint M = 1024u;
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint PerThread = M / TgThreads;
  constexpr uint Branch = 1u << K;
  constexpr uint SgStride = M / SgCount;
  constexpr uint EMask = (1u << MetaShift) - 1u;
  constexpr uint Mult = (Cb == 2u) ? 0x83DCD12Du : ((Cb == 1u) ? 0xCBAC1FEDu : 89226354u);

  const float target = float(target_h);
  const float sqrt_w = float(sqrt_w_h);
  const float abs_t = fabs(target);
  const bool has_ob = (abs_t > 4.5f);
  const float ob = has_ob ? ((abs_t - 4.5f) * (abs_t - 4.5f) * sqrt_w * sqrt_w) : 0.0f;
  const half h_prev = half(fmin(prev_min, 60000.0f));
  const half4 h_scale4 = (Cb == 2u) ? half4(half(float(as_type<half>(ushort(0x1EEEu))) * sqrt_w))
                                    : half4(half(sqrt_w));
  const half4 h_off4 = (Cb == 2u) ? half4(half((float(as_type<half>(ushort(0xC931u))) - target) * sqrt_w))
                                  : half4(half(-target * sqrt_w));

  if (!TailStep && cur_n * Branch <= M) {
    half lmin = half(INFINITY);
    const uint4 e03 = uint4(0u, Mult, 2u * Mult, 3u * Mult);
    for (uint i = 0u; i < PerThread; ++i) {
      const uint pidx = i * TgThreads + tid;
      if (pidx < cur_n) {
        const uint cs = sh.u.dp.beam_cs[buf_in][pidx];
        const half raw_c = as_type<half>(ushort(cs >> 16));
        const half pc = (raw_c < half(INFINITY)) ? fmax(raw_c - h_prev, half(0.0h)) : half(INFINITY);
        const ushort base_s = ushort((cs & 0xFFFFu) << K);
        const uint base_x = uint(base_s) * Mult;
        constexpr uint Chunks = 1u << (K - 2u);
        #pragma unroll
        for (uint ch = 0u; ch < Chunks; ++ch) {
          const uint eb = ch * 4u;
          half4 tc;
          if (!has_ob) {
            const half4 dc = tf_exl3q_beam_diff4<Cb>(base_x + eb * Mult, e03, h_scale4, h_off4);
            tc = (pc < half(INFINITY)) ? fmin(fma(dc, dc, half4(pc)), half4(60000.0h)) : half4(INFINITY);
          } else {
            tc = tf_exl3q_beam_cost4_ob<Cb>(base_x + eb * Mult, e03, pc, target, sqrt_w, ob);
          }
          #pragma unroll
          for (uint e = 0u; e < 4u; ++e) {
            const uint ee = eb + e;
            const uint sl = pidx * Branch + ee;
            lmin = fmin(lmin, tc[e]);
            sh.u.dp.beam_cs[buf_out][sl] = (uint(as_type<ushort>(tc[e])) << 16) | uint(base_s | ushort(ee));
            if (RecordPred) pred_row[sl] = ushort((pidx << MetaShift) | ee);
          }
        }
      }
    }
    const float smin = simd_min(float(lmin));
    if (lane == 0u) sh.tg_sg_min[sg] = smin;
    next_n = cur_n * Branch;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmin = simd_min((lane < SgCount) ? sh.tg_sg_min[lane] : INFINITY);
    prev_min = isfinite(gmin) ? gmin : 0.0f;
    return;
  }

  // Deterministic zero-false-drop 1024-bucket dedup every 2nd step aliased onto unused beam_cs[buf_out].
  if (cur_n == M && (step_p & 1u) == 0u) {
    for (uint i = tid; i < 1024u; i += TgThreads) {
      atomic_store_explicit(&sh.u.at.beam_at[buf_out][i], 0xFFFFFFFFu, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h_salt = step_p * 0x9E3779B9u;
    for (uint i = tid; i < M; i += TgThreads) {
      const uint val = sh.u.dp.beam_cs[buf_in][i];
      const uint c16 = val >> 16;
      if (c16 < 0x7C00u) {
        const uint h = ((((val & 0xFFFFu) * 40503u) ^ h_salt) >> 22) & 1023u;
        atomic_fetch_min_explicit(&sh.u.at.beam_at[buf_out][h], (c16 << 16) | i, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < M; i += TgThreads) {
      const uint val = sh.u.dp.beam_cs[buf_in][i];
      if ((val >> 16) < 0x7C00u) {
        const uint st = val & 0xFFFFu;
        const uint h = (((st * 40503u) ^ h_salt) >> 22) & 1023u;
        const uint win = atomic_load_explicit(&sh.u.at.beam_at[buf_out][h], memory_order_relaxed);
        const uint win_i = win & 0x3FFu;
        if (i != win_i && (sh.u.dp.beam_cs[buf_in][win_i] & 0xFFFFu) == st) {
          sh.u.dp.beam_cs[buf_in][i] = 0x7C000000u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  half lmin = half(INFINITY);
  const uint rot = step_p & (SgCount - 1u);
  const uint dst_lane_base = ((lane / SgCount) + (sg * (32u / SgCount))) & 31u;

  #pragma unroll
  for (uint sub = 0u; sub < (PerThread >> 1); ++sub) {
    const uint p0 = sg * SgStride + (sub * 64u) + lane;
    const uint p1 = p0 + 32u;
    uint a0, a1, a2, a3, b0, b1, b2, b3;
    tf_exl3q_beam_expand_top4<K, MetaShift, Cb, TailStep>(
        p0, cur_n, sh.u.dp.beam_cs[buf_in][p0], h_prev, has_ob, target, sqrt_w, ob,
        fixed_mask, fixed_val, h_scale4, h_off4, a0, a1, a2, a3);
    tf_exl3q_beam_expand_top4<K, MetaShift, Cb, TailStep>(
        p1, cur_n, sh.u.dp.beam_cs[buf_in][p1], h_prev, has_ob, target, sqrt_w, ob,
        fixed_mask, fixed_val, h_scale4, h_off4, b0, b1, b2, b3);
    tf_exl3q_beam_merge4(a0, a1, a2, a3, b0, b1, b2, b3);

    uint r0, r1;
    tf_exl3q_beam_group4_top8(a0, a1, a2, a3, lane, r0, r1);

    const uint meta0 = r0 & 0xFFFFu;
    const uint meta1 = r1 & 0xFFFFu;
    const ushort s0 = ushort(((sh.u.dp.beam_cs[buf_in][meta0 >> MetaShift] & 0xFFFFu) << K) | (meta0 & EMask));
    const ushort s1 = ushort(((sh.u.dp.beam_cs[buf_in][meta1 >> MetaShift] & 0xFFFFu) << K) | (meta1 & EMask));
    lmin = fmin(lmin, fmin(as_type<half>(ushort(r0 >> 16)), as_type<half>(ushort(r1 >> 16))));

    const uint dst_sg0 = (lane + rot) & (SgCount - 1u);
    const uint dst_sg1 = (lane + rot + 1u) & (SgCount - 1u);
    const uint dst_sub0 = sub;
    const uint dst_sub1 = sub ^ ((PerThread >> 1) - 1u);
    const uint slot0 = dst_sg0 * SgStride + dst_sub0 * 64u + dst_lane_base;
    const uint slot1 = dst_sg1 * SgStride + dst_sub1 * 64u + 32u + (dst_lane_base ^ 13u);

    sh.u.dp.beam_cs[buf_out][slot0] = (r0 & 0xFFFF0000u) | uint(s0);
    sh.u.dp.beam_cs[buf_out][slot1] = (r1 & 0xFFFF0000u) | uint(s1);
    if (RecordPred) {
      sh.tg_pred_stage[slot0] = ushort(meta0);
      sh.tg_pred_stage[slot1] = ushort(meta1);
    }
  }

  const float smin = simd_min(float(lmin));
  if (lane == 0u) sh.tg_sg_min[sg] = smin;
  next_n = M;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gmin = simd_min((lane < SgCount) ? sh.tg_sg_min[lane] : INFINITY);
  prev_min = isfinite(gmin) ? gmin : 0.0f;
  if (RecordPred) {
    uint4 pv;
    if (tid < 128u) pv = ((const threadgroup uint4*)sh.tg_pred_stage)[tid];
    // Odd steps are immediately followed by even-step dedup barrier (or loop end), so only even steps guard WAR.
    if ((step_p & 1u) == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) ((device uint4*)pred_row)[tid] = pv;
  }
}

template <uint TgThreads, uint Halves, uint Cb>
inline void tf_exl3q_viterbi_beam1024_impl(
    const device float* w_in,
    device float* w_hat,
    device short* trellis_out,
    device uchar* pred_buf,
    constant TfExl3qFastViterbiArgs& a,
    const device float* row_weights,
    threadgroup TfExl3qBeam1024Shared<TgThreads>& sh,
    uint tid, uint lane, uint sg, uint tg) {
  if (tg >= a.batch_tiles) return;
  constexpr uint M = 1024u;
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint KEven = Halves >> 1;
  constexpr uint KOdd = (Halves & 1u) ? (KEven + 1u) : KEven;
  constexpr uint MetaShift = (KOdd <= 3u) ? 3u : ((KOdd <= 4u) ? 4u : 5u);
  constexpr uint EMask = (1u << MetaShift) - 1u;
  constexpr uint RingBits = 128u * Halves;
  constexpr uint TailStart = RingBits - 16u;
  constexpr uint Warmup = 32u;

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
    sh.tg_target[tid] = half(w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)]);
  }
  if (tid < 16u) {
    sh.tg_row_sw[tid] = half((a.flags & 1u) ? sqrt(clamp(row_weights[row_base + tid], 0.25f, 4.0f)) : 1.0f);
  }
  for (uint i = tid; i < M; i += TgThreads) {
    sh.u.dp.beam_cs[0][i] = (i * 65536u) / M;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint q_stride_bytes = max(a.q_stride >> a.pred_pack_shift, M * 2u);
  device uchar* pred_tile_b = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);

  uint cur_n = M;
  uint bi = 0u;
  float prev_min = 0.0f;
  for (uint p = 256u - Warmup; p < 256u; ++p) {
    const uint pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    uint nn = 0u;
    if (KEven == KOdd || (p & 1u) == 0u) {
      tf_exl3q_beam1024_step<TgThreads, KEven, MetaShift, Cb, false, false>(
          sh, bi, bi ^ 1u, (device ushort*)pred_tile_b, sh.tg_target[p], sh.tg_row_sw[pr], 0u, 0u, cur_n, nn, prev_min, p, tid, sg, lane);
    } else {
      tf_exl3q_beam1024_step<TgThreads, KOdd, MetaShift, Cb, false, false>(
          sh, bi, bi ^ 1u, (device ushort*)pred_tile_b, sh.tg_target[p], sh.tg_row_sw[pr], 0u, 0u, cur_n, nn, prev_min, p, tid, sg, lane);
    }
    bi ^= 1u;
    cur_n = nn;
  }

  half best_c = half(INFINITY);
  ushort best_s = 0u;
  for (uint i = tid; i < cur_n; i += TgThreads) {
    const uint cs = sh.u.dp.beam_cs[bi][i];
    const half c = as_type<half>(ushort(cs >> 16));
    if (c < best_c) {
      best_c = c;
      best_s = ushort(cs & 0xFFFFu);
    }
  }
  const float sg_b = simd_min(float(best_c));
  const uint sg_a = simd_min((float(best_c) == sg_b) ? uint(best_s) : 0xFFFFFFFFu);
  if (lane == 0u) {
    sh.tg_sg_min[sg] = sg_b;
    sh.tg_sg_arg[sg] = sg_a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ov = (lane < SgCount) ? sh.tg_sg_min[lane] : INFINITY;
  const uint oi = (lane < SgCount) ? sh.tg_sg_arg[lane] : 0xFFFFFFFFu;
  const float gb = simd_min(ov);
  const ushort anchor16 = ushort(simd_min((ov == gb) ? oi : 0xFFFFFFFFu));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bi = 0u;
  if (tid == 0u) sh.u.dp.beam_cs[0][0] = uint(anchor16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  cur_n = 1u;
  prev_min = 0.0f;
  uint bit_pos = 0u;
  for (uint p = 0u; p < 256u; ++p) {
    const uint k = (p & 1u) ? KOdd : KEven;
    const uint pr = 2u * ((p >> 3) & 3u) + (p & 1u) + 8u * ((p >> 1) & 1u);
    uint fmask = 0u;
    uint fval = 0u;
    if (bit_pos + k > TailStart) {
      for (uint b = 0u; b < k; ++b) {
        const uint bidx = bit_pos + b;
        if (bidx >= TailStart) {
          const uint apos = 15u - (bidx - TailStart);
          const uint abit = (uint(anchor16) >> apos) & 1u;
          const uint epos = k - 1u - b;
          fmask |= (1u << epos);
          fval |= (abit << epos);
        }
      }
    }
    bit_pos += k;
    device ushort* pred_row = (device ushort*)(pred_tile_b + ulong(p) * ulong(q_stride_bytes));
    uint nn = 0u;
    if (fmask == 0u) {
      if (KEven == KOdd || (p & 1u) == 0u) {
        tf_exl3q_beam1024_step<TgThreads, KEven, MetaShift, Cb, true, false>(
            sh, bi, bi ^ 1u, pred_row, sh.tg_target[p], sh.tg_row_sw[pr], 0u, 0u, cur_n, nn, prev_min, p, tid, sg, lane);
      } else {
        tf_exl3q_beam1024_step<TgThreads, KOdd, MetaShift, Cb, true, false>(
            sh, bi, bi ^ 1u, pred_row, sh.tg_target[p], sh.tg_row_sw[pr], 0u, 0u, cur_n, nn, prev_min, p, tid, sg, lane);
      }
    } else {
      if (KEven == KOdd || (p & 1u) == 0u) {
        tf_exl3q_beam1024_step<TgThreads, KEven, MetaShift, Cb, true, true>(
            sh, bi, bi ^ 1u, pred_row, sh.tg_target[p], sh.tg_row_sw[pr], fmask, fval, cur_n, nn, prev_min, p, tid, sg, lane);
      } else {
        tf_exl3q_beam1024_step<TgThreads, KOdd, MetaShift, Cb, true, true>(
            sh, bi, bi ^ 1u, pred_row, sh.tg_target[p], sh.tg_row_sw[pr], fmask, fval, cur_n, nn, prev_min, p, tid, sg, lane);
      }
    }
    bi ^= 1u;
    cur_n = nn;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float bc = INFINITY;
    uint best_i = 0u;
    for (uint i = 0u; i < cur_n; ++i) {
      const float c = float(as_type<half>(ushort(sh.u.dp.beam_cs[bi][i] >> 16)));
      if (c < bc) {
        bc = c;
        best_i = i;
      }
    }
    uint idx = best_i;
    for (int p = 255; p >= 0; --p) {
      const device ushort* prow = (const device ushort*)(pred_tile_b + ulong(p) * ulong(q_stride_bytes));
      const ushort meta = prow[idx];
      sh.u.pk.tg_emitted[p] = ushort(meta & EMask);
      idx = uint(meta >> MetaShift);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint n_u32 = Halves * 4u;
  if (tid < n_u32) {
    const uint w_start = tid << 5;
    const uint w_end = w_start + 32u;
    const uint p_first = (w_start / Halves) * 2u;
    const uint p_last = min(255u, ((w_end - 1u) / Halves) * 2u + 1u);
    uint w32 = 0u;
    for (uint p = p_first; p <= p_last; ++p) {
      const uint k = (p & 1u) ? KOdd : KEven;
      const uint p_start = (p >> 1) * Halves + ((p & 1u) ? KEven : 0u);
      const uint p_end = p_start + k;
      if (p_end <= w_start || p_start >= w_end) continue;
      const uint chunk = uint(sh.u.pk.tg_emitted[p]) & ((1u << k) - 1u);
      if (p_start >= w_start) {
        w32 |= (p_end <= w_end) ? (chunk << (w_end - p_end)) : (chunk >> (p_end - w_end));
      } else {
        const uint keep = p_end - w_start;
        w32 |= (chunk & ((1u << keep) - 1u)) << (32u - keep);
      }
    }
    sh.u.pk.tg_words32[tid] = w32;
    const ulong out_base = ulong(trellis_idx) * ulong(Halves * 8u);
    trellis_out[out_base + 2ul * tid] = as_type<short>(ushort(w32 & 0xFFFFu));
    trellis_out[out_base + 2ul * tid + 1ul] = as_type<short>(ushort(w32 >> 16));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.write_deq != 0u && tid < 256u) {
    const uint end = ((tid + 1u) * Halves - ((Halves & 1u) ? ((tid + 1u) & 1u) : 0u)) >> 1;
    const uint start = (end + RingBits - 16u) % RingBits;
    const uint wi = start >> 5;
    const uint off = start & 31u;
    const uint lo = sh.u.pk.tg_words32[wi];
    ushort s16;
    if (off <= 16u) {
      s16 = ushort(lo >> (16u - off));
    } else {
      const uint hi = sh.u.pk.tg_words32[(wi + 1u) % n_u32];
      s16 = ushort((lo << (off - 16u)) | (hi >> (48u - off)));
    }
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] =
        float(tf_exl3q_fast_value_cb<Cb>(s16));
  }
}

#define TF_EXL3Q_BEAM_KERNEL(NAME, TG, H) \
  [[kernel, max_total_threads_per_threadgroup(TG)]] void NAME( \
      const device float* w_in [[buffer(0)]], \
      device float* w_hat [[buffer(1)]], \
      device short* trellis_out [[buffer(2)]], \
      device uchar* pred_buf [[buffer(3)]], \
      constant TfExl3qFastViterbiArgs& a [[buffer(4)]], \
      const device half* lut_fast [[buffer(5)]], \
      const device float* row_weights [[buffer(6)]], \
      uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]], \
      uint tg [[threadgroup_position_in_grid]]) { \
    (void)lut_fast; \
    threadgroup TfExl3qBeam1024Shared<TG> sh; \
    if (a.codebook == 2u) { \
      tf_exl3q_viterbi_beam1024_impl<TG, H, 2u>(w_in, w_hat, trellis_out, pred_buf, a, row_weights, sh, tid, lane, sg, tg); \
    } else if (a.codebook == 1u) { \
      tf_exl3q_viterbi_beam1024_impl<TG, H, 1u>(w_in, w_hat, trellis_out, pred_buf, a, row_weights, sh, tid, lane, sg, tg); \
    } else { \
      tf_exl3q_viterbi_beam1024_impl<TG, H, 0u>(w_in, w_hat, trellis_out, pred_buf, a, row_weights, sh, tid, lane, sg, tg); \
    } \
  }

TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h4_256,  256u,  4u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h5_256,  256u,  5u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h6_256,  256u,  6u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h7_256,  256u,  7u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h8_256,  256u,  8u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h9_256,  256u,  9u)
TF_EXL3Q_BEAM_KERNEL(tf_exl3q_viterbi_beam_h10_256, 256u, 10u)
#undef TF_EXL3Q_BEAM_KERNEL
