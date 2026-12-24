// TFQ5 MoE grouped by expert after the per-pair TFQ5 MoE kernels: one weight read serves up to 8 pairs, their bytes unchanged.

#define TF5G_ROWS 8u

// The plan's word layout: [0] item count, [1, 1 + pairs) items, then pairs words of the pairs' flat slots by item.
inline uint tf5g_pack(uint eid, uint first, uint len) { return (eid << 16) | (first << 4) | len; }

struct Tf5gAcc {
  float lo[TF5G_ROWS];
  float hi[TF5G_ROWS];
};

// Pairs bucketed by ascending expert (invalid picks as expert `experts`), slot order kept within each expert.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_tfq5_moe_group_plan(
    const device int* picks [[buffer(0)]], device uint* plan [[buffer(1)]],
    constant TfTfq5MoeParams& p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint pairs = p.rows * p.top_k;
  if (pairs == 0u || pairs > 512u || p.experts >= 65535u) {
    if (tid == 0u) plan[0] = 0u;
    return;
  }
  threadgroup uint tg_id[512];
  threadgroup uint tg_scan[8];
  threadgroup uint tg_base[2];
  for (uint q = tid; q < pairs; q += 128u) {
    const uint row = q / p.top_k, s = q - row * p.top_k;
    const int e = picks[ulong(row) * p.pick_stride + s];
    tg_id[q] = (e < 0 || uint(e) >= p.experts) ? p.experts : uint(e);
  }
  if (tid == 0u) { tg_base[0] = 0u; tg_base[1] = 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uint* items = plan + 1u;
  device uint* slots = plan + 1u + pairs;
  for (uint e_base = 0u; e_base <= p.experts; e_base += 128u) {
    const uint e = e_base + tid;
    uint cnt = 0u;
    if (e <= p.experts)
      for (uint q = 0u; q < pairs; ++q) cnt += (tg_id[q] == e) ? 1u : 0u;
    const uint tiles = (cnt + TF5G_ROWS - 1u) / TF5G_ROWS;
    const uint p_ex = simd_prefix_exclusive_sum(cnt);
    const uint t_ex = simd_prefix_exclusive_sum(tiles);
    if (lane == 31u) {
      tg_scan[sg] = p_ex + cnt;
      tg_scan[4u + sg] = t_ex + tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint p_sg = 0u, t_sg = 0u;
    for (uint k = 0u; k < sg; ++k) { p_sg += tg_scan[k]; t_sg += tg_scan[4u + k]; }
    const uint p_off = tg_base[0] + p_ex + p_sg;
    const uint t_off = tg_base[1] + t_ex + t_sg;
    if (cnt > 0u) {
      for (uint t = 0u; t < tiles; ++t) {
        const uint rem = cnt - t * TF5G_ROWS;
        items[t_off + t] = tf5g_pack(e, p_off + t * TF5G_ROWS, rem < TF5G_ROWS ? rem : TF5G_ROWS);
      }
      uint at = p_off;
      for (uint q = 0u; q < pairs; ++q) if (tg_id[q] == e) slots[at++] = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 127u) {
      tg_base[0] = p_off + cnt;
      tg_base[1] = t_off + tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) plan[0] = tg_base[1];
}

// tfq5m_block_accum with the 128x128 block decoded once and its fma chain run on each of the item's `nb` rows.
template <uint RATE_X2>
inline void tf5g_block_accum(
    const device uint* blk_w, float fsc, constant half* lut2048, const threadgroup float* s_x,
    uint nb, uint sg, uint lane, thread Tf5gAcc& acc) {
  constexpr uint tw = 4u * RATE_X2;
  constexpr uint k_even = RATE_X2 >> 1;
  constexpr uint k_odd = (RATE_X2 + 1u) >> 1;
  const uint t = lane & 3u;
  const uint b0 = 16u + 4u * lane * RATE_X2 + k_even;
  const uint widx = b0 >> 5;
  const uint off = b0 & 31u;

  float blo[TF5G_ROWS], bhi[TF5G_ROWS];
  TF5_UNROLL
  for (uint r = 0u; r < TF5G_ROWS; ++r) { blo[r] = 0.0f; bhi[r] = 0.0f; }
  TF5_UNROLL
  for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
    const device uint* tw_ptr = blk_w + (8u * tc8 + sg) * tw;
    const uint t0 = tfq5m_vw<RATE_X2>(tw_ptr, widx);
    const uint t1 = tfq5m_vw<RATE_X2>(tw_ptr, widx + 1u);
    const uint t2 = tfq5m_vw<RATE_X2>(tw_ptr, widx + 2u);
    const ulong hi = (ulong(t0) << 32) | ulong(t1);
    const ulong bits = off ? ((hi << off) | (ulong(t2) >> (32u - off))) : hi;
    half w[8];
    TF5_UNROLL
    for (uint pair = 0u; pair < 4u; ++pair) {
      const uint s_e = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
      const uint s_o = uint((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFul);
      w[2u * pair] = lut2048[(s_e * 0x61C88647u) >> 21];
      w[2u * pair + 1u] = lut2048[(s_o * 0x61C88647u) >> 21];
    }
    TF5_UNROLL
    for (uint r = 0u; r < TF5G_ROWS; ++r) {
      if (r < nb) {
        const threadgroup float* xp = s_x + r * 128u + tc8 * 16u + 2u * t;
        const float2 x01 = *reinterpret_cast<const threadgroup float2*>(xp);
        const float2 x89 = *reinterpret_cast<const threadgroup float2*>(xp + 8u);
        blo[r] = fma(float(w[3]), x89.y, fma(float(w[2]), x89.x, fma(float(w[1]), x01.y, fma(float(w[0]), x01.x, blo[r]))));
        bhi[r] = fma(float(w[7]), x89.y, fma(float(w[6]), x89.x, fma(float(w[5]), x01.y, fma(float(w[4]), x01.x, bhi[r]))));
      }
    }
  }
  TF5_UNROLL
  for (uint r = 0u; r < TF5G_ROWS; ++r) {
    if (r < nb) {
      acc.lo[r] = fma(blo[r], fsc, acc.lo[r]);
      acc.hi[r] = fma(bhi[r], fsc, acc.hi[r]);
    }
  }
}

inline void tf5g_block_dispatch(
    uint rate_x2, const device uint* row_w, uint bc, float fsc, constant half* lut2048,
    const threadgroup float* s_x, uint nb, uint sg, uint lane, thread Tf5gAcc& acc) {
  const device uint* blk_w = row_w + ulong(bc) * (256ul * rate_x2);
  switch (rate_x2) {
    case 3u:  tf5g_block_accum<3>(blk_w,  fsc, lut2048, s_x, nb, sg, lane, acc); break;
    case 4u:  tf5g_block_accum<4>(blk_w,  fsc, lut2048, s_x, nb, sg, lane, acc); break;
    case 5u:  tf5g_block_accum<5>(blk_w,  fsc, lut2048, s_x, nb, sg, lane, acc); break;
    case 6u:  tf5g_block_accum<6>(blk_w,  fsc, lut2048, s_x, nb, sg, lane, acc); break;
    case 7u:  tf5g_block_accum<7>(blk_w,  fsc, lut2048, s_x, nb, sg, lane, acc); break;
    case 8u:  tf5g_block_accum<8>(blk_w,  fsc, lut2048, s_x, nb, sg, lane, acc); break;
    case 9u:  tf5g_block_accum<9>(blk_w,  fsc, lut2048, s_x, nb, sg, lane, acc); break;
    case 10u: tf5g_block_accum<10>(blk_w, fsc, lut2048, s_x, nb, sg, lane, acc); break;
    default: break;
  }
}

// The two quad shuffles of the per-pair kernels on each live row's sums.
inline void tf5g_quad_reduce(thread Tf5gAcc& acc, uint nb) {
  TF5_UNROLL
  for (uint r = 0u; r < TF5G_ROWS; ++r) {
    if (r < nb) {
      acc.lo[r] += simd_shuffle_xor(acc.lo[r], ushort(1)); acc.lo[r] += simd_shuffle_xor(acc.lo[r], ushort(2));
      acc.hi[r] += simd_shuffle_xor(acc.hi[r], ushort(1)); acc.hi[r] += simd_shuffle_xor(acc.hi[r], ushort(2));
    }
  }
}

// Quad lane 0's sums of each live row into s_y[row][128] where the per-pair kernels put their one row's.
inline void tf5g_park(threadgroup float* s_y, thread const Tf5gAcc& acc, uint nb, uint sg, uint lane) {
  const uint g = lane >> 2, t = lane & 3u;
  if (t != 0u) return;
  TF5_UNROLL
  for (uint r = 0u; r < TF5G_ROWS; ++r) {
    if (r < nb) {
      s_y[r * 128u + sg * 16u + g] = acc.lo[r];
      s_y[r * 128u + sg * 16u + g + 8u] = acc.hi[r];
    }
  }
}

inline void tf5g_zero(thread Tf5gAcc& acc) {
  TF5_UNROLL
  for (uint r = 0u; r < TF5G_ROWS; ++r) { acc.lo[r] = 0.0f; acc.hi[r] = 0.0f; }
}

// tf_tfq5_moe_gu_swiglu for an item's pairs: gate and up of one expert block, each row as the per-pair kernel's.
kernel void tf_tfq5_moe_gu_grouped(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    constant half* lut2048 [[buffer(4)]], const device uchar* X [[buffer(5)]],
    const device uint* plan [[buffer(6)]], device uchar* act_out [[buffer(7)]],
    constant TfTfq5MoeParams& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint item = tg.y, br = tg.x;
  if (item >= plan[0]) return;
  const uint packed = plan[1u + item];
  const uint eid = packed >> 16, nb = packed & 15u;
  if (eid >= p.experts || nb == 0u || nb > TF5G_ROWS) return;
  const device uint* slot_of = plan + 1u + p.rows * p.top_k + ((packed >> 4) & 0xFFFu);

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.dims >> 7;
  const uint in_f32 = p.flags & 1u, act_f32 = (p.flags >> 2) & 1u;
  const bool g_has_su = (em.flags & 1u) != 0u, g_has_sv = (em.flags & 2u) != 0u;
  const bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
  const bool same_su = (!g_has_su && !u_has_su) || (g_has_su && u_has_su && em.gate_su_off == em.up_su_off);

  threadgroup float s_xg[TF5G_ROWS * 128u], s_xu[TF5G_ROWS * 128u];
  const device uint* g_row_w = words + em.gate_word_off + ulong(br) * nbc * (256ul * em.gate_rate_x2);
  const device uint* u_row_w = words + em.up_word_off + ulong(br) * nbc * (256ul * em.up_rate_x2);
  const device half* g_row_sc = scales + em.gate_sc_off + ulong(br) * nbc;
  const device half* u_row_sc = scales + em.up_sc_off + ulong(br) * nbc;

  Tf5gAcc ga, ua;
  tf5g_zero(ga);
  tf5g_zero(ua);
  for (uint bc = 0u; bc < nbc; ++bc) {
    if (sg < nb) {
      const uint row = slot_of[sg] / p.top_k;
      const uint col = bc * 128u + lane * 4u;
      const float4 vx = tfq5m_load4(X, ulong(row) * p.x_stride + col, in_f32);
      float4 vg = tfq5m_mul_su(vx, su_sv, em.gate_su_off, col, g_has_su);
      tfq5m_fwht128_simd4(vg, lane);
      *reinterpret_cast<threadgroup float4*>(s_xg + sg * 128u + lane * 4u) = vg;
      if (!same_su) {
        float4 vu = tfq5m_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
        tfq5m_fwht128_simd4(vu, lane);
        *reinterpret_cast<threadgroup float4*>(s_xu + sg * 128u + lane * 4u) = vu;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf5g_block_dispatch(em.gate_rate_x2, g_row_w, bc, float(g_row_sc[bc]), lut2048, s_xg, nb, sg, lane, ga);
    const threadgroup float* xu_ptr = same_su ? s_xg : s_xu;
    tf5g_block_dispatch(em.up_rate_x2, u_row_w, bc, float(u_row_sc[bc]), lut2048, xu_ptr, nb, sg, lane, ua);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tf5g_quad_reduce(ga, nb);
  tf5g_quad_reduce(ua, nb);
  tf5g_park(s_xg, ga, nb, sg, lane);
  tf5g_park(s_xu, ua, nb, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < nb) {
    float4 vg = *reinterpret_cast<const threadgroup float4*>(s_xg + sg * 128u + lane * 4u);
    float4 vu = *reinterpret_cast<const threadgroup float4*>(s_xu + sg * 128u + lane * 4u);
    tfq5m_fwht128_simd4(vg, lane);
    tfq5m_fwht128_simd4(vu, lane);
    const uint col = br * 128u + lane * 4u;
    vg = tfq5m_mul_su(vg, su_sv, em.gate_sv_off, col, g_has_sv);
    vu = tfq5m_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
    float4 va = float4(
        tfq5m_activate(vg.x, vu.x, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.y, vu.y, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.z, vu.z, p.act_mode, p.param0, p.param1),
        tfq5m_activate(vg.w, vu.w, p.act_mode, p.param0, p.param1));
    tfq5m_store4(act_out, ulong(slot_of[sg]) * p.inter + col, va, act_f32);
  }
}

// tf_tfq5_moe_down for an item's pairs; an item of invalid picks writes zero rows as the per-pair kernel does.
kernel void tf_tfq5_moe_down_grouped(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device half* su_sv [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]],
    constant half* lut2048 [[buffer(4)]], const device uchar* act_in [[buffer(5)]],
    const device uint* plan [[buffer(6)]], device uchar* ey [[buffer(7)]],
    constant TfTfq5MoeParams& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint item = tg.y, br = tg.x;
  if (item >= plan[0]) return;
  const uint packed = plan[1u + item];
  const uint eid = packed >> 16, nb = packed & 15u;
  if (nb == 0u || nb > TF5G_ROWS) return;
  const device uint* slot_of = plan + 1u + p.rows * p.top_k + ((packed >> 4) & 0xFFFu);
  const uint out_f32 = (p.flags >> 1) & 1u, act_f32 = (p.flags >> 2) & 1u;
  const uint col = br * 128u + lane * 4u;
  if (eid >= p.experts) {
    if (sg < nb) {
      const uint slot = slot_of[sg], row = slot / p.top_k, s = slot - row * p.top_k;
      tfq5m_store4(ey, (ulong(row) * p.out_slot_stride + s) * p.dims + col, float4(0.0f), out_f32);
    }
    return;
  }

  const TfTfq5ExpertMeta em = metas[eid];
  const uint nbc = p.inter >> 7;
  const bool d_has_su = (em.flags & 16u) != 0u, d_has_sv = (em.flags & 32u) != 0u;
  threadgroup float s_x[TF5G_ROWS * 128u];
  const device uint* d_row_w = words + em.down_word_off + ulong(br) * nbc * (256ul * em.down_rate_x2);
  const device half* d_row_sc = scales + em.down_sc_off + ulong(br) * nbc;

  Tf5gAcc acc;
  tf5g_zero(acc);
  for (uint bc = 0u; bc < nbc; ++bc) {
    if (sg < nb) {
      const uint in_col = bc * 128u + lane * 4u;
      float4 vx = tfq5m_load4(act_in, ulong(slot_of[sg]) * p.inter + in_col, act_f32);
      vx = tfq5m_mul_su(vx, su_sv, em.down_su_off, in_col, d_has_su);
      tfq5m_fwht128_simd4(vx, lane);
      *reinterpret_cast<threadgroup float4*>(s_x + sg * 128u + lane * 4u) = vx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf5g_block_dispatch(em.down_rate_x2, d_row_w, bc, float(d_row_sc[bc]), lut2048, s_x, nb, sg, lane, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tf5g_quad_reduce(acc, nb);
  tf5g_park(s_x, acc, nb, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < nb) {
    float4 vy = *reinterpret_cast<const threadgroup float4*>(s_x + sg * 128u + lane * 4u);
    tfq5m_fwht128_simd4(vy, lane);
    vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
    const uint slot = slot_of[sg], row = slot / p.top_k, s = slot - row * p.top_k;
    tfq5m_store4(ey, (ulong(row) * p.out_slot_stride + s) * p.dims + col, vy, out_f32);
  }
}
