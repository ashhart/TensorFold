// Compile-time specialized batch-8 grouped trellis dot product (0 dynamic array spill, 0-ULP!)
template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB>
inline void pop25_ring128_dot_batch8_fast(
    const device uint* sg_ptr,
    const threadgroup half tg_x[8][128],
    uint cnt,
    ushort lane,
    thread float out_d[8])
{
  uint w[NW];
  uint off = 0u;
  #pragma clang loop unroll(full)
  for (uint s = 0u; s < NW / 4u; ++s) {
    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    off += 128u;
  }
  if ((NW & 2u) != 0u) {
    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    off += 64u;
  }
  if ((NW & 1u) != 0u) {
    w[NW - 1u] = sg_ptr[off + uint(lane)];
  }
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint S_MASK = (1u << S_BITS) - 1u;
  constexpr uint SHIFT_UP = 16u - S_BITS;
  #pragma clang loop unroll(full)
  for (uint m = 0u; m < 8u; ++m) out_d[m] = 0.0f;
  #pragma clang loop unroll(full)
  for (uint g = 0u; g < 32u; ++g) {
    constexpr uint P[4] = { P0, P1, P2, P3 };
    uint base_eb = g * STEP4;
    float fq[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      base_eb += P[j];
      const uint bp = TOTAL_BITS - base_eb;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint val = w[wi] >> bo;
      if (bo + S_BITS > 32u) {
        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
        val |= w[wi1] << (32u - bo);
      }
      ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
      const char q = (CB == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
      fq[j] = float(q);
    }
    const uint k0 = g * 4u;
    for (uint m = 0u; m < cnt; ++m) {
      float a = out_d[m];
      a = fma(fq[0], float(tg_x[m][k0 + 0u]), a);
      a = fma(fq[1], float(tg_x[m][k0 + 1u]), a);
      a = fma(fq[2], float(tg_x[m][k0 + 2u]), a);
      a = fma(fq[3], float(tg_x[m][k0 + 3u]), a);
      out_d[m] = a;
    }
  }
}

// Batch-8 grouped trellis dot product: dispatches compile-time specialized fast paths (0 spill, 0-ULP!)
inline void pop25_ring128_dot_batch8(
    const device uint* sg_ptr,
    const threadgroup half tg_x[8][128],
    uint cnt,
    uint nw,
    uint s_bits,
    uint cb,
    ushort lane,
    thread float out_d[8])
{
  if (cb == 1u) {
    if (s_bits == 12u) {
      switch (nw) {
        case  8u: pop25_ring128_dot_batch8_fast< 8u, 2u, 2u, 2u, 2u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case  9u: pop25_ring128_dot_batch8_fast< 9u, 2u, 2u, 2u, 3u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 10u: pop25_ring128_dot_batch8_fast<10u, 2u, 3u, 2u, 3u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 11u: pop25_ring128_dot_batch8_fast<11u, 2u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 12u: pop25_ring128_dot_batch8_fast<12u, 3u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 13u: pop25_ring128_dot_batch8_fast<13u, 3u, 3u, 3u, 4u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        default: break;
      }
    } else if (s_bits == 16u) {
      switch (nw) {
        case  8u: pop25_ring128_dot_batch8_fast< 8u, 2u, 2u, 2u, 2u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case  9u: pop25_ring128_dot_batch8_fast< 9u, 2u, 2u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 10u: pop25_ring128_dot_batch8_fast<10u, 2u, 3u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 11u: pop25_ring128_dot_batch8_fast<11u, 2u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 12u: pop25_ring128_dot_batch8_fast<12u, 3u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 13u: pop25_ring128_dot_batch8_fast<13u, 3u, 3u, 3u, 4u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        default: break;
      }
    }
  } else {
    if (s_bits == 12u) {
      switch (nw) {
        case  8u: pop25_ring128_dot_batch8_fast< 8u, 2u, 2u, 2u, 2u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case  9u: pop25_ring128_dot_batch8_fast< 9u, 2u, 2u, 2u, 3u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 10u: pop25_ring128_dot_batch8_fast<10u, 2u, 3u, 2u, 3u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 11u: pop25_ring128_dot_batch8_fast<11u, 2u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 12u: pop25_ring128_dot_batch8_fast<12u, 3u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 13u: pop25_ring128_dot_batch8_fast<13u, 3u, 3u, 3u, 4u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        default: break;
      }
    } else if (s_bits == 16u) {
      switch (nw) {
        case  8u: pop25_ring128_dot_batch8_fast< 8u, 2u, 2u, 2u, 2u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case  9u: pop25_ring128_dot_batch8_fast< 9u, 2u, 2u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 10u: pop25_ring128_dot_batch8_fast<10u, 2u, 3u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 11u: pop25_ring128_dot_batch8_fast<11u, 2u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 12u: pop25_ring128_dot_batch8_fast<12u, 3u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        case 13u: pop25_ring128_dot_batch8_fast<13u, 3u, 3u, 3u, 4u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
        default: break;
      }
    }
  }
  uint w[16];
  uint w_off = 0u, in_off = 0u;
  while (w_off + 4u <= nw) {
    uint4 v = *(const device uint4*)(sg_ptr + in_off + uint(lane) * 4u);
    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    w[w_off + 2u] = v.z; w[w_off + 3u] = v.w;
    w_off += 4u; in_off += 128u;
  }
  if (w_off + 2u <= nw) {
    uint2 v = *(const device uint2*)(sg_ptr + in_off + uint(lane) * 2u);
    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    w_off += 2u; in_off += 64u;
  }
  if (w_off + 1u <= nw) {
    w[w_off] = sg_ptr[in_off + uint(lane)];
  }
  uchar pat[4];
  sioq_rate_pat(nw, pat);
  const uint total_bits = nw * 32u;
  const uint s_mask = (1u << s_bits) - 1u;
  const uint shift_up = 16u - s_bits;
  uint end_bit = 0u;
  for (uint m = 0u; m < 8u; ++m) out_d[m] = 0.0f;
  for (uint t = 0u; t < 128u; t += 4u) {
    float fq[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      end_bit += uint(pat[j]);
      const uint bp = total_bits - end_bit;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint val = w[wi] >> bo;
      if (bo + s_bits > 32u) {
        uint wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
        val |= w[wi1] << (32u - bo);
      }
      ushort st16 = ushort((val & s_mask) << shift_up);
      const char q = (cb == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
      fq[j] = float(q);
    }
    for (uint m = 0u; m < cnt; ++m) {
      float a = out_d[m];
      a = fma(fq[0], float(tg_x[m][t + 0u]), a);
      a = fma(fq[1], float(tg_x[m][t + 1u]), a);
      a = fma(fq[2], float(tg_x[m][t + 2u]), a);
      a = fma(fq[3], float(tg_x[m][t + 3u]), a);
      out_d[m] = a;
    }
  }
}

inline void prq_i8_dot_batch8(
    const device ushort* seeds16,
    const threadgroup half tg_x[8][128],
    uint cnt,
    thread float out_d[8])
{
  for (uint m = 0u; m < 8u; ++m) out_d[m] = 0.0f;
  for (uint g = 0u; g < 16u; ++g) {
    char w8[8];
    sioq_prq_decode8_i8(seeds16[g], w8);
    const uint k0 = g * 8u;
    for (uint m = 0u; m < cnt; ++m) {
      float a = out_d[m];
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        a = fma(float(w8[j]), float(tg_x[m][k0 + j]), a);
      }
      out_d[m] = a;
    }
  }
}

// Fast 2-pass parallel atomic counting-sort expert bucketer (supports slots up to 65536, tile_m in {8,16})
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_bucket_experts(
    const device int* picks       [[buffer(0)]],
    device uint*      slot_order  [[buffer(1)]],
    device MoeTile*   tiles       [[buffer(2)]],
    device uint*      tile_total  [[buffer(3)]],
    constant BucketArgs& a        [[buffer(4)]],
    uint tid                      [[thread_index_in_threadgroup]])
{
  threadgroup atomic_uint cnts[512];
  threadgroup uint offs[512];
  threadgroup uint t_offs[512];
  threadgroup atomic_uint cursors[512];
  const uint tm = (a.tile_m >= 16u) ? 16u : 8u;
  for (uint e = tid; e < a.experts; e += 256u) {
    atomic_store_explicit(&cnts[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < a.slots; s += 256u) {
    const int e = picks[s];
    if (e >= 0 && uint(e) < a.experts) {
      atomic_fetch_add_explicit(&cnts[uint(e)], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint p = 0u, tp = 0u;
    for (uint e = 0u; e < a.experts; ++e) {
      offs[e] = p;
      t_offs[e] = tp;
      const uint c = atomic_load_explicit(&cnts[e], memory_order_relaxed);
      p += c;
      tp += (c + tm - 1u) / tm;
    }
    tile_total[0] = tp;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < a.experts; e += 256u) {
    atomic_store_explicit(&cursors[e], offs[e], memory_order_relaxed);
    const uint c = atomic_load_explicit(&cnts[e], memory_order_relaxed);
    if (c == 0u) continue;
    const uint nt = (c + tm - 1u) / tm;
    const uint t0 = t_offs[e];
    const uint b0 = offs[e];
    for (uint ti = 0u; ti < nt; ++ti) {
      const uint rem = c - ti * tm;
      tiles[t0 + ti] = { e, b0 + ti * tm, (rem > tm) ? tm : rem, 0u };
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < a.slots; s += 256u) {
    const int e = picks[s];
    if (e >= 0 && uint(e) < a.experts) {
      const uint dst = atomic_fetch_add_explicit(&cursors[uint(e)], 1u, memory_order_relaxed);
      slot_order[dst] = s;
    }
  }
}

// Grouped BM_E=8 POP25/CPT-I8/PRQ-I8 Gate+Up+SwiGLU (8x weight & unpack reuse, 0-ULP exact!)
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_moe_gu_grouped(
    const device uint*    W_gate     [[buffer(0)]],
    const device half*    S_gate     [[buffer(1)]],
    const device uint*    W_up       [[buffer(2)]],
    const device half*    S_up       [[buffer(3)]],
    const device half*    X_rot      [[buffer(4)]],
    const device uint*    slot_order [[buffer(5)]],
    const device MoeTile* tiles      [[buffer(6)]],
    const device uint*    tile_total [[buffer(7)]],
    const device float*   signs_lg   [[buffer(8)]],
    const device float*   signs_lu   [[buffer(9)]],
    const device float*   signs_rd   [[buffer(10)]],
    device half*          act_rot    [[buffer(11)]],
    constant GuArgs&      a          [[buffer(12)]],
    uint2                 gid        [[threadgroup_position_in_grid]],
    ushort                sg         [[simdgroup_index_in_threadgroup]],
    ushort                lane       [[thread_index_in_simdgroup]])
{
  if (gid.y >= tile_total[0]) return;
  const MoeTile tile = tiles[gid.y];
  const uint eid = tile.eid;
  const uint cnt = tile.cnt;
  const uint tr  = gid.x;

  const uint tc_cnt = a.hidden >> 7u;
  const uint nwg = a.rate_q4_gate;
  const uint nwu = a.rate_q4_up;
  const ulong sg_words_g = ulong(nwg) * 32ul;
  const ulong sg_words_u = ulong(nwu) * 32ul;
  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
      + ((a.tier_gate == 18u) ? (ulong(a.row_off_gate) * ulong(a.hidden >> 3u))
         : (a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
      + ((a.tier_up == 18u) ? (ulong(a.row_off_up) * ulong(a.hidden >> 3u))
         : (a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
  const device ushort* wg_prq_e = (const device ushort*)wg_e;
  const device ushort* wu_prq_e = (const device ushort*)wu_e;
  const device uchar* sg_raw = ((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate);
  const device uchar* su_raw = ((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up);
  const device half* sg_base = (const device half*)sg_raw
      + ((a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong(tc_cnt)) : ulong(a.row_off_gate));
  const device half* su_base = (const device half*)su_raw
      + ((a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong(tc_cnt)) : ulong(a.row_off_up));
  const device half* sg_e = sg_base + ulong(tr) * ulong(tc_cnt);
  const device half* su_e = su_base + ulong(tr) * ulong(tc_cnt);
  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
      + ulong(a.row_off_gate) * ulong((a.tier_gate == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
      + ulong(a.row_off_up) * ulong((a.tier_up == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
  const uint sub_rb = (tc_cnt + 1u) >> 1u;

  const uint k_half = uint(sg) >> 2u;
  const uint r_sg   = uint(sg) & 3u;
  const uint r_loc  = r_sg * 32u + uint(lane);
  const uint out_r  = tr * 128u + r_loc;
  const ulong prq_row_seeds = ulong(a.hidden >> 3u);

  threadgroup half  tg_x[2][8][128];
  threadgroup float tg_g[2][128];
  threadgroup float tg_u[2][128];
  uint slots_loc[8];
  uint rows_loc[8];
  for (uint m = 0u; m < cnt; ++m) {
    slots_loc[m] = slot_order[tile.base + m];
    rows_loc[m]  = slots_loc[m] / a.topk;
  }

  float acc_g[8], acc_u[8];
  for (uint m = 0u; m < 8u; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }
  const uint sg_row = tr * 4u + r_sg;

  for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    const uint tc = tc_base + k_half;
    if (tc < tc_cnt) {
      for (uint m = 0u; m < cnt; ++m) {
        tg_x[k_half][m][r_loc] = X_rot[ulong(rows_loc[m]) * ulong(a.hidden) + tc * 128u + r_loc];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tc < tc_cnt) {
      float dg[8], du[8];
      if (a.tier_gate == 7u) {
        prq_i8_dot_batch8(wg_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], cnt, dg);
        for (uint m = 0u; m < cnt; ++m) acc_g[m] += dg[m];
      } else if (a.tier_gate == 18u) {
        const device uchar* wg_c = ((const device uchar*)wg_e) + ulong(out_r) * ulong(a.hidden >> 1u) + ulong(tc) * 64ul;
        const device uchar* wg_s = sg_u4 + ulong(out_r) * ulong(a.hidden >> 5u) + ulong(tc) * 4ul;
        hsq4_dot_batch8(wg_c, wg_s, a.scale_mode_gate, tg_x[k_half], cnt, dg);
        for (uint m = 0u; m < cnt; ++m) acc_g[m] += dg[m];
      } else if (a.tier_gate == 23u) {
        const device uchar* wg_r = ((const device uchar*)wg_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
        hi6_dot_batch8(wg_r + ulong(tc) * 64ul, wg_r + ulong(a.hidden >> 1u) + ulong(tc) * 32ul,
                       float(sg_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half], cnt, dg);
        for (uint m = 0u; m < cnt; ++m) acc_g[m] += dg[m];
      } else {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        pop25_ring128_dot_batch8(wg_e + sg_idx * sg_words_g, tg_x[k_half], cnt, nwg, a.state_bits, a.cb_gate, lane, dg);
        float scg;
        if (a.scale_mode_gate == 17u) {
          const uchar pb = sg_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
          scg = float(sg_base[out_r]) * (float(nib + 1u) * 0.0625f);
        } else {
          scg = float(sg_e[tc]);
        }
        for (uint m = 0u; m < cnt; ++m) acc_g[m] = fma(dg[m], scg, acc_g[m]);
      }
      if (a.tier_up == 7u) {
        prq_i8_dot_batch8(wu_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], cnt, du);
        for (uint m = 0u; m < cnt; ++m) acc_u[m] += du[m];
      } else if (a.tier_up == 18u) {
        const device uchar* wu_c = ((const device uchar*)wu_e) + ulong(out_r) * ulong(a.hidden >> 1u) + ulong(tc) * 64ul;
        const device uchar* wu_s = su_u4 + ulong(out_r) * ulong(a.hidden >> 5u) + ulong(tc) * 4ul;
        hsq4_dot_batch8(wu_c, wu_s, a.scale_mode_up, tg_x[k_half], cnt, du);
        for (uint m = 0u; m < cnt; ++m) acc_u[m] += du[m];
      } else if (a.tier_up == 23u) {
        const device uchar* wu_r = ((const device uchar*)wu_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
        hi6_dot_batch8(wu_r + ulong(tc) * 64ul, wu_r + ulong(a.hidden >> 1u) + ulong(tc) * 32ul,
                       float(su_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half], cnt, du);
        for (uint m = 0u; m < cnt; ++m) acc_u[m] += du[m];
      } else {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        pop25_ring128_dot_batch8(wu_e + sg_idx * sg_words_u, tg_x[k_half], cnt, nwu, a.state_bits_up, a.cb_up, lane, du);
        float scu;
        if (a.scale_mode_up == 17u) {
          const uchar pb = su_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
          scu = float(su_base[out_r]) * (float(nib + 1u) * 0.0625f);
        } else {
          scu = float(su_e[tc]);
        }
        for (uint m = 0u; m < cnt; ++m) acc_u[m] = fma(du[m], scu, acc_u[m]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint r0 = tr * 128u;
  for (uint m = 0u; m < cnt; ++m) {
    tg_g[k_half][r_loc] = acc_g[m];
    tg_u[k_half][r_loc] = acc_u[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float4 gv = float4(tg_g[0][lane]       + tg_g[1][lane],
                         tg_g[0][lane + 32u] + tg_g[1][lane + 32u],
                         tg_g[0][lane + 64u] + tg_g[1][lane + 64u],
                         tg_g[0][lane + 96u] + tg_g[1][lane + 96u]);
      float4 uv = float4(tg_u[0][lane]       + tg_u[1][lane],
                         tg_u[0][lane + 32u] + tg_u[1][lane + 32u],
                         tg_u[0][lane + 64u] + tg_u[1][lane + 64u],
                         tg_u[0][lane + 96u] + tg_u[1][lane + 96u]);
      if (a.tier_gate == 7u || a.tier_gate == 18u) {
        const device half* srg = sg_base + ulong(r0);
        gv.x *= float(srg[lane + 0u]); gv.y *= float(srg[lane + 32u]);
        gv.z *= float(srg[lane + 64u]); gv.w *= float(srg[lane + 96u]);
      }
      if (a.tier_up == 7u || a.tier_up == 18u) {
        const device half* sru = su_base + ulong(r0);
        uv.x *= float(sru[lane + 0u]); uv.y *= float(sru[lane + 32u]);
        uv.z *= float(sru[lane + 64u]); uv.w *= float(sru[lane + 96u]);
      }
      if (a.rot_l_gate != 0u) {
        fwht128_simd4(gv, lane);
        gv.x *= signs_lg[r0 + lane + 0u]; gv.y *= signs_lg[r0 + lane + 32u];
        gv.z *= signs_lg[r0 + lane + 64u]; gv.w *= signs_lg[r0 + lane + 96u];
      }
      if (a.rot_l_up != 0u) {
        fwht128_simd4(uv, lane);
        uv.x *= signs_lu[r0 + lane + 0u]; uv.y *= signs_lu[r0 + lane + 32u];
        uv.z *= signs_lu[r0 + lane + 64u]; uv.w *= signs_lu[r0 + lane + 96u];
      }
      float4 z = float4(q4_swiglu(gv.x, uv.x), q4_swiglu(gv.y, uv.y),
                        q4_swiglu(gv.z, uv.z), q4_swiglu(gv.w, uv.w));
      if (a.rot_r_down != 0u) {
        z.x *= signs_rd[r0 + lane + 0u]; z.y *= signs_rd[r0 + lane + 32u];
        z.z *= signs_rd[r0 + lane + 64u]; z.w *= signs_rd[r0 + lane + 96u];
        fwht128_simd4(z, lane);
      }
      device half* dst = act_rot + ulong(slots_loc[m]) * ulong(a.inter) + r0;
      dst[lane + 0u] = half(z.x); dst[lane + 32u] = half(z.y);
      dst[lane + 64u] = half(z.z); dst[lane + 96u] = half(z.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Grouped BM_E=8 POP25/CPT-I8/PRQ-I8 Down Projection (8x weight & unpack reuse, 0-ULP exact!)
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_moe_down_grouped(
    const device uint*    W_down     [[buffer(0)]],
    const device half*    S_down     [[buffer(1)]],
    const device half*    act_rot    [[buffer(2)]],
    const device uint*    slot_order [[buffer(3)]],
    const device MoeTile* tiles      [[buffer(4)]],
    const device uint*    tile_total [[buffer(5)]],
    const device float*   signs_ld   [[buffer(6)]],
    device bfloat*        down_out   [[buffer(7)]],
    constant DownArgs&    a          [[buffer(8)]],
    uint2                 gid        [[threadgroup_position_in_grid]],
    ushort                sg         [[simdgroup_index_in_threadgroup]],
    ushort                lane       [[thread_index_in_simdgroup]])
{
  if (gid.y >= tile_total[0]) return;
  const MoeTile tile = tiles[gid.y];
  const uint eid = tile.eid;
  const uint cnt = tile.cnt;
  const uint tr  = gid.x;

  const uint tc_cnt = a.inter >> 7u;
  const uint nw = a.rate_q4;
  const ulong sg_words = ulong(nw) * 32ul;
  const device uint* wd_e = W_down + (ulong(eid) * a.per_expert_data) / 4ul;
  const device ushort* wd_prq_e = (const device ushort*)wd_e;
  const device uchar* sd_raw = ((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super);
  const device half* sd_base = (const device half*)sd_raw;
  const device half* sd_e = sd_base + ulong(tr) * ulong(tc_cnt);
  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);
  const uint sub_rb = (tc_cnt + 1u) >> 1u;

  const uint k_half = uint(sg) >> 2u;
  const uint r_sg   = uint(sg) & 3u;
  const uint r_loc  = r_sg * 32u + uint(lane);
  const uint out_r  = tr * 128u + r_loc;
  const ulong prq_row_seeds = ulong(a.inter >> 3u);

  threadgroup half  tg_x[2][8][128];
  threadgroup float tg_y[2][128];
  uint slots_loc[8];
  for (uint m = 0u; m < cnt; ++m) slots_loc[m] = slot_order[tile.base + m];

  float acc[8];
  for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
  const uint sg_row = tr * 4u + r_sg;
