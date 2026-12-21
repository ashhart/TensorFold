  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    // Load 16x128 int8 activations (4 rows per SG, 32 char4 per row)
    if (r_loc < 16u) tg_as[r_loc] = (r_loc < cnt) ? X_sc[ulong(tg_rows[r_loc]) * ulong(tc_cnt) + tc] : 0.0f;
    for (uint m = uint(sg); m < 16u; m += 4u) {
      threadgroup char4* dst4 = (threadgroup char4*)(tg_a + m * 128u);
      if (m < cnt) {
        const device char4* src4 = (const device char4*)(X_i8 + ulong(tg_rows[m]) * ulong(a.hidden) + tc * 128u);
        dst4[lane] = src4[lane];
      } else {
        dst4[lane] = char4(0);
      }
    }
    // Unpack Gate weights into tg_w[r_loc][0..127]
    float scg_lane = 1.0f;
    if (a.tier_gate == 7u) {
      nax_unpack_prq(((const device ushort*)wg_e) + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_w + r_loc * 128u);
    } else if (a.tier_gate == 18u) {
      nax_unpack_hsq4_coop((const device uchar*)wg_e, sg_u4, tr * 128u, a.hidden, tc, a.scale_mode_gate, tg_w, sg, lane);
    } else if (a.tier_gate == 23u) {
      const device uchar* wg_r = ((const device uchar*)wg_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
      nax_unpack_hi6(wg_r, a.hidden, tc, tg_w + r_loc * 128u);
      scg_lane = float(sg_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]);
    } else {
      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
      nax_unpack_trellis(wg_e + sg_idx * sg_words_g, tg_w + r_loc * 128u, nwg, a.state_bits, a.cb_gate, lane);
      if (a.scale_mode_gate == 17u) {
        const uchar pb = sg_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
        const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
        scg_lane = float(sg_base[out_r]) * (float(nib + 1u) * 0.0625f);
      } else {
        scg_lane = float(sg_e[tc]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(a_sl, b_sl, blk_acc);
    if (a.tier_gate == 18u || a.tier_gate == 7u) {
      Q4_NAX_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) f_acc_g[e] = fma(float(blk_acc[e]), tg_as[rr_loc[e]], f_acc_g[e]);
      }
    } else {
      Q4_NAX_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) f_acc_g[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], simd_shuffle(scg_lane, cc_loc[e]), f_acc_g[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Unpack Up weights into tg_w[r_loc][0..127]
    float scu_lane = 1.0f;
    if (a.tier_up == 7u) {
      nax_unpack_prq(((const device ushort*)wu_e) + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_w + r_loc * 128u);
    } else if (a.tier_up == 18u) {
      nax_unpack_hsq4_coop((const device uchar*)wu_e, su_u4, tr * 128u, a.hidden, tc, a.scale_mode_up, tg_w, sg, lane);
    } else if (a.tier_up == 23u) {
      const device uchar* wu_r = ((const device uchar*)wu_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
      nax_unpack_hi6(wu_r, a.hidden, tc, tg_w + r_loc * 128u);
      scu_lane = float(su_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]);
    } else {
      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
      nax_unpack_trellis(wu_e + sg_idx * sg_words_u, tg_w + r_loc * 128u, nwu, a.state_bits_up, a.cb_up, lane);
      if (a.scale_mode_up == 17u) {
        const uchar pb = su_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
        const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
        scu_lane = float(su_base[out_r]) * (float(nib + 1u) * 0.0625f);
      } else {
        scu_lane = float(su_e[tc]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(a_sl, b_sl, blk_acc);
    if (a.tier_up == 18u || a.tier_up == 7u) {
      Q4_NAX_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) f_acc_u[e] = fma(float(blk_acc[e]), tg_as[rr_loc[e]], f_acc_u[e]);
      }
    } else {
      Q4_NAX_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) f_acc_u[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], simd_shuffle(scu_lane, cc_loc[e]), f_acc_u[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4-SG parallel epilogue: 4 tokens per pass -> inv-FWHT + SwiGLU + fwd-FWHT + per-128-blk A8 quant
  const uint r0 = tr * 128u;
  const uint inter_blks = a.inter >> 7u;
  for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
    Q4_NAX_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const uint rr = uint(rr_loc[e]);
        if (rr >= m0 && rr < m0 + 4u) {
          const uint col = uint(sg) * 32u + uint(cc_loc[e]);
          tg_g[rr - m0][col] = f_acc_g[e];
          tg_u[rr - m0][col] = f_acc_u[e];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = m0 + uint(sg);
    if (m < cnt) {
      float4 gv = float4(tg_g[sg][lane], tg_g[sg][lane + 32u], tg_g[sg][lane + 64u], tg_g[sg][lane + 96u]);
      float4 uv = float4(tg_u[sg][lane], tg_u[sg][lane + 32u], tg_u[sg][lane + 64u], tg_u[sg][lane + 96u]);
      if (a.tier_gate == 7u || a.tier_gate == 18u) {
        const device half* srg = sg_base + ulong(r0);
        gv.x *= float(srg[lane]); gv.y *= float(srg[lane + 32u]); gv.z *= float(srg[lane + 64u]); gv.w *= float(srg[lane + 96u]);
      }
      if (a.tier_up == 7u || a.tier_up == 18u) {
        const device half* sru = su_base + ulong(r0);
        uv.x *= float(sru[lane]); uv.y *= float(sru[lane + 32u]); uv.z *= float(sru[lane + 64u]); uv.w *= float(sru[lane + 96u]);
      }
      if (a.rot_l_gate != 0u) {
        nax_fwht128_simd4(gv, lane);
        gv.x *= signs_lg[r0 + lane]; gv.y *= signs_lg[r0 + lane + 32u]; gv.z *= signs_lg[r0 + lane + 64u]; gv.w *= signs_lg[r0 + lane + 96u];
      }
      if (a.rot_l_up != 0u) {
        nax_fwht128_simd4(uv, lane);
        uv.x *= signs_lu[r0 + lane]; uv.y *= signs_lu[r0 + lane + 32u]; uv.z *= signs_lu[r0 + lane + 64u]; uv.w *= signs_lu[r0 + lane + 96u];
      }
      float4 z = float4(nax_q4_swiglu(gv.x, uv.x), nax_q4_swiglu(gv.y, uv.y), nax_q4_swiglu(gv.z, uv.z), nax_q4_swiglu(gv.w, uv.w));
      if (a.rot_r_down != 0u) {
        z.x *= signs_rd[r0 + lane]; z.y *= signs_rd[r0 + lane + 32u]; z.z *= signs_rd[r0 + lane + 64u]; z.w *= signs_rd[r0 + lane + 96u];
        nax_fwht128_simd4(z, lane);
      }
      const float lmax = metal::max(metal::max(metal::fabs(z.x), metal::fabs(z.y)), metal::max(metal::fabs(z.z), metal::fabs(z.w)));
      const float amax = simd_max(lmax);
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      const uint slot = tg_slots[m];
      if (lane == 0u) act_sc[ulong(slot) * ulong(inter_blks) + tr] = sc;
      device int8_t* dst = act_i8 + ulong(slot) * ulong(a.inter) + r0;
      dst[lane +  0u] = int8_t(metal::clamp(metal::rint(z.x * inv), -127.0f, 127.0f));
      dst[lane + 32u] = int8_t(metal::clamp(metal::rint(z.y * inv), -127.0f, 127.0f));
      dst[lane + 64u] = int8_t(metal::clamp(metal::rint(z.z * inv), -127.0f, 127.0f));
      dst[lane + 96u] = int8_t(metal::clamp(metal::rint(z.w * inv), -127.0f, 127.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Direct-NAX grouped down (M_tile=16, N_tile=128, 4 SGs). Grid:(hidden/128,tiles,1) TG:(128,1,1)
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sioq_moe_down_nax16(
    const device uint*    W_down     [[buffer(0)]],
    const device half*    S_down     [[buffer(1)]],
    const device int8_t*  act_i8     [[buffer(2)]],
    const device float*   act_sc     [[buffer(3)]],
    const device uint*    slot_order [[buffer(4)]],
    const device MoeTile* tiles      [[buffer(5)]],
    const device uint*    tile_total [[buffer(6)]],
    const device float*   signs_ld   [[buffer(7)]],
    device bfloat*        down_out   [[buffer(8)]],
    constant DownArgs&    a          [[buffer(9)]],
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
  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
  const device half* sd_e = sd_base + ulong(tr) * ulong(tc_cnt);
  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);
  const uint sub_rb = (tc_cnt + 1u) >> 1u;

  const uint r_loc = uint(sg) * 32u + uint(lane);
  const uint out_r = tr * 128u + r_loc;
  const uint sg_row = tr * 4u + uint(sg);
  const ulong prq_row_seeds = ulong(a.inter >> 3u);

  threadgroup int8_t tg_a[16 * 128];
  threadgroup float  tg_as[16];
  threadgroup int8_t tg_w[128 * 128];
  threadgroup float  tg_y[4][128];
  threadgroup uint   tg_slots[16];
  if (r_loc < 16u) tg_slots[r_loc] = (r_loc < cnt) ? slot_order[tile.base + r_loc] : slot_order[tile.base];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 16));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 128));
  auto a_sl = a_ten.template slice<128, 16>(0, 0);
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(uint(sg) * 32u));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>, metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ushort cc_loc[16], rr_loc[16];
  Q4_NAX_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc[e] = 0.0f;
    if (e < cap) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
  }

  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    if (r_loc < 16u) tg_as[r_loc] = (r_loc < cnt) ? act_sc[ulong(tg_slots[r_loc]) * ulong(tc_cnt) + tc] : 0.0f;
    for (uint m = uint(sg); m < 16u; m += 4u) {
      threadgroup char4* dst4 = (threadgroup char4*)(tg_a + m * 128u);
      if (m < cnt) {
        const device char4* src4 = (const device char4*)(act_i8 + ulong(tg_slots[m]) * ulong(a.inter) + tc * 128u);
        dst4[lane] = src4[lane];
      } else {
        dst4[lane] = char4(0);
      }
    }
    float scd_lane = 1.0f;
    if (a.tier == 7u) {
      nax_unpack_prq(((const device ushort*)wd_e) + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_w + r_loc * 128u);
    } else if (a.tier == 18u) {
      nax_unpack_hsq4_coop((const device uchar*)wd_e, sd_u4, tr * 128u, a.inter, tc, a.scale_mode, tg_w, sg, lane);
    } else if (a.tier == 23u) {
      const device uchar* wd_r = ((const device uchar*)wd_e) + ulong(out_r) * ulong((a.inter >> 2u) * 3u);
      nax_unpack_hi6(wd_r, a.inter, tc, tg_w + r_loc * 128u);
      scd_lane = float(sd_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]);
    } else {
      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
      nax_unpack_trellis(wd_e + sg_idx * sg_words, tg_w + r_loc * 128u, nw, a.state_bits, a.cb, lane);
      if (a.scale_mode == 17u) {
        const uchar pb = sd_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
        const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
        scd_lane = float(sd_base[out_r]) * (float(nib + 1u) * 0.0625f);
      } else {
        scd_lane = float(sd_e[tc]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(a_sl, b_sl, blk_acc);
    if (a.tier == 18u || a.tier == 7u) {
      Q4_NAX_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) f_acc[e] = fma(float(blk_acc[e]), tg_as[rr_loc[e]], f_acc[e]);
      }
    } else {
      Q4_NAX_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) f_acc[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], simd_shuffle(scd_lane, cc_loc[e]), f_acc[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint r0 = tr * 128u;
  for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
    Q4_NAX_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const uint rr = uint(rr_loc[e]);
        if (rr >= m0 && rr < m0 + 4u) tg_y[rr - m0][uint(sg) * 32u + uint(cc_loc[e])] = f_acc[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = m0 + uint(sg);
    if (m < cnt) {
      float4 v = float4(tg_y[sg][lane], tg_y[sg][lane + 32u], tg_y[sg][lane + 64u], tg_y[sg][lane + 96u]);
      if (a.tier == 7u || a.tier == 18u) {
        const device half* srd = sd_base + ulong(r0);
        v.x *= float(srd[lane]); v.y *= float(srd[lane + 32u]); v.z *= float(srd[lane + 64u]); v.w *= float(srd[lane + 96u]);
      }
      if (a.rot_l != 0u) {
        nax_fwht128_simd4(v, lane);
        v.x *= signs_ld[r0 + lane]; v.y *= signs_ld[r0 + lane + 32u]; v.z *= signs_ld[r0 + lane + 64u]; v.w *= signs_ld[r0 + lane + 96u];
      }
      device bfloat* dst = down_out + ulong(tg_slots[m]) * ulong(a.hidden) + r0;
      dst[lane +  0u] = bfloat(v.x); dst[lane + 32u] = bfloat(v.y);
      dst[lane + 64u] = bfloat(v.z); dst[lane + 96u] = bfloat(v.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
