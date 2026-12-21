  for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    const uint tc = tc_base + k_half;
    if (tc < tc_cnt) {
      for (uint m = 0u; m < cnt; ++m) {
        tg_x[k_half][m][r_loc] = act_rot[ulong(slots_loc[m]) * ulong(a.inter) + tc * 128u + r_loc];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tc < tc_cnt) {
      float dd[8];
      if (a.tier == 7u) {
        prq_i8_dot_batch8(wd_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], cnt, dd);
        for (uint m = 0u; m < cnt; ++m) acc[m] += dd[m];
      } else if (a.tier == 18u) {
        const device uchar* wd_c = ((const device uchar*)wd_e) + ulong(out_r) * ulong(a.inter >> 1u) + ulong(tc) * 64ul;
        const device uchar* wd_s = sd_u4 + ulong(out_r) * ulong(a.inter >> 5u) + ulong(tc) * 4ul;
        hsq4_dot_batch8(wd_c, wd_s, a.scale_mode, tg_x[k_half], cnt, dd);
        for (uint m = 0u; m < cnt; ++m) acc[m] += dd[m];
      } else if (a.tier == 23u) {
        const device uchar* wd_r = ((const device uchar*)wd_e) + ulong(out_r) * ulong((a.inter >> 2u) * 3u);
        hi6_dot_batch8(wd_r + ulong(tc) * 64ul, wd_r + ulong(a.inter >> 1u) + ulong(tc) * 32ul,
                       float(sd_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half], cnt, dd);
        for (uint m = 0u; m < cnt; ++m) acc[m] += dd[m];
      } else {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        pop25_ring128_dot_batch8(wd_e + sg_idx * sg_words, tg_x[k_half], cnt, nw, a.state_bits, a.cb, lane, dd);
        float scd;
        if (a.scale_mode == 17u) {
          const uchar pb = sd_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
          scd = float(sd_base[out_r]) * (float(nib + 1u) * 0.0625f);
        } else {
          scd = float(sd_e[tc]);
        }
        for (uint m = 0u; m < cnt; ++m) acc[m] = fma(dd[m], scd, acc[m]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint r0 = tr * 128u;
  for (uint m = 0u; m < cnt; ++m) {
    tg_y[k_half][r_loc] = acc[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float4 v = float4(tg_y[0][lane]       + tg_y[1][lane],
                        tg_y[0][lane + 32u] + tg_y[1][lane + 32u],
                        tg_y[0][lane + 64u] + tg_y[1][lane + 64u],
                        tg_y[0][lane + 96u] + tg_y[1][lane + 96u]);
      if (a.tier == 7u || a.tier == 18u) {
        const device half* srd = sd_base + ulong(r0);
        v.x *= float(srd[lane + 0u]); v.y *= float(srd[lane + 32u]);
        v.z *= float(srd[lane + 64u]); v.w *= float(srd[lane + 96u]);
      }
      if (a.rot_l != 0u) {
        fwht128_simd4(v, lane);
        v.x *= signs_ld[r0 + lane + 0u]; v.y *= signs_ld[r0 + lane + 32u];
        v.z *= signs_ld[r0 + lane + 64u]; v.w *= signs_ld[r0 + lane + 96u];
      }
      device bfloat* dst = down_out + ulong(slots_loc[m]) * ulong(a.hidden) + r0;
      dst[lane + 0u] = bfloat(v.x); dst[lane + 32u] = bfloat(v.y);
      dst[lane + 64u] = bfloat(v.z); dst[lane + 96u] = bfloat(v.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void q4_pop25_fwht_x(
    const device bfloat* X     [[buffer(0)]],
    const device float* signsR [[buffer(1)]],
    device half* X_rot         [[buffer(2)]],
    constant FwhtArgs& a       [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]])
{
  const uint row = gid.y, c0 = gid.x * 128u;
  const device bfloat* src = X + ulong(row) * ulong(a.hidden) + c0;
  device half* dst = X_rot + ulong(row) * ulong(a.hidden) + c0;
  if (a.use_rot == 0u) {
    dst[lane +  0u] = half(float(src[lane +  0u]));
    dst[lane + 32u] = half(float(src[lane + 32u]));
    dst[lane + 64u] = half(float(src[lane + 64u]));
    dst[lane + 96u] = half(float(src[lane + 96u]));
    return;
  }
  const device float* sr = signsR + c0;
  float4 v;
  v.x = float(src[lane +  0u]) * sr[lane +  0u];
  v.y = float(src[lane + 32u]) * sr[lane + 32u];
  v.z = float(src[lane + 64u]) * sr[lane + 64u];
  v.w = float(src[lane + 96u]) * sr[lane + 96u];
  fwht128_simd4(v, lane);
  dst[lane +  0u] = half(v.x);
  dst[lane + 32u] = half(v.y);
  dst[lane + 64u] = half(v.z);
  dst[lane + 96u] = half(v.w);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_moe_gu(
    const device uint*  W_gate      [[buffer(0)]],
    const device half*  S_gate      [[buffer(1)]],
    const device uint*  W_up        [[buffer(2)]],
    const device half*  S_up        [[buffer(3)]],
    const device half*  X_rot       [[buffer(4)]],
    const device int*   picks       [[buffer(5)]],
    const device float* signs_lg    [[buffer(6)]],
    const device float* signs_lu    [[buffer(7)]],
    const device float* signs_rd    [[buffer(8)]],
    device half*        act_rot     [[buffer(9)]],
    constant GuArgs&    a           [[buffer(10)]],
    uint2               gid         [[threadgroup_position_in_grid]],
    uint                tid         [[thread_index_in_threadgroup]],
    ushort              sg          [[simdgroup_index_in_threadgroup]],
    ushort              lane        [[thread_index_in_simdgroup]])
{
  const uint tr = gid.x, slot_flat = gid.y;
  const uint row = slot_flat / a.topk;
  const int eid = picks[slot_flat];
  if (eid < 0 || uint(eid) >= a.experts) return;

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
  const device half* xr_row = X_rot + ulong(row) * ulong(a.hidden);

  const uint k_half = uint(sg) >> 2u;
  const uint r_sg   = uint(sg) & 3u;
  const uint r_loc  = r_sg * 32u + uint(lane);
  const uint out_r  = tr * 128u + r_loc;
  const ulong prq_row_seeds = ulong(a.hidden >> 3u);
  threadgroup half  tg_x[2][128];
  threadgroup float tg_g[2][128];
  threadgroup float tg_u[2][128];

  float acc_g = 0.0f, acc_u = 0.0f;
  const uint sg_row = tr * 4u + r_sg;
  for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    const uint tc = tc_base + k_half;
    if (tc < tc_cnt) {
      tg_x[k_half][r_loc] = xr_row[tc * 128u + r_loc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tc < tc_cnt) {
      if (a.tier_gate == 7u) {
        acc_g += prq_i8_dot_tile(wg_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half]);
      } else if (a.tier_gate == 18u) {
        const device uchar* wg_c = ((const device uchar*)wg_e) + ulong(out_r) * ulong(a.hidden >> 1u) + ulong(tc) * 64ul;
        const device uchar* wg_s = sg_u4 + ulong(out_r) * ulong(a.hidden >> 5u) + ulong(tc) * 4ul;
        acc_g += hsq4_dot_tile(wg_c, wg_s, a.scale_mode_gate, tg_x[k_half]);
      } else if (a.tier_gate == 23u) {
        const device uchar* wg_r = ((const device uchar*)wg_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
        acc_g += hi6_dot_tile(wg_r + ulong(tc) * 64ul, wg_r + ulong(a.hidden >> 1u) + ulong(tc) * 32ul,
                              float(sg_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half]);
      } else {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        float dg = pop25_ring128_dot_tile(wg_e + sg_idx * sg_words_g, tg_x[k_half], nwg, a.state_bits, a.cb_gate, lane);
        float scg;
        if (a.scale_mode_gate == 17u) {
          const uchar pb = sg_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
          scg = float(sg_base[out_r]) * (float(nib + 1u) * 0.0625f);
        } else {
          scg = float(sg_e[tc]);
        }
        acc_g = fma(dg, scg, acc_g);
      }
      if (a.tier_up == 7u) {
        acc_u += prq_i8_dot_tile(wu_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half]);
      } else if (a.tier_up == 18u) {
        const device uchar* wu_c = ((const device uchar*)wu_e) + ulong(out_r) * ulong(a.hidden >> 1u) + ulong(tc) * 64ul;
        const device uchar* wu_s = su_u4 + ulong(out_r) * ulong(a.hidden >> 5u) + ulong(tc) * 4ul;
        acc_u += hsq4_dot_tile(wu_c, wu_s, a.scale_mode_up, tg_x[k_half]);
      } else if (a.tier_up == 23u) {
        const device uchar* wu_r = ((const device uchar*)wu_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
        acc_u += hi6_dot_tile(wu_r + ulong(tc) * 64ul, wu_r + ulong(a.hidden >> 1u) + ulong(tc) * 32ul,
                              float(su_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half]);
      } else {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        float du = pop25_ring128_dot_tile(wu_e + sg_idx * sg_words_u, tg_x[k_half], nwu, a.state_bits_up, a.cb_up, lane);
        float scu;
        if (a.scale_mode_up == 17u) {
          const uchar pb = su_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
          scu = float(su_base[out_r]) * (float(nib + 1u) * 0.0625f);
        } else {
          scu = float(su_e[tc]);
        }
        acc_u = fma(du, scu, acc_u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tg_g[k_half][r_loc] = acc_g;
  tg_u[k_half][r_loc] = acc_u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint r0 = tr * 128u;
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
      gv.x *= float(srg[lane +  0u]);
      gv.y *= float(srg[lane + 32u]);
      gv.z *= float(srg[lane + 64u]);
      gv.w *= float(srg[lane + 96u]);
    }
    if (a.tier_up == 7u || a.tier_up == 18u) {
      const device half* sru = su_base + ulong(r0);
      uv.x *= float(sru[lane +  0u]);
      uv.y *= float(sru[lane + 32u]);
      uv.z *= float(sru[lane + 64u]);
      uv.w *= float(sru[lane + 96u]);
    }
    if (a.rot_l_gate != 0u) {
      fwht128_simd4(gv, lane);
      gv.x *= signs_lg[r0 + lane +  0u];
      gv.y *= signs_lg[r0 + lane + 32u];
      gv.z *= signs_lg[r0 + lane + 64u];
      gv.w *= signs_lg[r0 + lane + 96u];
    }
    if (a.rot_l_up != 0u) {
      fwht128_simd4(uv, lane);
      uv.x *= signs_lu[r0 + lane +  0u];
      uv.y *= signs_lu[r0 + lane + 32u];
      uv.z *= signs_lu[r0 + lane + 64u];
      uv.w *= signs_lu[r0 + lane + 96u];
    }
    float4 z;
    z.x = q4_swiglu(gv.x, uv.x);
    z.y = q4_swiglu(gv.y, uv.y);
    z.z = q4_swiglu(gv.z, uv.z);
    z.w = q4_swiglu(gv.w, uv.w);
    if (a.rot_r_down != 0u) {
      z.x *= signs_rd[r0 + lane +  0u];
      z.y *= signs_rd[r0 + lane + 32u];
      z.z *= signs_rd[r0 + lane + 64u];
      z.w *= signs_rd[r0 + lane + 96u];
      fwht128_simd4(z, lane);
    }
    device half* dst = act_rot + ulong(slot_flat) * ulong(a.inter) + r0;
    dst[lane +  0u] = half(z.x);
    dst[lane + 32u] = half(z.y);
    dst[lane + 64u] = half(z.z);
    dst[lane + 96u] = half(z.w);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_moe_down(
    const device uint*  W_down      [[buffer(0)]],
    const device half*  S_down      [[buffer(1)]],
    const device half*  act_rot     [[buffer(2)]],
    const device int*   picks       [[buffer(3)]],
    const device float* signs_ld    [[buffer(4)]],
    device bfloat*      down_out    [[buffer(5)]],
    constant DownArgs&  a           [[buffer(6)]],
    uint2               gid         [[threadgroup_position_in_grid]],
    uint                tid         [[thread_index_in_threadgroup]],
    ushort              sg          [[simdgroup_index_in_threadgroup]],
    ushort              lane        [[thread_index_in_simdgroup]])
{
  const uint tr = gid.x, slot_flat = gid.y;
  const int eid = picks[slot_flat];
  if (eid < 0 || uint(eid) >= a.experts) return;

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
  const device half* ar_row = act_rot + ulong(slot_flat) * ulong(a.inter);

  const uint k_half = uint(sg) >> 2u;
  const uint r_sg   = uint(sg) & 3u;
  const uint r_loc  = r_sg * 32u + uint(lane);
  const uint out_r  = tr * 128u + r_loc;
  const ulong prq_row_seeds = ulong(a.inter >> 3u);
  threadgroup half  tg_x[2][128];
  threadgroup float tg_y[2][128];

  float acc = 0.0f;
  const uint sg_row = tr * 4u + r_sg;
  for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    const uint tc = tc_base + k_half;
    if (tc < tc_cnt) {
      tg_x[k_half][r_loc] = ar_row[tc * 128u + r_loc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tc < tc_cnt) {
      if (a.tier == 7u) {
        acc += prq_i8_dot_tile(wd_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half]);
      } else if (a.tier == 18u) {
        const device uchar* wd_c = ((const device uchar*)wd_e) + ulong(out_r) * ulong(a.inter >> 1u) + ulong(tc) * 64ul;
        const device uchar* wd_s = sd_u4 + ulong(out_r) * ulong(a.inter >> 5u) + ulong(tc) * 4ul;
        acc += hsq4_dot_tile(wd_c, wd_s, a.scale_mode, tg_x[k_half]);
      } else if (a.tier == 23u) {
        const device uchar* wd_r = ((const device uchar*)wd_e) + ulong(out_r) * ulong((a.inter >> 2u) * 3u);
        acc += hi6_dot_tile(wd_r + ulong(tc) * 64ul, wd_r + ulong(a.inter >> 1u) + ulong(tc) * 32ul,
                            float(sd_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half]);
      } else {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        float d = pop25_ring128_dot_tile(wd_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane);
        float scd;
        if (a.scale_mode == 17u) {
          const uchar pb = sd_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
          scd = float(sd_base[out_r]) * (float(nib + 1u) * 0.0625f);
        } else {
          scd = float(sd_e[tc]);
        }
        acc = fma(d, scd, acc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tg_y[k_half][r_loc] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint r0 = tr * 128u;
    float4 v = float4(tg_y[0][lane]       + tg_y[1][lane],
                      tg_y[0][lane + 32u] + tg_y[1][lane + 32u],
                      tg_y[0][lane + 64u] + tg_y[1][lane + 64u],
                      tg_y[0][lane + 96u] + tg_y[1][lane + 96u]);
    if (a.tier == 7u || a.tier == 18u) {
      const device half* srd = sd_base + ulong(r0);
      v.x *= float(srd[lane +  0u]);
      v.y *= float(srd[lane + 32u]);
      v.z *= float(srd[lane + 64u]);
      v.w *= float(srd[lane + 96u]);
    }
    if (a.rot_l != 0u) {
      fwht128_simd4(v, lane);
      v.x *= signs_ld[r0 + lane +  0u];
      v.y *= signs_ld[r0 + lane + 32u];
      v.z *= signs_ld[r0 + lane + 64u];
      v.w *= signs_ld[r0 + lane + 96u];
    }
    device bfloat* dst = down_out + ulong(slot_flat) * ulong(a.hidden) + r0;
    dst[lane +  0u] = bfloat(v.x);
    dst[lane + 32u] = bfloat(v.y);
    dst[lane + 64u] = bfloat(v.z);
    dst[lane + 96u] = bfloat(v.w);
  }
}

struct MixInvFwhtArgs { uint rows; uint hidden; uint topk; uint pad0; };

// CVQ W2 post-sum inverse FWHT-128 + D_L + gated shared add (SIOQ_TFLAG_SHARED_MOE_SEED).
[[kernel, max_total_threads_per_threadgroup(32)]] void q4_pop25_mix_inv_fwht(
    const device bfloat*     experts  [[buffer(0)]],
    const device bfloat*     weights  [[buffer(1)]],
    const device bfloat*     shared   [[buffer(2)]],
    const device bfloat*     gate     [[buffer(3)]],
    const device float*      signs_ld [[buffer(4)]],
    device bfloat*           out      [[buffer(5)]],
    constant MixInvFwhtArgs& a        [[buffer(6)]],
    uint2                    gid      [[threadgroup_position_in_grid]],
    ushort                   lane     [[thread_index_in_simdgroup]])
{
  const uint row = gid.y, c0 = gid.x * 128u;
  if (row >= a.rows || c0 + 128u > a.hidden) return;
  float4 v = float4(0.0f);
  const ulong slot0 = ulong(row) * ulong(a.topk);
  for (uint j = 0u; j < a.topk; ++j) {
    const ulong sl = slot0 + j;
    const float w = float(weights[sl]);
    const device bfloat* e = experts + sl * ulong(a.hidden) + c0;
    v.x += float(e[lane +  0u]) * w;
    v.y += float(e[lane + 32u]) * w;
    v.z += float(e[lane + 64u]) * w;
    v.w += float(e[lane + 96u]) * w;
  }
  fwht128_simd4(v, lane);
  const device float* sl = signs_ld + c0;
  v.x *= sl[lane +  0u];
  v.y *= sl[lane + 32u];
  v.z *= sl[lane + 64u];
  v.w *= sl[lane + 96u];
  const float g = float(bfloat(1.0f / (1.0f + precise::exp(-float(gate[row])))));
  const ulong base = ulong(row) * ulong(a.hidden) + c0;
  const device bfloat* sh = shared + base;
  device bfloat* dst = out + base;
  dst[lane +  0u] = bfloat(float(bfloat(v.x)) + float(bfloat(float(sh[lane +  0u]) * g)));
  dst[lane + 32u] = bfloat(float(bfloat(v.y)) + float(bfloat(float(sh[lane + 32u]) * g)));
  dst[lane + 64u] = bfloat(float(bfloat(v.z)) + float(bfloat(float(sh[lane + 64u]) * g)));
  dst[lane + 96u] = bfloat(float(bfloat(v.w)) + float(bfloat(float(sh[lane + 96u]) * g)));
}

struct Hsq4W8 { float4 lo, hi; };
struct Hsq4W16 { float4 f0, f1, f2, f3; };

// Helper: unpack 16 nibbles (1 uint2 = 1 exact G16 scale group!) into four float4s (0 allocas, 1/2 scale loads!)
__attribute__((always_inline)) inline Hsq4W16 hsq4_unpack16_f4(
    uint2 w2,
    uint g16,
    const device uchar* subs,
    uint scale_mode)
{
  const uint w0 = w2.x, w1 = w2.y;
  if (scale_mode == 14u) {
    const uint kw0 = g16 << 1u;
    const uchar sp = subs[g16 >> 1u];
    const uint sh0 = (kw0 & 3u) * 2u;
    const float fmg0 = float(2 * (4 - int((sp >> sh0) & 3u)));
    const float fmg1 = float(2 * (4 - int((sp >> (sh0 + 2u)) & 3u)));
    return Hsq4W16{
      float4(float(2 * int((w0 >>  0u) & 0x0Fu) - 15), float(2 * int((w0 >>  4u) & 0x0Fu) - 15),
             float(2 * int((w0 >>  8u) & 0x0Fu) - 15), float(2 * int((w0 >> 12u) & 0x0Fu) - 15)) * fmg0,
      float4(float(2 * int((w0 >> 16u) & 0x0Fu) - 15), float(2 * int((w0 >> 20u) & 0x0Fu) - 15),
             float(2 * int((w0 >> 24u) & 0x0Fu) - 15), float(2 * int((w0 >> 28u) & 0x0Fu) - 15)) * fmg0,
      float4(float(2 * int((w1 >>  0u) & 0x0Fu) - 15), float(2 * int((w1 >>  4u) & 0x0Fu) - 15),
             float(2 * int((w1 >>  8u) & 0x0Fu) - 15), float(2 * int((w1 >> 12u) & 0x0Fu) - 15)) * fmg1,
      float4(float(2 * int((w1 >> 16u) & 0x0Fu) - 15), float(2 * int((w1 >> 20u) & 0x0Fu) - 15),
             float(2 * int((w1 >> 24u) & 0x0Fu) - 15), float(2 * int((w1 >> 28u) & 0x0Fu) - 15)) * fmg1
    };
  } else {
    const uchar sb = subs[g16 >> 1u];
    const uint m_off = uint(((g16 & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
    const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
    return Hsq4W16{
      float4(float(rl[(w0 >>  0u) & 0x0Fu]), float(rl[(w0 >>  4u) & 0x0Fu]),
             float(rl[(w0 >>  8u) & 0x0Fu]), float(rl[(w0 >> 12u) & 0x0Fu])),
      float4(float(rl[(w0 >> 16u) & 0x0Fu]), float(rl[(w0 >> 20u) & 0x0Fu]),
             float(rl[(w0 >> 24u) & 0x0Fu]), float(rl[(w0 >> 28u) & 0x0Fu])),
      float4(float(rl[(w1 >>  0u) & 0x0Fu]), float(rl[(w1 >>  4u) & 0x0Fu]),
             float(rl[(w1 >>  8u) & 0x0Fu]), float(rl[(w1 >> 12u) & 0x0Fu])),
      float4(float(rl[(w1 >> 16u) & 0x0Fu]), float(rl[(w1 >> 20u) & 0x0Fu]),
             float(rl[(w1 >> 24u) & 0x0Fu]), float(rl[(w1 >> 28u) & 0x0Fu]))
    };
  }
}

__attribute__((always_inline)) inline float hsq4_dot16(Hsq4W16 w, const device half* xp_base) {
  const device uint4* xp = (const device uint4*)xp_base;
  const uint4 u0 = xp[0], u1 = xp[1];
  return (dot(w.f0, float4(as_type<half4>(u0.xy))) + dot(w.f1, float4(as_type<half4>(u0.zw))))
       + (dot(w.f2, float4(as_type<half4>(u1.xy))) + dot(w.f3, float4(as_type<half4>(u1.zw))));
}

// Helper: unpack 8 nibbles (1 uint32_t) of HSQ4 into two float4s (G8 uniform or G16 Gaussian, 0 allocas!)
__attribute__((always_inline)) inline Hsq4W8 hsq4_unpack8_f4(
    uint w,
    uint k_word,
    const device uchar* subs,
    uint scale_mode)
{
  if (scale_mode == 14u) {
    const uchar sp = subs[k_word >> 2u];
    const float fmg = float(2 * (4 - int((sp >> ((k_word & 3u) * 2u)) & 3u)));
    return Hsq4W8{
      float4(float(2 * int((w >>  0u) & 0x0Fu) - 15),
             float(2 * int((w >>  4u) & 0x0Fu) - 15),
             float(2 * int((w >>  8u) & 0x0Fu) - 15),
             float(2 * int((w >> 12u) & 0x0Fu) - 15)) * fmg,
      float4(float(2 * int((w >> 16u) & 0x0Fu) - 15),
             float(2 * int((w >> 20u) & 0x0Fu) - 15),
             float(2 * int((w >> 24u) & 0x0Fu) - 15),
             float(2 * int((w >> 28u) & 0x0Fu) - 15)) * fmg
    };
  } else {
    const uint g16 = k_word >> 1u;
    const uchar sb = subs[g16 >> 1u];
    const uint m_off = uint(((g16 & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
    const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
    return Hsq4W8{
      float4(float(rl[(w >>  0u) & 0x0Fu]), float(rl[(w >>  4u) & 0x0Fu]),
             float(rl[(w >>  8u) & 0x0Fu]), float(rl[(w >> 12u) & 0x0Fu])),
      float4(float(rl[(w >> 16u) & 0x0Fu]), float(rl[(w >> 20u) & 0x0Fu]),
             float(rl[(w >> 24u) & 0x0Fu]), float(rl[(w >> 28u) & 0x0Fu]))
    };
  }
}
