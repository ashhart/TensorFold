[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_pop25_fwht_x(
    const device bfloat* X     [[buffer(0)]],
    const device float* signsR [[buffer(1)]],
    device half* X_rot         [[buffer(2)]],
    constant FwhtArgs& a       [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]])
{
  const uint row = gid.y, c0 = gid.x * 128u;
  if (row >= a.rows) return;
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

// Cold POP25/CPT-I8/PRQ-I8 gate+up + exact DeepSeek clamped SwiGLU * route_weight -> act_rot (FP16, pair-indexed).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pop25_up(
    const device uint*       W1        [[buffer(0)]],
    const device half*       S1        [[buffer(1)]],
    const device uint*       W3        [[buffer(2)]],
    const device half*       S3        [[buffer(3)]],
    const device half*       X_rot     [[buffer(4)]],
    const device ExpertPtrs* table     [[buffer(5)]],
    const device uint*       slots     [[buffer(6)]],
    const device uint*       nslots    [[buffer(7)]],
    const device uint*       pairs     [[buffer(8)]],
    const device float*      wts       [[buffer(9)]],
    const device float*      signs_l1  [[buffer(10)]],
    const device float*      signs_l3  [[buffer(11)]],
    const device float*      signs_r2  [[buffer(12)]],
    device half*             act_rot   [[buffer(13)]],
    constant UpArgs&         a         [[buffer(14)]],
    const device half*       cpt_lut12 [[buffer(15)]],
    device bfloat*           hot_act   [[buffer(16)]],
    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    uint2                    gid       [[threadgroup_position_in_grid]],
    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    ushort                   lane      [[thread_index_in_simdgroup]])
{
  if (gid.y >= nslots[0]) return;
  const uint eid   = slots[3u * gid.y + 0u];
  const uint first = slots[3u * gid.y + 1u];
  const uint count = slots[3u * gid.y + 2u];
  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w1p != nullptr) return;
  const bool w2_hot = (table[eid].w2p != nullptr);

  const uint tr = gid.x;
  const uint tc_cnt = a.hidden >> 7u;
  uint nw1, nw3;
  const device uint* w1_e; const device uint* w3_e;
  const device half* s1_base; const device half* s3_base;
  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
  const ulong sg_words_1 = ulong(nw1) * 32ul;
  const ulong sg_words_3 = ulong(nw3) * 32ul;
  const device ushort* w1_prq_e = (const device ushort*)w1_e;
  const device ushort* w3_prq_e = (const device ushort*)w3_e;
  const device half* s1_e = s1_base + ulong(tr) * ulong(tc_cnt);
  const device half* s3_e = s3_base + ulong(tr) * ulong(tc_cnt);

  const uint k_half = uint(sg) >> 2u;
  const uint r_sg   = uint(sg) & 3u;
  const uint r_loc  = r_sg * 32u + uint(lane);
  const uint out_r  = tr * 128u + r_loc;
  const uint sg_row = tr * 4u + r_sg;
  const ulong prq_row_seeds = ulong(a.hidden >> 3u);

  threadgroup half  tg_x[2][8][128];
  threadgroup float tg_g[2][8][128];
  threadgroup float tg_u[2][8][128];

  for (uint r0 = 0u; r0 < count; r0 += 8u) {
    const uint rn = min(8u, count - r0);
    uint rows_idx[8];
    for (uint r = 0u; r < 8u; ++r) {
      rows_idx[r] = pairs[first + r0 + min(r, rn - 1u)] / a.topk;
    }
    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
      const uint tc = tc_base + k_half;
      if (tc < tc_cnt) {
        if (a.x_is_bf16 != 0u) {
          const device bfloat* X_bf16 = (const device bfloat*)X_rot;
          for (uint r = 0u; r < rn; ++r) {
            tg_x[k_half][r][r_loc] = half(float(X_bf16[ulong(rows_idx[r]) * ulong(a.hidden) + tc * 128u + r_loc]));
          }
        } else {
          for (uint r = 0u; r < rn; ++r) {
            tg_x[k_half][r][r_loc] = X_rot[ulong(rows_idx[r]) * ulong(a.hidden) + tc * 128u + r_loc];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tc < tc_cnt) {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        const float sc1 = (a.tier_w1 == 7u) ? 1.0f : sioq_trellis_scale(s1_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w1);
        const float sc3 = (a.tier_w3 == 7u) ? 1.0f : sioq_trellis_scale(s3_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w3);
        const bool allow_lut_w3 = (a.cb_w3 == a.cb_w1) || (a.cb_w1 != 1u && a.cb_w1 != 2u);
        if (rn == 1u) {
          float dg[1], du[1];
          if (a.tier_w1 == 7u) {
            prq_i8_dot_tile_rn<1u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
            acc_g[0] += dg[0];
          } else {
            pop25_ring128_dot_tile_rn<1u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg, true);
            acc_g[0] = fma(dg[0], sc1, acc_g[0]);
          }
          if (a.tier_w3 == 7u) {
            prq_i8_dot_tile_rn<1u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
            acc_u[0] += du[0];
          } else {
            pop25_ring128_dot_tile_rn<1u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du, allow_lut_w3);
            acc_u[0] = fma(du[0], sc3, acc_u[0]);
          }
        } else if (rn == 2u) {
          float dg[2], du[2];
          if (a.tier_w1 == 7u) {
            prq_i8_dot_tile_rn<2u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
            for (uint r = 0u; r < 2u; ++r) acc_g[r] += dg[r];
          } else {
            pop25_ring128_dot_tile_rn<2u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg, true);
            for (uint r = 0u; r < 2u; ++r) acc_g[r] = fma(dg[r], sc1, acc_g[r]);
          }
          if (a.tier_w3 == 7u) {
            prq_i8_dot_tile_rn<2u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
            for (uint r = 0u; r < 2u; ++r) acc_u[r] += du[r];
          } else {
            pop25_ring128_dot_tile_rn<2u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du, allow_lut_w3);
            for (uint r = 0u; r < 2u; ++r) acc_u[r] = fma(du[r], sc3, acc_u[r]);
          }
        } else if (rn <= 4u) {
          float dg[4], du[4];
          if (a.tier_w1 == 7u) {
            prq_i8_dot_tile_rn<4u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
            for (uint r = 0u; r < 4u; ++r) acc_g[r] += dg[r];
          } else {
            pop25_ring128_dot_tile_rn<4u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg, true);
            for (uint r = 0u; r < 4u; ++r) acc_g[r] = fma(dg[r], sc1, acc_g[r]);
          }
          if (a.tier_w3 == 7u) {
            prq_i8_dot_tile_rn<4u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
            for (uint r = 0u; r < 4u; ++r) acc_u[r] += du[r];
          } else {
            pop25_ring128_dot_tile_rn<4u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du, allow_lut_w3);
            for (uint r = 0u; r < 4u; ++r) acc_u[r] = fma(du[r], sc3, acc_u[r]);
          }
        } else {
          float dg[8], du[8];
          if (a.tier_w1 == 7u) {
            prq_i8_dot_tile_rn<8u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
            for (uint r = 0u; r < 8u; ++r) acc_g[r] += dg[r];
          } else {
            pop25_ring128_dot_tile_rn<8u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg, true);
            for (uint r = 0u; r < 8u; ++r) acc_g[r] = fma(dg[r], sc1, acc_g[r]);
          }
          if (a.tier_w3 == 7u) {
            prq_i8_dot_tile_rn<8u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
            for (uint r = 0u; r < 8u; ++r) acc_u[r] += du[r];
          } else {
            pop25_ring128_dot_tile_rn<8u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du, allow_lut_w3);
            for (uint r = 0u; r < 8u; ++r) acc_u[r] = fma(du[r], sc3, acc_u[r]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < rn; ++r) {
      tg_g[k_half][r][r_loc] = acc_g[r];
      tg_u[k_half][r][r_loc] = acc_u[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < rn) {
      const uint r = uint(sg);
      const uint r_out0 = tr * 128u;
      const float wt = wts[pairs[first + r0 + r]];
      float4 gv = float4(tg_g[0][r][lane]       + tg_g[1][r][lane],
                         tg_g[0][r][lane + 32u] + tg_g[1][r][lane + 32u],
                         tg_g[0][r][lane + 64u] + tg_g[1][r][lane + 64u],
                         tg_g[0][r][lane + 96u] + tg_g[1][r][lane + 96u]);
      float4 uv = float4(tg_u[0][r][lane]       + tg_u[1][r][lane],
                         tg_u[0][r][lane + 32u] + tg_u[1][r][lane + 32u],
                         tg_u[0][r][lane + 64u] + tg_u[1][r][lane + 64u],
                         tg_u[0][r][lane + 96u] + tg_u[1][r][lane + 96u]);
      if (a.tier_w1 == 7u) {
        const device half* sr1 = s1_base + ulong(r_out0);
        gv.x *= float(sr1[lane +  0u]);
        gv.y *= float(sr1[lane + 32u]);
        gv.z *= float(sr1[lane + 64u]);
        gv.w *= float(sr1[lane + 96u]);
      }
      if (a.tier_w3 == 7u) {
        const device half* sr3 = s3_base + ulong(r_out0);
        uv.x *= float(sr3[lane +  0u]);
        uv.y *= float(sr3[lane + 32u]);
        uv.z *= float(sr3[lane + 64u]);
        uv.w *= float(sr3[lane + 96u]);
      }
      if (a.rot_l_w1 != 0u) {
        fwht128_simd4(gv, lane);
        gv.x *= signs_l1[r_out0 + lane +  0u];
        gv.y *= signs_l1[r_out0 + lane + 32u];
        gv.z *= signs_l1[r_out0 + lane + 64u];
        gv.w *= signs_l1[r_out0 + lane + 96u];
      }
      if (a.rot_l_w3 != 0u) {
        fwht128_simd4(uv, lane);
        uv.x *= signs_l3[r_out0 + lane +  0u];
        uv.y *= signs_l3[r_out0 + lane + 32u];
        uv.z *= signs_l3[r_out0 + lane + 64u];
        uv.w *= signs_l3[r_out0 + lane + 96u];
      }
      float4 z;
      z.x = ds_swiglu_weighted(gv.x, uv.x, a.limit, wt);
      z.y = ds_swiglu_weighted(gv.y, uv.y, a.limit, wt);
      z.z = ds_swiglu_weighted(gv.z, uv.z, a.limit, wt);
      z.w = ds_swiglu_weighted(gv.w, uv.w, a.limit, wt);
      if (w2_hot) {
        device bfloat* hdst = hot_act + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
        hdst[lane +  0u] = bfloat(z.x);
        hdst[lane + 32u] = bfloat(z.y);
        hdst[lane + 64u] = bfloat(z.z);
        hdst[lane + 96u] = bfloat(z.w);
      } else {
        if (a.rot_r_w2 != 0u) {
          z.x *= signs_r2[r_out0 + lane +  0u];
          z.y *= signs_r2[r_out0 + lane + 32u];
          z.z *= signs_r2[r_out0 + lane + 64u];
          z.w *= signs_r2[r_out0 + lane + 96u];
          fwht128_simd4(z, lane);
        }
        device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
        dst[lane +  0u] = half(z.x);
        dst[lane + 32u] = half(z.y);
        dst[lane + 64u] = half(z.z);
        dst[lane + 96u] = half(z.w);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Cold POP25/CPT-I8/PRQ-I8 down projection -> shared `eout` (BF16, pair-indexed). Skips hot experts where table[e].w2p
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pop25_down(
    const device uint*       W2        [[buffer(0)]],
    const device half*       S2        [[buffer(1)]],
    const device half*       act_rot   [[buffer(2)]],
    const device ExpertPtrs* table     [[buffer(3)]],
    const device uint*       slots     [[buffer(4)]],
    const device uint*       nslots    [[buffer(5)]],
    const device float*      signs_l2  [[buffer(6)]],
    device bfloat*           eout      [[buffer(7)]],
    constant DownArgs&       a         [[buffer(8)]],
    const device half*       cpt_lut12 [[buffer(9)]],
    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
    uint2                    gid       [[threadgroup_position_in_grid]],
    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    ushort                   lane      [[thread_index_in_simdgroup]])
{
  if (gid.y >= nslots[0]) return;
  const uint eid   = slots[3u * gid.y + 0u];
  const uint first = slots[3u * gid.y + 1u];
  const uint count = slots[3u * gid.y + 2u];
  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w2p != nullptr) return;

  const uint tr = gid.x;
  const uint tc_cnt = a.inter >> 7u;
  uint nw;
  const device uint* w2_e;
  const device half* s2_base;
  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
  const ulong sg_words = ulong(nw) * 32ul;
  const device ushort* w2_prq_e = (const device ushort*)w2_e;
  const device half* s2_e = s2_base + ulong(tr) * ulong(tc_cnt);

  const uint k_half = uint(sg) >> 2u;
  const uint r_sg   = uint(sg) & 3u;
  const uint r_loc  = r_sg * 32u + uint(lane);
  const uint out_r  = tr * 128u + r_loc;
  const uint sg_row = tr * 4u + r_sg;
  const ulong prq_row_seeds = ulong(a.inter >> 3u);

  threadgroup half  tg_x[2][8][128];
  threadgroup float tg_y[2][8][128];

  for (uint r0 = 0u; r0 < count; r0 += 8u) {
    const uint rn = min(8u, count - r0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
      const uint tc = tc_base + k_half;
      if (tc < tc_cnt) {
        for (uint r = 0u; r < rn; ++r) {
          tg_x[k_half][r][r_loc] = act_rot[ulong(first + r0 + r) * ulong(a.inter) + tc * 128u + r_loc];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tc < tc_cnt) {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        const float sc2 = (a.tier == 7u) ? 1.0f : sioq_trellis_scale(s2_base, out_r, a.hidden, tr, tc, tc_cnt, a.scale_mode);
        if (rn == 1u) {
          float d[1];
          if (a.tier == 7u) {
            prq_i8_dot_tile_rn<1u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
            acc[0] += d[0];
          } else {
            pop25_ring128_dot_tile_rn<1u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
            acc[0] = fma(d[0], sc2, acc[0]);
          }
        } else if (rn == 2u) {
          float d[2];
          if (a.tier == 7u) {
            prq_i8_dot_tile_rn<2u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
            for (uint r = 0u; r < 2u; ++r) acc[r] += d[r];
          } else {
            pop25_ring128_dot_tile_rn<2u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
            for (uint r = 0u; r < 2u; ++r) acc[r] = fma(d[r], sc2, acc[r]);
          }
        } else if (rn <= 4u) {
          float d[4];
          if (a.tier == 7u) {
            prq_i8_dot_tile_rn<4u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
            for (uint r = 0u; r < 4u; ++r) acc[r] += d[r];
          } else {
            pop25_ring128_dot_tile_rn<4u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
            for (uint r = 0u; r < 4u; ++r) acc[r] = fma(d[r], sc2, acc[r]);
          }
        } else {
          float d[8];
          if (a.tier == 7u) {
            prq_i8_dot_tile_rn<8u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
            for (uint r = 0u; r < 8u; ++r) acc[r] += d[r];
          } else {
            pop25_ring128_dot_tile_rn<8u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
            for (uint r = 0u; r < 8u; ++r) acc[r] = fma(d[r], sc2, acc[r]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < rn; ++r) tg_y[k_half][r][r_loc] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < rn) {
      const uint r = uint(sg);
      const uint r_out0 = tr * 128u;
      float4 v = float4(tg_y[0][r][lane]       + tg_y[1][r][lane],
                        tg_y[0][r][lane + 32u] + tg_y[1][r][lane + 32u],
                        tg_y[0][r][lane + 64u] + tg_y[1][r][lane + 64u],
                        tg_y[0][r][lane + 96u] + tg_y[1][r][lane + 96u]);
      if (a.tier == 7u) {
        const device half* sr2 = s2_base + ulong(r_out0);
        v.x *= float(sr2[lane +  0u]);
        v.y *= float(sr2[lane + 32u]);
        v.z *= float(sr2[lane + 64u]);
        v.w *= float(sr2[lane + 96u]);
      }
      if (a.rot_l != 0u) {
        fwht128_simd4(v, lane);
        v.x *= signs_l2[r_out0 + lane +  0u];
        v.y *= signs_l2[r_out0 + lane + 32u];
        v.z *= signs_l2[r_out0 + lane + 64u];
        v.w *= signs_l2[r_out0 + lane + 96u];
      }
      device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
      dst[lane +  0u] = bfloat(v.x);
      dst[lane + 32u] = bfloat(v.y);
      dst[lane + 64u] = bfloat(v.z);
      dst[lane + 96u] = bfloat(v.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Tiled simdgroup_matrix (BM=16, BN=32/sg, BK=16, 256 threads: sg 0..3 = W1, sg 4..7 = W3 in parallel!).
