[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pop25_up_mma(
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
  if (eid >= a.experts || count < 8u || table[eid].w1p != nullptr) return;
  const bool w2_hot = (table[eid].w2p != nullptr);

  const uint tr = gid.x;
  const uint tc_cnt = a.hidden >> 7u;
  const uint mat = uint(sg) >> 2u;   // 0 = W1 (gate), 1 = W3 (up)
  const uint r_sg = uint(sg) & 3u;
  const uint s_bits = (mat == 0u) ? a.state_bits : a.state_bits_w3;
  const uint cb = (mat == 0u) ? a.cb_w1 : a.cb_w3;
  uint nw;
  const device uint* w_e;
  const device half* s_base;
  if (mat == 0u) {
    sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw, w_e, s_base);
  } else {
    sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw, w_e, s_base);
  }
  const ulong sg_words = ulong(nw) * 32ul;
  const uint sm_cur = (mat == 0u) ? a.scale_mode_w1 : a.scale_mode_w3;
  const uint sg_row = tr * 4u + r_sg;
  const uint out_r_lane = sg_row * 32u + uint(lane);
  const uint tid = uint(sg) * 32u + uint(lane);
  const uint r_off = tid >> 7u;
  const uint c_off = tid & 127u;
  const uint r_out0 = tr * 128u;

  struct UpLoopTg { half x[16][136]; half w[8][16][36]; };
  struct UpEpiTg  { float g[8][128]; float u[8][128]; };
  union UpTg      { UpLoopTg lp; UpEpiTg ep; };
  threadgroup UpTg tg;
  threadgroup uint  tg_rows[16];
  threadgroup float tg_wts[16];

  for (uint r0 = 0u; r0 < count; r0 += 16u) {
    const uint rn = min(16u, count - r0);
    const bool do_m1 = (rn > 8u);
    const uint load_rows = do_m1 ? 16u : 8u;
    if (tid < rn) {
      const uint p = pairs[first + r0 + tid];
      tg_rows[tid] = p / a.topk;
      tg_wts[tid] = wts[p];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc[2][4];
    #pragma clang loop unroll(full)
    for (uint ni = 0u; ni < 4u; ++ni) {
      acc[0][ni] = simdgroup_matrix<float, 8, 8>(0.0f);
      if (do_m1) acc[1][ni] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint tc = 0u; tc < tc_cnt; ++tc) {
      if (a.x_is_bf16 != 0u) {
        const device bfloat* X_bf16 = (const device bfloat*)X_rot;
        for (uint r = r_off; r < load_rows; r += 2u) {
          tg.lp.x[r][c_off] = (r < rn) ? half(float(X_bf16[ulong(tg_rows[r]) * ulong(a.hidden) + tc * 128u + c_off])) : half(0.0h);
        }
      } else {
        for (uint r = r_off; r < load_rows; r += 2u) {
          tg.lp.x[r][c_off] = (r < rn) ? X_rot[ulong(tg_rows[r]) * ulong(a.hidden) + tc * 128u + c_off] : half(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
      const half sc_h = half(sioq_trellis_scale(s_base, out_r_lane, a.inter, tr, tc, tc_cnt, sm_cur));
      const bool allow_lut = (mat == 0u) || (a.cb_w3 == a.cb_w1) || (a.cb_w1 != 1u && a.cb_w1 != 2u);
      trellis_ring128_mma_tile(w_e + sg_idx * sg_words, tg.lp.x, tg.lp.w[sg], cpt_lut12, nw, s_bits, cb, lane, do_m1, sc_h, acc, allow_lut);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint n_m = do_m1 ? 2u : 1u;
    for (uint mi = 0u; mi < n_m; ++mi) {
      #pragma clang loop unroll(full)
      for (uint ni = 0u; ni < 4u; ++ni) {
        if (mat == 0u) {
          simdgroup_store(acc[mi][ni], &tg.ep.g[0][r_sg * 32u + ni * 8u], 128u, ulong2(0, 0), false);
        } else {
          simdgroup_store(acc[mi][ni], &tg.ep.u[0][r_sg * 32u + ni * 8u], 128u, ulong2(0, 0), false);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint r_sub = uint(sg);
      const uint r = mi * 8u + r_sub;
      if (r < rn) {
        const float wt = tg_wts[r];
        float4 gv = float4(tg.ep.g[r_sub][lane +  0u],
                           tg.ep.g[r_sub][lane + 32u],
                           tg.ep.g[r_sub][lane + 64u],
                           tg.ep.g[r_sub][lane + 96u]);
        float4 uv = float4(tg.ep.u[r_sub][lane +  0u],
                           tg.ep.u[r_sub][lane + 32u],
                           tg.ep.u[r_sub][lane + 64u],
                           tg.ep.u[r_sub][lane + 96u]);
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
}

// Tiled simdgroup_matrix (BM=16, BN=32/sg, BK=16, 256 threads with 2-way K split across sg 0..3 and sg 4..7).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pop25_down_mma(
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
  if (eid >= a.experts || count < 8u || table[eid].w2p != nullptr) return;

  const uint tr = gid.x;
  const uint tc_cnt = a.inter >> 7u;
  uint nw;
  const device uint* w2_e;
  const device half* s2_base;
  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
  const ulong sg_words = ulong(nw) * 32ul;
  const uint k_half = uint(sg) >> 2u;
  const uint r_sg = uint(sg) & 3u;
  const uint r_loc = r_sg * 32u + uint(lane);
  const uint sg_row = tr * 4u + r_sg;
  const uint out_r_lane = sg_row * 32u + uint(lane);
  const uint r_out0 = tr * 128u;

  struct DnLoopTg { half x[2][16][136]; half w[8][16][36]; };
  union DnTg      { DnLoopTg lp; float y[2][8][128]; };
  threadgroup DnTg tg;

  for (uint r0 = 0u; r0 < count; r0 += 16u) {
    const uint rn = min(16u, count - r0);
    const bool do_m1 = (rn > 8u);
    const uint load_rows = do_m1 ? 16u : 8u;

    simdgroup_matrix<float, 8, 8> acc[2][4];
    #pragma clang loop unroll(full)
    for (uint ni = 0u; ni < 4u; ++ni) {
      acc[0][ni] = simdgroup_matrix<float, 8, 8>(0.0f);
      if (do_m1) acc[1][ni] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
      const uint tc = tc_base + k_half;
      if (tc < tc_cnt) {
        for (uint r = 0u; r < load_rows; ++r) {
          tg.lp.x[k_half][r][r_loc] = (r < rn) ? act_rot[ulong(first + r0 + r) * ulong(a.inter) + tc * 128u + r_loc] : half(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tc < tc_cnt) {
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        const half sc_h = half(sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr, tc, tc_cnt, a.scale_mode));
        trellis_ring128_mma_tile(w2_e + sg_idx * sg_words, tg.lp.x[k_half], tg.lp.w[sg], cpt_lut12, nw, a.state_bits, a.cb, lane, do_m1, sc_h, acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint n_m = do_m1 ? 2u : 1u;
    for (uint mi = 0u; mi < n_m; ++mi) {
      #pragma clang loop unroll(full)
      for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_store(acc[mi][ni], &tg.y[k_half][0][r_sg * 32u + ni * 8u], 128u, ulong2(0, 0), false);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint r_sub = uint(sg);
      const uint r = mi * 8u + r_sub;
      if (r < rn) {
        float4 v = float4(tg.y[0][r_sub][lane +  0u] + tg.y[1][r_sub][lane +  0u],
                          tg.y[0][r_sub][lane + 32u] + tg.y[1][r_sub][lane + 32u],
                          tg.y[0][r_sub][lane + 64u] + tg.y[1][r_sub][lane + 64u],
                          tg.y[0][r_sub][lane + 96u] + tg.y[1][r_sub][lane + 96u]);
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
}

// Pure-register CPT-I8 12-bit trellis words up to 4.0 bpw (NW=16, ZERO stack allocas!).
