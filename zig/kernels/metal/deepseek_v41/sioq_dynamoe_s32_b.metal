[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_up_dec_s32_f16(
    const device uint*       W1          [[buffer(0)]],
    const device half*       S1          [[buffer(1)]],
    const device uint*       W3          [[buffer(2)]],
    const device half*       S3          [[buffer(3)]],
    const device half*       X_rot       [[buffer(4)]],
    const device ExpertPtrs* table       [[buffer(5)]],
    const device uint*       slots       [[buffer(6)]],
    const device uint*       nslots      [[buffer(7)]],
    const device uint*       pairs       [[buffer(8)]],
    const device float*      wts         [[buffer(9)]],
    const device float*      signs_l1    [[buffer(10)]],
    const device float*      signs_l3    [[buffer(11)]],
    const device float*      signs_r2    [[buffer(12)]],
    device half*             act_rot     [[buffer(13)]],
    constant UpArgs&         a           [[buffer(14)]],
    constant half*           cpt_lut12   [[buffer(15)]],
    device bfloat*           hot_act     [[buffer(16)]],
    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    uint2                    gid         [[threadgroup_position_in_grid]],
    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    ushort                   lane        [[thread_index_in_simdgroup]])
{
  (void)signs_l1; (void)signs_l3; (void)signs_r2;
  if (gid.y >= nslots[0]) return;
  const uint eid   = slots[3u * gid.y + 0u];
  const uint first = slots[3u * gid.y + 1u];
  const uint count = slots[3u * gid.y + 2u];
  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w1p != nullptr) return;
  const bool w2_hot = (table[eid].w2p != nullptr);

  const uint tid = uint(sg) * 32u + uint(lane);
  const uint sg_row = gid.x;
  const uint tr = sg_row >> 2u;
  const uint out_r = sg_row * 32u + uint(lane);
  const uint tc_cnt = a.hidden >> 7u;
  uint nw1, nw3;
  const device uint* w1_e; const device uint* w3_e;
  const device half* s1_base; const device half* s3_base;
  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
  const ulong sg_words_1 = ulong(nw1) * 32ul;
  const ulong sg_words_3 = ulong(nw3) * 32ul;

  union S32UpTg {
    half  x[4][4][128];
    struct { float g[4][4][32]; float u[4][4][32]; } red;
  };
  threadgroup S32UpTg tg;
  threadgroup uint tg_rows[4];

  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    const uint rn = min(4u, count - r0);
    if (tid < 4u) tg_rows[tid] = pairs[first + r0 + min(tid, rn - 1u)] / a.topk;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc_g = float4(0.0f);
    float4 acc_u = float4(0.0f);

    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 4u) {
      const uint tc = tc_base + uint(sg);
      if (tc < tc_cnt) {
        const uint c0 = uint(lane) * 4u;
        for (uint r = 0u; r < rn; ++r) {
          const ulong x_off = ulong(tg_rows[r]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(c0);
          if (a.x_is_bf16 != 0u) {
            const bfloat4 bf4 = *(const device bfloat4*)((const device bfloat*)X_rot + x_off);
            *(threadgroup half4*)(&tg.x[sg][r][c0]) = half4(bf4);
          } else {
            *(threadgroup half4*)(&tg.x[sg][r][c0]) = *(const device half4*)(X_rot + x_off);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        const float sc1 = sioq_trellis_scale(s1_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w1);
        const float sc3 = sioq_trellis_scale(s3_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w3);
        if (rn == 1u) {
          const float4 dg = cpt_s32_dot_rn<half, 1u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12, nw1, lane);
          const float4 du = cpt_s32_dot_rn<half, 1u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12, nw3, lane);
          acc_g.x = fma(dg.x, sc1, acc_g.x);
          acc_u.x = fma(du.x, sc3, acc_u.x);
        } else if (rn == 2u) {
          const float4 dg = cpt_s32_dot_rn<half, 2u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12, nw1, lane);
          const float4 du = cpt_s32_dot_rn<half, 2u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12, nw3, lane);
          acc_g.xy = fma(dg.xy, sc1, acc_g.xy);
          acc_u.xy = fma(du.xy, sc3, acc_u.xy);
        } else if (rn == 3u) {
          const float4 dg = cpt_s32_dot_rn<half, 3u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12, nw1, lane);
          const float4 du = cpt_s32_dot_rn<half, 3u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12, nw3, lane);
          acc_g.xyz = fma(dg.xyz, sc1, acc_g.xyz);
          acc_u.xyz = fma(du.xyz, sc3, acc_u.xyz);
        } else {
          const float4 dg = cpt_s32_dot_rn<half, 4u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12, nw1, lane);
          const float4 du = cpt_s32_dot_rn<half, 4u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12, nw3, lane);
          acc_g = fma(dg, sc1, acc_g);
          acc_u = fma(du, sc3, acc_u);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (0u < rn) { tg.red.g[sg][0][lane] = acc_g.x; tg.red.u[sg][0][lane] = acc_u.x; }
    if (1u < rn) { tg.red.g[sg][1][lane] = acc_g.y; tg.red.u[sg][1][lane] = acc_u.y; }
    if (2u < rn) { tg.red.g[sg][2][lane] = acc_g.z; tg.red.u[sg][2][lane] = acc_u.z; }
    if (3u < rn) { tg.red.g[sg][3][lane] = acc_g.w; tg.red.u[sg][3][lane] = acc_u.w; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < rn) {
      const uint r = uint(sg);
      const float gv = (tg.red.g[0][r][lane] + tg.red.g[1][r][lane]) + (tg.red.g[2][r][lane] + tg.red.g[3][r][lane]);
      const float uv = (tg.red.u[0][r][lane] + tg.red.u[1][r][lane]) + (tg.red.u[2][r][lane] + tg.red.u[3][r][lane]);
      const float wt = wts[pairs[first + r0 + r]];
      const float z = ds_swiglu_weighted(gv, uv, a.limit, wt);
      const ulong off_a = ulong(first + r0 + r) * ulong(a.inter) + out_r;
      if (w2_hot) hot_act[off_a] = bfloat(z);
      else        act_rot[off_a] = half(z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stripe32 CurveTQ ROT_NONE fast decode down projection for CPT-FP8 (8 KB constant half* LUT, 0 char truncation!)
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_down_dec_s32_f16(
    const device uint*       W2          [[buffer(0)]],
    const device half*       S2          [[buffer(1)]],
    const device half*       act_rot     [[buffer(2)]],
    const device ExpertPtrs* table       [[buffer(3)]],
    const device uint*       slots       [[buffer(4)]],
    const device uint*       nslots      [[buffer(5)]],
    const device float*      signs_l2    [[buffer(6)]],
    device bfloat*           eout        [[buffer(7)]],
    constant DownArgs&       a           [[buffer(8)]],
    constant half*           cpt_lut12   [[buffer(9)]],
    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
    uint2                    gid         [[threadgroup_position_in_grid]],
    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    ushort                   lane        [[thread_index_in_simdgroup]])
{
  (void)signs_l2;
  if (gid.y >= nslots[0]) return;
  const uint eid   = slots[3u * gid.y + 0u];
  const uint first = slots[3u * gid.y + 1u];
  const uint count = slots[3u * gid.y + 2u];
  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w2p != nullptr) return;

  const uint sg_row = gid.x;
  const uint tr = sg_row >> 2u;
  const uint out_r = sg_row * 32u + uint(lane);
  const uint tc_cnt = a.inter >> 7u;
  uint nw;
  const device uint* w2_e;
  const device half* s2_base;
  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
  const ulong sg_words = ulong(nw) * 32ul;

  union S32DnTg {
    half  x[4][4][128];
    float y[4][4][32];
  };
  threadgroup S32DnTg tg;

  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    const uint rn = min(4u, count - r0);
    float4 acc = float4(0.0f);

    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 4u) {
      const uint tc = tc_base + uint(sg);
      if (tc < tc_cnt) {
        const uint c0 = uint(lane) * 4u;
        for (uint r = 0u; r < rn; ++r) {
          *(threadgroup half4*)(&tg.x[sg][r][c0]) = *(const device half4*)(act_rot + ulong(first + r0 + r) * ulong(a.inter) + ulong(tc) * 128ul + ulong(c0));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
        const float sc2 = sioq_trellis_scale(s2_base, out_r, a.hidden, tr, tc, tc_cnt, a.scale_mode);
        if (rn == 1u) {
          const float4 d = cpt_s32_dot_rn<half, 1u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12, nw, lane);
          acc.x = fma(d.x, sc2, acc.x);
        } else if (rn == 2u) {
          const float4 d = cpt_s32_dot_rn<half, 2u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12, nw, lane);
          acc.xy = fma(d.xy, sc2, acc.xy);
        } else if (rn == 3u) {
          const float4 d = cpt_s32_dot_rn<half, 3u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12, nw, lane);
          acc.xyz = fma(d.xyz, sc2, acc.xyz);
        } else {
          const float4 d = cpt_s32_dot_rn<half, 4u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12, nw, lane);
          acc = fma(d, sc2, acc);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (0u < rn) tg.y[sg][0][lane] = acc.x;
    if (1u < rn) tg.y[sg][1][lane] = acc.y;
    if (2u < rn) tg.y[sg][2][lane] = acc.z;
    if (3u < rn) tg.y[sg][3][lane] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < rn) {
      const uint r = uint(sg);
      const float v = (tg.y[0][r][lane] + tg.y[1][r][lane]) + (tg.y[2][r][lane] + tg.y[3][r][lane]);
      eout[ulong(first + r0 + r) * ulong(a.hidden) + out_r] = bfloat(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// W2 Amortized post-sum MoE output inverse-FWHT (prefill): applies 1x inverse FWHT-128 + signs_l2 in-place on FP32
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_pop25_inv_fwht_yr(
    device float*            yr       [[buffer(0)]],
    const device float*      signs_l2 [[buffer(1)]],
    constant InvFwhtYrArgs&  a        [[buffer(2)]],
    uint2                    gid      [[threadgroup_position_in_grid]],
    ushort                   lane     [[thread_index_in_simdgroup]])
{
  const uint row = gid.y, c0 = gid.x * 128u;
  if (row >= a.rows) return;
  device float* p = yr + ulong(row) * ulong(a.hidden) + c0;
  float4 v = float4(p[lane + 0u], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
  fwht128_simd4(v, lane);
  const device float* sl = signs_l2 + c0;
  p[lane +  0u] = v.x * sl[lane +  0u];
  p[lane + 32u] = v.y * sl[lane + 32u];
  p[lane + 64u] = v.z * sl[lane + 64u];
  p[lane + 96u] = v.w * sl[lane + 96u];
}

// W2 Amortized post-sum MoE output combine + single inverse-FWHT (decode): Sums topk rotated expert partials in Kimi
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_pop25_combine_inv_fwht(
    const device bfloat*      eout     [[buffer(0)]],
    const device uint*        where    [[buffer(1)]],
    const device uint*        ids      [[buffer(2)]],
    const device float*       signs_l2 [[buffer(3)]],
    device bfloat*            out_bf16 [[buffer(4)]],
    constant CombInvFwhtArgs& a        [[buffer(5)]],
    uint2                     gid      [[threadgroup_position_in_grid]],
    ushort                    lane     [[thread_index_in_simdgroup]])
{
  const uint row = gid.y, c0 = gid.x * 128u;
  if (row >= a.rows) return;
  float4 part[8];
  #pragma clang loop unroll(full)
  for (uint g = 0u; g < 8u; ++g) part[g] = float4(0.0f);
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pos = where[row * a.topk + k];
    if (pos == 0xFFFFFFFFu) continue;
    const uint grp = ids[row * a.topk + k] / a.per_group;
    const device bfloat* src = eout + ulong(pos) * ulong(a.hidden) + c0;
    part[grp] += float4(float(src[lane + 0u]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
  }
  for (uint w = 8u; w > 1u; w >>= 1u) {
    for (uint i = 0u; i < (w >> 1u); ++i) part[i] = part[2u * i] + part[2u * i + 1u];
  }
  float4 v = part[0];
  fwht128_simd4(v, lane);
  const device float* sl = signs_l2 + c0;
  device bfloat* dst = out_bf16 + ulong(row) * ulong(a.hidden) + c0;
  dst[lane +  0u] = bfloat(v.x * sl[lane +  0u]);
  dst[lane + 32u] = bfloat(v.y * sl[lane + 32u]);
  dst[lane + 64u] = bfloat(v.z * sl[lane + 64u]);
  dst[lane + 96u] = bfloat(v.w * sl[lane + 96u]);
}

// Lightweight per-layer routing telemetry tally for DynaMoE controller.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dynamoe_tally(
    const device uint*  slots  [[buffer(0)]],
    const device uint*  nslots [[buffer(1)]],
    device atomic_uint* tally  [[buffer(2)]],
    constant TallyArgs& a      [[buffer(3)]],
    uint tid                   [[thread_index_in_threadgroup]])
{
  const uint n = nslots[0];
  for (uint i = tid; i < n; i += 256u) {
    const uint eid = slots[3u * i + 0u];
    const uint cnt = slots[3u * i + 2u];
    if (eid < a.experts && cnt > 0u) {
      atomic_fetch_add_explicit(&tally[a.layer * a.experts + eid], cnt, memory_order_relaxed);
    }
  }
}
