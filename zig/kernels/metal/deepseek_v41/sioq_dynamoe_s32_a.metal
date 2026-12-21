inline float4 cpt_s32_dot_fast_rn(
    const device uint* sg_ptr,
    const threadgroup half (&tg_x)[4][128],
    constant LutT* lut,
    ushort lane)
{
  const CptWords w = cpt_load_words<NW>(sg_ptr, lane);
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };
  float4 acc = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint g = 0u; g < 32u; ++g) {
    uint base_eb = g * STEP4;
    float4 w4;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      base_eb += P[j];
      const uint bp = TOTAL_BITS - base_eb;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint w0 = (wi < 4u) ? w.a[wi] : (wi < 8u) ? w.b[wi - 4u] : (wi < 12u) ? w.c[wi - 8u] : w.d[wi - 12u];
      uint val = w0 >> bo;
      if (bo > 20u) {
        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
        uint w1 = (wi1 < 4u) ? w.a[wi1] : (wi1 < 8u) ? w.b[wi1 - 4u] : (wi1 < 12u) ? w.c[wi1 - 8u] : w.d[wi1 - 12u];
        val |= w1 << (32u - bo);
      }
      w4[j] = float(lut[val & 4095u]);
    }
    const float4 x0 = float4(*(const threadgroup half4*)(&tg_x[0][g * 4u]));
    acc.x += dot(w4, x0);
    if constexpr (RN >= 2u) {
      const float4 x1 = float4(*(const threadgroup half4*)(&tg_x[1][g * 4u]));
      acc.y += dot(w4, x1);
    }
    if constexpr (RN >= 3u) {
      const float4 x2 = float4(*(const threadgroup half4*)(&tg_x[2][g * 4u]));
      acc.z += dot(w4, x2);
    }
    if constexpr (RN >= 4u) {
      const float4 x3 = float4(*(const threadgroup half4*)(&tg_x[3][g * 4u]));
      acc.w += dot(w4, x3);
    }
  }
  return acc;
}

template <typename LutT, uint RN>
inline float4 cpt_s32_dot_rn(
    const device uint* sg_ptr,
    const threadgroup half (&tg_x)[4][128],
    constant LutT* lut,
    uint nw,
    ushort lane)
{
  switch (nw) {
    case  8u: return cpt_s32_dot_fast_rn<LutT,  8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, tg_x, lut, lane);
    case  9u: return cpt_s32_dot_fast_rn<LutT,  9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, tg_x, lut, lane);
    case 10u: return cpt_s32_dot_fast_rn<LutT, 10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, tg_x, lut, lane);
    case 11u: return cpt_s32_dot_fast_rn<LutT, 11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, tg_x, lut, lane);
    case 12u: return cpt_s32_dot_fast_rn<LutT, 12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, tg_x, lut, lane);
    case 13u: return cpt_s32_dot_fast_rn<LutT, 13u, 3u, 3u, 3u, 4u, RN>(sg_ptr, tg_x, lut, lane);
    case 14u: return cpt_s32_dot_fast_rn<LutT, 14u, 3u, 4u, 3u, 4u, RN>(sg_ptr, tg_x, lut, lane);
    case 16u: return cpt_s32_dot_fast_rn<LutT, 16u, 4u, 4u, 4u, 4u, RN>(sg_ptr, tg_x, lut, lane);
    default:  return float4(0.0f);
  }
}

// Stripe32 CurveTQ ROT_NONE fast decode up+gate+SwiGLU: Grid: (inter/32, max_slots, 1), 4-way K-split, ONLY 4 KB TG
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_up_dec_s32(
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
    constant char*           cpt_lut12_i8[[buffer(15)]],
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
          const float4 dg = cpt_s32_dot_rn<char, 1u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12_i8, nw1, lane);
          const float4 du = cpt_s32_dot_rn<char, 1u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12_i8, nw3, lane);
          acc_g.x = fma(dg.x, sc1, acc_g.x);
          acc_u.x = fma(du.x, sc3, acc_u.x);
        } else if (rn == 2u) {
          const float4 dg = cpt_s32_dot_rn<char, 2u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12_i8, nw1, lane);
          const float4 du = cpt_s32_dot_rn<char, 2u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12_i8, nw3, lane);
          acc_g.xy = fma(dg.xy, sc1, acc_g.xy);
          acc_u.xy = fma(du.xy, sc3, acc_u.xy);
        } else if (rn == 3u) {
          const float4 dg = cpt_s32_dot_rn<char, 3u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12_i8, nw1, lane);
          const float4 du = cpt_s32_dot_rn<char, 3u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12_i8, nw3, lane);
          acc_g.xyz = fma(dg.xyz, sc1, acc_g.xyz);
          acc_u.xyz = fma(du.xyz, sc3, acc_u.xyz);
        } else {
          const float4 dg = cpt_s32_dot_rn<char, 4u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12_i8, nw1, lane);
          const float4 du = cpt_s32_dot_rn<char, 4u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12_i8, nw3, lane);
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

// Stripe32 CurveTQ ROT_NONE fast decode down projection: Grid: (hidden/32, max_slots, 1), 4-way K-split, ONLY 4 KB TG
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_down_dec_s32(
    const device uint*       W2          [[buffer(0)]],
    const device half*       S2          [[buffer(1)]],
    const device half*       act_rot     [[buffer(2)]],
    const device ExpertPtrs* table       [[buffer(3)]],
    const device uint*       slots       [[buffer(4)]],
    const device uint*       nslots      [[buffer(5)]],
    const device float*      signs_l2    [[buffer(6)]],
    device bfloat*           eout        [[buffer(7)]],
    constant DownArgs&       a           [[buffer(8)]],
    constant char*           cpt_lut12_i8[[buffer(9)]],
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
          const float4 d = cpt_s32_dot_rn<char, 1u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12_i8, nw, lane);
          acc.x = fma(d.x, sc2, acc.x);
        } else if (rn == 2u) {
          const float4 d = cpt_s32_dot_rn<char, 2u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12_i8, nw, lane);
          acc.xy = fma(d.xy, sc2, acc.xy);
        } else if (rn == 3u) {
          const float4 d = cpt_s32_dot_rn<char, 3u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12_i8, nw, lane);
          acc.xyz = fma(d.xyz, sc2, acc.xyz);
        } else {
          const float4 d = cpt_s32_dot_rn<char, 4u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12_i8, nw, lane);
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

// Stripe32 CurveTQ ROT_NONE fast decode up+gate+SwiGLU for CPT-FP8 (8 KB constant half* LUT, 0 char truncation!)
