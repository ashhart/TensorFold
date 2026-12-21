struct CptTileArgs {
  uint experts;
  uint max_tiles;
  uint check_down;
  uint pad0;
};
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_cpt_tiles(
    const device uint*       slots  [[buffer(0)]],
    const device uint*       nslots [[buffer(1)]],
    const device ExpertPtrs* table  [[buffer(2)]],
    device uint4*            tiles  [[buffer(3)]],
    constant CptTileArgs&    a      [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]])
{
  if (lane != 0u) return;
  const uint ns = nslots[0];
  uint out_n = 0u;
  for (uint i = 0u; i < ns; ++i) {
    const uint eid   = slots[3u * i + 0u];
    const uint first = slots[3u * i + 1u];
    const uint count = slots[3u * i + 2u];
    const bool is_hot = (a.check_down != 0u) ? (table[eid].w2p != nullptr) : (table[eid].w1p != nullptr);
    if (eid >= a.experts || count < 8u || is_hot) continue;
    for (uint r0 = 0u; r0 < count; r0 += 64u) {
      if (out_n < a.max_tiles) {
        tiles[1u + out_n] = uint4(eid, first + r0, min(64u, count - r0), 0u);
        out_n += 1u;
      }
    }
  }
  tiles[0] = uint4(out_n, 0u, 0u, 0u);
}

template <uint WI>
inline uint cpt_word_at(CptWords w) {
  if constexpr (WI < 4u) return w.a[WI];
  else if constexpr (WI < 8u) return w.b[WI - 4u];
  else if constexpr (WI < 12u) return w.c[WI - 8u];
  else return w.d[WI - 12u];
}

template <uint NW, uint END_BIT>
inline uint cpt_extract12_c(CptWords w) {
  constexpr uint BP = NW * 32u - END_BIT;
  constexpr uint WI = BP >> 5u;
  constexpr uint BO = BP & 31u;
  uint val = cpt_word_at<WI>(w) >> BO;
  if constexpr (BO > 20u) {
    constexpr uint WI1 = (WI + 1u < NW) ? (WI + 1u) : 0u;
    val |= cpt_word_at<WI1>(w) << (32u - BO);
  }
  return val & 4095u;
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint G_START>
inline void cpt_dec16_bf(CptWords w, constant half* lut, float sc, threadgroup bfloat* dst16) {
  constexpr uint S4 = P0 + P1 + P2 + P3;
  #define DEC4_BF(GD) do { \
    constexpr uint E0 = (G_START + (GD)) * S4 + P0; \
    constexpr uint E1 = E0 + P1; \
    constexpr uint E2 = E1 + P2; \
    constexpr uint E3 = E2 + P3; \
    *(threadgroup bfloat4*)(dst16 + (GD) * 4u) = bfloat4( \
      bfloat(float(lut[cpt_extract12_c<NW, E0>(w)]) * sc), \
      bfloat(float(lut[cpt_extract12_c<NW, E1>(w)]) * sc), \
      bfloat(float(lut[cpt_extract12_c<NW, E2>(w)]) * sc), \
      bfloat(float(lut[cpt_extract12_c<NW, E3>(w)]) * sc)); \
  } while (0)
  DEC4_BF(0u); DEC4_BF(1u); DEC4_BF(2u); DEC4_BF(3u);
  #undef DEC4_BF
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint G_START>
inline void cpt_dec16_h(CptWords w, constant half* lut, half sc_h, threadgroup half* dst16) {
  constexpr uint S4 = P0 + P1 + P2 + P3;
  #define DEC4_H(GD) do { \
    constexpr uint E0 = (G_START + (GD)) * S4 + P0; \
    constexpr uint E1 = E0 + P1; \
    constexpr uint E2 = E1 + P2; \
    constexpr uint E3 = E2 + P3; \
    *(threadgroup half4*)(dst16 + (GD) * 4u) = half4( \
      lut[cpt_extract12_c<NW, E0>(w)] * sc_h, \
      lut[cpt_extract12_c<NW, E1>(w)] * sc_h, \
      lut[cpt_extract12_c<NW, E2>(w)] * sc_h, \
      lut[cpt_extract12_c<NW, E3>(w)] * sc_h); \
  } while (0)
  DEC4_H(0u); DEC4_H(1u); DEC4_H(2u); DEC4_H(3u);
  #undef DEC4_H
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint KB>
inline void cpt_dec16_bf_sub(CptWords w, constant half* lut, float sc, uint sub_k, threadgroup bfloat* dst16) {
  if (sub_k == 0u) cpt_dec16_bf<NW, P0, P1, P2, P3, KB * 8u + 0u>(w, lut, sc, dst16);
  else             cpt_dec16_bf<NW, P0, P1, P2, P3, KB * 8u + 4u>(w, lut, sc, dst16);
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint KB>
inline void cpt_dec16_h_sub(CptWords w, constant half* lut, half sc_h, uint sub_k, threadgroup half* dst16) {
  if (sub_k == 0u) cpt_dec16_h<NW, P0, P1, P2, P3, KB * 8u + 0u>(w, lut, sc_h, dst16);
  else             cpt_dec16_h<NW, P0, P1, P2, P3, KB * 8u + 4u>(w, lut, sc_h, dst16);
}

template <uint KB>
inline void cpt_dec16_bf_rt(CptWords w, uint nw, constant half* lut, float sc, uint sub_k, threadgroup bfloat* dst16) {
  switch (nw) {
    case  8u: cpt_dec16_bf_sub< 8u, 2u, 2u, 2u, 2u, KB>(w, lut, sc, sub_k, dst16); return;
    case  9u: cpt_dec16_bf_sub< 9u, 2u, 2u, 2u, 3u, KB>(w, lut, sc, sub_k, dst16); return;
    case 10u: cpt_dec16_bf_sub<10u, 2u, 3u, 2u, 3u, KB>(w, lut, sc, sub_k, dst16); return;
    case 11u: cpt_dec16_bf_sub<11u, 2u, 3u, 3u, 3u, KB>(w, lut, sc, sub_k, dst16); return;
    case 12u: cpt_dec16_bf_sub<12u, 3u, 3u, 3u, 3u, KB>(w, lut, sc, sub_k, dst16); return;
    case 13u: cpt_dec16_bf_sub<13u, 3u, 3u, 3u, 4u, KB>(w, lut, sc, sub_k, dst16); return;
    case 14u: cpt_dec16_bf_sub<14u, 3u, 4u, 3u, 4u, KB>(w, lut, sc, sub_k, dst16); return;
    case 16u: cpt_dec16_bf_sub<16u, 4u, 4u, 4u, 4u, KB>(w, lut, sc, sub_k, dst16); return;
    default: return;
  }
}

template <uint KB>
inline void cpt_dec16_h_rt(CptWords w, uint nw, constant half* lut, half sc_h, uint sub_k, threadgroup half* dst16) {
  switch (nw) {
    case  8u: cpt_dec16_h_sub< 8u, 2u, 2u, 2u, 2u, KB>(w, lut, sc_h, sub_k, dst16); return;
    case  9u: cpt_dec16_h_sub< 9u, 2u, 2u, 2u, 3u, KB>(w, lut, sc_h, sub_k, dst16); return;
    case 10u: cpt_dec16_h_sub<10u, 2u, 3u, 2u, 3u, KB>(w, lut, sc_h, sub_k, dst16); return;
    case 11u: cpt_dec16_h_sub<11u, 2u, 3u, 3u, 3u, KB>(w, lut, sc_h, sub_k, dst16); return;
    case 12u: cpt_dec16_h_sub<12u, 3u, 3u, 3u, 3u, KB>(w, lut, sc_h, sub_k, dst16); return;
    case 13u: cpt_dec16_h_sub<13u, 3u, 3u, 3u, 4u, KB>(w, lut, sc_h, sub_k, dst16); return;
    case 14u: cpt_dec16_h_sub<14u, 3u, 4u, 3u, 4u, KB>(w, lut, sc_h, sub_k, dst16); return;
    case 16u: cpt_dec16_h_sub<16u, 4u, 4u, 4u, 4u, KB>(w, lut, sc_h, sub_k, dst16); return;
    default: return;
  }
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint G_START>
inline void cpt_dec16_h_unscaled(CptWords w, constant half* lut, threadgroup half* dst16) {
  constexpr uint S4 = P0 + P1 + P2 + P3;
  #define DEC4_HU(GD) do { \
    constexpr uint E0 = (G_START + (GD)) * S4 + P0; \
    constexpr uint E1 = E0 + P1; \
    constexpr uint E2 = E1 + P2; \
    constexpr uint E3 = E2 + P3; \
    *(threadgroup half4*)(dst16 + (GD) * 4u) = half4( \
      lut[cpt_extract12_c<NW, E0>(w)], \
      lut[cpt_extract12_c<NW, E1>(w)], \
      lut[cpt_extract12_c<NW, E2>(w)], \
      lut[cpt_extract12_c<NW, E3>(w)]); \
  } while (0)
  DEC4_HU(0u); DEC4_HU(1u); DEC4_HU(2u); DEC4_HU(3u);
  #undef DEC4_HU
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint KB>
inline void cpt_dec16_hu_sub(CptWords w, constant half* lut, uint sub_k, threadgroup half* dst16) {
  if (sub_k == 0u) cpt_dec16_h_unscaled<NW, P0, P1, P2, P3, KB * 8u + 0u>(w, lut, dst16);
  else             cpt_dec16_h_unscaled<NW, P0, P1, P2, P3, KB * 8u + 4u>(w, lut, dst16);
}

template <uint KB>
inline void cpt_dec16_hu_rt(CptWords w, uint nw, constant half* lut, uint sub_k, threadgroup half* dst16) {
  switch (nw) {
    case  8u: cpt_dec16_hu_sub< 8u, 2u, 2u, 2u, 2u, KB>(w, lut, sub_k, dst16); return;
    case  9u: cpt_dec16_hu_sub< 9u, 2u, 2u, 2u, 3u, KB>(w, lut, sub_k, dst16); return;
    case 10u: cpt_dec16_hu_sub<10u, 2u, 3u, 2u, 3u, KB>(w, lut, sub_k, dst16); return;
    case 11u: cpt_dec16_hu_sub<11u, 2u, 3u, 3u, 3u, KB>(w, lut, sub_k, dst16); return;
    case 12u: cpt_dec16_hu_sub<12u, 3u, 3u, 3u, 3u, KB>(w, lut, sub_k, dst16); return;
    case 13u: cpt_dec16_hu_sub<13u, 3u, 3u, 3u, 4u, KB>(w, lut, sub_k, dst16); return;
    case 14u: cpt_dec16_hu_sub<14u, 3u, 4u, 3u, 4u, KB>(w, lut, sub_k, dst16); return;
    case 16u: cpt_dec16_hu_sub<16u, 4u, 4u, 4u, 4u, KB>(w, lut, sub_k, dst16); return;
    default: return;
  }
}

inline CptWords cpt_load_words_rt(const device uint* sg_ptr, uint nw, ushort lane) {
  switch (nw) {
    case  8u: return cpt_load_words< 8u>(sg_ptr, lane);
    case  9u: return cpt_load_words< 9u>(sg_ptr, lane);
    case 10u: return cpt_load_words<10u>(sg_ptr, lane);
    case 11u: return cpt_load_words<11u>(sg_ptr, lane);
    case 12u: return cpt_load_words<12u>(sg_ptr, lane);
    case 13u: return cpt_load_words<13u>(sg_ptr, lane);
    case 14u: return cpt_load_words<14u>(sg_ptr, lane);
    default:  return cpt_load_words<16u>(sg_ptr, lane);
  }
}

// Zero-alloca, tile-parallel Metal 4.1 NAX BM=64, BN=32, BK=32 FP16xFP16->FP32 CurveTQ up+gate+SwiGLU! ONLY 8.5 KB TG
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_up_nax_bf64(
    const device uint*       W1        [[buffer(0)]],
    const device half*       S1        [[buffer(1)]],
    const device uint*       W3        [[buffer(2)]],
    const device half*       S3        [[buffer(3)]],
    const device bfloat*     X_bf      [[buffer(4)]],
    const device uint4*      tiles     [[buffer(5)]],
    const device uint*       pairs     [[buffer(6)]],
    const device float*      wts       [[buffer(7)]],
    device half*             act_rot   [[buffer(8)]],
    constant UpArgs&         a         [[buffer(9)]],
    constant half*           cpt_lut12 [[buffer(10)]],
    const device ExpertPtrs* table     [[buffer(11)]],
    device bfloat*           hot_act   [[buffer(12)]],
    const device MixedExpertMeta* mixed_meta [[buffer(13)]],
    uint2                    gid       [[threadgroup_position_in_grid]],
    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    ushort                   lane      [[thread_index_in_simdgroup]])
{
  using namespace mpp::tensor_ops;
  if (gid.y >= tiles[0].x) return;
  const uint4 tile    = tiles[1u + gid.y];
  const uint eid      = tile.x;
  const uint first_r0 = tile.y;
  const uint rn       = tile.z;
  const bool w2_hot   = (table[eid].w2p != nullptr);

  const uint tid     = uint(sg) * 32u + uint(lane);
  const uint sg_row  = gid.x;          // 32-row stripe (grid.x = inter / 32)
  const uint tr128   = sg_row >> 2u;
  const uint r_out0  = sg_row * 32u;
  const uint mat     = uint(sg) >> 1u; // 0 = W1, 1 = W3
  const uint sub_k   = uint(sg) & 1u;  // 0 = cols 0..15, 1 = cols 16..31
  const uint out_r_lane = r_out0 + uint(lane);
  const uint tc_cnt  = a.hidden >> 7u;
  const uint sm_cur  = (mat == 0u) ? a.scale_mode_w1 : a.scale_mode_w3;
  uint nw;
  const device uint* w_e;
  const device half* s_base;
  if (mat == 0u) {
    sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw, w_e, s_base);
  } else {
    sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw, w_e, s_base);
  }
  const ulong sg_words = ulong(nw) * 32ul;
  const uint x_r = tid >> 1u;
  const uint x_c = (tid & 1u) * 16u;

  threadgroup half  tg_a[64][32];     // 4,096 B
  threadgroup half  tg_w[2][32][32];  // 4,096 B
  threadgroup float tg_sc[2][32];     //   256 B (exact FP32 scale per K=128 tile, matching s32 decode!)
  threadgroup uint  tg_rows[64];      //   256 B
  threadgroup float tg_wts[64];       //   256 B -> 8,960 B (8.75 KB -> 3-4 TGs/core!)

  if (tid < rn) {
    const uint p = pairs[first_r0 + tid];
    tg_rows[tid] = p / a.topk;
    tg_wts[tid] = wts[p];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_mul = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  using TgH = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  TgH ta(&tg_a[0][0], dextents<int32_t, 2>(32, 64));
  TgH tw0(&tg_w[0][0][0], dextents<int32_t, 2>(32, 32));
  TgH tw1(&tg_w[1][0][0], dextents<int32_t, 2>(32, 32));
  auto acc_g = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
  auto acc_u = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
  auto tile_g = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
  auto tile_u = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();

  const ulong x_row_base = (x_r < rn) ? (ulong(tg_rows[x_r]) * ulong(a.hidden) + ulong(x_c)) : 0ul;
  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    const CptWords w_cur = cpt_load_words_rt(w_e + sg_idx * sg_words, nw, lane);
    if (sub_k == 0u) tg_sc[mat][lane] = sioq_trellis_scale(s_base, out_r_lane, a.inter, tr128, tc, tc_cnt, sm_cur);
    #define DO_UP_KB(KB) do { \
      threadgroup half4* xdst = (threadgroup half4*)(&tg_a[x_r][x_c]); \
      if (x_r < rn) { \
        const device uint4* xsrc = (const device uint4*)(X_bf + x_row_base + ulong(tc) * 128ul + ulong((KB) * 32u)); \
        const uint4 u0 = xsrc[0], u1 = xsrc[1]; \
        xdst[0] = half4(as_type<bfloat4>(u0.xy)); \
        xdst[1] = half4(as_type<bfloat4>(u0.zw)); \
        xdst[2] = half4(as_type<bfloat4>(u1.xy)); \
        xdst[3] = half4(as_type<bfloat4>(u1.zw)); \
      } else { \
        xdst[0] = half4(0.0h); xdst[1] = half4(0.0h); xdst[2] = half4(0.0h); xdst[3] = half4(0.0h); \
      } \
      cpt_dec16_hu_rt<(KB)>(w_cur, nw, cpt_lut12, sub_k, &tg_w[mat][lane][sub_k * 16u]); \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
      if ((KB) == 0u) { op_mul.run(ta, tw0, tile_g); op_mul.run(ta, tw1, tile_u); } \
      else            { op_mac.run(ta, tw0, tile_g); op_mac.run(ta, tw1, tile_u); } \
      if ((KB) < 3u) threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    DO_UP_KB(0u);
    DO_UP_KB(1u);
    DO_UP_KB(2u);
    DO_UP_KB(3u);
    #undef DO_UP_KB
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
      const auto idx = tile_g.get_multidimensional_index(i);
      const uint c = uint(idx[0]);
      if (tc == 0u) {
        acc_g[i] = tile_g[i] * tg_sc[0][c];
        acc_u[i] = tile_u[i] * tg_sc[1][c];
      } else {
        acc_g[i] = fma(tile_g[i], tg_sc[0][c], acc_g[i]);
        acc_u[i] = fma(tile_u[i], tg_sc[1][c], acc_u[i]);
      }
    }
    if (tc + 1u < tc_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) {
    const auto idx = acc_g.get_multidimensional_index(i);
    const uint r = uint(idx[1]), c = uint(idx[0]);
    if (r < rn) {
      const float z = ds_swiglu_weighted(acc_g[i], acc_u[i], a.limit, tg_wts[r]);
      const ulong off_a = ulong(first_r0 + r) * ulong(a.inter) + r_out0 + c;
      if (w2_hot) hot_act[off_a] = bfloat(z);
      else        act_rot[off_a] = half(z);
    }
  }
}

// Zero-alloca, tile-parallel Metal 4.1 NAX BM=64, BN=64, BK=32 FP16xFP16->FP32 CurveTQ down projection! ONLY 8.0 KB TG
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_down_nax_h64(
    const device uint*       W2        [[buffer(0)]],
    const device half*       S2        [[buffer(1)]],
    const device half*       act_rot   [[buffer(2)]],
    const device uint4*      tiles     [[buffer(3)]],
    device bfloat*           eout      [[buffer(4)]],
    constant DownArgs&       a         [[buffer(5)]],
    constant half*           cpt_lut12 [[buffer(6)]],
    const device MixedExpertMeta* mixed_meta [[buffer(7)]],
    uint2                    gid       [[threadgroup_position_in_grid]],
    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    ushort                   lane      [[thread_index_in_simdgroup]])
{
  using namespace mpp::tensor_ops;
  if (gid.y >= tiles[0].x) return;
  const uint4 tile    = tiles[1u + gid.y];
  const uint eid      = tile.x;
  const uint first_r0 = tile.y;
  const uint rn       = tile.z;

  const uint tid     = uint(sg) * 32u + uint(lane);
  const uint tr64    = gid.x;
  const uint tr128   = tr64 >> 1u;
  const uint r_out0  = tr64 * 64u;
  const uint half_sg = uint(sg) & 1u;
  const uint sub_k   = uint(sg) >> 1u;
  const uint sg_row  = tr64 * 2u + half_sg;
  const uint loc_row = half_sg * 32u + uint(lane);
  const uint out_r_lane = r_out0 + loc_row;
  const uint tc_cnt  = a.inter >> 7u;
  uint nw;
  const device uint* w2_e;
  const device half* s2_base;
  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
  const ulong sg_words = ulong(nw) * 32ul;
  const uint x_r = tid >> 1u;
  const uint x_c = (tid & 1u) * 16u;

  threadgroup half  tg_a[64][32]; // 4,096 B
  threadgroup half  tg_w[64][32]; // 4,096 B
  threadgroup float tg_sc[64];    //   256 B -> 8,448 B (8.25 KB -> 3-4 TGs/core! Exact FP32 scale per K=128 tile)

  constexpr auto d_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  using TgH = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  TgH ta(&tg_a[0][0], dextents<int32_t, 2>(32, 64));
  TgH tw(&tg_w[0][0], dextents<int32_t, 2>(32, 64));
  auto acc = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
  auto tile_acc = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();

  const ulong a_row_base = (x_r < rn) ? (ulong(first_r0 + x_r) * ulong(a.inter) + ulong(x_c)) : 0ul;
  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    const CptWords w2 = cpt_load_words_rt(w2_e + sg_idx * sg_words, nw, lane);
    if (sub_k == 0u) tg_sc[loc_row] = sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr128, tc, tc_cnt, a.scale_mode);
    #define DO_DN_KB(KB) do { \
      threadgroup uint4* xdst = (threadgroup uint4*)(&tg_a[x_r][x_c]); \
      if (x_r < rn) { \
        const device uint4* xsrc = (const device uint4*)(act_rot + a_row_base + ulong(tc) * 128ul + ulong((KB) * 32u)); \
        xdst[0] = xsrc[0]; xdst[1] = xsrc[1]; \
      } else { \
        xdst[0] = uint4(0u); xdst[1] = uint4(0u); \
      } \
      cpt_dec16_hu_rt<(KB)>(w2, nw, cpt_lut12, sub_k, &tg_w[loc_row][sub_k * 16u]); \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
      if ((KB) == 0u) op_mul.run(ta, tw, tile_acc); \
      else            op_mac.run(ta, tw, tile_acc); \
      if ((KB) < 3u) threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)
    DO_DN_KB(0u);
    DO_DN_KB(1u);
    DO_DN_KB(2u);
    DO_DN_KB(3u);
    #undef DO_DN_KB
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) {
      const auto idx = tile_acc.get_multidimensional_index(i);
      const uint c = uint(idx[0]);
      if (tc == 0u) acc[i] = tile_acc[i] * tg_sc[c];
      else          acc[i] = fma(tile_acc[i], tg_sc[c], acc[i]);
    }
    if (tc + 1u < tc_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (int i = 0; i < 32; ++i) {
    const auto idx = acc.get_multidimensional_index(i);
    const uint r = uint(idx[1]), c = uint(idx[0]);
    if (r < rn) {
      eout[ulong(first_r0 + r) * ulong(a.hidden) + r_out0 + c] = bfloat(acc[i]);
    }
  }
}
#endif

// High-occupancy zero-alloca stripe32 CurveTQ ROT_NONE fast decode helper (4 KB L1-constant char* for CPT-I8, 8 KB
template <typename LutT, uint NW, uint P0, uint P1, uint P2, uint P3, uint RN>
