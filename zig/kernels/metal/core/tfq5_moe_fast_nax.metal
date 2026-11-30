// Warp-specialized exact per-128-block INT8->FP32 BK=128 BN=64 TFQ5 MoE (22.5 KB LD=144 + TG LUT + sm.xs).
template <uint RATE_X2, uint BM_SUB, uint N_GRP, bool IS_DOWN>
inline void tfq5mf_nax_prompt_i8_impl(
    const device uint* words, const device half* scales, constant uint* dispatch_buf,
    const device TfTfq5ExpertMeta* metas, constant half* lut2048,
    const device uchar* x_rot_raw, const device TfTfq5PromptTile* tiles, device half* Y,
    constant TfTfq5FastParams& p, threadgroup TfTfq5MoeSmI8& sm,
    uint sg, uint lane, uint tid, uint3 tg) {
#ifndef TF_SIMD_FRAGS
  using namespace mpp::tensor_ops;
  (void)lut2048;
  constexpr uint tw = 4u * RATE_X2, bw = 64u * tw, k_even = RATE_X2 >> 1;
  constexpr uint LD = 144u, C_NSG = 4u * N_GRP, TPG = (C_NSG + 8u) * 32u, BM_TOT = BM_SUB * N_GRP;

  constant int8_t* lut_i8 = reinterpret_cast<constant int8_t*>(dispatch_buf + 64u);
  for (uint i = tid; i < 2048u; i += TPG) sm.lut[i] = lut_i8[i];

  const uint br = tg.x >> 1, half_n = tg.x & 1u, proj = IS_DOWN ? 0u : tg.z;
  const TfTfq5PromptTile tile = tiles[p.tile_base + tg.y];
  const uint m0 = tile.start, m_cnt = tile.count;
  const TfTfq5ExpertMeta em = metas[tile.eid];
  const uint N = IS_DOWN ? p.dims : p.inter, C = IS_DOWN ? p.inter : p.dims, nbc = C >> 7;
  const ulong n_slots = ulong(p.rows) * ulong(p.top_k);
  const ulong w_off = IS_DOWN ? em.down_word_off : (proj ? em.up_word_off : em.gate_word_off);
  const uint sc_off = IS_DOWN ? em.down_sc_off : (proj ? em.up_sc_off : em.gate_sc_off);

  const device uint* row_w = words + w_off + ulong(br) * nbc * bw;
  const device half* row_sc = scales + sc_off + ulong(br) * nbc;
  const uint total_small = dispatch_buf[11];
  const uint n_big = dispatch_buf[19];
  const float lsc = as_type<float>(dispatch_buf[63]) * (1.0f / 127.0f);
  const uint bi0 = m0 - total_small;
  const ulong slice_base = (!IS_DOWN && proj) ? (n_slots * ulong(C) * 2ul) : 0ul;
  const ulong small_bytes = (ulong(total_small) * ulong(C) * 2ul + 15ul) & ~15ul;
  const ulong i8_bytes = (ulong(n_big) * ulong(C) + 15ul) & ~15ul;
  const device int8_t* x_tile = reinterpret_cast<const device int8_t*>(x_rot_raw + slice_base + small_bytes) + ulong(bi0) * C;
  const device float* xs_base = reinterpret_cast<const device float*>(x_rot_raw + slice_base + small_bytes + i8_bytes);
  device half* y_dst = Y + ((!IS_DOWN && proj) ? (n_slots * ulong(p.inter)) : 0ul);
  device half* y_tile = y_dst + ulong(m0) * N + br * 128u + half_n * 64u;

  const uint b0 = 16u + 4u * lane * RATE_X2 + k_even;
  const uint widx = b0 >> 5, off = b0 & 31u;
  const bool fast_w = (widx > 0u && widx + 2u <= tw);
  const uint in_base = 2u * (lane & 3u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg >= C_NSG) {
    const uint psg = sg - C_NSG, ptid = psg * 32u + lane;
    const uint psg4 = psg & 3u, rsg = half_n * 4u + psg4;
    const uint o0 = psg4 * 16u + (lane >> 2), o1 = o0 + 8u;
    const uint kb0 = (psg >> 2) * 4u;
    const float sc0 = float(row_sc[0]) * lsc;
    if (ptid < BM_TOT) sm.xs[0][ptid] = (ptid < m_cnt) ? (sc0 * xs_base[bi0 + ptid]) : 0.0f;
    TF_UNROLL
    for (uint kbi = 0u; kbi < 4u; ++kbi) {
      const uint kb = kb0 + kbi;
      int8_t w[8];
      tfq5mf_unpack_lut<RATE_X2>(tfq5mf_load_words<RATE_X2>(row_w + (8u * kb + rsg) * tw, widx, fast_w), off, sm.lut, w);
      const uint i0 = kb * 16u + in_base;
      *reinterpret_cast<threadgroup char2*>(sm.ws[0] + o0 * LD + i0)      = char2(w[0], w[1]);
      *reinterpret_cast<threadgroup char2*>(sm.ws[0] + o0 * LD + i0 + 8u) = char2(w[2], w[3]);
      *reinterpret_cast<threadgroup char2*>(sm.ws[0] + o1 * LD + i0)      = char2(w[4], w[5]);
      *reinterpret_cast<threadgroup char2*>(sm.ws[0] + o1 * LD + i0 + 8u) = char2(w[6], w[7]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(const_cast<device int8_t*>(x_tile), dextents<int, 2>(int(C), int(m_cnt)));
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tW0(sm.ws[0], dextents<int, 2>(int(LD), 64));
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tW1(sm.ws[1], dextents<int, 2>(int(LD), 64));
  constexpr auto desc = matmul2d_descriptor(int(BM_SUB), 64, dynamic_extent, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sA0 = tA.slice<128, int(BM_SUB)>(0, 0);
  auto sW0 = tW0.slice<128, 64>(0, 0);
  auto sW1 = tW1.slice<128, 64>(0, 0);

  if (sg < C_NSG) {
    const uint y0 = (sg >> 2) * BM_SUB;
    const bool active = (y0 < m_cnt);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();
    for (int i = 0; i < (int)acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint bc = 0u; bc < nbc; ++bc) {
      if (active) {
        auto sA = tA.slice<128, int(BM_SUB)>(int(bc * 128u), int(y0));
        auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), int>();
        const uint buf = bc & 1u;
        if (buf == 0u) op.run(sA, sW0, part); else op.run(sA, sW1, part);
        const threadgroup float* sxs = sm.xs[buf] + y0;
        TF_UNROLL
        for (int i = 0; i < (int)acc.get_capacity(); ++i) {
          acc[i] = fma(float(part[i]), sxs[uint(acc.get_multidimensional_index(i)[1])], acc[i]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
      auto out_ct = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), half>();
      TF_UNROLL
      for (int i = 0; i < (int)acc.get_capacity(); ++i) out_ct[i] = half(acc[i]);
      tensor<device half, dextents<int, 2>, tensor_inline> tY(y_tile, dextents<int, 2>(int(N), int(m_cnt)));
      auto sY = tY.slice(0, int(y0));
      out_ct.store(sY);
    }
  } else {
    const uint psg = sg - C_NSG, ptid = psg * 32u + lane;
    const uint psg4 = psg & 3u, rsg = half_n * 4u + psg4;
    const uint o0 = psg4 * 16u + (lane >> 2), o1 = o0 + 8u;
    const uint kb0 = (psg >> 2) * 4u;
    for (uint bc = 0u; bc < nbc; ++bc) {
      const uint next_bc = bc + 1u;
      if (next_bc < nbc) {
        const uint nb = next_bc & 1u;
        threadgroup int8_t* dst = sm.ws[nb];
        const device uint* blk_w = row_w + ulong(next_bc) * bw;
        const float sc = float(row_sc[next_bc]) * lsc;
        if (ptid < BM_TOT) sm.xs[nb][ptid] = (ptid < m_cnt) ? (sc * xs_base[ulong(next_bc) * n_big + bi0 + ptid]) : 0.0f;
        TF_UNROLL
        for (uint kbi = 0u; kbi < 4u; ++kbi) {
          const uint kb = kb0 + kbi;
          int8_t w[8];
          tfq5mf_unpack_lut<RATE_X2>(tfq5mf_load_words<RATE_X2>(blk_w + (8u * kb + rsg) * tw, widx, fast_w), off, sm.lut, w);
          const uint i0 = kb * 16u + in_base;
          *reinterpret_cast<threadgroup char2*>(dst + o0 * LD + i0)      = char2(w[0], w[1]);
          *reinterpret_cast<threadgroup char2*>(dst + o0 * LD + i0 + 8u) = char2(w[2], w[3]);
          *reinterpret_cast<threadgroup char2*>(dst + o1 * LD + i0)      = char2(w[4], w[5]);
          *reinterpret_cast<threadgroup char2*>(dst + o1 * LD + i0 + 8u) = char2(w[6], w[7]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#else
  (void)dispatch_buf;
  tfq5mf_nax_prompt_impl<RATE_X2, 32, 8, IS_DOWN>(words, scales, nullptr, metas, lut2048, reinterpret_cast<const device half*>(x_rot_raw), tiles, Y, p, sm, sg, lane, tid, tg);
#endif
}

#ifndef TF_SIMD_FRAGS
#define TF5_TPG_G1 384
#define TF5_TPG_G2 512
#define TF5_TPG_G4 768
#else
#define TF5_TPG_G1 256
#define TF5_TPG_G2 256
#define TF5_TPG_G4 256
#endif

#define TF5_MOE_NAX_I8(NAME, RATE, BM_SUB, N_GRP, TPG, IS_DN) \
[[max_total_threads_per_threadgroup(TPG)]] \
kernel void NAME( \
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], \
    constant uint* dispatch_buf [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]], \
    constant half* lut2048 [[buffer(4)]], const device uchar* x_rot [[buffer(5)]], \
    const device TfTfq5PromptTile* tiles [[buffer(6)]], device half* Y [[buffer(7)]], \
    constant TfTfq5FastParams& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup TfTfq5MoeSmI8 sm; \
  tfq5mf_nax_prompt_i8_impl<RATE, BM_SUB, N_GRP, IS_DN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); \
}

#define TF5_MOE_NAX_K(RATE) \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_gu_m16_r##RATE,   RATE, 16, 1, TF5_TPG_G1, false) \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_dn_m16_r##RATE,   RATE, 16, 1, TF5_TPG_G1, true)  \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_gu_m32_r##RATE,   RATE, 32, 1, TF5_TPG_G1, false) \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_dn_m32_r##RATE,   RATE, 32, 1, TF5_TPG_G1, true)  \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_gu_m64_r##RATE,   RATE, 64, 1, TF5_TPG_G1, false) \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_dn_m64_r##RATE,   RATE, 64, 1, TF5_TPG_G1, true)  \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_gu_m96_r##RATE,   RATE, 48, 2, TF5_TPG_G2, false) \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_dn_m96_r##RATE,   RATE, 48, 2, TF5_TPG_G2, true)  \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_gu_m128_r##RATE,  RATE, 64, 2, TF5_TPG_G2, false) \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_dn_m128_r##RATE,  RATE, 64, 2, TF5_TPG_G2, true)  \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_gu_m256_r##RATE,  RATE, 64, 4, TF5_TPG_G4, false) \
  TF5_MOE_NAX_I8(tf_tfq5_moe_nax_dn_m256_r##RATE,  RATE, 64, 4, TF5_TPG_G4, true)

TF5_MOE_NAX_K(3)
TF5_MOE_NAX_K(4)
TF5_MOE_NAX_K(5)
TF5_MOE_NAX_K(6)
TF5_MOE_NAX_K(7)
TF5_MOE_NAX_K(8)
TF5_MOE_NAX_K(9)
TF5_MOE_NAX_K(10)

template <uint BM_SUB, uint N_GRP, bool IS_DOWN>
inline void tfq5mf_nax_prompt_i8_mixed(
    const device uint* words, const device half* scales, constant uint* dispatch_buf,
    const device TfTfq5ExpertMeta* metas, constant half* lut2048,
    const device uchar* x_rot, const device TfTfq5PromptTile* tiles, device half* Y,
    constant TfTfq5FastParams& p, threadgroup TfTfq5MoeSmI8& sm,
    uint sg, uint lane, uint tid, uint3 tg) {
  const TfTfq5ExpertMeta em = metas[tiles[p.tile_base + tg.y].eid];
  const uint rate_x2 = IS_DOWN ? em.down_rate_x2 : (tg.z ? em.up_rate_x2 : em.gate_rate_x2);
  switch (rate_x2) {
    case 3u:  tfq5mf_nax_prompt_i8_impl<3,  BM_SUB, N_GRP, IS_DOWN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); break;
    case 4u:  tfq5mf_nax_prompt_i8_impl<4,  BM_SUB, N_GRP, IS_DOWN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); break;
    case 5u:  tfq5mf_nax_prompt_i8_impl<5,  BM_SUB, N_GRP, IS_DOWN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); break;
    case 6u:  tfq5mf_nax_prompt_i8_impl<6,  BM_SUB, N_GRP, IS_DOWN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); break;
    case 7u:  tfq5mf_nax_prompt_i8_impl<7,  BM_SUB, N_GRP, IS_DOWN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); break;
    case 8u:  tfq5mf_nax_prompt_i8_impl<8,  BM_SUB, N_GRP, IS_DOWN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); break;
    case 9u:  tfq5mf_nax_prompt_i8_impl<9,  BM_SUB, N_GRP, IS_DOWN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); break;
    case 10u: tfq5mf_nax_prompt_i8_impl<10, BM_SUB, N_GRP, IS_DOWN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); break;
    default: break;
  }
}

#define TF5_MOE_NAX_I8_MIXED(NAME, BM_SUB, N_GRP, TPG, IS_DN) \
[[max_total_threads_per_threadgroup(TPG)]] \
kernel void NAME( \
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], \
    constant uint* dispatch_buf [[buffer(2)]], const device TfTfq5ExpertMeta* metas [[buffer(3)]], \
    constant half* lut2048 [[buffer(4)]], const device uchar* x_rot [[buffer(5)]], \
    const device TfTfq5PromptTile* tiles [[buffer(6)]], device half* Y [[buffer(7)]], \
    constant TfTfq5FastParams& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup TfTfq5MoeSmI8 sm; \
  tfq5mf_nax_prompt_i8_mixed<BM_SUB, N_GRP, IS_DN>(words, scales, dispatch_buf, metas, lut2048, x_rot, tiles, Y, p, sm, sg, lane, tid, tg); \
}

TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_gu_m16_mixed,  16, 1, TF5_TPG_G1, false)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_dn_m16_mixed,  16, 1, TF5_TPG_G1, true)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_gu_m32_mixed,  32, 1, TF5_TPG_G1, false)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_dn_m32_mixed,  32, 1, TF5_TPG_G1, true)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_gu_m64_mixed,  64, 1, TF5_TPG_G1, false)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_dn_m64_mixed,  64, 1, TF5_TPG_G1, true)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_gu_m96_mixed,  48, 2, TF5_TPG_G2, false)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_dn_m96_mixed,  48, 2, TF5_TPG_G2, true)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_gu_m128_mixed, 64, 2, TF5_TPG_G2, false)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_dn_m128_mixed, 64, 2, TF5_TPG_G2, true)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_gu_m256_mixed, 64, 4, TF5_TPG_G4, false)
TF5_MOE_NAX_I8_MIXED(tf_tfq5_moe_nax_dn_m256_mixed, 64, 4, TF5_TPG_G4, true)

// Small-bucket (m16/m32) fused inv-FWHT-128 -> sv -> SwiGLU -> down_su -> FWHT-128 -> half act_rot [0..total_small).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_swiglu_fwht_prompt(
    const device half* gu_out [[buffer(0)]], const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device uint* meta_buf [[buffer(3)]],
    const device uint* dispatch_buf [[buffer(4)]], device half* act_rot [[buffer(5)]],
    constant TfTfq5FastParams& p [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, pos = tg.y * 8u + sg;
  if (pos >= dispatch_buf[11]) return;
  const ulong n_slots = ulong(p.rows) * ulong(p.top_k);
  const uint eid = meta_buf[n_slots + pos];
  const TfTfq5ExpertMeta em = metas[eid];
  const uint col = br * 128u + lane * 4u;
  float4 vg = float4(*reinterpret_cast<const device half4*>(gu_out + ulong(pos) * p.inter + col));
  float4 vu = float4(*reinterpret_cast<const device half4*>(gu_out + n_slots * ulong(p.inter) + ulong(pos) * p.inter + col));
  tfq5mf_fwht128_simd4(vg, lane);
  tfq5mf_fwht128_simd4(vu, lane);
  vg = tfq5mf_mul_h4(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
  vu = tfq5mf_mul_h4(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
  float4 va = float4(
      tfq5mf_activate(vg.x, vu.x, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.y, vu.y, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.z, vu.z, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.w, vu.w, p.act_mode, p.param0, p.param1));
  va = tfq5mf_mul_h4(va, su_sv, em.down_su_off, col, (em.flags & 16u) != 0u);
  tfq5mf_fwht128_simd4(va, lane);
  *reinterpret_cast<device half4*>(act_rot + ulong(pos) * p.inter + col) = half4(va);
}

// 1-pass zero-barrier inv-FWHT-128 -> sv -> SwiGLU -> down_su -> FWHT-128 -> per-128-block int8 act_rot.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_swiglu_fwht_i8_prompt(
    const device half* gu_out [[buffer(0)]], const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device uint* meta_buf [[buffer(3)]],
    const device uint* dispatch_buf [[buffer(4)]], device uchar* act_rot_raw [[buffer(5)]],
    constant TfTfq5FastParams& p [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint total_small = dispatch_buf[11];
  const uint n_big = dispatch_buf[19];
  const uint bc = tg.x, bi = tg.y * 8u + sg;
  if (bi >= n_big) return;
  const uint pos = total_small + bi;
  const ulong n_slots = ulong(p.rows) * ulong(p.top_k);
  const uint eid = meta_buf[n_slots + pos];
  const TfTfq5ExpertMeta em = metas[eid];
  const uint col = bc * 128u + lane * 4u;

  float4 vg = float4(*reinterpret_cast<const device half4*>(gu_out + ulong(pos) * p.inter + col));
  float4 vu = float4(*reinterpret_cast<const device half4*>(gu_out + n_slots * ulong(p.inter) + ulong(pos) * p.inter + col));
  tfq5mf_fwht128_simd4(vg, lane);
  tfq5mf_fwht128_simd4(vu, lane);
  vg = tfq5mf_mul_h4(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
  vu = tfq5mf_mul_h4(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
  float4 va = float4(
      tfq5mf_activate(vg.x, vu.x, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.y, vu.y, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.z, vu.z, p.act_mode, p.param0, p.param1),
      tfq5mf_activate(vg.w, vu.w, p.act_mode, p.param0, p.param1));
  va = tfq5mf_mul_h4(va, su_sv, em.down_su_off, col, (em.flags & 16u) != 0u);
  tfq5mf_fwht128_simd4(va, lane);
  const float4 aa = fabs(va);
  const float rmax = simd_max(max(max(aa.x, aa.y), max(aa.z, aa.w)));
  const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  const float4 qa = clamp(rint(va * inv), -127.0f, 127.0f);

  const ulong small_bytes = (ulong(total_small) * ulong(p.inter) * 2ul + 15ul) & ~15ul;
  const ulong i8_bytes = (ulong(n_big) * ulong(p.inter) + 15ul) & ~15ul;
  device int8_t* a_i8 = reinterpret_cast<device int8_t*>(act_rot_raw + small_bytes);
  device float* a_sc = reinterpret_cast<device float*>(act_rot_raw + small_bytes + i8_bytes);
  *reinterpret_cast<device char4*>(a_i8 + ulong(bi) * p.inter + col) = char4(int8_t(qa.x), int8_t(qa.y), int8_t(qa.z), int8_t(qa.w));
  if (lane == 0u) a_sc[ulong(bc) * n_big + bi] = rmax * (1.0f / 127.0f);
}

// 8-simdgroup fused inv-FWHT-128 -> down_sv -> deterministic fixed-order weighted gather-add directly onto out.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_scatter_combine_prompt(
    const device half* dn_out [[buffer(0)]], const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device uint* meta_buf [[buffer(3)]],
    const device float* wts [[buffer(4)]], device uchar* out [[buffer(5)]],
    constant TfTfq5FastParams& p [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, row = tg.y * 8u + sg;
  if (row >= p.rows) return;
  const uint col = br * 128u + lane * 4u;
  const uint out_f32 = (p.flags >> 1) & 1u;
  const ulong n_slots = ulong(p.rows) * ulong(p.top_k);
  const device int* slot_to_pos = reinterpret_cast<const device int*>(meta_buf + 2ul * n_slots);
  float4 total = p.add_to_out ? tfq5mf_load4(out, ulong(row) * p.dims + col, out_f32) : float4(0.0f);
  for (uint s = 0u; s < p.top_k; ++s) {
    const int pos = slot_to_pos[ulong(row) * p.top_k + s];
    if (pos < 0) continue;
    const uint eid = meta_buf[n_slots + uint(pos)];
    const TfTfq5ExpertMeta em = metas[eid];
    float4 vy = float4(*reinterpret_cast<const device half4*>(dn_out + ulong(pos) * p.dims + col));
    tfq5mf_fwht128_simd4(vy, lane);
    vy = tfq5mf_mul_h4(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
    total = fma(vy, float4(wts[ulong(row) * p.top_k + s]), total);
  }
  tfq5mf_store4(out, ulong(row) * p.dims + col, total, out_f32);
}
