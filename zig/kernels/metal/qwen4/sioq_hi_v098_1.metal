  switch (a.M) {
    case 1u: sioq_hsq4_g16_decode_impl<1u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    case 2u: sioq_hsq4_g16_decode_impl<2u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    case 3u: sioq_hsq4_g16_decode_impl<3u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    case 4u: sioq_hsq4_g16_decode_impl<4u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    case 5u: sioq_hsq4_g16_decode_impl<5u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    case 6u: sioq_hsq4_g16_decode_impl<6u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    case 7u: sioq_hsq4_g16_decode_impl<7u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    default: sioq_hsq4_g16_decode_impl<8u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
  }
}

template <uint NW>
inline void sioq_v097_load_stripe_words(const device uint32_t* sg_ptr, uint lane, thread uint32_t (&w)[NW]) {
  uint off = 0u;
  HINT_UNROLL
  for (uint s = 0u; s < NW / 4u; ++s) {
    const uint4 v = *(const device uint4*)(sg_ptr + off + lane * 4u);
    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    off += 128u;
  }
  if constexpr ((NW & 2u) != 0u) {
    const uint2 v = *(const device uint2*)(sg_ptr + off + lane * 2u);
    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    off += 64u;
  }
  if constexpr ((NW & 1u) != 0u) {
    w[NW - 1u] = sg_ptr[off + lane];
  }
}

inline float sioq_v097_trellis_scale_raw(
    const device uint8_t* w_scales_raw,
    uint n_col, uint N, uint kb, uint nb, uint scale_sel) {
  const device half* h_base = (const device half*)w_scales_raw;
  if (scale_sel == 2u) {
    return float(h_base[size_t(n_col) * nb + kb]);
  }
  if (scale_sel == 1u) {
    const float sup = float(h_base[n_col]);
    const uint sub_row_bytes = (nb + 1u) >> 1u;
    const device uint8_t* sub_u4 = w_scales_raw + size_t(N) * 2u;
    const uint8_t by = sub_u4[size_t(n_col) * sub_row_bytes + (kb >> 1u)];
    const uint nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
    return sup * (float(nib + 1u) * 0.0625f);
  }
  return float(h_base[size_t(n_col >> 7u) * nb + kb]);
}

// SLAB_TRELLIS_I8 (tier=19) Variable-Rate 128-Neuron Slab Decode (bcb8855, M=1..8).
template <uint NW, uint P0, uint P1, uint P2, uint P3>
inline void sioq_slab_decode_rate_cpt_i8_m1(
    const device int8_t*   act_i8,
    const device float*    act_scale,
    const device uint32_t* slab_words,
    const device uint8_t*  w_scales_raw,
    device float*          out_C,
    uint N, uint K, uint nb,
    uint n, uint sg_in_slab, uint scale_sel,
    bool row_contig, bool is_s12, bool is_blk128_act,
    uint sg, uint lane,
    threadgroup float (&tg_pf)[8][32]) {
  const uint lr = sg_in_slab * 32u + lane;
  const uint state_mask = is_s12 ? 0x0FFFu : 0xFFFFu;
  const uint state_shift = is_s12 ? 4u : 0u;
  constexpr uint SG_WORDS = NW * 32u;
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };

  float f_acc = 0.0f;
  for (uint b = sg; b < nb; b += 8u) {
    uint32_t w[NW];
    if (!row_contig) {
      sioq_v097_load_stripe_words<NW>(slab_words + (size_t(sg_in_slab) * nb + b) * SG_WORDS, lane, w);
    } else {
      const device uint32_t* rw = slab_words + (size_t(lr) * nb + b) * NW;
      HINT_UNROLL
      for (uint wi = 0u; wi < NW; ++wi) w[wi] = rw[wi];
    }
    const device char4* ab4 = (const device char4*)(act_i8 + size_t(b) * 128u);
    int32_t blk_acc = 0;
    HINT_UNROLL
    for (uint g = 0u; g < 32u; ++g) {
      const char4 av = ab4[g];
      uint base_eb = g * STEP4;
      int wv[4];
      HINT_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        base_eb += P[j];
        const uint bp = TOTAL_BITS - base_eb;
        const uint wi = bp >> 5u;
        const uint bo = bp & 31u;
        uint val = w[wi] >> bo;
        if (bo > 16u) {
          const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
          val |= w[wi1] << (32u - bo);
        }
        const uint16_t st16 = uint16_t((val & state_mask) << state_shift);
        wv[j] = int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(st16)]);
      }
      blk_acc += int32_t(av.x) * wv[0] + int32_t(av.y) * wv[1]
               + int32_t(av.z) * wv[2] + int32_t(av.w) * wv[3];
    }
    const float ws = sioq_v097_trellis_scale_raw(w_scales_raw, n, N, b, nb, scale_sel);
    f_acc += is_blk128_act ? ((float(blk_acc) * act_scale[b]) * ws) : (float(blk_acc) * ws);
  }
  tg_pf[sg][lane] = f_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float sum = ((tg_pf[0][lane] + tg_pf[1][lane]) + (tg_pf[2][lane] + tg_pf[3][lane]))
                    + ((tg_pf[4][lane] + tg_pf[5][lane]) + (tg_pf[6][lane] + tg_pf[7][lane]));
    out_C[n] = is_blk128_act ? sum : (sum * act_scale[0]);
  }
}

template <uint NW, uint P0, uint P1, uint P2, uint P3>
inline void sioq_slab_decode_rate_impl(
    const device int8_t*   act_i8,
    const device float*    act_scale,
    const device uint32_t* slab_words,
    const device uint8_t*  w_scales_raw,
    device float*          out_C,
    constant SioqSlabDecodeArgs& a,
    uint n,
    uint sg_in_slab,
    uint scale_sel,
    uint codebook,
    uint sg,
    uint lane,
    threadgroup float (&tg_pf)[8][32]) {
  const uint M = a.M;
  const uint N = a.N;
  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint lr = sg_in_slab * 32u + lane;
  const bool row_contig = (a.flags & 1u) != 0u;
  const bool is_s12 = (a.state_bits == 12u);
  const bool is_blk128_act = (a.act_mode == 1u);

  if (codebook == 1u && M == 1u) {
    sioq_slab_decode_rate_cpt_i8_m1<NW, P0, P1, P2, P3>(
        act_i8, act_scale, slab_words, w_scales_raw, out_C,
        N, K, nb, n, sg_in_slab, scale_sel, row_contig, is_s12, is_blk128_act,
        sg, lane, tg_pf);
    return;
  }

  const uint state_mask = is_s12 ? 0x0FFFu : 0xFFFFu;
  const uint state_shift = is_s12 ? 4u : 0u;
  constexpr uint SG_WORDS = NW * 32u;
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };

  float f_acc[8];
  #pragma unroll
  for (uint m = 0u; m < 8u; ++m) f_acc[m] = 0.0f;

  for (uint b = sg; b < nb; b += 8u) {
    uint32_t w[NW];
    if (!row_contig) {
      sioq_v097_load_stripe_words<NW>(slab_words + (size_t(sg_in_slab) * nb + b) * SG_WORDS, lane, w);
    } else {
      const device uint32_t* rw = slab_words + (size_t(lr) * nb + b) * NW;
      HINT_UNROLL
      for (uint wi = 0u; wi < NW; ++wi) w[wi] = rw[wi];
    }
    const float ws = sioq_v097_trellis_scale_raw(w_scales_raw, n, N, b, nb, scale_sel);
    const uint ko = b * 128u;

    if (codebook == 2u) {
      float blk_f32[8];
      #pragma unroll
      for (uint m = 0u; m < 8u; ++m) blk_f32[m] = 0.0f;
      for (uint g = 0u; g < 32u; ++g) {
        uint base_eb = g * STEP4;
        float4 wv;
        HINT_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
          base_eb += P[j];
          const uint bp = TOTAL_BITS - base_eb;
          const uint wi = bp >> 5u;
          const uint bo = bp & 31u;
          uint val = w[wi] >> bo;
          if (bo > 16u) {
            const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            val |= w[wi1] << (32u - bo);
          }
          const uint16_t st16 = uint16_t((val & state_mask) << state_shift);
          wv[j] = sioq_v098_e4m3_to_f32(SIOQ_V098_CPT_LUT_FP8[sioq_v093_cpt_idx(st16)]);
        }
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
          if (m < M) {
            const char4 av = *(const device char4*)(act_i8 + size_t(m) * K + ko + g * 4u);
            blk_f32[m] += metal::dot(float4(av), wv);
          }
        }
      }
      #pragma unroll
      for (uint m = 0u; m < 8u; ++m) {
        if (m < M) {
          f_acc[m] += is_blk128_act
              ? ((blk_f32[m] * act_scale[size_t(m) * nb + b]) * ws)
              : (blk_f32[m] * ws);
        }
      }
    } else {
      int32_t blk_i32[8];
      #pragma unroll
      for (uint m = 0u; m < 8u; ++m) blk_i32[m] = 0;
      for (uint g = 0u; g < 32u; ++g) {
        uint base_eb = g * STEP4;
        int wv[4];
        HINT_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
          base_eb += P[j];
          const uint bp = TOTAL_BITS - base_eb;
          const uint wi = bp >> 5u;
          const uint bo = bp & 31u;
          uint val = w[wi] >> bo;
          if (bo > 16u) {
            const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            val |= w[wi1] << (32u - bo);
          }
          const uint16_t st16 = uint16_t((val & state_mask) << state_shift);
          wv[j] = (codebook == 1u)
              ? int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(st16)])
              : int(sioq_v09_pop25_i8(st16));
        }
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
          if (m < M) {
            const char4 av = *(const device char4*)(act_i8 + size_t(m) * K + ko + g * 4u);
            blk_i32[m] += int32_t(av.x) * wv[0] + int32_t(av.y) * wv[1]
                        + int32_t(av.z) * wv[2] + int32_t(av.w) * wv[3];
          }
        }
      }
      #pragma unroll
      for (uint m = 0u; m < 8u; ++m) {
        if (m < M) {
          f_acc[m] += is_blk128_act
              ? ((float(blk_i32[m]) * act_scale[size_t(m) * nb + b]) * ws)
              : (float(blk_i32[m]) * ws);
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0u; m < 8u; ++m) {
    if (m < M) {
      tg_pf[sg][lane] = f_acc[m];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const float sum = ((tg_pf[0][lane] + tg_pf[1][lane]) + (tg_pf[2][lane] + tg_pf[3][lane]))
                        + ((tg_pf[4][lane] + tg_pf[5][lane]) + (tg_pf[6][lane] + tg_pf[7][lane]));
        out_C[size_t(m) * N + n] = is_blk128_act ? sum : (sum * act_scale[m]);
      }
      if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void k_sioq_slab_trellis_decode(
    const device int8_t*       act_i8       [[buffer(0)]],
    const device float*        act_scale    [[buffer(1)]],
    const device uint8_t*      data         [[buffer(2)]],
    const device uint8_t*      w_scales_raw [[buffer(3)]],
    const device SioqSlabDesc* slabs        [[buffer(4)]],
    device float*              out_C        [[buffer(5)]],
    constant SioqSlabDecodeArgs& a          [[buffer(6)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u || a.N == 0u || a.K == 0u ||
      (a.N & 127u) != 0u || (a.K & 127u) != 0u) return;
  if (a.state_bits != 12u && a.state_bits != 16u) return;

  const uint scale_sel =
      (a.scale_mode == 16u) ? 2u :
      (a.scale_mode == 17u) ? 1u :
      (a.scale_mode == 1u)  ? 0u : 255u;
  if (scale_sel == 255u) return;

  const uint sg_row = tgid.x;
  const uint slab_idx = sg_row >> 2u;
  if (slab_idx >= (a.N >> 7u)) return;

  const SioqSlabDesc sd = slabs[slab_idx];
  const uint cb = uint(sd.codebook);
  if (cb != 1u && cb != 2u && cb != 8u) return;

  const uint sg_in_slab = sg_row & 3u;
  const uint n = sg_row * 32u + lane;
  const device uint32_t* slab_words = (const device uint32_t*)(data + sd.data_rel_off);

  threadgroup float tg_pf[8][32];
  switch (uint(sd.rate_q4)) {
    case  8u: sioq_slab_decode_rate_impl< 8u, 2u, 2u, 2u, 2u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    case  9u: sioq_slab_decode_rate_impl< 9u, 2u, 2u, 2u, 3u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    case 10u: sioq_slab_decode_rate_impl<10u, 2u, 3u, 2u, 3u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    case 11u: sioq_slab_decode_rate_impl<11u, 2u, 3u, 3u, 3u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    case 12u: sioq_slab_decode_rate_impl<12u, 3u, 3u, 3u, 3u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    case 13u: sioq_slab_decode_rate_impl<13u, 3u, 3u, 3u, 4u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    case 14u: sioq_slab_decode_rate_impl<14u, 3u, 4u, 3u, 4u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    case 16u: sioq_slab_decode_rate_impl<16u, 4u, 4u, 4u, 4u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    default: break;
  }
}

// Qwen4 BF16 -> signed FWHT(NONE/H128/HWIDE) -> INT8 (blk128 or row). Grid:(M,1,1) TG:(128,1,1)
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sioq_bf16_fwht_quant_i8(
    const device bfloat*      X          [[buffer(0)]],
    const device float*       rot_signs  [[buffer(1)]],
    device int8_t*            act_i8     [[buffer(2)]],
    device float*             act_scales [[buffer(3)]],
    constant Q4SioqQuantArgs& a          [[buffer(4)]],
    uint                      row        [[threadgroup_position_in_grid]],
    uint                      sg         [[simdgroup_index_in_threadgroup]],
    uint                      lane       [[thread_index_in_simdgroup]]) {
  if (row >= a.M || a.K == 0u || (a.K & 127u) != 0u) return;
  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint rw = a.rot_width;
  const bool use_rs = (a.flags & 1u) != 0u;
  const bool blk128 = (a.flags & 2u) != 0u;
  const uint tid = sg * 32u + lane;
  const device bfloat* x_row = X + size_t(row) * K;
  device int8_t* q_row = act_i8 + size_t(row) * K;

  if (rw == 128u && blk128) {
    device float* s_row = act_scales + size_t(row) * nb;
    for (uint kb = sg; kb < nb; kb += 4u) {
      const uint off = (kb << 7u) + (lane << 2u);
      const device bfloat* xp = x_row + off;
      float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
      if (use_rs) v *= *(const device float4*)(rot_signs + off);
      sioq_fwht128_exact_simd4(v, lane);
      float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                              metal::max(metal::abs(v.z), metal::abs(v.w)));
      amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
      amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
      amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
      amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
      amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      const float inv_sc = 1.0f / sc;
      if (lane == 0u) s_row[kb] = sc;
      *(device char4*)(q_row + off) = char4(
          int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    }
    return;
  }

  threadgroup float tg[4096];
  threadgroup float sg_max[4];
  float local_max = 0.0f;
  if (rw <= 1u) {
    if (blk128) {
      device float* s_row = act_scales + size_t(row) * nb;
      for (uint kb = sg; kb < nb; kb += 4u) {
        const uint off = (kb << 7u) + (lane << 2u);
        const device bfloat* xp = x_row + off;
        float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
        float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                                metal::max(metal::abs(v.z), metal::abs(v.w)));
        amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
        amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
        amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
        amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
        amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        if (lane == 0u) s_row[kb] = sc;
        *(device char4*)(q_row + off) = char4(
            int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
      }
      return;
    }
    for (uint i = tid; i < K; i += 128u) local_max = metal::max(local_max, metal::abs(float(x_row[i])));
    const float sm = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) act_scales[row] = sc;
    for (uint i = tid; i < K; i += 128u) q_row[i] = int8_t(metal::clamp(int(metal::rint(float(x_row[i]) * inv_sc)), -127, 127));
    return;
  }
