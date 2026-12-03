// Dory 1.0 self-contained fused Block-FP8 NAX LM head with logit_eff scaling and greedy argmax (0-ULP exact).
using namespace metal;
#pragma METAL fp contract(off)

inline void dory_fp8_mma(thread tfp::frag<float>& lo, thread tfp::frag<float>& hi, thread const tfp::frag<bfloat>& a,
                         thread const tfp::frag<bfloat>& b0, thread const tfp::frag<bfloat>& b1) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

constant ushort k_dory_fp8_e4m3_bf16[256] = {
  0x0000u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u,
  0x3C80u, 0x3C90u, 0x3CA0u, 0x3CB0u, 0x3CC0u, 0x3CD0u, 0x3CE0u, 0x3CF0u,
  0x3D00u, 0x3D10u, 0x3D20u, 0x3D30u, 0x3D40u, 0x3D50u, 0x3D60u, 0x3D70u,
  0x3D80u, 0x3D90u, 0x3DA0u, 0x3DB0u, 0x3DC0u, 0x3DD0u, 0x3DE0u, 0x3DF0u,
  0x3E00u, 0x3E10u, 0x3E20u, 0x3E30u, 0x3E40u, 0x3E50u, 0x3E60u, 0x3E70u,
  0x3E80u, 0x3E90u, 0x3EA0u, 0x3EB0u, 0x3EC0u, 0x3ED0u, 0x3EE0u, 0x3EF0u,
  0x3F00u, 0x3F10u, 0x3F20u, 0x3F30u, 0x3F40u, 0x3F50u, 0x3F60u, 0x3F70u,
  0x3F80u, 0x3F90u, 0x3FA0u, 0x3FB0u, 0x3FC0u, 0x3FD0u, 0x3FE0u, 0x3FF0u,
  0x4000u, 0x4010u, 0x4020u, 0x4030u, 0x4040u, 0x4050u, 0x4060u, 0x4070u,
  0x4080u, 0x4090u, 0x40A0u, 0x40B0u, 0x40C0u, 0x40D0u, 0x40E0u, 0x40F0u,
  0x4100u, 0x4110u, 0x4120u, 0x4130u, 0x4140u, 0x4150u, 0x4160u, 0x4170u,
  0x4180u, 0x4190u, 0x41A0u, 0x41B0u, 0x41C0u, 0x41D0u, 0x41E0u, 0x41F0u,
  0x4200u, 0x4210u, 0x4220u, 0x4230u, 0x4240u, 0x4250u, 0x4260u, 0x4270u,
  0x4280u, 0x4290u, 0x42A0u, 0x42B0u, 0x42C0u, 0x42D0u, 0x42E0u, 0x42F0u,
  0x4300u, 0x4310u, 0x4320u, 0x4330u, 0x4340u, 0x4350u, 0x4360u, 0x4370u,
  0x4380u, 0x4390u, 0x43A0u, 0x43B0u, 0x43C0u, 0x43D0u, 0x43E0u, 0x7FC0u,
  0x8000u, 0xBB00u, 0xBB80u, 0xBBC0u, 0xBC00u, 0xBC20u, 0xBC40u, 0xBC60u,
  0xBC80u, 0xBC90u, 0xBCA0u, 0xBCB0u, 0xBCC0u, 0xBCD0u, 0xBCE0u, 0xBCF0u,
  0xBD00u, 0xBD10u, 0xBD20u, 0xBD30u, 0xBD40u, 0xBD50u, 0xBD60u, 0xBD70u,
  0xBD80u, 0xBD90u, 0xBDA0u, 0xBDB0u, 0xBDC0u, 0xBDD0u, 0xBDE0u, 0xBDF0u,
  0xBE00u, 0xBE10u, 0xBE20u, 0xBE30u, 0xBE40u, 0xBE50u, 0xBE60u, 0xBE70u,
  0xBE80u, 0xBE90u, 0xBEA0u, 0xBEB0u, 0xBEC0u, 0xBED0u, 0xBEE0u, 0xBEF0u,
  0xBF00u, 0xBF10u, 0xBF20u, 0xBF30u, 0xBF40u, 0xBF50u, 0xBF60u, 0xBF70u,
  0xBF80u, 0xBF90u, 0xBFA0u, 0xBFB0u, 0xBFC0u, 0xBFD0u, 0xBFE0u, 0xBFF0u,
  0xC000u, 0xC010u, 0xC020u, 0xC030u, 0xC040u, 0xC050u, 0xC060u, 0xC070u,
  0xC080u, 0xC090u, 0xC0A0u, 0xC0B0u, 0xC0C0u, 0xC0D0u, 0xC0E0u, 0xC0F0u,
  0xC100u, 0xC110u, 0xC120u, 0xC130u, 0xC140u, 0xC150u, 0xC160u, 0xC170u,
  0xC180u, 0xC190u, 0xC1A0u, 0xC1B0u, 0xC1C0u, 0xC1D0u, 0xC1E0u, 0xC1F0u,
  0xC200u, 0xC210u, 0xC220u, 0xC230u, 0xC240u, 0xC250u, 0xC260u, 0xC270u,
  0xC280u, 0xC290u, 0xC2A0u, 0xC2B0u, 0xC2C0u, 0xC2D0u, 0xC2E0u, 0xC2F0u,
  0xC300u, 0xC310u, 0xC320u, 0xC330u, 0xC340u, 0xC350u, 0xC360u, 0xC370u,
  0xC380u, 0xC390u, 0xC3A0u, 0xC3B0u, 0xC3C0u, 0xC3D0u, 0xC3E0u, 0x7FC0u,
};

inline bfloat4 dory_fp8_unpack4(uint q) {
  return as_type<bfloat4>(ushort4(
      k_dory_fp8_e4m3_bf16[q & 0xFFu], k_dory_fp8_e4m3_bf16[(q >> 8u) & 0xFFu],
      k_dory_fp8_e4m3_bf16[(q >> 16u) & 0xFFu], k_dory_fp8_e4m3_bf16[q >> 24u]));
}


inline float dory_fp8_scale(const device uchar* s, uint scale_dtype, ulong idx) {
  if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx];
  if (scale_dtype == 1u) return float(reinterpret_cast<const device bfloat*>(s)[idx]);
  return float(reinterpret_cast<const device half*>(s)[idx]);
}


inline bool dory_fp8_argmax_better(float a, uint ia, float b, uint ib) {
  if (ia == 0xffffffffu) return false;
  if (ib == 0xffffffffu) return true;
  const bool na = isnan(a), nb = isnan(b);
  if (na || nb) {
    if (na && ia == 0u) return !(nb && ib == 0u);
    if (nb && ib == 0u) return false;
    if (na != nb) return !na;
    return ia < ib;
  }
  return a > b || (a == b && ia < ib);
}

// Lossless 4x4 uint32 register transpose across the 4 lanes {base+0, base+1, base+8, base+9}.
inline uint4 dory_fp8_xpose4(uint4 q, bool p0, bool p1) {
  const uint2 s1 = simd_shuffle_xor(p0 ? uint2(q.x, q.z) : uint2(q.y, q.w), 1u);
  const uint a0 = p0 ? s1.x : q.x;
  const uint a1 = p0 ? q.y : s1.x;
  const uint a2 = p0 ? s1.y : q.z;
  const uint a3 = p0 ? q.w : s1.y;
  const uint2 s2 = simd_shuffle_xor(p1 ? uint2(a0, a1) : uint2(a2, a3), 8u);
  return uint4(p1 ? s2.x : a0, p1 ? s2.y : a1, p1 ? a2 : s2.x, p1 ? a3 : s2.y);
}

template <bool ROWS8>
inline void dory_fp8_x_frag(thread tfp::frag<bfloat>& fa, const device bfloat* Xr, uint x_stride,
                           uint r_off, uint k_off, short2 home, uint rows_rem, bool full_band) {
  const uint r0 = r_off + uint(home.y);
  const uint c = k_off + uint(home.x);
  if (ROWS8) {
    const bfloat4 v0 = (full_band || r0 < rows_rem)
        ? *reinterpret_cast<const device bfloat4*>(Xr + ulong(r0) * x_stride + c)
        : bfloat4(bfloat(0.0f));
    fa = tfp::frag<bfloat>(v0, bfloat4(bfloat(0.0f)));
    return;
  }
  const uint r1 = r0 + 8u;
  if (full_band) {
    fa = tfp::frag<bfloat>(
        *reinterpret_cast<const device bfloat4*>(Xr + ulong(r0) * x_stride + c),
        *reinterpret_cast<const device bfloat4*>(Xr + ulong(r1) * x_stride + c));
  } else {
    const bfloat4 v0 = (r0 < rows_rem) ? *reinterpret_cast<const device bfloat4*>(Xr + ulong(r0) * x_stride + c) : bfloat4(bfloat(0.0f));
    const bfloat4 v1 = (r1 < rows_rem) ? *reinterpret_cast<const device bfloat4*>(Xr + ulong(r1) * x_stride + c) : bfloat4(bfloat(0.0f));
    fa = tfp::frag<bfloat>(v0, v1);
  }
}

template <short E_CNT>
inline void dory_fp8_fold_cb(thread tfp::frag<float>& tot_lo, thread tfp::frag<float>& tot_hi,
                            thread const tfp::frag<float>& plo, thread const tfp::frag<float>& phi,
                            const device uchar* S, uint scale_dtype, uint row_block, ulong rb128,
                            uint kb, uint cb, uint o_sg, uint hx, uint n, bool block128) {
  if (block128) {
    const float sc = dory_fp8_scale(S, scale_dtype, rb128 * kb + cb);
    TF_UNROLL
    for (short e = 0; e < E_CNT; ++e) {
      tot_lo[e] = fma(sc, plo[e], tot_lo[e]);
      tot_hi[e] = fma(sc, phi[e], tot_hi[e]);
    }
  } else {
    float s_lo[4], s_hi[4];
    TF_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint col_lo = o_sg + hx + j;
      const uint col_hi = col_lo + 16u;
      s_lo[j] = (col_lo < n) ? dory_fp8_scale(S, scale_dtype, ulong(col_lo / row_block) * kb + cb) : 0.0f;
      s_hi[j] = (col_hi < n) ? dory_fp8_scale(S, scale_dtype, ulong(col_hi / row_block) * kb + cb) : 0.0f;
    }
    TF_UNROLL
    for (short e = 0; e < E_CNT; ++e) {
      const uint j = uint(e & 3);
      tot_lo[e] = fma(s_lo[j], plo[e], tot_lo[e]);
      tot_hi[e] = fma(s_hi[j], phi[e], tot_hi[e]);
    }
  }
}


// Coalesced uint4 + 4-lane shuffle transpose + LUT + 2D-SG (NSG_M x NSG_K) exact 32-col NAX accumulator.
template <uint NSG_M, uint BANDS, uint NSG_K, bool ROWS8, bool PREFETCH>
inline void dory_fp8_nax_accum_u4(
    const device bfloat* Xr, const device uchar* W, const device uchar* S,
    uint rows_rem, uint n, uint k, uint kb, uint row_block, uint scale_dtype,
    uint x_stride, uint o_sg, uint sg, uint lane, short2 home,
    threadgroup float* tg_part,
    thread tfp::frag<float>* tot_lo, thread tfp::frag<float>* tot_hi) {
  constexpr short E_CNT = ROWS8 ? 4 : 8;
  constexpr uint SLOT_FLOATS = uint(2 * E_CNT) * 32u;
  constexpr uint M_BAND_ROWS = ROWS8 ? 8u : (16u * BANDS);
  const uint sg_m = (NSG_M == 1u) ? 0u : (sg / NSG_K);
  const uint sg_k = (NSG_M == 1u) ? sg : (sg % NSG_K);
  const uint m_row0 = sg_m * M_BAND_ROWS;
  const bool m_live = (m_row0 < rows_rem);
  const uint m_rows_rem = m_live ? min(rows_rem - m_row0, M_BAND_ROWS) : 0u;
  const uint n_bands = (BANDS == 1u) ? 1u : (m_rows_rem == 0u ? 0u : (m_rows_rem + 15u) / 16u);
  const uint hy = uint(home.y), hx = uint(home.x);
  const bool p0 = (lane & 1u) != 0u, p1 = (lane & 8u) != 0u;
  const bool full_n = (o_sg + 32u <= n);
  const bool v0 = full_n || (o_sg + hy < n), v1 = full_n || (o_sg + hy + 8u < n);
  const bool v2 = full_n || (o_sg + hy + 16u < n), v3 = full_n || (o_sg + hy + 24u < n);
  const device uchar* w0 = v0 ? (W + ulong(o_sg + hy) * k + hx * 4u) : nullptr;
  const device uchar* w1 = v1 ? (W + ulong(o_sg + hy + 8u) * k + hx * 4u) : nullptr;
  const device uchar* w2 = v2 ? (W + ulong(o_sg + hy + 16u) * k + hx * 4u) : nullptr;
  const device uchar* w3 = v3 ? (W + ulong(o_sg + hy + 24u) * k + hx * 4u) : nullptr;
  const bool block128 = (row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);
  const uint m_stride = (NSG_K > 1u ? (NSG_K - 1u) : 1u) * SLOT_FLOATS;

  TF_UNROLL for (uint bb = 0u; bb < BANDS; ++bb) {
    tot_lo[bb] = tfp::frag<float>(0.0f);
    tot_hi[bb] = tfp::frag<float>(0.0f);
  }
  if (rows_rem == 0u || kb == 0u) return;

  const device bfloat* Xm = Xr + ulong(m_row0) * x_stride;
  uint4 n0(0u), n1(0u), n2(0u), n3(0u);
  if (PREFETCH && m_live && sg_k < kb) {
    const uint bo = sg_k * 128u;
    n0 = (full_n || v0) ? uint4(*reinterpret_cast<const device packed_uint4*>(w0 + bo)) : uint4(0u);
    n1 = (full_n || v1) ? uint4(*reinterpret_cast<const device packed_uint4*>(w1 + bo)) : uint4(0u);
    n2 = (full_n || v2) ? uint4(*reinterpret_cast<const device packed_uint4*>(w2 + bo)) : uint4(0u);
    n3 = (full_n || v3) ? uint4(*reinterpret_cast<const device packed_uint4*>(w3 + bo)) : uint4(0u);
  }

  for (uint cb0 = 0u; cb0 < kb; cb0 += NSG_K) {
    const uint cb = cb0 + sg_k;
    tfp::frag<float> plo[BANDS], phi[BANDS];
    if (m_live && cb < kb) {
      TF_UNROLL for (uint bb = 0u; bb < BANDS; ++bb) {
        plo[bb] = tfp::frag<float>(0.0f);
        phi[bb] = tfp::frag<float>(0.0f);
      }
      const uint k_base = cb * 128u;
      for (uint seg = 0u; seg < 2u; ++seg) {
        const uint boff = k_base + seg * 64u;
        uint4 q0, q1, q2, q3;
        if (PREFETCH) {
          q0 = n0; q1 = n1; q2 = n2; q3 = n3;
          const uint nxt = (seg == 0u) ? (k_base + 64u) : ((cb + NSG_K) * 128u);
          if (seg == 0u || cb + NSG_K < kb) {
            n0 = (full_n || v0) ? uint4(*reinterpret_cast<const device packed_uint4*>(w0 + nxt)) : uint4(0u);
            n1 = (full_n || v1) ? uint4(*reinterpret_cast<const device packed_uint4*>(w1 + nxt)) : uint4(0u);
            n2 = (full_n || v2) ? uint4(*reinterpret_cast<const device packed_uint4*>(w2 + nxt)) : uint4(0u);
            n3 = (full_n || v3) ? uint4(*reinterpret_cast<const device packed_uint4*>(w3 + nxt)) : uint4(0u);
          }
        } else {
          q0 = (full_n || v0) ? uint4(*reinterpret_cast<const device packed_uint4*>(w0 + boff)) : uint4(0u);
          q1 = (full_n || v1) ? uint4(*reinterpret_cast<const device packed_uint4*>(w1 + boff)) : uint4(0u);
          q2 = (full_n || v2) ? uint4(*reinterpret_cast<const device packed_uint4*>(w2 + boff)) : uint4(0u);
          q3 = (full_n || v3) ? uint4(*reinterpret_cast<const device packed_uint4*>(w3 + boff)) : uint4(0u);
        }
        const uint4 t0 = dory_fp8_xpose4(q0, p0, p1);
        const uint4 t1 = dory_fp8_xpose4(q1, p0, p1);
        const uint4 t2 = dory_fp8_xpose4(q2, p0, p1);
        const uint4 t3 = dory_fp8_xpose4(q3, p0, p1);
        TF_UNROLL for (uint kk = 0u; kk < 4u; ++kk) {
          const tfp::frag<bfloat> b0(dory_fp8_unpack4(t0[kk]), dory_fp8_unpack4(t1[kk]));
          const tfp::frag<bfloat> b1(dory_fp8_unpack4(t2[kk]), dory_fp8_unpack4(t3[kk]));
          const uint k_off = boff + kk * 16u;
          TF_UNROLL for (uint bb = 0u; bb < BANDS; ++bb) {
            if (BANDS == 1u || bb < n_bands) {
              const bool full_band = ROWS8 ? (m_rows_rem >= 8u) : (16u * (bb + 1u) <= m_rows_rem);
              tfp::frag<bfloat> fa;
              dory_fp8_x_frag<ROWS8>(fa, Xm, x_stride, bb * 16u, k_off, home, m_rows_rem, full_band);
              dory_fp8_mma(plo[bb], phi[bb], fa, b0, b1);
            }
          }
        }
      }
    }
    const uint n_act = min(NSG_K, kb - cb0);
    for (uint bb = 0u; bb < BANDS; ++bb) {
      const bool band_live = m_live && ((BANDS == 1u) || (bb < n_bands));
      if (NSG_K > 1u && sg_k > 0u && cb < kb && band_live) {
        threadgroup float* dst = tg_part + sg_m * m_stride + (sg_k - 1u) * SLOT_FLOATS;
        TF_UNROLL for (short e = 0; e < E_CNT; ++e) {
          dst[uint(e) * 32u + lane] = plo[bb][e];
          dst[uint(E_CNT + e) * 32u + lane] = phi[bb][e];
        }
      }
      if (NSG_K > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_k == 0u && band_live) {
        dory_fp8_fold_cb<E_CNT>(tot_lo[bb], tot_hi[bb], plo[bb], phi[bb], S, scale_dtype, row_block, rb128, kb, cb0, o_sg, hx, n, block128);
        for (uint s = 1u; s < n_act; ++s) {
          const threadgroup float* sp = tg_part + sg_m * m_stride + (s - 1u) * SLOT_FLOATS;
          tfp::frag<float> slo(0.0f), shi(0.0f);
          TF_UNROLL for (short e = 0; e < E_CNT; ++e) {
            slo[e] = sp[uint(e) * 32u + lane];
            shi[e] = sp[uint(E_CNT + e) * 32u + lane];
          }
          dory_fp8_fold_cb<E_CNT>(tot_lo[bb], tot_hi[bb], slo, shi, S, scale_dtype, row_block, rb128, kb, cb0 + s, o_sg, hx, n, block128);
        }
      }
      if (NSG_K > 1u && (bb + 1u < BANDS || cb0 + NSG_K < kb)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}


struct DoryFp8HeadArgs {
  uint rows, vocab, k, kb, row_block, scale_dtype, part_stride, flags;
};

template <uint NSG_M, uint BANDS, uint NSG_K, bool ROWS8, bool PREFETCH>
inline void dory_fp8_nax_head_u4(
    const device bfloat* X,
    const device uchar* W,
    const device uchar* S,
    const device float* logit_eff,
    device float* logits_out,
    device float* part_vals,
    device uint* part_ids,
    constant DoryFp8HeadArgs& a,
    uint2 tg,
    uint sg,
    uint lane,
    threadgroup float* tg_part) {
  constexpr uint M_BAND_ROWS = ROWS8 ? 8u : (16u * BANDS);
  constexpr uint TG_ROWS = NSG_M * M_BAND_ROWS;
  const uint row0 = tg.y * TG_ROWS, o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.vocab) return;
  const uint rows_rem = min(a.rows - row0, TG_ROWS);
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> tot_lo[BANDS], tot_hi[BANDS];
  dory_fp8_nax_accum_u4<NSG_M, BANDS, NSG_K, ROWS8, PREFETCH>(
      X + ulong(row0) * a.k, W, S, rows_rem, a.vocab, a.k, a.kb, a.row_block, a.scale_dtype,
      a.k, o_sg, sg, lane, home, tg_part, tot_lo, tot_hi);
  const uint sg_m = (NSG_M == 1u) ? 0u : (sg / NSG_K);
  const uint sg_k = (NSG_M == 1u) ? sg : (sg % NSG_K);
  if (sg_k != 0u) return;
  const uint m_row0 = sg_m * M_BAND_ROWS;
  if (m_row0 >= rows_rem) return;
  const uint m_rows_rem = min(rows_rem - m_row0, M_BAND_ROWS);
  const uint n_bands = (BANDS == 1u) ? 1u : ((m_rows_rem + 15u) / 16u);
  const uint col_lo0 = o_sg + uint(home.x);
  const uint col_hi0 = col_lo0 + 16u;
  const float4 le_lo = (col_lo0 + 4u <= a.vocab)
      ? *reinterpret_cast<const device float4*>(logit_eff + col_lo0)
      : float4(col_lo0 < a.vocab ? logit_eff[col_lo0] : 0.0f,
               col_lo0 + 1u < a.vocab ? logit_eff[col_lo0 + 1u] : 0.0f,
               col_lo0 + 2u < a.vocab ? logit_eff[col_lo0 + 2u] : 0.0f,
               col_lo0 + 3u < a.vocab ? logit_eff[col_lo0 + 3u] : 0.0f);
  const float4 le_hi = (col_hi0 + 4u <= a.vocab)
      ? *reinterpret_cast<const device float4*>(logit_eff + col_hi0)
      : float4(col_hi0 < a.vocab ? logit_eff[col_hi0] : 0.0f,
               col_hi0 + 1u < a.vocab ? logit_eff[col_hi0 + 1u] : 0.0f,
               col_hi0 + 2u < a.vocab ? logit_eff[col_hi0 + 2u] : 0.0f,
               col_hi0 + 3u < a.vocab ? logit_eff[col_hi0 + 3u] : 0.0f);
  constexpr uint NQ = ROWS8 ? 1u : 2u;
  TF_UNROLL for (uint bb = 0u; bb < BANDS; ++bb) {
    if (BANDS > 1u && bb >= n_bands) break;
    TF_UNROLL for (uint q = 0u; q < NQ; ++q) {
      const uint row = row0 + m_row0 + bb * 16u + uint(home.y) + q * 8u;
      float bv = 0.0f;
      uint bid = 0xffffffffu;
      if (row < a.rows) {
        const ulong rbase = ulong(row) * a.vocab;
        TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
          const short e = short(q * 4u + j);
          const uint col_lo = col_lo0 + j;
          if (col_lo < a.vocab) {
            const float v = float(bfloat(tot_lo[bb][e])) * le_lo[j];
            if ((a.flags & 1u) != 0u) logits_out[rbase + col_lo] = v;
            if ((a.flags & 2u) != 0u && dory_fp8_argmax_better(v, col_lo, bv, bid)) { bv = v; bid = col_lo; }
          }
          const uint col_hi = col_hi0 + j;
          if (col_hi < a.vocab) {
            const float v = float(bfloat(tot_hi[bb][e])) * le_hi[j];
            if ((a.flags & 1u) != 0u) logits_out[rbase + col_hi] = v;
            if ((a.flags & 2u) != 0u && dory_fp8_argmax_better(v, col_hi, bv, bid)) { bv = v; bid = col_hi; }
          }
        }
      }
      if ((a.flags & 2u) != 0u) {
        for (ushort d = 1u; d <= 8u; d <<= 3u) {
          const float ov = simd_shuffle_xor(bv, d);
          const uint oid = simd_shuffle_xor(bid, d);
          if (dory_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
        }
        if ((lane & 9u) == 0u && row < a.rows) {
          const ulong idx = ulong(row) * a.part_stride + tg.x;
          part_vals[idx] = bv;
          part_ids[idx] = bid;
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_dory_fp8_head_nax_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device float* logit_eff [[buffer(3)]],
    device float* logits_out [[buffer(4)]], device float* part_vals [[buffer(5)]],
    device uint* part_ids [[buffer(6)]], constant DoryFp8HeadArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 256];
  dory_fp8_nax_head_u4<1u, 1u, 6u, true, true>(
      X, W, S, logit_eff, logits_out, part_vals, part_ids, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_fp8_head_nax_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device float* logit_eff [[buffer(3)]],
    device float* logits_out [[buffer(4)]], device float* part_vals [[buffer(5)]],
    device uint* part_ids [[buffer(6)]], constant DoryFp8HeadArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[3 * 512];
  dory_fp8_nax_head_u4<1u, 1u, 4u, false, true>(
      X, W, S, logit_eff, logits_out, part_vals, part_ids, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_dory_fp8_head_nax_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device float* logit_eff [[buffer(3)]],
    device float* logits_out [[buffer(4)]], device float* part_vals [[buffer(5)]],
    device uint* part_ids [[buffer(6)]], constant DoryFp8HeadArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 2 * 512];
  dory_fp8_nax_head_u4<2u, 1u, 3u, false, false>(
      X, W, S, logit_eff, logits_out, part_vals, part_ids, a, tg, sg, lane, tg_part);
}


template <uint NSG_M>
inline void dory_fp8_nax_head_tgw(
    const device bfloat* X,
    const device uchar* W,
    const device uchar* S,
    const device float* logit_eff,
    device float* logits_out,
    device float* part_vals,
    device uint* part_ids,
    constant DoryFp8HeadArgs& a,
    uint2 tg,
    uint sg,
    uint lane,
    threadgroup bfloat* tg_w) {
  constexpr uint TG_ROWS = 16u * NSG_M;
  const uint row0 = tg.y * TG_ROWS, o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.vocab) return;
  const uint sg_row0 = row0 + sg * 16u;
  const uint sg_rows_rem = (sg_row0 < a.rows) ? min(a.rows - sg_row0, 16u) : 0u;
  const bool sg_live = (sg_rows_rem > 0u);
  const bool full_band = (sg_rows_rem == 16u);
  const short2 home = tfp::frag_home(ushort(lane));
  const uint r_hy = uint(home.y), c_hx = uint(home.x);
  const bool block128 = (a.row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);
  const uint tid = sg * 32u + lane;
  const uint r_init = tid >> 2u;
  const uint c4 = tid & 3u;
  constexpr uint R_STEP = (NSG_M * 32u) >> 2u;
  threadgroup bfloat4* tgw4 = reinterpret_cast<threadgroup bfloat4*>(tg_w);
  const device bfloat* Xs = sg_live ? (X + ulong(sg_row0) * a.k) : X;

  tfp::frag<float> tot_lo(0.0f), tot_hi(0.0f);
  const threadgroup bfloat* wb0 = tg_w + r_hy * 72u + c_hx;
  const threadgroup bfloat* wb1 = wb0 + 8u * 72u;
  const threadgroup bfloat* wb2 = wb0 + 16u * 72u;
  const threadgroup bfloat* wb3 = wb0 + 24u * 72u;

  for (uint cb = 0u; cb < a.kb; ++cb) {
    tfp::frag<float> plo(0.0f), phi(0.0f);
    TF_UNROLL for (uint seg = 0u; seg < 2u; ++seg) {
      const uint k_base = cb * 128u + seg * 64u;
      const uint k_off = k_base + c4 * 16u;
      TF_UNROLL for (uint r = r_init; r < 32u; r += R_STEP) {
        const uint col = o_sg + r;
        const uint4 q = (col < a.vocab)
            ? uint4(*reinterpret_cast<const device packed_uint4*>(W + ulong(col) * a.k + k_off))
            : uint4(0u);
        const uint dst = r * 18u + c4 * 4u;
        tgw4[dst + 0u] = dory_fp8_unpack4(q.x);
        tgw4[dst + 1u] = dory_fp8_unpack4(q.y);
        tgw4[dst + 2u] = dory_fp8_unpack4(q.z);
        tgw4[dst + 3u] = dory_fp8_unpack4(q.w);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_live) {
        TF_UNROLL for (uint kk = 0u; kk < 4u; ++kk) {
          const uint ko = kk * 16u;
          const tfp::frag<bfloat> b0(
              *reinterpret_cast<const threadgroup bfloat4*>(wb0 + ko),
              *reinterpret_cast<const threadgroup bfloat4*>(wb1 + ko));
          const tfp::frag<bfloat> b1(
              *reinterpret_cast<const threadgroup bfloat4*>(wb2 + ko),
              *reinterpret_cast<const threadgroup bfloat4*>(wb3 + ko));
          tfp::frag<bfloat> fa;
          dory_fp8_x_frag<false>(fa, Xs, a.k, 0u, k_base + ko, home, sg_rows_rem, full_band);
          dory_fp8_mma(plo, phi, fa, b0, b1);
        }
      }
      if (seg == 0u || cb + 1u < a.kb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_live) {
      dory_fp8_fold_cb<8>(tot_lo, tot_hi, plo, phi, S, a.scale_dtype, a.row_block, rb128, a.kb, cb, o_sg, c_hx, a.vocab, block128);
    }
  }
  if (!sg_live) return;

  const uint col_lo0 = o_sg + c_hx;
  const uint col_hi0 = col_lo0 + 16u;
  const float4 le_lo = (col_lo0 + 4u <= a.vocab)
      ? *reinterpret_cast<const device float4*>(logit_eff + col_lo0)
      : float4(col_lo0 < a.vocab ? logit_eff[col_lo0] : 0.0f,
               col_lo0 + 1u < a.vocab ? logit_eff[col_lo0 + 1u] : 0.0f,
               col_lo0 + 2u < a.vocab ? logit_eff[col_lo0 + 2u] : 0.0f,
               col_lo0 + 3u < a.vocab ? logit_eff[col_lo0 + 3u] : 0.0f);
  const float4 le_hi = (col_hi0 + 4u <= a.vocab)
      ? *reinterpret_cast<const device float4*>(logit_eff + col_hi0)
      : float4(col_hi0 < a.vocab ? logit_eff[col_hi0] : 0.0f,
               col_hi0 + 1u < a.vocab ? logit_eff[col_hi0 + 1u] : 0.0f,
               col_hi0 + 2u < a.vocab ? logit_eff[col_hi0 + 2u] : 0.0f,
               col_hi0 + 3u < a.vocab ? logit_eff[col_hi0 + 3u] : 0.0f);
  TF_UNROLL for (uint q = 0u; q < 2u; ++q) {
    const uint row = sg_row0 + r_hy + q * 8u;
    float bv = 0.0f;
    uint bid = 0xffffffffu;
    if (row < a.rows) {
      const ulong rbase = ulong(row) * a.vocab;
      TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
        const short e = short(q * 4u + j);
        const uint col_lo = col_lo0 + j;
        if (col_lo < a.vocab) {
          const float v = float(bfloat(tot_lo[e])) * le_lo[j];
          if ((a.flags & 1u) != 0u) logits_out[rbase + col_lo] = v;
          if ((a.flags & 2u) != 0u && dory_fp8_argmax_better(v, col_lo, bv, bid)) { bv = v; bid = col_lo; }
        }
        const uint col_hi = col_hi0 + j;
        if (col_hi < a.vocab) {
          const float v = float(bfloat(tot_hi[e])) * le_hi[j];
          if ((a.flags & 1u) != 0u) logits_out[rbase + col_hi] = v;
          if ((a.flags & 2u) != 0u && dory_fp8_argmax_better(v, col_hi, bv, bid)) { bv = v; bid = col_hi; }
        }
      }
    }
    if ((a.flags & 2u) != 0u) {
      for (ushort d = 1u; d <= 8u; d <<= 3u) {
        const float ov = simd_shuffle_xor(bv, d);
        const uint oid = simd_shuffle_xor(bid, d);
        if (dory_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
      }
      if ((lane & 9u) == 0u && row < a.rows) {
        const ulong idx = ulong(row) * a.part_stride + tg.x;
        part_vals[idx] = bv;
        part_ids[idx] = bid;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_fp8_head_nax_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], const device float* logit_eff [[buffer(3)]],
    device float* logits_out [[buffer(4)]], device float* part_vals [[buffer(5)]],
    device uint* part_ids [[buffer(6)]], constant DoryFp8HeadArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_w[32 * 72];
  dory_fp8_nax_head_tgw<4u>(
      X, W, S, logit_eff, logits_out, part_vals, part_ids, a, tg, sg, lane, tg_w);
}
