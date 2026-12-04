// Native 128x128 OCP E4M3FN Block-FP8 NAX GEMM and logits kernels (0-ULP FP32 exact).
#pragma METAL fp contract(off)

struct InkFp8MatmulArgs {
  uint rows, n, k, kb;
  uint row_block, scale_dtype, x_stride, y_stride;
};

struct InkFp8LogitsArgs {
  uint rows, vocab, k, kb;
  uint row_block, scale_dtype, part_stride, flags;
  float softcap;
  uint pad;
};

constant ushort k_ink_fp8_e4m3_bf16[256] = {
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

inline bfloat4 ink_fp8_unpack4(uint q) {
  return as_type<bfloat4>(ushort4(
      k_ink_fp8_e4m3_bf16[q & 0xFFu], k_ink_fp8_e4m3_bf16[(q >> 8u) & 0xFFu],
      k_ink_fp8_e4m3_bf16[(q >> 16u) & 0xFFu], k_ink_fp8_e4m3_bf16[q >> 24u]));
}

inline bfloat4 ink_fp8_unpack4_alu(uint q) {
  const ushort4 b = ushort4(as_type<uchar4>(q));
  const ushort4 mag = b & ushort4(0x7Fu);
  const ushort4 sgn = (b & ushort4(0x80u)) << 8u;
  const ushort4 norm = sgn | ((mag << 4u) + ushort4(0x3C00u));
  const ushort4 sub = sgn | as_type<ushort4>(bfloat4(half4(mag) * as_type<half>(ushort(0x1800u))));
  ushort4 out = select(norm, sub, mag < ushort4(8u));
  out = select(out, ushort4(0x7FC0u), mag == ushort4(0x7Fu));
  return as_type<bfloat4>(out);
}

inline float ink_fp8_scale(const device uchar* s, uint scale_dtype, ulong idx) {
  if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx];
  if (scale_dtype == 1u) return float(reinterpret_cast<const device bfloat*>(s)[idx]);
  return float(reinterpret_cast<const device half*>(s)[idx]);
}

inline float ink_fp8_cap(float x, float c) {
  return c * precise::tanh(precise::divide(x, c));
}

inline bool ink_fp8_argmax_better(float a, uint ia, float b, uint ib) {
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
inline uint4 ink_fp8_xpose4(uint4 q, bool p0, bool p1) {
  const uint2 s1 = simd_shuffle_xor(p0 ? uint2(q.x, q.z) : uint2(q.y, q.w), 1u);
  const uint a0 = p0 ? s1.x : q.x;
  const uint a1 = p0 ? q.y : s1.x;
  const uint a2 = p0 ? s1.y : q.z;
  const uint a3 = p0 ? q.w : s1.y;
  const uint2 s2 = simd_shuffle_xor(p1 ? uint2(a0, a1) : uint2(a2, a3), 8u);
  return uint4(p1 ? s2.x : a0, p1 ? s2.y : a1, p1 ? a2 : s2.x, p1 ? a3 : s2.y);
}

template <bool ROWS8>
inline void ink_fp8_x_frag(thread tfp::frag<bfloat>& fa, const device bfloat* Xr, uint x_stride,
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
inline void ink_fp8_fold_cb(thread tfp::frag<float>& tot_lo, thread tfp::frag<float>& tot_hi,
                            thread const tfp::frag<float>& plo, thread const tfp::frag<float>& phi,
                            const device uchar* S, uint scale_dtype, uint row_block, ulong rb128,
                            uint kb, uint cb, uint o_sg, uint hx, uint n, bool block128) {
  if (block128) {
    const float sc = ink_fp8_scale(S, scale_dtype, rb128 * kb + cb);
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
      s_lo[j] = (col_lo < n) ? ink_fp8_scale(S, scale_dtype, ulong(col_lo / row_block) * kb + cb) : 0.0f;
      s_hi[j] = (col_hi < n) ? ink_fp8_scale(S, scale_dtype, ulong(col_hi / row_block) * kb + cb) : 0.0f;
    }
    TF_UNROLL
    for (short e = 0; e < E_CNT; ++e) {
      const uint j = uint(e & 3);
      tot_lo[e] = fma(s_lo[j], plo[e], tot_lo[e]);
      tot_hi[e] = fma(s_hi[j], phi[e], tot_hi[e]);
    }
  }
}

inline void ink_fp8_store_one_band16(thread const tfp::frag<float>& tot_lo, thread const tfp::frag<float>& tot_hi,
                                     device bfloat* Yr, uint y_stride, uint bb, uint rows_rem, uint n_rem, short2 home) {
  const int r_off = int(bb * 16u);
  if (n_rem == 32u && 16u * (bb + 1u) <= rows_rem) {
    tfp::frag_put(tot_lo, Yr, int(y_stride), r_off, 0, home);
    tfp::frag_put(tot_hi, Yr, int(y_stride), r_off, 16, home);
  } else {
    tfp::frag_put_in(tot_lo, Yr, int(y_stride), r_off, 0, home, int(rows_rem), int(n_rem));
    tfp::frag_put_in(tot_hi, Yr, int(y_stride), r_off, 16, home, int(rows_rem), int(n_rem));
  }
}

template <uint BANDS, bool ROWS8>
inline void ink_fp8_store_bands(thread const tfp::frag<float>* tot_lo, thread const tfp::frag<float>* tot_hi,
                                device bfloat* Yr, uint y_stride, uint rows_rem, uint n_rem, short2 home) {
  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem == 0u ? 0u : (rows_rem + 15u) / 16u);
  const bool full_n = (n_rem == 32u);
  if (ROWS8) {
    const uint rr = uint(home.y);
    if (rr >= rows_rem) return;
    if (full_n) {
      *reinterpret_cast<device bfloat4*>(Yr + ulong(rr) * y_stride + uint(home.x)) =
          bfloat4(bfloat(tot_lo[0][0]), bfloat(tot_lo[0][1]), bfloat(tot_lo[0][2]), bfloat(tot_lo[0][3]));
      *reinterpret_cast<device bfloat4*>(Yr + ulong(rr) * y_stride + uint(home.x) + 16u) =
          bfloat4(bfloat(tot_hi[0][0]), bfloat(tot_hi[0][1]), bfloat(tot_hi[0][2]), bfloat(tot_hi[0][3]));
      return;
    }
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      const uint c0 = uint(home.x) + uint(e);
      const uint c1 = c0 + 16u;
      if (c0 < n_rem) Yr[ulong(rr) * y_stride + c0] = bfloat(tot_lo[0][e]);
      if (c1 < n_rem) Yr[ulong(rr) * y_stride + c1] = bfloat(tot_hi[0][e]);
    }
    return;
  }
  TF_UNROLL
  for (uint bb = 0u; bb < BANDS; ++bb) {
    if (BANDS == 1u || bb < n_bands) {
      ink_fp8_store_one_band16(tot_lo[bb], tot_hi[bb], Yr, y_stride, bb, rows_rem, n_rem, home);
    }
  }
}

// Coalesced uint4 + 4-lane shuffle transpose + LUT + 2D-SG (NSG_M x NSG_K) exact 32-col NAX accumulator.
template <uint NSG_M, uint BANDS, uint NSG_K, bool ROWS8, bool PREFETCH>
inline void ink_fp8_nax_accum_u4(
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
        const uint4 t0 = ink_fp8_xpose4(q0, p0, p1);
        const uint4 t1 = ink_fp8_xpose4(q1, p0, p1);
        const uint4 t2 = ink_fp8_xpose4(q2, p0, p1);
        const uint4 t3 = ink_fp8_xpose4(q3, p0, p1);
        TF_UNROLL for (uint kk = 0u; kk < 4u; ++kk) {
          const tfp::frag<bfloat> b0(ink_fp8_unpack4(t0[kk]), ink_fp8_unpack4(t1[kk]));
          const tfp::frag<bfloat> b1(ink_fp8_unpack4(t2[kk]), ink_fp8_unpack4(t3[kk]));
          const uint k_off = boff + kk * 16u;
          TF_UNROLL for (uint bb = 0u; bb < BANDS; ++bb) {
            if (BANDS == 1u || bb < n_bands) {
              const bool full_band = ROWS8 ? (m_rows_rem >= 8u) : (16u * (bb + 1u) <= m_rows_rem);
              tfp::frag<bfloat> fa;
              ink_fp8_x_frag<ROWS8>(fa, Xm, x_stride, bb * 16u, k_off, home, m_rows_rem, full_band);
              ink2_mma(plo[bb], phi[bb], fa, b0, b1);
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
        ink_fp8_fold_cb<E_CNT>(tot_lo[bb], tot_hi[bb], plo[bb], phi[bb], S, scale_dtype, row_block, rb128, kb, cb0, o_sg, hx, n, block128);
        for (uint s = 1u; s < n_act; ++s) {
          const threadgroup float* sp = tg_part + sg_m * m_stride + (s - 1u) * SLOT_FLOATS;
          tfp::frag<float> slo(0.0f), shi(0.0f);
          TF_UNROLL for (short e = 0; e < E_CNT; ++e) {
            slo[e] = sp[uint(e) * 32u + lane];
            shi[e] = sp[uint(E_CNT + e) * 32u + lane];
          }
          ink_fp8_fold_cb<E_CNT>(tot_lo[bb], tot_hi[bb], slo, shi, S, scale_dtype, row_block, rb128, kb, cb0 + s, o_sg, hx, n, block128);
        }
      }
      if (NSG_K > 1u && (bb + 1u < BANDS || cb0 + NSG_K < kb)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// 4-SG matmul2d(64, BN, 128) padded-TG accumulator for r64 (BN=32 LUT), pf64 (BN=64 ALU), and r64 logits (BN=64 LUT).
template <int BN, bool ALU, typename DstT>
inline void ink_fp8_nax_accum_pf(const device bfloat* Xr, const device uchar* W, const device uchar* S,
                                 uint rows_rem, uint n, uint k, uint kb, uint row_block, uint scale_dtype,
                                 uint x_stride, uint o_sg, uint sg, uint lane,
                                 threadgroup bfloat* tg_w, thread DstT& tot) {
  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(64, BN, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(Xr), dextents<int32_t, 2>(int(x_stride), int(rows_rem)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_w, dextents<int32_t, 2>(136, BN));
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto part = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  if (rows_rem == 0u) return;

  const uint tid = sg * 32u + lane;
  const uint r_base = tid >> 3, c4 = tid & 7u;
  const bool block128 = (row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);
  threadgroup bfloat4* tgw4 = reinterpret_cast<threadgroup bfloat4*>(tg_w);

  for (uint cb = 0u; cb < kb; ++cb) {
    const uint k_base = cb * 128u, k_off = k_base + c4 * 16u;
    TF_UNROLL for (uint r = r_base; r < uint(BN); r += 16u) {
      const uint col = o_sg + r;
      const uint4 q = (col < n) ? uint4(*reinterpret_cast<const device packed_uint4*>(W + ulong(col) * k + k_off)) : uint4(0u);
      const uint dst = r * 34u + c4 * 4u;
      tgw4[dst + 0u] = ALU ? ink_fp8_unpack4_alu(q.x) : ink_fp8_unpack4(q.x);
      tgw4[dst + 1u] = ALU ? ink_fp8_unpack4_alu(q.y) : ink_fp8_unpack4(q.y);
      tgw4[dst + 2u] = ALU ? ink_fp8_unpack4_alu(q.z) : ink_fp8_unpack4(q.z);
      tgw4[dst + 3u] = ALU ? ink_fp8_unpack4_alu(q.w) : ink_fp8_unpack4(q.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto ak = tx.slice(int(k_base), 0);
      auto bk = tw.slice(0, 0);
      op.run(ak, bk, part);
    }
    if (block128) {
      const float sc = ink_fp8_scale(S, scale_dtype, rb128 * kb + cb);
      TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = fma(sc, part[i], tot[i]);
    } else {
      TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) {
        auto idx = tot.get_multidimensional_index(i);
        const uint col = o_sg + uint(idx[0]);
        const float sc = (col < n) ? ink_fp8_scale(S, scale_dtype, ulong(col / row_block) * kb + cb) : 0.0f;
        tot[i] = fma(sc, part[i], tot[i]);
      }
    }
    if (cb + 1u < kb) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <typename DstT>
inline void ink_fp8_store_coop(thread const DstT& tot, device bfloat* Yo, uint y_stride, uint rows_rem, uint n_rem) {
  TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rows_rem && c < n_rem) Yo[ulong(r) * y_stride + c] = bfloat(tot[i]);
    }
  }
}

template <uint NSG_K, bool ROWS8, bool PREFETCH>
inline void ink_fp8_nax_gemm_u4(const device bfloat* X, const device uchar* W, const device uchar* S,
                                device bfloat* Y, constant InkFp8MatmulArgs& a, uint2 tg, uint sg,
                                uint lane, threadgroup float* tg_part) {
  constexpr uint TG_ROWS = ROWS8 ? 8u : 16u;
  const uint row0 = tg.y * TG_ROWS, o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.n) return;
  const uint rows_rem = min(a.rows - row0, TG_ROWS), n_rem = min(a.n - o_sg, 32u);
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> tot_lo[1], tot_hi[1];
  ink_fp8_nax_accum_u4<1u, 1u, NSG_K, ROWS8, PREFETCH>(
      X + ulong(row0) * a.x_stride, W, S, rows_rem, a.n, a.k, a.kb, a.row_block, a.scale_dtype,
      a.x_stride, o_sg, sg, lane, home, tg_part, tot_lo, tot_hi);
  if (sg == 0u) ink_fp8_store_bands<1u, ROWS8>(tot_lo, tot_hi, Y + ulong(row0) * a.y_stride + o_sg, a.y_stride, rows_rem, n_rem, home);
}

[[kernel, max_total_threads_per_threadgroup(96)]] void tf_ink2_fp8_gemm_nax_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 256];
  ink_fp8_nax_gemm_u4<3u, true, true>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(96)]] void tf_ink2_fp8_gemm_nax_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 512];
  ink_fp8_nax_gemm_u4<3u, false, true>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(96)]] void tf_ink2_fp8_gemm_nax_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 512];
  ink_fp8_nax_gemm_u4<3u, false, true>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_gemm_nax_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat tg_w[32 * 136];
  const uint row0 = tg.y * 64u, o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.n) return;
  const uint rows_rem = min(a.rows - row0, 64u), n_rem = min(a.n - o_sg, 32u);
  constexpr auto desc = matmul2d_descriptor(64, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.x_stride), dextents<int32_t, 2>(int(a.x_stride), int(rows_rem)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_w, dextents<int32_t, 2>(136, 32));
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  ink_fp8_nax_accum_pf<32, false>(
      X + ulong(row0) * a.x_stride, W, S, rows_rem, a.n, a.k, a.kb, a.row_block, a.scale_dtype,
      a.x_stride, o_sg, sg, lane, tg_w, tot);
  ink_fp8_store_coop(tot, Y + ulong(row0) * a.y_stride + o_sg, a.y_stride, rows_rem, n_rem);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_gemm_nax_pf64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat tg_w[64 * 136];
  const uint row0 = tg.y * 64u, o_sg = tg.x * 64u;
  if (row0 >= a.rows || o_sg >= a.n) return;
  const uint rows_rem = min(a.rows - row0, 64u), n_rem = min(a.n - o_sg, 64u);
  constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.x_stride), dextents<int32_t, 2>(int(a.x_stride), int(rows_rem)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_w, dextents<int32_t, 2>(136, 64));
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  ink_fp8_nax_accum_pf<64, true>(
      X + ulong(row0) * a.x_stride, W, S, rows_rem, a.n, a.k, a.kb, a.row_block, a.scale_dtype,
      a.x_stride, o_sg, sg, lane, tg_w, tot);
  ink_fp8_store_coop(tot, Y + ulong(row0) * a.y_stride + o_sg, a.y_stride, rows_rem, n_rem);
}
