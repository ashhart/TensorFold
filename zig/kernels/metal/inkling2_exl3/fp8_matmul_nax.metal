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

template <bool ROWS8>
inline void ink_fp8_x_frag(thread tfp::frag<bfloat>& fa, const device bfloat* Xr, uint x_stride,
                           uint r_off, uint k_off, short2 home, uint rows_rem, bool full_band) {
  const uint r0 = r_off + uint(home.y);
  const uint c = k_off + uint(home.x);
  if (ROWS8) {
    const bfloat4 v0 = (r0 < rows_rem) ? *reinterpret_cast<const device bfloat4*>(Xr + ulong(r0) * x_stride + c) : bfloat4(bfloat(0.0f));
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

template <uint BANDS, bool ROWS8>
inline void ink_fp8_block_mma(const device bfloat* Xr, uint x_stride, uint rows_rem, uint n_bands,
                              const device uint* w0, const device uint* w1, const device uint* w2, const device uint* w3,
                              bool full_n, bool v0, bool v1, bool v2, bool v3, uint cb, short2 home,
                              thread tfp::frag<float>* part_lo, thread tfp::frag<float>* part_hi) {
  const uint k_base = cb * 128u;
  const uint off_cb = cb * 32u;
  if (full_n) {
    for (uint kk = 0u; kk < 8u; ++kk) {
      const uint off4 = off_cb + kk * 4u;
      const tfp::frag<bfloat> b0(ink_fp8_unpack4(w0[off4]), ink_fp8_unpack4(w1[off4]));
      const tfp::frag<bfloat> b1(ink_fp8_unpack4(w2[off4]), ink_fp8_unpack4(w3[off4]));
      TF_UNROLL
      for (uint bb = 0u; bb < BANDS; ++bb) {
        if (BANDS == 1u || bb < n_bands) {
          tfp::frag<bfloat> fa;
          ink_fp8_x_frag<ROWS8>(fa, Xr, x_stride, bb * 16u, k_base + kk * 16u, home, rows_rem, !ROWS8 && (16u * (bb + 1u) <= rows_rem));
          ink2_mma(part_lo[bb], part_hi[bb], fa, b0, b1);
        }
      }
    }
  } else {
    for (uint kk = 0u; kk < 8u; ++kk) {
      const uint off4 = off_cb + kk * 4u;
      const tfp::frag<bfloat> b0(
          v0 ? ink_fp8_unpack4(w0[off4]) : bfloat4(bfloat(0.0f)),
          v1 ? ink_fp8_unpack4(w1[off4]) : bfloat4(bfloat(0.0f)));
      const tfp::frag<bfloat> b1(
          v2 ? ink_fp8_unpack4(w2[off4]) : bfloat4(bfloat(0.0f)),
          v3 ? ink_fp8_unpack4(w3[off4]) : bfloat4(bfloat(0.0f)));
      TF_UNROLL
      for (uint bb = 0u; bb < BANDS; ++bb) {
        if (BANDS == 1u || bb < n_bands) {
          tfp::frag<bfloat> fa;
          ink_fp8_x_frag<ROWS8>(fa, Xr, x_stride, bb * 16u, k_base + kk * 16u, home, rows_rem, !ROWS8 && (16u * (bb + 1u) <= rows_rem));
          ink2_mma(part_lo[bb], part_hi[bb], fa, b0, b1);
        }
      }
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

// K-split 32-col LUT accumulator (ascending cb fold on sg 0).
template <uint BANDS, uint NSG, bool ROWS8>
inline void ink_fp8_nax_accum_ks(const device bfloat* Xr, const device uchar* W, const device uchar* S,
                                 uint rows_rem, uint n, uint k, uint kb, uint row_block, uint scale_dtype,
                                 uint x_stride, uint o_sg, uint sg, uint lane, short2 home,
                                 threadgroup float* tg_part,
                                 thread tfp::frag<float>* tot_lo, thread tfp::frag<float>* tot_hi) {
  constexpr short E_CNT = ROWS8 ? 4 : 8;
  constexpr uint SLOT_FLOATS = uint(2 * E_CNT) * 32u;
  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem == 0u ? 0u : (rows_rem + 15u) / 16u);
  const uint hy = uint(home.y);
  const uint hx = uint(home.x);
  const bool full_n = (o_sg + 32u <= n);
  const bool v0 = full_n || (o_sg + hy < n);
  const bool v1 = full_n || (o_sg + hy + 8u < n);
  const bool v2 = full_n || (o_sg + hy + 16u < n);
  const bool v3 = full_n || (o_sg + hy + 24u < n);
  const device uint* w0 = v0 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy) * k + hx) : nullptr;
  const device uint* w1 = v1 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 8u) * k + hx) : nullptr;
  const device uint* w2 = v2 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 16u) * k + hx) : nullptr;
  const device uint* w3 = v3 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 24u) * k + hx) : nullptr;
  const bool block128 = (row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);

  TF_UNROLL
  for (uint bb = 0u; bb < BANDS; ++bb) {
    tot_lo[bb] = tfp::frag<float>(0.0f);
    tot_hi[bb] = tfp::frag<float>(0.0f);
  }
  if (rows_rem == 0u) return;

  for (uint cb0 = 0u; cb0 < kb; cb0 += NSG) {
    const uint cb = cb0 + sg;
    tfp::frag<float> part_lo[BANDS];
    tfp::frag<float> part_hi[BANDS];
    if (cb < kb) {
      TF_UNROLL
      for (uint bb = 0u; bb < BANDS; ++bb) {
        part_lo[bb] = tfp::frag<float>(0.0f);
        part_hi[bb] = tfp::frag<float>(0.0f);
      }
      ink_fp8_block_mma<BANDS, ROWS8>(Xr, x_stride, rows_rem, n_bands, w0, w1, w2, w3, full_n, v0, v1, v2, v3, cb, home, part_lo, part_hi);
    }
    const uint n_act = min(NSG, kb - cb0);
    for (uint bb = 0u; bb < BANDS; ++bb) {
      const bool band_live = (BANDS == 1u) || (bb < n_bands);
      if (NSG > 1u && sg > 0u && cb < kb && band_live) {
        threadgroup float* dst = tg_part + (sg - 1u) * SLOT_FLOATS;
        TF_UNROLL
        for (short e = 0; e < E_CNT; ++e) {
          dst[uint(e) * 32u + lane] = part_lo[bb][e];
          dst[uint(E_CNT + e) * 32u + lane] = part_hi[bb][e];
        }
      }
      if (NSG > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u && band_live) {
        ink_fp8_fold_cb<E_CNT>(tot_lo[bb], tot_hi[bb], part_lo[bb], part_hi[bb], S, scale_dtype, row_block, rb128, kb, cb0, o_sg, hx, n, block128);
        for (uint s = 1u; s < n_act; ++s) {
          const threadgroup float* sp = tg_part + (s - 1u) * SLOT_FLOATS;
          tfp::frag<float> slo(0.0f), shi(0.0f);
          TF_UNROLL
          for (short e = 0; e < E_CNT; ++e) {
            slo[e] = sp[uint(e) * 32u + lane];
            shi[e] = sp[uint(E_CNT + e) * 32u + lane];
          }
          ink_fp8_fold_cb<E_CNT>(tot_lo[bb], tot_hi[bb], slo, shi, S, scale_dtype, row_block, rb128, kb, cb0 + s, o_sg, hx, n, block128);
        }
      }
      if (NSG > 1u && (bb + 1u < BANDS || cb0 + NSG < kb)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Register-direct matmul2d(32, 32, 32) LUT K-split accumulator for r64 GEMM/proj6 and r32 logits.
template <uint NSG_K, typename DstT>
inline void ink_fp8_nax_accum_rk32(const device bfloat* Xr, const device uchar* W, const device uchar* S,
                                   uint rows_rem, uint n, uint k, uint kb, uint row_block, uint scale_dtype,
                                   uint x_stride, uint o_sg, uint sg, uint lane, short2 home,
                                   threadgroup float* tg_part, thread DstT& tot) {
  using namespace mpp::tensor_ops;
  constexpr auto d_mul = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroup> op_mul;
  matmul2d<d_mac, execution_simdgroup> op_mac;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(Xr), dextents<int32_t, 2>(int(x_stride), int(rows_rem)));
  auto a0 = tx.slice(0, 0);
  auto rb = op_mul.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto part = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(rb)>, float>();
  TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;
  if (rows_rem == 0u) return;

  const uint hy = uint(home.y), hx = uint(home.x);
  const bool full_n = (o_sg + 32u <= n);
  const bool v0 = full_n || (o_sg + hy < n), v1 = full_n || (o_sg + hy + 8u < n);
  const bool v2 = full_n || (o_sg + hy + 16u < n), v3 = full_n || (o_sg + hy + 24u < n);
  const device uint* w0 = v0 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy) * k + hx) : nullptr;
  const device uint* w1 = v1 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 8u) * k + hx) : nullptr;
  const device uint* w2 = v2 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 16u) * k + hx) : nullptr;
  const device uint* w3 = v3 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 24u) * k + hx) : nullptr;
  const bool block128 = (row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);
  thread bfloat4* rb4 = reinterpret_cast<thread bfloat4*>(&rb[0]);

  for (uint cb0 = 0u; cb0 < kb; cb0 += NSG_K) {
    const uint cb = cb0 + sg;
    if (cb < kb) {
      const uint k_base = cb * 128u, off_cb = cb * 32u;
      TF_UNROLL for (uint seg = 0u; seg < 4u; ++seg) {
        const uint off_seg = off_cb + seg * 8u;
        TF_UNROLL for (uint kk = 0u; kk < 2u; ++kk) {
          const uint off4 = off_seg + kk * 4u, dst = kk * 4u;
          rb4[dst + 0u] = (full_n || v0) ? ink_fp8_unpack4(w0[off4]) : bfloat4(bfloat(0.0f));
          rb4[dst + 1u] = (full_n || v1) ? ink_fp8_unpack4(w1[off4]) : bfloat4(bfloat(0.0f));
          rb4[dst + 2u] = (full_n || v2) ? ink_fp8_unpack4(w2[off4]) : bfloat4(bfloat(0.0f));
          rb4[dst + 3u] = (full_n || v3) ? ink_fp8_unpack4(w3[off4]) : bfloat4(bfloat(0.0f));
        }
        auto ak = tx.slice(int(k_base + seg * 32u), 0);
        if (seg == 0u) op_mul.run(ak, rb, part);
        else op_mac.run(ak, rb, part);
      }
      if (NSG_K > 1u && sg > 0u) {
        threadgroup float* dst = tg_part + (sg - 1u) * 1024u + lane * 32u;
        TF_UNROLL for (ushort i = 0; i < part.get_capacity(); ++i) dst[i] = part[i];
      }
    }
    if (NSG_K > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint n_act = min(NSG_K, kb - cb0);
      if (block128) {
        const float sc0 = ink_fp8_scale(S, scale_dtype, rb128 * kb + cb0);
        TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = fma(sc0, part[i], tot[i]);
        for (uint s = 1u; s < n_act; ++s) {
          const float sc = ink_fp8_scale(S, scale_dtype, rb128 * kb + cb0 + s);
          const threadgroup float* sp = tg_part + (s - 1u) * 1024u + lane * 32u;
          TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = fma(sc, sp[i], tot[i]);
        }
      } else {
        TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) {
          auto idx = tot.get_multidimensional_index(i);
          const uint col = o_sg + uint(idx[0]);
          const ulong rblk = (col < n) ? ulong(col / row_block) : 0ul;
          const float sc0 = (col < n) ? ink_fp8_scale(S, scale_dtype, rblk * kb + cb0) : 0.0f;
          tot[i] = fma(sc0, part[i], tot[i]);
          for (uint s = 1u; s < n_act; ++s) {
            const float sc = (col < n) ? ink_fp8_scale(S, scale_dtype, rblk * kb + cb0 + s) : 0.0f;
            const threadgroup float* sp = tg_part + (s - 1u) * 1024u + lane * 32u;
            tot[i] = fma(sc, sp[i], tot[i]);
          }
        }
      }
    }
    if (NSG_K > 1u && cb0 + NSG_K < kb) threadgroup_barrier(mem_flags::mem_threadgroup);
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

template <uint BANDS, uint NSG, bool ROWS8>
inline void ink_fp8_nax_gemm_ks(const device bfloat* X, const device uchar* W, const device uchar* S,
                                device bfloat* Y, constant InkFp8MatmulArgs& a, uint2 tg, uint sg,
                                uint lane, threadgroup float* tg_part) {
  constexpr uint TG_ROWS = ROWS8 ? 8u : (16u * BANDS);
  const uint row0 = tg.y * TG_ROWS, o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.n) return;
  const uint rows_rem = min(a.rows - row0, TG_ROWS), n_rem = min(a.n - o_sg, 32u);
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> tot_lo[BANDS], tot_hi[BANDS];
  ink_fp8_nax_accum_ks<BANDS, NSG, ROWS8>(
      X + ulong(row0) * a.x_stride, W, S, rows_rem, a.n, a.k, a.kb, a.row_block, a.scale_dtype,
      a.x_stride, o_sg, sg, lane, home, tg_part, tot_lo, tot_hi);
  if (sg == 0u) ink_fp8_store_bands<BANDS, ROWS8>(tot_lo, tot_hi, Y + ulong(row0) * a.y_stride + o_sg, a.y_stride, rows_rem, n_rem, home);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_gemm_nax_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 256];
  ink_fp8_nax_gemm_ks<1u, 6u, true>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_gemm_nax_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 512];
  ink_fp8_nax_gemm_ks<1u, 6u, false>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(96)]] void tf_ink2_fp8_gemm_nax_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 512];
  ink_fp8_nax_gemm_ks<1u, 3u, false>(X, W, S, Y, a, tg, sg, lane, tg_part);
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
