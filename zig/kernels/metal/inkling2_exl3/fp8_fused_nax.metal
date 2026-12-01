// Fused native 128x128 OCP E4M3FN Block-FP8 NAX proj6 and 32-col wo_conv_partial (0-ULP exact).

struct InkFp8Proj6Args {
  uint rows, k, kb, nq;
  uint nk, nv, nr, ng;
  uint ns, rb_q, rb_k, rb_v;
  uint rb_r, rb_g, dt_q, dt_k;
  uint dt_v, dt_r, dt_g, pad;
};

struct InkFp8ConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};

struct InkFp8TreeSeg {
  uint row0, rows, base_pos, pad;
  uint depths[16];
  uint4 conv_taps[16];
  uchar anc_row[16][16];
};

struct InkFp8WoConvArgs {
  ulong raw_base;
  uint rows, n, k, kb;
  uint row_block, scale_dtype, n_segs, boundary;
  uint is_tree, pad;
};

inline void ink_fp8_bf16_w_frag(thread tfp::frag<bfloat>& f, const device bfloat* Wc, uint k,
                                uint r_off, uint k_off, short2 home, uint n_rem) {
  const uint r0 = r_off + uint(home.y), r1 = r0 + 8u, c = k_off + uint(home.x);
  const bfloat4 v0 = (r0 < n_rem) ? *reinterpret_cast<const device bfloat4*>(Wc + ulong(r0) * k + c) : bfloat4(bfloat(0.0f));
  const bfloat4 v1 = (r1 < n_rem) ? *reinterpret_cast<const device bfloat4*>(Wc + ulong(r1) * k + c) : bfloat4(bfloat(0.0f));
  f = tfp::frag<bfloat>(v0, v1);
}

// Parallel K-split 0-ULP BF16 sink matching dense_units.metal (8 K-chunks summed in strict order 0..7).
template <uint BANDS, uint NSG, bool ROWS8>
inline void ink_fp8_sink_exact_ks(const device bfloat* Xr, const device bfloat* Wc, device bfloat* Yr,
                                  uint rows_rem, uint n_rem, uint k, uint ldy, uint ksg, uint lane,
                                  short2 home, threadgroup float* tg_part) {
  constexpr short E_CNT = ROWS8 ? 4 : 8;
  constexpr uint SLOT_FLOATS = uint(2 * E_CNT) * 32u;
  const uint steps = k / 128u;
  if (steps == 0u) return;
  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem == 0u ? 0u : (rows_rem + 15u) / 16u);
  for (uint bb = 0u; bb < BANDS; ++bb) {
    const bool band_live = (rows_rem > 0u) && (BANDS == 1u || bb < n_bands);
    const bool full_band = !ROWS8 && (16u * (bb + 1u) <= rows_rem);
    tfp::frag<float> acc_lo(0.0f), acc_hi(0.0f);
    for (uint o0 = 0u; o0 < 8u; o0 += NSG) {
      const uint o = o0 + ksg;
      tfp::frag<float> plo(0.0f), phi(0.0f);
      if (o < 8u && band_live) {
        for (uint b = o * steps; b < (o + 1u) * steps; ++b) {
          const uint k_off = 16u * b;
          tfp::frag<bfloat> b0, b1, fa;
          ink_fp8_bf16_w_frag(b0, Wc, k, 0u, k_off, home, n_rem);
          ink_fp8_bf16_w_frag(b1, Wc, k, 16u, k_off, home, n_rem);
          ink_fp8_x_frag<ROWS8>(fa, Xr, k, bb * 16u, k_off, home, rows_rem, full_band);
          ink2_mma(plo, phi, fa, b0, b1);
        }
        if (ksg > 0u) {
          threadgroup float* dst = tg_part + (ksg - 1u) * SLOT_FLOATS;
          TF_UNROLL for (short e = 0; e < E_CNT; ++e) {
            dst[uint(e) * 32u + lane] = plo[e];
            dst[uint(E_CNT + e) * 32u + lane] = phi[e];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ksg == 0u && band_live) {
        if (o0 == 0u) { acc_lo = plo; acc_hi = phi; } else { acc_lo += plo; acc_hi += phi; }
        for (uint s = 1u; s < NSG && o0 + s < 8u; ++s) {
          const threadgroup float* sp = tg_part + (s - 1u) * SLOT_FLOATS;
          TF_UNROLL for (short e = 0; e < E_CNT; ++e) {
            acc_lo[e] += sp[uint(e) * 32u + lane];
            acc_hi[e] += sp[uint(E_CNT + e) * 32u + lane];
          }
        }
      }
      if (o0 + NSG < 8u || bb + 1u < BANDS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ksg == 0u && band_live) {
      if (ROWS8) {
        const uint rr = uint(home.y);
        if (rr < rows_rem) {
          TF_UNROLL for (short e = 0; e < 4; ++e) {
            const uint c0 = uint(home.x) + uint(e), c1 = c0 + 16u;
            if (c0 < n_rem) Yr[ulong(rr) * ldy + c0] = bfloat(acc_lo[e]);
            if (c1 < n_rem) Yr[ulong(rr) * ldy + c1] = bfloat(acc_hi[e]);
          }
        }
      } else {
        ink_fp8_store_one_band16(acc_lo, acc_hi, Yr, ldy, bb, rows_rem, n_rem, home);
      }
    }
  }
}

// Per-band 0-B-TG 0-ULP BF16 sink for 4-SG and prefill proj6.
inline void ink_fp8_sink_exact_band(const device bfloat* Xr, const device bfloat* Wc, device bfloat* Yr,
                                    uint rows_rem, uint n_rem, uint k, uint ldy, uint bb, short2 home) {
  const uint steps = k / 128u;
  if (steps == 0u || bb * 16u >= rows_rem) return;
  const bool full_band = (16u * (bb + 1u) <= rows_rem);
  tfp::frag<float> acc_lo(0.0f), acc_hi(0.0f);
  for (uint o = 0u; o < 8u; ++o) {
    tfp::frag<float> plo(0.0f), phi(0.0f);
    for (uint b = o * steps; b < (o + 1u) * steps; ++b) {
      const uint k_off = 16u * b;
      tfp::frag<bfloat> b0, b1, fa;
      ink_fp8_bf16_w_frag(b0, Wc, k, 0u, k_off, home, n_rem);
      ink_fp8_bf16_w_frag(b1, Wc, k, 16u, k_off, home, n_rem);
      ink_fp8_x_frag<false>(fa, Xr, k, bb * 16u, k_off, home, rows_rem, full_band);
      ink2_mma(plo, phi, fa, b0, b1);
    }
    if (o == 0u) { acc_lo = plo; acc_hi = phi; } else { acc_lo += plo; acc_hi += phi; }
  }
  ink_fp8_store_one_band16(acc_lo, acc_hi, Yr, ldy, bb, rows_rem, n_rem, home);
}

struct InkFp8Proj6Sel {
  const device bfloat* px;
  const device uchar* pw;
  const device uchar* ps;
  device bfloat* py;
  uint pn, prb, pdt, o_sg;
  bool is_sink, valid;
};

template <uint COL_TILE>
inline InkFp8Proj6Sel ink_fp8_proj6_select(
    const device bfloat* xq, const device bfloat* xk, const device bfloat* xv,
    const device uchar* wq, const device uchar* wk, const device uchar* wv,
    const device uchar* wr, const device uchar* wg,
    const device uchar* sq, const device uchar* sk, const device uchar* sv,
    const device uchar* sr, const device uchar* sg_s,
    device bfloat* yq, device bfloat* yk, device bfloat* yv,
    device bfloat* yr, device bfloat* yg, constant InkFp8Proj6Args& a, uint tx) {
  const uint tq = (a.nq + COL_TILE - 1u) / COL_TILE;
  const uint tk = (a.nk + COL_TILE - 1u) / COL_TILE;
  const uint tv = (a.nv + COL_TILE - 1u) / COL_TILE;
  const uint tr = (a.nr + COL_TILE - 1u) / COL_TILE;
  const uint tg_n = (a.ng + COL_TILE - 1u) / COL_TILE;
  const uint ts = (a.ns + COL_TILE - 1u) / COL_TILE;
  InkFp8Proj6Sel s = {xq, wq, sq, yq, a.nq, a.rb_q, a.dt_q, 0u, false, true};
  if (tx < tq) {
    s.o_sg = tx * COL_TILE;
  } else if ((tx -= tq) < tk) {
    s.px = xk; s.pw = wk; s.ps = sk; s.py = yk; s.pn = a.nk; s.prb = a.rb_k; s.pdt = a.dt_k; s.o_sg = tx * COL_TILE;
  } else if ((tx -= tk) < tv) {
    s.px = xv; s.pw = wv; s.ps = sv; s.py = yv; s.pn = a.nv; s.prb = a.rb_v; s.pdt = a.dt_v; s.o_sg = tx * COL_TILE;
  } else if ((tx -= tv) < tr) {
    s.px = xq; s.pw = wr; s.ps = sr; s.py = yr; s.pn = a.nr; s.prb = a.rb_r; s.pdt = a.dt_r; s.o_sg = tx * COL_TILE;
  } else if ((tx -= tr) < tg_n) {
    s.px = xq; s.pw = wg; s.ps = sg_s; s.py = yg; s.pn = a.ng; s.prb = a.rb_g; s.pdt = a.dt_g; s.o_sg = tx * COL_TILE;
  } else if ((tx -= tg_n) < ts) {
    s.is_sink = true; s.o_sg = tx * COL_TILE; s.pn = a.ns;
  } else {
    s.valid = false;
  }
  return s;
}

template <uint NSG_K, bool ROWS8, bool PREFETCH>
inline void ink_fp8_proj6_u4(
    const device bfloat* xq, const device bfloat* xk, const device bfloat* xv,
    const device uchar* wq, const device uchar* wk, const device uchar* wv,
    const device uchar* wr, const device uchar* wg, const device bfloat* ws,
    const device uchar* sq, const device uchar* sk, const device uchar* sv,
    const device uchar* sr, const device uchar* sg_s,
    device bfloat* yq, device bfloat* yk, device bfloat* yv,
    device bfloat* yr, device bfloat* yg, device bfloat* ys,
    constant InkFp8Proj6Args& a, uint2 tg, uint sg, uint lane, threadgroup float* tg_part) {
  constexpr uint TG_ROWS = ROWS8 ? 8u : 16u;
  const uint row0 = tg.y * TG_ROWS;
  if (row0 >= a.rows) return;
  const uint rows_rem = min(a.rows - row0, TG_ROWS);
  const short2 home = tfp::frag_home(ushort(lane));
  const InkFp8Proj6Sel s = ink_fp8_proj6_select<32u>(xq, xk, xv, wq, wk, wv, wr, wg, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, a, tg.x);
  if (!s.valid || s.o_sg >= s.pn) return;
  if (s.is_sink) {
    ink_fp8_sink_exact_ks<1u, NSG_K, ROWS8>(
        xq + ulong(row0) * a.k, ws + ulong(s.o_sg) * a.k, ys + ulong(row0) * a.ns + s.o_sg,
        rows_rem, min(a.ns - s.o_sg, 32u), a.k, a.ns, sg, lane, home, tg_part);
    return;
  }
  const uint n_rem = min(s.pn - s.o_sg, 32u);
  tfp::frag<float> tot_lo[1], tot_hi[1];
  ink_fp8_nax_accum_u4<1u, 1u, NSG_K, ROWS8, PREFETCH>(
      s.px + ulong(row0) * a.k, s.pw, s.ps, rows_rem, s.pn, a.k, a.kb, s.prb, s.pdt, a.k, s.o_sg, sg, lane, home, tg_part, tot_lo, tot_hi);
  if (sg == 0u) ink_fp8_store_bands<1u, ROWS8>(tot_lo, tot_hi, s.py + ulong(row0) * s.pn + s.o_sg, s.pn, rows_rem, n_rem, home);
}

[[kernel, max_total_threads_per_threadgroup(96)]] void tf_ink2_fp8_proj6_nax_r8(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 256];
  ink_fp8_proj6_u4<3u, true, true>(xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(96)]] void tf_ink2_fp8_proj6_nax_r16(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 512];
  ink_fp8_proj6_u4<3u, false, true>(xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(96)]] void tf_ink2_fp8_proj6_nax_r32(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 512];
  ink_fp8_proj6_u4<3u, false, true>(xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_proj6_nax_r64(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat tg_w[32 * 136];
  const uint row0 = tg.y * 64u;
  if (row0 >= a.rows) return;
  const uint rows_rem = min(a.rows - row0, 64u);
  const short2 home = tfp::frag_home(ushort(lane));
  const InkFp8Proj6Sel s = ink_fp8_proj6_select<32u>(xq, xk, xv, wq, wk, wv, wr, wg, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, a, tg.x);
  if (!s.valid || s.o_sg >= s.pn) return;
  if (s.is_sink) {
    ink_fp8_sink_exact_band(
        xq + ulong(row0) * a.k, ws + ulong(s.o_sg) * a.k, ys + ulong(row0) * a.ns + s.o_sg,
        rows_rem, min(a.ns - s.o_sg, 32u), a.k, a.ns, sg, home);
    return;
  }
  const uint n_rem = min(s.pn - s.o_sg, 32u);
  constexpr auto desc = matmul2d_descriptor(64, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(s.px + ulong(row0) * a.k), dextents<int32_t, 2>(int(a.k), int(rows_rem)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_w, dextents<int32_t, 2>(136, 32));
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  ink_fp8_nax_accum_pf<32, false>(
      s.px + ulong(row0) * a.k, s.pw, s.ps, rows_rem, s.pn, a.k, a.kb, s.prb, s.pdt, a.k, s.o_sg, sg, lane, tg_w, tot);
  ink_fp8_store_coop(tot, s.py + ulong(row0) * s.pn + s.o_sg, s.pn, rows_rem, n_rem);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_proj6_nax_pf64(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup bfloat tg_w[64 * 136];
  const uint row0 = tg.y * 64u;
  if (row0 >= a.rows) return;
  const uint rows_rem = min(a.rows - row0, 64u);
  const short2 home = tfp::frag_home(ushort(lane));
  const InkFp8Proj6Sel s = ink_fp8_proj6_select<64u>(xq, xk, xv, wq, wk, wv, wr, wg, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, a, tg.x);
  if (!s.valid || s.o_sg >= s.pn) return;
  if (s.is_sink) {
    ink_fp8_sink_exact_band(
        xq + ulong(row0) * a.k, ws + ulong(s.o_sg) * a.k, ys + ulong(row0) * a.ns + s.o_sg,
        rows_rem, min(a.ns - s.o_sg, 32u), a.k, a.ns, sg, home);
    if (s.o_sg + 32u < a.ns) {
      ink_fp8_sink_exact_band(
          xq + ulong(row0) * a.k, ws + ulong(s.o_sg + 32u) * a.k, ys + ulong(row0) * a.ns + s.o_sg + 32u,
          rows_rem, min(a.ns - (s.o_sg + 32u), 32u), a.k, a.ns, sg, home);
    }
    return;
  }
  const uint n_rem = min(s.pn - s.o_sg, 64u);
  constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(s.px + ulong(row0) * a.k), dextents<int32_t, 2>(int(a.k), int(rows_rem)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_w, dextents<int32_t, 2>(136, 64));
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  ink_fp8_nax_accum_pf<64, true>(
      s.px + ulong(row0) * a.k, s.pw, s.ps, rows_rem, s.pn, a.k, a.kb, s.prb, s.pdt, a.k, s.o_sg, sg, lane, tg_w, tot);
  ink_fp8_store_coop(tot, s.py + ulong(row0) * s.pn + s.o_sg, s.pn, rows_rem, n_rem);
}

// 16-col coalesced uint4 + shuffle transpose + LUT NAX wo + linear/tree conv + partial (144 TGs).
template <uint NSG_M, uint NSG_K, bool ROWS8>
inline void ink_fp8_wo_conv_n16_u4(
    const device bfloat* X, const device uchar* W, const device uchar* S,
    const device InkFp8ConvSeg* segs, const device InkFp8TreeSeg* tsegs,
    const device bfloat* conv_w, const device bfloat* p_in,
    device bfloat* blocks, device float* partial,
    constant InkFp8WoConvArgs& a, uint tg_x, uint sg, uint lane, threadgroup float* tg_part) {
  constexpr uint NSG = NSG_M * NSG_K;
  constexpr short E_CNT = ROWS8 ? 4 : 8;
  constexpr uint E_SLOTS = ROWS8 ? 4u : 8u;
  const uint o_sg = tg_x * 16u;
  if (o_sg >= a.n) return;
  const uint sg_m = (NSG_M == 1u) ? 0u : (sg / NSG_K);
  const uint sg_k = (NSG_M == 1u) ? sg : (sg % NSG_K);
  const uint r_off = sg_m * (ROWS8 ? 8u : 16u);
  const bool band_live = (r_off < a.rows);
  const uint rows_rem = band_live ? min(a.rows - r_off, ROWS8 ? 8u : 16u) : 0u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hy = uint(home.y), hx = uint(home.x);
  const bool p0 = (lane & 1u) != 0u, p1 = (lane & 8u) != 0u;
  const bool full_n = (o_sg + 16u <= a.n);
  const bool v0 = full_n || (o_sg + hy < a.n), v1 = full_n || (o_sg + hy + 8u < a.n);
  const device uchar* w0 = v0 ? (W + ulong(o_sg + hy) * a.k + hx * 4u) : nullptr;
  const device uchar* w1 = v1 ? (W + ulong(o_sg + hy + 8u) * a.k + hx * 4u) : nullptr;
  const bool block128 = (a.row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);
  const uint m_stride = (NSG_K - 1u) * (32u * E_SLOTS);
  const device bfloat* Xm = X + ulong(r_off) * a.k;
  const bool full_band = ROWS8 ? (rows_rem >= 8u) : (rows_rem >= 16u);
  tfp::frag<float> acc_lo(0.0f);
  uint4 n0(0u), n1(0u);
  if (band_live && sg_k < a.kb) {
    const uint bo = sg_k * 128u;
    n0 = (full_n || v0) ? uint4(*reinterpret_cast<const device packed_uint4*>(w0 + bo)) : uint4(0u);
    n1 = (full_n || v1) ? uint4(*reinterpret_cast<const device packed_uint4*>(w1 + bo)) : uint4(0u);
  }

  for (uint cb0 = 0u; cb0 < a.kb; cb0 += NSG_K) {
    const uint cb = cb0 + sg_k;
    tfp::frag<float> plo(0.0f);
    if (band_live && cb < a.kb) {
      const uint k_base = cb * 128u;
      for (uint seg = 0u; seg < 2u; ++seg) {
        const uint boff = k_base + seg * 64u;
        const uint4 q0 = n0, q1 = n1;
        const uint nxt = (seg == 0u) ? (k_base + 64u) : ((cb + NSG_K) * 128u);
        if (seg == 0u || cb + NSG_K < a.kb) {
          n0 = (full_n || v0) ? uint4(*reinterpret_cast<const device packed_uint4*>(w0 + nxt)) : uint4(0u);
          n1 = (full_n || v1) ? uint4(*reinterpret_cast<const device packed_uint4*>(w1 + nxt)) : uint4(0u);
        }
        const uint4 t0 = ink_fp8_xpose4(q0, p0, p1);
        const uint4 t1 = ink_fp8_xpose4(q1, p0, p1);
        TF_UNROLL for (uint kk = 0u; kk < 4u; ++kk) {
          const tfp::frag<bfloat> b0(ink_fp8_unpack4(t0[kk]), ink_fp8_unpack4(t1[kk]));
          tfp::frag<bfloat> fa;
          ink_fp8_x_frag<ROWS8>(fa, Xm, a.k, 0u, boff + kk * 16u, home, rows_rem, full_band);
          tfp::frag<float> dummy(0.0f);
          ink2_mma(plo, dummy, fa, b0, b0);
        }
      }
      if (sg_k > 0u) {
        threadgroup float* dst = tg_part + sg_m * m_stride + (sg_k - 1u) * (32u * E_SLOTS) + lane * E_SLOTS;
        TF_UNROLL for (short e = 0; e < E_CNT; ++e) dst[e] = plo[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (band_live && sg_k == 0u) {
      const uint n_act = min(NSG_K, a.kb - cb0);
      if (block128) {
        const float sc0 = ink_fp8_scale(S, a.scale_dtype, rb128 * a.kb + cb0);
        TF_UNROLL for (short e = 0; e < E_CNT; ++e) acc_lo[e] = fma(sc0, plo[e], acc_lo[e]);
        for (uint s = 1u; s < n_act; ++s) {
          const float sc = ink_fp8_scale(S, a.scale_dtype, rb128 * a.kb + cb0 + s);
          const threadgroup float* sp = tg_part + sg_m * m_stride + (s - 1u) * (32u * E_SLOTS) + lane * E_SLOTS;
          TF_UNROLL for (short e = 0; e < E_CNT; ++e) acc_lo[e] = fma(sc, sp[e], acc_lo[e]);
        }
      } else {
        float s_lo[4];
        TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
          const uint col = o_sg + hx + j;
          s_lo[j] = (col < a.n) ? ink_fp8_scale(S, a.scale_dtype, ulong(col / a.row_block) * a.kb + cb0) : 0.0f;
        }
        TF_UNROLL for (short e = 0; e < E_CNT; ++e) acc_lo[e] = fma(s_lo[e & 3], plo[e], acc_lo[e]);
        for (uint s = 1u; s < n_act; ++s) {
          TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint col = o_sg + hx + j;
            s_lo[j] = (col < a.n) ? ink_fp8_scale(S, a.scale_dtype, ulong(col / a.row_block) * a.kb + cb0 + s) : 0.0f;
          }
          const threadgroup float* sp = tg_part + sg_m * m_stride + (s - 1u) * (32u * E_SLOTS) + lane * E_SLOTS;
          TF_UNROLL for (short e = 0; e < E_CNT; ++e) acc_lo[e] = fma(s_lo[e & 3], sp[e], acc_lo[e]);
        }
      }
    }
    if (cb0 + NSG_K < a.kb) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat* raw_tg = reinterpret_cast<threadgroup bfloat*>(tg_part);
  if (band_live && sg_k == 0u) {
    TF_UNROLL for (short e = 0; e < E_CNT; ++e) {
      const uint gr = r_off + hy + (ROWS8 ? 0u : uint((e >> 2) * 8));
      if (gr < a.rows) raw_tg[gr * 16u + hx + uint(e & 3)] = bfloat(acc_lo[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane >= 16u) return;
  const uint c = o_sg + lane;
  if (c >= a.n) return;
  const size_t w = a.n;
  const float4 ww = float4(*reinterpret_cast<const device bfloat4*>(conv_w + c * 4u));
  const float norm = precise::sqrt(5.0f);

  for (uint si = sg; si < a.n_segs; si += NSG) {
    const device InkFp8ConvSeg& seg = segs[si];
    device bfloat* hist = reinterpret_cast<device bfloat*>(seg.hist0);
    device bfloat* staged = reinterpret_cast<device bfloat*>(seg.staged0);
    const size_t seg_row0 = size_t((seg.raw0 - a.raw_base) >> 1u) / w;
    const bfloat h0 = hist[c], h1 = hist[w + c], h2 = hist[2u * w + c];
    staged[c] = h0;
    staged[w + c] = h1;
    staged[2u * w + c] = h2;
    if (a.is_tree != 0u) {
      const device InkFp8TreeSeg& tseg = tsegs[si];
      bfloat buf[19];
      buf[0] = h0; buf[1] = h1; buf[2] = h2;
      for (uint r = 0u; r < seg.rows; ++r) {
        const bfloat rv = raw_tg[(seg_row0 + r) * 16u + lane];
        buf[3u + r] = rv;
        staged[size_t(3u + r) * w + c] = rv;
        const uint4 idx = tseg.conv_taps[r];
        const bfloat t3 = buf[idx.w];
        float sum = float(t3);
        sum += ww.x * float(buf[idx.x]);
        sum += ww.y * float(buf[idx.y]);
        sum += ww.z * float(buf[idx.z]);
        sum += ww.w * float(t3);
        const bfloat conv_bf = bfloat(precise::divide(sum, norm));
        const size_t gr = seg_row0 + size_t(r);
        const size_t out_idx = gr * w + c;
        const bfloat pv = p_in[out_idx];
        partial[out_idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
        if (a.boundary != 0u) blocks[(gr * 4u + size_t(a.boundary - 1u)) * w + c] = pv;
      }
      if (seg.commit != 0u) {
        hist[c] = buf[seg.rows];
        hist[w + c] = buf[seg.rows + 1u];
        hist[2u * w + c] = buf[seg.rows + 2u];
      }
    } else {
      bfloat t0 = h0, t1 = h1, t2 = h2;
      for (uint r = 0u; r < seg.rows; ++r) {
        const bfloat t3 = raw_tg[(seg_row0 + r) * 16u + lane];
        staged[size_t(3u + r) * w + c] = t3;
        float sum = float(t3);
        sum += ww.x * float(t0);
        sum += ww.y * float(t1);
        sum += ww.z * float(t2);
        sum += ww.w * float(t3);
        const bfloat conv_bf = bfloat(precise::divide(sum, norm));
        const size_t gr = seg_row0 + size_t(r);
        const size_t out_idx = gr * w + c;
        const bfloat pv = p_in[out_idx];
        partial[out_idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
        if (a.boundary != 0u) blocks[(gr * 4u + size_t(a.boundary - 1u)) * w + c] = pv;
        t0 = t1; t1 = t2; t2 = t3;
      }
      if (seg.commit != 0u) {
        hist[c] = t0;
        hist[w + c] = t1;
        hist[2u * w + c] = t2;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_wo_conv_partial_nax_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    const device InkFp8ConvSeg* segs [[buffer(3)]], const device InkFp8TreeSeg* tsegs [[buffer(4)]],
    const device bfloat* conv_w [[buffer(5)]], const device bfloat* p_in [[buffer(6)]],
    device bfloat* blocks [[buffer(7)]], device float* partial [[buffer(8)]],
    constant InkFp8WoConvArgs& a [[buffer(9)]], uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[7 * 256];
  ink_fp8_wo_conv_n16_u4<1u, 8u, false>(X, W, S, segs, tsegs, conv_w, p_in, blocks, partial, a, tg_x, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_wo_conv_partial_nax_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    const device InkFp8ConvSeg* segs [[buffer(3)]], const device InkFp8TreeSeg* tsegs [[buffer(4)]],
    const device bfloat* conv_w [[buffer(5)]], const device bfloat* p_in [[buffer(6)]],
    device bfloat* blocks [[buffer(7)]], device float* partial [[buffer(8)]],
    constant InkFp8WoConvArgs& a [[buffer(9)]], uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[7 * 256];
  ink_fp8_wo_conv_n16_u4<1u, 8u, false>(X, W, S, segs, tsegs, conv_w, p_in, blocks, partial, a, tg_x, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_wo_conv_partial_nax_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    const device InkFp8ConvSeg* segs [[buffer(3)]], const device InkFp8TreeSeg* tsegs [[buffer(4)]],
    const device bfloat* conv_w [[buffer(5)]], const device bfloat* p_in [[buffer(6)]],
    device bfloat* blocks [[buffer(7)]], device float* partial [[buffer(8)]],
    constant InkFp8WoConvArgs& a [[buffer(9)]], uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[2 * 2 * 256];
  ink_fp8_wo_conv_n16_u4<2u, 3u, false>(X, W, S, segs, tsegs, conv_w, p_in, blocks, partial, a, tg_x, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_wo_conv_partial_nax_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    const device InkFp8ConvSeg* segs [[buffer(3)]], const device InkFp8TreeSeg* tsegs [[buffer(4)]],
    const device bfloat* conv_w [[buffer(5)]], const device bfloat* p_in [[buffer(6)]],
    device bfloat* blocks [[buffer(7)]], device float* partial [[buffer(8)]],
    constant InkFp8WoConvArgs& a [[buffer(9)]], uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[4 * 1 * 256];
  ink_fp8_wo_conv_n16_u4<4u, 2u, false>(X, W, S, segs, tsegs, conv_w, p_in, blocks, partial, a, tg_x, sg, lane, tg_part);
}
