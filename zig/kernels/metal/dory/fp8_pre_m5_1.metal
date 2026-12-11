// Fused m=2..16 Block-FP8 lm_head + logit_eff + TG argmax (64 cols/TG, 16 rows/TG via tg.y, 6.75 KB TG <= 8 KB).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_fp8_m3_r16_argmax(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    const device float* eff [[buffer(3)]],
    device DoryFp8ArgmaxPair* partial [[buffer(4)]],
    constant DoryFp8M3Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint XS = 136u;
  constexpr uint WS = 20u;
  alignas(8) threadgroup half xs[16 * XS];     // 4352 B
  alignas(8) threadgroup half ws[4 * 16 * WS]; // 2560 B (reused for rv[8][64] = 2048 B)

  const uint row0 = tg.y * 16u;
  const uint o_sg = tg.x * 64u + sg * 16u;
  if (row0 >= a.rows || tg.x * 64u >= a.n) return;

  const uint ro = lane >> 1u;
  const uint ko = (lane & 1u) * 8u;
  const bool live_w = (o_sg + ro) < a.n;
  threadgroup half* w16 = ws + sg * (16u * WS);
  const ulong w_row_base = ulong(o_sg + ro) * a.k;

  simdgroup_matrix<float, 8, 8> t00(0.0f), t01(0.0f), t10(0.0f), t11(0.0f);
  const uint sb_row = o_sg / a.row_block;

  for (uint cb = 0u; cb < a.kb; ++cb) {
    const uint k_base = cb * 128u;
    for (uint i = tid; i < 16u * 32u; i += 128u) {
      const uint rr = i >> 5u;
      const uint c4 = (i & 31u) << 2u;
      *(threadgroup half4*)(xs + rr * XS + c4) =
          (row0 + rr < a.rows) ? dory_fp8_bf4_to_h4(X + ulong(row0 + rr) * a.x_stride + k_base + c4)
                               : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> p00(0.0f), p01(0.0f), p10(0.0f), p11(0.0f);
    for (uint kk = 0u; kk < 8u; ++kk) {
      threadgroup ushort4* wd = reinterpret_cast<threadgroup ushort4*>(w16 + ro * WS + ko);
      if (live_w) {
        const device uint* wp = reinterpret_cast<const device uint*>(W + w_row_base + k_base + kk * 16u + ko);
        wd[0] = dory_fp8_u32_to_h4(wp[0]);
        wd[1] = dory_fp8_u32_to_h4(wp[1]);
      } else {
        wd[0] = ushort4(0u); wd[1] = ushort4(0u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint k2 = 0u; k2 < 2u; ++k2) {
        simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
        simdgroup_load(a0, xs + kk * 16u + k2 * 8u, XS);
        simdgroup_load(a1, xs + 8u * XS + kk * 16u + k2 * 8u, XS);
        simdgroup_load(b0, w16 + k2 * 8u, WS, ulong2(0, 0), true);
        simdgroup_load(b1, w16 + 8u * WS + k2 * 8u, WS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(p00, a0, b0, p00);
        simdgroup_multiply_accumulate(p01, a0, b1, p01);
        simdgroup_multiply_accumulate(p10, a1, b0, p10);
        simdgroup_multiply_accumulate(p11, a1, b1, p11);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sc = (o_sg < a.n) ? dory_fp8_scale(S, a.scale_dtype, ulong(sb_row) * a.kb + cb) : 0.0f;
    t00.thread_elements()[0] = fma(sc, p00.thread_elements()[0], t00.thread_elements()[0]);
    t00.thread_elements()[1] = fma(sc, p00.thread_elements()[1], t00.thread_elements()[1]);
    t01.thread_elements()[0] = fma(sc, p01.thread_elements()[0], t01.thread_elements()[0]);
    t01.thread_elements()[1] = fma(sc, p01.thread_elements()[1], t01.thread_elements()[1]);
    t10.thread_elements()[0] = fma(sc, p10.thread_elements()[0], t10.thread_elements()[0]);
    t10.thread_elements()[1] = fma(sc, p10.thread_elements()[1], t10.thread_elements()[1]);
    t11.thread_elements()[0] = fma(sc, p11.thread_elements()[0], t11.thread_elements()[0]);
    t11.thread_elements()[1] = fma(sc, p11.thread_elements()[1], t11.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint hx = dory_fp8_hx(lane), hy = dory_fp8_hy(lane);
  threadgroup float* rv = reinterpret_cast<threadgroup float*>(ws);
  const uint c0 = o_sg + hx, c1 = o_sg + 8u + hx;
  const float e00 = (c0 < a.n) ? eff[c0] : 0.0f;
  const float e01 = (c0 + 1u < a.n) ? eff[c0 + 1u] : 0.0f;
  const float e10 = (c1 < a.n) ? eff[c1] : 0.0f;
  const float e11 = (c1 + 1u < a.n) ? eff[c1 + 1u] : 0.0f;
  const uint n_tgs = (a.n + 63u) >> 6u;

  rv[hy * 64u + sg * 16u + hx] = (c0 < a.n) ? (float(bfloat(t00.thread_elements()[0])) * e00) : -INFINITY;
  rv[hy * 64u + sg * 16u + hx + 1u] = (c0 + 1u < a.n) ? (float(bfloat(t00.thread_elements()[1])) * e01) : -INFINITY;
  rv[hy * 64u + sg * 16u + 8u + hx] = (c1 < a.n) ? (float(bfloat(t01.thread_elements()[0])) * e10) : -INFINITY;
  rv[hy * 64u + sg * 16u + 9u + hx] = (c1 + 1u < a.n) ? (float(bfloat(t01.thread_elements()[1])) * e11) : -INFINITY;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < 8u && (row0 + r) < a.rows; r += 4u) {
    const float v0 = rv[r * 64u + lane];
    const float v1 = rv[r * 64u + 32u + lane];
    float bv = (v1 > v0) ? v1 : v0;
    uint bi = tg.x * 64u + ((v1 > v0) ? (32u + lane) : lane);
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(bv, off);
      const uint oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) partial[ulong(row0 + r) * n_tgs + tg.x] = { bv, bi };
  }

  if (row0 + 8u < a.rows) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rv[hy * 64u + sg * 16u + hx] = (c0 < a.n) ? (float(bfloat(t10.thread_elements()[0])) * e00) : -INFINITY;
    rv[hy * 64u + sg * 16u + hx + 1u] = (c0 + 1u < a.n) ? (float(bfloat(t10.thread_elements()[1])) * e01) : -INFINITY;
    rv[hy * 64u + sg * 16u + 8u + hx] = (c1 < a.n) ? (float(bfloat(t11.thread_elements()[0])) * e10) : -INFINITY;
    rv[hy * 64u + sg * 16u + 9u + hx] = (c1 + 1u < a.n) ? (float(bfloat(t11.thread_elements()[1])) * e11) : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < 8u && (row0 + 8u + r) < a.rows; r += 4u) {
      const float v0 = rv[r * 64u + lane];
      const float v1 = rv[r * 64u + 32u + lane];
      float bv = (v1 > v0) ? v1 : v0;
      uint bi = tg.x * 64u + ((v1 > v0) ? (32u + lane) : lane);
      for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0u) partial[ulong(row0 + 8u + r) * n_tgs + tg.x] = { bv, bi };
    }
  }
}

// Fused m=17..32 Block-FP8 lm_head + logit_eff + TG argmax (64 cols x 32 rows/TG, 8 SGs = 2Mx4N, 6.75 KB TG <= 8...
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_fp8_m3_r32_argmax(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    const device float* eff [[buffer(3)]],
    device DoryFp8ArgmaxPair* partial [[buffer(4)]],
    constant DoryFp8M3Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[32 * 68];     // 4352 B
  alignas(8) threadgroup half ws[4 * 16 * 20]; // 2560 B -> 6.75 KB <= 8 KB
  dory_fp8_m3_r32_2mx4n_core<true>(X, W, S, eff, nullptr, partial, a, tg, tid, sg, lane, xs, ws);
}

// Fused m>32 Block-FP8 lm_head + logit_eff + TG argmax (64 cols x 64 rows/TG, 8 SGs = 2Mx4N, 8.0 KB TG <= 8 KB).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_fp8_m3_r64_argmax(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    const device float* eff [[buffer(3)]],
    device DoryFp8ArgmaxPair* partial [[buffer(4)]],
    constant DoryFp8M3Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint XS = 32u;
  constexpr uint WS = 32u;
  alignas(8) threadgroup half xs[64 * XS]; // 4096 B
  alignas(8) threadgroup half ws[64 * WS]; // 4096 B -> 8192 B (8.0 KB <= 8 KB)

  const uint row0 = tg.y * 64u;
  if (row0 >= a.rows || tg.x * 64u >= a.n) return;

  const uint m_sg = sg >> 2u; // 0 (rows 0..31) or 1 (rows 32..63)
  const uint n_sg = sg & 3u;  // 0..3 (16 cols each = 64 cols)
  const uint o_sg = tg.x * 64u + n_sg * 16u;
  const uint l_row = tid >> 2u;         // 0..63
  const uint l_col8 = (tid & 3u) << 3u; // 0, 8, 16, 24
  const bool live_x = (row0 + l_row) < a.rows;
  const bool live_w = (tg.x * 64u + l_row) < a.n;
  const ulong x_base = ulong(live_x ? (row0 + l_row) : 0u) * a.x_stride;
  const ulong w_base = ulong(tg.x * 64u + l_row) * a.k;
  threadgroup half* x32 = xs + m_sg * (32u * XS);
  threadgroup half* w16 = ws + n_sg * (16u * WS);

  simdgroup_matrix<float, 8, 8> t00(0.0f), t01(0.0f), t10(0.0f), t11(0.0f);
  simdgroup_matrix<float, 8, 8> t20(0.0f), t21(0.0f), t30(0.0f), t31(0.0f);
  const uint sb_row = o_sg / a.row_block;

  for (uint cb = 0u; cb < a.kb; ++cb) {
    const uint k_base = cb * 128u;
    simdgroup_matrix<float, 8, 8> p00(0.0f), p01(0.0f), p10(0.0f), p11(0.0f);
    simdgroup_matrix<float, 8, 8> p20(0.0f), p21(0.0f), p30(0.0f), p31(0.0f);
    for (uint kk = 0u; kk < 4u; ++kk) {
      const uint k_off = k_base + kk * 32u;
      threadgroup half4* xd = reinterpret_cast<threadgroup half4*>(xs + l_row * XS + l_col8);
      if (live_x) {
        const device bfloat* xp = X + x_base + k_off + l_col8;
        xd[0] = dory_fp8_bf4_to_h4(xp);
        xd[1] = dory_fp8_bf4_to_h4(xp + 4u);
      } else {
        xd[0] = half4(0.0h);
        xd[1] = half4(0.0h);
      }
      threadgroup ushort4* wd = reinterpret_cast<threadgroup ushort4*>(ws + l_row * WS + l_col8);
      if (live_w) {
        const device uint* wp = reinterpret_cast<const device uint*>(W + w_base + k_off + l_col8);
        wd[0] = dory_fp8_u32_to_h4(wp[0]);
        wd[1] = dory_fp8_u32_to_h4(wp[1]);
      } else {
        wd[0] = ushort4(0u);
        wd[1] = ushort4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint k4 = 0u; k4 < 4u; ++k4) {
        simdgroup_matrix<half, 8, 8> a0, a1, a2, a3, b0, b1;
        simdgroup_load(a0, x32 + k4 * 8u, XS);
        simdgroup_load(a1, x32 + 8u * XS + k4 * 8u, XS);
        simdgroup_load(a2, x32 + 16u * XS + k4 * 8u, XS);
        simdgroup_load(a3, x32 + 24u * XS + k4 * 8u, XS);
        simdgroup_load(b0, w16 + k4 * 8u, WS, ulong2(0, 0), true);
        simdgroup_load(b1, w16 + 8u * WS + k4 * 8u, WS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(p00, a0, b0, p00);
        simdgroup_multiply_accumulate(p01, a0, b1, p01);
        simdgroup_multiply_accumulate(p10, a1, b0, p10);
        simdgroup_multiply_accumulate(p11, a1, b1, p11);
        simdgroup_multiply_accumulate(p20, a2, b0, p20);
        simdgroup_multiply_accumulate(p21, a2, b1, p21);
        simdgroup_multiply_accumulate(p30, a3, b0, p30);
        simdgroup_multiply_accumulate(p31, a3, b1, p31);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sc = (o_sg < a.n) ? dory_fp8_scale(S, a.scale_dtype, ulong(sb_row) * a.kb + cb) : 0.0f;
    t00.thread_elements()[0] = fma(sc, p00.thread_elements()[0], t00.thread_elements()[0]);
    t00.thread_elements()[1] = fma(sc, p00.thread_elements()[1], t00.thread_elements()[1]);
    t01.thread_elements()[0] = fma(sc, p01.thread_elements()[0], t01.thread_elements()[0]);
    t01.thread_elements()[1] = fma(sc, p01.thread_elements()[1], t01.thread_elements()[1]);
    t10.thread_elements()[0] = fma(sc, p10.thread_elements()[0], t10.thread_elements()[0]);
    t10.thread_elements()[1] = fma(sc, p10.thread_elements()[1], t10.thread_elements()[1]);
    t11.thread_elements()[0] = fma(sc, p11.thread_elements()[0], t11.thread_elements()[0]);
    t11.thread_elements()[1] = fma(sc, p11.thread_elements()[1], t11.thread_elements()[1]);
    t20.thread_elements()[0] = fma(sc, p20.thread_elements()[0], t20.thread_elements()[0]);
    t20.thread_elements()[1] = fma(sc, p20.thread_elements()[1], t20.thread_elements()[1]);
    t21.thread_elements()[0] = fma(sc, p21.thread_elements()[0], t21.thread_elements()[0]);
    t21.thread_elements()[1] = fma(sc, p21.thread_elements()[1], t21.thread_elements()[1]);
    t30.thread_elements()[0] = fma(sc, p30.thread_elements()[0], t30.thread_elements()[0]);
    t30.thread_elements()[1] = fma(sc, p30.thread_elements()[1], t30.thread_elements()[1]);
    t31.thread_elements()[0] = fma(sc, p31.thread_elements()[0], t31.thread_elements()[0]);
    t31.thread_elements()[1] = fma(sc, p31.thread_elements()[1], t31.thread_elements()[1]);
  }

  const uint hx = dory_fp8_hx(lane), hy = dory_fp8_hy(lane);
  const uint c0 = o_sg + hx, c1 = o_sg + 8u + hx;
  threadgroup float* rv = reinterpret_cast<threadgroup float*>(ws); // [16][64] = 4096 B == 4096 B
  const float e00 = (c0 < a.n) ? eff[c0] : 0.0f;
  const float e01 = (c0 + 1u < a.n) ? eff[c0 + 1u] : 0.0f;
  const float e10 = (c1 < a.n) ? eff[c1] : 0.0f;
  const float e11 = (c1 + 1u < a.n) ? eff[c1 + 1u] : 0.0f;
  const uint n_tgs = (a.n + 63u) >> 6u;

  for (uint mb = 0u; mb < 2u; ++mb) {
    for (uint hb = 0u; hb < 2u; ++hb) {
      const uint rbase = row0 + mb * 32u + hb * 16u;
      if (rbase >= a.rows) break;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (m_sg == mb) {
        const auto m0 = (hb == 0u) ? t00 : t20;
        const auto m1 = (hb == 0u) ? t01 : t21;
        const auto m2 = (hb == 0u) ? t10 : t30;
        const auto m3 = (hb == 0u) ? t11 : t31;
        rv[hy * 64u + n_sg * 16u + hx] = (c0 < a.n) ? (float(bfloat(m0.thread_elements()[0])) * e00) : -INFINITY;
        rv[hy * 64u + n_sg * 16u + hx + 1u] = (c0 + 1u < a.n) ? (float(bfloat(m0.thread_elements()[1])) * e01) : -INFINITY;
        rv[hy * 64u + n_sg * 16u + 8u + hx] = (c1 < a.n) ? (float(bfloat(m1.thread_elements()[0])) * e10) : -INFINITY;
        rv[hy * 64u + n_sg * 16u + 9u + hx] = (c1 + 1u < a.n) ? (float(bfloat(m1.thread_elements()[1])) * e11) : -INFINITY;
        rv[(8u + hy) * 64u + n_sg * 16u + hx] = (c0 < a.n) ? (float(bfloat(m2.thread_elements()[0])) * e00) : -INFINITY;
        rv[(8u + hy) * 64u + n_sg * 16u + hx + 1u] = (c0 + 1u < a.n) ? (float(bfloat(m2.thread_elements()[1])) * e01) : -INFINITY;
        rv[(8u + hy) * 64u + n_sg * 16u + 8u + hx] = (c1 < a.n) ? (float(bfloat(m3.thread_elements()[0])) * e10) : -INFINITY;
        rv[(8u + hy) * 64u + n_sg * 16u + 9u + hx] = (c1 + 1u < a.n) ? (float(bfloat(m3.thread_elements()[1])) * e11) : -INFINITY;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint rr = 0u; rr < 2u; ++rr) {
        const uint r = rr * 8u + sg;
        if ((rbase + r) < a.rows) {
          const float v0 = rv[r * 64u + lane];
          const float v1 = rv[r * 64u + 32u + lane];
          float bv = (v1 > v0) ? v1 : v0;
          uint bi = tg.x * 64u + ((v1 > v0) ? (32u + lane) : lane);
          for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
          }
          if (lane == 0u) partial[ulong(rbase + r) * n_tgs + tg.x] = { bv, bi };
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_fp8_m3_argmax_reduce(
    const device DoryFp8ArgmaxPair* partial [[buffer(0)]],
    device uint* out_idx [[buffer(1)]],
    constant DoryFp8ReduceArgs& a [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device DoryFp8ArgmaxPair* src = partial + ulong(row) * a.count;
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < a.count; i += 256u) {
    const DoryFp8ArgmaxPair p = src[i];
    if (p.val > bv || (p.val == bv && p.idx < bi)) { bv = p.val; bi = p.idx; }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(bv, off);
    const uint oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[8];
  threadgroup uint si[8];
  if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sv[0]; uint fi = si[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
    }
    out_idx[row] = fi;
  }
}
