// Zero-barrier single-pass BM=32 x BN=16 EXL3 tile (4 SGs x 2 K-halves = 128 thr, 8,192 B TG <= 8 KB).
template <uint MODE, bool SK_MODE>
inline void dory_exl3_m3_tile32(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    const device half* lut,
    uint rows,
    uint n,
    uint K,
    uint meta,
    ulong ks,
    ulong ns,
    uint w0,
    uint r_base,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n || r_base >= rows) return;
  const uint k_tiles = K >> 4u;
  const uint sk_enc = meta >> 16u;
  const uint n_sk = SK_MODE ? ((sk_enc != 0u) ? sk_enc : 4u) : 1u;
  const uint steps8 = (k_tiles >> 3u) / n_sk;

  const uint hx = dory_m3_hx(lane);
  const uint hy = dory_m3_hy(lane);
  const uint qoff = hy >> 1u;
  const uint odd = hy & 1u;
  const uint wl0 = hx * 4u + qoff;
  const uint sh4 = odd << 2u;

  const uint p0_c0 = 32u * hx + 8u * qoff + odd;
  const uint ring35 = (MODE == 3u) ? 768u : 1280u;
  const uint kb35 = (MODE == 3u) ? 3u : 5u;
  const uint s35_0 = (kb35 * (p0_c0 + 1u) + ring35 - 16u) % ring35;
  const uint w0a = s35_0 >> 5u;
  const uint o0 = s35_0 & 31u;
  const uint w0b_3 = (w0a + 1u == 24u) ? 0u : (w0a + 1u);
  const uint w1a_3 = (w0a + 3u >= 24u) ? (w0a - 21u) : (w0a + 3u);
  const uint w1b_3 = (w1a_3 + 1u == 24u) ? 0u : (w1a_3 + 1u);
  const uint w0b_5 = (w0a + 1u == 40u) ? 0u : (w0a + 1u);
  const uint w0c_5 = (w0b_5 + 1u == 40u) ? 0u : (w0b_5 + 1u);
  const uint w1a_5 = (w0a + 5u >= 40u) ? (w0a - 35u) : (w0a + 5u);
  const uint w1b_5 = (w1a_5 + 1u == 40u) ? 0u : (w1a_5 + 1u);
  const uint w1c_5 = (w1b_5 + 1u == 40u) ? 0u : (w1b_5 + 1u);
  const uint sh0 = 32u - o0;
  const uint sh3 = 30u - o0;

  const uint halves = meta & 0xFFu;
  const uint cb = (meta >> 8u) & 0xFFu;
  uint maps[8];
  if (MODE == 0u) {
    const uint p0_c1 = p0_c0 + 32u;
    const uint ring = 128u * halves;
    const uint nwords = 4u * halves;
    maps[0] = exl3_gen_pack_map(p0_c0, halves, ring, nwords);
    maps[1] = exl3_gen_pack_map(p0_c0 + 2u, halves, ring, nwords);
    maps[2] = exl3_gen_pack_map(p0_c0 + 4u, halves, ring, nwords);
    maps[3] = exl3_gen_pack_map(p0_c0 + 6u, halves, ring, nwords);
    maps[4] = exl3_gen_pack_map(p0_c1, halves, ring, nwords);
    maps[5] = exl3_gen_pack_map(p0_c1 + 2u, halves, ring, nwords);
    maps[6] = exl3_gen_pack_map(p0_c1 + 4u, halves, ring, nwords);
    maps[7] = exl3_gen_pack_map(p0_c1 + 6u, halves, ring, nwords);
  }

  const device uchar* c_base = trellis + ulong(w0 >> 4u) * ns;
  const bool rok0 = (r_base + hy) < rows;
  const bool rok1 = (r_base + 8u + hy) < rows;
  const bool rok2 = (r_base + 16u + hy) < rows;
  const bool rok3 = (r_base + 24u + hy) < rows;
  const device half* xr0 = X + ulong(r_base + (rok0 ? hy : 0u)) * K + hx;
  const device half* xr1 = X + ulong(r_base + (rok1 ? (8u + hy) : 0u)) * K + hx;
  const device half* xr2 = X + ulong(r_base + (rok2 ? (16u + hy) : 0u)) * K + hx;
  const device half* xr3 = X + ulong(r_base + (rok3 ? (24u + hy) : 0u)) * K + hx;
  const ulong dst_plane = SK_MODE ? (ulong(split_id) * rows) : 0ul;

  for (uint hi = 0u; hi < 2u; ++hi) {
    const uint k_slice = SK_MODE ? ((split_id * 4u + sg) * 2u + hi) : (sg * 2u + hi);
    const uint kt_start = k_slice * steps8;
    const uint kt_end = kt_start + steps8;

    simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f);
    simdgroup_matrix<float, 8, 8> acc10(0.0f), acc11(0.0f);
    simdgroup_matrix<float, 8, 8> acc20(0.0f), acc21(0.0f);
    simdgroup_matrix<float, 8, 8> acc30(0.0f), acc31(0.0f);

    for (uint kt = kt_start; kt < kt_end; ++kt) {
      const uint kb = kt << 4u;
      simdgroup_matrix<half, 8, 8> a0, a1, a2, a3, b0, b1;
      if (rok0) {
        const half2 p0 = *reinterpret_cast<const device half2*>(xr0 + kb);
        a0.thread_elements()[0] = p0.x; a0.thread_elements()[1] = p0.y;
      } else {
        a0.thread_elements()[0] = 0.0h; a0.thread_elements()[1] = 0.0h;
      }
      if (rok1) {
        const half2 p0 = *reinterpret_cast<const device half2*>(xr1 + kb);
        a1.thread_elements()[0] = p0.x; a1.thread_elements()[1] = p0.y;
      } else {
        a1.thread_elements()[0] = 0.0h; a1.thread_elements()[1] = 0.0h;
      }
      if (rok2) {
        const half2 p0 = *reinterpret_cast<const device half2*>(xr2 + kb);
        a2.thread_elements()[0] = p0.x; a2.thread_elements()[1] = p0.y;
      } else {
        a2.thread_elements()[0] = 0.0h; a2.thread_elements()[1] = 0.0h;
      }
      if (rok3) {
        const half2 p0 = *reinterpret_cast<const device half2*>(xr3 + kb);
        a3.thread_elements()[0] = p0.x; a3.thread_elements()[1] = p0.y;
      } else {
        a3.thread_elements()[0] = 0.0h; a3.thread_elements()[1] = 0.0h;
      }

      const device uint* tp = reinterpret_cast<const device uint*>(c_base + ulong(kt) * ks);
      if (MODE == 4u) {
        const uint u0 = tp[wl0], up0 = tp[(wl0 + 31u) & 31u];
        const uint u1 = tp[wl0 + 4u], up1 = tp[(wl0 + 3u) & 31u];
        b0.thread_elements()[0] = dory_m3_w(((up0 << (4u + sh4)) | (u0 >> (28u - sh4))) & 0xFFFFu, lut);
        b0.thread_elements()[1] = dory_m3_w(((up1 << (4u + sh4)) | (u1 >> (28u - sh4))) & 0xFFFFu, lut);
        b1.thread_elements()[0] = dory_m3_w((u0 >> (12u - sh4)) & 0xFFFFu, lut);
        b1.thread_elements()[1] = dory_m3_w((u1 >> (12u - sh4)) & 0xFFFFu, lut);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
        simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
        simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
        if (rok0) { const half2 p1 = *reinterpret_cast<const device half2*>(xr0 + kb + 8u); a0.thread_elements()[0] = p1.x; a0.thread_elements()[1] = p1.y; }
        if (rok1) { const half2 p1 = *reinterpret_cast<const device half2*>(xr1 + kb + 8u); a1.thread_elements()[0] = p1.x; a1.thread_elements()[1] = p1.y; }
        if (rok2) { const half2 p1 = *reinterpret_cast<const device half2*>(xr2 + kb + 8u); a2.thread_elements()[0] = p1.x; a2.thread_elements()[1] = p1.y; }
        if (rok3) { const half2 p1 = *reinterpret_cast<const device half2*>(xr3 + kb + 8u); a3.thread_elements()[0] = p1.x; a3.thread_elements()[1] = p1.y; }
        b0.thread_elements()[0] = dory_m3_w(((up0 << (12u + sh4)) | (u0 >> (20u - sh4))) & 0xFFFFu, lut);
        b0.thread_elements()[1] = dory_m3_w(((up1 << (12u + sh4)) | (u1 >> (20u - sh4))) & 0xFFFFu, lut);
        b1.thread_elements()[0] = dory_m3_w((u0 >> (4u - sh4)) & 0xFFFFu, lut);
        b1.thread_elements()[1] = dory_m3_w((u1 >> (4u - sh4)) & 0xFFFFu, lut);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
        simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
        simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
      } else if (MODE == 3u) {
        const uint a0w = tp[w0a], a1w = tp[w0b_3];
        const uint c0w = tp[w1a_3], c1w = tp[w1b_3];
        const uint hi0 = (a0w << o0) | (a1w >> sh0);
        const uint hi1 = (c0w << o0) | (c1w >> sh0);
        b0.thread_elements()[0] = dory_m3_w(hi0 >> 16u, lut);
        b0.thread_elements()[1] = dory_m3_w(hi1 >> 16u, lut);
        b1.thread_elements()[0] = dory_m3_w((hi0 >> 4u) & 0xFFFFu, lut);
        b1.thread_elements()[1] = dory_m3_w((hi1 >> 4u) & 0xFFFFu, lut);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
        simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
        simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
        if (rok0) { const half2 p1 = *reinterpret_cast<const device half2*>(xr0 + kb + 8u); a0.thread_elements()[0] = p1.x; a0.thread_elements()[1] = p1.y; }
        if (rok1) { const half2 p1 = *reinterpret_cast<const device half2*>(xr1 + kb + 8u); a1.thread_elements()[0] = p1.x; a1.thread_elements()[1] = p1.y; }
        if (rok2) { const half2 p1 = *reinterpret_cast<const device half2*>(xr2 + kb + 8u); a2.thread_elements()[0] = p1.x; a2.thread_elements()[1] = p1.y; }
        if (rok3) { const half2 p1 = *reinterpret_cast<const device half2*>(xr3 + kb + 8u); a3.thread_elements()[0] = p1.x; a3.thread_elements()[1] = p1.y; }
        b0.thread_elements()[0] = dory_m3_w((hi0 >> 10u) & 0xFFFFu, lut);
        b0.thread_elements()[1] = dory_m3_w((hi1 >> 10u) & 0xFFFFu, lut);
        b1.thread_elements()[0] = dory_m3_w(((hi0 << 2u) | ((a1w >> sh3) & 3u)) & 0xFFFFu, lut);
        b1.thread_elements()[1] = dory_m3_w(((hi1 << 2u) | ((c1w >> sh3) & 3u)) & 0xFFFFu, lut);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
        simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
        simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
      } else if (MODE == 5u) {
        const uint a0w = tp[w0a], a1w = tp[w0b_5], a2w = tp[w0c_5];
        const uint c0w = tp[w1a_5], c1w = tp[w1b_5], c2w = tp[w1c_5];
        const uint hi0 = (a0w << o0) | (a1w >> sh0);
        const uint lo0 = (a1w << o0) | (a2w >> sh0);
        const uint hi1 = (c0w << o0) | (c1w >> sh0);
        const uint lo1 = (c1w << o0) | (c2w >> sh0);
        b0.thread_elements()[0] = dory_m3_w(hi0 >> 16u, lut);
        b0.thread_elements()[1] = dory_m3_w(hi1 >> 16u, lut);
        b1.thread_elements()[0] = dory_m3_w(((hi0 << 4u) | (lo0 >> 28u)) & 0xFFFFu, lut);
        b1.thread_elements()[1] = dory_m3_w(((hi1 << 4u) | (lo1 >> 28u)) & 0xFFFFu, lut);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
        simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
        simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
        if (rok0) { const half2 p1 = *reinterpret_cast<const device half2*>(xr0 + kb + 8u); a0.thread_elements()[0] = p1.x; a0.thread_elements()[1] = p1.y; }
        if (rok1) { const half2 p1 = *reinterpret_cast<const device half2*>(xr1 + kb + 8u); a1.thread_elements()[0] = p1.x; a1.thread_elements()[1] = p1.y; }
        if (rok2) { const half2 p1 = *reinterpret_cast<const device half2*>(xr2 + kb + 8u); a2.thread_elements()[0] = p1.x; a2.thread_elements()[1] = p1.y; }
        if (rok3) { const half2 p1 = *reinterpret_cast<const device half2*>(xr3 + kb + 8u); a3.thread_elements()[0] = p1.x; a3.thread_elements()[1] = p1.y; }
        b0.thread_elements()[0] = dory_m3_w((hi0 >> 6u) & 0xFFFFu, lut);
        b0.thread_elements()[1] = dory_m3_w((hi1 >> 6u) & 0xFFFFu, lut);
        b1.thread_elements()[0] = dory_m3_w(((hi0 << 14u) | (lo0 >> 18u)) & 0xFFFFu, lut);
        b1.thread_elements()[1] = dory_m3_w(((hi1 << 14u) | (lo1 >> 18u)) & 0xFFFFu, lut);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
        simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
        simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
      } else {
        b0.thread_elements()[0] = dory_m3_val(exl3_gen_state(tp, maps[0]), cb);
        b0.thread_elements()[1] = dory_m3_val(exl3_gen_state(tp, maps[4]), cb);
        b1.thread_elements()[0] = dory_m3_val(exl3_gen_state(tp, maps[2]), cb);
        b1.thread_elements()[1] = dory_m3_val(exl3_gen_state(tp, maps[6]), cb);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
        simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
        simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
        if (rok0) { const half2 p1 = *reinterpret_cast<const device half2*>(xr0 + kb + 8u); a0.thread_elements()[0] = p1.x; a0.thread_elements()[1] = p1.y; }
        if (rok1) { const half2 p1 = *reinterpret_cast<const device half2*>(xr1 + kb + 8u); a1.thread_elements()[0] = p1.x; a1.thread_elements()[1] = p1.y; }
        if (rok2) { const half2 p1 = *reinterpret_cast<const device half2*>(xr2 + kb + 8u); a2.thread_elements()[0] = p1.x; a2.thread_elements()[1] = p1.y; }
        if (rok3) { const half2 p1 = *reinterpret_cast<const device half2*>(xr3 + kb + 8u); a3.thread_elements()[0] = p1.x; a3.thread_elements()[1] = p1.y; }
        b0.thread_elements()[0] = dory_m3_val(exl3_gen_state(tp, maps[1]), cb);
        b0.thread_elements()[1] = dory_m3_val(exl3_gen_state(tp, maps[5]), cb);
        b1.thread_elements()[0] = dory_m3_val(exl3_gen_state(tp, maps[3]), cb);
        b1.thread_elements()[1] = dory_m3_val(exl3_gen_state(tp, maps[7]), cb);
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
        simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
        simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
        simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
      }
    }

    const uint base = sg * 512u + hy * 16u + hx;
    if (hi == 0u) {
      part[base] = acc00.thread_elements()[0];
      part[base + 1u] = acc00.thread_elements()[1];
      part[base + 8u] = acc01.thread_elements()[0];
      part[base + 9u] = acc01.thread_elements()[1];
      part[base + 128u] = acc10.thread_elements()[0];
      part[base + 129u] = acc10.thread_elements()[1];
      part[base + 136u] = acc11.thread_elements()[0];
      part[base + 137u] = acc11.thread_elements()[1];
      part[base + 256u] = acc20.thread_elements()[0];
      part[base + 257u] = acc20.thread_elements()[1];
      part[base + 264u] = acc21.thread_elements()[0];
      part[base + 265u] = acc21.thread_elements()[1];
      part[base + 384u] = acc30.thread_elements()[0];
      part[base + 385u] = acc30.thread_elements()[1];
      part[base + 392u] = acc31.thread_elements()[0];
      part[base + 393u] = acc31.thread_elements()[1];
    } else {
      part[base] += acc00.thread_elements()[0];
      part[base + 1u] += acc00.thread_elements()[1];
      part[base + 8u] += acc01.thread_elements()[0];
      part[base + 9u] += acc01.thread_elements()[1];
      part[base + 128u] += acc10.thread_elements()[0];
      part[base + 129u] += acc10.thread_elements()[1];
      part[base + 136u] += acc11.thread_elements()[0];
      part[base + 137u] += acc11.thread_elements()[1];
      part[base + 256u] += acc20.thread_elements()[0];
      part[base + 257u] += acc20.thread_elements()[1];
      part[base + 264u] += acc21.thread_elements()[0];
      part[base + 265u] += acc21.thread_elements()[1];
      part[base + 384u] += acc30.thread_elements()[0];
      part[base + 385u] += acc30.thread_elements()[1];
      part[base + 392u] += acc31.thread_elements()[0];
      part[base + 393u] += acc31.thread_elements()[1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tid = sg * 32u + lane;
  #pragma unroll
  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint idx = pass * 128u + tid;
    const uint lr = idx >> 4u;
    const uint lc = idx & 15u;
    const uint gr = r_base + lr;
    if (gr < rows) {
      sums[(dst_plane + gr) * n + w0 + lc] =
          (part[idx] + part[512u + idx]) + (part[1024u + idx] + part[1536u + idx]);
    }
  }
}

#define DORY_M3_GU_SELECT_16() \
  const uint col = 16u * tg.x; \
  const bool is_u = col >= a.ng; \
  const device uchar* tr = is_u ? tr_u : tr_g; \
  device float* dst = is_u ? sums_u : sums_g; \
  const uint n_out = is_u ? a.nu : a.ng; \
  const uint meta_out = is_u ? a.meta_u : a.meta_g; \
  const ulong ks_out = is_u ? a.ksu : a.ksg; \
  const ulong ns_out = is_u ? a.nsu : a.nsg; \
  const uint w0 = is_u ? (col - a.ng) : col

#define DORY_M3_QKVG_SELECT_16() \
  const uint col = 16u * tg.x; \
  const uint b1 = a.nq, b2 = b1 + a.nk, b3 = b2 + a.nv; \
  const device uchar* tr = (col < b1) ? tr_q : (col < b2) ? tr_k : (col < b3) ? tr_v : tr_g; \
  device float* dst = (col < b1) ? sq : (col < b2) ? sk : (col < b3) ? sv : sg_s; \
  const uint n_out = (col < b1) ? a.nq : (col < b2) ? a.nk : (col < b3) ? a.nv : a.ng; \
  const uint meta_out = (col < b1) ? a.meta_q : (col < b2) ? a.meta_k : (col < b3) ? a.meta_v : a.meta_g; \
  const ulong ks_out = (col < b1) ? a.ksq : (col < b2) ? a.ksk : (col < b3) ? a.ksv : a.ksg; \
  const ulong ns_out = (col < b1) ? a.nsq : (col < b2) ? a.nsk : (col < b3) ? a.nsv : a.nsg; \
  const uint w0 = (col < b1) ? col : (col < b2) ? (col - b1) : (col < b3) ? (col - b2) : (col - b3)

#define DORY_M3_M32_FAMILY(TAG, MODE)                                                          \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_m32(         \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[4 * 512];                                                \
    dory_exl3_m3_tile32<MODE, false>(                                                          \
        X, tr, sums, lut, a.rows, a.n, a.k, a.meta, a.ks, a.ns, 16u * tg.x, 32u * tg.y, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk4_m32(     \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[4 * 512];                                                \
    dory_exl3_m3_tile32<MODE, true>(                                                           \
        X, tr, sums, lut, a.rows, a.n, a.k, a.meta, a.ks, a.ns, 16u * tg.x, 32u * tg.y, tg.z, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_gu_m32(      \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[4 * 512];                                                \
    DORY_M3_GU_SELECT_16();                                                                    \
    dory_exl3_m3_tile32<MODE, false>(                                                          \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 32u * tg.y, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_qkvg_m32(    \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[4 * 512];                                                \
    DORY_M3_QKVG_SELECT_16();                                                                  \
    dory_exl3_m3_tile32<MODE, false>(                                                          \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 32u * tg.y, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk_gu_m32(   \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[4 * 512];                                                \
    DORY_M3_GU_SELECT_16();                                                                    \
    dory_exl3_m3_tile32<MODE, true>(                                                           \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 32u * tg.y, tg.z, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk_qkvg_m32( \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[4 * 512];                                                \
    DORY_M3_QKVG_SELECT_16();                                                                  \
    dory_exl3_m3_tile32<MODE, true>(                                                           \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 32u * tg.y, tg.z, sg, lane, part); \
  }

DORY_M3_M32_FAMILY(k3, 3u)
DORY_M3_M32_FAMILY(k4, 4u)
DORY_M3_M32_FAMILY(k5, 5u)
DORY_M3_M32_FAMILY(gen, 0u)

#undef DORY_M3_GU_SELECT_16
#undef DORY_M3_QKVG_SELECT_16
#undef DORY_M3_M32_FAMILY

#undef DORY_M3_GU_SELECT
#undef DORY_M3_QKVG_SELECT
#undef DORY_M3_PART8_LEN
#undef DORY_M3_PART16_LEN
#undef DORY_M3_FAMILY
#undef DORY_M3_MV_FAMILY
#undef DORY_M3_TILE_THREADS
