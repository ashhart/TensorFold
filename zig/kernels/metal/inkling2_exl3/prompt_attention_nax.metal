//! M5+ NAX 0-ULP prompt attention (4-SG 13KB-TG cooperative matmul2d, 2-barrier pipelined, exact 64-key/1024-fold).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#pragma METAL fp contract(off)
using namespace metal;
using namespace mpp::tensor_ops;

#define PNAX_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint PNAX_D = 128u;
constant constexpr uint PNAX_REL = 16u;
constant constexpr uint PNAX_EXTENT = 1024u;
constant constexpr uint PNAX_KEYS = 64u;
constant constexpr uint PNAX_PAIRS = 32u;
constant constexpr float PNAX_LOG2E = 1.4426950408889634f;

struct InkPromptSegNax {
  int row0, n, p0, pad;
  long off;
};

struct InkPromptArgsNax {
  uint heads, kv_heads, ring, window, chunk, c0, chunks;
  float scale;
};

template <typename T>
using pnax_frag = vec<T, 8>;

inline short2 ink_pnax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <bool TA, bool TB, typename C, typename A, typename B>
inline void ink_pnax_mma16x32(
    thread pnax_frag<C>& lo, thread pnax_frag<C>& hi,
    thread const pnax_frag<A>& a, thread const pnax_frag<B>& b0, thread const pnax_frag<B>& b1) {
  constexpr auto shape = matmul2d_descriptor(
      16, 32, 16, TA, TB, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
  auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, C>();
  PNAX_UNROLL for (short e = 0; e < 8; ++e) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  PNAX_UNROLL for (short e = 0; e < 8; ++e) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

inline size_t ink_pnax_rh(const thread InkPromptSegNax& s, uint heads, uint group, uint kvh, uint pair) {
  return (size_t(s.row0) + pair / group) * heads + kvh * group + pair % group;
}

inline void ink_pnax_fold(thread float& mm, thread float& ll, float m, float l, thread float& a, thread float& b) {
  const float mn = max(mm, m);
  a = precise::exp2(mm - mn);
  b = precise::exp2(m - mn);
  ll = ll * a + l * b;
  mm = mn;
}

inline bfloat4 ink_pnax_load_tab4(const device bfloat* tab_row, uint d0) {
  const packed_ushort4 raw = *(const device packed_ushort4*)(tab_row + (d0 - 3u));
  return bfloat4(as_type<bfloat>(raw[3]), as_type<bfloat>(raw[2]), as_type<bfloat>(raw[1]), as_type<bfloat>(raw[0]));
}

// BF16*BF16 product has 16-bit mantissa (exact in FP32), so FMA matches rel_table at 0 ULP.
inline void ink_pnax_eval_rel4_pair(
    const threadgroup bfloat* sr_row, const device bfloat* proj, uint d0, uint d1,
    thread bfloat4& tv0, thread bfloat4& tv1) {
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  PNAX_UNROLL for (uint j4 = 0u; j4 < 4u; ++j4) {
    const bfloat4 sv = *(const threadgroup bfloat4*)(sr_row + j4 * 4u);
    PNAX_UNROLL for (uint k = 0u; k < 4u; ++k) {
      const uint j = j4 * 4u + k;
      const float sr = float(sv[k]);
      const device bfloat* pj = proj + size_t(j) * PNAX_EXTENT;
      const packed_ushort4 r0 = *(const device packed_ushort4*)(pj + (d0 - 3u));
      const packed_ushort4 r1 = *(const device packed_ushort4*)(pj + (d1 - 3u));
      acc0 = fma(sr, float4(float(as_type<bfloat>(r0[3])), float(as_type<bfloat>(r0[2])),
                            float(as_type<bfloat>(r0[1])), float(as_type<bfloat>(r0[0]))), acc0);
      acc1 = fma(sr, float4(float(as_type<bfloat>(r1[3])), float(as_type<bfloat>(r1[2])),
                            float(as_type<bfloat>(r1[1])), float(as_type<bfloat>(r1[0]))), acc1);
    }
  }
  tv0 = bfloat4(bfloat(acc0[0]), bfloat(acc0[1]), bfloat(acc0[2]), bfloat(acc0[3]));
  tv1 = bfloat4(bfloat(acc1[0]), bfloat(acc1[1]), bfloat(acc1[2]), bfloat(acc1[3]));
}

inline float ink_pnax_eval_rel1(const threadgroup bfloat* sr_row, const device bfloat* proj, uint dist) {
  float acc = 0.0f;
  PNAX_UNROLL for (uint j4 = 0u; j4 < 4u; ++j4) {
    const bfloat4 sv = *(const threadgroup bfloat4*)(sr_row + j4 * 4u);
    PNAX_UNROLL for (uint k = 0u; k < 4u; ++k) {
      acc = fma(float(sv[k]), float(proj[size_t(j4 * 4u + k) * PNAX_EXTENT + dist]), acc);
    }
  }
  return float(bfloat(acc));
}

// Ring-wrap QK fallback (phys0 + avail > ring); matches matmul2d(32, 64, 128) at 0 ULP.
template <typename ScoreT>
inline void ink_pnax_qk_wrap(
    const threadgroup bfloat* q_tg, const device bfloat* k_head,
    const thread uint (&loc_r)[2], uint f0, uint f1, uint kt, uint tile_end, uint ring,
    uint hx, uint hy, thread ScoreT& score) {
  const bfloat4 zb = bfloat4(bfloat(0.0f));
  pnax_frag<float> sf0 = pnax_frag<float>(0.0f), sf1 = pnax_frag<float>(0.0f);
  const uint k0a = kt + 16u * f0 + hy, k0b = k0a + 8u;
  const uint k1a = kt + 16u * f1 + hy, k1b = k1a + 8u;
  PNAX_UNROLL for (uint d = 0u; d < 8u; ++d) {
    const uint col = 16u * d + hx;
    pnax_frag<bfloat> qd(
        *(const threadgroup bfloat4*)(q_tg + loc_r[0] * PNAX_D + col),
        *(const threadgroup bfloat4*)(q_tg + loc_r[1] * PNAX_D + col));
    pnax_frag<bfloat> kb0(
        k0a < tile_end ? *(const device bfloat4*)(k_head + size_t(k0a % ring) * PNAX_D + col) : zb,
        k0b < tile_end ? *(const device bfloat4*)(k_head + size_t(k0b % ring) * PNAX_D + col) : zb);
    pnax_frag<bfloat> kb1(
        k1a < tile_end ? *(const device bfloat4*)(k_head + size_t(k1a % ring) * PNAX_D + col) : zb,
        k1b < tile_end ? *(const device bfloat4*)(k_head + size_t(k1b % ring) * PNAX_D + col) : zb);
    ink_pnax_mma16x32<false, true>(sf0, sf1, qd, kb0, kb1);
  }
  PNAX_UNROLL for (uint e = 0u; e < 8u; ++e) {
    score[e] = sf0[e];
    score[8u + e] = sf1[e];
  }
}

// Ring-wrap PV fallback (phys0 + avail > ring); matches matmul2d(32, 128, 64) at 0 ULP.
template <typename AccT>
inline void ink_pnax_pv_wrap(
    const threadgroup bfloat* p_tg, const device bfloat* v_head,
    uint acc_c0, uint acc_c1, uint kt, uint tile_end, uint ring, uint hx, uint hy, thread AccT& acc) {
  const bfloat4 zb = bfloat4(bfloat(0.0f));
  pnax_frag<float> af[4];
  PNAX_UNROLL for (uint bi = 0u; bi < 4u; ++bi) {
    PNAX_UNROLL for (uint e = 0u; e < 8u; ++e) af[bi][e] = acc[8u * bi + e];
  }
  PNAX_UNROLL for (uint f = 0u; f < 4u; ++f) {
    pnax_frag<bfloat> pf0(
        *(const threadgroup bfloat4*)(p_tg + hy * PNAX_KEYS + 16u * f + hx),
        *(const threadgroup bfloat4*)(p_tg + (hy + 8u) * PNAX_KEYS + 16u * f + hx));
    pnax_frag<bfloat> pf1(
        *(const threadgroup bfloat4*)(p_tg + (hy + 16u) * PNAX_KEYS + 16u * f + hx),
        *(const threadgroup bfloat4*)(p_tg + (hy + 24u) * PNAX_KEYS + 16u * f + hx));
    const uint kp0 = kt + 16u * f + hy, kp1 = kp0 + 8u;
    const device bfloat* vp0 = kp0 < tile_end ? (v_head + size_t(kp0 % ring) * PNAX_D) : nullptr;
    const device bfloat* vp1 = kp1 < tile_end ? (v_head + size_t(kp1 % ring) * PNAX_D) : nullptr;
    pnax_frag<bfloat> v0(
        vp0 ? *(const device bfloat4*)(vp0 + acc_c0) : zb,
        vp1 ? *(const device bfloat4*)(vp1 + acc_c0) : zb);
    pnax_frag<bfloat> v1(
        vp0 ? *(const device bfloat4*)(vp0 + acc_c1) : zb,
        vp1 ? *(const device bfloat4*)(vp1 + acc_c1) : zb);
    ink_pnax_mma16x32<false, false>(af[0], af[1], pf0, v0, v1);
    ink_pnax_mma16x32<false, false>(af[2], af[3], pf1, v0, v1);
  }
  PNAX_UNROLL for (uint bi = 0u; bi < 4u; ++bi) {
    PNAX_UNROLL for (uint e = 0u; e < 8u; ++e) acc[8u * bi + e] = af[bi][e];
  }
}

// 2-barrier pipelined softmax + direct bfloat4 p_tg store + 2-pair acc rescaling (0-ULP exact).
template <typename ScoreT, typename AccT>
inline void ink_pnax_softmax_rescale(
    thread const ScoreT& score, thread float (&top)[2], thread float (&mass)[2],
    const thread uint (&loc_r)[2], uint f0, uint f1, uint hx, uint hy,
    threadgroup bfloat* p_tg, threadgroup float* tg_max, threadgroup float* tg_sum,
    threadgroup float* tg_keep, thread AccT& acc) {
  PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
    const uint b0 = 4u * h, b1 = 8u + 4u * h;
    const float v0 = max(max(score[b0], score[b0 + 1u]), max(score[b0 + 2u], score[b0 + 3u]));
    const float v1 = max(max(score[b1], score[b1 + 1u]), max(score[b1 + 2u], score[b1 + 3u]));
    float v = max(top[h], max(v0, v1));
    v = max(v, simd_shuffle_xor(v, ushort(1)));
    v = max(v, simd_shuffle_xor(v, ushort(8)));
    if (hx == 0u) tg_max[loc_r[h] * 2u + f0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float keep[2], mu_h[2];
  PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
    const uint r = loc_r[h];
    const float pk = max(tg_max[r * 2u + 0u], tg_max[r * 2u + 1u]);
    const float mu = pk == -INFINITY ? 0.0f : pk;
    mu_h[h] = mu;
    keep[h] = precise::exp2(top[h] - mu);
    top[h] = pk;
    mass[h] *= keep[h];
    if (hx == 0u && f0 == 0u) tg_keep[r] = keep[h];
  }
  PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
    const uint r = loc_r[h];
    const float mu = mu_h[h];
    const uint b0 = 4u * h, b1 = 8u + 4u * h;
    const bfloat4 p0 = bfloat4(
        bfloat(precise::exp2(score[b0 + 0u] - mu)), bfloat(precise::exp2(score[b0 + 1u] - mu)),
        bfloat(precise::exp2(score[b0 + 2u] - mu)), bfloat(precise::exp2(score[b0 + 3u] - mu)));
    const bfloat4 p1 = bfloat4(
        bfloat(precise::exp2(score[b1 + 0u] - mu)), bfloat(precise::exp2(score[b1 + 1u] - mu)),
        bfloat(precise::exp2(score[b1 + 2u] - mu)), bfloat(precise::exp2(score[b1 + 3u] - mu)));
    *(threadgroup bfloat4*)(p_tg + r * PNAX_KEYS + 16u * f0 + hx) = p0;
    *(threadgroup bfloat4*)(p_tg + r * PNAX_KEYS + 16u * f1 + hx) = p1;
    float s0 = (float(p0[0]) + float(p0[1])) + (float(p0[2]) + float(p0[3]));
    s0 += simd_shuffle_xor(s0, ushort(1));
    s0 += simd_shuffle_xor(s0, ushort(8));
    float s1 = (float(p1[0]) + float(p1[1])) + (float(p1[2]) + float(p1[3]));
    s1 += simd_shuffle_xor(s1, ushort(1));
    s1 += simd_shuffle_xor(s1, ushort(8));
    if (hx == 0u) {
      tg_sum[r * 4u + f0] = s0;
      tg_sum[r * 4u + f1] = s1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
    const float4 fs = *(const threadgroup float4*)(tg_sum + loc_r[h] * 4u);
    mass[h] = (((mass[h] + fs.x) + fs.y) + fs.z) + fs.w;
  }
  const float k00 = tg_keep[hy], k01 = tg_keep[hy + 8u];
  if (simd_any(k00 != 1.0f || k01 != 1.0f)) {
    PNAX_UNROLL for (ushort bi = 0; bi < 2; ++bi) {
      const uint base = 8u * bi;
      acc[base + 0u] *= k00; acc[base + 1u] *= k00; acc[base + 2u] *= k00; acc[base + 3u] *= k00;
      acc[base + 4u] *= k01; acc[base + 5u] *= k01; acc[base + 6u] *= k01; acc[base + 7u] *= k01;
    }
  }
  const float k10 = tg_keep[hy + 16u], k11 = tg_keep[hy + 24u];
  if (simd_any(k10 != 1.0f || k11 != 1.0f)) {
    PNAX_UNROLL for (ushort bi = 2; bi < 4; ++bi) {
      const uint base = 8u * bi;
      acc[base + 0u] *= k10; acc[base + 1u] *= k10; acc[base + 2u] *= k10; acc[base + 3u] *= k10;
      acc[base + 4u] *= k11; acc[base + 5u] *= k11; acc[base + 6u] *= k11; acc[base + 7u] *= k11;
    }
  }
}

// 4-SG sliding prompt attention implementation (OTF=true evaluates rel_prep * rel_proj in L1, 0-ULP).
template <bool OTF>
inline void ink_pnax_sliding_impl(
    const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
    const device bfloat* tab, const device bfloat* rel_prep, const device bfloat* rel_proj,
    const device InkPromptSegNax* segs, const device bfloat* sink, const device bfloat* gate,
    device bfloat* att_out, threadgroup bfloat* q_tg, threadgroup bfloat* p_tg,
    threadgroup bfloat* sr_tg, threadgroup float* tg_max, threadgroup float* tg_sum,
    threadgroup float* tg_keep, threadgroup float* tg_top, threadgroup float* tg_mass,
    constant InkPromptArgsNax& a, uint3 tg, uint sg, uint lane) {
  const InkPromptSegNax s = segs[0];
  const uint group = a.heads / a.kv_heads, total = uint(s.n) * group;
  const uint m0 = tg.x * PNAX_PAIRS;
  if (m0 >= total) return;
  const uint kvh = tg.y;
  const uint m0_128 = m0 & ~127u;
  const uint tile_lo_pos = uint(s.p0) + m0_128 / group;
  const uint b_lo = tile_lo_pos + 1u > a.window ? tile_lo_pos + 1u - a.window : 0u;
  const uint tg_lo_pos = uint(s.p0) + m0 / group;
  const uint tg_hi_pos = uint(s.p0) + min(m0 + PNAX_PAIRS - 1u, total - 1u) / group;
  const uint tg_lo = tg_lo_pos + 1u > a.window ? tg_lo_pos + 1u - a.window : 0u;
  const uint tg_hi_win_lo = tg_hi_pos + 1u > a.window ? tg_hi_pos + 1u - a.window : 0u;
  if (b_lo > tg_hi_pos) return;
  const bool tg_all_live = (m0 + PNAX_PAIRS <= total);

  const bfloat4 zb = bfloat4(bfloat(0.0f));
  PNAX_UNROLL for (uint r = sg; r < PNAX_PAIRS; r += 4u) {
    const uint pair = m0 + r;
    const bfloat4 v = (pair < total)
        ? *(const device bfloat4*)(q + ink_pnax_rh(s, a.heads, group, kvh, pair) * PNAX_D + lane * 4u)
        : zb;
    *(threadgroup bfloat4*)(q_tg + r * PNAX_D + lane * 4u) = v;
  }
  if (OTF) {
    const uint t = sg * 32u + lane;
    const uint sr_r = t >> 2, sr_c = (t & 3u) * 4u;
    const uint sr_pair = m0 + sr_r;
    *(threadgroup bfloat4*)(sr_tg + sr_r * PNAX_REL + sr_c) = (sr_pair < total)
        ? *(const device bfloat4*)(rel_prep + ink_pnax_rh(s, a.heads, group, kvh, sr_pair) * PNAX_REL + sr_c)
        : zb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_qk = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_pv = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_qk, execution_simdgroups<4>> op_qk;
  matmul2d<d_pv, execution_simdgroups<4>> op_pv;
  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tq(q_tg, extents<int32_t, 128, 32>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline> tp(p_tg, extents<int32_t, 64, 32>());

  const size_t head_off = size_t(s.off) + size_t(kvh) * a.ring * PNAX_D;
  const device bfloat* k_head = kc + head_off;
  const device bfloat* v_head = vc + head_off;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv_d(
      const_cast<device bfloat*>(v_head), dextents<int32_t, 2>(128, 64));
  auto acc = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(tp)>, metal::remove_addrspace_t<decltype(tv_d)>, float>();
  PNAX_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  const short2 home = ink_pnax_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint sc_rb = (sg >> 1) * 16u;
  const uint f0 = sg & 1u, f1 = f0 + 2u;
  const uint loc_r[2] = { sc_rb + hy, sc_rb + hy + 8u };
  const uint acc_c0 = sg * 16u + hx, acc_c1 = acc_c0 + 64u;

  bool row_live[2];
  uint pos_h[2], win_lo_h[2];
  const device bfloat* tab_h[2];
  PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
    const uint pair = m0 + loc_r[h];
    row_live[h] = (pair < total);
    const uint cp = min(pair, total - 1u);
    pos_h[h] = uint(s.p0) + cp / group;
    win_lo_h[h] = pos_h[h] + 1u > a.window ? pos_h[h] + 1u - a.window : 0u;
    tab_h[h] = OTF ? nullptr : (tab + ink_pnax_rh(s, a.heads, group, kvh, cp) * PNAX_EXTENT);
  }

  float top[2] = { -INFINITY, -INFINITY }, mass[2] = { 0.0f, 0.0f };
  const uint kt_begin = (tg_lo > b_lo) ? b_lo + ((tg_lo - b_lo) / PNAX_KEYS) * PNAX_KEYS : b_lo;
  const uint tile_end_all = tg_hi_pos + 1u;

  for (uint kt = kt_begin; kt <= tg_hi_pos; kt += PNAX_KEYS) {
    const uint phys0 = kt % a.ring;
    const uint avail = min(PNAX_KEYS, tile_end_all - kt);
    const bool contig_full = (avail == PNAX_KEYS) && (phys0 + PNAX_KEYS <= a.ring);
    const bool fast_all = tg_all_live && (kt >= tg_hi_win_lo) && (kt + (PNAX_KEYS - 1u) <= tg_lo_pos) &&
                          (tg_hi_pos < kt + PNAX_EXTENT);
    tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline> tk_full(
        const_cast<device bfloat*>(k_head + size_t(phys0) * PNAX_D), extents<int32_t, 128, 64>());
    auto score = op_qk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(tq)>, metal::remove_addrspace_t<decltype(tk_full)>, float>();

    if (contig_full && fast_all) {
      op_qk.run(tq, tk_full, score);
      PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
        const uint pos = pos_h[h];
        const uint b0 = 4u * h, b1 = 8u + 4u * h;
        bfloat4 tv0, tv1;
        if (OTF) {
          ink_pnax_eval_rel4_pair(sr_tg + loc_r[h] * PNAX_REL, rel_proj,
                                  pos - (kt + 16u * f0 + hx), pos - (kt + 16u * f1 + hx), tv0, tv1);
        } else {
          const device bfloat* tab_row = tab_h[h];
          tv0 = ink_pnax_load_tab4(tab_row, pos - (kt + 16u * f0 + hx));
          tv1 = ink_pnax_load_tab4(tab_row, pos - (kt + 16u * f1 + hx));
        }
        score[b0 + 0u] = (score[b0 + 0u] * a.scale + float(tv0[0])) * PNAX_LOG2E;
        score[b0 + 1u] = (score[b0 + 1u] * a.scale + float(tv0[1])) * PNAX_LOG2E;
        score[b0 + 2u] = (score[b0 + 2u] * a.scale + float(tv0[2])) * PNAX_LOG2E;
        score[b0 + 3u] = (score[b0 + 3u] * a.scale + float(tv0[3])) * PNAX_LOG2E;
        score[b1 + 0u] = (score[b1 + 0u] * a.scale + float(tv1[0])) * PNAX_LOG2E;
        score[b1 + 1u] = (score[b1 + 1u] * a.scale + float(tv1[1])) * PNAX_LOG2E;
        score[b1 + 2u] = (score[b1 + 2u] * a.scale + float(tv1[2])) * PNAX_LOG2E;
        score[b1 + 3u] = (score[b1 + 3u] * a.scale + float(tv1[3])) * PNAX_LOG2E;
      }
      ink_pnax_softmax_rescale(score, top, mass, loc_r, f0, f1, hx, hy, p_tg, tg_max, tg_sum, tg_keep, acc);
      tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline> tv_full(
          const_cast<device bfloat*>(v_head + size_t(phys0) * PNAX_D), extents<int32_t, 128, 64>());
      op_pv.run(tp, tv_full, acc);
      continue;
    }

    const bool contig_part = (avail < PNAX_KEYS) && (phys0 + avail <= a.ring);
    if (contig_full) {
      op_qk.run(tq, tk_full, score);
    } else if (contig_part) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk_p(
          const_cast<device bfloat*>(k_head + size_t(phys0) * PNAX_D), dextents<int32_t, 2>(128, int(avail)));
      op_qk.run(tq, tk_p, score);
    } else {
      ink_pnax_qk_wrap(q_tg, k_head, loc_r, f0, f1, kt, tile_end_all, a.ring, hx, hy, score);
    }
    PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
      const bool r_ok = row_live[h];
      const uint pos = pos_h[h], lo = win_lo_h[h];
      const device bfloat* tab_row = tab_h[h];
      const uint b0 = 4u * h, b1 = 8u + 4u * h;
      if (fast_all || (r_ok && kt >= lo && kt + (PNAX_KEYS - 1u) <= pos && pos < kt + PNAX_EXTENT)) {
        bfloat4 tv0, tv1;
        if (OTF) {
          ink_pnax_eval_rel4_pair(sr_tg + loc_r[h] * PNAX_REL, rel_proj, pos - (kt + 16u * f0 + hx), pos - (kt + 16u * f1 + hx), tv0, tv1);
        } else {
          tv0 = ink_pnax_load_tab4(tab_row, pos - (kt + 16u * f0 + hx));
          tv1 = ink_pnax_load_tab4(tab_row, pos - (kt + 16u * f1 + hx));
        }
        score[b0 + 0u] = (score[b0 + 0u] * a.scale + float(tv0[0])) * PNAX_LOG2E;
        score[b0 + 1u] = (score[b0 + 1u] * a.scale + float(tv0[1])) * PNAX_LOG2E;
        score[b0 + 2u] = (score[b0 + 2u] * a.scale + float(tv0[2])) * PNAX_LOG2E;
        score[b0 + 3u] = (score[b0 + 3u] * a.scale + float(tv0[3])) * PNAX_LOG2E;
        score[b1 + 0u] = (score[b1 + 0u] * a.scale + float(tv1[0])) * PNAX_LOG2E;
        score[b1 + 1u] = (score[b1 + 1u] * a.scale + float(tv1[1])) * PNAX_LOG2E;
        score[b1 + 2u] = (score[b1 + 2u] * a.scale + float(tv1[2])) * PNAX_LOG2E;
        score[b1 + 3u] = (score[b1 + 3u] * a.scale + float(tv1[3])) * PNAX_LOG2E;
      } else {
        const uint fs[2] = { f0, f1 };
        PNAX_UNROLL for (uint bi = 0u; bi < 2u; ++bi) {
          PNAX_UNROLL for (uint c4 = 0u; c4 < 4u; ++c4) {
            const uint kp = kt + 16u * fs[bi] + hx + c4;
            const bool live = r_ok && kp >= lo && kp <= pos;
            const uint dist = live ? pos - kp : 0u;
            const float bias = live && dist < PNAX_EXTENT
                ? (OTF ? ink_pnax_eval_rel1(sr_tg + loc_r[h] * PNAX_REL, rel_proj, dist) : float(tab_row[dist]))
                : 0.0f;
            const uint si = 8u * bi + 4u * h + c4;
            score[si] = live ? (score[si] * a.scale + bias) * PNAX_LOG2E : -INFINITY;
          }
        }
      }
    }
    ink_pnax_softmax_rescale(score, top, mass, loc_r, f0, f1, hx, hy, p_tg, tg_max, tg_sum, tg_keep, acc);
    if (contig_full) {
      tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline> tv_full(
          const_cast<device bfloat*>(v_head + size_t(phys0) * PNAX_D), extents<int32_t, 128, 64>());
      op_pv.run(tp, tv_full, acc);
    } else if (contig_part) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv_p(
          const_cast<device bfloat*>(v_head + size_t(phys0) * PNAX_D), dextents<int32_t, 2>(128, int(avail)));
      op_pv.run(tp, tv_p, acc);
    } else {
      ink_pnax_pv_wrap(p_tg, v_head, acc_c0, acc_c1, kt, tile_end_all, a.ring, hx, hy, acc);
    }
  }

  if (hx == 0u && f0 == 0u) {
    tg_top[loc_r[0]] = top[0]; tg_mass[loc_r[0]] = mass[0];
    tg_top[loc_r[1]] = top[1]; tg_mass[loc_r[1]] = mass[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint acc_rs[4] = { hy, hy + 8u, hy + 16u, hy + 24u };
  const uint cols[2] = { acc_c0, acc_c1 };
  PNAX_UNROLL for (uint ri = 0u; ri < 4u; ++ri) {
    const uint r = acc_rs[ri];
    const uint pair = m0 + r;
    if (pair >= total) continue;
    const uint pos = uint(s.p0) + pair / group;
    if (b_lo > pos) continue;
    const size_t prow = ink_pnax_rh(s, a.heads, group, kvh, pair);
    const float t_v = tg_top[r], m_v = tg_mass[r];
    const float sk = float(sink[prow]) * PNAX_LOG2E;
    const float mf = max(t_v, sk), a0 = precise::exp2(t_v - mf);
    const float den = m_v * a0 + precise::exp2(sk - mf);
    const uint bi_base = (ri & 2u), h_off = (ri & 1u) * 4u;
    PNAX_UNROLL for (uint ci = 0u; ci < 2u; ++ci) {
      const size_t at = prow * PNAX_D + cols[ci];
      const float4 gv = float4(*(const device bfloat4*)(gate + at));
      const uint idx = 8u * (bi_base + ci) + h_off;
      *(device bfloat4*)(att_out + at) = bfloat4(
          bfloat((acc[idx + 0u] * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.x)))),
          bfloat((acc[idx + 1u] * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.y)))),
          bfloat((acc[idx + 2u] * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.z)))),
          bfloat((acc[idx + 3u] * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.w)))));
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_sliding_nax(
    const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkPromptSegNax* segs [[buffer(4)]], const device bfloat* sink [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]], device bfloat* att_out [[buffer(7)]],
    constant InkPromptArgsNax& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat q_tg[PNAX_PAIRS * PNAX_D];
  alignas(16) threadgroup bfloat p_tg[PNAX_PAIRS * PNAX_KEYS];
  alignas(16) threadgroup float tg_max[PNAX_PAIRS * 2u];
  alignas(16) threadgroup float tg_sum[PNAX_PAIRS * 4u];
  threadgroup float tg_keep[PNAX_PAIRS], tg_top[PNAX_PAIRS], tg_mass[PNAX_PAIRS];
  ink_pnax_sliding_impl<false>(
      q, kc, vc, tab, nullptr, nullptr, segs, sink, gate, att_out,
      q_tg, p_tg, nullptr, tg_max, tg_sum, tg_keep, tg_top, tg_mass, a, tg, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_sliding_nax_otf(
    const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel_prep [[buffer(3)]],
    const device bfloat* rel_proj [[buffer(4)]], const device InkPromptSegNax* segs [[buffer(5)]],
    const device bfloat* sink [[buffer(6)]], const device bfloat* gate [[buffer(7)]],
    device bfloat* att_out [[buffer(8)]], constant InkPromptArgsNax& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat q_tg[PNAX_PAIRS * PNAX_D];
  alignas(16) threadgroup bfloat p_tg[PNAX_PAIRS * PNAX_KEYS];
  alignas(16) threadgroup bfloat sr_tg[PNAX_PAIRS * PNAX_REL];
  alignas(16) threadgroup float tg_max[PNAX_PAIRS * 2u];
  alignas(16) threadgroup float tg_sum[PNAX_PAIRS * 4u];
  threadgroup float tg_keep[PNAX_PAIRS], tg_top[PNAX_PAIRS], tg_mass[PNAX_PAIRS];
  ink_pnax_sliding_impl<true>(
      q, kc, vc, nullptr, rel_prep, rel_proj, segs, sink, gate, att_out,
      q_tg, p_tg, sr_tg, tg_max, tg_sum, tg_keep, tg_top, tg_mass, a, tg, sg, lane);
}
