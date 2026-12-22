// NemoChonk experimental c4x2 compacted MXFP4 routed experts (load-time GPU scan/pack + decode r=1..16).
#include "experts_common.h"

struct CompScanArgs {
  uint E;
  uint I;
  uint L;
  uint _pad;
  ulong w2p_stride;
};

struct CompPackArgs {
  uint E;
  uint I;
  uint L;
  uint max_live_I;
  ulong w1p_stride;
  ulong w1s_stride;
  ulong w2p_stride;
  ulong w2s_stride;
};

// Stage 1 (load-time): scan w2p nibbles across all L rows; 1 thread = 1 neuron, early-exit on first non-zero.
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_xp_scan_w2_live(
    device const uchar* w2p_slab [[buffer(0)]],
    device uint* live_mask [[buffer(1)]],
    constant CompScanArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, e = tg.y;
  const uint groups = a.I >> 5;
  if (g >= groups || e >= a.E) return;
  const uint i = (g << 5) + lane;
  const uint byte_off = i >> 1;
  const uint shift = (i & 1u) * 4u;
  const uint rowb = a.I >> 1;
  device const uchar* base = w2p_slab + ulong(e) * a.w2p_stride + byte_off;
  uint live = 0u;
  for (uint l = 0u; l < a.L; ++l) {
    if (((uint(base[ulong(l) * rowb]) >> shift) & 7u) != 0u) { live = 1u; break; }
  }
  const uint mask = simd_or(live << lane);
  if (lane == 0u) live_mask[ulong(e) * groups + g] = mask;
}

// Stage 2a (load-time): compact W1p and W1s rows by kept_idx[e][0..live_I-1] (0xFFFF -> zero pad).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_compact_w1(
    device const uchar* raw_w1p [[buffer(0)]],
    device const uchar* raw_w1s [[buffer(1)]],
    device uchar* comp_slab [[buffer(2)]],
    device const CompMeta* metas [[buffer(3)]],
    device const ushort* kept_idx [[buffer(4)]],
    device const uint* kept_offs [[buffer(5)]],
    constant CompPackArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint k = tg.x * 4u + sg;
  const uint e = tg.y;
  if (e >= a.E) return;
  const CompMeta cm = metas[e];
  if (k >= cm.live_I) return;
  const uint orig = uint(kept_idx[kept_offs[e] + k]);
  const uint rowb = a.L >> 1, groups = a.L >> 5;
  const uint row_u4 = rowb >> 4;
  device uint4* dst_p = reinterpret_cast<device uint4*>(comp_slab + cm.w1p_off + ulong(k) * rowb);
  device uchar* dst_s = comp_slab + cm.w1s_off + ulong(k) * groups;
  if (orig < a.I) {
    device const uint4* src_p = reinterpret_cast<device const uint4*>(
        raw_w1p + ulong(e) * a.w1p_stride + ulong(orig) * rowb);
    device const uchar* src_s = raw_w1s + ulong(e) * a.w1s_stride + ulong(orig) * groups;
    for (uint j = lane; j < row_u4; j += 32u) dst_p[j] = src_p[j];
    for (uint j = lane; j < groups; j += 32u) dst_s[j] = src_s[j];
  } else {
    for (uint j = lane; j < row_u4; j += 32u) dst_p[j] = uint4(0u);
    for (uint j = lane; j < groups; j += 32u) dst_s[j] = 0u;
  }
}

// Stage 2b (load-time): compact W2p columns per row l + copy W2s verbatim (zero re-quantization!).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_compact_w2(
    device const uchar* raw_w2p [[buffer(0)]],
    device const uchar* raw_w2s [[buffer(1)]],
    device uchar* comp_slab [[buffer(2)]],
    device const CompMeta* metas [[buffer(3)]],
    device const ushort* kept_idx [[buffer(4)]],
    device const uint* kept_offs [[buffer(5)]],
    constant CompPackArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint l = tg.x * 4u + sg;
  const uint e = tg.y;
  if (l >= a.L || e >= a.E) return;
  const CompMeta cm = metas[e];
  const uint raw_rowb = a.I >> 1, groups = a.I >> 5;
  device const uchar* src_p = raw_w2p + ulong(e) * a.w2p_stride + ulong(l) * raw_rowb;
  device const uchar* src_s = raw_w2s + ulong(e) * a.w2s_stride + ulong(l) * groups;
  device uchar* dst_p = comp_slab + cm.w2p_off + ulong(l) * cm.w2_row_bytes;
  device uchar* dst_s = comp_slab + cm.w2s_off + ulong(l) * groups;
  device const ushort* kidx = kept_idx + kept_offs[e];
  for (uint j = lane; j < groups; j += 32u) dst_s[j] = src_s[j];
  const uint live_bytes = cm.live_I >> 1;
  for (uint b = lane; b < cm.w2_row_bytes; b += 32u) {
    if (b < live_bytes) {
      const uint o0 = uint(kidx[b * 2u + 0u]);
      const uint o1 = uint(kidx[b * 2u + 1u]);
      const uint n0 = (o0 < a.I) ? ((uint(src_p[o0 >> 1]) >> ((o0 & 1u) * 4u)) & 0xFu) : 0u;
      const uint n1 = (o1 < a.I) ? ((uint(src_p[o1 >> 1]) >> ((o1 & 1u) * 4u)) & 0xFu) : 0u;
      dst_p[b] = uchar(n0 | (n1 << 4));
    } else {
      dst_p[b] = 0u;
    }
  }
}

// --- DECODE W1 COMPACTED (W1 on retained rows; removed zero products need separate nonfinite qualification) ---

[[kernel, max_total_threads_per_threadgroup(64)]] void nc_xp_w1_r1_comp(
    device const bfloat* X [[buffer(0)]],
    device const uchar* comp_slab [[buffer(1)]],
    device const CompMeta* metas [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* act [[buffer(4)]],
    constant XpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint k_idx = tg.y;
  if (k_idx >= a.topk) return;
  const uint n0 = ((tg.x * 2u + sg) * 4u + (lane >> 3)) * 2u;
  const uint c = lane & 7u;
  const CompMeta cm = metas[topk_ids[k_idx]];
  if (n0 >= cm.live_I) return;
  const bool live1 = (n0 + 1u) < cm.live_I;
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const uchar* wp0 = comp_slab + cm.w1p_off + ulong(n0) * rowb;
  device const uchar* ws0 = comp_slab + cm.w1s_off + ulong(n0) * groups;
  device const uchar* wp1 = live1 ? (wp0 + rowb) : wp0;
  device const uchar* ws1 = live1 ? (ws0 + groups) : ws0;
  float a0 = 0.0f, a1 = 0.0f;
  if (c < groups) {
    uint4 q0 = *reinterpret_cast<device const uint4*>(wp0 + c * 16u);
    uint4 q1 = *reinterpret_cast<device const uint4*>(wp1 + c * 16u);
    uchar sc0 = ws0[c], sc1 = ws1[c];
    for (uint g = c; g < groups; g += 8u) {
      uint4 nq0 = q0, nq1 = q1; uchar nsc0 = sc0, nsc1 = sc1;
      if (g + 8u < groups) {
        nq0 = *reinterpret_cast<device const uint4*>(wp0 + (g + 8u) * 16u);
        nq1 = *reinterpret_cast<device const uint4*>(wp1 + (g + 8u) * 16u);
        nsc0 = ws0[g + 8u]; nsc1 = ws1[g + 8u];
      }
      const float s0 = nc_e8m0_fp4(sc0), s1 = nc_e8m0_fp4(sc1);
      float g0 = 0.0f, g1 = 0.0f;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        float4 w0a, w0b, w1a, w1b;
        nc_xp_fp4_unpack8(q0[j], w0a, w0b);
        nc_xp_fp4_unpack8(q1[j], w1a, w1b);
        const uint4 xv = *reinterpret_cast<device const uint4*>(X + (g << 5) + (j << 3));
        const float4 xa = nc_bf16x4(xv.xy), xb = nc_bf16x4(xv.zw);
        g0 += dot(xa, w0a) + dot(xb, w0b);
        g1 += dot(xa, w1a) + dot(xb, w1b);
      }
      a0 = fma(g0, s0, a0); a1 = fma(g1, s1, a1);
      q0 = nq0; q1 = nq1; sc0 = nsc0; sc1 = nsc1;
    }
  }
  const float v0 = nc_tree8(a0), v1 = nc_tree8(a1);
  if (c == 0u) {
    act[ulong(k_idx) * a.N + n0] = bfloat(nc_clamped_relu2(v0, a.clamp_scale));
    if (live1) act[ulong(k_idx) * a.N + n0 + 1u] = bfloat(nc_clamped_relu2(v1, a.clamp_scale));
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_rp5_comp(
    device const bfloat* X [[buffer(0)]],
    device const uchar* comp_slab [[buffer(1)]],
    device const CompMeta* metas [[buffer(2)]],
    device const uint* slots [[buffer(3)]],
    device const uint* nslots [[buffer(4)]],
    device const uint* pairs [[buffer(5)]],
    device bfloat* act [[buffer(6)]],
    constant XpArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint n = (tg.x * 4u + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  const uint e = slots[3u * tg.y + 0u], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const CompMeta cm = metas[e];
  if (n >= cm.live_I) return;
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const uchar* wp = comp_slab + cm.w1p_off + ulong(n) * rowb;
  device const uchar* ws = comp_slab + cm.w1s_off + ulong(n) * groups;
  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    const uint rn = min(4u, count - r0);
    if (rn == 1u) {
      device const bfloat* xp[1] = { X + ulong(pairs[first + r0] / a.topk) * a.K };
      nc_w1_comp_1r_run<1>(xp, wp, ws, act, groups, a.N, first + r0, n, c, a.clamp_scale);
    } else if (rn == 2u) {
      device const bfloat* xp[2] = { X + ulong(pairs[first + r0] / a.topk) * a.K,
                                     X + ulong(pairs[first + r0 + 1u] / a.topk) * a.K };
      nc_w1_comp_1r_run<2>(xp, wp, ws, act, groups, a.N, first + r0, n, c, a.clamp_scale);
    } else if (rn == 3u) {
      device const bfloat* xp[3] = { X + ulong(pairs[first + r0] / a.topk) * a.K,
                                     X + ulong(pairs[first + r0 + 1u] / a.topk) * a.K,
                                     X + ulong(pairs[first + r0 + 2u] / a.topk) * a.K };
      nc_w1_comp_1r_run<3>(xp, wp, ws, act, groups, a.N, first + r0, n, c, a.clamp_scale);
    } else {
      device const bfloat* xp[4] = { X + ulong(pairs[first + r0] / a.topk) * a.K,
                                     X + ulong(pairs[first + r0 + 1u] / a.topk) * a.K,
                                     X + ulong(pairs[first + r0 + 2u] / a.topk) * a.K,
                                     X + ulong(pairs[first + r0 + 3u] / a.topk) * a.K };
      nc_w1_comp_1r_run<4>(xp, wp, ws, act, groups, a.N, first + r0, n, c, a.clamp_scale);
    }
  }
}

// --- DECODE W2 COMPACTED (c4x2 exact original scales, experimental reduction order) ---

template <int RN>
inline void nc_w2_c4_2r_run(device const bfloat* x0,
                            device const uchar* wp0, device const uchar* ws0,
                            device const uchar* wp1, device const uchar* ws1,
                            device const uchar* glut, uint n_pairs,
                            device bfloat* xout, uint K, uint N, uint first_r0, uint n0, bool live1, uint lane) {
  float a0[RN], a1[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
  device const uint* wp0_u = reinterpret_cast<device const uint*>(wp0);
  device const uint* wp1_u = reinterpret_cast<device const uint*>(wp1);
  if (lane < n_pairs) {
    uint q0 = wp0_u[lane], q1 = wp1_u[lane];
    uchar ga = glut[lane * 2u], gb = glut[lane * 2u + 1u];
    uchar s0a = ws0[ga], s0b = ws0[gb], s1a = ws1[ga], s1b = ws1[gb];
    for (uint p = lane; p < n_pairs; p += 32u) {
      uint nq0 = q0, nq1 = q1;
      uchar ns0a = s0a, ns0b = s0b, ns1a = s1a, ns1b = s1b;
      if (p + 32u < n_pairs) {
        const uint np = p + 32u;
        nq0 = wp0_u[np]; nq1 = wp1_u[np];
        const uchar nga = glut[np * 2u], ngb = glut[np * 2u + 1u];
        ns0a = ws0[nga]; ns0b = ws0[ngb]; ns1a = ws1[nga]; ns1b = ws1[ngb];
      }
      float4 w0a, w0b, w1a, w1b;
      nc_xp_fp4_unpack8(q0, w0a, w0b);
      nc_xp_fp4_unpack8(q1, w1a, w1b);
      const float f0a = nc_e8m0_fp4(s0a), f0b = nc_e8m0_fp4(s0b);
      const float f1a = nc_e8m0_fp4(s1a), f1b = nc_e8m0_fp4(s1b);
      const uint k_off = p << 3;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RN; ++r) {
        const uint4 xv = *reinterpret_cast<device const uint4*>(x0 + ulong(r) * K + k_off);
        const float4 xa = nc_bf16x4(xv.xy), xb = nc_bf16x4(xv.zw);
        a0[r] = fma(dot(xa, w0a), f0a, a0[r]);
        a0[r] = fma(dot(xb, w0b), f0b, a0[r]);
        a1[r] = fma(dot(xa, w1a), f1a, a1[r]);
        a1[r] = fma(dot(xb, w1b), f1b, a1[r]);
      }
      q0 = nq0; q1 = nq1; s0a = ns0a; s0b = ns0b; s1a = ns1a; s1b = ns1b;
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) {
    const float v0 = simd_sum(a0[r]), v1 = simd_sum(a1[r]);
    if (lane == 0u) {
      xout[ulong(first_r0 + uint(r)) * N + n0] = bfloat(v0);
      if (live1) xout[ulong(first_r0 + uint(r)) * N + n0 + 1u] = bfloat(v1);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void nc_xp_w2_r1_comp(
    device const bfloat* act [[buffer(0)]],
    device const uchar* comp_slab [[buffer(1)]],
    device const CompMeta* metas [[buffer(2)]],
    device const uchar* g_lut_all [[buffer(3)]],
    device const uint* topk_ids [[buffer(4)]],
    device bfloat* xout [[buffer(5)]],
    constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint k_idx = tg.y;
  if (k_idx >= a.topk) return;
  const uint n = tg.x * 2u + sg;
  if (n >= a.N) return;
  const CompMeta cm = metas[topk_ids[k_idx]];
  const uint n_pairs = cm.n_ch4 >> 1;
  const uint groups = a.K >> 5;
  device const bfloat* xk = act + ulong(k_idx) * a.K;
  device const uint* wp_u = reinterpret_cast<device const uint*>(comp_slab + cm.w2p_off + ulong(n) * cm.w2_row_bytes);
  device const uchar* ws = comp_slab + cm.w2s_off + ulong(n) * groups;
  device const uchar* glut = g_lut_all + cm.g_lut_off;
  float acc = 0.0f;
  if (lane < n_pairs) {
    uint q = wp_u[lane];
    uchar ga = glut[lane * 2u], gb = glut[lane * 2u + 1u];
    uchar sa = ws[ga], sb = ws[gb];
    for (uint p = lane; p < n_pairs; p += 32u) {
      uint nq = q; uchar nsa = sa, nsb = sb;
      if (p + 32u < n_pairs) {
        const uint np = p + 32u;
        nq = wp_u[np];
        const uchar nga = glut[np * 2u], ngb = glut[np * 2u + 1u];
        nsa = ws[nga]; nsb = ws[ngb];
      }
      float4 wa, wb;
      nc_xp_fp4_unpack8(q, wa, wb);
      const uint4 xv = *reinterpret_cast<device const uint4*>(xk + (p << 3));
      acc = fma(dot(nc_bf16x4(xv.xy), wa), nc_e8m0_fp4(sa), acc);
      acc = fma(dot(nc_bf16x4(xv.zw), wb), nc_e8m0_fp4(sb), acc);
      q = nq; sa = nsa; sb = nsb;
    }
  }
  const float v = simd_sum(acc);
  if (lane == 0u) xout[ulong(k_idx) * a.N + n] = bfloat(v);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void nc_xp_w2_rp5_comp(
    device const bfloat* act [[buffer(0)]],
    device const uchar* comp_slab [[buffer(1)]],
    device const CompMeta* metas [[buffer(2)]],
    device const uchar* g_lut_all [[buffer(3)]],
    device const uint* slots [[buffer(4)]],
    device const uint* nslots [[buffer(5)]],
    device bfloat* xout [[buffer(6)]],
    constant XpArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint n0 = (tg.x * 2u + sg) * 2u;
  if (n0 >= a.N) return;
  const bool live1 = (n0 + 1u) < a.N;
  const uint e = slots[3u * tg.y + 0u], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const CompMeta cm = metas[e];
  const uint n_pairs = cm.n_ch4 >> 1, groups = a.K >> 5;
  device const uchar* wp0 = comp_slab + cm.w2p_off + ulong(n0) * cm.w2_row_bytes;
  device const uchar* ws0 = comp_slab + cm.w2s_off + ulong(n0) * groups;
  device const uchar* wp1 = live1 ? (wp0 + cm.w2_row_bytes) : wp0;
  device const uchar* ws1 = live1 ? (ws0 + groups) : ws0;
  device const uchar* glut = g_lut_all + cm.g_lut_off;
  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    const uint rn = min(4u, count - r0);
    device const bfloat* x0 = act + ulong(first + r0) * a.K;
    if (rn == 1u) nc_w2_c4_2r_run<1>(x0, wp0, ws0, wp1, ws1, glut, n_pairs, xout, a.K, a.N, first + r0, n0, live1, lane);
    else if (rn == 2u) nc_w2_c4_2r_run<2>(x0, wp0, ws0, wp1, ws1, glut, n_pairs, xout, a.K, a.N, first + r0, n0, live1, lane);
    else if (rn == 3u) nc_w2_c4_2r_run<3>(x0, wp0, ws0, wp1, ws1, glut, n_pairs, xout, a.K, a.N, first + r0, n0, live1, lane);
    else nc_w2_c4_2r_run<4>(x0, wp0, ws0, wp1, ws1, glut, n_pairs, xout, a.K, a.N, first + r0, n0, live1, lane);
  }
}
