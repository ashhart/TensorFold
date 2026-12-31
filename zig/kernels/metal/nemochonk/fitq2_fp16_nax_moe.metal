// Zero-parity 1-pass FP16 NAX routed MoE kernels for FITQ 2.0 (code 9).
#include "fitq2_exact_bridge_common.h"

#if __METAL_VERSION__ >= 400

inline int nc_fq2_moe_i8(uint w, uint i) {
  int v = int((w >> (i * 8u)) & 0xFFu);
  return (v >= 128) ? (v - 256) : v;
}

template <uint ROWS>
struct NcFq2MoeTile {
  uint hi[ROWS], lo[ROWS], pp[ROWS], fa[ROWS];
};

// Prefetch ROWS 16-K blocks: eight lanes cover one row, four rows per SG.
template <uint ROWS>
inline void nc_fq2_moe_prefetch(thread NcFq2MoeTile<ROWS>& t, const device uint* W, uint n_tiles, uint nt0,
                                uint kt0, uint row0, uint lane_kt) {
  const uint ktg = kt0 + lane_kt;
  #pragma clang loop unroll(full)
  for (uint p = 0u; p < ROWS; ++p) {
    const uint nr = row0 + p * 32u, nt = nt0 + (nr >> 4u), r = nr & 15u;
    const uint w3 = (3u * r + 2u) >> 2u, p3 = (w3 == 0u) ? 11u : (w3 - 1u);
    const uint pp3 = (p3 == 0u) ? 11u : (p3 - 1u), sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
    uint fbv, fc;
    nc_fq2e_ns_load<9u>(W + (ulong(ktg) * n_tiles + nt) * 28ul, r, 0u, w3, p3, pp3, sh3, 0u, false, 0u,
                        t.hi[p], t.lo[p], t.pp[p], t.fa[p], fbv, fc);
  }
}

inline int4 nc_fq2_moe_h2(int4 v) {
  return int4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
}

inline int4 nc_fq2_moe_h4(int4 v) {
  const int4 t = nc_fq2_moe_h2(v);
  return int4(t.x + t.z, t.y + t.w, t.x - t.z, t.y - t.w);
}

inline int4 nc_fq2_moe_h8_step(int4 v, uint lane_kt, uint d) {
  const int4 o = int4(simd_shuffle_xor(v.x, ushort(d)), simd_shuffle_xor(v.y, ushort(d)),
                      simd_shuffle_xor(v.z, ushort(d)), simd_shuffle_xor(v.w, ushort(d)));
  return (lane_kt & d) ? int4(o.x - v.x, o.y - v.y, o.z - v.z, o.w - v.w) :
                         int4(v.x + o.x, v.y + o.y, v.z + o.z, v.w + o.w);
}

inline int4 nc_fq2_moe_sign4(int4 v, uint sw, uint b) {
  return int4(((sw >> b) & 1u) ? -v.x : v.x, ((sw >> (b + 1u)) & 1u) ? -v.y : v.y,
              ((sw >> (b + 2u)) & 1u) ? -v.z : v.z, ((sw >> (b + 3u)) & 1u) ? -v.w : v.w);
}

// Exact integer H_16 (local) then H_8 (8-lane shuffle), sign_in, pack to two uint4.
template <uint ROWS>
inline void nc_fq2_moe_kron_row(const thread NcFq2MoeTile<ROWS>& t, uint p, uint r, uint lane_kt, uint sw,
                                thread uint4& o0, thread uint4& o1) {
  uint u0, u1, u2, u3;
  const uint w3 = (3u * r + 2u) >> 2u, sh3 = 32u * (w3 + 1u) - 24u * (r + 1u);
  nc_fq2e_ns_dec_u<9u>(t.hi[p], t.lo[p], t.pp[p], t.fa[p], 0u, 0u, sh3, false, u0, u1, u2, u3);
  const uint ksub = nc_fq2e_ksub(9u);
  const uint s0 = nc_fq2e_swar_sub(u0, ksub), s1 = nc_fq2e_swar_sub(u1, ksub);
  const uint s2 = nc_fq2e_swar_sub(u2, ksub), s3 = nc_fq2e_swar_sub(u3, ksub);
  int4 r0 = nc_fq2_moe_h4(int4(nc_fq2_moe_i8(s0, 0u), nc_fq2_moe_i8(s0, 1u),
                               nc_fq2_moe_i8(s0, 2u), nc_fq2_moe_i8(s0, 3u)));
  int4 r1 = nc_fq2_moe_h4(int4(nc_fq2_moe_i8(s1, 0u), nc_fq2_moe_i8(s1, 1u),
                               nc_fq2_moe_i8(s1, 2u), nc_fq2_moe_i8(s1, 3u)));
  int4 r2 = nc_fq2_moe_h4(int4(nc_fq2_moe_i8(s2, 0u), nc_fq2_moe_i8(s2, 1u),
                               nc_fq2_moe_i8(s2, 2u), nc_fq2_moe_i8(s2, 3u)));
  int4 r3 = nc_fq2_moe_h4(int4(nc_fq2_moe_i8(s3, 0u), nc_fq2_moe_i8(s3, 1u),
                               nc_fq2_moe_i8(s3, 2u), nc_fq2_moe_i8(s3, 3u)));
  int4 t0 = r0, t1 = r1, t2 = r2, t3 = r3;
  r0 = t0 + t1; r1 = t0 - t1; r2 = t2 + t3; r3 = t2 - t3;
  t0 = r0; t1 = r1; t2 = r2; t3 = r3;
  r0 = t0 + t2; r2 = t0 - t2; r1 = t1 + t3; r3 = t1 - t3;
  r0 = nc_fq2_moe_h8_step(r0, lane_kt, 1u);
  r1 = nc_fq2_moe_h8_step(r1, lane_kt, 1u);
  r2 = nc_fq2_moe_h8_step(r2, lane_kt, 1u);
  r3 = nc_fq2_moe_h8_step(r3, lane_kt, 1u);
  r0 = nc_fq2_moe_h8_step(r0, lane_kt, 2u);
  r1 = nc_fq2_moe_h8_step(r1, lane_kt, 2u);
  r2 = nc_fq2_moe_h8_step(r2, lane_kt, 2u);
  r3 = nc_fq2_moe_h8_step(r3, lane_kt, 2u);
  r0 = nc_fq2_moe_h8_step(r0, lane_kt, 4u);
  r1 = nc_fq2_moe_h8_step(r1, lane_kt, 4u);
  r2 = nc_fq2_moe_h8_step(r2, lane_kt, 4u);
  r3 = nc_fq2_moe_h8_step(r3, lane_kt, 4u);
  r0 = nc_fq2_moe_sign4(r0, sw, 0u); r1 = nc_fq2_moe_sign4(r1, sw, 4u);
  r2 = nc_fq2_moe_sign4(r2, sw, 8u); r3 = nc_fq2_moe_sign4(r3, sw, 12u);
  const uint2 a0 = as_type<uint2>(half4(half(r0.x), half(r0.y), half(r0.z), half(r0.w)));
  const uint2 a1 = as_type<uint2>(half4(half(r1.x), half(r1.y), half(r1.z), half(r1.w)));
  const uint2 a2 = as_type<uint2>(half4(half(r2.x), half(r2.y), half(r2.z), half(r2.w)));
  const uint2 a3 = as_type<uint2>(half4(half(r3.x), half(r3.y), half(r3.z), half(r3.w)));
  o0 = uint4(a0.x, a0.y, a1.x, a1.y);
  o1 = uint4(a2.x, a2.y, a3.x, a3.y);
}

template <uint ROWS>
inline void nc_fq2_moe_decode_store(threadgroup half* smW, const thread NcFq2MoeTile<ROWS>& t,
                                    const device uint* si, uint kt0, uint row0, uint lane_kt) {
  const uint gi = kt0 * 16u + lane_kt * 16u;
  const uint sw = si[gi >> 5u] >> (gi & 31u);
  #pragma clang loop unroll(full)
  for (uint p = 0u; p < ROWS; ++p) {
    uint4 o0, o1;
    nc_fq2_moe_kron_row<ROWS>(t, p, row0 & 15u, lane_kt, sw, o0, o1);
    const uint nr = row0 + p * 32u;
    threadgroup uint4* d = reinterpret_cast<threadgroup uint4*>(smW + nr * 128u + lane_kt * 16u);
    d[0] = o0; d[1] = o1;
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_moe_gather_fp16(const device half* src [[buffer(0)]], const device float* invs [[buffer(1)]],
                            const device uint* rids [[buffer(2)]], device half* dst [[buffer(3)]],
                            device float* dinvs [[buffer(4)]], constant NcFq2eArgs& a [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint b_row = tg.x * 4u + sg;
  if (b_row >= a.m) return;
  const uint s_idx = rids[b_row] / a.top_k;
  const uint k4 = a.k >> 3u;
  const device uint4* sp = reinterpret_cast<const device uint4*>(src + ulong(s_idx) * a.k);
  device uint4* dp = reinterpret_cast<device uint4*>(dst + ulong(b_row) * a.k);
  for (uint c = lane; c < k4; c += 32u) dp[c] = sp[c];
  if (lane == 0u) dinvs[b_row] = invs[s_idx];
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_moe_split_fp16(const device uint* bcnt [[buffer(0)]], device uint* hot_eids [[buffer(1)]],
                           device uint2* hot_tiles [[buffer(2)]], device uint* ind [[buffer(3)]],
                           constant NcFq2eArgs& a [[buffer(4)]], device uint2* all_tiles [[buffer(5)]],
                           device uint2* gu_cold [[buffer(6)]], device uint2* dn_small [[buffer(7)]],
                           uint tid [[thread_index_in_threadgroup]]) {
  if (tid != 0u) return;
  const uint E = a.num_experts, thr = a.pad0, cap = a.grid_y;
  uint nhe = 0u, nht = 0u, nall = 0u, ngc = 0u, nds = 0u;
  for (uint e = 0u; e < E; ++e) {
    const uint c = bcnt[e];
    if (c == 0u) continue;
    if (c > 128u) {
      for (uint ml = 0u; ml < c; ml += 256u) all_tiles[nall++] = uint2(e, ml);
    } else {
      for (uint ml = 0u; ml < c; ml += 128u) dn_small[nds++] = uint2(e, ml);
    }
    if (c >= thr && nhe < cap) {
      const uint hi = nhe;
      hot_eids[nhe++] = e;
      const uint full = (c >> 7u) << 7u;
      for (uint ml = 0u; ml < full; ml += 128u) hot_tiles[nht++] = uint2(hi, ml);
      if (full < c) hot_tiles[nht++] = uint2(hi, full);
    } else {
      for (uint ml = 0u; ml < c; ml += 128u) gu_cold[ngc++] = uint2(e, ml);
    }
  }
  ind[20] = a.n >> 7u; ind[21] = nht; ind[22] = 1u;
  ind[24] = a.pad1 >> 6u; ind[25] = nht; ind[26] = 1u;
  ind[28] = a.n >> 6u; ind[29] = 0u; ind[30] = 1u;
  ind[32] = a.pad1 >> 6u; ind[33] = 0u; ind[34] = 1u;
  ind[36] = a.pad1 >> 6u; ind[37] = nds; ind[38] = 1u;
  ind[40] = a.pad1 >> 6u; ind[41] = 0u; ind[42] = 1u;
  ind[44] = a.k >> 7u; ind[45] = nhe * (a.n >> 6u); ind[46] = 1u;
  ind[48] = a.pad2 >> 7u; ind[49] = nhe * (a.pad1 >> 6u); ind[50] = 1u;
  ind[52] = a.n >> 6u; ind[53] = nht; ind[54] = 1u;
  ind[56] = a.pad1 >> 6u; ind[57] = nht; ind[58] = 1u;
  ind[60] = nhe; ind[61] = nht; ind[62] = 0u; ind[63] = 0u;
  ind[64] = a.pad1 >> 6u; ind[65] = nall; ind[66] = 1u;
  ind[67] = a.n >> 6u; ind[68] = ngc; ind[69] = 1u;
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_moe_prep_fp16(const device uchar* w0 [[buffer(0)]], const device uchar* w1 [[buffer(1)]],
                          const device uchar* s_slab [[buffer(2)]], const device NcFq2eDesc* descs [[buffer(3)]],
                          const device uint* hot_eids [[buffer(4)]], device half* Wh [[buffer(5)]],
                          const device uint* shared_si [[buffer(6)]], constant NcFq2eArgs& a [[buffer(7)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n64 = a.n >> 6u;
  const uint hi = tg.y / n64, n0 = (tg.y - hi * n64) << 6u;
  const uint e = hot_eids[hi];
  const NcFq2eDesc d = descs[e];
  const device uint* si = ((a.flags & 2u) != 0u) ?
      reinterpret_cast<const device uint*>(s_slab + d.sin_off) : shared_si;
  const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
  const uint lane_kt = lane & 7u, row0 = sg * 4u + (lane >> 3u);
  NcFq2MoeTile<2u> t;
  nc_fq2_moe_prefetch<2u>(t, W, a.n >> 4u, n0 >> 4u, tg.x * 8u, row0, lane_kt);
  const uint gi = tg.x * 128u + lane_kt * 16u;
  const uint sw = si[gi >> 5u] >> (gi & 31u);
  const ulong kb = ulong(tg.x) * 128ul;
  #pragma clang loop unroll(full)
  for (uint p = 0u; p < 2u; ++p) {
    uint4 o0, o1;
    nc_fq2_moe_kron_row<2u>(t, p, row0 & 15u, lane_kt, sw, o0, o1);
    const uint nr = row0 + p * 32u;
    const ulong dst = (ulong(hi) * a.n + n0 + nr) * a.k + kb + lane_kt * 16u;
    device uint4* dp = reinterpret_cast<device uint4*>(Wh + dst);
    dp[0] = o0; dp[1] = o1;
  }
}

template <uint BM, uint BN, uint NSG>
inline void nc_fq2_moe_hot_nax_impl(const device half* X, const device half* W, const device uchar* s_slab,
                                    const device NcFq2eDesc* descs, const device uint* hot_eids,
                                    const device uint2* tiles, const device uint* boff, const device uint* bcnt,
                                    const device uint* rids, const device float* invs, device float* Y,
                                    constant NcFq2eArgs& a, uint2 tg, uint2 tgs) {
  const uint2 st = nc_fq2e_swizzle_2d(tg, tgs, 1u);
  const uint n0 = st.x * BN;
  if (n0 >= a.n) return;
  const uint2 tl = tiles[st.y];
  const uint hi = tl.x, e = hot_eids[hi], ml = tl.y;
  const uint b_row0 = boff[e] + ml, m_lim = min(BM, bcnt[e] - ml);
  const uint n_rem = min(BN, a.n - n0);
  const device half* We = W + ulong(hi) * a.pad0;
  constexpr auto desc = matmul2d_descriptor(BM, BN, 64, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tx = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(X + ulong(b_row0) * a.k), dextents<int32_t, 2>(int32_t(a.k), int32_t(m_lim)));
  auto tw = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(We + ulong(n0) * a.k), dextents<int32_t, 2>(int32_t(a.k), int32_t(n_rem)));
  auto c = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
  for (uint k0 = 0u; k0 < a.k; k0 += 64u) {
    auto as = tx.slice(int(k0), 0), bs = tw.slice(int(k0), 0);
    op.run(as, bs, c);
  }
  const device float* S = reinterpret_cast<const device float*>(s_slab + descs[e].s_off);
  const float unit = as_type<float>(TF_FQ2_SPECS[a.code].unit_bits);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    if (!c.is_valid_element(i)) continue;
    const auto idx = c.get_multidimensional_index(i);
    const uint r = uint(idx[1]), col = n0 + uint(idx[0]);
    if (r >= m_lim || col >= a.n) continue;
    const uint pair = rids[b_row0 + r];
    Y[ulong(pair) * a.n + col] = c[i] * S[col] * unit * invs[b_row0 + r];
  }
}

#define NC_MOE_HOT(NAME, BM, BN, NSG) \
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] \
void NAME(const device half* X [[buffer(0)]], const device half* W [[buffer(1)]], \
          const device uchar* s_slab [[buffer(2)]], const device NcFq2eDesc* descs [[buffer(3)]], \
          const device uint* hot_eids [[buffer(4)]], const device uint2* tiles [[buffer(5)]], \
          const device uint* boff [[buffer(6)]], const device uint* bcnt [[buffer(7)]], \
          const device uint* rids [[buffer(8)]], const device float* invs [[buffer(9)]], \
          device float* Y [[buffer(10)]], constant NcFq2eArgs& a [[buffer(11)]], \
          uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) { \
  nc_fq2_moe_hot_nax_impl<BM, BN, NSG>(X, W, s_slab, descs, hot_eids, tiles, boff, bcnt, rids, invs, Y, a, tg, tgs); \
}
NC_MOE_HOT(nc_fq2_moe_hot_128x128, 128u, 128u, 8u)

template <uint BM, uint BN, uint NSG, bool DOUBLE>
inline void nc_fq2_moe_otf_nax_impl(const device half* X, const device uchar* w0, const device uchar* w1,
                                    const device uchar* s_slab, const device NcFq2eDesc* descs,
                                    const device uint* hot_eids, const device uint2* tiles,
                                    const device uint* boff, const device uint* bcnt, const device uint* rids,
                                    const device uint* shared_si, const device float* invs, device float* Y,
                                    constant NcFq2eArgs& a, uint2 tg, uint2 tgs, uint tid, uint sg, uint lane,
                                    threadgroup half* smW) {
  const uint2 st = nc_fq2e_swizzle_2d(tg, tgs, 8u);
  const uint n0 = st.x * BN;
  if (n0 >= a.n) return;
  const uint2 tl = tiles[st.y];
  const uint e = ((a.flags & 1u) != 0u) ? hot_eids[tl.x] : tl.x;
  const uint ml = tl.y, b_row0 = boff[e] + ml, m_lim = min(BM, bcnt[e] - ml);
  const NcFq2eDesc d = descs[e];
  const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
  const device uint* si = ((a.flags & 2u) != 0u) ?
      reinterpret_cast<const device uint*>(s_slab + d.sin_off) : shared_si;
  const float unit = as_type<float>(TF_FQ2_SPECS[a.code].unit_bits);
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  constexpr auto desc = matmul2d_descriptor(BM, BN, 64, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tx = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(X + ulong(b_row0) * a.k), dextents<int32_t, 2>(int32_t(a.k), int32_t(m_lim)));
  auto tw0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smW, dextents<int32_t, 2>(128, BN));
  auto tw1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
      smW + (DOUBLE ? 8192u : 0u), dextents<int32_t, 2>(128, BN));
  auto tB0_0 = tw0.slice(0, 0), tB1_0 = tw0.slice(64, 0);
  auto tB0_1 = tw1.slice(0, 0), tB1_1 = tw1.slice(64, 0);
  auto c = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tB0_0), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
  const uint n_blk = a.k >> 7u;
  const uint lane_kt = lane & 7u, row0 = sg * 4u + (lane >> 3u);
  constexpr uint ROWS = BN / 32u;
  NcFq2MoeTile<ROWS> t;
  nc_fq2_moe_prefetch<ROWS>(t, W, a.n >> 4u, n0 >> 4u, 0u, row0, lane_kt);
  nc_fq2_moe_decode_store<ROWS>(smW, t, si, 0u, row0, lane_kt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint kb = 0u; kb < n_blk; ++kb) {
    const bool has = (kb + 1u) < n_blk;
    if (has) nc_fq2_moe_prefetch<ROWS>(t, W, a.n >> 4u, n0 >> 4u, (kb + 1u) * 8u, row0, lane_kt);
    auto a0 = tx.slice(int(kb * 128u), 0);
    auto a1 = tx.slice(int(kb * 128u + 64u), 0);
    if (DOUBLE && (kb & 1u) != 0u) { op.run(a0, tB0_1, c); op.run(a1, tB1_1, c); }
    else { op.run(a0, tB0_0, c); op.run(a1, tB1_0, c); }
    if (has) {
      if (!DOUBLE) threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint nxt = DOUBLE ? ((kb + 1u) & 1u) : 0u;
      nc_fq2_moe_decode_store<ROWS>(smW + nxt * 8192u, t, si, (kb + 1u) * 8u, row0, lane_kt);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    if (!c.is_valid_element(i)) continue;
    const auto idx = c.get_multidimensional_index(i);
    const uint r = uint(idx[1]), col = n0 + uint(idx[0]);
    if (r >= m_lim || col >= a.n) continue;
    const uint pair = rids[b_row0 + r];
    Y[ulong(pair) * a.n + col] = c[i] * S[col] * unit * invs[b_row0 + r];
  }
}

#define NC_MOE_OTF(NAME, BM, BN, NSG, DOUBLE, SM) \
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] \
void NAME(const device half* X [[buffer(0)]], const device uchar* w0 [[buffer(1)]], \
          const device uchar* w1 [[buffer(2)]], const device uchar* s_slab [[buffer(3)]], \
          const device NcFq2eDesc* descs [[buffer(4)]], const device uint* hot_eids [[buffer(5)]], \
          const device uint2* tiles [[buffer(6)]], const device uint* boff [[buffer(7)]], \
          const device uint* bcnt [[buffer(8)]], const device uint* rids [[buffer(9)]], \
          const device uint* shared_si [[buffer(10)]], const device float* invs [[buffer(11)]], \
          device float* Y [[buffer(12)]], constant NcFq2eArgs& a [[buffer(13)]], \
          uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]], \
          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
          uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup half smW[SM]; \
  nc_fq2_moe_otf_nax_impl<BM, BN, NSG, DOUBLE>(X, w0, w1, s_slab, descs, hot_eids, tiles, boff, bcnt, rids, shared_si, invs, Y, a, tg, tgs, tid, sg, lane, smW); \
}
NC_MOE_OTF(nc_fq2_moe_otf_128, 128u, 64u, 8u, true, 16384u)

template <uint BN, uint NSG, bool DOUBLE>
inline void nc_fq2_moe_otf_dn256_impl(const device half* X, const device uchar* w0, const device uchar* w1,
                                      const device uchar* s_slab, const device NcFq2eDesc* descs,
                                      const device uint2* tiles, const device uint* boff, const device uint* bcnt,
                                      const device uint* rids, const device float* invs, device float* Y,
                                      constant NcFq2eArgs& a, uint2 tg, uint2 tgs, uint tid, uint sg, uint lane,
                                      threadgroup half* smW) {
  const uint2 st = nc_fq2e_swizzle_2d(tg, tgs, 8u);
  const uint n0 = st.x * BN;
  if (n0 >= a.n) return;
  const uint2 tl = tiles[st.y];
  const uint e = tl.x, ml = tl.y;
  const uint b_row0 = boff[e] + ml;
  const uint m_lim = min(256u, bcnt[e] - ml);
  const uint m0 = min(128u, m_lim), m1 = (m_lim > 128u) ? (m_lim - 128u) : 0u;
  const NcFq2eDesc d = descs[e];
  const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
  const device uint* si = reinterpret_cast<const device uint*>(s_slab + d.sin_off);
  const float unit = as_type<float>(TF_FQ2_SPECS[a.code].unit_bits);
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  constexpr auto desc = matmul2d_descriptor(128, BN, 64, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tx0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(X + ulong(b_row0) * a.k), dextents<int32_t, 2>(int32_t(a.k), int32_t(m0)));
  const uint m1e = (m1 > 0u) ? m1 : 1u;
  const ulong row1 = (m1 > 0u) ? ulong(b_row0) + 128ul : ulong(b_row0);
  auto tx1 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(X + row1 * a.k), dextents<int32_t, 2>(int32_t(a.k), int32_t(m1e)));
  auto tw0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smW, dextents<int32_t, 2>(128, BN));
  auto tw1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
      smW + (DOUBLE ? 8192u : 0u), dextents<int32_t, 2>(128, BN));
  auto tB0_0 = tw0.slice(0, 0), tB1_0 = tw0.slice(64, 0);
  auto tB0_1 = tw1.slice(0, 0), tB1_1 = tw1.slice(64, 0);
  auto c0 = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tB0_0), float>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(tx1), decltype(tB0_0), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c1.get_capacity(); ++i) c1[i] = 0.0f;
  const uint n_blk = a.k >> 7u;
  const uint lane_kt = lane & 7u, row0 = sg * 4u + (lane >> 3u);
  constexpr uint ROWS = BN / 32u;
  NcFq2MoeTile<ROWS> t;
  nc_fq2_moe_prefetch<ROWS>(t, W, a.n >> 4u, n0 >> 4u, 0u, row0, lane_kt);
  nc_fq2_moe_decode_store<ROWS>(smW, t, si, 0u, row0, lane_kt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint kb = 0u; kb < n_blk; ++kb) {
    const bool has = (kb + 1u) < n_blk;
    if (has) nc_fq2_moe_prefetch<ROWS>(t, W, a.n >> 4u, n0 >> 4u, (kb + 1u) * 8u, row0, lane_kt);
    auto a0 = tx0.slice(int(kb * 128u), 0);
    auto a1 = tx0.slice(int(kb * 128u + 64u), 0);
    auto b0 = tx1.slice(int(kb * 128u), 0);
    auto b1 = tx1.slice(int(kb * 128u + 64u), 0);
    const bool use1 = DOUBLE && (kb & 1u) != 0u;
    if (use1) {
      op.run(a0, tB0_1, c0); op.run(a1, tB1_1, c0);
      if (m1 > 0u) { op.run(b0, tB0_1, c1); op.run(b1, tB1_1, c1); }
    } else {
      op.run(a0, tB0_0, c0); op.run(a1, tB1_0, c0);
      if (m1 > 0u) { op.run(b0, tB0_0, c1); op.run(b1, tB1_0, c1); }
    }
    if (has) {
      if (!DOUBLE) threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint nxt = DOUBLE ? ((kb + 1u) & 1u) : 0u;
      nc_fq2_moe_decode_store<ROWS>(smW + nxt * 8192u, t, si, (kb + 1u) * 8u, row0, lane_kt);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < c0.get_capacity(); ++i) {
    if (!c0.is_valid_element(i)) continue;
    const auto idx = c0.get_multidimensional_index(i);
    const uint r = uint(idx[1]), col = n0 + uint(idx[0]);
    if (r >= m0 || col >= a.n) continue;
    const uint pair = rids[b_row0 + r];
    Y[ulong(pair) * a.n + col] = c0[i] * S[col] * unit * invs[b_row0 + r];
  }
  if (m1 > 0u) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c1.get_capacity(); ++i) {
      if (!c1.is_valid_element(i)) continue;
      const auto idx = c1.get_multidimensional_index(i);
      const uint r = uint(idx[1]), col = n0 + uint(idx[0]);
      if (r >= m1 || col >= a.n) continue;
      const uint br = b_row0 + 128u + r;
      const uint pair = rids[br];
      Y[ulong(pair) * a.n + col] = c1[i] * S[col] * unit * invs[br];
    }
  }
}

#define NC_MOE_DN(NAME, BN, DOUBLE, SM) \
[[kernel, max_total_threads_per_threadgroup(256)]] \
void NAME(const device half* X [[buffer(0)]], const device uchar* w0 [[buffer(1)]], \
          const device uchar* w1 [[buffer(2)]], const device uchar* s_slab [[buffer(3)]], \
          const device NcFq2eDesc* descs [[buffer(4)]], const device uint* hot_eids [[buffer(5)]], \
          const device uint2* tiles [[buffer(6)]], const device uint* boff [[buffer(7)]], \
          const device uint* bcnt [[buffer(8)]], const device uint* rids [[buffer(9)]], \
          const device uint* shared_si [[buffer(10)]], const device float* invs [[buffer(11)]], \
          device float* Y [[buffer(12)]], constant NcFq2eArgs& a [[buffer(13)]], \
          uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]], \
          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
          uint lane [[thread_index_in_simdgroup]]) { \
  (void)hot_eids; (void)shared_si; \
  threadgroup half smW[SM]; \
  nc_fq2_moe_otf_dn256_impl<BN, 8u, DOUBLE>(X, w0, w1, s_slab, descs, tiles, boff, bcnt, rids, invs, Y, a, tg, tgs, tid, sg, lane, smW); \
}
NC_MOE_DN(nc_fq2_moe_otf_dn256, 64u, true, 16384u)

inline bool nc_fq2_moe_exp_of(float v, thread int& e) {
  const uint u = as_type<uint>(v) & 0x7FFFFFFFu;
  if (u >= 0x7F800000u) return false;
  if (u == 0u) return true;
  e = int((u >> 23u) & 0xFFu) - 127;
  return true;
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2_moe_gu_to_dn_fp16(const device float* gu [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
                              const device NcFq2eDesc* gu_descs [[buffer(2)]], const device uint* tids [[buffer(3)]],
                              const device uint* rids [[buffer(4)]], device half* xdn [[buffer(5)]],
                              device float* invs [[buffer(6)]], constant NcFq2eArgs& a [[buffer(7)]],
                              uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat smX[7168];
  threadgroup int emax_sg[4];
  threadgroup uint nf_sg[4];
  threadgroup int s_shared = 0;
  if (row >= a.m) return;
  const uint pair = rids[row], eid = tids[pair];
  const device uint* gu_so = reinterpret_cast<const device uint*>(s_slab + gu_descs[eid].sout_off);
  const uint nblk = a.k >> 7u;
  int lmax = -1000000;
  uint lnf = 0u;
  for (uint kb = sg; kb < nblk; kb += 4u) {
    const uint base = kb << 7u;
    const ulong srow = ulong(pair) * a.k + base;
    float v[4] = {gu[srow + lane], gu[srow + lane + 32u], gu[srow + lane + 64u], gu[srow + lane + 96u]};
    for (uint d = 1u; d < 32u; d <<= 1u) {
      for (uint q = 0u; q < 4u; ++q) {
        const float peer = simd_shuffle_xor(v[q], ushort(d));
        v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
      }
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    const float o[4] = {(a0 + a2) * 0.0078125f, (a1 + a3) * 0.0078125f,
                        (a0 - a2) * 0.0078125f, (a1 - a3) * 0.0078125f};
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      float val = o[q];
      if (((gu_so[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
      const bfloat bf = bfloat(nc_clamped_relu2(float(bfloat(val)), a.clamp_scale));
      smX[c] = bf;
      int e;
      if (!nc_fq2_moe_exp_of(float(bf), e)) lnf = 1u;
      else if (e > lmax) lmax = e;
    }
  }
  const int sgmax = simd_max(lmax);
  const uint sgnf = simd_or(lnf);
  if (lane == 0u) { emax_sg[sg] = sgmax; nf_sg[sg] = sgnf; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    int mx = -1000000;
    uint nf = 0u;
    for (uint i = 0u; i < 4u; ++i) { mx = max(mx, emax_sg[i]); nf |= nf_sg[i]; }
    int s = (nf != 0u || mx <= -1000000) ? 0 : (14 - mx);
    s = clamp(s, -120, 120);
    s_shared = s;
    invs[row] = ldexp(1.0f, -s);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int s = s_shared;
  const float sc = ldexp(1.0f, s);
  device half* xd = xdn + ulong(row) * a.k;
  for (uint c = tid * 4u; c < a.k; c += 512u) {
    const bfloat4 bv = reinterpret_cast<const threadgroup bfloat4*>(smX + c)[0];
    const half4 h = half4(half(float(bv.x) * sc), half(float(bv.y) * sc),
                          half(float(bv.z) * sc), half(float(bv.w) * sc));
    reinterpret_cast<device uint2*>(xd + c)[0] = as_type<uint2>(h);
  }
}

#endif
