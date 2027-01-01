// Fast M<=4 row-global exact-rounded int64 split-K reducers for FITQ 2.0 decode.
#include "fitq2_exact_bridge_dec_common.h"

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_dense_reduce_sk_rot128_inline(
    const device long* P [[buffer(0)]], const device float* S [[buffer(1)]],
    const device uint* so [[buffer(2)]], const device NcFq2eMeta* meta [[buffer(3)]],
    device uchar* dst [[buffer(4)]], constant NcFq2eArgs& a [[buffer(5)]],
    const device uint* W [[buffer(6)]], const device float* X_fb [[buffer(7)]],
    const device NcFq2ePeel* plist [[buffer(8)]], const device uint2* pmeta [[buffer(9)]],
    const device int* Xi [[buffer(10)]],
    uint ltid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)Xi;
  threadgroup float sm[128];
  const uint blk = tg.x, m = tg.y;
  if (blk >= (a.n >> 7u) || m >= a.m) return;
  const uint nblk = a.k >> 7u, sk = min(max(1u, a.split_k), max(1u, nblk));
  const NcFq2eMeta rm = meta[m];
  const uint col = (blk << 7u) + ltid;
  float y_val;
  if (rm.fb != 0u) y_val = nc_fq2e_dense_kulisch_one(X_fb, W, S[col], m, col, a);
  else {
    const long acc = nc_fq2e_sum_sk_i64(P, ulong(m) * sk * a.n + col, a.n, sk);
    if (rm.pad != 0u) {
      const int cf = TF_FQ2_SPECS[a.code].centre256 >> 8;
      const long hc = long((TF_FQ2_SPECS[a.code].centre256 >> 7) & 1);
      const long tx2 = 2l * (acc - long(cf) * rm.sum_x) - (hc != 0l ? rm.sum_x : 0l);
      y_val = nc_fq2e_dense_peel_one(W, S[col], tx2, rm, pmeta[m], plist, col, a);
    } else y_val = nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, a.code, S[col]);
  }
  sm[ltid] = y_val;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint base = sg << 5u;
  float v[4] = {sm[lane], sm[lane + 32u], sm[lane + 64u], sm[lane + 96u]};
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float fw = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  float val = fw * 0.0078125f;
  const uint oc = (blk << 7u) + base + lane;
  if (a.has_so != 0u && ((so[oc >> 5u] >> (oc & 31u)) & 1u) != 0u) val = -val;
  const ulong di = ulong(m) * a.dst_stride + a.col_off + oc;
  if (a.out_f32 != 0u) reinterpret_cast<device float*>(dst)[di] = val;
  else reinterpret_cast<device bfloat*>(dst)[di] = bfloat(val);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_dense_reduce_sk_inline(
    const device long* P [[buffer(0)]], const device float* S [[buffer(1)]],
    const device uint* so [[buffer(2)]], const device NcFq2eMeta* meta [[buffer(3)]],
    device uchar* Y [[buffer(4)]], constant NcFq2eArgs& a [[buffer(5)]],
    const device uint* W [[buffer(6)]], const device float* X_fb [[buffer(7)]],
    const device NcFq2ePeel* plist [[buffer(8)]], const device uint2* pmeta [[buffer(9)]],
    const device int* Xi [[buffer(10)]],
    uint tid [[thread_position_in_grid]]) {
  (void)Xi;
  const uint total = a.m * a.n;
  if (tid >= total) return;
  const uint m = tid / a.n, col = tid % a.n;
  const uint nblk = a.k >> 7u, sk = min(max(1u, a.split_k), max(1u, nblk));
  const NcFq2eMeta rm = meta[m];
  float y_val;
  if (rm.fb != 0u) y_val = nc_fq2e_dense_kulisch_one(X_fb, W, S[col], m, col, a);
  else {
    const long acc = nc_fq2e_sum_sk_i64(P, ulong(m) * sk * a.n + col, a.n, sk);
    if (rm.pad != 0u) {
      const int cf = TF_FQ2_SPECS[a.code].centre256 >> 8;
      const long hc = long((TF_FQ2_SPECS[a.code].centre256 >> 7) & 1);
      const long tx2 = 2l * (acc - long(cf) * rm.sum_x) - (hc != 0l ? rm.sum_x : 0l);
      y_val = nc_fq2e_dense_peel_one(W, S[col], tx2, rm, pmeta[m], plist, col, a);
    } else y_val = nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, a.code, S[col]);
  }
  const ulong di = ulong(m) * a.dst_stride + a.col_off + col;
  nc_fq2e_store_out(Y, di, y_val, so, col, a.has_so, a.out_f32, a.flags);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_reduce_sk_rot128_inline(
    const device long* P [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
    const device NcFq2eDesc* descs [[buffer(2)]], const device uint* tids [[buffer(3)]],
    const device NcFq2eMeta* meta [[buffer(4)]], device bfloat* dst [[buffer(5)]],
    constant NcFq2eArgs& a [[buffer(6)]],
    const device uchar* w0 [[buffer(7)]], const device uchar* w1 [[buffer(8)]],
    const device float* X_fb [[buffer(9)]], const device NcFq2ePeel* plist [[buffer(10)]],
    const device uint2* pmeta [[buffer(11)]], const device int* Xi [[buffer(12)]],
    uint ltid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)Xi;
  threadgroup float sm[128];
  const uint blk = tg.x, pair = tg.y;
  if (blk >= (a.n >> 7u) || pair >= a.m) return;
  const uint x_row = ((a.flags & 8u) != 0u) ? (pair / a.top_k) : pair;
  const uint nblk = a.k >> 7u, sk = min(max(1u, a.split_k), max(1u, nblk));
  const NcFq2eMeta rm = meta[x_row];
  const uint col = (blk << 7u) + ltid;
  const NcFq2eDesc d = descs[tids[pair]];
  const device float* S = reinterpret_cast<const device float*>(s_slab + d.s_off);
  const device uint* so = reinterpret_cast<const device uint*>(s_slab + d.sout_off);
  const device uint* W = reinterpret_cast<const device uint*>((d.slab_idx == 0u ? w0 : w1) + d.w_off);
  float y_val;
  if (rm.fb != 0u) y_val = nc_fq2e_moe_kulisch_one(X_fb, W, S[col], x_row, col, a);
  else {
    const long acc = nc_fq2e_sum_sk_i64(P, ulong(pair) * sk * a.n + col, a.n, sk);
    if (rm.pad != 0u) {
      const long tx2 = 2l * (acc - 21l * rm.sum_x);
      y_val = nc_fq2e_moe_peel_one(W, S[col], tx2, rm, pmeta[x_row], plist, col, a);
    } else y_val = nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, 9u, S[col]);
  }
  sm[ltid] = y_val;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint base = sg << 5u;
  float v[4] = {sm[lane], sm[lane + 32u], sm[lane + 64u], sm[lane + 96u]};
  for (uint d0 = 1u; d0 < 32u; d0 <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d0));
      v[q] = (lane & d0) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float fw = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  float val = fw * 0.0078125f;
  const uint oc = (blk << 7u) + base + lane;
  if (((so[oc >> 5u] >> (oc & 31u)) & 1u) != 0u) val = -val;
  dst[ulong(pair) * a.dst_stride + a.col_off + oc] = bfloat(val);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_fq2e_moe_gu_reduce_rot128_cr2_inline(
    const device long* P [[buffer(0)]], const device uchar* s_slab [[buffer(1)]],
    const device NcFq2eDesc* gu_descs [[buffer(2)]], const device NcFq2eDesc* dn_descs [[buffer(3)]],
    const device uint* tids [[buffer(4)]], const device NcFq2eMeta* meta [[buffer(5)]],
    device bfloat* dst [[buffer(6)]], constant NcFq2eArgs& a [[buffer(7)]],
    const device uchar* w0 [[buffer(8)]], const device uchar* w1 [[buffer(9)]],
    const device float* X_fb [[buffer(10)]], const device NcFq2ePeel* plist [[buffer(11)]],
    const device uint2* pmeta [[buffer(12)]], const device int* Xi [[buffer(13)]],
    uint ltid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)Xi;
  threadgroup float sm[128];
  const uint blk = tg.x, pair = tg.y;
  if (blk >= (a.n >> 7u) || pair >= a.m) return;
  const uint x_row = pair / a.top_k;
  const uint nblk = a.k >> 7u, sk = min(max(1u, a.split_k), max(1u, nblk));
  const NcFq2eMeta rm = meta[x_row];
  const uint col = (blk << 7u) + ltid;
  const uint eid = tids[pair];
  const NcFq2eDesc gd = gu_descs[eid];
  const NcFq2eDesc dd = dn_descs[eid];
  const device float* S = reinterpret_cast<const device float*>(s_slab + gd.s_off);
  const device uint* gu_so = reinterpret_cast<const device uint*>(s_slab + gd.sout_off);
  const device uint* dn_si = reinterpret_cast<const device uint*>(s_slab + dd.sin_off);
  const device uint* W = reinterpret_cast<const device uint*>((gd.slab_idx == 0u ? w0 : w1) + gd.w_off);
  float y_val;
  if (rm.fb != 0u) y_val = nc_fq2e_moe_kulisch_one(X_fb, W, S[col], x_row, col, a);
  else {
    const long acc = nc_fq2e_sum_sk_i64(P, ulong(pair) * sk * a.n + col, a.n, sk);
    if (rm.pad != 0u) {
      const long tx2 = 2l * (acc - 21l * rm.sum_x);
      y_val = nc_fq2e_moe_peel_one(W, S[col], tx2, rm, pmeta[x_row], plist, col, a);
    } else y_val = nc_fq2e_round_i64(acc, rm.sum_x, rm.e_cut, 9u, S[col]);
  }
  sm[ltid] = y_val;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint base = sg << 5u;
  float v[4] = {sm[lane], sm[lane + 32u], sm[lane + 64u], sm[lane + 96u]};
  for (uint d0 = 1u; d0 < 32u; d0 <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d0));
      v[q] = (lane & d0) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float fw = (sg == 0u) ? (a0 + a2) : (sg == 1u) ? (a1 + a3) : (sg == 2u) ? (a0 - a2) : (a1 - a3);
  float val = fw * 0.0078125f;
  const uint oc = (blk << 7u) + base + lane;
  if (((gu_so[oc >> 5u] >> (oc & 31u)) & 1u) != 0u) val = -val;
  val = float(bfloat(val));
  val = float(bfloat(nc_clamped_relu2(val, a.clamp_scale)));
  if (((dn_si[oc >> 5u] >> (oc & 31u)) & 1u) != 0u) val = -val;
  dst[ulong(pair) * a.dst_stride + a.col_off + oc] = bfloat(val);
}

// 1024-thr decode write/read + RMSNorm; per-chunk dots keep nc_wide_write_read_fast's order bit-exact.
[[kernel, max_total_threads_per_threadgroup(1024)]]
void nc_fq2e_wide_write_read_fast_dec(
    device bfloat* streams [[buffer(0)]], const device bfloat* update [[buffer(1)]],
    const device bfloat* extra_update [[buffer(2)]], const device bfloat* norm_w1 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]], const device bfloat* norm_w2 [[buffer(5)]],
    device bfloat* out2 [[buffer(6)]], device uchar* out1_aux [[buffer(7)]],
    device uchar* out2_aux [[buffer(8)]], constant NcFq2eWideFastArgs& a [[buffer(9)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float cd1[1024], cd2[1024];
  threadgroup float part1[8], part2[8];
  if (r >= a.rows) return;
  const bool has_extra = (a.flags & 1u) != 0u;
  const bool has_read2 = (a.flags & 2u) != 0u;
  const uint D = a.D, D8 = D >> 3;
  device uint4* base = reinterpret_cast<device uint4*>(streams + ulong(r) * 3u * D);
  const device uint4* upd = reinterpret_cast<const device uint4*>(update + ulong(r) * D);
  const device uint4* ext = reinterpret_cast<const device uint4*>(extra_update + ulong(r) * D);
  float4 m1a, m1b, m2a, m2b;
  if (t < D8) {
    const uint4 uv = upd[t];
    float4 ua = nc_bf16x4(uv.xy), ub = nc_bf16x4(uv.zw);
    if (has_extra) {
      const uint4 ev = ext[t];
      ua = nc_fq2e_wf_round_bf4(ua + nc_bf16x4(ev.xy));
      ub = nc_fq2e_wf_round_bf4(ub + nc_bf16x4(ev.zw));
    }
    const uint4 b0 = base[0u * D8 + t], b1 = base[1u * D8 + t], b2 = base[2u * D8 + t];
    const float4 s0a = nc_fq2e_wf_round_bf4(fma(ua, float4(a.ww[0]), nc_bf16x4(b0.xy) * a.rt[0]));
    const float4 s0b = nc_fq2e_wf_round_bf4(fma(ub, float4(a.ww[0]), nc_bf16x4(b0.zw) * a.rt[0]));
    const float4 s1a = nc_fq2e_wf_round_bf4(fma(ua, float4(a.ww[1]), nc_bf16x4(b1.xy) * a.rt[1]));
    const float4 s1b = nc_fq2e_wf_round_bf4(fma(ub, float4(a.ww[1]), nc_bf16x4(b1.zw) * a.rt[1]));
    const float4 s2a = nc_fq2e_wf_round_bf4(fma(ua, float4(a.ww[2]), nc_bf16x4(b2.xy) * a.rt[2]));
    const float4 s2b = nc_fq2e_wf_round_bf4(fma(ub, float4(a.ww[2]), nc_bf16x4(b2.zw) * a.rt[2]));
    base[0u * D8 + t] = uint4(nc_fq2e_wf_pack_bf4(s0a), nc_fq2e_wf_pack_bf4(s0b));
    base[1u * D8 + t] = uint4(nc_fq2e_wf_pack_bf4(s1a), nc_fq2e_wf_pack_bf4(s1b));
    base[2u * D8 + t] = uint4(nc_fq2e_wf_pack_bf4(s2a), nc_fq2e_wf_pack_bf4(s2b));
    m1a = nc_fq2e_wf_round_bf4(fma(float4(a.f1[2]), s2a, fma(float4(a.f1[1]), s1a, float4(a.f1[0]) * s0a)));
    m1b = nc_fq2e_wf_round_bf4(fma(float4(a.f1[2]), s2b, fma(float4(a.f1[1]), s1b, float4(a.f1[0]) * s0b)));
    cd1[t] = dot(m1a, m1a) + dot(m1b, m1b);
    if (has_read2) {
      m2a = nc_fq2e_wf_round_bf4(fma(float4(a.f2[2]), s2a, fma(float4(a.f2[1]), s1a, float4(a.f2[0]) * s0a)));
      m2b = nc_fq2e_wf_round_bf4(fma(float4(a.f2[2]), s2b, fma(float4(a.f2[1]), s1b, float4(a.f2[0]) * s0b)));
      cd2[t] = dot(m2a, m2a) + dot(m2b, m2b);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float ss1 = 0.0f, ss2 = 0.0f;
    for (uint d8 = t; d8 < D8; d8 += 256u) {
      ss1 += cd1[d8];
      if (has_read2) ss2 += cd2[d8];
    }
    ss1 = simd_sum(ss1);
    if (has_read2) ss2 = simd_sum(ss2);
    if (lane == 0u) { part1[sg] = ss1; if (has_read2) part2[sg] = ss2; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot1 = (part1[0] + part1[1] + part1[2] + part1[3]) + (part1[4] + part1[5] + part1[6] + part1[7]);
  const float tot2 = has_read2 ? ((part2[0] + part2[1] + part2[2] + part2[3]) + (part2[4] + part2[5] + part2[6] + part2[7])) : 0.0f;
  const float rstd1 = rsqrt(tot1 / float(D) + a.eps);
  const float rstd2 = has_read2 ? rsqrt(tot2 / float(D) + a.eps) : 0.0f;
  if (t < D8) {
    device uint4* o1 = reinterpret_cast<device uint4*>(out1 + ulong(r) * D);
    device uint4* o2 = reinterpret_cast<device uint4*>(out2 + ulong(r) * D);
    device uint4* o1_wv = reinterpret_cast<device uint4*>(out1_aux);
    device float4* o1_f32 = reinterpret_cast<device float4*>(out1_aux) + ulong(r) * (D >> 2);
    device uint4* o2_wv = reinterpret_cast<device uint4*>(out2_aux);
    device float4* o2_f32 = reinterpret_cast<device float4*>(out2_aux) + ulong(r) * (D >> 2);
    const uint4 p1 = uint4(nc_fq2e_wf_pack_bf4(m1a * rstd1 * nc_load_bf16x4(norm_w1 + t * 8u)),
                           nc_fq2e_wf_pack_bf4(m1b * rstd1 * nc_load_bf16x4(norm_w1 + t * 8u + 4u)));
    o1[t] = p1;
    if ((a.flags & 4u) != 0u) {
      o1_wv[((t >> 5) * a.rows + r) * 32u + (t & 31u)] = p1;
    } else if ((a.flags & 8u) != 0u) {
      o1_f32[t * 2u + 0u] = nc_bf16x4(p1.xy);
      o1_f32[t * 2u + 1u] = nc_bf16x4(p1.zw);
    }
    if (has_read2) {
      const uint4 p2 = uint4(nc_fq2e_wf_pack_bf4(m2a * rstd2 * nc_load_bf16x4(norm_w2 + t * 8u)),
                             nc_fq2e_wf_pack_bf4(m2b * rstd2 * nc_load_bf16x4(norm_w2 + t * 8u + 4u)));
      o2[t] = p2;
      if ((a.flags & 16u) != 0u) {
        o2_wv[((t >> 5) * a.rows + r) * 32u + (t & 31u)] = p2;
      } else if ((a.flags & 32u) != 0u) {
        o2_f32[t * 2u + 0u] = nc_bf16x4(p2.xy);
        o2_f32[t * 2u + 1u] = nc_bf16x4(p2.zw);
      }
    }
  }
}
