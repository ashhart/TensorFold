// Fast M<=4 row-global zero-X_fb short4 exact-rounded FITQ 2.0 decode encoders.
#include "fitq2_exact_bridge_dec_common.h"


// FWHT128 + 2/3-limb short4 encode from a raw normalized threadgroup row.
inline void nc_fq2e_fwht_smem_encode(
    threadgroup float* sm, uint row, uint k, uint ltid, uint sg, uint lane,
    uint code, uint has_si, const device uint* sign_in,
    threadgroup int* tg_max, threadgroup int* tg_min,
    threadgroup uint* tg_nf, threadgroup uint* tg_nz, threadgroup long* tg_sum,
    threadgroup atomic_uint* tg_pcnt,
    device float* X_fb, device short* Xlo, device short* Xmid, device short* Xhi,
    device NcFq2eMeta* meta, device NcFq2ePeel* plist, device uint2* pmeta) {
  const uint nblk = k >> 7u;
  int l_max = -100000, l_min = 100000; uint nf = 0u, any_nz = 0u;
  for (uint kb = sg; kb < nblk; kb += 32u) {
    const uint base = kb << 7u;
    float v[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + (q << 5u);
      float val = sm[c];
      if (has_si != 0u && ((sign_in[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
      v[q] = val;
    }
    for (uint d = 1u; d < 32u; d <<= 1u) {
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 4u; ++q) {
        const float peer = simd_shuffle_xor(v[q], ushort(d));
        v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
      }
    }
    const float a0 = v[0]+v[1], a1 = v[0]-v[1], a2 = v[2]+v[3], a3 = v[2]-v[3];
    const float o0 = a0+a2, o1 = a1+a3, o2 = a0-a2, o3 = a1-a3;
    sm[base + lane + 0u] = o0;
    sm[base + lane + 32u] = o1;
    sm[base + lane + 64u] = o2;
    sm[base + lane + 96u] = o3;
    nc_fq2e_upd_mm(o0, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o1, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o2, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o3, l_max, l_min, nf, any_nz);
  }
  const int smax = simd_max(l_max), smin = simd_min(l_min);
  const uint snf = simd_or(nf), snz = simd_or(any_nz);
  if (lane == 0u) { tg_max[sg] = smax; tg_min[sg] = smin; tg_nf[sg] = snf; tg_nz[sg] = snz; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int r_max = simd_max(tg_max[lane]);
  const int r_min = simd_min(tg_min[lane]);
  const uint r_nf = simd_or(tg_nf[lane]);
  const uint r_nz = simd_or(tg_nz[lane]);
  nc_fq2e_encode_row_pass2(sm, row, k, ltid, sg, lane, 1024u, 32u, r_max, r_min, r_nf, r_nz,
                           (code == 9u) ? 43 : 40, (code == 9u) ? 15u : 14u,
                           tg_sum, tg_pcnt, X_fb, Xlo, Xmid, Xhi, meta, plist, pmeta);
}

// Exact global bf16 -> FWHT128 -> 2/3-limb encode.
inline void nc_fq2e_global_rot128_encode(
    const device bfloat* src, uint row, uint k, uint src_stride, uint col_off, uint ltid, uint sg, uint lane,
    uint has_si, const device uint* sign_in, float clamp_scale, uint code,
    threadgroup float* sm, threadgroup int* tg_max, threadgroup int* tg_min,
    threadgroup uint* tg_nf, threadgroup uint* tg_nz, threadgroup long* tg_sum,
    threadgroup atomic_uint* tg_pcnt,
    device float* X_fb, device short* Xlo, device short* Xmid, device short* Xhi,
    device NcFq2eMeta* meta, device NcFq2ePeel* plist, device uint2* pmeta) {
  const uint nblk = k >> 7u;
  const ulong srow = ulong(row) * src_stride + col_off;
  const bool do_cr2 = (clamp_scale > 0.0f), do_si = (has_si != 0u);
  int l_max = -100000, l_min = 100000; uint nf = 0u, any_nz = 0u;
  for (uint kb = sg; kb < nblk; kb += 32u) {
    const uint base = kb << 7u;
    float v[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + (q << 5u);
      float val = float(src[srow + c]);
      if (do_cr2) val = float(bfloat(nc_clamped_relu2(val, clamp_scale)));
      if (do_si && ((sign_in[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
      v[q] = val;
    }
    for (uint d = 1u; d < 32u; d <<= 1u) {
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 4u; ++q) {
        const float peer = simd_shuffle_xor(v[q], ushort(d));
        v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
      }
    }
    const float a0 = v[0]+v[1], a1 = v[0]-v[1], a2 = v[2]+v[3], a3 = v[2]-v[3];
    const float o0 = a0+a2, o1 = a1+a3, o2 = a0-a2, o3 = a1-a3;
    sm[base + lane + 0u] = o0;
    sm[base + lane + 32u] = o1;
    sm[base + lane + 64u] = o2;
    sm[base + lane + 96u] = o3;
    nc_fq2e_upd_mm(o0, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o1, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o2, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o3, l_max, l_min, nf, any_nz);
  }
  const int smax = simd_max(l_max), smin = simd_min(l_min);
  const uint snf = simd_or(nf), snz = simd_or(any_nz);
  if (lane == 0u) { tg_max[sg] = smax; tg_min[sg] = smin; tg_nf[sg] = snf; tg_nz[sg] = snz; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int r_max = simd_max(tg_max[lane]);
  const int r_min = simd_min(tg_min[lane]);
  const uint r_nf = simd_or(tg_nf[lane]);
  const uint r_nz = simd_or(tg_nz[lane]);
  nc_fq2e_encode_row_pass2(sm, row, k, ltid, sg, lane, 1024u, 32u, r_max, r_min, r_nf, r_nz,
                           (code == 9u) ? 43 : 40, (code == 9u) ? 15u : 14u,
                           tg_sum, tg_pcnt, X_fb, Xlo, Xmid, Xhi, meta, plist, pmeta);
}

// Fused wide write + RMSNorm + rot128 encode (tg.x < rows) and tmp_gu's second encode (tg.x >= rows).
[[kernel, max_total_threads_per_threadgroup(1024)]]
void nc_fq2e_wide_rot128_encode_dec(
    device bfloat* streams [[buffer(0)]], const device bfloat* update [[buffer(1)]],
    const device bfloat* norm_w1 [[buffer(2)]], device bfloat* out1 [[buffer(3)]],
    device uchar* out1_aux [[buffer(4)]], const device uint* sign_in [[buffer(5)]],
    device float* X_fb [[buffer(6)]], device short* Xlo [[buffer(7)]],
    device short* Xhi [[buffer(8)]], device short* Xmid [[buffer(9)]],
    device NcFq2eMeta* meta [[buffer(10)]], device NcFq2ePeel* plist [[buffer(11)]],
    device uint2* pmeta [[buffer(12)]], constant NcFq2eWideFastArgs& w [[buffer(13)]],
    constant NcFq2eArgs& a [[buffer(14)]], const device bfloat* tmp_src [[buffer(15)]],
    device float* X_fb_b [[buffer(16)]], device short* Xlo_b [[buffer(17)]],
    device short* Xhi_b [[buffer(18)]], device short* Xmid_b [[buffer(19)]],
    device NcFq2eMeta* meta_b [[buffer(20)]], device NcFq2ePeel* plist_b [[buffer(21)]],
    device uint2* pmeta_b [[buffer(22)]], constant NcFq2eArgs& b [[buffer(23)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ltid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm[7168];
  threadgroup float part[8];
  threadgroup int tg_max[32], tg_min[32];
  threadgroup uint tg_nf[32], tg_nz[32];
  threadgroup long tg_sum[32];
  threadgroup atomic_uint tg_pcnt;
  if (ltid == 0u) atomic_store_explicit(&tg_pcnt, 0u, memory_order_relaxed);
  if (tg < w.rows) {
    const uint r = tg, D = w.D, D8 = D >> 3;
    device uint4* base = reinterpret_cast<device uint4*>(streams + ulong(r) * 3u * D);
    const device uint4* upd = reinterpret_cast<const device uint4*>(update + ulong(r) * D);
    float4 m1a = float4(0.0f), m1b = float4(0.0f);
    if (ltid < D8) {
      const uint4 uv = upd[ltid];
      const float4 ua = nc_bf16x4(uv.xy), ub = nc_bf16x4(uv.zw);
      const uint4 b0 = base[0u * D8 + ltid], b1 = base[1u * D8 + ltid], b2 = base[2u * D8 + ltid];
      const float4 s0a = nc_fq2e_wf_round_bf4(fma(ua, float4(w.ww[0]), nc_bf16x4(b0.xy) * w.rt[0]));
      const float4 s0b = nc_fq2e_wf_round_bf4(fma(ub, float4(w.ww[0]), nc_bf16x4(b0.zw) * w.rt[0]));
      const float4 s1a = nc_fq2e_wf_round_bf4(fma(ua, float4(w.ww[1]), nc_bf16x4(b1.xy) * w.rt[1]));
      const float4 s1b = nc_fq2e_wf_round_bf4(fma(ub, float4(w.ww[1]), nc_bf16x4(b1.zw) * w.rt[1]));
      const float4 s2a = nc_fq2e_wf_round_bf4(fma(ua, float4(w.ww[2]), nc_bf16x4(b2.xy) * w.rt[2]));
      const float4 s2b = nc_fq2e_wf_round_bf4(fma(ub, float4(w.ww[2]), nc_bf16x4(b2.zw) * w.rt[2]));
      base[0u * D8 + ltid] = uint4(nc_fq2e_wf_pack_bf4(s0a), nc_fq2e_wf_pack_bf4(s0b));
      base[1u * D8 + ltid] = uint4(nc_fq2e_wf_pack_bf4(s1a), nc_fq2e_wf_pack_bf4(s1b));
      base[2u * D8 + ltid] = uint4(nc_fq2e_wf_pack_bf4(s2a), nc_fq2e_wf_pack_bf4(s2b));
      m1a = nc_fq2e_wf_round_bf4(fma(float4(w.f1[2]), s2a, fma(float4(w.f1[1]), s1a, float4(w.f1[0]) * s0a)));
      m1b = nc_fq2e_wf_round_bf4(fma(float4(w.f1[2]), s2b, fma(float4(w.f1[1]), s1b, float4(w.f1[0]) * s0b)));
      sm[ltid] = dot(m1a, m1a) + dot(m1b, m1b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid < 256u) {
      float ss1 = 0.0f;
      for (uint d8 = ltid; d8 < D8; d8 += 256u) ss1 += sm[d8];
      ss1 = simd_sum(ss1);
      if (lane == 0u) part[sg] = ss1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot1 = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd1 = rsqrt(tot1 / float(D) + w.eps);
    if (ltid < D8) {
      device uint4* o1 = reinterpret_cast<device uint4*>(out1 + ulong(r) * D);
      device uint4* o1_wv = reinterpret_cast<device uint4*>(out1_aux);
      device float4* o1_f32 = reinterpret_cast<device float4*>(out1_aux) + ulong(r) * (D >> 2);
      threadgroup float4* smf = reinterpret_cast<threadgroup float4*>(sm);
      const uint2 p1a = nc_fq2e_wf_pack_bf4(m1a * rstd1 * nc_load_bf16x4(norm_w1 + ltid * 8u));
      const uint2 p1b = nc_fq2e_wf_pack_bf4(m1b * rstd1 * nc_load_bf16x4(norm_w1 + ltid * 8u + 4u));
      const uint4 p1 = uint4(p1a, p1b);
      o1[ltid] = p1;
      if ((w.flags & 4u) != 0u) {
        o1_wv[((ltid >> 5) * w.rows + r) * 32u + (ltid & 31u)] = p1;
      } else if ((w.flags & 8u) != 0u) {
        o1_f32[ltid * 2u + 0u] = nc_bf16x4(p1.xy);
        o1_f32[ltid * 2u + 1u] = nc_bf16x4(p1.zw);
      }
      smf[ltid * 2u + 0u] = nc_bf16x4(p1.xy);
      smf[ltid * 2u + 1u] = nc_bf16x4(p1.zw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nc_fq2e_fwht_smem_encode(sm, r, D, ltid, sg, lane, a.code, a.has_si, sign_in,
                             tg_max, tg_min, tg_nf, tg_nz, tg_sum, &tg_pcnt,
                             X_fb, Xlo, Xmid, Xhi, meta, plist, pmeta);
  } else {
    const uint pair = tg - w.rows;
    nc_fq2e_global_rot128_encode(tmp_src, pair, b.k, b.k, 0u, ltid, sg, lane, 0u, sign_in, 0.0f, 9u,
                                 sm, tg_max, tg_min, tg_nf, tg_nz, tg_sum, &tg_pcnt,
                                 X_fb_b, Xlo_b, Xmid_b, Xhi_b, meta_b, plist_b, pmeta_b);
  }
}

// 1024-thr (32-SG) single-TG row-global FWHT128 + 2-limb short4 encode (k <= 7168).
[[kernel, max_total_threads_per_threadgroup(1024)]]
void nc_fq2e_rot128_encode_dec_row(
    const device bfloat* src [[buffer(0)]], const device uint* sign_in [[buffer(1)]],
    device float* X_fb [[buffer(2)]], device short* Xlo [[buffer(3)]],
    device short* Xhi [[buffer(4)]], device NcFq2eMeta* meta [[buffer(5)]],
    constant NcFq2eArgs& a [[buffer(6)]], device NcFq2ePeel* plist [[buffer(7)]],
    device uint2* pmeta [[buffer(8)]], device short* Xmid [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]], uint ltid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm[7168];
  threadgroup int tg_max[32], tg_min[32];
  threadgroup uint tg_nf[32], tg_nz[32];
  threadgroup long tg_sum[32];
  threadgroup atomic_uint tg_pcnt;
  if (row >= a.m) return;
  if (ltid == 0u) atomic_store_explicit(&tg_pcnt, 0u, memory_order_relaxed);
  nc_fq2e_global_rot128_encode(src, row, a.k, a.src_stride, a.col_off, ltid, sg, lane, a.has_si, sign_in,
                               a.clamp_scale, a.code, sm, tg_max, tg_min, tg_nf, tg_nz,
                               tg_sum, &tg_pcnt, X_fb, Xlo, Xmid, Xhi, meta, plist, pmeta);
}


// Exact 384-thr (12-SG) combine+norm (exact 256-thr 8-SG pairwise RMS sum) + 2/3-limb short4 encode.
[[kernel, max_total_threads_per_threadgroup(384)]]
void nc_fq2e_combine_norm_encode_dec(
    const device bfloat* xout [[buffer(0)]], const device float* tw [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]], const device uint* sign_in [[buffer(3)]],
    device float* X_fb [[buffer(4)]], device short* Xlo [[buffer(5)]],
    device short* Xhi [[buffer(6)]], device NcFq2eMeta* meta [[buffer(7)]],
    constant NcFq2eArgs& a [[buffer(8)]], device NcFq2ePeel* plist [[buffer(9)]],
    device uint2* pmeta [[buffer(10)]], device short* Xmid [[buffer(11)]],
    uint row [[threadgroup_position_in_grid]], uint ltid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm[1536];
  threadgroup float part[8];
  threadgroup int tg_max[12], tg_min[12];
  threadgroup uint tg_nf[12], tg_nz[12];
  threadgroup long tg_sum[12];
  threadgroup atomic_uint tg_pcnt;
  if (row >= a.m) return;
  if (ltid == 0u) atomic_store_explicit(&tg_pcnt, 0u, memory_order_relaxed);
  const uint n = a.k, tk = a.top_k, nblk = n >> 7u;
  const ulong row_slot = ulong(row) * tk;
  // Exact 256-thr 8-SG lane-to-d RMS sum (0-ULP vs reference!).
  if (ltid < 256u) {
    float ss = 0.0f;
    if (tk == 10u) {
      float w0 = tw[row_slot+0u], w1 = tw[row_slot+1u], w2 = tw[row_slot+2u], w3 = tw[row_slot+3u], w4 = tw[row_slot+4u];
      float w5 = tw[row_slot+5u], w6 = tw[row_slot+6u], w7 = tw[row_slot+7u], w8 = tw[row_slot+8u], w9 = tw[row_slot+9u];
      const device bfloat* xo = xout + row_slot * n;
      for (uint d = ltid; d < n; d += 256u) {
        float s = fma(w0, float(xo[0u*n+d]), 0.0f);
        s = fma(w1, float(xo[1u*n+d]), s); s = fma(w2, float(xo[2u*n+d]), s);
        s = fma(w3, float(xo[3u*n+d]), s); s = fma(w4, float(xo[4u*n+d]), s);
        s = fma(w5, float(xo[5u*n+d]), s); s = fma(w6, float(xo[6u*n+d]), s);
        s = fma(w7, float(xo[7u*n+d]), s); s = fma(w8, float(xo[8u*n+d]), s);
        s = fma(w9, float(xo[9u*n+d]), s);
        const float v = float(bfloat(s));
        sm[d] = v;
        ss = fma(v, v, ss);
      }
    } else {
      for (uint d = ltid; d < n; d += 256u) {
        float s = 0.0f;
        for (uint j = 0u; j < tk; ++j) s = fma(tw[row_slot + j], float(xout[(row_slot + j) * n + d]), s);
        const float v = float(bfloat(s));
        sm[d] = v;
        ss = fma(v, v, ss);
      }
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float inv = rsqrt(tot / float(n) + a.clamp_scale);
  for (uint d = ltid; d < n; d += 384u) {
    float v = float(bfloat(sm[d] * inv * float(norm_w[d])));
    if (a.has_si != 0u && ((sign_in[d >> 5u] >> (d & 31u)) & 1u) != 0u) v = -v;
    sm[d] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int l_max = -100000, l_min = 100000; uint nf = 0u, any_nz = 0u;
  for (uint kb = sg; kb < nblk; kb += 12u) {
    const uint base = kb << 7u;
    float v[4] = {sm[base+lane+0u], sm[base+lane+32u], sm[base+lane+64u], sm[base+lane+96u]};
    for (uint d = 1u; d < 32u; d <<= 1u) {
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 4u; ++q) {
        const float peer = simd_shuffle_xor(v[q], ushort(d));
        v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
      }
    }
    const float a0 = v[0]+v[1], a1 = v[0]-v[1], a2 = v[2]+v[3], a3 = v[2]-v[3];
    const float o0 = a0+a2, o1 = a1+a3, o2 = a0-a2, o3 = a1-a3;
    sm[base + lane + 0u] = o0;
    sm[base + lane + 32u] = o1;
    sm[base + lane + 64u] = o2;
    sm[base + lane + 96u] = o3;
    nc_fq2e_upd_mm(o0, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o1, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o2, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(o3, l_max, l_min, nf, any_nz);
  }
  const int smax = simd_max(l_max), smin = simd_min(l_min);
  const uint snf = simd_or(nf), snz = simd_or(any_nz);
  if (lane == 0u) { tg_max[sg] = smax; tg_min[sg] = smin; tg_nf[sg] = snf; tg_nz[sg] = snz; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint idx12 = (lane < 12u) ? lane : 0u;
  const int r_max = simd_max(tg_max[idx12]);
  const int r_min = simd_min(tg_min[idx12]);
  const uint r_nf = simd_or(tg_nf[idx12]);
  const uint r_nz = simd_or(tg_nz[idx12]);
  nc_fq2e_encode_row_pass2(sm, row, n, ltid, sg, lane, 384u, 12u, r_max, r_min, r_nf, r_nz,
                           40, 14u,
                           tg_sum, &tg_pcnt, X_fb, Xlo, Xmid, Xhi, meta, plist, pmeta);
}

// Fast 1024-thr (32-SG) float4/short4 row encoder for M<=4, k > 7168 (e.g. Dense FFN w2 K=22528).
[[kernel, max_total_threads_per_threadgroup(1024)]]
void nc_fq2e_encode_rows_dec_fast(
    const device float* X [[buffer(0)]], device short* Xlo [[buffer(1)]],
    device short* Xmid [[buffer(2)]], device short* Xhi [[buffer(3)]],
    device NcFq2eMeta* meta [[buffer(4)]], device NcFq2ePeel* plist [[buffer(5)]],
    device uint2* pmeta [[buffer(6)]], constant NcFq2eArgs& a [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint ltid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int tg_max[32], tg_min[32];
  threadgroup uint tg_nf[32], tg_nz[32];
  threadgroup long tg_sum[32];
  threadgroup atomic_uint tg_pcnt;
  if (row >= a.m) return;
  if (ltid == 0u) atomic_store_explicit(&tg_pcnt, 0u, memory_order_relaxed);
  const uint k = a.k, k_vec = k >> 2u;
  const ulong rbase = ulong(row) * k;
  const uint rvec = uint(rbase >> 2ul);
  const device float4* X4 = reinterpret_cast<const device float4*>(X) + rvec;
  int l_max = -100000, l_min = 100000; uint nf = 0u, any_nz = 0u;
  for (uint v = ltid; v < k_vec; v += 1024u) {
    const float4 fv = X4[v];
    nc_fq2e_upd_mm(fv.x, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(fv.y, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(fv.z, l_max, l_min, nf, any_nz);
    nc_fq2e_upd_mm(fv.w, l_max, l_min, nf, any_nz);
  }
  const int smax = simd_max(l_max), smin = simd_min(l_min);
  const uint snf = simd_or(nf), snz = simd_or(any_nz);
  if (lane == 0u) { tg_max[sg] = smax; tg_min[sg] = smin; tg_nf[sg] = snf; tg_nz[sg] = snz; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int r_max = simd_max(tg_max[lane]);
  const int r_min = simd_min(tg_min[lane]);
  const uint r_nf = simd_or(tg_nf[lane]);
  const uint r_nz = simd_or(tg_nz[lane]);
  const uint fb_init = (r_nf != 0u) ? 1u : 0u;
  const int span = r_nz ? (r_max - r_min) : 0;
  const bool use3 = (fb_init == 0u && r_nz != 0u && span > 30);
  const bool need_peel = (fb_init == 0u && r_nz != 0u && span > 37);
  const int ec = (fb_init == 0u && r_nz != 0u) ? (need_peel ? (r_max - 37) : r_min) : 0;
  device short4* Xlo4 = reinterpret_cast<device short4*>(Xlo) + rvec;
  device short4* Xmid4 = reinterpret_cast<device short4*>(Xmid) + rvec;
  device short4* Xhi4 = reinterpret_cast<device short4*>(Xhi) + rvec;
  long lsum = 0l;
  const ulong pbase = ulong(row) * 1024ul;
  if (fb_init == 0u) {
    for (uint v = ltid; v < k_vec; v += 1024u) {
      const float4 fv = X4[v];
      const uint base = v << 2u;
      short4 lo4, mid4, hi4;
      #pragma clang loop unroll(full)
      for (uint q = 0u; q < 4u; ++q) {
        const float val = fv[q];
        long xi = 0l;
        if (r_nz != 0u) {
          const uint ub = as_type<uint>(val);
          const uint eb = (ub >> 23u) & 0xFFu, mt = ub & 0x7FFFFFu;
          if (eb != 0u || mt != 0u) {
            const uint m24 = (eb == 0u) ? mt : (mt | 0x800000u);
            const int e_b = (eb == 0u) ? -149 : (int(eb) - 150);
            const int sh = e_b - ec;
            long mag = 0l;
            if (sh >= 0) mag = long(m24) << uint(sh);
            else {
              const uint cut = uint(-sh);
              if (cut < 24u) {
                mag = long(m24 >> cut);
                const uint rem = m24 & ((1u << cut) - 1u);
                if (rem != 0u) {
                  const uint slot = atomic_fetch_add_explicit(&tg_pcnt, 1u, memory_order_relaxed);
                  if (slot < 1024u) {
                    float pv = ldexp(float(rem), e_b);
                    if ((ub >> 31u) != 0u) pv = -pv;
                    NcFq2ePeel pe; pe.col = base + q; pe.val = pv;
                    plist[pbase + slot] = pe;
                  }
                }
              } else {
                const uint slot = atomic_fetch_add_explicit(&tg_pcnt, 1u, memory_order_relaxed);
                if (slot < 1024u) {
                  NcFq2ePeel pe; pe.col = base + q; pe.val = val;
                  plist[pbase + slot] = pe;
                }
              }
            }
            xi = ((ub >> 31u) != 0u) ? -mag : mag;
          }
        }
        lsum += xi;
        if (!use3) {
          lo4[q] = short(xi & 0xFFFFl); hi4[q] = short(xi >> 16);
        } else {
          const long x0 = ((xi + 4096l) & 8191l) - 4096l;
          const long t1 = (xi - x0) >> 13;
          const long x1 = ((t1 + 4096l) & 8191l) - 4096l;
          lo4[q] = short(x0); mid4[q] = short(x1); hi4[q] = short((t1 - x1) >> 13);
        }
      }
      Xlo4[v] = lo4;
      if (use3) Xmid4[v] = mid4;
      Xhi4[v] = hi4;
    }
  }
  const long ssum = nc_fq2e_simd_sum_i64(lsum);
  if (lane == 0u) tg_sum[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ltid == 0u) {
    const uint pcnt = atomic_load_explicit(&tg_pcnt, memory_order_relaxed);
    const uint fb = (fb_init != 0u || pcnt > 1024u) ? 1u : 0u;
    long rsum = 0l;
    for (uint s = 0u; s < 32u; ++s) rsum += tg_sum[s];
    const uint fin_peel = (fb == 0u) ? pcnt : 0u;
    meta[row].e_cut = ec; meta[row].s4_flag = use3 ? 2u : 0u;
    meta[row].sum_x = rsum; meta[row].fb = fb; meta[row].pad = fin_peel;
    pmeta[row] = uint2(uint(pbase), fin_peel);
  }
}
