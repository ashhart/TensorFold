// NemoChonk Fast Inline-Scales Wide Residual Kernels + Fused Xf32 (r<=5) & Wave-Packed X_wv (r>=8) Output!
#include "nc_common.h"

// flags bits: 0=has_extra, 1=has_read2, 2=out1_wv, 3=out1_f32, 4=out2_wv, 5=out2_f32.
struct WideFastArgs {
  uint D;
  uint rows;
  float eps;
  uint flags;
  float ww[3];
  float rt[3];
  float f1[3];
  float f2[3];
};

inline uint2 nc_wf_pack_bf4(float4 v) {
  return uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
               as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
}

inline float4 nc_wf_round_bf4(float4 v) {
  return float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w)));
}

// 1. Inline-scales single-pass Read + RMSNorm + optional aux Xf32/X_wv (ZERO logit buffer reads, 1 TG barrier!)
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_wide_read_norm_fast(
    device const bfloat* streams [[buffer(0)]],
    device const bfloat* norm_w1 [[buffer(1)]],
    device bfloat* out1 [[buffer(2)]],
    device const bfloat* norm_w2 [[buffer(3)]],
    device bfloat* out2 [[buffer(4)]],
    device uchar* out1_aux [[buffer(5)]],
    device uchar* out2_aux [[buffer(6)]],
    constant WideFastArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part1[8], part2[8];
  if (r >= a.rows) return;
  const bool has_read2 = (a.flags & 2u) != 0u;
  const uint D = a.D, D8 = D >> 3;
  device const uint4* base = reinterpret_cast<device const uint4*>(streams + ulong(r) * 3u * D);
  float4 m1a[2], m1b[2], m2a[2], m2b[2];
  float ss1 = 0.0f, ss2 = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 b0 = base[0u * D8 + d8], b1 = base[1u * D8 + d8], b2 = base[2u * D8 + d8];
    const float4 s0a = nc_bf16x4(b0.xy), s0b = nc_bf16x4(b0.zw);
    const float4 s1a = nc_bf16x4(b1.xy), s1b = nc_bf16x4(b1.zw);
    const float4 s2a = nc_bf16x4(b2.xy), s2b = nc_bf16x4(b2.zw);
    m1a[cnt] = nc_wf_round_bf4(fma(float4(a.f1[2]), s2a, fma(float4(a.f1[1]), s1a, float4(a.f1[0]) * s0a)));
    m1b[cnt] = nc_wf_round_bf4(fma(float4(a.f1[2]), s2b, fma(float4(a.f1[1]), s1b, float4(a.f1[0]) * s0b)));
    ss1 += dot(m1a[cnt], m1a[cnt]) + dot(m1b[cnt], m1b[cnt]);
    if (has_read2) {
      m2a[cnt] = nc_wf_round_bf4(fma(float4(a.f2[2]), s2a, fma(float4(a.f2[1]), s1a, float4(a.f2[0]) * s0a)));
      m2b[cnt] = nc_wf_round_bf4(fma(float4(a.f2[2]), s2b, fma(float4(a.f2[1]), s1b, float4(a.f2[0]) * s0b)));
      ss2 += dot(m2a[cnt], m2a[cnt]) + dot(m2b[cnt], m2b[cnt]);
    }
    cnt++;
  }
  ss1 = simd_sum(ss1);
  if (has_read2) ss2 = simd_sum(ss2);
  if (lane == 0u) { part1[sg] = ss1; if (has_read2) part2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot1 = (part1[0] + part1[1] + part1[2] + part1[3]) + (part1[4] + part1[5] + part1[6] + part1[7]);
  const float tot2 = has_read2
      ? ((part2[0] + part2[1] + part2[2] + part2[3]) + (part2[4] + part2[5] + part2[6] + part2[7])) : 0.0f;
  const float rstd1 = rsqrt(tot1 / float(D) + a.eps);
  const float rstd2 = has_read2 ? rsqrt(tot2 / float(D) + a.eps) : 0.0f;
  device uint4* o1 = reinterpret_cast<device uint4*>(out1 + ulong(r) * D);
  device uint4* o2 = reinterpret_cast<device uint4*>(out2 + ulong(r) * D);
  device uint4* o1_wv = reinterpret_cast<device uint4*>(out1_aux);
  device float4* o1_f32 = reinterpret_cast<device float4*>(out1_aux) + ulong(r) * (D >> 2);
  device uint4* o2_wv = reinterpret_cast<device uint4*>(out2_aux);
  device float4* o2_f32 = reinterpret_cast<device float4*>(out2_aux) + ulong(r) * (D >> 2);
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 p1 = uint4(nc_wf_pack_bf4(m1a[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u)),
                           nc_wf_pack_bf4(m1b[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u + 4u)));
    o1[d8] = p1;
    if ((a.flags & 4u) != 0u) {
      o1_wv[((d8 >> 5) * a.rows + r) * 32u + (d8 & 31u)] = p1;
    } else if ((a.flags & 8u) != 0u) {
      o1_f32[d8 * 2u + 0u] = nc_bf16x4(p1.xy);
      o1_f32[d8 * 2u + 1u] = nc_bf16x4(p1.zw);
    }
    if (has_read2) {
      const uint4 p2 = uint4(nc_wf_pack_bf4(m2a[cnt] * rstd2 * nc_load_bf16x4(norm_w2 + d8 * 8u)),
                             nc_wf_pack_bf4(m2b[cnt] * rstd2 * nc_load_bf16x4(norm_w2 + d8 * 8u + 4u)));
      o2[d8] = p2;
      if ((a.flags & 16u) != 0u) {
        o2_wv[((d8 >> 5) * a.rows + r) * 32u + (d8 & 31u)] = p2;
      } else if ((a.flags & 32u) != 0u) {
        o2_f32[d8 * 2u + 0u] = nc_bf16x4(p2.xy);
        o2_f32[d8 * 2u + 1u] = nc_bf16x4(p2.zw);
      }
    }
    cnt++;
  }
}

// 2. Inline-scales Fused Wide Write + Next Wide Read + RMSNorm + optional aux Xf32/X_wv!
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_wide_write_read_fast(
    device bfloat* streams [[buffer(0)]],
    device const bfloat* update [[buffer(1)]],
    device const bfloat* extra_update [[buffer(2)]],
    device const bfloat* norm_w1 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device const bfloat* norm_w2 [[buffer(5)]],
    device bfloat* out2 [[buffer(6)]],
    device uchar* out1_aux [[buffer(7)]],
    device uchar* out2_aux [[buffer(8)]],
    constant WideFastArgs& a [[buffer(9)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part1[8], part2[8];
  if (r >= a.rows) return;
  const bool has_extra = (a.flags & 1u) != 0u;
  const bool has_read2 = (a.flags & 2u) != 0u;
  const uint D = a.D, D8 = D >> 3;
  device uint4* base = reinterpret_cast<device uint4*>(streams + ulong(r) * 3u * D);
  device const uint4* upd = reinterpret_cast<device const uint4*>(update + ulong(r) * D);
  device const uint4* ext = reinterpret_cast<device const uint4*>(extra_update + ulong(r) * D);
  float4 m1a[2], m1b[2], m2a[2], m2b[2];
  float ss1 = 0.0f, ss2 = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 uv = upd[d8];
    float4 ua = nc_bf16x4(uv.xy), ub = nc_bf16x4(uv.zw);
    if (has_extra) {
      const uint4 ev = ext[d8];
      ua = nc_wf_round_bf4(ua + nc_bf16x4(ev.xy));
      ub = nc_wf_round_bf4(ub + nc_bf16x4(ev.zw));
    }
    const uint4 b0 = base[0u * D8 + d8], b1 = base[1u * D8 + d8], b2 = base[2u * D8 + d8];
    const float4 s0a = nc_wf_round_bf4(fma(ua, float4(a.ww[0]), nc_bf16x4(b0.xy) * a.rt[0]));
    const float4 s0b = nc_wf_round_bf4(fma(ub, float4(a.ww[0]), nc_bf16x4(b0.zw) * a.rt[0]));
    const float4 s1a = nc_wf_round_bf4(fma(ua, float4(a.ww[1]), nc_bf16x4(b1.xy) * a.rt[1]));
    const float4 s1b = nc_wf_round_bf4(fma(ub, float4(a.ww[1]), nc_bf16x4(b1.zw) * a.rt[1]));
    const float4 s2a = nc_wf_round_bf4(fma(ua, float4(a.ww[2]), nc_bf16x4(b2.xy) * a.rt[2]));
    const float4 s2b = nc_wf_round_bf4(fma(ub, float4(a.ww[2]), nc_bf16x4(b2.zw) * a.rt[2]));
    base[0u * D8 + d8] = uint4(nc_wf_pack_bf4(s0a), nc_wf_pack_bf4(s0b));
    base[1u * D8 + d8] = uint4(nc_wf_pack_bf4(s1a), nc_wf_pack_bf4(s1b));
    base[2u * D8 + d8] = uint4(nc_wf_pack_bf4(s2a), nc_wf_pack_bf4(s2b));
    m1a[cnt] = nc_wf_round_bf4(fma(float4(a.f1[2]), s2a, fma(float4(a.f1[1]), s1a, float4(a.f1[0]) * s0a)));
    m1b[cnt] = nc_wf_round_bf4(fma(float4(a.f1[2]), s2b, fma(float4(a.f1[1]), s1b, float4(a.f1[0]) * s0b)));
    ss1 += dot(m1a[cnt], m1a[cnt]) + dot(m1b[cnt], m1b[cnt]);
    if (has_read2) {
      m2a[cnt] = nc_wf_round_bf4(fma(float4(a.f2[2]), s2a, fma(float4(a.f2[1]), s1a, float4(a.f2[0]) * s0a)));
      m2b[cnt] = nc_wf_round_bf4(fma(float4(a.f2[2]), s2b, fma(float4(a.f2[1]), s1b, float4(a.f2[0]) * s0b)));
      ss2 += dot(m2a[cnt], m2a[cnt]) + dot(m2b[cnt], m2b[cnt]);
    }
    cnt++;
  }
  ss1 = simd_sum(ss1);
  if (has_read2) ss2 = simd_sum(ss2);
  if (lane == 0u) { part1[sg] = ss1; if (has_read2) part2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot1 = (part1[0] + part1[1] + part1[2] + part1[3]) + (part1[4] + part1[5] + part1[6] + part1[7]);
  const float tot2 = has_read2
      ? ((part2[0] + part2[1] + part2[2] + part2[3]) + (part2[4] + part2[5] + part2[6] + part2[7])) : 0.0f;
  const float rstd1 = rsqrt(tot1 / float(D) + a.eps);
  const float rstd2 = has_read2 ? rsqrt(tot2 / float(D) + a.eps) : 0.0f;
  device uint4* o1 = reinterpret_cast<device uint4*>(out1 + ulong(r) * D);
  device uint4* o2 = reinterpret_cast<device uint4*>(out2 + ulong(r) * D);
  device uint4* o1_wv = reinterpret_cast<device uint4*>(out1_aux);
  device float4* o1_f32 = reinterpret_cast<device float4*>(out1_aux) + ulong(r) * (D >> 2);
  device uint4* o2_wv = reinterpret_cast<device uint4*>(out2_aux);
  device float4* o2_f32 = reinterpret_cast<device float4*>(out2_aux) + ulong(r) * (D >> 2);
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 p1 = uint4(nc_wf_pack_bf4(m1a[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u)),
                           nc_wf_pack_bf4(m1b[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u + 4u)));
    o1[d8] = p1;
    if ((a.flags & 4u) != 0u) {
      o1_wv[((d8 >> 5) * a.rows + r) * 32u + (d8 & 31u)] = p1;
    } else if ((a.flags & 8u) != 0u) {
      o1_f32[d8 * 2u + 0u] = nc_bf16x4(p1.xy);
      o1_f32[d8 * 2u + 1u] = nc_bf16x4(p1.zw);
    }
    if (has_read2) {
      const uint4 p2 = uint4(nc_wf_pack_bf4(m2a[cnt] * rstd2 * nc_load_bf16x4(norm_w2 + d8 * 8u)),
                             nc_wf_pack_bf4(m2b[cnt] * rstd2 * nc_load_bf16x4(norm_w2 + d8 * 8u + 4u)));
      o2[d8] = p2;
      if ((a.flags & 16u) != 0u) {
        o2_wv[((d8 >> 5) * a.rows + r) * 32u + (d8 & 31u)] = p2;
      } else if ((a.flags & 32u) != 0u) {
        o2_f32[d8 * 2u + 0u] = nc_bf16x4(p2.xy);
        o2_f32[d8 * 2u + 1u] = nc_bf16x4(p2.zw);
      }
    }
    cnt++;
  }
}

struct NcTapReadoutArgs {
  uint rows, width, taps, at;
  float f0, f1, f2;
  uint _pad;
};

[[kernel, max_total_threads_per_threadgroup(64)]] void nc_tap_wide_readout(
    const device bfloat* streams [[buffer(0)]],
    constant NcTapReadoutArgs& a [[buffer(1)]],
    device bfloat* F [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x, r = gid.y;
  if (d4 * 4u >= a.width || r >= a.rows) return;
  const uint w4 = a.width >> 2;
  const device uint2* base = reinterpret_cast<const device uint2*>(streams + ulong(r) * 3u * a.width);
  const float4 s0 = nc_bf16x4(base[0u * w4 + d4]);
  const float4 s1 = nc_bf16x4(base[1u * w4 + d4]);
  const float4 s2 = nc_bf16x4(base[2u * w4 + d4]);
  const float f0 = float(bfloat(a.f0)), f1 = float(bfloat(a.f1)), f2 = float(bfloat(a.f2));
  const float4 y = fma(float4(f2), s2, fma(float4(f1), s1, float4(f0) * s0));
  reinterpret_cast<device uint2*>(F)[(ulong(r) * a.taps + a.at) * w4 + d4] = nc_wf_pack_bf4(y);
}
