// Fast inline-precomputed-scale Wide Residual kernels (uint4 8xBF16 loads, ZERO global logit reads or expf!).
#include "nc_common.cuh"

struct WideFastArgs {
  uint32_t D;
  uint32_t rows;
  float eps;
  uint32_t flags; // bit0: has_extra, bit1: has_read2
  float ww[3];
  float rt[3];
  float f1[3];
  float f2[3];
};

__device__ __forceinline__ uint4 nc_pack_bf8(float4 a, float4 b) {
  const uint2 p0 = nc_pack_bf4(a);
  const uint2 p1 = nc_pack_bf4(b);
  return make_uint4(p0.x, p0.y, p1.x, p1.y);
}

// Inline-scales single-pass Read from 3 wide streams + RMSNorm (1 or 2 reads). Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_wide_read_norm_fast(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const __nv_bfloat16* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    WideFastArgs a) {
  qmm_frag::grid_launch();
  __shared__ float part1[8], part2[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const bool has_read2 = (a.flags & 2u) != 0u;
  const uint32_t D = a.D;
  const uint32_t D8 = D >> 3;
  const bool w1_16 = ((reinterpret_cast<uintptr_t>(norm_w1) & 15u) == 0u);
  const bool w2_16 = has_read2 && ((reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u);
  uint4 nw1_v[2], nw2_v[2];
  if (r < a.rows) {
    uint32_t pcnt = 0u;
    for (uint32_t d8 = t; d8 < D8; d8 += 256u) {
      if (w1_16) nw1_v[pcnt] = __ldg(reinterpret_cast<const uint4*>(norm_w1) + d8);
      if (w2_16) nw2_v[pcnt] = __ldg(reinterpret_cast<const uint4*>(norm_w2) + d8);
      pcnt++;
    }
  }
  qmm_frag::grid_wait();
  if (r >= a.rows) return;
  const uint4* base = reinterpret_cast<const uint4*>(streams + static_cast<uint64_t>(r) * 3u * D);

  float4 m1a[2], m1b[2], m2a[2], m2b[2];
  float ss1 = 0.0f, ss2 = 0.0f;
  uint32_t cnt = 0u;
  for (uint32_t d8 = t; d8 < D8; d8 += 256u) {
    const uint4 b0 = base[0u * D8 + d8];
    const uint4 b1 = base[1u * D8 + d8];
    const uint4 b2 = base[2u * D8 + d8];
    const float4 s0a = nc_bf16x4(make_uint2(b0.x, b0.y)), s0b = nc_bf16x4(make_uint2(b0.z, b0.w));
    const float4 s1a = nc_bf16x4(make_uint2(b1.x, b1.y)), s1b = nc_bf16x4(make_uint2(b1.z, b1.w));
    const float4 s2a = nc_bf16x4(make_uint2(b2.x, b2.y)), s2b = nc_bf16x4(make_uint2(b2.z, b2.w));
    m1a[cnt] = nc_round_bf4(make_float4(
        fmaf(a.f1[2], s2a.x, fmaf(a.f1[1], s1a.x, a.f1[0] * s0a.x)),
        fmaf(a.f1[2], s2a.y, fmaf(a.f1[1], s1a.y, a.f1[0] * s0a.y)),
        fmaf(a.f1[2], s2a.z, fmaf(a.f1[1], s1a.z, a.f1[0] * s0a.z)),
        fmaf(a.f1[2], s2a.w, fmaf(a.f1[1], s1a.w, a.f1[0] * s0a.w))));
    m1b[cnt] = nc_round_bf4(make_float4(
        fmaf(a.f1[2], s2b.x, fmaf(a.f1[1], s1b.x, a.f1[0] * s0b.x)),
        fmaf(a.f1[2], s2b.y, fmaf(a.f1[1], s1b.y, a.f1[0] * s0b.y)),
        fmaf(a.f1[2], s2b.z, fmaf(a.f1[1], s1b.z, a.f1[0] * s0b.z)),
        fmaf(a.f1[2], s2b.w, fmaf(a.f1[1], s1b.w, a.f1[0] * s0b.w))));
    ss1 += nc_dot4(m1a[cnt], m1a[cnt]) + nc_dot4(m1b[cnt], m1b[cnt]);
    if (has_read2) {
      m2a[cnt] = nc_round_bf4(make_float4(
          fmaf(a.f2[2], s2a.x, fmaf(a.f2[1], s1a.x, a.f2[0] * s0a.x)),
          fmaf(a.f2[2], s2a.y, fmaf(a.f2[1], s1a.y, a.f2[0] * s0a.y)),
          fmaf(a.f2[2], s2a.z, fmaf(a.f2[1], s1a.z, a.f2[0] * s0a.z)),
          fmaf(a.f2[2], s2a.w, fmaf(a.f2[1], s1a.w, a.f2[0] * s0a.w))));
      m2b[cnt] = nc_round_bf4(make_float4(
          fmaf(a.f2[2], s2b.x, fmaf(a.f2[1], s1b.x, a.f2[0] * s0b.x)),
          fmaf(a.f2[2], s2b.y, fmaf(a.f2[1], s1b.y, a.f2[0] * s0b.y)),
          fmaf(a.f2[2], s2b.z, fmaf(a.f2[1], s1b.z, a.f2[0] * s0b.z)),
          fmaf(a.f2[2], s2b.w, fmaf(a.f2[1], s1b.w, a.f2[0] * s0b.w))));
      ss2 += nc_dot4(m2a[cnt], m2a[cnt]) + nc_dot4(m2b[cnt], m2b[cnt]);
    }
    cnt++;
  }
  ss1 = nc_warp_sum(ss1);
  if (has_read2) ss2 = nc_warp_sum(ss2);
  if (lane == 0u) { part1[sg] = ss1; if (has_read2) part2[sg] = ss2; }
  __syncthreads();

  const float tot1 = (part1[0] + part1[1] + part1[2] + part1[3]) + (part1[4] + part1[5] + part1[6] + part1[7]);
  const float tot2 = has_read2
      ? ((part2[0] + part2[1] + part2[2] + part2[3]) + (part2[4] + part2[5] + part2[6] + part2[7])) : 0.0f;
  const float rstd1 = rsqrtf(tot1 / static_cast<float>(D) + a.eps);
  const float rstd2 = has_read2 ? rsqrtf(tot2 / static_cast<float>(D) + a.eps) : 0.0f;

  uint4* o1 = reinterpret_cast<uint4*>(out1 + static_cast<uint64_t>(r) * D);
  uint4* o2 = reinterpret_cast<uint4*>(out2 + static_cast<uint64_t>(r) * D);
  cnt = 0u;
  for (uint32_t d8 = t; d8 < D8; d8 += 256u) {
    const float4 nw1a = w1_16 ? nc_bf16x4(make_uint2(nw1_v[cnt].x, nw1_v[cnt].y)) : nc_load_bf16x4(norm_w1 + d8 * 8u);
    const float4 nw1b = w1_16 ? nc_bf16x4(make_uint2(nw1_v[cnt].z, nw1_v[cnt].w)) : nc_load_bf16x4(norm_w1 + d8 * 8u + 4u);
    o1[d8] = nc_pack_bf8(
        make_float4(m1a[cnt].x * rstd1 * nw1a.x, m1a[cnt].y * rstd1 * nw1a.y, m1a[cnt].z * rstd1 * nw1a.z, m1a[cnt].w * rstd1 * nw1a.w),
        make_float4(m1b[cnt].x * rstd1 * nw1b.x, m1b[cnt].y * rstd1 * nw1b.y, m1b[cnt].z * rstd1 * nw1b.z, m1b[cnt].w * rstd1 * nw1b.w));
    if (has_read2) {
      const float4 nw2a = w2_16 ? nc_bf16x4(make_uint2(nw2_v[cnt].x, nw2_v[cnt].y)) : nc_load_bf16x4(norm_w2 + d8 * 8u);
      const float4 nw2b = w2_16 ? nc_bf16x4(make_uint2(nw2_v[cnt].z, nw2_v[cnt].w)) : nc_load_bf16x4(norm_w2 + d8 * 8u + 4u);
      o2[d8] = nc_pack_bf8(
          make_float4(m2a[cnt].x * rstd2 * nw2a.x, m2a[cnt].y * rstd2 * nw2a.y, m2a[cnt].z * rstd2 * nw2a.z, m2a[cnt].w * rstd2 * nw2a.w),
          make_float4(m2b[cnt].x * rstd2 * nw2b.x, m2b[cnt].y * rstd2 * nw2b.y, m2b[cnt].z * rstd2 * nw2b.z, m2b[cnt].w * rstd2 * nw2b.w));
    }
    cnt++;
  }
}

// Inline-scales Fused Wide Write + Next Wide Read (1 or 2) + RMSNorm. Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_wide_write_read_fast(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const __nv_bfloat16* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    WideFastArgs a) {
  qmm_frag::grid_launch();
  __shared__ float part1[8], part2[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const bool has_extra = (a.flags & 1u) != 0u;
  const bool has_read2 = (a.flags & 2u) != 0u;
  const uint32_t D = a.D;
  const uint32_t D8 = D >> 3;
  const bool w1_16 = ((reinterpret_cast<uintptr_t>(norm_w1) & 15u) == 0u);
  const bool w2_16 = has_read2 && ((reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u);
  uint4 nw1_v[2], nw2_v[2];
  if (r < a.rows) {
    uint32_t pcnt = 0u;
    for (uint32_t d8 = t; d8 < D8; d8 += 256u) {
      if (w1_16) nw1_v[pcnt] = __ldg(reinterpret_cast<const uint4*>(norm_w1) + d8);
      if (w2_16) nw2_v[pcnt] = __ldg(reinterpret_cast<const uint4*>(norm_w2) + d8);
      pcnt++;
    }
  }
  qmm_frag::grid_wait();
  if (r >= a.rows) return;
  uint4* base = reinterpret_cast<uint4*>(streams + static_cast<uint64_t>(r) * 3u * D);
  const uint4* upd = reinterpret_cast<const uint4*>(update + static_cast<uint64_t>(r) * D);
  const uint4* ext = reinterpret_cast<const uint4*>(extra_update + static_cast<uint64_t>(r) * D);

  float4 m1a[2], m1b[2], m2a[2], m2b[2];
  float ss1 = 0.0f, ss2 = 0.0f;
  uint32_t cnt = 0u;
  for (uint32_t d8 = t; d8 < D8; d8 += 256u) {
    const uint4 uv = upd[d8];
    float4 ua = nc_bf16x4(make_uint2(uv.x, uv.y));
    float4 ub = nc_bf16x4(make_uint2(uv.z, uv.w));
    if (has_extra) {
      const uint4 ev = ext[d8];
      const float4 ea = nc_bf16x4(make_uint2(ev.x, ev.y));
      const float4 eb = nc_bf16x4(make_uint2(ev.z, ev.w));
      ua = nc_round_bf4(make_float4(ua.x + ea.x, ua.y + ea.y, ua.z + ea.z, ua.w + ea.w));
      ub = nc_round_bf4(make_float4(ub.x + eb.x, ub.y + eb.y, ub.z + eb.z, ub.w + eb.w));
    }
    const uint4 b0 = base[0u * D8 + d8];
    const uint4 b1 = base[1u * D8 + d8];
    const uint4 b2 = base[2u * D8 + d8];
    const float4 p0a = nc_bf16x4(make_uint2(b0.x, b0.y)), p0b = nc_bf16x4(make_uint2(b0.z, b0.w));
    const float4 p1a = nc_bf16x4(make_uint2(b1.x, b1.y)), p1b = nc_bf16x4(make_uint2(b1.z, b1.w));
    const float4 p2a = nc_bf16x4(make_uint2(b2.x, b2.y)), p2b = nc_bf16x4(make_uint2(b2.z, b2.w));
    const float4 s0a = nc_round_bf4(make_float4(
        fmaf(ua.x, a.ww[0], p0a.x * a.rt[0]), fmaf(ua.y, a.ww[0], p0a.y * a.rt[0]),
        fmaf(ua.z, a.ww[0], p0a.z * a.rt[0]), fmaf(ua.w, a.ww[0], p0a.w * a.rt[0])));
    const float4 s0b = nc_round_bf4(make_float4(
        fmaf(ub.x, a.ww[0], p0b.x * a.rt[0]), fmaf(ub.y, a.ww[0], p0b.y * a.rt[0]),
        fmaf(ub.z, a.ww[0], p0b.z * a.rt[0]), fmaf(ub.w, a.ww[0], p0b.w * a.rt[0])));
    const float4 s1a = nc_round_bf4(make_float4(
        fmaf(ua.x, a.ww[1], p1a.x * a.rt[1]), fmaf(ua.y, a.ww[1], p1a.y * a.rt[1]),
        fmaf(ua.z, a.ww[1], p1a.z * a.rt[1]), fmaf(ua.w, a.ww[1], p1a.w * a.rt[1])));
    const float4 s1b = nc_round_bf4(make_float4(
        fmaf(ub.x, a.ww[1], p1b.x * a.rt[1]), fmaf(ub.y, a.ww[1], p1b.y * a.rt[1]),
        fmaf(ub.z, a.ww[1], p1b.z * a.rt[1]), fmaf(ub.w, a.ww[1], p1b.w * a.rt[1])));
    const float4 s2a = nc_round_bf4(make_float4(
        fmaf(ua.x, a.ww[2], p2a.x * a.rt[2]), fmaf(ua.y, a.ww[2], p2a.y * a.rt[2]),
        fmaf(ua.z, a.ww[2], p2a.z * a.rt[2]), fmaf(ua.w, a.ww[2], p2a.w * a.rt[2])));
    const float4 s2b = nc_round_bf4(make_float4(
        fmaf(ub.x, a.ww[2], p2b.x * a.rt[2]), fmaf(ub.y, a.ww[2], p2b.y * a.rt[2]),
        fmaf(ub.z, a.ww[2], p2b.z * a.rt[2]), fmaf(ub.w, a.ww[2], p2b.w * a.rt[2])));
    base[0u * D8 + d8] = nc_pack_bf8(s0a, s0b);
    base[1u * D8 + d8] = nc_pack_bf8(s1a, s1b);
    base[2u * D8 + d8] = nc_pack_bf8(s2a, s2b);
    m1a[cnt] = nc_round_bf4(make_float4(
        fmaf(a.f1[2], s2a.x, fmaf(a.f1[1], s1a.x, a.f1[0] * s0a.x)),
        fmaf(a.f1[2], s2a.y, fmaf(a.f1[1], s1a.y, a.f1[0] * s0a.y)),
        fmaf(a.f1[2], s2a.z, fmaf(a.f1[1], s1a.z, a.f1[0] * s0a.z)),
        fmaf(a.f1[2], s2a.w, fmaf(a.f1[1], s1a.w, a.f1[0] * s0a.w))));
    m1b[cnt] = nc_round_bf4(make_float4(
        fmaf(a.f1[2], s2b.x, fmaf(a.f1[1], s1b.x, a.f1[0] * s0b.x)),
        fmaf(a.f1[2], s2b.y, fmaf(a.f1[1], s1b.y, a.f1[0] * s0b.y)),
        fmaf(a.f1[2], s2b.z, fmaf(a.f1[1], s1b.z, a.f1[0] * s0b.z)),
        fmaf(a.f1[2], s2b.w, fmaf(a.f1[1], s1b.w, a.f1[0] * s0b.w))));
    ss1 += nc_dot4(m1a[cnt], m1a[cnt]) + nc_dot4(m1b[cnt], m1b[cnt]);
    if (has_read2) {
      m2a[cnt] = nc_round_bf4(make_float4(
          fmaf(a.f2[2], s2a.x, fmaf(a.f2[1], s1a.x, a.f2[0] * s0a.x)),
          fmaf(a.f2[2], s2a.y, fmaf(a.f2[1], s1a.y, a.f2[0] * s0a.y)),
          fmaf(a.f2[2], s2a.z, fmaf(a.f2[1], s1a.z, a.f2[0] * s0a.z)),
          fmaf(a.f2[2], s2a.w, fmaf(a.f2[1], s1a.w, a.f2[0] * s0a.w))));
      m2b[cnt] = nc_round_bf4(make_float4(
          fmaf(a.f2[2], s2b.x, fmaf(a.f2[1], s1b.x, a.f2[0] * s0b.x)),
          fmaf(a.f2[2], s2b.y, fmaf(a.f2[1], s1b.y, a.f2[0] * s0b.y)),
          fmaf(a.f2[2], s2b.z, fmaf(a.f2[1], s1b.z, a.f2[0] * s0b.z)),
          fmaf(a.f2[2], s2b.w, fmaf(a.f2[1], s1b.w, a.f2[0] * s0b.w))));
      ss2 += nc_dot4(m2a[cnt], m2a[cnt]) + nc_dot4(m2b[cnt], m2b[cnt]);
    }
    cnt++;
  }
  ss1 = nc_warp_sum(ss1);
  if (has_read2) ss2 = nc_warp_sum(ss2);
  if (lane == 0u) { part1[sg] = ss1; if (has_read2) part2[sg] = ss2; }
  __syncthreads();

  const float tot1 = (part1[0] + part1[1] + part1[2] + part1[3]) + (part1[4] + part1[5] + part1[6] + part1[7]);
  const float tot2 = has_read2
      ? ((part2[0] + part2[1] + part2[2] + part2[3]) + (part2[4] + part2[5] + part2[6] + part2[7])) : 0.0f;
  const float rstd1 = rsqrtf(tot1 / static_cast<float>(D) + a.eps);
  const float rstd2 = has_read2 ? rsqrtf(tot2 / static_cast<float>(D) + a.eps) : 0.0f;

  uint4* o1 = reinterpret_cast<uint4*>(out1 + static_cast<uint64_t>(r) * D);
  uint4* o2 = reinterpret_cast<uint4*>(out2 + static_cast<uint64_t>(r) * D);
  cnt = 0u;
  for (uint32_t d8 = t; d8 < D8; d8 += 256u) {
    const float4 nw1a = w1_16 ? nc_bf16x4(make_uint2(nw1_v[cnt].x, nw1_v[cnt].y)) : nc_load_bf16x4(norm_w1 + d8 * 8u);
    const float4 nw1b = w1_16 ? nc_bf16x4(make_uint2(nw1_v[cnt].z, nw1_v[cnt].w)) : nc_load_bf16x4(norm_w1 + d8 * 8u + 4u);
    o1[d8] = nc_pack_bf8(
        make_float4(m1a[cnt].x * rstd1 * nw1a.x, m1a[cnt].y * rstd1 * nw1a.y, m1a[cnt].z * rstd1 * nw1a.z, m1a[cnt].w * rstd1 * nw1a.w),
        make_float4(m1b[cnt].x * rstd1 * nw1b.x, m1b[cnt].y * rstd1 * nw1b.y, m1b[cnt].z * rstd1 * nw1b.z, m1b[cnt].w * rstd1 * nw1b.w));
    if (has_read2) {
      const float4 nw2a = w2_16 ? nc_bf16x4(make_uint2(nw2_v[cnt].x, nw2_v[cnt].y)) : nc_load_bf16x4(norm_w2 + d8 * 8u);
      const float4 nw2b = w2_16 ? nc_bf16x4(make_uint2(nw2_v[cnt].z, nw2_v[cnt].w)) : nc_load_bf16x4(norm_w2 + d8 * 8u + 4u);
      o2[d8] = nc_pack_bf8(
          make_float4(m2a[cnt].x * rstd2 * nw2a.x, m2a[cnt].y * rstd2 * nw2a.y, m2a[cnt].z * rstd2 * nw2a.z, m2a[cnt].w * rstd2 * nw2a.w),
          make_float4(m2b[cnt].x * rstd2 * nw2b.x, m2b[cnt].y * rstd2 * nw2b.y, m2b[cnt].z * rstd2 * nw2b.z, m2b[cnt].w * rstd2 * nw2b.w));
    }
    cnt++;
  }
}
