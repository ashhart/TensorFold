// DeepSeek V4.1 M5+ lossless vectorized decode hcmix_part: 128T uint4+float4 sharing X across 4 FN rows.
#include <metal_stdlib>
using namespace metal;

struct TfDtHcArgs {
  uint dim, rows, iters;
  float eps, hc_eps, alpha;
};

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_hcmix_part_turbo(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]],
    device float* P [[buffer(2)]], constant TfDtHcArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tg.x, ks = tg.y, r = tg.z;
  if (r >= a.rows || blk >= 7u || ks >= 8u) return;
  const uint d8 = a.dim >> 3u;
  const uint per = (d8 + 7u) >> 3u;
  const uint lo = ks * per;
  const uint hi = min(lo + per, d8);
  const device uint4* xr = (const device uint4*)(X + ulong(r) * a.dim);
  threadgroup float red[4][4];
  if (blk < 6u) {
    const uint m0 = blk * 4u;
    const device float4* f0 = (const device float4*)(FN + ulong(m0) * a.dim);
    const device float4* f1 = (const device float4*)(FN + ulong(m0 + 1u) * a.dim);
    const device float4* f2 = (const device float4*)(FN + ulong(m0 + 2u) * a.dim);
    const device float4* f3 = (const device float4*)(FN + ulong(m0 + 3u) * a.dim);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = lo + sg * 32u + lane; i < hi; i += 128u) {
      const uint4 xv = xr[i];
      const float4 x0 = float4(float2(as_type<bfloat2>(xv[0])), float2(as_type<bfloat2>(xv[1])));
      const float4 x1 = float4(float2(as_type<bfloat2>(xv[2])), float2(as_type<bfloat2>(xv[3])));
      const uint j = i * 2u;
      s0 += dot(x0, f0[j]) + dot(x1, f0[j + 1u]);
      s1 += dot(x0, f1[j]) + dot(x1, f1[j + 1u]);
      s2 += dot(x0, f2[j]) + dot(x1, f2[j + 1u]);
      s3 += dot(x0, f3[j]) + dot(x1, f3[j + 1u]);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0u) { red[0][sg] = s0; red[1][sg] = s1; red[2][sg] = s2; red[3][sg] = s3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
      P[(ulong(r) * 25u + m0 + lane) * 8u + ks] = (red[lane][0] + red[lane][1]) + (red[lane][2] + red[lane][3]);
    }
  } else {
    float sq = 0.0f;
    for (uint i = lo + sg * 32u + lane; i < hi; i += 128u) {
      const uint4 xv = xr[i];
      const float4 x0 = float4(float2(as_type<bfloat2>(xv[0])), float2(as_type<bfloat2>(xv[1])));
      const float4 x1 = float4(float2(as_type<bfloat2>(xv[2])), float2(as_type<bfloat2>(xv[3])));
      sq += dot(x0, x0) + dot(x1, x1);
    }
    sq = simd_sum(sq);
    if (lane == 0u) red[0][sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
      P[(ulong(r) * 25u + 24u) * 8u + ks] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
    }
  }
}
