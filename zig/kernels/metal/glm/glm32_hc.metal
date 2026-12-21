// GLM-5.3-Flash opt-in float32 hyper-connection stream, mix, Sinkhorn split and expand kernels.
#include <metal_stdlib>
using namespace metal;

constant constexpr int HC_S = 4;
constant constexpr int HC_MIX = 24;
constant constexpr int HC_PARTS = 25;

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_streams_f32(const device float* h [[buffer(0)]], device float* x [[buffer(1)]],
                              constant uint2& dims [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 256u + tid;
  const uint r = tg.y;
  if (d >= dims.x || r >= dims.y) return;
  const float v = h[size_t(r) * dims.x + d];
  for (uint s = 0u; s < 4u; ++s) x[(size_t(r) * 4u + s) * dims.x + d] = v;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_stream_mean_f32(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                                  constant uint2& dims [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 256u + tid;
  const uint r = tg.y;
  if (d >= dims.x || r >= dims.y) return;
  const device float* xr = x + size_t(r) * 4u * dims.x + d;
  const float raw = ((xr[0] + xr[dims.x]) + xr[2u * dims.x]) + xr[3u * dims.x];
  y[size_t(r) * dims.x + d] = raw * 0.25f;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_hc_expand_f32(const device float* xold [[buffer(0)]], const device float* branch [[buffer(1)]],
                                const device float* post [[buffer(2)]], const device float* comb [[buffer(3)]],
                                device float* xnew [[buffer(4)]], constant uint2& dims [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 256u + tid;
  const uint r = tg.y;
  const uint D = dims.x;
  if (d >= D || r >= dims.y) return;
  const device float* xo = xold + size_t(r) * 4u * D;
  const device float* c = comb + size_t(r) * 16u;
  const float bv = branch[size_t(r) * D + d];
  const float x0 = xo[d], x1 = xo[D + d], x2 = xo[2u * D + d], x3 = xo[3u * D + d];
  for (uint s = 0u; s < 4u; ++s) {
    const float y = post[size_t(r) * 4u + s] * bv;
    float mm = c[0u * 4u + s] * x0;
    mm += c[1u * 4u + s] * x1;
    mm += c[2u * 4u + s] * x2;
    mm += c[3u * 4u + s] * x3;
    xnew[(size_t(r) * 4u + s) * D + d] = y + mm;
  }
}

struct Glm32HcArgs {
  uint rows, hidden, slices, sinkhorn;
  float eps, hc_eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_hc_mix_f32(const device float* x [[buffer(0)]], const device uint4* fnp [[buffer(1)]],
                             device float* part [[buffer(2)]], constant Glm32HcArgs& a [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8][HC_PARTS];
  const uint j = tg.x, r = tg.y;
  if (j >= a.slices || r >= a.rows) return;
  const size_t F = size_t(4u) * a.hidden;
  const device float* xr = x + size_t(r) * F + size_t(j) * 1024u + 4u * tid;
  float vals[4];
  float ss = 0.0f;
  for (int tn = 0; tn < 4; ++tn) {
    vals[tn] = xr[tn];
    ss += vals[tn] * vals[tn];
  }
  float acc[HC_PARTS];
  for (uint og = 0u; og < 6u; ++og) {
    const device uint4* w = fnp + (size_t(og * 8u + sg) * 32u + lane) * a.slices * 2u + j * 2u;
    float inter[4][4];
    for (int h = 0; h < 2; ++h) {
      const uint4 v = w[h];
      const uint words[4] = {v.x, v.y, v.z, v.w};
      for (int k = 0; k < 4; ++k) {
        const int e = h * 8 + k * 2;
        inter[e / 4][e % 4] = as_type<float>(words[k] << 16);
        inter[(e + 1) / 4][(e + 1) % 4] = as_type<float>(words[k] & 0xffff0000u);
      }
    }
    for (int tm = 0; tm < 4; ++tm) {
      float sum = 0.0f;
      for (int tn = 0; tn < 4; ++tn) sum += inter[tm][tn] * vals[tn];
      acc[og * 4u + tm] = sum;
    }
  }
  acc[HC_MIX] = ss;
  for (int i = 0; i < HC_PARTS; ++i) {
    const float v = simd_sum(acc[i]);
    if (lane == 0u) red[sg][i] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < uint(HC_PARTS)) {
    float s = red[0][tid];
    for (int k = 1; k < 8; ++k) s += red[k][tid];
    part[(size_t(r) * a.slices + j) * HC_PARTS + tid] = s;
  }
}

inline float4 glm32_hc_col4(float4 v) {
  v += simd_shuffle_xor(v, ushort(1));
  return v + simd_shuffle_xor(v, ushort(2));
}

inline float glm32_hc_mix_lane(const device float* part, uint r, uint slices, uint hidden, uint lane, float eps) {
  float a = 0.0f;
  if (lane < uint(HC_PARTS)) {
    const device float* p = part + size_t(r) * slices * HC_PARTS + lane;
    a = p[0];
    for (uint j = 1u; j < slices; ++j) a += p[size_t(j) * HC_PARTS];
  }
  const float sq = simd_shuffle(a, ushort(HC_MIX));
  return a * metal::precise::rsqrt(sq / float(4u * hidden) + eps);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_hc_split_f32(const device float* x [[buffer(0)]], const device float* part [[buffer(1)]],
                               const device float* scale [[buffer(2)]], const device float* basev [[buffer(3)]],
                               const device bfloat* normw [[buffer(4)]], device float* normed [[buffer(5)]],
                               device float* post_out [[buffer(6)]], device float* comb_out [[buffer(7)]],
                               constant Glm32HcArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x;
  if (r >= a.rows) return;
  const uint llane = metal::min(lane, 3u);
  if (tg.y == 1u) {
    if (sg != 0u) return;
    const float mix = glm32_hc_mix_lane(part, r, a.slices, a.hidden, lane, a.eps);
    const float active = (lane < 4u) ? 1.0f : 0.0f;
    const float post_z = simd_shuffle(mix, ushort(4u + llane)) * scale[1] + basev[4u + llane];
    const float post_v = 2.0f / (1.0f + metal::precise::exp(-post_z));
    if (lane < 4u) post_out[size_t(r) * 4u + lane] = post_v;
    const uint bo = 8u + llane * 4u;
    const float4 m4 = float4(simd_shuffle(mix, ushort(bo)), simd_shuffle(mix, ushort(bo + 1u)),
                             simd_shuffle(mix, ushort(bo + 2u)), simd_shuffle(mix, ushort(bo + 3u)));
    const float4 bv = float4(basev[bo], basev[bo + 1u], basev[bo + 2u], basev[bo + 3u]);
    const float4 v = (m4 * scale[2] + bv) * active;
    float rm = (isnan(v.x) || isnan(v.y)) ? NAN : metal::max(v.x, v.y);
    rm = (isnan(rm) || isnan(v.z)) ? NAN : metal::max(rm, v.z);
    rm = (isnan(rm) || isnan(v.w)) ? NAN : metal::max(rm, v.w);
    const float4 e = metal::precise::exp(v - rm) * active;
    float4 rr = e * (1.0f / (e.x + e.y + e.z + e.w + a.hc_eps)) + a.hc_eps * active;
    rr *= 1.0f / (glm32_hc_col4(rr) + a.hc_eps);
    for (uint iter = 1u; iter < a.sinkhorn; ++iter) {
      rr *= (1.0f / (rr.x + rr.y + rr.z + rr.w + a.hc_eps)) * active;
      rr *= 1.0f / (glm32_hc_col4(rr) + a.hc_eps);
    }
    if (lane < 4u) {
      device float* co = comb_out + size_t(r) * 16u + lane * 4u;
      co[0] = rr.x; co[1] = rr.y; co[2] = rr.z; co[3] = rr.w;
    }
    return;
  }
  threadgroup float red[8];
  const float mix = glm32_hc_mix_lane(part, r, a.slices, a.hidden, lane, a.eps);
  const float pre_v = 1.0f / (1.0f + metal::precise::exp(-(mix * scale[0] + basev[llane]))) + a.hc_eps;
  const float p0 = simd_shuffle(pre_v, 0), p1 = simd_shuffle(pre_v, 1);
  const float p2 = simd_shuffle(pre_v, 2), p3 = simd_shuffle(pre_v, 3);
  const device float* xs = x + size_t(r) * 4u * a.hidden;
  float sq = 0.0f;
  for (uint d = tid; d < a.hidden; d += 256u) {
    const float xc = p0 * xs[d] + p1 * xs[a.hidden + d] + p2 * xs[2u * a.hidden + d] + p3 * xs[3u * a.hidden + d];
    sq += xc * xc;
  }
  sq = simd_sum(sq);
  if (lane == 0u) red[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = metal::precise::rsqrt(simd_sum(lane < 8u ? red[lane] : 0.0f) / float(a.hidden) + a.eps);
  for (uint d = tid; d < a.hidden; d += 256u) {
    const float xc = p0 * xs[d] + p1 * xs[a.hidden + d] + p2 * xs[2u * a.hidden + d] + p3 * xs[3u * a.hidden + d];
    normed[size_t(r) * a.hidden + d] = (xc * inv) * float(normw[d]);
  }
}
