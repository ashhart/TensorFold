// Vectorized multi-row DeepSeek-V4.1 router gate: 4 warps/TG, ushort4 loads, 0 TG mem, bf16 & f16 weights.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_GATE_CTL
#define TF_GATE_CTL 0
#endif

struct TfGateFastArgs {
  uint rows, k, n, x_stride, bf16_w;
};
static_assert(sizeof(TfGateFastArgs) == 20, "TfGateFastArgs ABI mismatch");

inline float tf_gf_bf(ushort x) { return as_type<float>(uint(x) << 16u); }

inline float4 tf_gf_fma(float4 x, float4 w, float4 acc) {
  const float4 r = fma(x, w, acc);
  return TF_GATE_CTL == 2 ? float4(half4(r)) : r;
}

template <uint R>
inline void tf_gate_fast_body(const device ushort* x, const device ushort* w, device float* y,
                              constant TfGateFastArgs& d, uint2 tg, uint sg, uint lane) {
  const uint col = tg.x * 4u + sg;
  const uint row0 = tg.y * R;
  if (col >= d.n || row0 >= d.rows) return;
  const uint nr = min(R, d.rows - row0);
  const device ushort* wr = w + ulong(col) * d.k;
  const device ushort* xr[R];
  for (uint r = 0u; r < R; ++r) xr[r] = x + ulong(row0 + min(r, nr - 1u)) * d.x_stride;
  float4 acc[R];
  for (uint r = 0u; r < R; ++r) acc[r] = float4(0.0f);
  const uint k_vec_full = d.k & ~255u;
  const uint k_vec = (TF_GATE_CTL == 1 && k_vec_full >= 256u) ? (k_vec_full - 256u) : k_vec_full;
  const uint use_bf16 = TF_GATE_CTL == 3 ? (d.bf16_w ^ 1u) : d.bf16_w;
  if (use_bf16) {
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
      const uint4 wq = *(const device uint4*)(wr + k);
      const float4 wv0 = float4(tf_gf_bf(wq.x & 0xFFFFu), tf_gf_bf(wq.x >> 16u), tf_gf_bf(wq.y & 0xFFFFu), tf_gf_bf(wq.y >> 16u));
      const float4 wv1 = float4(tf_gf_bf(wq.z & 0xFFFFu), tf_gf_bf(wq.z >> 16u), tf_gf_bf(wq.w & 0xFFFFu), tf_gf_bf(wq.w >> 16u));
      for (uint r = 0u; r < R; ++r) {
        const uint4 xq = *(const device uint4*)(xr[r] + k);
        const float4 xv0 = float4(tf_gf_bf(xq.x & 0xFFFFu), tf_gf_bf(xq.x >> 16u), tf_gf_bf(xq.y & 0xFFFFu), tf_gf_bf(xq.y >> 16u));
        const float4 xv1 = float4(tf_gf_bf(xq.z & 0xFFFFu), tf_gf_bf(xq.z >> 16u), tf_gf_bf(xq.w & 0xFFFFu), tf_gf_bf(xq.w >> 16u));
        acc[r] = tf_gf_fma(xv0, wv0, acc[r]);
        acc[r] = tf_gf_fma(xv1, wv1, acc[r]);
      }
    }
    if (TF_GATE_CTL != 1) {
      for (uint k = k_vec_full + lane; k < d.k; k += 32u) {
        const float wv = tf_gf_bf(wr[k]);
        for (uint r = 0u; r < R; ++r) acc[r].x = fma(tf_gf_bf(xr[r][k]), wv, acc[r].x);
      }
    }
  } else {
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
      const uint4 wq = *(const device uint4*)(wr + k);
      const float4 wv0 = float4(as_type<half4>(wq.xy));
      const float4 wv1 = float4(as_type<half4>(wq.zw));
      for (uint r = 0u; r < R; ++r) {
        const uint4 xq = *(const device uint4*)(xr[r] + k);
        const float4 xv0 = float4(tf_gf_bf(xq.x & 0xFFFFu), tf_gf_bf(xq.x >> 16u), tf_gf_bf(xq.y & 0xFFFFu), tf_gf_bf(xq.y >> 16u));
        const float4 xv1 = float4(tf_gf_bf(xq.z & 0xFFFFu), tf_gf_bf(xq.z >> 16u), tf_gf_bf(xq.w & 0xFFFFu), tf_gf_bf(xq.w >> 16u));
        acc[r] = tf_gf_fma(xv0, wv0, acc[r]);
        acc[r] = tf_gf_fma(xv1, wv1, acc[r]);
      }
    }
    if (TF_GATE_CTL != 1) {
      for (uint k = k_vec_full + lane; k < d.k; k += 32u) {
        const float wv = float(as_type<half>(wr[k]));
        for (uint r = 0u; r < R; ++r) acc[r].x = fma(tf_gf_bf(xr[r][k]), wv, acc[r].x);
      }
    }
  }
  for (uint r = 0u; r < R; ++r) {
    if (r >= nr) break;
    const float s = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));
    if (lane == 0u) y[ulong(row0 + r) * d.n + col] = s;
  }
  if (TF_GATE_CTL == 4 && tg.y == 0u && col == 0u && lane == 0u) {
    y[ulong(d.rows) * d.n] = 1.0f;
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void dsv41_gate_fast_r1(
    const device ushort* x [[buffer(0)]], const device ushort* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant TfGateFastArgs& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  tf_gate_fast_body<1>(x, w, y, d, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void dsv41_gate_fast_r2(
    const device ushort* x [[buffer(0)]], const device ushort* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant TfGateFastArgs& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  tf_gate_fast_body<2>(x, w, y, d, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void dsv41_gate_fast_r4(
    const device ushort* x [[buffer(0)]], const device ushort* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant TfGateFastArgs& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  tf_gate_fast_body<4>(x, w, y, d, tg, sg, lane);
}
