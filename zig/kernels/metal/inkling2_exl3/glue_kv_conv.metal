//! Paired K and V short convolutions (static, dynamic, and segmented dynamic) in one dispatch (0 B TG).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

struct InkConvArgs { uint rows, channels; };
struct InkConvDynSeg { ulong taps, input, out; uint row0, rows; };
struct InkConvDynSegsArgs { uint n_segs, total_rows, channels; };

inline void ink2_kv_conv_static_at(
    const device bfloat* taps, const device bfloat* weight, device bfloat* out,
    uint rows, uint channels, uint c, uint r) {
  if (c >= channels || r >= rows) return;
  float sum = float(taps[size_t(r + 3u) * channels + c]);
  for (uint tap = 0u; tap < 4u; ++tap)
    sum += float(weight[size_t(c) * 4u + tap]) * float(taps[size_t(r + tap) * channels + c]);
  out[size_t(r) * channels + c] = bfloat(precise::divide(sum, precise::sqrt(5.0f)));
}

inline void ink2_kv_conv_dynamic_t(
    const device bfloat* taps, const device bfloat* input,
    const device bfloat* static_w, const device bfloat* projection,
    device bfloat* out, uint r, uint channels, uint t) {
  const device bfloat* proj_row = projection + size_t(t) * 2304u;
  const device bfloat* in_row = input + size_t(r) * 2304u;
  float dot = 0.0f;
  for (uint d = 0u; d < 2304u; d += 4u) {
    const float4 p = float4(*(const device bfloat4*)(proj_row + d));
    const float4 x = float4(*(const device bfloat4*)(in_row + d));
    dot += p.x * x.x;
    dot += p.y * x.y;
    dot += p.z * x.z;
    dot += p.w * x.w;
  }
  const float proj_t = float(bfloat(dot));
  for (uint b128 = 0u, g = 0u; b128 < channels; b128 += 128u, g += 4u) {
    const float pv[4] = {
        simd_shuffle(proj_t, ushort(g)),
        simd_shuffle(proj_t, ushort(g + 1u)),
        simd_shuffle(proj_t, ushort(g + 2u)),
        simd_shuffle(proj_t, ushort(g + 3u)),
    };
    const uint end = min(b128 + 128u, channels);
    for (uint c = b128 + t; c < end; c += 32u) {
      float sum = float(taps[size_t(r + 3u) * channels + c]);
      for (uint lag = 0u; lag < 4u; ++lag) {
        const float w = float(static_w[lag * channels + c]) + pv[lag];
        sum += w * float(taps[size_t(r + 3u - lag) * channels + c]);
      }
      out[size_t(r) * channels + c] = bfloat(precise::divide(sum, 3.0f));
    }
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_inkling2_kv_conv_static(
    const device bfloat* k_taps [[buffer(0)]], const device bfloat* k_weight [[buffer(1)]],
    device bfloat* k_out [[buffer(2)]], const device bfloat* v_taps [[buffer(3)]],
    const device bfloat* v_weight [[buffer(4)]], device bfloat* v_out [[buffer(5)]],
    constant InkConvArgs& a [[buffer(6)]], uint3 at [[thread_position_in_grid]]) {
  if (at.z >= 2u) return;
  const bool is_v = at.z != 0u;
  ink2_kv_conv_static_at(is_v ? v_taps : k_taps, is_v ? v_weight : k_weight, is_v ? v_out : k_out,
                         a.rows, a.channels, at.x, at.y);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_inkling2_kv_conv_dynamic(
    const device bfloat* k_taps [[buffer(0)]], const device bfloat* k_input [[buffer(1)]],
    const device bfloat* k_static_w [[buffer(2)]], const device bfloat* k_projection [[buffer(3)]],
    device bfloat* k_out [[buffer(4)]], const device bfloat* v_taps [[buffer(5)]],
    const device bfloat* v_input [[buffer(6)]], const device bfloat* v_static_w [[buffer(7)]],
    const device bfloat* v_projection [[buffer(8)]], device bfloat* v_out [[buffer(9)]],
    constant InkConvArgs& a [[buffer(10)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  if (tg.x >= a.rows || tg.y >= 2u) return;
  const bool is_v = tg.y != 0u;
  ink2_kv_conv_dynamic_t(is_v ? v_taps : k_taps, is_v ? v_input : k_input,
                         is_v ? v_static_w : k_static_w, is_v ? v_projection : k_projection,
                         is_v ? v_out : k_out, tg.x, a.channels, t);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_inkling2_kv_conv_dynamic_segs(
    const device InkConvDynSeg* k_segs [[buffer(0)]], const device bfloat* k_static_w [[buffer(1)]],
    const device bfloat* k_projection [[buffer(2)]], const device InkConvDynSeg* v_segs [[buffer(3)]],
    const device bfloat* v_static_w [[buffer(4)]], const device bfloat* v_projection [[buffer(5)]],
    constant InkConvDynSegsArgs& a [[buffer(6)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  if (tg.x >= a.total_rows || tg.y >= 2u) return;
  const bool is_v = tg.y != 0u;
  const device InkConvDynSeg* segs = is_v ? v_segs : k_segs;
  uint si = 0u;
  while (si + 1u < a.n_segs && tg.x >= segs[si].row0 + segs[si].rows) ++si;
  const device InkConvDynSeg& seg = segs[si];
  const uint r = tg.x - seg.row0;
  ink2_kv_conv_dynamic_t((const device bfloat*)seg.taps, (const device bfloat*)seg.input,
                         is_v ? v_static_w : k_static_w, is_v ? v_projection : k_projection,
                         (device bfloat*)seg.out, r, a.channels, t);
}
