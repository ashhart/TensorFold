// Batched 128-point normalized Sylvester Hadamard transforms for EXL3 quantization (in-place or out-of-place).
#include <metal_stdlib>
using namespace metal;

struct TfExl3qFwhtArgs {
  uint k;          // Number of rows (multiple of 128 for tf_exl3q_fwht_cols).
  uint n;          // Number of columns (multiple of 128 for tf_exl3q_fwht_rows), row stride in floats.
  uint scale_mode; // 0 = none, 1 = pre-mul by scale[i], 2 = pre-div by scale[i], 3 = post-mul by scale[i].
  uint _pad;       // Reserved (0).
};

// Lane l holds indices l, l+32, l+64, l+96; exact 7-stage Sylvester butterfly matching tf_exl3_hadamard.
inline void tf_exl3q_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d *= 2u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

// Lane l holds contiguous float4 [4*l + 0..3]; runs bit stages 0..6 in identical order to tf_exl3q_hadamard (bit-exact).
inline void tf_exl3q_hadamard_vec4(thread float4& v, uint lane) {
  const float a = v.x + v.y;
  const float b = v.x - v.y;
  const float c = v.z + v.w;
  const float d = v.z - v.w;
  v = float4(a + c, b + d, a - c, b - d);
  for (uint s = 1u; s < 32u; s *= 2u) {
    const float4 peer = simd_shuffle_xor(v, ushort(s));
    v = (lane & s) ? (peer - v) : (v + peer);
  }
}

inline float tf_exl3q_pre_scale(float v, const device float* scale, uint idx, uint mode) {
  if (mode == 1u) return v * scale[idx];
  if (mode == 2u) {
    const float s = scale[idx];
    return (s != 0.0f) ? (v / s) : 0.0f;
  }
  return v;
}

inline float tf_exl3q_post_scale(float v, const device float* scale, uint idx, uint mode) {
  return (mode == 3u) ? (v * scale[idx]) : v;
}

// Batched 128-pt FWHT along columns (stride 1). Grid: (N / 128, K, 1), TG: (32, 1, 1). Safe in-place (src == dst).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3q_fwht_rows(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    constant TfExl3qFwhtArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.k || base + 128u > a.n) return;
  const ulong row_off = ulong(row) * ulong(a.n);
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    v[j] = tf_exl3q_pre_scale(src[row_off + col], scale, col, a.scale_mode);
  }
  tf_exl3q_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    dst[row_off + col] = tf_exl3q_post_scale(v[j] * 0.08838834764831845f, scale, col, a.scale_mode);
  }
}

// High-occupancy 8-row/TG 128-pt FWHT along columns with float4 coalesced I/O. Grid: (N / 128, (K + 7) / 8, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_fwht_rows_256(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    constant TfExl3qFwhtArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y * 8u + sg;
  const uint base = tg.x * 128u;
  if (row >= a.k || base + 128u > a.n) return;
  const ulong row_off = ulong(row) * ulong(a.n) + ulong(base);
  float4 v = ((const device float4*)(src + row_off))[lane];
  if (a.scale_mode == 1u) {
    v *= ((const device float4*)(scale + base))[lane];
  } else if (a.scale_mode == 2u) {
    const float4 s4 = ((const device float4*)(scale + base))[lane];
    v = select(float4(0.0f), v / s4, s4 != float4(0.0f));
  }
  tf_exl3q_hadamard_vec4(v, lane);
  v *= 0.08838834764831845f;
  if (a.scale_mode == 3u) {
    v *= ((const device float4*)(scale + base))[lane];
  }
  ((device float4*)(dst + row_off))[lane] = v;
}

// Batched 128-pt FWHT along rows (stride N), 128x32 XOR-swizzled tile (16,384 B exact -> 2 TGs/core).
// Grid: ((N + 31) / 32, K / 128, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_fwht_cols(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    constant TfExl3qFwhtArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint col_base = tg.x * 32u;
  const uint row_base = tg.y * 128u;
  if (row_base + 128u > a.k || col_base >= a.n) return;

  threadgroup float tile[128][32];
  const uint col = col_base + lane;
  const bool col_ok = col < a.n;
  for (uint i = 0u; i < 16u; ++i) {
    const uint r = sg + i * 8u;
    float val = col_ok ? src[ulong(row_base + r) * ulong(a.n) + col] : 0.0f;
    val = tf_exl3q_pre_scale(val, scale, row_base + r, a.scale_mode);
    tile[r][lane ^ (r & 31u)] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint m = 0u; m < 4u; ++m) {
    const uint cc = sg + m * 8u;
    if (col_base + cc < a.n) {
      const uint sw = cc ^ lane;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = tile[lane + 32u * j][sw];
      tf_exl3q_hadamard(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint r = lane + 32u * j;
        tile[r][sw] = tf_exl3q_post_scale(v[j] * 0.08838834764831845f, scale, row_base + r, a.scale_mode);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (col_ok) {
    for (uint i = 0u; i < 16u; ++i) {
      const uint r = sg + i * 8u;
      dst[ulong(row_base + r) * ulong(a.n) + col] = tile[r][lane ^ (r & 31u)];
    }
  }
}
