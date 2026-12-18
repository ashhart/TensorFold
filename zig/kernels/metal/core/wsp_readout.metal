// Read-only weight-space readout (WSP) kernels for Metal: strictly const hidden rows, never steers.
#include <metal_stdlib>
using namespace metal;

struct WspParams {
  uint width;
  uint row_count;
  uint probe_count;
  uint mode;
  uint readout_only;
};

// Fixed 32-lane SIMD reduction in deterministic power-of-two order.
inline float tf_wsp_simd_reduce(float v) {
  v += simd_shuffle_down(v, 16);
  v += simd_shuffle_down(v, 8);
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

inline float tf_wsp_finalize(float dot_sum, float row_sq, float bias, float probe_norm, uint mode) {
  if (mode == 0u) return bias + dot_sum;
  if (mode == 2u) return probe_norm > 0.0f ? (dot_sum / probe_norm) : NAN;
  const float row_norm = sqrt(row_sq);
  const float denom = probe_norm * row_norm;
  if (!(denom > 0.0f)) return NAN;
  return clamp(dot_sum / denom, -1.0f, 1.0f);
}

// BF16 hidden rows [row_count, width] -> out [row_count, probe_count]; hidden rows are strictly const.
[[kernel]] void tf_wsp_readout_bf16(
    const device bfloat* rows [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device float* biases [[buffer(2)]],
    const device float* norms [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant WspParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (!p.readout_only || gid.x >= p.probe_count || gid.y >= p.row_count) return;
  const uint tid = tid2.x;
  threadgroup float sg_dot[4];
  threadgroup float sg_x2[4];
  const device bfloat* row = rows + ulong(gid.y) * ulong(p.width);
  const device float* w = weights + ulong(gid.x) * ulong(p.width);
  float acc_dot = 0.0f;
  float acc_x2 = 0.0f;
  for (uint i = tid; i < p.width; i += 128u) {
    const float xv = float(row[i]);
    acc_dot += xv * w[i];
    if (p.mode == 1u) acc_x2 += xv * xv;
  }
  acc_dot = tf_wsp_simd_reduce(acc_dot);
  if (p.mode == 1u) acc_x2 = tf_wsp_simd_reduce(acc_x2);
  if (lane == 0u) {
    sg_dot[sg] = acc_dot;
    sg_x2[sg] = acc_x2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const float total_dot = ((sg_dot[0] + sg_dot[1]) + sg_dot[2]) + sg_dot[3];
    const float total_x2 = p.mode == 1u ? (((sg_x2[0] + sg_x2[1]) + sg_x2[2]) + sg_x2[3]) : 0.0f;
    out[ulong(gid.y) * ulong(p.probe_count) + ulong(gid.x)] =
        tf_wsp_finalize(total_dot, total_x2, biases[gid.x], norms[gid.x], p.mode);
  }
}

// FP32 hidden rows [row_count, width] -> out [row_count, probe_count]; hidden rows are strictly const.
[[kernel]] void tf_wsp_readout_f32(
    const device float* rows [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device float* biases [[buffer(2)]],
    const device float* norms [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant WspParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (!p.readout_only || gid.x >= p.probe_count || gid.y >= p.row_count) return;
  const uint tid = tid2.x;
  threadgroup float sg_dot[4];
  threadgroup float sg_x2[4];
  const device float* row = rows + ulong(gid.y) * ulong(p.width);
  const device float* w = weights + ulong(gid.x) * ulong(p.width);
  float acc_dot = 0.0f;
  float acc_x2 = 0.0f;
  for (uint i = tid; i < p.width; i += 128u) {
    const float xv = row[i];
    acc_dot += xv * w[i];
    if (p.mode == 1u) acc_x2 += xv * xv;
  }
  acc_dot = tf_wsp_simd_reduce(acc_dot);
  if (p.mode == 1u) acc_x2 = tf_wsp_simd_reduce(acc_x2);
  if (lane == 0u) {
    sg_dot[sg] = acc_dot;
    sg_x2[sg] = acc_x2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const float total_dot = ((sg_dot[0] + sg_dot[1]) + sg_dot[2]) + sg_dot[3];
    const float total_x2 = p.mode == 1u ? (((sg_x2[0] + sg_x2[1]) + sg_x2[2]) + sg_x2[3]) : 0.0f;
    out[ulong(gid.y) * ulong(p.probe_count) + ulong(gid.x)] =
        tf_wsp_finalize(total_dot, total_x2, biases[gid.x], norms[gid.x], p.mode);
  }
}
