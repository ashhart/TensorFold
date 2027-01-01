// Lossless BF16/FP32 adapters connecting NemoChonk to core FITQ 2.0 Metal 3.2 kernels.
#pragma clang fp contract(off)
#include "nc_common.h"

struct Fq2BridgeArgs {
  uint rows;
  uint n;
  uint src_stride;
  uint dst_stride;
  uint col_off;
  uint top_k;
  float eps;
  float clamp_scale;
};

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_bf16_to_f32(const device bfloat* src [[buffer(0)]],
                        device float* dst [[buffer(1)]],
                        constant Fq2BridgeArgs& a [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
  const uint total = a.rows * a.n;
  if (gid >= total) return;
  const uint r = gid / a.n;
  const uint c = gid % a.n;
  dst[gid] = float(src[ulong(r) * a.src_stride + a.col_off + c]);
}

// Fused BF16 -> [cr2->bf] -> sign_in -> FWHT128 -> FP32; bit-exact, drops 1-2 barriers.
[[kernel, max_total_threads_per_threadgroup(32)]]
void nc_fq2_bf16_rot128_in(const device bfloat* src [[buffer(0)]],
                           const device uint* sign_in [[buffer(1)]],
                           device float* dst [[buffer(2)]],
                           constant Fq2BridgeArgs& a [[buffer(3)]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint2 tg [[threadgroup_position_in_grid]]) {
  const uint k = a.n;
  const uint k_blocks = k >> 7u;
  const uint kb = tg.x;
  const uint r = tg.y;
  const bool valid = (kb < k_blocks) && (r < a.rows);
  const uint base = kb << 7u;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (valid) {
    const ulong srow = ulong(r) * a.src_stride + a.col_off;
    const bool has_si = (a.top_k != 0u);
    const bool do_cr2 = (a.clamp_scale > 0.0f);
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      float val = float(src[srow + c]);
      if (do_cr2) val = float(bfloat(nc_clamped_relu2(val, a.clamp_scale)));
      if (has_si && ((sign_in[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
      v[q] = val;
    }
  }
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint q = 0u; q < 4u; ++q) {
      const float peer = simd_shuffle_xor(v[q], ushort(d));
      v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
    }
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
  if (valid) {
    const float inv_sqrt128 = 0.08838834764831845f;
    const ulong drow = ulong(r) * k + base + lane;
    dst[drow + 0u] = v[0] * inv_sqrt128;
    dst[drow + 32u] = v[1] * inv_sqrt128;
    dst[drow + 64u] = v[2] * inv_sqrt128;
    dst[drow + 96u] = v[3] * inv_sqrt128;
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_clamped_relu2_bf16(device bfloat* x [[buffer(0)]],
                               constant Fq2BridgeArgs& a [[buffer(1)]],
                               uint gid [[thread_position_in_grid]]) {
  const uint total = a.rows * a.n;
  if (gid >= total) return;
  const float v = float(x[gid]);
  x[gid] = bfloat(nc_clamped_relu2(v, a.clamp_scale));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_scatter_rows_bf16(const device bfloat* src [[buffer(0)]],
                              device bfloat* dst [[buffer(1)]],
                              constant Fq2BridgeArgs& a [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
  const uint total = a.rows * a.n;
  if (gid >= total) return;
  const uint r = gid / a.n;
  const uint c = gid % a.n;
  dst[ulong(r) * a.dst_stride + a.col_off + c] = src[gid];
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_combine_norm(const device bfloat* xout [[buffer(0)]],
                         const device float* tw [[buffer(1)]],
                         const device bfloat* norm_w [[buffer(2)]],
                         device bfloat* ynorm [[buffer(3)]],
                         constant Fq2BridgeArgs& a [[buffer(4)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const uint n = a.n;
  const uint tk = a.top_k;
  const ulong row_slot = ulong(r) * tk;
  float ss = 0.0f;
  for (uint d = t; d < n; d += 256u) {
    float s = 0.0f;
    for (uint k = 0u; k < tk; ++k) {
      const float x = float(xout[(row_slot + k) * n + d]);
      s = fma(tw[row_slot + k], x, s);
    }
    const float v = float(bfloat(s));
    ynorm[ulong(r) * n + d] = bfloat(v);
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float inv = rsqrt(tot / float(n) + a.eps);
  for (uint d = t; d < n; d += 256u) {
    const float v = float(ynorm[ulong(r) * n + d]);
    ynorm[ulong(r) * n + d] = bfloat(v * inv * float(norm_w[d]));
  }
}

// Fused exact combine_norm + optional sign_in + FWHT128 -> FP32 (eliminates standalone rot128 + barrier).
[[kernel, max_total_threads_per_threadgroup(256)]]
void nc_fq2_combine_norm_rot128(const device bfloat* xout [[buffer(0)]],
                                const device float* tw [[buffer(1)]],
                                const device bfloat* norm_w [[buffer(2)]],
                                const device uint* sign_in [[buffer(3)]],
                                device bfloat* ynorm [[buffer(4)]],
                                device float* dst_rot [[buffer(5)]],
                                constant Fq2BridgeArgs& a [[buffer(6)]],
                                uint r [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const uint n = a.n;
  const uint tk = a.top_k;
  const ulong row_slot = ulong(r) * tk;
  float ss = 0.0f;
  for (uint d = t; d < n; d += 256u) {
    float s = 0.0f;
    for (uint k = 0u; k < tk; ++k) {
      const float x = float(xout[(row_slot + k) * n + d]);
      s = fma(tw[row_slot + k], x, s);
    }
    const float v = float(bfloat(s));
    ynorm[ulong(r) * n + d] = bfloat(v);
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float inv = rsqrt(tot / float(n) + a.eps);
  for (uint d = t; d < n; d += 256u) {
    const float v = float(ynorm[ulong(r) * n + d]);
    ynorm[ulong(r) * n + d] = bfloat(v * inv * float(norm_w[d]));
  }
  threadgroup_barrier(mem_flags::mem_device);
  const uint n_blocks = n >> 7u;
  const bool has_si = (a.src_stride != 0u);
  const float inv_sqrt128 = 0.08838834764831845f;
  for (uint kb = sg; kb < n_blocks; kb += 8u) {
    const uint base = kb << 7u;
    float v[4];
    for (uint q = 0u; q < 4u; ++q) {
      const uint c = base + lane + 32u * q;
      float val = float(ynorm[ulong(r) * n + c]);
      if (has_si && ((sign_in[c >> 5u] >> (c & 31u)) & 1u) != 0u) val = -val;
      v[q] = val;
    }
    for (uint d = 1u; d < 32u; d <<= 1u) {
      for (uint q = 0u; q < 4u; ++q) {
        const float peer = simd_shuffle_xor(v[q], ushort(d));
        v[q] = (lane & d) ? (peer - v[q]) : (v[q] + peer);
      }
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    const ulong drow = ulong(r) * n + base + lane;
    dst_rot[drow + 0u] = (a0 + a2) * inv_sqrt128;
    dst_rot[drow + 32u] = (a1 + a3) * inv_sqrt128;
    dst_rot[drow + 64u] = (a0 - a2) * inv_sqrt128;
    dst_rot[drow + 96u] = (a1 - a3) * inv_sqrt128;
  }
}
