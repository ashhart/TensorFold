// GLM-5.3's glue for lane rows in fp32: embeddings, residual adds with the next RMSNorm, SiLU times up.
#include <metal_stdlib>
using namespace metal;

struct GlueArgs {
  uint width, x_stride, y_stride, parts;
  uint part_stride, pad0, pad1, pad2;
  float eps, pad3, pad4, pad5;
};

inline float glm_glue_lanes(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}

// Row r of the hidden state from token ids[r]: E4M3 codes times the row's fp32 scale (the reference's decode).
kernel void glm_embed(const device uint* ids [[buffer(0)]], const device uchar* fp8 [[buffer(1)]],
                      const device float* scale [[buffer(2)]], constant GlueArgs& a [[buffer(3)]],
                      device float* h [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
  const uint id = ids[r];
  const float s = scale[id];
  for (uint i = t; i < a.width; i += 256) {
    const uint code = fp8[ulong(id) * a.width + i];
    const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
    h[ulong(r) * a.y_stride + i] = ((code & 0x80u) ? -v : v) * s;
  }
}

// h[r] += the parts' sum (in part order), then y[r] = w * (h[r] / rms(h[r])); parts 0 only normalizes.
kernel void glm_add_rms(device float* h [[buffer(0)]], const device float* add [[buffer(1)]],
                        const device bfloat* w [[buffer(2)]], constant GlueArgs& a [[buffer(3)]],
                        device float* y [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  device float* x = h + ulong(r) * a.x_stride;
  float s = 0.0f;
  for (uint i = t; i < a.width; i += 256) {
    float v = x[i];
    if (a.parts > 0) {
      float sum = add[ulong(r) * a.x_stride + i];
      for (uint p = 1; p < a.parts; ++p) sum += add[ulong(p) * a.part_stride + ulong(r) * a.x_stride + i];
      v += sum;
      x[i] = v;
    }
    s = fma(v, v, s);
  }
  s = glm_glue_lanes(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0; g < 8; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += 256) y[ulong(r) * a.y_stride + i] = float(w[i]) * (x[i] * rs);
}

// act[p][c] = silu(g) * u for gate at column c and up at column width + c of row p (x_stride apart).
kernel void glm_silu_mul(const device float* gu [[buffer(0)]], constant GlueArgs& a [[buffer(1)]],
                         device float* act [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
  const uint p = tg.y, c = tg.x * 256 + t;
  if (c >= a.width) return;
  const float g = gu[ulong(p) * a.x_stride + c], u = gu[ulong(p) * a.x_stride + a.width + c];
  act[ulong(p) * a.y_stride + c] = precise::divide(g, 1.0f + precise::exp(-g)) * u;
}

// Row r of dst = row idx[r] of src, `a.x` 32-bit words a row (a.y and a.z the source and destination strides).
kernel void glm_gather(const device uint* src [[buffer(0)]], const device uint* idx [[buffer(1)]],
                       constant uint4& a [[buffer(2)]], device uint* dst [[buffer(3)]],
                       uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const device uint* s = src + ulong(idx[r]) * a.y;
  for (uint i = t; i < a.x; i += 256) dst[ulong(r) * a.z + i] = s[i];
}

// Row r of the hidden state from token ids[r]: native bf16 embedding row widened to fp32.
kernel void glm_embed_bf16(const device uint* ids [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                           constant GlueArgs& a [[buffer(2)]], device float* h [[buffer(3)]],
                           uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint id = ids[r];
  for (uint i = t; i < a.width; i += 256) h[ulong(r) * a.y_stride + i] = float(w[ulong(id) * a.width + i]);
}

// Convert fp32 rows (x_stride apart) to bf16 rows (y_stride apart) for EXL3 input projections.
kernel void glm_f32_to_bf16(const device float* x [[buffer(0)]], constant GlueArgs& a [[buffer(1)]],
                            device bfloat* y [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y, c = tg.x * 256 + t;
  if (c >= a.width) return;
  y[ulong(r) * a.y_stride + c] = bfloat(x[ulong(r) * a.x_stride + c]);
}

// Unclamped SwiGLU of separate fp32 gate and up rows into bf16 activations for EXL3 down projections.
kernel void glm_exl3_silu_mul_bf16(const device float* gate [[buffer(0)]], const device float* up [[buffer(1)]],
                                   constant GlueArgs& a [[buffer(2)]], device bfloat* act [[buffer(3)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint p = tg.y, c = tg.x * 256 + t;
  if (c >= a.width) return;
  const float g = gate[ulong(p) * a.x_stride + c], u = up[ulong(p) * a.x_stride + c];
  act[ulong(p) * a.y_stride + c] = bfloat(precise::divide(g, 1.0f + precise::exp(-g)) * u);
}

// Combine topk routed EXL3 down outputs (weighted in slot order) plus the shared expert output into fp32 out.
kernel void glm_exl3_combine(const device float* z [[buffer(0)]], const device float* wts [[buffer(1)]],
                             const device float* shared_y [[buffer(2)]], constant GlueArgs& a [[buffer(3)]],
                             device float* out [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y, c = tg.x * 256 + t;
  if (c >= a.width) return;
  const uint topk = a.parts;
  float sum = shared_y[ulong(r) * a.y_stride + c];
  for (uint j = 0; j < topk; ++j) {
    sum = fma(wts[ulong(r) * topk + j], z[ulong(r * topk + j) * a.x_stride + c], sum);
  }
  out[ulong(r) * a.y_stride + c] = sum;
}

// Single-rank greedy argmax over fp32 logits[r, 0..width): highest value, lowest index on tie.
kernel void glm_argmax_1rank(const device float* logits [[buffer(0)]], constant GlueArgs& a [[buffer(1)]],
                             device uint* picks [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float best_v[8];
  threadgroup uint best_i[8];
  const device float* row = logits + ulong(r) * a.x_stride;
  float bv = -INFINITY;
  uint bi = 0;
  for (uint i = t; i < a.width; i += 256) {
    const float v = row[i];
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  for (ushort d = 16; d > 0; d >>= 1) {
    const float pv = simd_shuffle_xor(bv, d);
    const uint pi = simd_shuffle_xor(bi, d);
    if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
  }
  if (lane == 0) best_v[sg] = bv, best_i[sg] = bi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float fv = best_v[0];
    uint fi = best_i[0];
    for (uint g = 1; g < 8; ++g) {
      if (best_v[g] > fv || (best_v[g] == fv && best_i[g] < fi)) { fv = best_v[g]; fi = best_i[g]; }
    }
    picks[r] = fi;
  }
}
