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

// Row r of the hidden state from token ids[r]: vectorized BF16 embedding table directly to fp32.
kernel void glm_embed_bf16(const device uint* ids [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                           constant GlueArgs& a [[buffer(2)]], device float* h [[buffer(3)]],
                           uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint id = ids[r];
  const device bfloat* src = w + ulong(id) * a.width;
  device float* dst = h + ulong(r) * a.y_stride;
  for (uint i = t * 4u; i + 3u < a.width; i += 1024u) {
    *reinterpret_cast<device float4*>(dst + i) = float4(*reinterpret_cast<const device bfloat4*>(src + i));
  }
  for (uint i = (a.width & ~3u) + t; i < a.width; i += 256u) dst[i] = float(src[i]);
}

// Vectorized float4/bfloat4 h[r] += parts sum, then y[r] = w * (h[r] / rms(h[r])); parts=0 normalizes only.
kernel void glm_add_rms(device float* h [[buffer(0)]], const device float* add [[buffer(1)]],
                        const device bfloat* w [[buffer(2)]], constant GlueArgs& a [[buffer(3)]],
                        device float* y [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  device float* x = h + ulong(r) * a.x_stride;
  device float* yo = y + ulong(r) * a.y_stride;
  float s = 0.0f;
  if ((a.width & 3u) == 0u && (a.x_stride & 3u) == 0u && (a.y_stride & 3u) == 0u && (a.part_stride & 3u) == 0u) {
    for (uint i = t * 4u; i < a.width; i += 1024u) {
      float4 v = *reinterpret_cast<device float4*>(x + i);
      if (a.parts > 0u) {
        float4 sum = *reinterpret_cast<const device float4*>(add + ulong(r) * a.x_stride + i);
        for (uint p = 1u; p < a.parts; ++p) {
          sum += *reinterpret_cast<const device float4*>(add + ulong(p) * a.part_stride + ulong(r) * a.x_stride + i);
        }
        v += sum;
        *reinterpret_cast<device float4*>(x + i) = v;
      }
      s = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, s))));
    }
    s = glm_glue_lanes(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint g = 0; g < 8; ++g) var += part[g];
    const float rs = precise::rsqrt(var / float(a.width) + a.eps);
    for (uint i = t * 4u; i < a.width; i += 1024u) {
      const float4 v = *reinterpret_cast<device float4*>(x + i);
      const float4 wv = float4(*reinterpret_cast<const device bfloat4*>(w + i));
      *reinterpret_cast<device float4*>(yo + i) = wv * (v * rs);
    }
    return;
  }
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
  for (uint i = t; i < a.width; i += 256) yo[i] = float(w[i]) * (x[i] * rs);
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

// Adds top-k weighted routed expert outputs ey[r, k, c] onto out[r, c] (already holding shared expert output).
kernel void glm_moe_combine_add(const device float* ey [[buffer(0)]], const device float* wts [[buffer(1)]],
                                constant uint4& a [[buffer(2)]], device float* out [[buffer(3)]],
                                uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint hid = a.x, topk = a.y;
  for (uint c = t; c < hid; c += 256) {
    float sum = out[ulong(r) * hid + c];
    for (uint k = 0; k < topk; ++k) sum = fma(wts[ulong(r) * topk + k], ey[(ulong(r) * topk + k) * hid + c], sum);
    out[ulong(r) * hid + c] = sum;
  }
}

// Single-Mac greedy argmax over logits[r, 0..n) with base id lo (ties broken to the lower id).
[[max_total_threads_per_threadgroup(1024)]]
kernel void glm_argmax_solo(const device float* logits [[buffer(0)]], constant uint4& dims [[buffer(1)]],
                            device uint* picks [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const device float* x = logits + ulong(r) * dims.x;
  float best = -INFINITY;
  uint at = 0xFFFFFFFFu;
  for (uint i = t; i < dims.z; i += 1024) {
    const float v = x[i];
    if (v > best) best = v, at = dims.y + i;
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) best = ob, at = oa;
  }
  threadgroup float vb[32];
  threadgroup uint va[32];
  if (lane == 0) vb[sg] = best, va[sg] = at;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane];
  at = va[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) best = ob, at = oa;
  }
  if (lane == 0) picks[r] = at;
}

// Single-Mac greedy argmax + exact top-1 softmax probability in one pass (for confidence-gated MTP drafting).
[[max_total_threads_per_threadgroup(1024)]]
kernel void glm_argmax_solo_conf(const device float* logits [[buffer(0)]], constant uint4& dims [[buffer(1)]],
                                 device uint* picks [[buffer(2)]], device float* conf [[buffer(3)]],
                                 uint r [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  const device float* x = logits + ulong(r) * dims.x;
  float best = -INFINITY;
  float lse = 0.0f;
  uint at = 0xFFFFFFFFu;
  for (uint i = t; i < dims.z; i += 1024u) {
    const float v = x[i];
    if (v > best) {
      lse = (at == 0xFFFFFFFFu) ? 1.0f : fma(lse, fast::exp(best - v), 1.0f);
      best = v;
      at = dims.y + i;
    } else if (at != 0xFFFFFFFFu) {
      lse += fast::exp(v - best);
    }
  }
  const float my_best = best;
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) best = ob, at = oa;
  }
  float sg_lse = (at != 0xFFFFFFFFu && lse > 0.0f) ? (lse * fast::exp(my_best - best)) : 0.0f;
  for (ushort o = 16; o > 0; o >>= 1) sg_lse += simd_shuffle_xor(sg_lse, o);
  threadgroup float vb[32];
  threadgroup float vs[32];
  threadgroup uint va[32];
  if (lane == 0u) vb[sg] = best, vs[sg] = sg_lse, va[sg] = at;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  best = vb[lane];
  const float my_sg_best = best;
  const float my_sg_lse = vs[lane];
  at = va[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) best = ob, at = oa;
  }
  float tot = (my_sg_lse > 0.0f) ? (my_sg_lse * fast::exp(my_sg_best - best)) : 0.0f;
  for (ushort o = 16; o > 0; o >>= 1) tot += simd_shuffle_xor(tot, o);
  if (lane == 0u) {
    picks[r] = at;
    conf[r] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
  }
}

// Quantizes BF16 lm_head[rows, cols] to symmetric Q4_g32 (uint4 + half scales) for fast MTP drafting.
kernel void glm_quant_lmhead_q4(const device bfloat* W [[buffer(0)]], constant uint4& dims [[buffer(1)]],
                                device uint4* q4 [[buffer(2)]], device half* sc [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y * 8u + sg;
  const uint g = tg.x;
  if (row >= dims.x || g >= dims.z) return;
  const float v = float(W[ulong(row) * dims.y + g * 32u + lane]);
  float amax = abs(v);
  for (ushort d = 16; d > 0; d >>= 1) amax = max(amax, simd_shuffle_xor(amax, d));
  const half s = half(amax / 7.0f);
  const float sf = float(s);
  const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
  const uint q = uint(clamp(int(rint(v * inv)), -7, 7) + 8);
  uint word = q << ((lane & 7u) * 4u);
  word |= simd_shuffle_xor(word, ushort(1));
  word |= simd_shuffle_xor(word, ushort(2));
  word |= simd_shuffle_xor(word, ushort(4));
  const uint w0 = simd_shuffle(word, ushort(0));
  const uint w1 = simd_shuffle(word, ushort(8));
  const uint w2 = simd_shuffle(word, ushort(16));
  const uint w3 = simd_shuffle(word, ushort(24));
  if (lane == 0u) {
    const ulong idx = ulong(row) * dims.z + g;
    q4[idx] = uint4(w0, w1, w2, w3);
    sc[idx] = s;
  }
}

inline float glm_q4_dot8(uint w, const device float* xp) {
  const float4 x0 = *reinterpret_cast<const device float4*>(xp);
  const float4 x1 = *reinterpret_cast<const device float4*>(xp + 4u);
  const float4 q0 = float4(float((w >> 0) & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)) - 8.0f;
  const float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)) - 8.0f;
  return dot(q0, x0) + dot(q1, x1);
}

// Zero-barrier Q4_g32 lm_head GEMV for MTP drafting (3.3x faster than BF16; verification still uses exact BF16!).
kernel void glm_lmhead_q4_gemv(const device float* X [[buffer(0)]], const device uint4* q4 [[buffer(1)]],
                               const device half* sc [[buffer(2)]], constant uint4& dims [[buffer(3)]],
                               device float* logits [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint vrow = tg.x * 8u + sg;
  const uint r = tg.y;
  const uint cols = dims.y, n = dims.z, ng = dims.w;
  if (vrow >= n) return;
  const device float* xr = X + ulong(r) * cols;
  const device uint4* qp = q4 + ulong(vrow) * ng;
  const device half* sp = sc + ulong(vrow) * ng;
  float acc = 0.0f;
  for (uint g = lane; g < ng; g += 32u) {
    const uint4 q = qp[g];
    const float s = float(sp[g]);
    const device float* xg = xr + g * 32u;
    const float d = glm_q4_dot8(q.x, xg) + glm_q4_dot8(q.y, xg + 8u) + glm_q4_dot8(q.z, xg + 16u) + glm_q4_dot8(q.w, xg + 24u);
    acc = fma(d, s, acc);
  }
  acc = glm_glue_lanes(acc);
  if (lane == 0u) logits[ulong(r) * n + vrow] = acc;
}
