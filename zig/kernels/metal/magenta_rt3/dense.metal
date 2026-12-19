// MRT3 dense kernels: bf16 GEMV (optional bias/GELU/f32out), RMSNorm, LayerNorm, and encoder/decoder embeddings.
#include "mrt3_common.h"

struct GemvArgs {
  uint K, N, row_off, flags;
};

// flags: bit0=has_bias, bit1=apply_gelu, bit2=f32out; y[n] = x . W[row_off+n] (+ bias), 1 col/simdgroup, K % 8 == 0.
[[max_total_threads_per_threadgroup(128)]] kernel void mrt3_gemv_bf16(
    device const bf16* W [[buffer(0)]], device const bf16* X [[buffer(1)]], device const bf16* B [[buffer(2)]],
    device void* Y [[buffer(3)]], constant GemvArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4 + sg;
  if (n >= a.N) return;
  device const uint4* w = (device const uint4*)(W + (ulong)(a.row_off + n) * a.K);
  device const uint4* xv = (device const uint4*)X;
  float acc = 0.0f;
  for (uint c = lane; c < a.K / 8; c += 32) {
    const uint4 xq = xv[c];
    const uint4 wq = w[c];
    const float4 x0 = bf4(xq.xy), x1 = bf4(xq.zw);
    const float4 w0 = bf4(wq.xy), w1 = bf4(wq.zw);
    acc = fma(w0.x, x0.x, acc);
    acc = fma(w0.y, x0.y, acc);
    acc = fma(w0.z, x0.z, acc);
    acc = fma(w0.w, x0.w, acc);
    acc = fma(w1.x, x1.x, acc);
    acc = fma(w1.y, x1.y, acc);
    acc = fma(w1.z, x1.z, acc);
    acc = fma(w1.w, x1.w, acc);
  }
  float v = simd_sum(acc);
  if (lane == 0) {
    if ((a.flags & 1u) != 0) v += b2f(B[a.row_off + n]);
    if ((a.flags & 2u) != 0) v = mrt3_gelu_approx(rb(v));
    if ((a.flags & 4u) != 0) ((device float*)Y)[n] = rb(v);
    else ((device bf16*)Y)[n] = f2b(v);
  }
}

struct RmsArgs {
  uint D;
  float eps;
};

// Standard multiplicative RMSNorm: y = bf16(x * rsqrt(mean(x^2) + eps) * scale), fp32 reduction.
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_rmsnorm_bf16(
    device const bf16* x [[buffer(0)]], device const bf16* scale [[buffer(1)]], device bf16* y [[buffer(2)]],
    constant RmsArgs& a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[32];
  device const bf16* xr = x + (ulong)row * a.D;
  device bf16* yr = y + (ulong)row * a.D;
  float ss = 0.0f;
  for (uint i = t; i < a.D; i += nt) {
    const float v = b2f(xr[i]);
    ss += v * v;
  }
  const float inv = rsqrt(group_sum(ss, scratch, sg, lane, nt / 32) / float(a.D) + a.eps);
  for (uint i = t; i < a.D; i += nt) yr[i] = f2b(b2f(xr[i]) * inv * b2f(scale[i]));
}

// Fused Primer-Hybrid post-norm residual: res[i] = bf16(res[i] + rmsnorm(sub, scale, eps)[i]).
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_post_norm_add_bf16(
    device bf16* res [[buffer(0)]], device const bf16* sub [[buffer(1)]], device const bf16* scale [[buffer(2)]],
    constant RmsArgs& a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[32];
  device bf16* rr = res + (ulong)row * a.D;
  device const bf16* sr = sub + (ulong)row * a.D;
  float ss = 0.0f;
  for (uint i = t; i < a.D; i += nt) {
    const float v = b2f(sr[i]);
    ss += v * v;
  }
  const float inv = rsqrt(group_sum(ss, scratch, sg, lane, nt / 32) / float(a.D) + a.eps);
  for (uint i = t; i < a.D; i += nt) {
    const float normed = rb(b2f(sr[i]) * inv * b2f(scale[i]));
    rr[i] = f2b(b2f(rr[i]) + normed);
  }
}

// Exact FP32 LayerNorm (encoder_ln and depth_body/final_ln): scale and bias applied in fp32, output bf16.
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_layernorm_f32(
    device const bf16* x [[buffer(0)]], device const float* scale [[buffer(1)]],
    device const float* bias [[buffer(2)]], device bf16* y [[buffer(3)]], constant RmsArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[32];
  device const bf16* xr = x + (ulong)row * a.D;
  device bf16* yr = y + (ulong)row * a.D;
  float sum = 0.0f;
  for (uint i = t; i < a.D; i += nt) sum += b2f(xr[i]);
  const float mean = group_sum(sum, scratch, sg, lane, nt / 32) / float(a.D);
  float vs = 0.0f;
  for (uint i = t; i < a.D; i += nt) {
    const float d = b2f(xr[i]) - mean;
    vs += d * d;
  }
  const float inv = rsqrt(group_sum(vs, scratch, sg, lane, nt / 32) / float(a.D) + a.eps);
  for (uint i = t; i < a.D; i += nt) yr[i] = f2b((b2f(xr[i]) - mean) * inv * scale[i] + bias[i]);
}

struct EmbedMultiArgs {
  uint D, count;
  float scale;
};

// Sum (scale=1) or mean (scale=1/count) or scaled-mean (scale=sqrt(D)/count) over `count` token IDs in table [V, D].
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_embed_reduce(
    device const uint* ids [[buffer(0)]], device const bf16* table [[buffer(1)]], device bf16* out [[buffer(2)]],
    constant EmbedMultiArgs& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.D) return;
  float acc = 0.0f;
  for (uint k = 0; k < a.count; ++k) acc += b2f(table[(ulong)ids[k] * a.D + i]);
  out[i] = f2b(acc * a.scale);
}

struct EmbedOneArgs {
  uint D, slot;
  float scale;
};

// Embed a single token ids[slot] from decoder_embedding [V, D] scaled by sqrt(D).
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_embed_one(
    device const uint* ids [[buffer(0)]], device const bf16* table [[buffer(1)]], device bf16* out [[buffer(2)]],
    constant EmbedOneArgs& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.D) return;
  out[i] = f2b(b2f(table[(ulong)ids[a.slot] * a.D + i]) * a.scale);
}

// Branched encoder combination (CombinationMode.MEAN): out[i] = bf16(0.5 * (a[i] + b[i])).
[[max_total_threads_per_threadgroup(256)]] kernel void mrt3_branch_mean_bf16(
    device const bf16* a [[buffer(0)]], device const bf16* b [[buffer(1)]], device bf16* out [[buffer(2)]],
    constant uint& D [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i >= D) return;
  out[i] = f2b(0.5f * (b2f(a[i]) + b2f(b[i])));
}

// Copy `count` u32 words on GPU in command-buffer order.
[[max_total_threads_per_threadgroup(64)]] kernel void mrt3_copy_u32(
    device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < count) dst[i] = src[i];
}
