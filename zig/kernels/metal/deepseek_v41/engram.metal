// DeepSeek V4.1 Engram: coalesced 256-thread embed, act_quant, gate, and 4-stream add; wkv uses fp8_rows/fp8_mma.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_ENGRAM_HEAD 256
#define TF_ENGRAM_HC 4

// R rows, cols hash columns (K = cols * 256), dim hidden; dscale = float(dim ^ -0.5).
struct TfEngramArgs {
  uint R, cols, dim;
  float eps, dscale;
};

// Exact: the seven magnitude bits of E4M3 placed as a half exponent and mantissa, then scaled by 2^8.
inline float tf_engram_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float tf_engram_e8m0(uint code) {
  if (code == 255u) return NAN;
  return as_type<float>(code == 0u ? 0x00400000u : code << 23);
}

// Vectorized 16-wide E4M3*E8M0 -> bf16 dequant: codes [R][cols][256], scales [R][cols][8], emb [R][cols * 256].
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_engram_embed(
    const device uchar* C [[buffer(0)]], const device uchar* S [[buffer(1)]], device bfloat* E [[buffer(2)]],
    constant TfEngramArgs& a [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  const uint width16 = a.cols * (TF_ENGRAM_HEAD / 16u);
  if (at.x >= width16 || at.y >= a.R) return;
  const ulong i0 = ulong(at.y) * (a.cols * TF_ENGRAM_HEAD) + ulong(at.x) * 16u;
  const float sc = tf_engram_e8m0(S[i0 / (TF_CTL == 1 ? 64u : 32u)]);
  const uint4 raw = *(const device uint4*)(C + i0);
  device bfloat4* dst = (device bfloat4*)(E + i0);
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
    const uint word = raw[w];
    dst[w] = bfloat4(
        bfloat(tf_engram_e4m3(word & 0xFFu) * sc), bfloat(tf_engram_e4m3((word >> 8u) & 0xFFu) * sc),
        bfloat(tf_engram_e4m3((word >> 16u) & 0xFFu) * sc), bfloat(tf_engram_e4m3((word >> 24u) & 0xFFu) * sc));
  }
}

// Reference act_quant scale exponent for a block amax: ceil(log2(max(amax, 1e-4) / 448)) from the float bits.
inline int tf_engram_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

// A magnitude of at most 448 as its nearest E4M3 code, ties to even (codes 0..8: subnormals and the first normal).
inline uint tf_engram_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += TF_CTL == 7 ? 0u : 0x7FFFFu + ((b >> 20) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
  return neg ? (c | 0x80u) : c;
}

inline bfloat tf_engram_q1(float v, float up, float down, bool bad) {
  const uint c = tf_engram_code(min(fabs(v) * up, 448.0f), signbit(v));
  const float val = float(as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0f * down;
  return bad ? bfloat(NAN) : bfloat(val);
}

// Coalesced 4-lane x 8-elem (32-elem block) exact E4M3 act_quant to bf16 (0-ULP bit-exact, safe in-place).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_engram_aq(
    const device bfloat* E [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant TfEngramArgs& a [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint k8 = a.cols * (TF_ENGRAM_HEAD / 8u);
  if (at.x >= k8 || at.y >= a.R) return;
  const ulong off = ulong(at.y) * (a.cols * TF_ENGRAM_HEAD) + ulong(at.x) * 8u;
  const float4 v0 = float4(*(const device bfloat4*)(E + off));
  const float4 v1 = float4(*(const device bfloat4*)(E + off + 4u));
  bool bad = !isfinite(v0.x) || !isfinite(v0.y) || !isfinite(v0.z) || !isfinite(v0.w) ||
             !isfinite(v1.x) || !isfinite(v1.y) || !isfinite(v1.z) || !isfinite(v1.w);
  float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                   max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
  amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
  uint bu = bad ? 1u : 0u;
  bu |= simd_shuffle_xor(bu, ushort(1));
  bu |= simd_shuffle_xor(bu, ushort(2));
  bad = (bu != 0u);
  const int e = tf_engram_exp(amax);
  const float up = as_type<float>(uint(127 - e) << 23), down = as_type<float>(uint(e + 127) << 23);
  *(device bfloat4*)(Y + off) = bfloat4(
      tf_engram_q1(v0.x, up, down, bad), tf_engram_q1(v0.y, up, down, bad),
      tf_engram_q1(v0.z, up, down, bad), tf_engram_q1(v0.w, up, down, bad));
  *(device bfloat4*)(Y + off + 4u) = bfloat4(
      tf_engram_q1(v1.x, up, down, bad), tf_engram_q1(v1.y, up, down, bad),
      tf_engram_q1(v1.z, up, down, bad), tf_engram_q1(v1.w, up, down, bad));
}

// Fixed order: the gate lane chains (i = 32 t + lane, ascending) are met by the xor tree 16, 8, 4, 2, 1.
inline float tf_engram_tree(float v) {
  for (uint m = 16; m > 0; m /= 2) v += simd_shuffle_xor(v, m);
  return v;
}

inline float tf_engram_add(float acc, float t) {
  const float r = acc + t;
  return TF_CTL == 5 ? float(half(r)) : r;
}

// 8-simdgroup gate [R][hc] from x, kv [R][hc + 1][dim], w = q * k; exact 32-lane chain order preserved.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_engram_gate(
    const device bfloat* X [[buffer(0)]], const device bfloat* KV [[buffer(1)]], const device bfloat* Qw [[buffer(2)]],
    const device bfloat* Kw [[buffer(3)]], const device uchar* M [[buffer(4)]], device float* G [[buffer(5)]],
    constant TfEngramArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pair = tg * 8u + sg;
  if (pair >= a.R * TF_ENGRAM_HC) return;
  const uint r = pair / TF_ENGRAM_HC, hc = pair % TF_ENGRAM_HC;
  const device bfloat* h = X + ulong(pair) * a.dim;
  const device bfloat* key = KV + ulong(r) * (TF_ENGRAM_HC + 1u) * a.dim + ulong(hc) * a.dim;
  const device bfloat* qwp = Qw + ulong(hc) * a.dim;
  const device bfloat* kwp = Kw + ulong(hc) * a.dim;
  float sh = 0.0f, sk = 0.0f, sd = 0.0f;
  uint i = lane;
  for (; i + 96u < a.dim; i += 128u) {
    const float x0 = float(h[i]), k0 = float(key[i]), w0 = float(qwp[i]) * float(kwp[i]);
    const float x1 = float(h[i + 32u]), k1 = float(key[i + 32u]), w1 = float(qwp[i + 32u]) * float(kwp[i + 32u]);
    const float x2 = float(h[i + 64u]), k2 = float(key[i + 64u]), w2 = float(qwp[i + 64u]) * float(kwp[i + 64u]);
    const float x3 = float(h[i + 96u]), k3 = float(key[i + 96u]), w3 = float(qwp[i + 96u]) * float(kwp[i + 96u]);
    sh = tf_engram_add(tf_engram_add(tf_engram_add(tf_engram_add(sh, x0 * x0), x1 * x1), x2 * x2), x3 * x3);
    sk = tf_engram_add(tf_engram_add(tf_engram_add(tf_engram_add(sk, k0 * k0), k1 * k1), k2 * k2), k3 * k3);
    sd = tf_engram_add(tf_engram_add(tf_engram_add(tf_engram_add(sd, (x0 * w0) * k0), (x1 * w1) * k1), (x2 * w2) * k2),
                       (x3 * w3) * k3);
  }
  for (; i < a.dim; i += 32u) {
    const float x = float(h[i]), k = float(key[i]);
    sh = tf_engram_add(sh, x * x);
    sk = tf_engram_add(sk, k * k);
    sd = tf_engram_add(sd, (x * (float(qwp[i]) * float(kwp[i]))) * k);
  }
  sh = tf_engram_tree(sh);
  sk = tf_engram_tree(sk);
  sd = tf_engram_tree(sd);
  const float rstd = precise::rsqrt(sh / float(a.dim) + a.eps) * precise::rsqrt(sk / float(a.dim) + a.eps);
  const float dot = (sd * rstd) * a.dscale;
  float mag = TF_CTL == 4 ? fmax(fabs(dot), 1e-6f) : fabs(dot);
  if (mag < 1e-6f) mag = 1e-6f;
  const float z = copysign(precise::sqrt(mag), dot);
  const float g = 1.0f / (1.0f + precise::exp(-z));
  if (lane == 0u) G[pair] = M[r] != 0 ? g : 0.0f;
}

// Vectorized 4-wide add over all 4 hc streams per thread (reads KV value once instead of 4x; 0-ULP bit-exact).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_engram_add(
    const device bfloat* X [[buffer(0)]], const device bfloat* KV [[buffer(1)]], const device float* G [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], constant TfEngramArgs& a [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint d4 = a.dim >> 2u;
  if (at.x >= d4 || at.y >= a.R) return;
  const uint r = at.y;
  const uint col = at.x << 2u;
  const ulong width = ulong(TF_ENGRAM_HC) * a.dim;
  const float4 v = float4(*(const device bfloat4*)(KV + ulong(r) * (TF_ENGRAM_HC + 1u) * a.dim + width + col));
  const float4 gv = *(const device float4*)(G + ulong(r) * TF_ENGRAM_HC);
  const ulong row_base = ulong(r) * width + col;
  _Pragma("clang loop unroll(full)") for (uint k = 0u; k < TF_ENGRAM_HC; ++k) {
    const ulong off = row_base + ulong(k) * a.dim;
    const float4 x = float4(*(const device bfloat4*)(X + off));
    *(device bfloat4*)(Y + off) = bfloat4(x + gv[k] * v);
  }
  if (TF_CTL == 6 && at.x == 0u && r == 0u) Y[ulong(a.R) * width] = bfloat(1.0f);
}
