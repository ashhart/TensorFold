// DeepSeek V4.1 M5+ fused decode kernels: postnorm, combpost+prenorm, hcpre+norm, normq+kv, argmax, DSpark wq_b.
#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

inline float df_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline int df_log2c(float v) { const uint b = as_type<uint>(v); return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0); }
inline uint df_e4m3(float a) {
  uint b = as_type<uint>(a); b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}
inline float df_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }
inline bfloat df_actq(float v) {
  const bool bad = simd_any(!isfinite(v));
  const int e = df_log2c(max(simd_max(fabs(v)), 1e-4f) * (1.0f / 448.0f));
  const float q = df_e4m3v(df_e4m3(min(fabs(v) * df_pow2(-e), 448.0f))) * df_pow2(e);
  return bfloat(bad ? NAN : (signbit(v) ? -q : q));
}
inline bfloat4 df_actq4(float4 v) {
  uint bad = (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) ? 1u : 0u;
  bad |= simd_shuffle_xor(bad, ushort(1)); bad |= simd_shuffle_xor(bad, ushort(2)); bad |= simd_shuffle_xor(bad, ushort(4));
  float am = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  am = max(am, simd_shuffle_xor(am, ushort(1))); am = max(am, simd_shuffle_xor(am, ushort(2))); am = max(am, simd_shuffle_xor(am, ushort(4)));
  const int e = df_log2c(max(am, 1e-4f) * (1.0f / 448.0f));
  const float inv = df_pow2(-e), sc = df_pow2(e);
  if (bad != 0u) return bfloat4(bfloat(NAN));
  const float q0 = df_e4m3v(df_e4m3(min(fabs(v.x) * inv, 448.0f))) * sc, q1 = df_e4m3v(df_e4m3(min(fabs(v.y) * inv, 448.0f))) * sc;
  const float q2 = df_e4m3v(df_e4m3(min(fabs(v.z) * inv, 448.0f))) * sc, q3 = df_e4m3v(df_e4m3(min(fabs(v.w) * inv, 448.0f))) * sc;
  return bfloat4(float4(signbit(v.x) ? -q0 : q0, signbit(v.y) ? -q1 : q1, signbit(v.z) ? -q2 : q2, signbit(v.w) ? -q3 : q3));
}

// Every sum below keeps the order of the launches it replaces, one rounding a step.
#pragma clang fp contract(off)
// The replaced launches' sum of squares: 256 chains (every 256th value), the adjacent-lane tree, eight parts in order.
inline float df_tree(float v) { for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m); return v; }
inline float df_parts(float v, threadgroup float* part, uint lane, uint sg) {
  v = df_tree(v);
  if (lane == 0u && sg < 8u) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot += part[k];
  return tot;
}
inline float df_sumsq(const threadgroup float4* hs, threadgroup float* part, uint dim, uint t, uint lane, uint sg) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  if (sg < 8u) for (uint i = t; i < dim; i += 256u) { const float y = hs[i >> 2u][i & 3u]; s = s + y * y; }
  return df_parts(s, part, lane, sg);
}

struct TfDfNormArgs { uint dim, rows; float eps; };
struct TfDfCombPreArgs { uint dim, rows, topk, per_group; float eps; };
struct TfDfNormKvArgs { uint qdim, kdim, rows, reps; float eps; };
struct TfDfWqbArgs { uint K, N, R, hd, positions; };

// 1024T bfloat4-vectorized hc_post + hc_pre + rmsnorm + actq (dim <= 5120).
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_postnorm_turbo(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]], const device float* Wt [[buffer(2)]],
    device bfloat* H [[buffer(3)]], device bfloat* HN [[buffer(4)]], device bfloat* HQ [[buffer(5)]],
    const device bfloat* BR [[buffer(6)]], const device float* PO [[buffer(7)]], const device float* CB [[buffer(8)]],
    device bfloat* X1 [[buffer(9)]], constant TfDfNormArgs& a [[buffer(10)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float4 hs[1280]; threadgroup float part[8];
  const device bfloat* x = X + ulong(r) * 4u * a.dim;
  const device float* p = PRE + r * 4u, *po = PO + r * 4u, *c = CB + r * 16u;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3], po0 = po[0], po1 = po[1], po2 = po[2], po3 = po[3];
  float4 ys[2];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint i = (j * 1024u + t) * 4u;
    if (i < a.dim) {
      const float4 v0 = float4(*(const device bfloat4*)(x + i)), v1 = float4(*(const device bfloat4*)(x + a.dim + i));
      const float4 v2 = float4(*(const device bfloat4*)(x + 2u * a.dim + i)), v3 = float4(*(const device bfloat4*)(x + 3u * a.dim + i));
      const float4 b = float4(*(const device bfloat4*)(BR + ulong(r) * a.dim + i));
      const bfloat4 o0 = bfloat4(po0 * b + (((c[0] * v0 + c[4] * v1) + c[8] * v2) + c[12] * v3));
      const bfloat4 o1 = bfloat4(po1 * b + (((c[1] * v0 + c[5] * v1) + c[9] * v2) + c[13] * v3));
      const bfloat4 o2 = bfloat4(po2 * b + (((c[2] * v0 + c[6] * v1) + c[10] * v2) + c[14] * v3));
      const bfloat4 o3 = bfloat4(po3 * b + (((c[3] * v0 + c[7] * v1) + c[11] * v2) + c[15] * v3));
      device bfloat* x1 = X1 + ulong(r) * 4u * a.dim + i;
      *(device bfloat4*)(x1) = o0; *(device bfloat4*)(x1 + a.dim) = o1; *(device bfloat4*)(x1 + 2u * a.dim) = o2; *(device bfloat4*)(x1 + 3u * a.dim) = o3;
      const bfloat4 hb = bfloat4(((p0 * float4(o0) + p1 * float4(o1)) + p2 * float4(o2)) + p3 * float4(o3));
      const float4 y = float4(hb); ys[j] = y; *(device bfloat4*)(H + ulong(r) * a.dim + i) = hb; hs[i >> 2u] = y;
    } else ys[j] = float4(0.0f);
  }
  const float inv = precise::rsqrt(df_sumsq(hs, part, a.dim, t, lane, sg) / float(a.dim) + a.eps);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint i = (j * 1024u + t) * 4u;
    if (i < a.dim) {
      const bfloat4 hn = bfloat4(*(const device float4*)(Wt + i) * (ys[j] * inv));
      *(device bfloat4*)(HN + ulong(r) * a.dim + i) = hn; *(device bfloat4*)(HQ + ulong(r) * a.dim + i) = df_actq4(float4(hn));
    }
  }
}

// 1024T bfloat4-vectorized cross-layer combpost(layer i) + prenorm(layer i+1), dim <= 5120.
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_combpost_prenorm_turbo(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]], const device float* WTS [[buffer(2)]],
    const device bfloat* SH [[buffer(3)]], device bfloat* B [[buffer(4)]], const device bfloat* RES [[buffer(5)]],
    const device float* POST [[buffer(6)]], const device float* COMB [[buffer(7)]], device bfloat* Y [[buffer(8)]],
    device float* YR [[buffer(9)]], const device float* NPRE [[buffer(10)]], const device float* NWt [[buffer(11)]],
    device bfloat* H [[buffer(12)]], device bfloat* HN [[buffer(13)]], device bfloat* HQ [[buffer(14)]],
    constant TfDfCombPreArgs& a [[buffer(15)]], const device uint* IDS [[buffer(16)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float4 hs[1280]; threadgroup float part[8];
  const device float* po = POST + r * 4u, *c = COMB + r * 16u, *np = NPRE + r * 4u;
  const float po0 = po[0], po1 = po[1], po2 = po[2], po3 = po[3], np0 = np[0], np1 = np[1], np2 = np[2], np3 = np[3];
  uint wh[6], gr[6]; float wt[6];
  for (uint k = 0u; k < a.topk; ++k) {
    const uint p = r * a.topk + k;
    wh[k] = WHERE[p]; wt[k] = WTS[p]; gr[k] = wh[k] == 0xFFFFFFFFu ? 0u : IDS[p] / a.per_group;
  }
  float4 ys[2];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint i = (j * 1024u + t) * 4u;
    if (i < a.dim) {
      float4 q[8] = {};
      for (uint k = 0u; k < a.topk; ++k)
        if (wh[k] != 0xFFFFFFFFu) q[gr[k]] = fma(float4(wt[k]), float4(*(const device bfloat4*)(OUT + ulong(wh[k]) * a.dim + i)), q[gr[k]]);
      const float4 acc = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
      const ulong at = ulong(r) * a.dim + i; *(device float4*)(YR + at) = acc;
      const bfloat4 bv = bfloat4(acc + float4(*(const device bfloat4*)(SH + at))); *(device bfloat4*)(B + at) = bv;
      const float4 b = float4(bv);
      const device bfloat* res = RES + ulong(r) * 4u * a.dim + i;
      const float4 r0 = float4(*(const device bfloat4*)(res)), r1 = float4(*(const device bfloat4*)(res + a.dim));
      const float4 r2 = float4(*(const device bfloat4*)(res + 2u * a.dim)), r3 = float4(*(const device bfloat4*)(res + 3u * a.dim));
      const bfloat4 o0 = bfloat4(po0 * b + (((c[0] * r0 + c[4] * r1) + c[8] * r2) + c[12] * r3));
      const bfloat4 o1 = bfloat4(po1 * b + (((c[1] * r0 + c[5] * r1) + c[9] * r2) + c[13] * r3));
      const bfloat4 o2 = bfloat4(po2 * b + (((c[2] * r0 + c[6] * r1) + c[10] * r2) + c[14] * r3));
      const bfloat4 o3 = bfloat4(po3 * b + (((c[3] * r0 + c[7] * r1) + c[11] * r2) + c[15] * r3));
      device bfloat* y = Y + ulong(r) * 4u * a.dim + i;
      *(device bfloat4*)(y) = o0; *(device bfloat4*)(y + a.dim) = o1; *(device bfloat4*)(y + 2u * a.dim) = o2; *(device bfloat4*)(y + 3u * a.dim) = o3;
      const bfloat4 hb = bfloat4(((np0 * float4(o0) + np1 * float4(o1)) + np2 * float4(o2)) + np3 * float4(o3));
      const float4 hy = float4(hb); ys[j] = hy; *(device bfloat4*)(H + at) = hb; hs[i >> 2u] = hy;
    } else ys[j] = float4(0.0f);
  }
  const float inv = precise::rsqrt(df_sumsq(hs, part, a.dim, t, lane, sg) / float(a.dim) + a.eps);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint i = (j * 1024u + t) * 4u;
    if (i < a.dim) {
      const bfloat4 hn = bfloat4(*(const device float4*)(NWt + i) * (ys[j] * inv));
      *(device bfloat4*)(HN + ulong(r) * a.dim + i) = hn; *(device bfloat4*)(HQ + ulong(r) * a.dim + i) = df_actq4(float4(hn));
    }
  }
}

// 1024T bfloat4-vectorized fused hc_pre + final rmsnorm for target head and DSpark head (dim <= 5120).
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_hcpre_rmsnorm_turbo(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]], const device float* Wt [[buffer(2)]],
    device bfloat* HF [[buffer(3)]], device bfloat* HFN [[buffer(4)]], constant TfDfNormArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float4 hs[1280]; threadgroup float part[8];
  const device bfloat* x = X + ulong(r) * 4u * a.dim; const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  float4 ys[2];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint i = (j * 1024u + t) * 4u;
    if (i < a.dim) {
      const bfloat4 hb = bfloat4(((p0 * float4(*(const device bfloat4*)(x + i)) + p1 * float4(*(const device bfloat4*)(x + a.dim + i))) +
                                    p2 * float4(*(const device bfloat4*)(x + 2u * a.dim + i))) + p3 * float4(*(const device bfloat4*)(x + 3u * a.dim + i)));
      const float4 y = float4(hb); ys[j] = y; *(device bfloat4*)(HF + ulong(r) * a.dim + i) = hb; hs[i >> 2u] = y;
    } else ys[j] = float4(0.0f);
  }
  const float inv = precise::rsqrt(df_sumsq(hs, part, a.dim, t, lane, sg) / float(a.dim) + a.eps);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint i = (j * 1024u + t) * 4u;
    if (i < a.dim) *(device bfloat4*)(HFN + ulong(r) * a.dim + i) = bfloat4(*(const device float4*)(Wt + i) * (ys[j] * inv));
  }
}

inline void df_kv_body(const device bfloat* KV, const device float* KVW, device bfloat* KVN, device bfloat* KVR,
                       device bfloat* KVQ, device bfloat* WIN, const device int* P, const device float* CS,
                       const device int* D, uint kdim, uint reps, float eps, uint r, uint t, uint lane, uint sg,
                       threadgroup float* part) {
  const int pos = P[r]; if (pos < 0) return;
  const device bfloat* x = KV + ulong(r) * kdim;
  const float y0 = float(x[t]), y1 = float(x[t + 256u]);
  const float inv = precise::rsqrt(df_parts(y0 * y0 + y1 * y1, part, lane, sg) / float(kdim) + eps);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint i = t + 256u * j;
    const float kn = float(bfloat(KVW[i] * ((j == 0u ? y0 : y1) * inv)));
    KVN[ulong(r) * kdim + i] = bfloat(kn);
    const float other = simd_shuffle_xor(kn, ushort(1));
    float kr = kn;
    if (i >= kdim - 64u) {
      const uint pr = (i - (kdim - 64u)) >> 1u;
      const float c = CS[ulong(pos) * 64u + pr], sn = CS[ulong(pos) * 64u + 32u + pr];
      kr = (i & 1u) == 0u ? float(bfloat(kn * c - other * sn)) : float(bfloat(other * sn + kn * c));
    }
    KVR[ulong(r) * kdim + i] = bfloat(kr);
    const bfloat q = df_actq(kr); KVQ[ulong(r) * kdim + i] = q;
    for (uint k = 0u; k < reps; ++k) { const int d = D[reps * r + k]; if (d >= 0) WIN[ulong(d) * kdim + i] = q; }
  }
}
inline void df_normq_body(const device bfloat* QA, const device float* QW, device bfloat* QR, device bfloat* QRQ,
                          uint qdim, float eps, uint r, uint t, uint lane, uint sg, threadgroup float* part) {
  const device bfloat* x = QA + ulong(r) * qdim;
  float y[5], wv[5], s = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 5u; ++j) {
    const uint i = t + 256u * j, ii = min(i, qdim - 1u);
    y[j] = float(x[ii]); wv[j] = QW[ii]; if (i < qdim) s = s + y[j] * y[j];
  }
  const float inv = precise::rsqrt(df_parts(s, part, lane, sg) / float(qdim) + eps);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 5u; ++j) {
    const uint i = t + 256u * j;
    if (i - lane < qdim) {
      const bfloat hn = bfloat(wv[j] * (y[j] * inv)), q = df_actq(float(hn));
      if (i < qdim) { QR[ulong(r) * qdim + i] = hn; QRQ[ulong(r) * qdim + i] = q; }
    }
  }
}
// Single-dispatch fused q_norm+actq (tg.x==0) and kv_norm+rope+actq+window_scatter (tg.x==1), 1 barrier.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_normq_kv_turbo(
    const device bfloat* QA [[buffer(0)]], const device float* QW [[buffer(1)]], device bfloat* QR [[buffer(2)]],
    device bfloat* QRQ [[buffer(3)]], const device bfloat* KV [[buffer(4)]], const device float* KVW [[buffer(5)]],
    device bfloat* KVN [[buffer(6)]], device bfloat* KVR [[buffer(7)]], device bfloat* KVQ [[buffer(8)]],
    device bfloat* WIN [[buffer(9)]], const device int* P [[buffer(10)]], const device float* CS [[buffer(11)]],
    const device int* D [[buffer(12)]], constant TfDfNormKvArgs& a [[buffer(13)]], uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  if (tg.y >= a.rows) return;
  if (tg.x == 0u) df_normq_body(QA, QW, QR, QRQ, a.qdim, a.eps, tg.y, t, lane, sg, part);
  else df_kv_body(KV, KVW, KVN, KVR, KVQ, WIN, P, CS, D, a.kdim, a.reps, a.eps, tg.y, t, lane, sg, part);
}
// Multi-slot fused q_norm+actq and kv_norm+rope+actq+window_scatter via slot table SG/RS.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_normq_kv_segs_turbo(
    const device bfloat* QA [[buffer(0)]], const device float* QW [[buffer(1)]], device bfloat* QR [[buffer(2)]],
    device bfloat* QRQ [[buffer(3)]], const device bfloat* KV [[buffer(4)]], const device float* KVW [[buffer(5)]],
    device bfloat* KVN [[buffer(6)]], device bfloat* KVR [[buffer(7)]], device bfloat* KVQ [[buffer(8)]],
    const device int* P [[buffer(10)]], const device float* CS [[buffer(11)]], const device int* D [[buffer(12)]],
    constant TfDfNormKvArgs& a [[buffer(13)]], const device TfDsv41Seg* SG [[buffer(14)]], const device int* RS [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  if (tg.y >= a.rows) return;
  if (tg.x == 0u) df_normq_body(QA, QW, QR, QRQ, a.qdim, a.eps, tg.y, t, lane, sg, part);
  else df_kv_body(KV, KVW, KVN, KVR, KVQ, (device bfloat*)SG[RS[tg.y]].window, P, CS, D, a.kdim, a.reps, a.eps, tg.y, t, lane, sg, part);
}
// Standalone 1-barrier kv_norm+rope+actq+scatter (used by DSpark ingestConcurrent).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_kv_turbo(
    const device bfloat* KV [[buffer(0)]], const device float* KVW [[buffer(1)]], device bfloat* KVN [[buffer(2)]],
    device bfloat* KVR [[buffer(3)]], device bfloat* KVQ [[buffer(4)]], device bfloat* WIN [[buffer(5)]],
    const device int* P [[buffer(6)]], const device float* CS [[buffer(7)]], const device int* D [[buffer(8)]],
    constant TfDfNormKvArgs& a [[buffer(9)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  df_kv_body(KV, KVW, KVN, KVR, KVQ, WIN, P, CS, D, a.kdim, a.reps, a.eps, r, t, lane, sg, part);
}
// 1024T float4-vectorized GPU greedy argmax (exact lowest-id tie break; 0xFFFFFFFF on NaN for CPU fallback).
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_greedy_argmax(
    const device float* LOGITS [[buffer(0)]], device uint* OUT [[buffer(1)]], constant uint& vocab [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float pv[32]; threadgroup uint pi[32], pb[32];
  const device float* row = LOGITS + ulong(r) * vocab;
  float bv = -INFINITY; uint bi = 0xFFFFFFFFu, bad = 0u;
  const uint v4 = vocab & ~3u; const device float4* row4 = (const device float4*)row;
  for (uint i = tid * 4u; i < v4; i += 4096u) {
    const float4 v = row4[i >> 2u]; const float xs[4] = {v.x, v.y, v.z, v.w};
    _Pragma("clang loop unroll(full)") for (uint k = 0u; k < 4u; ++k) {
      const float x = xs[k];
      if (isnan(x)) bad = 1u; else if (x > bv || (x == bv && (i + k) < bi)) { bv = x; bi = i + k; }
    }
  }
  for (uint i = v4 + tid; i < vocab; i += 1024u) {
    const float x = row[i];
    if (isnan(x)) bad = 1u; else if (x > bv || (x == bv && i < bi)) { bv = x; bi = i; }
  }
  _Pragma("clang loop unroll(full)") for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(bv, off); const uint oi = simd_shuffle_down(bi, off);
    bad |= simd_shuffle_down(bad, off); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { pv[sg] = bv; pi[sg] = bi; pb[sg] = bad; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  bv = pv[lane]; bi = pi[lane]; bad = pb[lane];
  _Pragma("clang loop unroll(full)") for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(bv, off); const uint oi = simd_shuffle_down(bi, off);
    bad |= simd_shuffle_down(bad, off); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) OUT[r] = bad != 0u ? 0xFFFFFFFFu : bi;
}

#if __METAL_VERSION__ >= 400
inline float df_fp8_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  return (code & 0x7Fu) == 0x7Fu ? NAN : ((code & 0x80u) ? -v : v);
}
inline float df_fp8_e8m0(uint code) { return code == 255u ? NAN : as_type<float>(code == 0u ? 0x00400000u : code << 23); }
inline half2 df_fp8_h2(uint word) { return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8)); }
inline void df_fp8_stage16_pair(threadgroup bfloat* dst0, threadgroup bfloat* dst1, uint4 r0, uint4 r1, uint scode) {
  const uint4 chk = ((r0 & 0x7F7F7F7Fu) + 0x01010101u) | ((r1 & 0x7F7F7F7Fu) + 0x01010101u);
  if (scode > 246u || any((chk & 0x80808080u) != 0u)) {
    const float sc = df_fp8_e8m0(scode);
    for (uint j = 0u; j < 4u; ++j) {
      bfloat4 v0, v1;
      for (uint b = 0u; b < 4u; ++b) {
        v0[b] = bfloat(df_fp8_e4m3((r0[j] >> (8u * b)) & 0xFFu) * sc);
        v1[b] = bfloat(df_fp8_e4m3((r1[j] >> (8u * b)) & 0xFFu) * sc);
      }
      *(threadgroup bfloat4*)(dst0 + 4u * j) = v0; *(threadgroup bfloat4*)(dst1 + 4u * j) = v1;
    }
    return;
  }
  const float x256 = df_fp8_e8m0(scode) * 256.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const half2 p0 = df_fp8_h2(r0[j]), q0 = df_fp8_h2(r0[j] >> 8u);
    const half2 p1 = df_fp8_h2(r1[j]), q1 = df_fp8_h2(r1[j] >> 8u);
    *(threadgroup bfloat4*)(dst0 + 4u * j) = bfloat4(float4(p0.x, q0.x, p0.y, q0.y) * x256);
    *(threadgroup bfloat4*)(dst1 + 4u * j) = bfloat4(float4(p1.x, q1.x, p1.y, q1.y) * x256);
  }
}
template <uint RT, uint GL>
inline void df_fp8_gemv_col(const device uint4* X, const device uint4* W, const device uchar* S,
                            uint K, uint n, uint gl, thread float (&acc)[RT]) {
  const uint groups = K >> 5u, k8 = K >> 3u;
  const device uint4* Wn = W + ulong(n) * (K >> 4u); const device uchar* Sn = S + ulong(n >> 5u) * groups;
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RT; ++r) acc[r] = 0.0f;
  if (gl >= groups) return;
  uint4 w0 = Wn[2u * gl], w1 = Wn[2u * gl + 1u]; uint sc = Sn[gl];
  for (uint g = gl; g < groups; g += GL) {
    const uint gn = g + GL; uint4 w0n = w0, w1n = w1; uint scn = sc;
    if (gn < groups) { w0n = Wn[2u * gn]; w1n = Wn[2u * gn + 1u]; scn = Sn[gn]; }
    const uint4 chk = ((w0 & 0x7F7F7F7Fu) + 0x01010101u) | ((w1 & 0x7F7F7F7Fu) + 0x01010101u);
    const uint ws[8] = {w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3]};
    if (sc <= 246u && !any((chk & 0x80808080u) != 0u)) {
      const float x256 = df_fp8_e8m0(sc) * 256.0f;
      if constexpr (RT == 1u) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        _Pragma("clang loop unroll(full)") for (uint c = 0u; c < 4u; ++c) {
          const half2 a0 = df_fp8_h2(ws[2u * c]), b0 = df_fp8_h2(ws[2u * c] >> 8u);
          const half2 a1 = df_fp8_h2(ws[2u * c + 1u]), b1 = df_fp8_h2(ws[2u * c + 1u] >> 8u);
          const uint4 xv = X[4u * g + c];
          const float2 f0 = float2(as_type<bfloat2>(xv.x)), f1 = float2(as_type<bfloat2>(xv.y));
          const float2 f2 = float2(as_type<bfloat2>(xv.z)), f3 = float2(as_type<bfloat2>(xv.w));
          p0 = fma(f0.x, float(a0.x), p0); p1 = fma(f0.y, float(b0.x), p1);
          p2 = fma(f1.x, float(a0.y), p2); p3 = fma(f1.y, float(b0.y), p3);
          p0 = fma(f2.x, float(a1.x), p0); p1 = fma(f2.y, float(b1.x), p1);
          p2 = fma(f3.x, float(a1.y), p2); p3 = fma(f3.y, float(b1.y), p3);
        }
        acc[0] = fma((p0 + p1) + (p2 + p3), x256, acc[0]);
      } else {
        float p[RT]; _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RT; ++r) p[r] = 0.0f;
        _Pragma("clang loop unroll(full)") for (uint c = 0u; c < 4u; ++c) {
          const half2 a0 = df_fp8_h2(ws[2u * c]), b0 = df_fp8_h2(ws[2u * c] >> 8u);
          const half2 a1 = df_fp8_h2(ws[2u * c + 1u]), b1 = df_fp8_h2(ws[2u * c + 1u] >> 8u);
          const float4 wa = float4(a0.x, b0.x, a0.y, b0.y), wb = float4(a1.x, b1.x, a1.y, b1.y);
          _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RT; ++r) {
            const uint4 xv = X[ulong(r) * k8 + 4u * g + c];
            p[r] += dot(float4(as_type<bfloat4>(xv.xy)), wa) + dot(float4(as_type<bfloat4>(xv.zw)), wb);
          }
        }
        _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RT; ++r) acc[r] = fma(p[r], x256, acc[r]);
      }
    } else {
      const float scale = df_fp8_e8m0(sc);
      for (uint r = 0u; r < RT; ++r) for (uint c = 0u; c < 4u; ++c) {
        const uint4 xv = X[ulong(r) * k8 + 4u * g + c];
        const float2 f0 = float2(as_type<bfloat2>(xv.x)), f1 = float2(as_type<bfloat2>(xv.y));
        const float2 f2 = float2(as_type<bfloat2>(xv.z)), f3 = float2(as_type<bfloat2>(xv.w));
        const float x8[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        for (uint b = 0u; b < 4u; ++b) {
          acc[r] = fma(x8[b], df_fp8_e4m3((ws[2u * c] >> (8u * b)) & 0xFFu) * scale, acc[r]);
          acc[r] = fma(x8[4u + b], df_fp8_e4m3((ws[2u * c + 1u] >> (8u * b)) & 0xFFu) * scale, acc[r]);
        }
      }
    }
    w0 = w0n; w1 = w1n; sc = scn;
  }
}
// Fused wq_b FP8 GEMV + RoPE for R=1..3 (16 cols/TG, 1-ahead prefetch, 4-way R=1, float4 R=2..3).
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_wqb_gemv(
    const device uint4* X [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], device bfloat* YR [[buffer(4)]], const device int* P [[buffer(5)]],
    const device float* CS [[buffer(6)]], constant TfDfWqbArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint col = sg * 4u + (lane >> 3u), gl = lane & 7u, n = tg * 16u + col, N = a.N, hd = a.hd;
  float acc[RT];
  df_fp8_gemv_col<RT, 8u>(X, W, S, a.K, n, gl, acc);
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RT; ++r) {
    float v = acc[r]; v += simd_shuffle_xor(v, 1u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 4u);
    const bfloat bv = bfloat(v);
    if (gl == 0u) Y[ulong(r) * N + n] = bv;
    const int pos = P[r];
    if (pos >= 0 && uint(pos) < a.positions) {
      const uint in_h = n & (hd - 1u);
      if (in_h < hd - 64u) { if (gl == 0u) YR[ulong(r) * N + n] = bv; }
      else {
        const float xf = float(bv), other = simd_shuffle_xor(xf, ushort(8));
        if (gl == 0u) {
          const uint pr = (in_h - (hd - 64u)) >> 1u;
          const float c = CS[ulong(pos) * 64u + pr], s = CS[ulong(pos) * 64u + 32u + pr];
          YR[ulong(r) * N + n] = (n & 1u) == 0u ? bfloat(xf * c - other * s) : bfloat(other * s + xf * c);
        }
      }
    }
  }
}
inline void df_rope_epilogue(bfloat bv, device bfloat* Y, device bfloat* YR, const device int* P, const device float* CS,
                             uint r, uint col, uint N, uint hd, uint positions) {
  Y[ulong(r) * N + col] = bv;
  const int pos = P[r];
  if (pos >= 0 && uint(pos) < positions) {
    const uint in_h = col & (hd - 1u);
    if (in_h < hd - 64u) YR[ulong(r) * N + col] = bv;
    else {
      const float xf = float(bv), other = simd_shuffle_xor(xf, ushort(1));
      const uint pr = (in_h - (hd - 64u)) >> 1u;
      const float c = CS[ulong(pos) * 64u + pr], s = CS[ulong(pos) * 64u + 32u + pr];
      YR[ulong(r) * N + col] = (col & 1u) == 0u ? bfloat(xf * c - other * s) : bfloat(other * s + xf * c);
    }
  }
}
// Fused wq_b FP8 + RoPE for R=4..MT (MT 8 or 16): single-buffered 8-SG NAX32, 16KB TGSM, 32 cols/TG.
template <int MT>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_fp8_wqb_nax32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], device bfloat* YR [[buffer(4)]], const device int* P [[buffer(5)]],
    const device float* CS [[buffer(6)]], constant TfDfWqbArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup bfloat wt[8][32u * 32u];
  const uint K = a.K, R = a.R, n0 = tg * 32u, groups = K >> 5u;
  const device uchar* Sn = S + ulong(n0 >> 5u) * groups;
  const uint wrow0 = lane >> 1u, whalf = lane & 1u;
  const uint woff0 = wrow0 * 32u + whalf * 16u, woff1 = (wrow0 + 16u) * 32u + whalf * 16u;
  const device uchar* Wt0 = W + ulong(n0 + wrow0) * K + whalf * 16u, *Wt1 = W + ulong(n0 + wrow0 + 16u) * K + whalf * 16u;
  constexpr auto d_mul = matmul2d_descriptor(MT, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(MT, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroup> op_mul; matmul2d<d_mac, execution_simdgroup> op_mac;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)X, dextents<int32_t, 2>(int(K), int(R)));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb(wt[sg], dextents<int32_t, 2>(32, 32));
  auto acc = op_mac.template get_destination_cooperative_tensor<decltype(xt), decltype(tb), float>();
  if (sg < groups) {
    uint4 r0 = *(const device uint4*)(Wt0 + sg * 32u), r1 = *(const device uint4*)(Wt1 + sg * 32u); uint sc = Sn[sg];
    for (uint g = sg; g < groups; g += 8u) {
      df_fp8_stage16_pair(wt[sg] + woff0, wt[sg] + woff1, r0, r1, sc);
      const uint gn = g + 8u;
      if (gn < groups) { r0 = *(const device uint4*)(Wt0 + gn * 32u); r1 = *(const device uint4*)(Wt1 + gn * 32u); sc = Sn[gn]; }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (R == uint(MT)) { auto xg = xt.slice<32, MT>(int(g * 32u), 0); if (g == sg) op_mul.run(xg, tb, acc); else op_mac.run(xg, tb, acc); }
      else { auto xg = xt.slice<32, dynamic_extent>(int(g * 32u), 0); if (g == sg) op_mul.run(xg, tb, acc); else op_mac.run(xg, tb, acc); }
      if (gn < groups) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = (threadgroup float*)&wt[0][0];
  constexpr uint RH = uint(MT);
  if (sg < groups) {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i); const uint c = uint(idx[0]), r = uint(idx[1]);
      if (r < R) red[(sg * RH + r) * 32u + c] = acc[i];
    }
  } else for (uint o = lane; o < R * 32u; o += 32u) red[sg * RH * 32u + o] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint lr = sg; lr < R; lr += 8u) {
    const float s0 = (red[(0u * RH + lr) * 32u + lane] + red[(1u * RH + lr) * 32u + lane]) +
                     (red[(2u * RH + lr) * 32u + lane] + red[(3u * RH + lr) * 32u + lane]);
    const float s1 = (red[(4u * RH + lr) * 32u + lane] + red[(5u * RH + lr) * 32u + lane]) +
                     (red[(6u * RH + lr) * 32u + lane] + red[(7u * RH + lr) * 32u + lane]);
    df_rope_epilogue(bfloat(s0 + s1), Y, YR, P, CS, lr, n0 + lane, a.N, a.hd, a.positions);
  }
}
template [[host_name("tf_dsv41_fp8_wqb_r1")]] [[kernel]] decltype(tf_dsv41_fp8_wqb_gemv<1>) tf_dsv41_fp8_wqb_gemv<1>;
template [[host_name("tf_dsv41_fp8_wqb_r2")]] [[kernel]] decltype(tf_dsv41_fp8_wqb_gemv<2>) tf_dsv41_fp8_wqb_gemv<2>;
template [[host_name("tf_dsv41_fp8_wqb_r3")]] [[kernel]] decltype(tf_dsv41_fp8_wqb_gemv<3>) tf_dsv41_fp8_wqb_gemv<3>;
template [[host_name("tf_dsv41_fp8_wqb_nax32_r8")]] [[kernel]] decltype(tf_dsv41_fp8_wqb_nax32<8>) tf_dsv41_fp8_wqb_nax32<8>;
template [[host_name("tf_dsv41_fp8_wqb_nax32_r16")]] [[kernel]] decltype(tf_dsv41_fp8_wqb_nax32<16>) tf_dsv41_fp8_wqb_nax32<16>;
#endif
